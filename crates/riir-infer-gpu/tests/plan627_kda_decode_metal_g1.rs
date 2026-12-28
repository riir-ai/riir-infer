//! Plan 627 / Issue 1388 — G1 of the Metal KDA decode layer
//! (`MetalKdaDecode`) against the CPU seat it ports, riir-infer-core
//! `Glm5KdaLayer::forward_token` (katgpt-attn
//! `kda_forward_token_lower_bound_gate`), token by token with the state
//! carried, on sequences longer than the conv kernel.
//!
//! ```sh
//! CARGO_TARGET_DIR=/tmp/p1388-target cargo test -p riir-infer-gpu --release \
//!   --features kda_metal_decode --test plan627_kda_decode_metal_g1 \
//!   -- --include-ignored --nocapture
//! ```

#![cfg(all(feature = "kda_metal_decode", target_os = "macos"))]

use riir_infer_core::glm5::Glm5Config;
use riir_infer_core::glm5_kda::{Glm5KdaLayer, Glm5KdaWeights};
use riir_infer_gpu::{KdaDecodeShape, KdaDecodeWeights, MetalKdaDecode, MetalKdaLayer};

const REL_BAR: f64 = 1e-4;

fn config(hidden: usize, heads: usize, head_dim: usize, conv: usize) -> Glm5Config {
    let json = format!(
        r#"{{
            "model_type": "glm5_next",
            "text_config": {{
                "model_type": "glm5_next_text",
                "num_hidden_layers": 1,
                "layer_types": ["linear_attention"],
                "hidden_size": {hidden},
                "num_attention_heads": 4,
                "q_lora_rank": 32,
                "kv_lora_rank": 16,
                "qk_nope_head_dim": 8,
                "qk_rope_head_dim": 0,
                "v_head_dim": 8,
                "max_position_embeddings": 4096,
                "vocab_size": 128,
                "first_k_dense_replace": 0,
                "n_routed_experts": 2,
                "rms_norm_eps": 1e-05,
                "linear_num_heads": {heads},
                "linear_head_dim": {head_dim},
                "linear_conv_kernel_dim": {conv},
                "linear_lower_bound": -5.0
            }}
        }}"#
    );
    Glm5Config::parse(&json).expect("config parse")
}

fn rand_rows(seed: u64, rows: usize, cols: usize, amp: f32) -> Vec<f32> {
    let mut s = seed | 1;
    let scale = amp / (cols as f32).sqrt();
    (0..rows * cols)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            // Zero-mean: a one-signed draw makes every dot product grow with
            // `cols` and saturates the output gate to exactly 0 at hidden 4096.
            (((s >> 32) as u32 as f32 / u32::MAX as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

fn weights(cfg: &Glm5Config, seed: u64) -> Glm5KdaWeights {
    let d = cfg.hidden_size;
    let n_h = cfg.linear_num_heads.expect("geometry");
    let dk = cfg.linear_head_dim.expect("geometry");
    let ks = cfg.linear_conv_kernel_dim.expect("geometry");
    let proj = dk * n_h;
    let s = seed * 100;
    Glm5KdaWeights {
        q_proj: rand_rows(s + 1, proj, d, 1.0),
        k_proj: rand_rows(s + 2, proj, d, 1.0),
        v_proj: rand_rows(s + 3, proj, d, 1.0),
        q_conv1d: rand_rows(s + 4, proj, ks, 1.0),
        k_conv1d: rand_rows(s + 5, proj, ks, 1.0),
        v_conv1d: rand_rows(s + 6, proj, ks, 1.0),
        a_log: rand_rows(s + 7, 1, n_h, 1.0),
        f_a_proj: rand_rows(s + 8, dk, d, 1.0),
        f_b_proj: rand_rows(s + 9, proj, dk, 4.0),
        dt_bias: rand_rows(s + 10, 1, proj, 1.0),
        b_proj: rand_rows(s + 11, n_h, d, 2.0),
        g_a_proj: rand_rows(s + 12, dk, d, 1.0),
        g_b_proj: rand_rows(s + 13, proj, dk, 1.0),
        o_norm: rand_rows(s + 14, 1, dk, 4.0),
        o_proj: rand_rows(s + 15, d, proj, 1.0),
    }
}

fn upload(kernel: &MetalKdaDecode, cfg: &Glm5Config, w: &Glm5KdaWeights) -> MetalKdaLayer {
    let kda = w.to_kda_weights(cfg);
    let shape = KdaDecodeShape {
        hidden: cfg.hidden_size,
        n_heads: cfg.linear_num_heads.expect("geometry"),
        head_dim: cfg.linear_head_dim.expect("geometry"),
        conv_kernel: cfg.linear_conv_kernel_dim.expect("geometry"),
        gate_bound: cfg.linear_lower_bound.expect("geometry"),
        alpha_eps: 1e-5,
        rms_eps: cfg.rms_norm_eps,
    };
    kernel
        .upload_layer(
            &shape,
            &KdaDecodeWeights {
                q_proj: &kda.q_proj,
                k_proj: &kda.k_proj,
                v_proj: &kda.v_proj,
                q_conv: &kda.q_conv_weight,
                k_conv: &kda.k_conv_weight,
                v_conv: &kda.v_conv_weight,
                a_log: &kda.a_log,
                f_a_proj: &kda.f_a_proj,
                f_b_proj: &kda.f_b_proj,
                dt_bias: &kda.dt_bias,
                beta_proj: &kda.beta_proj,
                g_proj: &kda.g_proj,
                o_norm: &kda.o_norm_weight,
                o_proj: &kda.o_proj,
            },
        )
        .expect("upload")
}

fn relative_error(gpu: &[f32], cpu: &[f32]) -> f64 {
    let non_finite = |v: &[f32]| v.iter().filter(|x| !x.is_finite()).count();
    assert_eq!(
        (non_finite(cpu), non_finite(gpu)),
        (0, 0),
        "non-finite outputs (cpu, gpu) of {}",
        cpu.len()
    );
    let max_ref = cpu.iter().fold(0.0f64, |m, &v| m.max(f64::from(v).abs()));
    let max_diff = gpu
        .iter()
        .zip(cpu)
        .fold(0.0f64, |m, (&g, &c)| m.max((f64::from(g) - f64::from(c)).abs()));
    assert!(max_ref > 0.0, "degenerate reference");
    max_diff / max_ref
}

/// Runs `tokens` tokens through both arms, comparing every output.
fn check(cfg: &Glm5Config, seed: u64, tokens: usize, label: &str) {
    let kernel = MetalKdaDecode::new().expect("Metal KDA decode");
    let w = weights(cfg, seed);
    let layer = upload(&kernel, cfg, &w);
    let mut seat = Glm5KdaLayer::new(cfg, w).expect("seat");
    let d = cfg.hidden_size;
    let inputs = rand_rows(seed * 100 + 50, tokens, d, (d as f32).sqrt());
    let mut worst = 0.0f64;
    for (token, h) in inputs.chunks_exact(d).enumerate() {
        let cpu = seat.forward_token(h).expect("seat token").to_vec();
        let gpu = kernel.forward_token(&layer, h).expect("gpu token");
        let error = relative_error(&gpu, &cpu);
        worst = worst.max(error);
        assert!(error < REL_BAR, "{label} token {token}: rel {error:e}");
    }
    println!("P627_KDA_G1 {label} tokens={tokens} max_rel={worst:.3e}");
}

#[test]
#[ignore = "needs a Metal device"]
fn matches_the_seat_on_small_shapes() {
    // The seat's own tiny ratio (4 × 8), a non-multiple-of-32 head_dim with
    // conv 3, and a conv-1 (no history) case; 12 tokens wrap every history.
    check(&config(64, 4, 8, 4), 1, 12, "tiny");
    check(&config(96, 3, 40, 3), 2, 12, "odd-head-dim");
    check(&config(64, 2, 32, 1), 3, 8, "conv-1");
}

#[test]
#[ignore = "needs a Metal device"]
fn matches_the_seat_at_glm_geometry() {
    // glm5 linear attention: hidden 4096, 64 heads × 128, conv 4.
    check(&config(4096, 64, 128, 4), 4, 6, "glm-geometry");
}

#[test]
#[ignore = "needs a Metal device"]
fn reset_replays_bitwise_and_runs_are_deterministic() {
    let cfg = config(128, 4, 64, 4);
    let kernel = MetalKdaDecode::new().expect("Metal KDA decode");
    let layer = upload(&kernel, &cfg, &weights(&cfg, 5));
    let inputs = rand_rows(77, 6, 128, 11.0);
    let run = |layer: &MetalKdaLayer| -> Vec<Vec<f32>> {
        inputs
            .as_chunks::<128>()
            .0
            .iter()
            .map(|h| kernel.forward_token(layer, h).expect("token"))
            .collect()
    };
    let first = run(&layer);
    MetalKdaDecode::reset(&layer);
    let replay = run(&layer);
    let bits = |runs: &[Vec<f32>]| -> Vec<u32> { runs.iter().flatten().map(|v| v.to_bits()).collect() };
    assert_eq!(bits(&first), bits(&replay));
    let twin = upload(&kernel, &cfg, &weights(&cfg, 5));
    assert_eq!(bits(&first), bits(&run(&twin)));
}

#[test]
#[ignore = "needs a Metal device"]
fn malformed_calls_are_refused() {
    let cfg = config(64, 4, 8, 4);
    let kernel = MetalKdaDecode::new().expect("Metal KDA decode");
    let w = weights(&cfg, 6);
    let layer = upload(&kernel, &cfg, &w);
    assert!(kernel.forward_token(&layer, &[0.0; 63]).is_err());
    let mut bad = vec![0.0f32; 64];
    bad[0] = f32::NAN;
    assert!(kernel.forward_token(&layer, &bad).is_err());

    let kda = w.to_kda_weights(&cfg);
    let good = KdaDecodeWeights {
        q_proj: &kda.q_proj,
        k_proj: &kda.k_proj,
        v_proj: &kda.v_proj,
        q_conv: &kda.q_conv_weight,
        k_conv: &kda.k_conv_weight,
        v_conv: &kda.v_conv_weight,
        a_log: &kda.a_log,
        f_a_proj: &kda.f_a_proj,
        f_b_proj: &kda.f_b_proj,
        dt_bias: &kda.dt_bias,
        beta_proj: &kda.beta_proj,
        g_proj: &kda.g_proj,
        o_norm: &kda.o_norm_weight,
        o_proj: &kda.o_proj,
    };
    let shape = *layer.shape();
    let short = KdaDecodeWeights {
        o_proj: &kda.o_proj[1..],
        ..good
    };
    let error = kernel.upload_layer(&shape, &short).expect_err("short o_proj");
    assert!(error.contains("o_proj"), "{error}");
    let wide = KdaDecodeShape {
        head_dim: 512,
        ..shape
    };
    assert!(kernel.upload_layer(&wide, &good).is_err());
    let long_conv = KdaDecodeShape {
        conv_kernel: 9,
        ..shape
    };
    assert!(kernel.upload_layer(&long_conv, &good).is_err());
    let nan_eps = KdaDecodeShape {
        rms_eps: f32::NAN,
        ..shape
    };
    assert!(kernel.upload_layer(&nan_eps, &good).is_err());
}

// ---------------------------------------------------------------------------
// Issue 1389: the chunked prefill against the same seat.

/// Prefills `chunks` (token counts) back to back, then decodes `decode`
/// more tokens, comparing every token's output with the seat run token by
/// token over the same inputs.
fn check_prefill(cfg: &Glm5Config, seed: u64, chunks: &[usize], decode: usize, label: &str) {
    let kernel = MetalKdaDecode::new().expect("Metal KDA decode");
    let w = weights(cfg, seed);
    let layer = upload(&kernel, cfg, &w);
    let mut seat = Glm5KdaLayer::new(cfg, w).expect("seat");
    let d = cfg.hidden_size;
    let total: usize = chunks.iter().sum::<usize>() + decode;
    let inputs = rand_rows(seed * 100 + 60, total, d, (d as f32).sqrt());
    let mut gpu = Vec::with_capacity(total * d);
    let mut cursor = 0;
    for &tokens in chunks {
        let chunk = &inputs[cursor * d..(cursor + tokens) * d];
        gpu.extend(kernel.forward_chunk(&layer, chunk).expect("gpu chunk"));
        cursor += tokens;
    }
    for h in inputs[cursor * d..].chunks_exact(d) {
        gpu.extend(kernel.forward_token(&layer, h).expect("gpu token"));
    }
    let mut worst = 0.0f64;
    for (token, (h, gpu_out)) in inputs.chunks_exact(d).zip(gpu.chunks_exact(d)).enumerate() {
        let cpu = seat.forward_token(h).expect("seat token").to_vec();
        let error = relative_error(gpu_out, &cpu);
        worst = worst.max(error);
        assert!(error < REL_BAR, "{label} token {token}: rel {error:e}");
    }
    println!("P627_KDA_PREFILL_G1 {label} chunks={chunks:?} decode={decode} max_rel={worst:.3e}");
}

#[test]
#[ignore = "needs a Metal device"]
fn prefill_matches_the_seat_on_small_shapes() {
    // Chunks longer than the conv kernel, a partial GEMM tile (37 tokens),
    // a chunk split across two prefills, and decode after the prefill.
    check_prefill(&config(64, 4, 8, 4), 11, &[37], 3, "tiny");
    check_prefill(&config(96, 3, 40, 3), 12, &[5, 20], 2, "odd-head-dim-split");
    check_prefill(&config(64, 2, 32, 1), 13, &[1, 9], 1, "conv-1");
}

#[test]
#[ignore = "needs a Metal device"]
fn prefill_matches_the_seat_at_glm_geometry() {
    check_prefill(&config(4096, 64, 128, 4), 14, &[40], 2, "glm-geometry");
}

#[test]
#[ignore = "needs a Metal device"]
fn prefill_is_deterministic_and_refuses_malformed_calls() {
    let cfg = config(128, 4, 64, 4);
    let kernel = MetalKdaDecode::new().expect("Metal KDA decode");
    let layer = upload(&kernel, &cfg, &weights(&cfg, 15));
    let inputs = rand_rows(88, 33, 128, 11.0);
    let first = kernel.forward_chunk(&layer, &inputs).expect("chunk");
    MetalKdaDecode::reset(&layer);
    let replay = kernel.forward_chunk(&layer, &inputs).expect("chunk");
    let bits = |run: &[f32]| -> Vec<u32> { run.iter().map(|v| v.to_bits()).collect() };
    assert_eq!(bits(&first), bits(&replay));

    assert!(kernel.forward_chunk(&layer, &[]).is_err());
    assert!(kernel.forward_chunk(&layer, &inputs[..127]).is_err());
    let mut bad = inputs.clone();
    bad[200] = f32::INFINITY;
    assert!(kernel.forward_chunk(&layer, &bad).is_err());
    assert!(kernel.prefill_buffers(layer.shape(), 0).is_err());

    let buffers = kernel.prefill_buffers(layer.shape(), 4).expect("buffers");
    let other = config(64, 4, 8, 4);
    let other_layer = upload(&kernel, &other, &weights(&other, 16));
    let device = metal::Device::system_default().expect("device");
    let scratch = device.new_buffer(1 << 16, metal::MTLResourceOptions::StorageModeShared);
    let queue = device.new_command_queue();
    let command_buffer = queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let mismatched = kernel.encode_prefill(encoder, &other_layer, &buffers, &scratch, &scratch, 2);
    let too_long = kernel.encode_prefill(encoder, &layer, &buffers, &scratch, &scratch, 5);
    let small = device.new_buffer(16, metal::MTLResourceOptions::StorageModeShared);
    let short_input = kernel.encode_prefill(encoder, &layer, &buffers, &small, &scratch, 2);
    encoder.end_encoding();
    assert!(mismatched.is_err() && too_long.is_err() && short_input.is_err());
}
