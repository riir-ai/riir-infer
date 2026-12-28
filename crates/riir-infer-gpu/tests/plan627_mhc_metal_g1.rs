//! Plan 627 / Issue 1390 — G1 of the Metal mHC sites (`MetalMhc`) against
//! the CPU seat they port, riir-infer-core `Glm5Mhc` (katgpt-attn
//! `mhc_project` / `mhc_combine`), token by token over multi-token batches.
//!
//! ```sh
//! CARGO_TARGET_DIR=/tmp/p1388-target cargo test -p riir-infer-gpu --release \
//!   --features mhc_metal --test plan627_mhc_metal_g1 -- --include-ignored --nocapture
//! ```

#![cfg(all(feature = "mhc_metal", target_os = "macos"))]

use riir_infer_core::glm5::Glm5Config;
use riir_infer_core::glm5_mhc::{Glm5Mhc, Glm5MhcWeights};
use riir_infer_gpu::{MetalMhc, MetalMhcSite, MhcShape};

const REL_BAR: f64 = 1e-4;

fn config(hidden: usize, streams: usize) -> Glm5Config {
    let json = format!(
        r#"{{
            "model_type": "glm5_next",
            "text_config": {{
                "model_type": "glm5_next_text",
                "num_hidden_layers": 1,
                "layer_types": ["deepseek_sparse_attention"],
                "hidden_size": {hidden},
                "num_attention_heads": 2,
                "q_lora_rank": 8,
                "kv_lora_rank": 8,
                "qk_nope_head_dim": 4,
                "qk_rope_head_dim": 0,
                "v_head_dim": 4,
                "max_position_embeddings": 4096,
                "vocab_size": 64,
                "first_k_dense_replace": 0,
                "n_routed_experts": 2,
                "rms_norm_eps": 1e-05,
                "hc_mult": {streams},
                "mhc": true,
                "hc_eps": 1e-06,
                "hc_sinkhorn_iters": 20
            }}
        }}"#
    );
    Glm5Config::parse(&json).expect("config parse")
}

fn rand_rows(seed: u64, len: usize, amp: f32) -> Vec<f32> {
    let mut s = seed | 1;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((s >> 32) as u32 as f32 / u32::MAX as f32) * 2.0 - 1.0) * amp
        })
        .collect()
}

fn site_weights(cfg: &Glm5Config, seed: u64) -> Glm5MhcWeights {
    let n = cfg.hc_mult.expect("hc_mult");
    let rows = (2 + n) * n;
    let width = n * cfg.hidden_size;
    Glm5MhcWeights {
        fn_w: rand_rows(seed, rows * width, 2.0 / (width as f32).sqrt()),
        base: rand_rows(seed + 1, rows, 1.0),
        scale: [0.7, 1.3, 2.1],
    }
}

fn shape(seat: &Glm5Mhc) -> MhcShape {
    MhcShape {
        n_streams: seat.cfg.n_streams,
        hidden: seat.cfg.hidden_size,
        sinkhorn_iters: seat.cfg.sinkhorn_iters,
        eps: seat.cfg.eps,
        rms_eps: seat.cfg.rms_eps,
    }
}

fn upload(kernel: &MetalMhc, seat: &Glm5Mhc, w: &Glm5MhcWeights) -> MetalMhcSite {
    kernel
        .upload_site(&shape(seat), &w.fn_w, &w.base, w.scale)
        .expect("upload site")
}

fn relative_error(gpu: &[f32], cpu: &[f32]) -> f64 {
    assert_eq!(gpu.len(), cpu.len());
    let non_finite = |v: &[f32]| v.iter().filter(|x| !x.is_finite()).count();
    assert_eq!((non_finite(cpu), non_finite(gpu)), (0, 0), "non-finite outputs");
    let max_ref = cpu.iter().fold(0.0f64, |m, &v| m.max(f64::from(v).abs()));
    let max_diff = gpu
        .iter()
        .zip(cpu)
        .fold(0.0f64, |m, (&g, &c)| m.max((f64::from(g) - f64::from(c)).abs()));
    assert!(max_ref > 0.0, "degenerate reference");
    max_diff / max_ref
}

/// Projects and combines `tokens` tokens on both arms (the attn site), and
/// runs the head mean; every output is compared per token.
fn check(hidden: usize, streams: usize, tokens: usize, seed: u64, label: &str) {
    let cfg = config(hidden, streams);
    let attn = site_weights(&cfg, seed);
    let ffn = site_weights(&cfg, seed + 7);
    let seat = Glm5Mhc::new(&cfg, attn.clone(), ffn).expect("seat");
    let kernel = MetalMhc::new().expect("Metal mHC");
    let site = upload(&kernel, &seat, &attn);
    let width = streams * hidden;
    // Per-stream offsets so the streams differ (and the comb is not uniform).
    let mut inputs = rand_rows(seed * 31 + 5, tokens * width, 3.0);
    for (index, value) in inputs.iter_mut().enumerate() {
        *value += ((index / hidden) % streams) as f32 * 0.25;
    }
    let blocks = rand_rows(seed * 31 + 9, tokens * hidden, 2.0);

    let projection = kernel.project(&site, &inputs).expect("gpu project");
    let combined = kernel.project_combine(&site, &inputs, &blocks).expect("gpu combine");
    let means = kernel.head_mean(site.shape(), &inputs).expect("gpu head mean");

    let mut scratch = seat.scratch();
    let mut cpu_out = vec![0.0f32; width];
    let mut cpu_mean = vec![0.0f32; hidden];
    let mut worst = [0.0f64; 5];
    let n = streams;
    for token in 0..tokens {
        let stream = &inputs[token * width..(token + 1) * width];
        let block = &blocks[token * hidden..(token + 1) * hidden];
        let (post, comb, collapsed) = seat.project_attn(stream, &mut scratch);
        let (post, comb, collapsed) = (post.to_vec(), comb.to_vec(), collapsed.to_vec());
        seat.combine(&post, &comb, block, stream, &mut cpu_out);
        seat.head_mean_into(stream, &mut cpu_mean);
        let errors = [
            relative_error(&projection.post[token * n..(token + 1) * n], &post),
            relative_error(&projection.comb[token * n * n..(token + 1) * n * n], &comb),
            relative_error(&projection.collapsed[token * hidden..(token + 1) * hidden], &collapsed),
            relative_error(&combined[token * width..(token + 1) * width], &cpu_out),
            relative_error(&means[token * hidden..(token + 1) * hidden], &cpu_mean),
        ];
        for (slot, error) in worst.iter_mut().zip(errors) {
            *slot = slot.max(error);
            assert!(error < REL_BAR, "{label} token {token}: rel {errors:?}");
        }
    }
    println!(
        "P627_MHC_G1 {label} tokens={tokens} post={:.3e} comb={:.3e} collapsed={:.3e} combine={:.3e} head={:.3e}",
        worst[0], worst[1], worst[2], worst[3], worst[4]
    );
}

#[test]
#[ignore = "needs a Metal device"]
fn matches_the_seat_on_small_shapes() {
    check(16, 4, 1, 1, "tiny-decode");
    check(16, 4, 9, 2, "tiny-chunk");
    check(48, 2, 5, 3, "two-streams");
    check(301, 3, 4, 4, "odd-hidden");
}

#[test]
#[ignore = "needs a Metal device"]
fn matches_the_seat_at_glm_dims() {
    check(4096, 4, 1, 5, "glm-decode");
    check(4096, 4, 24, 6, "glm-chunk");
}

#[test]
#[ignore = "needs a Metal device"]
fn deterministic_and_refuses_malformed_calls() {
    let cfg = config(64, 4);
    let attn = site_weights(&cfg, 9);
    let seat = Glm5Mhc::new(&cfg, attn.clone(), site_weights(&cfg, 10)).expect("seat");
    let kernel = MetalMhc::new().expect("Metal mHC");
    let site = upload(&kernel, &seat, &attn);
    let inputs = rand_rows(41, 3 * 256, 2.0);
    let blocks = rand_rows(42, 3 * 64, 2.0);
    let first = kernel.project_combine(&site, &inputs, &blocks).expect("run");
    let twin = upload(&kernel, &seat, &attn);
    let second = kernel.project_combine(&twin, &inputs, &blocks).expect("run");
    let bits = |run: &[f32]| -> Vec<u32> { run.iter().map(|v| v.to_bits()).collect() };
    assert_eq!(bits(&first), bits(&second));

    let mhc_shape = shape(&seat);
    assert!(kernel.project(&site, &[]).is_err());
    assert!(kernel.project(&site, &inputs[..255]).is_err());
    let mut bad = inputs.clone();
    bad[3] = f32::NAN;
    assert!(kernel.project(&site, &bad).is_err());
    assert!(kernel.project_combine(&site, &inputs, &blocks[..64]).is_err());
    assert!(kernel.upload_site(&mhc_shape, &attn.fn_w[1..], &attn.base, attn.scale).is_err());
    assert!(kernel.upload_site(&mhc_shape, &attn.fn_w, &attn.base[1..], attn.scale).is_err());
    assert!(kernel.upload_site(&mhc_shape, &attn.fn_w, &attn.base, [f32::NAN, 1.0, 1.0]).is_err());
    let too_wide = MhcShape {
        n_streams: 6,
        ..mhc_shape
    };
    assert!(kernel.buffers(&too_wide, 1).is_err());
    assert!(kernel.buffers(&mhc_shape, 0).is_err());

    let buffers = kernel.buffers(&mhc_shape, 2).expect("buffers");
    let device = metal::Device::system_default().expect("device");
    let big = device.new_buffer(1 << 16, metal::MTLResourceOptions::StorageModeShared);
    let other = device.new_buffer(1 << 16, metal::MTLResourceOptions::StorageModeShared);
    let queue = device.new_command_queue();
    let command_buffer = queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let too_many = kernel.encode_project(encoder, &site, &buffers, &big, 3);
    let aliased = kernel.encode_combine(encoder, &buffers, &other, &big, &big, 1);
    encoder.end_encoding();
    assert!(too_many.is_err() && aliased.is_err());
}
