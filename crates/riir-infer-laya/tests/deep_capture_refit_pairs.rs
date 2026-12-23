//! The deep-capture refit-pair gate (riir-train Issue 782 T2): a synthetic
//! micro-encoder proves the [`CaptureStage::AfterAttn`] contract end to end
//! on the CPU lane —
//!
//! 1. stage ORDER: the deep capture emits `Embedding`, then
//!    `[AfterAttn(i), AfterLayer(i)]` per layer, and NOTHING else;
//! 2. SHARED-STAGE IDENTITY: the plain capture's `Embedding` + `AfterLayer`
//!    rows are byte-identical to the deep capture's (the flag only adds
//!    emissions, never moves one — the stability lane's depth semantics are
//!    untouched);
//! 3. the REFIT-PAIR CONTRACT the layerwise lane regresses against: feeding
//!    the captured mid-residual through the layer's own `mlp_norm` →
//!    fused-GLU `Wi` → `Wo` reproduces `AfterLayer(i) − AfterAttn(i)` —
//!    i.e. the captured `(x, t)` pairs really are the FFN sub-map's input
//!    and output, computable entirely outside the forward.
//!
//! Run: `cargo test -p riir-infer-laya --features laya-riir,twt_profile
//! --test deep_capture_refit_pairs`
#![cfg(all(feature = "laya-riir", feature = "twt_profile"))]

use std::collections::HashMap;

use riir_infer_laya::laya::config::EncoderConfig;
use riir_infer_laya::laya::riir::backend::{Backend, Cpu};
use riir_infer_laya::laya::riir::encoder::{CaptureStage, Encoder};
use riir_infer_laya::laya::riir::weights::{WeightData, Weights};

/// Deterministic xorshift fill (the synthetic gates' fixture convention —
/// coverage is all the data needs).
fn fill(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 2000) as f32 / 1000.0 - 1.0
        })
        .collect()
}

fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

fn f32_tensor(shape: Vec<usize>, seed: u64) -> Weights {
    let n = numel(&shape);
    Weights {
        shape,
        data: WeightData::F32(fill(n, seed)),
    }
}

/// d=64 (hd 64, one head), 4 layers (full / sliding / sliding / full) —
/// the packed-equivalence gate's geometry.
fn test_config() -> EncoderConfig {
    EncoderConfig {
        hidden: 64,
        layers: 4,
        heads: 1,
        intermediate: 32,
        vocab: 97,
        eps: 1e-5,
        global_every: 3,
        local_attention: 8, // window 4
        rope_theta_full: 10_000.0,
        rope_theta_slide: 16_000.0,
        sliding: vec![false, true, true, false],
        hidden_activation: "gelu".into(),
    }
}

/// The synthetic checkpoint map (names + shapes exactly as `from_map`
/// pins them).
fn build_map(cfg: &EncoderConfig) -> HashMap<String, Weights> {
    let d = cfg.hidden;
    let i = cfg.intermediate;
    let mut map: HashMap<String, Weights> = HashMap::new();
    let mut seed = 1u64;
    let mut put = |map: &mut HashMap<String, Weights>, name: String, shape: Vec<usize>| {
        seed += 7;
        map.insert(name, f32_tensor(shape, seed));
    };
    put(
        &mut map,
        "encoder.embeddings.tok_embeddings.weight".into(),
        vec![cfg.vocab, d],
    );
    put(&mut map, "encoder.embeddings.norm.weight".into(), vec![d]);
    for idx in 0..cfg.layers {
        if idx != 0 {
            put(
                &mut map,
                format!("encoder.layers.{idx}.attn_norm.weight"),
                vec![d],
            );
        }
        put(
            &mut map,
            format!("encoder.layers.{idx}.attn.Wqkv.weight"),
            vec![3 * d, d],
        );
        put(
            &mut map,
            format!("encoder.layers.{idx}.attn.Wo.weight"),
            vec![d, d],
        );
        put(
            &mut map,
            format!("encoder.layers.{idx}.mlp.Wi.weight"),
            vec![2 * i, d],
        );
        put(
            &mut map,
            format!("encoder.layers.{idx}.mlp.Wo.weight"),
            vec![d, i],
        );
        put(
            &mut map,
            format!("encoder.layers.{idx}.mlp_norm.weight"),
            vec![d],
        );
    }
    put(&mut map, "encoder.final_norm.weight".into(), vec![d]);
    map
}

/// What one capture run collected: per-stage full packed buffers
/// (`[total, d]` row-major) + the emission order.
struct Collected {
    order: Vec<CaptureStage>,
    embedding: Vec<f32>,
    after_layer: Vec<Vec<f32>>,
    after_attn: Vec<Vec<f32>>,
}

fn collect(
    enc: &Encoder,
    b: &dyn Backend,
    ids: &[u32],
    seqs: &[usize],
    cfg: &EncoderConfig,
    deep: bool,
) -> Collected {
    let d = cfg.hidden;
    let total = ids.len();
    let mut col = Collected {
        order: Vec::new(),
        embedding: vec![0.0; total * d],
        after_layer: vec![vec![0.0; total * d]; cfg.layers],
        after_attn: vec![vec![0.0; total * d]; cfg.layers],
    };
    {
        let mut sink = |stage: CaptureStage, row: usize, s: &[f32]| {
            col.order.push(stage);
            let dst: &mut [f32] = match stage {
                CaptureStage::Embedding => &mut col.embedding,
                CaptureStage::AfterLayer(li) => &mut col.after_layer[li],
                CaptureStage::AfterAttn(li) => &mut col.after_attn[li],
            };
            dst[row * d..(row + 1) * d].copy_from_slice(s);
        };
        if deep {
            enc.forward_capture_deep(b, ids, seqs, &mut sink).expect("deep capture");
        } else {
            enc.forward_capture(b, ids, seqs, &mut sink).expect("capture");
        }
    }
    col
}

/// gelu — the erf form the port pins (`libm::erff` semantics; the test's
/// tolerance budget covers the f32 scalar form).
fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + libm::erff(x / std::f32::consts::SQRT_2))
}

#[test]
fn deep_capture_stage_order_and_shared_stage_identity() {
    let cfg = test_config();
    let mut map = build_map(&cfg);
    let enc = Encoder::from_map(&mut map, cfg.clone(), "test-micro").expect("encoder");
    let b = Cpu;
    // 12 positions with window 4: the sliding layers' mask path is
    // exercised (the capture contract must hold on the full op stream).
    let ids: Vec<u32> = (0..12u32).map(|k| (k * 7 + 3) % cfg.vocab as u32).collect();
    let seqs = [ids.len()];

    let plain = collect(&enc, &b, &ids, &seqs, &cfg, false);
    let deep = collect(&enc, &b, &ids, &seqs, &cfg, true);

    // 1. Shared-stage identity — exact bytes (same process, same forward
    //    body; the deep flag may not perturb the shared stages).
    assert_eq!(plain.embedding, deep.embedding, "embedding stage identity");
    for li in 0..cfg.layers {
        assert_eq!(
            plain.after_layer[li], deep.after_layer[li],
            "AfterLayer({li}) identity"
        );
    }

    // 2. Stage order. The sink fires PER ROW (total calls per stage), so
    //    compare the GROUPED sequence — consecutive identical stages fold
    //    into one. Plain: Embedding, AfterLayer(0..n). Deep: Embedding,
    //    then [AfterAttn(i), AfterLayer(i)] per layer.
    let grouped = |order: &[CaptureStage]| -> Vec<CaptureStage> {
        let mut out: Vec<CaptureStage> = Vec::new();
        for &s in order {
            if out.last() != Some(&s) {
                out.push(s);
            }
        }
        out
    };
    let mut want_plain = vec![CaptureStage::Embedding];
    let mut want_deep = vec![CaptureStage::Embedding];
    for li in 0..cfg.layers {
        want_plain.push(CaptureStage::AfterLayer(li));
        want_deep.push(CaptureStage::AfterAttn(li));
        want_deep.push(CaptureStage::AfterLayer(li));
    }
    assert_eq!(grouped(&plain.order), want_plain, "plain capture stage order");
    assert_eq!(grouped(&deep.order), want_deep, "deep capture stage order");

    // 3. The mid-residual really differs from the post-FFN state (the FFN
    //    contributes on this data) — a degenerate all-equal capture would
    //    make the refit contract vacuous.
    let changed = (0..cfg.layers)
        .filter(|&li| deep.after_layer[li] != deep.after_attn[li])
        .count();
    assert!(changed >= cfg.layers - 1, "FFN must move the stream (changed {changed})");
}

#[test]
fn captured_pairs_reproduce_the_ffn_submap() {
    let cfg = test_config();
    let d = cfg.hidden;
    let i = cfg.intermediate;
    let mut map = build_map(&cfg);
    let enc = Encoder::from_map(&mut map, cfg.clone(), "test-micro").expect("encoder");
    let b = Cpu;
    let ids: Vec<u32> = (0..12u32).map(|k| (k * 7 + 3) % cfg.vocab as u32).collect();
    let seqs = [ids.len()];
    let total = ids.len();

    let deep = collect(&enc, &b, &ids, &seqs, &cfg, true);

    for li in 0..cfg.layers {
        // The layer's own weights (the lane's outside-the-forward surface).
        let lw = enc.layer_weights(li).expect("layer weights");
        let mid = &deep.after_attn[li];
        let post = &deep.after_layer[li];

        // x = mlp_norm(mid) — the norm the forward itself applies.
        let mut xn = vec![0.0f32; total * d];
        let mut sq = Vec::new();
        b.layer_norm_nobias_into(mid, lw.mlp_norm, cfg.eps, d, &mut sq, &mut xn);

        // Replicate the fused GLU MLP: act[e] = gelu(xn·wi[e]) · xn·wi[I+e],
        // out[k] = Σ_e wo[k,e]·act[e] — wi is [2I, d], wo is [d, I].
        let wi = lw.wi;
        let wo = lw.mlp_wo;
        let mut max_diff = 0.0f32;
        for r in 0..total {
            let xrow = &xn[r * d..(r + 1) * d];
            let mut act = vec![0.0f32; i];
            for e in 0..i {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for j in 0..d {
                    g += xrow[j] * wi[e * d + j];
                    u += xrow[j] * wi[(i + e) * d + j];
                }
                act[e] = gelu(g) * u;
            }
            for k in 0..d {
                let mut o = 0.0f32;
                for e in 0..i {
                    o += wo[k * i + e] * act[e];
                }
                // The refit target: t = AfterLayer − AfterAttn (the FFN's
                // contribution to the residual stream).
                let target = post[r * d + k] - mid[r * d + k];
                max_diff = max_diff.max((o - target).abs());
            }
        }
        // Tolerance: the plain-loop fold order differs from the backend's
        // GEMM/epilogue order by fp reassociation only (d=64 / I=32 dots).
        assert!(
            max_diff < 2e-3,
            "layer {li}: refit-pair contract off by {max_diff}"
        );
    }
}
