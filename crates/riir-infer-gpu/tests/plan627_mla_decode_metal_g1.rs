//! Plan 627 — G1 of the absorbed MLA decode kernel (`MetalMlaDecodeAbsorbed`)
//! against f64 CPU references on synthetic tensors.
//!
//! Two references, both computed in f64 straight from the formulas:
//! - RECONSTRUCT form (per key: `k_j = W_UK·c_j`, `v_j = W_UV·c_j`), which is
//!   algebraically independent of the absorbed reassociation the kernel uses,
//!   so it checks the absorption and the kernel together. Used on small
//!   shapes, where its per-key up-projections are affordable.
//! - ABSORBED form (the katgpt-attn `mla_forward_token_absorbed` step-6
//!   algebra), used at the GLM-5.3 geometry (64 heads, d_h 256, d_c 512,
//!   v_h 256, no rope). The two references are pinned against each other on
//!   small shapes.
//!
//! The kernel is f32; the bar is the relative error `max|gpu − ref| /
//! max|ref|` over each case's whole output.
//!
//! Split counts are checked the same way: forced counts (including a ragged
//! last split) on small shapes against the reconstruct reference, and the
//! automatic count at GLM geometry through seq 65536 against the absorbed
//! reference.
//!
//! ```sh
//! CARGO_TARGET_DIR=/tmp/p627-target cargo test -p riir-infer-gpu --release \
//!   --features mla_metal_decode --test plan627_mla_decode_metal_g1 \
//!   -- --ignored --nocapture --test-threads=1
//! ```

#![cfg(all(feature = "mla_metal_decode", target_os = "macos"))]

use riir_infer_gpu::{
    MLA_DECODE_HEAD_GROUP, MLA_DECODE_MAX_LATENT_DIM, MLA_DECODE_MAX_SPLITS, MetalMlaDecodeAbsorbed,
    MlaDecodeInputs, MlaDecodeShape,
};

/// f32 kernel vs f64 reference over ≤ 4096-term reductions.
const REL_BAR: f64 = 1e-4;

/// Deterministic uniform `[-amp, amp)` (an LCG fixture, not a sampler).
fn fill(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    (0..n)
        .map(|_| {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((x >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * amp
        })
        .collect()
}

struct Case {
    shape: MlaDecodeShape,
    q_content: Vec<f32>,
    q_rope: Vec<f32>,
    w_uk: Vec<f32>,
    w_uv: Vec<f32>,
    latent_cache: Vec<f32>,
    rope_cache: Vec<f32>,
}

impl Case {
    fn new(shape: MlaDecodeShape, seed: u64, latent_amp: f32) -> Self {
        let MlaDecodeShape {
            n_heads,
            head_dim,
            latent_dim,
            rope_dim,
            value_dim,
            seq_len,
        } = shape;
        Self {
            shape,
            q_content: fill(n_heads * head_dim, seed, 1.0),
            q_rope: fill(n_heads * rope_dim, seed + 1, 1.0),
            w_uk: fill(
                n_heads * head_dim * latent_dim,
                seed + 2,
                1.0 / (latent_dim as f32).sqrt(),
            ),
            w_uv: fill(
                n_heads * value_dim * latent_dim,
                seed + 3,
                1.0 / (latent_dim as f32).sqrt(),
            ),
            latent_cache: fill(seq_len * latent_dim, seed + 4, latent_amp),
            rope_cache: fill(seq_len * rope_dim, seed + 5, 1.0),
        }
    }

    fn inputs(&self) -> MlaDecodeInputs<'_> {
        MlaDecodeInputs {
            q_content: &self.q_content,
            q_rope: &self.q_rope,
            w_uk: &self.w_uk,
            w_uv: &self.w_uv,
            latent_cache: &self.latent_cache,
            rope_cache: &self.rope_cache,
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum()
}

fn softmax_in_place(scores: &mut [f64]) {
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut total = 0.0;
    for score in scores.iter_mut() {
        *score = (*score - max).exp();
        total += *score;
    }
    for score in scores.iter_mut() {
        *score /= total;
    }
}

/// Per-key up-projection form: `k_j = W_UK·c_j`, `v_j = W_UV·c_j`.
fn reconstruct_reference(case: &Case) -> Vec<f64> {
    let s = case.shape;
    let scale = f64::from(s.scale());
    let mut out = vec![0.0f64; s.n_heads * s.value_dim];
    for head in 0..s.n_heads {
        let q_c = &case.q_content[head * s.head_dim..(head + 1) * s.head_dim];
        let q_r = &case.q_rope[head * s.rope_dim..(head + 1) * s.rope_dim];
        let w_uk = &case.w_uk[head * s.head_dim * s.latent_dim..][..s.head_dim * s.latent_dim];
        let w_uv = &case.w_uv[head * s.value_dim * s.latent_dim..][..s.value_dim * s.latent_dim];
        let mut scores = Vec::with_capacity(s.seq_len);
        let mut values = Vec::with_capacity(s.seq_len);
        for j in 0..s.seq_len {
            let c = &case.latent_cache[j * s.latent_dim..(j + 1) * s.latent_dim];
            let k_r = &case.rope_cache[j * s.rope_dim..(j + 1) * s.rope_dim];
            let content: f64 = (0..s.head_dim)
                .map(|i| f64::from(q_c[i]) * dot(&w_uk[i * s.latent_dim..(i + 1) * s.latent_dim], c))
                .sum();
            scores.push((content + dot(q_r, k_r)) * scale);
            values.push(
                (0..s.value_dim)
                    .map(|v| dot(&w_uv[v * s.latent_dim..(v + 1) * s.latent_dim], c))
                    .collect::<Vec<f64>>(),
            );
        }
        softmax_in_place(&mut scores);
        let head_out = &mut out[head * s.value_dim..(head + 1) * s.value_dim];
        for (weight, value) in scores.iter().zip(&values) {
            for (o, &v) in head_out.iter_mut().zip(value) {
                *o += weight * v;
            }
        }
    }
    out
}

/// `q_abs = W_UKᵀ·q_c`, scores on the latent, `out = W_UV·Σ w_j c_j`.
fn absorbed_reference(case: &Case) -> Vec<f64> {
    let s = case.shape;
    let scale = f64::from(s.scale());
    let mut out = vec![0.0f64; s.n_heads * s.value_dim];
    for head in 0..s.n_heads {
        let q_c = &case.q_content[head * s.head_dim..(head + 1) * s.head_dim];
        let q_r = &case.q_rope[head * s.rope_dim..(head + 1) * s.rope_dim];
        let w_uk = &case.w_uk[head * s.head_dim * s.latent_dim..][..s.head_dim * s.latent_dim];
        let w_uv = &case.w_uv[head * s.value_dim * s.latent_dim..][..s.value_dim * s.latent_dim];
        let mut q_abs = vec![0.0f64; s.latent_dim];
        for (i, &q) in q_c.iter().enumerate() {
            for (acc, &w) in q_abs.iter_mut().zip(&w_uk[i * s.latent_dim..(i + 1) * s.latent_dim]) {
                *acc += f64::from(q) * f64::from(w);
            }
        }
        let mut scores: Vec<f64> = (0..s.seq_len)
            .map(|j| {
                let c = &case.latent_cache[j * s.latent_dim..(j + 1) * s.latent_dim];
                let k_r = &case.rope_cache[j * s.rope_dim..(j + 1) * s.rope_dim];
                let content: f64 = q_abs.iter().zip(c).map(|(&a, &x)| a * f64::from(x)).sum();
                (content + dot(q_r, k_r)) * scale
            })
            .collect();
        softmax_in_place(&mut scores);
        let mut latent = vec![0.0f64; s.latent_dim];
        for (j, &weight) in scores.iter().enumerate() {
            let c = &case.latent_cache[j * s.latent_dim..(j + 1) * s.latent_dim];
            for (acc, &x) in latent.iter_mut().zip(c) {
                *acc += weight * f64::from(x);
            }
        }
        for v in 0..s.value_dim {
            let row = &w_uv[v * s.latent_dim..(v + 1) * s.latent_dim];
            out[head * s.value_dim + v] =
                row.iter().zip(&latent).map(|(&w, &l)| f64::from(w) * l).sum();
        }
    }
    out
}

fn relative_error(gpu: &[f32], reference: &[f64]) -> f64 {
    assert_eq!(gpu.len(), reference.len());
    let max_ref = reference.iter().fold(0.0f64, |m, &r| m.max(r.abs()));
    let max_diff = gpu
        .iter()
        .zip(reference)
        .fold(0.0f64, |m, (&g, &r)| m.max((f64::from(g) - r).abs()));
    assert!(max_ref > 0.0, "degenerate reference");
    max_diff / max_ref
}

fn small_shape(seq_len: usize, rope_dim: usize) -> MlaDecodeShape {
    MlaDecodeShape {
        n_heads: 8,
        head_dim: 32,
        latent_dim: 64,
        rope_dim,
        value_dim: 24,
        seq_len,
    }
}

fn glm_shape(seq_len: usize) -> MlaDecodeShape {
    MlaDecodeShape {
        n_heads: 64,
        head_dim: 256,
        latent_dim: 512,
        rope_dim: 0,
        value_dim: 256,
        seq_len,
    }
}

#[test]
fn references_agree() {
    for (seq_len, rope_dim) in [(1, 16), (9, 0), (40, 16)] {
        let case = Case::new(small_shape(seq_len, rope_dim), 7, 1.0);
        let reconstruct = reconstruct_reference(&case);
        let absorbed = absorbed_reference(&case);
        let error = relative_error(
            &absorbed.iter().map(|&x| x as f32).collect::<Vec<_>>(),
            &reconstruct,
        );
        assert!(error < 1e-6, "seq {seq_len} rope {rope_dim}: {error:e}");
    }
}

#[test]
#[ignore = "needs a Metal device"]
fn kernel_matches_reconstruct_reference_on_small_shapes() {
    let kernel = MetalMlaDecodeAbsorbed::new().expect("Metal MLA decode kernel");
    for (seq_len, rope_dim, latent_amp) in [
        (1, 16, 1.0),
        (7, 16, 1.0),
        (100, 0, 1.0),
        (513, 16, 1.0),
        // Peaked scores: a near-one-hot softmax exercises the max subtraction.
        (200, 16, 8.0),
    ] {
        let case = Case::new(small_shape(seq_len, rope_dim), 11 + seq_len as u64, latent_amp);
        let gpu = kernel.run(&case.shape, &case.inputs()).expect("dispatch");
        let error = relative_error(&gpu, &reconstruct_reference(&case));
        println!("P627_MLA_G1 small seq={seq_len} rope={rope_dim} amp={latent_amp} rel={error:.3e}");
        assert!(error <= REL_BAR, "seq {seq_len}: rel {error:e} > {REL_BAR:e}");
    }
}

#[test]
#[ignore = "needs a Metal device"]
fn kernel_matches_absorbed_reference_at_glm_geometry() {
    let kernel = MetalMlaDecodeAbsorbed::new().expect("Metal MLA decode kernel");
    for seq_len in [1, 513, 4096] {
        let case = Case::new(glm_shape(seq_len), 31 + seq_len as u64, 1.0);
        let gpu = kernel.run(&case.shape, &case.inputs()).expect("dispatch");
        let error = relative_error(&gpu, &absorbed_reference(&case));
        println!("P627_MLA_G1 glm seq={seq_len} rel={error:.3e}");
        assert!(error <= REL_BAR, "seq {seq_len}: rel {error:e} > {REL_BAR:e}");
    }
}

#[test]
#[ignore = "needs a Metal device"]
fn kernel_is_bitwise_deterministic() {
    let kernel = MetalMlaDecodeAbsorbed::new().expect("Metal MLA decode kernel");
    let case = Case::new(glm_shape(777), 5, 1.0);
    let first = kernel.run(&case.shape, &case.inputs()).expect("dispatch");
    let second = kernel.run(&case.shape, &case.inputs()).expect("dispatch");
    assert!(first.iter().zip(&second).all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[test]
#[ignore = "needs a Metal device"]
fn malformed_calls_are_refused() {
    let kernel = MetalMlaDecodeAbsorbed::new().expect("Metal MLA decode kernel");
    let case = Case::new(small_shape(5, 16), 3, 1.0);

    let mut too_wide = case.shape;
    too_wide.latent_dim = MLA_DECODE_MAX_LATENT_DIM + 1;
    assert!(kernel.run(&too_wide, &case.inputs()).is_err());

    let mut empty = case.shape;
    empty.seq_len = 0;
    assert!(kernel.run(&empty, &case.inputs()).is_err());

    let mut ungrouped = case.shape;
    ungrouped.n_heads = MLA_DECODE_HEAD_GROUP + 1;
    let error = kernel.run(&ungrouped, &case.inputs()).expect_err("ragged head group");
    assert!(error.contains("multiple"), "{error}");

    let mut short = case.inputs();
    short.latent_cache = &case.latent_cache[..case.latent_cache.len() - 1];
    let error = kernel.run(&case.shape, &short).expect_err("short latent cache");
    assert!(error.contains("latent_cache"), "{error}");
}

#[test]
fn split_count_follows_cache_length() {
    assert_eq!(glm_shape(1).split_count(), 1);
    assert_eq!(glm_shape(256).split_count(), 1);
    assert_eq!(glm_shape(257).split_count(), 2);
    assert_eq!(glm_shape(16_384).split_count(), 64);
    assert_eq!(glm_shape(65_536).split_count(), MLA_DECODE_MAX_SPLITS);
    assert_eq!(glm_shape(1 << 20).split_count(), MLA_DECODE_MAX_SPLITS);
}

#[test]
#[ignore = "needs a Metal device"]
fn split_route_matches_reconstruct_reference_on_small_shapes() {
    let kernel = MetalMlaDecodeAbsorbed::new().expect("Metal MLA decode kernel");
    for (seq_len, rope_dim, n_splits, latent_amp) in [
        (1, 16, 1, 1.0),
        (100, 16, 3, 1.0),
        // 513 = 7 · 74 − 5: a ragged last split.
        (513, 16, 7, 1.0),
        (700, 0, 64, 1.0),
        // Peaked scores across splits: the combine's rescale carries them.
        (300, 16, 5, 8.0),
    ] {
        let case = Case::new(small_shape(seq_len, rope_dim), 97 + seq_len as u64, latent_amp);
        let gpu = kernel
            .run_splits(&case.shape, &case.inputs(), n_splits)
            .expect("dispatch");
        let error = relative_error(&gpu, &reconstruct_reference(&case));
        println!(
            "P627_MLA_G1 split small seq={seq_len} rope={rope_dim} splits={n_splits} amp={latent_amp} rel={error:.3e}"
        );
        assert!(error <= REL_BAR, "seq {seq_len} splits {n_splits}: rel {error:e}");
    }
}

#[test]
#[ignore = "needs a Metal device"]
fn auto_route_matches_absorbed_reference_on_long_glm_caches() {
    let kernel = MetalMlaDecodeAbsorbed::new().expect("Metal MLA decode kernel");
    for seq_len in [2_049, 16_384, 65_536] {
        let case = Case::new(glm_shape(seq_len), 61 + seq_len as u64, 1.0);
        let gpu = kernel.run(&case.shape, &case.inputs()).expect("dispatch");
        let error = relative_error(&gpu, &absorbed_reference(&case));
        println!(
            "P627_MLA_G1 split glm seq={seq_len} splits={} rel={error:.3e}",
            case.shape.split_count()
        );
        assert!(error <= REL_BAR, "seq {seq_len}: rel {error:e} > {REL_BAR:e}");
    }
}

#[test]
#[ignore = "needs a Metal device"]
fn split_and_single_routes_agree() {
    let kernel = MetalMlaDecodeAbsorbed::new().expect("Metal MLA decode kernel");
    let case = Case::new(glm_shape(2000), 13, 1.0);
    let single = kernel
        .run_splits(&case.shape, &case.inputs(), 1)
        .expect("single");
    let split = kernel
        .run_splits(&case.shape, &case.inputs(), 8)
        .expect("split");
    let reference: Vec<f64> = single.iter().map(|&x| f64::from(x)).collect();
    let error = relative_error(&split, &reference);
    println!("P627_MLA_G1 split-vs-single glm seq=2000 rel={error:.3e}");
    assert!(error <= REL_BAR, "rel {error:e}");
}

#[test]
#[ignore = "needs a Metal device"]
fn malformed_split_counts_are_refused() {
    let kernel = MetalMlaDecodeAbsorbed::new().expect("Metal MLA decode kernel");
    let case = Case::new(small_shape(5, 16), 3, 1.0);
    for n_splits in [0, MLA_DECODE_MAX_SPLITS + 1, 4] {
        // 5 keys over 4 splits of 2 leaves the last split empty.
        let result = kernel.run_splits(&case.shape, &case.inputs(), n_splits);
        assert!(result.is_err(), "n_splits {n_splits} accepted");
    }
}

/// Issue 1384: the f16 cache arm against the references fed the f16-ROUNDED
/// cache (the f32-arithmetic bar), plus a fidelity row against the
/// unrounded cache for the real-capture parity owner.
#[cfg(feature = "mla_metal_f16_cache")]
#[test]
#[ignore = "needs a Metal device"]
fn f16_cache_matches_references_on_the_rounded_cache() {
    use riir_infer_gpu::MlaCacheElement;
    let kernel =
        MetalMlaDecodeAbsorbed::new_with_cache(MlaCacheElement::F16).expect("Metal MLA decode kernel");
    let check = |case: Case, reference: fn(&Case) -> Vec<f64>, label: String| {
        let gpu = kernel.run(&case.shape, &case.inputs()).expect("f16 run");
        let fidelity = relative_error(&gpu, &reference(&case));
        let mut rounded = case;
        rounded.latent_cache = MlaCacheElement::F16.round_trip(&rounded.latent_cache);
        rounded.rope_cache = MlaCacheElement::F16.round_trip(&rounded.rope_cache);
        let error = relative_error(&gpu, &reference(&rounded));
        println!("P627_MLA_G1 f16 {label} rel={error:.3e} fidelity_vs_f32_cache={fidelity:.3e}");
        assert!(error < REL_BAR, "{label}: rel {error:e}");
        assert!(fidelity < 1e-2, "{label}: fidelity {fidelity:e}");
    };
    for (seq_len, rope_dim) in [(1, 16), (100, 16), (513, 0)] {
        check(
            Case::new(small_shape(seq_len, rope_dim), 21, 1.0),
            reconstruct_reference,
            format!("small seq={seq_len} rope={rope_dim}"),
        );
    }
    for seq_len in [513, 4096, 65_536] {
        check(Case::new(glm_shape(seq_len), 23, 1.0), absorbed_reference, format!("glm seq={seq_len}"));
    }
}
