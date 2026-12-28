//! Plan 627 — G1 of the absorbed MLA causal chunk-prefill kernel
//! (`MetalMlaPrefillAbsorbed`) on synthetic tensors.
//!
//! Three checks:
//! - an f64 RECONSTRUCT reference (per key `k_j = W_UK·c_j`, `v_j = W_UV·c_j`,
//!   causal per query), independent of the absorption, on small shapes with
//!   and without rope, across key-tile boundaries and after a prefix;
//! - an f64 ABSORBED reference (the `mla_forward_chunk_absorbed` stage-2
//!   algebra) at the GLM-5.3 geometry;
//! - every prefill row against the landed decode kernel run at that row's
//!   causal length, which pins the causal mask and the online softmax to the
//!   split-K decode path.
//!
//! The bar is the relative error `max|gpu − ref| / max|ref|` over each
//! case's whole output.
//!
//! ```sh
//! CARGO_TARGET_DIR=/tmp/p627p-target cargo test -p riir-infer-gpu --release \
//!   --features mla_metal_prefill,mla_metal_decode \
//!   --test plan627_mla_prefill_metal_g1 -- --include-ignored --nocapture
//! ```

#![cfg(all(
    feature = "mla_metal_prefill",
    feature = "mla_metal_decode",
    target_os = "macos"
))]

use riir_infer_gpu::{
    MLA_PREFILL_HEAD_GROUP, MLA_PREFILL_MAX_LATENT_DIM, MetalMlaDecodeAbsorbed,
    MetalMlaPrefillAbsorbed, MlaDecodeInputs, MlaDecodeShape, MlaPrefillInputs, MlaPrefillShape,
};

/// f32 kernel vs f64 reference over ≤ 4096-term reductions.
const REL_BAR: f64 = 1e-4;
/// Prefill vs decode kernel: both f32, different reduction orders.
const KERNEL_BAR: f64 = 1e-5;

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
    shape: MlaPrefillShape,
    q_content: Vec<f32>,
    q_rope: Vec<f32>,
    w_uk: Vec<f32>,
    w_uv: Vec<f32>,
    latent_cache: Vec<f32>,
    rope_cache: Vec<f32>,
}

impl Case {
    fn new(shape: MlaPrefillShape, seed: u64, latent_amp: f32) -> Self {
        let rows = shape.n_queries * shape.n_heads;
        let weight_amp = 1.0 / (shape.latent_dim as f32).sqrt();
        Self {
            shape,
            q_content: fill(rows * shape.head_dim, seed, 1.0),
            q_rope: fill(rows * shape.rope_dim, seed + 1, 1.0),
            w_uk: fill(shape.n_heads * shape.head_dim * shape.latent_dim, seed + 2, weight_amp),
            w_uv: fill(shape.n_heads * shape.value_dim * shape.latent_dim, seed + 3, weight_amp),
            latent_cache: fill(shape.cache_len() * shape.latent_dim, seed + 4, latent_amp),
            rope_cache: fill(shape.cache_len() * shape.rope_dim, seed + 5, 1.0),
        }
    }

    fn inputs(&self) -> MlaPrefillInputs<'_> {
        MlaPrefillInputs {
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

/// Per-key up-projection form, causal per query.
fn reconstruct_reference(case: &Case) -> Vec<f64> {
    let s = case.shape;
    let d_c = s.latent_dim;
    let mut out = vec![0.0f64; s.n_queries * s.n_heads * s.value_dim];
    for query in 0..s.n_queries {
        let causal_len = s.prefix_len + query + 1;
        for head in 0..s.n_heads {
            let row = query * s.n_heads + head;
            let q_c = &case.q_content[row * s.head_dim..(row + 1) * s.head_dim];
            let q_r = &case.q_rope[row * s.rope_dim..(row + 1) * s.rope_dim];
            let w_uk = &case.w_uk[head * s.head_dim * d_c..][..s.head_dim * d_c];
            let w_uv = &case.w_uv[head * s.value_dim * d_c..][..s.value_dim * d_c];
            let mut scores = Vec::with_capacity(causal_len);
            let mut values = Vec::with_capacity(causal_len);
            for j in 0..causal_len {
                let c = &case.latent_cache[j * d_c..(j + 1) * d_c];
                let k_r = &case.rope_cache[j * s.rope_dim..(j + 1) * s.rope_dim];
                let content: f64 = (0..s.head_dim)
                    .map(|i| f64::from(q_c[i]) * dot(&w_uk[i * d_c..(i + 1) * d_c], c))
                    .sum();
                scores.push((content + dot(q_r, k_r)) * f64::from(s.scale()));
                values.push(
                    (0..s.value_dim)
                        .map(|v| dot(&w_uv[v * d_c..(v + 1) * d_c], c))
                        .collect::<Vec<f64>>(),
                );
            }
            softmax_in_place(&mut scores);
            let head_out = &mut out[row * s.value_dim..(row + 1) * s.value_dim];
            for (weight, value) in scores.iter().zip(&values) {
                for (o, v) in head_out.iter_mut().zip(value) {
                    *o += weight * v;
                }
            }
        }
    }
    out
}

/// `mla_forward_chunk_absorbed` stage-2 algebra, causal per query.
fn absorbed_reference(case: &Case) -> Vec<f64> {
    let s = case.shape;
    let d_c = s.latent_dim;
    let mut out = vec![0.0f64; s.n_queries * s.n_heads * s.value_dim];
    for query in 0..s.n_queries {
        let causal_len = s.prefix_len + query + 1;
        for head in 0..s.n_heads {
            let row = query * s.n_heads + head;
            let q_c = &case.q_content[row * s.head_dim..(row + 1) * s.head_dim];
            let q_r = &case.q_rope[row * s.rope_dim..(row + 1) * s.rope_dim];
            let w_uk = &case.w_uk[head * s.head_dim * d_c..][..s.head_dim * d_c];
            let w_uv = &case.w_uv[head * s.value_dim * d_c..][..s.value_dim * d_c];
            let mut q_abs = vec![0.0f64; d_c];
            for (i, &q) in q_c.iter().enumerate() {
                for (acc, &w) in q_abs.iter_mut().zip(&w_uk[i * d_c..(i + 1) * d_c]) {
                    *acc += f64::from(q) * f64::from(w);
                }
            }
            let mut scores: Vec<f64> = (0..causal_len)
                .map(|j| {
                    let c = &case.latent_cache[j * d_c..(j + 1) * d_c];
                    let k_r = &case.rope_cache[j * s.rope_dim..(j + 1) * s.rope_dim];
                    let content: f64 = q_abs.iter().zip(c).map(|(&a, &x)| a * f64::from(x)).sum();
                    (content + dot(q_r, k_r)) * f64::from(s.scale())
                })
                .collect();
            softmax_in_place(&mut scores);
            let mut latent = vec![0.0f64; d_c];
            for (j, &weight) in scores.iter().enumerate() {
                let c = &case.latent_cache[j * d_c..(j + 1) * d_c];
                for (acc, &x) in latent.iter_mut().zip(c) {
                    *acc += weight * f64::from(x);
                }
            }
            for v in 0..s.value_dim {
                let w_row = &w_uv[v * d_c..(v + 1) * d_c];
                out[row * s.value_dim + v] =
                    w_row.iter().zip(&latent).map(|(&w, &l)| f64::from(w) * l).sum();
            }
        }
    }
    out
}

fn relative_error(gpu: &[f32], reference: &[f64]) -> f64 {
    assert_eq!(gpu.len(), reference.len());
    let max_ref = reference.iter().fold(0.0f64, |m, r| m.max(r.abs()));
    let max_diff = gpu
        .iter()
        .zip(reference)
        .fold(0.0f64, |m, (&g, &r)| m.max((f64::from(g) - r).abs()));
    assert!(max_ref > 0.0, "degenerate reference");
    max_diff / max_ref
}

fn small_shape(n_queries: usize, prefix_len: usize, rope_dim: usize) -> MlaPrefillShape {
    MlaPrefillShape {
        n_heads: 8,
        head_dim: 32,
        latent_dim: 64,
        rope_dim,
        value_dim: 24,
        n_queries,
        prefix_len,
    }
}

fn glm_shape(n_queries: usize, prefix_len: usize) -> MlaPrefillShape {
    MlaPrefillShape {
        n_heads: 64,
        head_dim: 256,
        latent_dim: 512,
        rope_dim: 0,
        value_dim: 256,
        n_queries,
        prefix_len,
    }
}

#[test]
fn references_agree() {
    for (n_queries, prefix_len, rope_dim) in [(1, 0, 16), (4, 9, 0), (6, 30, 16)] {
        let case = Case::new(small_shape(n_queries, prefix_len, rope_dim), 7, 1.0);
        let reconstruct = reconstruct_reference(&case);
        let absorbed = absorbed_reference(&case);
        let error = relative_error(
            &absorbed.iter().map(|&x| x as f32).collect::<Vec<_>>(),
            &reconstruct,
        );
        assert!(error < 1e-6, "queries {n_queries} prefix {prefix_len}: {error:e}");
    }
}

#[test]
#[ignore = "needs a Metal device"]
fn kernel_matches_reconstruct_reference_on_small_shapes() {
    let kernel = MetalMlaPrefillAbsorbed::new().expect("Metal MLA prefill kernel");
    // Fresh chunks, chunks after a prefix, chunks crossing 64-key tiles, a
    // nope config, and a peaked softmax (latent amplitude 8).
    for (n_queries, prefix_len, rope_dim, amp) in [
        (1, 0, 16, 1.0),
        (5, 0, 16, 1.0),
        (7, 3, 0, 1.0),
        (70, 0, 16, 1.0),
        (40, 200, 16, 1.0),
        (33, 95, 16, 8.0),
    ] {
        let case = Case::new(small_shape(n_queries, prefix_len, rope_dim), 11, amp);
        let gpu = kernel.run(&case.shape, &case.inputs()).expect("prefill run");
        let error = relative_error(&gpu, &reconstruct_reference(&case));
        println!(
            "P627_MLA_PREFILL_G1 small queries={n_queries} prefix={prefix_len} rope={rope_dim} amp={amp} rel={error:.3e}"
        );
        assert!(error < REL_BAR, "rel {error:e}");
    }
}

#[test]
#[ignore = "needs a Metal device"]
fn kernel_matches_absorbed_reference_at_glm_geometry() {
    let kernel = MetalMlaPrefillAbsorbed::new().expect("Metal MLA prefill kernel");
    for (n_queries, prefix_len) in [(1, 0), (16, 0), (8, 1000), (4, 4092)] {
        let case = Case::new(glm_shape(n_queries, prefix_len), 13, 1.0);
        let gpu = kernel.run(&case.shape, &case.inputs()).expect("prefill run");
        let error = relative_error(&gpu, &absorbed_reference(&case));
        println!("P627_MLA_PREFILL_G1 glm queries={n_queries} prefix={prefix_len} rel={error:.3e}");
        assert!(error < REL_BAR, "rel {error:e}");
    }
}

#[test]
#[ignore = "needs a Metal device"]
fn rows_match_the_decode_kernel_at_their_causal_length() {
    let prefill = MetalMlaPrefillAbsorbed::new().expect("Metal MLA prefill kernel");
    let decode = MetalMlaDecodeAbsorbed::new().expect("Metal MLA decode kernel");
    let case = Case::new(glm_shape(6, 2045), 17, 1.0);
    let s = case.shape;
    let gpu = prefill.run(&s, &case.inputs()).expect("prefill run");
    let row_len = s.n_heads * s.value_dim;
    for query in 0..s.n_queries {
        let seq_len = s.prefix_len + query + 1;
        let decode_shape = MlaDecodeShape {
            n_heads: s.n_heads,
            head_dim: s.head_dim,
            latent_dim: s.latent_dim,
            rope_dim: s.rope_dim,
            value_dim: s.value_dim,
            seq_len,
        };
        let q_rows = s.n_heads * s.head_dim;
        let inputs = MlaDecodeInputs {
            q_content: &case.q_content[query * q_rows..(query + 1) * q_rows],
            q_rope: &[],
            w_uk: &case.w_uk,
            w_uv: &case.w_uv,
            latent_cache: &case.latent_cache[..seq_len * s.latent_dim],
            rope_cache: &[],
        };
        let reference: Vec<f64> = decode
            .run(&decode_shape, &inputs)
            .expect("decode run")
            .iter()
            .map(|&x| f64::from(x))
            .collect();
        let error = relative_error(&gpu[query * row_len..(query + 1) * row_len], &reference);
        println!("P627_MLA_PREFILL_G1 vs-decode query={query} seq={seq_len} rel={error:.3e}");
        assert!(error < KERNEL_BAR, "query {query}: rel {error:e}");
    }
}

#[test]
#[ignore = "needs a Metal device"]
fn kernel_is_bitwise_deterministic() {
    let kernel = MetalMlaPrefillAbsorbed::new().expect("Metal MLA prefill kernel");
    let case = Case::new(glm_shape(8, 700), 19, 1.0);
    let first = kernel.run(&case.shape, &case.inputs()).expect("first run");
    let second = kernel.run(&case.shape, &case.inputs()).expect("second run");
    assert!(first.iter().zip(&second).all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[test]
#[ignore = "needs a Metal device"]
fn malformed_calls_are_refused() {
    let kernel = MetalMlaPrefillAbsorbed::new().expect("Metal MLA prefill kernel");
    let case = Case::new(small_shape(4, 6, 16), 3, 1.0);

    let mut too_wide = case.shape;
    too_wide.latent_dim = MLA_PREFILL_MAX_LATENT_DIM + 1;
    assert!(kernel.run(&too_wide, &case.inputs()).is_err());

    let mut empty = case.shape;
    empty.n_queries = 0;
    assert!(kernel.run(&empty, &case.inputs()).is_err());

    let mut ungrouped = case.shape;
    ungrouped.n_heads = MLA_PREFILL_HEAD_GROUP + 1;
    let error = kernel.run(&ungrouped, &case.inputs()).expect_err("ragged head group");
    assert!(error.contains("multiple"), "{error}");

    // A cache missing the chunk's own last row.
    let mut short = case.inputs();
    short.latent_cache = &case.latent_cache[..case.latent_cache.len() - case.shape.latent_dim];
    let error = kernel.run(&case.shape, &short).expect_err("short latent cache");
    assert!(error.contains("latent_cache"), "{error}");
}

/// Issue 1384: the f16 cache arm against the references fed the f16-ROUNDED
/// cache, plus a fidelity row against the unrounded cache.
#[cfg(feature = "mla_metal_f16_cache")]
#[test]
#[ignore = "needs a Metal device"]
fn f16_cache_matches_references_on_the_rounded_cache() {
    use riir_infer_gpu::MlaCacheElement;
    let kernel = MetalMlaPrefillAbsorbed::new_with_cache(MlaCacheElement::F16)
        .expect("Metal MLA prefill kernel");
    let check = |case: Case, reference: fn(&Case) -> Vec<f64>, label: String| {
        let gpu = kernel.run(&case.shape, &case.inputs()).expect("f16 run");
        let fidelity = relative_error(&gpu, &reference(&case));
        let mut rounded = case;
        rounded.latent_cache = MlaCacheElement::F16.round_trip(&rounded.latent_cache);
        rounded.rope_cache = MlaCacheElement::F16.round_trip(&rounded.rope_cache);
        let error = relative_error(&gpu, &reference(&rounded));
        println!("P627_MLA_PREFILL_G1 f16 {label} rel={error:.3e} fidelity_vs_f32_cache={fidelity:.3e}");
        assert!(error < REL_BAR, "{label}: rel {error:e}");
        assert!(fidelity < 1e-2, "{label}: fidelity {fidelity:e}");
    };
    for (n_queries, prefix_len, rope_dim) in [(5, 0, 16), (40, 200, 16), (7, 3, 0)] {
        check(
            Case::new(small_shape(n_queries, prefix_len, rope_dim), 25, 1.0),
            reconstruct_reference,
            format!("small queries={n_queries} prefix={prefix_len} rope={rope_dim}"),
        );
    }
    for (n_queries, prefix_len) in [(16, 0), (4, 4092)] {
        check(
            Case::new(glm_shape(n_queries, prefix_len), 27, 1.0),
            absorbed_reference,
            format!("glm queries={n_queries} prefix={prefix_len}"),
        );
    }
}
