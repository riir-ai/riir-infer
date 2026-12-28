//! Plan 627 / Issue 1385 — G1 of the glm5 MoE dispatch kernels
//! (`MetalMoeDispatch::forward` decode, `forward_grouped` prefill) against an f64 reference written from the seat's
//! formula (katgpt-transformer `moe_forward_token`, glm5 posture):
//! sigmoid router, selection-only bias, top-k, `/ (Σ + 1e-20)`, routed
//! scaling, clamped SwiGLU, plus the shared expert.
//!
//! Routing is checked on its own: the kernel's expert set must equal the
//! reference set exactly. Every fixture asserts a gap between the k-th and
//! (k+1)-th selection keys, so f32 vs f64 rounding cannot flip a choice.
//! The grouped path must also match the decode path within 1e-5 relative
//! per token with the identical routing table (slice B's pre-registered
//! parity bar).
//!
//! ```sh
//! CARGO_TARGET_DIR=/tmp/p1385-target cargo test -p riir-infer-gpu --release \
//!   --features moe_metal_dispatch --test plan627_moe_dispatch_metal_g1 \
//!   -- --include-ignored --nocapture
//! ```

#![cfg(all(feature = "moe_metal_dispatch", target_os = "macos"))]

use riir_infer_gpu::{
    MetalMoeDispatch, MoeDispatchShape, MoeDispatchWeights, MoeGroupedTile, MoeWeightElement,
};

const REL_BAR: f64 = 1e-4;
const KEY_GAP: f64 = 1e-3;
const GROUPED_VS_DECODE_BAR: f64 = 1e-5;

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
    shape: MoeDispatchShape,
    router: Vec<f32>,
    bias: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    shared_gate: Vec<f32>,
    shared_up: Vec<f32>,
    shared_down: Vec<f32>,
}

impl Case {
    /// `weight_amp` scales the expert matrices: large values drive the
    /// SwiGLU pre-activations past the clamp.
    fn new(shape: MoeDispatchShape, seed: u64, bias_amp: f32, weight_amp: f32) -> Self {
        let d = shape.hidden;
        let inv = 1.0 / (d as f32).sqrt();
        let expert = shape.n_experts * shape.inter * d;
        let shared = shape.shared_inter * d;
        Self {
            shape,
            router: fill(shape.n_experts * d, seed, 4.0 * inv),
            bias: fill(shape.n_experts, seed + 1, bias_amp),
            gate: fill(expert, seed + 2, weight_amp * inv),
            up: fill(expert, seed + 3, weight_amp * inv),
            down: fill(expert, seed + 4, 1.0 / (shape.inter as f32).sqrt()),
            shared_gate: fill(shared, seed + 5, weight_amp * inv),
            shared_up: fill(shared, seed + 6, weight_amp * inv),
            shared_down: fill(shape.hidden * shape.shared_inter, seed + 7, 1.0 / (shape.shared_inter.max(1) as f32).sqrt()),
        }
    }

    fn weights(&self) -> MoeDispatchWeights<'_> {
        MoeDispatchWeights {
            router: &self.router,
            bias: &self.bias,
            gate: &self.gate,
            up: &self.up,
            down: &self.down,
            shared_gate: &self.shared_gate,
            shared_up: &self.shared_up,
            shared_down: &self.shared_down,
        }
    }

    /// A twin whose expert weights are the storage-element rounding the
    /// `element` kernels actually read; the router and bias stay f32 in
    /// every posture, so the routing reference is untouched.
    #[cfg(feature = "moe_metal_bf16")]
    fn rounded_with(&self, element: MoeWeightElement) -> Self {
        let round = |values: &Vec<f32>| element.round_trip(values);
        Self {
            shape: self.shape,
            router: self.router.clone(),
            bias: self.bias.clone(),
            gate: round(&self.gate),
            up: round(&self.up),
            down: round(&self.down),
            shared_gate: round(&self.shared_gate),
            shared_up: round(&self.shared_up),
            shared_down: round(&self.shared_down),
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum()
}

fn swiglu(gate: f64, up: f64, limit: f64) -> f64 {
    let g = gate.min(limit);
    let u = up.clamp(-limit, limit);
    g / (1.0 + (-g).exp()) * u
}

/// One expert's `D · swiglu(G·x, U·x)` in f64.
fn expert(gate: &[f32], up: &[f32], down: &[f32], inter: usize, x: &[f32], limit: f64) -> Vec<f64> {
    let d = x.len();
    let act: Vec<f64> = (0..inter)
        .map(|i| {
            swiglu(
                dot(&gate[i * d..(i + 1) * d], x),
                dot(&up[i * d..(i + 1) * d], x),
                limit,
            )
        })
        .collect();
    (0..d)
        .map(|row| {
            down[row * inter..(row + 1) * inter]
                .iter()
                .zip(&act)
                .map(|(&w, &a)| f64::from(w) * a)
                .sum()
        })
        .collect()
}

/// The reference output and its chosen expert set (sorted) for one token.
fn reference(case: &Case, x: &[f32]) -> (Vec<f64>, Vec<u32>) {
    let s = case.shape;
    let d = s.hidden;
    let scores: Vec<f64> = (0..s.n_experts)
        .map(|e| 1.0 / (1.0 + (-dot(&case.router[e * d..(e + 1) * d], x)).exp()))
        .collect();
    let mut order: Vec<usize> = (0..s.n_experts).collect();
    let key = |e: usize| scores[e] + f64::from(case.bias[e]);
    order.sort_by(|&a, &b| key(b).total_cmp(&key(a)).then(a.cmp(&b)));
    if s.top_k < s.n_experts {
        let gap = key(order[s.top_k - 1]) - key(order[s.top_k]);
        assert!(gap > KEY_GAP, "fixture has a near-tie at rank {}: gap {gap:e}", s.top_k);
    }
    let chosen = &order[..s.top_k];
    let total: f64 = chosen.iter().map(|&e| scores[e]).sum();
    let limit = f64::from(s.swiglu_limit);
    let mut out = vec![0.0f64; d];
    for &e in chosen {
        let weight = scores[e] / (total + 1e-20) * f64::from(s.routed_scaling);
        let span = s.inter * d;
        let y = expert(
            &case.gate[e * span..(e + 1) * span],
            &case.up[e * span..(e + 1) * span],
            &case.down[e * span..(e + 1) * span],
            s.inter,
            x,
            limit,
        );
        for (o, v) in out.iter_mut().zip(y) {
            *o += weight * v;
        }
    }
    if s.shared_inter > 0 {
        let y = expert(&case.shared_gate, &case.shared_up, &case.shared_down, s.shared_inter, x, limit);
        for (o, v) in out.iter_mut().zip(y) {
            *o += v;
        }
    }
    let mut set: Vec<u32> = chosen.iter().map(|&e| e as u32).collect();
    set.sort_unstable();
    (out, set)
}

fn relative_error(gpu: &[f32], reference: &[f64]) -> f64 {
    let max_ref = reference.iter().fold(0.0f64, |m, r| m.max(r.abs()));
    let max_diff = gpu
        .iter()
        .zip(reference)
        .fold(0.0f64, |m, (&g, &r)| m.max((f64::from(g) - r).abs()));
    assert!(max_ref > 0.0, "degenerate reference");
    max_diff / max_ref
}

fn glm_constants(hidden: usize, inter: usize, shared_inter: usize, n_experts: usize, top_k: usize) -> MoeDispatchShape {
    MoeDispatchShape {
        hidden,
        inter,
        shared_inter,
        n_experts,
        top_k,
        routed_scaling: 2.5,
        swiglu_limit: 10.0,
    }
}

fn relative_gap(a: &[f32], b: &[f32]) -> f64 {
    let wide: Vec<f64> = b.iter().map(|&v| f64::from(v)).collect();
    relative_error(a, &wide)
}

/// Runs `n_tokens` tokens through both paths and checks output and routing
/// per token: each against the f64 reference, and grouped against decode.
fn check(kernel: &MetalMoeDispatch, case: &Case, n_tokens: usize, seed: u64, label: &str) {
    let s = case.shape;
    let x = fill(n_tokens * s.hidden, seed, 1.0);
    let weights = kernel.upload_weights(&s, &case.weights()).expect("upload");
    let (gpu, routing) = kernel.forward(&weights, &x, n_tokens).expect("forward");
    let (grouped, grouped_routing) =
        kernel.forward_grouped(&weights, &x, n_tokens).expect("forward_grouped");
    assert_eq!(routing, grouped_routing, "{label}: grouped routing table");
    let mut worst_gap = 0.0f64;
    for token in 0..n_tokens {
        let span = token * s.hidden..(token + 1) * s.hidden;
        let gap = relative_gap(&grouped[span.clone()], &gpu[span]);
        assert!(gap <= GROUPED_VS_DECODE_BAR, "{label} token {token}: grouped vs decode {gap:e}");
        worst_gap = worst_gap.max(gap);
    }
    println!("P627_MOE_G1 {label} grouped-vs-decode max_rel={worst_gap:.3e}");
    for token in 0..n_tokens {
        let xt = &x[token * s.hidden..(token + 1) * s.hidden];
        let (expected, expected_set) = reference(case, xt);
        let mut set: Vec<u32> = routing[token * s.top_k..(token + 1) * s.top_k]
            .iter()
            .map(|route| route.expert)
            .collect();
        set.sort_unstable();
        assert_eq!(set, expected_set, "{label} token {token}: routed set");
        let span = token * s.hidden..(token + 1) * s.hidden;
        let error = relative_error(&gpu[span.clone()], &expected);
        let grouped_error = relative_error(&grouped[span], &expected);
        if token < 4 || token + 1 == n_tokens {
            println!("P627_MOE_G1 {label} token={token} rel={error:.3e} grouped_rel={grouped_error:.3e}");
        }
        assert!(error < REL_BAR, "{label} token {token}: rel {error:e}");
        assert!(grouped_error < REL_BAR, "{label} token {token}: grouped rel {grouped_error:e}");
    }
}

#[test]
#[ignore = "needs a Metal device"]
fn matches_reference_on_small_shapes() {
    let kernel = MetalMoeDispatch::new().expect("Metal MoE dispatch");
    // Bias-driven selection (spacing ≫ the sigmoid range) with and without a
    // shared expert, a score-driven selection (no bias), and a clamp-heavy
    // case (weight amplitude 40 pushes pre-activations past ±10).
    let cases = [
        ("bias-driven", glm_constants(64, 32, 32, 16, 4), 20.0, 1.0),
        ("no-shared", glm_constants(64, 32, 0, 16, 4), 20.0, 1.0),
        ("score-driven", glm_constants(96, 40, 24, 12, 3), 0.0, 1.0),
        ("clamped", glm_constants(64, 32, 32, 16, 4), 20.0, 40.0),
    ];
    // Seeds are fixed, so each fixture's near-tie guard passes for good or
    // names the case (score-driven seed 7 was retired for a 6.5e-4 rank-3 gap).
    for (index, (label, shape, bias_amp, weight_amp)) in cases.into_iter().enumerate() {
        let seed = if label == "score-driven" { 211 } else { 31 + index as u64 };
        let case = Case::new(shape, seed, bias_amp, weight_amp);
        check(&kernel, &case, 3, seed + 10, label);
    }
}

#[test]
#[ignore = "needs a Metal device"]
fn routes_288_experts_top_8() {
    let kernel = MetalMoeDispatch::new().expect("Metal MoE dispatch");
    let case = Case::new(glm_constants(256, 64, 64, 288, 8), 51, 20.0, 1.0);
    check(&kernel, &case, 4, 61, "288x8");
}

#[test]
#[ignore = "needs a Metal device"]
fn matches_reference_at_glm_hidden_and_intermediate() {
    let kernel = MetalMoeDispatch::new().expect("Metal MoE dispatch");
    // glm5 hidden 4096 / intermediate 2048 / shared 2048, top-8 over 10
    // experts (the full 288 would be a 29 GB f32 fixture; a token reads only
    // its 8 + 1 experts either way).
    let case = Case::new(glm_constants(4096, 2048, 2048, 10, 8), 71, 20.0, 1.0);
    check(&kernel, &case, 1, 81, "glm-dims");
}

#[test]
#[ignore = "needs a Metal device"]
fn grouped_chunk_spans_multiple_tiles() {
    let kernel = MetalMoeDispatch::new().expect("Metal MoE dispatch");
    // 96 tokens × top-4 over 16 experts ≈ 24 pairs per expert, so some
    // groups span two 32-row tiles; the shared group spans three. Dims not
    // divisible by the 32 tile edges exercise the padded loads and masked
    // stores; a no-shared variant drops the shared group.
    let cases = [
        ("chunk-odd-dims", glm_constants(80, 40, 24, 16, 4)),
        ("chunk-no-shared", glm_constants(64, 48, 0, 16, 4)),
        ("chunk-skewed", glm_constants(64, 32, 32, 6, 5)),
    ];
    for (index, (label, shape)) in cases.into_iter().enumerate() {
        let seed = 301 + index as u64 * 7;
        let case = Case::new(shape, seed, 20.0, 1.0);
        check(&kernel, &case, 96, seed + 1, label);
    }
}

#[test]
#[ignore = "needs a Metal device"]
fn grouped_matches_at_glm_dims_over_a_chunk() {
    let kernel = MetalMoeDispatch::new().expect("Metal MoE dispatch");
    // 40 tokens × top-8 over 10 experts: every routed group holds ~32 pairs
    // at the full glm5 hidden / intermediate.
    let case = Case::new(glm_constants(4096, 2048, 2048, 10, 8), 71, 0.0, 1.0);
    check(&kernel, &case, 40, 83, "glm-dims-chunk");
}

#[test]
#[ignore = "needs a Metal device"]
fn grouped_is_bitwise_deterministic() {
    let kernel = MetalMoeDispatch::new().expect("Metal MoE dispatch");
    // The pair list is built with atomics, so its in-group order varies run
    // to run; each output row must not.
    let case = Case::new(glm_constants(256, 64, 64, 32, 8), 91, 20.0, 1.0);
    let weights = kernel.upload_weights(&case.shape, &case.weights()).expect("upload");
    let x = fill(64 * case.shape.hidden, 95, 1.0);
    let (first, _) = kernel.forward_grouped(&weights, &x, 64).expect("first");
    for _ in 0..4 {
        let (again, _) = kernel.forward_grouped(&weights, &x, 64).expect("again");
        assert!(first.iter().zip(&again).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}

#[test]
#[ignore = "needs a Metal device"]
fn is_bitwise_deterministic() {
    let kernel = MetalMoeDispatch::new().expect("Metal MoE dispatch");
    let case = Case::new(glm_constants(256, 64, 64, 32, 8), 91, 20.0, 1.0);
    let weights = kernel.upload_weights(&case.shape, &case.weights()).expect("upload");
    let x = fill(2 * case.shape.hidden, 93, 1.0);
    let (first, _) = kernel.forward(&weights, &x, 2).expect("first");
    let (second, _) = kernel.forward(&weights, &x, 2).expect("second");
    assert!(first.iter().zip(&second).all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[test]
#[ignore = "needs a Metal device"]
fn malformed_calls_are_refused() {
    let kernel = MetalMoeDispatch::new().expect("Metal MoE dispatch");
    let case = Case::new(glm_constants(64, 32, 32, 16, 4), 3, 20.0, 1.0);

    let mut too_many = case.shape;
    too_many.top_k = 17;
    assert!(kernel.upload_weights(&too_many, &case.weights()).is_err());

    let mut over_k = case.shape;
    over_k.top_k = case.shape.n_experts + 1;
    assert!(kernel.upload_weights(&over_k, &case.weights()).is_err());

    let mut short = case.weights();
    short.down = &case.down[..case.down.len() - 1];
    let error = kernel.upload_weights(&case.shape, &short).expect_err("short down");
    assert!(error.contains("down"), "{error}");

    assert!(
        MetalMoeDispatch::new_with_device_for(0, MoeWeightElement::F32, MoeGroupedTile::M32)
            .is_err()
    );

    let weights = kernel.upload_weights(&case.shape, &case.weights()).expect("upload");
    assert!(kernel.forward(&weights, &[0.0; 63], 1).is_err());
    assert!(kernel.forward(&weights, &[], 0).is_err());
    assert!(kernel.forward_grouped(&weights, &[0.0; 63], 1).is_err());
    assert!(kernel.forward_grouped(&weights, &[], 0).is_err());
}

#[test]
#[ignore = "needs a Metal device"]
#[cfg(feature = "moe_metal_bf16")]
fn matches_reference_with_bf16_weights() {
    let kernel = MetalMoeDispatch::new_with_weight_element(MoeWeightElement::Bf16)
        .expect("bf16 Metal MoE dispatch");
    assert_eq!(kernel.weight_element(), MoeWeightElement::Bf16);
    // bf16's ~2^-9 per-weight rounding averages down over the dot length,
    // so the cases run at (near) glm5 dims where the pre-registered 1e-4
    // bar holds; the reference reads the same rounded weights the kernels
    // upload (a second round trip is a no-op).
    let cases = [
        ("bf16-glm-dims", glm_constants(4096, 2048, 2048, 10, 8), 1usize, 111),
        ("bf16-chunk", glm_constants(1024, 256, 256, 16, 4), 48, 113),
    ];
    for (label, shape, tokens, seed) in cases {
        let case = Case::new(shape, seed, 20.0, 1.0);
        let rounded = case.rounded_with(MoeWeightElement::Bf16);
        check(&kernel, &rounded, tokens, seed + 1, label);
    }

    // The routing table depends only on the f32 router and bias, so the
    // bf16 instance must reproduce the f32 instance's table exactly.
    let f32_kernel = MetalMoeDispatch::new().expect("f32 Metal MoE dispatch");
    let case = Case::new(glm_constants(1024, 256, 256, 16, 4), 113, 20.0, 1.0);
    let weights = kernel.upload_weights(&case.shape, &case.weights()).expect("upload");
    let x = fill(4 * case.shape.hidden, 115, 1.0);
    let (_, routing) = kernel.forward(&weights, &x, 4).expect("bf16 forward");
    let weights = f32_kernel.upload_weights(&case.shape, &case.weights()).expect("upload");
    let (_, f32_routing) = f32_kernel.forward(&weights, &x, 4).expect("f32 forward");
    assert_eq!(routing, f32_routing, "routing table across weight elements");
}

#[test]
#[ignore = "needs a Metal device"]
#[cfg(feature = "moe_metal_bf16")]
fn bf16_paths_are_bitwise_deterministic() {
    let kernel = MetalMoeDispatch::new_with_weight_element(MoeWeightElement::Bf16)
        .expect("bf16 Metal MoE dispatch");
    let case = Case::new(glm_constants(1024, 256, 256, 16, 4), 117, 20.0, 1.0);
    let weights = kernel.upload_weights(&case.shape, &case.weights()).expect("upload");
    let x = fill(32 * case.shape.hidden, 119, 1.0);
    let (first, _) = kernel.forward(&weights, &x, 32).expect("first");
    let (grouped, _) = kernel.forward_grouped(&weights, &x, 32).expect("grouped");
    for _ in 0..3 {
        let (again, _) = kernel.forward(&weights, &x, 32).expect("again");
        assert!(first.iter().zip(&again).all(|(a, b)| a.to_bits() == b.to_bits()));
        let (again, _) = kernel.forward_grouped(&weights, &x, 32).expect("again");
        assert!(grouped.iter().zip(&again).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}

#[test]
#[ignore = "needs a Metal device"]
fn wide_tiles_match_narrow() {
    let narrow = MetalMoeDispatch::new_with_grouped_tile(MoeGroupedTile::M32)
        .expect("32-row Metal MoE dispatch");
    let wide = MetalMoeDispatch::new_with_grouped_tile(MoeGroupedTile::M64)
        .expect("64-row Metal MoE dispatch");
    assert_eq!(wide.grouped_tile(), MoeGroupedTile::M64);
    assert_eq!(wide.grouped_tile().rows(), 64);

    // The chunk fixtures at both tiles: groups span multiple 64-row tiles
    // and the padded loads and masked stores stay exercised (dims not
    // divisible by either tile edge).
    let case = Case::new(glm_constants(256, 64, 64, 32, 8), 121, 20.0, 1.0);
    check(&wide, &case, 96, 131, "wide-tiles");
    let skewed = Case::new(glm_constants(80, 40, 24, 16, 4), 133, 20.0, 1.0);
    check(&wide, &skewed, 96, 135, "wide-tiles-odd-dims");

    // Same weights, same tokens: the 64-row tile is a scheduling change,
    // so every output element must be bit-identical to the 32-row run.
    let x = fill(96 * case.shape.hidden, 137, 1.0);
    let weights = narrow.upload_weights(&case.shape, &case.weights()).expect("upload");
    let (narrow_out, narrow_routing) =
        narrow.forward_grouped(&weights, &x, 96).expect("narrow grouped");
    let weights = wide.upload_weights(&case.shape, &case.weights()).expect("upload");
    let (wide_out, wide_routing) = wide.forward_grouped(&weights, &x, 96).expect("wide grouped");
    assert_eq!(narrow_routing, wide_routing, "routing table across tiles");
    assert!(
        narrow_out.iter().zip(&wide_out).all(|(a, b)| a.to_bits() == b.to_bits()),
        "64-row tiles moved an output bit"
    );
}
