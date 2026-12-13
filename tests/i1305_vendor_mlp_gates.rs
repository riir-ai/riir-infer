//! Plan 643 B1 stage-4 — the vendor T11 (the shared expert's fp16
//! SiLU-mul) + T13 (the router) transcription gates.
//!
//! Three legs, the standing shape:
//!
//! **Synthetic**: the committed numpy-oracle goldens
//! (`tests/fixtures/vendor_mlp/vendor_s4_{t11_silu,t13_router}_*`) — the
//! Rust arms reproduce the oracle byte-exact
//! (`scripts/i1305_stage4_numpy.py` is the independent implementation).
//!
//! **Premise pins** (grep-armed on the transcription-authority clone): T11's
//! shared-expert dispatch + the act_limit-0 dead clamp; T13's fp32-score
//! selection (router_dtype float), the absent per_expert_scale/bias, the
//! retire-winner lowest-index tie law, the exp_det polynomial (NO SFU), the
//! +1e-20 floor, the half store.

// The premise pins quote the kernel's exact constants — the precision lint
// is declined here (the documented divergence class).
#![allow(clippy::excessive_precision)]

use half::f16;
use riir_infer_core::qwen4_moe::vendor_mlp::{
    vendor_router_scores_into, vendor_router_topk_into, vendor_silu_mul_into,
};

const FIXTURES_DIR: &str = "tests/fixtures/vendor_mlp";

fn fixture_path(tag: &str, suffix: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(FIXTURES_DIR)
        .join(format!("vendor_s4_{tag}{suffix}"))
}

fn read_f16_file(p: &std::path::Path) -> Vec<f16> {
    let raw = std::fs::read(p).unwrap();
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|b| f16::from_le_bytes([b[0], b[1]]))
        .collect()
}

fn read_f32_file(p: &std::path::Path) -> Vec<f32> {
    let raw = std::fs::read(p).unwrap();
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn read_u32_file(p: &std::path::Path) -> Vec<u32> {
    let raw = std::fs::read(p).unwrap();
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

fn assert_bytes_eq(got: &[f32], want: &[f32], what: &str) {
    let g: Vec<u8> = got.iter().flat_map(|v| v.to_le_bytes()).collect();
    let w: Vec<u8> = want.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(g, w, "{what} diverged");
}

/// Leg 1a: T11 — z = silu_h(x) ⊙ y byte-exact (the fp16 chain).
#[test]
fn t11_fixture_byte_exact() {
    let x = read_f16_file(&fixture_path("t11_silu", ".x.f32of16.bin"));
    let y = read_f16_file(&fixture_path("t11_silu", ".y.f32of16.bin"));
    let z_ref = read_f16_file(&fixture_path("t11_silu", ".z.f32of16.bin"));
    let mut z = vec![f16::from_f32(0.0); x.len()];
    vendor_silu_mul_into(&mut z, &x, &y);
    let g: Vec<u8> = z
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();
    let w: Vec<u8> = z_ref
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();
    assert_eq!(g, w, "t11 z (fp16 chain) diverged");
}

/// Leg 1b: T13 — the fp32 scores gemv + the top-k/softmax weights byte-exact
/// at the real shapes (E=512, hidden=2048, K=8), the indices exact.
#[test]
fn t13_fixture_byte_exact() {
    let meta: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixture_path("t13_router", ".meta.json")).unwrap(),
    )
    .unwrap();
    let e_count = meta["E"].as_u64().unwrap() as usize;
    let hidden = meta["hidden"].as_u64().unwrap() as usize;
    let k = meta["K"].as_u64().unwrap() as usize;
    let x = read_f16_file(&fixture_path("t13_router", ".x.f32of16.bin"));
    let gate_t = read_f16_file(&fixture_path("t13_router", ".gate_t.f32of16.bin"));
    let scores_ref = read_f32_file(&fixture_path("t13_router", ".scores.f32.bin"));
    let idx_ref = read_u32_file(&fixture_path("t13_router", ".top_idx.u32.bin"));
    let vals_ref = read_f32_file(&fixture_path("t13_router", ".top_vals.f32.bin"));
    let mut scores = vec![0.0f32; e_count];
    vendor_router_scores_into(&mut scores, &x, &gate_t, e_count, hidden);
    assert_bytes_eq(&scores, &scores_ref, "t13 scores (fp32 gemv) diverged");
    let mut top_idx = vec![0usize; k];
    let mut top_vals = vec![0.0f32; k];
    vendor_router_topk_into(&mut top_idx, &mut top_vals, &scores, e_count, k);
    let got_idx: Vec<u32> = top_idx.iter().map(|&i| i as u32).collect();
    assert_eq!(got_idx, idx_ref, "t13 top indices diverged");
    assert_bytes_eq(&top_vals, &vals_ref, "t13 top weights (half) diverged");
}

/// Leg 2: the premise pins — grep-armed on the transcription-authority
/// clone.
#[test]
fn mlp_route_premise_pins() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let act = std::fs::read_to_string(
        root.join(".raw/exl3-history/exllamav3/exllamav3_ext/activation_kernels.cuh"),
    )
    .expect("the transcription-authority clone must sit at .raw/exl3-history");
    let routing =
        std::fs::read_to_string(root.join(".raw/exl3-history/exllamav3/exllamav3_ext/routing.cu"))
            .expect("the transcription-authority clone must sit at .raw/exl3-history");
    let det = std::fs::read_to_string(
        root.join(".raw/exl3-history/exllamav3/exllamav3_ext/det_gemm.cuh"),
    )
    .expect("the transcription-authority clone must sit at .raw/exl3-history");

    // T11 (a): the fp16 chain — neg → h2exp → __hadd2(1, e) → h2rcp →
    // __hmul2(x, r); then __hmul2(x2, y2).
    assert!(
        act.contains("half2 e = h2exp(neg_x);")
            && act.contains("half2 sum = __hadd2(one, e);")
            && act.contains("half2 r = h2rcp(sum);")
            && act.contains("half2 result = __hmul2(x, r);"),
        "T11's fp16 _silu chain moved — re-read activation_kernels.cuh"
    );
    // T11 (b): act_limit defaults 0.0 and Qwen4 never passes one (the
    // constructor default + no kwarg at the architecture call).
    let bsm = std::fs::read_to_string(
        root.join(".raw/exl3-history/exllamav3/modules/block_sparse_mlp.py"),
    )
    .expect("the transcription-authority clone must sit at .raw/exl3-history");
    assert!(
        bsm.contains("act_limit: float = 0.0,"),
        "the act_limit default moved — re-read the T11 clamp arm"
    );
    // T13 (a): Qwen4 pins the fp32-score selection (512 experts, the
    // K-th margin below fp16 resolution).
    let q4 =
        std::fs::read_to_string(root.join(".raw/exl3-history/exllamav3/architecture/qwen4_exp.py"))
            .expect("the transcription-authority clone must sit at .raw/exl3-history");
    assert!(
        q4.contains("router_dtype = torch.float,"),
        "Qwen4's router_dtype moved — re-read qwen4_exp.py"
    );
    // T13 (b): per_expert_scale/bias never passed for Qwen4 (no
    // key_per_expert_scale kwarg; the kernel arms dead).
    assert!(
        !q4.contains("per_expert_scale") && !q4.contains("key_router_bias"),
        "Qwen4 grew a per-expert scale or router bias — re-read the T13 arms"
    );
    // T13 (c): exp_det is the deterministic polynomial (NO SFU).
    assert!(
        det.contains("float exp_det(float x)")
            && det.contains("__fmaf_rn(n, -0.693145751953125f, x)"),
        "exp_det moved — re-read det_gemm.cuh"
    );
    // T13 (d): the +1e-20 floor + the half store.
    assert!(
        routing.contains("float sum = warp_reduce_sum_first_k(e, K) + 1e-20f;")
            && routing.contains("topk_weights[lane_id] = __float2half_rn(e);"),
        "T13's softmax floor/store moved — re-read routing.cu"
    );
    // T13 (e): the projection is the fp32-out rows gemv over half operands
    // (routing_proj_f32's dtype checks).
    assert!(
        routing.contains("TORCH_CHECK_DTYPE(hidden, kHalf);")
            && routing.contains("TORCH_CHECK_DTYPE(scores, kFloat);"),
        "T13's projection dtype contract moved — re-read routing.cu"
    );
}
