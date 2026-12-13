//! Plan 643 B1 stage-3 — the vendor T8/T9/T10 (GDN scan chain) transcription
//! gates.
//!
//! Three legs:
//!
//! **Synthetic** (always runs): the committed numpy-oracle goldens
//! (`tests/fixtures/vendor_gdn/vendor_gdn_{t8_ba,t9_scan,t10_norm}_*`) — the
//! Rust arms (the ba rows kernel, the scan_body_128 V_SPLIT=4 step, the
//! gated RMSNorm small arm) must reproduce the oracle's outputs BYTE-EXACT
//! (`scripts/i1305_t8910_numpy.py` is the independent implementation). T8–T10
//! have NO per-linear real-bytes anchors (the BC entry points never run a
//! bare `inner.forward` — the anchor ledger's coverage note): the stage gate
//! per plan 643 is these fixtures + the model-level trace-value diagnostic,
//! and the SFU class (`__expf`/`rsqrtf`/`__fdividef`) rides the 4090 booking
//! (issue 1326 scope addendum `7312f099`).
//!
//! **Premise pins** (always runs): the dispatched-twin facts this stage
//! landed over the census rows — T8's rows-kernel select (`vec16 && rows ≤
//! BA_GEMV_ROWS_MAX`, the [b; a] packing order, the no-bias posture,
//! beta_scale's un-overridden 1.0), T9's v_split=4 gate + the SCAN_INPLACE
//! CHANNELWISE=false launch, T10's sigmoid gate (`gate_act = 1`) + the
//! small-arm thread count + the torch-fallback guard. If a future exl3 bump
//! moves ANY of them, this leg reds and the transcription re-reads the
//! source.

// The rounding pins quote the kernel's exact bf16 grid values — truncating
// digits would make the pin meaningless, so the precision lint is declined
// here (the T2 constants' documented divergence class).
#![allow(clippy::excessive_precision)]

use half::{bf16, f16};
use riir_infer_core::qwen4_moe::vendor_gdn::{
    vendor_ba_gate_into, vendor_gated_rmsnorm_into, vendor_scan_128_step_into,
};

const FIXTURES_DIR: &str = "tests/fixtures/vendor_gdn";

fn fixture_path(tag: &str, suffix: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(FIXTURES_DIR)
        .join(format!("vendor_gdn_{tag}{suffix}"))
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

fn assert_bytes_eq(got: &[f32], want: &[f32], what: &str) {
    let g: Vec<u8> = got.iter().flat_map(|v| v.to_le_bytes()).collect();
    let w: Vec<u8> = want.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(g, w, "{what} diverged");
}

/// Leg 1a: T8's rows kernel — beta (bf16-RN) and g (fp32) byte-exact at the
/// real decode geometry (H=32, k=2048, the packed [b; a] rows, no bias,
/// beta_scale 1.0).
#[test]
fn t8_fixture_byte_exact() {
    let meta: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixture_path("t8_ba", ".meta.json")).unwrap(),
    )
    .unwrap();
    let h = meta["H"].as_u64().unwrap() as usize;
    let k = meta["k"].as_u64().unwrap() as usize;
    let x = read_f16_file(&fixture_path("t8_ba", ".x.f32of16.bin"));
    let b_w = read_f16_file(&fixture_path("t8_ba", ".b_w.f32of16.bin"));
    let a_w = read_f16_file(&fixture_path("t8_ba", ".a_w.f32of16.bin"));
    let dt_bias = read_f32_file(&fixture_path("t8_ba", ".dt_bias.f32.bin"));
    let a_log = read_f32_file(&fixture_path("t8_ba", ".a_log.f32.bin"));
    let beta_ref = read_f32_file(&fixture_path("t8_ba", ".beta.f32.bin"));
    let g_ref = read_f32_file(&fixture_path("t8_ba", ".g.f32.bin"));
    assert_eq!(x.len(), k);
    assert_eq!(b_w.len(), h * k);
    let mut beta = vec![0.0f32; h];
    let mut g = vec![0.0f32; h];
    vendor_ba_gate_into(&mut beta, &mut g, &x, &b_w, &a_w, &dt_bias, &a_log, h, k);
    assert_bytes_eq(&beta, &beta_ref, "t8 beta (bf16-RN values)");
    assert_bytes_eq(&g, &g_ref, "t8 g (fp32 — the SFU-disclosed out)");
}

/// Leg 1b: T9's scan step — out (bf16-RZ) and the final state (half-RN)
/// byte-exact at the V_SPLIT=4 algorithm geometry (n_k=2, n_v=4, 128/128).
#[test]
fn t9_fixture_byte_exact() {
    let meta: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixture_path("t9_scan", ".meta.json")).unwrap(),
    )
    .unwrap();
    let n_k = meta["n_k"].as_u64().unwrap() as usize;
    let n_v = meta["n_v"].as_u64().unwrap() as usize;
    let scale = meta["scale"].as_f64().unwrap() as f32;
    let qkv = read_f32_file(&fixture_path("t9_scan", ".qkv.f32.bin"));
    let beta = read_f32_file(&fixture_path("t9_scan", ".beta.f32.bin"));
    let g = read_f32_file(&fixture_path("t9_scan", ".g.f32.bin"));
    let state_in = read_f32_file(&fixture_path("t9_scan", ".state_in.f32.bin"));
    let out_ref = read_f32_file(&fixture_path("t9_scan", ".out.f32.bin"));
    let state_ref = read_f32_file(&fixture_path("t9_scan", ".state_out.f32.bin"));
    let mut out = vec![0.0f32; n_v * 128];
    let mut state = state_in.clone();
    vendor_scan_128_step_into(&mut out, &qkv, &beta, &g, &mut state, n_k, n_v, scale);
    assert_bytes_eq(&out, &out_ref, "t9 out (bf16-RZ values)");
    assert_bytes_eq(&state, &state_ref, "t9 final state (half-RN values)");
}

/// Leg 1c: T10's gated RMSNorm — half-RN out byte-exact at the small-arm
/// geometry (rows=32, dim=128, sigmoid gate, gate AFTER the norm).
#[test]
fn t10_fixture_byte_exact() {
    let meta: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixture_path("t10_norm", ".meta.json")).unwrap(),
    )
    .unwrap();
    let rows = meta["rows"].as_u64().unwrap() as usize;
    let dim = meta["dim"].as_u64().unwrap() as usize;
    let eps = meta["eps"].as_f64().unwrap() as f32;
    let x = read_f32_file(&fixture_path("t10_norm", ".x.f32.bin"));
    let w = read_f32_file(&fixture_path("t10_norm", ".w.f32.bin"));
    let gate = read_f32_file(&fixture_path("t10_norm", ".g.f32.bin"));
    let y_ref = read_f32_file(&fixture_path("t10_norm", ".y.f32.bin"));
    let mut buf = x.clone();
    vendor_gated_rmsnorm_into(&mut buf, &w, &gate, eps, rows, dim);
    assert_bytes_eq(&buf, &y_ref, "t10 y (half-RN values)");
}

/// Leg 2: the premise pins — the dispatched-twin facts this stage landed
/// over the census rows, grep-armed on the transcription-authority clone.
#[test]
fn gdn_stage_premise_pins() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let gdn =
        std::fs::read_to_string(root.join(".raw/exl3-history/exllamav3/exllamav3_ext/gdn.cu"))
            .expect("the transcription-authority clone must sit at .raw/exl3-history");
    let norm =
        std::fs::read_to_string(root.join(".raw/exl3-history/exllamav3/exllamav3_ext/norm.cu"))
            .expect("the transcription-authority clone must sit at .raw/exl3-history");

    // T8 (a): the rows-kernel select — vec16 (k%8==0 + 16B alignment) &&
    // rows <= BA_GEMV_ROWS_MAX(16) → ba_gate_gemv_rows_try; the plain
    // kernel is the decline arm.
    assert!(
        gdn.contains("if (vec16 && rows <= BA_GEMV_ROWS_MAX)"),
        "T8's rows-kernel select moved — re-read gdn.cu"
    );
    // T8 (b): the packing order — cat([b_proj, a_proj], -1).T puts the
    // BETA rows first (col < H → out_beta).
    assert!(
        gdn.contains(
            "out_beta[(size_t) r * H + col] = trunc_bf16(_sigmoid_fast_exp(sum) * beta_scale);"
        ),
        "T8's beta arm moved — re-read"
    );
    // T8 (c): beta_scale arrives un-overridden (the module default 1.0 —
    // gated_delta_net.py:513's signature default; Qwen4_exp passes none).
    let gdn_py = std::fs::read_to_string(
        root.join(".raw/exl3-history/exllamav3/modules/gated_delta_net.py"),
    )
    .expect("the transcription-authority clone must sit at .raw/exl3-history");
    assert!(
        gdn_py.contains("beta_scale: float = 1.0,"),
        "beta_scale's un-overridden 1.0 default moved — re-read"
    );
    assert!(
        gdn_py.contains("self.b_proj.inner.get_weight_tensor(),\n                self.a_proj.inner.get_weight_tensor(),"),
        "the [b; a] packing order moved — re-read gated_delta_net.py"
    );
    // T9 (a): the v_split gate — bsz 1, kd ≤ 128, vd == 128, n_v ≤ 64 → 4.
    assert!(
        gdn.contains("int v_split = (bsz == 1 && k_head_dim <= 128 && v_head_dim == 128 && num_v_heads <= 64) ? 4 : 1;"),
        "T9's v_split gate moved — re-read gdn.cu"
    );
    // T9 (b): the decode launch — SCAN_INPLACE, v_split 4, CHANNELWISE=false
    // (the !history arm, the last template arg false).
    assert!(
        gdn.contains(
            "LAUNCH_RULE_128(cuda_recurrent_gated_delta_rule_kernel_128, SCAN_INPLACE, 4, false)"
        ),
        "T9's SCAN_INPLACE v_split-4 CHANNELWISE=false launch moved — re-read"
    );
    // T9 (c): the RZ out + the host scale.
    assert!(
        gdn.contains("out[t] = __float2bfloat16_rz(v_out * scale);"),
        "T9's RZ out store moved — re-read"
    );
    assert!(
        gdn.contains("float scale = 1.0f / sqrtf(k_head_dim);"),
        "T9's host scale spelling moved — re-read"
    );
    // T9 (d): the state pool element — half (state_ld/state_st's half arms).
    assert!(
        gdn.contains("template <> __device__ __forceinline__ float state_ld<__half>(const __half* p) { return __half2float(*p); }"),
        "T9's half state_ld moved — re-read"
    );
    // T10 (a): the sigmoid gate — Qwen4 passes output_gate_type="sigmoid"
    // → gate_act 1 → _sigmoid_f (NOT the census row's _silu).
    assert!(
        norm.contains("float _sigmoid_f(float x)"),
        "T10's _sigmoid_f moved — re-read norm.cu"
    );
    assert!(
        norm.contains("(gate_act == 1 ? _sigmoid_f(v) : _silu(v))"),
        "T10's _gate_fn arm moved — re-read"
    );
    // T10 (b): the arch passes output_gate_type through (the Qwen4 norm's
    // gate_activation kwarg).
    let q4 =
        std::fs::read_to_string(root.join(".raw/exl3-history/exllamav3/architecture/qwen4_exp.py"))
            .expect("the transcription-authority clone must sit at .raw/exl3-history");
    assert!(
        q4.contains("gate_activation = config.output_gate_type,"),
        "the Qwen4 norm's gate_activation wiring moved — re-read qwen4_exp.py"
    );
    // T10 (c): the small arm — dim <= 256 → 32 threads (one warp).
    assert!(
        norm.contains("bool small = (dim <= 256);"),
        "T10's small-arm gate moved — re-read"
    );
    // T10 (d): the KDA torch-fallback does NOT fire at the GDN decode
    // posture — its guard requires bf16 x (core_attn_out IS bf16, so the
    // ext kernel runs). Pin the guard's exact form.
    let rms_py =
        std::fs::read_to_string(root.join(".raw/exl3-history/exllamav3/modules/gated_rmsnorm.py"))
            .expect("the transcription-authority clone must sit at .raw/exl3-history");
    assert!(
        rms_py.contains("if gate_act and not (x.dtype == torch.bfloat16 and x.is_contiguous() and gate.is_contiguous()):"),
        "T10's torch-fallback guard moved — re-read gated_rmsnorm.py"
    );
}

/// Leg 3: the dtype-map pins — the value-level identities the transcription
/// leans on (bf16 RZ is a truncation of the magnitude; bf16 RN ties-to-even
/// at the 16-bit boundary; the half round-trip is exact for half values).
#[test]
fn rounding_spelling_pins() {
    // bf16 RN (trunc_bf16): a value already at the bf16 grid round-trips.
    let v = bf16::from_f32(0.30078125).to_f32(); // exactly representable
    assert_eq!(bf16::from_f32(v).to_f32(), v);
    // bf16 RZ (the T9 out): truncation toward zero of the MAGNITUDE — a
    // positive value above a grid point truncates DOWN onto it; a negative
    // value whose MAGNITUDE sits strictly between two grid points
    // truncates onto the LOWER-magnitude grid point (the value moves
    // toward zero). 0.2988 is one bf16 ulp below `grid` (ulp = 2^-7
    // relative = 0.001953125 at this exponent); any below-grid magnitude
    // truncates onto grid − ulp, never onto grid itself.
    let grid = 0.30078125f32; // bf16 grid point
    let next_lower = 0.298828125f32; // grid − one bf16 ulp
    let above = grid + grid * 0.00390625f32; // a hair above the grid
    let rz = {
        let bits = above.to_bits();
        let sign = bits & 0x8000_0000;
        let mag = bits & 0x7FFF_FFFF;
        f32::from_bits((mag & 0xFFFF_0000) | sign)
    };
    assert_eq!(
        rz, grid,
        "RZ truncates the above-grid value DOWN to the grid"
    );
    let rz_neg = {
        let bits = (-next_lower).to_bits();
        let sign = bits & 0x8000_0000;
        let mag = bits & 0x7FFF_FFFF;
        f32::from_bits((mag & 0xFFFF_0000) | sign)
    };
    assert_eq!(
        rz_neg, -next_lower,
        "RZ round-trips an exact grid value (sign kept)"
    );
    let between = grid - grid * 0.00390625f32; // strictly inside (next_lower, grid)
    let rz_between = {
        let bits = between.to_bits();
        let sign = bits & 0x8000_0000;
        let mag = bits & 0x7FFF_FFFF;
        f32::from_bits((mag & 0xFFFF_0000) | sign)
    };
    assert_eq!(
        rz_between, next_lower,
        "RZ drops the in-between magnitude onto the next-lower grid point"
    );
    // the half round-trip: every f16 value survives f16→f32→f16.
    let h = f16::from_f32(1.2345e-2);
    assert_eq!(f16::from_f32(h.to_f32()), h);
}
