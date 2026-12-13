//! Plan 643 B1 stage-4 — the vendor T12 (the gated-residual hc decode
//! mix) transcription gates.
//!
//! Three legs, the standing shape:
//!
//! **Synthetic**: the committed numpy-oracle goldens
//! (`tests/fixtures/vendor_t12/vendor_t12_hc_{site,final}_*`) — the Rust
//! arms reproduce the oracle byte-exact (`scripts/i1305_t12_numpy.py` is
//! the independent implementation): the site form (fold posture, post
//! present, M = LR + H = 260 — dots + post + mixed + the fold write-back
//! values) and the final mixer (DEC posture, post None, M = LR = 256).
//! The real site geometry (H=4, D=2048, LR=256).
//!
//! **Premise pins** (grep-armed on the transcription-authority clone): the
//! stage-4 MMA premise is REFUTED — the oracle decode runs R = 1 and the
//! MMA gate (`R >= gr_decode_mma_min_r`, min_r = 2 on sm_80-89) declines;
//! the dispatched twin is the PLAIN decode arm (the census §2 T12 row's
//! kernels). Plus: H = 4 only; the per-layer `use_combine` default (post
//! present); the final mixer's explicit `use_combine = False`; the plain
//! kernel's UNROLL-5 / BLOCK_T-64 constants; the finalize's nested-fma
//! t_s chain + the plain-mul seed; the post arm's `2 * sigmoidf_`; the
//! immediate hc_apply's mul+add (NOT the fold's fma); the upt repack
//! permute; the +1-folded norm weight; the --use_fast_math build flag.

// The premise pins quote the kernel's exact constants — the precision lint
// is declined here (the documented divergence class); the inline-fold loop
// keeps the kernel's shape.
#![allow(clippy::excessive_precision)]
#![allow(clippy::needless_range_loop)]

use half::f16;
use riir_infer_core::qwen4_moe::vendor_hc::{
    VendorHc, vendor_hc_apply_into, vendor_hc_dots_into, vendor_hc_finalize_into,
};

const FIXTURES_DIR: &str = "tests/fixtures/vendor_t12";

fn fixture_path(tag: &str, suffix: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(FIXTURES_DIR)
        .join(format!("vendor_t12_{tag}{suffix}"))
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

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Build the VendorHc the same way the armed loader does, from the
/// fixture's raw f32 inputs + f16 fn/upt files read back through f32 (the
/// loader's reads are exact widenings; the fixture stores the half tables
/// directly, so this leg reads them as halves and never re-rounds).
fn hc_from_fixture(tag: &str, meta: &serde_json::Value) -> VendorHc {
    let d = meta["D"].as_u64().unwrap() as usize;
    let h = meta["H"].as_u64().unwrap() as usize;
    let post = meta["post"].as_bool().unwrap();
    let norm_raw = read_f32_file(&fixture_path(tag, ".norm_raw.f32.bin"));
    let hd = h * d;
    let rank = {
        let fn_len = read_f16_file(&fixture_path(tag, ".fn.f32of16.bin")).len();
        fn_len / hd - if post { h } else { 0 }
    };
    let up_len = read_f16_file(&fixture_path(tag, ".upt.f32of16.bin")).len();
    let _ = up_len;
    // from_parts needs the f32 sources; reconstruct exact f16-valued f32
    // from the stored half files (the widen is exact — the f32→f16 in
    // from_parts then reproduces the same halves bit-exactly).
    let fn_h = read_f16_file(&fixture_path(tag, ".fn.f32of16.bin"));
    let upt_h = read_f16_file(&fixture_path(tag, ".upt.f32of16.bin"));
    let down: Vec<f32> = fn_h[..rank * hd].iter().map(|&v| f32::from(v)).collect();
    let inject: Option<Vec<f32>> = if post {
        Some(fn_h[rank * hd..].iter().map(|&v| f32::from(v)).collect())
    } else {
        None
    };
    // un-repack the upt into the up (H*D, rank) orientation for from_parts
    let d4 = d / 4;
    let mut up = vec![0.0f32; hd * rank];
    for h_i in 0..h {
        for q in 0..d4 {
            for r in 0..rank {
                for j in 0..4 {
                    up[(h_i * d + q * 4 + j) * rank + r] =
                        f32::from(upt_h[((h_i * d4 + q) * rank + r) * 4 + j]);
                }
            }
        }
    }
    VendorHc::from_parts(&norm_raw, &down, &up, inject.as_deref(), d, h)
}

/// Leg 1a: the site form (fold posture) — dots, post, mixed, and the fold
/// write-back values byte-exact.
#[test]
fn t12_site_fixture_byte_exact() {
    let meta: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixture_path("hc_site", ".meta.json")).unwrap(),
    )
    .unwrap();
    let d = meta["D"].as_u64().unwrap() as usize;
    let h = meta["H"].as_u64().unwrap() as usize;
    let lr = meta["LR"].as_u64().unwrap() as usize;
    let eps = meta["rms_eps"].as_f64().unwrap() as f32;
    let hc = hc_from_fixture("hc_site", &meta);
    let streams = read_f32_file(&fixture_path("hc_site", ".streams.f32.bin"));
    let y_prev = read_f32_file(&fixture_path("hc_site", ".y_prev.f32.bin"));
    let post_prev = read_f32_file(&fixture_path("hc_site", ".post_prev.f32.bin"));
    let dots_ref = read_f32_file(&fixture_path("hc_site", ".dots.f32.bin"));
    let post_ref = read_f32_file(&fixture_path("hc_site", ".post.f32.bin"));
    let mixed_ref = read_f32_file(&fixture_path("hc_site", ".mixed.f32of16.bin"));
    let snew_ref = read_f32_file(&fixture_path("hc_site", ".streams_new.f32.bin"));

    // the inline fold (the caller's A3 stand-in for the kernel's FOLD arm)
    let mut folded = streams.clone();
    for hh in 0..h {
        let ph = post_prev[hh];
        for i in 0..d {
            let idx = hh * d + i;
            folded[idx] = ph.mul_add(y_prev[i], folded[idx]);
        }
    }

    let m = hc.fn_rows(true);
    assert_eq!(m, lr + h, "the site form's fn rows are LR + H");
    let mut dots = vec![0.0f32; (m + 1) * h];
    vendor_hc_dots_into(&mut dots, &folded, &hc, m, d, h);
    assert_eq!(f32_bytes(&dots), f32_bytes(&dots_ref), "t12 site dots diverged");

    let mut mixed = vec![0.0f32; d];
    let mut post = vec![0.0f32; h];
    vendor_hc_finalize_into(
        &mut mixed,
        Some(&mut post),
        &folded,
        &dots,
        &hc,
        d,
        h,
        eps,
        true,
    );
    assert_eq!(f32_bytes(&post), f32_bytes(&post_ref), "t12 site post diverged");
    assert_eq!(f32_bytes(&mixed), f32_bytes(&mixed_ref), "t12 site mixed diverged");

    // the fold write-back: the inline fold's values ARE the kernel's
    // streams_new (the same per-element fma on the same values)
    assert_eq!(
        f32_bytes(&folded),
        f32_bytes(&snew_ref),
        "t12 site fold write-back diverged"
    );
}

/// Leg 1b: the final mixer (DEC posture, no inject/post) — dots + mixed
/// byte-exact; the unarmed-value law (the mix consumes the plain streams).
#[test]
fn t12_final_fixture_byte_exact() {
    let meta: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixture_path("hc_final", ".meta.json")).unwrap(),
    )
    .unwrap();
    let d = meta["D"].as_u64().unwrap() as usize;
    let h = meta["H"].as_u64().unwrap() as usize;
    let lr = meta["LR"].as_u64().unwrap() as usize;
    let eps = meta["rms_eps"].as_f64().unwrap() as f32;
    let hc = hc_from_fixture("hc_final", &meta);
    let streams = read_f32_file(&fixture_path("hc_final", ".streams.f32.bin"));
    let dots_ref = read_f32_file(&fixture_path("hc_final", ".dots.f32.bin"));
    let mixed_ref = read_f32_file(&fixture_path("hc_final", ".mixed.f32of16.bin"));

    let m = hc.fn_rows(false);
    assert_eq!(m, lr, "the final mixer's fn rows are LR");
    assert_eq!(hc.inject_rows, 0, "the final mixer carries no inject rows");
    let mut dots = vec![0.0f32; (m + 1) * h];
    vendor_hc_dots_into(&mut dots, &streams, &hc, m, d, h);
    assert_eq!(f32_bytes(&dots), f32_bytes(&dots_ref), "t12 final dots diverged");

    let mut mixed = vec![0.0f32; d];
    vendor_hc_finalize_into(&mut mixed, None, &streams, &dots, &hc, d, h, eps, false);
    assert_eq!(f32_bytes(&mixed), f32_bytes(&mixed_ref), "t12 final mixed diverged");
}

/// Leg 1c: the immediate hc_apply flush form — the plain mul+add (and NOT
/// an fma: a value pair where the two spellings differ pins the law).
#[test]
fn t12_apply_form_pins_mul_add() {
    // post * y vs fma: pick values where RN(ph*y) + s != fma(ph, y, s).
    // f16-space search is unnecessary — 1+eps style values do it: with
    // ph*y rounding, e.g. ph = 16777216.0 (2^24) scaled pairs are brittle;
    // instead use the classic one-ulp pair: ph = 1.0 + 2^-24 is not
    // representable; use ph = 8388609.0/8388608.0 = 1 + 2^-23, y = 3.0:
    // RN(ph*y) = RN(3 + 3·2^-23) = 3.0000004 (one ulp at 3.0), then + s
    // rounds again; fma computes ph*y exactly + s in one rounding. A
    // searched pair below pins it mechanically.
    let mut found = None;
    for a_bits in 0x3f800000u32..0x3f800000 + 4096 {
        let ph = f32::from_bits(a_bits);
        for y in [3.0f32, 5.0, -7.5, 0.1] {
            for s in [1e-3f32, -2e-3, 0.03125] {
                let mul_add = ph * y + s;
                let fma = ph.mul_add(y, s);
                if mul_add.to_bits() != fma.to_bits() {
                    found = Some((ph, y, s));
                    break;
                }
            }
            if found.is_some() {
                break;
            }
        }
        if found.is_some() {
            break;
        }
    }
    let (ph, y, s) = found.expect("a mul+add vs fma distinguishing pair must exist");
    // the apply must reproduce the mul+add bits exactly
    let mut streams = vec![s, 0.0];
    let yv = [y, 0.0];
    let post = [ph, 0.0];
    vendor_hc_apply_into(&mut streams, &yv, &post, 1, 2);
    let want = (ph * y + s, 0.0f32);
    assert_eq!(
        streams[0].to_bits(),
        want.0.to_bits(),
        "hc_apply must spell the plain MUL then ADD (bits {:#x} vs {:#x})",
        streams[0].to_bits(),
        want.0.to_bits()
    );
    assert_eq!(streams[1].to_bits(), want.1.to_bits());
    // and the pair must genuinely distinguish the forms (the test's own
    // non-vacuity)
    assert_ne!(
        (ph.mul_add(y, s)).to_bits(),
        want.0.to_bits(),
        "the searched pair no longer distinguishes mul+add from fma"
    );
}

/// Leg 2: the premise pins — grep-armed on the transcription-authority
/// clone + bench 1333's executed MMA refutation.
#[test]
fn t12_route_premise_pins() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let hc_cu = std::fs::read_to_string(
        root.join(".raw/exl3-history/exllamav3/exllamav3_ext/hc_mix.cu"),
    )
    .expect("the transcription-authority clone must sit at .raw/exl3-history");
    let hyper = std::fs::read_to_string(
        root.join(".raw/exl3-history/exllamav3/modules/hyperconnections.py"),
    )
    .expect("the transcription-authority clone must sit at .raw/exl3-history");
    let q4 = std::fs::read_to_string(
        root.join(".raw/exl3-history/exllamav3/architecture/qwen4_exp.py"),
    )
    .expect("the transcription-authority clone must sit at .raw/exl3-history");

    // (a) the MMA gate is R-gated: min_r = 2 on sm_80-89 and the dispatch
    // requires R >= min_r — at the oracle decode (R = 1) it declines, so
    // the twin is the PLAIN decode arm (bench 1333 A4's executed
    // verification: "the MMA gate which is R-gated off at R=1"). The
    // stage-4 census finding's "R=4" conflated hc_mult (H) with R.
    assert!(
        hc_cu.contains("min_r[device] = (major >= 10) ? 3 : ((major >= 8) ? 2"),
        "gr_decode_mma_min_r's cc ladder moved — re-read hc_mix.cu"
    );
    assert!(
        hc_cu.contains(
            "if (R >= gr_decode_mma_min_r(streams.device().index()) && (D % 64 == 0)"
        ),
        "the MMA dispatch gate moved — re-read hc_mix.cu"
    );
    assert!(
        hc_cu.contains("TORCH_CHECK(H == 4, \"gr_mix: H = 4 only\");"),
        "the H == 4 invariant moved — re-read hc_mix.cu"
    );
    // (b) the plain decode constants: 64 threads (2 warps) per (j, h) dot,
    // UNROLL 5, GR_DECODE_MAX_R 8.
    assert!(
        hc_cu.contains("#define GR_DECODE_THREADS_A 64")
            && hc_cu.contains("#define GR_DECODE_UNROLL 5")
            && hc_cu.contains("#define GR_DECODE_MAX_R 8"),
        "the plain decode constants moved — re-read hc_mix.cu"
    );
    // (c) the finalize's t_s nested-fma chain + the plain-mul seed + inv_h;
    // the post arm's 2*sigmoidf_.
    assert!(
        hc_cu.contains(
            "float v = fmaf(rm[0], d4.x, fmaf(rm[1], d4.y, fmaf(rm[2], d4.z, rm[3] * d4.w))) * inv_h;"
        ),
        "the finalize t_s chain moved — re-read hc_mix.cu"
    );
    assert!(
        hc_cu.contains("post[tid] = 2.0f * sigmoidf_(v);"),
        "the post arm moved — re-read hc_mix.cu"
    );
    // (d) sigmoidf_ is the exp-form sigmoid (no SFU divide intrinsic — the
    // plain `/` under fast math).
    assert!(
        hc_cu.contains("return 1.0f / (1.0f + __expf(-x));"),
        "sigmoidf_ moved — re-read hc_mix.cu"
    );
    // (e) the immediate hc_apply is a plain mul+add, NOT the fold's fma.
    assert!(
        hc_cu.contains("o.x = post_r[h] * yv.x;") && hc_cu.contains("o.x += xv[h].x;"),
        "the immediate hc_apply form moved — re-read hc_mix.cu"
    );
    // (f) the fold spelling (the deferred form): fmaf per element.
    assert!(
        hc_cu.contains("s0.x = fmaf(ph, y0.x, s0.x);"),
        "the fold spelling moved — re-read hc_mix.cu"
    );
    // (g) the upt repack permute + the +1-folded norm weight.
    assert!(
        hyper.contains(".permute(0, 1, 3, 2).contiguous()")
            && hyper.contains("(self.norm_w_raw.float() + 1.0)"),
        "the upt repack / norm +1 fold moved — re-read hyperconnections.py"
    );
    // (h) Qwen4's per-layer sites take the use_combine default (True — the
    // constructor default; _hc passes no override) and the final mixer is
    // explicitly combine-less.
    assert!(
        hyper.contains("use_combine: bool = True,"),
        "the GatedResidual use_combine default moved — re-read hyperconnections.py"
    );
    assert!(
        q4.contains("use_combine = False,"),
        "the final mixer's combine-less pin moved — re-read qwen4_exp.py"
    );
    // (i) the build carries --use_fast_math (the plain-`/` class disclosure).
    let flags = std::fs::read_to_string(
        root.join(".raw/exl3-history/exllamav3/util/cuda_flags.py"),
    )
    .expect("the transcription-authority clone must sit at .raw/exl3-history");
    assert!(
        flags.contains("\"-O3\", \"--use_fast_math\","),
        "the build flags moved — re-read cuda_flags.py"
    );
}
