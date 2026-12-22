//! Plan 643 B1 stage-1 — the vendor T6 (mgemm bundle) transcription gates.
//!
//! Three legs:
//! 1. **Synthetic** (always runs): the committed numpy-oracle goldens
//!    (`tests/fixtures/vendor_t6/vendor_t6_{k6conv,k6conv1,k6gu}_*`) — the
//!    Rust [`VendorBundle`] forward + the fused-conv epilogue must
//!    reproduce the oracle's outputs BYTE-EXACT (the cross-implementation
//!    agreement; `scripts/i1305_t6_numpy.py` is the independent
//!    implementation). The T6 leg has NO real-bytes anchors (sig08 was
//!    captured via the bare-inner path; the fused-conv arm is bundle-entry
//!    only) — the stage gate per plan 643 is these fixtures + the
//!    model-level trace-value diagnostic (`scripts/i1305_value_diff.py`).
//!    The fixture taps/state are f16-carried exact values (bf16-ness only
//!    decides which values are representable; the arithmetic is the
//!    transcription's target).
//! 2. **Derivation pins** (always runs): the bundle ksplit values —
//!    `pick_ksplit_wave` over the bundle column count (qkv/z → 3,
//!    gate/up → 16 on the 35B shapes) — plus the fixture metas' ksplit.
//! 3. **Wiring** (always runs): the armed dispatch is deterministic,
//!    ENGAGED (differs bitwise from the f32 reference matvecs over the same
//!    weights) and tracks it (cosine > 0.999); the fused conv differs from
//!    the substrate conv on the same inputs (a different numerics class by
//!    construction — the vendor fma chain + SFU-class SiLU vs the
//!    substrate's no-FMA left-to-right dot + Cephes sigmoid).
//!
//! The real-pack armed boot determinism cell lives in
//! `i1305_vendor_t2_gates.rs` (`armed_boot_decodes_deterministically`) —
//! with the T6 wiring landed it now exercises the armed GDN bundle + shared
//! gate/up path too, under the same skip-loud env.

use half::f16;
use riir_infer_core::qwen4_moe::vendor::{
    VendorBundle, VendorLinear, derive_bundle_ksplit, vendor_conv1d_fused_into,
};

const FIXTURES: &[&str] = &["k6conv", "k6conv1", "k6gu"];

fn fixture_path(tag: &str, suffix: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/vendor_t6")
        .join(format!("vendor_t6_{tag}{suffix}"))
}

fn read_f16_file(p: &std::path::Path) -> Vec<f16> {
    let raw = std::fs::read(p).unwrap();
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|b| f16::from_le_bytes([b[0], b[1]]))
        .collect()
}

fn read_u16_file(p: &std::path::Path) -> Vec<u16> {
    let raw = std::fs::read(p).unwrap();
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect()
}

struct Fixture {
    tag: &'static str,
    k_bits: u8,
    kin: usize,
    n0: usize,
    n1: usize,
    has_conv: bool,
    ksplit: usize,
    mats: [VendorLinear; 2],
    x: Vec<f16>,
    taps: Vec<f32>,
    state: Vec<f32>,
}

fn load_fixture(tag: &'static str) -> Fixture {
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture_path(tag, ".meta.json")).unwrap())
            .unwrap();
    let k_bits = meta["k_bits"].as_u64().unwrap() as u8;
    let m0 = &meta["mats"][0];
    let m1 = &meta["mats"][1];
    let kin = m0["in"].as_u64().unwrap() as usize;
    let n0 = m0["out"].as_u64().unwrap() as usize;
    let n1 = m1["out"].as_u64().unwrap() as usize;
    let has_conv = !meta["conv"].is_null();
    let ksplit = meta["ksplit"].as_u64().unwrap() as usize;
    let mut mats = Vec::with_capacity(2usize);
    for mi in 0..2usize {
        let trellis = read_u16_file(&fixture_path(tag, &format!(".m{mi}_trellis.u16.bin")));
        let suh = read_f16_file(&fixture_path(tag, &format!(".m{mi}_suh.f16.bin")));
        let svh = read_f16_file(&fixture_path(tag, &format!(".m{mi}_svh.f16.bin")));
        let n = if mi == 0 { n0 } else { n1 };
        assert_eq!(suh.len(), kin);
        assert_eq!(svh.len(), n);
        mats.push(VendorLinear::from_ring(
            &trellis,
            suh.iter().map(|v| f32::from(*v)).collect(),
            svh.iter().map(|v| f32::from(*v)).collect(),
            k_bits,
            kin,
            n,
        ));
    }
    let x = read_f16_file(&fixture_path(tag, ".x.f16.bin"));
    assert_eq!(x.len(), kin);
    let (taps, state) = if has_conv {
        // f16-carried exact values (see the module doc); read as f16 → f32.
        let w = read_f16_file(&fixture_path(tag, ".conv_w.bf16.bin"));
        let s = read_f16_file(&fixture_path(tag, ".conv_state.bf16.bin"));
        (
            w.iter().map(|v| f32::from(*v)).collect::<Vec<f32>>(),
            s.iter().map(|v| f32::from(*v)).collect::<Vec<f32>>(),
        )
    } else {
        (Vec::new(), Vec::new())
    };
    Fixture {
        tag,
        k_bits,
        kin,
        n0,
        n1,
        has_conv,
        ksplit,
        mats: [mats.remove(0), mats.remove(0)],
        x,
        taps,
        state,
    }
}

/// Leg 1: the committed numpy-oracle goldens, byte-exact.
#[test]
fn vendor_t6_synthetic_fixtures_byte_exact() {
    for tag in FIXTURES {
        let fx = load_fixture(tag);
        assert_eq!(
            fx.k_bits, 6,
            "the Qwen4 bundle classes are K6 (the pack census)"
        );
        let bundle = VendorBundle::new(fx.mats[0].clone(), fx.mats[1].clone());
        assert_eq!(bundle.ksplit(), fx.ksplit, "fixture '{tag}' ksplit drift");
        let outs = bundle.forward(&fx.x);
        if fx.has_conv {
            // matrix 0: the fused conv epilogue (conv_out bf16 + state)
            let conv_dim = fx.n0;
            let mut conv_out = vec![0.0f32; conv_dim];
            let mut st = fx.state.clone();
            vendor_conv1d_fused_into(&mut conv_out, &outs[0], &fx.taps, &mut st, conv_dim, 4);
            let co_ref = read_u16_file(&fixture_path(tag, ".conv_out.bf16.bin"));
            let co_got: Vec<u8> = conv_out
                .iter()
                .flat_map(|v| half::bf16::from_f32(*v).to_bits().to_le_bytes())
                .collect();
            let co_ref_bytes: Vec<u8> = co_ref.iter().flat_map(|b| b.to_le_bytes()).collect();
            assert_eq!(
                co_got, co_ref_bytes,
                "fixture '{tag}': conv_out diverged from the numpy oracle"
            );
            let st_ref = read_u16_file(&fixture_path(tag, ".state_after.bf16.bin"));
            let st_got: Vec<u8> = st
                .iter()
                .flat_map(|v| half::bf16::from_f32(*v).to_bits().to_le_bytes())
                .collect();
            let st_ref_bytes: Vec<u8> = st_ref.iter().flat_map(|b| b.to_le_bytes()).collect();
            assert_eq!(
                st_got, st_ref_bytes,
                "fixture '{tag}': conv state diverged from the numpy oracle"
            );
            // matrix 1: the fp32 C store (s_z)
            let sz_ref = std::fs::read(fixture_path(tag, ".sz.f32.bin")).unwrap();
            let sz_got: Vec<u8> = outs[1].iter().flat_map(|v| v.to_le_bytes()).collect();
            assert_eq!(
                sz_got, sz_ref,
                "fixture '{tag}': s_z diverged from the numpy oracle"
            );
        } else {
            // the gate/up shape: half-C stores, one RN to fp16 per matrix
            for (mi, out) in outs.iter().enumerate() {
                let gu_ref = read_u16_file(&fixture_path(tag, &format!(".gu{mi}.f16.bin")));
                let gu_got: Vec<u8> = out
                    .iter()
                    .flat_map(|v| f16::from_f32(*v).to_bits().to_le_bytes())
                    .collect();
                let gu_ref_bytes: Vec<u8> = gu_ref.iter().flat_map(|b| b.to_le_bytes()).collect();
                assert_eq!(
                    gu_got, gu_ref_bytes,
                    "fixture '{tag}': gu{mi} diverged from the numpy oracle"
                );
            }
        }
    }
}

/// Leg 2: the bundle ksplit derivation pins (the real 35B bundle shapes +
/// the fixture metas are asserted in leg 1 through `bundle.ksplit()`).
#[test]
fn bundle_ksplit_derivation_pins() {
    // qkv/z: kchunks 16, total_nb128 = 2 · (8192/128) = 128 → 3
    assert_eq!(derive_bundle_ksplit(16, 128), 3);
    // gate/up: kchunks 16, total_nb128 = 2 · (512/128) = 8 → 16
    assert_eq!(derive_bundle_ksplit(16, 8), 16);
    // single-chunk bundles collapse to 1
    assert_eq!(derive_bundle_ksplit(1, 4), 1);
}

/// Leg 3a: the armed dispatch is deterministic, ENGAGED (differs bitwise
/// from the f32 reference matvecs over the dequantized dense weights) and
/// tracks it (cosine > 0.999) — per matrix, on the k6conv fixture.
#[test]
fn wired_bundle_dispatch_is_deterministic_engaged_and_close() {
    let fx = load_fixture("k6conv");
    let bundle = VendorBundle::new(fx.mats[0].clone(), fx.mats[1].clone());
    let outs_a = bundle.forward(&fx.x);
    let outs_b = bundle.forward(&fx.x);
    assert_eq!(
        outs_a, outs_b,
        "the armed bundle dispatch is not deterministic"
    );

    // the f32 reference per matrix: dequantize → the plain row-major matvec
    for (mi, y) in outs_a.iter().enumerate() {
        let n = if mi == 0 { fx.n0 } else { fx.n1 };
        let (trellis_raw, suh_raw, svh_raw) = {
            let t =
                std::fs::read(fixture_path(fx.tag, &format!(".m{mi}_trellis.u16.bin"))).unwrap();
            let s = std::fs::read(fixture_path(fx.tag, &format!(".m{mi}_suh.f16.bin"))).unwrap();
            let v = std::fs::read(fixture_path(fx.tag, &format!(".m{mi}_svh.f16.bin"))).unwrap();
            (t, s, v)
        };
        let layer = riir_infer_core::quant::exl3::Exl3Layer::from_raw_parts(
            &trellis_raw,
            Some(&suh_raw),
            Some(&svh_raw),
            None,
            None,
            None,
            Some(riir_infer_core::quant::exl3::EXL3_MUL1_MARKER),
            fx.kin,
            n,
        )
        .expect("fixture layer opens");
        let dense = layer.dequantize_f32(); // W[in][out] row-major
        let x: Vec<f32> = fx.x.iter().map(|v| f32::from(*v)).collect();
        let mut y_ref = vec![0.0f32; n];
        for (i, row) in dense.chunks_exact(n).enumerate() {
            for (j, &w) in row.iter().enumerate() {
                y_ref[j] += w * x[i];
            }
        }
        let engaged = y
            .iter()
            .zip(y_ref.iter())
            .any(|(a, b)| a.to_bits() != b.to_bits());
        assert!(
            engaged,
            "the armed bundle matrix {mi} never engaged (bit-identical to the reference)"
        );
        let dot: f32 = y.iter().zip(&y_ref).map(|(a, b)| a * b).sum();
        let n1: f32 = y.iter().map(|v| v * v).sum::<f32>().sqrt();
        let nr: f32 = y_ref.iter().map(|v| v * v).sum::<f32>().sqrt();
        let cos = dot / (n1 * nr);
        assert!(
            cos > 0.999,
            "the armed bundle matrix {mi} tracks the reference too loosely: cos={cos}"
        );
    }
}

/// Leg 3b: the fused conv ENGAGES — it differs bitwise from the substrate
/// conv on the same inputs (a different numerics class by construction:
/// the vendor's innermost-first fma chain + `__expf`-class SiLU vs the
/// substrate's no-FMA left-to-right dot + Cephes sigmoid), and stays
/// close to it (cosine > 0.999 — the same function, different rounding).
#[test]
fn fused_conv_engages_against_the_substrate_conv() {
    let fx = load_fixture("k6conv");
    let bundle = VendorBundle::new(fx.mats[0].clone(), fx.mats[1].clone());
    let outs = bundle.forward(&fx.x);
    let conv_dim = fx.n0;

    let mut a = vec![0.0f32; conv_dim];
    let mut st_a = fx.state.clone();
    vendor_conv1d_fused_into(&mut a, &outs[0], &fx.taps, &mut st_a, conv_dim, 4);

    // the substrate spelling: the bf16-rounded input + no-FMA dot + the
    // Cephes sigmoid (the reference path's conv1d_channels class).
    let mut x_ref: Vec<f32> = outs[0]
        .iter()
        .map(|v| half::bf16::from_f32(*v).to_f32())
        .collect();
    let mut st_b = fx.state.clone();
    riir_infer_core::deltanet::forward::causal_conv1d_update(
        &mut x_ref, &fx.taps, &mut st_b, conv_dim, 4,
    );
    let engaged = a
        .iter()
        .zip(&x_ref)
        .any(|(x, y)| x.to_bits() != y.to_bits());
    assert!(
        engaged,
        "the fused conv never engaged vs the substrate conv"
    );
    let dot: f32 = a.iter().zip(&x_ref).map(|(p, q)| p * q).sum();
    let na: f32 = a.iter().map(|v| v * v).sum::<f32>().sqrt();
    let nb: f32 = x_ref.iter().map(|v| v * v).sum::<f32>().sqrt();
    let cos = dot / (na * nb);
    assert!(
        cos > 0.999,
        "the fused conv tracks the substrate too loosely: cos={cos}"
    );
    // the state windows move identically (the ring shift is exact bf16
    // passes on both sides — only the SILU input value differs, and the
    // state stores the conv INPUT, not the output)
    assert_eq!(st_a, st_b, "the conv state ring write diverged");
}
