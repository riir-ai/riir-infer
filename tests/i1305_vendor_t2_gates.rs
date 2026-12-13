//! Plan 643 B1 stage-1 — the vendor T2 transcription gates (G1 fixtures).
//!
//! Two legs:
//! 1. **Synthetic** (always runs): the committed numpy-oracle goldens
//!    (`tests/fixtures/vendor_t2/vendor_t2_{k4,k6}_*`) — the Rust
//!    [`VendorLinear::forward_m1`] must reproduce the oracle's y BYTE-EXACT
//!    (the cross-implementation agreement; the oracle is the independent
//!    implementation, the Rust arm is the port).
//! 2. **Real anchors** (env-gated, skips loud): `I1305_T2_ANCHORS` (the
//!    `~/riir-bench/i1305/anchors/anchors` dir) + `I1305_T2_PACK` (the pack
//!    dir, default `.raw/qwen4-exl3`) — all 11 real-vendor-bytes anchors
//!    byte-exact, the ksplit per site taken from the Rust `derive_ksplit`.

use half::f16;
use riir_infer_core::qwen4_moe::vendor::VendorLinear;

const FIXTURES: &[(&str, usize, usize, u8, bool)] = &[
    // (tag, in_features, out_features, k_bits, out_fp32)
    ("k4", 128, 256, 4, true),
    ("k6", 256, 128, 6, false),
];

fn fixture_path(tag: &str, suffix: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/vendor_t2")
        .join(format!("vendor_t2_{tag}{suffix}"))
}

#[test]
fn vendor_t2_synthetic_fixtures_byte_exact() {
    for (tag, kin, nout, k_bits, out_fp32) in FIXTURES {
        let trellis = std::fs::read(fixture_path(tag, ".trellis.u16.bin")).unwrap();
        let trellis: Vec<u16> = trellis
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect();
        let suh = read_f16_file(&fixture_path(tag, ".suh.f16.bin"));
        let svh = read_f16_file(&fixture_path(tag, ".svh.f16.bin"));
        let x = read_f16_file(&fixture_path(tag, ".x.f16.bin"));
        let y_ref = std::fs::read(fixture_path(tag, ".y.bin")).unwrap();
        assert_eq!(suh.len(), *kin);
        assert_eq!(svh.len(), *nout);
        assert_eq!(x.len(), *kin);

        let site = VendorLinear::from_ring(
            &trellis,
            suh.iter().map(|v| f32::from(*v)).collect(),
            svh.iter().map(|v| f32::from(*v)).collect(),
            *k_bits,
            *kin,
            *nout,
        );
        assert_eq!(site.derive_ksplit(), if *kin == 128 { 1 } else { 2 });
        let y = site.forward_m1(&x);
        let y_bytes: Vec<u8> = if *out_fp32 {
            y.iter().flat_map(|v| v.to_le_bytes()).collect()
        } else {
            y.iter()
                .flat_map(|v| f16::from_f32(*v).to_bits().to_le_bytes())
                .collect()
        };
        assert_eq!(
            y_bytes,
            y_ref,
            "vendor T2 synthetic fixture '{tag}' diverged: first diff = {:?}",
            y_bytes
                .iter()
                .zip(&y_ref)
                .enumerate()
                .find(|(_, (a, b))| a != b)
                .map(|(i, (a, b))| (i, a, b))
        );
    }
}

/// The real-anchor battery: 11/11 byte-exact against the B0 capture set.
/// Skips loud (a deferral, never a green) when the env paths are absent.
#[test]
fn vendor_t2_real_anchors_byte_exact() {
    let Ok(anchor_dir) = std::env::var("I1305_T2_ANCHORS") else {
        eprintln!(
            "SKIP LOUD: I1305_T2_ANCHORS unset - the real-bytes battery needs \
             ~/riir-bench/i1305/anchors/anchors + I1305_T2_PACK"
        );
        return;
    };
    let anchor_dir = std::path::Path::new(&anchor_dir);
    let pack_dir = std::env::var("I1305_T2_PACK").unwrap_or_else(|_| ".raw/qwen4-exl3".to_string());
    if !anchor_dir.is_dir() {
        eprintln!("SKIP LOUD: anchor dir {anchor_dir:?} missing");
        return;
    }
    let index = std::fs::read_to_string(anchor_dir.join("index.json")).unwrap();
    let idx: serde_json::Value = serde_json::from_str(&index).unwrap();
    // the stock pack is exllamav3 1.6.9 — the deliberate unverified-era read
    // (the T3 loader's disclosure posture; the parity gate itself is the check)
    let pack = riir_infer_core::quant::exl3_pack::Exl3Pack::open_unverified_era(
        std::path::Path::new(&pack_dir),
    )
    .expect("pack opens");
    let mut passed = 0usize;
    let mut failed = Vec::new();
    for site_name in idx["sites"].as_array().unwrap() {
        let name = site_name.as_str().unwrap();
        let meta: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(anchor_dir.join(format!("{name}.json"))).unwrap(),
        )
        .unwrap();
        let key = meta["key"].as_str().unwrap();
        let k_bits = meta["sig"][0].as_str().unwrap().parse::<u8>().unwrap();
        let size_k = meta["sig"][2].as_u64().unwrap() as usize;
        let size_n = meta["sig"][3].as_u64().unwrap() as usize;
        let out_fp32 = meta["sig"][4].as_str().unwrap() == "torch.float32";
        let x_raw = std::fs::read(anchor_dir.join(format!("{name}.x.f16.bin"))).unwrap();
        let y_ref = std::fs::read(anchor_dir.join(format!("{name}.y.bin"))).unwrap();
        let x: Vec<f16> = x_raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f16::from_le_bytes([b[0], b[1]]))
            .collect();
        assert_eq!(x.len(), size_k);

        let layer = pack.layer(key).expect("layer opens");
        assert_eq!(layer.in_features, size_k);
        assert_eq!(layer.out_features, size_n);
        assert!(layer.k.ka == k_bits && !layer.k.half, "K mismatch");
        let site = VendorLinear::from_ring(
            &trellis_u16(&layer),
            layer.suh_f32(),
            layer.svh_f32(),
            k_bits,
            size_k,
            size_n,
        );
        let y = site.forward_m1(&x);
        let y_bytes: Vec<u8> = if out_fp32 {
            y.iter().flat_map(|v| v.to_le_bytes()).collect()
        } else {
            y.iter()
                .flat_map(|v| f16::from_f32(*v).to_bits().to_le_bytes())
                .collect()
        };
        if y_bytes == y_ref {
            passed += 1;
        } else {
            failed.push(name.to_string());
        }
    }
    assert!(
        failed.is_empty(),
        "real-anchor divergences: {failed:?} ({passed}/{} passed)",
        idx["sites"].as_array().unwrap().len()
    );
}

fn read_f16_file(p: &std::path::Path) -> Vec<f16> {
    let raw = std::fs::read(p).unwrap();
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|b| f16::from_le_bytes([b[0], b[1]]))
        .collect()
}

fn trellis_u16(layer: &riir_infer_core::quant::exl3::Exl3Layer<'_>) -> Vec<u16> {
    let bytes = layer.trellis_bytes();
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect()
}
