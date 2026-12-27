//! Issue 1365 T3 — the PULI_T1 posture hermetic gates (no model file).
//!
//! Pins, at unit scale, the pieces the fork-parity cell cannot see from
//! outside: the Hadamard apply against the Walsh-matrix definition the
//! converter uses, the two DIFFERENT d/H orders (embedding H-then-d vs
//! weight-matrix d-then-H — unifying them is the regression class), the
//! aux-composed matvec known answer, the loader type geometry, and the
//! posture's in-place scratch transform. Real-file parity vs the aliuider
//! fork is the bench record, not a gate (needs the 7.5 GB GGUF).
//!
//! Attribution: derived artifacts bind "Based on Loyal Puli 30B by Loyal"
//! (NAL v1.0) — see `.benchmarks/` lane records.

use riir_infer_core::gguf_loader::{GgmlType, GgufFile, PULI_FORMATS};
use riir_infer_core::quant::puli_t1::{
    BlockPuliT1, GAIN_LUT, PULI_T1_BLOCK_SIZE, dequantize_row_puli_t1, puli_t1_log_scale,
};
use riir_infer_core::transformer::muse_glimmer::{
    LayerPuli, PULI_HADAMARD_N, PuliAux, hadamard_apply, hadamard_in_place, puli_matvec_into,
};

/// The converter's `hadamard512()`: `H[i][j] = (-1)^popcount(i & j) / sqrt(N)`.
fn walsh512() -> Vec<f32> {
    let n = PULI_HADAMARD_N;
    let mut h = vec![0f32; n * n];
    for i in 0..n {
        for j in 0..n {
            let parity = (i & j).count_ones() & 1;
            let sign = if parity == 1 { -1.0 } else { 1.0 };
            h[i * n + j] = sign / (n as f32).sqrt();
        }
    }
    h
}

/// G1 — the apply computes the Walsh product per 512-chunk (spot cells +
/// one full column against a naive reference).
#[test]
fn g1_hadamard_apply_matches_walsh_definition() {
    let h = walsh512();
    // A deterministic input spanning two chunks (2×512).
    let x: Vec<f32> = (0..2 * PULI_HADAMARD_N)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.125)
        .collect();
    let mut z = vec![0f32; x.len()];
    hadamard_apply(&h, &x, &mut z);
    // Naive reference for a sample of outputs in both chunks.
    for &out in &[0usize, 1, 255, 256, 511, 700, 1023] {
        let c = out / PULI_HADAMARD_N;
        let i = out % PULI_HADAMARD_N;
        let xc = &x[c * PULI_HADAMARD_N..(c + 1) * PULI_HADAMARD_N];
        let want: f32 = (0..PULI_HADAMARD_N)
            .map(|j| h[i * PULI_HADAMARD_N + j] * xc[j])
            .sum();
        assert!(
            (z[out] - want).abs() < 1e-4 * want.abs().max(1.0),
            "z[{out}] = {} vs naive {}",
            z[out],
            want
        );
    }
}

/// G2 — the Walsh matrix is its own inverse (orthonormal): H@H = I per
/// chunk, computed THROUGH the apply helper (round trip identity).
#[test]
fn g2_hadamard_round_trip_identity() {
    let h = walsh512();
    let x: Vec<f32> = (0..PULI_HADAMARD_N).map(|i| (i as f32).sin()).collect();
    let mut z = vec![0f32; PULI_HADAMARD_N];
    hadamard_apply(&h, &x, &mut z);
    let mut back = vec![0f32; PULI_HADAMARD_N];
    hadamard_apply(&h, &z, &mut back);
    for (b, &xi) in back.iter().zip(&x) {
        assert!((b - xi).abs() < 1e-3, "round trip {b} vs {xi}");
    }
}

/// G3 — the two d/H orders are DIFFERENT transforms: (H@(d⊙x)) must not
/// equal d⊙(H@x) for a non-symmetric d and input. The embedding path uses
/// H-then-d, the weight-matrix path d-then-H (fork muse-glimmer.cpp);
/// unifying the order is the silent-corruption regression class.
#[test]
fn g3_transform_order_asymmetry_pinned() {
    let h = walsh512();
    let n = PULI_HADAMARD_N;
    let x: Vec<f32> = (0..n).map(|i| (i % 7) as f32 - 3.0).collect();
    let d: Vec<f32> = (0..n)
        .map(|i| if (i / 13) % 2 == 0 { -1.0 } else { 1.0 })
        .collect();
    assert!(d.iter().any(|&v| v < 0.0), "test needs sign flips");

    // Order A (weight matrices): z = H @ (d ⊙ x).
    let mut dx: Vec<f32> = x.iter().zip(&d).map(|(xi, di)| xi * di).collect();
    hadamard_in_place(&mut dx, &h);
    // Order B (embedding): z = d ⊙ (H @ x).
    let mut hx = vec![0f32; n];
    hadamard_apply(&h, &x, &mut hx);
    let order_b: Vec<f32> = hx.iter().zip(&d).map(|(v, di)| v * di).collect();

    let differing = dx
        .iter()
        .zip(order_b.iter())
        .filter(|(a, b)| (**a - **b).abs() > 1e-6)
        .count();
    assert!(
        differing > n / 4,
        "the two orders must materially differ ({differing}/{n} cells)"
    );
}

/// G4 — the aux-composed matvec: `ref ⊙ (W @ (H @ (d ⊙ x)))` against a
/// naive reference over a tiny F32 QuantMat (2 rows × 512 cols, identity
/// basis W = I₂ ⊗ [1] so the row outputs are directly checkable).
#[test]
fn g4_puli_matvec_known_answer() {
    use riir_infer_core::transformer::muse_glimmer::QuantMat;
    let h = walsh512();
    let n = PULI_HADAMARD_N;
    // W: 2 rows × 512 cols. Row 0 selects the first 512-chunk element
    // (unit weight at col 0), row 1 the negative at col 511.
    let mut wdata = vec![0f32; 2 * n];
    wdata[0] = 1.0;
    wdata[n + 511] = -1.0;
    let w = QuantMat::F32 {
        rows: 2,
        cols: n,
        data: wdata,
    };
    let x: Vec<f32> = (0..n).map(|i| ((i % 23) as f32 - 11.0) * 0.5).collect();
    let d: Vec<f32> = (0..n)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let aux = PuliAux {
        d: d.clone(),
        ref_: vec![2.0, 0.5],
    };
    let mut z = vec![0f32; n];
    let mut out = vec![0f32; 2];
    puli_matvec_into(&w, &aux, &h, &x, &mut z, &mut out);

    // Naive: y0 = ref0 * (H@(d⊙x))[0]; y1 = ref1 * -(H@(d⊙x))[511].
    let mut dx: Vec<f32> = x.iter().zip(&d).map(|(xi, di)| xi * di).collect();
    hadamard_in_place(&mut dx, &h);
    let want0 = 2.0 * dx[0];
    let want1 = 0.5 * -dx[511];
    assert!((out[0] - want0).abs() < 1e-4, "out0 {} vs {want0}", out[0]);
    assert!((out[1] - want1).abs() < 1e-4, "out1 {} vs {want1}", out[1]);
}

/// G5 — the PULI_T1 QuantMat matvec equals the dequantize-then-dots
/// reference (the fused-dequant path against the plain one).
#[test]
fn g5_puli_t1_quantmat_matvec_matches_dequant_reference() {
    use riir_infer_core::transformer::muse_glimmer::QuantMat;
    // 2 rows × 128 cols, one block per row, hand-set contents.
    let mut block0 = BlockPuliT1 {
        qs: [0; 26],
        g: [0; 2],
        s: 128,
    };
    block0.qs[0] = 140; // trits [+1, 0, −1, +1, 0]
    block0.g[0] = 0xE4; // gains [0,1,2,3]
    let mut block1 = block0;
    block1.s = 152; // d = 2.0
    let mat = QuantMat::PuliT1 {
        rows: 2,
        cols: 128,
        blocks: vec![block0, block1],
    };
    let x: Vec<f32> = (0..128).map(|i| ((i % 11) as f32 - 5.0) * 0.25).collect();
    let mut out = vec![0f32; 2];
    mat.matvec_into(&x, &mut out);

    let mut w0 = [0f32; 128];
    let mut w1 = [0f32; 128];
    dequantize_row_puli_t1(&[block0], &mut w0);
    dequantize_row_puli_t1(&[block1], &mut w1);
    let want0: f32 = w0.iter().zip(&x).map(|(wv, xv)| wv * xv).sum();
    let want1: f32 = w1.iter().zip(&x).map(|(wv, xv)| wv * xv).sum();
    assert!((out[0] - want0).abs() < 1e-3, "row0 {} vs {want0}", out[0]);
    assert!(
        (out[1] - want1).abs() < 1e-3,
        "row1 {} vs {want1} (log scale must ride the dot)",
        out[1]
    );
    assert!(
        (out[1] - 2.0 * out[0]).abs() < 1e-3,
        "row1 == 2×row0 (s=152 doubles)"
    );
}

/// G6 — loader geometry: id 43 round trip, block bytes, tensor_bytes math;
/// the wire id this crate emits must stay 43 (the fork's own id).
#[test]
fn g6_loader_geometry_pins() {
    let t = GgmlType::from_id(43).expect("id 43 must map to PuliT1");
    assert!(matches!(t, GgmlType::PuliT1));
    assert_eq!(t.id(), 43);
    assert_eq!(t.block_info(), Some((29, 128)));
    // 128 weights → 29 bytes; a full ternary tensor's byte size.
    let n = 128usize * 10;
    assert_eq!(t.tensor_bytes(n), 29 * 10);
    assert_eq!(PULI_T1_BLOCK_SIZE, 128);
    assert_eq!(GAIN_LUT, [0.62, 0.86, 1.12, 1.48]);
    assert_eq!(puli_t1_log_scale(128), 1.0);
}

/// A GGUF with one 128-element type-43 tensor and an optional `puli.format`.
fn type_43_gguf(format: Option<&str>) -> Vec<u8> {
    let string = |out: &mut Vec<u8>, s: &str| {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    };
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend(1u64.to_le_bytes());
    out.extend(u64::from(format.is_some()).to_le_bytes());
    if let Some(format) = format {
        string(&mut out, "puli.format");
        out.extend(8u32.to_le_bytes()); // GGUF string value
        string(&mut out, format);
    }
    string(&mut out, "w");
    out.extend(1u32.to_le_bytes());
    out.extend(128u64.to_le_bytes());
    out.extend(43u32.to_le_bytes());
    out.extend(0u64.to_le_bytes());
    out.resize(out.len().next_multiple_of(32) + 128, 0);
    out
}

/// G6b — upstream assigned id 43 to F8_E4M3 (Issue 1376): the loader reads a
/// type-43 tensor as PULI_T1 only when the file declares a Puli format, and
/// refuses it otherwise instead of decoding F8 bytes as trits.
#[test]
fn g6b_type_43_needs_a_puli_format() {
    let path = std::env::temp_dir().join(format!("i1376_type43_{}.gguf", std::process::id()));
    let open = |format| {
        std::fs::write(&path, type_43_gguf(format)).expect("write");
        let opened = GgufFile::open(&path);
        std::fs::remove_file(&path).expect("remove");
        opened
    };
    for format in PULI_FORMATS {
        let gguf = open(Some(format)).expect("a declared Puli file opens");
        let info = gguf.tensor_info("w").expect("tensor");
        assert_eq!((info.ggml_type, info.byte_len), (GgmlType::PuliT1, 29));
    }
    for format in [None, Some("glimmer-ternary-v3"), Some("")] {
        let error = open(format).err().expect("must refuse").to_string();
        assert!(error.contains("F8_E4M3"), "{format:?}: {error}");
    }
}

/// G7 — the in-place scratch transform equals the disjoint apply (the two
/// spellings of one transform; the matvec path uses the in-place one).
#[test]
fn g7_in_place_matches_disjoint_apply() {
    let h = walsh512();
    let x: Vec<f32> = (0..2 * PULI_HADAMARD_N)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.1)
        .collect();
    let mut z = vec![0f32; x.len()];
    hadamard_apply(&h, &x, &mut z);
    let mut in_place = x.clone();
    hadamard_in_place(&mut in_place, &h);
    assert_eq!(z, in_place, "the two spellings must be bit-identical");
}

/// G8 — LayerPuli defaults empty (the plain posture's byte-identity
/// scaffolding) and PuliAux defaults carry no transform.
#[test]
fn g8_layer_puli_default_is_inert() {
    let lp = LayerPuli::default();
    for aux in [
        &lp.wq,
        &lp.wk,
        &lp.wv,
        &lp.wo,
        &lp.gate,
        &lp.ffn_gate,
        &lp.ffn_up,
        &lp.ffn_down,
    ] {
        assert!(aux.d.is_empty() && aux.ref_.is_empty());
    }
}
