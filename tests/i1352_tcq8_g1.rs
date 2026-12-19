//! Issue 1352 G1 — the TCQ8 transcription fixture gates.
//!
//! Fixture shape ported from soma's `test_tcq8_2_297bpp_beats_e8_and_runs_fast_on_m5`
//! (pin `18434255129a201df29032ecf5bc6cd6c7f56e92`, Apache-2.0): their seeded
//! LCG weight matrix + Had128 quantize → decode GEMV → fp32 reference, with the
//! E8-comparison half replaced by OUR gates (E8 is the cell's comparator arm,
//! not a G1 fixture member — and our G1 asserts transcription self-consistency,
//! never their quality claims):
//!
//! 1. **bpp pins** — the exact packed rate 2.296875 and the KM-15 stride-2 rate
//!    1.6484375 (arithmetic identities, cross-platform exact).
//! 2. **decode-vs-intent parity** — an INDEPENDENT scalar symbol walk (no LUT)
//!    reconstructs the weights and dots them sequentially; the super-LUT GEMV
//!    must agree within 1e-3 relative (catches LUT/packing/order bugs).
//! 3. **error bound** — TCQ8 at 2.297 bpp on the Gaussian fixture stays under a
//!    generous relative-L2 bound (the transcription reproduces their recipe
//!    semantics; a wild error means the trellis math broke).
//! 4. **determinism** — two encode calls produce byte-identical packed rows;
//!    two decode calls produce identical outputs (local instrument, per-binary
//!    determinism; NOT cross-platform bit-stable — the dot's lane-pairwise
//!    NEON folds are transcribed verbatim per the module header).
//! 5. **KM-15 arm** — stride-2 dense dequant on the same fixture: bpp pin,
//!    finite output, error bound vs the fp32 reference (their claim of record
//!    is adjudicated by the CELL, never here).
//!
//! Reader protection row in Cargo.toml (`required-features = ["tcq8"]`, the
//! green-zero law); without the feature this target is skipped, never empty-green.

#[cfg(feature = "tcq8")]
mod gates {
    use riir_infer_core::quant::tcq8::{PackedTcq8Layer, km15_sub2bpp_1_65};

    /// Their fixture RNG, verbatim: u64 LCG, high-bit extract to [-0.5, 0.5).
    struct Lcg(u64);
    impl Lcg {
        fn next_f32(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32) / 16_777_216.0 - 0.5
        }
    }

    /// Gaussian-like weight matrix (their 4-uniform sum shape), seed
    /// `0x5443_5138_2026_1212` ("TCQ8 20261212" — their fixture seed, verbatim).
    fn fixture_matrix(rows: usize, cols: usize) -> Vec<f32> {
        let mut rng = Lcg(0x5443_5138_2026_1212);
        (0..(rows * cols))
            .map(|_| (rng.next_f32() + rng.next_f32() + rng.next_f32() + rng.next_f32()) * 0.4)
            .collect()
    }

    fn fixture_vector(len: usize) -> Vec<f32> {
        (0..len).map(|i| ((i as f32) * 0.11).sin()).collect()
    }

    /// Independent scalar decode: walk the 2-bit symbols with the coset rule
    /// directly (no super-LUT), fold sequentially. The SECOND implementation
    /// the GEMV must agree with.
    fn reference_dequant_dot(layer: &PackedTcq8Layer, x_rot: &[f32]) -> Vec<f32> {
        let groups_per_row = layer.cols / 64;
        let mut out = vec![0.0f32; layer.rows];
        for (r, dst) in out.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for g in 0..groups_per_row {
                let gi = r * groups_per_row + g;
                let scale = f32::from_bits((layer.scales_bf16[gi] as u32) << 16);
                let mut state = layer.init_states[gi] as usize;
                let mut group_dot = 0.0f32;
                for bi in 0..16 {
                    let byte = layer.packed_symbols[gi * 16 + bi];
                    for k in 0..4 {
                        let sym = (byte >> (k * 2)) & 0b11;
                        let b = (sym >> 1) as usize;
                        let q = (sym & 1) as usize;
                        // The coset rule, inlined independently of the LUT:
                        // s' = ((s << 1) | b) & 7; c from (s, b); w = NF3[c + 4q].
                        let p0 = state & 3;
                        let is_high = (state >> 2) & 1;
                        let parity = p0 & 1;
                        let coset = if is_high == 0 {
                            parity + 2 * b
                        } else {
                            parity + 2 * (1 - b)
                        };
                        let w = match (coset, q) {
                            (0, 0) => -1.7479,
                            (0, 1) => 0.1748,
                            (1, 0) => -1.0500,
                            (1, 1) => 0.5006,
                            (2, 0) => -0.5006,
                            (2, 1) => 1.0500,
                            (3, 0) => -0.1748,
                            _ => 1.7479,
                        };
                        group_dot += w * x_rot[g * 64 + bi * 4 + k];
                        state = ((state << 1) | b) & 7;
                    }
                }
                acc += group_dot * scale;
            }
            *dst = acc;
        }
        out
    }

    fn rot_x(x: &[f32]) -> Vec<f32> {
        // The module's FWHT is private; rotate the input by composing the
        // identity: H is orthogonal+symmetric, and the GEMV applies H128 to x
        // internally. For the parity check we need H128 @ x — reconstruct it
        // via a one-row quantize round trip is NOT independent, so mirror the
        // transform here (scalar, verbatim math).
        let mut v = x.to_vec();
        let block = 128usize;
        let inv_sqrt_b = 1.0 / (block as f32).sqrt();
        for blk in v.chunks_exact_mut(block) {
            let mut h = 1usize;
            while h < block {
                let step = h * 2;
                let mut i = 0usize;
                while i < block {
                    for j in i..(i + h) {
                        let a = blk[j];
                        let b = blk[j + h];
                        blk[j] = a + b;
                        blk[j + h] = a - b;
                    }
                    i += step;
                }
                h = step;
            }
            for val in blk.iter_mut() {
                *val *= inv_sqrt_b;
            }
        }
        v
    }

    fn rel_l2(got: &[f32], want: &[f32]) -> f32 {
        let ref_sq: f32 = want.iter().map(|v| v * v).sum();
        let err: f32 = got
            .iter()
            .zip(want.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / ref_sq;
        err.sqrt()
    }

    #[test]
    fn g1_tcq8_bpp_pin_decode_parity_and_bounds() {
        let rows = 64usize;
        let cols = 256usize;
        let w = fixture_matrix(rows, cols);
        let x = fixture_vector(cols);

        let layer = PackedTcq8Layer::quantize_had128(&w, rows, cols).expect("encode");

        // 1. The exact packed rate.
        assert!(
            (layer.avg_bpp - 2.296875).abs() < 1e-6,
            "bpp pin: {} != 2.296875",
            layer.avg_bpp
        );

        // Structural shape pins.
        let n_groups = rows * (cols / 64);
        assert_eq!(layer.packed_symbols.len(), n_groups * 16);
        assert_eq!(layer.init_states.len(), n_groups);
        assert_eq!(layer.scales_bf16.len(), n_groups);
        assert!(layer.init_states.iter().all(|&s| s < 8));

        // 2. Decode-vs-intent parity: super-LUT GEMV vs the independent
        //    scalar symbol walk over the rotated input.
        let mut y_gemv = vec![0.0f32; rows];
        layer.gemv_had128(&x, &mut y_gemv).expect("gemv");
        let x_rot = rot_x(&x);
        let y_ref_walk = reference_dequant_dot(&layer, &x_rot);
        let parity = rel_l2(&y_gemv, &y_ref_walk);
        assert!(
            parity < 1e-3,
            "decode parity broken: LUT GEMV vs scalar walk rel_l2 = {parity}"
        );

        // 3. Error bound vs the fp32 reference (generous; a wild value means
        //    the trellis math broke — NOT a quality claim).
        let mut y_fp32 = vec![0.0f32; rows];
        for r in 0..rows {
            let mut acc = 0.0f32;
            for c in 0..cols {
                acc += w[r * cols + c] * x[c];
            }
            y_fp32[r] = acc;
        }
        let err = rel_l2(&y_gemv, &y_fp32);
        assert!(
            err < 0.5,
            "TCQ8 fixture rel_l2 = {err} — trellis math suspect"
        );

        // 4. Determinism: re-encode byte-identical, re-decode identical.
        let layer2 = PackedTcq8Layer::quantize_had128(&w, rows, cols).expect("re-encode");
        assert_eq!(layer.packed_symbols, layer2.packed_symbols);
        assert_eq!(layer.init_states, layer2.init_states);
        assert_eq!(layer.scales_bf16, layer2.scales_bf16);
        let mut y_gemv2 = vec![0.0f32; rows];
        layer.gemv_had128(&x, &mut y_gemv2).expect("gemv 2");
        assert_eq!(y_gemv, y_gemv2);
    }

    #[test]
    fn g1_km15_stride2_bpp_pin_and_bounds() {
        let rows = 32usize;
        let cols = 256usize;
        let w = fixture_matrix(rows, cols);
        let n_calib = 4usize;
        let calib: Vec<f32> = (0..n_calib)
            .flat_map(|n| {
                let off = n as f32 * 0.01;
                fixture_vector(cols).into_iter().map(move |v| v + off)
            })
            .collect();

        let (deq, bpp) = km15_sub2bpp_1_65(&w, rows, cols, &calib, n_calib).expect("km15");

        // The exact stride-2 rate: (2 − 1/2) + 19/128 = 1.6484375.
        assert!(
            (bpp - 1.6484375).abs() < 1e-9,
            "KM-15 bpp pin: {bpp} != 1.6484375"
        );
        assert_eq!(deq.len(), rows * cols);
        assert!(
            deq.iter().all(|v| v.is_finite()),
            "KM-15 produced non-finite output"
        );

        // Error bound vs the fp32 reference (their "matches Q4 within 0.008"
        // claim is HEARSAY-LABELED and adjudicated by the cell, never here).
        let err = rel_l2(&deq, &w);
        assert!(
            err < 0.7,
            "KM-15 fixture rel_l2 = {err} — stride math suspect"
        );

        // Determinism: same inputs → same dense output.
        let (deq2, bpp2) = km15_sub2bpp_1_65(&w, rows, cols, &calib, n_calib).expect("km15 2");
        assert_eq!(bpp, bpp2);
        assert_eq!(deq, deq2);
    }

    /// G2c dry-run at fixture scale — the encode-cost pin's SHAPE (the 27B
    /// number is a rig cell, never measured here; this only proves the pin
    /// harness leg runs and reports).
    #[test]
    fn g1_encode_cost_pin_shape_runs() {
        let rows = 512usize;
        let cols = 512usize;
        let w = fixture_matrix(rows, cols);
        let t0 = std::time::Instant::now();
        let layer = PackedTcq8Layer::quantize_had128(&w, rows, cols).expect("encode");
        let secs = t0.elapsed().as_secs_f64();
        let gbps = (rows * cols) as f64 * layer.avg_bpp / 8.0 / 1e9;
        println!(
            "[i1352 G2c shape] TCQ8 encode {:.1} MiB in {:.3}s (no bar here — the 27B pin is a rig cell)",
            (rows * cols * 4) as f64 / (1024.0 * 1024.0),
            secs
        );
        let _ = gbps;
    }
}
