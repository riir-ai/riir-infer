//! Plan 643 B1 stage-1 — the vendor-faithful T2 CPU transcription (fp32-exact
//! mul1 GEMV, m==1) for the qwen4-moe path.
//!
//! Transcription authority: `.raw/exl3-history` @ `896a4f12` (v1.7.2)
//! `exl3_gemv_fp32.cu`, validated BYTE-EXACT against all 11 real-vendor-bytes
//! B0 anchors by the numpy oracle `scripts/i1305_t2_numpy.py` (plan 643's B1
//! stage-1 numpy leg; the ksplit ledger + the en-route findings live there).
//! This module is the same algorithm in Rust — plain `f32` ops (correctly
//! rounded) + `f32::mul_add` (the exact fused form the CUDA `fmaf` spells).
//!
//! Contract (every choice cites the kernel):
//! * Ring decode: code `j` of group `g` = the 16-bit window of stream bits
//!   `[K(p+1)-16, K(p+1))` MSB-first (tile-local, tail-biting at `256·K`),
//!   `p = 8g + j`; value = `float(byte_sum((W·0x83DCD12D) & 0xffffffff)) − 510`
//!   — exact integer arithmetic (the 2^23 magic).
//! * Accumulation: per (slice, warp, lane) `f32::mul_add` chains → xor quad
//!   folds `((c0+c1)+(c2+c3))` → per-column partial `fmaf(K_INV, fold, aff_s)`
//!   → slices summed sequentially (`s += partials[sl]`).
//! * Input transform `stage_input_had`: fp32-resident (`x·suh` in fp32, had128
//!   butterflies, `×R_SCALE`); `sum_a` = per-warp lane sums + xor butterfly +
//!   fixed 4-warp order; `aff = K_RESID·sum_a` per slice.
//! * Output `store_had128_out`: fp32 Hadamard on the totals, `×svh` fp32, then
//!   an fp32 store or one RN-to-fp16.
//! * `ksplit` = the derived `pick_ksplit` (deterministic given the shape; the
//!   occ ≥ 16 assumption validated on all 11 anchor shapes — plan 643 ledger).
//!
//! OFFLINE parity lane, `qwen4_moe`-gated; never a serving path. The
//! promote-only env `RIIR_QWEN4_VENDOR_NUMERICS=1` (the exact literal) arms
//! the lane at the forward's call sites (stage-1 wiring, commit 07e4e778+);
//! unset = the f32 reference, byte-identical boots (the env-switch law).

// The transcription bodies keep the CUDA source's loop shape on purpose — the
// loop variables ARE the kernel's lane/code indices and the indexed arrays are
// the kernel's registers/smem state, so a needless_range_loop rewrite would
// break the line-by-line review correspondence with exl3_gemv_fp32.cu. The
// lint is deliberately declined for this file (the documented divergence
// class: transcription loops).
#![allow(clippy::needless_range_loop)]

use half::f16;

/// The mul1 (cb == 2) magic multiplier (`exl3_gemv_fp32.cu:70`,
/// `codebook.cuh` — the same word as riir-infer's `EXL3_MUL1_MARKER`).
const MUL1_M: u32 = 0x83DC_D12D;
/// The 2^23 magic (`exl3_gemv_fp32.cu:72`).
const MAGIC_U: u32 = 0x4B00_0000;
/// `MAGIC_F = 8389118.0f` (`exl3_gemv_fp32.cu:73`).
const MAGIC_F: f32 = 8389118.0;
/// `K_INV = __ushort_as_half(0x1eee)` (`exl3_gemv_fp32.cu:74`).
// The float literals are the anchor-pinned exact spellings of the kernel's
// fp32 constants — truncating digits would break byte-exactness, so the
// excessive-precision lint is deliberately declined here.
#[allow(clippy::excessive_precision)]
const K_INV: f32 = 0.006_767_272_949_218_75;
/// `K_RESID = __ushort_as_half(0xc931) + 1534.0f * K_INV` (documented
/// provenance does not reproduce to the shown digits — the literal as
/// written is what the kernel uses; anchor-proven, plan 643 §6).
#[allow(clippy::excessive_precision)]
const K_RESID: f32 = -0.001_815_795_898_437_5;
/// `R_SCALE = 1/sqrt(128)` (`exl3_gemv_fp32.cu:64`).
#[allow(clippy::excessive_precision)]
const R_SCALE: f32 = 0.088_388_347_648;

/// The promote-only arming literal (`RIIR_QWEN4_VENDOR_NUMERICS=1`; the env
/// law: arms on the exact literal, unset/anything-else = the f32 reference).
pub fn vendor_numerics_armed() -> bool {
    static ARMED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ARMED.get_or_init(|| std::env::var("RIIR_QWEN4_VENDOR_NUMERICS").as_deref() == Ok("1"))
}

/// One QSA layer's five vendor-exact T2 linear sites, armed together at
/// load (the loader builds all-or-none per layer; a partial arm would be a
/// wiring bug). The C dtype per site follows the anchor ledger (plan 643
/// B0, sig classes 03/05/07/10 — the real vendor bytes' recorded out dtypes):
/// `q`/`k`/`v`/`index_qk` write fp16 C (`None→half` in torch), `o` writes
/// fp32 C.
pub struct QsaVendorLinears {
    /// The fused `[q | gate]` projection, fp16 C (sig07).
    pub q: VendorLinear,
    /// fp16 C (sig03).
    pub k: VendorLinear,
    /// fp16 C (sig03).
    pub v: VendorLinear,
    /// fp32 C (sig10 — the 4096→2048 class, shared with the GDN out_proj
    /// signature).
    pub o: VendorLinear,
    /// The MQA indexer projection, fp16 C (sig05).
    pub index_qk: VendorLinear,
}

/// The armed-site dispatch (plan 643 B1 stage-1 wiring): round the f32
/// activations to fp16 (the vendor engine's activation class at every
/// LinearEXL3 input — census §3, "fp16 activations throughout"), run the
/// vendor gemv, and round the result through fp16 at the half-C sites (the
/// kernel's C-dtype write). Unarmed callers never reach this — the
/// `Some` vendor state exists only when `RIIR_QWEN4_VENDOR_NUMERICS=1`
/// armed the load.
///
/// Allocation posture (disclosed): the armed path allocates per call (the
/// fp16 activation copy + the gemv's own scratch) — this is the offline
/// parity-scoring posture (plan 643 B1/B2), never a serving path; the
/// unarmed reference stays alloc-free.
pub fn vendor_site_forward_into(out: &mut [f32], vl: &VendorLinear, x: &[f32], half_c: bool) {
    debug_assert_eq!(out.len(), vl.out_features, "vendor site out len");
    debug_assert_eq!(x.len(), vl.in_features, "vendor site x len");
    let x16: Vec<f16> = x.iter().map(|&v| f16::from_f32(v)).collect();
    let y = vl.forward_m1(&x16);
    if half_c {
        for (o, &v) in out.iter_mut().zip(y.iter()) {
            *o = f16::from_f32(v).to_f32();
        }
    } else {
        out.copy_from_slice(&y);
    }
}

/// One EXL3 linear site's vendor-decoded state: the ring values in f32
/// (`vals[tile·256 + 8·group + code]`), the Hadamard scales, and the shape.
#[derive(Clone)]
pub struct VendorLinear {
    vals: Vec<f32>,
    tiles_out: usize,
    k_bits: u8,
    suh: Vec<f32>,
    svh: Vec<f32>,
    pub in_features: usize,
    pub out_features: usize,
}

impl VendorLinear {
    /// Ring-decode one trellis tensor into the vendor site state.
    ///
    /// `trellis_u16` = the raw LE u16 words (`[tiles_in, tiles_out, 16·K]`),
    /// `suh`/`svh` = the f32-expanded Hadamard scales (`Exl3Layer::suh_f32` /
    /// `svh_f32`). Panics on a mul1 codebook mismatch — this transcription is
    /// cb2-only (the census: the Qwen4 pack is uniformly mul1).
    pub fn from_ring(
        trellis_u16: &[u16],
        suh: Vec<f32>,
        svh: Vec<f32>,
        k_bits: u8,
        in_features: usize,
        out_features: usize,
    ) -> Self {
        assert!((1..=8).contains(&k_bits), "K {k_bits} outside 1..8");
        assert!(
            in_features.is_multiple_of(128) && out_features.is_multiple_of(128),
            "T2 requires 128-aligned shapes"
        );
        let tiles_in = in_features / 16;
        let tiles_out = out_features / 16;
        let words = 16 * k_bits as usize;
        assert_eq!(
            trellis_u16.len(),
            tiles_in * tiles_out * words,
            "trellis length vs shape"
        );
        assert_eq!(suh.len(), in_features, "suh len");
        assert_eq!(svh.len(), out_features, "svh len");
        let ring_bits = 256 * k_bits as usize;
        let mut vals = vec![0.0f32; tiles_in * tiles_out * 256];
        for tile in 0..tiles_in * tiles_out {
            let t = &trellis_u16[tile * words..(tile + 1) * words];
            // LE u32 view: word w = u16[2w] | u16[2w+1] << 16
            let mut u32s = vec![0u32; words / 2];
            for (w, uv) in u32s.iter_mut().enumerate() {
                *uv = (t[2 * w] as u32) | ((t[2 * w + 1] as u32) << 16);
            }
            // stream bit p: u32 word p/32, bit 31 - p%32
            let bit = |p: usize| -> u32 { (u32s[p / 32] >> (31 - p % 32)) & 1 };
            let out = &mut vals[tile * 256..(tile + 1) * 256];
            for (step, out_v) in out.iter_mut().enumerate() {
                let end = k_bits as usize * (step + 1);
                // the 16-bit window [end-16, end) wraps the ring (the first
                // steps reach back into the tile's own tail)
                let start = end + ring_bits - 16;
                let mut code: u32 = 0;
                for i in 0..16usize {
                    code |= bit((start + i) % ring_bits) << (15 - i);
                }
                let prod = code.wrapping_mul(MUL1_M);
                let byte_sum = (prod & 0xFF)
                    + ((prod >> 8) & 0xFF)
                    + ((prod >> 16) & 0xFF)
                    + ((prod >> 24) & 0xFF);
                // float(2^23 + byte_sum) - MAGIC_F = exact float(byte_sum - 510)
                *out_v = f32::from_bits(MAGIC_U + byte_sum) - MAGIC_F;
            }
        }
        Self {
            vals,
            tiles_out,
            k_bits,
            suh,
            svh,
            in_features,
            out_features,
        }
    }

    /// The derived `pick_ksplit` (`exl3_gemv_fp32.cu:2297-2320` + the wave
    /// fast path; the occ ≥ 16 assumption validated by the anchor ledger).
    pub fn derive_ksplit(&self) -> usize {
        let kchunks = self.in_features / 128;
        let nb128 = self.out_features / 128;
        let ceil_div = |a: usize, b: usize| a.div_ceil(b);
        let min_ks = ceil_div(kchunks, 64); // MAX_KC_PER_SLICE = 64, M = 1
        let max_ks = kchunks.min(32);
        let ks0 = if nb128 >= 3 * 128 && min_ks == 1 {
            1
        } else {
            let ks_want = ceil_div(3 * 128, nb128.max(1)).min(max_ks).max(min_ks);
            let max_kc = ceil_div(kchunks, ks_want);
            ceil_div(kchunks, max_kc).clamp(min_ks, max_ks)
        };
        // the wave fast path: pref boost only fires when max_kc0 > 16, and the
        // boost needs device occupancy — the anchor ledger pinned every Qwen4
        // shape at ks0 (none boosted), so ks0 is the derived answer here.
        ks0
    }

    /// The T2 m==1 forward. `x` = the fp16 activations (`[in_features]`),
    /// `out_fp32` selects the C dtype. The output is the raw C bytes' values
    /// (f32) or the fp16-rounded values (callers pack them to LE u16).
    pub fn forward_m1(&self, x: &[f16]) -> Vec<f32> {
        let kchunks = self.in_features / 128;
        let ksplit = self.derive_ksplit().min(kchunks);
        self.forward_m1_with_ksplit(x, ksplit)
    }

    /// [`Self::forward_m1`] at an EXPLICIT ksplit — the T6 bundle entry
    /// (plan 643 B1 stage-1): the mgemm's ksplit is BUNDLE-derived
    /// (`pick_ksplit_wave` over `total_nb128 = bszm_out · chunks_per_slice`,
    /// `exl3_gemv_fp32.cu:2581`), and the slice boundaries
    /// (`kc0 = kchunks·s/ksplit`, `:1348`) differ from the per-matrix
    /// derivation, so the per-matrix accumulation must run at the bundle's
    /// ksplit to reproduce the vendor fold order.
    pub fn forward_m1_with_ksplit(&self, x: &[f16], ksplit: usize) -> Vec<f32> {
        assert_eq!(x.len(), self.in_features, "x len");
        let kchunks = self.in_features / 128;
        let nb128 = self.out_features / 128;
        let ksplit = ksplit.min(kchunks);

        let mut totals = vec![0.0f32; nb128 * 128];
        for s in 0..ksplit {
            let kc0 = kchunks * s / ksplit;
            let kc1 = kchunks * (s + 1) / ksplit;
            let nchunks = kc1 - kc0;
            let nrows = nchunks * 8;
            let (a_flat, sum_a) = self.stage_input_had(x, kc0, kc1);
            let aff = K_RESID * sum_a;

            if self.k_bits <= 4 {
                // gemv_4tile_accum: warp = wk*2 + wn; the k-rows split by wk;
                // 4 accum8 calls per k-row; the fold = (wk0 + wk1) then one
                // fmaf(K_INV, ., aff).
                let mid = nrows >> 1;
                // acc[wn, wk, block, lane, {fa0, fa1}]
                let mut acc = vec![0.0f32; 2 * 2 * nb128 * 32 * 2];
                let at = |wn: usize, wk: usize, b: usize, l: usize, fa: usize| {
                    ((wn * 2 + wk) * nb128 + b) * 64 + l * 2 + fa
                };
                for warp in 0..4usize {
                    let (wk, wn) = (warp >> 1, warp & 1);
                    let r_begin = if wk == 1 { mid } else { 0 };
                    let r_end = if wk == 1 { nrows } else { mid };
                    for kb in r_begin..r_end {
                        let krow = kc0 * 8 + kb;
                        let trow = krow * self.tiles_out;
                        for i in 0..4usize {
                            // the call's 4 a-values (k 2i, 2i+1, 8+2i, 9+2i)
                            let av = [
                                a_flat[kb * 16 + 2 * i],
                                a_flat[kb * 16 + 2 * i + 1],
                                a_flat[kb * 16 + 8 + 2 * i],
                                a_flat[kb * 16 + 9 + 2 * i],
                            ];
                            for b in 0..nb128 {
                                for lane in 0..32usize {
                                    let tile = trow + 8 * b + wn * 4 + (lane >> 3);
                                    let base = tile * 256 + 32 * (lane & 7) + 8 * i;
                                    for fa in 0..2usize {
                                        let code0 = if fa == 0 { 0 } else { 4 };
                                        let ai = at(wn, wk, b, lane, fa);
                                        let mut run = acc[ai];
                                        for j in 0..4 {
                                            run = av[j].mul_add(self.vals[base + code0 + j], run);
                                        }
                                        acc[ai] = run;
                                    }
                                }
                            }
                        }
                    }
                }
                // fold: per column, (wk0 + wk1) then fmaf(K_INV, ., aff)
                for wn in 0..2usize {
                    for b in 0..nb128 {
                        for lane in 0..32usize {
                            let col = 64 * wn + 16 * (lane >> 3) + (lane & 7);
                            for fa in 0..2usize {
                                let w0 = acc[at(wn, 0, b, lane, fa)];
                                let w1 = acc[at(wn, 1, b, lane, fa)];
                                let partial = K_INV.mul_add(w0 + w1, aff);
                                totals[b * 128 + col + 8 * fa] += partial;
                            }
                        }
                    }
                }
                continue;
            }

            // K>=5: gemv_pair_accum
            // acc[block, warp, lane, acc_i]: four chains per lane
            // (ia0, ia1 = tile A cols q / q+8; ib0, ib1 = tile B).
            let mut acc = vec![0.0f32; nb128 * 4 * 32 * 4];
            let mut avals = [[0.0f32; 32]; 4];
            for kb in 0..nrows {
                let krow = kc0 * 8 + kb;
                let trow = krow * self.tiles_out;
                for j in 0..4 {
                    for (lane, av) in avals[j].iter_mut().enumerate() {
                        let r = lane & 3;
                        let kofs = match j {
                            0 => 0,
                            1 => 1,
                            2 => 8,
                            _ => 9,
                        };
                        *av = a_flat[kb * 16 + 2 * r + kofs];
                    }
                }
                for warp in 0..4usize {
                    for acc_i in 0..4usize {
                        let code0 = if acc_i == 0 || acc_i == 2 { 0 } else { 4 };
                        for b in 0..nb128 {
                            let tile = trow + 8 * b + 2 * warp + if acc_i >= 2 { 1 } else { 0 };
                            for lane in 0..32usize {
                                let base = tile * 256 + 8 * lane + code0;
                                let ai = ((b * 4 + warp) * 32 + lane) * 4 + acc_i;
                                let mut run = acc[ai];
                                for j in 0..4 {
                                    run = avals[j][lane].mul_add(self.vals[base + j], run);
                                }
                                acc[ai] = run;
                            }
                        }
                    }
                }
            }
            // xor quad folds per (block, warp, acc): ((c0+c1)+(c2+c3))
            for b in 0..nb128 {
                for w in 0..4usize {
                    for a in 0..4usize {
                        for q in 0..8usize {
                            let at = |l: usize| acc[((b * 4 + w) * 32 + q * 4 + l) * 4 + a];
                            let c0 = at(0);
                            let c1 = at(1);
                            let c2 = at(2);
                            let c3 = at(3);
                            let t1 = c0 + c1;
                            let t2 = c2 + c3;
                            let fold = t1 + t2;
                            let col = 32 * w + q + 8 * a;
                            let partial = K_INV.mul_add(fold, aff);
                            totals[b * 128 + col] += partial;
                        }
                    }
                }
            }
        }

        // output Hadamard per block + svh + store
        let mut out = vec![0.0f32; self.out_features];
        for b in 0..nb128 {
            let mut v = [[0.0f32; 4]; 32];
            for lane in 0..32usize {
                for i in 0..4usize {
                    v[lane][i] = totals[b * 128 + lane * 4 + i];
                }
            }
            had128_reg(&mut v);
            for lane in 0..32usize {
                for i in 0..4usize {
                    let col = b * 128 + lane * 4 + i;
                    out[col] = v[lane][i] * self.svh[col];
                }
            }
        }
        out
    }

    /// `stage_input_had` over chunks `[kc0, kc1)`: the fp32-resident input
    /// Hadamard + the block-wide sum tree. Returns the staged `a'` (the
    /// slice's chunks, flat) and `sum_a`.
    fn stage_input_had(&self, x: &[f16], kc0: usize, kc1: usize) -> (Vec<f32>, f32) {
        let n = kc1 - kc0;
        let mut a = vec![0.0f32; n * 128];
        for i in 0..n * 128 {
            let g = kc0 * 128 + i;
            a[i] = x[g].to_f32() * self.suh[g];
        }
        // had128 per chunk (lane = elements 4l..4l+4)
        for ch in 0..n {
            let mut v = [[0.0f32; 4]; 32];
            for lane in 0..32usize {
                for i in 0..4usize {
                    v[lane][i] = a[ch * 128 + lane * 4 + i];
                }
            }
            had128_reg(&mut v);
            for lane in 0..32usize {
                for i in 0..4usize {
                    a[ch * 128 + lane * 4 + i] = v[lane][i];
                }
            }
        }
        // sum_a: warp w sums chunks w, w+4, ...; per-lane ((v0+v1)+v2)+v3
        let mut ws = [0.0f32; 4];
        for w in 0..4usize {
            let mut lane_sums = [0.0f32; 32];
            let mut ch = w;
            while ch < n {
                for lane in 0..32usize {
                    let b = ch * 128 + lane * 4;
                    let s0 = a[b] + a[b + 1];
                    let s1 = s0 + a[b + 2];
                    let s2 = s1 + a[b + 3];
                    lane_sums[lane] += s2;
                }
                ch += 4;
            }
            // xor butterfly o = 16, 8, 4, 2, 1
            let mut t = lane_sums;
            let mut mask = 16usize;
            while mask > 0 {
                let mut nt = [0.0f32; 32];
                for lane in 0..32usize {
                    nt[lane] = t[lane] + t[lane ^ mask];
                }
                t = nt;
                mask >>= 1;
            }
            ws[w] = t[0];
        }
        let total = ((ws[0] + ws[1]) + ws[2]) + ws[3];
        (a, total)
    }
}

// ——————————————————————————————————————————————————————————————————————
// The T6 bundle arm (plan 643 B1 stage-1): the fp32-exact MGEMM over a
// sliced 2-matrix bundle (`exl3_mgemm_fp32_kernel`, `:1294-1489`) — the
// GDN qkv/z pair with the FUSED conv1d epilogue (`epilogue_had128_conv1d`,
// `:822-1009`) and the shared gate/up pair with plain half-C stores.
// ——————————————————————————————————————————————————————————————————————

/// One sliced 2-matrix bundle's vendor state: two [`VendorLinear`] matrices
/// sharing `size_k`, the codebook and the input x, plus the BUNDLE-derived
/// ksplit (`pick_ksplit_wave` over `total_nb128 = bszm_out ·
/// chunks_per_slice`, `:2581` — a different value than either matrix's
/// per-matrix derivation).
pub struct VendorBundle {
    mats: [VendorLinear; 2],
    ksplit: usize,
}

impl VendorBundle {
    /// Build from two ring-decoded matrices. Loud on a shared-shape
    /// violation (a bundle with differing size_k or K never dispatched on
    /// the vendor — the census: both Qwen4 bundle classes are K6 uniform).
    pub fn new(m0: VendorLinear, m1: VendorLinear) -> Self {
        assert_eq!(m0.in_features, m1.in_features, "bundle size_k mismatch");
        assert_eq!(m0.k_bits, m1.k_bits, "bundle K mismatch");
        let kchunks = m0.in_features / 128;
        let max_n = m0.out_features.max(m1.out_features);
        let total_nb128 = 2 * (max_n / 128);
        let ksplit = derive_bundle_ksplit(kchunks, total_nb128);
        Self {
            mats: [m0, m1],
            ksplit,
        }
    }

    /// The bundle ksplit (`derive_bundle_ksplit`'s answer; disclosed for
    /// the plan's ledger).
    pub fn ksplit(&self) -> usize {
        self.ksplit
    }

    /// The mgemm forward: per matrix, the fp32-exact accumulation at the
    /// BUNDLE ksplit, then the fp32 output Hadamard + svh scale. The result
    /// is the PRE-C-STORE value per matrix — the caller applies each
    /// matrix's C semantics (the fused-conv input, the fp32 `s_z` store,
    /// or the one-RN-to-fp16 `gu` store), exactly as the kernel's
    /// `finish_m1` branches per matrix (`:1381-1396`).
    pub fn forward(&self, x: &[f16]) -> [Vec<f32>; 2] {
        [
            self.mats[0].forward_m1_with_ksplit(x, self.ksplit),
            self.mats[1].forward_m1_with_ksplit(x, self.ksplit),
        ]
    }
}

/// The bundle ksplit: `pick_ksplit_chunks`' fast path (the wave refinement's
/// ks0; the pref-boost branch never fires at `max_kc0 <= 16`, which both
/// Qwen4 bundle classes satisfy — the same occupancy argument the T2 ledger
/// validated per shape, `num_sms = 128` the oracle 4090, occ >= 16
/// assumed). `exl3_gemv_fp32.cu:2258-2273`.
pub fn derive_bundle_ksplit(kchunks: usize, total_nb128: usize) -> usize {
    let ceil_div = |a: usize, b: usize| a.div_ceil(b);
    let min_ks = ceil_div(kchunks, 64); // MAX_KC_PER_SLICE / M, M = 1
    let max_ks = kchunks.min(32); // max_ks_ws is workspace-huge at these shapes
    assert!(max_ks >= min_ks, "no legal bundle ksplit");
    if total_nb128 >= 3 * 128 && min_ks == 1 {
        1
    } else {
        let ks_want = ceil_div(3 * 128, total_nb128.max(1))
            .min(max_ks)
            .max(min_ks);
        let max_kc = ceil_div(kchunks, ks_want);
        ceil_div(kchunks, max_kc).clamp(min_ks, max_ks)
    }
}

/// `__expf`'s exact-emulation candidate (the header caveat in
/// `scripts/i1305_t6_numpy.py`): the RN f32 mul by log2(e), then the
/// correctly-rounded 2^. The SFU ex2.approx residual (~2 ulp) is absorbed
/// by the bf16 output rounding in the overwhelming majority of values; the
/// residual class is the T6 lane's disclosed approximation.
fn expf_fast(x: f32) -> f32 {
    // The literal is the anchor-pinned CUDART_L2E_F spelling — f64::consts
    // LOG2_E cast to f32 is the same value, but the kernel quotes the
    // decimal, so the precision lint is deliberately declined here (the
    // T2 constants' documented divergence class).
    #[allow(clippy::excessive_precision, clippy::approx_constant)]
    const L2E: f32 = 1.442_695_040_888_963_4; // CUDART_L2E_F
    let t = x * L2E; // one RN f32 mul (:888's `__expf(-acc)` lowers to ex2(x·log2e))
    f64::exp2(t as f64) as f32
}

/// The FUSED conv1d epilogue transcription (`epilogue_had128_conv1d<1>`,
/// conv_bsz == 1, `!conv_history`, conv_K == 4 — the Qwen4 decode posture,
/// `:874-901`). `x` = the conv inputs (the fp32 Hadamard + svh values — the
/// fused arm never materializes a rounded qkv), `taps`/`state` = the exact
/// bf16-value f32 arrays (`[conv_dim × K]` row-major per channel),
/// `conv_out` = bf16-rounded f32 out, and the state window shifts in place
/// (`[os1, os2, os3, bf16(x)]` per channel, `:892-901`). The conv is
/// per-channel disjoint over the block grid, so the post-mgemm loop is
/// equivalent to the per-block epilogue.
pub fn vendor_conv1d_fused_into(
    conv_out: &mut [f32],
    x: &[f32],
    taps: &[f32],
    state: &mut [f32],
    conv_dim: usize,
    kernel: usize,
) {
    assert_eq!(
        kernel, 4,
        "the Qwen4 conv is K=4 (the K<=16 arm unexercised)"
    );
    assert_eq!(conv_out.len(), conv_dim);
    assert_eq!(x.len(), conv_dim);
    assert_eq!(taps.len(), conv_dim * kernel);
    assert_eq!(state.len(), conv_dim * kernel);
    for d in 0..conv_dim {
        // bf16 taps/state upconvert (the arrays already hold exact bf16
        // values as f32 — the loader's dense_f32 of the bf16 tensors and
        // the state-precision law keep them exact).
        let w = &taps[d * kernel..(d + 1) * kernel];
        let s = &mut state[d * kernel..(d + 1) * kernel];
        // os0 (the oldest window entry) is read by the hardware but its
        // value drops in the ring shift — never loaded here.
        let (_os0, os1, os2, os3) = (s[0], s[1], s[2], s[3]);
        let x3 = x[d];
        // acc = fmaf(w3, x3, fmaf(w2, x2, fmaf(w1, x1, fmaf(w0, x0, bias))))
        // — innermost first, x0 = os1 .. x2 = os3 (:882-887). No conv bias
        // on this pack (the loader never reads one; bias_d = 0.0f).
        let acc = w[3].mul_add(
            x3,
            w[2].mul_add(os3, w[1].mul_add(os2, w[0].mul_add(os1, 0.0))),
        );
        // SiLU: acc *= 1.0f / (1.0f + __expf(-acc)) — a correctly-rounded
        // f32 add + division (:888).
        let e = expf_fast(-acc);
        let acc = acc * (1.0f32 / (1.0f32 + e));
        conv_out[d] = half::bf16::from_f32(acc).to_f32(); // __float2bfloat16_rn (:889)
        // the ring write (:892-901): [os1, os2, os3, bf16(x3)]
        s[0] = os1;
        s[1] = os2;
        s[2] = os3;
        s[3] = half::bf16::from_f32(x3).to_f32();
    }
}

/// `had128_reg` + `shuffle_had_f4x32` on `[32 lanes][4 elems]` (fp32 order:
/// the in-register 4-butterfly, then the 5 xor-shuffle levels, then R_SCALE).
fn had128_reg(v: &mut [[f32; 4]; 32]) {
    let (v0, v1, v2, v3) = (
        v.map(|r| r[0]),
        v.map(|r| r[1]),
        v.map(|r| r[2]),
        v.map(|r| r[3]),
    );
    let s0: Vec<f32> = v0.iter().zip(&v1).map(|(a, b)| a + b).collect();
    let d0: Vec<f32> = v0.iter().zip(&v1).map(|(a, b)| a - b).collect();
    let s1: Vec<f32> = v2.iter().zip(&v3).map(|(a, b)| a + b).collect();
    let d1: Vec<f32> = v2.iter().zip(&v3).map(|(a, b)| a - b).collect();
    let mut h0: Vec<f32> = s0.iter().zip(&s1).map(|(a, b)| a + b).collect();
    let mut h1: Vec<f32> = d0.iter().zip(&d1).map(|(a, b)| a + b).collect();
    let mut h2: Vec<f32> = s0.iter().zip(&s1).map(|(a, b)| a - b).collect();
    let mut h3: Vec<f32> = d0.iter().zip(&d1).map(|(a, b)| a - b).collect();
    for mask in [1usize, 2, 4, 8, 16] {
        let step = |h: &Vec<f32>| -> Vec<f32> {
            (0..32)
                .map(|l| {
                    let o = h[l ^ mask];
                    if l & mask != 0 { o - h[l] } else { h[l] + o }
                })
                .collect()
        };
        h0 = step(&h0);
        h1 = step(&h1);
        h2 = step(&h2);
        h3 = step(&h3);
    }
    for l in 0..32usize {
        v[l] = [
            h0[l] * R_SCALE,
            h1[l] * R_SCALE,
            h2[l] * R_SCALE,
            h3[l] * R_SCALE,
        ];
    }
}
