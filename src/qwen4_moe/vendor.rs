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
/// `K_INV = __ushort_as_half(0x1eee)` (`exl3_gemv_fp32.cu:74`). `pub` for
/// the gates' expected-side probes.
// The float literals are the anchor-pinned exact spellings of the kernel's
// fp32 constants — truncating digits would break byte-exactness, so the
// excessive-precision lint is deliberately declined here (the documented
// divergence class).
#[allow(clippy::excessive_precision)]
pub const K_INV: f32 = 0.006_767_272_949_218_75;
/// `K_RESID = __ushort_as_half(0xc931) + 1534.0f * K_INV` (documented
/// provenance does not reproduce to the shown digits — the literal as
/// written is what the kernel uses; anchor-proven, plan 643 §6). `pub` for
/// the gates' expected-side probes.
#[allow(clippy::excessive_precision)]
pub const K_RESID: f32 = -0.001_815_795_898_437_5;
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
    /// The ring-decoded weight values — `pub` for the gates' expected-side
    /// probes (the raw sums they mirror read this array directly).
    pub vals: Vec<f32>,
    tiles_out: usize,
    k_bits: u8,
    pub(crate) suh: Vec<f32>,
    pub(crate) svh: Vec<f32>,
    pub in_features: usize,
    pub out_features: usize,
}

impl VendorLinear {
    /// The input-side Hadamard scales — `pub` for the gates' probes.
    pub fn suh(&self) -> &[f32] {
        &self.suh
    }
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
/// `pub` for the gates' expected-side computation (the T5 wiring gates
/// mirror the reduce's per-slot law with it).
pub fn had128_reg(v: &mut [[f32; 4]; 32]) {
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

// ——————————————————————————————————————————————————————————————————————
// The T5 arm (plan 643 B1 stage-2): the vendor MoE decode path — the DP4A
// kernels (`exl3_moe_coop_dp4a_{a,b}_kernel`, BSZ1=true), the DECODE twin.
// The census row's MMA coop kernels are the bsz>=3 twin (the premise
// correction, recorded in the plan + the oracle header): the dp4a path is
// selected FIRST at `exl3_moe_coop.cu:184` (`p.bsz == 1`), and the
// pre-ladder fp32_try_launch needs topk==1 (Qwen4 topk=8 declines).
// ——————————————————————————————————————————————————————————————————————

/// The dp4a tile geometry, narrow (BSZ1) — `pick_dp4a_wide` returns false
/// at bsz1 before any cc test (`exl3_moe_coop_dp4a.cu:985`), so the narrow
/// constants hold on EVERY platform at decode. (`DP4A_WARPS` = 8 names the
/// kernel's 256-thread block; this transcription reads only the derived
/// WKK/TCOLS.)
const DP4A_WKK: usize = 8; // DP4A_WARPS / wn, wn = 1 narrow
const DP4A_TCOLS: usize = 64;

/// `moe_coop_pick_ksplit`'s fast path (`exl3_moe_coop.cu:104-112`,
/// `EXL3_MOE_COOP_KSPLIT` unset; `num_sms` = the oracle 4090's 128, the
/// T2-ledger assumption class; `max_split` never binds below want/kcap on
/// the 35B shapes — slots_max = _bszn_cap()·topk ≥ slots).
pub fn derive_moe_ksplit(base: usize, kslices: usize, num_sms: usize) -> usize {
    let want = num_sms.div_ceil(base.max(1));
    let kcap = (kslices / 64).max(1);
    want.min(kcap).max(1)
}

/// One routed expert's vendor state: the three ring-decoded matrices
/// (gate/up `[d→mi]`, down `[mi→d]`) and their Hadamard scales. The stage
/// ksplits are DERIVED per call (`ksplits_for`) — launch-wide inputs, not
/// stored state.
pub struct VendorMoEExpert {
    pub(crate) gate: VendorLinear,
    pub(crate) up: VendorLinear,
    pub(crate) down: VendorLinear,
}

impl VendorMoEExpert {
    /// Build from the three ring-decoded linears. Loud on a mixed-K/cb
    /// triple (the pack census: the routed experts are uniformly K4 mul1 —
    /// the coop launch TORCH_CHECKs gate/up share K, `:276`).
    pub fn new(gate: VendorLinear, up: VendorLinear, down: VendorLinear) -> Self {
        assert_eq!(gate.in_features, up.in_features, "moe gate/up size_k");
        assert_eq!(gate.k_bits, up.k_bits, "moe gate/up K");
        assert_eq!(down.in_features, up.out_features, "moe down in == I");
        assert_eq!(down.out_features, gate.in_features, "moe down out == Hi");
        // The decode dispatch (bsz=1, slots=topk): base_a = slots·2·(mi/64),
        // base_b = slots·(d/64). The ksplit derivation needs `slots` — the
        // TOPK — which the caller pins via [`Self::ksplits_for`]; the 35B's
        // derivation lands at 1 for every topk ≤ 8 (want = 128/… ≥ 1, kcap
        // = max(128/64,1) = 2 / max(32/64,1) = 1), so it is computed per
        // forward instead of stored.
        Self { gate, up, down }
    }

    /// The derived ksplits at the dispatch's (slots, num_sms) — disclosed
    /// for the plan's ledger (both stages 1 on the 35B decode shapes).
    pub fn ksplits_for(&self, slots: usize, num_sms: usize) -> (usize, usize) {
        let mi = self.gate.out_features;
        let d = self.gate.in_features;
        let base_a = slots * 2 * (mi / DP4A_TCOLS);
        let base_b = slots * (d / DP4A_TCOLS);
        (
            derive_moe_ksplit(base_a, self.gate.in_features / 16, num_sms)
                .min(self.gate.in_features / 128),
            derive_moe_ksplit(base_b, self.up.out_features / 16, num_sms)
                .min(self.up.out_features / 128),
        )
    }

    /// Per-slot accessors for the gates + the wiring (the three matrices'
    /// vendor state and their output-side scales).
    pub fn gate(&self) -> &VendorLinear {
        &self.gate
    }

    pub fn up(&self) -> &VendorLinear {
        &self.up
    }

    pub fn down(&self) -> &VendorLinear {
        &self.down
    }

    /// The gate/up matrices' OUTPUT-side (svh) scales — the handoff
    /// epilogue's per-matrix `g_svh`/`u_svh`.
    pub fn gate_svh(&self) -> &[f32] {
        &self.gate.svh
    }

    pub fn up_svh(&self) -> &[f32] {
        &self.up.svh
    }

    /// The down matrix's scales — the wiring's per-slot tables (the act
    /// staging's `d_suh` in `forward_slot`'s caller, the reduce's d_svh
    /// table). `pub` for the wiring dispatch + the gates.
    pub fn down_suh(&self) -> &[f32] {
        &self.down.suh
    }

    pub fn down_svh(&self) -> &[f32] {
        &self.down.svh
    }

    /// One slot's stage-A+B pipeline: the gate/up gemvs (half-C `gu`
    /// statics), the handoff epilogue (act_out half), and the down gemv
    /// (fp32 `d_out`) — the a/b kernels' per-slot work at BSZ1. `slots` =
    /// the launch's slot count (topk at decode — the ksplit derivation is
    /// launch-wide, `exl3_moe_coop.cu:220-224`). Returns (gu_g, gu_u,
    /// act_out, d_out), each stage's intermediate exposed for the
    /// byte-exact fixture comparison (the real wiring consumes only
    /// d_out).
    pub fn forward_slot(
        &self,
        x: &[f16],
        d_suh: &[f32],
        slots: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let (ksplit_a, ksplit_b) = self.ksplits_for(slots, 128);
        let gg = Self::gemv_bsz1(&self.gate, x, ksplit_a, false, true);
        let uu = Self::gemv_bsz1(&self.up, x, ksplit_a, false, true);
        let mi = self.gate.out_features;
        let mut act = vec![0.0f32; mi];
        vendor_moe_handoff_into(&mut act, &gg, &uu, &self.gate.svh, &self.up.svh, d_suh);
        // kernel B stages act_out DIRECTLY (unpack_h4, :861-868 — the a→b
        // handoff already rotated it; no suh, no hadamard at staging)
        let act16: Vec<f16> = act.iter().map(|&v| f16::from_f32(v)).collect();
        let dd = Self::gemv_bsz1(&self.down, &act16, ksplit_b, true, false);
        (gg, uu, act, dd)
    }

    /// The dp4a BSZ1 GEMV row-set for one slot: the narrow decomposition —
    /// groups of 64 columns, the WKK warps' slice chunks (contiguous,
    /// `exl3_moe_coop_dp4a.cu:449-451`), per-warp `sa` (`warp_sum_a_f32`,
    /// :175 — NOT T2's block-wide sum), the fa0/fa1 `mul_add` chains
    /// (:460-486, the a-order a(2r), a(2r+1), a(8+2r), a(9+2r)), the
    /// per-warp bias fold `fmaf(K_INV, fa, K_RESID·sa)` (:545-549), the
    /// sequential WKK cross-warp fold (:632-636), and the C store (one RN
    /// to fp16 when half-C, :654-656). `x` = the fp16 activations (the
    /// sequences differ per kernel: the a-kernel stages x·suh + had128
    /// (rotate_chunk_f32, :116-133); the b-kernel stages act_out RAW
    /// (unpack_h4, :861-868 — the handoff already rotated it). `rotated`
    /// selects the spelling.
    fn gemv_bsz1(
        vl: &VendorLinear,
        x: &[f16],
        ksplit: usize,
        c_f32: bool,
        rotated: bool,
    ) -> Vec<f32> {
        let kin = vl.in_features;
        let nout = vl.out_features;
        let tiles_out = nout / 16;
        let kslices_all = kin / 16;
        let groups = nout / DP4A_TCOLS;
        let mut out = vec![0.0f32; nout];
        for g in 0..groups {
            let col_base = g * DP4A_TCOLS;
            let mut red = vec![0.0f32; DP4A_WKK * DP4A_TCOLS];
            for (wi, (ks0, ks1)) in moe_warp_k_ranges(kslices_all, ksplit)
                .into_iter()
                .enumerate()
            {
                if ks1 <= ks0 {
                    continue;
                }
                // stage the warp's slice chunks — two kernel spellings:
                // a-kernel rotate_chunk_f32 (:116-133: x·suh f32, had128);
                // b-kernel raw unpack (:861-868: act_out values as-is).
                let c_lo = ks0 * 16 / 128;
                let c_hi = ks1 * 16 / 128 + usize::from((ks1 * 16) % 128 != 0);
                let mut staged = vec![0.0f32; (c_hi - c_lo) * 128];
                if rotated {
                    for c in c_lo..c_hi {
                        // rotate_chunk_f32: x·suh in f32, had128, R_SCALE —
                        // the same per-chunk values stage_input_had produces
                        let base = (c - c_lo) * 128;
                        let mut v = [[0.0f32; 4]; 32];
                        for lane in 0..32usize {
                            for i in 0..4usize {
                                let g = c * 128 + lane * 4 + i;
                                v[lane][i] = f32::from(x[g]) * vl.suh[g];
                            }
                        }
                        had128_reg(&mut v);
                        for lane in 0..32usize {
                            for i in 0..4usize {
                                staged[base + lane * 4 + i] = v[lane][i];
                            }
                        }
                    }
                } else {
                    // kernel B: raw unpack_h4 of act_out (:861-868) — the
                    // staged range's OWN slice (the staged buffer represents
                    // k-range [c_lo·128, c_hi·128); the raw values land at
                    // their global positions). The first landed form copied
                    // x[0..] — correct only while every warp's c_lo is 0
                    // (the fixture's kin=128), garbage for any warp past the
                    // first 128 elements (the real pack's kin=512, chunk=4).
                    for i in 0..staged.len() {
                        staged[i] = f32::from(x[c_lo * 128 + i]);
                    }
                }
                let a = &staged[(ks0 * 16 - c_lo * 128)..(ks1 * 16 - c_lo * 128)];
                // warp_sum_a_f32: per-lane strided sum + xor butterfly
                let mut lane_acc = [0.0f32; 32];
                for lane in 0..32usize {
                    let mut acc = 0.0f32;
                    let mut i = lane;
                    while i < a.len() {
                        acc += a[i];
                        i += 32;
                    }
                    lane_acc[lane] = acc;
                }
                let mut t = lane_acc;
                let mut mask = 16usize;
                while mask > 0 {
                    let mut nt = [0.0f32; 32];
                    for lane in 0..32usize {
                        nt[lane] = t[lane] + t[lane ^ mask];
                    }
                    t = nt;
                    mask >>= 1;
                }
                let sa = t[0];
                let aff = K_RESID * sa;
                // The per-lane fa chains (the kernel's per-lane fma
                // registers): lane l owns tile `col_base/16 + (l>>3)` of
                // the slice row (`bpl = bp + lane` strides the 4-tile
                // group, dp4a gemv_tile :444/:449) and consumes codes
                // `32·(l&7) + 8·r + {0..8}` per emit — code j<4 folds into
                // the col0 family with a-value av[j], code j≥4 into col0+8
                // with av[j−4]. The tile ROW is the SLICE `ks` (the
                // kernel's `bp + (ks−ks0)·slice_stride` advances one tile
                // row per slice; a chunk>1 warp walks rows), never the
                // warp's first slice. (The first landed form indexed the
                // tile by the EMIT and pinned the row at ks0 — a misread of
                // stream_4tiles the fixture gates could not see: the numpy
                // oracle shared it, and T5 has no real-bytes anchors. The
                // natural-basis gates below pin the repair against the
                // dense dequant.)
                let mut fa0 = [0.0f32; 32];
                let mut fa1 = [0.0f32; 32];
                for ks in ks0..ks1 {
                    let a_base = (ks - ks0) * 16;
                    // 4 emits per slice (stream_4tiles' integer-K spelling;
                    // the ring law makes every K reduce to it — the t2 K4
                    // anchors byte-pinned the window law incl. the wrap).
                    // Emit r of slice ks: k-elems {2r, 2r+1, 8+2r, 9+2r},
                    // the lane tile's code window 32·(l&7) + 8r.
                    for r in 0..4usize {
                        let a0 = a[a_base + 2 * r];
                        let a1 = a[a_base + 2 * r + 1];
                        let a2 = a[a_base + 8 + 2 * r];
                        let a3 = a[a_base + 9 + 2 * r];
                        let av = [a0, a1, a2, a3];
                        for lane in 0..32usize {
                            let tile = ks * tiles_out + col_base / 16 + (lane >> 3);
                            let base = tile * 256 + 32 * (lane & 7) + 8 * r;
                            for j in 0..4usize {
                                fa0[lane] = av[j].mul_add(vl.vals[base + j], fa0[lane]);
                                fa1[lane] = av[j].mul_add(vl.vals[base + 4 + j], fa1[lane]);
                            }
                        }
                    }
                }
                // the per-warp bias fold + red write: EVERY lane's col0
                // receives the same (fa0, fa1) — the kernel's fa regs are
                // per-lane but at nrows=1 the row's product chain is the
                // lane-IDENTICAL weight set (each lane owns distinct
                // columns; the fa0/fa1 here are those columns' values).
                let fa0p: Vec<f32> = fa0.iter().map(|f| K_INV.mul_add(*f, aff)).collect();
                let fa1p: Vec<f32> = fa1.iter().map(|f| K_INV.mul_add(*f, aff)).collect();
                for lane in 0..32usize {
                    let col0 = 16 * (lane >> 3) + (lane & 7);
                    red[wi * DP4A_TCOLS + col0] = fa0p[lane];
                    red[wi * DP4A_TCOLS + col0 + 8] = fa1p[lane];
                }
            }
            // the narrow cross-warp fold: WKK sequential adds (:632-636)
            let mut col_sum = vec![0.0f32; DP4A_TCOLS];
            for wi in 0..DP4A_WKK {
                for c in 0..DP4A_TCOLS {
                    col_sum[c] += red[wi * DP4A_TCOLS + c];
                }
            }
            out[col_base..col_base + DP4A_TCOLS].copy_from_slice(&col_sum);
        }
        if !c_f32 {
            for v in out.iter_mut() {
                *v = f16::from_f32(*v).to_f32();
            }
        }
        out
    }
}

/// The dp4a warp split (`exl3_moe_coop_dp4a.cu:449-451` per stage): the
/// stage's k range is [kslices·ks/ksplit, kslices·(ks+1)/ksplit); each of
/// the WKK warps takes chunk = ceil(range/WKK) slices from wk·chunk,
/// clipped. Returns [(ks0, ks1)] over all stages.
fn moe_warp_k_ranges(kslices_all: usize, ksplit: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(ksplit * DP4A_WKK);
    for ks in 0..ksplit {
        let k_begin = kslices_all * ks / ksplit;
        let k_end = kslices_all * (ks + 1) / ksplit;
        let kslices = k_end - k_begin;
        let chunk = kslices.div_ceil(DP4A_WKK);
        for wk in 0..DP4A_WKK {
            let ks0 = k_begin + wk * chunk;
            let ks1 = k_end.min(ks0 + chunk);
            out.push((ks0, ks1));
        }
    }
    out
}

/// `act_silu` (`exl3_moe_coop_kernel.cuh:104-108`): x · __fdividef(1, 1+e).
/// The `__fdividef` is div.approx (~2 ulp, no public bit-exact spec — the
/// same SFU class as `__expf`); the exact-emulation candidate here is the
/// correctly-rounded division (the oracle's spelling, the plan's disclosed
/// approximation, falsifiable at the diagnostic / the 4090 booking).
fn act_silu(x: f32) -> f32 {
    let e = expf_fast(-x);
    x * (1.0f32 / (1.0f32 + e))
}

/// The kernel-A chunk epilogue (`exl3_moe_coop_dp4a.cu:735-798`, ksplit_a=1
/// at the decode shapes so load_sum is the single fp16 partial): per slot
/// per 128-chunk — load half4, had128, ·svh for u and g; act_gate (gated
/// SiLU, limit 0 — Qwen4 never passes one, `block_sparse_mlp.py:165`);
/// ·d_suh; had128; store_h4 act_out one-RN-to-fp16.
pub fn vendor_moe_handoff_into(
    act_out: &mut [f32],
    gu_g: &[f32],
    gu_u: &[f32],
    g_svh: &[f32],
    u_svh: &[f32],
    d_suh: &[f32],
) {
    let n = act_out.len();
    assert_eq!(gu_g.len(), n, "moe handoff gu_g len");
    assert_eq!(gu_u.len(), n, "moe handoff gu_u len");
    assert_eq!(g_svh.len(), n, "moe handoff g_svh len");
    assert_eq!(u_svh.len(), n, "moe handoff u_svh len");
    assert_eq!(d_suh.len(), n, "moe handoff d_suh len");
    for c0 in (0..n).step_by(128) {
        let mut u = [[0.0f32; 4]; 32];
        let mut g = [[0.0f32; 4]; 32];
        for lane in 0..32usize {
            for i in 0..4usize {
                let col = c0 + lane * 4 + i;
                u[lane][i] = f16::from_f32(gu_u[col]).to_f32();
                g[lane][i] = f16::from_f32(gu_g[col]).to_f32();
            }
        }
        had128_reg(&mut u);
        had128_reg(&mut g);
        let mut a = [[0.0f32; 4]; 32];
        for lane in 0..32usize {
            for i in 0..4usize {
                let col = c0 + lane * 4 + i;
                let uv = u[lane][i] * u_svh[col];
                let gv = g[lane][i] * g_svh[col];
                // act_gate: silu(g) · u (limit == 0 — no clamp)
                a[lane][i] = act_silu(gv) * uv;
            }
        }
        for lane in 0..32usize {
            for i in 0..4usize {
                let col = c0 + lane * 4 + i;
                a[lane][i] *= d_suh[col];
            }
        }
        had128_reg(&mut a);
        for lane in 0..32usize {
            for i in 0..4usize {
                let col = c0 + lane * 4 + i;
                act_out[col] = f16::from_f32(a[lane][i]).to_f32();
            }
        }
    }
}

/// The kernel-B token reduction + shared merge (`:930-985`, the b-kernel's
/// chunk stage):
///
/// - per 128-chunk — the per-slot d_out partial upconverted, had128,
///   `· d_svh[sj.local]` — **the per-slot local selects THAT SLOT'S
///   expert's own down-svh table** (`p.d_svh[sj.local]`; the real pack's
///   experts each carry their own scales — the first landed form took ONE
///   table, a fixture-shaped reading the wiring generalizes, the fixture's
///   experts share one table so its goldens are byte-identical under the
///   generalization at `locals = 0`),
/// - accumulated in SLOT order (the per-warp lanes fold sh_part in warp
///   order = slot order at WARPS=8, topk≤8),
/// - then the shared expert merge: `add_sigmoid_gate_proj` semantics
///   (`activation.cu:805` → the `add_sigmoid_proj_kernel_f` :430-475) —
///   the strided half-weight dot (per-thread `w·y` pair sums), the warp
///   xor tree + warp-order block sum (`reduction.cuh:87-100,145-171`),
///   `_sigmoid_fast_exp`, then `out += x·σ(dot)`.
///
/// `sh_gate_w=None` = the plain add (the kernel's arm at `:976`:
/// `gv = p.sh_gate_w ? sh_gate :
/// 1.0f`). The kernel's `p.d_bias[sj.local]` add arm (:942) is NOT
/// transcribed — the Qwen4 pack carries no expert down bias (the loader
/// never reads one; same disclosure class as the conv bias).
#[allow(clippy::too_many_arguments)]
pub fn vendor_moe_token_reduce_into(
    out_row: &mut [f32],
    d_out_slots: &[&[f32]],
    slot_weights_f16: &[f32],
    d_svh_tables: &[&[f32]],
    slot_locals: &[usize],
    sh_out: Option<&[f32]>,
    sh_gate_w: Option<&[f32]>,
    x_f16: Option<&[f16]>,
) {
    let n = out_row.len();
    assert_eq!(
        d_svh_tables.len(),
        slot_locals.len(),
        "moe reduce: one d_svh table per slot local"
    );
    for c0 in (0..n).step_by(128) {
        let mut acc = vec![0.0f32; 128];
        for (k, vals) in d_out_slots.iter().enumerate() {
            let loc = slot_locals[k];
            let d_svh = &d_svh_tables[loc];
            let mut v = [[0.0f32; 4]; 32];
            for lane in 0..32usize {
                for i in 0..4usize {
                    let col = c0 + lane * 4 + i;
                    v[lane][i] = vals[col];
                }
            }
            had128_reg(&mut v);
            for lane in 0..32usize {
                for i in 0..4usize {
                    let col = c0 + lane * 4 + i;
                    let vv = v[lane][i] * d_svh[col];
                    acc[lane * 4 + i] += slot_weights_f16[k] * vv;
                }
            }
        }
        if let (Some(sh), Some(gw), Some(x)) = (sh_out, sh_gate_w, x_f16) {
            // the gate scalar: NUM_THREADS_P=1024 ≥ dim, so thread t owns
            // exactly the pair (2t, 2t+1) — one `yw += w·y` per element
            // (independent mul, add); then block_reduce_sum_broadcast_f
            // (reduction.cuh:145-171): warp_reduce_sum_f's shfl_DOWN tree
            // (16..1, `v += v_{l+o}` — NOT xor), then warp 0 sums the
            // per-warp lanes (zero-padded to 32) through the same tree;
            // finally _sigmoid_fast_exp.
            let dim = x.len();
            let nt = dim / 2;
            let nwarps = nt.div_ceil(32);
            let mut per_thread = vec![0.0f32; nwarps * 32];
            for t in 0..nt {
                let w0 = f32::from(f16::from_f32(gw[2 * t]));
                let w1 = f32::from(f16::from_f32(gw[2 * t + 1]));
                let y0 = f32::from(x[2 * t]);
                let y1 = f32::from(x[2 * t + 1]);
                per_thread[t] = w0 * y0 + w1 * y1;
            }
            let mut warp_sums = vec![0.0f32; nwarps];
            for w in 0..nwarps {
                let mut lanes = per_thread[w * 32..(w + 1) * 32].to_vec();
                for o in [16usize, 8, 4, 2, 1] {
                    // shfl_down: v[l] += v[l + o] (upper lanes garbage;
                    // lane 0's value is the readout)
                    let shifted: Vec<f32> = lanes[o..].to_vec();
                    for l in 0..32usize {
                        lanes[l] += if l + o < 32 { shifted[l] } else { 0.0 };
                    }
                }
                warp_sums[w] = lanes[0];
            }
            let mut padded = [0.0f32; 32];
            padded[..nwarps].copy_from_slice(&warp_sums);
            for o in [16usize, 8, 4, 2, 1] {
                let shifted: Vec<f32> = padded[o..].to_vec();
                for l in 0..32usize {
                    padded[l] += if l + o < 32 { shifted[l] } else { 0.0 };
                }
            }
            let gdot = padded[0];
            let e = expf_fast(-gdot);
            let gv = 1.0f32 / (1.0f32 + e); // _sigmoid_fast_exp
            for lane in 0..32usize {
                for i in 0..4usize {
                    let col = c0 + lane * 4 + i;
                    acc[lane * 4 + i] += gv * sh[col];
                }
            }
        } else if let Some(sh) = sh_out {
            for lane in 0..32usize {
                for i in 0..4usize {
                    let col = c0 + lane * 4 + i;
                    acc[lane * 4 + i] += sh[col];
                }
            }
        }
        out_row[c0..c0 + 128].copy_from_slice(&acc);
    }
}
