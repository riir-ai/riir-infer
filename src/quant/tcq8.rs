//! TCQ8 — 8-state Ungerboeck bitshift trellis quantizer at 2.297 bpp, plus
//! the KM-15 calibration-stride sub-2-bpp arm (Issue 1352).
//!
//! Bounded transcription of `xirtus/soma` `crates/soma-runtime/src/
//! tcq8_trellis.rs` + the `fwht_block_inplace`/`round_bf16`/`dot_f32_simd`
//! helpers of its `zero_copy_weights.rs`, at pin
//! `18434255129a201df29032ecf5bc6cd6c7f56e92` (HEAD 2026-12-15, Apache-2.0 —
//! SPDX read on every transcribed file). This is the Issue-1352 league-cell
//! arm substrate: the pre-registered bars, falsifier and split-result rules
//! live in `.issues/1352_soma_trellis_quant_challenger.md`; NOTHING here
//! adopts their quality claims (hearsay-labeled small-model receipts) — the
//! cell adjudicates them.
//!
//! Transcription scope (G1 core + the cell's two arms; everything else in
//! their file is deliberately out):
//! - packed layer `PackedTcq8Layer` (2-bit `(b,q)` symbol stream + 3-bit
//!   init state + BF16 RMS scale per 64 weights = 2.296875 bpp),
//! - exact `O(N·8)` Viterbi encode over the Sylvester-128-rotated rows,
//! - 8×256 super-LUT decode + GEMV (4 weights per lookup),
//! - `km15_sub2bpp_1_65` / `sub2bpp_stride`: calibration-Hessian LDLQ
//!   quantize-to-DENSE (returns dequantized weights + bpp; 1.648 bpp at
//!   stride 2) — the cell's arm (b), no packed format of its own.
//!
//! Deliberately NOT transcribed: their KM-8/10/13/14 variants (KM-8 needs
//! their `alpha_evolve` search module — outside the arms), the E8 lattice
//! (adjudicated QuIP#-class prior art, comparator-only in the cell),
//! `tmac_ternary_gemv_zero_mul` (owned substrate: kernel_opt B20
//! `gemv_ternary_plane_lut`), their safetensors save/mmap/archive lanes
//! (the cell reads packed layers in memory).
//!
//! # Sibling-substrate note (why the FWHT is duplicated)
//!
//! `crate::deltanet::rotation::fwht_block_inplace` implements the same
//! unitary Walsh–Hadamard map but normalizes per butterfly (`×1/√2` each
//! step); the soma recipe normalizes once at the end of each block
//! (`×1/√B`). Same mathematical map, different f32 rounding history. The
//! transcription keeps soma's form verbatim in both encoder and decoder so
//! the module reproduces THEIR recipe semantics bit-for-bit (fixture parity,
//! future cross-verification against their receipt vectors); it is private
//! to this module and the `deltanet` lane is untouched.
//!
//! # Determinism
//!
//! Encode (Viterbi) and decode (LUT walk) are deterministic given the same
//! input bytes. The GEMV dot uses lane-pairwise NEON folds (their
//! `dot_f32_simd` verbatim): bit-stable per binary, NOT cross-platform
//! bit-stable — a LOCAL instrument per the Issue-940 law (nothing here
//! crosses the sync/quorum boundary; the cell rows are local reads).

use std::sync::OnceLock;

/// Errors from TCQ8 encode/decode (all loud, never a silent fallback).
#[derive(Debug, thiserror::Error)]
pub enum Tcq8Error {
    #[error("TCQ8 weights len {len} != {rows}*{cols}")]
    ShapeMismatch {
        len: usize,
        rows: usize,
        cols: usize,
    },
    #[error("TCQ8+Had128 requires cols divisible by 128, got {0}")]
    Not128Divisible(usize),
    #[error("TCQ8 GEMV dimension mismatch: x={x_len} vs cols={cols}, out={out_len} vs rows={rows}")]
    GemvMismatch {
        x_len: usize,
        out_len: usize,
        cols: usize,
        rows: usize,
    },
    #[error("TCQ8 KM-stride requires one_bit_stride >= 2, got {0}")]
    BadStride(usize),
    #[error("TCQ8 KM-stride calibration x len {x_len} != {n_calib}*{cols}")]
    CalibMismatch {
        x_len: usize,
        n_calib: usize,
        cols: usize,
    },
    #[error("FWHT requires length divisible by block {block}, got {len}")]
    FwhtLength { block: usize, len: usize },
}

/// Standard Normal `N(0, 1)` 8-level Lloyd-Max (`NF3`) centroids, partitioned into 4 Ungerboeck
/// cosets `D_c = { NF3[c], NF3[c + 4] }` for maximal intra-coset minimum distance.
/// (Transcription: verbatim from the pin — these ARE their recipe constants.)
const NF3_CENTROIDS: [f32; 8] = [
    -1.7479, -1.0500, -0.5006, -0.1748, 0.1748, 0.5006, 1.0500, 1.7479,
];

/// Compute Ungerboeck coset index `c ∈ 0..4` from `(prev_state ∈ 0..8, branch_bit b ∈ 0..2)`.
/// (Transcription: verbatim from the pin.)
#[inline(always)]
fn tcq8_coset(prev_state: usize, b: usize) -> usize {
    let p0 = prev_state & 3;
    let is_high = (prev_state >> 2) & 1;
    let parity = p0 & 1;
    if is_high == 0 {
        parity + 2 * b
    } else {
        parity + 2 * (1 - b)
    }
}

// ── Hadamard / bf16 / dot helpers (verbatim transcription) ─────────────

/// Round `f32` to `bf16` (round-to-nearest-even) and back to `f32`.
/// (Transcription: verbatim from their `zero_copy_weights.rs::round_bf16`.)
#[inline(always)]
fn round_bf16(v: f32) -> f32 {
    let b = v.to_bits();
    let lsb = (b >> 16) & 1;
    let rounded = b.wrapping_add(0x7FFF + lsb) & 0xFFFF_0000;
    f32::from_bits(rounded)
}

/// In-place normalized block-`B` Fast Walsh-Hadamard Transform (`H_B @ x`) for any power-of-two
/// block size — orthogonal and symmetric (`H_B * H_B = I_B`), `O(n log B)` adds/subs, zero heap
/// allocation, normalized ONCE per block by `1/√B` at the end (the soma recipe's rounding
/// history — see the module-level sibling note).
/// (Transcription: verbatim from their `fwht_block_inplace`, both cfg arms.)
fn fwht_block_inplace(x: &mut [f32], block_size: usize) -> Result<(), Tcq8Error> {
    if !block_size.is_power_of_two() || block_size == 0 {
        return Err(Tcq8Error::FwhtLength {
            block: block_size,
            len: usize::MAX,
        });
    }
    if !x.len().is_multiple_of(block_size) {
        return Err(Tcq8Error::FwhtLength {
            block: block_size,
            len: x.len(),
        });
    }
    let inv_sqrt_b = 1.0 / (block_size as f32).sqrt();
    for block in x.chunks_exact_mut(block_size) {
        let mut h = 1usize;
        while h < block_size {
            let step = h * 2;
            #[cfg(target_arch = "aarch64")]
            if h >= 4 {
                unsafe {
                    let ptr = block.as_mut_ptr();
                    let mut i = 0usize;
                    while i < block_size {
                        let mut j = 0usize;
                        while j < h {
                            let pa = ptr.add(i + j);
                            let pb = ptr.add(i + j + h);
                            let va = vld1q_f32(pa);
                            let vb = vld1q_f32(pb);
                            vst1q_f32(pa, vaddq_f32(va, vb));
                            vst1q_f32(pb, vsubq_f32(va, vb));
                            j += 4;
                        }
                        i += step;
                    }
                }
                h = step;
                continue;
            }
            let mut i = 0usize;
            while i < block_size {
                for j in i..(i + h) {
                    let a = block[j];
                    let b = block[j + h];
                    block[j] = a + b;
                    block[j + h] = a - b;
                }
                i += step;
            }
            h = step;
        }
        #[cfg(target_arch = "aarch64")]
        if block_size >= 4 {
            unsafe {
                let ptr = block.as_mut_ptr();
                let mut i = 0usize;
                while i < block_size {
                    let v = vld1q_f32(ptr.add(i));
                    vst1q_f32(ptr.add(i), vmulq_n_f32(v, inv_sqrt_b));
                    i += 4;
                }
            }
            continue;
        }
        for v in block.iter_mut() {
            *v *= inv_sqrt_b;
        }
    }
    Ok(())
}

/// Convenience wrapper: block-128 FWHT (the Had128 rotation).
#[inline]
fn fwht128_inplace(x: &mut [f32]) -> Result<(), Tcq8Error> {
    fwht_block_inplace(x, 128)
}

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::{
    vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vmulq_n_f32, vst1q_f32, vsubq_f32,
};

/// Lane-pairwise `f32` dot (NEON `vfma` 8-wide accumulators on aarch64, scalar otherwise).
/// (Transcription: verbatim from their `dot_f32_simd`, aarch64 + fallback arms;
/// the x86_64/avx2 arm is kept for cross-platform cell postures.)
fn dot_f32_simd(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let n = a.len();
        let mut i = 0usize;
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        while i + 8 <= n {
            let va0 = vld1q_f32(a.as_ptr().add(i));
            let vb0 = vld1q_f32(b.as_ptr().add(i));
            let va1 = vld1q_f32(a.as_ptr().add(i + 4));
            let vb1 = vld1q_f32(b.as_ptr().add(i + 4));
            acc0 = vfmaq_f32(acc0, va0, vb0);
            acc1 = vfmaq_f32(acc1, va1, vb1);
            i += 8;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < n {
            sum += *a.get_unchecked(i) * *b.get_unchecked(i);
            i += 1;
        }
        sum
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    unsafe {
        use std::arch::x86_64::*;
        let n = a.len();
        let mut i = 0usize;
        let mut acc = _mm256_setzero_ps();
        while i + 8 <= n {
            let va = _mm256_loadu_ps(a.as_ptr().add(i));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i));
            acc = _mm256_fmadd_ps(va, vb, acc);
            i += 8;
        }
        let mut tmp = [0.0f32; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
        let mut sum = tmp.iter().sum::<f32>();
        while i < n {
            sum += *a.get_unchecked(i) * *b.get_unchecked(i);
            i += 1;
        }
        sum
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "fma"
        )
    )))]
    {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }
}

// ── The super-LUT ──────────────────────────────────────────────────────

/// Precomputed `8 × 256` L1-cache Super-LUT for `TCQ8` decoding:
/// given `(start_state ∈ 0..8, packed_byte ∈ 0..256)` holding 4 consecutive 2-bit symbols,
/// returns `(4 decoded centroids, next_state)` in ONE lookup.
/// Table size: `8 × 256 × 20 B = 40 KiB`.
#[derive(Clone, Copy)]
struct Tcq8SuperEntry {
    w: [f32; 4],
    next_state: u8,
}

fn build_tcq8_super_lut_with_centroids(centroids: &[f32; 8]) -> Vec<Tcq8SuperEntry> {
    let mut table = Vec::with_capacity(8 * 256);
    for init_s in 0..8usize {
        for byte in 0..256usize {
            let mut st = init_s;
            let mut w = [0.0f32; 4];
            for (k, w_slot) in w.iter_mut().enumerate() {
                let sym = (byte >> (k * 2)) & 0b11;
                let b = sym >> 1;
                let q = sym & 1;
                let coset = tcq8_coset(st, b);
                *w_slot = centroids[coset + (q << 2)];
                st = ((st << 1) | b) & 7;
            }
            table.push(Tcq8SuperEntry {
                w,
                next_state: st as u8,
            });
        }
    }
    table.shrink_to_fit();
    table
}

fn default_super_lut() -> &'static Vec<Tcq8SuperEntry> {
    static LUT: OnceLock<Vec<Tcq8SuperEntry>> = OnceLock::new();
    LUT.get_or_init(|| build_tcq8_super_lut_with_centroids(&NF3_CENTROIDS))
}

// ── The packed layer ───────────────────────────────────────────────────

/// Packed `TCQ8_2b_g64_Had128` layer: `2.296875 bpp` = 2-bit `(b, q)` symbol stream
/// (16 bytes per 64 weights) + 1-byte 3-bit init state per 64 weights + 1 BF16 RMS
/// scale per 64 weights.
pub struct PackedTcq8Layer {
    pub rows: usize,
    pub cols: usize,
    /// 8-level trellis codebook (defaults to `NF3_CENTROIDS`).
    pub centroids: [f32; 8],
    /// 16 bytes per 64 weights (4 × 2-bit `(b, q)` symbols per byte).
    pub packed_symbols: Vec<u8>,
    /// 1 byte per 64 weights storing the initial 3-bit trellis state `s_0 ∈ 0..8`.
    pub init_states: Vec<u8>,
    /// 1 BF16 RMS scale (stored as the top 16 bits of the f32) per 64 weights.
    pub scales_bf16: Vec<u16>,
    pub avg_bpp: f64,
}

impl PackedTcq8Layer {
    /// Quantize `[rows, cols]` (`cols % 128 == 0`) with `Had128` + exact `O(N · 8)`
    /// Viterbi `TCQ8`. (Transcription: verbatim from the pin's `quantize_had128`.)
    pub fn quantize_had128(weights: &[f32], rows: usize, cols: usize) -> Result<Self, Tcq8Error> {
        if weights.len() != rows * cols {
            return Err(Tcq8Error::ShapeMismatch {
                len: weights.len(),
                rows,
                cols,
            });
        }
        if !cols.is_multiple_of(128) {
            return Err(Tcq8Error::Not128Divisible(cols));
        }
        let n_groups = rows * (cols / 64);
        let mut packed_symbols = Vec::with_capacity(n_groups * 16);
        let mut init_states = Vec::with_capacity(n_groups);
        let mut scales_bf16 = Vec::with_capacity(n_groups);

        let mut row_buf = vec![0.0f32; cols];
        // Viterbi DP tables for a 64-step, 8-state trellis
        let mut dp_prev_state = [[0u8; 8]; 64];
        let mut dp_sym = [[0u8; 8]; 64];

        for r in 0..rows {
            row_buf.copy_from_slice(&weights[r * cols..(r + 1) * cols]);
            fwht128_inplace(&mut row_buf)?;

            for g in 0..(cols / 64) {
                let grp = &row_buf[g * 64..(g + 1) * 64];
                let rms = (grp.iter().map(|v| v * v).sum::<f32>() / 64.0)
                    .sqrt()
                    .max(1e-7);
                let scale = round_bf16(rms);
                let inv_s = 1.0 / scale;
                scales_bf16.push((scale.to_bits() >> 16) as u16);

                let mut cost = [0.0f32; 8];
                for t in 0..64 {
                    let x = grp[t] * inv_s;
                    let mut next_cost = [f32::INFINITY; 8];
                    for s_next in 0..8 {
                        let b = s_next & 1;
                        let p0 = s_next >> 1;
                        let p1 = p0 + 4;
                        for &prev in &[p0, p1] {
                            let c = tcq8_coset(prev, b);
                            let v0 = NF3_CENTROIDS[c];
                            let v1 = NF3_CENTROIDS[c + 4];
                            let d0 = (x - v0) * (x - v0);
                            let d1 = (x - v1) * (x - v1);
                            let (q, step_err) = if d0 <= d1 { (0u8, d0) } else { (1u8, d1) };
                            let cand = cost[prev] + step_err;
                            if cand < next_cost[s_next] {
                                next_cost[s_next] = cand;
                                dp_prev_state[t][s_next] = prev as u8;
                                dp_sym[t][s_next] = ((b as u8) << 1) | q;
                            }
                        }
                    }
                    cost = next_cost;
                }

                // Backtrack the minimum-cost path across the 64 steps. The
                // strict `<` scan keeps the FIRST minimal state — the same
                // tie rule the recipe's backtrack depends on; kept verbatim.
                let mut cur = 0usize;
                let mut best_c = f32::INFINITY;
                #[allow(clippy::needless_range_loop)]
                for s in 0..8 {
                    if cost[s] < best_c {
                        best_c = cost[s];
                        cur = s;
                    }
                }
                let mut syms = [0u8; 64];
                for t in (0..64).rev() {
                    syms[t] = dp_sym[t][cur];
                    cur = dp_prev_state[t][cur] as usize;
                }
                init_states.push(cur as u8);

                // Pack 64 × 2-bit symbols into 16 bytes.
                for syms_chunk in syms.as_chunks::<4>().0 {
                    let byte = syms_chunk[0]
                        | (syms_chunk[1] << 2)
                        | (syms_chunk[2] << 4)
                        | (syms_chunk[3] << 6);
                    packed_symbols.push(byte);
                }
            }
        }

        // Exact rate: 2.0 (symbols) + 3/64 (init state) + 16/64 (BF16 scale) = 2.296875 bpp.
        let avg_bpp = 2.0 + (3.0 + 16.0) / 64.0;
        Ok(Self {
            rows,
            cols,
            centroids: NF3_CENTROIDS,
            packed_symbols,
            init_states,
            scales_bf16,
            avg_bpp,
        })
    }

    /// Decode GEMV `y = deq(W) @ H128 @ x` through the 8×256 super-LUT
    /// (4 weights per lookup) + lane-pairwise dot, row-parallel over
    /// `std::thread::scope` when `rows >= 256` (their decode posture — the
    /// G2b latency arm measures THIS shape, CPU NEON, per the recorded
    /// matched-backend decision in the issue).
    pub fn gemv_had128(&self, x: &[f32], out: &mut [f32]) -> Result<(), Tcq8Error> {
        let scales_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                self.scales_bf16.as_ptr() as *const u8,
                self.scales_bf16.len() * 2,
            )
        };
        tcq8_gemv_had128_raw(
            self.rows,
            self.cols,
            &self.centroids,
            &self.packed_symbols,
            &self.init_states,
            scales_bytes,
            x,
            out,
        )
    }
}

/// Shared super-LUT GEMV over raw byte slices (the decode hot path).
/// (Transcription: verbatim from the pin's `tcq8_gemv_had128_raw`.)
#[allow(clippy::too_many_arguments)]
fn tcq8_gemv_had128_raw(
    rows: usize,
    cols: usize,
    centroids: &[f32; 8],
    packed_symbols: &[u8],
    init_states: &[u8],
    scales_bf16_le: &[u8],
    x: &[f32],
    out: &mut [f32],
) -> Result<(), Tcq8Error> {
    if x.len() != cols || out.len() != rows {
        return Err(Tcq8Error::GemvMismatch {
            x_len: x.len(),
            out_len: out.len(),
            cols,
            rows,
        });
    }
    let lut: &[Tcq8SuperEntry] = if *centroids == NF3_CENTROIDS {
        default_super_lut()
    } else {
        // A custom codebook builds a fresh LUT per call (KM-8-class paths;
        // the base layer never hits this).
        &build_tcq8_super_lut_with_centroids(centroids)
    };

    let mut x_rot = x.to_vec();
    fwht128_inplace(&mut x_rot)?;
    let x_ref = &x_rot;
    let groups_per_row = cols / 64;

    let eval_rows = |row_start: usize, out_slice: &mut [f32]| {
        for (local_r, dst) in out_slice.iter_mut().enumerate() {
            let r = row_start + local_r;
            let mut acc = 0.0f32;
            let grp_base = r * groups_per_row;
            for g in 0..groups_per_row {
                let gi = grp_base + g;
                let sc_bits =
                    u16::from_le_bytes([scales_bf16_le[gi * 2], scales_bf16_le[gi * 2 + 1]]);
                let scale = f32::from_bits((sc_bits as u32) << 16);
                let mut state = init_states[gi] as usize;
                let sym_base = gi * 16;

                let mut w_buf = [0.0f32; 64];
                for bi in 0..16 {
                    let byte = packed_symbols[sym_base + bi] as usize;
                    let entry = lut[state * 256 + byte];
                    let base = bi * 4;
                    w_buf[base] = entry.w[0];
                    w_buf[base + 1] = entry.w[1];
                    w_buf[base + 2] = entry.w[2];
                    w_buf[base + 3] = entry.w[3];
                    state = entry.next_state as usize;
                }
                acc += dot_f32_simd(&w_buf, &x_ref[g * 64..(g + 1) * 64]) * scale;
            }
            *dst = acc;
        }
    };

    let n_threads = if rows >= 256 {
        std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(1)
    } else {
        1
    };
    if n_threads <= 1 {
        eval_rows(0, out);
    } else {
        let chunk = rows.div_ceil(n_threads);
        std::thread::scope(|s| {
            for (ti, out_chunk) in out.chunks_mut(chunk).enumerate() {
                let row_start = ti * chunk;
                s.spawn(move || eval_rows(row_start, out_chunk));
            }
        });
    }
    Ok(())
}

// ── KM-15: the sub-2-bpp calibration-stride arm (dense output) ─────────

/// Moonshot `KM-15`: `TCQ8` trellis + full-128 reversed-Hessian LDLQ + stride-2
/// 1-bit odd steps. Quantizes to DENSE dequantized weights (`rows × cols` f32,
/// original domain) + the exact bpp `1.6484375` — a packed-format-FREE arm: the
/// cell's PPL read consumes the dense dequantization directly.
/// (Transcription: verbatim from the pin's `quantize_had128_km15_sub2bpp_1_65`
/// → `quantize_had128_sub2bpp_stride` pair, stride fixed at 2.)
pub fn km15_sub2bpp_1_65(
    weights: &[f32],
    rows: usize,
    cols: usize,
    calib_x: &[f32],
    n_calib: usize,
) -> Result<(Vec<f32>, f64), Tcq8Error> {
    sub2bpp_stride(weights, rows, cols, calib_x, n_calib, 2)
}

/// The shared stride path behind KM-15/18: every `one_bit_stride`-th trellis
/// step quantizes against the 4-level `ODD_1BIT_COSET` (1 bit) instead of the
/// 8-level NF3 pair (2 bits); `base_rate = 2 − 1/stride`, plus 19/128 for
/// scale+init overhead.
/// (Transcription: verbatim from the pin's `quantize_had128_sub2bpp_stride`.)
#[allow(clippy::needless_range_loop)]
pub fn sub2bpp_stride(
    weights: &[f32],
    rows: usize,
    cols: usize,
    calib_x: &[f32],
    n_calib: usize,
    one_bit_stride: usize,
) -> Result<(Vec<f32>, f64), Tcq8Error> {
    if weights.len() != rows * cols {
        return Err(Tcq8Error::ShapeMismatch {
            len: weights.len(),
            rows,
            cols,
        });
    }
    if !cols.is_multiple_of(128) {
        return Err(Tcq8Error::Not128Divisible(cols));
    }
    if one_bit_stride < 2 {
        return Err(Tcq8Error::BadStride(one_bit_stride));
    }
    if calib_x.len() != n_calib * cols {
        return Err(Tcq8Error::CalibMismatch {
            x_len: calib_x.len(),
            n_calib,
            cols,
        });
    }
    let n_blocks = cols / 128;
    let mut x_rot = calib_x.to_vec();
    for n in 0..n_calib {
        fwht128_inplace(&mut x_rot[n * cols..(n + 1) * cols])?;
    }

    // Full 128×128 reversed Hessian per block.
    let mut block_factors: Vec<(Vec<f32>, [f32; 128])> = Vec::with_capacity(n_blocks);
    for blk in 0..n_blocks {
        let mut h = vec![0.0f64; 128 * 128];
        let inv_n = 1.0 / (n_calib.max(1) as f64);
        for n in 0..n_calib {
            let xb = &x_rot[n * cols + blk * 128..n * cols + (blk + 1) * 128];
            for i in 0..128 {
                let xi = xb[i] as f64;
                let row = &mut h[i * 128..(i + 1) * 128];
                for j in 0..=i {
                    row[j] += xi * (xb[j] as f64) * inv_n;
                }
            }
        }
        let mut diag_sum = 0.0f64;
        for i in 0..128 {
            diag_sum += h[i * 128 + i];
        }
        let damp = (0.015 * diag_sum / 128.0).max(1e-5);
        for i in 0..128 {
            h[i * 128 + i] += damp;
            for j in 0..i {
                h[j * 128 + i] = h[i * 128 + j];
            }
        }
        let mut l_rev = vec![0.0f64; 128 * 128];
        let mut d_rev = [0.0f64; 128];
        for j in 0..128 {
            let mut sum = h[(127 - j) * 128 + (127 - j)];
            for k in 0..j {
                sum -= l_rev[j * 128 + k] * l_rev[j * 128 + k] * d_rev[k];
            }
            d_rev[j] = sum.max(1e-8);
            l_rev[j * 128 + j] = 1.0;
            for i in (j + 1)..128 {
                let mut s = h[(127 - i) * 128 + (127 - j)];
                for k in 0..j {
                    s -= l_rev[i * 128 + k] * l_rev[j * 128 + k] * d_rev[k];
                }
                l_rev[i * 128 + j] = s / d_rev[j];
            }
        }
        let mut f_mat = vec![0.0f32; 128 * 128];
        let mut d_fwd = [0.0f32; 128];
        for t in 0..128 {
            d_fwd[t] = d_rev[127 - t] as f32;
            for k in 0..t {
                f_mat[t * 128 + k] = l_rev[(127 - k) * 128 + (127 - t)] as f32;
            }
        }
        block_factors.push((f_mat, d_fwd));
    }

    // 1-bit odd-step coset centroids: D0=-1.15, D1=-0.35, D2=+0.35, D3=+1.15.
    // Branching {D0, D2} = {-1.15, +0.35} and {D1, D3} = {-0.35, +1.15}
    // spans both signs with 1 bit.
    const ODD_1BIT_COSET: [f32; 4] = [-1.15, -0.35, 0.35, 1.15];
    const ALPHA_GRID: [f32; 5] = [0.80, 0.90, 1.00, 1.12, 1.25];

    let mut deq_all = vec![0.0f32; rows * cols];
    let mut row_buf = vec![0.0f32; cols];

    for r in 0..rows {
        row_buf.copy_from_slice(&weights[r * cols..(r + 1) * cols]);
        fwht128_inplace(&mut row_buf)?;

        for blk in 0..n_blocks {
            let b_slice = &row_buf[blk * 128..(blk + 1) * 128];
            let (ref f_mat, ref d_fwd) = block_factors[blk];
            let rms = (b_slice.iter().map(|v| v * v).sum::<f32>() / 128.0)
                .sqrt()
                .max(1e-7);

            let mut best_block_cost = f32::INFINITY;
            let mut best_deq = [0.0f32; 128];

            for &alpha in &ALPHA_GRID {
                let scale = round_bf16((rms * alpha).max(1e-7));
                let inv_s = 1.0 / scale;

                let mut state_cost = [0.0f32; 8];
                let mut state_err = [[0.0f32; 128]; 8];
                let mut state_rec = [[0.0f32; 128]; 8];

                for t in 0..128 {
                    let x_raw = b_slice[t] * inv_s;
                    let d_wt = d_fwd[t];
                    let is_1bit = (t % one_bit_stride) == (one_bit_stride - 1);
                    let mut next_cost = [f32::INFINITY; 8];
                    let mut next_err = [[0.0f32; 128]; 8];
                    let mut next_rec = [[0.0f32; 128]; 8];

                    for s_next in 0..8 {
                        let b = s_next & 1;
                        let p0 = s_next >> 1;
                        let p1 = p0 + 4;
                        for &prev in &[p0, p1] {
                            let mut fb = 0.0f32;
                            let f_row = &f_mat[t * 128..t * 128 + t];
                            let eh = &state_err[prev];
                            for k in 0..t {
                                fb += f_row[k] * eh[k];
                            }
                            let x_eff = x_raw - fb;
                            let c = tcq8_coset(prev, b);
                            let (v_hat, d_sq) = if is_1bit {
                                let v = ODD_1BIT_COSET[c];
                                (v, (v - x_eff) * (v - x_eff))
                            } else {
                                let v0 = NF3_CENTROIDS[c];
                                let v1 = NF3_CENTROIDS[c + 4];
                                let d0 = (v0 - x_eff) * (v0 - x_eff);
                                let d1 = (v1 - x_eff) * (v1 - x_eff);
                                if d0 <= d1 { (v0, d0) } else { (v1, d1) }
                            };
                            let cand = state_cost[prev] + d_sq * d_wt;
                            if cand < next_cost[s_next] {
                                next_cost[s_next] = cand;
                                next_err[s_next] = state_err[prev];
                                next_err[s_next][t] = v_hat - x_raw;
                                next_rec[s_next] = state_rec[prev];
                                next_rec[s_next][t] = v_hat * scale;
                            }
                        }
                    }
                    state_cost = next_cost;
                    state_err = next_err;
                    state_rec = next_rec;
                }

                // Same first-wins argmin tie rule as the packed encoder's
                // backtrack — kept verbatim (see the comment there).
                #[allow(clippy::needless_range_loop)]
                let mut best_s = 0usize;
                let mut bc = f32::INFINITY;
                for s in 0..8 {
                    if state_cost[s] < bc {
                        bc = state_cost[s];
                        best_s = s;
                    }
                }
                let total_h_loss = bc * scale * scale;
                if total_h_loss < best_block_cost {
                    best_block_cost = total_h_loss;
                    best_deq = state_rec[best_s];
                }
            }
            deq_all[r * cols + blk * 128..r * cols + (blk + 1) * 128].copy_from_slice(&best_deq);
        }
        fwht128_inplace(&mut deq_all[r * cols..(r + 1) * cols])?;
    }

    let base_rate = 2.0 - (1.0 / (one_bit_stride as f64));
    let bpp = base_rate + 19.0 / 128.0;
    Ok((deq_all, bpp))
}
