//! Issue 1370 T1 — the PULI_T1 SoA GEMV lane (cudarc + nvrtc, CUDA-only).
//!
//! The CPU blocked-quant path is `src/quant/puli_t1.rs` + the muse_glimmer
//! matvec (bench 1367/1369); this module is the GPU twin of `mul_mat` for
//! GGML type 43. The fork reference is `aliuider/llama.cpp` @ `80478e053`,
//! `ggml/src/ggml-cuda/puli_t1.cuh` (clone `.raw/puli-fork`).
//!
//! ## Layout contract (probe-verified + the 2026-12-26 interface pin)
//!
//! - **AoS block** (the file's shape): 29 B = `qs[26]` (130 base-3 trits at 5
//!   per byte; slots 128..130 pad 0) + `g[2]` (eight 2-bit gain indices,
//!   four per byte) + `s` (u8 log-scale code, factor `2^((s−128)/24)`).
//! - **SoA planes** (what the kernel consumes), indexed `bm = blk·rows + row`
//!   (COLUMN-major in (row, blk) — the fork's layout; device offset of plane
//!   c = `c · n`): `c[0..6]` u32 words, `tail` u16, `gain` u16, `bscale` f32.
//!   The repack RE-DIGITALIZES the 5-trit bytes and Q-MAPS each re-packed
//!   byte (`(b·256+242)/243`).
//! - **Decode: SWAR on ALL SIX words.** The repack's byte j of word c
//!   encodes elements {20c+j, 20c+j+4, …, 20c+j+16} high-digit-first, so
//!   swar gives `t[l] byte j = element(20c+4l+j)` and
//!   `dp4a(t[l], sx4[5c+l])` covers exactly elements 20c+4l..+4 — the fork's
//!   a-chain is element-aligned with swar (its production MAGIC=false combo).
//!   `magic` is a RAW-byte decoder: 1/243-exact on q-mapped words = garbage
//!   (verdict `4af90242`, measured over all 243 values on both sides).
//! - **bscale folds 0.02 EXACTLY ONCE**, host-side: the plane carries
//!   `0.02·exp2((s−128)/24)` and the kernel's gain LUT is the raw integers
//!   {31,43,56,74} = GAIN_LUT × 50 (0.02·50 = 1). The double-fold class
//!   reads every weight 50× too large (probe v10b/c: the uniform 50.000×
//!   dot/ref ratio).
//! - **Activations** (the pinned contract): FLAT q i8 bytes — window w at
//!   byte offset `32·w`, len K total — plus a SEPARATE ds-words array
//!   indexed by GLOBAL window number (0..K/32), f16 BITS (u16). NOT the
//!   fork's interleaved 36-byte `block_q8_1` struct; the kernel computes
//!   ssum16 itself from the staged bytes (the fork's kernel does too).
//! - **ref** is caller-side per-row f16 aux (the layer's `PuliAux.ref_`),
//!   never part of the repack output.
//!
//! ## Gate
//!
//! G1 (verdict-agreed, two comparisons): device vs mirrored-host association
//! `to_bits()` EQUAL (explicit mul_add at every fmaf site, sk=1) + device vs
//! the INDEPENDENT f64 dequantize reference at
//! `|got − ref| ≤ 1e-5 · Σ|wᵢ·xᵢ|`. The HOST half of that gate lives in this
//! module's tests and runs on ANY box — the green-zero lesson (the
//! CUDA-gated region compiles to nothing on macOS) is why the algebra is
//! ungated and only the device half carries `not(target_os = "macos")`. The
//! device kernel source + device G1 arms are the kernel lane's files
//! (`PULI_T1_GEMV_CUDA_SRC` + the device test), not this skeleton's.
//!
//! ## Skeleton scope (the 2026-12-26 split)
//!
//! This file: host repack + activation quant + the host-oracle math + the
//! host G1 tests. The kernel source, nvrtc compile, launcher, and device
//! test ride the kernel lane's landing in this same module (coordinated
//! through issue 1370; device items gate on
//! `all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos"))`).

use std::error::Error;
use std::fmt;

#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
use std::sync::Arc;

#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
use cudarc::driver::PushKernelArg;
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
use cudarc::driver::safe::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig,
};

/// Size of one PULI_T1 block in bytes (the fork's `block_puli_t1`; mirrors
/// the root crate's `quant::puli_t1::BLOCK_BYTES` as a BYTE-domain contract —
/// this module consumes raw block bytes, never the root's struct).
pub const PULI_T1_BLOCK_BYTES: usize = 29;

/// Elements per block (`QK_PULI_T1`).
pub const PULI_T1_BLOCK_SIZE: usize = 128;

/// The fork's gain LUT {0.62, 0.86, 1.12, 1.48} (f64 for the oracle).
pub(crate) const GAIN_LUT_F64: [f64; 4] = [0.62, 0.86, 1.12, 1.48];

/// The fork's branch-free gain LUT as raw integers: byte g of `0x4A382B1F`.
/// `{31, 43, 56, 74}` = GAIN_LUT × 50 — the 0.02 in the bscale plane cancels
/// these to the float LUT (fold ONCE, host-side).
#[inline]
pub fn gain_i(g: u32) -> i32 {
    ((0x4A382B1Fu32 >> (g << 3)) & 0xFF) as i32
}

/// The element's gain index per the CPU-reference rule: byte `g[el/64]`,
/// nibble `(el/16)%4` — the shift carries the BYTE selector (8·(el/64))
/// beside the nibble one. The `g16 >> 2k`-only spelling reads byte 0's
/// gains on the second half — the class the raw-byte rule forbids.
#[inline]
pub fn gain_idx_of(g16: u32, el: usize) -> usize {
    ((g16 >> (8 * (el / 64) + 2 * ((el / 16) % 4))) & 3) as usize
}

/// The repack's q-map: `(b·256 + 242) / 243` — spreads the 243 valid byte
/// values over 0..=255 so the swar serial chain (×3, take bits 8..10) divides
/// by 81/27/9/3 exactly. Injective on 0..=242.
#[inline]
pub fn qmap(bv: u32) -> u32 {
    (bv * 256).div_ceil(243)
}

/// The swar decode, host mirror of the fork's `puli_t1_decode20_swar` — the
/// ONLY decoder valid on q-mapped words (high-digit-first = element-aligned).
/// The wrapping arithmetic matches the fork's CUDA (no overflow checks there).
#[inline]
pub fn decode20_swar(w: u32) -> [u32; 5] {
    let mut q_even = w & 0x00FF00FF;
    let mut q_odd = (w >> 8) & 0x00FF00FF;
    let mut t = [0u32; 5];
    for (l, tl) in t.iter_mut().enumerate() {
        let p0 = q_even.wrapping_mul(3);
        let p1 = q_odd.wrapping_mul(3);
        *tl = ((p0 >> 8) & 0x00030003) | (p1 & 0x03000300);
        if l < 4 {
            q_even = p0 & 0x00FF00FF;
            q_odd = p1 & 0x00FF00FF;
        }
    }
    t
}

/// The tail decode, host mirror of `puli_t1_decode8_tail_swar` — the 8 digits
/// of elements 120..127 as two packed u32s. The repack packs EVEN elements
/// (120,122,124,126) at weights 81/27/9/3 into byte 0 and ODD elements into
/// byte 1; each byte's swar chain extracts high-first, and the packed lanes
/// interleave [b0_l0, b1_l0, b0_l1, b1_l1] = elements 120..123 (t0) /
/// 124..127 (t1) — exactly the fork's unpack order.
#[inline]
pub fn decode8_tail(tail: u16) -> (u32, u32) {
    let mut q0 = u32::from(tail & 0xFF);
    let mut q1 = u32::from(tail >> 8);
    let mut p = (q0.wrapping_mul(3), q1.wrapping_mul(3));
    let (d0, d1) = (p.0 >> 8, p.1 >> 8);
    q0 = p.0 & 0xFF;
    q1 = p.1 & 0xFF;
    p = (q0.wrapping_mul(3), q1.wrapping_mul(3));
    let (d2, d3) = (p.0 >> 8, p.1 >> 8);
    q0 = p.0 & 0xFF;
    q1 = p.1 & 0xFF;
    p = (q0.wrapping_mul(3), q1.wrapping_mul(3));
    let (d4, d5) = (p.0 >> 8, p.1 >> 8);
    q0 = p.0 & 0xFF;
    q1 = p.1 & 0xFF;
    p = (q0.wrapping_mul(3), q1.wrapping_mul(3));
    let (d6, d7) = (p.0 >> 8, p.1 >> 8);
    (
        d0 | (d1 << 8) | (d2 << 16) | (d3 << 24),
        d4 | (d5 << 8) | (d6 << 16) | (d7 << 24),
    )
}

/// The block log-scale factor: `exp2((s − 128) / 24)` (the fork's map; the
/// 0.02 gain folding happens in the bscale plane, never here).
#[inline]
pub fn puli_t1_log_scale(s: u8) -> f32 {
    f32::exp2((i32::from(s) - 128) as f32 / 24.0)
}

/// f16 bits → f32 (exact for normals AND subnormals — pure host math, the
/// same conversion the kernel's `cvt.f32.f16` performs).
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = (bits & 0x8000) as u32;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u32;
    let magnitude = if exp == 0 {
        // f16 subnormal: mant · 2^-24 (zero included).
        f32::from_bits((127 - 15 + 1) << 23) * mant as f32 * (1.0 / 1024.0)
    } else if exp == 31 {
        f32::INFINITY
    } else {
        // exp >= 1: the exponent BIAS subtraction is signed (exp 1..14 goes
        // negative; the u32 spelling underflowed in debug — the probe's
        // first host test caught it).
        f32::from_bits(((exp - 15 + 127) << 23) as u32 | (mant << 13))
    };
    if sign != 0 { -magnitude } else { magnitude }
}

/// f32 → f16 bits (RNE; subnormals CLAMP to the smallest normal, loudly —
/// the probe magnitude law: q8_1 ds scales never legitimately land there).
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = (((bits >> 23) & 0xFF) as i32) - 127 + 15;
    let mant = bits & 0x7F_FFFF;
    if exp >= 0x1F {
        return sign | 0x7C00;
    }
    if exp <= 0 {
        eprintln!("[puli_t1_cuda_raw] f16 subnormal encode requested — clamped (magnitude law)");
        return sign | 1;
    }
    let m = (mant >> 13) + ((mant >> 12) & 1);
    if m & 0x0400 != 0 {
        return sign | (((exp + 1) as u16) << 10);
    }
    sign | ((exp as u16) << 10) | (m as u16 & 0x03FF)
}

/// `__dp4a(a, b, c)`: per-byte signed int4 dot + add — host mirror.
#[inline]
pub fn dp4a(a: u32, b: u32, c: i32) -> i32 {
    let mut acc = c;
    for k in 0..4 {
        let av = ((a >> (8 * k)) & 0xFF) as u8 as i8 as i32;
        let bv = ((b >> (8 * k)) & 0xFF) as u8 as i8 as i32;
        acc += av * bv;
    }
    acc
}

/// The host repack output: the SoA planes + the ONCE-folded bscale plane.
/// Every plane is `rows · nblk` long, indexed `bm = blk·rows + row`.
#[derive(Debug, Clone)]
pub struct PuliT1SoaHost {
    pub rows: usize,
    pub nblk: usize,
    /// The six re-digitalized + q-mapped digit planes.
    pub c: [Vec<u32>; 6],
    /// The last 8 digits' packed pairs.
    pub tail: Vec<u16>,
    /// The eight 2-bit gain indices per block (byte 0 = elements 0..63).
    pub gain: Vec<u16>,
    /// `0.02 · exp2((s − 128) / 24)` — folded ONCE (the double-fold class
    /// reads every weight 50× too large).
    pub bscale: Vec<f32>,
    /// The raw u8 scale codes (the bscale plane's input; the float-LUT
    /// oracle reads `exp2((s−128)/24)` from these, never by inverting the
    /// folded product).
    pub scale_code: Vec<u8>,
}

/// Repack errors (shape + byte-domain).
#[derive(Debug)]
pub enum RepackError {
    /// `blocks.len()` != rows·nblk·29.
    ByteCount { got: usize, want: usize },
    /// A `qs` byte outside the codec's domain: `qs[0..25]` must be ≤ 242
    /// (5 base-3 digits) and `qs[25]` ≤ 26 (3 slots). The real GGUF's
    /// converter never emits beyond these; the repack's digit extraction
    /// would produce a digit of 3 (undefined for the kernel).
    ByteDomain {
        block: usize,
        byte: usize,
        value: u8,
    },
}

impl fmt::Display for RepackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RepackError::ByteCount { got, want } => {
                write!(
                    f,
                    "puli_t1 repack: byte count {got} != {want} (rows·nblk·29)"
                )
            }
            RepackError::ByteDomain { block, byte, value } => {
                write!(
                    f,
                    "puli_t1 repack: block {block} byte {byte} = {value} outside the codec domain (qs[0..25] ≤ 242, qs[25] ≤ 26)"
                )
            }
        }
    }
}

impl Error for RepackError {}

/// The host repack: AoS 29-byte blocks (row-major: `row`'s `nblk` blocks
/// contiguous — the file/gguf order) → the SoA planes + the folded bscale
/// plane. Host mirror of the fork's `puli_t1_repack_aos_to_soa_kernel` with
/// the bscale hoist (the kernel consumes the f32 plane directly — no
/// in-kernel exp2f, bit-parity with the host across toolchains).
///
/// Byte-domain ENFORCED (verdict r2 condition 1): `qs[0..25]` ≤ 242,
/// `qs[25]` ≤ 26 — a byte outside refuses typed (never a silent digit-of-3).
pub fn repack_puli_t1_blocks(
    blocks: &[u8],
    rows: usize,
    nblk: usize,
) -> Result<PuliT1SoaHost, RepackError> {
    let want = rows
        .checked_mul(nblk)
        .and_then(|n| n.checked_mul(PULI_T1_BLOCK_BYTES));
    if want != Some(blocks.len()) {
        return Err(RepackError::ByteCount {
            got: blocks.len(),
            want: want.unwrap_or(usize::MAX),
        });
    }
    let n = rows * nblk;
    let mut out = PuliT1SoaHost {
        rows,
        nblk,
        c: [
            vec![0u32; n],
            vec![0u32; n],
            vec![0u32; n],
            vec![0u32; n],
            vec![0u32; n],
            vec![0u32; n],
        ],
        tail: vec![0u16; n],
        gain: vec![0u16; n],
        bscale: vec![0f32; n],
        scale_code: vec![0u8; n],
    };
    for idx in 0..n {
        let row = idx / nblk;
        let blk = idx - row * nblk;
        let bm = blk * rows + row;
        let b = &blocks[idx * PULI_T1_BLOCK_BYTES..(idx + 1) * PULI_T1_BLOCK_BYTES];
        let qs = &b[0..26];
        // Byte-domain gate.
        for (bi, &v) in qs.iter().enumerate() {
            let cap = if bi < 25 { 242 } else { 26 };
            if u32::from(v) > cap {
                return Err(RepackError::ByteDomain {
                    block: idx,
                    byte: bi,
                    value: v,
                });
            }
        }
        // Re-digitalize: d[j] = element j's base-3 digit (the fork's
        // magic-division extractors on the RAW bytes — valid there).
        let mut d = [0u8; 128];
        for bi in 0..25 {
            let v = u32::from(qs[bi]);
            let q1 = (v * 171) >> 9;
            let q2 = (v * 57) >> 9;
            let q3 = (v * 19) >> 9;
            let q4 = u32::from(v >= 81) + u32::from(v >= 162);
            d[bi * 5] = (v - 3 * q1) as u8;
            d[bi * 5 + 1] = (q1 - 3 * q2) as u8;
            d[bi * 5 + 2] = (q2 - 3 * q3) as u8;
            d[bi * 5 + 3] = (q3 - 3 * q4) as u8;
            d[bi * 5 + 4] = q4 as u8;
        }
        {
            let v = u32::from(qs[25]);
            let q1 = (v * 171) >> 9;
            let q2 = (v * 57) >> 9;
            d[125] = (v - 3 * q1) as u8;
            d[126] = (q1 - 3 * q2) as u8;
            d[127] = q2 as u8;
        }
        // The six q-mapped digit planes: byte j of word c encodes elements
        // {20c+j, 20c+j+4, …, 20c+j+16} high-first (81…3 weights, matching
        // the fork's packing exactly).
        for (ci, cw) in out.c.iter_mut().enumerate() {
            let mut w = 0u32;
            for j in 0..4usize {
                let p = ci * 20 + j;
                let bv = u32::from(d[p]) * 81
                    + u32::from(d[p + 4]) * 27
                    + u32::from(d[p + 8]) * 9
                    + u32::from(d[p + 12]) * 3
                    + u32::from(d[p + 16]);
                w |= qmap(bv) << (8 * j);
            }
            cw[bm] = w;
        }
        let b0 = u32::from(d[120]) * 81
            + u32::from(d[122]) * 27
            + u32::from(d[124]) * 9
            + u32::from(d[126]) * 3;
        let b1 = u32::from(d[121]) * 81
            + u32::from(d[123]) * 27
            + u32::from(d[125]) * 9
            + u32::from(d[127]) * 3;
        out.tail[bm] = (qmap(b0) | (qmap(b1) << 8)) as u16;
        out.gain[bm] = u16::from(b[26]) | (u16::from(b[27]) << 8);
        // The fold-once bscale plane: 0.02 (the integer-LUT × 50 cancel) ×
        // the log scale.
        out.scale_code[bm] = b[28];
        out.bscale[bm] = 0.02f32 * puli_t1_log_scale(b[28]);
    }
    Ok(out)
}

/// q8_1-window activation quantization — per-32 windows, EACH its own d
/// (verdict r1: per-window indexing is part of the gate). Flat layout: the
/// q i8s (len n) + one f16 d per window (len ceil(n/32)). The kernel stages
/// each block's 128 elements as 32 u32 words + reads ds[global window].
///
/// d = absmax/127 per window (ggml's rule); an all-zero window carries d of
/// 1.0 (the fork's d=1.0 fallback — a zero window contributes zero through
/// any d). q = round-half-away(x/d) clamped to ±127 (d = absmax/127 bounds
/// |x/d| ≤ 127 by construction; the clamp is the honest bound).
pub fn quantize_activations_q8_1(x: &[f32]) -> (Vec<i8>, Vec<u16>) {
    let nw = x.len().div_ceil(32);
    let mut q = Vec::with_capacity(x.len());
    let mut d_bits = Vec::with_capacity(nw);
    for w in 0..nw {
        let start = w * 32;
        let end = (start + 32).min(x.len());
        let mut absmax = 0f32;
        for v in &x[start..end] {
            absmax = absmax.max(v.abs());
        }
        let d = if absmax > 0.0 { absmax / 127.0 } else { 1.0 };
        let db = f32_to_f16_bits(d);
        d_bits.push(db);
        let df = f16_bits_to_f32(db);
        for v in &x[start..end] {
            let qi = (v / df).round().clamp(-127.0, 127.0);
            q.push(qi as i8);
        }
    }
    (q, d_bits)
}

/// The dequantize reference dot for ONE block (the INDEPENDENT oracle):
/// `Σ_j trit_j · gain_j · bscale · q_j · d_win(j)` in f64 — the activation
/// quantization CANCELS because both sides consume the same q and d. The
/// caller folds multi-block rows and the per-row `.ref` scale outside.
pub fn dequantize_dot_block_f64(soa: &PuliT1SoaHost, bm: usize, q: &[i8], d_bits: &[u16]) -> f64 {
    let mut sum = 0f64;
    // The float LUT rides the UNFOLDED log scale (0.62·50 = 31 = gain_i, so
    // gain_i·(0.02·exp2) == GAIN_LUT·exp2 — the 0.02 is the integer-LUT's
    // cancel, never an extra factor beside the float LUT).
    let bscale = f64::from(puli_t1_log_scale(soa.scale_code[bm]));
    let gain = soa.gain[bm];
    // elements 0..119: plane c, digit word l — element(20c + 4l + s) at
    // byte s of t[l] (swar extraction order).
    for (c, plane) in soa.c.iter().enumerate() {
        for (l, &word) in decode20_swar(plane[bm]).iter().enumerate() {
            for s in 0..4usize {
                let el = c * 20 + 4 * l + s;
                let digit = ((word >> (8 * s)) & 0xFF) as i32;
                let trit = digit - 1;
                let gain_idx = gain_idx_of(u32::from(gain), el);
                let w = f64::from(trit) * GAIN_LUT_F64[gain_idx] * bscale;
                let win = el / 32;
                let x = f64::from(q[el]) * f64::from(f16_bits_to_f32(d_bits[win]));
                sum += w * x;
            }
        }
    }
    // elements 120..127 from the tail.
    let (tt0, tt1) = decode8_tail(soa.tail[bm]);
    for l in 0..2usize {
        let t = if l == 0 { tt0 } else { tt1 };
        for s in 0..4usize {
            let el = 120 + 4 * l + s;
            let digit = ((t >> (8 * s)) & 0xFF) as i32;
            let trit = digit - 1;
            let gain_idx = gain_idx_of(u32::from(gain), el);
            let w = f64::from(trit) * GAIN_LUT_F64[gain_idx] * bscale;
            let win = el / 32;
            let x = f64::from(q[el]) * f64::from(f16_bits_to_f32(d_bits[win]));
            sum += w * x;
        }
    }
    sum
}

/// Σ|w·x| for ONE block in f64 — the rel-bound denominator of the
/// mirror↔oracle comparisons (the oracle's own magnitude: unfolded
/// log-scale bscale, the plane-decode path, never the raw bytes).
pub(crate) fn block_absum_f64(soa: &PuliT1SoaHost, bm: usize, q: &[i8], d_bits: &[u16]) -> f64 {
    let bscale = f64::from(puli_t1_log_scale(soa.scale_code[bm]));
    let gain = u32::from(soa.gain[bm]);
    let mut absum = 0f64;
    for (c, plane) in soa.c.iter().enumerate() {
        for (l, &word) in decode20_swar(plane[bm]).iter().enumerate() {
            for s in 0..4usize {
                let el = c * 20 + 4 * l + s;
                let digit = ((word >> (8 * s)) & 0xFF) as i32;
                let gain_idx = gain_idx_of(gain, el);
                let w = f64::from(digit - 1) * GAIN_LUT_F64[gain_idx] * bscale;
                let win = el / 32;
                absum += (w * f64::from(q[el]) * f64::from(f16_bits_to_f32(d_bits[win]))).abs();
            }
        }
    }
    let (tt0, tt1) = decode8_tail(soa.tail[bm]);
    for l in 0..2usize {
        let t = if l == 0 { tt0 } else { tt1 };
        for s in 0..4usize {
            let el = 120 + 4 * l + s;
            let digit = ((t >> (8 * s)) & 0xFF) as i32;
            let gain_idx = gain_idx_of(gain, el);
            let w = f64::from(digit - 1) * GAIN_LUT_F64[gain_idx] * bscale;
            let win = el / 32;
            absum += (w * f64::from(q[el]) * f64::from(f16_bits_to_f32(d_bits[win]))).abs();
        }
    }
    absum
}

/// The host association mirror for ONE block — the EXACT f32 arithmetic the
/// kernel performs (dp4a integer chain → per-pair `(float)(i32)` cast →
/// `mul_add(pair, bscale·ad4[k], acc)` per fmaf site, per-32-window d). The
/// to_bits() comparison target for the device half of the G1 gate. The
/// cross-block accumulation order (ascending bm, sk=1) is the GEMV caller's
/// contract.
pub fn mirror_dot_block(soa: &PuliT1SoaHost, bm: usize, q: &[i8], d_bits: &[u16]) -> f32 {
    // Stage the 128 quants as 32 u32 words (the kernel's sx4).
    let mut sx4 = [0u32; 32];
    for (w, sw) in sx4.iter_mut().enumerate() {
        let b0 = w * 4;
        *sw = u32::from(q[b0] as u8)
            | (u32::from(q[b0 + 1] as u8) << 8)
            | (u32::from(q[b0 + 2] as u8) << 16)
            | (u32::from(q[b0 + 3] as u8) << 24);
    }
    // The per-16 correction sums (ssum16), from the staged words — the
    // kernel sums the STAGED BYTES, byte order matters.
    let mut ssum = [0i32; 8];
    for (g, gs) in ssum.iter_mut().enumerate() {
        let mut s = 0i32;
        for j in 0..4 {
            let v = sx4[g * 4 + j];
            s += i32::from(((v & 0xFF) as u8) as i8)
                + i32::from((((v >> 8) & 0xFF) as u8) as i8)
                + i32::from((((v >> 16) & 0xFF) as u8) as i8)
                + i32::from((((v >> 24) & 0xFF) as u8) as i8);
        }
        *gs = s;
    }
    let ad4 = [
        f16_bits_to_f32(d_bits[0]),
        f16_bits_to_f32(d_bits[1]),
        f16_bits_to_f32(d_bits[2]),
        f16_bits_to_f32(d_bits[3]),
    ];
    let bscale = soa.bscale[bm];
    let gain = u32::from(soa.gain[bm]);
    let mut acc = 0f32;
    let mut a = [0i32; 8];

    let mut t = decode20_swar(soa.c[0][bm]);
    a[0] = dp4a(t[0], sx4[0], 0);
    a[0] = dp4a(t[1], sx4[1], a[0]);
    a[0] = dp4a(t[2], sx4[2], a[0]);
    a[0] = dp4a(t[3], sx4[3], a[0]);
    a[1] = dp4a(t[4], sx4[4], 0);

    t = decode20_swar(soa.c[1][bm]);
    a[1] = dp4a(t[0], sx4[5], a[1]);
    a[1] = dp4a(t[1], sx4[6], a[1]);
    a[1] = dp4a(t[2], sx4[7], a[1]);
    acc = f32::mul_add(
        (gain_i(gain & 3) * (a[0] - ssum[0]) + gain_i((gain >> 2) & 3) * (a[1] - ssum[1])) as f32,
        bscale * ad4[0],
        acc,
    );
    a[2] = dp4a(t[3], sx4[8], 0);
    a[2] = dp4a(t[4], sx4[9], a[2]);

    t = decode20_swar(soa.c[2][bm]);
    a[2] = dp4a(t[0], sx4[10], a[2]);
    a[2] = dp4a(t[1], sx4[11], a[2]);
    a[3] = dp4a(t[2], sx4[12], 0);
    a[3] = dp4a(t[3], sx4[13], a[3]);
    a[3] = dp4a(t[4], sx4[14], a[3]);

    t = decode20_swar(soa.c[3][bm]);
    a[3] = dp4a(t[0], sx4[15], a[3]);
    acc = f32::mul_add(
        (gain_i((gain >> 4) & 3) * (a[2] - ssum[2]) + gain_i((gain >> 6) & 3) * (a[3] - ssum[3]))
            as f32,
        bscale * ad4[1],
        acc,
    );
    a[4] = dp4a(t[1], sx4[16], 0);
    a[4] = dp4a(t[2], sx4[17], a[4]);
    a[4] = dp4a(t[3], sx4[18], a[4]);
    a[4] = dp4a(t[4], sx4[19], a[4]);

    t = decode20_swar(soa.c[4][bm]);
    a[5] = dp4a(t[0], sx4[20], 0);
    a[5] = dp4a(t[1], sx4[21], a[5]);
    a[5] = dp4a(t[2], sx4[22], a[5]);
    a[5] = dp4a(t[3], sx4[23], a[5]);
    acc = f32::mul_add(
        (gain_i((gain >> 8) & 3) * (a[4] - ssum[4]) + gain_i((gain >> 10) & 3) * (a[5] - ssum[5]))
            as f32,
        bscale * ad4[2],
        acc,
    );
    a[6] = dp4a(t[4], sx4[24], 0);

    t = decode20_swar(soa.c[5][bm]);
    a[6] = dp4a(t[0], sx4[25], a[6]);
    a[6] = dp4a(t[1], sx4[26], a[6]);
    a[6] = dp4a(t[2], sx4[27], a[6]);
    a[7] = dp4a(t[3], sx4[28], 0);
    a[7] = dp4a(t[4], sx4[29], a[7]);

    let (tt0, tt1) = decode8_tail(soa.tail[bm]);
    a[7] = dp4a(tt0, sx4[30], a[7]);
    a[7] = dp4a(tt1, sx4[31], a[7]);
    acc = f32::mul_add(
        (gain_i((gain >> 12) & 3) * (a[6] - ssum[6]) + gain_i((gain >> 14) & 3) * (a[7] - ssum[7]))
            as f32,
        bscale * ad4[3],
        acc,
    );
    acc
}

// -- the device half (kernel lane): PULI_T1_GEMV_CUDA_SRC ----------------

/// The PULI_T1 GEMV CUDA source -- the port of the fork's
/// `puli_t1_soa_gemv_kernel` onto OUR interface contract (the pinned
/// four inputs; swar decode on all six words -- the q-mapped decoder;
/// dp4a int path; the folded bscale plane consumed raw; flat q8 + a
/// separate global-indexed f16 ds array with kernel-side ssum16; +-127 q).
/// One thread per output row; the row walks its blocks in TILE_BLK chunks
/// with the activation window staged in registers, split-K via a y-grid
/// with atomicAdd when sk > 1.
pub const PULI_T1_GEMV_CUDA_SRC: &str = r#"
#define TILE_BLK 16u

__device__ __forceinline__ int puli_t1_gain_i(const int g)
{
    return (int)((0x4A382B1Fu >> (g << 3)) & 0xFFu);
}

// f16 bits -> f32 via inline PTX (nvrtc-standalone; exact conversion).
__device__ __forceinline__ float f16_bits_to_f32(unsigned short hbits)
{
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(hbits));
    return f;
}

__device__ __forceinline__ void puli_t1_decode20_swar(const unsigned int w, unsigned int t[5])
{
    unsigned int q_even =  w       & 0x00FF00FFu;
    unsigned int q_odd  = (w >> 8) & 0x00FF00FFu;
    for (int l = 0; l < 5; ++l) {
        const unsigned int p0 = q_even * 3u;
        const unsigned int p1 = q_odd  * 3u;
        t[l] = ((p0 >> 8) & 0x00030003u) | (p1 & 0x03000300u);
        if (l < 4) {
            q_even = p0 & 0x00FF00FFu;
            q_odd  = p1 & 0x00FF00FFu;
        }
    }
}

__device__ __forceinline__ void puli_t1_decode8_tail(const unsigned int tail, unsigned int& t0, unsigned int& t1)
{
    unsigned int q0 =  tail       & 0xFFu;
    unsigned int q1 = (tail >> 8) & 0xFFu;
    unsigned int p0 = q0 * 3u;
    unsigned int p1 = q1 * 3u;
    const unsigned int d0 = p0 >> 8;
    const unsigned int d1 = p1 >> 8;
    q0 = p0 & 0xFFu;
    q1 = p1 & 0xFFu;
    p0 = q0 * 3u;
    p1 = q1 * 3u;
    const unsigned int d2 = p0 >> 8;
    const unsigned int d3 = p1 >> 8;
    t0 = d0 | (d1 << 8) | (d2 << 16) | (d3 << 24);
    q0 = p0 & 0xFFu;
    q1 = p1 & 0xFFu;
    p0 = q0 * 3u;
    p1 = q1 * 3u;
    const unsigned int d4 = p0 >> 8;
    const unsigned int d5 = p1 >> 8;
    q0 = p0 & 0xFFu;
    q1 = p1 & 0xFFu;
    p0 = q0 * 3u;
    p1 = q1 * 3u;
    const unsigned int d6 = p0 >> 8;
    const unsigned int d7 = p1 >> 8;
    t1 = d4 | (d5 << 8) | (d6 << 16) | (d7 << 24);
}

// One block's dp4a dot: the fork's group chain (16-weight groups through
// the gain LUT with the per-group activation-sum correction). bscale is
// the FOLDED plane value (0.02*exp2 folded ONCE host-side) consumed raw;
// sd8 are the per-32-window activation scales as f32 (decoded from the
// f16 bits on device).
__device__ __forceinline__ float puli_t1_dot_block_swar(
    const unsigned int c0, const unsigned int c1, const unsigned int c2,
    const unsigned int c3, const unsigned int c4, const unsigned int c5,
    const unsigned int tail, const unsigned int g16, const float bscale,
    const unsigned int* __restrict__ sx4, const int* __restrict__ ssum16,
    const float* __restrict__ sd8)
{
    unsigned int t[5];
    int a0, a1, a2, a3, a4, a5, a6, a7;
    float acc = 0.0f;

    puli_t1_decode20_swar(c0, t);
    a0 = __dp4a((int)t[0], (int)sx4[ 0], 0);
    a0 = __dp4a((int)t[1], (int)sx4[ 1], a0);
    a0 = __dp4a((int)t[2], (int)sx4[ 2], a0);
    a0 = __dp4a((int)t[3], (int)sx4[ 3], a0);
    a1 = __dp4a((int)t[4], (int)sx4[ 4], 0);

    puli_t1_decode20_swar(c1, t);
    a1 = __dp4a((int)t[0], (int)sx4[ 5], a1);
    a1 = __dp4a((int)t[1], (int)sx4[ 6], a1);
    a1 = __dp4a((int)t[2], (int)sx4[ 7], a1);
    acc = fmaf((float)(puli_t1_gain_i( g16        & 3) * (a0 - ssum16[0]) +
                       puli_t1_gain_i((g16 >>  2) & 3) * (a1 - ssum16[1])), bscale * sd8[0], acc);
    a2 = __dp4a((int)t[3], (int)sx4[ 8], 0);
    a2 = __dp4a((int)t[4], (int)sx4[ 9], a2);

    puli_t1_decode20_swar(c2, t);
    a2 = __dp4a((int)t[0], (int)sx4[10], a2);
    a2 = __dp4a((int)t[1], (int)sx4[11], a2);
    a3 = __dp4a((int)t[2], (int)sx4[12], 0);
    a3 = __dp4a((int)t[3], (int)sx4[13], a3);
    a3 = __dp4a((int)t[4], (int)sx4[14], a3);

    puli_t1_decode20_swar(c3, t);
    a3 = __dp4a((int)t[0], (int)sx4[15], a3);
    acc = fmaf((float)(puli_t1_gain_i((g16 >>  4) & 3) * (a2 - ssum16[2]) +
                       puli_t1_gain_i((g16 >>  6) & 3) * (a3 - ssum16[3])), bscale * sd8[1], acc);
    a4 = __dp4a((int)t[1], (int)sx4[16], 0);
    a4 = __dp4a((int)t[2], (int)sx4[17], a4);
    a4 = __dp4a((int)t[3], (int)sx4[18], a4);
    a4 = __dp4a((int)t[4], (int)sx4[19], a4);

    puli_t1_decode20_swar(c4, t);
    a5 = __dp4a((int)t[0], (int)sx4[20], 0);
    a5 = __dp4a((int)t[1], (int)sx4[21], a5);
    a5 = __dp4a((int)t[2], (int)sx4[22], a5);
    a5 = __dp4a((int)t[3], (int)sx4[23], a5);
    acc = fmaf((float)(puli_t1_gain_i((g16 >>  8) & 3) * (a4 - ssum16[4]) +
                       puli_t1_gain_i((g16 >> 10) & 3) * (a5 - ssum16[5])), bscale * sd8[2], acc);
    a6 = __dp4a((int)t[4], (int)sx4[24], 0);

    puli_t1_decode20_swar(c5, t);
    a6 = __dp4a((int)t[0], (int)sx4[25], a6);
    a6 = __dp4a((int)t[1], (int)sx4[26], a6);
    a6 = __dp4a((int)t[2], (int)sx4[27], a6);
    a7 = __dp4a((int)t[3], (int)sx4[28], 0);
    a7 = __dp4a((int)t[4], (int)sx4[29], a7);

    unsigned int tt0, tt1;
    puli_t1_decode8_tail(tail, tt0, tt1);
    a7 = __dp4a((int)tt0, (int)sx4[30], a7);
    a7 = __dp4a((int)tt1, (int)sx4[31], a7);
    acc = fmaf((float)(puli_t1_gain_i((g16 >> 12) & 3) * (a6 - ssum16[6]) +
                       puli_t1_gain_i((g16 >> 14) & 3) * (a7 - ssum16[7])), bscale * sd8[3], acc);
    return acc;
}

// The GEMV kernel: grid (ceil(M/THREADS), sk), one thread per output row.
// Flat q8 bytes + a global ds-words array (f16 bits, one per 32-window);
// ssum16 computed per block from the staged bytes; the folded bscale
// plane consumed raw; the per-row f16 ref aux applied in the epilogue
// when non-null.
extern "C" __global__ void puli_t1_gemv(
    const unsigned int* __restrict__ c0,
    const unsigned int* __restrict__ c1,
    const unsigned int* __restrict__ c2,
    const unsigned int* __restrict__ c3,
    const unsigned int* __restrict__ c4,
    const unsigned int* __restrict__ c5,
    const unsigned short* __restrict__ tail,
    const unsigned short* __restrict__ gain,
    const float* __restrict__ bscale,
    const signed char* __restrict__ q,
    const unsigned short* __restrict__ ds,
    float* __restrict__ dst,
    const float* __restrict__ ref_aux,
    const int M, const int nblk, const int sk)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    const int per  = (nblk + sk - 1) / sk;
    const int b0   = blockIdx.y * per;
    const int b1   = min(b0 + per, nblk);

    float acc = 0.0f;
    unsigned int sx4[TILE_BLK * 32];
    int ssum[TILE_BLK * 8];

    for (int blk = b0; blk < b1; blk += TILE_BLK) {
        const int tcnt = min((int)TILE_BLK, b1 - blk);
        // stage the activation tile (flat q bytes -> u32 words, LE): every
        // block contributes 128 bytes = 32 words at sx4[bl*32 ..]
        for (int i = 0; i < tcnt * 128; ++i) {
            const int wi = i >> 2;
            const int sh = (i & 3) * 8;
            const unsigned int byte =
                (unsigned int)(unsigned char)q[(size_t)blk * 128 + i];
            sx4[wi] = (sx4[wi] & ~(0xFFu << sh)) | (byte << sh);
        }
        // the per-16 group sums: block b's group g covers that block's
        // bytes [16g, 16g+16) = words b*32 + g*4 .. +4, stored at
        // ssum[b*8 + g] — the dot reads ssum + bl*8 (the mirror's shape)
        for (int b = 0; b < tcnt; ++b) {
            for (int g = 0; g < 8; ++g) {
                int s = 0;
                for (int j = 0; j < 4; ++j) {
                    const unsigned int v = sx4[b * 32 + g * 4 + j];
                    s += (int)(signed char)( v        & 0xFFu)
                       + (int)(signed char)((v >>  8) & 0xFFu)
                       + (int)(signed char)((v >> 16) & 0xFFu)
                       + (int)(signed char)((v >> 24) & 0xFFu);
                }
                ssum[b * 8 + g] = s;
            }
        }

        for (int bl = 0; bl < tcnt; ++bl) {
            const int bidx = blk + bl;
            // four 32-windows per block: ds is global-indexed (window w of
            // the whole row at ds[w]; block bidx owns windows 4*bidx..+4)
            const float sd8[4] = {
                f16_bits_to_f32(ds[(size_t)bidx * 4 + 0]),
                f16_bits_to_f32(ds[(size_t)bidx * 4 + 1]),
                f16_bits_to_f32(ds[(size_t)bidx * 4 + 2]),
                f16_bits_to_f32(ds[(size_t)bidx * 4 + 3]),
            };
            acc += puli_t1_dot_block_swar(
                c0[(size_t)bidx * (size_t)M + (size_t)row],
                c1[(size_t)bidx * (size_t)M + (size_t)row],
                c2[(size_t)bidx * (size_t)M + (size_t)row],
                c3[(size_t)bidx * (size_t)M + (size_t)row],
                c4[(size_t)bidx * (size_t)M + (size_t)row],
                c5[(size_t)bidx * (size_t)M + (size_t)row],
                tail[bidx], gain[bidx], bscale[(size_t)bidx * (size_t)M + (size_t)row],
                sx4 + bl * 32, ssum + bl * 8, sd8);
        }
    }

    const float rs = ref_aux ? ref_aux[row] : 1.0f;
    if (sk == 1) {
        dst[row] = acc * rs;
    } else {
        atomicAdd(&dst[row], acc * rs);
    }
}
"#;

// -- the GEMV driver ------------------------------------------------------

/// Per-matrix device buffers (the SoA planes + aux).
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
struct PuliT1WeightBuffers {
    planes: [CudaSlice<u32>; 6],
    tail: CudaSlice<u16>,
    gain: CudaSlice<u16>,
    bscale: CudaSlice<f32>,
    rows: usize,
    nblk: usize,
}

/// Errors for the PULI_T1 GEMV driver.
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
#[derive(Debug)]
pub enum PuliT1GemmError {
    /// CUDA init / module / launch failure.
    Cuda(String),
    /// A shape mismatch between the upload and the call.
    Shape { expected: usize, got: usize },
}

#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
impl fmt::Display for PuliT1GemmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cuda(e) => write!(f, "puli_t1 cuda: {e}"),
            Self::Shape { expected, got } => {
                write!(f, "puli_t1 gemv: shape {got} != {expected}")
            }
        }
    }
}

#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
impl Error for PuliT1GemmError {}

/// The PULI_T1 GEMV driver: uploads SoA planes + aux, launches the swar
/// GEMV kernel, reads the row outputs back. One stream per struct; the
/// cudarc posture from `gemv_ternary_cuda_raw` (nvrtc -> load_module ->
/// launch_builder).
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
pub struct PuliT1GemmCudaRaw {
    stream: Arc<CudaStream>,
    kernel: CudaFunction,
    _module: Arc<CudaModule>,
    weights: Vec<PuliT1WeightBuffers>,
}

#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
impl PuliT1GemmCudaRaw {
    /// Init the context + compile the GEMV kernel (sm_89 target).
    pub fn new() -> Result<Self, PuliT1GemmError> {
        let ctx = CudaContext::new(0).map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        let stream = ctx
            .new_stream()
            .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        let ptx = cudarc::nvrtc::compile_ptx_with_opts(
            PULI_T1_GEMV_CUDA_SRC,
            cudarc::nvrtc::CompileOptions {
                arch: Some("sm_89"),
                ..Default::default()
            },
        )
        .map_err(|e| PuliT1GemmError::Cuda(format!("nvrtc: {e}")))?;
        let module = ctx
            .load_module(ptx)
            .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        let kernel = module
            .load_function("puli_t1_gemv")
            .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        Ok(Self {
            stream,
            kernel,
            _module: module,
            weights: Vec::new(),
        })
    }

    /// Upload one SoA matrix (the host repack's outputs), returning the
    /// handle index for `gemv`.
    pub fn upload(&mut self, soa: &PuliT1SoaHost) -> Result<usize, PuliT1GemmError> {
        let planes: Vec<CudaSlice<u32>> = soa
            .c
            .iter()
            .map(|p| self.stream.clone_htod(p))
            .collect::<Result<_, _>>()
            .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        let tail = self
            .stream
            .clone_htod(&soa.tail)
            .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        let gain = self
            .stream
            .clone_htod(&soa.gain)
            .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        let bscale = self
            .stream
            .clone_htod(&soa.bscale)
            .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        let idx = self.weights.len();
        self.weights.push(PuliT1WeightBuffers {
            planes: planes.try_into().expect("6 planes"),
            tail,
            gain,
            bscale,
            rows: soa.rows,
            nblk: soa.nblk,
        });
        Ok(idx)
    }

    /// `out = ref_aux ⊙ (W @ x)` for the matrix at `weight_idx`. The
    /// activations are quantized per-32 (flat q8 + global f16 ds), the
    /// per-row ref aux multiplies in the epilogue when provided. sk = 1
    /// (split-K is a perf knob, not needed for the parity gate).
    pub fn gemv(
        &mut self,
        weight_idx: usize,
        x: &[f32],
        out: &mut [f32],
        ref_aux: Option<&[f32]>,
    ) -> Result<(), PuliT1GemmError> {
        let wb = self.weights.get(weight_idx).ok_or(PuliT1GemmError::Shape {
            expected: weight_idx,
            got: self.weights.len(),
        })?;
        let k = wb.nblk * PULI_T1_BLOCK_SIZE;
        if x.len() != k {
            return Err(PuliT1GemmError::Shape {
                expected: k,
                got: x.len(),
            });
        }
        if out.len() != wb.rows {
            return Err(PuliT1GemmError::Shape {
                expected: wb.rows,
                got: out.len(),
            });
        }
        let (q, ds) = quantize_activations_q8_1(x);
        let q_dev = self
            .stream
            .clone_htod(&q)
            .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        let ds_dev = self
            .stream
            .clone_htod(&ds)
            .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        let aux_dev = match ref_aux {
            Some(r) => Some(
                self.stream
                    .clone_htod(r)
                    .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?,
            ),
            None => None,
        };
        let out_dev = self
            .stream
            .clone_htod(&vec![0f32; wb.rows])
            .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;

        let m_i32 = wb.rows as i32;
        let nblk_i32 = wb.nblk as i32;
        let sk_i32 = 1i32;
        let cfg = LaunchConfig {
            grid_dim: (wb.rows.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let planes = &wb.planes;
        // Safety: a pure GEMV — reads the planes/q/ds/aux, writes only
        // out_dev; grid covers exactly `rows`.
        unsafe {
            let mut b = self.stream.launch_builder(&self.kernel);
            b.arg(&planes[0])
                .arg(&planes[1])
                .arg(&planes[2])
                .arg(&planes[3])
                .arg(&planes[4])
                .arg(&planes[5])
                .arg(&wb.tail)
                .arg(&wb.gain)
                .arg(&wb.bscale)
                .arg(&q_dev)
                .arg(&ds_dev)
                .arg(&out_dev);
            if let Some(a) = &aux_dev {
                b.arg(a);
            } else {
                b.arg(&0u64); // null pointer slot: the kernel guards on null
            }
            b.arg(&m_i32)
                .arg(&nblk_i32)
                .arg(&sk_i32)
                .launch(cfg)
                .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        }
        self.stream
            .synchronize()
            .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        let got = self
            .stream
            .clone_dtoh(&out_dev)
            .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        out.copy_from_slice(&got);
        Ok(())
    }
}

/// A deterministic xorshift for reproducible test data (no external rng in
/// the gate path).
pub struct TestRng(u64);

impl TestRng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }
    pub fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }
    /// A VALID base-3 byte: `qs[0..25]` ∈ 0..242, `qs[25]` ∈ 0..26.
    pub fn next_qs_byte(&mut self, slot: usize) -> u8 {
        if slot < 25 {
            (self.next_u32() % 243) as u8
        } else {
            (self.next_u32() % 27) as u8
        }
    }
}

/// The host half of the G1 gate (verdict `4af90242`): the 243 census, the
/// repack↔trit-rule round trip, the mirror↔oracle agreement, the quant
/// round trip, and the mutation control. Runs on ANY box — the green-zero
/// lesson (the CUDA-gated region compiles to nothing on macOS) is why these
/// live here and not only in the device test.
#[cfg(test)]
mod tests {
    use super::*;

    /// VERDICT PIN (r1, measured both sides over all 243 values): swar is the
    /// exact Q-MAPPED decoder, high-digit-first. If this row moves, the
    /// decode-domain contract broke.
    #[test]
    fn swar_is_the_qmapped_decoder_243_census() {
        for bv in 0..243u32 {
            let q = qmap(bv);
            assert!(q <= 255, "qmap({bv}) = {q} exceeds u8");
            let mut cur = q;
            let mut got = [0u32; 5];
            // indexed: the chain state feeds the next mask, and `l` orders
            // the digits high-first (the decode-domain contract)
            #[allow(clippy::needless_range_loop)]
            for l in 0..5 {
                let p = cur.wrapping_mul(3);
                got[l] = (p >> 8) & 3;
                cur = p & 0xFF;
            }
            let mut want = [0u32; 5];
            let mut v = bv;
            // indexed: the weight is 3^(4-l) — positional, not iterator
            #[allow(clippy::needless_range_loop)]
            for l in 0..5 {
                let weight = 3u32.pow(4 - l as u32);
                want[l] = (v / weight) % 3;
                v %= weight;
            }
            assert_eq!(got, want, "swar(qmap({bv})) digits high-first");
        }
    }

    /// The repack ↔ CPU-reference trit rule round trip: every element's
    /// decoded digit == (qs[j/5] / 3^(j%5)) % 3, on random + directed blocks,
    /// through the SoA planes (all six) + tail.
    #[test]
    fn repack_decode_round_trip_matches_trit_rule() {
        let mut rng = TestRng::new(0x1370_0000_0001);
        let mut blocks: Vec<Vec<u8>> = Vec::new();
        for _ in 0..64 {
            blocks.push((0..26).map(|bi| rng.next_qs_byte(bi)).collect());
        }
        for dd in 0..3u8 {
            let mut b = vec![121u8 * dd; 26];
            b[25] = 13 * dd;
            blocks.push(b);
        }
        for v in 0..243u8 {
            let mut b = vec![0u8; 26];
            b[0] = v;
            blocks.push(b);
        }
        let rows = 1usize;
        let nblk = blocks.len();
        let mut raw = Vec::with_capacity(nblk * 29);
        for b in &blocks {
            raw.extend_from_slice(b);
            raw.push(0); // g[0]
            raw.push(0xE4); // g[1]
            raw.push(128); // s
        }
        let soa = repack_puli_t1_blocks(&raw, rows, nblk).expect("repack");
        for (i, qs) in blocks.iter().enumerate() {
            let bm = i; // rows = 1
            for c in 0..6usize {
                let t = decode20_swar(soa.c[c][bm]);
                // indexed: t[l] carries digit group l (positional contract)
                #[allow(clippy::needless_range_loop)]
                for l in 0..5usize {
                    for s in 0..4usize {
                        let el = c * 20 + 4 * l + s;
                        if el < 120 {
                            let want = (u32::from(qs[el / 5]) / u32::pow(3, (el % 5) as u32)) % 3;
                            let got = (t[l] >> (8 * s)) & 0xFF;
                            assert_eq!(got, want, "block {i} element {el}");
                        }
                    }
                }
            }
            let (tt0, tt1) = decode8_tail(soa.tail[bm]);
            for l in 0..2usize {
                let t = if l == 0 { tt0 } else { tt1 };
                for s in 0..4usize {
                    let el = 120 + 4 * l + s;
                    let want = (u32::from(qs[el / 5]) / u32::pow(3, (el % 5) as u32)) % 3;
                    let got = (t >> (8 * s)) & 0xFF;
                    assert_eq!(got, want, "block {i} tail element {el}");
                }
            }
        }
    }

    /// The mirror ↔ oracle agreement (the HOST half of G1 comparison (ii)):
    /// the f32 association mirror must sit within 1e-5·Σ|wᵢ·xᵢ| of the f64
    /// dequantize reference, on random blocks with per-window ds.
    #[test]
    fn mirror_matches_dequantize_oracle() {
        let mut rng = TestRng::new(0x1370_0000_0002);
        for case in 0..16u8 {
            let qs: Vec<u8> = (0..26).map(|bi| rng.next_qs_byte(bi)).collect();
            let g = [rng.next_u32() as u8, (rng.next_u32() >> 8) as u8];
            let s = rng.next_u32() as u8;
            let mut raw = qs.clone();
            raw.extend_from_slice(&g);
            raw.push(s);
            let soa = repack_puli_t1_blocks(&raw, 1, 1).expect("repack");
            let mut x = [0f32; 128];
            for v in x.iter_mut() {
                *v = ((rng.next_u32() % 2000) as f32 / 100.0 - 10.0).clamp(-9.999, 9.999);
            }
            let (q, d_bits) = quantize_activations_q8_1(&x);
            let mirror = mirror_dot_block(&soa, 0, &q, &d_bits);
            let oracle = dequantize_dot_block_f64(&soa, 0, &q, &d_bits);
            // Σ|wᵢ·xᵢ| through the plane decode — the oracle's own magnitude
            // (the shared per-block denominator; never the raw bytes).
            let absum = block_absum_f64(&soa, 0, &q, &d_bits);
            let denom = (absum as f32).max(1e-30);
            let rel = (mirror - oracle as f32).abs() / denom;
            assert!(
                rel <= 1e-5,
                "case {case}: mirror {mirror} vs oracle {oracle} (rel {rel})"
            );
        }
    }

    /// The negative control (verdict r2 condition 3, host form): the fork's
    /// magic decoder applied to Q-MAPPED bytes must disagree with swar on
    /// ≥ 200/243 values (the verdict's 1/243 exact — the control has teeth),
    /// and its digit sets are what the v9 common-mode gate missed.
    #[test]
    fn mutation_control_magic_on_qmap_diverges() {
        let magic_digits_raw = |b: u32| -> [u32; 5] {
            let q1 = (b * 171) >> 9;
            let q2 = (b * 57) >> 9;
            let q3 = (b * 19) >> 9;
            let q4 = u32::from(b >= 81) + u32::from(b >= 162);
            [
                b.wrapping_sub(3 * q1),
                q1.wrapping_sub(3 * q2),
                q2.wrapping_sub(3 * q3),
                q3.wrapping_sub(3 * q4),
                q4,
            ]
        };
        let mut diffs = 0;
        for bv in 0..243u32 {
            let q = qmap(bv);
            // magic reads the byte RAW (low-first); swar reads it as a
            // q-mapped stretched value (high-first) — both applied to the
            // same q-mapped byte, per the v9 kernel mix.
            let m = magic_digits_raw(q);
            let mut sw = [0u32; 5];
            let mut cur = q;
            // indexed: sw[l] = digit group l high-first (positional)
            #[allow(clippy::needless_range_loop)]
            for l in 0..5 {
                let p = cur.wrapping_mul(3);
                sw[l] = (p >> 8) & 3;
                cur = p & 0xFF;
            }
            if m != sw {
                diffs += 1;
            }
        }
        assert!(
            diffs >= 200,
            "magic-on-qmap differs on only {diffs}/243 — the control lost teeth"
        );
    }

    /// The activation quant round trip: x ≈ q·d within the per-window
    /// quantization error (127 levels), and every window's d > 0 (the
    /// all-zero window carries d = 1.0 — contributes zero either way).
    #[test]
    fn activation_quant_round_trip() {
        let mut rng = TestRng::new(0x1370_0000_0003);
        let x: Vec<f32> = (0..256)
            .map(|_| ((rng.next_u32() % 2000) as f32 / 100.0 - 10.0).clamp(-9.999, 9.999))
            .chain(std::iter::repeat_n(0.0, 32))
            .collect();
        let (q, d_bits) = quantize_activations_q8_1(&x);
        assert_eq!(q.len(), x.len());
        assert_eq!(d_bits.len(), x.len().div_ceil(32));
        for (w, &db) in d_bits.iter().enumerate() {
            let d = f16_bits_to_f32(db);
            assert!(d > 0.0, "window {w} scale read zero");
            let start = w * 32;
            let end = (start + 32).min(q.len());
            for (j, &qi) in q[start..end].iter().enumerate() {
                let recon = f32::from(qi) * d;
                let err = (recon - x[start + j]).abs();
                assert!(err <= d * 0.5 + 1e-4, "window {w} elem {j}: err {err}");
            }
        }
    }
}

/// The device half of the G1 gate, end to end through the LANDED driver
/// (`PuliT1GemmCudaRaw`): a multi-row, multi-tile GEMV (rows = 4, nblk = 40
/// — 16+16+8, a partial tail tile) against the host association mirror
/// (to_bits — the same per-block fmaf chain, ascending block order, plain
/// `+=` cross-block adds, the same epilogue ref-aux multiply) and against
/// the f64 dequantize oracle (1e-5·Σ|w·x|·|ref|, the verdict's bound).
/// Compiles only on CUDA boxes — the host half above carries the gate on
/// every other posture (the green-zero lesson: an arm that never runs is a
/// claim about nothing).
#[cfg(all(test, feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
mod device_tests {
    use super::*;

    /// Deterministic fixture: random valid blocks through the REAL repack,
    /// then activations + per-row ref aux from the same stream.
    fn device_fixture(rows: usize, nblk: usize, seed: u64) -> (PuliT1SoaHost, Vec<f32>, Vec<f32>) {
        let mut rng = TestRng::new(seed);
        // the AoS byte stream is ROW-MAJOR: every row's nblk blocks
        // contiguous — rows·nblk blocks total (the repack's byte count)
        let mut raw = Vec::with_capacity(rows * nblk * PULI_T1_BLOCK_BYTES);
        for _ in 0..rows * nblk {
            for bi in 0..26 {
                raw.push(rng.next_qs_byte(bi));
            }
            raw.push(rng.next_u32() as u8);
            raw.push((rng.next_u32() >> 8) as u8);
            raw.push(rng.next_u32() as u8);
        }
        let soa = repack_puli_t1_blocks(&raw, rows, nblk).expect("repack");
        let k = nblk * PULI_T1_BLOCK_SIZE;
        let x: Vec<f32> = (0..k)
            .map(|_| ((rng.next_u32() % 2000) as f32 / 100.0 - 10.0).clamp(-9.999, 9.999))
            .collect();
        let aux: Vec<f32> = (0..rows)
            .map(|_| {
                let v = (rng.next_u32() % 4000) as f32 / 1000.0 - 2.0;
                // keep every row's ref aux away from ~0 — the to_bits and
                // oracle legs both multiply by it, and a near-zero aux
                // makes the rel bound degenerate
                if v.abs() < 0.25 { v + 1.0 } else { v }
            })
            .collect();
        (soa, x, aux)
    }

    /// TEMPORARY diagnostic (i1370 v3 follow-up): localize the device-vs-mirror
    /// divergence. (a) per-block 1×1 dots (tcnt = 1 path, M = 1 layout) for
    /// every block of row 0 vs the host mirror; (b) a rows = 1 full-path size
    /// ladder (1,2,4,8,16,17,32,40) — pins whether the bug needs tcnt > 1
    /// (cross-block tile staging), a tile boundary (stale state across
    /// tiles), or the M = 4 plane layout. Remove after diagnosis.
    #[test]
    fn puli_t1_device_diag_localization() {
        let (rows, nblk) = (4usize, 40usize);
        let mut rng = TestRng::new(0x1370_00D1_0001);
        let mut raw = Vec::with_capacity(rows * nblk * PULI_T1_BLOCK_BYTES);
        for _ in 0..rows * nblk {
            for bi in 0..26 {
                raw.push(rng.next_qs_byte(bi));
            }
            raw.push(rng.next_u32() as u8);
            raw.push((rng.next_u32() >> 8) as u8);
            raw.push(rng.next_u32() as u8);
        }
        let soa_full = repack_puli_t1_blocks(&raw, rows, nblk).expect("repack");
        let k_total = nblk * PULI_T1_BLOCK_SIZE;
        let x: Vec<f32> = (0..k_total)
            .map(|_| ((rng.next_u32() % 2000) as f32 / 100.0 - 10.0).clamp(-9.999, 9.999))
            .collect();
        let (q, d_bits) = quantize_activations_q8_1(&x);
        let mut gemm = PuliT1GemmCudaRaw::new().expect("cuda init");

        // (a) per-block 1×1 dots: raw block k (row 0's k-th block — row-major
        // raw, row 0 first) → a 1×1 SoA whose plane[0] IS that block; gemv
        // with aux = None (rs = 1.0) → out = the per-block dot
        let mut bad: Vec<(usize, f32, f32)> = Vec::new();
        for k in 0..nblk {
            let one = &raw[k * PULI_T1_BLOCK_BYTES..(k + 1) * PULI_T1_BLOCK_BYTES];
            let soa1 = repack_puli_t1_blocks(one, 1, 1).expect("repack 1x1");
            let idx = gemm.upload(&soa1).expect("upload");
            let xb = &x[k * PULI_T1_BLOCK_SIZE..(k + 1) * PULI_T1_BLOCK_SIZE];
            let qb = &q[k * PULI_T1_BLOCK_SIZE..(k + 1) * PULI_T1_BLOCK_SIZE];
            let db = &d_bits[k * 4..(k + 1) * 4];
            let mut out = [0f32; 1];
            gemm.gemv(idx, xb, &mut out, None).expect("gemv");
            let m = mirror_dot_block(&soa1, 0, qb, db);
            if out[0].to_bits() != m.to_bits() {
                bad.push((k, out[0], m));
            }
        }
        println!("(a) per-block 1x1: {}/{} mismatch", bad.len(), nblk);
        for (k, d, m) in bad.iter().take(6) {
            println!(
                "    block {k}: device {d} vs mirror {m} (bits {:08x} vs {:08x})",
                d.to_bits(),
                m.to_bits()
            );
        }

        // (b) the rows = 1 full-path size ladder over row 0's blocks
        for &sz in &[1usize, 2, 4, 8, 16, 17, 32, 40] {
            let sub = &raw[0..sz * PULI_T1_BLOCK_BYTES];
            let soa_s = repack_puli_t1_blocks(sub, 1, sz).expect("repack ladder");
            let idx = gemm.upload(&soa_s).expect("upload ladder");
            let xs = &x[0..sz * PULI_T1_BLOCK_SIZE];
            let (qs, ds) = quantize_activations_q8_1(xs);
            let mut out = [0f32; 1];
            gemm.gemv(idx, xs, &mut out, None).expect("gemv ladder");
            let mut m = 0f32;
            for k in 0..sz {
                m += mirror_dot_block(
                    &soa_s,
                    k,
                    &qs[k * PULI_T1_BLOCK_SIZE..(k + 1) * PULI_T1_BLOCK_SIZE],
                    &ds[k * 4..(k + 1) * 4],
                );
            }
            println!(
                "(b) size {sz:2}: device {} vs mirror {m} {}",
                out[0],
                if out[0].to_bits() == m.to_bits() {
                    "OK"
                } else {
                    "MISMATCH"
                }
            );
        }
        // (c) the full-path anchor: rows = 4 × nblk = 40, no aux — the G1
        // test's row 0 without the epilogue multiply
        let idx = gemm.upload(&soa_full).expect("upload full");
        let mut out = vec![0f32; rows];
        gemm.gemv(idx, &x, &mut out, None).expect("gemv full");
        let mut m0 = 0f32;
        for k in 0..nblk {
            m0 += mirror_dot_block(
                &soa_full,
                k * rows,
                &q[k * PULI_T1_BLOCK_SIZE..(k + 1) * PULI_T1_BLOCK_SIZE],
                &d_bits[k * 4..(k + 1) * 4],
            );
        }
        println!(
            "(c) full rows=4 nblk=40 no-aux row 0: device {} vs mirror {m0} (host total {})",
            out[0], m0
        );
        assert!(
            bad.is_empty(),
            "per-block 1x1 dots diverge on {} block(s) — see the printed rows",
            bad.len()
        );
    }

    #[test]
    fn puli_t1_device_g1_gemv_end_to_end() {
        let (soa, x, aux) = device_fixture(4, 40, 0x1370_00D1_0001);
        let mut gemm = PuliT1GemmCudaRaw::new().expect("cuda init");
        // shape refusals (no kernel launch): unknown weight handle, wrong
        // x length, wrong out length
        let mut scratch = vec![0f32; soa.rows];
        assert!(matches!(
            gemm.gemv(9, &x, &mut scratch, None),
            Err(PuliT1GemmError::Shape { .. })
        ));
        let short_x = [0f32; 3];
        assert!(matches!(
            gemm.gemv(0, &short_x, &mut scratch, None),
            Err(PuliT1GemmError::Shape { .. })
        ));

        let idx = gemm.upload(&soa).expect("upload");
        let (q, d_bits) = quantize_activations_q8_1(&x);
        let mut got = vec![0f32; soa.rows];
        gemm.gemv(idx, &x, &mut got, Some(&aux)).expect("gemv");
        for r in 0..soa.rows {
            // the GEMV caller contract: ascending bm, sk = 1 — the same
            // order the kernel walks (tiles ascending, blocks ascending
            // within a tile), plain f32 adds across blocks
            let mut acc = 0f32;
            let mut oracle = 0f64;
            let mut absum = 0f64;
            for k in 0..soa.nblk {
                let bm = k * soa.rows + r;
                // the per-block instruments read q[el] (el 0..128) and
                // d_bits[win] (win 0..4) as BLOCK-LOCAL indices — pass
                // this block's slice: the k-th 128 quants + its four ds
                // words (the kernel pairs plane entry bm with exactly
                // these; the global q/d_bits arrays would compare every
                // plane entry against block 0's activations)
                let qb = &q[k * PULI_T1_BLOCK_SIZE..(k + 1) * PULI_T1_BLOCK_SIZE];
                let db = &d_bits[k * 4..(k + 1) * 4];
                acc += mirror_dot_block(&soa, bm, qb, db);
                oracle += dequantize_dot_block_f64(&soa, bm, qb, db);
                absum += block_absum_f64(&soa, bm, qb, db);
            }
            // (i) to_bits vs the host association mirror, epilogue included
            let want = acc * aux[r];
            assert_eq!(
                got[r].to_bits(),
                want.to_bits(),
                "row {r}: device {:#010x} ({}) vs mirror {:#010x} ({})",
                got[r].to_bits(),
                got[r],
                want.to_bits(),
                want
            );
            // (ii) vs the f64 dequantize oracle at the verdict's bound
            let denom = (absum * f64::from(aux[r].abs())).max(1e-30);
            let rel = f64::from((got[r] - oracle as f32).abs()) / denom;
            assert!(
                rel <= 1e-5,
                "row {r}: device {} vs oracle {oracle} (rel {rel})",
                got[r]
            );
        }
    }
}
