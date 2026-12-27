//! Issue 1370 — the PULI_T1 host half (platform-neutral): the SoA repack,
//! the activation quant, the association mirror, the f64 dequantize oracle,
//! and the shared decode/gain/scale helpers. EVERY GPU posture consumes
//! these — the CUDA lane (`puli_t1_cuda_raw`, non-macos) and the Metal lane
//! (`puli_t1_metal`, macos) both import from here — so the host G1 gate
//! (the 5 tests below, verdict `4af90242`'s shape) runs on ANY box at the
//! feature posture (the green-zero lesson: the algebra is host-side, the
//! device half is what a platform gates out).
//!
//! The layout contract lives in `puli_t1_cuda_raw.rs`'s module doc (the
//! CUDA lane carries it; this module is the byte-domain consumer both
//! kernels share).

use std::error::Error;
use std::fmt;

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

/// f32 → f16 bits, IEEE round-to-nearest-even over the whole range,
/// subnormals included. (The earlier spelling returned the SMALLEST
/// subnormal for every subnormal input: a window with absmax below ~7.75e-3
/// then carried a d of 2^-24, saturated every q at ±127 and lost its
/// contribution — `quant_survives_small_windows` pins the repair.)
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = (((bits >> 23) & 0xFF) as i32) - 127 + 15;
    let mant = bits & 0x7F_FFFF;
    if exp >= 0x1F {
        let nan = u16::from(value.is_nan()) << 9;
        return sign | 0x7C00 | nan;
    }
    if exp <= 0 {
        // Exact scale by 2^24, then one RNE to the subnormal integer grid
        // (1024 is the smallest normal's bit pattern, so the carry is right).
        let units = (value.abs() * 16_777_216.0).round_ties_even();
        return sign | units as u16;
    }
    let kept = mant >> 13;
    let rem = mant & 0x1FFF;
    let up = u32::from(rem > 0x1000 || (rem == 0x1000 && kept & 1 == 1));
    // A mantissa carry walks into the exponent, up to the infinity pattern.
    sign | (((exp as u32) << 10) + kept + up) as u16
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
        // Below half the smallest f16 subnormal the scale rounds to zero; the
        // window is numerically zero, so it takes the zero window's d = 1.0.
        let db = match f32_to_f16_bits(d) {
            0 => f32_to_f16_bits(1.0),
            db => db,
        };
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
/// log-scale bscale, the plane-decode path, never the raw bytes). Test-only:
/// both callers are G1-gate tests (the host mirror test + the device arm).
#[cfg(test)]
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

/// The host association mirror for ONE output row under the deterministic
/// split-K contract: blocks fold ascending inside each `chunk_blocks`-block
/// chunk, then the chunk partials fold ascending. `chunk_blocks >= nblk` is
/// the plain sk = 1 walk. The epilogue ref multiply stays with the caller.
pub fn mirror_gemv_row(
    soa: &PuliT1SoaHost,
    row: usize,
    q: &[i8],
    d_bits: &[u16],
    chunk_blocks: usize,
) -> f32 {
    let mut total = 0f32;
    for start in (0..soa.nblk).step_by(chunk_blocks) {
        let mut partial = 0f32;
        for blk in start..(start + chunk_blocks).min(soa.nblk) {
            partial += mirror_dot_block(
                soa,
                blk * soa.rows + row,
                &q[blk * PULI_T1_BLOCK_SIZE..(blk + 1) * PULI_T1_BLOCK_SIZE],
                &d_bits[blk * 4..(blk + 1) * 4],
            );
        }
        total += partial;
    }
    total
}

/// Threads the partial pass should give one matrix before its chunks stop
/// shrinking: below this the 4090 runs part-empty.
const MIN_PARTIAL_THREADS: usize = 50_000;

/// Blocks per split-K chunk for a `rows × nblk` matrix: the largest of 8, 4, 2
/// that still fills the GPU (Issue 1375 sweep: 8 for the FFN and lm_head
/// shapes, 4 for the attention ones). The size is part of the f32 fold
/// association, so the mirror takes the same value; it never moves the G1
/// bound. The Metal arm folds every shape at 8.
pub fn chunk_blocks_for(rows: usize, nblk: usize) -> usize {
    [8, 4]
        .into_iter()
        .find(|&chunk| rows * nblk.div_ceil(chunk) >= MIN_PARTIAL_THREADS)
        .unwrap_or(2)
}

/// One GEMV of a batch: `out = ref_aux ⊙ (W @ x)`.
pub struct GemvCall<'a> {
    pub weight: usize,
    pub x: &'a [f32],
    pub out: &'a mut [f32],
    pub ref_aux: Option<&'a [f32]>,
}

/// One weight block as the packed 32-byte GPU record: the nine SoA planes'
/// entries at one `bm`, so a kernel issues one coalesced load instead of nine.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PuliT1Record {
    pub c: [u32; 6],
    pub tail: u16,
    pub gain: u16,
    pub bscale: f32,
}

impl PuliT1SoaHost {
    /// The packed record at plane index `bm = blk·rows + row`.
    #[inline]
    pub fn record(&self, bm: usize) -> PuliT1Record {
        PuliT1Record {
            c: core::array::from_fn(|c| self.c[c][bm]),
            tail: self.tail[bm],
            gain: self.gain[bm],
            bscale: self.bscale[bm],
        }
    }
}

/// One activation block with everything that is row-independent hoisted out
/// of the row loop: the 128 quants, the eight per-16 group sums and the four
/// window scales already decoded to f32. Quants are widened to i16 with each
/// 4-element word stored as elements (0, 2, 1, 3): the swar decode yields the
/// even and odd byte lanes as separate 16-bit pairs.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PuliT1ActBlock {
    pub q: [[i16; 4]; PULI_T1_BLOCK_SIZE / 4],
    pub ssum: [i16; 8],
    pub d: [f32; 4],
}

impl PuliT1ActBlock {
    /// Build block `blk` from the flat q8 bytes + global f16 window scales.
    #[inline]
    pub fn from_flat(q: &[i8], d_bits: &[u16], blk: usize) -> Self {
        let qb = &q[blk * PULI_T1_BLOCK_SIZE..(blk + 1) * PULI_T1_BLOCK_SIZE];
        Self {
            q: core::array::from_fn(|w| [0, 2, 1, 3].map(|e| i16::from(qb[w * 4 + e]))),
            // |sum| ≤ 16·127, far inside i16
            ssum: core::array::from_fn(|g| {
                qb[g * 16..(g + 1) * 16].iter().map(|&v| i16::from(v)).sum()
            }),
            d: core::array::from_fn(|w| f16_bits_to_f32(d_bits[blk * 4 + w])),
        }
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

/// The inputs a device quantizer must reproduce bit for bit: scales from
/// below the f16 floor to 1e4, exact rounding ties, zero windows, a lone
/// spike.
#[cfg(test)]
pub(crate) fn quantizer_fixture(nblk: usize) -> Vec<f32> {
    let mut rng = TestRng::new(0x1370_00D1_0401);
    (0..nblk * PULI_T1_BLOCK_SIZE)
        .map(|i| {
            let (window, el) = (i / 32, i % 32);
            let unit = rng.next_u32() as f32 / u32::MAX as f32 * 2.0 - 1.0;
            match window % 8 {
                0 => 0.0,
                // d = 1 exactly: every k + 0.5 is a tie
                1 if el == 0 => 127.0,
                1 => (rng.next_u32() % 253) as f32 - 126.5,
                2 if el == 7 => -3.0e3,
                2 => unit * 1e-3,
                _ => unit * 10f32.powi((window / 8 % 14) as i32 - 9),
            }
        })
        .collect()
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

    /// The encoder is IEEE RNE everywhere: every finite f16 round-trips, and
    /// each midpoint between neighbours lands on the even pattern.
    #[test]
    fn f16_encode_is_rne_over_every_finite_value() {
        for bits in 0..0x7C00u16 {
            let v = f16_bits_to_f32(bits);
            assert_eq!(f32_to_f16_bits(v), bits, "round trip {bits:#06x}");
            assert_eq!(f32_to_f16_bits(-v), bits | 0x8000);
            if bits < 0x7BFF {
                let mid = (v + f16_bits_to_f32(bits + 1)) * 0.5;
                assert_eq!(
                    f32_to_f16_bits(mid),
                    bits + (bits & 1),
                    "midpoint after {bits:#06x}"
                );
            }
        }
        assert_eq!(f32_to_f16_bits(1e9), 0x7C00);
    }

    /// The Puli shapes land where the 4090 sweep put them.
    #[test]
    fn chunk_rule_matches_the_sweep() {
        for (rows, k, want) in [
            (19968, 6656, 8),   // ffn_gate, ffn_up
            (6656, 19968, 8),   // ffn_down
            (202_048, 6656, 8), // lm_head
            (4096, 6656, 4),    // attn_q, attn_gate
            (6656, 4096, 4),    // attn_output
            (256, 6656, 2),     // attn_k, attn_v
        ] {
            assert_eq!(chunk_blocks_for(rows, k / 128), want, "{rows}x{k}");
        }
    }

    /// Windows whose d lands in the f16 subnormal range keep their values,
    /// and a window below the format's floor reads as zero, never NaN.
    #[test]
    fn quant_survives_small_windows() {
        for absmax in [7e-3f32, 1e-3, 1e-4] {
            let x: Vec<f32> = (0..32).map(|i| absmax * (i as f32 - 15.5) / 15.5).collect();
            let (q, d) = quantize_activations_q8_1(&x);
            let df = f16_bits_to_f32(d[0]);
            for (xi, qi) in x.iter().zip(&q) {
                let err = (f32::from(*qi) * df - xi).abs();
                assert!(err <= absmax * 0.05, "absmax {absmax}: {xi} err {err}");
            }
        }
        let (q, d) = quantize_activations_q8_1(&[1e-9f32; 32]);
        assert!(q.iter().all(|&v| v == 0));
        assert_eq!(f16_bits_to_f32(d[0]), 1.0);
    }
}
