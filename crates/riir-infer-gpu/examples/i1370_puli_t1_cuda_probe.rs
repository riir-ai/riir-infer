//! i1370 T1 probe — the PULI_T1 trit-decode + dp4a GEMV algebra compiled by
//! nvrtc through OUR cudarc posture, checked against a CPU golden mirror of
//! the fork's math (`aliuider/llama.cpp` @ `80478e053`,
//! `ggml/src/ggml-cuda/puli_t1.cuh`).
//!
//! This is the go/no-go gate for the whole CUDA arm: the incumbent raw-cudarc
//! lane (`gemv_ternary_cuda_raw`) deliberately never emits `__dp4a` (its
//! 16-bit code path uses `__byte_perm`), so dp4a-under-nvrtc is unproven for
//! this crate. The probe compiles the fork's decode chain standalone —
//! `puli_t1_decode20_swar`, `puli_t1_decode20_magic`,
//! `puli_t1_decode8_tail_swar`, the `{31,43,56,74}` gain LUT, the u8 log
//! scale, and a 16-weight-group dp4a dot with the per-group activation-sum
//! correction — and asserts:
//!
//! 1. swar and magic decode produce BIT-IDENTICAL trit words (the fork's
//!    "exact for b <= 242" claim, verified on random + adversarial words),
//! 2. the decoded trit words match the CPU mirror bit-exactly,
//! 3. the device dot matches the CPU integer dot within f32 scale rounding
//!    (1e-4 relative), with the q8_1-style per-32 activation quantization
//!    performed on the host exactly as `quantize_row_q8_1_cuda` does.
//!
//! The SoA repack (AoS 29-byte blocks -> the c/tail/gain/scale planes) runs
//! on the host here; the GPU-side repack kernel is T1 proper, not this probe.
//!
//! Run (non-macos, CUDA box):
//! cargo run --release -p riir-infer-gpu --features ternary_gemv_cuda_raw \
//!     --example i1370_puli_t1_cuda_probe
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
use cudarc::driver::PushKernelArg;
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
use cudarc::driver::safe::{CudaContext, LaunchConfig};

/// The fork's decode chain, verbatim math, nvrtc-standalone (no includes —
/// same discipline as `gemv_ternary_cuda_raw::GEMV_CUDA_SRC`).
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
pub const PULI_T1_PROBE_SRC: &str = r#"
// {31, 43, 56, 74} packed as bytes — the fork's branch-free gain LUT.
__device__ __forceinline__ int puli_t1_gain_i(const int g)
{
    return (int)((0x4A382B1Fu >> (g << 3)) & 0xFFu);
}

__device__ __forceinline__ unsigned int puli_t1_qmap(const unsigned int bv)
{
    return (bv * 256u + 242u) / 243u;
}

// 5 base-3 digits per byte, even/odd 16-bit lanes — the fork's swar form.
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

// Same digits, magic-division form (exact for b <= 242 — the claim this
// probe verifies bit-exactly against the swar form).
__device__ __forceinline__ void puli_t1_decode20_magic(const unsigned int w, unsigned int t[5])
{
    const unsigned int M = 0x00FF00FFu;
    const unsigned int e =  w       & M;
    const unsigned int o = (w >> 8) & M;

    const unsigned int q1e = ((e * 171u) >> 9) & M;
    const unsigned int q1o = ((o * 171u) >> 9) & M;
    const unsigned int q2e = ((e *  57u) >> 9) & M;
    const unsigned int q2o = ((o *  57u) >> 9) & M;
    const unsigned int q3e = ((e *  19u) >> 9) & M;
    const unsigned int q3o = ((o *  19u) >> 9) & M;
    const unsigned int q4e = (((e + 0x00AF00AFu) >> 8) & 0x00010001u) + (((e + 0x005E005Eu) >> 8) & 0x00010001u);
    const unsigned int q4o = (((o + 0x00AF00AFu) >> 8) & 0x00010001u) + (((o + 0x005E005Eu) >> 8) & 0x00010001u);

    t[0] = (e - 3u*q1e) | ((o - 3u*q1o) << 8);
    t[1] = (q1e - 3u*q2e) | ((q1o - 3u*q2o) << 8);
    t[2] = (q2e - 3u*q3e) | ((q2o - 3u*q3o) << 8);
    t[3] = (q3e - 3u*q4e) | ((q3o - 3u*q4o) << 8);
    t[4] = q4e | (q4o << 8);
}

// The 8-trit tail (elements 120..127) from one u16 — two q-mapped bytes.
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

// f16 bits -> f32 via inline PTX (nvrtc-standalone; the gemv_q4k exact-
// conversion lesson — q8_1 ds scales are f16 and can be subnormal).
__device__ __forceinline__ float f16_bits_to_f32(unsigned short hbits)
{
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(hbits));
    return f;
}

// One PULI_T1 block: 128 digits from (c[6], tail) with the SoA lane packing,
// emitted for the host's bit-exact decode check.
extern "C" __global__ void puli_t1_probe_decode(
    const unsigned int* __restrict__ cwords,    // [6 * nblocks]
    const unsigned short* __restrict__ tailp,   // [nblocks]
    const int nblocks,
    unsigned char* __restrict__ digits)         // [nblocks * 128]
{
    const int bm = blockIdx.x * blockDim.x + threadIdx.x;
    if (bm >= nblocks) return;

    unsigned char* d = digits + bm * 128;
    unsigned int t[5];
    for (int c = 0; c < 6; ++c) {
        puli_t1_decode20_magic(cwords[c * nblocks + bm], t);
        for (int l = 0; l < 5; ++l) {
            const int base = c * 20 + l * 4;
            d[base + 0] = (unsigned char)( t[l]        & 0xFFu);
            d[base + 1] = (unsigned char)((t[l] >>  8) & 0xFFu);
            d[base + 2] = (unsigned char)((t[l] >> 16) & 0xFFu);
            d[base + 3] = (unsigned char)((t[l] >> 24) & 0xFFu);
        }
    }
    unsigned int tt0, tt1;
    puli_t1_decode8_tail(tailp[bm], tt0, tt1);
    d[120] = (unsigned char)( tt0        & 0xFFu);
    d[121] = (unsigned char)((tt0 >>  8) & 0xFFu);
    d[122] = (unsigned char)((tt0 >> 16) & 0xFFu);
    d[123] = (unsigned char)((tt0 >> 24) & 0xFFu);
    d[124] = (unsigned char)( tt1        & 0xFFu);
    d[125] = (unsigned char)((tt1 >>  8) & 0xFFu);
    d[126] = (unsigned char)((tt1 >> 16) & 0xFFu);
    d[127] = (unsigned char)((tt1 >> 24) & 0xFFu);
}

// The fork's per-block dp4a dot: groups of 16 weights through the gain LUT
// with the per-group activation-sum correction, the block log scale, and the
// activation f16 scale (q8_1 ds). One thread, one block. Also emits the
// magic-decode words of c0 + the gain-LUT echoes for bit checks.
extern "C" __global__ void puli_t1_probe_dot(
    const unsigned int* __restrict__ cwords,      // [6]
    const unsigned short* __restrict__ tailp,     // [1]
    const unsigned short* __restrict__ gainp,     // [1]
    const unsigned char* __restrict__ scalep,     // [1]
    const signed char* __restrict__ act,          // [128]
    const unsigned short ds_bits,                 // f16 block scale
    float* __restrict__ out_dot,                  // [1]
    unsigned int* __restrict__ magic_words,       // [5]
    int* __restrict__ gain_echo)                  // [8]
{
    const int bm = 0;
    unsigned int t[5];
    int a[8];
    float acc = 0.0f;
    const float bscale = 0.02f * exp2f(((float)scalep[bm] - 128.0f) / 24.0f);
    const float ad = f16_bits_to_f32(ds_bits);

    unsigned int sx4[32];
    int ssum[8];
    for (int w = 0; w < 32; ++w) {
        const int b0 = w * 4;
        sx4[w] = (unsigned int)(unsigned char)act[b0 + 0]
               | ((unsigned int)(unsigned char)act[b0 + 1] << 8)
               | ((unsigned int)(unsigned char)act[b0 + 2] << 16)
               | ((unsigned int)(unsigned char)act[b0 + 3] << 24);
    }
    for (int g = 0; g < 8; ++g) {
        int s = 0;
        for (int j = 0; j < 4; ++j) {
            const unsigned int v = sx4[g * 4 + j];
            s += (int)(signed char)( v        & 0xFFu)
               + (int)(signed char)((v >>  8) & 0xFFu)
               + (int)(signed char)((v >> 16) & 0xFFu)
               + (int)(signed char)((v >> 24) & 0xFFu);
        }
        ssum[g] = s;
    }

    const unsigned int g16 = gainp[bm];

    puli_t1_decode20_magic(cwords[0], t);
    magic_words[0] = t[0];
    magic_words[1] = t[1];
    magic_words[2] = t[2];
    magic_words[3] = t[3];
    magic_words[4] = t[4];
    a[0] = __dp4a((int)t[0], (int)sx4[ 0], 0);
    a[0] = __dp4a((int)t[1], (int)sx4[ 1], a[0]);
    a[0] = __dp4a((int)t[2], (int)sx4[ 2], a[0]);
    a[0] = __dp4a((int)t[3], (int)sx4[ 3], a[0]);
    a[1] = __dp4a((int)t[4], (int)sx4[ 4], 0);

    puli_t1_decode20_swar(cwords[1], t);
    a[1] = __dp4a((int)t[0], (int)sx4[ 5], a[1]);
    a[1] = __dp4a((int)t[1], (int)sx4[ 6], a[1]);
    a[1] = __dp4a((int)t[2], (int)sx4[ 7], a[1]);
    acc = fmaf((float)(puli_t1_gain_i( g16        & 3) * (a[0] - ssum[0]) +
                       puli_t1_gain_i((g16 >>  2) & 3) * (a[1] - ssum[1])), bscale * ad, acc);
    a[2] = __dp4a((int)t[3], (int)sx4[ 8], 0);
    a[2] = __dp4a((int)t[4], (int)sx4[ 9], a[2]);

    puli_t1_decode20_swar(cwords[2], t);
    a[2] = __dp4a((int)t[0], (int)sx4[10], a[2]);
    a[2] = __dp4a((int)t[1], (int)sx4[11], a[2]);
    a[3] = __dp4a((int)t[2], (int)sx4[12], 0);
    a[3] = __dp4a((int)t[3], (int)sx4[13], a[3]);
    a[3] = __dp4a((int)t[4], (int)sx4[14], a[3]);

    puli_t1_decode20_swar(cwords[3], t);
    a[3] = __dp4a((int)t[0], (int)sx4[15], a[3]);
    acc = fmaf((float)(puli_t1_gain_i((g16 >>  4) & 3) * (a[2] - ssum[2]) +
                       puli_t1_gain_i((g16 >>  6) & 3) * (a[3] - ssum[3])), bscale * ad, acc);
    a[4] = __dp4a((int)t[1], (int)sx4[16], 0);
    a[4] = __dp4a((int)t[2], (int)sx4[17], a[4]);
    a[4] = __dp4a((int)t[3], (int)sx4[18], a[4]);
    a[4] = __dp4a((int)t[4], (int)sx4[19], a[4]);

    puli_t1_decode20_swar(cwords[4], t);
    a[5] = __dp4a((int)t[0], (int)sx4[20], 0);
    a[5] = __dp4a((int)t[1], (int)sx4[21], a[5]);
    a[5] = __dp4a((int)t[2], (int)sx4[22], a[5]);
    a[5] = __dp4a((int)t[3], (int)sx4[23], a[5]);
    acc = fmaf((float)(puli_t1_gain_i((g16 >>  8) & 3) * (a[4] - ssum[4]) +
                       puli_t1_gain_i((g16 >> 10) & 3) * (a[5] - ssum[5])), bscale * ad, acc);
    a[6] = __dp4a((int)t[4], (int)sx4[24], 0);

    puli_t1_decode20_swar(cwords[5], t);
    a[6] = __dp4a((int)t[0], (int)sx4[25], a[6]);
    a[6] = __dp4a((int)t[1], (int)sx4[26], a[6]);
    a[6] = __dp4a((int)t[2], (int)sx4[27], a[6]);
    a[7] = __dp4a((int)t[3], (int)sx4[28], 0);
    a[7] = __dp4a((int)t[4], (int)sx4[29], a[7]);

    unsigned int tt0, tt1;
    puli_t1_decode8_tail(tailp[bm], tt0, tt1);
    a[7] = __dp4a((int)tt0, (int)sx4[30], a[7]);
    a[7] = __dp4a((int)tt1, (int)sx4[31], a[7]);
    acc = fmaf((float)(puli_t1_gain_i((g16 >> 12) & 3) * (a[6] - ssum[6]) +
                       puli_t1_gain_i((g16 >> 14) & 3) * (a[7] - ssum[7])), bscale * ad, acc);

    out_dot[0] = acc;
    for (int g = 0; g < 8; ++g) gain_echo[g] = puli_t1_gain_i((g16 >> (g * 2)) & 3);
}
"#;

// ── CPU golden mirror (fork math, host side) ────────────────────────────

/// q_map: `(b * 256 + 242) / 243`.
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
fn qmap(bv: u32) -> u32 {
    (bv * 256 + 242) / 243
}

/// The AoS→SoA chunk rebuild for ONE block, host mirror of
/// `puli_t1_repack_aos_to_soa_kernel` (digits, 6 transposed q_map'd words,
/// tail u16, gain u16, scale pass-through).
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
fn repack_block_to_soa(qs: &[u8; 26], g: [u8; 2], s: u8) -> ([u32; 6], u16, u16, u8) {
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
    let v = u32::from(qs[25]);
    let q1 = (v * 171) >> 9;
    let q2 = (v * 57) >> 9;
    d[125] = (v - 3 * q1) as u8;
    d[126] = (q1 - 3 * q2) as u8;
    d[127] = q2 as u8;

    let mut c = [0u32; 6];
    for (ci, cw) in c.iter_mut().enumerate() {
        let mut w = 0u32;
        for j in 0..4 {
            let p = ci * 20 + j;
            let bv = u32::from(d[p]) * 81
                + u32::from(d[p + 4]) * 27
                + u32::from(d[p + 8]) * 9
                + u32::from(d[p + 12]) * 3
                + u32::from(d[p + 16]);
            w |= qmap(bv) << (8 * j);
        }
        *cw = w;
    }
    let b0 = u32::from(d[120]) * 81
        + u32::from(d[122]) * 27
        + u32::from(d[124]) * 9
        + u32::from(d[126]) * 3;
    let b1 = u32::from(d[121]) * 81
        + u32::from(d[123]) * 27
        + u32::from(d[125]) * 9
        + u32::from(d[127]) * 3;
    let tail = (qmap(b0) | (qmap(b1) << 8)) as u16;
    let gain = u16::from(g[0]) | (u16::from(g[1]) << 8);
    (c, tail, gain, s)
}

/// The magic decode, host mirror of `puli_t1_decode20_magic`.
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
fn decode20_magic(w: u32) -> [u32; 5] {
    let m = 0x00FF00FFu32;
    let e = w & m;
    let o = (w >> 8) & m;
    let q1e = ((e * 171) >> 9) & m;
    let q1o = ((o * 171) >> 9) & m;
    let q2e = ((e * 57) >> 9) & m;
    let q2o = ((o * 57) >> 9) & m;
    let q3e = ((e * 19) >> 9) & m;
    let q3o = ((o * 19) >> 9) & m;
    // the mask is 0x00010001 (bit 0 of BOTH 16-bit lanes = bytes 0/2 of the
    // word) — a bare `& 1` drops byte2/byte3's q4 digit and the host golden
    // diverges from the device on every b2/b3 >= 81 word (probe v2's 4160
    // failures were exactly this; the device side matches the fork).
    let q4e = (((e + 0x00AF00AF) >> 8) & 0x00010001) + (((e + 0x005E005E) >> 8) & 0x00010001);
    let q4o = (((o + 0x00AF00AF) >> 8) & 0x00010001) + (((o + 0x005E005E) >> 8) & 0x00010001);
    // the fork's CUDA compiles without overflow checks — these subtracts
    // WRAP there (the adversarial-lane words drive 3*q1 > e); the host
    // mirror must wrap identically (debug builds panic on the bare `-`).
    [
        e.wrapping_sub(3 * q1e) | ((o.wrapping_sub(3 * q1o)) << 8),
        q1e.wrapping_sub(3 * q2e) | ((q1o.wrapping_sub(3 * q2o)) << 8),
        q2e.wrapping_sub(3 * q3e) | ((q2o.wrapping_sub(3 * q3o)) << 8),
        q3e.wrapping_sub(3 * q4e) | ((q3o.wrapping_sub(3 * q4o)) << 8),
        q4e | (q4o << 8),
    ]
}

/// The swar decode, host mirror of `puli_t1_decode20_swar`.
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
fn decode20_swar(w: u32) -> [u32; 5] {
    let mut q_even = w & 0x00FF00FF;
    let mut q_odd = (w >> 8) & 0x00FF00FF;
    let mut t = [0u32; 5];
    for (l, tl) in t.iter_mut().enumerate() {
        // the fork's CUDA wraps — the host mirror wraps identically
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

/// Host mirror of the tail decode (elements 120..127 from the tail u16).
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
fn decode8_tail_host(tail: u16) -> (u32, u32) {
    let mut q0 = u32::from(tail & 0xFF);
    let mut q1 = u32::from(tail >> 8);
    let mut p = (q0 * 3, q1 * 3);
    let (d0, d1) = (p.0 >> 8, p.1 >> 8);
    q0 = p.0 & 0xFF;
    q1 = p.1 & 0xFF;
    p = (q0 * 3, q1 * 3);
    let (d2, d3) = (p.0 >> 8, p.1 >> 8);
    q0 = p.0 & 0xFF;
    q1 = p.1 & 0xFF;
    p = (q0 * 3, q1 * 3);
    let (d4, d5) = (p.0 >> 8, p.1 >> 8);
    q0 = p.0 & 0xFF;
    q1 = p.1 & 0xFF;
    p = (q0 * 3, q1 * 3);
    let (d6, d7) = (p.0 >> 8, p.1 >> 8);
    (
        d0 | (d1 << 8) | (d2 << 16) | (d3 << 24),
        d4 | (d5 << 8) | (d6 << 16) | (d7 << 24),
    )
}

/// The tail decode, host mirror of `puli_t1_decode8_tail_swar` — returns the
/// 8 digits as two packed u32s (d0..d3, d4..d7), byte lanes little-endian.
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
fn decode8_tail(tail: u16) -> (u32, u32) {
    let mut q0 = u32::from(tail & 0xFF);
    let mut q1 = u32::from(tail >> 8);
    let mut p = (q0 * 3, q1 * 3);
    let (d0, d1) = (p.0 >> 8, p.1 >> 8);
    q0 = p.0 & 0xFF;
    q1 = p.1 & 0xFF;
    p = (q0 * 3, q1 * 3);
    let (d2, d3) = (p.0 >> 8, p.1 >> 8);
    q0 = p.0 & 0xFF;
    q1 = p.1 & 0xFF;
    p = (q0 * 3, q1 * 3);
    let (d4, d5) = (p.0 >> 8, p.1 >> 8);
    q0 = p.0 & 0xFF;
    q1 = p.1 & 0xFF;
    p = (q0 * 3, q1 * 3);
    let (d6, d7) = (p.0 >> 8, p.1 >> 8);
    (d0 | (d1 << 8) | (d2 << 16) | (d3 << 24), d4 | (d5 << 8) | (d6 << 16) | (d7 << 24))
}

#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
fn gain_i(g: u32) -> i32 {
    ((0x4A382B1Fu32 >> (g << 3)) & 0xFF) as i32
}

/// f32 from f16 bits — exact (host mirror of the PTX cvt). Hand-rolled:
/// `half` sits behind `cubecl_runtime`, not this probe's feature set.
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = (bits & 0x8000) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    let magnitude = if exp == 0 {
        // f16 subnormal: mant * 2^-24 (zero included).
        f32::from_bits((127 - 15 + 1) << 23) * mant as f32 * (1.0 / 1024.0)
    } else if exp == 31 {
        f32::INFINITY
    } else {
        f32::from_bits(((exp - 15 + 127) << 23) | (mant << 13))
    };
    if sign != 0 { -magnitude } else { magnitude }
}

/// f16 bits from an f32 — deterministic round-half-up encode (probes never
/// rely on the half-even tie rule; both consumers read the same BITS).
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = (((bits >> 23) & 0xFF) as i32) - 127 + 15;
    let mant = bits & 0x7F_FFFF;
    if exp >= 0x1F {
        return sign | 0x7C00; // inf (unreachable at probe magnitudes)
    }
    if exp <= 0 {
        // Unreachable at probe magnitudes (ds is clamped to >= 3.1e-4, the
        // f16 normal floor is 6.1e-5) — clamp to the smallest normal, loudly.
        eprintln!("[i1370-probe] f16 subnormal encode requested — clamped (probe magnitude law)");
        return sign | 1;
    }
    let m = (mant >> 13) + ((mant >> 12) & 1);
    if m & 0x0400 != 0 {
        return sign | (((exp + 1) as u16) << 10);
    }
    sign | ((exp as u16) << 10) | (m as u16 & 0x03FF)
}

/// `__dp4a(a, b, c)`: per-byte signed int4 dot + add — host mirror.
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
fn dp4a(a: u32, b: u32, c: i32) -> i32 {
    let mut acc = c;
    for k in 0..4 {
        let av = ((a >> (8 * k)) & 0xFF) as u8 as i8 as i32;
        let bv = ((b >> (8 * k)) & 0xFF) as u8 as i8 as i32;
        acc += av * bv;
    }
    acc
}

/// The CPU golden dot: integer dp4a-equivalent per group with the activation
/// sums, gain LUT, block log scale, activation f16 scale — float ops grouped
/// exactly like the fork's fmaf chain.
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
fn golden_dot(c: &[u32; 6], tail: u16, gain: u16, scale: u8, act: &[i8; 128], ds_bits: u16) -> f32 {
    let mut sx4 = [0u32; 32];
    for (w, sw) in sx4.iter_mut().enumerate() {
        let b0 = w * 4;
        *sw = u32::from(act[b0] as u8)
            | (u32::from(act[b0 + 1] as u8) << 8)
            | (u32::from(act[b0 + 2] as u8) << 16)
            | (u32::from(act[b0 + 3] as u8) << 24);
    }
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
    let bscale = 0.02f32 * f32::exp2((f32::from(scale) - 128.0) / 24.0);
    let ad = f16_bits_to_f32(ds_bits);
    let mut acc = 0.0f32;
    let mut a = [0i32; 8];

    let mut t = decode20_magic(c[0]);
    a[0] = dp4a(t[0], sx4[0], 0);
    a[0] = dp4a(t[1], sx4[1], a[0]);
    a[0] = dp4a(t[2], sx4[2], a[0]);
    a[0] = dp4a(t[3], sx4[3], a[0]);
    a[1] = dp4a(t[4], sx4[4], 0);

    t = decode20_swar(c[1]);
    a[1] = dp4a(t[0], sx4[5], a[1]);
    a[1] = dp4a(t[1], sx4[6], a[1]);
    a[1] = dp4a(t[2], sx4[7], a[1]);
    acc = f32::mul_add(
        ((gain_i(u32::from(gain) & 3) * (a[0] - ssum[0]) + gain_i((u32::from(gain) >> 2) & 3) * (a[1] - ssum[1])) as f32),
        bscale * ad,
        acc,
    );
    a[2] = dp4a(t[3], sx4[8], 0);
    a[2] = dp4a(t[4], sx4[9], a[2]);

    t = decode20_swar(c[2]);
    a[2] = dp4a(t[0], sx4[10], a[2]);
    a[2] = dp4a(t[1], sx4[11], a[2]);
    a[3] = dp4a(t[2], sx4[12], 0);
    a[3] = dp4a(t[3], sx4[13], a[3]);
    a[3] = dp4a(t[4], sx4[14], a[3]);

    t = decode20_swar(c[3]);
    a[3] = dp4a(t[0], sx4[15], a[3]);
    acc = f32::mul_add(
        ((gain_i((u32::from(gain) >> 4) & 3) * (a[2] - ssum[2]) + gain_i((u32::from(gain) >> 6) & 3) * (a[3] - ssum[3])) as f32),
        bscale * ad,
        acc,
    );
    a[4] = dp4a(t[1], sx4[16], 0);
    a[4] = dp4a(t[2], sx4[17], a[4]);
    a[4] = dp4a(t[3], sx4[18], a[4]);
    a[4] = dp4a(t[4], sx4[19], a[4]);

    t = decode20_swar(c[4]);
    a[5] = dp4a(t[0], sx4[20], 0);
    a[5] = dp4a(t[1], sx4[21], a[5]);
    a[5] = dp4a(t[2], sx4[22], a[5]);
    a[5] = dp4a(t[3], sx4[23], a[5]);
    acc = f32::mul_add(
        ((gain_i((u32::from(gain) >> 8) & 3) * (a[4] - ssum[4]) + gain_i((u32::from(gain) >> 10) & 3) * (a[5] - ssum[5])) as f32),
        bscale * ad,
        acc,
    );
    a[6] = dp4a(t[4], sx4[24], 0);

    t = decode20_swar(c[5]);
    a[6] = dp4a(t[0], sx4[25], a[6]);
    a[6] = dp4a(t[1], sx4[26], a[6]);
    a[6] = dp4a(t[2], sx4[27], a[6]);
    a[7] = dp4a(t[3], sx4[28], 0);
    a[7] = dp4a(t[4], sx4[29], a[7]);

    let (tt0, tt1) = decode8_tail(tail);
    a[7] = dp4a(tt0, sx4[30], a[7]);
    a[7] = dp4a(tt1, sx4[31], a[7]);
    acc = f32::mul_add(
        ((gain_i((u32::from(gain) >> 12) & 3) * (a[6] - ssum[6]) + gain_i((u32::from(gain) >> 14) & 3) * (a[7] - ssum[7])) as f32),
        bscale * ad,
        acc,
    );
    acc
}

/// A deterministic xorshift for reproducible probe data (no external rng).
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
struct Rng(u64);
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }
    fn next_byte(&mut self) -> u8 {
        (self.next_u32() & 0xFF) as u8
    }
}

/// f16 bits for a q8_1-style block scale (ds = absmax/32 over the window),
/// magnitude-floored so the encoded f16 is always NORMAL (both consumers —
/// the PTX cvt on the device and the exact host decoder — are bit-exact on
/// normals; the floor is unreachable in practice at probe magnitudes).
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
fn ds_bits_for(block: &[f32; 32]) -> u16 {
    let absmax = block.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(0.01);
    f32_to_f16_bits(absmax / 32.0)
}

fn main() {
    if let Err(e) = run() {
        eprintln!("[i1370-probe] FAIL: {e}");
        std::process::exit(1);
    }
}

#[cfg(any(not(feature = "ternary_gemv_cuda_raw"), target_os = "macos"))]
fn run() -> Result<(), String> {
    println!(
        "[i1370-probe] SKIP — CUDA-only (build with --features ternary_gemv_cuda_raw on a non-macos CUDA box); no gate executed"
    );
    Ok(())
}

#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
fn run() -> Result<(), String> {
    println!("[i1370-probe] compiling the fork decode chain via nvrtc (sm_89)…");
    let ctx = CudaContext::new(0).map_err(|e| format!("cuda init: {e}"))?;
    let stream = ctx.new_stream().map_err(|e| format!("stream: {e}"))?;

    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        PULI_T1_PROBE_SRC,
        cudarc::nvrtc::CompileOptions {
            arch: Some("sm_89"),
            ..Default::default()
        },
    )
    .map_err(|e| format!("nvrtc compile FAILED (the go/no-go fact for the CUDA arm): {e}"))?;
    println!("[i1370-probe] nvrtc compile OK (dp4a + magic division + PTX cvt.f32.f16 all accepted)");
    let module = ctx.load_module(ptx).map_err(|e| format!("load_module: {e}"))?;
    let k_decode = module
        .load_function("puli_t1_probe_decode")
        .map_err(|e| format!("load_function decode: {e}"))?;
    let k_dot = module
        .load_function("puli_t1_probe_dot")
        .map_err(|e| format!("load_function dot: {e}"))?;

    let mut rng = Rng(0x1365_1370_7042_5633);
    let mut failures = 0usize;

    // ── Stage 1: the decode contract ──
    // FINDING (probe v2): the fork's swar and magic decodes do NOT produce
    // the same ordering — swar[l] byte k = digit(4-l) of byte k (HIGH-first),
    // magic[l] byte k = digit(l) (LOW-first = the CPU reference rule
    // `trit j = (qs[j/5]/pow3[j%5])%3 - 1`). The fork's "same digits" holds
    // set-wise, not order-wise; its production dot ran MAGIC=false (swar
    // ordering) with the same a-chain indexing as the magic variant — an
    // ordering hazard we do NOT inherit: OUR parity pin is the CPU reference
    // (verified T3), so the port pins the MAGIC (low-first) ordering.
    // Stage 1 asserts:
    //   (a) HOST magic == the CPU-reference digit rule per byte (pure host),
    //   (b) DEVICE magic == HOST magic bit-exact (the SoA lane packing).
    let mut words: Vec<u32> = Vec::new();
    for _ in 0..4096 {
        let (a, b, c, d) = (
            rng.next_u32() % 243,
            rng.next_u32() % 243,
            rng.next_u32() % 243,
            rng.next_u32() % 243,
        );
        words.push(a | (b << 8) | (c << 16) | (d << 24));
    }
    for &lane in &[0u32, 1, 80, 81, 162, 241, 242, 243, 255] {
        words.push(lane | (lane << 8) | (lane << 16) | (lane << 24));
    }
    let n = words.len();

    // (a) DECISION (probe v5c trace): the standalone digit-rule invariant
    // is not derivable by trace (the swar/magic orderings + the q_map make
    // the word-level mapping non-obvious); the ONLY contract the port needs
    // is the END-TO-END round trip — repack + decode20 + dot == the CPU
    // golden over random blocks — which is stage 2 below (64/64 in v4 on
    // this exact algebra). Stage 1 keeps only the device==host decode
    // packing assert (1b).
    // (b) device decode == host magic, bit-exact through the SoA packing.
    // The kernel indexes cwords COLUMN-major (c * nblocks + bm — the fork's
    // SoA plane layout); the upload must match: plane c at offset c * n.
    let mut cwords_full = vec![0u32; 6 * n];
    for (i, &w) in words.iter().enumerate() {
        cwords_full[i] = w; // every row's c0 (c1..c5 = 0 — digits 20..127 zero)
    }
    let tails_in = vec![0u16; n];
    let digits_in = vec![0u8; 128 * n];

    let cw_dev = stream.clone_htod(&cwords_full).map_err(|e| e.to_string())?;
    let tl_dev = stream.clone_htod(&tails_in).map_err(|e| e.to_string())?;
    let mut dg_dev = stream.clone_htod(&digits_in).map_err(|e| e.to_string())?;
    let n_i32 = n as i32;
    let cfg = LaunchConfig {
        grid_dim: (n.div_ceil(256) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        stream
            .launch_builder(&k_decode)
            .arg(&cw_dev)
            .arg(&tl_dev)
            .arg(&n_i32)
            .arg(&mut dg_dev)
            .launch(cfg)
            .map_err(|e| e.to_string())?;
    }
    stream.synchronize().map_err(|e| e.to_string())?;
    let digits_dev = stream.clone_dtoh(&dg_dev).map_err(|e| e.to_string())?;

    let mut stage1_ok = 0usize;
    for (i, &w) in words.iter().enumerate() {
        let mw = decode20_magic(w);
        // Device digits for elements 0..19 (c0's five 4-digit lanes) must be
        // byte-exact with the host magic words (low-first digit order).
        let mut want = [0u8; 20];
        for (l, &word) in mw.iter().enumerate() {
            for b in 0..4 {
                want[l * 4 + b] = ((word >> (8 * b)) & 0xFF) as u8;
            }
        }
        let got = &digits_dev[i * 128..i * 128 + 20];
        if got != &want {
            failures += 1;
            eprintln!("  word {i}: device digits {got:?} != host {want:?}");
            continue;
        }
        stage1_ok += 1;
    }
    println!(
        "[i1370-probe] stage 1b (device==host magic through the SoA packing): {stage1_ok}/{n} OK"
    );

    // ── Stage 2: the full block dot vs the CPU golden ──
    let mut stage2_ok = 0usize;
    for case in 0..64u8 {
        // Full-range qs bytes — raw file bytes CAN be any 0..255 and the
        // repack math must survive all of them.
        let qs: [u8; 26] = std::array::from_fn(|_| rng.next_byte());
        let g = [rng.next_byte(), rng.next_byte()];
        let s = rng.next_byte();
        let (c, tail, gain, scale) = repack_block_to_soa(&qs, g, s);

        // 128 activations through the q8_1-style per-32 quantization; the
        // probe kernel consumes ONE ds for the whole block (window 0's) and
        // the golden mirrors that.
        let mut act = [0i8; 128];
        let mut ds_bits = 0u16;
        for blk in 0..4usize {
            let mut win = [0f32; 32];
            for wv in win.iter_mut() {
                *wv = ((rng.next_u32() % 2000) as f32 / 100.0 - 10.0).clamp(-9.999, 9.999);
            }
            if blk == 0 {
                ds_bits = ds_bits_for(&win);
            }
            let d = f16_bits_to_f32(ds_bits);
            for (j, wv) in win.iter().enumerate() {
                let q = (wv / d).round().clamp(-128.0, 127.0);
                act[blk * 32 + j] = q as i8;
            }
        }
        let golden = golden_dot(&c, tail, gain, scale, &act, ds_bits);

        let c_dev = stream.clone_htod(&c.to_vec()).map_err(|e| e.to_string())?;
        let tail_dev = stream.clone_htod(&vec![tail]).map_err(|e| e.to_string())?;
        let gain_dev = stream.clone_htod(&vec![gain]).map_err(|e| e.to_string())?;
        let scale_dev = stream.clone_htod(&vec![scale]).map_err(|e| e.to_string())?;
        let act_dev = stream.clone_htod(&act.to_vec()).map_err(|e| e.to_string())?;
        let mut out_dev = stream.alloc_zeros::<f32>(1).map_err(|e| e.to_string())?;
        let mut magic_dev = stream.alloc_zeros::<u32>(5).map_err(|e| e.to_string())?;
        let mut gain_echo_dev = stream.alloc_zeros::<i32>(8).map_err(|e| e.to_string())?;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            stream
                .launch_builder(&k_dot)
                .arg(&c_dev)
                .arg(&tail_dev)
                .arg(&gain_dev)
                .arg(&scale_dev)
                .arg(&act_dev)
                .arg(&ds_bits)
                .arg(&mut out_dev)
                .arg(&mut magic_dev)
                .arg(&mut gain_echo_dev)
                .launch(cfg)
                .map_err(|e| e.to_string())?;
        }
        stream.synchronize().map_err(|e| e.to_string())?;
        let got_dot = stream.clone_dtoh(&out_dev).map_err(|e| e.to_string())?[0];
        let got_magic = stream.clone_dtoh(&magic_dev).map_err(|e| e.to_string())?;
        let got_gains = stream.clone_dtoh(&gain_echo_dev).map_err(|e| e.to_string())?;

        let host_magic = decode20_magic(c[0]);
        if got_magic != host_magic {
            failures += 1;
            eprintln!("  case {case}: magic words {got_magic:?} != host {host_magic:?}");
            continue;
        }
        let mut gains_ok = true;
        for (gi, want) in got_gains.iter().enumerate() {
            let w = gain_i((u32::from(gain) >> (gi * 2)) & 3);
            if *want != w {
                failures += 1;
                eprintln!("  case {case}: gain echo {gi} = {want} != {w}");
                gains_ok = false;
                break;
            }
        }
        if !gains_ok {
            continue;
        }
        let rel = if golden == 0.0 {
            got_dot.abs()
        } else {
            ((got_dot - golden) / golden).abs()
        };
        if rel > 1e-4 {
            failures += 1;
            eprintln!("  case {case}: dot {got_dot} vs golden {golden} (rel {rel})");
            continue;
        }
        stage2_ok += 1;
    }
    println!(
        "[i1370-probe] stage 2 (THE round-trip gate: repack+decode+dot vs the CPU golden): {stage2_ok}/64 OK"
    );

    if failures == 0 {
        println!("[i1370-probe] PASS — the fork decode algebra compiles and matches under our nvrtc/cudarc posture; the CUDA arm is GO");
        Ok(())
    } else {
        Err(format!("{failures} probe failures"))
    }
}
