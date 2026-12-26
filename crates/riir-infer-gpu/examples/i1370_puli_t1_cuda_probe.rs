//! i1370 T1 probe — the PULI_T1 trit-decode + dp4a GEMV algebra compiled by
//! nvrtc through OUR cudarc posture, checked against INDEPENDENT oracles: the
//! CPU-reference trit rule (element digits) and the dequantize reference dot
//! (the fork's math, `aliuider/llama.cpp` @ `80478e053`,
//! `ggml/src/ggml-cuda/puli_t1.cuh`).
//!
//! This is the go/no-go gate for the whole CUDA arm: the incumbent raw-cudarc
//! lane (`gemv_ternary_cuda_raw`) deliberately never emits `__dp4a` (its
//! 16-bit code path uses `__byte_perm`), so dp4a-under-nvrtc is unproven for
//! this crate. The probe compiles the fork's decode chain standalone —
//! `puli_t1_decode20_swar` (the ONLY q-mapped decoder; magic is a raw-byte
//! decoder and is garbage on the repack's q-mapped words — verdict
//! 4af90242, 1/243 measured), `puli_t1_decode8_tail_swar`, the {31,43,56,74}
//! gain LUT, the u8 log scale, and a 16-weight-group dp4a dot with the
//! per-group activation-sum correction — and asserts:
//!
//! 1. the DEVICE digits match the CPU-reference trit rule (element_trit + 1
//!    over the RAW packed bytes) bit-exactly, on all six planes + tail —
//!    an INDEPENDENT oracle, never a decode-mirror echo,
//! 2. the device dot matches the dequantize reference (f64: Σ trit·gain·
//!    bscale·q·d over the same packed bytes, activation quantization error
//!    CANCELLED) within 1e-5 · Σ|wᵢ·xᵢ|.
//!
//! The SoA repack (AoS 29-byte blocks -> the c/tail/gain/scale planes) runs
//! on the host here; the GPU-side repack kernel is T1 proper, not this probe.
//!
//! History note: probe v2-v9's stage-2 "CPU golden" shared the kernel's
//! c0-magic decode (common-mode — the v9 mix decoded c0 with magic, garbage
//! on q-mapped words) and its 64/64 pass proved device==host, not
//! correctness; v10 fixes the decode domain and swaps the oracle.
//!
//! Run (non-macos, CUDA box):
//! cargo run --release -p riir-infer-gpu --features ternary_gemv_cuda_raw \
//!     --example i1370_puli_t1_cuda_probe
//!
//! Host gate (macOS/amo or any CUDA-less box — same binary, no feature):
//! cargo run --release -p riir-infer-gpu --example i1370_puli_t1_cuda_probe
//! The ALGEBRA without the device: stage 1 runs the production chain
//! (repack -> q-mapped planes -> swar digits) against the CPU-reference trit
//! rule on the same block inventory the device run uses; stage 2 checks the
//! dot association mirror against the INDEPENDENT f64 dequantize oracle on
//! the same 64 cases (per-group diagnostic on the first failure) and the v9
//! c0-magic mix must go RED vs the oracle (negative control, evaluated
//! regardless of the swar result). What stays device-only on the 4090:
//! nvrtc compile, dp4a/PTX semantics, device-vs-host bit equality.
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
// emitted for the host's bit-exact decode check. SWAR decode ONLY (verdict
// 4af90242 r2): the repack q-maps every word byte, swar is the exact q-mapped
// decoder (high-digit-first = element-aligned), magic is a RAW-byte decoder
// and is garbage on q-mapped words (1/243 — measured both sides).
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
        puli_t1_decode20_swar(cwords[c * nblocks + bm], t);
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
// activation f16 scale (q8_1 ds). One thread, one block. SWAR decode on all
// six words (verdict 4af90242 r2 — the v9 c0-magic mix was common-mode).
// Also emits the swar-decode words of c0 + the gain-LUT echoes for bit checks.
extern "C" __global__ void puli_t1_probe_dot(
    const unsigned int* __restrict__ cwords,      // [6]
    const unsigned short* __restrict__ tailp,     // [1]
    const unsigned short* __restrict__ gainp,     // [1]
    const float* __restrict__ bscalep,            // [1] host-precomputed 0.02·exp2((s-128)/24)
    const signed char* __restrict__ act,          // [128]
    const unsigned short* __restrict__ ds4p,      // [4] per-32-window f16 scales
    const int mix,                                // 1 = the v9 c0-magic mix (negative control)
    float* __restrict__ out_dot,                  // [1]
    unsigned int* __restrict__ magic_words,       // [5]
    int* __restrict__ gain_echo)                  // [8]
{
    const int bm = 0;
    unsigned int t[5];
    int a[8];
    float acc = 0.0f;
    // The HOST bscale already carries the 0.02 gain factor folded in
    // (0.02·exp2((s−128)/24) — gain_i's {31,43,56,74} are LUT×50, so the
    // 0.02 lives in the PLANE, not in the kernel; the fork's exp2f table
    // baked 0.02 in because ITS gain LUT is the raw integers — our port
    // passes the product. Doubling 0.02 in-kernel reads every weight 50×
    // too large — probe v10b's uniform 50.000× dot/ref ratio.)
    const float bscale = bscalep[bm];
    // per-32-window ds (verdict r1: per-window indexing must be exercised)
    float ad4[4];
    for (int w = 0; w < 4; ++w) ad4[w] = f16_bits_to_f32(ds4p[w]);
    // No in-kernel 0.02 — the host plane carries the folded product
    // (0.02·exp2(...); gain_i returns LUT×50).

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

    // Negative-control seat (verdict r2 condition 3): mix=1 reproduces the v9
    // bug exactly — c0 through the RAW-byte magic decoder on q-mapped words.
    if (mix) {
        puli_t1_decode20_magic(cwords[0], t);
    } else {
        puli_t1_decode20_swar(cwords[0], t);
    }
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
                       puli_t1_gain_i((g16 >>  2) & 3) * (a[1] - ssum[1])), bscale * ad4[0], acc);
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
                       puli_t1_gain_i((g16 >>  6) & 3) * (a[3] - ssum[3])), bscale * ad4[1], acc);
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
                       puli_t1_gain_i((g16 >> 10) & 3) * (a[5] - ssum[5])), bscale * ad4[2], acc);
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
                       puli_t1_gain_i((g16 >> 14) & 3) * (a[7] - ssum[7])), bscale * ad4[3], acc);

    out_dot[0] = acc;
    for (int g = 0; g < 8; ++g) gain_echo[g] = puli_t1_gain_i((g16 >> (g * 2)) & 3);
}
"#;

// ── CPU golden mirror (fork math, host side) ────────────────────────────

/// q_map: `(b * 256 + 242) / 243` (the fork's form — written as div_ceil,
/// bit-identical: (x + 243 − 1) / 243).
fn qmap(bv: u32) -> u32 {
    (bv * 256).div_ceil(243)
}

/// The AoS→SoA chunk rebuild for ONE block, host mirror of
/// `puli_t1_repack_aos_to_soa_kernel` (digits, 6 transposed q_map'd words,
/// tail u16, gain u16, scale pass-through).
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

/// The magic decode, host mirror of `puli_t1_decode20_magic` — RETAINED as a
/// reference artifact only (verdict 4af90242: magic is a RAW-byte decoder;
/// the repack's q-mapped words must NEVER go through it — 1/243 measured).
#[allow(dead_code)]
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

/// The swar decode, host mirror of `puli_t1_decode20_swar` — the exact
/// decoder for the repack's Q-MAPPED words (verdict 4af90242: swar(qmap)
/// high-first is 243/243 exact; magic on q-mapped words is 1/243 garbage).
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
#[allow(dead_code)]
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
    (
        d0 | (d1 << 8) | (d2 << 16) | (d3 << 24),
        d4 | (d5 << 8) | (d6 << 16) | (d7 << 24),
    )
}

fn gain_i(g: u32) -> i32 {
    ((0x4A382B1Fu32 >> (g << 3)) & 0xFF) as i32
}

/// f32 from f16 bits — exact (host mirror of the PTX cvt). Hand-rolled:
/// `half` sits behind `cubecl_runtime`, not this probe's feature set.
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
fn dp4a(a: u32, b: u32, c: i32) -> i32 {
    let mut acc = c;
    for k in 0..4 {
        let av = ((a >> (8 * k)) & 0xFF) as u8 as i8 as i32;
        let bv = ((b >> (8 * k)) & 0xFF) as u8 as i8 as i32;
        acc += av * bv;
    }
    acc
}

/// The host dot mirrors — EXACT association mirrors of the probe dot kernel
/// (dp4a integer chain, per-pair `(float)(i32)` cast, `mul_add(pair, bscale·
/// ad4[k], acc)` per fmaf site, per-32-window ds, host bscale). `mix = true`
/// reproduces the v9 bug (c0 through the RAW-byte magic decoder on q-mapped
/// words) for the negative control; `mix = false` is the swar production
/// mirror the to_bits() comparison asserts against.
fn dot_mirror(
    c: &[u32; 6],
    tail: u16,
    gain: u16,
    bscale: f32,
    act: &[i8; 128],
    ds4: &[u16; 4],
    mix: bool,
) -> (f32, [i32; 8]) {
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
    let ad4 = [
        f16_bits_to_f32(ds4[0]),
        f16_bits_to_f32(ds4[1]),
        f16_bits_to_f32(ds4[2]),
        f16_bits_to_f32(ds4[3]),
    ];
    let mut acc = 0.0f32;
    let mut a = [0i32; 8];

    let mut t = if mix {
        decode20_magic(c[0])
    } else {
        decode20_swar(c[0])
    };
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
        (gain_i(u32::from(gain) & 3) * (a[0] - ssum[0])
            + gain_i((u32::from(gain) >> 2) & 3) * (a[1] - ssum[1])) as f32,
        bscale * ad4[0],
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
        (gain_i((u32::from(gain) >> 4) & 3) * (a[2] - ssum[2])
            + gain_i((u32::from(gain) >> 6) & 3) * (a[3] - ssum[3])) as f32,
        bscale * ad4[1],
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
        (gain_i((u32::from(gain) >> 8) & 3) * (a[4] - ssum[4])
            + gain_i((u32::from(gain) >> 10) & 3) * (a[5] - ssum[5])) as f32,
        bscale * ad4[2],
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
        (gain_i((u32::from(gain) >> 12) & 3) * (a[6] - ssum[6])
            + gain_i((u32::from(gain) >> 14) & 3) * (a[7] - ssum[7])) as f32,
        bscale * ad4[3],
        acc,
    );
    (acc, a)
}

/// The fork's gain LUT {0.62, 0.86, 1.12, 1.48} in f64 for the dequantize
/// oracle — the fork's integer LUT {31,43,56,74} × 0.02. The SAME 0.02 is
/// what the host bscale plane folds for the kernel's raw-int LUT, so the
/// oracle consumes the LUT as gains and the u8 log scale as PURE exp2 —
/// never fold 0.02 into the oracle's scale term too (probe v10c: that read
/// the oracle 50× small and every dot/ref ratio sat at exactly 50.000×).
const GAIN_LUT_F64: [f64; 4] = [0.62, 0.86, 1.12, 1.48];

/// A deterministic xorshift for reproducible probe data (no external rng).
struct Rng(u64);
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

// ── The HOST gate (runs wherever the CUDA probe cannot — macOS/amo and any
// CUDA-less box): the SAME algebra without the device. The case builders and
// the oracle below are kept in lockstep with the device run's inline copies
// (same rng seed -> the same case values); each run is checked against the
// reference independently, so a drift between the two builders cannot produce
// a false green — only a weaker case set.

#[cfg(any(not(feature = "ternary_gemv_cuda_raw"), target_os = "macos"))]
fn reference_digits(qs: &[u8; 26]) -> [u8; 128] {
    std::array::from_fn(|e| ((u32::from(qs[e / 5]) / u32::pow(3, (e % 5) as u32)) % 3) as u8)
}

/// The host digit assembly — the device decode kernel's exact layout
/// (`puli_t1_probe_decode`): word c's t[l] byte j lands at element
/// c*20 + l*4 + j; the tail's two swar u32s interleave the b0/b1 digit
/// pairs into elements 120..128.
#[cfg(any(not(feature = "ternary_gemv_cuda_raw"), target_os = "macos"))]
fn assemble_digits_swar(c: &[u32; 6], tail: u16) -> [u8; 128] {
    let mut d = [0u8; 128];
    for (ci, w) in c.iter().enumerate() {
        let t = decode20_swar(*w);
        for (l, tl) in t.iter().enumerate() {
            let base = ci * 20 + l * 4;
            for j in 0..4usize {
                d[base + j] = ((tl >> (8 * j)) & 0xFF) as u8;
            }
        }
    }
    let (tt0, tt1) = decode8_tail(tail);
    for j in 0..4usize {
        d[120 + j] = ((tt0 >> (8 * j)) & 0xFF) as u8;
        d[124 + j] = ((tt1 >> (8 * j)) & 0xFF) as u8;
    }
    d
}

#[cfg(any(not(feature = "ternary_gemv_cuda_raw"), target_os = "macos"))]
fn run() -> Result<(), String> {
    let mut rng = Rng(0x1365_1370_7042_5633);
    let mut failures = 0usize;

    // ── Stage 1 (host): the decode contract through the PRODUCTION chain ──
    // Same inventory as the device run: 4096 random valid-byte blocks + the
    // 243-value byte sweep + the three constant-trit blocks.
    let n_random = 4096usize;
    let n_sweep = 243usize;
    let n_const = 3usize;
    let n = n_random + n_sweep + n_const;
    let mut stage1_ok = 0usize;
    for i in 0..n {
        let qs: [u8; 26] = if i < n_random {
            std::array::from_fn(|bi| {
                if bi < 25 {
                    (rng.next_u32() % 243) as u8
                } else {
                    (rng.next_u32() % 27) as u8
                }
            })
        } else if i < n_random + n_sweep {
            let v = (i - n_random) as u8;
            let mut qs = [0u8; 26];
            qs[0] = v;
            qs
        } else {
            let dd = (i - n_random - n_sweep) as u8; // 0, 1, 2
            let mut qs = [121u8 * dd; 26];
            qs[25] = 13 * dd;
            qs
        };
        let (c, tail, _g, _s) = repack_block_to_soa(&qs, [0, 0], 128);
        let want = reference_digits(&qs);
        let got = assemble_digits_swar(&c, tail);
        if got != want {
            failures += 1;
            if failures <= 4 {
                let first = got
                    .iter()
                    .zip(want.iter())
                    .position(|(g, w)| g != w)
                    .map_or(-1i64, |p| p as i64);
                eprintln!("  block {i}: host swar digits differ (first diff at element {first})");
            }
            continue;
        }
        stage1_ok += 1;
    }
    println!(
        "[i1370-probe] stage 1 HOST (repack -> swar digits == CPU-reference trit rule, all 6 planes + tail): {stage1_ok}/{n} OK"
    );

    // ── Stage 2 (host): the association mirror vs the INDEPENDENT oracle ──
    let mut stage2_ok = 0usize;
    let mut mix_red = 0usize;
    let mut first_group_dump = false;
    for case in 0..64u8 {
        let qs: [u8; 26] = std::array::from_fn(|bi| {
            if bi < 25 {
                (rng.next_u32() % 243) as u8
            } else {
                (rng.next_u32() % 27) as u8
            }
        });
        let g = [
            rng.next_byte() & 3 | (rng.next_byte() & 3) << 2,
            rng.next_byte() & 3 | (rng.next_byte() & 3) << 2,
        ];
        let s = rng.next_byte();
        let (c, tail, gain, scale) = repack_block_to_soa(&qs, g, s);

        // 128 activations through the q8_1-style per-32 quantization (the
        // device run's builder, same seed -> same values).
        let mut act = [0i8; 128];
        let mut ds_bits4 = [0u16; 4];
        for blk in 0..4usize {
            let mut win = [0f32; 32];
            for wv in win.iter_mut() {
                *wv = ((rng.next_u32() % 2000) as f32 / 100.0 - 10.0).clamp(-9.999, 9.999);
            }
            ds_bits4[blk] = ds_bits_for(&win);
            let d = f16_bits_to_f32(ds_bits4[blk]);
            for (j, wv) in win.iter().enumerate() {
                let q = (wv / d).round().clamp(-128.0, 127.0);
                act[blk * 32 + j] = q as i8;
            }
        }

        // INDEPENDENT oracle (f64): dequantize the packed block through the
        // CPU reference rule, dot against q·d; per-group sums for the
        // diagnostic. The scale term is PURE exp2 — GAIN_LUT_F64 already
        // carries the 0.02 the plane folds for the kernel's integer LUT.
        let mut ref_sum = 0f64;
        let mut absum = 0f64;
        let mut ref_groups = [0f64; 8];
        for j in 0..128usize {
            let byte = qs[j / 5];
            let digit = (u32::from(byte) / u32::pow(3, (j % 5) as u32) % 3) as i8;
            let trit = digit - 1;
            let gain_idx = ((u32::from(g[j / 64]) >> (2 * ((j / 16) % 4))) & 3) as usize;
            let scale_pow = f64::exp2((f64::from(scale) - 128.0) / 24.0);
            let w = f64::from(trit) * GAIN_LUT_F64[gain_idx] * scale_pow;
            let sub = j / 32;
            let x = f64::from(act[j]) * f64::from(f16_bits_to_f32(ds_bits4[sub]));
            ref_sum += w * x;
            absum += (w * x).abs();
            ref_groups[j / 16] += w * x;
        }
        let bscale_f32 = 0.02f32 * f32::exp2((f32::from(scale) - 128.0) / 24.0);
        let (mirror_swar, mirror_a) =
            dot_mirror(&c, tail, gain, bscale_f32, &act, &ds_bits4, false);
        let (mirror_mix, _) = dot_mirror(&c, tail, gain, bscale_f32, &act, &ds_bits4, true);

        let denom = (absum as f32).max(1e-30);
        // Negative control FIRST — never skipped by a swar failure (the v11
        // artifact). On the host the mix's common-mode check is trivial (the
        // mix mirror IS its own comparator); the assertion is the oracle RED.
        let rel_mix = (mirror_mix - ref_sum as f32).abs() / denom;
        if rel_mix > 1e-5 {
            mix_red += 1;
        }

        // (iii) the asserted gate: the swar mirror vs the INDEPENDENT
        // dequantize oracle within 1e-5 · Σ|wᵢ·xᵢ| (f64 oracle).
        let rel = (mirror_swar - ref_sum as f32).abs() / denom;
        if rel > 1e-5 {
            failures += 1;
            eprintln!("  case {case}: dot {mirror_swar} vs dequantize-ref {ref_sum} (rel {rel})");
            if !first_group_dump {
                first_group_dump = true;
                // Per-group diagnostic (8 groups of 16 weights): the mirror's
                // group term vs the oracle's group sum — pins WHICH group's
                // scale/association is wrong in one run.
                let mut ssum = [0i32; 8];
                for (gi, gs) in ssum.iter_mut().enumerate() {
                    let mut acc = 0i32;
                    for j in 0..16usize {
                        acc += i32::from(act[gi * 16 + j]);
                    }
                    *gs = acc;
                }
                eprintln!("  case {case} per-group (mirror term vs oracle group sum):");
                for gi in 0..8usize {
                    let gterm = gain_i((u32::from(gain) >> (gi * 2)) & 3) as f32
                        * (mirror_a[gi] - ssum[gi]) as f32
                        * bscale_f32
                        * f16_bits_to_f32(ds_bits4[gi / 2]);
                    let oterm = ref_groups[gi];
                    let ratio = if oterm.abs() > 1e-12 {
                        f64::from(gterm) / oterm
                    } else {
                        f64::NAN
                    };
                    eprintln!(
                        "    group {gi}: mirror {gterm:.6} vs oracle {oterm:.6} (ratio {ratio:.4})"
                    );
                }
            }
            continue;
        }
        stage2_ok += 1;
    }
    println!(
        "[i1370-probe] stage 2 HOST (repack+decode+dot mirror vs the INDEPENDENT dequantize oracle, 1e-5·Σ|wx|): {stage2_ok}/64 OK"
    );
    println!(
        "[i1370-probe] negative control HOST: the v9 c0-magic mix mirror went RED vs the oracle on {mix_red}/64 cases"
    );
    if mix_red == 0 {
        failures += 1;
        eprintln!(
            "  negative control FAILED to fire — the oracle did not catch the v9 bug on any case"
        );
    }

    if failures == 0 {
        println!(
            "[i1370-probe] PASS — the swar decode + dot algebra matches the independent oracles on this host; the 4090 device gate (nvrtc/dp4a/device-vs-host bits) is the remaining step"
        );
        Ok(())
    } else {
        Err(format!("{failures} probe failures"))
    }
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
    println!(
        "[i1370-probe] nvrtc compile OK (dp4a + magic division + PTX cvt.f32.f16 all accepted)"
    );
    let module = ctx
        .load_module(ptx)
        .map_err(|e| format!("load_module: {e}"))?;
    let k_decode = module
        .load_function("puli_t1_probe_decode")
        .map_err(|e| format!("load_function decode: {e}"))?;
    let k_dot = module
        .load_function("puli_t1_probe_dot")
        .map_err(|e| format!("load_function dot: {e}"))?;

    let mut rng = Rng(0x1365_1370_7042_5633);
    let mut failures = 0usize;

    // ── Stage 1: the decode contract through the PRODUCTION chain ──
    // FINDING (verdict 4af90242, r1+r2 — supersedes the v2-v9 ordering note):
    // the repack Q-MAPS every word byte ((b·256+242)/243), and the two fork
    // decoders live in DIFFERENT byte domains — swar is the exact Q-MAPPED
    // decoder (high-digit-first; its serial ×3 chain's 3^l error amplification
    // stays exact because qmap's ≤ 0.996 scale-up error keeps 81·err < 256),
    // while magic is a RAW-byte decoder and produces garbage on q-mapped words
    // (1/243 measured over all 243 values, both sides of the verdict round).
    // The repack's byte j of word c encodes elements {20c+j, 20c+j+4, …,
    // 20c+j+16} high-first, so swar gives t[l] byte j = element(20c+4l+j) and
    // dp4a(t[l], sx4[5c+l]) covers exactly elements 20c+4l..+4 — the fork's
    // a-chain is element-aligned with swar (its production MAGIC=false combo).
    // The probe v9 mix (c0 magic, rest swar) was COMMON-MODE: kernel and
    // golden agreed with each other while c0 decoded garbage. The port pins
    // SWAR on all six words.
    // Stage 1 (v10, verdict r2 condition 2): the host REPACK runs first (the
    // production shape — v9 uploaded raw words, a domain the kernel never
    // sees), ALL SIX planes populated, and the device digits are asserted
    // against the CPU-reference trit rule (element_trit + 1 over the RAW
    // packed bytes) — an INDEPENDENT oracle, never a decode-mirror echo.
    // Blocks: 4096 random valid-byte blocks + a 243-value byte sweep + the
    // three constant-trit blocks (verdict r1's directed coverage).
    let n_random = 4096usize;
    let n_sweep = 243usize;
    let n_const = 3usize;
    let n = n_random + n_sweep + n_const;
    let mut cwords_full = vec![0u32; 6 * n];
    let mut tails_in = vec![0u16; n];
    let mut want_all = vec![0u8; 128 * n];
    for i in 0..n {
        let qs: [u8; 26] = if i < n_random {
            std::array::from_fn(|bi| {
                if bi < 25 {
                    (rng.next_u32() % 243) as u8
                } else {
                    (rng.next_u32() % 27) as u8
                }
            })
        } else if i < n_random + n_sweep {
            // the byte sweep: qs[0] = v (0..242), the rest 0 — every valid
            // byte value through the full chain.
            let v = (i - n_random) as u8;
            let mut qs = [0u8; 26];
            qs[0] = v;
            qs
        } else {
            // constant-trit blocks: digit d everywhere → every byte =
            // Σ d·3^k (d=0 → 0; d=1 → 121; d=2 → 242); qs[25] holds only
            // elements 125..127 (3 slots) → byte = d·(1+3+9) = 13d.
            let d = (i - n_random - n_sweep) as u32 + 1; // 1, 2, 3 → d-1 = 0,1,2
            let dd = d - 1;
            let mut qs = [121u8 * dd as u8; 26];
            qs[25] = (13 * dd) as u8;
            qs
        };
        let (c, tail, _g, _s) = repack_block_to_soa(&qs, [0, 0], 128);
        for (plane, cw) in cwords_full[i..].iter_mut().step_by(n).enumerate() {
            *cw = c[plane];
        }
        tails_in[i] = tail;
        for j in 0..128usize {
            want_all[i * 128 + j] =
                ((u32::from(qs[j / 5]) / u32::pow(3, (j % 5) as u32)) % 3) as u8;
        }
    }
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
    for i in 0..n {
        let want = &want_all[i * 128..(i + 1) * 128];
        let got = &digits_dev[i * 128..(i + 1) * 128];
        if got != want {
            failures += 1;
            if failures <= 4 {
                let first = got
                    .iter()
                    .zip(want.iter())
                    .position(|(g, w)| g != w)
                    .map_or(-1, |p| p as i64);
                eprintln!("  block {i}: device digits differ (first diff at {first})");
            }
            continue;
        }
        stage1_ok += 1;
    }
    println!(
        "[i1370-probe] stage 1 (repack → device swar digits == CPU-reference trit rule, all 6 planes + tail): {stage1_ok}/{n} OK"
    );

    // ── Stage 2: the full block dot vs the INDEPENDENT dequantize oracle ──
    // (verdict 4af90242 r1/r2): the v9 "CPU golden" shared the kernel's decode
    // (common-mode). This oracle dequantizes the packed 29-byte blocks through
    // the CPU reference (puli_t1_element_trit + GAIN_LUT + log scale) and dots
    // against the dequantized activations q·d — the quantization error CANCELS
    // because both sides consume the same q values and d scales. Bound:
    // |got − ref| ≤ 1e-5 · Σ|wᵢ·xᵢ| (f64 reference sum so the oracle's own
    // rounding never eats the bound).
    let mut stage2_ok = 0usize;
    let mut mix_red = 0usize;
    let mut mix_common_bad = 0usize;
    for case in 0..64u8 {
        // VALID base-3 bytes only (verdict r2 condition 1): qs[0..25] ∈ 0..242
        // (5 digits × 3^4 = 243 values), qs[25] ∈ 0..26 (3 digits — slots
        // 128..130 pad). Bytes above are kernel-UNDEFINED (the repack would
        // produce a digit of 3); the real GGUF's byte domain is the converter's
        // 0..242 by construction.
        let qs: [u8; 26] = std::array::from_fn(|bi| {
            if bi < 25 {
                (rng.next_u32() % 243) as u8
            } else {
                (rng.next_u32() % 27) as u8
            }
        });
        let g = [
            rng.next_byte() & 3 | (rng.next_byte() & 3) << 2,
            rng.next_byte() & 3 | (rng.next_byte() & 3) << 2,
        ];
        let s = rng.next_byte();
        let (c, tail, gain, scale) = repack_block_to_soa(&qs, g, s);

        // 128 activations through the q8_1-style per-32 quantization — each
        // window its OWN ds (verdict r1: the v9 block-shared ds left per-window
        // indexing untested). The kernel consumes all four ds values.
        let mut act = [0i8; 128];
        let mut ds_bits4 = [0u16; 4];
        for blk in 0..4usize {
            let mut win = [0f32; 32];
            for wv in win.iter_mut() {
                *wv = ((rng.next_u32() % 2000) as f32 / 100.0 - 10.0).clamp(-9.999, 9.999);
            }
            ds_bits4[blk] = ds_bits_for(&win);
            let d = f16_bits_to_f32(ds_bits4[blk]);
            for (j, wv) in win.iter().enumerate() {
                let q = (wv / d).round().clamp(-128.0, 127.0);
                act[blk * 32 + j] = q as i8;
            }
        }

        // INDEPENDENT oracle (f64): dequantize the packed block through the
        // CPU reference rule, dot against q·d.
        let mut ref_sum = 0f64;
        let mut absum = 0f64;
        for j in 0..128usize {
            let byte = qs[j / 5];
            let digit = (u32::from(byte) / u32::pow(3, (j % 5) as u32) % 3) as i8;
            let trit = digit - 1;
            let gain_idx = ((u32::from(g[j / 64]) >> (2 * ((j / 16) % 4))) & 3) as usize;
            // The scale term is PURE exp2 — GAIN_LUT_F64 already carries the
            // 0.02 the host plane folds for the kernel's integer LUT; an
            // extra 0.02 here read the oracle 50× small (v10b's uniform
            // 50.000× dot/ref).
            let scale_pow = f64::exp2((f64::from(scale) - 128.0) / 24.0);
            let w = f64::from(trit) * GAIN_LUT_F64[gain_idx] * scale_pow;
            let sub = j / 32;
            let x = f64::from(act[j]) * f64::from(f16_bits_to_f32(ds_bits4[sub]));
            ref_sum += w * x;
            absum += (w * x).abs();
        }
        // Host-precomputed bscale plane (verdict r1 accepted: the kernel never
        // computes exp2f — bit-parity with the host mirror across toolchains).
        let bscale_f32 = 0.02f32 * f32::exp2((f32::from(scale) - 128.0) / 24.0);
        // Host mirrors, exact association (swar = the asserted posture; mix =
        // the v9 bug for the negative control).
        let (mirror_swar, _) = dot_mirror(&c, tail, gain, bscale_f32, &act, &ds_bits4, false);
        let (mirror_mix, _) = dot_mirror(&c, tail, gain, bscale_f32, &act, &ds_bits4, true);

        let c_dev = stream.clone_htod(&c.to_vec()).map_err(|e| e.to_string())?;
        let tail_dev = stream.clone_htod(&vec![tail]).map_err(|e| e.to_string())?;
        let gain_dev = stream.clone_htod(&vec![gain]).map_err(|e| e.to_string())?;
        let bscale_dev = stream
            .clone_htod(&vec![bscale_f32])
            .map_err(|e| e.to_string())?;
        let act_dev = stream
            .clone_htod(&act.to_vec())
            .map_err(|e| e.to_string())?;
        let ds_dev = stream
            .clone_htod(&ds_bits4.to_vec())
            .map_err(|e| e.to_string())?;
        let out0_dev = stream.alloc_zeros::<f32>(1).map_err(|e| e.to_string())?;
        let out1_dev = stream.alloc_zeros::<f32>(1).map_err(|e| e.to_string())?;
        let magic0_dev = stream.alloc_zeros::<u32>(5).map_err(|e| e.to_string())?;
        let magic1_dev = stream.alloc_zeros::<u32>(5).map_err(|e| e.to_string())?;
        let mut gain_echo_dev = stream.alloc_zeros::<i32>(8).map_err(|e| e.to_string())?;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        // Posture 0: swar on all six (production). Posture 1: the v9 mix.
        for (mix, out_dev, magic_dev) in [
            (0i32, &out0_dev, &magic0_dev),
            (1i32, &out1_dev, &magic1_dev),
        ] {
            unsafe {
                stream
                    .launch_builder(&k_dot)
                    .arg(&c_dev)
                    .arg(&tail_dev)
                    .arg(&gain_dev)
                    .arg(&bscale_dev)
                    .arg(&act_dev)
                    .arg(&ds_dev)
                    .arg(&mix)
                    .arg(out_dev)
                    .arg(magic_dev)
                    .arg(&mut gain_echo_dev)
                    .launch(cfg)
                    .map_err(|e| e.to_string())?;
            }
        }
        stream.synchronize().map_err(|e| e.to_string())?;
        let got_swar = stream.clone_dtoh(&out0_dev).map_err(|e| e.to_string())?[0];
        let got_mix = stream.clone_dtoh(&out1_dev).map_err(|e| e.to_string())?[0];
        let got_words0 = stream.clone_dtoh(&magic0_dev).map_err(|e| e.to_string())?;
        let got_gains = stream
            .clone_dtoh(&gain_echo_dev)
            .map_err(|e| e.to_string())?;

        let denom = (absum as f32).max(1e-30);
        // (ii) the negative control (verdict r2 condition 3) — evaluated
        // BEFORE any continue: the v11 run's (i)-check continue skipped the
        // mix checks entirely and the "to_bits-green on every case" summary
        // line reported an artifact, not a result. The v9 mix must stay
        // GREEN against its own mirror (the common-mode proof) and RED
        // against the independent oracle.
        let mix_common_ok = got_mix.to_bits() == mirror_mix.to_bits();
        if !mix_common_ok {
            failures += 1;
            mix_common_bad += 1;
            eprintln!(
                "  case {case}: mix dot {got_mix} != mix mirror {mirror_mix} (common-mode broken?)"
            );
        }
        let rel_mix = (got_mix - ref_sum as f32).abs() / denom;
        if rel_mix > 1e-5 {
            mix_red += 1;
        }

        // decode check: device swar words == host swar mirror (bit-exact).
        let host_swar = decode20_swar(c[0]);
        if got_words0 != host_swar {
            failures += 1;
            eprintln!("  case {case}: swar words {got_words0:?} != host {host_swar:?}");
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
        // (i) device(swar) vs mirrored-host association: to_bits EQUALITY.
        if got_swar.to_bits() != mirror_swar.to_bits() {
            failures += 1;
            eprintln!(
                "  case {case}: swar dot {got_dot_bits_check} != mirror bits {mirror_bits_check}",
                got_dot_bits_check = got_swar,
                mirror_bits_check = mirror_swar
            );
            continue;
        }
        // (ii) handled above (hoisted before the continue points).
        // (iii) the asserted gate: device(swar) vs the INDEPENDENT dequantize
        // oracle within 1e-5 · Σ|wᵢ·xᵢ| (f64 oracle).
        let rel = (got_swar - ref_sum as f32).abs() / denom;
        if rel > 1e-5 {
            failures += 1;
            eprintln!("  case {case}: dot {got_swar} vs dequantize-ref {ref_sum} (rel {rel})");
            continue;
        }
        stage2_ok += 1;
    }
    println!(
        "[i1370-probe] stage 2 (repack+decode+dot vs the INDEPENDENT dequantize oracle, 1e-5·Σ|wx|): {stage2_ok}/64 OK"
    );
    println!(
        "[i1370-probe] negative control: the v9 c0-magic mix went RED vs the oracle on {mix_red}/64 cases (mix common-mode to_bits-green on {}/64)",
        64 - mix_common_bad
    );
    if mix_red == 0 {
        failures += 1;
        eprintln!(
            "  negative control FAILED to fire — the oracle did not catch the v9 bug on any case"
        );
    }

    if failures == 0 {
        println!(
            "[i1370-probe] PASS — the fork decode algebra compiles and matches under our nvrtc/cudarc posture; the CUDA arm is GO"
        );
        Ok(())
    } else {
        Err(format!("{failures} probe failures"))
    }
}
