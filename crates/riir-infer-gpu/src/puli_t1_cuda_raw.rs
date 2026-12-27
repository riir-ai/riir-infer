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
//!   fork's interleaved 36-byte `block_q8_1` struct. The driver hands the
//!   kernel the per-16 group sums and the f32 window scales precomputed: they
//!   are row-independent, so the row loop must not redo them.
//! - **ref** is caller-side per-row f16 aux (the layer's `PuliAux.ref_`),
//!   never part of the repack output.
//!
//! ## Gate
//!
//! G1 (verdict-agreed, two comparisons): device vs mirrored-host association
//! `to_bits()` EQUAL (explicit mul_add at every fmaf site, same chunk size) + device vs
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

#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
use std::error::Error;
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
use std::fmt;
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
use std::sync::Arc;
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
use std::time::{Duration, Instant};

#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
use cudarc::driver::PushKernelArg;
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
use cudarc::driver::safe::{
    CudaContext, CudaFunction, CudaGraph, CudaModule, CudaSlice, CudaStream, LaunchConfig,
};
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
use cudarc::driver::{DevicePtr, DeviceRepr, ValidAsZeroBits, sys};

// The host half moved to `puli_t1_host` (platform-neutral — the Metal lane
// consumes the same fns). Re-exported here so the CUDA lane's consumers keep
// their paths and the device G1 arms' `use super::*` keeps resolving.
pub use crate::puli_q4_1_host::Q41SoaHost;
pub use crate::puli_t1_host::{
    GemvCall, PULI_T1_BLOCK_BYTES, PULI_T1_BLOCK_SIZE, PuliT1SoaHost, RepackError, TestRng,
    chunk_blocks_for, decode8_tail, decode20_swar, dequantize_dot_block_f64, dp4a, f16_bits_to_f32,
    f32_to_f16_bits, gain_i, gain_idx_of, mirror_dot_block, mirror_gemv_row, puli_t1_log_scale,
    qmap, quantize_activations_q8_1, repack_puli_t1_blocks,
};

// -- the device half (kernel lane): PULI_T1_GEMV_CUDA_SRC ----------------

/// The PULI_T1 GEMV CUDA source -- the port of the fork's
/// `puli_t1_soa_gemv_kernel` onto OUR interface contract (the pinned
/// four inputs; swar decode on all six words -- the q-mapped decoder;
/// dp4a int path; the folded bscale plane consumed raw; flat q8 + a
/// separate global-indexed f16 ds array with kernel-side ssum16; +-127 q).
/// One thread per (row, chunk of `chunk` blocks); `puli_t1_gemv_fold` then
/// folds the chunk partials in ascending order, so split-K is deterministic
/// (no atomics) and the host mirror reproduces it bit for bit. Everything
/// row-independent (group sums, f32 window scales) arrives precomputed, and
/// the activation words are read in place, never staged into locals.
pub const PULI_T1_GEMV_CUDA_SRC: &str = r#"
__device__ __forceinline__ int puli_t1_gain_i(const int g)
{
    return (int)((0x4A382B1Fu >> (g << 3)) & 0xFFu);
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
// sd8 are the per-32-window activation scales, already f32.
__device__ __forceinline__ float puli_t1_dot_block_swar(
    const unsigned int c0, const unsigned int c1, const unsigned int c2,
    const unsigned int c3, const unsigned int c4, const unsigned int c5,
    const unsigned int tail, const unsigned int g16, const float bscale,
    const unsigned int* __restrict__ sx4, const short* __restrict__ ssum16,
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

// Round to fp16 (nearest even) and back: the window scale's f16 storage.
__device__ __forceinline__ float puli_t1_through_f16(const float f)
{
    unsigned short h;
    float back;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    asm("cvt.f32.f16 %0, %1;" : "=f"(back) : "h"(h));
    return back;
}

// One GEMV of a launch. Every pass takes a table of jobs and runs them side
// by side, so small matrices share the GPU instead of queueing for it.
struct puli_t1_job {
    // PULI_T1, 29 B per block: c0..c3 (uint4), c4..c5 (uint2), tail | gain
    // << 16 (uint), scale code (uchar). Q4_1, 20 B per window: nibbles
    // (uint4), scale | offset << 16 as f16 bits (uint).
    const void* w[4];
    const float* scale;   // the 256 folded block scales
    const float* x;
    unsigned int* q;      // flat q8 bytes as LE words, 32 per block
    short* ssum;          // 8 group sums per block
    float* d;             // 4 window scales per block
    float* partial;
    const float* ref_aux; // null = no per-row scale
    float* dst;
    const float* sign;    // K input signs; read by the forward's passes only
    int M;
    int nblk;             // 128-wide blocks per row
    int q4_1;             // 0 = PULI_T1
    int chunk;            // blocks per split-K chunk
};

__device__ __forceinline__ int puli_t1_ceil_div(const int a, const int b)
{
    return (a + b - 1) / b;
}

// The job this CTA serves in a pass where job `it` owns `ctas` CTAs; `cta`
// becomes the index within the job. Returns past the last job. The job is
// copied: read through the table, every field is reloaded per weight block.
#define PULI_T1_PICK(job, cta, ctas)                                   \
    int cta = blockIdx.x;                                              \
    const puli_t1_job* it = jobs;                                      \
    for (int left = count; ; ++it, --left) {                           \
        if (left == 0) return;                                         \
        const int n = (ctas);                                          \
        if (cta < n) break;                                            \
        cta -= n;                                                      \
    }                                                                  \
    const puli_t1_job job = *it;

__device__ __forceinline__ float puli_t1_f16(const unsigned int bits)
{
    const unsigned short h = (unsigned short)bits;
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

// One Q4_1 window (32 weights) against the shared Q8 activations.
__device__ __forceinline__ float puli_t1_dot_q4_1(
    const uint4 n, const unsigned int scale_offset,
    const unsigned int* __restrict__ q, const short* __restrict__ ssum,
    const float d, const float acc)
{
    const unsigned int m = 0x0F0F0F0Fu;
    int dot = __dp4a((int)(n.x & m), (int)q[0], 0);
    dot = __dp4a((int)(n.y & m), (int)q[1], dot);
    dot = __dp4a((int)(n.z & m), (int)q[2], dot);
    dot = __dp4a((int)(n.w & m), (int)q[3], dot);
    dot = __dp4a((int)((n.x >> 4) & m), (int)q[4], dot);
    dot = __dp4a((int)((n.y >> 4) & m), (int)q[5], dot);
    dot = __dp4a((int)((n.z >> 4) & m), (int)q[6], dot);
    dot = __dp4a((int)((n.w >> 4) & m), (int)q[7], dot);
    const float offset = puli_t1_f16(scale_offset >> 16) * (float)(ssum[0] + ssum[1]);
    return fmaf(fmaf(puli_t1_f16(scale_offset), (float)dot, offset), d, acc);
}

// Pass 0: one thread per 32-window, bit-equal to the host quantizer
// (quantize_activations_q8_1). Needs nvrtc's IEEE defaults: f32 division
// correctly rounded, no flush-to-zero; roundf is half-away like the host.
extern "C" __global__ void puli_t1_quantize(
    const puli_t1_job* __restrict__ jobs, const int count)
{
    PULI_T1_PICK(job, cta, puli_t1_ceil_div(4 * it->nblk, blockDim.x))
    const int w = cta * blockDim.x + threadIdx.x;
    if (w >= 4 * job.nblk) return;
    const float* __restrict__ xw = job.x + (size_t)w * 32;
    unsigned int* __restrict__ q = job.q;
    short* __restrict__ ssum = job.ssum;
    float absmax = 0.0f;
    for (int i = 0; i < 32; ++i) absmax = fmaxf(absmax, fabsf(xw[i]));
    float dw = puli_t1_through_f16(absmax / 127.0f);
    if (dw == 0.0f) dw = 1.0f; // a zero (or sub-f16) window
    job.d[w] = dw;
    for (int g = 0; g < 2; ++g) {
        int sum = 0;
        for (int i = 0; i < 4; ++i) {
            unsigned int word = 0;
            for (int j = 0; j < 4; ++j) {
                const float r = roundf(xw[g * 16 + i * 4 + j] / dw);
                const int v = (int)fminf(fmaxf(r, -127.0f), 127.0f);
                word |= ((unsigned int)v & 0xFFu) << (8 * j);
                sum += v;
            }
            q[(size_t)w * 8 + g * 4 + i] = word;
        }
        ssum[(size_t)w * 2 + g] = (short)sum;
    }
}

// Pass 1: one thread per (row, chunk).
extern "C" __global__ void puli_t1_gemv_partial(
    const puli_t1_job* __restrict__ jobs, const int count)
{
    PULI_T1_PICK(job, cta,
        puli_t1_ceil_div(it->M, blockDim.x) * puli_t1_ceil_div(it->nblk, it->chunk))
    const int M = job.M;
    const int row_ctas = puli_t1_ceil_div(M, blockDim.x);
    const int row = (cta % row_ctas) * blockDim.x + threadIdx.x;
    if (row >= M) return;
    const int c = cta / row_ctas;
    const int b0 = c * job.chunk;
    const int b1 = min(b0 + job.chunk, job.nblk);

    float acc = 0.0f;
    if (job.q4_1) {
        const uint4* __restrict__ nibbles = (const uint4*)job.w[0];
        const unsigned int* __restrict__ scale_offset = (const unsigned int*)job.w[1];
        for (int w = b0 * 4; w < b1 * 4; ++w) {
            const size_t at = (size_t)w * (size_t)M + (size_t)row;
            acc = puli_t1_dot_q4_1(nibbles[at], scale_offset[at],
                job.q + (size_t)w * 8, job.ssum + (size_t)w * 2, job.d[w], acc);
        }
    } else {
        const uint4* __restrict__ c03 = (const uint4*)job.w[0];
        const uint2* __restrict__ c45 = (const uint2*)job.w[1];
        const unsigned int* __restrict__ tail_gain = (const unsigned int*)job.w[2];
        const unsigned char* __restrict__ code = (const unsigned char*)job.w[3];
        for (int blk = b0; blk < b1; ++blk) {
            const size_t bm = (size_t)blk * (size_t)M + (size_t)row;
            const uint4 lo = c03[bm];
            const uint2 hi = c45[bm];
            const unsigned int tg = tail_gain[bm];
            acc += puli_t1_dot_block_swar(
                lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, tg & 0xFFFFu, tg >> 16,
                job.scale[code[bm]],
                job.q + (size_t)blk * 32, job.ssum + (size_t)blk * 8, job.d + (size_t)blk * 4);
        }
    }
    job.partial[(size_t)c * (size_t)M + (size_t)row] = acc;
}

// Pass 2: fold the chunk partials ascending, then the per-row ref epilogue.
extern "C" __global__ void puli_t1_gemv_fold(
    const puli_t1_job* __restrict__ jobs, const int count)
{
    PULI_T1_PICK(job, cta, puli_t1_ceil_div(it->M, blockDim.x))
    const int M = job.M;
    const int row = cta * blockDim.x + threadIdx.x;
    if (row >= M) return;
    const int chunks = puli_t1_ceil_div(job.nblk, job.chunk);
    const float* __restrict__ partial = job.partial;
    float acc = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        acc += partial[(size_t)c * (size_t)M + (size_t)row];
    }
    job.dst[row] = job.ref_aux ? acc * job.ref_aux[row] : acc;
}
"#;

// -- the GEMV driver ------------------------------------------------------

/// Threads per CTA: scheduling only.
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
const CTA_THREADS: u32 = 64;

/// One matrix on the device, in the plane order of the kernel's `w[]`.
/// `code` (the PULI_T1 scale codes) is absent for Q4_1.
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
struct PuliT1WeightBuffers {
    planes: Vec<CudaSlice<u32>>,
    code: Option<CudaSlice<u8>>,
    rows: usize,
    nblk: usize,
}

/// The kernels' `puli_t1_job`, field for field.
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Job {
    pub(crate) w: [u64; 4],
    pub(crate) scale: u64,
    pub(crate) x: u64,
    pub(crate) q: u64,
    pub(crate) ssum: u64,
    pub(crate) d: u64,
    pub(crate) partial: u64,
    pub(crate) ref_aux: u64,
    pub(crate) dst: u64,
    pub(crate) sign: u64,
    pub(crate) m: i32,
    pub(crate) nblk: i32,
    pub(crate) q4_1: i32,
    pub(crate) chunk: i32,
}

// SAFETY: `repr(C)` device addresses and i32s, laid out like the kernel's
// struct (no padding: thirteen 8-byte fields, then four 4-byte ones).
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
unsafe impl DeviceRepr for Job {}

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
    pub(crate) stream: Arc<CudaStream>,
    /// quantize, chunk partials, ordered fold.
    passes: [CudaFunction; 3],
    /// Overrides [`chunk_blocks_for`] for every matrix.
    chunk_blocks: Option<usize>,
    pub(crate) cta_threads: u32,
    _module: Arc<CudaModule>,
    weights: Vec<PuliT1WeightBuffers>,
    slots: Vec<CallBuffers>,
    plan: Option<Plan>,
    scale: CudaSlice<f32>,
}

/// A batch turned into launches. The job table and the graph hold raw device
/// addresses into `slots`, so [`PuliT1GemmCudaRaw::fill_slot`] drops the plan
/// whenever a slot buffer moves.
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
struct Plan {
    /// (weight, has ref) per call: what the job table baked in.
    calls: Vec<(usize, bool)>,
    /// Run lengths over `calls`.
    groups: Vec<usize>,
    jobs: CudaSlice<Job>,
    /// Per group: its span in `jobs` and the CTA count of each pass.
    launches: Vec<(std::ops::Range<usize>, [u32; 3])>,
    graph: Option<CudaGraph>,
}

/// How a batch reaches the GPU. Same kernels, same order, same bits.
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Submit {
    /// One driver launch per pass.
    Launches,
    /// Capture the pass sequence once, then replay it with one launch: for a
    /// batch that repeats every token.
    Graph,
}

#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
impl PuliT1GemmCudaRaw {
    /// Init the context + compile the kernels (sm_89 target) on device 0.
    pub fn new() -> Result<Self, PuliT1GemmError> {
        Self::with_schedule(None, CTA_THREADS)
    }

    /// [`Self::new`] with one chunk size for every matrix (`>= nblk` is the
    /// plain sk = 1 walk) and an explicit CTA width. The width only moves work
    /// between CTAs: no result bit depends on it.
    pub fn with_schedule(
        chunk_blocks: Option<usize>,
        cta_threads: u32,
    ) -> Result<Self, PuliT1GemmError> {
        if chunk_blocks == Some(0) || !(1..=1024).contains(&cta_threads) {
            return Err(PuliT1GemmError::Cuda(format!(
                "chunk_blocks {chunk_blocks:?} / cta_threads {cta_threads} out of range"
            )));
        }
        let ctx = CudaContext::new(0).map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        // SAFETY: every buffer lives on this struct's one stream, which orders
        // all uses; cudarc's per-argument events only guard cross-stream use.
        // They would also cost two dozen event operations per GEMV and leak
        // event nodes into a captured graph.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx
            .new_stream()
            .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        let module = compile(&stream, PULI_T1_GEMV_CUDA_SRC)?;
        let load = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| PuliT1GemmError::Cuda(format!("{name}: {e}")))
        };
        let passes = [
            load("puli_t1_quantize")?,
            load("puli_t1_gemv_partial")?,
            load("puli_t1_gemv_fold")?,
        ];
        let table: Vec<f32> = (0..=u8::MAX).map(|s| 0.02 * puli_t1_log_scale(s)).collect();
        let scale = stream.clone_htod(&table).map_err(cuda)?;
        Ok(Self {
            stream,
            passes,
            chunk_blocks,
            cta_threads,
            _module: module,
            weights: Vec::new(),
            slots: Vec::new(),
            plan: None,
            scale,
        })
    }

    /// Upload one SoA matrix (the host repack's outputs), returning the
    /// handle index for `gemv`.
    pub fn upload(&mut self, soa: &PuliT1SoaHost) -> Result<usize, PuliT1GemmError> {
        let n = soa.rows * soa.nblk;
        let words = |f: &dyn Fn(usize) -> u32, width: usize| -> Vec<u32> {
            (0..n * width).map(f).collect()
        };
        let planes = [
            words(&|i| soa.c[i % 4][i / 4], 4),
            words(&|i| soa.c[4 + i % 2][i / 2], 2),
            words(
                &|i| u32::from(soa.tail[i]) | u32::from(soa.gain[i]) << 16,
                1,
            ),
        ];
        let code = self.stream.clone_htod(&soa.scale_code).map_err(cuda)?;
        self.push_weight(&planes, Some(code), soa.rows, soa.nblk)
    }

    /// Upload a Q4_1 matrix. It takes the same calls as a PULI_T1 one and may
    /// share a group with them.
    pub fn upload_q4_1(&mut self, w: &Q41SoaHost) -> Result<usize, PuliT1GemmError> {
        let planes = [w.nibbles.as_flattened().to_vec(), w.scale_offset.clone()];
        self.push_weight(&planes, None, w.rows, w.nblk)
    }

    fn push_weight(
        &mut self,
        planes: &[Vec<u32>],
        code: Option<CudaSlice<u8>>,
        rows: usize,
        nblk: usize,
    ) -> Result<usize, PuliT1GemmError> {
        let planes = planes
            .iter()
            .map(|p| self.stream.clone_htod(p))
            .collect::<Result<_, _>>()
            .map_err(cuda)?;
        let idx = self.weights.len();
        self.weights.push(PuliT1WeightBuffers {
            planes,
            code,
            rows,
            nblk,
        });
        Ok(idx)
    }

    /// The chunk size a `rows × nblk` matrix folds with (the mirror's
    /// parameter).
    pub fn chunk_blocks(&self, rows: usize, nblk: usize) -> usize {
        self.chunk_blocks
            .unwrap_or_else(|| chunk_blocks_for(rows, nblk))
    }

    /// `out = ref_aux ⊙ (W @ x)` for the matrix at `weight_idx`: a batch of
    /// one.
    pub fn gemv(
        &mut self,
        weight_idx: usize,
        x: &[f32],
        out: &mut [f32],
        ref_aux: Option<&[f32]>,
    ) -> Result<(), PuliT1GemmError> {
        self.gemv_batch(&mut [GemvCall {
            weight: weight_idx,
            x,
            out,
            ref_aux,
        }])
        .map(|_| ())
    }

    /// Queue the calls in order on the stream with ONE synchronize, and
    /// return the device-side wall time (first launch → idle, activation
    /// quantization included; the host copies in and out are outside it).
    /// Every shape is checked first, so a refusal leaves all outputs
    /// untouched.
    pub fn gemv_batch(&mut self, calls: &mut [GemvCall<'_>]) -> Result<Duration, PuliT1GemmError> {
        let one_by_one = vec![1; calls.len()];
        self.gemv_batch_via(Submit::Launches, &one_by_one, calls)
    }

    /// [`Self::gemv_batch`] with an explicit submission path and grouping:
    /// `groups` are run lengths over `calls`, and the calls of one group are
    /// independent and share each launch. The plan (job table, graph) is
    /// built outside the returned time and reused while the batch keeps the
    /// same weights, ref pattern and groups.
    pub fn gemv_batch_via(
        &mut self,
        submit: Submit,
        groups: &[usize],
        calls: &mut [GemvCall<'_>],
    ) -> Result<Duration, PuliT1GemmError> {
        if groups.iter().sum::<usize>() != calls.len() || groups.contains(&0) {
            return Err(PuliT1GemmError::Shape {
                expected: calls.len(),
                got: groups.iter().sum(),
            });
        }
        for call in calls.iter() {
            self.check(call)?;
        }
        for (i, call) in calls.iter().enumerate() {
            self.fill_slot(i, call)?;
        }

        let key = || calls.iter().map(|c| (c.weight, c.ref_aux.is_some()));
        let mut plan = match self.plan.take() {
            Some(p) if p.groups == groups && p.calls.iter().copied().eq(key()) => p,
            _ => self.plan(key().collect(), groups)?,
        };
        if submit == Submit::Graph && plan.graph.is_none() && !plan.launches.is_empty() {
            plan.graph =
                Some(self.capture(|| launch(&self.stream, &self.passes, self.cta_threads, &plan))?);
        }
        let plan = self.plan.insert(plan);
        // The copies in are not part of the timed region.
        self.stream.synchronize().map_err(cuda)?;

        let start = Instant::now();
        match (submit, &plan.graph) {
            (Submit::Graph, Some(graph)) => graph.launch().map_err(cuda)?,
            _ => launch(&self.stream, &self.passes, self.cta_threads, plan)?,
        }
        self.stream.synchronize().map_err(cuda)?;
        let device_wall = start.elapsed();

        for (call, slot) in calls.iter_mut().zip(&self.slots) {
            let rows = call.out.len();
            self.stream
                .memcpy_dtoh(&slot.out.slice(0..rows), call.out)
                .map_err(cuda)?;
        }
        self.stream.synchronize().map_err(cuda)?;
        Ok(device_wall)
    }

    /// Build the job table for `calls` over the filled slots.
    fn plan(&self, calls: Vec<(usize, bool)>, groups: &[usize]) -> Result<Plan, PuliT1GemmError> {
        let table: Vec<Job> = calls
            .iter()
            .zip(&self.slots)
            .map(|(&(weight, has_ref), slot)| Job {
                x: self.address(&slot.x),
                q: self.address(&slot.q),
                ssum: self.address(&slot.ssum),
                d: self.address(&slot.d),
                partial: self.address(&slot.partial),
                ref_aux: match has_ref {
                    true => self.address(&slot.ref_aux),
                    false => 0,
                },
                dst: self.address(&slot.out),
                ..self.weight_job(weight)
            })
            .collect();
        let mut first = 0;
        let launches = groups
            .iter()
            .map(|len| {
                let span = first..first + len;
                first += len;
                // Must match the CTA counts in each kernel's PULI_T1_PICK.
                let mut ctas = [0u32; 3];
                for job in &table[span.clone()] {
                    let row_ctas = (job.m as u32).div_ceil(self.cta_threads);
                    let chunks = (job.nblk as u32).div_ceil(job.chunk as u32);
                    ctas[0] += (4 * job.nblk as u32).div_ceil(self.cta_threads);
                    ctas[1] += row_ctas * chunks;
                    ctas[2] += row_ctas;
                }
                (span, ctas)
            })
            .collect();
        let jobs = match table.is_empty() {
            true => self.stream.clone_htod(&[Job::default()]),
            false => self.stream.clone_htod(&table),
        }
        .map_err(cuda)?;
        Ok(Plan {
            calls,
            groups: groups.to_vec(),
            jobs,
            launches,
            graph: None,
        })
    }

    /// A job reading weight `idx`, its vectors still unset.
    pub(crate) fn weight_job(&self, idx: usize) -> Job {
        let w = &self.weights[idx];
        let mut planes = [0; 4];
        for (at, plane) in planes.iter_mut().zip(&w.planes) {
            *at = self.address(plane);
        }
        if let Some(code) = &w.code {
            planes[3] = self.address(code);
        }
        Job {
            w: planes,
            scale: self.address(&self.scale),
            m: w.rows as i32,
            nblk: w.nblk as i32,
            q4_1: i32::from(w.code.is_none()),
            chunk: self.chunk_blocks(w.rows, w.nblk) as i32,
            ..Job::default()
        }
    }

    pub(crate) fn address<T>(&self, buffer: &CudaSlice<T>) -> u64 {
        buffer.device_ptr(&self.stream).0
    }

    /// Capture what `queue` launches on the stream as a graph. The capture is
    /// always closed, even when a launch fails, so the stream stays usable.
    pub(crate) fn capture(
        &self,
        queue: impl FnOnce() -> Result<(), PuliT1GemmError>,
    ) -> Result<CudaGraph, PuliT1GemmError> {
        // Uploads must have landed before the first replay reads it.
        self.stream.synchronize().map_err(cuda)?;
        self.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(cuda)?;
        let launched = queue();
        let graph = self.stream.end_capture(
            sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY,
        );
        launched?;
        let graph = graph
            .map_err(cuda)?
            .ok_or_else(|| PuliT1GemmError::Cuda("empty capture".to_string()))?;
        graph.upload().map_err(cuda)?;
        Ok(graph)
    }

    fn check(&self, call: &GemvCall<'_>) -> Result<(), PuliT1GemmError> {
        let w = self
            .weights
            .get(call.weight)
            .ok_or(PuliT1GemmError::Shape {
                expected: self.weights.len(),
                got: call.weight,
            })?;
        let same = |expected: usize, got: usize| match expected == got {
            true => Ok(()),
            false => Err(PuliT1GemmError::Shape { expected, got }),
        };
        same(w.nblk * PULI_T1_BLOCK_SIZE, call.x.len())?;
        same(w.rows, call.out.len())?;
        same(w.rows, call.ref_aux.map_or(w.rows, <[f32]>::len))
    }

    /// Size slot `i` for `call`, then upload its inputs. The buffers are
    /// reused across batches: grown on demand, never shrunk.
    fn fill_slot(&mut self, i: usize, call: &GemvCall<'_>) -> Result<(), PuliT1GemmError> {
        let w = &self.weights[call.weight];
        let (rows, nblk) = (w.rows, w.nblk);
        let chunk = self.chunk_blocks(rows, nblk);
        let stream = &self.stream;
        if i == self.slots.len() {
            self.slots.push(CallBuffers {
                x: stream.alloc_zeros(1).map_err(cuda)?,
                q: stream.alloc_zeros(1).map_err(cuda)?,
                ssum: stream.alloc_zeros(1).map_err(cuda)?,
                d: stream.alloc_zeros(1).map_err(cuda)?,
                ref_aux: stream.alloc_zeros(1).map_err(cuda)?,
                partial: stream.alloc_zeros(1).map_err(cuda)?,
                out: stream.alloc_zeros(1).map_err(cuda)?,
            });
        }
        let slot = &mut self.slots[i];
        let mut moved = reserve(stream, &mut slot.x, call.x.len())?;
        moved |= reserve(stream, &mut slot.q, nblk * 32)?;
        moved |= reserve(stream, &mut slot.ssum, nblk * 8)?;
        moved |= reserve(stream, &mut slot.d, nblk * 4)?;
        moved |= reserve(stream, &mut slot.partial, rows * nblk.div_ceil(chunk))?;
        moved |= reserve(stream, &mut slot.out, rows)?;
        stream.memcpy_htod(call.x, &mut slot.x).map_err(cuda)?;
        if let Some(aux) = call.ref_aux {
            moved |= reserve(stream, &mut slot.ref_aux, rows)?;
            stream.memcpy_htod(aux, &mut slot.ref_aux).map_err(cuda)?;
        }
        if moved {
            self.plan = None;
        }
        Ok(())
    }
}

/// Grow `buffer` to at least `len` elements; the contents are not kept.
/// True when it moved.
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
fn reserve<T: DeviceRepr + ValidAsZeroBits>(
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<T>,
    len: usize,
) -> Result<bool, PuliT1GemmError> {
    if buffer.len() >= len {
        return Ok(false);
    }
    *buffer = stream.alloc_zeros(len).map_err(cuda)?;
    Ok(true)
}

/// Queue the plan: per group, quantize → chunk partials → ordered fold.
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
fn launch(
    stream: &Arc<CudaStream>,
    passes: &[CudaFunction; 3],
    cta_threads: u32,
    plan: &Plan,
) -> Result<(), PuliT1GemmError> {
    for (span, ctas) in &plan.launches {
        let jobs = plan.jobs.slice(span.clone());
        let count = span.len() as i32;
        for (pass, &grid) in passes.iter().zip(ctas) {
            let mut b = stream.launch_builder(pass);
            b.arg(&jobs).arg(&count);
            // SAFETY: the args match the three passes' shared signature. The
            // jobs' addresses are live (a moved slot drops the plan), and
            // `fill_slot` sized each buffer for its job's shape.
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (grid, 1, 1),
                    block_dim: (cta_threads, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda)?;
        }
    }
    Ok(())
}

/// One call slot's device buffers, reused across batches.
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
struct CallBuffers {
    x: CudaSlice<f32>,
    q: CudaSlice<u32>,
    ssum: CudaSlice<i16>,
    d: CudaSlice<f32>,
    ref_aux: CudaSlice<f32>,
    partial: CudaSlice<f32>,
    out: CudaSlice<f32>,
}

/// Compile `src` for the 4090 (sm_89) and load it into the stream's context.
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
pub(crate) fn compile(
    stream: &Arc<CudaStream>,
    src: &str,
) -> Result<Arc<CudaModule>, PuliT1GemmError> {
    let options = cudarc::nvrtc::CompileOptions {
        arch: Some("sm_89"),
        ..Default::default()
    };
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(src, options)
        .map_err(|e| PuliT1GemmError::Cuda(format!("nvrtc: {e:?}")))?;
    stream.context().load_module(ptx).map_err(cuda)
}

#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
pub(crate) fn cuda(e: impl fmt::Display) -> PuliT1GemmError {
    PuliT1GemmError::Cuda(e.to_string())
}

/// The device half of the G1 gate, end to end through the LANDED driver
/// (`PuliT1GemmCudaRaw`), against the host association mirror (to_bits, at
/// the driver's own chunk size) and against the f64 dequantize oracle (1e-5·Σ|w·x|·|ref|, the verdict's bound).
/// Compiles only on CUDA boxes — the host half (`puli_t1_host`) carries the
/// gate on every other posture (the green-zero lesson: an arm that never
/// runs is a claim about nothing).
#[cfg(all(test, feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
mod device_tests {
    use super::*;
    use crate::puli_q4_1_host::{
        mirror_q4_1_row, oracle_q4_1_row, repack_q4_1_blocks, synthetic_q4_1,
    };
    use crate::puli_t1_host::{block_absum_f64, quantizer_fixture};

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
            .map(|i| {
                let v = (rng.next_u32() % 2000) as f32 / 100.0 - 10.0;
                // every fifth window is tiny: its scale is an f16 subnormal
                if (i / 32) % 5 == 4 { v * 1e-4 } else { v }
            })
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

    fn assert_g1(soa: &PuliT1SoaHost, x: &[f32], aux: Option<&[f32]>, chunk: usize, got: &[f32]) {
        let (q, d_bits) = quantize_activations_q8_1(x);
        for (r, &out) in got.iter().enumerate() {
            let scale = aux.map_or(1.0, |a| a[r]);
            let want = mirror_gemv_row(soa, r, &q, &d_bits, chunk) * scale;
            assert_eq!(
                out.to_bits(),
                want.to_bits(),
                "{}x{} chunk {chunk} row {r}: device {out} vs mirror {want}",
                soa.rows,
                soa.nblk
            );
            let (mut oracle, mut absum) = (0f64, 0f64);
            for blk in 0..soa.nblk {
                let bm = blk * soa.rows + r;
                let qb = &q[blk * PULI_T1_BLOCK_SIZE..(blk + 1) * PULI_T1_BLOCK_SIZE];
                let db = &d_bits[blk * 4..(blk + 1) * 4];
                oracle += dequantize_dot_block_f64(soa, bm, qb, db);
                absum += block_absum_f64(soa, bm, qb, db);
            }
            let scale = f64::from(scale);
            let rel = (f64::from(out) - oracle * scale).abs() / (absum * scale.abs()).max(1e-30);
            assert!(
                rel <= 1e-5,
                "row {r}: device {out} vs oracle {oracle} (rel {rel})"
            );
        }
    }

    /// Shapes cover: a single row, partial CTAs, more rows than a CTA, a
    /// single block, exact and partial last chunks; with and without ref.
    #[test]
    fn puli_t1_device_g1_gemv_end_to_end() {
        let mut gemm = PuliT1GemmCudaRaw::new().expect("cuda init");
        let shapes = [(4, 40), (1, 1), (3, 8), (257, 9), (130, 33), (66, 52)];
        let fixtures: Vec<_> = shapes
            .into_iter()
            .enumerate()
            .map(|(i, (rows, nblk))| device_fixture(rows, nblk, 0x1370_00D1_0001 + i as u64))
            .collect();
        let ids: Vec<usize> = fixtures
            .iter()
            .map(|(soa, ..)| gemm.upload(soa).expect("upload"))
            .collect();
        for with_ref in [true, false] {
            let mut outs: Vec<Vec<f32>> = shapes.iter().map(|s| vec![f32::NAN; s.0]).collect();
            let mut calls: Vec<GemvCall<'_>> = outs
                .iter_mut()
                .zip(&fixtures)
                .zip(&ids)
                .map(|((out, (_, x, aux)), &weight)| GemvCall {
                    weight,
                    x,
                    out,
                    ref_aux: with_ref.then_some(aux.as_slice()),
                })
                .collect();
            gemm.gemv_batch(&mut calls).expect("batch");
            for (out, (soa, x, aux)) in outs.iter().zip(&fixtures) {
                assert_g1(
                    soa,
                    x,
                    with_ref.then_some(aux.as_slice()),
                    gemm.chunk_blocks(soa.rows, soa.nblk),
                    out,
                );
            }
        }
    }

    #[test]
    fn puli_t1_device_every_chunk_size_matches_its_mirror() {
        let (soa, x, aux) = device_fixture(133, 21, 0x1370_00D1_0100);
        for chunk in [1, 4, 5, 8, 21, 64] {
            let mut gemm =
                PuliT1GemmCudaRaw::with_schedule(Some(chunk), CTA_THREADS).expect("cuda init");
            let idx = gemm.upload(&soa).expect("upload");
            let mut got = vec![f32::NAN; soa.rows];
            gemm.gemv(idx, &x, &mut got, Some(&aux)).expect("gemv");
            assert_g1(&soa, &x, Some(&aux), chunk, &got);
        }
        assert!(PuliT1GemmCudaRaw::with_schedule(Some(0), 64).is_err());
        assert!(PuliT1GemmCudaRaw::with_schedule(None, 0).is_err());
    }

    /// Q4_1 matrices match their own mirror and oracle while sharing launches
    /// with PULI_T1 ones, whose bits do not move.
    #[test]
    fn puli_t1_device_q4_1_shares_a_group_bit_exactly() {
        let nblk = 21;
        let (soa, x, aux) = device_fixture(301, nblk, 0x1375_0200);
        let mut rng = TestRng::new(0x1375_0201);
        let q41: Vec<Q41SoaHost> = [256, 7]
            .into_iter()
            .map(|rows| {
                let raw = synthetic_q4_1(&mut rng, rows * nblk * 4);
                repack_q4_1_blocks(&raw, rows, nblk).expect("repack")
            })
            .collect();
        for (chunk, cta_threads) in [(1, 256), (8, 64), (8, 512), (64, 100)] {
            let mut gemm =
                PuliT1GemmCudaRaw::with_schedule(Some(chunk), cta_threads).expect("cuda init");
            let ternary = gemm.upload(&soa).expect("upload");
            let ids = [
                gemm.upload_q4_1(&q41[0]).expect("upload"),
                ternary,
                gemm.upload_q4_1(&q41[1]).expect("upload"),
            ];
            let mut outs = [256, soa.rows, 7].map(|rows| vec![f32::NAN; rows]);
            let mut calls: Vec<GemvCall<'_>> = outs
                .iter_mut()
                .zip(ids)
                .map(|(out, weight)| GemvCall {
                    weight,
                    x: &x,
                    out,
                    ref_aux: (weight == ternary).then_some(aux.as_slice()),
                })
                .collect();
            gemm.gemv_batch_via(Submit::Graph, &[3], &mut calls)
                .expect("batch");
            assert_g1(&soa, &x, Some(&aux), chunk, &outs[1]);
            let (q, d_bits) = quantize_activations_q8_1(&x);
            for (w, out) in [(&q41[0], &outs[0]), (&q41[1], &outs[2])] {
                for (row, got) in out.iter().enumerate() {
                    let want = mirror_q4_1_row(w, row, &q, &d_bits, chunk);
                    assert_eq!(got.to_bits(), want.to_bits(), "chunk {chunk} row {row}");
                    let (oracle, abs) = oracle_q4_1_row(w, row, &q, &d_bits);
                    assert!((f64::from(*got) - oracle).abs() <= 1e-5 * abs, "row {row}");
                }
            }
        }
    }

    /// The device quantizer writes the host's quants, group sums and window
    /// scales bit for bit.
    #[test]
    fn puli_t1_device_quantizer_equals_host() {
        let nblk = 512;
        let (soa, _, _) = device_fixture(1, nblk, 0x1370_00D1_0400);
        let x = quantizer_fixture(nblk);
        let mut gemm = PuliT1GemmCudaRaw::new().expect("cuda init");
        let idx = gemm.upload(&soa).expect("upload");
        gemm.gemv(idx, &x, &mut [0f32], None).expect("gemv");
        let slot = &gemm.slots[0];
        let words = gemm.stream.clone_dtoh(&slot.q).expect("q");
        let ssum = gemm.stream.clone_dtoh(&slot.ssum).expect("ssum");
        let d = gemm.stream.clone_dtoh(&slot.d).expect("d");
        gemm.stream.synchronize().expect("sync");
        let (q, d_bits) = quantize_activations_q8_1(&x);
        for w in 0..nblk * 4 {
            let want = &q[w * 32..(w + 1) * 32];
            let got: Vec<i8> = words[w * 8..(w + 1) * 8]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .map(|b| b as i8)
                .collect();
            assert_eq!(got, want, "window {w} quants");
            assert_eq!(
                d[w].to_bits(),
                f16_bits_to_f32(d_bits[w]).to_bits(),
                "window {w} scale"
            );
            for g in 0..2 {
                let sum: i16 = want[g * 16..(g + 1) * 16]
                    .iter()
                    .map(|&v| i16::from(v))
                    .sum();
                assert_eq!(ssum[w * 2 + g], sum, "window {w} group {g}");
            }
        }
    }

    /// Reused buffers never leak: a slot that served a larger call, or one
    /// with a ref, gives the same bits as a fresh driver.
    #[test]
    fn puli_t1_device_slot_reuse_is_invisible() {
        let mut gemm = PuliT1GemmCudaRaw::new().expect("cuda init");
        for (step, (rows, nblk)) in [(300, 40), (5, 3), (70, 12), (301, 41)]
            .into_iter()
            .enumerate()
        {
            let (soa, x, aux) = device_fixture(rows, nblk, 0x1370_00D1_0500 + step as u64);
            let idx = gemm.upload(&soa).expect("upload");
            for aux in [Some(aux.as_slice()), None] {
                let mut got = vec![f32::NAN; rows];
                gemm.gemv(idx, &x, &mut got, aux).expect("gemv");
                assert_g1(&soa, &x, aux, gemm.chunk_blocks(soa.rows, soa.nblk), &got);
            }
        }
    }

    /// A replayed graph gives the mirror's bits, for new inputs on the same
    /// graph, after a larger batch has moved the slot buffers under it, and
    /// after the ref pattern changes.
    #[test]
    fn puli_t1_device_graph_replay_equals_mirror() {
        let mut gemm = PuliT1GemmCudaRaw::new().expect("cuda init");
        let small: Vec<_> = [(300, 40), (5, 3), (70, 12)]
            .into_iter()
            .enumerate()
            .map(|(i, (r, n))| device_fixture(r, n, 0x1375_0001 + i as u64))
            .collect();
        let ids: Vec<usize> = small
            .iter()
            .map(|(soa, ..)| gemm.upload(soa).expect("upload"))
            .collect();
        let (big, big_x, _) = device_fixture(400, 64, 0x1375_0100);
        let big_id = gemm.upload(&big).expect("upload");
        for (scale, with_ref, disturb, groups) in [
            (1.0, true, false, vec![1, 1, 1]),
            (-0.5, true, false, vec![1, 1, 1]),
            (0.25, true, true, vec![1, 1, 1]),
            (1.0, false, false, vec![1, 1, 1]),
            (1.0, true, false, vec![2, 1]),
            (-0.5, false, false, vec![3]),
        ] {
            if disturb {
                gemm.gemv(big_id, &big_x, &mut vec![0f32; big.rows], None)
                    .expect("gemv");
            }
            let xs: Vec<Vec<f32>> = small
                .iter()
                .map(|(_, x, _)| x.iter().map(|v| v * scale).collect())
                .collect();
            let mut outs: Vec<Vec<f32>> =
                small.iter().map(|(s, ..)| vec![f32::NAN; s.rows]).collect();
            let mut calls: Vec<GemvCall<'_>> = outs
                .iter_mut()
                .zip(&xs)
                .zip(&small)
                .zip(&ids)
                .map(|(((out, x), (_, _, aux)), &weight)| GemvCall {
                    weight,
                    x,
                    out,
                    ref_aux: with_ref.then_some(aux.as_slice()),
                })
                .collect();
            gemm.gemv_batch_via(Submit::Graph, &groups, &mut calls)
                .expect("graph");
            for ((out, x), (soa, _, aux)) in outs.iter().zip(&xs).zip(&small) {
                assert_g1(
                    soa,
                    x,
                    with_ref.then_some(aux.as_slice()),
                    gemm.chunk_blocks(soa.rows, soa.nblk),
                    out,
                );
            }
        }
    }

    #[test]
    fn puli_t1_device_shape_refusals_leave_outputs_untouched() {
        let (soa, x, aux) = device_fixture(4, 2, 0x1370_00D1_0300);
        let mut gemm = PuliT1GemmCudaRaw::new().expect("cuda init");
        let idx = gemm.upload(&soa).expect("upload");
        let mut out = [7f32; 4];
        let refused = |r: Result<(), PuliT1GemmError>| {
            assert!(matches!(r, Err(PuliT1GemmError::Shape { .. })));
        };
        let mut call = [GemvCall {
            weight: idx,
            x: &x,
            out: &mut out,
            ref_aux: None,
        }];
        for groups in [&[][..], &[2], &[1, 0]] {
            refused(
                gemm.gemv_batch_via(Submit::Launches, groups, &mut call)
                    .map(|_| ()),
            );
        }
        refused(gemm.gemv(idx + 1, &x, &mut out, None));
        refused(gemm.gemv(idx, &x[..3], &mut out, None));
        refused(gemm.gemv(idx, &x, &mut out[..3], None));
        refused(gemm.gemv(idx, &x, &mut out, Some(&aux[..3])));
        assert_eq!(out, [7f32; 4]);
    }
}
