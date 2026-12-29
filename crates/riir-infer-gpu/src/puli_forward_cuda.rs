//! Issue 1375 T1 — the muse_glimmer (Loyal Puli) decode forward on CUDA.
//!
//! One token is one replayed CUDA graph: ten launches per layer, then
//! the head and a greedy argmax. The weight reads are the
//! [`puli_t1_cuda_raw`](crate::puli_t1_cuda_raw) kernels; everything between
//! them is fused into the launch that needs its result: a layer is
//! enter, read (q, k, v, gate), attention, read (attn_output), exit sums,
//! enter, read (ffn_gate, ffn_up), SwiGLU, read (ffn_down), exit sums.
//!
//! Decode only: one token per call, no batched prefill. K/V are stored as
//! f16 (llama.cpp's default). Reductions are fixed-shape sums over CTAs, so a
//! token is bit-reproducible on one device; against the CPU forward it is
//! close, not equal (the CPU multiplies by f32 activations and stores f32
//! K/V by default).

use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::safe::{
    CudaFunction, CudaGraph, CudaModule, CudaSlice, LaunchArgs, LaunchConfig,
};
use cudarc::driver::{DeviceRepr, PushKernelArg};
use riir_infer_core::transformer::muse_glimmer::{
    MuseGlimmerParams, MuseGlimmerTransformerWeights, PULI_HADAMARD_N, PuliAux, QuantMat,
};

use crate::puli_forward_host::{
    Embedding, FFN_DOWN, FFN_GATE, LAYER_SLOTS, Model, POST_NORM_EPS, PuliForward, WIDTH, WO,
    layer_matrices,
};
use crate::puli_q4_1_host::repack_q4_1_blocks;
use crate::puli_t1_cuda_raw::{
    Job, PULI_T1_GEMV_CUDA_SRC, PuliT1GemmCudaRaw, PuliT1GemmError, compile, cuda,
};
use crate::puli_t1_host::{PULI_T1_BLOCK_SIZE, repack_puli_t1_blocks};

/// The passes around the weight reads. Appended to [`PULI_T1_GEMV_CUDA_SRC`],
/// whose job table and split-K fold they share. 128 threads per CTA
/// unless a pass says otherwise.
const FORWARD_CUDA_SRC: &str = r#"
#define PULI_WIDTH 128
#define PULI_INF __uint_as_float(0x7F800000u) // nvrtc has no INFINITY

// Row `row` of a finished weight read: chunk partials ascending, then ref.
__device__ __forceinline__ float puli_fold_row(const puli_t1_job& job, const int row)
{
    const int chunks = puli_t1_ceil_div(job.nblk, job.chunk);
    float acc = 0.0f;
    for (int c = 0; c < chunks; ++c) acc += job.partial[(size_t)c * (size_t)job.M + (size_t)row];
    return job.ref_aux ? acc * job.ref_aux[row] : acc;
}

// Sum / max of one value per thread over each 128 threads of the CTA, the same
// on all of them. scratch: four floats per 128 threads.
__device__ __forceinline__ float puli_group_sum(float v, float* scratch)
{
    float* g = scratch + (threadIdx.x >> 7) * 4;
    for (int s = 16; s > 0; s >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, s);
    if ((threadIdx.x & 31) == 0) g[(threadIdx.x >> 5) & 3] = v;
    __syncthreads();
    v = g[0] + g[1] + g[2] + g[3];
    __syncthreads();
    return v;
}

__device__ __forceinline__ float puli_group_max(float v, float* scratch)
{
    float* g = scratch + (threadIdx.x >> 7) * 4;
    for (int s = 16; s > 0; s >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, s));
    if ((threadIdx.x & 31) == 0) g[(threadIdx.x >> 5) & 3] = v;
    __syncthreads();
    v = fmaxf(fmaxf(g[0], g[1]), fmaxf(g[2], g[3]));
    __syncthreads();
    return v;
}

__device__ __forceinline__ unsigned short puli_to_f16(const float f)
{
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float puli_sigmoid(const float x)
{
    return 1.0f / (1.0f + expf(-x));
}

// The input of `job`'s matrix from sign * src in v, for the 512-chunk at
// `base`: v = H v, then the Q8 activations (the arithmetic of
// puli_t1_quantize). W threads per CTA; h0 is the magnitude of every Hadamard
// entry in the file. v: 512 floats, peak and sums: 128 each, all shared.
template <int W>
__device__ __forceinline__ void puli_transform_quantize(
    const puli_t1_job& job, const int base, const float h0,
    float* v, float* peak, int* sums)
{
    const int t = threadIdx.x;
    // Walsh-Hadamard in natural order: H[i][j] = h0 * (-1)^popcount(i & j).
    for (int s = 0; s < 9; ++s) {
        __syncthreads();
        for (int b = t; b < 256; b += W) {
            const int lo = ((b >> s) << (s + 1)) | (b & ((1 << s) - 1));
            const int hi = lo | (1 << s);
            const float a = v[lo], c = v[hi];
            v[lo] = a + c;
            v[hi] = a - c;
        }
    }
    __syncthreads();

    // Eight threads per 32-window, one 4-element word each.
    const bool on = t < 128;
    float e[4];
    if (on) {
        float m = 0.0f;
        for (int i = 0; i < 4; ++i) {
            e[i] = v[t * 4 + i] * h0;
            m = fmaxf(m, fabsf(e[i]));
        }
        peak[t] = m;
    }
    __syncthreads();
    if (on) {
        float m = 0.0f;
        for (int i = 0; i < 8; ++i) m = fmaxf(m, peak[(t & ~7) + i]);
        float dw = puli_t1_through_f16(m / 127.0f);
        if (dw == 0.0f) dw = 1.0f;
        unsigned int word = 0;
        int sum = 0;
        for (int i = 0; i < 4; ++i) {
            const int q = (int)fminf(fmaxf(roundf(e[i] / dw), -127.0f), 127.0f);
            word |= ((unsigned int)q & 0xFFu) << (8 * i);
            sum += q;
        }
        job.q[base / 4 + t] = word;
        if ((t & 7) == 0) job.d[(base / 4 + t) / 8] = dw;
        sums[t] = sum;
    }
    __syncthreads();
    if (on && (t & 3) == 0) {
        job.ssum[(base / 4 + t) / 4] = (short)(sums[t] + sums[t + 1] + sums[t + 2] + sums[t + 3]);
    }
}

// A block's exit, first half: folds its last weight read into y (job->dst)
// and leaves, per CTA, the sums (y^2, x g y, (g y)^2, x^2), g the post norm's
// gamma. They determine the residual add and the next norm.
extern "C" __global__ void puli_exit_sums(
    const puli_t1_job* job, const float* gamma, const float* x, float4* sums)
{
    __shared__ float scratch[4];
    const int row = blockIdx.x * PULI_WIDTH + threadIdx.x;
    const float y = puli_fold_row(*job, row);
    job->dst[row] = y;
    const float gy = gamma[row] * y;
    float4 s;
    s.x = puli_group_sum(y * y, scratch);
    s.y = puli_group_sum(x[row] * gy, scratch);
    s.z = puli_group_sum(gy * gy, scratch);
    s.w = puli_group_sum(x[row] * x[row], scratch);
    if (threadIdx.x == 0) sums[blockIdx.x] = s;
}

// Second half, fused with the next block's entry. y goes through the plain
// RMS norm, then the gamma one (whose mean square follows from the first), and
// joins the residual stream: x' = x + a g y. The mean square of x' follows
// from the sums, so the next RMS norm needs no pass of its own. The launch's
// first job stores x'.
extern "C" __global__ void puli_enter(
    const puli_t1_job* jobs, const int count,
    const float* x, const float* y, const float* post_gamma, const float4* sums,
    const float* gamma, float* x_out,
    const float post_eps, const float eps, const float h0)
{
    __shared__ float v[512];
    __shared__ float peak[128];
    __shared__ int group_sums[128];
    PULI_T1_PICK(job, cta, it->nblk / 4)
    const int n = job.nblk * 128;
    float yy = 0.0f, xgy = 0.0f, gygy = 0.0f, xx = 0.0f;
    for (int i = 0; i < n / PULI_WIDTH; ++i) {
        const float4 s = sums[i];
        yy += s.x;
        xgy += s.y;
        gygy += s.z;
        xx += s.w;
    }
    const float ms = yy / (float)n;
    const float inv = 1.0f / sqrtf(ms + post_eps);
    const float a = inv / sqrtf(ms * inv * inv + post_eps);
    const float norm = 1.0f / sqrtf((xx + 2.0f * a * xgy + a * a * gygy) / (float)n + eps);
    for (int i = threadIdx.x; i < 512; i += PULI_WIDTH) {
        const int at = cta * 512 + i;
        const float r = x[at] + a * (post_gamma[at] * y[at]);
        if (it == jobs) x_out[at] = r;
        v[i] = r * (norm * gamma[at]) * job.sign[at];
    }
    puli_transform_quantize<PULI_WIDTH>(job, cta * 512, h0, v, peak, group_sums);
}

// SwiGLU: ffn_down's input, silu(gate) * up over the finished reads jobs[0]
// and jobs[1]; jobs[2] is ffn_down.
extern "C" __global__ void puli_glu(const puli_t1_job* jobs, const float h0)
{
    __shared__ float v[512];
    __shared__ float peak[128];
    __shared__ int group_sums[128];
    const puli_t1_job gate = jobs[0], up = jobs[1], down = jobs[2];
    const int base = blockIdx.x * 512;
    for (int i = threadIdx.x; i < 512; i += PULI_WIDTH) {
        const float g = puli_fold_row(gate, base + i);
        v[i] = g * puli_sigmoid(g) * puli_fold_row(up, base + i) * down.sign[base + i];
    }
    puli_transform_quantize<PULI_WIDTH>(down, base, h0, v, peak, group_sums);
}

// Attention, from the finished reads of jobs q, k, v, gate to the input of
// job 4 (attn_output). 512 threads per CTA: four heads of 128, which is one
// Hadamard chunk of the output. Each head folds its own query and the K/V row
// its group shares (QK norm, RoPE on sliding-window layers); the group's
// first head stores that row, as f16, in the token's cache slot. The other
// slots come from the cache: a full ring holds exactly the sliding window, and
// attention does not depend on slot order.
extern "C" __global__ void puli_attention(
    const puli_t1_job* jobs, const float* q_norm, const float* k_norm,
    const float* rope, const int* pos,
    unsigned short* cache_k, unsigned short* cache_v, float* scores,
    const int heads, const int kv_heads, const int capacity,
    const float eps, const float h0)
{
    __shared__ __align__(16) float qs[512];
    __shared__ float v[512];
    __shared__ float scratch[16];
    __shared__ float peak[128];
    __shared__ int group_sums[128];
    const int all = threadIdx.x;
    const int t = all & 127;
    const int group = all & ~127;
    const int head = blockIdx.x * 4 + (all >> 7);
    const int kv = head * kv_heads / heads;
    const int row = head * PULI_WIDTH + t;
    const int kv_row = kv * PULI_WIDTH + t;

    float q = puli_fold_row(jobs[0], row);
    float k = puli_fold_row(jobs[1], kv_row);
    q *= q_norm[t] / sqrtf(puli_group_sum(q * q, scratch) / (float)PULI_WIDTH + eps);
    k *= k_norm[t] / sqrtf(puli_group_sum(k * k, scratch) / (float)PULI_WIDTH + eps);
    if (rope) { // consecutive pairs; cos then sin, one per pair
        const float c = rope[t >> 1], s = rope[(PULI_WIDTH >> 1) + (t >> 1)];
        const float q1 = __shfl_xor_sync(0xFFFFFFFFu, q, 1);
        const float k1 = __shfl_xor_sync(0xFFFFFFFFu, k, 1);
        q = (t & 1) ? q1 * s + q * c : q * c - q1 * s;
        k = (t & 1) ? k1 * s + k * c : k * c - k1 * s;
    }
    const unsigned short k16 = puli_to_f16(k);
    const unsigned short v16 = puli_to_f16(puli_fold_row(jobs[2], kv_row));
    const int n = min(*pos + 1, capacity);
    const int slot = *pos % capacity;
    const size_t stride = (size_t)(kv_heads * PULI_WIDTH);
    if (kv * (heads / kv_heads) == head) {
        cache_k[(size_t)slot * stride + kv_row] = k16;
        cache_v[(size_t)slot * stride + kv_row] = v16;
    }
    qs[all] = q;
    __syncthreads();

    float* p = scores + (size_t)head * (size_t)capacity;
    const size_t off = (size_t)kv * PULI_WIDTH;
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    // Reads go out in blocks: a thread that waits for each one spends the whole
    // pass on latency. This token's own rows may not have reached the cache
    // yet, so its score and value come from registers.
    const float own = puli_group_sum(q * puli_t1_f16(k16), scratch) * scale;
    const float4* query = (const float4*)(qs + group);
    float top = own;
    for (int s = t; s < n; s += PULI_WIDTH) {
        const uint4* key = (const uint4*)(cache_k + (size_t)s * stride + off);
        float dot = 0.0f;
        for (int i = 0; i < PULI_WIDTH / 8; i += 8) {
            uint4 w[8];
            for (int j = 0; j < 8; ++j) w[j] = key[i + j];
            for (int j = 0; j < 8; ++j) {
                const float4 lo = query[2 * (i + j)], hi = query[2 * (i + j) + 1];
                dot = fmaf(lo.x, puli_t1_f16(w[j].x), dot);
                dot = fmaf(lo.y, puli_t1_f16(w[j].x >> 16), dot);
                dot = fmaf(lo.z, puli_t1_f16(w[j].y), dot);
                dot = fmaf(lo.w, puli_t1_f16(w[j].y >> 16), dot);
                dot = fmaf(hi.x, puli_t1_f16(w[j].z), dot);
                dot = fmaf(hi.y, puli_t1_f16(w[j].z >> 16), dot);
                dot = fmaf(hi.z, puli_t1_f16(w[j].w), dot);
                dot = fmaf(hi.w, puli_t1_f16(w[j].w >> 16), dot);
            }
        }
        dot = s == slot ? own : dot * scale;
        p[s] = dot;
        top = fmaxf(top, dot);
    }
    top = puli_group_max(top, scratch);
    float sum = 0.0f;
    for (int s = t; s < n; s += PULI_WIDTH) {
        const float e = expf(p[s] - top);
        p[s] = e;
        sum += e;
    }
    sum = puli_group_sum(sum, scratch);

    const unsigned short* val = cache_v + off + t;
    float acc = 0.0f;
    int s = 0;
    for (; s + 16 <= n; s += 16) {
        float e[16];
        unsigned short x[16];
        for (int j = 0; j < 16; ++j) {
            e[j] = p[s + j];
            x[j] = val[(size_t)(s + j) * stride];
        }
        for (int j = 0; j < 16; ++j)
            acc = fmaf(e[j], puli_t1_f16(s + j == slot ? v16 : x[j]), acc);
    }
    for (; s < n; ++s)
        acc = fmaf(p[s], puli_t1_f16(s == slot ? v16 : val[(size_t)s * stride]), acc);
    const puli_t1_job out = jobs[4];
    v[all] = acc / sum * puli_sigmoid(puli_fold_row(jobs[3], row)) * out.sign[row];
    puli_transform_quantize<512>(out, blockIdx.x * 512, h0, v, peak, group_sums);
}

// Folds the head into scaled, soft-capped logits; best[cta] = (value bits,
// index) of the CTA's first maximum.
extern "C" __global__ void puli_logits(
    const puli_t1_job* job, const float scale, const float cap, uint2* best)
{
    __shared__ float scratch[4];
    const int row = blockIdx.x * PULI_WIDTH + threadIdx.x;
    float y = -PULI_INF;
    if (row < job->M) {
        y = puli_fold_row(*job, row) * scale;
        if (cap > 0.0f) y = cap * tanhf(y / cap);
        job->dst[row] = y;
    }
    const float top = puli_group_max(y, scratch);
    // The lowest index holding the maximum (negated, so max finds it).
    const float at = puli_group_max(y == top ? -(float)threadIdx.x : -PULI_INF, scratch);
    if (threadIdx.x == 0) {
        best[blockIdx.x] = make_uint2(__float_as_uint(top), blockIdx.x * PULI_WIDTH + (int)-at);
    }
}

// One thread: the first maximum over the CTAs.
extern "C" __global__ void puli_argmax(const uint2* best, const int n, unsigned int* token)
{
    uint2 b = best[0];
    for (int i = 1; i < n; ++i) {
        if (__uint_as_float(best[i].x) > __uint_as_float(b.x)) b = best[i];
    }
    *token = b.y;
}

// ---- the batched-prefill pass family (i1379 T1). Everything below runs B
// positions per launch; the state contract is the gate's: prefill leaves the
// caches exactly what stepping those tokens would leave. Every kernel
// replays the decode arithmetic per position b — only the weight reads
// amortize and the buffer indexing gains a b term. The decode kernels above
// are untouched, and the decode graph keeps the B=1 spelling of this source.
//
// @B@ in puli_partial_b is text-replaced per compiled variant (8/32/128):
// the per-thread accumulators live in registers, and their count is the
// occupancy story the probe priced (bench 1400). @UNROLL@ on the per-b
// replay keeps acc[] in registers; the unroll-1 fallback spills (disclosed).

// Row `row`, position `b` of a finished batched weight read: chunk partials
// ascending, each carrying B positions — ((c*M + row)*B + b).
__device__ __forceinline__ float puli_fold_row_b(
    const puli_t1_job& job, const int row, const int b, const int bcount)
{
    const int chunks = puli_t1_ceil_div(job.nblk, job.chunk);
    float acc = 0.0f;
    for (int c = 0; c < chunks; ++c)
        acc += job.partial[((size_t)c * (size_t)job.M + (size_t)row) * (size_t)bcount + (size_t)b];
    return job.ref_aux ? acc * job.ref_aux[row] : acc;
}

// The batched weight read — the probe's p9_bcol_partial through the job
// table: one thread per (row, chunk) pre-decodes the digit chain once, then
// replays the shipped a-chain + close-group sequence per activation row b
// (same fold association as puli_t1_gemv_partial, so every (b, row) is
// bit-identical to the shipped single). Both weight kinds branch like the
// decode kernel; the Q4_1 side keeps its continuous per-position fma.
extern "C" __global__ void puli_partial_b(
    const puli_t1_job* __restrict__ jobs, const int count, const int bcount)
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

    float acc[@B@];
    for (int b = 0; b < @B@; ++b) acc[b] = 0.0f;

    if (job.q4_1) {
        const uint4* __restrict__ nibbles = (const uint4*)job.w[0];
        const unsigned int* __restrict__ scale_offset = (const unsigned int*)job.w[1];
        for (int b = 0; b < @B@; ++b) {
            float ba = 0.0f;
            for (int w = b0 * 4; w < b1 * 4; ++w) {
                const size_t at = (size_t)w * (size_t)M + (size_t)row;
                const unsigned int* __restrict__ qb =
                    job.q + ((size_t)b * job.nblk + (size_t)(w >> 2)) * 32 + (size_t)(w & 3) * 8;
                const short* __restrict__ sb =
                    job.ssum + ((size_t)b * job.nblk + (size_t)(w >> 2)) * 8 + (size_t)(w & 3) * 2;
                const float dw = job.d[((size_t)b * job.nblk + (size_t)(w >> 2)) * 4 + (w & 3)];
                ba = puli_t1_dot_q4_1(nibbles[at], scale_offset[at], qb, sb, dw, ba);
            }
            acc[b] = ba;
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
            const float bs = job.scale[code[bm]];
            unsigned int tt[6][5];
            puli_t1_decode20_swar(lo.x, tt[0]);
            puli_t1_decode20_swar(lo.y, tt[1]);
            puli_t1_decode20_swar(lo.z, tt[2]);
            puli_t1_decode20_swar(lo.w, tt[3]);
            puli_t1_decode20_swar(hi.x, tt[4]);
            puli_t1_decode20_swar(hi.y, tt[5]);
            unsigned int t0, t1;
            puli_t1_decode8_tail(tg & 0xFFFFu, t0, t1);
            int g[8];
            for (int k = 0; k < 8; ++k) g[k] = puli_t1_gain_i((int)((tg >> (16 + 2 * k)) & 3u));

@UNROLL@
            for (int b = 0; b < @B@; ++b) {
                const unsigned int* __restrict__ qb =
                    job.q + ((size_t)b * job.nblk + (size_t)blk) * 32;
                const short* __restrict__ sb =
                    job.ssum + ((size_t)b * job.nblk + (size_t)blk) * 8;
                const float* __restrict__ db = job.d + ((size_t)b * job.nblk + (size_t)blk) * 4;
                int a0, a1, a2, a3, a4, a5, a6, a7;
                float ba = 0.0f;
                a0 = __dp4a((int)tt[0][0], (int)qb[0], 0);
                a0 = __dp4a((int)tt[0][1], (int)qb[1], a0);
                a0 = __dp4a((int)tt[0][2], (int)qb[2], a0);
                a0 = __dp4a((int)tt[0][3], (int)qb[3], a0);
                a1 = __dp4a((int)tt[0][4], (int)qb[4], 0);
                a1 = __dp4a((int)tt[1][0], (int)qb[5], a1);
                a1 = __dp4a((int)tt[1][1], (int)qb[6], a1);
                a1 = __dp4a((int)tt[1][2], (int)qb[7], a1);
                ba = fmaf((float)(g[0] * (a0 - sb[0]) + g[1] * (a1 - sb[1])), bs * db[0], ba);
                a2 = __dp4a((int)tt[1][3], (int)qb[8], 0);
                a2 = __dp4a((int)tt[1][4], (int)qb[9], a2);
                a2 = __dp4a((int)tt[2][0], (int)qb[10], a2);
                a2 = __dp4a((int)tt[2][1], (int)qb[11], a2);
                a3 = __dp4a((int)tt[2][2], (int)qb[12], 0);
                a3 = __dp4a((int)tt[2][3], (int)qb[13], a3);
                a3 = __dp4a((int)tt[2][4], (int)qb[14], a3);
                a3 = __dp4a((int)tt[3][0], (int)qb[15], a3);
                ba = fmaf((float)(g[2] * (a2 - sb[2]) + g[3] * (a3 - sb[3])), bs * db[1], ba);
                a4 = __dp4a((int)tt[3][1], (int)qb[16], 0);
                a4 = __dp4a((int)tt[3][2], (int)qb[17], a4);
                a4 = __dp4a((int)tt[3][3], (int)qb[18], a4);
                a4 = __dp4a((int)tt[3][4], (int)qb[19], a4);
                a5 = __dp4a((int)tt[4][0], (int)qb[20], 0);
                a5 = __dp4a((int)tt[4][1], (int)qb[21], a5);
                a5 = __dp4a((int)tt[4][2], (int)qb[22], a5);
                a5 = __dp4a((int)tt[4][3], (int)qb[23], a5);
                ba = fmaf((float)(g[4] * (a4 - sb[4]) + g[5] * (a5 - sb[5])), bs * db[2], ba);
                a6 = __dp4a((int)tt[4][4], (int)qb[24], 0);
                a6 = __dp4a((int)tt[5][0], (int)qb[25], a6);
                a6 = __dp4a((int)tt[5][1], (int)qb[26], a6);
                a6 = __dp4a((int)tt[5][2], (int)qb[27], a6);
                a7 = __dp4a((int)tt[5][3], (int)qb[28], 0);
                a7 = __dp4a((int)tt[5][4], (int)qb[29], a7);
                a7 = __dp4a((int)t0, (int)qb[30], a7);
                a7 = __dp4a((int)t1, (int)qb[31], a7);
                ba = fmaf((float)(g[6] * (a6 - sb[6]) + g[7] * (a7 - sb[7])), bs * db[3], ba);
                acc[b] += ba;
            }
        }
    }
    float* dst = job.partial + ((size_t)c * (size_t)M + (size_t)row) * (size_t)bcount;
    for (int b = 0; b < @B@; ++b) dst[b] = acc[b];
}

// The enter pass over B positions: grid (span CTAs, B). blockIdx.y picks the
// position; the local job's q/ssum/d pointers shift by the position's block
// span, so puli_transform_quantize writes the b-major act block unchanged.
// Per-position buffers (x, y, sums, x_out) are b-major; the gammas and the
// matrix sign stay per-matrix. The store flag keeps the decode rule: the
// span's first job writes the residual out.
extern "C" __global__ void puli_enter_b(
    const puli_t1_job* __restrict__ jobs, const int count,
    const float* x, const float* y, const float* post_gamma, const float4* sums,
    const float* gamma, float* x_out,
    const float post_eps, const float eps, const float h0, const int bcount)
{
    __shared__ float v[512];
    __shared__ float peak[128];
    __shared__ int group_sums[128];
    PULI_T1_PICK(job, cta, it->nblk / 4)
    const int b = blockIdx.y;
    puli_t1_job jb = job;
    const size_t boff = (size_t)b * (size_t)job.nblk;
    jb.q += boff * 32;
    jb.ssum += boff * 8;
    jb.d += boff * 4;
    const int n = job.nblk * 128;
    const size_t base = (size_t)b * (size_t)n;
    const int per_tg = n / PULI_WIDTH; // the position's float4 segment of sums
    float yy = 0.0f, xgy = 0.0f, gygy = 0.0f, xx = 0.0f;
    for (int i = 0; i < per_tg; ++i) {
        const float4 s = sums[(size_t)b * per_tg + i];
        yy += s.x;
        xgy += s.y;
        gygy += s.z;
        xx += s.w;
    }
    const float ms = yy / (float)n;
    const float inv = 1.0f / sqrtf(ms + post_eps);
    const float a = inv / sqrtf(ms * inv * inv + post_eps);
    const float norm = 1.0f / sqrtf((xx + 2.0f * a * xgy + a * a * gygy) / (float)n + eps);
    for (int i = threadIdx.x; i < 512; i += PULI_WIDTH) {
        const int at = cta * 512 + i;
        // post_gamma is per-layer (length n): no base offset.
        const float r = x[base + at] + a * (post_gamma[at] * y[base + at]);
        if (it == jobs) x_out[base + at] = r;
        v[i] = r * (norm * gamma[at]) * job.sign[at];
    }
    puli_transform_quantize<PULI_WIDTH>(jb, cta * 512, h0, v, peak, group_sums);
}

struct puli_kv_args
{
    int capacity;
    int stride; // kv_heads * PULI_WIDTH
    float eps;
    int rope;
};

// The chunk's K/V rows folded straight into the real cache slots — the same
// normed, rotated half bits a decode step stores — so the attention below
// reads every slot (past chunks from earlier launches, this chunk from here)
// with no intra-launch race. One 128-thread CTA per (kv row, b); jobs[0] is
// the k matrix's job, jobs[1] the v one. The k side carries the decode's QK
// norm and RoPE before the half store.
extern "C" __global__ void puli_kv_b(
    const puli_t1_job* __restrict__ jobs, const int bcount,
    const float* k_norm, const float* rope_b, const int* pos_b,
    unsigned short* cache_k, unsigned short* cache_v,
    const puli_kv_args args)
{
    __shared__ float scratch[4];
    const int b = blockIdx.y;
    const int t = threadIdx.x;
    const int row = blockIdx.x * PULI_WIDTH + t;
    const float k = puli_fold_row_b(jobs[0], row, b, bcount);
    const float v = puli_fold_row_b(jobs[1], row, b, bcount);
    float kn = k * k_norm[t] / sqrtf(puli_group_sum(k * k, scratch) / (float)PULI_WIDTH + args.eps);
    if (args.rope) { // consecutive pairs; cos then sin, one per pair
        const float c = rope_b[(size_t)b * PULI_WIDTH + (t >> 1)];
        const float s = rope_b[(size_t)b * PULI_WIDTH + (PULI_WIDTH >> 1) + (t >> 1)];
        const float k1 = __shfl_xor_sync(0xFFFFFFFFu, kn, 1);
        kn = (t & 1) ? k1 * s + kn * c : kn * c - k1 * s;
    }
    const int slot = pos_b[b] % args.capacity;
    cache_k[(size_t)slot * args.stride + row] = puli_to_f16(kn);
    cache_v[(size_t)slot * args.stride + row] = puli_to_f16(v);
}

// The attention pass over B positions: grid (q_dim/512, B); jobs[0..4] are
// q, k, v, gate, attn_output (decode order). The chunk's K/V rows are
// already in the cache (puli_kv_b ran before this launch), so the score
// loop reads every slot from the cache. The register own-row path stays:
// its per-lane summation is a different association than the loop's, and
// the decode parity contract pins the own slot's score to it — the cache
// holds the fold's exact half bits, so the bits match. The q and gate folds
// carry b; per-position scores live at (b*heads + head)*capacity. rope_b is
// null on full-attention layers.
extern "C" __global__ void puli_attention_b(
    const puli_t1_job* __restrict__ jobs, const int bcount,
    const float* q_norm, const float* rope_b, const int* pos_b,
    const unsigned short* cache_k, const unsigned short* cache_v,
    float* scores, const int heads, const int kv_heads, const int capacity,
    const float eps, const float h0)
{
    __shared__ __align__(16) float qs[512];
    __shared__ float v[512];
    __shared__ float scratch[16];
    __shared__ float peak[128];
    __shared__ int group_sums[128];
    const int b = blockIdx.y;
    const int all = threadIdx.x;
    const int t = all & 127;
    const int head = blockIdx.x * 4 + (all >> 7);
    const int kv = head * kv_heads / heads;
    const int row = head * PULI_WIDTH + t;
    const int kv_row = kv * PULI_WIDTH + t;
    const size_t stride = (size_t)(kv_heads * PULI_WIDTH);

    float q = puli_fold_row_b(jobs[0], row, b, bcount);
    q *= q_norm[t] / sqrtf(puli_group_sum(q * q, scratch) / (float)PULI_WIDTH + eps);
    if (rope_b) { // consecutive pairs; cos then sin, one per pair
        const float c = rope_b[(size_t)b * PULI_WIDTH + (t >> 1)];
        const float s = rope_b[(size_t)b * PULI_WIDTH + (PULI_WIDTH >> 1) + (t >> 1)];
        const float q1 = __shfl_xor_sync(0xFFFFFFFFu, q, 1);
        q = (t & 1) ? q1 * s + q * c : q * c - q1 * s;
    }
    const int pos = pos_b[b];
    const int n = min(pos + 1, capacity);
    const int slot = pos % capacity;
    const unsigned short k16 = cache_k[(size_t)slot * stride + kv_row];
    const unsigned short v16 = cache_v[(size_t)slot * stride + kv_row];
    qs[all] = q;
    __syncthreads();

    float* p = scores + ((size_t)b * (size_t)heads + (size_t)head) * (size_t)capacity;
    const size_t off = (size_t)kv * PULI_WIDTH;
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    // Reads go out in blocks: a thread that waits for each one spends the
    // whole pass on latency. This position's own rows are in the cache
    // already (puli_kv_b stored the exact half bits), and the own score
    // keeps the decode's per-lane summation through the register path.
    const float own = puli_group_sum(q * puli_t1_f16(k16), scratch) * scale;
    const float4* query = (const float4*)(qs + (all & ~127));
    float top = own;
    for (int s = t; s < n; s += PULI_WIDTH) {
        const uint4* key = (const uint4*)(cache_k + (size_t)s * stride + off);
        float dot = 0.0f;
        for (int i = 0; i < PULI_WIDTH / 8; i += 8) {
            uint4 w[8];
            for (int j = 0; j < 8; ++j) w[j] = key[i + j];
            for (int j = 0; j < 8; ++j) {
                const float4 lo = query[2 * (i + j)], hi = query[2 * (i + j) + 1];
                dot = fmaf(lo.x, puli_t1_f16(w[j].x), dot);
                dot = fmaf(lo.y, puli_t1_f16(w[j].x >> 16), dot);
                dot = fmaf(lo.z, puli_t1_f16(w[j].y), dot);
                dot = fmaf(lo.w, puli_t1_f16(w[j].y >> 16), dot);
                dot = fmaf(hi.x, puli_t1_f16(w[j].z), dot);
                dot = fmaf(hi.y, puli_t1_f16(w[j].z >> 16), dot);
                dot = fmaf(hi.z, puli_t1_f16(w[j].w), dot);
                dot = fmaf(hi.w, puli_t1_f16(w[j].w >> 16), dot);
            }
        }
        dot = s == slot ? own : dot * scale;
        p[s] = dot;
        top = fmaxf(top, dot);
    }
    top = puli_group_max(top, scratch);
    float sum = 0.0f;
    for (int s = t; s < n; s += PULI_WIDTH) {
        const float e = expf(p[s] - top);
        p[s] = e;
        sum += e;
    }
    sum = puli_group_sum(sum, scratch);

    const unsigned short* val = cache_v + off + t;
    float acc = 0.0f;
    int s = 0;
    for (; s + 16 <= n; s += 16) {
        float e[16];
        unsigned short x[16];
        for (int j = 0; j < 16; ++j) {
            e[j] = p[s + j];
            x[j] = val[(size_t)(s + j) * stride];
        }
        for (int j = 0; j < 16; ++j)
            acc = fmaf(e[j], puli_t1_f16(s + j == slot ? v16 : x[j]), acc);
    }
    for (; s < n; ++s)
        acc = fmaf(p[s], puli_t1_f16(s == slot ? v16 : val[(size_t)s * stride]), acc);

    // jobs[4] is the attn_output job: the output quantizes into its b-major
    // act block, reached by shifting the local job's pointers.
    puli_t1_job out = jobs[4];
    const size_t boff = (size_t)b * (size_t)out.nblk;
    out.q += boff * 32;
    out.ssum += boff * 8;
    out.d += boff * 4;
    v[all] = acc / sum * puli_sigmoid(puli_fold_row_b(jobs[3], row, b, bcount)) * out.sign[row];
    puli_transform_quantize<512>(out, blockIdx.x * 512, h0, v, peak, group_sums);
}

// ffn_down's input over B positions: grid (n_ff/512, B); jobs[0..2] are the
// gate, up and down jobs (decode order). The down job's act pointers shift
// by the position's block span; its sign stays per-matrix.
extern "C" __global__ void puli_glu_b(
    const puli_t1_job* __restrict__ jobs, const int bcount, const float h0)
{
    __shared__ float v[512];
    __shared__ float peak[128];
    __shared__ int group_sums[128];
    const int b = blockIdx.y;
    puli_t1_job gate = jobs[0], up = jobs[1], down = jobs[2];
    const size_t boff = (size_t)b * (size_t)down.nblk;
    down.q += boff * 32;
    down.ssum += boff * 8;
    down.d += boff * 4;
    const int base = blockIdx.x * 512;
    for (int i = threadIdx.x; i < 512; i += PULI_WIDTH) {
        const float g = puli_fold_row_b(gate, base + i, b, bcount);
        v[i] = g * puli_sigmoid(g) * puli_fold_row_b(up, base + i, b, bcount) * down.sign[base + i];
    }
    puli_transform_quantize<PULI_WIDTH>(down, base, h0, v, peak, group_sums);
}

// The last weight read of a block and the sums its closing needs, over B
// positions: grid (n/PULI_WIDTH, B). dst and the float4 sums are b-major —
// the sums occupy the position's contiguous float4 segment (b * n/128),
// which the next enter reads contiguously. The row count is job.m (the
// exit job's rows are n_embd; nblk is the K-dim and must not be used).
extern "C" __global__ void puli_exit_sums_b(
    const puli_t1_job* __restrict__ jobs, const int bcount,
    const float* gamma, const float* x, float4* sums)
{
    __shared__ float scratch[4];
    const int b = blockIdx.y;
    const int n = jobs[0].M;
    const int row = blockIdx.x * PULI_WIDTH + threadIdx.x;
    const size_t base = (size_t)b * (size_t)n;
    puli_t1_job job = jobs[0];
    job.dst += base;
    const float y = puli_fold_row_b(job, row, b, bcount);
    job.dst[row] = y;
    const float gy = gamma[row] * y;
    float4 s;
    s.x = puli_group_sum(y * y, scratch);
    s.y = puli_group_sum(x[base + row] * gy, scratch);
    s.z = puli_group_sum(gy * gy, scratch);
    s.w = puli_group_sum(x[base + row] * x[base + row], scratch);
    if (threadIdx.x == 0) sums[(size_t)b * (size_t)(n / PULI_WIDTH) + blockIdx.x] = s;
}
"#;

type Result<T> = std::result::Result<T, PuliT1GemmError>;

/// The chunk sizes the batched prefill decomposes a prompt into; anything
/// smaller than the last one — and any chunk past a cache capacity — runs
/// as decode steps. `@B@` in the weight-read kernel bakes per size.
const CHUNK_BS: [usize; 3] = [128, 32, 8];
/// The batched buffers' position dimension (the largest chunk).
const B_MAX: usize = CHUNK_BS[0];

/// Per-layer device vectors the graph points into.
struct LayerBuffers {
    attn_norm: CudaSlice<f32>,
    attn_post_norm: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,
    ffn_post_norm: CudaSlice<f32>,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    cache_k: CudaSlice<u16>,
    cache_v: CudaSlice<u16>,
    /// Cache slots: the sliding window, or every position.
    capacity: usize,
    rope: bool,
}

/// The buffers one matrix slot of a layer works in. Layers run one after
/// another, so all of them share one set.
struct Work {
    q: CudaSlice<u32>,
    ssum: CudaSlice<i16>,
    d: CudaSlice<f32>,
    partial: CudaSlice<f32>,
    dst: CudaSlice<f32>,
}

struct Passes {
    enter: CudaFunction,
    partial: CudaFunction,
    attention: CudaFunction,
    glu: CudaFunction,
    exit_sums: CudaFunction,
    logits: CudaFunction,
    argmax: CudaFunction,
}

/// A loaded model with its K/V cache.
pub struct PuliForwardCuda {
    gemm: PuliT1GemmCudaRaw,
    _module: Arc<CudaModule>,
    passes: Passes,
    params: MuseGlimmerParams,
    max_positions: usize,
    layers: Vec<LayerBuffers>,
    output_norm: CudaSlice<f32>,
    /// Kept alive for the job table: sign and ref vectors, work buffers.
    _aux: Vec<CudaSlice<f32>>,
    work: Vec<Work>,
    /// Host table; `jobs` is its device copy.
    table: Vec<Job>,
    jobs: CudaSlice<Job>,
    /// The residual stream; every enter pass reads one and writes the other.
    x: [CudaSlice<f32>; 2],
    /// Stands in for the first block's missing predecessor output.
    no_y: CudaSlice<f32>,
    /// puli_exit_sums' four sums per CTA.
    sums: CudaSlice<f32>,
    scores: CudaSlice<f32>,
    rope: CudaSlice<f32>,
    pos: CudaSlice<i32>,
    best: CudaSlice<u32>,
    token: CudaSlice<u32>,
    embedding: Embedding,
    h0: f32,
    graph: Option<CudaGraph>,
    /// Profiling: queue this kind of pass only.
    only: Option<Kind>,
    /// The batched-prefill half (i1379 T1), armed at the first `prefill`.
    /// The decode path never touches it.
    pre: Option<PrefillState>,
    next_pos: usize,
}

/// The kernels' `puli_kv_args`, field for field.
#[repr(C)]
#[derive(Clone, Copy)]
struct PuliKvArgs {
    capacity: i32,
    stride: i32,
    eps: f32,
    rope: i32,
}

// SAFETY: `repr(C)` i32/f32/i32, no padding.
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
unsafe impl DeviceRepr for PuliKvArgs {}

/// The batched-prefill buffers, job table and shared pipelines, armed
/// lazily so the decode-only construction cost is unchanged. The decode
/// graph keeps its own addresses; nothing here is touched by a step.
struct PrefillState {
    /// Per slot: the b-major activations and chunk partials ((c·M + row)·B
    /// + b), plus the b-major block output (the exit's y). Shared across
    /// layers like decode's work.
    work: Vec<Work>,
    /// The decode table's jobs with q/ssum/d/partial/dst re-pointed at the
    /// b-major work set; the weight/sign/ref halves are shared. The head
    /// entry rides along, never launched here.
    jobs: CudaSlice<Job>,
    /// The residual stream, b-major; ping-pong across blocks like decode.
    x: [CudaSlice<f32>; 2],
    /// Zeros stand in for layer 0's missing predecessor output.
    no_y: CudaSlice<f32>,
    /// The last block's output, b-major.
    y: CudaSlice<f32>,
    /// The exit sums, b-major (4n/WIDTH floats per position).
    sums: CudaSlice<f32>,
    /// Per-position scores (B_MAX × heads × max_positions floats).
    scores: CudaSlice<f32>,
    /// Per-position RoPE rows (B_MAX × WIDTH) and positions (B_MAX).
    rope: CudaSlice<f32>,
    pos: CudaSlice<i32>,
    enter: CudaFunction,
    kv: CudaFunction,
    attention: CudaFunction,
    glu: CudaFunction,
    exit_sums: CudaFunction,
    /// Per chunk size (CHUNK_BS order): the weight-read function whose
    /// register accumulators bake B, from the lazily compiled variant.
    partial_fns: [Option<CudaFunction>; CHUNK_BS.len()],
    /// Keeps the compiled variant modules alive.
    modules: Vec<Arc<CudaModule>>,
    /// The smallest cache capacity (an SWA window); no chunk may exceed it,
    /// or two chunk positions would race on one cache slot.
    min_capacity: usize,
}

fn unsupported(what: impl std::fmt::Display) -> PuliT1GemmError {
    PuliT1GemmError::Cuda(format!("puli forward: {what}"))
}

fn grid(ctas: usize, threads: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (ctas as u32, 1, 1),
        block_dim: (threads as u32, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl PuliForwardCuda {
    /// Upload `weights` and record the token graph. `max_positions` bounds the
    /// full-attention layers' caches (and so the sequence length).
    pub fn new(
        params: &MuseGlimmerParams,
        weights: &MuseGlimmerTransformerWeights,
        max_positions: usize,
    ) -> Result<Self> {
        let Model {
            shapes,
            h0,
            head,
            embedding,
        } = Model::check(params, weights, max_positions).map_err(unsupported)?;
        let (n, kv_dim) = (params.n_embd, params.kv_dim());

        let mut gemm = PuliT1GemmCudaRaw::new()?;
        let stream = gemm.stream.clone();
        // The decode module compiles the B=1 spelling of the batched kernels
        // (it never launches them); the prefill's weight-read variants
        // compile per chunk size lazily.
        let module = compile(
            &stream,
            &format!(
                "{PULI_T1_GEMV_CUDA_SRC}{}",
                FORWARD_CUDA_SRC
                    .replace("@B@", "1")
                    .replace("@UNROLL@", "#pragma unroll")
            ),
        )?;
        let load = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| PuliT1GemmError::Cuda(format!("{name}: {e}")))
        };
        let passes = Passes {
            enter: load("puli_enter")?,
            partial: load("puli_t1_gemv_partial")?,
            attention: load("puli_attention")?,
            glu: load("puli_glu")?,
            exit_sums: load("puli_exit_sums")?,
            logits: load("puli_logits")?,
            argmax: load("puli_argmax")?,
        };

        // One work set per job slot of a layer, then the head's.
        let work = shapes
            .iter()
            .map(|&(rows, k)| {
                let nblk = k / PULI_T1_BLOCK_SIZE;
                let chunks = nblk.div_ceil(gemm.chunk_blocks(rows, nblk));
                Ok(Work {
                    q: stream.alloc_zeros(nblk * 32).map_err(cuda)?,
                    ssum: stream.alloc_zeros(nblk * 8).map_err(cuda)?,
                    d: stream.alloc_zeros(nblk * 4).map_err(cuda)?,
                    partial: stream.alloc_zeros(rows * chunks).map_err(cuda)?,
                    dst: stream.alloc_zeros(rows).map_err(cuda)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let mut aux = Vec::new();
        let mut table = Vec::new();
        let mut add = |gemm: &mut PuliT1GemmCudaRaw,
                       mat: &QuantMat,
                       a: &PuliAux,
                       slot: usize|
         -> Result<()> {
            let (rows, k) = shapes[slot];
            let nblk = k / PULI_T1_BLOCK_SIZE;
            let weight = match mat {
                QuantMat::PuliT1 { blocks, .. } => {
                    let soa = repack_puli_t1_blocks(bytemuck::cast_slice(blocks), rows, nblk)
                        .map_err(|e| unsupported(format!("{e:?}")))?;
                    gemm.upload(&soa)?
                }
                QuantMat::Q41 { blocks, .. } => {
                    let soa = repack_q4_1_blocks(bytemuck::cast_slice(blocks), rows, nblk)
                        .ok_or_else(|| unsupported("q4_1 block count"))?;
                    gemm.upload_q4_1(&soa)?
                }
                _ => return Err(unsupported("weight type")),
            };
            let sign = stream.clone_htod(&a.d).map_err(cuda)?;
            let ref_aux = match a.ref_.is_empty() {
                true => None,
                false => Some(stream.clone_htod(&a.ref_).map_err(cuda)?),
            };
            let w = &work[slot];
            table.push(Job {
                q: gemm.address(&w.q),
                ssum: gemm.address(&w.ssum),
                d: gemm.address(&w.d),
                partial: gemm.address(&w.partial),
                dst: gemm.address(&w.dst),
                sign: gemm.address(&sign),
                ref_aux: ref_aux.as_ref().map_or(0, |r| gemm.address(r)),
                ..gemm.weight_job(weight)
            });
            aux.push(sign);
            aux.extend(ref_aux);
            Ok(())
        };

        let mut layers = Vec::with_capacity(weights.layers.len());
        for layer in &weights.layers {
            for (slot, (mat, a)) in layer_matrices(layer).into_iter().enumerate() {
                add(&mut gemm, mat, a, slot)?;
            }
            let capacity = match layer.is_swa {
                true => params.sliding_window.min(max_positions),
                false => max_positions,
            };
            let up = |v: &Vec<f32>| stream.clone_htod(v).map_err(cuda);
            layers.push(LayerBuffers {
                attn_norm: up(&layer.attn_norm)?,
                attn_post_norm: up(&layer.attn_post_norm)?,
                ffn_norm: up(&layer.ffn_norm)?,
                ffn_post_norm: up(&layer.ffn_post_norm)?,
                q_norm: up(&layer.attn_q_norm)?,
                k_norm: up(&layer.attn_k_norm)?,
                cache_k: stream.alloc_zeros(capacity * kv_dim).map_err(cuda)?,
                cache_v: stream.alloc_zeros(capacity * kv_dim).map_err(cuda)?,
                capacity,
                rope: layer.is_swa,
            });
        }
        add(&mut gemm, head.0, head.1, LAYER_SLOTS)?;

        let zeros = |len: usize| stream.alloc_zeros::<f32>(len).map_err(cuda);
        let head_ctas = params.vocab_size.div_ceil(WIDTH);
        let mut this = Self {
            output_norm: stream.clone_htod(&weights.output_norm).map_err(cuda)?,
            jobs: stream.clone_htod(&table).map_err(cuda)?,
            x: [zeros(n)?, zeros(n)?],
            no_y: zeros(n)?,
            sums: zeros(4 * n / WIDTH)?,
            scores: zeros(params.n_head * max_positions)?,
            rope: zeros(WIDTH)?,
            pos: stream.alloc_zeros(1).map_err(cuda)?,
            best: stream.alloc_zeros(2 * head_ctas).map_err(cuda)?,
            token: stream.alloc_zeros(1).map_err(cuda)?,
            embedding,
            gemm,
            _module: module,
            passes,
            params: params.clone(),
            max_positions,
            layers,
            _aux: aux,
            work,
            table,
            h0,
            graph: None,
            only: None,
            pre: None,
            next_pos: 0,
        };
        this.graph = Some(this.gemm.capture(|| this.launch_token())?);
        Ok(this)
    }

    /// Queue every pass of one token.
    fn launch_token(&self) -> Result<()> {
        // The block the next enter pass closes: its output and post norm.
        let mut last = (&self.no_y, &self.layers[0].attn_post_norm);
        let (wo, down) = (&self.work[WO].dst, &self.work[FFN_DOWN].dst);
        for (il, layer) in self.layers.iter().enumerate() {
            let first = il * LAYER_SLOTS;
            let [now, mid] = &self.x;
            self.enter(first..first + WO, last, [now, mid], &layer.attn_norm)?;
            self.partial(first..first + WO)?;
            self.attention(first, layer)?;
            last = (wo, &layer.attn_post_norm);
            self.exit(first + WO, mid, last.1)?;

            let ffn = first + FFN_GATE..first + FFN_DOWN;
            self.enter(ffn.clone(), last, [mid, now], &layer.ffn_norm)?;
            self.partial(ffn)?;
            self.glu(first + FFN_GATE)?;
            last = (down, &layer.ffn_post_norm);
            self.exit(first + FFN_DOWN, now, last.1)?;
        }
        let head = self.layers.len() * LAYER_SLOTS;
        let [now, spare] = &self.x;
        self.enter(head..head + 1, last, [now, spare], &self.output_norm)?;
        self.partial(head..head + 1)?;

        let ctas = self.params.vocab_size.div_ceil(WIDTH);
        let job = self.jobs.slice(head..head + 1);
        let mut b = self.gemm.stream.launch_builder(&self.passes.logits);
        b.arg(&job)
            .arg(&self.params.logit_scale)
            .arg(&self.params.softcap)
            .arg(&self.best);
        // SAFETY: matches puli_logits; `best` holds one pair per CTA and the
        // kernel skips rows past the vocabulary.
        unsafe { self.launch(Kind::Head, &mut b, grid(ctas, WIDTH)) }?;
        let ctas = ctas as i32;
        let mut b = self.gemm.stream.launch_builder(&self.passes.argmax);
        b.arg(&self.best).arg(&ctas).arg(&self.token);
        // SAFETY: matches puli_argmax; `best` holds `ctas` pairs.
        unsafe { self.launch(Kind::Head, &mut b, grid(1, 1)) }?;
        Ok(())
    }

    /// Queue one pass, unless a profile asks for another kind.
    ///
    /// # Safety
    /// `b`'s arguments must match its kernel for this grid.
    unsafe fn launch(&self, kind: Kind, b: &mut LaunchArgs<'_>, grid: LaunchConfig) -> Result<()> {
        if self.only.is_none_or(|only| only == kind) {
            // SAFETY: the caller's contract.
            unsafe { b.launch(grid) }.map_err(cuda)?;
        }
        Ok(())
    }

    /// Close the block that produced `last` (output, post-norm gamma) onto the
    /// residual stream `x[0]`, giving `x[1]`, and prepare the inputs of the
    /// jobs in `span` from it under the norm `gamma`.
    fn enter(
        &self,
        span: Range<usize>,
        last: (&CudaSlice<f32>, &CudaSlice<f32>),
        x: [&CudaSlice<f32>; 2],
        gamma: &CudaSlice<f32>,
    ) -> Result<()> {
        let count = span.len() as i32;
        let ctas = self.table[span.clone()]
            .iter()
            .map(|j| j.nblk as usize / 4)
            .sum();
        let jobs = self.jobs.slice(span);
        let mut b = self.gemm.stream.launch_builder(&self.passes.enter);
        b.arg(&jobs)
            .arg(&count)
            .arg(x[0])
            .arg(last.0)
            .arg(last.1)
            .arg(&self.sums)
            .arg(gamma)
            .arg(x[1])
            .arg(&POST_NORM_EPS)
            .arg(&self.params.rms_eps)
            .arg(&self.h0);
        // SAFETY: matches puli_enter; every job in a span takes K = n_embd
        // values, a multiple of 512 (checked in `new`), as every vector here
        // holds; `sums` holds four per 128 of them.
        unsafe { self.launch(Kind::Enter, &mut b, grid(ctas, WIDTH)) }
    }

    /// `ffn_down`'s input from the finished reads of jobs `gate`, `gate + 1`.
    fn glu(&self, gate: usize) -> Result<()> {
        let jobs = self.jobs.slice(gate..gate + 3);
        let mut b = self.gemm.stream.launch_builder(&self.passes.glu);
        b.arg(&jobs).arg(&self.h0);
        let ctas = self.params.n_ff / PULI_HADAMARD_N;
        // SAFETY: matches puli_glu; the reads have n_ff rows and job gate + 2
        // takes n_ff values.
        unsafe { self.launch(Kind::Glu, &mut b, grid(ctas, WIDTH)) }
    }

    fn partial(&self, span: Range<usize>) -> Result<()> {
        let count = span.len() as i32;
        let width = self.gemm.cta_threads as usize;
        let ctas = self.table[span.clone()]
            .iter()
            .map(|j| (j.m as usize).div_ceil(width) * (j.nblk as usize).div_ceil(j.chunk as usize))
            .sum();
        let jobs = self.jobs.slice(span);
        let mut b = self.gemm.stream.launch_builder(&self.passes.partial);
        b.arg(&jobs).arg(&count);
        // SAFETY: matches puli_t1_gemv_partial; the work buffers were sized
        // from the same shapes as the table.
        unsafe { self.launch(Kind::Partial, &mut b, grid(ctas, width)) }?;
        Ok(())
    }

    fn attention(&self, first: usize, layer: &LayerBuffers) -> Result<()> {
        let p = &self.params;
        let (heads, kv_heads, capacity) =
            (p.n_head as i32, p.n_kv_head as i32, layer.capacity as i32);
        let null = 0u64;
        let jobs = self.jobs.slice(first..first + WO + 1);
        let mut b = self.gemm.stream.launch_builder(&self.passes.attention);
        b.arg(&jobs).arg(&layer.q_norm).arg(&layer.k_norm);
        match layer.rope {
            true => b.arg(&self.rope),
            false => b.arg(&null),
        };
        b.arg(&self.pos)
            .arg(&layer.cache_k)
            .arg(&layer.cache_v)
            .arg(&self.scores)
            .arg(&heads)
            .arg(&kv_heads)
            .arg(&capacity)
            .arg(&p.rms_eps)
            .arg(&self.h0);
        let ctas = p.q_dim() / PULI_HADAMARD_N;
        // SAFETY: matches puli_attention: four heads per CTA; the caches hold
        // `capacity` slots and `scores` `max_positions >= capacity` per head.
        unsafe { self.launch(Kind::Attention, &mut b, grid(ctas, PULI_HADAMARD_N)) }
    }

    /// The last weight read of a block and the sums its closing needs.
    fn exit(&self, job: usize, x: &CudaSlice<f32>, gamma: &CudaSlice<f32>) -> Result<()> {
        self.partial(job..job + 1)?;
        let view = self.jobs.slice(job..job + 1);
        let mut b = self.gemm.stream.launch_builder(&self.passes.exit_sums);
        b.arg(&view).arg(gamma).arg(x).arg(&self.sums);
        let ctas = self.params.n_embd / WIDTH;
        // SAFETY: matches puli_exit_sums; the job has n_embd rows, as `gamma`
        // and `x` have values.
        unsafe { self.launch(Kind::ExitSums, &mut b, grid(ctas, WIDTH)) }
    }

    /// Upload what the token graph reads: the embedding, its RoPE row and the
    /// position.
    fn load_inputs(&mut self, token: usize) -> Result<()> {
        self.embedding.load(token, self.h0, self.params.rms_eps);
        self.embedding.load_rope(self.next_pos);
        let stream = &self.gemm.stream;
        stream
            .memcpy_htod(&self.embedding.x, &mut self.x[0])
            .map_err(cuda)?;
        stream
            .memcpy_htod(&self.embedding.sums, &mut self.sums)
            .map_err(cuda)?;
        stream
            .memcpy_htod(&self.embedding.rope, &mut self.rope)
            .map_err(cuda)?;
        stream
            .memcpy_htod(&[self.next_pos as i32], &mut self.pos)
            .map_err(cuda)?;
        Ok(())
    }

    /// Milliseconds per token of each pass kind on its own (all layers, as a
    /// replayed graph) at position `pos`, then the host's share of a
    /// step. Device passes are data-independent, so running one kind alone
    /// costs what it costs in a token; the residual stream is garbage after,
    /// so the sequence restarts.
    pub fn profile(&mut self, pos: usize, reps: u32) -> Result<Vec<(&'static str, f64)>> {
        self.next_pos = pos.min(self.max_positions - 1);
        self.load_inputs(0)?;
        let mut rows = Vec::new();
        for kind in Kind::ALL {
            self.only = Some(kind);
            let graph = self.gemm.capture(|| self.launch_token());
            self.only = None;
            let graph = graph?;
            let stream = &self.gemm.stream;
            stream.synchronize().map_err(cuda)?;
            let start = Instant::now();
            for _ in 0..reps {
                graph.launch().map_err(cuda)?;
                stream.synchronize().map_err(cuda)?;
            }
            rows.push((
                kind.name(),
                start.elapsed().as_secs_f64() * 1e3 / f64::from(reps),
            ));
        }
        let start = Instant::now();
        for _ in 0..reps {
            self.load_inputs(0)?;
        }
        rows.push((
            "host inputs",
            start.elapsed().as_secs_f64() * 1e3 / f64::from(reps),
        ));
        self.reset();
        Ok(rows)
    }

    // ---- the batched prefill (i1379 T1). The state contract is the gate's:
    // after `prefill(tokens)` the caches and the position are exactly what
    // stepping those tokens would leave, so every chunk replays the decode
    // arithmetic per position — only the weight reads amortize. The head
    // runs nowhere: the seam is ingest-only, and the caller's later steps
    // run the untouched decode path (whose graph keeps the B=1 spelling).

    /// Arm the batched buffers, job table and shared pipelines (first
    /// `prefill` only).
    fn ensure_prefill(&mut self) -> Result<()> {
        if self.pre.is_some() {
            return Ok(());
        }
        let n = self.params.n_embd;
        let stream = &self.gemm.stream;
        let mut min_capacity = self.max_positions;
        for layer in &self.layers {
            min_capacity = min_capacity.min(layer.capacity);
        }
        // One b-major work set per slot, shared across layers like decode's.
        let work = self
            .table
            .iter()
            .take(LAYER_SLOTS + 1)
            .map(|job| {
                let (rows, nblk) = (job.m as usize, job.nblk as usize);
                let chunks = nblk.div_ceil(job.chunk as usize);
                Ok(Work {
                    q: stream
                        .alloc_zeros(job.nblk as usize * B_MAX * 32)
                        .map_err(cuda)?,
                    ssum: stream
                        .alloc_zeros(job.nblk as usize * B_MAX * 8)
                        .map_err(cuda)?,
                    d: stream
                        .alloc_zeros(job.nblk as usize * B_MAX * 4)
                        .map_err(cuda)?,
                    partial: stream.alloc_zeros(rows * chunks * B_MAX).map_err(cuda)?,
                    dst: stream.alloc_zeros(rows * B_MAX).map_err(cuda)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        // The decode table's jobs with the five work addresses re-pointed at
        // the b-major set; weights/signs/refs are shared. The head entry
        // rides along, never launched here.
        let mut pre_table = self.table.clone();
        let head_at = self.layers.len() * LAYER_SLOTS;
        for (idx, job) in pre_table.iter_mut().enumerate() {
            let slot = if idx >= head_at {
                LAYER_SLOTS
            } else {
                idx % LAYER_SLOTS
            };
            let w = &work[slot];
            job.q = self.gemm.address(&w.q);
            job.ssum = self.gemm.address(&w.ssum);
            job.d = self.gemm.address(&w.d);
            job.partial = self.gemm.address(&w.partial);
            job.dst = self.gemm.address(&w.dst);
        }
        let jobs = self.gemm.stream.clone_htod(&pre_table).map_err(cuda)?;
        let alloc_zeros = |len: usize| stream.alloc_zeros::<f32>(len).map_err(cuda);
        // The shared batched kernels compile in the B=1 spelling inside the
        // decode module (they carry no @B@).
        let load = |name: &str| {
            self._module
                .load_function(name)
                .map_err(|e| PuliT1GemmError::Cuda(format!("{name}: {e}")))
        };
        let pre = PrefillState {
            jobs,
            x: [alloc_zeros(B_MAX * n)?, alloc_zeros(B_MAX * n)?],
            no_y: alloc_zeros(B_MAX * n)?,
            y: alloc_zeros(B_MAX * n)?,
            sums: alloc_zeros(B_MAX * 4 * n / WIDTH)?,
            scores: alloc_zeros(B_MAX * self.params.n_head * self.max_positions)?,
            rope: alloc_zeros(B_MAX * WIDTH)?,
            pos: stream.alloc_zeros(B_MAX).map_err(cuda)?,
            enter: load("puli_enter_b")?,
            kv: load("puli_kv_b")?,
            attention: load("puli_attention_b")?,
            glu: load("puli_glu_b")?,
            exit_sums: load("puli_exit_sums_b")?,
            partial_fns: Default::default(),
            modules: Vec::new(),
            min_capacity,
            work,
        };
        self.pre = Some(pre);
        Ok(())
    }

    /// The per-chunk-size weight-read function, compiling the variant module
    /// on first use (nvrtc; a refusal falls back to the unrolled-by-one
    /// spelling — spills included, disclosed). The chunk's b must equal the
    /// variant's B.
    fn partial_fn(&mut self, bi: usize) -> Result<CudaFunction> {
        if let Some(f) = self.pre.as_ref().unwrap().partial_fns[bi].as_ref() {
            return Ok(f.clone());
        }
        let b = CHUNK_BS[bi];
        let source = |unroll: &str| {
            format!(
                "{PULI_T1_GEMV_CUDA_SRC}{}",
                FORWARD_CUDA_SRC
                    .replace("@B@", &b.to_string())
                    .replace("@UNROLL@", &format!("#pragma {unroll}"))
            )
        };
        let module = match compile(&self.gemm.stream, &source("unroll")) {
            Ok(m) => m,
            Err(full) => compile(&self.gemm.stream, &source("unroll 1")).map_err(|fallback| {
                PuliT1GemmError::Cuda(format!("partial B={b}: {full}; unroll-1: {fallback}"))
            })?,
        };
        let f = module
            .load_function("puli_partial_b")
            .map_err(|e| PuliT1GemmError::Cuda(format!("puli_partial_b: {e}")))?;
        let pre = self.pre.as_mut().unwrap();
        pre.modules.push(module);
        pre.partial_fns[bi] = Some(f.clone());
        Ok(f)
    }

    /// One chunk of `b` positions through every layer. The state afterwards
    /// is what `b` decode steps would leave: the caches carry every chunk
    /// position's normed, rotated K/V half rows (the kv launch runs first,
    /// so the attention reads its whole window from the cache), and
    /// `next_pos` advances by `b`.
    fn run_chunk(&mut self, tokens: &[usize], b: usize) -> Result<()> {
        let bi = CHUNK_BS
            .iter()
            .position(|&c| c == b)
            .ok_or_else(|| unsupported("chunk size not staged"))?;
        let partial = self.partial_fn(bi)?;
        let n = self.params.n_embd;
        // The chunk's host inputs: b-major embeddings, exit-sum seeds, RoPE
        // rows and positions, one upload each.
        let mut xs = vec![0f32; B_MAX * n];
        let mut sums = vec![0f32; B_MAX * 4 * n / WIDTH];
        let mut ropes = vec![0f32; B_MAX * WIDTH];
        for (i, &token) in tokens.iter().enumerate() {
            self.embedding.load(token, self.h0, self.params.rms_eps);
            self.embedding.load_rope(self.next_pos + i);
            xs[i * n..(i + 1) * n].copy_from_slice(&self.embedding.x);
            sums[i * (4 * n / WIDTH)..(i + 1) * (4 * n / WIDTH)]
                .copy_from_slice(&self.embedding.sums);
            ropes[i * WIDTH..(i + 1) * WIDTH].copy_from_slice(&self.embedding.rope);
        }
        let pos: Vec<i32> = (0..b).map(|i| (self.next_pos + i) as i32).collect();
        {
            let pre = self.pre.as_mut().unwrap();
            let stream = &self.gemm.stream;
            stream.memcpy_htod(&xs, &mut pre.x[0]).map_err(cuda)?;
            stream.memcpy_htod(&sums, &mut pre.sums).map_err(cuda)?;
            stream.memcpy_htod(&ropes, &mut pre.rope).map_err(cuda)?;
            stream.memcpy_htod(&pos, &mut pre.pos).map_err(cuda)?;
        }
        self.encode_chunk(b, &partial)?;
        self.gemm.stream.synchronize().map_err(cuda)?;
        self.next_pos += b;
        Ok(())
    }

    /// Launch one batched pass on the stream.
    ///
    /// # Safety
    /// `args` must match the kernel for this grid.
    unsafe fn launch_b(
        &self,
        _f: &CudaFunction,
        args: &mut LaunchArgs<'_>,
        grid: (u32, u32),
        threads: usize,
    ) -> Result<()> {
        // SAFETY: the caller's contract (args match the kernel for this grid).
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (grid.0, grid.1, 1),
                block_dim: (threads as u32, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(cuda)
    }

    /// Every launch of one chunk: per layer, the attention block and the
    /// FFN block, all b-major — the decode pass order with a b index on the
    /// per-position buffers. One stream: launches serialize, no barriers.
    fn encode_chunk(&self, b: usize, partial: &CudaFunction) -> Result<()> {
        let pre = self.pre.as_ref().unwrap();
        let stream = &self.gemm.stream;
        let bcount = b as i32;
        let heads = self.params.n_head as i32;
        let kv_heads = self.params.n_kv_head as i32;
        let kv_stride = (kv_heads as usize * WIDTH) as i32;
        let null = 0u64;
        let width = self.gemm.cta_threads;
        let enter_ctas = |span: Range<usize>| {
            self.table[span.clone()]
                .iter()
                .map(|j| j.nblk as usize / 4)
                .sum::<usize>() as u32
        };
        let partial_ctas = |span: Range<usize>| {
            self.table[span.clone()]
                .iter()
                .map(|j| {
                    (j.m as usize).div_ceil(width as usize)
                        * (j.nblk as usize).div_ceil(j.chunk as usize)
                })
                .sum::<usize>() as u32
        };
        let exit_ctas = (self.params.n_embd / WIDTH) as u32;
        let kv_ctas = (self.params.kv_dim() / WIDTH) as u32;
        let attn_ctas = (self.params.q_dim() / PULI_HADAMARD_N) as u32;
        let glu_ctas = (self.params.n_ff / PULI_HADAMARD_N) as u32;
        let mut last = (&pre.no_y, &self.layers[0].attn_post_norm);
        for (il, layer) in self.layers.iter().enumerate() {
            let first = il * LAYER_SLOTS;
            // The decode ping-pong verbatim: the ffn enter's store returns
            // every block-boundary residual to x[0], so each layer's attention
            // enter reads x[0] — a per-layer flip here reads layer 1+ one
            // block stale (the seam-caches probe's layers 2-3 all-dirty row).
            let (attn_in, attn_out) = (&pre.x[0], &pre.x[1]);
            let capacity = layer.capacity as i32;
            let attn_span = first..first + WO;
            let attn_jobs = pre.jobs.slice(attn_span.clone());
            let attn_all = pre.jobs.slice(first..first + WO + 1);
            let wo_span = first + WO..first + WO + 1;
            let wo_jobs = pre.jobs.slice(wo_span.clone());
            let mut args = stream.launch_builder(&pre.enter);
            args.arg(&attn_jobs)
                .arg(&(WO as i32))
                .arg(attn_in)
                .arg(last.0)
                .arg(last.1)
                .arg(&pre.sums)
                .arg(&layer.attn_norm)
                .arg(attn_out)
                .arg(&POST_NORM_EPS)
                .arg(&self.params.rms_eps)
                .arg(&self.h0)
                .arg(&bcount);
            // SAFETY: matches puli_enter_b; the span's CTA count is Σ nblk/4.
            unsafe {
                self.launch_b(
                    &pre.enter,
                    &mut args,
                    (enter_ctas(attn_span.clone()), b as u32),
                    WIDTH,
                )?
            };

            let mut args = stream.launch_builder(partial);
            args.arg(&attn_jobs).arg(&(WO as i32)).arg(&bcount);
            // SAFETY: matches puli_partial_b; Σ (row CTAs × chunks) over the span.
            unsafe {
                self.launch_b(
                    partial,
                    &mut args,
                    (partial_ctas(attn_span), 1),
                    width as usize,
                )?
            };

            let kv_jobs = pre.jobs.slice(first + 1..first + 3);
            let kva = PuliKvArgs {
                capacity,
                stride: kv_stride,
                eps: self.params.rms_eps,
                rope: i32::from(layer.rope),
            };
            let mut args = stream.launch_builder(&pre.kv);
            args.arg(&kv_jobs).arg(&bcount).arg(&layer.k_norm);
            if layer.rope {
                args.arg(&pre.rope);
            } else {
                args.arg(&null);
            }
            args.arg(&pre.pos)
                .arg(&layer.cache_k)
                .arg(&layer.cache_v)
                .arg(&kva);
            // SAFETY: matches puli_kv_b; one CTA per (kv row, b).
            unsafe { self.launch_b(&pre.kv, &mut args, (kv_ctas, b as u32), WIDTH)? };

            let mut args = stream.launch_builder(&pre.attention);
            args.arg(&attn_all).arg(&bcount).arg(&layer.q_norm);
            if layer.rope {
                args.arg(&pre.rope);
            } else {
                args.arg(&null);
            }
            args.arg(&pre.pos)
                .arg(&layer.cache_k)
                .arg(&layer.cache_v)
                .arg(&pre.scores)
                .arg(&heads)
                .arg(&kv_heads)
                .arg(&capacity)
                .arg(&self.params.rms_eps)
                .arg(&self.h0);
            // SAFETY: matches puli_attention_b; four heads per CTA.
            unsafe {
                self.launch_b(
                    &pre.attention,
                    &mut args,
                    (attn_ctas, b as u32),
                    PULI_HADAMARD_N,
                )?
            };

            let mut args = stream.launch_builder(partial);
            args.arg(&wo_jobs).arg(&1i32).arg(&bcount);
            // SAFETY: matches puli_partial_b; one (row CTAs × chunks) set.
            unsafe {
                self.launch_b(
                    partial,
                    &mut args,
                    (partial_ctas(wo_span), 1),
                    width as usize,
                )?
            };

            let mut args = stream.launch_builder(&pre.exit_sums);
            args.arg(&wo_jobs)
                .arg(&bcount)
                .arg(&layer.attn_post_norm)
                .arg(attn_out)
                .arg(&pre.sums);
            // SAFETY: matches puli_exit_sums_b; the job has n_embd rows.
            unsafe { self.launch_b(&pre.exit_sums, &mut args, (exit_ctas, b as u32), WIDTH)? };
            // The exit's y went through the JOB's baked dst (the slot's
            // b-major buffer), so the next enter reads THAT buffer — not
            // the pre.y alias (never written on the CUDA side).
            last = (&pre.work[WO].dst, &layer.attn_post_norm);

            // The FFN block: reads the residual the attn enter wrote
            // (attn_out), writes the other half for the ffn exit.
            let ffn_span = first + FFN_GATE..first + FFN_DOWN;
            let ffn_jobs = pre.jobs.slice(ffn_span.clone());
            let ffn_out = &pre.x[0];
            let mut args = stream.launch_builder(&pre.enter);
            args.arg(&ffn_jobs)
                .arg(&((FFN_DOWN - FFN_GATE) as i32))
                .arg(attn_out)
                .arg(last.0)
                .arg(last.1)
                .arg(&pre.sums)
                .arg(&layer.ffn_norm)
                .arg(ffn_out)
                .arg(&POST_NORM_EPS)
                .arg(&self.params.rms_eps)
                .arg(&self.h0)
                .arg(&bcount);
            // SAFETY: matches puli_enter_b; the span's CTA count is Σ nblk/4.
            unsafe {
                self.launch_b(
                    &pre.enter,
                    &mut args,
                    (enter_ctas(ffn_span.clone()), b as u32),
                    WIDTH,
                )?
            };

            let mut args = stream.launch_builder(partial);
            args.arg(&ffn_jobs)
                .arg(&((FFN_DOWN - FFN_GATE) as i32))
                .arg(&bcount);
            // SAFETY: matches puli_partial_b; Σ (row CTAs × chunks) over the span.
            unsafe {
                self.launch_b(
                    partial,
                    &mut args,
                    (partial_ctas(ffn_span), 1),
                    width as usize,
                )?
            };

            let glu_jobs = pre.jobs.slice(first + FFN_GATE..first + FFN_GATE + 3);
            let mut args = stream.launch_builder(&pre.glu);
            args.arg(&glu_jobs).arg(&bcount).arg(&self.h0);
            // SAFETY: matches puli_glu_b; n_ff/512 CTAs of 128 threads.
            unsafe { self.launch_b(&pre.glu, &mut args, (glu_ctas, b as u32), WIDTH)? };

            let down_span = first + FFN_DOWN..first + FFN_DOWN + 1;
            let down_jobs = pre.jobs.slice(down_span.clone());
            let mut args = stream.launch_builder(partial);
            args.arg(&down_jobs).arg(&1i32).arg(&bcount);
            // SAFETY: matches puli_partial_b; one (row CTAs × chunks) set.
            unsafe {
                self.launch_b(
                    partial,
                    &mut args,
                    (partial_ctas(down_span), 1),
                    width as usize,
                )?
            };

            let mut args = stream.launch_builder(&pre.exit_sums);
            args.arg(&down_jobs)
                .arg(&bcount)
                .arg(&layer.ffn_post_norm)
                .arg(ffn_out)
                .arg(&pre.sums);
            // SAFETY: matches puli_exit_sums_b; the job has n_embd rows.
            unsafe { self.launch_b(&pre.exit_sums, &mut args, (exit_ctas, b as u32), WIDTH)? };
            last = (&pre.work[FFN_DOWN].dst, &layer.ffn_post_norm);
        }
        Ok(())
    }
}

impl PuliForward for PuliForwardCuda {
    type Error = PuliT1GemmError;

    /// Run `token` at the next position and return the greedy next token.
    fn step(&mut self, token: usize) -> Result<usize> {
        if token >= self.params.vocab_size || self.next_pos >= self.max_positions {
            return Err(unsupported(format!(
                "token {token} at position {} (vocabulary {}, max_positions {})",
                self.next_pos, self.params.vocab_size, self.max_positions
            )));
        }
        self.load_inputs(token)?;
        let stream = &self.gemm.stream;
        match &self.graph {
            Some(graph) => graph.launch().map_err(cuda)?,
            None => return Err(unsupported("no token graph")),
        }
        let mut next = [0u32];
        stream.memcpy_dtoh(&self.token, &mut next).map_err(cuda)?;
        stream.synchronize().map_err(cuda)?;
        self.next_pos += 1;
        Ok(next[0] as usize)
    }

    /// The last step's logits (scaled and soft-capped).
    fn logits(&self) -> Result<Vec<f32>> {
        let stream = &self.gemm.stream;
        let logits = stream
            .clone_dtoh(&self.work[LAYER_SLOTS].dst)
            .map_err(cuda)?;
        stream.synchronize().map_err(cuda)?;
        Ok(logits)
    }

    /// Forget the sequence. Cache slots past the new position are never read.
    fn reset(&mut self) {
        self.next_pos = 0;
    }

    /// Ingest `tokens` in chunks of 128/32/8 positions — the weight reads
    /// amortize B ways and nothing else changes per position — and run any
    /// remainder smaller than 8 (or past a cache capacity) as decode steps.
    /// The state afterwards is what stepping the tokens would leave, which
    /// the shared gate pins bit for bit.
    fn prefill(&mut self, tokens: &[usize]) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        if let Some(&token) = tokens.iter().find(|&&t| t >= self.params.vocab_size) {
            return Err(unsupported(format!(
                "token {token} at position {} (vocabulary {})",
                self.next_pos, self.params.vocab_size
            )));
        }
        if self.next_pos + tokens.len() > self.max_positions {
            return Err(unsupported(format!(
                "prefill ends at position {} (max_positions {})",
                self.next_pos + tokens.len(),
                self.max_positions
            )));
        }
        self.ensure_prefill()?;
        let mut rest = tokens;
        while !rest.is_empty() {
            let cap = self.pre.as_ref().unwrap().min_capacity;
            // A chunk must never cross the SWA ring's wrap: its kv pass
            // writes every chunk position's cache slot up front, and a
            // wrapped write would clobber history slots the chunk's own
            // earlier positions still read (the decode reads each slot
            // before the wrap lands on it; a batch cannot).
            let room = cap - self.next_pos % cap;
            match CHUNK_BS
                .iter()
                .copied()
                .find(|&b| b <= rest.len() && b <= room)
            {
                Some(b) => {
                    self.run_chunk(&rest[..b], b)?;
                    rest = &rest[b..];
                }
                None => break,
            }
        }
        for &token in rest {
            self.step(token)?;
        }
        Ok(())
    }
}

/// The kinds of pass [`PuliForwardCuda::profile`] times apart.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Enter,
    Partial,
    Attention,
    Glu,
    ExitSums,
    Head,
}

impl Kind {
    const ALL: [Self; 6] = [
        Self::Enter,
        Self::Partial,
        Self::Attention,
        Self::Glu,
        Self::ExitSums,
        Self::Head,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Enter => "enter",
            Self::Partial => "weight reads",
            Self::Attention => "attention",
            Self::Glu => "glu",
            Self::ExitSums => "exit sums",
            Self::Head => "logits + argmax",
        }
    }
}

#[cfg(test)]
mod device_tests {
    use super::*;

    /// TEMPORARY i1379 debug — the caches after prefill(0..26) (two chunks +
    /// ten steps) vs 26 steps, layer by layer. DELETE when the gate is green.
    #[test]
    fn i1379_debug_cuda_seam_caches() {
        let p = crate::puli_forward_host::gate::params();
        let weights = crate::puli_forward_host::gate::model();
        let steps = 40;
        let seam = 26;
        let mut stepped = PuliForwardCuda::new(&p, &weights, steps).expect("load");
        let tokens: Vec<usize> = (0..seam).map(|i| (i * 211 + 5) % p.vocab_size).collect();
        for &token in &tokens {
            stepped.step(token).expect("step");
        }
        let mut prefilled = PuliForwardCuda::new(&p, &weights, steps).expect("load");
        prefilled.prefill(&tokens).expect("prefill");
        let kv_dim = p.kv_dim();
        let snap = |buf: &CudaSlice<u16>| -> Vec<u16> {
            let mut host = vec![0u16; buf.len()];
            stepped
                .gemm
                .stream
                .memcpy_dtoh(buf, &mut host)
                .expect("dtoh");
            host
        };
        let snap2 = |buf: &CudaSlice<u16>| -> Vec<u16> {
            let mut host = vec![0u16; buf.len()];
            prefilled
                .gemm
                .stream
                .memcpy_dtoh(buf, &mut host)
                .expect("dtoh");
            host
        };
        for (il, layer) in prefilled.layers.iter().enumerate() {
            let want = snap(&stepped.layers[il].cache_k);
            let got = snap2(&layer.cache_k);
            let want_v = snap(&stepped.layers[il].cache_v);
            let got_v = snap2(&layer.cache_v);
            let mut slots = Vec::new();
            for sl in 0..layer.capacity {
                let a = &want[sl * kv_dim..(sl + 1) * kv_dim];
                let b = &got[sl * kv_dim..(sl + 1) * kv_dim];
                if a.iter().zip(b).any(|(x, y)| x != y) {
                    slots.push(sl);
                }
            }
            let bad_v = want_v.iter().zip(&got_v).filter(|(a, b)| a != b).count();
            println!(
                "layer {il} ({kind} cap {}) — k bad slots {slots:?} v bad words {bad_v}",
                kind = if layer.rope { "swa" } else { "full" },
            );
            if let Some(&sl) = slots.first() {
                println!(
                    "  k[slot {sl}, row 0..3] want {:04x} {:04x} {:04x} got {:04x} {:04x} {:04x}",
                    want[sl * kv_dim],
                    want[sl * kv_dim + 1],
                    want[sl * kv_dim + 2],
                    got[sl * kv_dim],
                    got[sl * kv_dim + 1],
                    got[sl * kv_dim + 2],
                );
            }
        }
    }

    /// TEMPORARY i1379 debug — ONE layer, the SECOND chunk: layer 0's
    /// attention-exit y per position vs the decode's. Locates the across-chunk
    /// handoff divergence the seam-caches probe found (layer 0 exact, layer 1
    /// wrong from chunk 2 on). DELETE when the gate is green.
    #[test]
    fn i1379_debug_cuda_chunk2_y() {
        let mut p = crate::puli_forward_host::gate::params();
        p.n_layer = 1;
        let mut weights = crate::puli_forward_host::gate::model();
        weights.layers.truncate(1);
        let steps = 40;
        // The chunk under test: the LEGAL second chunk is base 8 (room 10 at
        // position 8); base 16 would cross the SWA wrap, which the chunk law
        // forbids — run it only to observe the documented clobber class.
        let base = std::env::var("I1379_DEBUG_BASE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(8);
        let mut stepped = PuliForwardCuda::new(&p, &weights, steps).expect("load");
        let tokens: Vec<usize> = (0..base + 8)
            .map(|i| (i * 211 + 5) % p.vocab_size)
            .collect();
        let mut want: Vec<Vec<f32>> = Vec::new();
        for (&token, k) in tokens.iter().zip(0..) {
            stepped.step(token).expect("step");
            if k >= base {
                let mut host = vec![0f32; stepped.work[WO].dst.len()];
                stepped
                    .gemm
                    .stream
                    .memcpy_dtoh(&stepped.work[WO].dst, &mut host)
                    .expect("dtoh");
                want.push(host);
            }
        }
        let mut prefilled = PuliForwardCuda::new(&p, &weights, steps).expect("load");
        prefilled.prefill(&tokens[..base]).expect("prefill prefix");
        prefilled.next_pos = base;
        let partial = prefilled.partial_fn(2).expect("partial fn");
        prefilled
            .run_chunk(&tokens[base..base + 8], 8)
            .expect("chunk 2");
        let mut got = vec![0f32; prefilled.pre.as_ref().unwrap().work[WO].dst.len()];
        prefilled
            .gemm
            .stream
            .memcpy_dtoh(&prefilled.pre.as_ref().unwrap().work[WO].dst, &mut got)
            .expect("dtoh");
        let n = p.n_embd;
        // The b-major stride comes from the PRE work set's own length — the
        // decode-sized work[WO].dst gives n/B_MAX and misaligns every k ≥ 1.
        let per = prefilled.pre.as_ref().unwrap().work[WO].dst.len() / B_MAX;
        for (k, wantk) in want.iter().enumerate() {
            let bad = (0..n)
                .filter(|&i| wantk[i].to_bits() != got[k * per + i].to_bits())
                .count();
            println!("chunk-2 y (attn exit, pos {}) bad {bad}/{}", base + k, n);
        }
        // The attention's output ACT for the chunk's positions (the input to
        // the wo read): splits attention-computation wrongs from fold wrongs.
        // Same law as `per`: the stride is the PRE act block's length / B_MAX.
        let act_words = prefilled.pre.as_ref().unwrap().work[WO].q.len() / B_MAX;
        let mut want_act: Vec<Vec<u32>> = Vec::new();
        let mut stepped2 = PuliForwardCuda::new(&p, &weights, steps).expect("load");
        for (&token, k) in tokens.iter().zip(0..) {
            stepped2.step(token).expect("step");
            if k >= base {
                let mut host = vec![0u32; stepped2.work[WO].q.len()];
                stepped2
                    .gemm
                    .stream
                    .memcpy_dtoh(&stepped2.work[WO].q, &mut host)
                    .expect("dtoh");
                want_act.push(host);
            }
        }
        let mut got_act = vec![0u32; prefilled.pre.as_ref().unwrap().work[WO].q.len()];
        prefilled
            .gemm
            .stream
            .memcpy_dtoh(&prefilled.pre.as_ref().unwrap().work[WO].q, &mut got_act)
            .expect("dtoh");
        for (k, wantk) in want_act.iter().enumerate() {
            let at = k * act_words;
            let bad = wantk
                .iter()
                .zip(&got_act[at..at + act_words])
                .filter(|(a, b)| a != b)
                .count();
            println!("chunk-2 act[WO] pos {}: bad {bad}/{}", base + k, act_words);
        }
    }

    #[test]
    fn puli_forward_device_follows_the_cpu_forward() {
        crate::puli_forward_host::gate::follows_the_cpu(PuliForwardCuda::new);
    }
}
