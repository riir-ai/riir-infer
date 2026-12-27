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

use cudarc::driver::PushKernelArg;
use cudarc::driver::safe::{
    CudaFunction, CudaGraph, CudaModule, CudaSlice, LaunchArgs, LaunchConfig,
};
use riir_infer_core::rope::RopeFreqTable;
use riir_infer_core::transformer::muse_glimmer::{
    BlockQ4_1, MuseGlimmerParams, MuseGlimmerTransformerWeights, PULI_HADAMARD_N, PuliAux,
    PuliWeights, QuantMat,
};

use crate::puli_q4_1_host::repack_q4_1_blocks;
use crate::puli_t1_cuda_raw::{
    Job, PULI_T1_GEMV_CUDA_SRC, PuliT1GemmCudaRaw, PuliT1GemmError, compile, cuda,
};
use crate::puli_t1_host::{PULI_T1_BLOCK_SIZE, f16_bits_to_f32, repack_puli_t1_blocks};

/// Threads per CTA of every pass here: one attention head, or a quarter
/// element-group of a 512-wide Hadamard chunk.
const WIDTH: usize = 128;
/// The post-attention and post-FFN norms' epsilon (the CPU forward's).
const POST_NORM_EPS: f32 = 1e-8;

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
    __shared__ float qs[512];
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
    // This token's own score: its K row may not have reached the cache yet.
    const float own = puli_group_sum(q * puli_t1_f16(k16), scratch) * scale;
    float top = own;
    for (int s = t; s < n; s += PULI_WIDTH) {
        if (s == slot) continue;
        const unsigned int* key = (const unsigned int*)(cache_k + (size_t)s * stride + off);
        float dot = 0.0f;
        for (int i = 0; i < PULI_WIDTH / 2; ++i) {
            const unsigned int pair = key[i];
            dot = fmaf(qs[group + 2 * i], puli_t1_f16(pair), dot);
            dot = fmaf(qs[group + 2 * i + 1], puli_t1_f16(pair >> 16), dot);
        }
        dot *= scale;
        p[s] = dot;
        top = fmaxf(top, dot);
    }
    top = puli_group_max(top, scratch);
    const float own_e = expf(own - top);
    float sum = 0.0f;
    for (int s = t; s < n; s += PULI_WIDTH) {
        if (s == slot) continue;
        const float e = expf(p[s] - top);
        p[s] = e;
        sum += e;
    }
    sum = puli_group_sum(sum, scratch) + own_e;

    const unsigned short* val = cache_v + off + t;
    float acc = own_e * puli_t1_f16(v16);
    for (int s = 0; s < n; ++s) {
        if (s != slot) acc = fmaf(p[s], puli_t1_f16(val[(size_t)s * stride]), acc);
    }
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
"#;

type Result<T> = std::result::Result<T, PuliT1GemmError>;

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

/// Slots in a layer's job table, in launch order.
const WO: usize = 4;
const FFN_GATE: usize = 5;
const FFN_DOWN: usize = 7;
const JOBS_PER_LAYER: usize = 8;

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
    next_pos: usize,
}

/// The host half of the embedding: one Q4_1 row per token.
struct Embedding {
    blocks: Vec<BlockQ4_1>,
    sign: Vec<f32>,
    rope_freq: Vec<f32>,
    x: Vec<f32>,
    /// The device's `sums` for `x`: only the total of x^2 is set.
    sums: Vec<f32>,
    rope: Vec<f32>,
}

impl Embedding {
    /// Fill `x` with the token's normalized embedding: (row · H) ⊙ sign under
    /// the unweighted RMS norm.
    fn load(&mut self, token: usize, h0: f32, eps: f32) {
        let per_row = self.x.len() / 32;
        let row = &self.blocks[token * per_row..(token + 1) * per_row];
        for (out, block) in self.x.chunks_mut(32).zip(row) {
            let (d, m) = (f16_bits_to_f32(block.d), f16_bits_to_f32(block.m));
            for (j, &byte) in block.qs.iter().enumerate() {
                out[j] = d * f32::from(byte & 15) + m;
                out[j + 16] = d * f32::from(byte >> 4) + m;
            }
        }
        for chunk in self.x.chunks_mut(PULI_HADAMARD_N) {
            walsh_hadamard(chunk, h0);
        }
        let mut sum = 0f64;
        for (v, s) in self.x.iter_mut().zip(&self.sign) {
            *v *= s;
            sum += f64::from(*v) * f64::from(*v);
        }
        let inv = 1.0 / ((sum / self.x.len() as f64 + f64::from(eps)).sqrt() as f32);
        self.x.iter_mut().for_each(|v| *v *= inv);
        self.sums[3] = self
            .x
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum::<f64>() as f32;
    }

    fn load_rope(&mut self, pos: usize) {
        let half = self.rope.len() / 2;
        for (i, freq) in self.rope_freq.iter().enumerate() {
            let (sin, cos) = (pos as f32 * freq).sin_cos();
            self.rope[i] = cos;
            self.rope[half + i] = sin;
        }
    }
}

/// `x = H x` for the natural-order Walsh matrix whose entries are ±`h0`.
fn walsh_hadamard(x: &mut [f32], h0: f32) {
    let mut half = 1;
    while half < x.len() {
        for pair in x.chunks_mut(2 * half) {
            let (lo, hi) = pair.split_at_mut(half);
            for (a, b) in lo.iter_mut().zip(hi) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        half *= 2;
    }
    x.iter_mut().for_each(|v| *v *= h0);
}

/// The magnitude every entry of the file's Hadamard matrix shares, after
/// checking that its signs are the natural-order Walsh ones the fast
/// transform computes.
fn hadamard_magnitude(puli: &PuliWeights) -> Result<f32> {
    let h0 = puli.hadamard[0];
    let walsh = puli.hadamard.iter().enumerate().all(|(at, &h)| {
        let (i, j) = (at / PULI_HADAMARD_N, at % PULI_HADAMARD_N);
        h == if (i & j).count_ones() & 1 == 1 {
            -h0
        } else {
            h0
        }
    });
    match walsh && h0 > 0.0 {
        true => Ok(h0),
        false => Err(unsupported("puli.hadamard is not a scaled Walsh matrix")),
    }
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
        let puli = weights
            .puli
            .as_ref()
            .ok_or_else(|| unsupported("the file has no puli.hadamard"))?;
        let (n, q_dim, kv_dim, n_ff) =
            (params.n_embd, params.q_dim(), params.kv_dim(), params.n_ff);
        if params.head_dim != WIDTH
            || max_positions == 0
            || weights.layers.is_empty()
            || params.n_kv_head == 0
            || !params.n_head.is_multiple_of(params.n_kv_head)
            || [n, q_dim, n_ff].iter().any(|k| k % PULI_HADAMARD_N != 0)
        {
            return Err(unsupported(format!("shape {params:?}")));
        }
        let h0 = hadamard_magnitude(puli)?;
        let QuantMat::Q41 { blocks, .. } = &weights.tok_embd else {
            return Err(unsupported("token_embd is not Q4_1"));
        };

        let mut gemm = PuliT1GemmCudaRaw::new()?;
        let stream = gemm.stream.clone();
        let module = compile(
            &stream,
            &format!("{PULI_T1_GEMV_CUDA_SRC}{FORWARD_CUDA_SRC}"),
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
        let shapes = [
            (q_dim, n),
            (kv_dim, n),
            (kv_dim, n),
            (q_dim, n),
            (n, q_dim),
            (n_ff, n),
            (n_ff, n),
            (n, n_ff),
            (params.vocab_size, n),
        ];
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
            if (mat.rows(), mat.cols(), a.d.len()) != (rows, k, k)
                || !(a.ref_.is_empty() || a.ref_.len() == rows)
            {
                return Err(unsupported(format!(
                    "slot {slot}: {}x{} for {rows}x{k}",
                    mat.rows(),
                    mat.cols()
                )));
            }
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
                _ => return Err(unsupported("weight type (PULI_T1 and Q4_1 only)")),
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
            let p = &layer.puli;
            for (slot, (mat, a)) in [
                (&layer.attn_wq, &p.wq),
                (&layer.attn_wk, &p.wk),
                (&layer.attn_wv, &p.wv),
                (&layer.attn_gate, &p.gate),
                (&layer.attn_wo, &p.wo),
                (&layer.ffn_gate, &p.ffn_gate),
                (&layer.ffn_up, &p.ffn_up),
                (&layer.ffn_down, &p.ffn_down),
            ]
            .into_iter()
            .enumerate()
            {
                add(&mut gemm, mat, a, slot)?;
            }
            let capacity = match layer.is_swa {
                true => params.sliding_window.min(max_positions),
                false => max_positions,
            };
            let up = |v: &Vec<f32>, len: usize| match v.len() == len {
                true => stream.clone_htod(v).map_err(cuda),
                false => Err(unsupported(format!("norm width {} != {len}", v.len()))),
            };
            layers.push(LayerBuffers {
                attn_norm: up(&layer.attn_norm, n)?,
                attn_post_norm: up(&layer.attn_post_norm, n)?,
                ffn_norm: up(&layer.ffn_norm, n)?,
                ffn_post_norm: up(&layer.ffn_post_norm, n)?,
                q_norm: up(&layer.attn_q_norm, WIDTH)?,
                k_norm: up(&layer.attn_k_norm, WIDTH)?,
                cache_k: stream.alloc_zeros(capacity * kv_dim).map_err(cuda)?,
                cache_v: stream.alloc_zeros(capacity * kv_dim).map_err(cuda)?,
                capacity,
                rope: layer.is_swa,
            });
        }
        add(&mut gemm, &weights.output, &puli.output, JOBS_PER_LAYER)?;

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
            embedding: Embedding {
                blocks: blocks.clone(),
                sign: puli.tok_embd_d.clone(),
                rope_freq: RopeFreqTable::new(params.rope_theta_swa, WIDTH)
                    .as_slice()
                    .to_vec(),
                x: vec![0.0; n],
                sums: vec![0.0; 4 * n / WIDTH],
                rope: vec![0.0; WIDTH],
            },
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
            let first = il * JOBS_PER_LAYER;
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
        let head = self.layers.len() * JOBS_PER_LAYER;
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

    /// Run `token` at the next position and return the greedy next token.
    pub fn step(&mut self, token: usize) -> Result<usize> {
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

    /// The last step's logits (scaled and soft-capped).
    pub fn logits(&self) -> Result<Vec<f32>> {
        let stream = &self.gemm.stream;
        let logits = stream
            .clone_dtoh(&self.work[JOBS_PER_LAYER].dst)
            .map_err(cuda)?;
        stream.synchronize().map_err(cuda)?;
        Ok(logits)
    }

    /// Forget the sequence. Cache slots past the new position are never read.
    pub fn reset(&mut self) {
        self.next_pos = 0;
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

/// The device forward against the CPU one on a small random model.
#[cfg(test)]
mod device_tests {
    use super::*;
    use crate::puli_q4_1_host::synthetic_q4_1;
    use crate::puli_t1_host::TestRng;
    use riir_infer_core::quant::puli_t1::BlockPuliT1;
    use riir_infer_core::transformer::muse_glimmer::{
        LayerPuli, MuseGlimmerLayerWeights, MuseGlimmerScratch, build_forward_context,
        build_kv_cache, forward_muse_glimmer,
    };

    struct Fixture(TestRng);

    impl Fixture {
        fn uniform(&mut self, len: usize, lo: f32, hi: f32) -> Vec<f32> {
            (0..len)
                .map(|_| lo + (hi - lo) * (self.0.next_u32() % 4096) as f32 / 4096.0)
                .collect()
        }

        fn signs(&mut self, len: usize) -> Vec<f32> {
            let flip = |v: f32| if v < 0.5 { -1.0 } else { 1.0 };
            self.uniform(len, 0.0, 1.0).into_iter().map(flip).collect()
        }

        fn ternary(&mut self, rows: usize, cols: usize) -> (QuantMat, PuliAux) {
            let mut raw = Vec::new();
            for _ in 0..rows * cols / PULI_T1_BLOCK_SIZE {
                raw.extend((0..26).map(|i| self.0.next_qs_byte(i)));
                raw.extend([0, 8].map(|s| (self.0.next_u32() >> s) as u8));
                raw.push(100 + (self.0.next_u32() % 40) as u8);
            }
            let blocks = bytemuck::pod_collect_to_vec::<u8, BlockPuliT1>(&raw);
            let aux = PuliAux {
                d: self.signs(cols),
                ref_: self.uniform(rows, 0.02, 0.08),
            };
            (QuantMat::PuliT1 { rows, cols, blocks }, aux)
        }

        fn q4_1(&mut self, rows: usize, cols: usize) -> (QuantMat, PuliAux) {
            let raw = synthetic_q4_1(&mut self.0, rows * cols / 32);
            let blocks = bytemuck::pod_collect_to_vec::<u8, BlockQ4_1>(&raw);
            let aux = PuliAux {
                d: self.signs(cols),
                ref_: Vec::new(),
            };
            (QuantMat::Q41 { rows, cols, blocks }, aux)
        }

        fn model(&mut self, p: &MuseGlimmerParams) -> MuseGlimmerTransformerWeights {
            let (n, q, kv) = (p.n_embd, p.q_dim(), p.kv_dim());
            let layers = (0..p.n_layer)
                .map(|il| {
                    let (attn_wq, wq) = self.ternary(q, n);
                    let (attn_wk, wk) = self.q4_1(kv, n);
                    let (attn_wv, wv) = self.q4_1(kv, n);
                    let (attn_wo, wo) = self.ternary(n, q);
                    let (attn_gate, gate) = self.ternary(q, n);
                    let (ffn_gate, gate_aux) = self.ternary(p.n_ff, n);
                    let (ffn_up, up_aux) = self.ternary(p.n_ff, n);
                    let (ffn_down, down_aux) = self.ternary(n, p.n_ff);
                    let mut norm = |len| self.uniform(len, 0.5, 1.5);
                    MuseGlimmerLayerWeights {
                        attn_norm: norm(n),
                        attn_post_norm: norm(n),
                        attn_q_norm: norm(p.head_dim),
                        attn_k_norm: norm(p.head_dim),
                        ffn_norm: norm(n),
                        ffn_post_norm: norm(n),
                        attn_wq,
                        attn_wk,
                        attn_wv,
                        attn_wo,
                        attn_gate,
                        ffn_gate,
                        ffn_up,
                        ffn_down,
                        is_swa: p.is_swa(il),
                        puli: LayerPuli {
                            wq,
                            wk,
                            wv,
                            wo,
                            gate,
                            ffn_gate: gate_aux,
                            ffn_up: up_aux,
                            ffn_down: down_aux,
                        },
                    }
                })
                .collect();
            let (tok_embd, embd_aux) = self.q4_1(p.vocab_size, n);
            let (output, output_aux) = self.q4_1(p.vocab_size, n);
            let h0 = 0.044_189_453; // 1 / sqrt(512) as f16
            let mut hadamard = vec![0.0; PULI_HADAMARD_N * PULI_HADAMARD_N];
            for (i, row) in hadamard.chunks_mut(PULI_HADAMARD_N).enumerate() {
                row[i] = 1.0;
                walsh_hadamard(row, h0);
            }
            MuseGlimmerTransformerWeights {
                tok_embd,
                output_norm: self.uniform(n, 0.5, 1.5),
                output,
                layers,
                puli: Some(PuliWeights {
                    hadamard,
                    tok_embd_d: embd_aux.d,
                    output: output_aux,
                }),
            }
        }
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let dot = |x: &[f32], y: &[f32]| -> f64 {
            x.iter()
                .zip(y)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum()
        };
        dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
    }

    fn params() -> MuseGlimmerParams {
        MuseGlimmerParams {
            n_layer: 4,
            n_embd: 1024,
            n_head: 8,
            n_kv_head: 2,
            head_dim: WIDTH,
            n_ff: 1536,
            vocab_size: 700,
            sliding_window: 6,
            swa_pattern: 4,
            rms_eps: 1e-5,
            logit_scale: 0.196,
            softcap: 20.0,
            rope_theta_swa: 500_000.0,
        }
    }

    /// Past the sliding window (the ring wraps), through RoPE and full
    /// layers, then again from position 0 for the same bits.
    #[test]
    fn puli_forward_device_follows_the_cpu_forward() {
        let p = params();
        let steps = 20;
        let weights = Fixture(TestRng::new(0x1375_1000)).model(&p);
        let mut gpu = PuliForwardCuda::new(&p, &weights, steps).expect("load");
        let mut ctx = build_forward_context(&p, steps);
        let mut cache = build_kv_cache(&p, steps);
        let mut scratch = MuseGlimmerScratch::new(&p, steps);
        let tokens: Vec<usize> = (0..steps).map(|i| (i * 211 + 5) % p.vocab_size).collect();
        let mut first = Vec::new();
        for (pos, &token) in tokens.iter().enumerate() {
            let next = gpu.step(token).expect("step");
            let got = gpu.logits().expect("logits");
            let want =
                forward_muse_glimmer(&mut ctx, &weights, &p, &mut cache, &mut scratch, token, pos);
            let cos = cosine(&got, want);
            println!("position {pos}: cosine {cos:.6}");
            assert!(cos > 0.995, "position {pos}: cosine {cos}");
            let top = got.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert_eq!(Some(next), got.iter().position(|&v| v == top));
            first.push(got);
        }
        assert!(gpu.step(0).is_err(), "past max_positions");
        gpu.reset();
        for (&token, want) in tokens.iter().zip(&first) {
            gpu.step(token).expect("step");
            let got = gpu.logits().expect("logits");
            assert!(
                got.iter()
                    .zip(want)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }

    #[test]
    fn puli_forward_refuses_what_it_cannot_run() {
        let p = params();
        let mut weights = Fixture(TestRng::new(0x1375_1001)).model(&p);
        assert!(PuliForwardCuda::new(&p, &weights, 0).is_err());
        if let Some(puli) = &mut weights.puli {
            puli.hadamard[513] *= -1.0;
        }
        assert!(PuliForwardCuda::new(&p, &weights, 4).is_err(), "not Walsh");
        weights.puli = None;
        assert!(PuliForwardCuda::new(&p, &weights, 4).is_err());
    }
}
