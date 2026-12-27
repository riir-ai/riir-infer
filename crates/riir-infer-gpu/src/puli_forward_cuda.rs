//! Issue 1375 T1 — the muse_glimmer (Loyal Puli) decode forward on CUDA.
//!
//! One token is one replayed CUDA graph: fourteen launches per layer, then
//! the head and a greedy argmax. The weight reads are the
//! [`puli_t1_cuda_raw`](crate::puli_t1_cuda_raw) kernels; everything between
//! them is fused into the launch that needs it (norm, signs, Hadamard and
//! activation quantization are one pass; so are the SwiGLU fold and the
//! `ffn_down` input).
//!
//! Decode only: one token per call, no batched prefill. K/V are stored as
//! f16 (llama.cpp's default). Reductions are fixed-shape sums over CTAs, so a
//! token is bit-reproducible on one device; against the CPU forward it is
//! close, not equal (the CPU multiplies by f32 activations and stores f32
//! K/V by default).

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
/// whose job table and split-K fold they share. All run 128 threads per CTA.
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

// Sum / max of one value per thread over the CTA, the same on every thread.
__device__ __forceinline__ float puli_cta_sum(float v, float* scratch)
{
    for (int s = 16; s > 0; s >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, s);
    if ((threadIdx.x & 31) == 0) scratch[threadIdx.x >> 5] = v;
    __syncthreads();
    v = scratch[0] + scratch[1] + scratch[2] + scratch[3];
    __syncthreads();
    return v;
}

__device__ __forceinline__ float puli_cta_max(float v, float* scratch)
{
    for (int s = 16; s > 0; s >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, s));
    if ((threadIdx.x & 31) == 0) scratch[threadIdx.x >> 5] = v;
    __syncthreads();
    v = fmaxf(fmaxf(scratch[0], scratch[1]), fmaxf(scratch[2], scratch[3]));
    __syncthreads();
    return v;
}

// Mean square of an n-wide vector from its per-CTA sums of squares.
__device__ __forceinline__ float puli_mean_sq(const float* ss, const int n)
{
    float sum = 0.0f;
    for (int i = 0; i < n / PULI_WIDTH; ++i) sum += ss[i];
    return sum / (float)n;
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

// The input of each job's matrix: v = H (sign * src) per 512-chunk, then the
// Q8 activations. src is, by the first non-null pointer:
//   glu:  silu(fold(glu[0])) * fold(glu[1])
//   ss:   x under the RMS norm (gamma, eps), ss = x's per-CTA square sums
//   else: x
// h0 is the magnitude of every Hadamard entry in the file.
extern "C" __global__ void puli_act(
    const puli_t1_job* jobs, const int count,
    const puli_t1_job* glu, const float* x, const float* ss, const float* gamma,
    const float eps, const float h0)
{
    __shared__ float v[512];
    __shared__ float peak[PULI_WIDTH];
    __shared__ int sums[PULI_WIDTH];
    PULI_T1_PICK(job, cta, it->nblk / 4)
    const int t = threadIdx.x;
    const int base = cta * 512;

    puli_t1_job gate, up;
    if (glu) { gate = glu[0]; up = glu[1]; }
    const float inv = (!glu && ss) ? 1.0f / sqrtf(puli_mean_sq(ss, job.nblk * 128) + eps) : 1.0f;
    for (int i = t; i < 512; i += PULI_WIDTH) {
        const int at = base + i;
        float s;
        if (glu) {
            const float g = puli_fold_row(gate, at);
            s = g * puli_sigmoid(g) * puli_fold_row(up, at);
        } else {
            s = ss ? x[at] * (inv * gamma[at]) : x[at];
        }
        v[i] = s * job.sign[at];
    }

    // Walsh-Hadamard in natural order: H[i][j] = h0 * (-1)^popcount(i & j).
    for (int s = 0; s < 9; ++s) {
        __syncthreads();
        for (int b = t; b < 256; b += PULI_WIDTH) {
            const int lo = ((b >> s) << (s + 1)) | (b & ((1 << s) - 1));
            const int hi = lo | (1 << s);
            const float a = v[lo], c = v[hi];
            v[lo] = a + c;
            v[hi] = a - c;
        }
    }
    __syncthreads();

    // Quantize: eight threads per 32-window, one 4-element word each. Same
    // arithmetic as puli_t1_quantize.
    float e[4];
    float m = 0.0f;
    for (int i = 0; i < 4; ++i) {
        e[i] = v[t * 4 + i] * h0;
        m = fmaxf(m, fabsf(e[i]));
    }
    peak[t] = m;
    __syncthreads();
    m = 0.0f;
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
    __syncthreads();
    if ((t & 3) == 0) {
        job.ssum[(base / 4 + t) / 4] = (short)(sums[t] + sums[t + 1] + sums[t + 2] + sums[t + 3]);
    }
}

// Folds the attention weight reads (jobs q, k, v, gate). CTAs, in order: one
// per q head (QK norm, RoPE, into q.dst), one per K/V head (the same for K,
// both stored as f16 at the token's cache slot), then the sigmoid gate.
extern "C" __global__ void puli_attn_fold(
    const puli_t1_job* jobs, const float* q_norm, const float* k_norm,
    const float* rope, const int* pos,
    unsigned short* cache_k, unsigned short* cache_v,
    const int heads, const int kv_heads, const int capacity, const float eps)
{
    __shared__ float v[PULI_WIDTH];
    __shared__ float scratch[4];
    const int t = threadIdx.x;
    int head = blockIdx.x;
    if (head >= heads + kv_heads) {
        const puli_t1_job gate = jobs[3];
        const int row = (head - heads - kv_heads) * PULI_WIDTH + t;
        if (row < gate.M) gate.dst[row] = puli_sigmoid(puli_fold_row(gate, row));
        return;
    }
    const bool is_kv = head >= heads;
    if (is_kv) head -= heads;
    const int row = head * PULI_WIDTH + t;
    const float raw = puli_fold_row(is_kv ? jobs[1] : jobs[0], row);
    const float inv = 1.0f / sqrtf(puli_cta_sum(raw * raw, scratch) / (float)PULI_WIDTH + eps);
    float y = raw * (inv * (is_kv ? k_norm : q_norm)[t]);
    if (rope) { // consecutive pairs; cos then sin, one per pair
        v[t] = y;
        __syncthreads();
        const float c = rope[t >> 1], s = rope[(PULI_WIDTH >> 1) + (t >> 1)];
        y = (t & 1) ? v[t - 1] * s + v[t] * c : v[t] * c - v[t + 1] * s;
    }
    if (!is_kv) {
        jobs[0].dst[row] = y;
        return;
    }
    const size_t slot = (size_t)(*pos % capacity) * (size_t)(kv_heads * PULI_WIDTH) + (size_t)row;
    cache_k[slot] = puli_to_f16(y);
    cache_v[slot] = puli_to_f16(puli_fold_row(jobs[2], row));
}

// One head per CTA over the filled cache slots (a full ring holds exactly
// the sliding window, and attention does not depend on slot order):
// out = softmax(q K^T / sqrt(128)) V * gate.
extern "C" __global__ void puli_attention(
    const float* q, const float* gate,
    const unsigned short* cache_k, const unsigned short* cache_v,
    const int* pos, float* scores, float* out,
    const int heads, const int kv_heads, const int capacity)
{
    __shared__ float qs[PULI_WIDTH];
    __shared__ float scratch[4];
    const int t = threadIdx.x;
    const int head = blockIdx.x;
    const int n = min(*pos + 1, capacity);
    const size_t stride = (size_t)(kv_heads * PULI_WIDTH);
    const size_t off = (size_t)(head * kv_heads / heads) * PULI_WIDTH;
    float* p = scores + (size_t)head * (size_t)capacity;
    qs[t] = q[head * PULI_WIDTH + t];
    __syncthreads();

    float top = -PULI_INF;
    for (int s = t; s < n; s += PULI_WIDTH) {
        const unsigned int* k = (const unsigned int*)(cache_k + (size_t)s * stride + off);
        float dot = 0.0f;
        for (int i = 0; i < PULI_WIDTH / 2; ++i) {
            const unsigned int pair = k[i];
            dot = fmaf(qs[2 * i], puli_t1_f16(pair), dot);
            dot = fmaf(qs[2 * i + 1], puli_t1_f16(pair >> 16), dot);
        }
        dot *= 0.08838834764831845f; // 1 / sqrt(128)
        p[s] = dot;
        top = fmaxf(top, dot);
    }
    top = puli_cta_max(top, scratch);
    float sum = 0.0f;
    for (int s = t; s < n; s += PULI_WIDTH) {
        const float e = expf(p[s] - top);
        p[s] = e;
        sum += e;
    }
    sum = puli_cta_sum(sum, scratch);

    const unsigned short* val = cache_v + off + t;
    float acc = 0.0f;
    for (int s = 0; s < n; ++s) acc = fmaf(p[s], puli_t1_f16(val[(size_t)s * stride]), acc);
    const int at = head * PULI_WIDTH + t;
    out[at] = acc / sum * gate[at];
}

// Folds one weight read into dst, with its per-CTA square sums.
extern "C" __global__ void puli_fold_sq(const puli_t1_job* job, float* ss)
{
    __shared__ float scratch[4];
    const int row = blockIdx.x * PULI_WIDTH + threadIdx.x;
    const float y = puli_fold_row(*job, row);
    job->dst[row] = y;
    const float sum = puli_cta_sum(y * y, scratch);
    if (threadIdx.x == 0) ss[blockIdx.x] = sum;
}

// The block's exit: y under the plain RMS norm, then the gamma one (whose
// mean square follows from the first), added to the residual stream x. The
// new x's square sums feed the next block's norm.
extern "C" __global__ void puli_residual(
    const float* y, const float* y_ss, const float* gamma,
    float* x, float* x_ss, const int n, const float eps)
{
    __shared__ float scratch[4];
    const int i = blockIdx.x * PULI_WIDTH + threadIdx.x;
    const float ms = puli_mean_sq(y_ss, n);
    const float inv = 1.0f / sqrtf(ms + eps);
    const float inv2 = 1.0f / sqrtf(ms * inv * inv + eps);
    const float r = x[i] + y[i] * inv * (inv2 * gamma[i]);
    x[i] = r;
    const float sum = puli_cta_sum(r * r, scratch);
    if (threadIdx.x == 0) x_ss[blockIdx.x] = sum;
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
    const float top = puli_cta_max(y, scratch);
    // The lowest index holding the maximum (negated, so max finds it).
    const float at = puli_cta_max(y == top ? -(float)threadIdx.x : -PULI_INF, scratch);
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
const Q: usize = 0;
const WO: usize = 4;
const FFN_GATE: usize = 5;
const FFN_DOWN: usize = 7;
const JOBS_PER_LAYER: usize = 8;

struct Passes {
    act: CudaFunction,
    partial: CudaFunction,
    attn_fold: CudaFunction,
    attention: CudaFunction,
    fold_sq: CudaFunction,
    residual: CudaFunction,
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
    x: CudaSlice<f32>,
    x_ss: CudaSlice<f32>,
    y_ss: CudaSlice<f32>,
    attn_out: CudaSlice<f32>,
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
    x_ss: Vec<f32>,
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
        self.x_ss.fill(0.0);
        self.x_ss[0] = self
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
            act: load("puli_act")?,
            partial: load("puli_t1_gemv_partial")?,
            attn_fold: load("puli_attn_fold")?,
            attention: load("puli_attention")?,
            fold_sq: load("puli_fold_sq")?,
            residual: load("puli_residual")?,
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
            x: zeros(n)?,
            x_ss: zeros(n / WIDTH)?,
            y_ss: zeros(n / WIDTH)?,
            attn_out: zeros(q_dim)?,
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
                x_ss: vec![0.0; n / WIDTH],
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
        for (il, layer) in self.layers.iter().enumerate() {
            let first = il * JOBS_PER_LAYER;
            self.act(first + Q..first + WO, Source::Normed(&layer.attn_norm))?;
            self.partial(first + Q..first + WO)?;
            self.attention(first, layer)?;
            self.act(first + WO..first + WO + 1, Source::Plain(&self.attn_out))?;
            self.block_exit(first + WO, &layer.attn_post_norm)?;
            self.act(
                first + FFN_GATE..first + FFN_DOWN,
                Source::Normed(&layer.ffn_norm),
            )?;
            self.partial(first + FFN_GATE..first + FFN_DOWN)?;
            self.act(
                first + FFN_DOWN..first + FFN_DOWN + 1,
                Source::Glu(first + FFN_GATE),
            )?;
            self.block_exit(first + FFN_DOWN, &layer.ffn_post_norm)?;
        }
        let head = self.layers.len() * JOBS_PER_LAYER;
        self.act(head..head + 1, Source::Normed(&self.output_norm))?;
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

    fn act(&self, span: std::ops::Range<usize>, source: Source<'_>) -> Result<()> {
        let null = 0u64;
        let count = span.len() as i32;
        let ctas = self.table[span.clone()]
            .iter()
            .map(|j| j.nblk as usize / 4)
            .sum();
        let jobs = self.jobs.slice(span);
        let glu;
        let mut b = self.gemm.stream.launch_builder(&self.passes.act);
        b.arg(&jobs).arg(&count);
        match source {
            Source::Glu(gate) => {
                glu = self.jobs.slice(gate..gate + 2);
                b.arg(&glu).arg(&null).arg(&null).arg(&null);
            }
            Source::Normed(gamma) => {
                b.arg(&null).arg(&self.x).arg(&self.x_ss).arg(gamma);
            }
            Source::Plain(x) => {
                b.arg(&null).arg(x).arg(&null).arg(&null);
            }
        }
        b.arg(&self.params.rms_eps).arg(&self.h0);
        // SAFETY: matches puli_act; every job's K is a multiple of 512
        // (checked in `new`) and the source holds K values.
        unsafe { self.launch(Kind::Act, &mut b, grid(ctas, WIDTH)) }?;
        Ok(())
    }

    fn partial(&self, span: std::ops::Range<usize>) -> Result<()> {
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
        let jobs = self.jobs.slice(first..first + WO);
        let mut b = self.gemm.stream.launch_builder(&self.passes.attn_fold);
        b.arg(&jobs).arg(&layer.q_norm).arg(&layer.k_norm);
        match layer.rope {
            true => b.arg(&self.rope),
            false => b.arg(&null),
        };
        b.arg(&self.pos)
            .arg(&layer.cache_k)
            .arg(&layer.cache_v)
            .arg(&heads)
            .arg(&kv_heads)
            .arg(&capacity)
            .arg(&p.rms_eps);
        // SAFETY: matches puli_attn_fold: one CTA per q head, per K/V head and
        // per 128 gate rows; the caches hold `capacity` slots.
        unsafe {
            self.launch(
                Kind::AttnFold,
                &mut b,
                grid(2 * p.n_head + p.n_kv_head, WIDTH),
            )
        }?;

        let (q, gate) = (&self.work[Q].dst, &self.work[WO - 1].dst);
        let mut b = self.gemm.stream.launch_builder(&self.passes.attention);
        b.arg(q)
            .arg(gate)
            .arg(&layer.cache_k)
            .arg(&layer.cache_v)
            .arg(&self.pos)
            .arg(&self.scores)
            .arg(&self.attn_out)
            .arg(&heads)
            .arg(&kv_heads)
            .arg(&capacity);
        // SAFETY: matches puli_attention: one CTA per head; `scores` holds
        // `max_positions >= capacity` per head.
        unsafe { self.launch(Kind::Attention, &mut b, grid(p.n_head, WIDTH)) }?;
        Ok(())
    }

    /// The weight read of `job`, its fold, and the post-norm residual add.
    fn block_exit(&self, job: usize, gamma: &CudaSlice<f32>) -> Result<()> {
        self.partial(job..job + 1)?;
        let ctas = self.params.n_embd / WIDTH;
        let n = self.params.n_embd as i32;
        let view = self.jobs.slice(job..job + 1);
        let mut b = self.gemm.stream.launch_builder(&self.passes.fold_sq);
        b.arg(&view).arg(&self.y_ss);
        // SAFETY: matches puli_fold_sq; the job has n_embd rows.
        unsafe { self.launch(Kind::FoldSq, &mut b, grid(ctas, WIDTH)) }?;
        let y = &self.work[job % JOBS_PER_LAYER].dst;
        let mut b = self.gemm.stream.launch_builder(&self.passes.residual);
        b.arg(y)
            .arg(&self.y_ss)
            .arg(gamma)
            .arg(&self.x)
            .arg(&self.x_ss)
            .arg(&n)
            .arg(&POST_NORM_EPS);
        // SAFETY: matches puli_residual; every vector holds n_embd values.
        unsafe { self.launch(Kind::Residual, &mut b, grid(ctas, WIDTH)) }?;
        Ok(())
    }

    /// Upload what the token graph reads: the embedding, its RoPE row and the
    /// position.
    fn load_inputs(&mut self, token: usize) -> Result<()> {
        self.embedding.load(token, self.h0, self.params.rms_eps);
        self.embedding.load_rope(self.next_pos);
        let stream = &self.gemm.stream;
        stream
            .memcpy_htod(&self.embedding.x, &mut self.x)
            .map_err(cuda)?;
        stream
            .memcpy_htod(&self.embedding.x_ss, &mut self.x_ss)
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
    Act,
    Partial,
    AttnFold,
    Attention,
    FoldSq,
    Residual,
    Head,
}

impl Kind {
    const ALL: [Self; 7] = [
        Self::Act,
        Self::Partial,
        Self::AttnFold,
        Self::Attention,
        Self::FoldSq,
        Self::Residual,
        Self::Head,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Act => "act",
            Self::Partial => "partial",
            Self::AttnFold => "attn fold",
            Self::Attention => "attention",
            Self::FoldSq => "fold + squares",
            Self::Residual => "residual",
            Self::Head => "logits + argmax",
        }
    }
}

/// Where a pass's activations come from.
enum Source<'a> {
    /// The residual stream under this gamma norm.
    Normed(&'a CudaSlice<f32>),
    Plain(&'a CudaSlice<f32>),
    /// SwiGLU over the finished reads of jobs (n, n + 1).
    Glu(usize),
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
