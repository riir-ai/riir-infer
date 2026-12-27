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

    #[test]
    fn puli_forward_device_follows_the_cpu_forward() {
        crate::puli_forward_host::gate::follows_the_cpu(PuliForwardCuda::new);
    }
}
