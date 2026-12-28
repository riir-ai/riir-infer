// Plan 627 — weight-absorbed MLA single-token decode attention (one layer).
//
// Per head h, over a latent KV cache of `seq` rows:
//   q_abs  = W_UK[h]^T · q_c[h]                      (d_c)
//   s_j    = (q_abs · c_j + q_r[h] · k_r_j) · scale  (j < seq)
//   w      = softmax(s)                              (max-subtracted)
//   lat    = Σ_j w_j · c_j                            (d_c)
//   out[h] = W_UV[h] · lat                            (v_h)
// The CPU reference is katgpt-attn `mla_forward_token_absorbed`, step 6.
//
// Two routes:
// - `mla_decode_absorbed`: one threadgroup per head over the whole cache.
// - split-K (flash-decoding) for long caches: `mla_decode_absorbed_split`
//   runs one threadgroup per (head, key range) and writes that range's max,
//   exp-sum and unnormalized latent sum; `mla_decode_combine` rescales the
//   partials to the global max, normalizes, and applies W_UV.
// All arithmetic is f32 with fused multiply-adds.

#include <metal_stdlib>
using namespace metal;

#define THREADS 512
#define SIMD_WIDTH 32
#define N_SIMD (THREADS / SIMD_WIDTH)
#define MAX_LATENT 1024
#define MAX_ROPE 128

struct MlaDecodeParams {
    uint n_heads;
    uint head_dim;
    uint latent_dim;
    uint rope_dim;
    uint value_dim;
    uint seq_len;
    float scale;
    // Split-K only: keys per split and the split count.
    uint split_len;
    uint n_splits;
};

// q_abs = W_UK[h]^T · q_c[h] and the head's rope query, staged in
// threadgroup memory. Ends with a threadgroup barrier.
static inline void stage_queries(
    device const float* q_content, device const float* q_rope,
    device const float* w_uk, constant MlaDecodeParams& p, uint head, uint tid,
    threadgroup float* q_abs, threadgroup float* q_r)
{
    device const float* qc = q_content + (ulong)head * p.head_dim;
    device const float* wuk = w_uk + (ulong)head * p.head_dim * p.latent_dim;
    for (uint d = tid; d < p.latent_dim; d += THREADS) {
        float acc = 0.0f;
        for (uint i = 0; i < p.head_dim; ++i) {
            acc = fma(wuk[(ulong)i * p.latent_dim + d], qc[i], acc);
        }
        q_abs[d] = acc;
    }
    for (uint r = tid; r < p.rope_dim; r += THREADS) {
        q_r[r] = q_rope[(ulong)head * p.rope_dim + r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Scores keys [begin, end) into head_scores[j] (one simdgroup per key) and
// returns the range's max, reduced across the threadgroup.
static inline float score_range(
    device const float* latent_cache, device const float* rope_cache,
    device float* head_scores, constant MlaDecodeParams& p, uint begin, uint end,
    uint lane, uint sg, threadgroup const float* q_abs,
    threadgroup const float* q_r, threadgroup float* reduce)
{
    float local_max = -INFINITY;
    for (uint j = begin + sg; j < end; j += N_SIMD) {
        device const float* c = latent_cache + (ulong)j * p.latent_dim;
        float part = 0.0f;
        for (uint d = lane; d < p.latent_dim; d += SIMD_WIDTH) {
            part = fma(q_abs[d], c[d], part);
        }
        device const float* kr = rope_cache + (ulong)j * p.rope_dim;
        for (uint r = lane; r < p.rope_dim; r += SIMD_WIDTH) {
            part = fma(q_r[r], kr[r], part);
        }
        const float s = simd_sum(part) * p.scale;
        if (lane == 0) {
            head_scores[j] = s;
        }
        local_max = max(local_max, s);
    }
    if (lane == 0) {
        reduce[sg] = local_max;
    }
    // Scores were written to device memory by lane 0 of each simdgroup and
    // are read by every thread afterwards.
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    float range_max = -INFINITY;
    for (uint k = 0; k < N_SIMD; ++k) {
        range_max = max(range_max, reduce[k]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return range_max;
}

// Replaces head_scores[j] by exp(s_j − range_max) over [begin, end) and
// returns their sum, reduced across the threadgroup.
static inline float exponentiate_range(
    device float* head_scores, uint begin, uint end, float range_max, uint tid,
    uint lane, uint sg, threadgroup float* reduce)
{
    float local_sum = 0.0f;
    for (uint j = begin + tid; j < end; j += THREADS) {
        const float e = exp(head_scores[j] - range_max);
        head_scores[j] = e;
        local_sum += e;
    }
    local_sum = simd_sum(local_sum);
    if (lane == 0) {
        reduce[sg] = local_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    float total = 0.0f;
    for (uint k = 0; k < N_SIMD; ++k) {
        total += reduce[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// out[h][v] = W_UV[h][v] · lat, one simdgroup per output row.
static inline void project_values(
    device const float* w_uv, device float* out, constant MlaDecodeParams& p,
    uint head, uint lane, uint sg, threadgroup const float* lat)
{
    device const float* wuv = w_uv + (ulong)head * p.value_dim * p.latent_dim;
    for (uint v = sg; v < p.value_dim; v += N_SIMD) {
        device const float* row = wuv + (ulong)v * p.latent_dim;
        float part = 0.0f;
        for (uint d = lane; d < p.latent_dim; d += SIMD_WIDTH) {
            part = fma(row[d], lat[d], part);
        }
        const float o = simd_sum(part);
        if (lane == 0) {
            out[(ulong)head * p.value_dim + v] = o;
        }
    }
}

kernel void mla_decode_absorbed(
    device const float* q_content    [[buffer(0)]],  // [n_heads][head_dim]
    device const float* q_rope       [[buffer(1)]],  // [n_heads][rope_dim]
    device const float* w_uk         [[buffer(2)]],  // [n_heads][head_dim][latent_dim]
    device const float* w_uv         [[buffer(3)]],  // [n_heads][value_dim][latent_dim]
    device const float* latent_cache [[buffer(4)]],  // [seq_len][latent_dim]
    device const float* rope_cache   [[buffer(5)]],  // [seq_len][rope_dim]
    device float* scores             [[buffer(6)]],  // [n_heads][seq_len] scratch
    device float* out                [[buffer(7)]],  // [n_heads][value_dim]
    constant MlaDecodeParams& p      [[buffer(8)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float q_abs[MAX_LATENT];
    threadgroup float lat[MAX_LATENT];
    threadgroup float q_r[MAX_ROPE];
    threadgroup float reduce[N_SIMD];

    stage_queries(q_content, q_rope, w_uk, p, head, tid, q_abs, q_r);
    device float* head_scores = scores + (ulong)head * p.seq_len;
    const float max_score = score_range(latent_cache, rope_cache, head_scores, p, 0,
                                        p.seq_len, lane, sg, q_abs, q_r, reduce);
    const float total = exponentiate_range(head_scores, 0, p.seq_len, max_score, tid,
                                           lane, sg, reduce);
    const float inv_total = 1.0f / total;
    for (uint d = tid; d < p.latent_dim; d += THREADS) {
        float acc = 0.0f;
        for (uint j = 0; j < p.seq_len; ++j) {
            acc = fma(head_scores[j], latent_cache[(ulong)j * p.latent_dim + d], acc);
        }
        lat[d] = acc * inv_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    project_values(w_uv, out, p, head, lane, sg, lat);
}

// Split-K pass 1: grid (n_heads, n_splits). Writes, for keys
// [split * split_len, min(seq_len, (split + 1) * split_len)):
//   partial_max[h][s], partial_sum[h][s] = Σ exp(s_j − max),
//   partial_latent[h][s][d] = Σ exp(s_j − max) · c_j[d].
kernel void mla_decode_absorbed_split(
    device const float* q_content    [[buffer(0)]],
    device const float* q_rope       [[buffer(1)]],
    device const float* w_uk         [[buffer(2)]],
    device const float* latent_cache [[buffer(4)]],
    device const float* rope_cache   [[buffer(5)]],
    device float* scores             [[buffer(6)]],  // [n_heads][seq_len] scratch
    constant MlaDecodeParams& p      [[buffer(8)]],
    device float* partial_max        [[buffer(9)]],  // [n_heads][n_splits]
    device float* partial_sum        [[buffer(10)]], // [n_heads][n_splits]
    device float* partial_latent     [[buffer(11)]], // [n_heads][n_splits][latent_dim]
    uint2 group [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float q_abs[MAX_LATENT];
    threadgroup float q_r[MAX_ROPE];
    threadgroup float reduce[N_SIMD];

    const uint head = group.x;
    const uint split = group.y;
    const uint begin = split * p.split_len;
    const uint end = min(p.seq_len, begin + p.split_len);
    const ulong slot = (ulong)head * p.n_splits + split;

    stage_queries(q_content, q_rope, w_uk, p, head, tid, q_abs, q_r);
    device float* head_scores = scores + (ulong)head * p.seq_len;
    const float range_max = score_range(latent_cache, rope_cache, head_scores, p, begin,
                                        end, lane, sg, q_abs, q_r, reduce);
    const float range_sum = exponentiate_range(head_scores, begin, end, range_max, tid,
                                               lane, sg, reduce);
    device float* lat = partial_latent + slot * p.latent_dim;
    for (uint d = tid; d < p.latent_dim; d += THREADS) {
        float acc = 0.0f;
        for (uint j = begin; j < end; ++j) {
            acc = fma(head_scores[j], latent_cache[(ulong)j * p.latent_dim + d], acc);
        }
        lat[d] = acc;
    }
    if (tid == 0) {
        partial_max[slot] = range_max;
        partial_sum[slot] = range_sum;
    }
}

// Split-K pass 2: grid n_heads. Rescales each split by exp(max_s − M),
// normalizes by the rescaled exp-sum, and applies W_UV.
kernel void mla_decode_combine(
    device const float* w_uv           [[buffer(3)]],
    device float* out                  [[buffer(7)]],
    constant MlaDecodeParams& p        [[buffer(8)]],
    device const float* partial_max    [[buffer(9)]],
    device const float* partial_sum    [[buffer(10)]],
    device const float* partial_latent [[buffer(11)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float lat[MAX_LATENT];

    device const float* head_max = partial_max + (ulong)head * p.n_splits;
    device const float* head_sum = partial_sum + (ulong)head * p.n_splits;
    device const float* head_latent = partial_latent + (ulong)head * p.n_splits * p.latent_dim;

    float global_max = -INFINITY;
    for (uint s = 0; s < p.n_splits; ++s) {
        global_max = max(global_max, head_max[s]);
    }
    float total = 0.0f;
    for (uint s = 0; s < p.n_splits; ++s) {
        total = fma(exp(head_max[s] - global_max), head_sum[s], total);
    }
    const float inv_total = 1.0f / total;
    for (uint d = tid; d < p.latent_dim; d += THREADS) {
        float acc = 0.0f;
        for (uint s = 0; s < p.n_splits; ++s) {
            acc = fma(exp(head_max[s] - global_max),
                      head_latent[(ulong)s * p.latent_dim + d], acc);
        }
        lat[d] = acc * inv_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    project_values(w_uv, out, p, head, lane, sg, lat);
}
