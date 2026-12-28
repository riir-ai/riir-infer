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
// Three passes (Bench 1391: a per-head layout re-reads the shared latent
// cache 2 × n_heads times per step):
// 1. `mla_absorb_query`: q_abs for every head, once per step.
// 2. `mla_decode_partials`: grid (n_heads / HEAD_GROUP, n_splits). One
//    threadgroup scores a key range for HEAD_GROUP heads at once, so each
//    latent row is read once per head group, and writes per (head, split)
//    the range max, exp-sum and unnormalized latent sum.
// 3. `mla_decode_combine`: rescales the partials to the global max,
//    normalizes, and applies W_UV.
// All arithmetic is f32 with fused multiply-adds.

#include <metal_stdlib>
using namespace metal;

// The cache element (Issue 1384): the host prepends `#define CACHE_T half`
// for an f16 cache; every load upcasts to f32.
#ifndef CACHE_T
#define CACHE_T float
#endif

#define THREADS 512
#define SIMD_WIDTH 32
#define N_SIMD (THREADS / SIMD_WIDTH)
#define HEAD_GROUP 8
#define MAX_LATENT 512
#define MAX_ROPE 64

struct MlaDecodeParams {
    uint n_heads;
    uint head_dim;
    uint latent_dim;
    uint rope_dim;
    uint value_dim;
    uint seq_len;
    float scale;
    uint split_len;
    uint n_splits;
};

kernel void mla_absorb_query(
    device const float* q_content [[buffer(0)]],   // [n_heads][head_dim]
    device const float* w_uk      [[buffer(2)]],   // [n_heads][head_dim][latent_dim]
    constant MlaDecodeParams& p   [[buffer(8)]],
    device float* q_absorbed      [[buffer(12)]],  // [n_heads][latent_dim]
    uint head [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{
    device const float* qc = q_content + (ulong)head * p.head_dim;
    device const float* wuk = w_uk + (ulong)head * p.head_dim * p.latent_dim;
    for (uint d = tid; d < p.latent_dim; d += THREADS) {
        float acc = 0.0f;
        for (uint i = 0; i < p.head_dim; ++i) {
            acc = fma(wuk[(ulong)i * p.latent_dim + d], qc[i], acc);
        }
        q_absorbed[(ulong)head * p.latent_dim + d] = acc;
    }
}

// Scores are stored [seq_len][n_heads], so a head group's scores for one key
// share a cache line.
kernel void mla_decode_partials(
    device const float* q_rope       [[buffer(1)]],  // [n_heads][rope_dim]
    device const CACHE_T* latent_cache [[buffer(4)]],  // [seq_len][latent_dim]
    device const CACHE_T* rope_cache   [[buffer(5)]],  // [seq_len][rope_dim]
    device float* scores             [[buffer(6)]],  // [seq_len][n_heads] scratch
    constant MlaDecodeParams& p      [[buffer(8)]],
    device float* partial_max        [[buffer(9)]],  // [n_heads][n_splits]
    device float* partial_sum        [[buffer(10)]], // [n_heads][n_splits]
    device float* partial_latent     [[buffer(11)]], // [n_heads][n_splits][latent_dim]
    device const float* q_absorbed   [[buffer(12)]], // [n_heads][latent_dim]
    uint2 group [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float q_abs[HEAD_GROUP * MAX_LATENT];
    threadgroup float q_r[HEAD_GROUP * MAX_ROPE];
    threadgroup float reduce[N_SIMD * HEAD_GROUP];
    threadgroup float group_max[HEAD_GROUP];
    threadgroup float group_sum[HEAD_GROUP];

    const uint d_c = p.latent_dim;
    const uint d_r = p.rope_dim;
    const uint head0 = group.x * HEAD_GROUP;
    const uint split = group.y;
    const uint begin = split * p.split_len;
    const uint end = min(p.seq_len, begin + p.split_len);

    for (uint index = tid; index < HEAD_GROUP * d_c; index += THREADS) {
        q_abs[index] = q_absorbed[(ulong)head0 * d_c + index];
    }
    for (uint index = tid; index < HEAD_GROUP * d_r; index += THREADS) {
        q_r[index] = q_rope[(ulong)head0 * d_r + index];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Scores: one simdgroup per key; each lane reads its latent elements once
    // and accumulates all HEAD_GROUP heads.
    float local_max[HEAD_GROUP];
    for (uint h = 0; h < HEAD_GROUP; ++h) {
        local_max[h] = -INFINITY;
    }
    for (uint j = begin + sg; j < end; j += N_SIMD) {
        float part[HEAD_GROUP];
        for (uint h = 0; h < HEAD_GROUP; ++h) {
            part[h] = 0.0f;
        }
        device const CACHE_T* c = latent_cache + (ulong)j * d_c;
        for (uint d = lane; d < d_c; d += SIMD_WIDTH) {
            const float x = c[d];
            for (uint h = 0; h < HEAD_GROUP; ++h) {
                part[h] = fma(q_abs[h * d_c + d], x, part[h]);
            }
        }
        device const CACHE_T* kr = rope_cache + (ulong)j * d_r;
        for (uint r = lane; r < d_r; r += SIMD_WIDTH) {
            const float x = kr[r];
            for (uint h = 0; h < HEAD_GROUP; ++h) {
                part[h] = fma(q_r[h * d_r + r], x, part[h]);
            }
        }
        device float* row = scores + (ulong)j * p.n_heads + head0;
        for (uint h = 0; h < HEAD_GROUP; ++h) {
            const float s = simd_sum(part[h]) * p.scale;
            if (lane == 0) {
                row[h] = s;
            }
            local_max[h] = max(local_max[h], s);
        }
    }
    if (lane == 0) {
        for (uint h = 0; h < HEAD_GROUP; ++h) {
            reduce[sg * HEAD_GROUP + h] = local_max[h];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (tid < HEAD_GROUP) {
        float m = -INFINITY;
        for (uint k = 0; k < N_SIMD; ++k) {
            m = max(m, reduce[k * HEAD_GROUP + tid]);
        }
        group_max[tid] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum[HEAD_GROUP];
    for (uint h = 0; h < HEAD_GROUP; ++h) {
        local_sum[h] = 0.0f;
    }
    for (uint j = begin + tid; j < end; j += THREADS) {
        device float* row = scores + (ulong)j * p.n_heads + head0;
        for (uint h = 0; h < HEAD_GROUP; ++h) {
            const float e = exp(row[h] - group_max[h]);
            row[h] = e;
            local_sum[h] += e;
        }
    }
    for (uint h = 0; h < HEAD_GROUP; ++h) {
        local_sum[h] = simd_sum(local_sum[h]);
    }
    if (lane == 0) {
        for (uint h = 0; h < HEAD_GROUP; ++h) {
            reduce[sg * HEAD_GROUP + h] = local_sum[h];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (tid < HEAD_GROUP) {
        float total = 0.0f;
        for (uint k = 0; k < N_SIMD; ++k) {
            total += reduce[k * HEAD_GROUP + tid];
        }
        group_sum[tid] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Unnormalized latent sums: each thread owns latent elements and reads
    // each key's row once for all HEAD_GROUP heads.
    for (uint d = tid; d < d_c; d += THREADS) {
        float acc[HEAD_GROUP];
        for (uint h = 0; h < HEAD_GROUP; ++h) {
            acc[h] = 0.0f;
        }
        for (uint j = begin; j < end; ++j) {
            const float x = latent_cache[(ulong)j * d_c + d];
            device const float* row = scores + (ulong)j * p.n_heads + head0;
            for (uint h = 0; h < HEAD_GROUP; ++h) {
                acc[h] = fma(row[h], x, acc[h]);
            }
        }
        for (uint h = 0; h < HEAD_GROUP; ++h) {
            partial_latent[((ulong)(head0 + h) * p.n_splits + split) * d_c + d] = acc[h];
        }
    }
    if (tid < HEAD_GROUP) {
        const ulong slot = (ulong)(head0 + tid) * p.n_splits + split;
        partial_max[slot] = group_max[tid];
        partial_sum[slot] = group_sum[tid];
    }
}

kernel void mla_decode_combine(
    device const float* w_uv           [[buffer(3)]],  // [n_heads][value_dim][latent_dim]
    device float* out                  [[buffer(7)]],  // [n_heads][value_dim]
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

    const uint d_c = p.latent_dim;
    device const float* head_max = partial_max + (ulong)head * p.n_splits;
    device const float* head_sum = partial_sum + (ulong)head * p.n_splits;
    device const float* head_latent = partial_latent + (ulong)head * p.n_splits * d_c;

    float global_max = -INFINITY;
    for (uint s = 0; s < p.n_splits; ++s) {
        global_max = max(global_max, head_max[s]);
    }
    float total = 0.0f;
    for (uint s = 0; s < p.n_splits; ++s) {
        total = fma(exp(head_max[s] - global_max), head_sum[s], total);
    }
    const float inv_total = 1.0f / total;
    for (uint d = tid; d < d_c; d += THREADS) {
        float acc = 0.0f;
        for (uint s = 0; s < p.n_splits; ++s) {
            acc = fma(exp(head_max[s] - global_max), head_latent[(ulong)s * d_c + d], acc);
        }
        lat[d] = acc * inv_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* wuv = w_uv + (ulong)head * p.value_dim * d_c;
    for (uint v = sg; v < p.value_dim; v += N_SIMD) {
        device const float* row = wuv + (ulong)v * d_c;
        float part = 0.0f;
        for (uint d = lane; d < d_c; d += SIMD_WIDTH) {
            part = fma(row[d], lat[d], part);
        }
        const float o = simd_sum(part);
        if (lane == 0) {
            out[(ulong)head * p.value_dim + v] = o;
        }
    }
}
