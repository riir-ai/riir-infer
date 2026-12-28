// Plan 627 — weight-absorbed MLA causal chunk-prefill attention (one layer).
//
// A chunk of `n_queries` tokens at positions prefix_len .. prefix_len + n_queries
// attends over a latent cache that already holds the chunk's own rows. For
// query t and head h, with causal length L_t = prefix_len + t + 1:
//   q_abs  = W_UK[h]^T · q_c[t][h]                        (d_c)
//   s_j    = (q_abs · c_j + q_r[t][h] · k_r_j) · scale    (j < L_t)
//   w      = softmax(s)
//   out[t][h] = W_UV[h] · Σ_j w_j · c_j                   (v_h)
// The CPU reference is katgpt-attn `mla_forward_chunk_absorbed`, stage 2.
//
// Two passes:
// 1. `mla_prefill_absorb`: q_abs for every (query, head) row.
// 2. `mla_prefill_attend`: one threadgroup per (query, group of HEAD_GROUP
//    heads) walks its causal key range in KEY_TILE tiles with an online
//    softmax. The absorbed queries stay in threadgroup memory, each thread
//    owns one latent element's accumulators for the whole group in
//    registers, and the score tile lives in threadgroup memory, so no
//    device scratch grows with the cache length.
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
#define KEY_TILE 64
#define MAX_LATENT 512
#define MAX_ROPE 64

struct MlaPrefillParams {
    uint n_heads;
    uint head_dim;
    uint latent_dim;
    uint rope_dim;
    uint value_dim;
    uint n_queries;
    uint prefix_len;
    float scale;
};

kernel void mla_prefill_absorb(
    device const float* q_content [[buffer(0)]],   // [n_queries][n_heads][head_dim]
    device const float* w_uk      [[buffer(2)]],   // [n_heads][head_dim][latent_dim]
    constant MlaPrefillParams& p  [[buffer(8)]],
    device float* q_absorbed      [[buffer(9)]],   // [n_queries][n_heads][latent_dim]
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint head = row % p.n_heads;
    device const float* qc = q_content + (ulong)row * p.head_dim;
    device const float* wuk = w_uk + (ulong)head * p.head_dim * p.latent_dim;
    for (uint d = tid; d < p.latent_dim; d += THREADS) {
        float acc = 0.0f;
        for (uint i = 0; i < p.head_dim; ++i) {
            acc = fma(wuk[(ulong)i * p.latent_dim + d], qc[i], acc);
        }
        q_absorbed[(ulong)row * p.latent_dim + d] = acc;
    }
}

kernel void mla_prefill_attend(
    device const float* q_rope       [[buffer(1)]],  // [n_queries][n_heads][rope_dim]
    device const float* w_uv         [[buffer(3)]],  // [n_heads][value_dim][latent_dim]
    device const CACHE_T* latent_cache [[buffer(4)]],  // [prefix_len + n_queries][latent_dim]
    device const CACHE_T* rope_cache   [[buffer(5)]],  // [prefix_len + n_queries][rope_dim]
    device float* out                [[buffer(7)]],  // [n_queries][n_heads][value_dim]
    constant MlaPrefillParams& p     [[buffer(8)]],
    device const float* q_absorbed   [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    // q_abs during the key walk, then the normalized latents for W_UV.
    threadgroup float rows[HEAD_GROUP * MAX_LATENT];
    threadgroup float q_r[HEAD_GROUP * MAX_ROPE];
    threadgroup float tile[KEY_TILE * HEAD_GROUP];  // [key][head]
    threadgroup float running_max[HEAD_GROUP];
    threadgroup float running_sum[HEAD_GROUP];
    threadgroup float rescale[HEAD_GROUP];

    const uint d_c = p.latent_dim;
    const uint d_r = p.rope_dim;
    const uint head0 = group.x * HEAD_GROUP;
    const uint query = group.y;
    const ulong row0 = (ulong)query * p.n_heads + head0;
    const uint causal_len = p.prefix_len + query + 1;

    for (uint index = tid; index < HEAD_GROUP * d_c; index += THREADS) {
        rows[index] = q_absorbed[row0 * d_c + index];
    }
    for (uint index = tid; index < HEAD_GROUP * d_r; index += THREADS) {
        q_r[index] = q_rope[row0 * d_r + index];
    }
    if (tid < HEAD_GROUP) {
        running_max[tid] = -INFINITY;
        running_sum[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Thread `tid` owns latent element d = tid (d_c ≤ THREADS) for every head.
    float acc[HEAD_GROUP];
    for (uint h = 0; h < HEAD_GROUP; ++h) {
        acc[h] = 0.0f;
    }

    for (uint tile0 = 0; tile0 < causal_len; tile0 += KEY_TILE) {
        const uint tile_len = min((uint)KEY_TILE, causal_len - tile0);

        // Scores: one simdgroup per key, every head of the group at once.
        for (uint k = sg; k < tile_len; k += N_SIMD) {
            const uint j = tile0 + k;
            float part[HEAD_GROUP];
            for (uint h = 0; h < HEAD_GROUP; ++h) {
                part[h] = 0.0f;
            }
            device const CACHE_T* c = latent_cache + (ulong)j * d_c;
            for (uint d = lane; d < d_c; d += SIMD_WIDTH) {
                const float x = c[d];
                for (uint h = 0; h < HEAD_GROUP; ++h) {
                    part[h] = fma(rows[h * d_c + d], x, part[h]);
                }
            }
            device const CACHE_T* kr = rope_cache + (ulong)j * d_r;
            for (uint r = lane; r < d_r; r += SIMD_WIDTH) {
                const float x = kr[r];
                for (uint h = 0; h < HEAD_GROUP; ++h) {
                    part[h] = fma(q_r[h * d_r + r], x, part[h]);
                }
            }
            for (uint h = 0; h < HEAD_GROUP; ++h) {
                const float s = simd_sum(part[h]) * p.scale;
                if (lane == 0) {
                    tile[k * HEAD_GROUP + h] = s;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax: simdgroup h rescales head h's running state and
        // turns its tile scores into weights.
        if (sg < HEAD_GROUP) {
            const uint h = sg;
            float tile_max = -INFINITY;
            for (uint k = lane; k < tile_len; k += SIMD_WIDTH) {
                tile_max = max(tile_max, tile[k * HEAD_GROUP + h]);
            }
            tile_max = simd_max(tile_max);
            const float old_max = running_max[h];
            const float new_max = max(old_max, tile_max);
            float tile_sum = 0.0f;
            for (uint k = lane; k < tile_len; k += SIMD_WIDTH) {
                const float w = exp(tile[k * HEAD_GROUP + h] - new_max);
                tile[k * HEAD_GROUP + h] = w;
                tile_sum += w;
            }
            tile_sum = simd_sum(tile_sum);
            if (lane == 0) {
                const float factor = exp(old_max - new_max);
                rescale[h] = factor;
                running_sum[h] = fma(running_sum[h], factor, tile_sum);
                running_max[h] = new_max;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < d_c) {
            for (uint h = 0; h < HEAD_GROUP; ++h) {
                acc[h] *= rescale[h];
            }
            for (uint k = 0; k < tile_len; ++k) {
                const float x = latent_cache[(ulong)(tile0 + k) * d_c + tid];
                for (uint h = 0; h < HEAD_GROUP; ++h) {
                    acc[h] = fma(tile[k * HEAD_GROUP + h], x, acc[h]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < d_c) {
        for (uint h = 0; h < HEAD_GROUP; ++h) {
            rows[h * d_c + tid] = acc[h] / running_sum[h];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // W_UV: one simdgroup per (head, value row).
    for (uint index = sg; index < HEAD_GROUP * p.value_dim; index += N_SIMD) {
        const uint h = index / p.value_dim;
        const uint v = index % p.value_dim;
        device const float* wuv = w_uv + ((ulong)(head0 + h) * p.value_dim + v) * d_c;
        float part = 0.0f;
        for (uint d = lane; d < d_c; d += SIMD_WIDTH) {
            part = fma(wuv[d], rows[h * d_c + d], part);
        }
        const float o = simd_sum(part);
        if (lane == 0) {
            out[(row0 + h) * p.value_dim + v] = o;
        }
    }
}
