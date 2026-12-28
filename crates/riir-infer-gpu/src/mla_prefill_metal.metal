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
// 2. `mla_prefill_attend`: one threadgroup per (QUERY_TILE queries, group of
//    HEAD_GROUP heads) = TILE_ROWS rows, one simdgroup per row. Each row's
//    absorbed query lives in its simdgroup's registers. The walk stages
//    KEY_TILE latent rows in threadgroup memory once per tile, and both the
//    scores and the accumulation read that stage, so the cache is read once
//    per tile per threadgroup (Issue 1383; Bench 1394's layout read it twice
//    per tile per 8 rows). Online softmax per row; each thread owns one
//    latent element's accumulators for every row in registers. No device
//    scratch grows with the cache length.
// All arithmetic is f32 with fused multiply-adds.

#include <metal_stdlib>
using namespace metal;

#define THREADS 512
#define SIMD_WIDTH 32
#define N_SIMD (THREADS / SIMD_WIDTH)
#define HEAD_GROUP 8
#define QUERY_TILE 2
#define TILE_ROWS (QUERY_TILE * HEAD_GROUP)  // one simdgroup per row
#define HALF_ROWS (TILE_ROWS / 2)
#define KEY_TILE 8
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
    device const float* latent_cache [[buffer(4)]],  // [prefix_len + n_queries][latent_dim]
    device const float* rope_cache   [[buffer(5)]],  // [prefix_len + n_queries][rope_dim]
    device float* out                [[buffer(7)]],  // [n_queries][n_heads][value_dim]
    constant MlaPrefillParams& p     [[buffer(8)]],
    device const float* q_absorbed   [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    // The staged key tile during the walk, then half the rows' latents
    // at a time for W_UV.
    threadgroup float stage[KEY_TILE * MAX_LATENT];
    threadgroup float rope_tile[KEY_TILE * MAX_ROPE];
    threadgroup float weights[KEY_TILE * TILE_ROWS];  // [key][row]
    threadgroup float rescale[TILE_ROWS];
    threadgroup float running_sum[TILE_ROWS];

    const uint d_c = p.latent_dim;
    const uint d_r = p.rope_dim;
    const uint head0 = group.x * HEAD_GROUP;
    const uint query0 = group.y * QUERY_TILE;
    const uint last_query = min(query0 + QUERY_TILE, p.n_queries) - 1;
    const uint walk_len = p.prefix_len + last_query + 1;

    // Simdgroup `sg` owns row `sg`: query query0 + sg / HEAD_GROUP, head
    // head0 + sg % HEAD_GROUP. A row past the chunk mirrors the last query
    // and is never written.
    const uint row_query = min(query0 + sg / HEAD_GROUP, last_query);
    const ulong row = (ulong)row_query * p.n_heads + head0 + sg % HEAD_GROUP;
    const uint row_len = p.prefix_len + row_query + 1;

    float q_reg[MAX_LATENT / SIMD_WIDTH];
    for (uint i = 0; i < MAX_LATENT / SIMD_WIDTH; ++i) {
        const uint d = lane + i * SIMD_WIDTH;
        q_reg[i] = d < d_c ? q_absorbed[row * d_c + d] : 0.0f;
    }
    float qr_reg[MAX_ROPE / SIMD_WIDTH];
    for (uint i = 0; i < MAX_ROPE / SIMD_WIDTH; ++i) {
        const uint r = lane + i * SIMD_WIDTH;
        qr_reg[i] = r < d_r ? q_rope[row * d_r + r] : 0.0f;
    }
    float row_max = -INFINITY;
    float row_sum = 0.0f;

    // Thread `tid` owns latent element d = tid (d_c ≤ THREADS) for every row.
    float acc[TILE_ROWS];
    for (uint r = 0; r < TILE_ROWS; ++r) {
        acc[r] = 0.0f;
    }

    for (uint tile0 = 0; tile0 < walk_len; tile0 += KEY_TILE) {
        const uint tile_len = min((uint)KEY_TILE, walk_len - tile0);
        for (uint k = 0; k < tile_len; ++k) {
            device const float* c = latent_cache + (ulong)(tile0 + k) * d_c;
            for (uint d = tid; d < d_c; d += THREADS) {
                stage[k * d_c + d] = c[d];
            }
            device const float* kr = rope_cache + (ulong)(tile0 + k) * d_r;
            for (uint r = tid; r < d_r; r += THREADS) {
                rope_tile[k * d_r + r] = kr[r];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Scores, then this row's online-softmax step, all inside its
        // simdgroup; lane k ends up holding key k's score.
        float my_score = -INFINITY;
        for (uint k = 0; k < tile_len; ++k) {
            float part = 0.0f;
            for (uint i = 0; i < MAX_LATENT / SIMD_WIDTH; ++i) {
                const uint d = lane + i * SIMD_WIDTH;
                if (d < d_c) {
                    part = fma(q_reg[i], stage[k * d_c + d], part);
                }
            }
            for (uint i = 0; i < MAX_ROPE / SIMD_WIDTH; ++i) {
                const uint r = lane + i * SIMD_WIDTH;
                if (r < d_r) {
                    part = fma(qr_reg[i], rope_tile[k * d_r + r], part);
                }
            }
            const float s = simd_sum(part) * p.scale;
            if (lane == k && tile0 + k < row_len) {
                my_score = s;
            }
        }
        const float tile_max = simd_max(my_score);
        const float new_max = max(row_max, tile_max);
        // Every row sees key 0 in the first tile, so new_max is finite here.
        const float w = lane < tile_len ? exp(my_score - new_max) : 0.0f;
        const float factor = exp(row_max - new_max);
        row_sum = fma(row_sum, factor, simd_sum(w));
        row_max = new_max;
        if (lane < KEY_TILE) {
            weights[lane * TILE_ROWS + sg] = w;
        }
        if (lane == 0) {
            rescale[sg] = factor;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < d_c) {
            for (uint r = 0; r < TILE_ROWS; ++r) {
                acc[r] *= rescale[r];
            }
            for (uint k = 0; k < tile_len; ++k) {
                const float x = stage[k * d_c + tid];
                for (uint r = 0; r < TILE_ROWS; ++r) {
                    acc[r] = fma(weights[k * TILE_ROWS + r], x, acc[r]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0) {
        running_sum[sg] = row_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // W_UV, HALF_ROWS rows at a time through `stage`; one simdgroup per
    // (row, value) pair.
    for (uint half_start = 0; half_start < TILE_ROWS; half_start += HALF_ROWS) {
        if (tid < d_c) {
            for (uint r = 0; r < HALF_ROWS; ++r) {
                stage[r * d_c + tid] = acc[half_start + r] / running_sum[half_start + r];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint index = sg; index < HALF_ROWS * p.value_dim; index += N_SIMD) {
            const uint r = half_start + index / p.value_dim;
            const uint v = index % p.value_dim;
            const uint query = query0 + r / HEAD_GROUP;
            if (query > last_query) {
                continue;
            }
            const uint head = head0 + r % HEAD_GROUP;
            device const float* wuv = w_uv + ((ulong)head * p.value_dim + v) * d_c;
            float part = 0.0f;
            for (uint d = lane; d < d_c; d += SIMD_WIDTH) {
                part = fma(wuv[d], stage[(r - half_start) * d_c + d], part);
            }
            const float o = simd_sum(part);
            if (lane == 0) {
                out[((ulong)query * p.n_heads + head) * p.value_dim + v] = o;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
