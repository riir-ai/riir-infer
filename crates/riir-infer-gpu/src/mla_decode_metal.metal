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
// All arithmetic is f32 with fused multiply-adds. The matrix route below
// (Issue 1382) replaces pass 2 with a scores pass and an accumulate pass.

#include <metal_stdlib>
using namespace metal;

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
    device const float* latent_cache [[buffer(4)]],  // [seq_len][latent_dim]
    device const float* rope_cache   [[buffer(5)]],  // [seq_len][rope_dim]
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
        device const float* c = latent_cache + (ulong)j * d_c;
        for (uint d = lane; d < d_c; d += SIMD_WIDTH) {
            const float x = c[d];
            for (uint h = 0; h < HEAD_GROUP; ++h) {
                part[h] = fma(q_abs[h * d_c + d], x, part[h]);
            }
        }
        device const float* kr = rope_cache + (ulong)j * d_r;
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

// ---------------------------------------------------------------------------
// Matrix route (Issue 1382): one threadgroup serves up to 64 heads (MATRIX_HEADS)
// per key, so each latent row is read once by the scores pass and once by the
// accumulate pass — ≈ 2 reads per step instead of 2 per 8-head group. Scores
// and latent sums are 8×8 f32 simdgroup multiply-accumulates.
//
// Simdgroup s owns head block (s % head_blocks) and part (s / head_blocks) of
// the latent dimension: `latent_parts` parts of `part_blocks` 8-wide blocks.
// The scores pass keeps its absorbed-query blocks in registers for the whole
// split; the accumulate pass keeps its latent-sum blocks there.
// ---------------------------------------------------------------------------

#define MATRIX_HEADS 64
#define KEY_TILE 8
#define MAX_PART_BLOCKS 32

struct MatrixLayout {
    uint heads;        // heads per threadgroup
    uint head_blocks;  // heads / 8
    uint latent_parts;
    uint part_blocks;  // latent_dim / 8 / latent_parts
};

// Mirrored by `matrix_layout` on the host, which refuses shapes this cannot
// tile (part_blocks > MAX_PART_BLOCKS).
static MatrixLayout matrix_layout(constant MlaDecodeParams& p) {
    MatrixLayout layout;
    layout.heads = min(p.n_heads, (uint)MATRIX_HEADS);
    layout.head_blocks = layout.heads / 8;
    const uint latent_blocks = p.latent_dim / 8;
    uint parts = N_SIMD / layout.head_blocks;
    while (parts > 1 && latent_blocks % parts != 0) {
        parts /= 2;
    }
    layout.latent_parts = parts;
    layout.part_blocks = latent_blocks / parts;
    return layout;
}

// Stages keys [tile, tile + KEY_TILE) of the latent cache, zero past `end`.
static void stage_latent_tile(
    threadgroup float* tile_rows,
    device const float* latent_cache,
    uint tile, uint end, uint d_c, uint tid)
{
    for (uint key = 0; key < KEY_TILE; ++key) {
        const uint j = tile + key;
        device const float* row = latent_cache + (ulong)j * d_c;
        for (uint d = tid; d < d_c; d += THREADS) {
            tile_rows[key * d_c + d] = j < end ? row[d] : 0.0f;
        }
    }
}

kernel void mla_decode_matrix_scores(
    device const float* q_rope       [[buffer(1)]],
    device const float* latent_cache [[buffer(4)]],
    device const float* rope_cache   [[buffer(5)]],
    device float* scores             [[buffer(6)]],  // [seq_len][n_heads]
    constant MlaDecodeParams& p      [[buffer(8)]],
    device float* partial_max        [[buffer(9)]],
    device const float* q_absorbed   [[buffer(12)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tile_rows[KEY_TILE * MAX_LATENT];
    threadgroup float block_out[N_SIMD * 64];

    const MatrixLayout layout = matrix_layout(p);
    const uint d_c = p.latent_dim;
    const uint d_r = p.rope_dim;
    const uint head0 = group.x * layout.heads;
    const uint split = group.y;
    const uint begin = split * p.split_len;
    const uint end = min(p.seq_len, begin + p.split_len);

    const uint head_block = sg % layout.head_blocks;
    const uint part = sg / layout.head_blocks;
    const bool active = part < layout.latent_parts;
    const uint block0 = part * layout.part_blocks;

    simdgroup_float8x8 q_blocks[MAX_PART_BLOCKS];
    if (active) {
        device const float* q_rows = q_absorbed + (ulong)(head0 + head_block * 8) * d_c;
        for (uint i = 0; i < MAX_PART_BLOCKS; ++i) {
            if (i < layout.part_blocks) {
                simdgroup_load(q_blocks[i], q_rows + (block0 + i) * 8, d_c);
            }
        }
    }

    // Thread (h, key) of the tile owns one score per tile.
    const uint owned_head = tid / KEY_TILE;
    const uint owned_key = tid % KEY_TILE;
    const bool owns = tid < layout.heads * KEY_TILE;
    float running_max = -INFINITY;

    for (uint tile = begin; tile < end; tile += KEY_TILE) {
        stage_latent_tile(tile_rows, latent_cache, tile, end, d_c, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint i = 0; i < MAX_PART_BLOCKS; ++i) {
                if (i < layout.part_blocks) {
                    simdgroup_float8x8 keys_t;
                    simdgroup_load(keys_t, tile_rows + (block0 + i) * 8, d_c, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc, q_blocks[i], keys_t, acc);
                }
            }
            simdgroup_store(acc, block_out + sg * 64, 8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint j = tile + owned_key;
        if (owns && j < end) {
            const uint block = owned_head / 8;
            const uint row = owned_head % 8;
            float s = 0.0f;
            for (uint k = 0; k < layout.latent_parts; ++k) {
                s += block_out[(block + layout.head_blocks * k) * 64 + row * 8 + owned_key];
            }
            device const float* qr = q_rope + (ulong)(head0 + owned_head) * d_r;
            device const float* kr = rope_cache + (ulong)j * d_r;
            for (uint r = 0; r < d_r; ++r) {
                s = fma(qr[r], kr[r], s);
            }
            s *= p.scale;
            scores[(ulong)j * p.n_heads + head0 + owned_head] = s;
            running_max = max(running_max, s);
        }
    }

    // A head's KEY_TILE owners are adjacent lanes of one simdgroup.
    for (uint offset = KEY_TILE / 2; offset > 0; offset /= 2) {
        running_max = max(running_max, simd_shuffle_xor(running_max, offset));
    }
    if (owns && owned_key == 0) {
        partial_max[(ulong)(head0 + owned_head) * p.n_splits + split] = running_max;
    }
}

kernel void mla_decode_matrix_accumulate(
    device const float* latent_cache [[buffer(4)]],
    device const float* scores       [[buffer(6)]],
    constant MlaDecodeParams& p      [[buffer(8)]],
    device const float* partial_max  [[buffer(9)]],
    device float* partial_sum        [[buffer(10)]],
    device float* partial_latent     [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tile_rows[KEY_TILE * MAX_LATENT];
    threadgroup float weights[MATRIX_HEADS * KEY_TILE];  // [head][key]

    const MatrixLayout layout = matrix_layout(p);
    const uint d_c = p.latent_dim;
    const uint head0 = group.x * layout.heads;
    const uint split = group.y;
    const uint begin = split * p.split_len;
    const uint end = min(p.seq_len, begin + p.split_len);

    const uint head_block = sg % layout.head_blocks;
    const uint part = sg / layout.head_blocks;
    const bool active = part < layout.latent_parts;
    const uint block0 = part * layout.part_blocks;

    const uint owned_head = tid / KEY_TILE;
    const uint owned_key = tid % KEY_TILE;
    const bool owns = tid < layout.heads * KEY_TILE;
    const float split_max = owns
        ? partial_max[(ulong)(head0 + owned_head) * p.n_splits + split]
        : 0.0f;
    float running_sum = 0.0f;

    simdgroup_float8x8 acc[MAX_PART_BLOCKS];
    for (uint i = 0; i < MAX_PART_BLOCKS; ++i) {
        acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint tile = begin; tile < end; tile += KEY_TILE) {
        stage_latent_tile(tile_rows, latent_cache, tile, end, d_c, tid);
        if (owns) {
            const uint j = tile + owned_key;
            const float w = j < end
                ? exp(scores[(ulong)j * p.n_heads + head0 + owned_head] - split_max)
                : 0.0f;
            weights[owned_head * KEY_TILE + owned_key] = w;
            running_sum += w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            simdgroup_float8x8 w_block;
            simdgroup_load(w_block, weights + head_block * 8 * KEY_TILE, KEY_TILE);
            for (uint i = 0; i < MAX_PART_BLOCKS; ++i) {
                if (i < layout.part_blocks) {
                    simdgroup_float8x8 keys;
                    simdgroup_load(keys, tile_rows + (block0 + i) * 8, d_c);
                    simdgroup_multiply_accumulate(acc[i], w_block, keys, acc[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint offset = KEY_TILE / 2; offset > 0; offset /= 2) {
        running_sum += simd_shuffle_xor(running_sum, offset);
    }
    if (owns && owned_key == 0) {
        partial_sum[(ulong)(head0 + owned_head) * p.n_splits + split] = running_sum;
    }
    if (active) {
        const ulong row_stride = (ulong)p.n_splits * d_c;
        device float* out_rows = partial_latent
            + ((ulong)(head0 + head_block * 8) * p.n_splits + split) * d_c;
        for (uint i = 0; i < MAX_PART_BLOCKS; ++i) {
            if (i < layout.part_blocks) {
                simdgroup_store(acc[i], out_rows + (block0 + i) * 8, row_stride);
            }
        }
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
