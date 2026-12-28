// Plan 627 — weight-absorbed MLA single-token decode attention (one layer).
//
// Per head h (one threadgroup each), over a latent KV cache of `seq` rows:
//   q_abs  = W_UK[h]^T · q_c[h]                      (d_c)
//   s_j    = (q_abs · c_j + q_r[h] · k_r_j) · scale  (j < seq)
//   w      = softmax(s)                              (max-subtracted)
//   lat    = Σ_j w_j · c_j                            (d_c)
//   out[h] = W_UV[h] · lat                            (v_h)
// The CPU reference is katgpt-attn `mla_forward_token_absorbed`, step 6.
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
};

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

    const uint d_h = p.head_dim;
    const uint d_c = p.latent_dim;
    const uint d_r = p.rope_dim;
    const uint v_h = p.value_dim;
    const uint seq = p.seq_len;

    // q_abs[d] = Σ_i W_UK[h][i][d] · q_c[h][i]; consecutive threads read
    // consecutive d of one W_UK row.
    device const float* qc = q_content + (ulong)head * d_h;
    device const float* wuk = w_uk + (ulong)head * d_h * d_c;
    for (uint d = tid; d < d_c; d += THREADS) {
        float acc = 0.0f;
        for (uint i = 0; i < d_h; ++i) {
            acc = fma(wuk[(ulong)i * d_c + d], qc[i], acc);
        }
        q_abs[d] = acc;
    }
    for (uint r = tid; r < d_r; r += THREADS) {
        q_r[r] = q_rope[(ulong)head * d_r + r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Scores: one simdgroup per key, lanes stride the latent row.
    device float* head_scores = scores + (ulong)head * seq;
    float local_max = -INFINITY;
    for (uint j = sg; j < seq; j += N_SIMD) {
        device const float* c = latent_cache + (ulong)j * d_c;
        float part = 0.0f;
        for (uint d = lane; d < d_c; d += SIMD_WIDTH) {
            part = fma(q_abs[d], c[d], part);
        }
        device const float* kr = rope_cache + (ulong)j * d_r;
        for (uint r = lane; r < d_r; r += SIMD_WIDTH) {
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
    // The scores were written to device memory by lane 0 of each simdgroup and
    // are read by every thread below.
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    float max_score = -INFINITY;
    for (uint k = 0; k < N_SIMD; ++k) {
        max_score = max(max_score, reduce[k]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint j = tid; j < seq; j += THREADS) {
        const float e = exp(head_scores[j] - max_score);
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
    const float inv_total = 1.0f / total;

    // lat[d] = Σ_j e_j · c_j[d] / Σ e; consecutive threads read consecutive d.
    for (uint d = tid; d < d_c; d += THREADS) {
        float acc = 0.0f;
        for (uint j = 0; j < seq; ++j) {
            acc = fma(head_scores[j], latent_cache[(ulong)j * d_c + d], acc);
        }
        lat[d] = acc * inv_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // out[h][v] = W_UV[h][v] · lat; one simdgroup per output row.
    device const float* wuv = w_uv + (ulong)head * v_h * d_c;
    for (uint v = sg; v < v_h; v += N_SIMD) {
        device const float* row = wuv + (ulong)v * d_c;
        float part = 0.0f;
        for (uint d = lane; d < d_c; d += SIMD_WIDTH) {
            part = fma(row[d], lat[d], part);
        }
        const float o = simd_sum(part);
        if (lane == 0) {
            out[(ulong)head * v_h + v] = o;
        }
    }
}
