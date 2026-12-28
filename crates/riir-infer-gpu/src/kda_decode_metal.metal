// Plan 627 / Issue 1388 — one glm5 KDA (linear_attention) layer's decode
// step on Metal. The GPU leg of katgpt-attn
// `kda_forward_token_lower_bound_gate` as seated by riir-infer
// `Glm5KdaLayer::forward_token`.
//
// Four passes per token:
// 1. `kda_gemv` over the concatenated input projections
//    [q; k; v; g_out; β; f_a] · h → z_in.
// 2. `kda_gemv` for the forget gate's second factor f_b · f_a → g_raw.
// 3. `kda_head`: one threadgroup per head. Thread c owns channel c of the
//    head for the short convs (+ SiLU) and column c of the head's state.
//    L2-normalized q (scaled) and k, the lower-bound decay α and β, then
//    the delta rule in two passes over the state:
//      pass 1: r_c = Σ_i (α_i S_ic) · β k_i
//      pass 2: S_ic ← α_i S_ic + k_i (β v_c − r_c);  o_c = Σ_i S_ic q_i
//    and the gated RMSNorm into o_concat.
// 4. `kda_gemv` for o_proj · o_concat → the layer output.
// The state [heads][dk][dk] and the conv histories stay on the device
// across tokens.

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

#define GEMV_THREADS 512
#define SIMD_WIDTH 32
#define GEMV_SIMDS (GEMV_THREADS / SIMD_WIDTH)
#define ROWS_PER_SIMD 2
#define ROWS_PER_GROUP (GEMV_SIMDS * ROWS_PER_SIMD)
#define MAX_DK 256
#define MAX_CONV 8

struct GemvParams {
    uint rows;
    uint cols;
};

kernel void kda_gemv(
    device const float* x       [[buffer(0)]],
    device const float* w       [[buffer(1)]],   // [rows][cols]
    device float* out           [[buffer(2)]],
    constant GemvParams& p      [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    const uint row0 = group * ROWS_PER_GROUP + sg * ROWS_PER_SIMD;
    for (uint r = 0; r < ROWS_PER_SIMD; ++r) {
        const uint row = row0 + r;
        if (row >= p.rows) {
            break;
        }
        device const float* w_row = w + (ulong)row * p.cols;
        float part = 0.0f;
        for (uint c = lane; c < p.cols; c += SIMD_WIDTH) {
            part = fma(w_row[c], x[c], part);
        }
        const float total = simd_sum(part);
        if (lane == 0) {
            out[row] = total;
        }
    }
}

struct KdaParams {
    uint n_heads;
    uint head_dim;
    uint proj;          // n_heads * head_dim
    uint conv_kernel;
    float gate_bound;   // linear_lower_bound (glm5: -5)
    float alpha_eps;
    float rms_eps;
    float q_scale;      // 1 / sqrt(head_dim)
};

static float sigmoid_ref(float x) {
    // The substrate's `fast_sigmoid`: saturate past ±40, else 1 / (1 + e^-x).
    if (x > 40.0f) {
        return 1.0f;
    }
    if (x < -40.0f) {
        return 0.0f;
    }
    return 1.0f / (1.0f + exp(-x));
}

// Sum of `value` over the threadgroup, the same total on every thread.
static float group_sum(float value, threadgroup float* partial, uint lane, uint sg, uint n_simds) {
    const float simd_total = simd_sum(value);
    if (lane == 0) {
        partial[sg] = simd_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0; s < n_simds; ++s) {
        total += partial[s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// Depthwise causal conv of one channel + SiLU. `hist` holds the channel's
// previous conv_kernel − 1 inputs, oldest first; tap k weights the sample
// k steps ago (tap 0 = the current input), summed in tap order.
static float conv_silu(float x, device const float* taps, device float* hist, uint kernel_size) {
    float acc = 0.0f;
    acc += taps[0] * x;
    for (uint k = 1; k < kernel_size; ++k) {
        acc += taps[k] * hist[kernel_size - 1 - k];
    }
    for (uint i = 0; i + 2 < kernel_size; ++i) {
        hist[i] = hist[i + 1];
    }
    if (kernel_size > 1) {
        hist[kernel_size - 2] = x;
    }
    return acc * sigmoid_ref(acc);
}

kernel void kda_head(
    device const float* z_in      [[buffer(0)]],   // [q P | k P | v P | g_out P | β H | f_a dk]
    device const float* g_raw     [[buffer(1)]],   // [P]
    device const float* conv_w    [[buffer(2)]],   // [3][P][conv_kernel] (q, k, v)
    device float* conv_hist       [[buffer(3)]],   // [3][P][conv_kernel - 1]
    device const float* a_log     [[buffer(4)]],   // [n_heads]
    device const float* dt_bias   [[buffer(5)]],   // [P]
    device const float* o_norm    [[buffer(6)]],   // [head_dim]
    device float* state           [[buffer(7)]],   // [n_heads][dk][dk], S[i][c]
    constant KdaParams& p         [[buffer(8)]],
    device float* o_concat        [[buffer(9)]],   // [P]
    uint head [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float q[MAX_DK];
    threadgroup float k[MAX_DK];
    threadgroup float alpha[MAX_DK];
    threadgroup float partial[MAX_DK / SIMD_WIDTH];

    const uint dk = p.head_dim;
    const uint P = p.proj;
    const uint n_simds = (threads + SIMD_WIDTH - 1) / SIMD_WIDTH;
    const bool active = tid < dk;
    const uint channel = head * dk + tid;
    const uint hist_len = p.conv_kernel - 1;

    float q_c = 0.0f;
    float k_c = 0.0f;
    float v_c = 0.0f;
    if (active) {
        q_c = conv_silu(z_in[channel], conv_w + (ulong)channel * p.conv_kernel,
                        conv_hist + (ulong)channel * hist_len, p.conv_kernel);
        k_c = conv_silu(z_in[P + channel], conv_w + ((ulong)P + channel) * p.conv_kernel,
                        conv_hist + ((ulong)P + channel) * hist_len, p.conv_kernel);
        v_c = conv_silu(z_in[2 * P + channel], conv_w + (2ul * P + channel) * p.conv_kernel,
                        conv_hist + (2ul * P + channel) * hist_len, p.conv_kernel);
    }

    const float q_norm = group_sum(q_c * q_c, partial, lane, sg, n_simds);
    const float k_norm = group_sum(k_c * k_c, partial, lane, sg, n_simds);
    const float beta = sigmoid_ref(z_in[4 * P + head]);
    if (active) {
        q[tid] = q_c * (1.0f / (sqrt(q_norm) + 1e-6f)) * p.q_scale;
        k[tid] = k_c * (1.0f / (sqrt(k_norm) + 1e-6f));
        const float decay_rate = exp(a_log[head]);
        const float gk = p.gate_bound * sigmoid_ref(decay_rate * (g_raw[channel] + dt_bias[channel]));
        const float a = exp(gk);
        alpha[tid] = a < p.alpha_eps ? p.alpha_eps : a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float o_c = 0.0f;
    if (active) {
        device float* s = state + (ulong)head * dk * dk + tid;
        float read = 0.0f;
        for (uint i = 0; i < dk; ++i) {
            read += (s[(ulong)i * dk] * alpha[i]) * (beta * k[i]);
        }
        const float delta = beta * v_c - read;
        for (uint i = 0; i < dk; ++i) {
            const float updated = s[(ulong)i * dk] * alpha[i] + k[i] * delta;
            s[(ulong)i * dk] = updated;
            o_c += updated * q[i];
        }
    }

    const float sum_sq = group_sum(o_c * o_c, partial, lane, sg, n_simds);
    if (active) {
        const float inv_rms = 1.0f / sqrt(sum_sq / float(dk) + p.rms_eps);
        const float gate = sigmoid_ref(z_in[3 * P + channel]);
        o_concat[channel] = (o_c * inv_rms * o_norm[tid]) * gate;
    }
}
