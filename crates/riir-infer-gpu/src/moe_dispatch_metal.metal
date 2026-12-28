// Plan 627 / Issue 1385 — glm5 MoE routing + expert dispatch, decode slice.
//
// Per token x (hidden d):
//   score_e  = sigmoid(router_e · x)                         (fp32, never softmax)
//   chosen   = top_k over e of (score_e + bias_e)            (bias selects only)
//   w_k      = score_k / (Σ_chosen score + 1e-20) · routed_scaling
//   h_k[i]   = silu(min(g_i·x, L)) · clamp(u_i·x, −L, L)     (clamped SwiGLU)
//   out      = Σ_k w_k · D_k h_k + D_s h_s                   (shared expert, weight 1)
// The CPU reference is katgpt-transformer `moe_forward_token` as seated by
// riir-infer `Glm5Moe::forward_token`.
//
// Three passes:
// 1. `moe_route`: one threadgroup per token — router logits, sigmoid, biased
//    top-k (ties keep the lower expert index, as `select_topk_indices`),
//    renormalized and scaled weights. Writes the routing table, so no host
//    round-trip sits between routing and the experts.
// 2. `moe_expert_up`: grid (row blocks, top_k + 1 slots, tokens). Gate/up
//    GEMV rows of the slot's expert + clamped SwiGLU into `hidden_act`.
//    Slot top_k is the shared expert.
// 3. `moe_expert_down`: grid (row blocks, tokens). Each output row sums the
//    down GEMV over every slot with its routing weight, so no atomics.
// Weights are WEIGHT_T (float unless the host prepends a define), upcast on
// load; all arithmetic is f32 with fused multiply-adds.

#include <metal_stdlib>
using namespace metal;

#ifndef WEIGHT_T
#define WEIGHT_T float
#endif

#define THREADS 512
#define SIMD_WIDTH 32
#define N_SIMD (THREADS / SIMD_WIDTH)
#define ROWS_PER_SIMD 2
#define ROWS_PER_GROUP (N_SIMD * ROWS_PER_SIMD)
#define MAX_TOP_K 16

struct MoeParams {
    uint hidden;
    uint inter;          // routed expert intermediate
    uint shared_inter;   // shared expert intermediate (0 = no shared expert)
    uint n_experts;
    uint top_k;
    uint n_tokens;
    float routed_scaling;
    float swiglu_limit;
};

// One routing-table entry: [n_tokens][top_k] of these.
struct Route {
    uint expert;
    float weight;
};

kernel void moe_route(
    device const float* x          [[buffer(0)]],   // [n_tokens][hidden]
    device const float* router     [[buffer(1)]],   // [n_experts][hidden], fp32
    device const float* bias       [[buffer(2)]],   // [n_experts]
    constant MoeParams& p          [[buffer(8)]],
    device Route* routing          [[buffer(9)]],   // [n_tokens][top_k]
    uint token [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float scores[THREADS];
    threadgroup float reduce_value[N_SIMD];
    threadgroup uint reduce_index[N_SIMD];
    threadgroup uint chosen[MAX_TOP_K];

    device const float* xt = x + (ulong)token * p.hidden;
    for (uint e = sg; e < p.n_experts; e += N_SIMD) {
        device const float* row = router + (ulong)e * p.hidden;
        float part = 0.0f;
        for (uint d = lane; d < p.hidden; d += SIMD_WIDTH) {
            part = fma(row[d], xt[d], part);
        }
        const float logit = simd_sum(part);
        if (lane == 0) {
            scores[e] = 1.0f / (1.0f + exp(-logit));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Thread e holds expert e's selection key; chosen or absent experts hold -inf.
    float key = tid < p.n_experts ? scores[tid] + bias[tid] : -INFINITY;
    for (uint k = 0; k < p.top_k; ++k) {
        const float group_max = simd_max(key);
        if (lane == 0) {
            reduce_value[sg] = group_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float best = -INFINITY;
        for (uint s = 0; s < N_SIMD; ++s) {
            best = max(best, reduce_value[s]);
        }
        const uint candidate = key == best ? tid : 0xFFFFFFFFu;
        const uint group_index = simd_min(candidate);
        if (lane == 0) {
            reduce_index[sg] = group_index;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint winner = 0xFFFFFFFFu;
        for (uint s = 0; s < N_SIMD; ++s) {
            winner = min(winner, reduce_index[s]);
        }
        if (tid == winner) {
            key = -INFINITY;
        }
        if (tid == 0) {
            chosen[k] = winner;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        float total = 0.0f;
        for (uint k = 0; k < p.top_k; ++k) {
            total += scores[chosen[k]];
        }
        const float norm = p.routed_scaling / (total + 1e-20f);
        device Route* out = routing + (ulong)token * p.top_k;
        for (uint k = 0; k < p.top_k; ++k) {
            out[k].expert = chosen[k];
            out[k].weight = scores[chosen[k]] * norm;
        }
    }
}

static float clamped_swiglu(float gate, float up, float limit) {
    const float g = min(gate, limit);
    const float u = clamp(up, -limit, limit);
    return g / (1.0f + exp(-g)) * u;
}

kernel void moe_expert_up(
    device const float* x            [[buffer(0)]],   // [n_tokens][hidden]
    device const WEIGHT_T* gate      [[buffer(3)]],   // [n_experts][inter][hidden]
    device const WEIGHT_T* up        [[buffer(4)]],   // [n_experts][inter][hidden]
    device const WEIGHT_T* sh_gate   [[buffer(10)]],  // [shared_inter][hidden]
    device const WEIGHT_T* sh_up     [[buffer(11)]],  // [shared_inter][hidden]
    constant MoeParams& p            [[buffer(8)]],
    device const Route* routing      [[buffer(9)]],
    device float* hidden_act         [[buffer(13)]],  // [n_tokens][top_k + 1][max(inter, shared_inter)]
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    const uint slot = group.y;
    const uint token = group.z;
    const bool shared = slot == p.top_k;
    const uint rows = shared ? p.shared_inter : p.inter;
    const uint stride = max(p.inter, p.shared_inter);
    device const float* xt = x + (ulong)token * p.hidden;
    device const WEIGHT_T* g_base;
    device const WEIGHT_T* u_base;
    if (shared) {
        g_base = sh_gate;
        u_base = sh_up;
    } else {
        const ulong expert = routing[(ulong)token * p.top_k + slot].expert;
        g_base = gate + expert * p.inter * p.hidden;
        u_base = up + expert * p.inter * p.hidden;
    }
    device float* act = hidden_act + ((ulong)token * (p.top_k + 1) + slot) * stride;

    const uint row0 = group.x * ROWS_PER_GROUP + sg * ROWS_PER_SIMD;
    for (uint r = 0; r < ROWS_PER_SIMD; ++r) {
        const uint row = row0 + r;
        if (row >= rows) {
            break;
        }
        device const WEIGHT_T* g_row = g_base + (ulong)row * p.hidden;
        device const WEIGHT_T* u_row = u_base + (ulong)row * p.hidden;
        float g_part = 0.0f;
        float u_part = 0.0f;
        for (uint d = lane; d < p.hidden; d += SIMD_WIDTH) {
            const float xv = xt[d];
            g_part = fma(float(g_row[d]), xv, g_part);
            u_part = fma(float(u_row[d]), xv, u_part);
        }
        const float g = simd_sum(g_part);
        const float u = simd_sum(u_part);
        if (lane == 0) {
            act[row] = clamped_swiglu(g, u, p.swiglu_limit);
        }
    }
}

kernel void moe_expert_down(
    device const WEIGHT_T* down      [[buffer(5)]],   // [n_experts][hidden][inter]
    device const WEIGHT_T* sh_down   [[buffer(12)]],  // [hidden][shared_inter]
    device float* out                [[buffer(7)]],   // [n_tokens][hidden]
    constant MoeParams& p            [[buffer(8)]],
    device const Route* routing      [[buffer(9)]],
    device const float* hidden_act   [[buffer(13)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    const uint token = group.y;
    const uint stride = max(p.inter, p.shared_inter);
    device const Route* route = routing + (ulong)token * p.top_k;
    device const float* act = hidden_act + (ulong)token * (p.top_k + 1) * stride;

    const uint row0 = group.x * ROWS_PER_GROUP + sg * ROWS_PER_SIMD;
    for (uint r = 0; r < ROWS_PER_SIMD; ++r) {
        const uint row = row0 + r;
        if (row >= p.hidden) {
            break;
        }
        float total = 0.0f;
        for (uint k = 0; k < p.top_k; ++k) {
            device const WEIGHT_T* d_row =
                down + ((ulong)route[k].expert * p.hidden + row) * p.inter;
            device const float* a = act + (ulong)k * stride;
            float part = 0.0f;
            for (uint i = lane; i < p.inter; i += SIMD_WIDTH) {
                part = fma(float(d_row[i]), a[i], part);
            }
            total = fma(route[k].weight, simd_sum(part), total);
        }
        if (p.shared_inter > 0) {
            device const WEIGHT_T* d_row = sh_down + (ulong)row * p.shared_inter;
            device const float* a = act + (ulong)p.top_k * stride;
            float part = 0.0f;
            for (uint i = lane; i < p.shared_inter; i += SIMD_WIDTH) {
                part = fma(float(d_row[i]), a[i], part);
            }
            total += simd_sum(part);
        }
        if (lane == 0) {
            out[(ulong)token * p.hidden + row] = total;
        }
    }
}
