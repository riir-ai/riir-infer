// Plan 627 / Issue 1390 — the glm5 mHC (hyper-connection) sites on Metal.
// The GPU leg of katgpt-attn `mhc_project` / `mhc_combine` as seated by
// riir-infer `Glm5Mhc`, for T tokens at once (decode is T = 1).
//
// Project, two passes:
// 1. `mhc_logits` (split-K): threadgroup (slice, token) stages its K slice
//    of the flattened streams, then dots it against every `fn` row (rows
//    spread over the simdgroups) plus the sum of squares as one extra row,
//    into partials[token][slice][rows + 1]. Splitting K spreads the 1.5 MB
//    `fn` read over many threadgroups at T = 1.
// 2. `mhc_mix`: one threadgroup per token sums the partials in slice order,
//    applies the unweighted RMS norm (logits = inv_rms · fn · streams, the
//    norm factored out of the dot), the pre/post sigmoid forms, the comb row
//    softmax + eps and the sinkhorn, then the collapse Σ_k pre[k] streams[k].
// Combine, expand and head mean are elementwise.

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

#define SIMD_WIDTH 32
#define LOGIT_THREADS 256
#define LOGIT_SIMDS (LOGIT_THREADS / SIMD_WIDTH)
#define K_SLICE 128
#define MIX_THREADS 1024
#define EW_THREADS 256
#define MAX_STREAMS 5   // N·N ≤ 32: the comb fits one simdgroup
#define MAX_ROWS ((2 + MAX_STREAMS) * MAX_STREAMS)

struct MhcParams {
    uint n_streams;
    uint hidden;
    uint rows;        // (2 + N) · N
    uint slices;      // ceil(N · D / K_SLICE)
    uint iters;       // sinkhorn iterations
    float eps;
    float rms_eps;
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

struct FuseParams {
    uint combine;     // 1: the slice is the previous site's combine output
};

kernel void mhc_logits(
    device const float* streams   [[buffer(0)]],   // [T][N·D] (combine = 0)
    device const float* fn_w      [[buffer(1)]],   // [rows][N·D]
    device float* partials        [[buffer(2)]],   // [T][slices][rows + 1]
    constant MhcParams& p         [[buffer(3)]],
    device const float* prev_post [[buffer(6)]],   // [T][N]   (combine = 1)
    device const float* prev_comb [[buffer(7)]],   // [T][N·N] (combine = 1)
    device const float* block_out [[buffer(9)]],   // [T][D]   (combine = 1)
    device const float* residual  [[buffer(10)]],  // [T][N·D] (combine = 1)
    device float* new_streams     [[buffer(11)]],  // [T][N·D] (combine = 1)
    constant FuseParams& fuse     [[buffer(12)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float x_tile[K_SLICE];
    threadgroup float sq_part[LOGIT_SIMDS];

    const uint width = p.n_streams * p.hidden;
    const uint slice = group.x;
    const uint token = group.y;
    const uint base = slice * K_SLICE;
    const uint span = min((uint)K_SLICE, width - base);
    device const float* x = streams + (ulong)token * width + base;
    device float* out = partials + ((ulong)token * p.slices + slice) * (p.rows + 1);

    // Stage the slice once; every row reads it from threadgroup memory. In
    // the fused form the slice is the previous site's combine,
    // post[k] · block[d] + Σ_j comb[j][k] · residual[j][d], computed for
    // exactly these columns and written out as the new streams.
    float sum_sq = 0.0f;
    for (uint c = tid; c < K_SLICE; c += LOGIT_THREADS) {
        float v = 0.0f;
        if (c < span) {
            if (fuse.combine != 0) {
                const uint n = p.n_streams;
                const uint d = p.hidden;
                const uint idx = base + c;
                const uint k = idx / d;
                const uint dd = idx - k * d;
                device const float* res = residual + (ulong)token * width;
                device const float* cm = prev_comb + (ulong)token * n * n;
                v = prev_post[(ulong)token * n + k] * block_out[(ulong)token * d + dd];
                for (uint j = 0; j < n; ++j) {
                    v += cm[j * n + k] * res[(ulong)j * d + dd];
                }
                new_streams[(ulong)token * width + idx] = v;
            } else {
                v = x[c];
            }
        }
        x_tile[c] = v;
        sum_sq += v * v;
    }
    const float sq_total = simd_sum(sum_sq);
    if (lane == 0) {
        sq_part[sg] = sq_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float acc = 0.0f;
        for (uint s = 0; s < LOGIT_SIMDS; ++s) {
            acc += sq_part[s];
        }
        out[p.rows] = acc;
    }

    // Simdgroup s owns rows s, s + 8, …; each lane sweeps the slice with
    // independent loads, one simd_sum per row.
    for (uint r = sg; r < p.rows; r += LOGIT_SIMDS) {
        device const float* w = fn_w + (ulong)r * width + base;
        float part = 0.0f;
        for (uint c = lane; c < span; c += SIMD_WIDTH) {
            part += w[c] * x_tile[c];
        }
        const float total = simd_sum(part);
        if (lane == 0) {
            out[r] = total;
        }
    }
}

kernel void mhc_mix(
    device const float* streams   [[buffer(0)]],   // [T][N·D]
    device const float* partials  [[buffer(2)]],
    constant MhcParams& p         [[buffer(3)]],
    device const float* fn_base   [[buffer(4)]],   // [rows]
    device const float* fn_scale  [[buffer(5)]],   // [3]
    device float* post_out        [[buffer(6)]],   // [T][N]
    device float* comb_out        [[buffer(7)]],   // [T][N·N]
    device float* collapsed       [[buffer(8)]],   // [T][D]
    uint token [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    threadgroup float logits[MAX_ROWS + 1];
    threadgroup float pre[MAX_STREAMS];

    const uint n = p.n_streams;
    const uint d = p.hidden;
    // Simdgroup s reduces rows s, s + 8, …: lane j sums slices j, j + 32, …
    // (independent loads), then one simd_sum. Fixed order, deterministic.
    device const float* part = partials + (ulong)token * p.slices * (p.rows + 1);
    for (uint r = sg; r <= p.rows; r += MIX_THREADS / SIMD_WIDTH) {
        float acc = 0.0f;
        for (uint s = lane; s < p.slices; s += SIMD_WIDTH) {
            acc += part[(ulong)s * (p.rows + 1) + r];
        }
        const float total = simd_sum(acc);
        if (lane == 0) {
            logits[r] = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Simdgroup 0 runs the gates, the comb row softmax and the sinkhorn with
    // one lane per comb element (N·N ≤ 32), exchanging sums by simd_shuffle
    // instead of threadgroup barriers. Every sum folds ascending on every
    // lane that needs it, matching the substrate's order.
    if (sg == 0) {
        const uint nn = n * n;
        const bool owns = lane < nn;
        const uint row = owns ? lane / n : 0;
        const uint col = owns ? lane - row * n : 0;
        const float inv_rms = 1.0f / sqrt(logits[p.rows] / float(n * d) + p.rms_eps);
        if (lane < n) {
            pre[lane] = sigmoid_ref((logits[lane] * inv_rms) * fn_scale[0] + fn_base[lane]) + p.eps;
            post_out[(ulong)token * n + lane] =
                2.0f * sigmoid_ref((logits[n + lane] * inv_rms) * fn_scale[1] + fn_base[n + lane]);
        }
        const uint idx = 2 * n + (owns ? lane : 0);
        float value = (logits[idx] * inv_rms) * fn_scale[2] + fn_base[idx];

        float row_max = -INFINITY;
        for (uint j = 0; j < n; ++j) {
            const float v = simd_shuffle(value, ushort(row * n + j));
            row_max = v > row_max ? v : row_max;
        }
        value = exp(value - row_max);
        float row_sum = 0.0f;
        for (uint j = 0; j < n; ++j) {
            row_sum += simd_shuffle(value, ushort(row * n + j));
        }
        value = value / row_sum + p.eps;

        // Sinkhorn-Knopp: one column normalization, then (iters − 1)
        // row/column pairs; every divisor carries +eps.
        const uint rounds = 2 * max(p.iters, 1u) - 1;
        for (uint it = 0; it < rounds; ++it) {
            const bool columns = (it & 1u) == 0;
            float sum = 0.0f;
            for (uint b = 0; b < n; ++b) {
                sum += simd_shuffle(value, ushort(columns ? b * n + col : row * n + b));
            }
            value *= 1.0f / (sum + p.eps);
        }
        if (owns) {
            comb_out[(ulong)token * nn + lane] = value;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* x = streams + (ulong)token * n * d;
    for (uint dd = tid; dd < d; dd += MIX_THREADS) {
        float acc = 0.0f;
        for (uint k = 0; k < n; ++k) {
            acc += pre[k] * x[(ulong)k * d + dd];
        }
        collapsed[(ulong)token * d + dd] = acc;
    }
}

// out[t][k][d] = post[t][k] · block[t][d] + Σ_j comb[t][j][k] · residual[t][j][d]
kernel void mhc_combine(
    constant MhcParams& p         [[buffer(3)]],
    device const float* post      [[buffer(6)]],
    device const float* comb      [[buffer(7)]],
    device const float* block_out [[buffer(9)]],   // [T][D]
    device const float* residual  [[buffer(10)]],  // [T][N·D]
    device float* out             [[buffer(11)]],  // [T][N·D]
    uint2 gid [[thread_position_in_grid]])
{
    const uint n = p.n_streams;
    const uint d = p.hidden;
    const uint idx = gid.x;
    if (idx >= n * d) {
        return;
    }
    const uint token = gid.y;
    const uint k = idx / d;
    const uint dd = idx - k * d;
    device const float* res = residual + (ulong)token * n * d;
    device const float* c = comb + (ulong)token * n * n;
    float acc = post[(ulong)token * n + k] * block_out[(ulong)token * d + dd];
    for (uint j = 0; j < n; ++j) {
        acc += c[j * n + k] * res[(ulong)j * d + dd];
    }
    out[(ulong)token * n * d + idx] = acc;
}

// out[t][k][d] = embed[t][d]
kernel void mhc_expand(
    constant MhcParams& p         [[buffer(3)]],
    device const float* embed     [[buffer(9)]],   // [T][D]
    device float* out             [[buffer(11)]],  // [T][N·D]
    uint2 gid [[thread_position_in_grid]])
{
    const uint n = p.n_streams;
    const uint d = p.hidden;
    if (gid.x >= n * d) {
        return;
    }
    const uint dd = gid.x % d;
    out[(ulong)gid.y * n * d + gid.x] = embed[(ulong)gid.y * d + dd];
}

// out[t][d] = (Σ_k streams[t][k][d]) / N
kernel void mhc_head_mean(
    constant MhcParams& p         [[buffer(3)]],
    device const float* streams   [[buffer(10)]],  // [T][N·D]
    device float* out             [[buffer(11)]],  // [T][D]
    uint2 gid [[thread_position_in_grid]])
{
    const uint n = p.n_streams;
    const uint d = p.hidden;
    if (gid.x >= d) {
        return;
    }
    device const float* x = streams + (ulong)gid.y * n * d;
    float acc = 0.0f;
    for (uint k = 0; k < n; ++k) {
        acc += x[(ulong)k * d + gid.x];
    }
    out[(ulong)gid.y * d + gid.x] = acc / float(n);
}
