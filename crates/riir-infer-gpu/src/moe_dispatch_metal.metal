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
// 2. `moe_expert_up`: grid (row blocks, slots, tokens). Gate/up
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
    device float* hidden_act         [[buffer(13)]],  // [n_tokens][slots][max(inter, shared_inter)]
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
    // The host sizes the scratch by slots = top_k (+1 only with a shared expert).
    const uint slots = p.top_k + (p.shared_inter > 0 ? 1u : 0u);
    device float* act = hidden_act + ((ulong)token * slots + slot) * stride;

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
    const uint slots = p.top_k + (p.shared_inter > 0 ? 1u : 0u);
    device const float* act = hidden_act + (ulong)token * slots * stride;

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

// ---------------------------------------------------------------------------
// Slice B — prefill: tokens grouped by expert, one matrix-tiled GEMM per
// expert over its token block. Passes (after `moe_route`):
// 4. `moe_group`: one threadgroup. Histogram of (token, slot) pairs per
//    group (routed experts 0..E, the shared expert is group E), prefix sum,
//    the pair list, a tile list of TM-row blocks, and the two indirect
//    dispatch argument triples. Pair order inside a group is irrelevant to
//    the result: every output row is its own dot products, so tile-mates do
//    not change it.
// 5. `moe_grouped_up`: indirect grid (column tiles, row tiles). One TM × TN
//    tile of gate and up per threadgroup over K = hidden, simdgroup 8×8
//    matrices, clamped SwiGLU into `hidden_act[pair]`.
// 6. `moe_grouped_down`: indirect grid (column tiles, row tiles). One TM × TN
//    tile of the down projection into `expert_out[pair]`.
// 7. `moe_combine`: out[t] = Σ_k w_k · expert_out[t, k] + expert_out[t, shared],
//    the same order as `moe_expert_down`, so no atomics and a fixed sum.

// Issue 1386: the grouped tile's row count is a compile-time switch — the
// host prepends `#define TILE_M 64` for the wide variant; the default
// posture keeps the Bench-1401 32-row tile.
#ifndef TILE_M
#define TILE_M 32
#endif
#define TILE_N 32
#define TILE_K 32
#define TILE_THREADS 128
#define MAX_GROUPS 513

// Quadrant layout of the TILE_M x TILE_N tile over the 4 simdgroups: two
// 16-row M strips split across an sg pair at TILE_M 32 (Bench-1401
// geometry), four 16-row strips, one per simdgroup covering both N halves,
// at TILE_M 64. N_BLOCKS is each simdgroup's 8x8 accumulator count along N.
#if TILE_M == 32
#define N_BLOCKS 2
#define SG_M0 ((sg >> 1) * 16)
#define SG_N0 ((sg & 1) * 16)
#elif TILE_M == 64
#define N_BLOCKS 4
#define SG_M0 (sg * 16)
#define SG_N0 0u
#else
#error "TILE_M must be 32 or 64"
#endif

struct Tile {
    uint group;
    uint begin;   // first index into the pair list
    uint end;     // one past the group's last pair
    uint pad;
};

kernel void moe_group(
    constant MoeParams& p            [[buffer(8)]],
    device const Route* routing      [[buffer(9)]],
    device uint* pairs               [[buffer(14)]],  // [n_tokens * slots]
    device Tile* tiles               [[buffer(15)]],
    device uint* indirect            [[buffer(16)]],  // up (x, y, z), down (x, y, z)
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint cursor[MAX_GROUPS];
    threadgroup uint offset[MAX_GROUPS + 1];
    threadgroup uint tile_offset[MAX_GROUPS + 1];

    const bool has_shared = p.shared_inter > 0;
    const uint slots = p.top_k + (has_shared ? 1u : 0u);
    const uint groups = p.n_experts + (has_shared ? 1u : 0u);
    const uint routed_pairs = p.n_tokens * p.top_k;

    for (uint g = tid; g < groups; g += THREADS) {
        atomic_store_explicit(&cursor[g], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < routed_pairs; i += THREADS) {
        atomic_fetch_add_explicit(&cursor[routing[i].expert], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint pair_total = 0;
        uint tile_total = 0;
        for (uint g = 0; g < groups; ++g) {
            const uint count = g < p.n_experts
                ? atomic_load_explicit(&cursor[g], memory_order_relaxed)
                : p.n_tokens;
            offset[g] = pair_total;
            tile_offset[g] = tile_total;
            pair_total += count;
            tile_total += (count + TILE_M - 1) / TILE_M;
        }
        offset[groups] = pair_total;
        tile_offset[groups] = tile_total;
        const uint up_width = max(p.inter, p.shared_inter);
        indirect[0] = (up_width + TILE_N - 1) / TILE_N;
        indirect[1] = tile_total;
        indirect[2] = 1;
        indirect[3] = (p.hidden + TILE_N - 1) / TILE_N;
        indirect[4] = tile_total;
        indirect[5] = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = tid; g < groups; g += THREADS) {
        atomic_store_explicit(&cursor[g], offset[g], memory_order_relaxed);
        const uint end = offset[g + 1];
        uint t = tile_offset[g];
        for (uint begin = offset[g]; begin < end; begin += TILE_M) {
            tiles[t++] = Tile{g, begin, end, 0u};
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < routed_pairs; i += THREADS) {
        const uint token = i / p.top_k;
        const uint slot = i - token * p.top_k;
        const uint position =
            atomic_fetch_add_explicit(&cursor[routing[i].expert], 1u, memory_order_relaxed);
        pairs[position] = token * slots + slot;
    }
    if (has_shared) {
        const uint base = offset[p.n_experts];
        for (uint t = tid; t < p.n_tokens; t += THREADS) {
            pairs[base + t] = t * slots + p.top_k;
        }
    }
}

// Accumulates a TILE_M × TILE_N block of A · Bᵀ over K, where A rows are
// gathered through `a_rows` (row stride a_stride) and B is a row-major
// [rows][K] matrix starting at row `n0`. Each of the 4 simdgroups owns a
// 16 × 16 quadrant as 2 × 2 8×8 accumulators. Out-of-range rows, columns
// and K entries load as zero.
template <typename AT, typename BT>
static void tile_matmul(
    device const AT* a, threadgroup const uint* a_rows, uint a_count, ulong a_stride,
    device const BT* b, uint n0, uint n_rows, uint k_len,
    threadgroup float* a_tile, threadgroup float* b_tile,
    thread simdgroup_float8x8 (&acc)[2][N_BLOCKS],
    uint tid, uint sg)
{
    const uint qm = SG_M0;
    const uint qn = SG_N0;
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < N_BLOCKS; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    for (uint k0 = 0; k0 < k_len; k0 += TILE_K) {
        for (uint e = tid; e < TILE_M * TILE_K; e += TILE_THREADS) {
            const uint r = e / TILE_K;
            const uint k = k0 + (e - r * TILE_K);
            a_tile[e] = (r < a_count && k < k_len)
                ? float(a[(ulong)a_rows[r] * a_stride + k]) : 0.0f;
            const uint n = n0 + r;
            b_tile[e] = (n < n_rows && k < k_len)
                ? float(b[(ulong)n * k_len + k]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < TILE_K; kk += 8) {
            simdgroup_float8x8 am[2];
            simdgroup_float8x8 bm[N_BLOCKS];
            for (uint i = 0; i < 2; ++i) {
                simdgroup_load(am[i], a_tile + (qm + i * 8) * TILE_K + kk, TILE_K);
            }
            for (uint j = 0; j < N_BLOCKS; ++j) {
                simdgroup_load(bm[j], b_tile + (qn + j * 8) * TILE_K + kk, TILE_K,
                               ulong2(0, 0), true);
            }
            for (uint i = 0; i < 2; ++i) {
                for (uint j = 0; j < N_BLOCKS; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], am[i], bm[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static void store_quadrant(
    threadgroup float* c_tile, thread simdgroup_float8x8 (&acc)[2][N_BLOCKS], uint sg)
{
    const uint qm = SG_M0;
    const uint qn = SG_N0;
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < N_BLOCKS; ++j) {
            simdgroup_store(acc[i][j], c_tile + (qm + i * 8) * TILE_N + qn + j * 8, TILE_N);
        }
    }
}

kernel void moe_grouped_up(
    device const float* x            [[buffer(0)]],
    device const WEIGHT_T* gate      [[buffer(3)]],
    device const WEIGHT_T* up        [[buffer(4)]],
    constant MoeParams& p            [[buffer(8)]],
    device const WEIGHT_T* sh_gate   [[buffer(10)]],
    device const WEIGHT_T* sh_up     [[buffer(11)]],
    device float* hidden_act         [[buffer(13)]],
    device const uint* pairs         [[buffer(14)]],
    device const Tile* tiles         [[buffer(15)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]])
{
    threadgroup float a_tile[TILE_M * TILE_K];
    threadgroup float b_tile[TILE_N * TILE_K];
    threadgroup float c_gate[TILE_M * TILE_N];
    threadgroup float c_up[TILE_M * TILE_N];
    threadgroup uint rows[TILE_M];

    const Tile tile = tiles[group.y];
    const bool shared = tile.group == p.n_experts;
    const uint n_rows = shared ? p.shared_inter : p.inter;
    const uint n0 = group.x * TILE_N;
    if (n0 >= n_rows) {
        return;
    }
    const uint slots = p.top_k + (p.shared_inter > 0 ? 1u : 0u);
    const uint count = min((uint)TILE_M, tile.end - tile.begin);
    if (tid < TILE_M) {
        // The pair's token is the A row; pad rows repeat row 0 and are masked.
        rows[tid] = tid < count ? pairs[tile.begin + tid] / slots : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const WEIGHT_T* g_base = shared ? sh_gate : gate + (ulong)tile.group * p.inter * p.hidden;
    device const WEIGHT_T* u_base = shared ? sh_up : up + (ulong)tile.group * p.inter * p.hidden;

    simdgroup_float8x8 acc[2][N_BLOCKS];
    tile_matmul(x, rows, count, p.hidden, g_base, n0, n_rows, p.hidden, a_tile, b_tile, acc, tid, sg);
    store_quadrant(c_gate, acc, sg);
    tile_matmul(x, rows, count, p.hidden, u_base, n0, n_rows, p.hidden, a_tile, b_tile, acc, tid, sg);
    store_quadrant(c_up, acc, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint stride = max(p.inter, p.shared_inter);
    for (uint e = tid; e < TILE_M * TILE_N; e += TILE_THREADS) {
        const uint r = e / TILE_N;
        const uint n = n0 + (e - r * TILE_N);
        if (r < count && n < n_rows) {
            const uint pair = pairs[tile.begin + r];
            hidden_act[(ulong)pair * stride + n] = clamped_swiglu(c_gate[e], c_up[e], p.swiglu_limit);
        }
    }
}

kernel void moe_grouped_down(
    device const WEIGHT_T* down      [[buffer(5)]],
    constant MoeParams& p            [[buffer(8)]],
    device const WEIGHT_T* sh_down   [[buffer(12)]],
    device const float* hidden_act   [[buffer(13)]],
    device const uint* pairs         [[buffer(14)]],
    device const Tile* tiles         [[buffer(15)]],
    device float* expert_out         [[buffer(17)]],  // [n_tokens * slots][hidden]
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]])
{
    threadgroup float a_tile[TILE_M * TILE_K];
    threadgroup float b_tile[TILE_N * TILE_K];
    threadgroup float c_tile[TILE_M * TILE_N];
    threadgroup uint rows[TILE_M];

    const Tile tile = tiles[group.y];
    const bool shared = tile.group == p.n_experts;
    const uint k_len = shared ? p.shared_inter : p.inter;
    const uint n0 = group.x * TILE_N;
    const uint count = min((uint)TILE_M, tile.end - tile.begin);
    if (tid < TILE_M) {
        rows[tid] = tid < count ? pairs[tile.begin + tid] : pairs[tile.begin];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const WEIGHT_T* d_base = shared ? sh_down : down + (ulong)tile.group * p.hidden * p.inter;
    const uint stride = max(p.inter, p.shared_inter);

    simdgroup_float8x8 acc[2][N_BLOCKS];
    tile_matmul(hidden_act, rows, count, stride, d_base, n0, p.hidden, k_len, a_tile, b_tile, acc, tid, sg);
    store_quadrant(c_tile, acc, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < TILE_M * TILE_N; e += TILE_THREADS) {
        const uint r = e / TILE_N;
        const uint n = n0 + (e - r * TILE_N);
        if (r < count && n < p.hidden) {
            expert_out[(ulong)rows[r] * p.hidden + n] = c_tile[e];
        }
    }
}

kernel void moe_combine(
    device float* out                [[buffer(7)]],
    constant MoeParams& p            [[buffer(8)]],
    device const Route* routing      [[buffer(9)]],
    device const float* expert_out   [[buffer(17)]],
    uint2 position [[thread_position_in_grid]])
{
    const uint row = position.x;
    const uint token = position.y;
    if (row >= p.hidden || token >= p.n_tokens) {
        return;
    }
    const bool has_shared = p.shared_inter > 0;
    const uint slots = p.top_k + (has_shared ? 1u : 0u);
    device const Route* route = routing + (ulong)token * p.top_k;
    device const float* y = expert_out + (ulong)token * slots * p.hidden + row;
    float total = 0.0f;
    for (uint k = 0; k < p.top_k; ++k) {
        total = fma(route[k].weight, y[(ulong)k * p.hidden], total);
    }
    if (has_shared) {
        total += y[(ulong)p.top_k * p.hidden];
    }
    out[(ulong)token * p.hidden + row] = total;
}
