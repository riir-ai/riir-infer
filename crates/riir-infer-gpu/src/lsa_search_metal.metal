// Plan 627 / Issue 1387 — the LSA flat threshold top-k search on Metal,
// batched over queries. The GPU arm of riir-infer-core
// `lsa_bucket::search_pooled_into` (App. F shape), same semantics:
//   1. score every bucket centroid against the query;
//   2. shortlist the buckets scoring ≥ θ − δ; when their members number
//      fewer than top_k, scan every bucket instead (the counted fallback);
//   3. rescore each shortlisted member against the query;
//   4. select the top_k of the packed key (ordered score bits ‖ ~id), so
//      equal scores settle to the lower pooled id, and emit them best-first.
//
// Dot products fold sequentially over the dimension with contraction off,
// the CPU oracle's exact arithmetic, so scores and selections are
// bit-identical to it rather than merely close.
//
// Two passes:
// - `lsa_centroid_scores`: grid (bucket blocks, query blocks); each thread
//   scores one bucket against QUERY_BLOCK queries staged in threadgroup
//   memory, so a centroid row is read once per block, not once per query.
// - `lsa_select`: one threadgroup per query — shortlist count + fallback,
//   candidate rescore into the query's device list, an MSB radix select of
//   the k-th largest key (8 passes of 8 bits over unique 64-bit keys), then
//   a gather of the keys ≥ it and a bitonic sort in threadgroup memory.

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

#define SCORE_THREADS 256
#define QUERY_BLOCK 8
#define SELECT_THREADS 1024
#define MAX_DIM 256
#define MAX_TOP_K 2048
#define RADIX_BINS 256

struct LsaParams {
    uint dim;
    uint n_buckets;
    uint n_pooled;
    uint n_queries;
    uint top_k;
    uint candidate_stride;   // per-query capacity of the candidate list (= n_pooled)
    float floor;             // θ − δ
    uint pad;
};

struct LsaMeta {
    uint n_selected;
    uint fallback;
};

kernel void lsa_centroid_scores(
    device const float* queries    [[buffer(0)]],   // [n_queries][dim]
    device const float* centroids  [[buffer(1)]],   // [n_buckets][dim]
    device float* scores           [[buffer(5)]],   // [n_queries][n_buckets]
    constant LsaParams& p          [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float staged[QUERY_BLOCK * MAX_DIM];
    const uint q0 = group.y * QUERY_BLOCK;
    const uint n_block = min((uint)QUERY_BLOCK, p.n_queries - q0);
    for (uint e = tid; e < n_block * p.dim; e += SCORE_THREADS) {
        staged[e] = queries[(ulong)q0 * p.dim + e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint bucket = group.x * SCORE_THREADS + tid;
    if (bucket >= p.n_buckets) {
        return;
    }
    device const float* row = centroids + (ulong)bucket * p.dim;
    float acc[QUERY_BLOCK];
    for (uint j = 0; j < QUERY_BLOCK; ++j) {
        acc[j] = 0.0f;
    }
    for (uint d = 0; d < p.dim; ++d) {
        const float w = row[d];
        for (uint j = 0; j < QUERY_BLOCK; ++j) {
            acc[j] += staged[j * p.dim + d] * w;
        }
    }
    for (uint j = 0; j < n_block; ++j) {
        scores[(ulong)(q0 + j) * p.n_buckets + bucket] = acc[j];
    }
}

static uint ordered_bits(float s) {
    const uint b = as_type<uint>(s);
    return (b & 0x80000000u) == 0 ? (b | 0x80000000u) : ~b;
}

static uint block_sum(uint value, threadgroup uint* partial, uint lane, uint sg) {
    const uint group_sum = simd_sum(value);
    if (lane == 0) {
        partial[sg] = group_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total = 0;
    for (uint s = 0; s < SELECT_THREADS / 32; ++s) {
        total += partial[s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

kernel void lsa_select(
    device const float* queries    [[buffer(0)]],
    device const uint* offsets     [[buffer(2)]],   // [n_buckets + 1]
    device const uint* members     [[buffer(3)]],   // [n_pooled]
    device const float* pooled     [[buffer(4)]],   // [n_pooled][dim]
    device const float* scores     [[buffer(5)]],
    device ulong* candidates       [[buffer(6)]],   // [n_queries][candidate_stride]
    device uint* out_ids           [[buffer(7)]],   // [n_queries][top_k]
    constant LsaParams& p          [[buffer(8)]],
    device LsaMeta* meta           [[buffer(9)]],   // [n_queries]
    uint query [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float q[MAX_DIM];
    threadgroup uint partial[SELECT_THREADS / 32];
    threadgroup atomic_uint counter;
    threadgroup atomic_uint histogram[RADIX_BINS];
    threadgroup ulong selected[MAX_TOP_K];
    threadgroup ulong prefix_shared;
    threadgroup uint need_shared;

    for (uint d = tid; d < p.dim; d += SELECT_THREADS) {
        q[d] = queries[(ulong)query * p.dim + d];
    }
    if (tid == 0) {
        atomic_store_explicit(&counter, 0u, memory_order_relaxed);
    }
    device const float* score_row = scores + (ulong)query * p.n_buckets;

    uint local = 0;
    for (uint b = tid; b < p.n_buckets; b += SELECT_THREADS) {
        if (score_row[b] >= p.floor) {
            local += offsets[b + 1] - offsets[b];
        }
    }
    // block_sum's barriers also publish q and the counter reset.
    const uint shortlist_members = block_sum(local, partial, lane, sg);
    const bool fallback = shortlist_members < p.top_k;

    device ulong* cand = candidates + (ulong)query * p.candidate_stride;
    for (uint b = tid; b < p.n_buckets; b += SELECT_THREADS) {
        if (!fallback && !(score_row[b] >= p.floor)) {
            continue;
        }
        for (uint m = offsets[b]; m < offsets[b + 1]; ++m) {
            const uint id = members[m];
            device const float* row = pooled + (ulong)id * p.dim;
            float acc = 0.0f;
            for (uint d = 0; d < p.dim; ++d) {
                acc += q[d] * row[d];
            }
            const ulong key = ((ulong)ordered_bits(acc) << 32) | (ulong)(0xFFFFFFFFu - id);
            const uint slot = atomic_fetch_add_explicit(&counter, 1u, memory_order_relaxed);
            cand[slot] = key;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    const uint n_candidates = atomic_load_explicit(&counter, memory_order_relaxed);
    const uint n_selected = min(n_candidates, p.top_k);

    // The k-th largest key: every candidate when they number ≤ top_k (the
    // threshold is then the smallest possible key), else the radix select.
    ulong threshold = 0;
    if (n_candidates > p.top_k) {
        if (tid == 0) {
            prefix_shared = 0;
            need_shared = p.top_k;
        }
        for (int shift = 56; shift >= 0; shift -= 8) {
            for (uint i = tid; i < RADIX_BINS; i += SELECT_THREADS) {
                atomic_store_explicit(&histogram[i], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const ulong prefix = prefix_shared;
            // Keys whose bits above `shift + 8` equal the prefix so far.
            const ulong high_mask = shift == 56 ? 0ul : ~((1ul << (shift + 8)) - 1ul);
            for (uint i = tid; i < n_candidates; i += SELECT_THREADS) {
                const ulong key = cand[i];
                if ((key & high_mask) == prefix) {
                    atomic_fetch_add_explicit(&histogram[(key >> shift) & 0xFFul], 1u,
                                              memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                uint need = need_shared;
                uint bin = RADIX_BINS - 1;
                for (;; --bin) {
                    const uint count = atomic_load_explicit(&histogram[bin], memory_order_relaxed);
                    if (count >= need || bin == 0) {
                        break;
                    }
                    need -= count;
                }
                need_shared = need;
                prefix_shared = prefix | ((ulong)bin << shift);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threshold = prefix_shared;
    }

    // Gather the selected keys (exactly n_selected: keys are unique), pad
    // to a power of two with 0 (below every real key) and sort descending.
    if (tid == 0) {
        atomic_store_explicit(&counter, 0u, memory_order_relaxed);
    }
    uint width = 1;
    while (width < n_selected) {
        width <<= 1;
    }
    for (uint i = tid; i < width; i += SELECT_THREADS) {
        selected[i] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n_candidates; i += SELECT_THREADS) {
        const ulong key = cand[i];
        if (key >= threshold) {
            const uint slot = atomic_fetch_add_explicit(&counter, 1u, memory_order_relaxed);
            selected[slot] = key;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint size = 2; size <= width; size <<= 1) {
        for (uint stride = size >> 1; stride > 0; stride >>= 1) {
            for (uint i = tid; i < width; i += SELECT_THREADS) {
                const uint partner = i ^ stride;
                if (partner > i) {
                    const bool descending = (i & size) == 0;
                    const ulong a = selected[i];
                    const ulong b = selected[partner];
                    if ((a < b) == descending) {
                        selected[i] = b;
                        selected[partner] = a;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    device uint* ids = out_ids + (ulong)query * p.top_k;
    for (uint i = tid; i < n_selected; i += SELECT_THREADS) {
        ids[i] = 0xFFFFFFFFu - (uint)(selected[i] & 0xFFFFFFFFul);
    }
    if (tid == 0) {
        meta[query] = LsaMeta{n_selected, fallback ? 1u : 0u};
    }
}
