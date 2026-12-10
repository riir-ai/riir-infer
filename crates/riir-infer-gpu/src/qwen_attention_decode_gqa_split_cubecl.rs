//! Issue 1262 T1d Stage 1 — the GQA-grouped split-K flash decode arm.
//!
//! Stage 0 (bmo exclusive `01a25fdd`, verdict landed `e00603db`) named the
//! lever: at the scored ctx≈2048 posture the decode attention family runs the
//! Issue-831 split+combine PAIR, and each `(head, split)` workgroup re-reads
//! its KV lane's slice — with 24 query heads over 4 KV lanes the ACTUAL slice
//! traffic is 6× DISTINCT. The pre-registered ACTUAL-vs-DISTINCT mapping fired
//! (campaign OPENED): eliminate the 6× redundant reads.
//!
//! **The arm**: grid `(n_kv, n_splits)` instead of `(n_head, n_splits)` — one
//! workgroup per `(kv_lane, split)` holds ALL 6 group heads' online-softmax
//! state and walks the SAME tile loop ONCE, sharing every K-row load across
//! the 6 score dots and every V-row load across the 6 output-dim
//! accumulators. `GROUP = n_head / n_kv = 6` is the league geometry class
//! (Bonsai-2.5: 24 heads / 4 KV lanes / hd 256); the dispatch gate refuses
//! every other geometry (byte-identical incumbent there — no claim made).
//!
//! **Bit-identity by construction** (the G1 fixture pins it, no tolerance
//! class): per head, every floating-point op is the incumbent split kernel's
//! own sequence on the same values — the 4-chain K-dot with its fixed fold
//! `((d0+d1)+(d2+d3))*scale`, the tile max (exact regardless of tree; the
//! shared tree shape is preserved per slice anyway), the same softmax rescale
//! and weight forms, the 4-chain V-accumulate with its
//! `(acc0+acc1)+(acc2+acc3)` / `(ts0+ts1)+(ts2+ts3)` folds, and the same
//! per-split partial write. The partials layout is unchanged (head-major
//! `(m, l, out[hd])` slots), so the COMBINE KERNEL IS UNTOUCHED — the arm
//! swaps only the split pass.
//!
//! **Scope honesty (the Stage-0 fold's own row)**: the win scales with KV
//! depth — a ctx2048-margin lever, not tg128 ground (≤512 ctx rides the
//! split-OFF single kernel). **Byte-formula disclosure**: the Stage-0 GB/s
//! figure assumed f16 KV (2 B/elem); the cache is f32 (4 B/elem —
//! `kv_cache_zeros` is `Vec<f32>`), so the printed 920 GB/s actual is ~1.8
//! TB/s on true bytes — above the quoted ~1.7 TB/s in-posture class, which
//! implies part of the 6× redundancy was already L2-served. The
//! held-bandwidth lever price (~0.73 ms/tok ≈ 4.6% of ALL) is scale-invariant,
//! but the REALIZED win is bounded by the DRAM (not L2) share — the Stage-2
//! in-posture screen prices the truth. This arm is OCCUPANCY-CLASS (6× fewer
//! workgroups, ~6× deeper per-thread state) and owes that screen BEFORE any
//! exclusive GOAT window (the Bench-1312 third-form law).
//!
//! **Numerics law**: the Issue-831 header's split/merge tolerance class
//! governs the split-vs-single merge — NOT here: the arm preserves the split
//! incumbent's per-head op order exactly, so bit-identity holds and the G1
//! fixture pins EXACT equality (the C1 blockcontig-G1 shape).
//!
//! Env (the env-switch law): `RIIR_ATTN_GQA_SPLIT` is PROMOTE-ONLY — arms on
//! the exact literals "1"/"on"/"true" (case-insensitive); unset or anything
//! else = the incumbent byte-identical. `set_attn_gqa_split` is the A/B
//! harness override (one process, one load — the Issue-619 lesson);
//! `ATTN_GQA_SPLIT_LAUNCHES` / [`attn_gqa_split_launch_count`] is the
//! vacuous-guard counter (outputs are bit-identical, ONLY the counter proves
//! reach — the Issue-1124 T1.5 law; the in-posture cells assert +N exact).

#[cfg(feature = "cubecl_runtime")]
use cubecl::prelude::*;
#[cfg(feature = "cubecl_runtime")]
use cubecl::server::Handle;

// GROUP is hardcoded to the league geometry class (n_head / n_kv == 6). The
// dispatch gate refuses every other geometry, and the launcher asserts the
// contract — a non-6:1 call mis-maps heads to lanes (kv_off is per-LANE), so
// the guard is load-bearing, not cosmetic.
const GROUP: u32 = 6;
/// Workgroup slice stride in smem: the incumbent allocates 256 f32 (the
/// full-cube coverage law, Issue 654); the arm keeps 256 per head regardless
/// of `head_dim` so hd ≤ 256 geometries index identically.
const SMEM_SLICE: u32 = 256;
const SMEM_TOTAL: usize = (GROUP as usize) * (SMEM_SLICE as usize);

/// GQA-grouped split partial pass — the arm kernel.
///
/// One workgroup `(lane_idx, split_idx)` serves heads
/// `[lane_idx*GROUP, lane_idx*GROUP+GROUP)` — all one KV lane (requires
/// `n_head == n_kv_head * GROUP`; the launcher asserts it). The tile loop,
/// the max-reduction tree, the online-softmax updates, the weight form and
/// the 4-chain V-accumulate are the incumbent
/// `qwen_attention_decode_gated_split_f32`'s VERBATIM per-head sequences;
/// only the loads are shared across the group's heads (a load produces the
/// same bytes wherever it is issued — it cannot move a bit of arithmetic).
///
/// K-dot shape (Issue 831 residual): the thread-per-position serial dot keeps
/// its 4 independent accumulator chains; the arm interleaves 6 heads' chains
/// over the SAME 4 shared K loads, so the load count per thread drops 6×
/// while every head's chain order is unchanged.
#[cfg(feature = "cubecl_runtime")]
#[allow(clippy::assign_op_pattern, reason = "CubeCL macro expansion")]
#[cube(launch_unchecked)]
fn qwen_attention_decode_gqa_split_f32(
    query: &[f32],
    key_cache: &[f32],
    value_cache: &[f32],
    partials: &mut [f32],
    params: &[f32],
) {
    let head_dim = params[0usize] as u32;
    let n_head = params[1usize] as u32;
    let n_kv_head = params[2usize] as u32;
    let n_positions = params[3usize] as u32;
    let scale = params[4usize];
    let split_len = params[5usize] as u32;
    let n_splits = params[6usize] as u32;

    let lane_idx = CUBE_POS_X;
    let split_idx = CUBE_POS_Y;
    let tid = UNIT_POS;

    let head_base = lane_idx * GROUP;
    let last_head = head_base + GROUP - 1u32;
    if last_head >= n_head {
        terminate!();
    }

    let split_base = split_idx * split_len;
    let pstride = head_dim + 2u32;
    let pbase_0 = ((head_base * n_splits + split_idx) * pstride) as usize;
    let pbase_1 = (((head_base + 1u32) * n_splits + split_idx) * pstride) as usize;
    let pbase_2 = (((head_base + 2u32) * n_splits + split_idx) * pstride) as usize;
    let pbase_3 = (((head_base + 3u32) * n_splits + split_idx) * pstride) as usize;
    let pbase_4 = (((head_base + 4u32) * n_splits + split_idx) * pstride) as usize;
    let pbase_5 = (((head_base + 5u32) * n_splits + split_idx) * pstride) as usize;

    if split_base >= n_positions {
        // Over-dispatched split (unreachable with host-side geometry — guarded
        // anyway): write EMPTY partials for every served head (m = -inf,
        // l = 0, out = 0) so the combine's log-sum-exp merge contributes
        // exactly nothing and no stale buffer byte can leak in. Same contract
        // as the incumbent split kernel's guard, ×GROUP slots.
        if tid == 0u32 {
            partials[pbase_0] = f32::new(-1e30f32);
            partials[pbase_0 + 1usize] = f32::new(0.0f32);
            partials[pbase_1] = f32::new(-1e30f32);
            partials[pbase_1 + 1usize] = f32::new(0.0f32);
            partials[pbase_2] = f32::new(-1e30f32);
            partials[pbase_2 + 1usize] = f32::new(0.0f32);
            partials[pbase_3] = f32::new(-1e30f32);
            partials[pbase_3 + 1usize] = f32::new(0.0f32);
            partials[pbase_4] = f32::new(-1e30f32);
            partials[pbase_4 + 1usize] = f32::new(0.0f32);
            partials[pbase_5] = f32::new(-1e30f32);
            partials[pbase_5 + 1usize] = f32::new(0.0f32);
        }
        if tid < head_dim {
            let out_slot = (pbase_0 + 2usize) + tid as usize;
            partials[out_slot] = f32::new(0.0f32);
            partials[out_slot + pbase_1 - pbase_0] = f32::new(0.0f32);
            partials[out_slot + pbase_2 - pbase_0] = f32::new(0.0f32);
            partials[out_slot + pbase_3 - pbase_0] = f32::new(0.0f32);
            partials[out_slot + pbase_4 - pbase_0] = f32::new(0.0f32);
            partials[out_slot + pbase_5 - pbase_0] = f32::new(0.0f32);
        }
        terminate!();
    }

    let kv_stride = n_kv_head * head_dim;
    // The whole group shares ONE KV lane — the traffic lever. Valid iff
    // n_head == n_kv_head * GROUP (the launcher's contract): every served
    // head's floor-division mapping lands on lane_idx.
    let kv_off = lane_idx * head_dim;
    let q0_off = head_base * head_dim;
    let q1_off = (head_base + 1u32) * head_dim;
    let q2_off = (head_base + 2u32) * head_dim;
    let q3_off = (head_base + 3u32) * head_dim;
    let q4_off = (head_base + 4u32) * head_dim;
    let q5_off = (head_base + 5u32) * head_dim;
    let valid_dim = tid < head_dim;
    let split_end = (split_base + split_len).min(n_positions);

    let mut smem = Shared::<[f32]>::new_slice(SMEM_TOTAL);

    // Per-head online-softmax state — the incumbent's three registers ×GROUP.
    let mut run_max_0 = f32::new(-1e30f32);
    let mut run_sum_0 = f32::new(0.0f32);
    let mut run_out_0 = f32::new(0.0f32);
    let mut run_max_1 = f32::new(-1e30f32);
    let mut run_sum_1 = f32::new(0.0f32);
    let mut run_out_1 = f32::new(0.0f32);
    let mut run_max_2 = f32::new(-1e30f32);
    let mut run_sum_2 = f32::new(0.0f32);
    let mut run_out_2 = f32::new(0.0f32);
    let mut run_max_3 = f32::new(-1e30f32);
    let mut run_sum_3 = f32::new(0.0f32);
    let mut run_out_3 = f32::new(0.0f32);
    let mut run_max_4 = f32::new(-1e30f32);
    let mut run_sum_4 = f32::new(0.0f32);
    let mut run_out_4 = f32::new(0.0f32);
    let mut run_max_5 = f32::new(-1e30f32);
    let mut run_sum_5 = f32::new(0.0f32);
    let mut run_out_5 = f32::new(0.0f32);

    let n_tiles = split_end.div_ceil(head_dim);
    let first_tile = split_base / head_dim;

    let mut tile = first_tile;
    while tile < n_tiles {
        let tile_base = tile * head_dim;
        let pos = tile_base + tid;
        let valid_pos = pos < split_end;

        // ── Phase 1: thread-per-position K-dot, 4 independent chains per head
        // (24 chains over the SAME 4 shared K loads). Per head the chain
        // assignment and fold are the incumbent's verbatim.
        let mut s0 = f32::new(-1e30f32);
        let mut s1 = f32::new(-1e30f32);
        let mut s2 = f32::new(-1e30f32);
        let mut s3 = f32::new(-1e30f32);
        let mut s4 = f32::new(-1e30f32);
        let mut s5 = f32::new(-1e30f32);
        if valid_pos {
            let k_base = pos * kv_stride + kv_off;
            let mut d00 = f32::new(0.0f32);
            let mut d01 = f32::new(0.0f32);
            let mut d02 = f32::new(0.0f32);
            let mut d03 = f32::new(0.0f32);
            let mut d10 = f32::new(0.0f32);
            let mut d11 = f32::new(0.0f32);
            let mut d12 = f32::new(0.0f32);
            let mut d13 = f32::new(0.0f32);
            let mut d20 = f32::new(0.0f32);
            let mut d21 = f32::new(0.0f32);
            let mut d22 = f32::new(0.0f32);
            let mut d23 = f32::new(0.0f32);
            let mut d30 = f32::new(0.0f32);
            let mut d31 = f32::new(0.0f32);
            let mut d32 = f32::new(0.0f32);
            let mut d33 = f32::new(0.0f32);
            let mut d40 = f32::new(0.0f32);
            let mut d41 = f32::new(0.0f32);
            let mut d42 = f32::new(0.0f32);
            let mut d43 = f32::new(0.0f32);
            let mut d50 = f32::new(0.0f32);
            let mut d51 = f32::new(0.0f32);
            let mut d52 = f32::new(0.0f32);
            let mut d53 = f32::new(0.0f32);
            let mut d = 0u32;
            while d + 4u32 <= head_dim {
                let k0 = key_cache[(k_base + d) as usize];
                let k1 = key_cache[(k_base + d + 1u32) as usize];
                let k2 = key_cache[(k_base + d + 2u32) as usize];
                let k3 = key_cache[(k_base + d + 3u32) as usize];
                d00 += query[(q0_off + d) as usize] * k0;
                d01 += query[(q0_off + d + 1u32) as usize] * k1;
                d02 += query[(q0_off + d + 2u32) as usize] * k2;
                d03 += query[(q0_off + d + 3u32) as usize] * k3;
                d10 += query[(q1_off + d) as usize] * k0;
                d11 += query[(q1_off + d + 1u32) as usize] * k1;
                d12 += query[(q1_off + d + 2u32) as usize] * k2;
                d13 += query[(q1_off + d + 3u32) as usize] * k3;
                d20 += query[(q2_off + d) as usize] * k0;
                d21 += query[(q2_off + d + 1u32) as usize] * k1;
                d22 += query[(q2_off + d + 2u32) as usize] * k2;
                d23 += query[(q2_off + d + 3u32) as usize] * k3;
                d30 += query[(q3_off + d) as usize] * k0;
                d31 += query[(q3_off + d + 1u32) as usize] * k1;
                d32 += query[(q3_off + d + 2u32) as usize] * k2;
                d33 += query[(q3_off + d + 3u32) as usize] * k3;
                d40 += query[(q4_off + d) as usize] * k0;
                d41 += query[(q4_off + d + 1u32) as usize] * k1;
                d42 += query[(q4_off + d + 2u32) as usize] * k2;
                d43 += query[(q4_off + d + 3u32) as usize] * k3;
                d50 += query[(q5_off + d) as usize] * k0;
                d51 += query[(q5_off + d + 1u32) as usize] * k1;
                d52 += query[(q5_off + d + 2u32) as usize] * k2;
                d53 += query[(q5_off + d + 3u32) as usize] * k3;
                d += 4u32;
            }
            while d < head_dim {
                let k = key_cache[(k_base + d) as usize];
                d00 += query[(q0_off + d) as usize] * k;
                d10 += query[(q1_off + d) as usize] * k;
                d20 += query[(q2_off + d) as usize] * k;
                d30 += query[(q3_off + d) as usize] * k;
                d40 += query[(q4_off + d) as usize] * k;
                d50 += query[(q5_off + d) as usize] * k;
                d += 1u32;
            }
            s0 = ((d00 + d01) + (d02 + d03)) * scale;
            s1 = ((d10 + d11) + (d12 + d13)) * scale;
            s2 = ((d20 + d21) + (d22 + d23)) * scale;
            s3 = ((d30 + d31) + (d32 + d33)) * scale;
            s4 = ((d40 + d41) + (d42 + d43)) * scale;
            s5 = ((d50 + d51) + (d52 + d53)) * scale;
        }
        smem[tid as usize] = s0;
        smem[(SMEM_SLICE + tid) as usize] = s1;
        smem[((2u32 * SMEM_SLICE) + tid) as usize] = s2;
        smem[((3u32 * SMEM_SLICE) + tid) as usize] = s3;
        smem[((4u32 * SMEM_SLICE) + tid) as usize] = s4;
        smem[((5u32 * SMEM_SLICE) + tid) as usize] = s5;
        sync_cube();

        // ── Phase 2: the incumbent's max-reduction tree, run per slice —
        // interleaved across the 6 slices with ONE sync per stride step (the
        // slice ranges are disjoint, so a step has no intra-slice race). Max
        // is exact, so the per-head VALUE is tree-invariant anyway; the shape
        // is preserved for transcription faithfulness.
        if head_dim > 128u32 {
            let mut h = 0u32;
            while h < GROUP {
                let base = h * SMEM_SLICE;
                if tid < 128u32
                    && smem[(base + (tid + 128u32)) as usize] > smem[(base + tid) as usize]
                {
                    smem[(base + tid) as usize] = smem[(base + (tid + 128u32)) as usize];
                }
                h += 1u32;
            }
            sync_cube();
        }
        let mut stride = 64u32;
        while stride > 0u32 {
            let mut h = 0u32;
            while h < GROUP {
                let base = h * SMEM_SLICE;
                if tid < stride
                    && smem[(base + (tid + stride)) as usize] > smem[(base + tid) as usize]
                {
                    smem[(base + tid) as usize] = smem[(base + (tid + stride)) as usize];
                }
                h += 1u32;
            }
            sync_cube();
            stride /= 2u32;
        }

        let tile_max_0 = smem[0usize];
        let tile_max_1 = smem[SMEM_SLICE as usize];
        let tile_max_2 = smem[(2u32 * SMEM_SLICE) as usize];
        let tile_max_3 = smem[(3u32 * SMEM_SLICE) as usize];
        let tile_max_4 = smem[(4u32 * SMEM_SLICE) as usize];
        let tile_max_5 = smem[(5u32 * SMEM_SLICE) as usize];
        // Issue 715 race (a): the weight phase overwrites slice 0 while
        // slower lanes may still be reading the tile maxes — same guard.
        sync_cube();

        // ── Phase 3: per-head softmax rescale + weight. Register-local state,
        // private smem slots — no cross-head ordering hazard, ONE sync.
        let new_max_0 = if tile_max_0 > run_max_0 {
            tile_max_0
        } else {
            run_max_0
        };
        let exp_prev_0 = (run_max_0 - new_max_0).exp();
        let exp_tile_0 = (tile_max_0 - new_max_0).exp();
        run_sum_0 = run_sum_0 * exp_prev_0;
        run_out_0 = run_out_0 * exp_prev_0;
        run_max_0 = new_max_0;
        if valid_pos {
            smem[tid as usize] = exp_tile_0 * (s0 - tile_max_0).exp();
        } else {
            smem[tid as usize] = f32::new(0.0f32);
        }
        let new_max_1 = if tile_max_1 > run_max_1 {
            tile_max_1
        } else {
            run_max_1
        };
        let exp_prev_1 = (run_max_1 - new_max_1).exp();
        let exp_tile_1 = (tile_max_1 - new_max_1).exp();
        run_sum_1 = run_sum_1 * exp_prev_1;
        run_out_1 = run_out_1 * exp_prev_1;
        run_max_1 = new_max_1;
        if valid_pos {
            smem[(SMEM_SLICE + tid) as usize] = exp_tile_1 * (s1 - tile_max_1).exp();
        } else {
            smem[(SMEM_SLICE + tid) as usize] = f32::new(0.0f32);
        }
        let new_max_2 = if tile_max_2 > run_max_2 {
            tile_max_2
        } else {
            run_max_2
        };
        let exp_prev_2 = (run_max_2 - new_max_2).exp();
        let exp_tile_2 = (tile_max_2 - new_max_2).exp();
        run_sum_2 = run_sum_2 * exp_prev_2;
        run_out_2 = run_out_2 * exp_prev_2;
        run_max_2 = new_max_2;
        if valid_pos {
            smem[((2u32 * SMEM_SLICE) + tid) as usize] = exp_tile_2 * (s2 - tile_max_2).exp();
        } else {
            smem[((2u32 * SMEM_SLICE) + tid) as usize] = f32::new(0.0f32);
        }
        let new_max_3 = if tile_max_3 > run_max_3 {
            tile_max_3
        } else {
            run_max_3
        };
        let exp_prev_3 = (run_max_3 - new_max_3).exp();
        let exp_tile_3 = (tile_max_3 - new_max_3).exp();
        run_sum_3 = run_sum_3 * exp_prev_3;
        run_out_3 = run_out_3 * exp_prev_3;
        run_max_3 = new_max_3;
        if valid_pos {
            smem[((3u32 * SMEM_SLICE) + tid) as usize] = exp_tile_3 * (s3 - tile_max_3).exp();
        } else {
            smem[((3u32 * SMEM_SLICE) + tid) as usize] = f32::new(0.0f32);
        }
        let new_max_4 = if tile_max_4 > run_max_4 {
            tile_max_4
        } else {
            run_max_4
        };
        let exp_prev_4 = (run_max_4 - new_max_4).exp();
        let exp_tile_4 = (tile_max_4 - new_max_4).exp();
        run_sum_4 = run_sum_4 * exp_prev_4;
        run_out_4 = run_out_4 * exp_prev_4;
        run_max_4 = new_max_4;
        if valid_pos {
            smem[((4u32 * SMEM_SLICE) + tid) as usize] = exp_tile_4 * (s4 - tile_max_4).exp();
        } else {
            smem[((4u32 * SMEM_SLICE) + tid) as usize] = f32::new(0.0f32);
        }
        let new_max_5 = if tile_max_5 > run_max_5 {
            tile_max_5
        } else {
            run_max_5
        };
        let exp_prev_5 = (run_max_5 - new_max_5).exp();
        let exp_tile_5 = (tile_max_5 - new_max_5).exp();
        run_sum_5 = run_sum_5 * exp_prev_5;
        run_out_5 = run_out_5 * exp_prev_5;
        run_max_5 = new_max_5;
        if valid_pos {
            smem[((5u32 * SMEM_SLICE) + tid) as usize] = exp_tile_5 * (s5 - tile_max_5).exp();
        } else {
            smem[((5u32 * SMEM_SLICE) + tid) as usize] = f32::new(0.0f32);
        }
        sync_cube();

        // ── Phase 4: V-accumulate + weight sum. The 4 V-row loads per step
        // are SHARED across the 6 heads (the traffic lever); per head the
        // 4-chain accumulate and both folds are the incumbent's verbatim.
        let valid_n = head_dim.min(split_end.saturating_sub(tile_base));
        let mut t00 = f32::new(0.0f32);
        let mut t01 = f32::new(0.0f32);
        let mut t02 = f32::new(0.0f32);
        let mut t03 = f32::new(0.0f32);
        let mut t10 = f32::new(0.0f32);
        let mut t11 = f32::new(0.0f32);
        let mut t12 = f32::new(0.0f32);
        let mut t13 = f32::new(0.0f32);
        let mut t20 = f32::new(0.0f32);
        let mut t21 = f32::new(0.0f32);
        let mut t22 = f32::new(0.0f32);
        let mut t23 = f32::new(0.0f32);
        let mut t30 = f32::new(0.0f32);
        let mut t31 = f32::new(0.0f32);
        let mut t32 = f32::new(0.0f32);
        let mut t33 = f32::new(0.0f32);
        let mut t40 = f32::new(0.0f32);
        let mut t41 = f32::new(0.0f32);
        let mut t42 = f32::new(0.0f32);
        let mut t43 = f32::new(0.0f32);
        let mut t50 = f32::new(0.0f32);
        let mut t51 = f32::new(0.0f32);
        let mut t52 = f32::new(0.0f32);
        let mut t53 = f32::new(0.0f32);
        let mut a00 = f32::new(0.0f32);
        let mut a01 = f32::new(0.0f32);
        let mut a02 = f32::new(0.0f32);
        let mut a03 = f32::new(0.0f32);
        let mut a10 = f32::new(0.0f32);
        let mut a11 = f32::new(0.0f32);
        let mut a12 = f32::new(0.0f32);
        let mut a13 = f32::new(0.0f32);
        let mut a20 = f32::new(0.0f32);
        let mut a21 = f32::new(0.0f32);
        let mut a22 = f32::new(0.0f32);
        let mut a23 = f32::new(0.0f32);
        let mut a30 = f32::new(0.0f32);
        let mut a31 = f32::new(0.0f32);
        let mut a32 = f32::new(0.0f32);
        let mut a33 = f32::new(0.0f32);
        let mut a40 = f32::new(0.0f32);
        let mut a41 = f32::new(0.0f32);
        let mut a42 = f32::new(0.0f32);
        let mut a43 = f32::new(0.0f32);
        let mut a50 = f32::new(0.0f32);
        let mut a51 = f32::new(0.0f32);
        let mut a52 = f32::new(0.0f32);
        let mut a53 = f32::new(0.0f32);
        let mut p = 0u32;
        let block_end = valid_n & !3u32;
        while p < block_end {
            let w0_0 = smem[p as usize];
            let w1_0 = smem[(p + 1u32) as usize];
            let w2_0 = smem[(p + 2u32) as usize];
            let w3_0 = smem[(p + 3u32) as usize];
            let w0_1 = smem[(SMEM_SLICE + p) as usize];
            let w1_1 = smem[(SMEM_SLICE + p + 1u32) as usize];
            let w2_1 = smem[(SMEM_SLICE + p + 2u32) as usize];
            let w3_1 = smem[(SMEM_SLICE + p + 3u32) as usize];
            let w0_2 = smem[((2u32 * SMEM_SLICE) + p) as usize];
            let w1_2 = smem[((2u32 * SMEM_SLICE) + p + 1u32) as usize];
            let w2_2 = smem[((2u32 * SMEM_SLICE) + p + 2u32) as usize];
            let w3_2 = smem[((2u32 * SMEM_SLICE) + p + 3u32) as usize];
            let w0_3 = smem[((3u32 * SMEM_SLICE) + p) as usize];
            let w1_3 = smem[((3u32 * SMEM_SLICE) + p + 1u32) as usize];
            let w2_3 = smem[((3u32 * SMEM_SLICE) + p + 2u32) as usize];
            let w3_3 = smem[((3u32 * SMEM_SLICE) + p + 3u32) as usize];
            let w0_4 = smem[((4u32 * SMEM_SLICE) + p) as usize];
            let w1_4 = smem[((4u32 * SMEM_SLICE) + p + 1u32) as usize];
            let w2_4 = smem[((4u32 * SMEM_SLICE) + p + 2u32) as usize];
            let w3_4 = smem[((4u32 * SMEM_SLICE) + p + 3u32) as usize];
            let w0_5 = smem[((5u32 * SMEM_SLICE) + p) as usize];
            let w1_5 = smem[((5u32 * SMEM_SLICE) + p + 1u32) as usize];
            let w2_5 = smem[((5u32 * SMEM_SLICE) + p + 2u32) as usize];
            let w3_5 = smem[((5u32 * SMEM_SLICE) + p + 3u32) as usize];
            t00 += w0_0;
            t01 += w1_0;
            t02 += w2_0;
            t03 += w3_0;
            t10 += w0_1;
            t11 += w1_1;
            t12 += w2_1;
            t13 += w3_1;
            t20 += w0_2;
            t21 += w1_2;
            t22 += w2_2;
            t23 += w3_2;
            t30 += w0_3;
            t31 += w1_3;
            t32 += w2_3;
            t33 += w3_3;
            t40 += w0_4;
            t41 += w1_4;
            t42 += w2_4;
            t43 += w3_4;
            t50 += w0_5;
            t51 += w1_5;
            t52 += w2_5;
            t53 += w3_5;
            if valid_dim {
                let v_row = (tile_base + p) * kv_stride + kv_off + tid;
                let v0 = value_cache[v_row as usize];
                let v1 = value_cache[(v_row + kv_stride) as usize];
                let v2 = value_cache[(v_row + 2u32 * kv_stride) as usize];
                let v3 = value_cache[(v_row + 3u32 * kv_stride) as usize];
                a00 += w0_0 * v0;
                a01 += w1_0 * v1;
                a02 += w2_0 * v2;
                a03 += w3_0 * v3;
                a10 += w0_1 * v0;
                a11 += w1_1 * v1;
                a12 += w2_1 * v2;
                a13 += w3_1 * v3;
                a20 += w0_2 * v0;
                a21 += w1_2 * v1;
                a22 += w2_2 * v2;
                a23 += w3_2 * v3;
                a30 += w0_3 * v0;
                a31 += w1_3 * v1;
                a32 += w2_3 * v2;
                a33 += w3_3 * v3;
                a40 += w0_4 * v0;
                a41 += w1_4 * v1;
                a42 += w2_4 * v2;
                a43 += w3_4 * v3;
                a50 += w0_5 * v0;
                a51 += w1_5 * v1;
                a52 += w2_5 * v2;
                a53 += w3_5 * v3;
            }
            p += 4u32;
        }
        while p < valid_n {
            let weight_0 = smem[p as usize];
            let weight_1 = smem[(SMEM_SLICE + p) as usize];
            let weight_2 = smem[((2u32 * SMEM_SLICE) + p) as usize];
            let weight_3 = smem[((3u32 * SMEM_SLICE) + p) as usize];
            let weight_4 = smem[((4u32 * SMEM_SLICE) + p) as usize];
            let weight_5 = smem[((5u32 * SMEM_SLICE) + p) as usize];
            t00 += weight_0;
            t10 += weight_1;
            t20 += weight_2;
            t30 += weight_3;
            t40 += weight_4;
            t50 += weight_5;
            if valid_dim {
                let v_idx = (tile_base + p) * kv_stride + kv_off + tid;
                let vv = value_cache[v_idx as usize];
                a00 += weight_0 * vv;
                a10 += weight_1 * vv;
                a20 += weight_2 * vv;
                a30 += weight_3 * vv;
                a40 += weight_4 * vv;
                a50 += weight_5 * vv;
            }
            p += 1u32;
        }
        if valid_dim {
            run_out_0 += (a00 + a01) + (a02 + a03);
            run_out_1 += (a10 + a11) + (a12 + a13);
            run_out_2 += (a20 + a21) + (a22 + a23);
            run_out_3 += (a30 + a31) + (a32 + a33);
            run_out_4 += (a40 + a41) + (a42 + a43);
            run_out_5 += (a50 + a51) + (a52 + a53);
        }
        run_sum_0 = run_sum_0 + (t00 + t01) + (t02 + t03);
        run_sum_1 = run_sum_1 + (t10 + t11) + (t12 + t13);
        run_sum_2 = run_sum_2 + (t20 + t21) + (t22 + t23);
        run_sum_3 = run_sum_3 + (t30 + t31) + (t32 + t33);
        run_sum_4 = run_sum_4 + (t40 + t41) + (t42 + t43);
        run_sum_5 = run_sum_5 + (t50 + t51) + (t52 + t53);

        // Issue 715 race (b): back-edge barrier before the next tile's
        // Phase-1 smem writes.
        sync_cube();

        tile += 1u32;
    }

    // Write the partial state — head-major layout, the incumbent's slots
    // exactly (the combine is untouched). Thread 0 writes (m, l) per head;
    // every valid thread writes its own out dim per head.
    if tid == 0u32 {
        partials[pbase_0] = run_max_0;
        partials[pbase_0 + 1usize] = run_sum_0;
        partials[pbase_1] = run_max_1;
        partials[pbase_1 + 1usize] = run_sum_1;
        partials[pbase_2] = run_max_2;
        partials[pbase_2 + 1usize] = run_sum_2;
        partials[pbase_3] = run_max_3;
        partials[pbase_3 + 1usize] = run_sum_3;
        partials[pbase_4] = run_max_4;
        partials[pbase_4 + 1usize] = run_sum_4;
        partials[pbase_5] = run_max_5;
        partials[pbase_5 + 1usize] = run_sum_5;
    }
    if valid_dim {
        partials[(pbase_0 + 2usize) + tid as usize] = run_out_0;
        partials[(pbase_1 + 2usize) + tid as usize] = run_out_1;
        partials[(pbase_2 + 2usize) + tid as usize] = run_out_2;
        partials[(pbase_3 + 2usize) + tid as usize] = run_out_3;
        partials[(pbase_4 + 2usize) + tid as usize] = run_out_4;
        partials[(pbase_5 + 2usize) + tid as usize] = run_out_5;
    }
}

// ── i1262 T1d Stage-1 seams: promote-only env + vacuous-guard counter ──

/// Whether the decode attention split pass dispatches the GQA-grouped arm.
/// **OPT-IN until the GOAT A/B**: unset = OFF (byte-identical incumbent);
/// "1"/"on"/"true" arms it. Bit-identical by construction (per-head op
/// sequence unchanged, partials layout unchanged) — ONLY the counter proves
/// the arm reached the dispatch.
static USE_ATTN_GQA_SPLIT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static ATTN_GQA_SPLIT_INITIALIZED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Launches dispatched through the GQA-grouped split arm (the vacuous-guard
/// counter; incremented by the launcher, so direct-kernel G1 calls count too).
static ATTN_GQA_SPLIT_LAUNCHES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

// The dispatch site lives in ternary_deltanet_gpu_forward (gated
// cubecl_runtime + ternary_gemv), so the armed() seam is dead code in a
// cubecl-only posture — the tile-4 seam pattern's cfg_attr.
#[cfg_attr(not(feature = "ternary_gemv"), allow(dead_code))]
fn attn_gqa_split_env_semantics(env: Result<String, std::env::VarError>) -> bool {
    match env {
        Err(std::env::VarError::NotPresent) => false,
        Ok(v) => matches!(v.to_lowercase().as_str(), "1" | "on" | "true"),
        Err(std::env::VarError::NotUnicode(_)) => false,
    }
}

/// Store-on-first-call env resolution (the Bench 805 lesson: the env must
/// reach the live atomic, not just OnceLock bookkeeping); the setter below is
/// authoritative afterwards for A/B harnesses.
#[cfg_attr(not(feature = "ternary_gemv"), allow(dead_code))]
pub(crate) fn attn_gqa_split_armed() -> bool {
    if ATTN_GQA_SPLIT_INITIALIZED
        .set(attn_gqa_split_env_semantics(std::env::var(
            "RIIR_ATTN_GQA_SPLIT",
        )))
        .is_ok()
    {
        USE_ATTN_GQA_SPLIT.store(
            ATTN_GQA_SPLIT_INITIALIZED.get().copied().unwrap_or(false),
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    USE_ATTN_GQA_SPLIT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Force the GQA-grouped arm on/off (overrides the env var; the GOAT
/// harness's ABBA toggle — the Issue-619 lesson: one process, one load).
pub fn set_attn_gqa_split(on: bool) {
    let _ = ATTN_GQA_SPLIT_INITIALIZED.set(on);
    USE_ATTN_GQA_SPLIT.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Total launches dispatched through the GQA-grouped split arm so far.
pub fn attn_gqa_split_launch_count() -> usize {
    ATTN_GQA_SPLIT_LAUNCHES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Launch the GQA-grouped split partial pass. `partials_handle` must be at
/// least `n_head * n_splits * (2 + head_dim)` f32 — the INCUMBENT layout.
///
/// Contract: `n_head == n_kv_head * 6` and `head_dim <= 256` — the league
/// geometry class. A non-6:1 call mis-maps heads to lanes (kv_off is
/// per-lane), so the assert is load-bearing.
#[cfg(feature = "cubecl_runtime")]
pub struct QwenAttentionDecodeGqaSplitCubeCL;

#[cfg(feature = "cubecl_runtime")]
impl QwenAttentionDecodeGqaSplitCubeCL {
    /// # Safety
    /// - `query_handle`: `n_head * head_dim` f32
    /// - `key_cache_handle`/`value_cache_handle`: `n_positions * n_kv_head * head_dim` f32 each
    /// - `partials_handle`: `n_head * n_splits * (2 + head_dim)` f32
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch<R: Runtime>(
        client: &ComputeClient<R>,
        query_handle: Handle,
        key_cache_handle: Handle,
        value_cache_handle: Handle,
        partials_handle: Handle,
        head_dim: usize,
        n_head: usize,
        n_kv_head: usize,
        n_positions: usize,
        n_splits: usize,
        split_len: usize,
    ) {
        assert!(
            n_head == n_kv_head * GROUP as usize,
            "GQA split arm requires n_head == n_kv_head * {GROUP} (league geometry class), got n_head {n_head} / n_kv_head {n_kv_head}"
        );
        assert!(
            head_dim <= SMEM_SLICE as usize,
            "GQA split arm requires head_dim <= {SMEM_SLICE}, got {head_dim}"
        );
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let params: [f32; 7] = [
            head_dim as f32,
            n_head as f32,
            n_kv_head as f32,
            n_positions as f32,
            scale,
            split_len as f32,
            n_splits as f32,
        ];
        let params_handle = crate::params_cache::params_handle(client, f32::as_bytes(&params));
        let q_len = n_head * head_dim;
        let kv_len = n_positions * n_kv_head * head_dim;
        let partial_len = n_head * n_splits * (head_dim + 2);

        ATTN_GQA_SPLIT_LAUNCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        unsafe {
            qwen_attention_decode_gqa_split_f32::launch_unchecked::<R>(
                client,
                CubeCount::Static(n_kv_head as u32, n_splits as u32, 1),
                CubeDim::new_1d(head_dim as u32),
                BufferArg::from_raw_parts(query_handle, q_len),
                BufferArg::from_raw_parts(key_cache_handle, kv_len),
                BufferArg::from_raw_parts(value_cache_handle, kv_len),
                BufferArg::from_raw_parts(partials_handle, partial_len),
                BufferArg::from_raw_parts(params_handle, 7),
            );
        }
    }
}
