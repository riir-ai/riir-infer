# Issue 1383 — Plan 627: query-tiled Metal MLA chunk prefill
**Status:** claimed by zed-76@amo 2026-12-28. Filed 2026-12-28 by zed-76@amo from Bench 1394.
**Claimed:** zed-76@amo, 1798461750, expires 2026-12-29T12:42:30Z
Scope: all tasks (prefill kernel row/key reuse, G1, bmo exclusive bench vs Bench 1394).

## Why
Bench 1394's prefill kernel runs one threadgroup per (query, 8-head group), so the latent cache is re-read for every query in the chunk. It plateaus at ~6.9 TFLOP/s f32, and its margin over the decode-kernel loop falls to 1.39× at prefix 64K. Queries in a chunk share every prefix key, so a threadgroup that serves several queries per key tile cuts the cache traffic by the tile width.

## Tasks
- [ ] One threadgroup per (query tile of Q queries, head group): score a key tile for all Q × heads rows, keep per-row online-softmax state, accumulate per row. The causal mask applies only on the diagonal tiles. Size Q and the head group against the 32 KiB threadgroup memory limit; register- or simdgroup-matrix accumulators are a measured choice, not an assumption (Issue 1382/Bench 1393 lost on simdgroup matrices in decode).
- [ ] G1: `plan627_mla_prefill_metal_g1` passes unchanged (rel ≤ 1e-4, rows vs decode ≤ 1e-5), deterministic.
- [ ] Bar (pre-registered): bmo exclusive, 512-token chunk, median ≥ 2× faster than Bench 1394's prefill arm at prefix 16,384 and 65,536, and no more than 10% slower at prefix 0. Promote and remove the loser per the GOAT gate.
