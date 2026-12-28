# Issue 1391 — Plan 627 row 52: the mHC Metal sites, fused redesign
**Status:** CLAIMED, in progress. Filed 2026-12-29 by zed-76@amo from the Issue 1390 close-out (Bench 1407).
**Claimed:** zed-76@amo, 1798499485, expires 2026-12-29T23:11:25Z
Scope: bring one mHC site (project + combine) at glm5 dims under the Issue 1390 bar (≤ 20 µs per site, 90 sites per decode token) without losing G1.

## Context
- The Issue 1390 arm (`mhc_metal`, Bench 1407) measures 61.5 µs per site; it is G1-exact and latency-bound (27 GB/s effective).
- A serial dispatch costs ~6 µs on M5 Ultra (combine alone, a trivial 64 KB pass). Sinkhorn is ~5 µs. About 45 µs of project is unattributed between `mhc_logits` and `mhc_mix`.

## Tasks
- [ ] Per-kernel GPU timestamps (MTLCounterSampleBuffer or one command buffer per stage with gpuStartTime/gpuEndTime) for `mhc_logits`, `mhc_mix`, `mhc_combine` at glm5 dims. Record the split before changing kernels.
- [ ] Fuse site s's combine into site s+1's logits pass: each logits threadgroup combines exactly the stream slice it then reads (post, comb and block_out are per token; the residual slice is local), writing the new streams as it goes. Two dispatches per site instead of three. (Fusing combine into the same site's mix is impossible: combine needs the block output, which needs that mix's collapsed input.)
- [ ] Attack whichever stage the timestamps name (e.g. more logits threadgroups, or folding the logits reduction into the mix pass).
- [ ] Re-run G1 (`tests/plan627_mhc_metal_g1.rs`) and the bmo cell (`plan627_mhc_bench --parts both|project|combine`). Bar unchanged: ≤ 20 µs per site. Miss → close negative with the cells.
