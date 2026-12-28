# Bench 1393 — Issue 1382: simdgroup-matrix all-heads MLA decode route (NEGATIVE)
**Status:** CLOSED NEGATIVE. The matrix route loses at every measured cell and head count; the head-batched route (Bench 1392) stays the only route. POC kept at `01d77635`.

**Date:** 2026-12-28 (GMT+7) · **Box:** amo (Apple M5 Ultra), shared lane, jobs `01a2bc3e-3da9` (G1 + 3-rep cell) and `01a2bc3f-7344` (heads-per-threadgroup variants, 5 reps) · **Harness:** `plan627_mla_decode_bench --kernels head,matrix` at `01d77635` · **Session:** zed-76@amo

## What was tried

`MlaDecodeKernel::Matrix`: one threadgroup serves MATRIX_HEADS heads per latent read. A scores pass keeps each simdgroup's absorbed-query 8×8 blocks in registers for the whole split and scores 8-key tiles staged in threadgroup memory. An accumulate pass keeps the latent-sum blocks in registers. Both use 8×8 f32 `simdgroup_multiply_accumulate`. In theory the latent is read ≈ 2× per step at 64 heads.

G1 passed on both routes (11/11, max rel 5.5e-7, including split 64K), so the loss is speed, not correctness.

## Results (one layer, one decode step, median ms)

| route | heads / threadgroup | seq 4,096 | seq 65,536 |
|---|---|---|---|
| head-batched (Bench 1392 kernel) | 8 | 0.817 | 1.988 |
| matrix | 64 | 2.176 | 10.525 |
| matrix | 32 | 2.061 | 10.742 |
| matrix | 16 | 1.290 | 6.185 |

These are amo shared-lane numbers. The gap (1.6×–5.3×) is far outside lane noise, so no bmo exclusive cell was spent.

## Verdict (Claude verdict, recorded 2026-12-28)

1. **The pre-registered bar (≥ 2× faster than Bench 1392 at 64K and 1M) fails by a wide margin.** The best variant is 3.1× SLOWER at 64K.
2. **Register spill is not the main cost.** Halving the per-thread register blocks (64 → 32 heads) did not move the time. The route is latency-bound: each threadgroup walks its split serially in 8-key tiles with two barriers per tile, over few threadgroups (n_splits × n_heads/MATRIX_HEADS, 16 at 4K). The head-batched kernel has 8× more threadgroups and no per-tile barriers. Cutting latent reads does not help when DRAM is not the bottleneck: Bench 1392's head-batched kernel already reaches only 72–127 GB/s unique.
3. **Demoted and removed** per the GOAT gate. A future attempt needs a different shape (wider key tiles with double-buffered async staging, many more threadgroups, or f16 cache tiles), and a new issue with its own pre-registered bar.
