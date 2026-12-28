# Bench 1395 — Issue 1383: staged-tile 16-row Metal MLA prefill (NEGATIVE)
**Status:** CLOSED NEGATIVE. The Bench 1394 prefill kernel stays. POC kept at `1bb16b58`.

**Date:** 2026-12-28 (GMT+7) · **Box:** amo (Apple M5 Ultra), shared lane, job `01a2bcad-ab33` (G1 + 3-rep cell, 256-token chunk) · **Session:** zed-76@amo

## Premise correction

Issue 1383 asked for query tiling. With rows = queries × heads, latent reuse per threadgroup is the ROW count, and Bench 1394 already shares each latent read across 8 rows (1 query × 8 heads). Query tiling at 8 rows changes nothing, so the attempt raised rows to 16 (2 queries × 8 heads). It kept the absorbed queries in registers (one simdgroup per row) and staged each latent tile in threadgroup memory once for both scores and accumulation: one cache read per tile per 16 rows, against two per 8 rows.

## Results (one layer, one 256-token chunk, median ms, amo)

| prefix | Bench 1394 kernel (job `01a2bc8e-01a2`) | 16-row staged tiles | ratio |
|---|---|---|---|
| 0 | 7.414 | 10.636 | 1.43× slower |
| 4,096 | 27.389 | 82.108 | 3.0× slower |

G1 still passed 6/6 (rel ≤ 1e-6, rows vs decode ≤ 1e-6), so the loss is speed, not correctness. The 3× gap makes a bmo exclusive cell unnecessary.

## Verdict (Claude verdict, recorded 2026-12-28)

1. **The pre-registered bar (≥ 2× at prefix 16K/64K) fails; the route is 3× slower at 4K and is removed.**
2. **Why:** at f32 and d_c 512, one latent row is 2 KiB, so the 32 KiB threadgroup limit allows only an 8-key stage. That means a serial per-key `simd_sum` for every row and three barriers per 8 keys. The kernel goes latency-bound, the same failure class as Issue 1382 / Bench 1393 in decode. Cutting cache traffic does not pay while the cache is served from the SLC and the kernel is issue/latency-bound.
3. **The lever that changes the constraint is the cache element width, not the tiling.** An f16 latent cache halves the per-row footprint, allowing 16-key stages or 16 rows with threadgroup-resident queries, and also halves 1M-context memory (2 GiB → 1 GiB per DSA layer). Filed as Issue 1384 with its own G1 tolerance and GOAT bar.
