# Bench 1394 — Plan 627: Metal absorbed MLA chunk-prefill kernel vs the decode-kernel loop
**Status:** PREFILL KERNEL WINS EVERY CELL (7.8× at prefix 0 → 1.39× at prefix 64K). It is the dense Metal prefill arm. The shrinking margin at long prefixes is filed as Issue 1383 (query-tiled prefill).

**Date:** 2026-12-28 (GMT+7) · **Box:** bmo (Apple M5 Ultra, 96 GB), exclusive lane, job `01a2bc8e-fd38`, release binary only · **Harness:** `crates/riir-infer-gpu/examples/plan627_mla_prefill_bench.rs` (features `mla_metal_prefill,mla_metal_decode`), 2 warm-up + 10 timed · **Session:** zed-76@amo

## Setup

GLM-5.3 DSA-layer geometry: 64 heads, d_h 256, d_c 512, v_h 256, no rope, synthetic f32. One 512-token chunk attends causally over `prefix + 512` cached rows. Each timed step is one command buffer for the whole chunk.

- **prefill:** `MetalMlaPrefillAbsorbed`. Absorb pass, then one threadgroup per (query, 8-head group) walks its causal keys in 64-key tiles with an online softmax.
- **decode-loop:** the landed `MetalMlaDecodeAbsorbed` (Bench 1392 head-batched split-K), encoded once per chunk row at that row's causal length, in the same command buffer.
- **attn GFLOP/s** = 2 × multiply-adds over absorb, scores, accumulation and W_UV.

## Results (one layer, one 512-token chunk)

| prefix | prefill ms | decode-loop ms | speedup | prefill tok/s | prefill GFLOP/s |
|---|---|---|---|---|---|
| 0 | 13.92 | 108.38 | 7.8× | 36,775 | 2,470 |
| 4,096 | 51.27 | 153.71 | 3.0× | 9,986 | 6,032 |
| 16,384 | 165.76 | 304.50 | 1.84× | 3,089 | 6,841 |
| 65,536 | 638.66 | 889.45 | 1.39× | 802 | 6,940 |

## G1 (amo job `01a2bc8e-01a2`)

`tests/plan627_mla_prefill_metal_g1.rs`, 6/6, bar 1e-4:
- f64 reconstruct reference on small shapes: rel ≤ 3.3e-7, covering rope 0/16, prefix 0–200, chunks crossing 64-key tiles, and a peaked softmax.
- f64 absorbed reference at GLM geometry: rel 1.4e-7 to 1.2e-6.
- Every prefill row matches the decode kernel at its causal length: rel ≤ 9.8e-7 (bar 1e-5).

The kernel is bitwise deterministic and malformed calls are refused. Clippy -D is clean with both features, with prefill only, and with both off. No new dependency.

## Verdict (Claude verdict, recorded 2026-12-28)

1. **GOAT: the prefill kernel is the dense Metal prefill arm.** It is faster at every prefix. The decode loop is a composition of the existing decode kernel, not a separate code path, so there is nothing to delete; chunk prefill routes through `MetalMlaPrefillAbsorbed`.
2. **The margin shrinks with prefix because the arm is compute-plateaued with no cross-query reuse.** Each (query, head group) threadgroup reads every causal latent row twice, so a 512-query chunk re-reads the prefix 1,024× per head group. Throughput flattens at ~6.9 TFLOP/s f32 from 16K on.
3. **For the LSA gate (G2), this is the dense baseline.** Extrapolating the quadratic term, a 1M-token dense prefill is ~2,048 chunks × (rising to ~10 s per chunk at the tail) ≈ hours per layer on one M5 Ultra, which is why the plan's LSA sparse arm exists. The next dense lever is query tiling (Issue 1383).
