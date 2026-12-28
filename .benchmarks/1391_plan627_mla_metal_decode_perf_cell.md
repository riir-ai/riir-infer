# Bench 1391 — Plan 627: Metal absorbed MLA decode perf cell (GLM-5.3 geometry, seq 4K–1M)

**Date:** 2026-12-28 (GMT+7) · **Box:** bmo (Apple M5 Ultra, 96 GB), exclusive lane, job `01a2bc34-cefa`, release binary only · **Harness:** `crates/riir-infer-gpu/examples/plan627_mla_decode_bench.rs` (feature `mla_metal_decode`) over `MetalMlaDecodeAbsorbed` at `de26e10e` · **Session:** zed-76@amo

## Setup

GLM-5.3 DSA-layer geometry: 64 heads, d_h 256, d_c (kv_lora_rank) 512, v_h 256, no rope, synthetic f32 weights and cache. Buffers are uploaded once. Each step is one command buffer (encode, commit, wait), which is the decode-loop posture. There are 3 warm-up steps, then 20 timed. Routes come from `MlaDecodeShape::route`, so every cell here took the split-K route.

- **unique GB/s** = (W_UK + W_UV + latent cache read once) / median. W_UK + W_UV = 64 MiB per step.
- **issued GB/s** = (weights + 2 × 64 × latent cache) / median. Every head threadgroup reads the cache twice, once to score and once to accumulate.

## Results (one layer, one decode step)

| seq | route | median ms | p10 ms | p90 ms | unique GB/s | issued GB/s |
|---|---|---|---|---|---|---|
| 4,096 | Split{4} | 0.932 | 0.886 | 1.749 | 81.0 | 1,224.5 |
| 16,384 | Split{16} | 2.292 | 2.183 | 2.342 | 43.9 | 1,903.3 |
| 65,536 | Split{64} | 7.606 | 7.581 | 7.642 | 26.5 | 2,267.6 |
| 262,144 | Split{256} | 31.035 | 30.990 | 31.071 | 19.5 | 2,216.4 |
| 1,048,576 | Split{256} | 176.933 | 174.002 | 177.741 | 12.5 | 1,554.0 |

## Verdict

**The kernel is correct (G1, `1023556e` + `de26e10e`) but not GOAT: it is redundant-read bound.**

1. **Head redundancy dominates.** The issued rate (1.2–2.3 TB/s) exceeds DRAM bandwidth, so the 128× repeated latent reads are being served by the SLC/L2 up to ~64K. Past 256K the working set (≥ 512 MiB of latent) spills, and the issued rate falls to 1.55 TB/s at 1M. Unique bandwidth is 12.5–81 GB/s, a small fraction of the box's DRAM bandwidth.
2. **At 1M context, one DSA layer costs ~177 ms per decode step.** The 11 DSA layers (the Plan 627 memory-budget row) would put attention alone near 2 s per token. The 1M posture is unusable without the fix below.
3. **The fix is structural, not a tuning knob.** All 64 heads read the same latent rows (MLA's whole point), so one threadgroup must serve a GROUP of heads per key: q_abs for H_g heads staged together, each latent row read once per group. At H_g = 8 (q_abs 8 × 512 × 4 = 16 KiB of threadgroup memory) the repeated reads drop from 128× to 16×; the ideal is ≈ 2× via a heads-in-registers / simdgroup-matrix layout (the FlashMLA shape). Expected 1M step ≈ (2 GiB × 2 reads + 64 MiB) / DRAM bandwidth ≈ single-digit ms, a ≥ 20× win to verify.

## Pre-registered bar for the head-batched slice (set before it is written)

- **G1:** the existing `plan627_mla_decode_metal_g1` suite passes unchanged (rel ≤ 1e-4 vs the f64 references), with bitwise determinism.
- **GOAT:** median step at seq 65,536 and 1,048,576 at least 4× faster than this bench on the same box (bmo, exclusive), with no regression worse than 10% at 4,096. If both hold, the head-batched route replaces the per-head route as the default and the per-head route is demoted.
