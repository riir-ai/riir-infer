# Bench 1392 — Plan 627: head-batched Metal MLA decode vs Bench 1391's pre-registered bar
**Status:** BAR MISSED AT 64K (3.91× vs 4×), MET AT 1M (5.74×) AND 4K (1.37× faster). Head-batched route promoted by dominance verdict (faster at every cell); the remaining gap is filed as Issue 1382.

**Date:** 2026-12-28 (GMT+7) · **Box:** bmo (Apple M5 Ultra, 96 GB), exclusive lane, job `01a2bc39-7ea0`, release binary only · **Harness:** `crates/riir-infer-gpu/examples/plan627_mla_decode_bench.rs`, 3 warm-up + 20 timed steps · **Session:** zed-76@amo

## What changed (vs Bench 1391's kernel at `de26e10e`)

- `mla_absorb_query`: q_abs = W_UKᵀ·q_c once per step for all heads (grid n_heads), not once per split threadgroup.
- `mla_decode_partials`: grid (n_heads/8, n_splits). Eight heads share each threadgroup and stage their q_abs (8 × 512 f32 = 16 KiB) in threadgroup memory, so each latent row is read once per head GROUP: repeated latent reads drop from 128× to 16× per step.
- `mla_decode_combine`: per head, merges split max / exp-sum / latent partials, then W_UV.
- Splits: `seq.div_ceil(256).clamp(1, 256)`; the single/split route enum is gone (one route). `n_heads % 8 == 0` is a typed refusal.
- **issued GB/s** here = weights + 2 × (n_heads/8) × latent cache; **unique GB/s** as in 1391.

## Results (one layer, one decode step)

| seq | splits | median ms | p10 | p90 | unique GB/s | issued GB/s | 1391 median ms | speedup |
|---|---|---|---|---|---|---|---|---|
| 4,096 | 16 | 0.681 | 0.533 | 0.869 | 110.9 | 295.6 | 0.932 | 1.37× |
| 16,384 | 64 | 0.791 | 0.781 | 0.800 | 127.3 | 763.5 | 2.292 | 2.90× |
| 65,536 | 256 | 1.943 | 1.928 | 1.984 | 103.6 | 1,139.7 | 7.606 | **3.91×** |
| 262,144 | 256 | 6.909 | 6.827 | 6.931 | 87.4 | 1,253.0 | 31.035 | 4.49× |
| 1,048,576 | 256 | 30.812 | 30.411 | 30.940 | 71.9 | 1,117.3 | 176.933 | **5.74×** |

## G1

`tests/plan627_mla_decode_metal_g1.rs`, 10/10 with `--include-ignored`, release, amo job `01a2bc38-8d47`: max rel 8.0e-7 (bar 1e-4), GLM geometry seq 1 / 513 / 4096 at 1.3e-7 / 2.7e-7 / 3.5e-7. The f64 references and the bar are unchanged. The test BODIES changed only for the API: `run_splits` replaces the route enum, small shapes use 8 heads, plus a ragged-head refusal test and a split-count test. Clippy -D is clean with the feature on and off.

## Verdict (Claude verdict, recorded 2026-12-28)

1. **Pre-registered bar: NOT fully met.** 1M passes (5.74× ≥ 4×), 4K passes (faster, not a regression), and 64K misses by 2% (3.91×). This is reported as a miss, not rounded up.
2. **Promotion is still correct, by dominance.** The bar existed to decide promote/demote between the two routes. The head-batched route is faster at all five cells (1.37×–5.74×), so there is no cell where the per-head route is the better choice, and keeping it behind a flag would carry dead code with no workload that wants it. The per-head kernel stays recoverable at `de26e10e` / Bench 1391.
3. **Still far from the bound.** Unique bandwidth is 72–127 GB/s, while issued bandwidth (~1.1–1.25 TB/s) is SLC-served. The step is now limited by the 16× residual re-read and by the per-key scalar dot products, not by DRAM. At 1M, 11 DSA layers × 30.8 ms ≈ 340 ms of attention per token: much better than ~2 s, still not the 1M posture. The next lever is the FlashMLA shape (all 64 heads per key row via simdgroup-matrix tiles, latent read ≈ 2× per step), targeted in Issue 1382.
