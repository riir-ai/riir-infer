# Bench 1398 — Issue 1384: f16 latent-cache arm for the Metal MLA decode and prefill kernels
**Status:** SPEED BAR MISSED (decode 1.08× at 64K, 1.12× at 1M; prefill ≤ 1.03×). The arm is kept OPT-IN (`mla_metal_f16_cache`, f32 default) as a memory-capacity arm: it halves the latent cache (1 GiB instead of 2 GiB per DSA layer at 1M). Not promoted.

**Date:** 2026-12-28 (GMT+7) · **Box:** bmo (Apple M5 Ultra, 96 GB), exclusive lane, job `01a2bcb3-afec`, release binaries only · **Harness:** `plan627_mla_decode_bench --cache f32|f16` (20 reps) and `plan627_mla_prefill_bench --cache f32|f16 --arms prefill --chunk 512` (10 reps), the same binary per pair · **Session:** zed-76@amo (bench 1397 reserved by the i1379 CUDA cell)

## What changed

`MlaCacheElement::{F32, F16}` (`src/mla_metal_cache.rs`). Both MSL sources read the latent and rope caches as `CACHE_T` (`half` when the host prepends the define) and upcast every load to f32; scores, softmax and accumulation stay f32. Host types take `new_with_cache` / `new_with_device_and_cache`, size the cache-buffer checks by the element, and upload the cache in that element. Existing constructors stay f32, so callers are untouched.

## Decode (one layer, one step, median ms)

| seq | f32 | f16 | speedup |
|---|---|---|---|
| 4,096 | 0.829 | 0.636 | 1.30× |
| 16,384 | 0.944 | 0.753 | 1.25× |
| 65,536 | 2.005 | 1.849 | **1.08×** |
| 262,144 | 6.833 | 6.385 | 1.07× |
| 1,048,576 | 30.561 | 27.248 | **1.12×** |

## Prefill (one layer, one 512-token chunk, median ms)

| prefix | f32 | f16 | speedup |
|---|---|---|---|
| 0 | 14.012 | 14.083 | 0.99× |
| 4,096 | 51.326 | 50.697 | 1.01× |
| 16,384 | 165.450 | 162.995 | **1.02×** |
| 65,536 | 634.934 | 618.705 | **1.03×** |

## G1 (amo job `01a2bcb2-5100`)

Against the f64 references fed the f16-ROUNDED cache, decode passes 11/11 and prefill 7/7, with rel ≤ 1.2e-6 (bar 1e-4). **Fidelity** vs the unrounded f32 cache is 0.9e-4 to 2.4e-4 across small rope/nope shapes and GLM geometry up to seq 64K; that is the number the Plan 627 real-capture parity owner accepts or rejects. Clippy -D is clean in four postures (all features, decode only, prefill only, none). The arm uses the existing optional `half` dependency, so BOUNDARY is unchanged.

## Verdict (Claude verdict, recorded 2026-12-28)

1. **Speed bar (≥ 1.5× at decode 64K/1M and prefill 16K/64K): FAILED.** Only the short decode cells move (1.25–1.30×). Halving the bytes read barely changes the long cells, which confirms Benches 1393 and 1396: these kernels are latency-bound (the issued rate stays SLC-served), not DRAM-bound. Prefill is compute-plateaued at ~7 TFLOP/s either way.
2. **Not promoted; kept opt-in, not deleted.** The GOAT gate removes losers on the axis they compete on. The f16 arm is never slower (worst 0.99×, within noise) and carries a second, independent benefit the f32 arm cannot provide: half the cache memory. On the 1M posture that is ~11 GiB across the 11 DSA layers of a 96 GB box. Whether to use it is a capacity decision tied to the real-capture fidelity, owned by the Plan 627 G1 row.
3. **The staged-tile retry is deferred.** f16 does allow 16-key stages, but Bench 1396 lost 3× at 8 keys to per-key reductions and barriers. Doubling the stage cannot close a 3× gap, and the bandwidth headroom f16 adds is not the binding constraint. Re-open only with a design that removes the per-key `simd_sum` (for example key-parallel lanes).
