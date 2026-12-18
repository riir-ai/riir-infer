# Bench 1347 — reuse packed weights for repeated RGB scoring
**Status:** Closed — opt-in AArch64 scorer at `d2bb9a6f`. No default change.

The same 4×16 NEON tile scored the same synthetic rows in both arms. For
the regular call, GEMM packs the stacked weights each time. The prepared
scorer builds and retains that pack once. Both use the original bias,
ordered conditioning and output split. The extra pack takes 192 KiB at
width 64 (1,152 KiB total derived payload, bounded by 16 MiB). Rebuild
the scorer for each new parameter snapshot.

## Results

Each cell shows run 1 / run 2. Times are median µs per call. Ratios are
medians of paired times. [Raw totals](1347_rgb_pack.csv) cover 32 calls
per arm per pair. Each case has two warmup pairs and 24 alternating
measured pairs per run. Lower is better.

| Case | Regular µs | Prepared µs | Prepared / regular | Prepared wins |
|---|---:|---:|---:|---:|
| Build only | 652.859 / 644.444 | 665.900 / 658.055 | 1.022 / 1.023 | 0/48 |
| Build and score once, 32 rows | 719.775 / 717.773 | 718.033 / 719.356 | 1.003 / 1.001 | 18/48 |
| Reuse, 32 rows, 1 thread | 77.944 / 75.942 | 65.152 / 63.533 | 0.837 / 0.815 | 48/48 |
| Reuse, 192 rows, 1 thread | 263.344 / 263.016 | 250.475 / 250.206 | 0.949 / 0.952 | 48/48 |
| Reuse, 192 rows, 3 threads | 182.063 / 181.393 | 167.165 / 166.734 | 0.918 / 0.921 | 48/48 |

Retain the optional path for repeated scoring. Cold setup absorbs the first
call's savings. The experiment measures teacher-forced RGB head scoring,
excluding trunk and token classifier. It establishes no decode speedup.
No serving consumer was changed.

## Verification

Five release projection tests passed. Every logit matched bitwise at
1, 7, 32, 67 and 192 rows, including uneven shards. Rebuilding after a
bias change affected the result. Invalid length, kind and excessive
width were refused. The default head and parity suites passed 8 and 7
tests respectively. Strict Clippy passed with and without projection_probe.

From riir-infer on AArch64, build before the quiet preflight and run twice.

```sh
cargo test --release -p riir-infer-bytepatch --features projection_probe --test projection_probe
agent-mail rig status m3
../riir-reflex/scripts/bench_preflight.sh &&
cargo test --release -p riir-infer-bytepatch --features projection_probe --test projection_probe -- --ignored --exact prepared::repeated_scores --test-threads=1 --nocapture
```

Apple M3 Max, rustc 1.99.0, 2026-12-18 at 16:03:25 and 16:03:46
Bangkok. Both runs used the same release binary. No heavy contenders
at launch, 39/64 GB free. Zed and fseventsd were the largest residents
(~9.4 and 3.5 GiB). No Windows commit limit on macOS. Canary unavailable.

```text
PROVENANCE: power=AC Power load=3.61 swap=500.19M canary=skipped powermode=2(high) ane=ok
PROVENANCE: power=AC Power load=3.48 swap=500.19M canary=skipped powermode=2(high) ane=ok
```
