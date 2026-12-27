# Bench 1381 — Issue 1356: the GPU census arm against the CPU one (Bonsai-2.5-27B)

**Status:** LANDED 2026-12-28 (katgpt-rs-14@amo). **P1 FAILS, P2 passes, P3 misses.** By the pre-registered rule the GPU arm may not produce census rows.

Pre-registration: `70d09f9a`, pushed before any GPU run. Code: `ffe49702` (pass engine), `2304c57d` (GPU engine).

## Verdicts

| bar | result | verdict |
|---|---|---|
| P1: every mean cost and the plain NLL within 0.01 nats/token of bench 1379 | 138 of 146 values inside, 8 outside, worst 0.155 | **FAIL** |
| P2: null, self-map, engagement, read-back, liveness, determinism on the GPU | all pass in all six cells | **PASS** |
| P3: depth cell at most a third of the CPU's 18 to 19 min (380 s) | 385 s (S1), 409 s (S3) | **MISS** |

## The eight values over the bar

| sample | arm | CPU | GPU | difference |
|---|---|---|---|---|
| S1 | reach 16, mask | 3.0782 | 3.0618 | -0.016 |
| S1 | reach 64, mask | 1.4794 | 1.5161 | +0.037 |
| S1 | keep-last 1 | 7.1696 | 7.1535 | -0.016 |
| S1 | keep-last 4 | 1.0015 | 0.9892 | -0.012 |
| S1 | keep-last 6 | 0.3995 | 0.3881 | -0.011 |
| S1 | mean lesion, layer 3 | -0.0124 | -0.0228 | -0.010 |
| S3 | keep-last 1 | 7.3195 | 7.3068 | -0.013 |
| S3 | keep-last 2 | 4.9485 | 5.1032 | **+0.155** |

Plain mean NLL differs by 0.0055 (S1) and 0.0001 (S3). The median cost difference per cell is 0.0003 to 0.0039.

## What it does and does not show

- The rank order of the reach arms and of both depth arms is the same on CPU and GPU, on both samples. Bench 1379's Q1 to Q3 would read the same. This was looked at after the failure and does not rescue the bar.
- Lesion ranks move for 2 to 4 of 16 layers per arm. Bench 1379 already claims no per-layer lesion ranking.
- The largest miss is spread over the window (band differences 0.085, -0.062, 0.342, 0.253), not one position.
- On the 4-layer fixture, plain and folded, all three sweeps match the CPU within 0.001.

## Timing

| cell | GPU S1 | GPU S3 | CPU (bench 1379) |
|---|---|---|---|
| reach | 120 s | 124 s | 7 min |
| depth | 385 s | 409 s | 19 to 20 min |
| lesion | 402 s | 402 s | 20 to 22 min |

The pre-registration quoted the CPU depth cell as 18 to 19 min; bench 1379 records 19 to 20. The bar is judged as written. These are shared-lane times on a loaded box, so they are upper bounds. An isolated rerun could turn P3, but not P1, so it was not run.

## Reproduce

```bash
cargo build --release -p riir-infer-gpu --features kv_read_census_gpu --bin kv-read-census-gpu
kv-read-census-gpu <model.gguf> <corpus> <out-dir>
python3 .benchmarks/i1356_gpu/compare.py .benchmarks/i1356_cell2 .benchmarks/i1356_gpu
```

Payloads: `.benchmarks/i1356_gpu/`, named `gpu-unqualified` so they cannot pass for census rows.

## Provenance

amo (M5 Ultra, macOS 27.2), AC power, shared job with `--gpu-serial`, 2026-12-27 23:36 to 2026-12-28 00:07 GMT+7. 1m load 11.0 at the start and 7.0 at the end, 92% memory free, other builds running. Binary SHA-256 `d811dbde…`. Inputs as in bench 1379.

## Cause (found 2026-12-28): the CPU rounds activations to 8 bits

The CPU ternary decoder quantizes activations to 8 bits (`ternary_q8_act`, on by default since bench 877). The GPU decoder uses `f32`. Bench 1379's CPU rows are therefore the approximate side of this comparison.

| test | result |
|---|---|
| Scale layer 0's input norm by 1 + 1e-6, 1 - 1e-6, 1 + 2e-6 (GPU) | no value moves by 0.0001 or more, so ordinary rounding does not explain 0.155 |
| Stored K/V rows, CPU 8-bit against GPU | relative gap 0.2 to 1.5%, already 0.5% at layer 3, position 0 |
| Stored K/V rows, CPU `f32` against GPU | relative gap 1.4e-6 or less |
| S3 keep-last 2, CPU `f32` against GPU | mean gap 0.00000 (was 0.155), largest single token 0.0032 |

Both predictions were pushed before their runs (`07ecd8d6`, `d4f88336`). The probe and nudge option are in `7b7c30ae`.

P1 stays failed as written. The second, separately pre-registered bar against the `f32` CPU passed (bench 1383).
