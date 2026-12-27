# Bench 1383 — Issue 1356: the GPU census engine passes its second parity bar

**Status:** LANDED 2026-12-28 (katgpt-rs-14@amo). **PASS.** The GPU engine may produce census rows, labelled `f32` activations.

Pre-registration and harness: `f66d12de`, pushed before any run (`841c1c7a` is a lint fix only). Bonsai-2.5-27B, text S2 (second half of `recipe_corpus.txt`, not scored on this checkpoint before).

## Verdicts

| bar | result | verdict |
|---|---|---|
| Every mean cost and plain mean within 0.001 nats/token of the CPU engine at `f32` activations | 47 of 47 values, worst 0.000028 (keep-last 2) | **PASS** |
| Every control passes on both engines | all pass, three sweeps | **PASS** |
| Negative control: the CPU's 8-bit default must fail the same bar | 5 of 5 depth values over, worst 0.065 | **fails, as required** |

Arms: depth k = 1 and 2, and reach 16, 64, 256, 1024, at n = 512; all 32 lesions at n = 128.

## What this allows

- `kv-read-census-gpu` writes `*.gpu-f32.txt` and prints `activations=f32`. The CPU `kv-read-census` now prints which activations a ternary run used.
- Do not put GPU rows in a table with CPU rows at the 8-bit default. Bench 1379's rows are 8-bit rows.
- Bench 1381's first bar stays failed, and its payloads keep the `gpu-unqualified` name.

## What it does not show

- Depth arms at k > 2, and lesions at n = 512, were not compared at `f32`.
- One checkpoint and one text. Bench 1381's probe covers S1 and S3 for the plain and keep-last 2 means only.

## Time, not a speed claim

| sweep | GPU | CPU `f32` | CPU 8-bit |
|---|---|---|---|
| depth (k = 1, 2; n = 512) | 90 s | 1244 s | 251 s |
| reach (n = 512) | 116 s | 1981 s | not run |
| lesion (n = 128) | 141 s | 1635 s | not run |

Shared box, engines run one after the other, CPU capped at 10 threads. Read these as rough planning figures.

## Reproduce

```bash
cargo run --release -p riir-infer-gpu --features kv_read_census_gpu --example i1356_parity -- <model.gguf> <text>      # exit 0
cargo run --release -p riir-infer-gpu --features kv_read_census_gpu --example i1356_parity -- <model.gguf> <text> q8   # exit 1
```

Output: `.benchmarks/i1356_gpu_f32/`.

## Provenance

amo (M5 Ultra, macOS 27.2), job `01a2b8a6-efd5-7f70-ae65-8521c93aac10`, shared with `--gpu-serial`, 2026-12-28 00:57 to 02:30 GMT+7. 1m load 6.7 at the start, 17.2 after the parity run. Harness SHA-256 `33aaab01…`, text SHA-256 `59bad9ca…`.
