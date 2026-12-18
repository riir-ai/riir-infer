# Bench 1346 — BytePatch NEON register tiles on M3 Max
**Status:** Closed — keep 4×16. No change to inference defaults.

Issue 1342 tests the register layout directly. The earlier ordered table-add
experiment did not measure this. Every candidate matched 854,232 output floats
bitwise across 17 cases in each run, including tails. All median latency ratios
exceeded 1. At 192 rows no candidate beat the incumbent in any of 80 paired
rounds at either thread setting.

## Results

Each cell gives run 1 / run 2. The baseline is median microseconds. Other
columns give median paired candidate time divided by baseline time.
Lower is faster. [Samples](1346_bytepatch_neon_tiles.csv) are ns per call
within a timed chunk. Round numbers align within each run and case.

| Case | 4×16 µs | 2×2 | Four positions | 4×4 | Wide 2×2 |
|---|---:|---:|---:|---:|---:|
| packed 4x64x768 | 3.74 / 3.84 | 2.342 / 2.343 | 2.009 / 2.020 | 1.996 / 2.015 | 1.552 / 1.560 |
| packed 48x64x768 | 42.20 / 44.01 | 2.438 / 2.425 | 2.078 / 2.077 | 2.057 / 2.048 | 1.590 / 1.589 |
| packed 192x64x768 | 168.23 / 172.08 | 2.433 / 2.437 | 2.075 / 2.077 | 2.053 / 2.057 | 1.592 / 1.591 |
| rgb 32 t1 | 75.81 / 73.21 | 1.531 / 1.580 | 1.392 / 1.431 | 1.401 / 1.433 | 1.204 / 1.234 |
| rgb 32 t4 | 76.01 / 73.10 | 1.532 / 1.583 | 1.384 / 1.425 | 1.390 / 1.421 | 1.224 / 1.235 |
| rgb 64 t1 | 113.65 / 113.09 | 1.704 / 1.738 | 1.536 / 1.552 | 1.519 / 1.547 | 1.286 / 1.297 |
| rgb 64 t4 | 120.26 / 121.10 | 1.177 / 1.165 | 1.139 / 1.120 | 1.118 / 1.128 | 1.081 / 1.081 |
| rgb 128 t1 | 190.45 / 194.25 | 1.835 / 1.860 | 1.636 / 1.641 | 1.624 / 1.625 | 1.339 / 1.348 |
| rgb 128 t4 | 148.25 / 149.56 | 1.288 / 1.290 | 1.200 / 1.233 | 1.191 / 1.209 | 1.106 / 1.118 |
| rgb 192 t1 | 266.47 / 272.61 | 1.906 / 1.896 | 1.678 / 1.668 | 1.657 / 1.663 | 1.371 / 1.367 |
| rgb 192 t3 | 199.54 / 195.33 | 1.409 / 1.409 | 1.289 / 1.291 | 1.283 / 1.283 | 1.152 / 1.151 |

Packed cases are M×K×N with prepacked weights, activation packing and output
allocation included. RGB uses seeded teacher-forced scoring, width 64,
768 outputs, prebuilt conditioning tables, weight packing per call, bias,
table updates and splitting. Thread settings are requested counts. At 32
rows GEMM stays serial under the runtime's 64-row threshold. No claim about
decode, trained classifier latency, scalar speedup or other chips.

## What ran

[Probe](../crates/riir-infer-bytepatch/probes/neon) at `a5f8b389` with
the additional scoring shapes in `5691b049`. Four copies of the challenger
runtime and one baseline share the same source except for the NT tile call.
Inputs and weights have the same values and packing. Each output accumulates
in ascending K with fused operations. The harness consumes the full output
through black_box. Ten warmup rounds, then 40 balanced rounds per case.

Each 2×2 register holds two columns from each of two rows. The narrow
variant groups four such registers. Wide keeps 16, matching the baseline's
64 outputs. The four-position variant accumulates four rows per column
and transposes back. The 4×4 variant uses four registers of four columns.
Disassembly of nt_block showed 16 vector FMLAs per reduction step in both
wide loops. Wide 2×2 also used eight dup.2d and two zip instructions to
arrange operands. The shipped kernel selects an activation lane directly
in FMLA. These counts explain extra work without attributing every cycle.

## Reproduction and box state

From the runtime crate on AArch64, build into a fresh directory. Check the
rig is quiet before timing. Keep raw output for paired analysis.

```sh
scratch=$(mktemp -d)
probes/neon/build.sh "$scratch/build"
agent-mail rig status m3
../../../riir-reflex/scripts/bench_preflight.sh && RAW=1 "$scratch/build/compare" --time
```

Apple M3 Max, 2026-12-18 at 15:25:35 and 15:26:04 Bangkok. rustc 1.99.0,
LLVM 23.1.1, native CPU, opt-level 3, one codegen unit. The rig reported
39/64 GB free before both runs, no heavy contenders. Largest resident
processes were Zed (~9 GiB) and fseventsd (~3.5 GiB). No Windows commit
limit on macOS. The preflight canary binary was absent.

```text
PROVENANCE: power=AC Power load=2.31 swap=500.19M canary=skipped powermode=2(high) ane=ok
PROVENANCE: power=AC Power load=2.01 swap=500.19M canary=skipped powermode=2(high) ane=ok
```
