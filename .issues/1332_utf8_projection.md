# Issue 1332 — Omni UTF-8 projection experiment

**Status:** Completed locally + quiet-rig timing cell, opt-in experiment
**Lease closed:** codex-utf8, 1797258971 (original expiry 2026-12-16T14:36:11Z)

[Proposal 043](../.proposals/043_utf8_projection.md) defines the thresholds and traces.
- [x] Add opt-in single-stream projection to riir-infer-bytepatch Omni generation.
- [x] Compare all state/channel scores and choices to dense masking, including EOS.
- [x] Benchmark release head cost against both dense controls and record the decision.

## Release checks on arm64 macOS

64 passed with sparse_utf8 and 62 passed by default (all-targets counts; the `--lib`
scope is 42 passed / 1 ignored and 40 — the +22 are the four integration gates). The opt-in suite includes
bitwise comparison of 24 masked rows, greedy and seeded draws and whole-string
parity on a mixed prompt. Multi-stream generation still uses dense scoring.
Clippy with tests and warnings denied passed in both configurations.

## First timing run

Median of 15 interleaved ratios after one warmup round, 60 repetitions per arm,
rotating arm order. Synthetic hidden vector, h=384. Traces determine only the
sequence of UTF-8 states. The direct control computes all rows then masks.
The timing test ran separately from the regular tests, before adding the
whole-generation parity helper. This measures projection and masking only.

| Trace | Existing dense / sparse | Direct dense / sparse |
|---|---:|---:|
| A | 1.409 | 1.416 |
| ก | 2.770 | 2.770 |
| 日 | 2.456 | 2.480 |
| 😀 | 2.839 | 2.857 |

All four exceeded 1.25 against the existing implementation. The direct control
supports attributing savings to pruning. No default change or throughput claim.

`PROVENANCE: power=AC Power load=5.16 swap=?M canary=skipped powermode=?(?) ane=unknown`

Preflight passed with incomplete telemetry. Reproduce from riir-infer with

```sh
../riir-reflex/scripts/bench_preflight.sh &&
cargo test -p riir-infer-bytepatch --release --features sparse_utf8 --lib projection_timing -- --ignored --nocapture
```

The final release suites include the whole-generation helper. The projection
kernel was unchanged. The local rerun was refused by preflight due to load
(17.30 and 14.99 versus ceiling 6); the rerun was completed on the amo rig
instead — exclusive lane, preflight PASSED (load 1.65), all four traces cleared
the 1.25 bar again (dense/sparse 1.924 / 3.730 / 3.346 / 3.859; direct/sparse
1.426 / 2.775 / 2.485 / 2.866). Record: `.benchmarks/1336_i1332_utf8_projection_rig_timing_cell.md`.
