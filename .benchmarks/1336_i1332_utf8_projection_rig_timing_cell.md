# Bench 1336 — Issue 1332: the UTF-8 projection timing cell on a quiet rig (amo), after the local m3 rerun was preflight-refused

**Status:** COMPLETE — cell PASSED. All four traces cleared the pre-registered
`dense/sparse ≥ 1.25` bar (asserted by the test itself; `timing` return code 0), the direct
control stayed above 1.0 on every trace (savings attribute to pruning, not a cheaper row
kernel), and the parity + clippy legs were green on the same run. The primitive stays opt-in
(`sparse_utf8`); no default change, no throughput claim, per Issue 1332.

- **Claim lane:** codex-utf8@m3, epoch 1797282000 (the i1332 lease closed at 1797258971;
  this cell is the rerun the issue's closing paragraph names). Rig job
  `01a2752e-a740-7463-89f1-9634fdd2df6a` (amo, Exclusive lane), worktree
  riir-infer @ `cd84e865` (develop) + mirror sibling katgpt-rs @ `815132a24` (sprint!326 T2
  declaration; the two earlier bare attempts bounced at worktree setup for its absence).
- **Box:** amo rig (M5 Ultra 96 GB), exclusive lane — preflight PASSED,
  `PROVENANCE: power=AC Power load=1.65 swap=3533.19M canary=skipped powermode=0(auto) ane=ok`
  (canary skipped: `sgemm_shape_timing` not built on the rig; the 3.5 GB swap warn disclosed —
  the run is projection/masking-only and the timing leg ran before any compile load, so the
  paging warn does not touch the measured arms).
- **Binary:** release; `cargo test -p riir-infer-bytepatch --release --features sparse_utf8
  --lib projection_timing -- --ignored --nocapture` (the issue's reproduce line verbatim).
  Full raw output held rig-side at `/tmp/i1332_pf.txt` + `/tmp/i1332_timing.txt`.
- **Parity legs on the same run:** sparse_utf8 `--lib` 42 passed / 1 ignored (the timing test),
  default `--lib` 40 passed, `cargo clippy --all-targets -D warnings` clean at both postures
  (`CELL_RC pf=0 timing=0 sparse=0 default=0 clippy_sparse=0 clippy_default=0`). Scope note:
  these are `--lib` counts; the issue's release-check paragraph counts ALL targets
  (64 sparse / 62 default — the +22 are the four integration gates), same postures, measured
  locally at `cd84e865`.

## The method (unchanged from the issue's first run)

Median of 15 interleaved ratios after one warmup round, 60 repetitions per arm, rotating arm
order; median = sorted[7]; bar `dense/sparse ≥ 1.25` asserted per trace
(`omni.rs::projection_timing`). Synthetic hidden vector, h=384; traces determine only the
sequence of UTF-8 states. The direct control computes all rows then masks. This measures
projection and masking only.

## Results (amo, quiet)

| Trace | Existing dense / sparse | Direct dense / sparse | m3 first run (dense / direct) |
|---|---:|---:|---:|
| A | 1.924 | 1.426 | 1.409 / 1.416 |
| ก | 3.730 | 2.775 | 2.770 / 2.770 |
| 日 | 3.346 | 2.485 | 2.456 / 2.480 |
| 😀 | 3.859 | 2.866 | 2.839 / 2.857 |

- All four dense/sparse ratios exceed the 1.25 bar on the rig, as they did on m3.
- The direct control is nearly box-independent — within 0.01 of the m3 numbers on all four
  traces — while the existing-dense arm widens on the rig (1.409→1.924, 2.770→3.730,
  2.456→3.346, 2.839→3.859). The sparse-row win is larger on the desktop box; the honest
  reading is the same on both: pruning illegal rows is the win, and it is conservative
  (the direct arm, which does the same pruning over an all-rows kernel, still loses to the
  sparse row).
