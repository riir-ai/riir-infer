# Bench 1380 — Issue 1263 T4a: the one-box width curve, first run

**Status:** RUN 2026-12-27 on bmo. **VOID**: the C512 arm spread 1.062x, limit 1.05x. No arm is picked. One rerun is registered below, before it was booked.

Rules: [Plan 641 §8](../.plans/641_i1263_t1_full_width_dist_prefill_design.md), registered at `43bb1437`, unchanged.

## Cell

bmo job `01a2b5ed-907c`, isolated exclusive, 14:24 to 14:58 Bangkok, exit 0. pp32768, Bonsai 2.5, split 32, both stages on the one GPU, cold. `dist_stage` sha256 `341654ce...` (source as of `43bb1437`), driver `scripts/i1263_t4a_width_curve_cell.py` at `b15fdbbd`. No swapouts in any run. Every block ran at its arm's width with tensor attention on both stages. Receipts: `1380_i1263_t4a_width_curve/`.

## Readings

| arm | walls in run order (s) | median (s) | spread | projected two-box (s) |
|---|---|---|---|---|
| C512 | 36.446, 37.504, 37.648, 38.698 | 37.576 | **1.062x** | 19.08 |
| W2048 | 36.104, 36.102, 36.537, 36.609 | 36.320 | 1.014x | 19.30 |
| W4096 | 36.387, 36.482, 36.550, 36.528 | 36.505 | 1.004x | 20.53 |
| W8192 | 37.101, 37.115, 37.126, 37.060 | 37.108 | 1.002x | 23.19 |

The projections are shown for the record. They pick nothing. The void matters: at C512's fastest wall the rule would pick C512, at its median it would pick W2048.

The three wide arms were steady. Whether the predictions held is left to the rerun.

## What the C512 spread is not

C512 slowed on every run, in run order.

- **Not clocks.** The GPU held 1617 to 1619 MHz in all four runs.
- **Not swap.** Zero swapouts.
- **Not visible idle time.** GPU active averaged 98.8% to 99.4%, with no trend.

Energy per run was flat (4683 to 4728 J) while mean power fell from 128.5 to 121.7 W: about the same work, done more slowly.

**Not explained.** One candidate: after the run, `audiomxd` and `configd` on bmo had used 631 and 385 CPU-minutes in 900 minutes of uptime, about 70% and 43% of a core. C512 dispatches 16 times as many blocks as W8192, so host load could reach it first. Nothing sampled those daemons during the cell, so this is a guess.

## Rerun rule (written before booking)

- The whole cell again: same binary, driver, order, limits and pick rule. All 16 runs are new. None of the readings above are pooled with them.
- One addition: a `ps` sample every 10 s of the CPU time used by `audiomxd` and `configd`. It explains, it does not decide.
- These rules were written after seeing the first numbers. That is why nothing in the limits or the pick rule changes.
- **If the rerun is valid,** its verdict stands.
- **If it is VOID again,** there is no third roll. T4a stays open and the C512 spread becomes its own work item.
