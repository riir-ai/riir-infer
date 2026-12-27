# Bench 1380 — Issue 1263 T4a: the one-box width curve

**Status:** DONE 2026-12-27 on bmo. The first run was **VOID** (C512 spread 1.062x, limit 1.05x). The one registered rerun is **valid and picks W2048** ([below](#rerun-valid-the-pick-is-w2048)). This is a one-box projection, not a two-box result.

Rules: [Plan 641 §8](../.plans/641_i1263_t1_full_width_dist_prefill_design.md), registered at `43bb1437`, unchanged.

## First run: cell

bmo job `01a2b5ed-907c`, isolated exclusive, 14:24 to 14:58 Bangkok, exit 0. pp32768, Bonsai 2.5, split 32, both stages on the one GPU, cold. `dist_stage` sha256 `341654ce...` (source as of `43bb1437`), driver `scripts/i1263_t4a_width_curve_cell.py` at `b15fdbbd`. No swapouts in any run. Every block ran at its arm's width with tensor attention on both stages. Receipts: `1380_i1263_t4a_width_curve/`.

## First run: readings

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

## Rerun: valid, the pick is W2048

bmo job `01a2b779-22ae`, isolated exclusive, 19:28 to 20:40 Bangkok, exit 0. Same binary, driver, order and limits. No swapouts; GPU clock 1609 to 1620 MHz. Receipts: `cells2/`, `smoke2/`, `job2.log`.

| arm | walls in run order (s) | median (s) | spread | projected two-box (s) |
|---|---|---|---|---|
| C512 | 37.568, 37.789, 37.654, 37.669 | 37.662 | 1.006x | 19.12 |
| **W2048** | 36.524, 36.413, 36.505, 36.475 | 36.490 | 1.003x | 19.39 |
| W4096 | 36.461, 36.456, 36.492, 36.493 | 36.477 | 1.001x | 20.52 |
| W8192 | 37.099, 37.028, 37.020, 37.081 | 37.055 | 1.002x | 23.16 |

- **Pick: W2048.** C512 has the best projection and W2048 is within 2% of it; W2048 has the lower one-box median of the two.
- **For T4b:** P is W2048, and arm O runs W4096 (the lowest one-box median). The projected ratio is 36.477 / 19.39 = **1.882x**.
- **Predictions:** both held. W4096 is 1.6% from W8192 (limit 3%), and W8192 is not the pick.

**The first run's C512 drift did not come back, and its cause is still unknown.** The daemons were just as busy this time: `audiomxd` averaged 70.7% of a core and `configd` 43.1%, steady from minute to minute, while C512 spread only 1.006x. So their constant load alone does not cause the drift. The first run did not sample them, so a burst then cannot be ruled out.
