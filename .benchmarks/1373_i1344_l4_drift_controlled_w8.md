# Bench 1373 — Issue 1344 L4: W8 against a vehicle whose drift is controlled

**Status:** RUN and READ 2026-12-27 on bmo. **P1 PASS, 1.049x** against a vehicle that held within 0.13%. **D: NOT REPRODUCED** (7.8% loss, bar 10%). Rules pre-registered at `57b88f66`, unchanged.

## Why

[Bench 1371](1371_i1344_l2_width_not_cold_start.md) passed 0.95x while its vehicle slowed from 38.7 s to 55 s inside the window. This cell measures what slows it, then reads the ratio with that controlled.

Two facts from Bench 1371's own receipts shape the design:

- **The first vehicle pass is an armed reading.** Its launch counter goes 384 -> 512 across the one measured pass: 128 per pass, so all three warm passes took the tensor route as well. The label `default/warm` names a toggle that sits under the tensor arm. The "first pass runs the default kernel arm" caveat there does not hold.
- **The slowdown is box state, not process state.** Swapouts were 0, and a fresh vehicle process (round 2) started slow at 49.0 s. Heat or clocks fit; neither was recorded.

## Cell

bmo, isolated exclusive, pp32768, Bonsai 2.5, prebuilt binaries from one tree. Driver `scripts/i1344_l4_drift_cell.py`. GPU clock, power and temperature sampled at 2 Hz (macmon) throughout.

- **Scored:** order V W W V V W W V. Each reading is ONE pass in a fresh process (the vehicle is stopped after its first pass; W = split 32, W_c 8192, both stages, cold). Before each, rest at least 60 s and until the GPU is within 4 C of its settled idle temperature, at most 600 s.
- **Sustained:** last, one vehicle process, 7 passes, no rest.

## Rules (read once)

- **D (cause).** `loss` = slowest sustained pass / first pass - 1. `clock` = first-pass GPU MHz / slowest-pass MHz - 1. `loss` < 10%: NOT REPRODUCED. `clock` >= 0.7 x `loss`: CLOCKS. `clock` < 0.3 x `loss`: NOT CLOCKS. Otherwise MIXED. Heat is named as the reason for a clock drop only if temperature rises across the same passes; it stays a correlation.
- **P1 (gate question).** median V / median W >= 0.95x: PASS, else FAIL.
- **P1 is VOID** if the slowest scored V exceeds the fastest by more than 5%, or any scored run has more than 10000 swapouts.
- The driver refuses below 60 GB free, on a missing clock sample, or on any dispatch off the f16-B zero-copy route.

A PASS says W8 matches a rested vehicle on one box, cold. It says nothing about a sustained load, and the Plan 641 lane owns any ungate.

## Run record

Binaries from riir-infer `57b88f66`, one tree for both arms (amo job `01a2b20d`): `dist_stage` sha256 `646be832...`, `bench_809` `01a8f181...`. bmo takes binaries only, so the driver ships as a standalone executable (`25d05cc6...`), macmon as `f1d27531...`.

First booking (bmo `01a2b210-dde1`, plain exclusive) started beside two running jobs and refused at 18.9 GB free, before any GPU work. No number exists from it. Rebooked `--isolated`. A pp2048 smoke run precedes the cell and is not evidence.

## Result

bmo job `01a2b211-298c`, isolated exclusive, 2026-12-27 03:17-03:53 Bangkok. 88.9 GB free, zero swap in use, no swapouts in any scored run. Receipts: `1373_i1344_l4_drift_cell/` (`job.log`, `cells/`, `smoke/`). The clock means, ratio and loss were recomputed from `macmon.tsv` and `readings.json` apart from the driver and agree.

| # | arm | wall (s) | GPU MHz | W | GPU C |
|---|---|---|---|---|---|
| 1 | V | 38.82 | 1618 | 127 | 44 -> 66 |
| 2 | W | 36.976 | 1614 | 129 | 48 -> 69 |
| 3 | W | 37.105 | 1606 | 128 | 49 -> 69 |
| 4 | V | 38.81 | 1620 | 129 | 49 -> 70 |
| 5 | V | 38.85 | 1620 | 130 | 49 -> 70 |
| 6 | W | 37.025 | 1609 | 127 | 48 -> 69 |
| 7 | W | 36.987 | 1610 | 128 | 48 -> 69 |
| 8 | V | 38.80 | 1618 | 128 | 49 -> 70 |

**P1: PASS.** Median V 38.815 s / median W 37.006 s = 1.049x. V spread 1.001x, so not VOID. The fastest V against the slowest W still reads 1.046x.

| sustained pass | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| wall (s) | 38.82 | 38.59 | 38.85 | 40.93 | 41.72 | 41.74 | 41.83 |
| GPU MHz | 1620 | 1620 | 1612 | 1522 | 1486 | 1486 | 1482 |
| W | 130 | 132 | 131 | 105 | 95 | 94 | 93 |
| end C | 70.2 | 76.8 | 76.8 | 72.1 | 70.1 | 69.3 | 68.2 |

**D: NOT REPRODUCED.** Slowest pass +7.8%, under the 10% bar, so no cause is assigned to Bench 1371's slowdown.

Observed, outside the rules: after about two minutes at ~130 W the box settles near 1485 MHz and ~94 W, and that clock drop (9.3%) covers the whole 7.8%. The temperature peaked at 78 C first and then fell with the power. That looks like a sustained power or thermal limit, which was not tested.

## What this does not say

- **Bench 1371's 38.7 -> 55 s (+42%) is still unexplained.** Continuous load on an empty box costs about 8%, not 42%.
- **W8 under sustained load was not measured.** Both arms were rested; compare rested with rested, or sustained with sustained.
- **No output parity claim.** The two programs use different synthetic prompts. W8 generated token 254, as every width does on its prompt (Bench 1350, 1371).
- One box, one length, cold sessions. The two-box run needs its own pre-registration.

For later timing at this length: rest between passes, or drop to the settled clock first and compare there. An unrested vehicle flatters the harness by up to 8%.
