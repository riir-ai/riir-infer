# Bench 1373 — Issue 1344 L4: W8 against a vehicle whose drift is controlled

**Status:** PRE-REGISTERED 2026-12-26, not run at this commit.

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
