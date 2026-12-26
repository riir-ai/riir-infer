# Bench 1371 — Issue 1344 L2: the pp32k residual is a block-width cost, not a per-process cold start

**Status:** RUN and READ 2026-12-26 on bmo. The residual is the cost of two full-width stages sharing one box. The 0.95x vehicle comparison passes as registered but is NOT usable for an ungate (vehicle drift, see "Result").

## What the archive already shows

Bench 1289 phase 4b typed the residual as "the tail's ~8 s fixed per-process cold-start cost". Its fit is right and its cause is wrong.

1. **The fixed cost sits on the tail only.** Least squares over the phase 4b ladder (pp32k, W_c = 32768): tail 0.631 s/layer + **8.5 s**; head 0.608 s/layer + **1.3 s**. The settled v5 rows agree: tail 0.566 + 8.8, head 0.585 + 1.0. Head and tail are both fresh processes, so a per-process start-up cost would appear on both.
2. **It does not exist at shorter lengths.** Cold single sessions, fresh processes (`cells_t4_a3cold/`), whole-run wall against the same-window vehicle median:

| length | cold harness (s) | vehicle (s) | median excess (s) |
|---:|---|---:|---:|
| 2048 | 1.972 / 1.921 / 1.930 | 1.879 | 0.05 |
| 16384 | 18.602 / 18.960 / 17.954 | 17.793 | 0.81 |
| 32768 | 56.397 / 50.203 / 50.541 | 46.188 | 4.35 |

   The whole cold 2048 run takes 1.9 s, so no 8 s compile or weight-upload constant can be inside it. (The 32768 vehicle drifted that day: its own first pass was 40.66 s, which makes the excess 9.9 s.)
3. **It is absent at narrower blocks for the same prompt.** Bench 1350, all cold (one session per fresh process pair), same 32768 tokens, same 32/32 split: 36.498 s (4096), 37.000 s (8192), 37.887 s (16384), 47.326 s (32768).

**L2 candidates:** JIT compile REFUTED (1, 2). Weight upload REFUTED (2; it is also outside the timed prefill). Wire REFUTED earlier (Bench 1289 phase 4: 0.4 s). Vehicle's warm-pass advantage REFUTED as the owner (2: at most 0.8 s at 16384).

**Leading hypothesis, NOT measured (the footprint half now is, see "Footprint against width"):** each stage commits ~31 GB of width-linear scratch at W_c = 32768 (Bench 1344 census) and the head still holds its pool when the tail allocates. Two such sets plus ~27.6 GB of resident state is about 90 GB on a 96 GB box, and those runs show 0.3-1.1 M swapouts against ~2-6 k for the vehicle. If so, the residual comes from hosting BOTH stages on one box, and a two-box run would not pay it.

**Limits of the archive read:** the 1350 widths ran once each in ascending order with no same-window vehicle. Narrow blocks also let the stages overlap, which could hide a stall instead of removing it.

## Footprint against width (archive, added 2026-12-26 from Bench 1372)

Committed device memory per stage process at the session boundary, pp32768, split 32, warm path: the 79625.2 MiB construction baseline minus the census `avail`. W_c = 32768 is Bench 1344 `cells_v3`; W_c = 8192 is Bench 1372.

| boundary | head, 32768 | head, 8192 | tail, 32768 | tail, 8192 |
|---|---:|---:|---:|---:|
| before release (MiB) | 43059 | 18387 | 42419 | 18227 |
| after drop + cleanup (MiB) | 29939 | 11091 | 29555 | 10930 |
| after the forward is rebuilt (MiB) | 41127 | 22279 | 40727 | 22102 |

- The pp2048 rows (block clamped to 2048 in both cells) are identical to the decimal, so the two cells are comparable.
- Width 8192 commits about 24 GiB less per stage. Both stages together: 83.5 GiB at 32768 against 35.8 GiB at 8192, on a 96 GB box.
- This measures the footprint. It does NOT show that the footprint causes the lost time; P2 and P3 below still decide that.
- The printed `retained-above-baseline` is taken AFTER the rebuild, so it includes the new forward. At 8192 the retention with no forward alive is ~10.8 GiB, not ~22.

## Pre-registered cell

amo, isolated exclusive, pp32768, cold (`I1266_WARMUP=0`), two round-robin rounds in one window, driver `scripts/i1266_t2_footprint_probe.sh` (new optional fourth arm field = W_c):

| arm | split | head W_c | tail W_c |
|---|---:|---:|---:|
| V | vehicle | whole prompt | |
| B | 32 | 32768 | 32768 |
| W8 | 32 | 8192 | 8192 |
| H8T32 | 32 | 8192 | 32768 |
| H32T8 | 32 | 32768 | 8192 |

Read the medians once. Ratio = vehicle wall / harness wall.

- **P1 (the gate question):** W8 reads >= 0.95x. PASS means the pp32k bar is reachable cold at Plan 641's Arm B width. The Plan 641 lane owns any ungate decision.
- **P2 (the mechanism):** W8 swapouts are under 25% of B's. P1 and P2 both holding supports the memory hypothesis. P1 without P2 leaves overlap masking open.
- **Falsifier:** W8 below 0.95x means width does not own the residual, and L2 reopens.
- **Control:** B must reproduce the residual (below 0.95x), otherwise the window cannot test anything and the cell is VOID.
- **P3 (whose scratch owns it):** in H8T32 the tail waits for the whole prompt, so the stages stay serial and tail `pfwd` is clean. Tail `pfwd` at least 4 s below B's means the head's retained scratch is needed for the cost, so two boxes would not pay it. Within 2 s of B's means the tail's own wide body owns it, so two boxes at W_c = 32768 would still pay. Anything between is UNDECIDED.
- H32T8 is the complement and is report-only. It shows whether a narrow tail avoids the cost while the head's wide scratch is still held.

**Amended 2026-12-26 before any number existed** (the first booking was cancelled while queued): the asymmetric arms replace the report-only split-60 arms. Design from zed-25@amo.

**Amended again 2026-12-26, job still queued, no number from this cell existed.** Written after reading Bench 1372, whose vehicle slowed inside one process at pp32768: 40.42 / 41.24 / 45.65 s in the warm passes, then 47.50 / 47.35 / 47.10 s measured. Its cold W_c = 8192 median (42.763 s) is 1.107x against the measured passes and 0.945x against the first pass, so the choice of pass can decide P1. No arm or threshold changes. Added:

- **P1 is read twice.** As registered, against the vehicle's measured pass; and against its first pass, taken from the round 2 log (the driver overwrites round 1's). P1 counts as PASS only if both are >= 0.95x. If only the measured pass clears it, the verdict is "PASS ON VEHICLE DRIFT": no support for an ungate. Caveat: the first pass runs the `default` kernel arm, not `armed`.
- **If the B control voids P1** (a drifted vehicle can lift B above 0.95x), P2 and P3 are still read, because they compare harness arms with each other and never use the vehicle.

**Amended a third time 2026-12-26: the cell moves from amo to bmo. No number from this cell existed.** The amo booking was cancelled while queued. amo's `fseventsd` held 33.7 GB and a full core, and 23.8 of 24.6 GB of swap was in use, so a cell about memory pressure would have measured that instead. bmo has the same chip, memory size and OS build (26B131), with 0.9 GB of swap in use. Arms, thresholds and reading rules are unchanged. What differs:

- bmo has no toolchain, so the driver runs prebuilt (`I1266_PREBUILT=1`): `dist_stage` built on amo at the pinned `239e787e`, and the `bench_809` binary Bench 1372 used (sha256 `41b1613a...`).
- bmo has more free memory than amo did, so B may swap less there and pay less. If B reads >= 0.95x the existing control rule applies: P1 is VOID, and the result is "the residual was not reproduced on a box with free memory", not a pass.
- Walls are compared only inside this window, never with amo's.
- The driver now keeps every round's logs. The registered first-pass read stays the round 2 log; round 1's is report-only.
- A short smoke run (pp2048, V and W8) checks the plumbing first and is not evidence.

## Result (bmo job `01a2b108`, 2026-12-26, read once)

Receipts: `1371_i1344_l2_width_cell/` (`job.log`, `cells/`, `smoke/`; `.r1`/`.r2` = round). Preflight: AC power, load 1.73, swap 862 MB, canary skipped. `dist_stage` was built from `239e787e` with katgpt-rs `63544a035`. All harness runs generated the same token (254).

| arm | wall r1 / r2 (s) | median (s) | vehicle / harness | swapouts r1 / r2 | head `pfwd` median (s) | tail `pfwd` median (s) |
|---|---|---:|---:|---|---:|---:|
| V, measured pass | 45.07 / 54.61 | 49.84 | | 0 / 0 | | |
| B 32768/32768 | 57.51 / 57.21 | 57.36 | 0.869x | 1722908 / 607008 | 26.64 | 30.33 |
| W8 8192/8192 | 43.91 / 47.96 | 45.93 | 1.085x | 0 / 48 | 38.71 (overlaps the tail) | 21.93 |
| H8T32 8192/32768 | 46.06 / 48.44 | 47.25 | 1.055x | 0 / 0 | 22.89 | 23.98 |
| H32T8 32768/8192 | 47.23 / 48.28 | 47.76 | 1.044x | 0 / 0 | 24.50 | 22.83 |

**Registered verdicts**

- **Control: HOLDS.** B reads 0.869x, so the residual was reproduced.
- **P1: PASS as registered.** W8 reads 1.085x against the measured pass and 1.067x against the round 2 first pass (49.01 s). The falsifier did not fire. See the limit below before using this.
- **P2: PASS.** W8's swapouts are under 0.01% of B's. With P1, this supports the memory hypothesis.
- **P3: the head's retained scratch is needed for the cost.** The H8T32 tail runs the same wide body as B's and is 6.35 s faster (6.06 and 6.64 by round, against a 4 s bar). Two boxes at W_c = 32768 would not pay it.

**What it means.** Only the arm with BOTH stages wide swaps, and only that arm is slow. Narrowing either stage alone removes about 10 s. H8T32 runs its stages one after the other, so overlap masking does not explain the gain. The L2 residual is the combined footprint of two wide stages on one 96 GB box. It is not a cold-start cost, nor a property of the tail: B's head is also 3.75 s slower than H8T32's.

**Limit on P1 (written AFTER seeing the numbers).** The second vehicle read was meant to supply an undrifted pass, and it did not. The vehicle's four passes were 38.70 / 38.52 / 39.08 / 45.07 s in round 1 and 49.01 / 55.58 / 55.11 / 54.61 s in round 2, so the registered round 2 first pass was already slow. Against the round 1 first pass (report-only) W8's median is 0.843x. That is not a fair FAIL either, because W8 ran after the box had slowed. The slowdown began before any pp32768 harness arm ran (only the pp2048 smoke came first), and its cause was not measured. So this cell shows that width removes the residual; it does NOT show that W8 reaches 0.95x of an undrifted vehicle. That needs a cell controlling for drift (Issue 1344 L4). Comparisons between harness arms are safer: B is slowest in both rounds, by at least 8.7 s.
