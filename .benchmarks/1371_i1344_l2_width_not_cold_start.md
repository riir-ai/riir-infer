# Bench 1371 — Issue 1344 L2: the pp32k residual is a block-width cost, not a per-process cold start

**Status:** archive read DONE 2026-12-26 (no new GPU work) · same-window cell PRE-REGISTERED below, not run at this commit.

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

**Leading hypothesis, NOT measured:** each stage commits ~31 GB of width-linear scratch at W_c = 32768 (Bench 1344 census) and the head still holds its pool when the tail allocates. Two such sets plus ~27.6 GB of resident state is about 90 GB on a 96 GB box, and those runs show 0.3-1.1 M swapouts against ~2-6 k for the vehicle. If so, the residual comes from hosting BOTH stages on one box, and a two-box run would not pay it.

**Limits of the archive read:** the 1350 widths ran once each in ascending order with no same-window vehicle. Narrow blocks also let the stages overlap, which could hide a stall instead of removing it.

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
