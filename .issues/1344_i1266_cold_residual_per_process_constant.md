# Issue 1344 — the i1266 cold residual: the split-invariant per-process pp32k constant (the T3 TARGET RE-POINT levers)
**Status:** OPEN — L2 and L3 closed 2026-12-26: the residual is two full-width stages sharing one box, not a per-process constant ([Bench 1371](../.benchmarks/1371_i1344_l2_width_not_cold_start.md)). L1 allocation accounting completed in Issue 1372. L4 retains the lease here. The sections below keep the original (refuted) framing. Feeds plan-641 T4.
**Lease released:** zed-9ea9ecf0@amo, epoch 1797939969, was expires 2026-12-24T14:20:00Z — lapsed unworked past the second lapse point; the sweep may claim fresh (L1 = the fixed-width logical-bytes-vs-pool-retention ownership check; L2 instrument-first; L3 waits on the i1335 v4 pool-reclaim).
**Lease closed:** katgpt-rs-db@amo, 1798246563, was expires 2026-12-28T00:56:03Z — closed at 1798267500 with L2 and L3 done; L1 was never claimed.
**Claimed:** zed-25@amo, 1798283383, expires 2026-12-28T12:00:00Z
(scope of the live claim: L4 only, the drift-controlled W8 cell. L1 accounting is complete.)
Claim scope: file-and-route first (this filing); the levers below are pre-measured directions, not booked cells.

## The finding (measured, four windows)

The 1-box dist harness at pp32k carries a **split-invariant per-process constant**: even the COLD single-session class (fresh processes, no second-session history) reads **0.79–0.91× of the same-window vehicle** (50.2–56.4 s vs ~39–41 s; Bench 1288's 51.7 s = 0.872×, the i1266 diagnostic's 50.2–56.4 = 0.914× under poison, the i1335 ladder windows consistent). This residual is INDEPENDENT of the second-session retention mechanism (riir-infer 1335 — the arm ladder proved the retained-pool release moves warm-32k 100.2 → 66.6 → ≈60.7 s toward the cold class; bench 1344 cells{,_v2,_v3}) — a perfect release converges warm to COLD, and cold itself carries this 9–21% residual.

Consequence recorded in bench 1344 + i1335 T4: **the ≥0.95× pp32k bar is unreachable by ANY release arm alone.** The plan-641 T3/T4 gate's pp32k leg cannot pass on release work; it needs THIS residual closed (or the bar's premise formally amended by the 641 lane).

## The named levers (from the i1266 T3 TARGET RE-POINT, carried here)

- [x] **L1 — fixed-width allocation accounting.** [Measured counters](../.docs/011_dist_prefill_width_probe.md#allocation-accounting-at-width-8192) from `f54407d5` show only 6,400 live bytes per stage after cleanup and 16/32 MiB reserved. The remaining Metal headroom gap is unattributed. This result does not authorize a scratch-size change or settle L4.
- [x] **L2 — the per-process constant decomposition**: what exactly is the ~10 s/process gap? Candidates: per-process JIT compile (first-session-only? measure session-2-of-fresh-pair), weight upload wall (~5 s/stage ×2, pipelined?), the wire handoff, the vehicle's own in-process warm advantage. The i1335 census machinery (avail probes) + a per-phase stopwatch answer this cheaply — instrument first, no lever coding. **2026-12-26 (katgpt-rs-db@amo): the "per-process constant" premise is REFUTED from archived receipts ([Bench 1371](../.benchmarks/1371_i1344_l2_width_not_cold_start.md)): the fixed cost is tail-only, absent at 2048/16384 cold, and absent at W_c <= 16384 for the same prompt. The confirming same-window cell is pre-registered there; this box closes on its read.** **CLOSED 2026-12-26: only the arm with both stages at W_c = 32768 swaps and is slow (57.4 s against 45.9-47.8 s); narrowing either stage removes ~10 s.**
- [x] **L3 — the release-arm residue**: arm v3 released 13 GB and the pool still holds ~18–28 GB process-globally (the v4 pool-rebuild lever, owned by i1335 T4). If v4 reclaims the pages, the FOOTPRINT term of this residual may shrink with it — re-read this issue's L1 numbers after v4. **CLOSED 2026-12-26: v4 reclaimed nothing (`rebuilt false`, 0.0 MiB, every armed row of [Bench 1372](../.benchmarks/1372_i1335_t4_pool_rebuild_parity.md)), so it moved no L1 number. The smaller footprint in that cell comes from W_c = 8192, not from v4.**
- [ ] **L4 — W8 against an undrifted vehicle**: Bench 1371 passes 0.95x as registered, but the vehicle slowed from 38.7 s to 55 s inside the window, starting before any pp32768 harness arm ran. Pre-register a cell that controls for drift: one vehicle pass per process, order alternated with W8, and a rest or a fixed reference pass between runs. First find out what slows the vehicle (heat, clocks or memory). The plan-641 T4 ungate should wait for this read. **Pre-registered as [Bench 1373](../.benchmarks/1373_i1344_l4_drift_controlled_w8.md) (2026-12-26).**

## Non-goals

- No second-session retention work here (i1335 owns it through v4).
- No bar amendment from this lane — the ≥0.95 reading belongs to the plan-641/652 pre-registered gates.

## References

i1266 (the residual's founding arc) · i1335 + bench 1344 (the arm ladder + census; the terminal-shape finding) · plan 641 §3 T3 (the gate the residual blocks) · the 641 lane's T0 width probe (`5aeae9888`, 1a0e9f5b, 70d360d5).
