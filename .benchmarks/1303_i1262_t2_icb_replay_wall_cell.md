# Bench 1303 — Issue 1262 T2: the ICB-replay WALL A/B (the deciding cell Bench 1261 named) — G1 PASS, the remedy LOSES 1.53× per dispatch; T2 closes MEASURED-NEGATIVE

**Date:** 2026-12-07T23:36Z · **Box:** amo (M5 Ultra, exclusive rig job `3c48386b` / `01a252dc-52a5`) · **Session:** zed-839946f1@amo (the i1262 T2 lease, exp 2026-12-09T00:00Z)
**PROVENANCE (quoted, the box-state law):** `power=AC Power load=3.41 swap=22.88M canary=skipped powermode=0(auto)` — preflight PASSED, quiet window (wait-for-quiet probe 1 at load 3.41; AC settle 884 min).
**Cell:** riir-ai `9df0eabec` (`crates/riir-gpu/tests/i1262_icb_wall_ab.rs` + the MSL include-text twin), run from a detached worktree + sibling mirror (the shared checkout untouched — its sibling WIP is never a lane's to merge).

## The instrument

The deciding cell Bench 1261 priced "INFINITE break-even on host economics alone" and named this wall read as the one instrument that could still flip the verdict: replay-vs-direct per-dispatch WALL over the static-class dispatch unit, after the fence lever landed (snapshot-future harvest, Bench 1243 — 1261 T4's own condition). The unit = the gate_up GEMV (T0 census #1, 28.0% of the token, Bench 1295) as the raw-MSL field kernel at the league geometry [32960×5120], grid 4120 tpg × 64 threads, on the shared CubeCL queue.

## The debugging arc (recorded — each failure is a mechanism fact)

1. **v1 (exit 11):** the cell script ff-merged the SHARED riir-ai checkout — aborted on sibling tracked WIP. Fix: detached worktree + sibling-symlink mirror; the script grew a mirror-guard (riir-ai MUST resolve to the worktree).
2. **v2/v3 (exit 14):** 9 release-only compile errors — the debug `cargo check` compiled the cfg-gated body to NOTHING (`not(debug_assertions)` is part of the gate), so the first real compile was the booked job. Fixes: `Deref` + `ForeignType/ForeignTypeRef` trait scopes (`from_ptr`/`.deref()` on owned handles), `contents()` is `*mut c_void` (cast at both copy sites), slice-typed `median`, two unused params.
3. **v4 (exit 15, THE FINDING):** G1 failed — replay wrote exactly rows 0–511 (64 threadgroups of 4120), sentinel NaN elsewhere. Root cause: **`concurrentDispatchThreads` takes THREADS-per-grid; the cell recorded the THREADGROUP count** (4120 interpreted as 4120 threads ÷ 64 = 64 tpg). The direct arm used `dispatch_thread_groups` (threadgroups, correct) — the arms disagreed by API semantics, not by replay behavior. Fix `9df0eabec`: record `(rows/8)·64` as threads; ALSO dropped a bogus `setMaxThreadgroupsPerDimension` msg_send block — the descriptor has NO such property (SDK header verified: the property list is commandTypes/inherit\*/max\*BindCount/support\*; the unbound selector threw the NSException the local mini-run tripped). The machinery's smoke fixture never caught the threads-vs-threadgroups trap because its grid (16 tpg under dispatch_threads semantics) was small enough to look correct either way.
4. **v5 (exit 0, THIS RECORD):** G1 `direct == replay == source` bit-exact (32960 rows, NaN sentinels overwritten — the engagement proof: the replay executed and wrote every row).

## The measurement (per-dispatch wall, 256 dispatches/block, 5 ABBA rounds, one drain per block, trailing direct leg = the within-round drift control)

| arm | µs/dispatch (median) | vs direct |
|---|---|---|
| direct (per-dispatch encode, the incumbent twin) | **54.63** | 1.00× |
| replay (B319 remedy: blit-copy + private-ICB execute) | **83.46** | **1.53×** |
| source (execute-from-source, the degradation posture) | 59.18 | 1.08× |

Pair rows (direct lead/trail · replay · source): 54.13/54.30 · 83.46 · 59.22 — 54.19/54.63 · 83.50 · 59.05 — 54.64/54.72 · 82.80 · 59.38 — 54.71/54.84 · 83.04 · 59.18 — 54.18/54.18 · 83.56 · 59.11. The direct legs are tight (54.18–54.84) and the trailing legs match the leading legs within 0.6% — no drift confound; replay is consistently 1.52–1.54×, source 1.08×, every round.

Per-token projection at the census's 1129 static commands/token: direct 61.7 ms · replay 94.2 ms · source 66.8 ms — the replay MECHANISM alone (before any integration cost) prices ~+32.6 ms/token over direct on this unit's class.

## The verdict

**MEASURED-NEGATIVE — the B319 replay remedy loses 1.53× per dispatch at the league geometry on this driver (macOS 27.2.1, M5 Ultra), even on WALL economics where Bench 1261's host-only pricing could not see.** The degradation-tax arm confirms the remedy is the right replay posture (source degrades toward 1.08× and #1993's larger tax did not reproduce at this block size) — but the mechanism's floor is ABOVE direct encoding: the per-replay blit-copy + ICB execute costs more than just encoding the dispatch. Break-even remains INFINITE; the wall read the deciding cell named has now been taken and it CONFIRMS the no-go rather than flipping it. Per the demote law: **NO code change** — the machinery stays built-not-linked (`riir-infer-laya icb_replay.rs`), the incumbent per-op encode path is untouched, the cell is the record.

**What this closes:** i1262 T2 (the per-dispatch floor rung, the ICB-replay consumption) — CLOSED-NEGATIVE. The 1181 lineage is fully reconciled: machinery built + contract-gaps fixed + census run + break-even priced + the named deciding wall cell executed negative.

**What survives as landed assets:** the wall cell itself (a 5-min reusable instrument for any future ICB-class question), the grid-as-threads contract note (the trap is now written down: `concurrentDispatchThreads` takes THREADS; `IcbCommand.grid`'s doc says THREADS — cell authors must pass threads, never threadgroups), the mirror-guard + detached-worktree cell posture (the shared-checkout WIP protection), and the honest negative.

**The lane's next candidate (routing, not a claim):** the T0 ranking's #2 family gdn_proj+proj_concat (27.5% combined) — T1b, a NEW arm-design campaign starting from a fresh geometry census (the C1 lesson: never a transferred bandwidth argument). The per-dispatch floor lever itself remains open only in forms that are NOT ICB-replay (e.g. fewer, larger dispatches — the fusion families already partially landed as F2/F3/F6/F7 twins).
