# Bench 1344 — i1335 T3: the session-release re-cell at the registered i1266-T4 posture (Bonsai-2.5, release ARMED)

**Verdict: GATE FAIL at pp32k (0.388×) — and the census instrument answered WHY: the v1 release arm (flush + explicit `memory_cleanup`) released ~NOTHING (avail 37206.2 → 37206.2 MiB, "released n/a" = the after-read dipped a hair below before); the retained-above-baseline census reads ~31.2–31.9 GB per stage at the session boundary. The retained full-width scratch is NOT fully-free pool pages — it has live holders, so the pool-level release cannot reach it. plan-641 T4 stays gated.**

Driver: `scripts/i1335_t3_session_release_cell.sh` @ `e99b3f94ebff` (worktree-pinned build), rig job `01a27ebd-e12f-76e2-b299-4536438cf8b3` (amo exclusive, 2026-12-17 02:57:15→03:17:52Z, exit 0, 20m37s).
Posture: the registered i1266 T4 shape — warm-up armed (`--warmup-rounds 1 --serve-sessions 2`), arm A (W_c = prompt_len), vehicle = bench_809 armed stack in-window, 3 reps/length median, bar ≥ 0.95× every length. Model Ternary-Bonsai-2.5-27B-PQ2_0. `RIIR_DIST_SESSION_RELEASE=1` (arm v1: census + flush + one explicit `memory_cleanup` + probe read at every `StageCompute::reset_state`).

## Cells

| length | vehicle tok/s | harness tok/s | ratio | verdict |
|---|---|---|---|---|
| pp2048 | 1143.44 | 1192.08 (1.714/1.719/1.718 s) | **1.043×** | PASS |
| pp16384 | 968.95 | 978.73 (18.773/16.740/16.666 s) | **1.010×** | PASS |
| pp32768 | 842.81 | 327.07 (105.653/100.185/98.509 s) | **0.388×** | **FAIL** |

The ≤16k parity legs match the pre-fix class exactly (a3: 1.050×/1.009×; cold: 0.974×/0.957×) — the arm changed nothing it shouldn't. The pp32k FAIL is WORSE than a3's 0.480×, but the vehicle anchor drifted faster in this window (842.81 vs a3's 801.60 tok/s) and the window was poisoned (below) — the honest cross-run comparison is directional only. What is NOT directional: the mechanism verdict.

## The census finding (poison-independent — memory counters, not wall clocks)

At every session boundary (both stages, every rep, every length):

```
[session-release] layers [32,64): avail 37206.2 MiB → 37206.2 MiB (released n/a) · construction baseline 68420.9 MiB (retained-above-baseline 31214.7 MiB)
[session-release] layers [0,32): avail 36566.2 MiB → 36566.2 MiB (released n/a) · construction baseline 68421.0 MiB (retained-above-baseline 31854.9 MiB)
```

- Construction baseline: ~68.4 GB available (both stages' weights + persistent state + Metal tensor caches committed ≈ 27.6 GB of the 96 GB box).
- At the boundary: ~37.2 GB available → **~31 GB committed above baseline**, stable across reps and lengths ≥16k.
- `memory_cleanup()` (explicit, post-flush, pre-probe) moved the needle **zero**: the retained scratch class is not free pages waiting for the Issue-712 reclaim — it is either live handles (caches holding the p=32768-class buffers across calls) or allocations outside CubeCL's pool that cleanup never sees.
- Box-state corroboration: with ~37 GB free at the boundary, session 2's fresh ~31 GB of scratch barely fits — the pressure/swap signature the diagnostic named is exactly this.

**The v1 arm is measured SAFE-but-INERT.** G1 leg 3 (`full_width_gpu_g1`): armed reset between two identical row ladders → session 0 == session 1 == fresh stage, 524288 rows bit-identical (`test result: ok. 1 passed`). The release changes no bytes; it just doesn't release.

## Poison disclosure (the ratios carry it)

`POISONED ×2`: Zed Dev resident pid 77117 at 02:57:31Z (12h23m-old editor, the owner-exempt class, a helper spawn at job start — build phase); **RustDesk pid 1818 at 02:58:46Z — a remote-desktop session, a REAL sustained CPU contender**, covering most of the measured legs (clean only the final 4 min). Kept by the notified agent after a ×1 single-hit read that raced the second hit (the decide-window had passed by the time the RustDesk line surfaced). PROVENANCE: `power=AC Power load=6.77 swap=3554.38M canary=skipped powermode=0(auto) ane=ok` — load 6.77 and 3.5 GB swap corroborate the contender.

**What survives the poison:** the census (memory counters), the G1 byte-identity, the ≤16k parity, and the FAIL direction at pp32k (the arm released zero — no mechanism by which warm-32k improved; a3 already failed clean at 0.480×). What does NOT survive: the exact 0.388× figure — treat as poisoned-provisional; the v2 cell re-reads it.

## Arm v2 cell (2026-12-17 05:44→06:03Z, job `01a28205-adfe` / rig tail `ae3ae3be`, sha `754e20480066`, receipts `cells_v2/`)

Same registered posture, `RIIR_DIST_SESSION_RELEASE` arm v2 = drop-forward → flush → explicit cleanup → probe → rebuild. Ratios: pp2048 **1.007×** PASS · pp16384 **0.998×** PASS · pp32768 **0.587× FAIL** (491.98 tok/s; warm-32k 59.369/75.909/66.605 s — median 66.6 s, a 34% improvement over v1's 100.2 s median). ⚠ Poison ×86 through the WHOLE window (the sprint!520 closing lane's bare-shell gate builds ran 05:45–06:03 alongside; last hit 06:03:47, poisoned to the end) — every ratio here is tainted; the census is not.

**Census verdict (poison-independent): PARTIAL release — 5087.9 MiB of ~31 GB — and the ORDER DEFECT identified.** The v2 sequence constructed the NEW forward BEFORE assigning (dropping) the old one, so the new construction re-grabbed freshly-freed pool slices before `memory_cleanup` ran: the pages were no longer fully free, and cleanup released only the truly-abandoned ~5 GB. The post-boundary committed set still carries ~26 GB of unreclaimed old scratch (avail 41.7–42.3 GiB vs the TRUE construction baseline 68.4 GiB → ~54 GB committed vs 27.6 at true construction). The census baseline field itself is INVALID this run — it reads the REBUILT forward's mid-peak construction (26.7–27.4 GiB, old forward still alive), which is why `retained-above-baseline` prints 0.0 MiB; the stage must carry the ORIGINAL baseline instead (the v3 fix).

**Warm-32k moved 100 s → 66.6 s with 5 GB released — the retained memory is the dominant term, and the drop-first ordering is the remaining lever (arm v3).** Also recorded: even a PERFECT release converges warm-32k to the cold single-session class (50.2–56.4 s = 0.79–0.91×) — the ≥0.95× bar at pp32k is unreachable by ANY release arm alone; it needs the cold-class residual (the split-invariant per-process constant, Issue 1266's original finding, the T3-TARGET-RE-POINT scratch levers). The issue's honest terminal verdict shape is therefore: "second-session penalty eliminated (warm == cold within noise)" — the ≥0.95 absolute FAIL vs that is Issue 1266's residual, a separate lane.

## Arm v3 cell (2026-12-17 06:09→06:27Z, job `01a2829d-5fd8` / rig tail `da6a3b99`, sha `b76eb09f4fbe`, receipts `cells_v3/`)

Drop-first ordering (fwd → Option: take + drop → flush → explicit cleanup → probe → rebuild) + the stage-level ORIGINAL baseline. Ratios: pp2048 **1.003×** PASS · pp16384 **0.995×** PASS · pp32768 **0.638× FAIL** (540.28 tok/s; warm-32k median ≈60.7 s). ⚠ Poison ×31 through the whole window (the s520 lane's gate builds again, 06:09→06:27, poisoned to the end) — ratios tainted; census solid.

**Census verdict: the release ladder is measured end to end — the holder is PROCESS-GLOBAL.** The three-point read: avail 37.2 GiB → 49.7–50.1 GiB after drop+cleanup (**released 12.9–13.1 GB** — 2.5× v2's 5.1 GB, ~zero in v1) → 38.5–38.9 GiB after rebuild (the fresh forward re-consumed ~11.2 GiB). Net boundary effect ≈ +1.7 GiB free, and **~18–28 GB survives a FULL forward drop + explicit cleanup** — with every forward-held handle gone, the surviving pages are retained by the CubeCL pool itself (the vendor doc's GC-lag/cross-stream-pin class: "a garbage-collection task that has not released its cross-stream pins yet, which can lag behind an explicit memory_cleanup") or wgpu's Metal allocator — NOT by any forward-internal cache. The original-baseline fix reads honestly this run (79.6 GiB at clean construction → the retained term 40.7–41.3 GiB is real).

**Warm-32k: 100.2 (v1) → 66.6 (v2) → ≈60.7 s (v3) vs the cold class 50.2–56.4 s** — approaching parity with the second-session penalty mostly eliminated; the remaining warm-vs-cold gap rides the unreclaimed pool pages. **The named next lever is the pool-REBUILD API** (the vendored `ComputeClient` pool-layout machinery: "the current stream's pools are rebuilt in place when nothing is live in them — reconfigure at a quiescent point… retry after the remaining work drains") called between cleanup and rebuild at the boundary — a new pre-registered iteration (the arm is a pool-posture change, not a code-shape change). The ≥0.95× pp32k bar stays unreachable by release arms (the Issue-1266 residual, recorded above); the honest terminal shape for THIS issue remains warm==cold + the residual as its own lane.

## The next lever (T2-v2 — the full release the issue's T2 originally named)

The census localizes the failure: ~~drop-the-forward~~ **drop-FIRST** is the decisive instrument AND the candidate fix in one arm — every forward-held handle (the prefill body's caches, `q8_prefill_scratch` OnceLock, the f16b `FrameBucketCache`, the Metal tensor GEMM caches) frees on drop, then the pool release reclaims the pages, then the stage rebuilds the forward from its Arc-shared weights (~5–8 s per boundary, negligible against 50–100 s sessions; v2's construct-then-assign order re-grabbed the freed pages before cleanup — the v2 receipt above). A fresh forward is bit-identical by the fresh-stage determinism leg, so the G1 class carries. Arm v3 rides the SAME `RIIR_DIST_SESSION_RELEASE` promote-only gate (drop → flush → cleanup → probe → rebuild, in that order; the stage carries the ORIGINAL construction baseline so the retained term reads true).

## Receipts

`cells/` (this dir): harness_pp*.times, head/tail_pp*.last.log, session_release_census.txt. Job log: `~/.agent-mail/jobs/logs/01a27ebd-e12f-76e2-b299-4536438cf8b3.log`. Lane: `riir-infer/.issues/1335` (T1 `[x]` T2 `[x]`-v1-inert T3 `[x]`-FAIL T4 open).
