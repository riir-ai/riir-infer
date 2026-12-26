# Bench 1372 — i1335 T4: the arm-v4 pool-rebuild clean-window parity cell (warm == cold, W_c=8192)

**Verdict: PARITY PASS — the second-session penalty is eliminated at every length.** The prereg's
terminal shape (warm == cold within noise, `.issues/1335` v4-P3) holds in a clean window: warm/cold
1.130x / 1.083x / **0.991x** at pp2048 / pp16384 / pp32768 — the penalty direction (warm slower
than cold) is gone; the warm arm BEATS cold at the short lengths (the warm-up session primes the
allocator + pipelines — a warm ADVANTAGE, never a penalty).

**v4 mechanism verdict: NO-GO (the pre-registered falsifier's GC-pin branch, v4-P4).** The pool
rebuild (`configure_memory_pools(Preset(SubSlices))`, layout-neutral, 3-attempt bounded retry)
returned `rebuilt=false` at ALL 3 attempts with 0.0 MiB released — live slices persist across the
drop+cleanup boundary (the vendor doc's lagging-GC-pin class), so the rebuild cannot fire at this
boundary. The surviving retained-above-baseline term (~22.1–22.3 GB/stage at pp32768, the v3 class
~18–28 GB) is therefore NOT pool-bookkeeping-reclaimable by this arm — it routes to the i1344/L1
ownership check (logical bytes vs pool retention), whose L3 note explicitly awaited this read.

## The cell (job `01a2b02a-dcee-77a0-b747-84d4e60f5adc`, exit 0, 02:56Z)

- Tree: worktree `wt-i1335t4` @ `8225d4e6` (the v4 seam `c852c208` + the rustc-only quiet gate `2717284c`); driver `scripts/i1335_t4_pool_rebuild_cell.sh`.
- Posture: `gpu,dist_full_width,bonsai2_hadamard,prefill_f16b`, W_c pinned `RIIR_DIST_FULL_WIDTH_BLOCK=8192` (bench 1350 production posture; the width ladder stays the i1344/L2 lane's), model `Ternary-Bonsai-2.5-27B-PQ2_0.gguf`, split 32, warm arm = warmup 1 + 2 sessions + `RIIR_DIST_SESSION_RELEASE=1`, cold arm = 1 session fresh processes unarmed, 3 reps each, same window.
- Quiet gate: waited out unmanaged noise (rustc-class only after the r2 `cargo`-path false positive was fixed — 322 tolerated blips recorded by the rig arbiter, never poison), then ran clean.
- Engagement: every warm cell carries the `[session-release]` census line with the `pool-rebuild ... rebuilt false in 3 attempt(s)` field (the script's exit-3 green-blank refusal enforced it; exit 0 = all present).

## The numbers (median of 3, tok/s)

| length | cold (unarmed, 1 session) | warm (v4 armed, 2 sessions) | warm/cold | vehicle (bench_809 same-window) | warm/vehicle |
|---|---|---|---|---|---|
| pp2048 | 948.59 | 1071.69 | 1.130x PARITY | 1117.96 | 0.959x |
| pp16384 | 899.68 | 973.90 | 1.083x PARITY | 932.88 | 1.044x |
| pp32768 | 766.27 | 759.73 | **0.991x PARITY** | 691.98 | 1.098x |

The pp32768 cold class (41.2-44.8 s, median 42.8 s) is a NEW band, NOT the bench-1344 cold band
(50.2-56.4 s at W_c=32768) - the width work (W_c=8192) moved the cold class itself. (Corrected
2026-12-26T03:1xZ per the 1344-lane review; the original text wrongly claimed the old band.)

## The census receipt (pp32768 rep 3, both stages)

- `layers [32,64)`: avail 61398.7 MiB → 68695.0 after drop+cleanup (**released 7296.2 MiB**) → 68695.0 after pool-rebuild (**v4 released 0.0 MiB, rebuilt false in 3 attempt(s)**) → 57522.9 after forward rebuild · construction baseline 79625.2 (retained-above-baseline **22102.3 MiB**)
- `layers [0,32)`: avail 61238.2 MiB → 68534.4 after drop+cleanup (**released 7296.2 MiB**) → 68534.4 after pool-rebuild (**v4 released 0.0 MiB, rebuilt false in 3 attempt(s)**) → 57346.5 after forward rebuild · construction baseline 79625.2 (retained-above-baseline **22278.7 MiB**)

READING CORRECTION (2026-12-26T03:1xZ, per the 1344-lane review - the census's retained-above-baseline
is a POST-REBUILD figure and double-counts the new forward): the true release-irreducible survivor is
the POST-DROP committed remainder = baseline − after_drop_cleanup = **10930.2 MiB** ([32,64]) /
**11090.8 MiB** ([0,32]) ≈ **10.8-10.9 GiB at W_c=8192**; the remaining ~11.2-11.4 GiB of the ~22 GB
figure is the NEW forward's own allocation (68695.0 − 57522.9 = 11172.1 MiB on [32,64]). Committed
BEFORE release at this boundary = 79625.2 − 61398.7 = **18226.5 MiB** ([0,32]; 18387.0 on [32,64]) vs
the v3 cells' ~43 GB (43059/42419 MiB) at W_c=32768 - the footprint shrank ~2.3x from the WIDTH
change alone, never from v4 (which released 0.0 MiB).

## The close (per v4-P4's second branch, pre-registered)

1. **Terminal verdict (the T4 decision's recorded shape): "second-session penalty eliminated (warm == cold within noise)"** — measured, clean window, production posture. The plan-641 T4 ungate decision reads THIS shape (never the dead ≥0.95x pp32k absolute) — routed to the 641 lane.
2. **v4 is the last release-arm rung and it is a mechanism NO-GO** (rebuilt=false ×3): the release ladder closes at v3's drop-first release (7.1–7.3 GB/stage + the fresh forward rebuild), which is SUFFICIENT for parity. No re-tunes (the prereg forbids them; the falsifier is binding).
3. **The post-drop survivor (~10.8-10.9 GiB at W_c=8192, the corrected fixed-width figure) routes to i1344/L1** (the fixed-width logical-bytes-vs-pool-retention ownership check). CORRECTED framing: the footprint DID shrink with the width (committed-before-release 43059/42419 MiB at W_c=32768 → 18387/18226 MiB at 8192); what v4 proved is only that the REBUILD MECHANISM cannot fire (rebuilt=false x3) - the width-driven shrink is bench-1350's doing, not the release arm's. L1 stays open + unclaimed per the 1344 lane (their file, their claim).
4. **CORRECTED (2026-12-26T03:1xZ, per the 1344-lane review): THIS CELL CANNOT ADJUDICATE the >=0.95x pp32k bar** - the vehicle DRIFTED mid-window (its default/warm pass read 40.42 s / 810.68 tok/s; its measured armed median 47.35 s / 691.98 tok/s), so cold/vehicle reads 1.107x against the drifted median but **0.945x against the first-pass anchor** - under the bar one way, over it the other; the bar is neither confirmed dead nor met by this receipt. The bar question routes to the 1344/L2 both-passes cell (queued by the 1344 lane), which reads BOTH vehicle passes. (The original text wrongly claimed the bar "re-confirmed dead"; the 641 lane was mailed the same wrong line and has received the correction.)

Receipts: `1344_i1335_t4_pool_rebuild_cell/cells/` (times, census, per-cell logs, vehicle logs).
BENCH-RECORD-DONE
