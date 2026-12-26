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

The pp32768 cold class itself (766.27 tok/s ≈ 42.7 s for 32768 tok) sits in the bench-1344 cold
band; warm/vehicle 1.098x at pp32768 is consistent with bench 1371's tail-only width finding (the
vehicle's own posture differs at the tail).

## The census receipt (pp32768 rep 3, both stages)

- `layers [32,64)`: avail 61398.7 MiB → 68695.0 after drop+cleanup (**released 7296.2 MiB**) → 68695.0 after pool-rebuild (**v4 released 0.0 MiB, rebuilt false in 3 attempt(s)**) → 57522.9 after forward rebuild · construction baseline 79625.2 (retained-above-baseline **22102.3 MiB**)
- `layers [0,32)`: avail 61238.2 MiB → 68534.4 after drop+cleanup (**released 7296.2 MiB**) → 68534.4 after pool-rebuild (**v4 released 0.0 MiB, rebuilt false in 3 attempt(s)**) → 57346.5 after forward rebuild · construction baseline 79625.2 (retained-above-baseline **22278.7 MiB**)

## The close (per v4-P4's second branch, pre-registered)

1. **Terminal verdict (the T4 decision's recorded shape): "second-session penalty eliminated (warm == cold within noise)"** — measured, clean window, production posture. The plan-641 T4 ungate decision reads THIS shape (never the dead ≥0.95x pp32k absolute) — routed to the 641 lane.
2. **v4 is the last release-arm rung and it is a mechanism NO-GO** (rebuilt=false ×3): the release ladder closes at v3's drop-first release (7.1–7.3 GB/stage + the fresh forward rebuild), which is SUFFICIENT for parity. No re-tunes (the prereg forbids them; the falsifier is binding).
3. **The surviving ~22 GB retention routes to i1344/L1** (the fixed-width logical-bytes-vs-pool-retention ownership check) — L1's numbers re-read post-v4 per L3's note: the footprint term did NOT shrink (the rebuild never fired), so L1's census machinery answer stands as the live instrument.
4. The ≥0.95x pp32k absolute bar stays dead (bench 1344's falsifier fired; re-confirmed here: the cold class itself reads 0.99–1.10x of the same-window vehicle — the bar's premise is void).

Receipts: `1344_i1335_t4_pool_rebuild_cell/cells/` (times, census, per-cell logs, vehicle logs).
BENCH-RECORD-DONE
