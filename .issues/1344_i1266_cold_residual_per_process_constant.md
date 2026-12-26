# Issue 1344 — the i1266 cold residual: the split-invariant per-process pp32k constant (the T3 TARGET RE-POINT levers)

**Status:** OPEN — filed 2026-12-18 from the i1335 arm-ladder close (zed-9ea9ecf0@amo; the explicit cold-residual handoff the plan-641 lane asked for). Feeds plan-641 T4's ungate decision.
**Lease released:** zed-9ea9ecf0@amo, epoch 1797939969, was expires 2026-12-24T14:20:00Z — lapsed unworked past the second lapse point; the sweep may claim fresh (L1 = the fixed-width logical-bytes-vs-pool-retention ownership check; L2 instrument-first; L3 waits on the i1335 v4 pool-reclaim).
**Claimed:** katgpt-rs-db@amo, 1798246563, expires 2026-12-28T00:56:03Z
(scope of the live claim: L2 only, from the archived receipts plus one same-window width cell.)
Claim scope: file-and-route first (this filing); the levers below are pre-measured directions, not booked cells.

## The finding (measured, four windows)

The 1-box dist harness at pp32k carries a **split-invariant per-process constant**: even the COLD single-session class (fresh processes, no second-session history) reads **0.79–0.91× of the same-window vehicle** (50.2–56.4 s vs ~39–41 s; Bench 1288's 51.7 s = 0.872×, the i1266 diagnostic's 50.2–56.4 = 0.914× under poison, the i1335 ladder windows consistent). This residual is INDEPENDENT of the second-session retention mechanism (riir-infer 1335 — the arm ladder proved the retained-pool release moves warm-32k 100.2 → 66.6 → ≈60.7 s toward the cold class; bench 1344 cells{,_v2,_v3}) — a perfect release converges warm to COLD, and cold itself carries this 9–21% residual.

Consequence recorded in bench 1344 + i1335 T4: **the ≥0.95× pp32k bar is unreachable by ANY release arm alone.** The plan-641 T3/T4 gate's pp32k leg cannot pass on release work; it needs THIS residual closed (or the bar's premise formally amended by the 641 lane).

## The named levers (from the i1266 T3 TARGET RE-POINT, carried here)

- [ ] **L1 — per-session scratch shrink**: the full-width body at p=32768 allocates the ~31 GB scratch set per session (bench 1344 census: retained-above-baseline 31.2–31.9 GB/stage before release work). Shrinking the p-wide buffers (chunked compute INSIDE the block body — the width effect is per-GEMM-call, plan 641 §0.1: chunk boundaries cheap) trades launch count for working set. Needs a width-vs-footprint probe at fixed W_c (the 641 lane's T0 width probe at `5aeae9888`/1a0e9f5b is the natural vehicle — coordinate, never double-book). **HOLD RELEASED 2026-12-18T13:4xZ — the T0 receipt LANDED (bench 1350 + plan-641 T0 @ `783aee76`, isolated amo run `173a15c7` at the dispatch gate `e91fc158`, all 30 blocks verified f16-B): the width curve on 2.5 INVERTS the §2 plateau premise — full width (W_c=32768) is the SLOWEST cell (47.326 s reference) and 4096/8192 beat it by 21.8–22.9% (36.498/37.000 s); the amended Arm B rides W_c=8192 (Claude delegated verdict DO session 7a299e52). Implication for THIS lane (CLARIFIED 2026-12-18T13:4xZ per codex-e50cddb8b664@m3's correction): the 4–8× fewer rows per block applies to the WIDTH-LINEAR buffers only — retained pool size, peak memory, and whether the ~31 GB posture persists at 8192/4096 remain UNMEASURED (the pool's page layout and the exclusive/sliced-pool split for oversized allocations can change non-linearly with slice width). Bench 1350 selected 8192 for EXPERIMENTAL Arm B only (4096 fallback) — no production or memory-reduction claim until measured. L1's content is therefore exactly the FIXED-WIDTH scratch ownership check: at one width, distinguish LOGICAL BYTES (the live handle census the forward owns) from POOL RETENTION (committed pages the allocator holds after the handles free — the i1335 v3 measured ~18–28 GB of the latter at W_c=32768); the i1335 census machinery (avail probes + the drop-test sequence) answers it. No inference from width arithmetic to memory behavior.**
- [ ] **L2 — the per-process constant decomposition**: what exactly is the ~10 s/process gap? Candidates: per-process JIT compile (first-session-only? measure session-2-of-fresh-pair), weight upload wall (~5 s/stage ×2, pipelined?), the wire handoff, the vehicle's own in-process warm advantage. The i1335 census machinery (avail probes) + a per-phase stopwatch answer this cheaply — instrument first, no lever coding. **2026-12-26 (katgpt-rs-db@amo): the "per-process constant" premise is REFUTED from archived receipts ([Bench 1371](../.benchmarks/1371_i1344_l2_width_not_cold_start.md)): the fixed cost is tail-only, absent at 2048/16384 cold, and absent at W_c <= 16384 for the same prompt. The confirming same-window cell is pre-registered there; this box closes on its read.**
- [ ] **L3 — the release-arm residue**: arm v3 released 13 GB and the pool still holds ~18–28 GB process-globally (the v4 pool-rebuild lever, owned by i1335 T4). If v4 reclaims the pages, the FOOTPRINT term of this residual may shrink with it — re-read this issue's L1 numbers after v4.

## Non-goals

- No second-session retention work here (i1335 owns it through v4).
- No bar amendment from this lane — the ≥0.95 reading belongs to the plan-641/652 pre-registered gates.

## References

i1266 (the residual's founding arc) · i1335 + bench 1344 (the arm ladder + census; the terminal-shape finding) · plan 641 §3 T3 (the gate the residual blocks) · the 641 lane's T0 width probe (`5aeae9888`, 1a0e9f5b, 70d360d5).
