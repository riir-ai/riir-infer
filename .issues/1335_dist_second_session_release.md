# Issue 1335 — the dist harness second-session penalty at 32k: release retained stage resources between sessions (the i1266 T4 gate-lift lane)

**Status:** OPEN — filed from the i1266 T4 cold-cross-cell diagnostic (zed-e10a5021@amo, 2026-12-16; the confirming cells: `.benchmarks/1289_i1266_t2_footprint_probe/cells_t4_a3{,cold}/`, the typing commits `e95e74d5`/`4665993f`/`5c22f6a5`). T1+T2 machinery LANDED `d9706fca` (2026-12-16). **T3 re-cell RAN 2026-12-17 (bench 1344, rig `01a27ebd-e12f`): GATE FAIL at pp32k (0.388×, RustDesk-poisoned window disclosed; ≤16k parity 1.043×/1.010×) — and the census verdict is the load-bearing result: the v1 release arm (flush + explicit `memory_cleanup`) released ~ZERO (avail 37206.2 → 37206.2 MiB); retained-above-baseline ~31.2–31.9 GB per stage — the retained scratch has LIVE holders, unreachable by the pool release. G1 leg 3 PASS (armed reset byte-identical, 524288 rows). plan-641 T4 stays gated. Next: arm v2 — the full release (drop forward → cleanup → rebuild from the Arc-shared weights), the decisive instrument for the live-holder question.**
**Claimed:** zed-e10a5021@amo, 1797754400, expires 2026-12-18T14:10:00+00:00
Claim scope: the machinery fix — `StageCompute::reset_state` gains a full resource release between served sessions (the Metal/wgpu allocator's retained buffers + scratch + KV blocks), parity-gated per the 1330 gate class; then the i1266 T4 registered-posture re-cell (bar ≥ 0.95× at every length) decides the plan-641 T4 ungate.

## The confirmed mechanism (the diagnostic record)

The i1266 T4 arc (three warm-posture attempts + the cold cross-cell) decomposed the 32k residual:

| posture | 32k harness absolute | ratio | variance |
|---|---|---|---|
| cold single session (12-08 same-window, Bench 1288) | 51.7 s | 0.872x | — |
| cold single session (this diagnostic, T3_WARMUP=0) | **50.2 / 50.5 / 56.4 s** | **0.914x** (vehicle-drift caveat ×12 poison) | tight |
| warm second session (attempt 2) | 87.2–109.3 s | 0.412x | ~2× |
| warm second session (attempt 3) | 65.2–124.9 s | 0.480x | ~2× |

- The FIRST session through fresh stage processes is rock-stable across days, postures, and reps (47.5–48.1 s warmup-discarded reads; 50.2–56.4 s cold full reads ≈ the Bench-1288 class). The SECOND session (post-`reset_state`, same processes) runs 1.3–2.5× slower with ~2× rep variance. ≤16k never crosses the line (cold 0.974/0.957x; warm 1.046–1.050x/1.009–1.016x — parity both postures).
- **CONFIRMED (the pre-registered test fired):** cold-32k returns to the ~51.7 s class while warm-32k reads 0.41–0.48x → the second-session state is the mechanism. The named candidate: the Metal/wgpu allocator retains session 1's buffers (full-width scratch, KV blocks, cast/intermediate pools) across `StageCompute::reset_state` — reset is LOGICAL (KV/scratch state zeroed) but the retained allocations double session 2's pressure; only 32k's footprint crosses the box's pressure line when doubled.
- Poison disclosures: the diagnostic run carried ×12 (Zed + a 9-cargo sibling storm, the whole 14-min window) — the confirmation rests on absolute-time agreement (cold 50.2–56.4 s ≈ 51.7 s across days) + the ≤16k-both-postures parity, not on the drifted vehicle (709 vs 846/802 historical tok/s distorts ratios only). Attempt 2's ×4 (rustc) and attempt 3's ×1 (Zed) similarly disclosed; their FAILs were poison-independent via clean reps.

## The fix (this lane)

- [x] T1 — instrument first: the armed census on `StageCompute::reset_state` (`RIIR_DIST_SESSION_RELEASE`, promote-only per the env-switch law, read FRESH per reset so a test arms mid-process): one `[session-release]` line per stage per boundary — adapter avail before→after, released, construction baseline (`TernaryDeltanetGpuForward::available_at_construction`, the session-0 reference), retained-above-baseline (what the allocator still holds that session 0 did not — the number the fix targets). Landed `d9706fca`.
- [x] T2 — the release (arm v1, LANDED `d9706fca`): the same env gate arms `session_pool_release` on the forward — flush → ONE explicit `memory_cleanup` (the vendored Issue-712 patch: fully-free pool pages return to the driver; weights/KV/persistent pages stay — live handles) → probe read. G1: the full_width_gpu_g1 binary's leg 3 pins armed-reset byte identity across the released boundary (session 1 rows == session 0 rows == fresh-stage rows) — PASSED in the cell (524288 rows). **MEASURED INERT at the cell (bench 1344): cleanup released ~0; the retained ~31 GB has live holders — the pool-level release cannot reach it. The arm stays safe (byte-identical) and the census rides it; the release SEQUENCE is superseded by arm v2 (below).**
- [x] T3 — the re-cell: RAN 2026-12-17 (bench 1344, rig `01a27ebd-e12f`, driver `scripts/i1335_t3_session_release_cell.sh`, worktree `e99b3f94ebff`): pp2048 1.043× PASS · pp16384 1.010× PASS · **pp32768 0.388× FAIL** (RustDesk pid 1818 poisoned the measured window — the exact figure is provisional; the FAIL direction is robust: the arm released zero, a3 already failed clean at 0.480×). **plan-641 T4 stays GATED.**
- [ ] T4 — the residual decomposition + the v2 arm: the census localizes the retention (~31 GB/stage above baseline at the boundary; the 32k-vs-16k differential is exactly this term) — the live-holder hunt resolves via the **full-release arm (v2)**: on the same armed gate, drop the whole forward (every forward-held handle frees: the prefill body's caches, `q8_prefill_scratch` OnceLock, the f16b `FrameBucketCache`, the Metal tensor GEMM caches) → cleanup (now the pages ARE fully free) → rebuild from the Arc-shared weights (~5–8 s per boundary; construct-then-assign peak ≈ +1 stage footprint, disclosed — 23 GB headroom at the 32k boundary). The post-rebuild census line decides: released ≈ 31 GB ⇒ the holder was forward-internal and v2 IS the fix → the registered re-cell re-reads; released ≈ 0 ⇒ the holder is outside the forward (process-global) → a different lane. Even cold-32k carries the 9–13% residual (the split-invariant per-process constant) — unchanged by this lane, still the T3-TARGET-RE-POINT levers if the bar stays unmet after a WORKING release.

## Non-goals

- No scratch/kernel rewrites (the pre-registered fix direction is resource release, not compute).
- No warm-up-leg removal (the ≤16k parity gains stand; the release makes the second session behave like the first).
- No 2-box work inside this issue (plan-641 T4's A/B stays gated on THIS issue's T3).

## References

i1266 (the diagnostic arc, CLOSED with this filing) · Bench 1289 (phases 1–4b) · `e95e74d5`/`4665993f`/`5c22f6a5` (the attempt records) · sprint!326 T2 (the worktree rule this lane's cells now follow).
