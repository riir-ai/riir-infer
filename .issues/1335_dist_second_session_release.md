# Issue 1335 — the dist harness second-session penalty at 32k: release retained stage resources between sessions (the i1266 T4 gate-lift lane)

**Status:** OPEN — filed from the i1266 T4 cold-cross-cell diagnostic (zed-e10a5021@amo, 2026-12-16; the confirming cells: `.benchmarks/1289_i1266_t2_footprint_probe/cells_t4_a3{,cold}/`, the typing commits `e95e74d5`/`4665993f`/`5c22f6a5`).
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

- [ ] T1 — instrument first: a diagnostic arm on `StageCompute::reset_state` (env-gated, promote-only per the env-switch law) that logs the retained-allocation census per stage after reset (buffer count/bytes the wgpu/Metal allocator holds vs session 0's baseline). The 32k-vs-16k differential at session 2 is the number the fix targets. Never a silent behavioral change.
- [ ] T2 — the release: full resource release between served sessions (drop/trim the retained pools on reset at the stage seam — the `FullWidthSessionRelease`-class arm), behind the same env gate; byte-identity of the SESSION-0 path (the fresh-stage incumbent) pinned per the G1 gate class; the ≤16k warm legs must stay parity (no regression at lengths that never crossed the line).
- [ ] T3 — the re-cell: the i1266 T4 registered posture (warm-up armed) after the release — bar ≥ 0.95× at every length; PASS ungates plan-641 T4 (the 2-box A/B). Worktree-pinned cell posture per the 1266 infra record (main-clone builds deprecated for cells).
- [ ] T4 — the residual decomposition note: even cold-32k reads 0.872–0.914x (9–13% residual — the split-invariant per-process constant, the ORIGINAL Issue 1266 finding; the scratch release/shrink arms from the T3 TARGET RE-POINT are the named levers if the bar stays unmet after T2). Secondary lever — do NOT open before T3's re-cell prices the release's effect.

## Non-goals

- No scratch/kernel rewrites (the pre-registered fix direction is resource release, not compute).
- No warm-up-leg removal (the ≤16k parity gains stand; the release makes the second session behave like the first).
- No 2-box work inside this issue (plan-641 T4's A/B stays gated on THIS issue's T3).

## References

i1266 (the diagnostic arc, CLOSED with this filing) · Bench 1289 (phases 1–4b) · `e95e74d5`/`4665993f`/`5c22f6a5` (the attempt records) · sprint!326 T2 (the worktree rule this lane's cells now follow).
