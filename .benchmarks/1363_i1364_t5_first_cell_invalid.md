# Bench 1363 — Issue 1364 T5 first cell: measurement-INVALID (NO-VERDICT) — the BARE arm's 2× swing under 149 daemon blips (rustc/clang/ld/riir_refine) disqualifies the A/B; the load gate is pinned, the retry runs in the night window

**Status:** LANDED (2026-12-24, zed-f52f9c82@m3). The first T5 cell — job
`01a2a6ef-e458-7de1-9d5e-b0203f1ecfe8` on amo, Exclusive lane, worktree
`813738c7` + katgpt-rs mirror `129a0bbc` — RAN END-TO-END (exit 0: smoke +
5 interleaved BARE/CORRECTED pp2048 pairs + 2 walks, every invocation
rc=0, engagement exact) and is **adjudicated NO-VERDICT**: the numbers
below are recorded as the invalid-cell record, never as an arm verdict.

## Box state (the disclosure that decides the verdict)

**PROVENANCE unavailable** — the mirror worktree does not stage
`../riir-reflex`, so `bench_preflight.sh` never ran (the runner script
discloses this; the exclusive-lane AC posture is the only box state
carried). The job's own TOLERATED line: **149 lone daemon blips under
60 s** — `Zed`, `cargo`, `clang`, `fseventsd`, `ld`, `rustc`, and TWO
`riir_refine` processes. The exclusive rig lane gates rig jobs; it does
not stop OTHER agents' compile churn on the same box. That churn ran
DURING the measurement window.

## The numbers (recorded, NOT adjudicable)

Each invocation = the bench bin's own median-of-3 at pp2048 (pure
prefill), interleaved BARE → CORRECTED (env-switched, one binary,
`RIIR_DRIFT_GUARD_CORRECT` unset vs `=1`):

| arm | medians (tok/s) |
|---|---|
| smoke (BARE) | 634 |
| pair 1 | BARE 490 · CORRECTED 713 |
| pair 2 | BARE 634 · CORRECTED 891 |
| pair 3 | BARE 744 · CORRECTED 893 |
| pair 4 | BARE 920 · CORRECTED 697 |
| pair 5 | BARE 790 · CORRECTED 683 |

**The BARE arm alone spans 490–920 tok/s (1.9×)** — the identical
posture (dense league defaults, drift_guard armed stride 256, env
unset) measured **920–935 stable across 10 interleaved invocations** in
Bench 1254 on this box. Warm-ups swing the same way (558 / 249 / 326 /
423 tok/s). A ±30% same-arm spread is box churn, not arm delta — the
pre-registered 0.97 bar cannot be adjudicated from these numbers, in
either direction. **Nothing here demotes or promotes the arm.**

## What the cell DID prove (carried, valid regardless of the churn)

- **Engagement exact (both arms, every pp2048 invocation):** census
  `samples=31 fallbacks=0` over the same 8 shape families
  (`max_div=0.000e0` everywhere — the clean-model divergence reads 0 at
  f32-readback resolution, the Bench-1254 note carries over); the
  corrected arm's boot line names the posture (window cap 16384, min
  2048, λ-bound 0.25, trend 0.001/4).
- **Retention walks byte-identical BARE vs CORRECTED** (the 48-token
  `[walk] ids:` arrays match element-for-element) — **with the
  disclosure the walk census itself forces: `samples=0` — the walk is
  DECODE-ONLY** (the guarded prefill seam never fires), so the
  retention bar compares decode paths and proves nothing about the
  corrected prefill; the corrected prefill's correctness is carried by
  the T3 GPU cell (epilogue drift 0 ulp vs the exact twin,
  `tests/i1364_drift_correct_t3_gpu.rs`), never by the walk.
- **No latch, no fallback, no grace event** on the clean real model in
  either arm (the fail-closed arms stayed silent — expected on a
  clean divergence of 0).

## The pinned re-run posture (Amendment 1, `.issues/1364`)

- **Load gate:** a pair is CONTAMINATED when max(pre, post) load1 > 3.0
  (the runner samples `uptime` around every invocation and stamps the
  pair verdict into `pair_<i>_verdict.txt`); the adjudication reads
  VALID pairs only and needs **5/5 valid**, else NO-VERDICT-RETRY.
- **Night window:** the retry queues in the Bangkok-night quiet hours
  (the >30 m job law), same one-binary env-switched A/B, same model, same
  pre-registered bars (throughput corrected/bare ≥ 0.97; retention ≤ 2/48
  flips with the decode-only disclosure; census carries as above).
- **PROVENANCE:** the retry's runner attempts the preflight only when
  the reflex sibling is staged; its absence stays a loud disclosure —
  the load gate above is the enforced control in its place.

## Adjudication

**NO-VERDICT** — measurement-invalid (box churn). The arm's posture is
unchanged: opt-in behind `RIIR_DRIFT_GUARD_CORRECT` (PROMOTE-ONLY),
feature `drift_correct` out of `production`. The T5 task stays open
until a valid cell adjudicates the pre-registered bars.
