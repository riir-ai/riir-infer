# Bench 1366 — Issue 1364 T5 second cell: the load gate FIRED 5/5 (0 valid pairs) — amo's night window carried sustained multi-lane churn (load1 4.7–44.3, two pairs swamped to 7 and 26 tok/s); NO-VERDICT again, the re-run routes to the first genuinely quiet rig (bmo preferred when its Metal GPU frees)

**Status:** LANDED (2026-12-25, zed-f52f9c82@m3). The night re-run — job
`01a2a8e8-9276-7420-8745-5ab6fd2d975f` on amo, Exclusive lane, worktree
`6ea62f40` + katgpt-rs mirror `bc75311b`, the load-gated runner
(Amendment 1) — ran end-to-end (exit 0) and the pinned gate did its job:
**0/5 valid pairs, NO-VERDICT-RETRY.** No number from this cell
adjudicates anything.

## The load gate's verdicts (pair_verdict files, verbatim semantics)

| pair | max load1 (pre/post) | verdict | the numbers it refuses to adjudicate |
|---|---|---|---|
| 1 | 44.27 | CONTAMINATED | BARE n/a · CORRECTED 39 tok/s |
| 2 | 16.55 | CONTAMINATED | BARE 7 · CORRECTED 587 |
| 3 | 11.28 | CONTAMINATED | BARE 690 · CORRECTED 911 |
| 4 | 33.96 | CONTAMINATED | BARE 895 · CORRECTED 26 |
| 5 | 33.96 | CONTAMINATED | BARE 541 · CORRECTED 632 |

Two invocations measured SEVEN and TWENTY-SIX tok/s on a posture whose
honest floor is ~900 — GPU starvation under concurrent fleet work, not
an arm delta. The gate discarded every pair before any adjudication
could touch them.

## Box state (why the night window did not deliver)

- The job's own TOLERATED line: **286 daemon blips** — the process
  names are mostly OTHER lanes' test/bench binaries (`tr714_lora_sweep_parity`,
  `bench_*` family, `i1365-puli-parity`, `llama-perplexity`,
  `arbitration_chain_goldens`, …): real concurrent fleet work on the
  same box, inside the exclusive window.
- Orchestrator seat note: the cell held the exclusive seat 60 min at a
  mean 41% CPU — the swamped pairs' wall time (the GPU was starved,
  the CPU-idle probe read it as a lending candidate; the advisory is
  for CPU-only work, this is a GPU timing cell — ignored per the
  note's own instruction).
- Rig census at the re-arm decision: **amo** load 34.7/30 with the
  `i1365-puli-gate` (1860% CPU) + a riir-train test; **bmo** load
  3.0/30 but its two managed jobs are i1332 **Metal GPU training**
  runs (~28 h in) — a GPU-exclusivity conflict for a prefill bench
  (the law: never a latency gate beside a GPU consumer).

## What stays valid (carried from the first cell, unchanged)

Engagement census (samples=31, fallbacks=0, 8 families, max_div 0.0),
boot lines, byte-identical decode-only walks (samples=0 — prefill
correctness lives in the T3 GPU cell, never the walk). The runner's
mechanics are proven end-to-end: smoke probe, rc enforcement, per-pair
load stamps, verdict files, the 5/5-valid summary line.

## The re-run posture (Amendment 2, `.issues/1364`)

- **Rig selection:** the first genuinely quiet rig — bmo PREFERRED when
  its Metal GPU is free (rig status shows no GPU-training heavy line),
  else amo in a true idle window (no `i1365`/`i1332`-class heavy
  processes; the exclusive lane's seat is necessary but not
  sufficient — the load gate is the deciding control either way).
- **Unchanged bars** (throughput corrected/bare ≥ 0.97, retention ≤
  2/48 decode-only, census carries), unchanged runner, worktree at
  origin/develop at queue time, katgpt-rs mirror at its origin/develop.
- Wake armed 2026-12-25T21:00Z (04:00 Bangkok Dec 26) — the deep-night
  check: if either rig is genuinely quiet, queue; if both still carry
  GPU work, re-arm +24 h (the training runs' remaining hours bound the
  wait; the i1332 runs started ~28 h ago at 8 cores each).

## Adjudication

**NO-VERDICT** — the gate refused every pair. The arm's posture is
unchanged: opt-in behind `RIIR_DRIFT_GUARD_CORRECT` (PROMOTE-ONLY),
feature `drift_correct` out of `production`. T5 stays open. **The gate
itself is the cell's positive result**: the pinned honesty mechanism
turned two contaminated windows into zero false numbers.
