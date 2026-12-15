# Bench 1342 — plan 644 T9 / Issue 1329 row 1: fused chained conditional head, scoring-scoped gates + G2 cell (VERDICT: MISSED at the pin, demoted — mid-band residual disclosed)

**Status:** CLOSED — correctness legs GREEN (landed additive, opt-in); G2 MISSED at the pinned m=32 shape on BOTH boxes (m3 0.891, amo 0.927 vs ≥ 1.15) → the scoring promotion claim DEMOTED per plan 644's law; the m=64–128 mid-band (6/6 cells ≥ 1.15 two-box) recorded as the named re-scope candidate.

## What ran (2026-12-15, riir-infer `2aea88187c6e`)

The fused chained conditional head — plan 644's scoring-scoped rescue lane,
re-homed by riir-ai Issue 1329's 2026-12-15 C2-freeze amendment into the C4
byte-patch runtime crate (`riir-infer-bytepatch`), port-side code retired.
Implementation: `crates/riir-infer-bytepatch/src/chained_head.rs`.

- `ChainedTables` — the pair tables `T[c'][c][class] = E_{c'}[class]·W_cᵀ`
  (3 tables at K=3, 768 KiB) + the gathered 768×h stacked weight
  (`[W_R; W_G; W_B]` — gathered because the layout interleaves head bias
  vectors between the weight blocks; the stacked range `p[wr..wr+768h]` is
  NOT weights-only, the founding bug this cell caught), BLAKE3 digest pin
  over the head+embedding region, `MAX_TABLE_BYTES` 16 MiB typed bound.
- `fused_chained_head` — ONE stacked GEMM (m×768×h) + per-row bias + the
  sequential table-gather epilogue; returns the staged contract
  `[logits_R, logits_G, logits_B]`.
- `picks_teacher_forced` / `picks_greedy` — the conditioning picks; the
  last-position G argmax reads the CONDITIONED logits (base-G + T[r]) — the
  second founding bug (an unconditioned argmax flipped a 2.9e-3-gap pick and
  read as a fused defect until the harness was corrected).
- Additive: `forward` / `forward_eval` / every decode path untouched — the
  decode gate line is DEAD (Bench 1006 demoted FINAL; both arms fully
  vectorized at m=1, no algorithmic edge).

## Gates (`tests/chained_head_gates.rs`, 7/7 debug AND release)

| Gate | Bar | Measured |
|---|---|---|
| G1 forced-picks band (h64 b4t8, h48 b4t8, h128 b8t6, b6t8) | ≤ 1e-5 row-max-normalized rel | 2.384e-7 / 2.682e-7-class (max 5.364e-7) |
| Pick agreement | flips only at near-ties (top-2 gap < 1e-3), counted + disclosed | 0 flips everywhere after the picker fix |
| Omni greedy posture (`greedy_conditioning=true`) | same band + agreement | 2.384e-7, 0 flips |
| Token kinds untouched + RGB-only refusal | bit-identical Token forward; loud refusal | green (panic-on-Token asserted) |
| Determinism ×2 + THREADS 1/2/4 | bit-identical logits | green (row-shard neutrality) |
| Digest round-trip + perturb refusal | verify green; +1e-6 perturbation refuses | green |

Whole-crate battery green at the same commit (40 lib + 9 integration incl.
the frozen-port parity goldens bit-exact + the zero-dep fence); clippy
`-D warnings` clean all targets; rustfmt clean.

## G2 head-phase cell (m3, PROVISIONAL — contender present)

**PROVENANCE (m3):** `power=AC Power load=2.87 swap=548.19M canary=skipped
powermode=2(high) ane=ok` — NOT a quiet window (one 99%-core katgpt-core
test contender ran through the cell); the bmo exclusive addendum supersedes
these rows.

Session-pack posture (`examples/chained_head_scoring_cell`): both arms'
head weights packed ONCE (`PackedNt16`, the Issue-1333 session law — the
per-call unpacked posture is pack-dominated at these shapes and disclosed
beside), interleaved A/B pairs, median of 21, teacher-forced, h=64/layers=2,
THREADS=2. Setup: tables+stack ~0.82 ms once per model load (amortized).

| m (b×t) | staged ns/iter | fused ns/iter | ratio | bar |
|---|---|---|---|---|
| 32 (4×8) | 32,750 | 36,750 | **0.891** | ≥ 1.15 |
| 64 (8×8) | 125,417 | 77,375 | **1.621** | ≥ 1.15 |
| 128 (16×8) | 157,292 | 119,000 | **1.322** | ≥ 1.15 |
| 256 (32×8) | 221,042 | 216,792 | 1.020 | ≥ 1.15 |
| 128 (8×16) | 150,750 | 119,542 | **1.261** | ≥ 1.15 |

Read: the win is REAL in the m=64–128 mid-band (1.26–1.62×) but the plan's
pinned m=32 shape reads 0.891 under load and m=256 evens out (parallel GEMM
sharding catches up). The m=32 row is load-suspect (the contender) and the
fused arm's per-call output materialization (3×m×256 splits + the m×768
base) taxes small m — both candidates the bmo exclusive window + a
pre-split-output variant would separate. NO promotion claim from this
record; the ≥1.15 bar adjudicates on the bmo cell.

## The two founding bugs (both caught by the gates, both fixed same-session)

1. **The interleaved-layout stack** — `p[wr..wr+768·h]` drags the head BIAS
   vectors into the stacked weight (the layout orders
   `[W_R, b_R, W_G, b_G, W_B, b_B]` as separate offsets). Symptom: R head
   bit-exact (first block), G/B garbage (0.94 row-relative band). Fix: the
   stack is GATHERED at table-build time (`ChainedTables.stacked_w`).
2. **The unconditioned last-position G pick** — the teacher-forced picker
   argmaxed the RAW base-G block while the staged arm argmaxes CONDITIONED
   logits; a 2.9e-3-gap flip read as a fused defect. Fix: the picker adds
   T[r] before the last-position G argmax (the greedy picker already did).

## G2 head-phase cell — bmo→amo shared-lane rerun (the adjudicating cell)

The exclusive bmo queue was ~2d deep; watch-3b suggested the move and the job
transferred to amo (its first amo staging FAILED on the runner's undeclared-sibling
gate — the workspace path-deps need `--mirror katgpt-rs@<sha>`; resubmitted with
`katgpt-rs@3e4c58d4d1a3`; the m3/bmo job id `6e0abe5c`/`01a27af8` lineage ends at
that FAIL, the adjudicating job is `01a27b0a-c8a5` (ae588bb1), exit 0, 2026-12-15).

**PROVENANCE (amo):** `power=AC Power load=1.26 swap=4607.38M canary=skipped
powermode=0(auto) ane=ok` — preflight PASSED; runner mirror caps `--cores 4`,
`THREADS=2`, both trees pinned (riir-infer `2aea88187c6e`, katgpt-rs `3e4c58d4d1a3`),
fresh release build in a clean target dir. NOTE `powermode=0(auto)` = idle-box
clocks: the m=32 ABSOLUTE numbers carry a parked-core ramp the ratio read largely
shares out — disclosed, not load-bearing.

Session-pack posture, identical protocol to the m3 rows above:

| m (b×t) | staged ns/iter | fused ns/iter | ratio | bar |
|---|---|---|---|---|
| 32 (4×8) | 118,333 | 127,708 | **0.927** | ≥ 1.15 |
| 64 (8×8) | 192,375 | 146,500 | **1.313** | ≥ 1.15 |
| 128 (16×8) | 218,666 | 190,333 | **1.149** | ≥ 1.15 |
| 256 (32×8) | 251,666 | 237,292 | 1.061 | ≥ 1.15 |
| 128 (8×16) | 158,250 | 127,958 | **1.237** | ≥ 1.15 |

Setup: tables+stack+pack 2.22 ms once per model load (amortized; 960 KiB).

## Verdict — G2 MISSED at the pinned shape → promotion DEMOTED

**The pre-registered bar (≥ 1.15× at the scoring posture, the pinned m=32 shape
where katgpt-core's 3.85×/4.02× cell set the bar) MISSES on BOTH boxes** — m3
0.891 (load-disclosed) and amo 0.927 (quiet-window, PROVENANCE quoted). Two
independent Apple-silicon boxes, same direction, both under 1.0 at the pin. Per
plan 644's demotion law ("MISS-DEMOTES. No silent keep"): **the scoring promotion
claim DEMOTES; the `chained_head` module stays opt-in/additive** (correctness
green, zero runtime path — no serving surface ever armed); the decode gate line
stays DEAD.

**Two-box verdict matrix (ratio, fused/staged):**

| m | m3 (provisional) | amo (adjudicating) | verdict at ≥ 1.15 |
|---|---|---|---|
| 32 | 0.891 | 0.927 | MISS both — the pinned shape demotes |
| 64 | 1.621 | 1.313 | PASS both |
| 128 (16×8) | 1.322 | 1.149 | PASS both |
| 256 | 1.020 | 1.061 | parity-ish both |
| 128 (8×16) | 1.261 | 1.237 | PASS both |

**Mechanism note (why the pin fails while the mid-band pays):** at m=32 the fused
form's head phase is ONE 768-wide GEMM whose output working set (m×768) is 3× the
staged arm's per-GEMV buffers, plus the m×768 base + the 3×m×256 split copies —
at small m the wider dispatch's cache pressure and the materialization tax exceed
the saved launch/condition overhead; from m≈64 the single wide dispatch amortizes
and the fused form pays 1.15–1.62×. At m=256 the parallel row-sharding evens the
arms out (~parity).

**Disclosed residual (a NAMED re-scope candidate, never a silent promotion):** the
mid-band m=64–128 sub-posture is ≥ 1.15 on BOTH boxes (6/6 cells above). A future
lane may pre-register a scoped claim ("the fused chained head pays for teacher-
forced scoring at m ≥ 64") — a NEW pre-registration adjudicating at those shapes,
not a retune of this one.

**Founding-bug receipts (caught by the gates, fixed same-session):** the
interleaved-layout stack (head biases dragged into `p[wr..wr+768h]` — the stack is
now GATHERED at table build) and the unconditioned last-position G pick (a 2.9e-3-
gap flip that read as a fused defect until the picker conditioned). Both live in
the gate battery as regression arms.

**Leases closed:** plan 644 T9 (katgpt-rs) + Issue 1329 row 1 (riir-ai) fold their
`**Claimed:**` lines into `**Lease closed:**` rows in the same commits as this
verdict (distillation@m3, epoch 1797354794, expiry 2026-12-17T17:26:34Z — closed
early, execution complete, verdict recorded).
