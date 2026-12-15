# Bench 1342 — plan 644 T9 / Issue 1329 row 1: fused chained conditional head, scoring-scoped gates + G2 cell (provisional m3)

**Status:** PROVISIONAL — the exclusive-window G2 cell is queued on bmo (job
`01a27af8`, worktree `riir-infer@2aea88187c6e`); this record carries the m3
cell + the full gate battery. The bmo numbers land as an addendum in this
file.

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

## Verdict

PENDING the bmo cell — the correctness legs (G1 + agreement + posture +
determinism + no-regression) are GREEN and landed additive; the G2
promotion bar (≥1.15× at the scoring posture) adjudicates on the bmo
exclusive numbers recorded here as the addendum.
