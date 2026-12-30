# Plan 647 — i1394 Lane B: the B-T1 localization prereg (Qwen3.5-0.8B control)

**Status:** IN FLIGHT — child plan of riir-infer `.issues/1394` (lease `glm-5.3-flash@amo` exp 2027-01-02T19:09Z); parent issue 1393 Lane B, verdict-ratified 2026-12-30 (session `65c15d25-2cad-43a1-87e0-cdb6c49461a8`). This plan operationalizes B-T1 only; B-T2+ pre-register AFTER B-T1's outputs exist.

- [ ] P-T1.1 — admissibility harness: score the 0.8B base model on the five A-T0 axis mini sets (trivia n=200, gsm8k n=150, direct-arith n=100, 1-token MMLU-Knowledge n=120 + MMLU-Reasoning n=120, prose sample) at bf16/f32 dense. Runner: python/torch measurement lane (the paper's protocol shape — the same family as plan 646's `.raw/i1393_at0_driver.py`, but amo/bmo-runnable, no 4090 needed at 0.8B scale); likelihood-scored where the axis allows (trivia/MMLU/arith = teacher-forced scoring, no generation), gsm8k = short generation with the reflex gsm8k gold-parse discipline. Determinism: fixed seeds, frozen corpora BLAKE3 at first run, f64 folds for likelihoods.
  - Admissibility rule (1393's, pre-registered): axis admissible iff `0.25 ≤ acc(base) ≤ 0.95`; ALSO refused if `acc(base) < 0.15 + observed_control_drop_floor` (the floor-effect guard — a required ≥15pp targeted drop over the best control must be arithmetically reachable; at base 0.30 a 15pp-over-control drop may be impossible — the axis records INADMISSIBLE-FLOOR, never a Lane B failure).
  - Expected honest outcome: the 0.8B base may be BELOW window on several axes (gsm8k-CoT especially) — that is a verdict, recorded, not a blocker; the prereg proceeds with whatever axes survive.
- [ ] P-T1.2 — the prereg document freeze: axis set (whichever axes passed P-T1.1), the task-accuracy observable definition (paired per-item delta, same items, same order, transform − base), the selection procedure (specificity-ranked down_proj columns: per-column score = target-axis drop minus max collateral drop, computed on the PILOT slice, never the frozen test slice), the control class per cell (SPARSE: layer-matched size-matched column-mask draws reusing plan 646's values-not-noise reading; ≥3 seeds), the joint-eval protocol (test sets evaluated JOINTLY per candidate — never a per-candidate generation walk), and the stop/bar restatement (15pp absolute min-over-seeds, Tango/bootstrap interval, Wilson refused). Frozen BLAKE3 over the prereg text BEFORE B-T2's first candidate.
- [ ] P-T1.3 — pilot attribution shortlist: cheap attribution FIRST (the standing census census_screen laws: fixed seeds, size-matched controls) on a bounded candidate slice (top-K by the standing KL census artifact if one exists for this checkpoint, else a seeded column sample), each candidate scored by the P-T1.1 observable on PILOT items only. Output: the specificity-ranked shortlist B-T2 consumes.
- [ ] P-T1.4 — B-T2 prereg (only after P-T1.2/P-T1.3): the pre-registered run plan naming candidate ids, control seeds, item slices (frozen test slice disjoint from every pilot read), intervals, and the verdict machinery. Then B-T2 executes in a booked window.

## Cost discipline (1393 A-4 shape, Lane B adapted)

0.8B dense on amo/bmo: likelihood scoring ≈ seconds/item; gsm8k generation ≈ 384 tok/item × 150 ≈ minutes-per-axis on Metal. The expensive leg is B-T2's per-candidate dose pushes with the accuracy observable — bounded by the shortlist (P-T1.3 caps the candidate count BEFORE any run; the cap is written into P-T1.2's frozen prereg). No per-candidate generation walks, ever.

## Standing laws carried

- f64 sequential folds for every likelihood (Issue 940 family); fixed seeds everywhere; corpora frozen BLAKE3 before any cell.
- Report-only, feature-gated, unarmed boots byte-identical — the lane never joins a serving path.
- B-T1's admissibility verdicts are FINAL for this prereg: an inadmissible axis never re-enters via a set tweak (that is the tuned-until-green class); a NEW axis set is a NEW prereg.
