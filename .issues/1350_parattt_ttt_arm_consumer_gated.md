# Issue 1350: ParaTTT `ttt` arm — hermetic fixture battery + CPU reference solver (consumer-gated)

**Status:** Open — **CONSUMER-GATED and the gate now reads PERMANENT-FOR-THIS-LANE (2027-01-01): riir-train Plan 766 Phase 1 closed NEGATIVE (G2 recall 0.0-vs-0.0 decisive fail — the paired null verified honest; see riir-train HISTORY 2027-01-01 + plan 766's status). The gate condition ("a G2 recall pass") can no longer fire from that lane; only an owner override or a CLASS-CHANGE lane (task-mixed training corpus / ≥340M checkpoint class / a trained-needle phase) re-opens this issue.** A checkpoint-less inference lane is a dead artifact under the consume-not-fork discipline; that is why the gate is stated before the scope.
**Date:** 2026-12-19
**Source:** riir-infer `.research/061_ParaTTT_TTT_Deep_Memory_Parallelization.md` (arXiv:2610.38255, ParaTTT); gated-by: riir-train `.plans/766_parattt_t0_t1_paired_cell.md` Phase 1.

## Scope (what this issue delivers when unblocked)

An opt-in, feature-gated `ttt` arm beside the deltanet lane — the inference substrate for a ParaTTT-class checkpoint (none exists publicly today; weights unreleased), exercisable hermetically BEFORE any checkpoint exists:

- [ ] **T1 CPU reference solver** — the three-pass damped fixed-point refinement (λ = 0.8): feature pass (gated-linear-attention form, shifted reads), readout pass (reuse the EXACT chunked GDN kernel with feature-shaped operands — bit-pinned, never reimplemented), backward costate pass (tolerance-pinned by mathematical necessity — the δ refinement is NOT bit-pinnable; typed loud refusal on divergence, never a silent clamp). Plus the exact decode step (one GD step from cached weights; N affects prefill only).
- [ ] **T2 Hermetic fixture battery** — fixed-η/k synthetic driver (no trained producer network needed): G1 the reused-GDN-pass bit-parity vs the shipped chunked kernel on the same fixture; the **coupling canary** (a 1-ulp perturbation of the GDN kernel in a scratch tree must red the TTT fixture — proving our exactness pins are load-bearing, since an inexact kernel gives a fixed point of the WRONG recurrence silently); the **two-masking-law fixture** (strict-lower for key-side prediction reads, diagonal for query-side output reads) asserted both directions with a deliberately-wrong-mask scratch arm that must red; G4 alloc-free core; two-run determinism on the tolerance-pinned halves.
- [ ] **T3 Runtime convergence guard** — contraction estimator over consecutive round residuals with typed `CONTRACTED` / `SLOW` / `DIVERGENT` verdicts; adversarial arm (large η / near-saturated activation) MUST fire the guard — a guard that never fires is a green-zero. Damped schedule λ = 0.8 ships as the paper-empirical default with provenance noted (re-measured here before any claim), env-overridable under the env-switch law.
- [ ] **T4 (checkpoint-gated, later)** — Metal/CUDA twins + loader census sidecar (`train_round_counts` histogram; serving outside the trained window demotes typed `approx_generation_mismatch` — the lossy-surface pairing law as a wire row). Only after a real checkpoint exists to load.

## Gates

- Hermetic T1–T3 gates green at default-features-off byte-identity (lane compiled out when the feature is off).
- No serving claim, no league number, no bench row before T4 — and T4 needs the Plan 766 receipt.

## Routed

Blocked-by: riir-train Plan 766 Phase 1 (T1 G2). On a pass, claim this issue with the receipt; on the pre-registered negative branch, this issue closes unopened (the fixture battery idea dies with the lane — record the close in HISTORY, do not leave it dangling).
