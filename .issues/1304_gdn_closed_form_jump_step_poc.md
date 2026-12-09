# Issue 1304 — POC: closed-form GDN jump-step (β_eff composition) — sequential C-step scan vs one-step jump

**Status:** OPEN — unclaimed (POC; research note `../.research/053_PHOTON_Hierarchical_KV_Serving.md` is the record)
**Claimed:** zed-51331894@m3, 1796846990, expires 2026-12-11T20:09:50+00:00

## The idea

From nefon's PHOTON v3 adapter (`include/photon_adapter.cuh`, pin `19af3c85d5f08f947cd199f681b07b8c4fd79408`): advance a gated-decay recurrent state C positions in ONE step by composing the gates in closed form — `beta_eff = 1 − (1 − beta)^c_eff` with per-head `log_decay_mult` (~8.0 for C=8), `beta_bias`, `v_scale` — instead of scanning C steps. Exact for the decay-only path (decay^c); an approximation for the write path, with trained per-head corrections carrying the quality in the source. Our POC prices the MODELLESS half only: the composition math + its error shape on synthetic state, never a trained gate.

Prior art boundary (verdict condition (a)): DeltaProduct arXiv:2502.10297 / Gated DeltaProduct own multi-step delta-rule composition as TRAINED architectures; this issue is the serving-side closed-form composition over a frozen engine — the corpus-verified new axis (zero `beta_eff|c_eff|jump.step|state jump` hits in riir-refine kernel_opt corpus, checked 2026-12-09).

## Tasks

- [x] Fixture: synthetic GDN state S ∈ R^{H×d×d}, per-head β ∈ (0,1), C ∈ {2,4,8}; sequential C-step scan (decay + write per step) as oracle. (d=4 dyadic exact-arithmetic gate + d=16 f64 + d=128 f32 real-kernel fixtures; `examples/i1304_jump_step_poc.rs`)
- [x] Jump arm: one step with `beta_eff = 1 − (1−β)^C` (+ the c_eff parameterization sweep); measure state-space parity drift vs oracle (decay-only arm must be EXACT — assert bit-identical; write-path arm measures the error envelope as a function of β and C). (bit-identity made honest via dyadic exact arithmetic — see the falsifier note below; envelopes in Bench 1319)
- [ ] Latency cell: jump vs sequential scan on the real GDN state shape (release, `bench_preflight` PROVENANCE line, quiet box) — the claimed win is one recurrent step vs C. (BOOKED on the quiet bmo runner at the landed sha; harvested into Bench 1319)
- [x] Verdict row: record exactness boundary (decay exact / write approximation) + measured error envelope + latency delta in this file; demote the idea in the same commit if the decay-exact claim fails. (verdict = Bench 1319 §Verdict; decay-exact claim HELD)
- [x] GOAT decision: if the shape survives, file the corpus-rule candidate via the distill lane (kernel_opt, face-or-rule vs the chunked-GDN family — gpu_28 cluster + B322 riders) — never land directly from this issue. (the rule ALREADY landed as entries_gpu_183 R1 in B479 with its cell pre-registered; this POC's candidate rider — the two-weight exact form — routed to the distill lane via Bench 1319 §Verdict 5)

## Falsifier

If decay-only parity is NOT bit-identical under `beta_eff` composition, the closed-form claim is wrong at the root — demote here, never "fix the tolerance".

**Falsifier execution note (2026-12-09):** bit-identity of decay-only parity is untestable with random values — float association alone breaks it (`(s·a)·a` vs `s·fl(a·a)` differ in ULPs for any correct implementation). The gate therefore runs in EXACT arithmetic: every fixture input dyadic (k = [0.5; 4], the exact unit-norm dyadic key), so every product/sum in BOTH arms is exact in f64 — scan and jump both compute the exact real value and must agree bit-for-bit. **The gate FIRED once during authoring — on a wrong-side-operator error in the first draft of the write composition (`(I−βkkᵀ)·(vkᵀ)` vs the correct right-action `(vkᵀ)·(I−βkkᵀ)`); the algebra was fixed, never a tolerance.** Decay-only parity: HELD (bit-identical, C ∈ {2,4,8}).

## Verdict (2026-12-09, correctness half — Bench 1319)

1. **Decay-only composition EXACT** (G1 bit-identity) — the issue's core claim holds.
2. **The exact constant-gate advance carries TWO composed β weights** — projection `β_eff(C) = 1−(1−β)^C` and write `β·u`, `u = Σ(a(1−β))^m` — and the PHOTON single-knob folded step cannot represent it: no single `c_eff` zeroes both gaps (Bench 1319 A3: at c=C the write gap remains; at c* the projection gap remains). The source's TWO trained corrections (beta_bias, v_scale) map onto these two weights.
3. **The modelless exact jump is the direct pass** carrying both weights separately — one kv-dot per row + scalar folds, no division, no new kernel; bit-exact in exact arithmetic (G1) and BELOW the real kernel's own f32 8-step drift floor at the serving shape (A4: 7.863e-8 vs the kernel's 9.691e-8; the naive jump 6.020e-3 = 62k× the floor).
4. **Varying gates kill the composition** (A5: rel ≈ 0.7–1.0) — the trained corrections' true burden; a distilled-adapter lane (Plan 735 shape) owns that half.
5. **GOAT decision**: the corpus rule already landed (riir-refine entries_gpu_183 R1, B479, cell pre-registered) — this POC contributes the candidate RIDER: the two-weight exact form sharpens the rule's exactness condition ("c_eff = C" alone is still write-approximate; exact needs the direct pass). Routed to the distill lane via Bench 1319; never landed directly from this issue.

Provenance: riir-infer research 053; riir-refine research 492; nefon `photon_adapter.cuh` `PhotonGdnLayerGate.c_eff` doc comment "closed-form multi-step Delta-rule exponent".
