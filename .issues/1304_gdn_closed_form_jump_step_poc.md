# Issue 1304 — POC: closed-form GDN jump-step (β_eff composition) — sequential C-step scan vs one-step jump

**Status:** OPEN — unclaimed (POC; research note `../.research/053_PHOTON_Hierarchical_KV_Serving.md` is the record)
**Claimed:** zed-51331894@m3, 1796846990, expires 2026-12-11T20:09:50+00:00

## The idea

From nefon's PHOTON v3 adapter (`include/photon_adapter.cuh`, pin `19af3c85d5f08f947cd199f681b07b8c4fd79408`): advance a gated-decay recurrent state C positions in ONE step by composing the gates in closed form — `beta_eff = 1 − (1 − beta)^c_eff` with per-head `log_decay_mult` (~8.0 for C=8), `beta_bias`, `v_scale` — instead of scanning C steps. Exact for the decay-only path (decay^c); an approximation for the write path, with trained per-head corrections carrying the quality in the source. Our POC prices the MODELLESS half only: the composition math + its error shape on synthetic state, never a trained gate.

Prior art boundary (verdict condition (a)): DeltaProduct arXiv:2502.10297 / Gated DeltaProduct own multi-step delta-rule composition as TRAINED architectures; this issue is the serving-side closed-form composition over a frozen engine — the corpus-verified new axis (zero `beta_eff|c_eff|jump.step|state jump` hits in riir-refine kernel_opt corpus, checked 2026-12-09).

## Tasks

- [ ] Fixture: synthetic GDN state S ∈ R^{H×d×d}, per-head β ∈ (0,1), C ∈ {2,4,8}; sequential C-step scan (decay + write per step) as oracle.
- [ ] Jump arm: one step with `beta_eff = 1 − (1−β)^C` (+ the c_eff parameterization sweep); measure state-space parity drift vs oracle (decay-only arm must be EXACT — assert bit-identical; write-path arm measures the error envelope as a function of β and C).
- [ ] Latency cell: jump vs sequential scan on the real GDN state shape (release, `bench_preflight` PROVENANCE line, quiet box) — the claimed win is one recurrent step vs C.
- [ ] Verdict row: record exactness boundary (decay exact / write approximation) + measured error envelope + latency delta in this file; demote the idea in the same commit if the decay-exact claim fails.
- [ ] GOAT decision: if the shape survives, file the corpus-rule candidate via the distill lane (kernel_opt, face-or-rule vs the chunked-GDN family — gpu_28 cluster + B322 riders) — never land directly from this issue.

## Falsifier

If decay-only parity is NOT bit-identical under `beta_eff` composition, the closed-form claim is wrong at the root — demote here, never "fix the tolerance".

Provenance: riir-infer research 053; riir-refine research 492; nefon `photon_adapter.cuh` `PhotonGdnLayerGate.c_eff` doc comment "closed-form multi-step Delta-rule exponent".
