# Issue 1270: target-geometry census — model↔designed-manifold CKA arm of the alignment census (concept-item relation shape vs closed-form targets)

**Status:** in progress — claimed for T1+T2 (claude-i1270@m3); sibling ARM to the LANDED Issue 1268 (`alignment_census`, feature + bin live with receipts; live lease zed-m3-algcensus exp 2026-12-04T13:12Z). This issue **coordinates with, never edits, 1268** — it consumes the same capture seam and payload discipline, adds the TARGET side 1268 does not carry. From riir-train Research 509 (arXiv:2611.38504). Modelless measurement lane, census-family pattern (opt-in feature + offline bin + canonical BLAKE3 payload + fixture-gated self-test; the `sink_audit`/`weight_audit`/`neuron_census`/`kv_depth_census`/`alignment_census` precedent). Offline by construction — never a serving path.
**Claimed:** claude-i1270@m3, 1796266351, expires 2026-12-05T02:52:00+00:00

## What (the instrument gap)

1268's alignment census reads **checkpoint↔checkpoint** geometry: d_Proc nuclear-norm over two models' token-space bases at matched depths — "did this checkpoint drift from that one". This arm reads **checkpoint↔designed-manifold**: for a concept's identified items (numbers 0..999 first, months second), capture the residual states H_L at the same matched depths the census already harvests, build the centred Gram of the states and of the items' CLOSED-FORM target coordinates F_G (helix3 / circle — the katgpt-rs Issue 1258 constructors), and emit **linear CKA per (concept, matched depth)**:

- linear CKA(H_L, F_G) = ⟨K_H, K_F⟩_F / (‖K_H‖_F ‖K_F‖_F), K = centred Gram; relation-only matching — invariant to translation, rotation, isotropic scaling; f64 sequential folds, Issue-940 order pin.
- **Complementary, not duplicate:** 1268 answers "did this checkpoint drift from THAT checkpoint" (paired Procrustes, two models); this arm answers "does this checkpoint carry the geometry the computation needs" (relation shape vs designed coordinates). Metric axis differs too: CKA relation-Gram vs Procrustes-nuclear paired. `katgpt-core data_probe/cca.rs` (SVCCA) is the shape-DEGENERATE control (a learned read-out fits any target when n ≤ rank — the paper's regression-loss law), kept as the negative-control arm, never the primary metric.

Arms (pre-registered order):

- [ ] **T1 — CKA-to-target per (concept, matched depth):** numbers-helix3 first (every number ≤ 999 is single-token in the qwen3.5-family tokenizer vocabulary to verify at capture time — refuse loud typed if the items cannot be identified), months-circle second. Consumes 1268's capture seam + 1258's constructors (test-local-first per the i1254 boundary posture; katgpt-core is already a prod dep here — no allowlist change, but the 1258 poc gates the fixtures).
- [ ] **T2 — noise-ladder calibration arm:** additive noise on the TARGET at ≥ 5 ε levels must read strictly monotone decreasing CKA (fixture-provable, zero forwards); the PAPER's gain endpoints (+11.8→−6.9 pts at CKA 0.95→0.29) are quoted as PROVENANCE rows beside the ladder, never measured-here claims (the 509 weakest-point law).
- [ ] **T3 — readiness verdict cell:** measured CKA + held-out probe accuracy (inference-only, few-shot probe set) → typed `EARLY / MID-BAND / LATE` verdict per the capability inverted-U law (peak gain mid-band; negative above ~80% capability). Thresholds pinned as paper-derived constants WITH the citation; a planted truth-table fixture asserts each band; accuracy 0.81 must fire the negative-gain warning loud. Falsified on first consumer cell, never silently retuned.
- [ ] **T4 — self-target arm:** CKA of the model's OWN read-out coordinates (its states projected to its own number manifold) vs the clean target — the paper's 75–85%-of-clean-gain predictor for self-read targets; report-only.
- [ ] **T5 — subspace ablation arm (DEFERRED until T1–T4 green):** the swap-collapse provenance read — cross-substitute or project out the CKA-matched target directions during offline probe reads, matched-random control band per the 1241/neuron_census pattern. The paper's 49%→2% swap collapse is an INFERENCE-time result — this arm prices whether the readout subspace is localizable in our checkpoints; diagnostic only.

## Gates (pre-registered, the census-family standard)

- **Canonical payload:** `CGEO1` magic + version byte, fixed-precision rows (concept, depth_frac, cka, k, n_items), BLAKE3 digest-bound; `--self-test` drives the fixture battery (the 1250/1268 pattern).
- **G1 determinism:** bit-identical ×2 on the same stores; SplitMix64 keyed on the probe-pool digest (the 1241 pattern).
- **Planted-geometry fixture:** states constructed exactly ON the helix ⇒ CKA = 1.0 ± 1e-9; rotated / isotropically-scaled / translated copies each pin invariance (all three arms, not assumptions); shuffled item→point pairing ⇒ floor (strictly < 1); wraparound identity x vs x+T bit-identical target rows.
- **Regime law (the 1268 v2 lesson):** per-row k carried; readings quoted against their regime baseline, never pooled blind across k rows; foreign distinctness bands come from the FIRST real cell, never a default.
- **Refusals:** items unidentifiable for the checkpoint family → refuse loud typed; ternary GGUF → refuse loud until a capture hook exists (the 1268 recorded follow-up); non-dyadic/degenerate batches refuse.

## Route

Unowned; claims with a lease. CPU-class (m3/bmo quiet windows — states from a probe pool are small captures; no rig GPU needed for T1–T3). First real cell: qwen3.5-0.8B dense (the 1268 standing dense fixture) numbers-helix3, then months-circle; cross-scale second. Provenance: riir-train Research 509 → this issue; sibling: riir-train Issue 729 consumes T3's readiness verdict as evidence (report-only, never a serving-path claim).

Session: zed-m3-research-lane (m3), epoch 1796352000
