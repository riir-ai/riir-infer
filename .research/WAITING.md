# WAITING — mechanisms awaiting consumers

Per-repo row registry; canonical schema + full law: `katgpt-rs/.research/WAITING.md`
(research skill §1.56). States UNWIRED → CONSUMABLE → CONSUMED/RETIRED;
`Trigger` is a field, never a state; `GATED` banned; a row never upgrades a
PASS to Gain. Seven fields per row (Is/Record/Trigger/Consumer/Substrate/
Flip/Checked); triggers live-verified at write — before writing a trigger
that names a lane, search HISTORY.md for that lane's closure.

### SDA delta-state norm cap — UNWIRED (2026-12-30)
- **Is:** per-update energy cap ‖s′‖² ≤ ‖s‖² + βy²/(2−β) for the no-decay delta step (unit key), enforced decode-time; correlated-key INT4 re-encode amplification evidence (~1.088×/update; failure counts 11→0 / 171→0 / 26→0 under the guard). Bounds MAGNITUDE, not error vs the unquantized state (Research 024 caveat).
- **Record:** `.research/024` PASS-Redirects line @ `685f94fe`; DOI 10.5281/zenodo.23613123 (v3, 2026-12-29); re-derive for gated/decayed GDN before use.
- **Trigger:** a league-model profile shows GDN recurrence ≥ 5% of decode step time, or the decode campaign posture shifts to recurrence-dominant — the standing re-open conditions of the PARKED state-Q8 lane (`HISTORY.md` 2026-12-10 row; the 1207 issue file is folded; T0 read 2.2%, re-check ~2.3% Bench 1295 — both under the 5% bar).
- **Consumer:** the deltanet state-quant lane's G1 design (windowed/INT8 arms) — the cap joins as the per-update safety rail beside the windowed scheme.
- **Substrate:** PARTIAL — `tests/issue879_gdn_quant_certification.rs` ships; windowed-INT8 arms are the parked lane's T1 scope.
- **Flip:** when the lane re-opens, the cap enters its G1 plan as design input; pre-registered bars ride the 879 harness; no-decay→gated re-derivation first.
- **Checked:** 2026-12-30 — park verified live (HISTORY row + git log --follow; ~2.3% re-check read).

### SDA Theorem 29 chunk-solver stability bound — UNWIRED (2026-12-30)
- **Is:** ‖L⁻¹‖₂ ≤ (1 − β/2)⁻¹ ≤ 2 for unit-key chunk matrices L = I + β·tril(KKᵀ,−1), 0<β≤1 — an amplification bound for RHS additive errors through the chunkwise triangular solve.
- **Record:** SDA-v3 §11.1 (DOI 10.5281/zenodo.23613123); unfiled in-repo.
- **Trigger:** an issue or plan opens a LOSSY chunked-GDN lane gated on a retention protocol instead of bit-identity — the "DIFFERENT lane" Issue 1233 names in its G1 scope. Both bit-identity chunked lanes are CLOSED (verified 2026-12-30): 1233 prefill (2026-11-17 — not bit-identical, its own G1 bar excluded it) and 1236 decode (2026-11-30 — measured-negative, 0.020% of pass wall ~75× under bar, Bench 1281); records `riir-infer/HISTORY.md`.
- **Consumer:** that lossy lane's G1 design — with bit-identity off the table, the bound governs how retention-protocol errors amplify through the solve.
- **Substrate:** PARTIAL — chunked kernels + CPU reference ship (`src/deltanet/chunked_reference.rs`; CubeCL twin per the 1233 close; the CUDA twin was refused promotion at Bench 896); no stability-bound check exists.
- **Flip:** file the bound as that lane's stability invariant (spec-match test or Lean row) at the lane's opening.
- **Checked:** 2026-12-30 — both closures + substrate verified from HISTORY + disk this session.

### Memory-circuit lesion delta — corpus-authority serving posture — UNWIRED (2026-12-30)
- **Is:** a load-time sparse additive delta over a dense chat model's memory circuit (parametric factual recall) mutes closed-book recall (TriviaQA −25..−45pp) while fluent prose holds and math moves within a spread (GSM8K +3.3..−11.3pp per model; KL ≤ 0.075) — weight-level parametric-memory-off serving (unlearning-lite / corpus-authoritative answering).
- **Record:** `riir-infer/.research/073` §3/§5; paper alphaXiv 2612.double-dissociation (Gani, 2026-12-29, non-peer-reviewed); HF `HassamGani/weight-space-double-dissociation` carries per-model deltas for llama-3.1-8b / qwen2.5-7b / qwen2.5-14b / mistral-7b ONLY (dense instruct families).
- **Trigger:** a locally-served OPEN-WEIGHT chat lane opens in the decision family (a self-hosted think leg beyond the laya encoder — a dense-qwen-class served posture), AND contamination control wants parametric-memory-off answering (the weight-level enforcement of grammar-not-answers).
- **Consumer:** that lane's serving posture; the apply-at-load artifact joins the deletion-mask lane's family (`src/adapter/mask_codec.rs` + siblings; a NEW dense additive member — today's apply-at-load surfaces are ternary-bridge qwen2-row targeted, never dense additive).
- **Substrate:** NONE — no dense additive delta apply-at-load ships; the retention battery that would certify it is Issue 1393's Lane A (A-T0–A-T3).
- **Flip:** when the lane opens, run 1393's battery on the PUBLISHED qwen2.5 delta first (hours, zero authoring) before any artifact work; any authored delta rides the constraint-#3 deterministically-constructed overlay law.
- **Checked:** 2026-12-30 — hosted-only ESC legs + laya encoder verified this session (no dense chat serving lane live; hosted models cannot receive weight deltas — the posture is unreachable today, which is why this is UNWIRED not CONSUMABLE).
