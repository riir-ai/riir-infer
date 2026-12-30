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

### FutureTensor shared-read load plane (planner + ring share + deadlock break) — UNWIRED (2026-12-30)
- **Is:** the three-mechanism load-plane cluster from TokenSpeed's FutureTensor loader (Research 074 §1 M1–M3): per-rank tensor→byte-range planning with size-balanced interleaved reads + work stealing; ring-shared reads (one read serves every interested rank); largest-entry-reserve backpressure where reserve space is usable only by transfers that crossed last-rank→first-rank and move only toward higher ranks (monotone direction ⇒ the circular-wait deadlock is structurally unreachable).
- **Record:** `riir-infer/.research/074` §1/§3; blog lightseek.org/blog/lightseek-futuretensor.html @ 2026-12-29 (source-reported numbers, never a bar).
- **Trigger:** a load lane with ≥2 consumers needing OVERLAPPING byte ranges opens — the dist lane (Plan 623) grows a shared/replica tensor plane, or any tensor-parallel/multi-GPU load lane. Live check 2026-12-30: the scoped loader (`gguf_loader.rs:2543`, Plan 623 T2.2c) is disjoint-per-stage-host by construction; the overlap surface is shared tensors only, never priced.
- **Consumer:** that lane's load-phase design (M3's monotone-direction reserve is the correctness rail; M1/M2 the throughput shape).
- **Substrate:** NONE — no shared-read plane exists; `GgufFile` mmap is per-process.
- **Flip:** Research 074 §1 joins the lane's plan as design input; the deadlock-break construction is pre-registered as its correctness invariant before any throughput claim.
- **Checked:** 2026-12-30 — scoped loader + mmap read this session; dist lane loads per-stage-host from local copies (`crates/riir-infer-dist/src/bin/dist_stage.rs`).

### Warm constructed-form snapshot — census F32-identity route — RETIRED (2026-12-30)
- **Why retired:** the round-2 verdict check killed all three legs. (1) **Trigger never fired** — the rotate pass builds side B from side A IN MEMORY (`i1269_census_capture.rs:83-96`: `--rotate-copy` → `rotate_model_states(&store_a.states, …)`, `--gguf-b` never opened), so side B loads exactly 2× per session (run1 + run2), not 3; side A loads 3× but at 17–18 s, below the 30 s clause. (2) **An incumbent exists** — commit `39f3bd9b` (2026-12-27, Issue 1243 T3-d): `RIIR_QWEN38_AFFINE32=1` (decode-only, exact-literal promote) keeps Q5_K/IQ4_XS/Q8_0 layer weights PACKED on the dense session (`qwen38_dense_cubecl.rs:814-862`) — the Bench 879 lesson again (native-layout residency beats a snapshot); it covers 389 of the UD file's 402 F32-routed-class tensors (leaves Q3_K 2, IQ4_NL 9, IQ3_S 2) and should also help the ~3,040 s capture pass, which dwarfs the load and which no snapshot touches. (3) **The named consumer is closed** — HISTORY: Issue 1272 "DONE-ALL terminal… zero open scope" (2026-12-09), 1269 CLOSED (2026-12-03), 1268 parked of record (2026-12-16); no open issue or plan schedules another census pair cell. The WAITING law's live-check rule (search the lane's closure before naming it) was violated at W2's first write — this row is the correction of record.
- **Was:** the `index_cache`-genus warm snapshot of constructed weights, scoped to the census `QuantWeight::F32` identity route (UD-class IQ→f32 dequant at load, 293.6–331.0 s, 43.5 GiB f32 residency).
- **Record:** `riir-infer/.research/074` §3 (corrected) + the round-2 verdict session `32a9cddc-7dbc-4e3c-9105-45e4c7d322b9`; receipts Bench 1310/1314 (the cells, closed), `39f3bd9b`/Issue 1243 T3-d (the incumbent), Bench 879 (the axis's own precedent).
- **Re-open bar:** a census pair-cell lane re-opens AND the affine32 packed arm proves insufficient for it (T1's read-vs-construct split first — no receipt separates them today; the census load spans include the whole-file blake3, so they are composite). Then the row re-enters as UNWIRED with the split measurement as T1.
- **Checked:** 2026-12-30 — rotate-copy + blake3-in-timer read in `i1269_census_capture.rs` this session; `39f3bd9b` + `affine32_packed()` + `Affine32::from_blocks` (Q5_K/IQ4_XS/Q8_0) verified in `qwen38_dense_cubecl.rs`; 1272/1269/1268 closures verified in HISTORY.md.

### Memory-circuit lesion delta — corpus-authority serving posture — UNWIRED (2026-12-30)
- **Is:** a load-time sparse additive delta over a dense chat model's memory circuit (parametric factual recall) mutes closed-book recall (TriviaQA −25..−45pp) while fluent prose holds and math moves within a spread (GSM8K +3.3..−11.3pp per model; KL ≤ 0.075) — weight-level parametric-memory-off serving (unlearning-lite / corpus-authoritative answering).
- **Record:** `riir-infer/.research/073` §3/§5; paper alphaXiv 2612.double-dissociation (Gani, 2026-12-29, non-peer-reviewed); HF `HassamGani/weight-space-double-dissociation` carries per-model deltas for llama-3.1-8b / qwen2.5-7b / qwen2.5-14b / mistral-7b ONLY (dense instruct families).
- **Trigger:** a locally-served OPEN-WEIGHT chat lane opens in the decision family (a self-hosted think leg beyond the laya encoder — a dense-qwen-class served posture), AND contamination control wants parametric-memory-off answering (the weight-level enforcement of grammar-not-answers).
- **Consumer:** that lane's serving posture; the apply-at-load artifact joins the deletion-mask lane's family (`src/adapter/mask_codec.rs` + siblings; a NEW dense additive member — today's apply-at-load surfaces are ternary-bridge qwen2-row targeted, never dense additive).
- **Substrate:** NONE — no dense additive delta apply-at-load ships; the retention battery that would certify it is Issue 1393's Lane A (A-T0–A-T3).
- **Flip:** when the lane opens, run 1393's battery on the PUBLISHED qwen2.5 delta first (hours, zero authoring) before any artifact work; any authored delta rides the constraint-#3 deterministically-constructed overlay law.
- **Checked:** 2026-12-30 — hosted-only ESC legs + laya encoder verified this session (no dense chat serving lane live; hosted models cannot receive weight deltas — the posture is unreachable today, which is why this is UNWIRED not CONSUMABLE).
