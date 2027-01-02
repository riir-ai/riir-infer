# WAITING — mechanisms and parked issues awaiting a trigger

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

### Two-moment β-rescale + split-LSE bias form (PhaseAttn Law IV/VI) — sub-3-bit KV arms — UNWIRED (2026-12-31)
- **Is:** a zero-bit archive-logit correction form for MMSE-family KV quantizers: rescale archive logits by β (α^−1/2 keeps LSE excess ≈0 nats, α^−1 yields the closed-form excess (β²α−1)σ₀²/2 where α=1−NMSE), optionally adding a bias on the archive LSE before the split/online-softmax merge. The source partially live-verifies the LSE-excess PREDICTION (26B E8 medians within ~0.1 nat of +0.4704; misses reach +0.39 on Qwen4 16K E8 and −0.24 nats on Qwen4 4K q2), but its recall-optimal bias is a swept per-model constant (31B: −3..−4.5; Qwen4 sparse: −0.5; 26B-A4B needs none — 10/10 at b∈[0,−2.5]; −3.5 over-suppresses @32K) and v9 (Law VI) replaces constants with the per-head φ_f REM-thermometer heuristic — **constants never transfer across models**.
- **Record:** `riir-infer/.research/075` §1/§5; source jacksonjp0311-gif/phase-attn @ `d9477e7c5a881dd8108e597f25fd63ce50f09931` (MIT); prior art: Softmax Bias Correction 2309.01729 (offline softmax-output correction — the closest lane), NOVA-KV 2608.04074 / TaSQ 2610.03027 (transform/VQ context).
- **Trigger:** any sub-3-bit or lossy-archive KV arm is planned on a league box (the D4 lattice KV pack row below, or a Q8KV-posture challenger below q8), AND retention is adjudicated per-family (lossy-surface law) — the league's q8block-class clearance does NOT cover this class.
- **Consumer:** that cell's retention/quality gate. **Pre-registered protocol (never import source constants):** (a) kv_read_census identity at the incumbent posture; (b) per-family retention held; (c) measure per-head dLSE against the closed-form prediction (β²α−1)σ₀²/2 AND always run a b=0 arm with β armed (the β rescale alone is the lower-risk half — it helped or held in every source cell, but those are one author's cells; a wrong bias constant takes recall 10/10 → 0/10 — 26B at −3.5/−4.5 is the in-source counter-example, and its 0→−2.5 plateau-then-cliff shape shows a missing "basin" is NOT by itself a falsifier); (d) no RDNA-8060S number quoted as headroom.
- **Substrate:** Q8KV folded decode (Issue 1211, DEFAULT-ON) + a two-tier exact-merge seam does NOT ship in our engine today (our online-softmax carry is chunk-prefill-class, gpu_161's dispatch budget + the `online-softmax-streaming` algorithm rule; a two-tier FP16-frontier/quantized-archive merge is unowned) — the merge seam is part of the same cell.
- **Checked:** 2026-12-31 — Issue 1366 parked as the D4 lattice row (no cell running); corpus MMSE/partition-bias axis unowned (refine dedup pass, Research 663; `nmse` exists only as test metrics in gpu_79/gpu_92); published prior verified this session (arXiv API spot-checks by the round-1 reviewer + web re-verification).

### LEND borrowed-far-read drafter pattern — UNWIRED (2026-12-31)
- **Is:** the LEND reading pattern for parallel block drafters (arXiv:2612.45079): each draft layer = near read (own trained attention, last W=128 tokens) + far read (FROZEN copy of ONE target head group's query projection over the TARGET's cached K/V — the reader chosen offline by needle-attention share; single-needle rank-1 from 4K to 1M, multi-key rank-1 from 32K but rank-2 at 4K on Qwen3.5) + sigmoid gate σ(h_near·W^G); trained ≤4K with the base drafter's loss/data/optimizer; fixed 2.5 MiB drafter cache; inference-only selection mode (≤1024 reader-picked positions, same weights; acceptance delta mean-per-length ≤0.02, per set ≤0.10). Paper's own ablation: frozen copies preferred in the head-group arm (dense +0.32–0.37; selection +0.04–0.10; whole-layer copies reverse).
- **Record:** `.research/077` (Path 0 table + gate sketches + composition analysis; round-1 verdict corrections applied — length-stability scoped to single-needle, separation reported never gated, kv_token_class named nearest substrate); census instrument filed as Issue 1397 (unclaimed); draft families already on disk header-verified (DFlash2-Qwen3.8-27B, dspark-Bonsai-27B, Bonsai-2.5 MTP twin).
- **Trigger:** a specdec drafter lane re-opens — the archived-1179 pause verdict's trigger (3) ("a new draft-head objective/architecture with its own pre-registered stop line") is the lawful door a LEND-shape pre-registration walks through; or the 1253-T5 class-change clause is explicitly argued (LEND is a reading-class change) with a pre-registered FREE-RUN gate (the Bench-924 trap: TF acceptance does not transfer to free-run, and LEND's paper never measures a weak drafter's free-run agreement — that gap is the named risk).
- **Consumer:** the drafter seat (`crates/riir-infer-dist/src/spec_mtp_block.rs` + the DSpine loader/CPU oracle, Issue 1183); the census output (Issue 1397) pins the reader group + head ids per checkpoint.
- **Substrate:** PARTIAL — KV capture seams ship (`SinkAuditKVCapture`, `attn_prob_row_from_rows`, the issue-1356 read-substitution seam); the far-read operator, the census bin, and any drafter-side gate do NOT exist; GDN-layer far reads are out of scope by construction (FA layers only; ReaDy's GDN-state drafting is the different mechanism).
- **Flip:** when a lane filing opens, this pattern enters its G1 plan as design input with the §5 gate sketch of Research 077 (both-quartiles acceptance, NET ≥1.0× at ≤2048, gate≡0 byte-identity, wrong-group null, per-family sparse-vs-dense bound); when Issue 1397 lands, mark the census half CONSUMABLE.
- **Checked:** 2026-12-31 — 1179 archived (`031961a8`, verdict in HISTORY), 1183 paused (row below), 1253 T5 closed (leg-B 0/256, net 0.159×), league serving dense ≤2048 with no specdec consumer — all verified live this session.

### KV-archive composition — U(1) SWA phase rebase across multi-cartridge minds (PhaseAttn Law IX) — UNWIRED (2026-12-31)
- **Is:** exact position re-basing expressed as a U(1) RoPE phase rotation on SWA layers so two independently frozen KV packets compose into one attention state (source: **`phase_q2`: 10/10 single-cartridge and 10/10 cross-hop, 1.90–2.30 s vs 156.29 s re-prefill (67.9–82.3×); `phase_e8` at 1.125b with the global U(1) shift: 10/10 single-cartridge, 7/10 cross-hop, 10/10 Mind B**). **X7-SSM bounds it: recurrent states (Gated DeltaNet-class) cannot be merged — dense-attention layers only.**
- **Record:** `riir-infer/.research/075` §8.1 (v10 addendum); source jacksonjp0311-gif/phase-attn @ `39514c2b2eeee26fa778a2c3fdeb2a769163e1f6` (MIT).
- **Trigger:** a disaggregated-handoff lane re-opens (Issue 028 closed 2026-10-11, container shelved) AND needs to merge KV from more than one prefill.
- **Consumer:** that merge seam's position/phase-rebase step.
- **Substrate:** NONE — no multi-source KV merge seam exists in our engine today.
- **Flip:** when the lane re-opens, file a cell with the source's unshifted mount as the negative control, on attention-only layers (the X7-SSM bound).
- **Checked:** 2026-12-31 — Issue 028 closed (HISTORY row, container shelved), no multi-source merge seam in the engine, source figures read at the pin this session.

### KV-archive consolidation — L4 "sleep" surprise-preserving merge (PhaseAttn Law X) — UNWIRED (2026-12-31)
- **Is:** offline/live consolidation of a quantized KV archive by cross-layer V_nope surprise preservation + routine-block centroid merging: source holds 10/10 exact recall at 2×/4×/8× global token reduction (+23.8% faster than 1×; ~88.6× combined with e8 at 4×) vs 0/10 blind eviction and 0/10 naive mean pooling; honest 4× Shannon density floor (3/10) on dense prose; X8-Cauchy falsifies unscaled Cauchy-Schwarz capture in D=512 while verifying 8/8 (cos 1.0000) F(q,B) capture at 5% of blocks.
- **Record:** `riir-infer/.research/075` §8.1; source @ `39514c2b…` (MIT). Pattern-borrow cousin: riir-neuron-db consolidation (Raven/δ-Mem — latent/shard, NOT KV).
- **Trigger:** a long-context archive-serving lane opens — a serving posture retaining compressed KV archives beyond the current Q8KV uncompressed-length posture that needs to shrink them.
- **Consumer:** that lane's archive-compaction step.
- **Substrate:** NONE — no KV-archive compaction ships.
- **Flip:** file a cell against blind eviction and mean pooling, with a dense-prose arm and per-family retention as the gate (the lossy-surface law).
- **Checked:** 2026-12-31 — Q8KV posture is uncompressed-length (no archive to compact), source figures read at the pin this session.

## Parked issues

### DSpine b16 draft head on qwen3.8-27B (GPU port + verify loop) — UNWIRED (2026-12-31)
- **Is:** a parallel block drafter (16 rows, 5 layers, gated message from each row to the next after every layer) for speculative decoding. Untrained it reads mean_j 2.565 on our runtime (Bench 965); the best distilled head reads 2.740. The loader and CPU oracle ship; the GPU port (T3), verify loop (T4) and end-to-end cell (T6) were never built.
- **Record:** issue 1183 (file removed 2026-12-31, `git show 7be53bf7:.issues/1183_dspine_b16_draft_model_support.md`; its PROGRESS block is the checkpoint field map); Benches 959, 965, 967, 968; Plan 628; riir-train Plan 492.
- **Trigger:** any one of: (1) a trained head reads held-out mean_j ≥ 3.2 on our harness (riir-train Plan 762 T0.5 is the nearest source, for a Bonsai target); (2) a serving consumer asks for draft speculation; (3) a lane CLAIMS a new draft-head objective or architecture with its own stop line. A published recipe alone does not count: four were noted in December and the pause held.
- **Consumer:** the qwen3.8 dense Metal decode lane. A Bonsai-target specdec lane ranks above restarting this one.
- **Substrate:** PARTIAL. Feature `qwen38_dspine` (loader, CPU oracle, T2/T5 bins). No GPU forward, no k=16 verify loop.
- **Flip:** file a new issue for T3, then T4, then T6. T4 also owns the verify-loop gap left by archived 1179. Bars: promote at ≥ 3.2; stop when the gain is < +0.3 over the named base (2.660 zero-shot on the training box, 2.740 trained). G1: accepted stream byte-identical to the batched k=1 reference, lossless rejection sampling only. G3: feature off is byte-identical. Quote the ~4 GB draft size beside any speed. Gate on FREE-RUN acceptance: Bonsai's MTP head passed teacher-forced and then accepted 0 of 256 drafts. Vendor acceptance (2.882) is a reference, never a bar. The loader must refuse version scalars other than 1.
- **Checked:** 2026-12-31. Plan 492 stopped, Plan 762 T0.4/T0.5 open, 1179 archived, 1253 T5 closed. No specdec issue open in this repo.

### Closed-form vs trained deletion masks (agreement cell) — UNWIRED (2026-12-31)
- **Is:** one paired cell asking whether a mask minted without training deletes the same weights as a trained one. A deletion mask only zeroes gate-projection weights, which is already a legal code in our ternary format. The codec, dense and ternary application, scoring, audits and closed-form solvers all ship.
- **Record:** issue 1208 (file removed 2026-12-31, `git show c75fe364:.issues/1208_deletion_mask_codec_ternary_lut.md`); Benches 1208, 1216, 1228; riir-train Research 493 and Plan 494.
- **Trigger:** riir-train Plan 494 records its first quality-run trained mask as a RIMSK artifact (its T2 full-length arms, or T5). The 2026-12-24 30-step smoke does not count.
- **Consumer:** the deletion-mask lane; the answer decides whether Plan 494's training spend is needed.
- **Substrate:** BUILT. Feature `deletion_mask`, bins `i1208_mask_mint` and `i1208_mask_audit`. The closed-form side is fixed: `sparsegpt --rate 0.01 --emit-compensated` (Bench 1228).
- **Flip:** file the cell. At matched sparsity report deletion-set Jaccard, sign-flip rate, forward KL to base, the task metric and the geometry suite, closed-form against trained. Include magnitude-only and random masks at the same rate: a mask that does not beat magnitude is not content. The compensated arm changes weight values, so report it as a separate artifact class. Never write "does not agree" from a single run. Geometry reference: drift ≤ 1.4×, overlap 0.43 to 0.46.
- **Checked:** 2026-12-31. Plan 494 T2 unchecked, no lease; T1 exporter landed, no trained mask recorded.

### Own-traces requant of a 27B Q4 checkpoint — UNWIRED (2026-12-31)
- **Is:** refit a quantized checkpoint's block scales using activations from its own long answers. The first try failed at the plan stage: it used the variance of each block's OUTPUT, so all 64 layers hit the 0.5 clip floor and the plan could not tell layers apart. Milder clips (0.70 to 0.90) had already lost in the scale search.
- **Record:** issue 1243 (file removed 2026-12-31, `git show 749edd67:.issues/1243_qda_gguf_checkpoint_consumption_and_calib_arms.md`); Bench 1251; commits `39f3bd9b`, `5f13cdbb`, `4b982b7e`.
- **Trigger:** both inputs exist for qwen3.8-27B: per-tensor INPUT second moments from its own traces, and the original (BF16) weights to refit against. More output-variance traces do not count.
- **Consumer:** the qwen3.8 dense quant lane. Checkpoint averaging (T6) waits behind it.
- **Substrate:** PARTIAL. `i1243_trace_harvest`, `i1243_dense_golden_census`, packed 27B weights (`RIIR_QWEN38_AFFINE32=1` with `RIIR_QWEN38_LMHEAD_Q6K=1`; 36.8 GB peak harvest, 44.7 GB census), and an input-row capture under `cq3_calibrate`. No importance-weighted refit against originals exists.
- **Flip:** file the refit, then one paired frozen-read census per arm (stride 1, chunk 512, `i1188_corpus.txt`, exclusive window) against the incumbent Q4_K_M (sha256 `e00082f7…`). Bars: per-family retention holds, argmax flips never worse, KL to reference holds on a held-out slice unlike the calibration text, and the Bench-007 damaged file must fail loudly. Keep census text out of calibration. Stop a run above 60 GB peak: two earlier 27B sessions panicked the Mac.
- **Checked:** 2026-12-31. Neither input found in the records (rig disks not checked: no ssh). Side watch: block-FP8 (mlx PR #5017, group size 128) was unmerged on 2026-12-01; not re-checked, no network.

### Concurrent-load speculation economics (batch cliff + adaptive dispatch) — UNWIRED (2026-12-31)
- **Is:** on an MoE target, block speculation that wins for one user loses for many. The verify pass runs concurrency × draft length rows, and crossing the expert kernel's batch size flips the result. Source-reported on a DGX Spark, Qwen4-35B-A3B: +24.4% at C=1, a loss at C=8 and 32, and always-on speculation −17 to −25% at C=4 to 32. A kernel swap alone moved breakeven at C=16 from ~3.5 to ~1.84 accepted tokens. Their fix measures breakeven online (moving average, clamped 1.2 to 6.0) and switches only outside a ±10% band; it beat always-on by 13 to 33%.
- **Record:** issue 1303 (file removed 2026-12-31, `git show 8b1533bb:.issues/1303_perence_dflash2_concurrent_specdec_intel.md`); source PcificLtd/perence @ `72e5739f` (MIT), exp-001 to exp-026.
- **Trigger:** a speculative-decoding lane opens here that will serve more than one request at a time, or the Qwen4-35B-A3B lane (Issue 1305) starts using its MTP or draft head.
- **Consumer:** that lane's performance gate and dispatch policy.
- **Substrate:** NONE. No concurrent verify batching and no adaptive switch ship here.
- **Flip:** pre-register a concurrent cell (C = 1, 4, 8, 16, 32) beside the C=1 bar. Pick draft length per concurrency, not once. Include always-on and always-off arms, and log acceptance and cancelled requests per run. The source numbers are never our bar.
- **Checked:** 2026-12-31. 1179 archived, 1253 closed negative, 1183 paused; 1305 is still on decode accuracy (18/32 against a 31/32 bar), with no draft head in use.

### Query-weighted key pooling for `lsa_bucket` — UNWIRED (2026-12-31)
- **Is:** pool each 4-key window with weights from the average calibration query instead of a plain sum. In the source paper this recovers retrieval to 53.2, against 28.2 for uniform pooling and 81.8 unpooled. On our synthetic screen it did not help: weighted arms found 100 to 110 of 256 top-4 hits, SUM 104 to 108, unpooled 207 to 231. SUM stays.
- **Record:** issue 1354 (file removed 2026-12-31, `git show feee3733:.issues/1354_softmax_pool_query_mean_probe.md`); `.docs/013`; `.research/065`; commit `b2a1c2cb`; arXiv:2612.09588.
- **Trigger:** someone proposes a NEW pooling candidate, such as a trained probe. Re-running the two rejected arms does not count.
- **Consumer:** Plan 627's bucket index for prompts of 256K tokens and up.
- **Substrate:** BUILT, test-only (feature `lsa_query_pool`).
- **Flip:** run the same screen first. In EACH of the aligned, orthogonal and reversed families the candidate must beat SUM on top-4 recall and on recall per query dot, and sit within 10 percentage points of the unpooled arm on both recall and exact rank agreement. Setup: 64 calibration and 64 disjoint test queries per family, 128 keys, width 16, windows of 4, 16 buckets, threshold ordinal 4, 16 raw candidates. A pass only allows a real-capture test; it proves no latency or serving gain. Measure through the full path (pool, cluster, search, rescore), never on pooled keys alone. Softmax weights are allowed only to match the paper; ours are sigmoid. Flag off stays byte-identical.
- **Checked:** 2026-12-31. Plan 627 is active on other tasks; no new candidate filed.

### Per-layer KV read-dependence table (retention and skip gate) — UNWIRED (2026-12-31)
- **Is:** a measured table of what each full-attention layer's KV cache is worth. On our GDN hybrids the depth shape is the REVERSE of the published one: keeping only the first level costs far less than keeping only the last (first/last cost 0.195, 0.164 and 0.218 on three Bonsai-2.5-27B samples; about 0.22 on the 0.8B). A "keep late layers" policy would hurt these models.
- **Record:** issue 1356 (file removed 2026-12-31, `git show 50d78e29:.issues/1356_kv_layer_reading_census.md`); Benches 1356 to 1361, 1378, 1379, 1381, 1383, 1386; `.research/066`.
- **Trigger:** an issue or plan opens (a) a per-layer KV retention or precision policy, or (b) layer skipping, on a hybrid checkpoint.
- **Consumer:** that lane's design and gate.
- **Substrate:** BUILT. Feature `kv_read_census`, bins `kv-read-census` and `kv-read-census-gpu`. Missing: the arm that subtracts `twt_skip_amputation`'s skip cost from the KV-lesion cost.
- **Flip:** for (a), run a paired A/B at equal KV bytes against the uniform cache AND a published-shape policy (PyramidKV or LAVa), and include the retrieval arm: loss alone is not enough (0.8B, 512 tokens: 24/24 on key lookup, 0/24 on passkey). For (b), build the subtraction arm. Binding rules: a claim holds for a checkpoint only if it repeats on samples S2 AND S3; never mix 8-bit CPU rows with `f32` GPU rows; use the frozen corpus `.benchmarks/i1356_t5/recipe_corpus.txt`; these costs describe the trained model, not a retrained one. Withdrawn: "nearest-256 costs under 0.05 nats" (0.038, 0.054, 0.189) and any per-layer lesion ranking.
- **Checked:** 2026-12-31. No open issue or plan proposes layer skipping; the skip lane closed 2026-10-06.

### D4 lattice KV pack at 4 bits per element — UNWIRED (2026-12-31)
- **Is:** a vector-quantized KV cache format: rotate, scale per group of 32, then snap each 4 values to the nearest D4 lattice point, packed into exactly 16 bits. On our outlier-heavy fixture its error is 31.4× lower than scalar Q4_0 at the same size (6.26e-2 against 1.96). On rows without outliers the advantage is about zero.
- **Record:** issue 1366 (file removed 2026-12-31, `git show 9f6cd7a5:.issues/1366_q8kv_d4_lattice_vq_challenger_intel.md`); source libdense/softspace-local-ai @ `7c6ca829` (Apache-2.0); published class: KVQuant, CommVQ, QuIP#; `.research/075`.
- **Trigger:** Issue 1328 opens its Metal KV kernel task, or a decode row at ctx ≥ 16K enters the league.
- **Consumer:** the KV-quant challenger lane (Issue 1328), as a second arm beside k4v2.
- **Substrate:** NONE here: no D4 store or decode kernel. `launch_q8kv_attention` reaches only the gemma2 path; the Bonsai hybrid's Metal decode cache is f32 (Bench 1343).
- **Flip:** add one off-by-default arm, 0.8B control first, then the league checkpoint. Gate on per-family retention first, never average loss alone, then on speed against the cache that checkpoint really uses. Any speed win should come from fewer KV bytes: on Metal this family is limited by bandwidth, not arithmetic. Do not cite the source's own 1.964× claim (self-reported, unverified) or treat our 31.4× as portable. The E8 pack in `.research/075` runs at a different rate (1.125 bits), so match rates before comparing. The β-rescale row's protocol applies too.
- **Checked:** 2026-12-31. 1328 has not opened its kernel task; league decode rows stop at ctx 2048; no lattice KV code in this repo.

### The 4090's GPU performance counters are owner-gated (ERR_NVGPUCTRPERM) — UNWIRED (2027-01-03)

The i1362 T1 ncu wave-tail census (the instrument is fully landed:
`scripts/i1362_ncu_census.ps1` + `examples/i1362_census_decode.rs`, the
r1-r12 proof chain in the issue's git record — recover via
`git show 5c0bfd79:.issues/1362_gateup_decode_gemv_wave_quantization_tail.md`
or the file's last committed state) is blocked ONLY on a one-time machine
setting: Windows gates the NVIDIA GPU performance counters to elevated
users by default, and ncu dies with `ERR_NVGPUCTRPERM` on every profiled
launch. Enable: NVIDIA Control Panel > Developer > Manage GPU Performance
Counter Settings > "Allow access to the GPU performance counter to all
users" (or run ncu elevated). Trigger: the owner enables the counters on
the 4090 (a NVIDIA Control Panel toggle or an elevated `ncu` run); then
re-book:
`agent-mail rig run 4090 --exclusive --needs cuda --gpu-mem 16 --est 60m
-- powershell -NoProfile -ExecutionPolicy Bypass -File
E:/git/riir-infer/scripts/i1362_ncu_census.ps1`
The census then lands the GO/NO-GO read as a .benchmarks record (counts
only; T2 opens only on a wave-shaped T1).
