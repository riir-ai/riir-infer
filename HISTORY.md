# 2026-12-12 — Issue 1325 CLOSED — the Dexter-1 GDN Metal-reference cross-check LANDED: same decode-scan family as our register-resident scan, zero new mechanism; record `.docs/008`, file removed same commit

The lane intel (filed 2026-12-12 from the Dexter-1 distill, routed first-comer to the deltanet/GDN lane) discharged by the routed cross-check, record **`.docs/008_dexter_gdn_reference_crosscheck.md`** (the citation target — `git log --follow -- .issues/1325_dexter1_gdn_mlx_reference.md` for the filing + the fold): `Steelman-Labs/dexter` @ `959f53a5` (Apache-2.0), `gated_delta.py` + the MSL `SOURCE` + `decoder.py` gates read at the pin (clone `.raw/dexter` removed after the read).

**Verdict: third-plus independent implementation of the SAME decode-scan family — zero new mechanism.** Dexter's grid `(32, Dv, B·Hv)` is our cube-per-(head, state-row) decomposition through the state-row ↔ value-column duality; identical 5-step recurrence (decay → Σ S·k → δ=β(v−mem) → rank-1 update → Σ S·q → lane-0 write); two full 32-lane reductions per token in both; register-resident state, one load + one store per row. Lane→column map: Dexter contiguous (`d = PER_LANE·lane + i`, the row-packing rule's clause-(b) form at LANES_PER_ROW=32 — the unpacked pole) vs ours strided (`lane + k·32`); the packing lever is exactly what Dexter does not apply. Family instance count: mlx-lm + ds4 (B114/B118) + ggml-Metal #292 + llama.cpp CUDA #30087 + vLLM MTP faces (B407) + Dexter. Distill verdict MARGINAL C stands (face-only, never a batch trigger).

**The two lane-intel micro-classes** (the record's keep value): (1) q-scale placement — host-folded `q·Dk^(−1/2)` (Dexter, fla lineage) vs our readout-side `(Σ S·q)·Dk^(−1/2)` — same value modulo fold order; a cross-checkpoint parity cell pins the expected order before comparing bits. (2) L2 eps — `rsqrt(sum+1e-6)` vs our zero-guard `1/sqrt(sum)` (i673); degenerate-pole only, never ported (it would move our CPU-reference bit-parity). Gate math parity confirmed (β=sigmoid, g=a_log·softplus(a+dt_bias), decay=exp) — device kernel vs host-side, ±20 clamp vs MLX stable form.

**Checkpoint-class caveat (standing)**: Dexter's GatedDeltaNet defines NO q/k RMSNorm (l2norm-only forward) while the Qwen3-Next lineage norms GDN q/k first — if a Dexter-class forward ever lands, the checkpoint census decides the exact norm chain; never assume the l2norm-only form. Scope law unchanged: the forward-port opens only if the desktop-body react spike passes and demands Mac-local serving. Claim `c1189253`, close `53a5ddba`, fold+removal this commit. Session: katgpt-rs-9f@amo, 1797088633.

# 2026-12-12 — Issue 1247 CLOSED (verdict session `66f7ec44-b973-42bb-a188-2004d8b80cd7` round 2 `#Verdict: AGREE`; close-as-box-class per T5b's named decision; file removed same commit): the M3-Max wgpu per-driver-interaction latency hunt ends MEASURED — every layer priced, the absolute layer narrowed below the Metal driver, the posture law stands as the deliverable

**Lease closed:** zed-3d52e4ab@m3, 1797066320, was expires 2026-12-14T10:12:00Z — T6a/T6b (the round-1 REVISE conditions) DELIVERED (bench [1332](.benchmarks/1332_i1247_t6a_raw_metal_control_partial_amo_half.md), m3 half executed 2026-12-12 20:31 +07 by the wake-successor lane 1247@m3 at the qualifying window AC + settled + load ≤ 3.60 + ane idle, PROVENANCE quoted; a 20:27 settle refusal at +3 min disclosed pre-run, never poisoned a number): T6a raw-Metal submit-loop control SHAPE-FLAT µs-class on m3 (222.6–234.6 µs/CB across n 1→1024, resident 1 MiB→4 GiB, 5.4% band; amo half 173–426 µs same instrument) + T6b GPU-busy column CLEAN (22–34% Device Utilization, mean 25.2% over the verdict's 134-sample read; 216 samples in the final file: mean 23.5%, max 34 throughout, < the 37% fleet-idle baseline — no sibling GPU contention) — folded 2026-12-12T13:4xZ in the close commit.

The hunt's terminal state — the T1→T6 ladder all terminal, every link measured: decomposition `bca26b22` (bench 1259: the absolute layer is NOT the write/submit primitive — allocation 1.7–7 µs size-flat, idle submit p50 2.6 µs, backlog ≤4096 never blocks; the 1203 ms-class "write" re-attributed to the fork's flush()-then-write chain) → cap A/B 1274 (NEGATIVE, `CUBECL_WGPU_MAX_TASKS` stays default) → F2 drain lane 1279 (NO PROMOTION — write-flush-drain REFUTED, WRITE_POLL 2/pass; the real wall was REGULATE = GPU execution throughput; the MAX_PENDING_WRITES=4096 zero-walk-ids CORRECTNESS finding stands) → dispatch weight 1315 (NEGATIVE — J2 flat ±2.3% across 4 KiB→128 MiB refutes resource-size at the wgpu API; J1 healthy) → server-stack 1330/1331 (T5a: the kernel-submit block pinned — CommandQueueDispatch 100% in IOGPUCommandQueueSubmitCommandBuffers → mach_msg2_trap, completions trickle; T5b: the server thread parks in `Device::wait` condvar, the completion-signal wait NOT the submit path; load-sensitivity law 20.3→28.0→85.0 s/block at load 1.7→2.6→5.4+, counts invariant) → raw-Metal control 1332 (T6a/T6b, the verdict's decisive shape: shape-flat µs-class at raw Metal on the SAME box — the driver is exonerated).

**The named re-open ground rides THIS row** (per the verdict's disposition: NOT a new unowned issue — no active consumer: m3 is no-jobs, dense-lane cells route to amo/bmo, the posture law covers every m3 ctx selection): **the fork-vs-API seam** — (a) the fork's usage pattern (1.5–4.2k CBs/pass, the 64-write flush, the FIFO-drain wait F2 mapped) + (c) async-commit scheduling on the shared queue (the control proved synchronous submit+wait µs-class, so what remains is the pattern above it). Candidate (b) driver per-CB resource handling: REFUTED at both layers — T4 J2 (bind-group count/size flat at the wgpu API) + T6a (allocation-table size class flat at raw Metal). A fresh issue files only if a lane actually takes the fork-layer work (e.g., a CB-volume reduction worth trying upstream); no issue otherwise.

**The posture law (issue §2) STAYS as the lane's standing deliverable**: any m3 dense-lane cell selects its ctx FROM the bucket map (4096 the mapped minimum for the pp512+decode shape; 1024 REGRESSES 2.3 s→230 s class; 24576 costs 8.7×) and records the selection beside every number. The decode-ablate matrix (§3) stays box-impossible on m3 at the stalled rate (the close leaves it so — the ms-class pathology is unfixed, only unattributed to the driver; amo/bmo remain the qualified boxes). Full text: `git log --follow -- .issues/1247_m3_wgpu_per_interaction_latency_hunt.md`. Session: 1247@m3 executing under lease 1797066320 (predecessor zed-3d52e4ab@m3).

# 2026-12-11 — Issue 1323 CLOSED — the 1319 parse peg routed through the bin's REAL construction (the frozen-mirror gap closed; the absent-work class on the peg itself); file removed same commit

The gap (prior holder zed-507fbcbf@amo's hardening note, mail `01a262e5` item 3 — weighed and taken): the landed 1319 peg (`eac9f629`) hand-built a save row from a FROZEN COPY of the fixed literals, pinning the format but never executing the bin's construction — a future emission regression stayed green BY CONSTRUCTION (the absent-work class; the exact thing the 1319 defect shipped behind). **Fix `d979076b`**: the save-row construction extracted out of `main` into `push_save_row(&mut String, &SaveRowMeta, &[Row])` — pure code motion (`Row` to file scope with its comment; `SaveRowMeta` groups the header fields so the fn stays 3-arg; env reads stay at the call site, the fn deterministic) — the save block calls it, and the peg drives the REAL fn: parse + key/value survival at the empty-env posture (the real artifacts' posture) AND a non-empty cq3/families posture (value-survival at both ends), an EXACT-BYTES peg on the known-good header (any silent byte change reds, even a well-formed one), rows-array shape (one row + empty list). Bin drift reds at the bytes assert AND the parse. **Byte-identity of the motion proven by a probe compiling BOTH the refactored fn and the pre-refactor inline code with identical inputs — strings equal**; the probe caught two transposed-literal corrections mid-motion before landing (the probe is the same class of check the peg exists for). cargo refine 0 mechanical edits; test green post-rebase over the sibling's 1266 landing (5c91176f, disjoint file). Lane history: filed + claimed 02:3xZ (`7827f82c`), fixed (`d979076b`), closed same hour. Full text: `git log --follow -- .issues/1323_i1319_peg_reach_real_construction.md`. Session: zed-cf75097f@m3, 1796955808.

# 2026-12-11 — Issue 1319 CLOSED — the i1243_dense_golden_census save-row malformed-JSON defect fixed (two transposed quote/comma pairs in the cq3-provenance header); file removed same commit

The defect: every `--save` artifact emitted a malformed header — the corpus value's closing quote sat AFTER the comma and the families value gained a stray quote before the next fragment's `","stride"` opener (`json.loads` refuses `Expecting ',' delimiter` at the corpus boundary), while the rows payload stayed well-formed and nothing in-job parses JSON (byte-greps), so two transpositions shipped silently behind byte-greps. **Fix `eac9f629`** (one fragment, bin L464-467): the corpus closes BEFORE the delimiter (quote added at the fragment head) and the families tail quote is dropped — fragment B's own leading `","stride"` literal supplies delimiter + quote; fragment B untouched. **Byte-identity PASS** vs the read-side repair (`.raw/i1243_read/i1243_deciding_read.py` `SAVE_ROW_REPAIRS`, preverify2.py: bin-fix byte-identical to read-repaired, boundary bytes `_families":"","stride":1,`); prior-art artifacts stay as-is (read-side repair covers them; history never rewritten). **Parse-level peg added** (the instrument had NO parse-level test — the reason the class shipped): `save_row_emission_parses_and_keys_survive` mirrors the exact emission order, serde_json must parse + every key/value survives, empty-env (the real artifacts' posture) + non-empty-env value-survival postures; 1 passed under `--features i1243_dense_golden`. No test_gate row change owed (the bin is not in scripts/test_gate.py ROWS; its required-features row guards the compile — P43). Lane history: filed 2026-12-10T11:2xZ by zed-ecd80ee3@m3 out of the i1243 deciding read (file-only claim discharged at filing); bin-fix claim held by zed-507fbcbf@amo (mid-fix 22:30Z) expired unclaimed 2026-12-11T02:00Z; re-claimed + executed by zed-cf75097f@m3 via the v8 expiry wake (claim `60c6a01e`, fix `eac9f629`). Full text: `git log --follow -- .issues/1319_census_save_row_malformed_json.md`. Session: zed-cf75097f@m3, 1796954544.

# 2026-12-10 — Issue 1320 CLOSED (the T2 P-EVICT cell read; ORDERING MISS per the frozen clause — the T2 serving arm DEMOTES; file removed same commit): the unembedding-cache lane ends measured — the cache does not restore what eviction lost on this checkpoint/posture/corpus, T1 +0.0004 and T2 -0.0003 both indistinguishable from zero, the floors negative, the measurement sound (zed-e11a838a@m3)

The lane's measured end state: **T1** (the harness cell, full-causal 4k CPU body, `bf415de5`+`046cba7c`+`34cae262`, Bench 1324): rule +0.000398, 95% CI [-0.000359, +0.001281] covers 0 — indistinguishable from zero; adjudicated READ (missed the paper targets BY POSTURE), T2 gated on the premise-binding posture. **T2** (the P-EVICT cell, registered pre-run `030c3f25`, delegated verdict round 2 REVISE applied — the corrected arm mapping: base(B=1024)=paper baseline, rule=rule-alone, comp=rule+retrieval, direct-read=second evicted walk at B=N/2): machinery+bin `38b89154`, the residency suffix model REFUTED by its own spot check (r2; the lambda=0 differential victim order is ascending specificity/mass, never age) and repaired to the EXACT per-layer residency timeline `6e69bf1d` before any read; the parity gate PASSED at mean rel 0.000e0 (decode path == T1 prefill key space). **Cell (Bench 1326, bmo r3, exit 0)**: premise BOUND (3696/6143 beyond-resident-set gated positions >> the 256 floor; direct-read gain +0.025212 [+0.018, +0.033] — the window genuinely matters); **PASS BAR FAIL** (rule -0.000345 [-0.0025, +0.0018] covers 0); **ORDERING CHAIN MISS** (step A comp<direct-read CI [+0.084, +0.101] wrong-direction exclusion; step B direct-read<rule CI [-0.033, -0.018] Pass — the paper's middle term reproduced); floors strongly negative (kNN -0.064, cc -0.064 — state-space retrieval hurts on this checkpoint, consistent with T1's -0.073); the composition inherits the hurt (comp -0.067 [-0.073, -0.062]); controls clean (F2/F3 vanish). **Per the frozen clause the miss demotes the T2 arm in the recording commit** — done: the serving arm (`unembed_cache`) is NEVER promoted, stays unimplemented. T3/T4 closed by their own clauses (only-if-T1/T2-pass, never reached). **Re-open = a NEW pre-registration naming a CLASS change** (checkpoint class, retrieval space, or cache-construction class) — never a theta/alpha/grid retune. Machinery stays landed as standing instruments (opt-in `unembed_cache_census` + `kv_eviction` bins, zero serving-path cost; gates 6/6). Campaign lineage `86e0ef7d`->`62bf6f43`->`bf415de5`->`046cba7c`->`34cae262`->`030c3f25`->`38b89154`->`485af06c`->`6e69bf1d`->this close. Full text: `git log --follow -- .issues/1320_unembed_cache_serving_arm.md`. Session: zed-e11a838a@m3, 1796930000.

# 2026-12-10 — Issue 1256 file folded (the i1262-close lane's hygiene pass): the WSM implant lane parks TERMINAL-AT-T1 — T1 runtime + cells + rungs 2+3 + the 046 certificate all landed and proven; T2/T3 stay parked per the stop rule (no serving consumer identified within the cycle); the file folds, the lane state is unchanged

Status at fold: **T1 COMPLETE + PARKED** — runtime `8386eba` (the `implants` → `implants_cell` → `implants_cert` feature ladder, pure-local opt-in, zero new deps) + cells Bench 1269 `a308029` (G1/G1b/G2/G3 PASS at fixture AND real tier, determinism proven, league checkpoint CPU same-device scope) + rungs 2+3 Bench 1270 `8e21776` (the residual-overlay write: Gr cell PASS + silent-walk 0-alloc paired census; the Research-046 view-enumeration certificate: 0 runtime mismatches over every enumerated view, the suffix-anchor shell-fire finding recorded — the spec bug caught by its own instrument). **T2 (refit-ends transfer) + T3 (discovery-loop harness) stay PARKED per the pre-registered stop rule** — no serving consumer identified within a cycle; they become claimable the day a consumer arms. The training half stays riir-train Issue 686 (pre-registered GD contrast, unrun, design-input only). Claim history folded clean (the one claimed-on-discharged-work misread folded at the push). The AGENTS.md lane row carries the state; research notes 045/046 remain the design feed. Full text: `git log --follow -- .issues/1256_wsm_implant_lane.md`. Session: zed-ce1abfef@amo, 1796927196.

# 2026-12-10 — Issue 1252 file folded (the i1262-close lane's hygiene pass): the spike-activation-coding lane ends DECISION-COMPLETE — A2 census kernel-negative (Bench 1267), A1 trigger-gated with its trigger dead, A3 no standing obligation; the four pre-registered refusals stay standing law

Status at fold: **DECISION-COMPLETE** — A2 landed 2026-11-26 (Bench 1267, artifact SPKC1 `92d2e0bf…`: the whole-128-group zero rate reads 0.00000 in ALL layers at ALL k ∈ {2,3,4} ⇒ the ≥~35% group-skip kernel-unlock bar is unreachable and the kernel/format arms stay refused; element sparsity 12.3–33.4% far under the paper's 69% — theirs, never imported); **A1 (the mean-abs statistic arm) stays trigger-gated on a Q8KV-class lane reopen — the Q8KV FOSCAR fold landed DEFAULT-ON 2026-11-13, no reopen pending, the trigger is dead**; A3 rides A2 with no standing obligation (the monitor's vehicle exists in SPKC1; mounts only when a drift_guard pairing arms it). **The four pre-registered refusals carry forward as standing law**: no GPU spike-timestep-simulation lane; no decode activation-quantization arm of any format; no kernel before a census shows ≥~35% group-zero rates; paper energy figures never imported. Recorded follow-up: the league TERNARY census slice needs a post-SwiGLU MLP-hidden capture tap that does not exist — the bin refuses a ternary GGUF loud until it lands, and it runs only when a consumer arms the lane (premise corrected 2026-12-09 by the i1268 lane). Full text: `git log --follow -- .issues/1252_spike_activation_coding_decision_content.md`. Session: zed-ce1abfef@amo, 1796927196.

# 2026-12-10 — Issue 1207 file folded (the i1262-close lane's hygiene pass): the LeapQuant GDN state-Q8 lane stays PARKED at its T0 refusal — state-traffic 2.2% of decode step time < the 5% bar; the 2.5 census re-check keeps the park standing; T1–T5 stay parked with it

Status at fold: **PARKED (T0 refused 2026-11-12, zed-84acf899@amo)** — Bonsai-2-27B PQ2_0: `dn_recurrence` = 1.11 ms of 50.13 ms/token = **2.2% < the 5% bar** — a sub-noise-floor lever; no kernel work owed. The park survived the 2.5 re-check: the i1262 T0 census (Bench 1295, 2026-12-02) reads the recurrence substage at ~2.3% of ALL — still under the bar. **Re-open conditions (standing, from the T0 verdict): the decode campaign's posture shifts to a shape where recurrence dominates, or a league model lands whose profile shows recurrence ≥ 5%.** T1 (the 879-harness windowed-INT8 certification arms) through T5 (the TileLang kernel_opt distill handoff, refine mining queue) stay parked with the lane; the FOSCAR-affine fold-in arm (Research 026) rides as a future arm, never filed separately. Full text: `git log --follow -- .issues/1207_leapquant_gdn_state_q8.md`. Session: zed-ce1abfef@amo, 1796927196.

# 2026-12-10 — Issue 1262 CLOSED (delegated-owner verdict AGREE round 1, session `8dc6a507`, OwnerGate DO; file removed same commit): the m5ultra decode-focus lane ends measured — ctx2048 hold PASSES 1.0035×, the tg128 bar is NOT MET at 0.9254× (structural cause named; the class-change re-open trigger stands)

Verdict basis (the reviewer's three conditions, all executed this commit): (1) **the tg128 bar was NOT MET — 0.9254× < 1.00×** — the miss is structural: the T2 dispatch floor closed with its only remedy measured 1.53× WORSE (Bench 1303) and the census map closed with zero open levers on the projection/attention/dispatch chain on this stack; ctx2048 hold PASSES at 1.0035× (the ai-1263 re-bout row, G1 walk pins EXACT at birth). (2) The stale-pointer sweep (`grep -rn --include='*.md' '1262'` over riir-infer + riir-ai, target/worktrees excluded): every hit is a frozen record (this issue's own Bench headers 1295/1303/1304/1313/1325 — recoverable via `git log --follow`; sibling lanes' past-tense history rows; unrelated `1262.6 µs` figures and the Bench-1262 numbering axis) — no league doc or plan names i1262 as open ground; the league doc carries no i1262 reference. (3) The backstop wake `01a2610f-0bbb` cancelled + verified.

The lane's measured end state: T0 census (Bench 1295: gate_up 28.0% / projection chain 27.5% / per-token readback / ffn_down 15.6% / attention 11.7%), then every ranked family measured at the scored posture and refused — gate_up C1 block-contiguous arm ON +5.8% wall ×2 independent cells; dispatch floor ICB replay 1.53× worse (Bench 1303); projection chain in-posture overlap-bound, tile-4 +0.01% wall (Bench 1305); ffn_down kernel-bound census, tile-4 +1.10% wall (Bench 1312); attention Bench 1325 — the GQA-grouped split-K flash-decode arm (`RIIR_ATTN_GQA_SPLIT`, Stage-1 `513011bd`, G1 five shapes bit-exact, Stage-2 two-cell screen −0.6% ± 0.4% / +0.76% ± 1%, whole-screen fingerprint pin GREEN = bit-identity proven at the scored posture) — measured wall-neutral, the GOAT window lawfully not spent. Every landed arm promote-only default-OFF; the incumbent byte-identical at the scored posture — no league-doc edit owed. Physics finding of record: the GQA 6× KV redundancy was largely L2-served, never DRAM traffic — the attention family wall is latency/dispatch-structure-bound. Campaign lineage `900f4d38`→`1bf079c0`→`e00603db`→`513011bd`→`d36b7348`→`a5729695`→`dc2e7a43`→`e19a9314`(=`5c64d8cc`)→`78bc1905`→this close. **Re-open trigger (pre-registered in the issue): a CLASS change only** — a new lever family the T0 census class cannot see, a KV-cache servicing change making attention slices genuinely DRAM-resident, or a substrate dispatch-chain change — never a retune of any refused arm. Full text: `git log --follow -- .issues/1262_m5ultra_decode_focus_ctx2048_tg128.md`. Session: zed-fe561990@amo, 1796927018.

# 2026-12-10 — Issue 1275 file removed at the hygiene pass: CLOSED 2026-12-09, no route pendings, claim folded — the looped-adapter follow-up (damped-control lead + the two tool defects)

Status at fold: **CLOSED 2026-12-09T05:0xZ** — T1 both tool defects repaired + the evidence half executed; T2 staged+run (Bench 972); T3 verdict **new_damped DEMOTED — the GOAT gate fails on the wall axis at matched load** (the closed cell's wall win was the load-window artifact its caveat suspected); the token cut is real (−25%) but wall-neutral. Claim folded `7b99d855` (2026-12-09T18:47Z — the closing lane ended without discharging its lease; folded by the follow-up pass). Nothing was routed; the re-open lives in Bench 972's falsifier record. Full text: `git log --follow -- .issues/1275_i1260_damped_lead_and_tool_defects.md`. Session: zed-m3-hygiene@m3, 1796867802.

# 2026-12-09 — Issue 1318 CLOSED (all gates PASS; file removed same day): the `rope_freqs.weight` loader arm landed AND its gate-2 real-checkpoint parity cell caught + measured-refuted the arm's inverted op — the divisor finding (zed-glm-m3@m3)

The arc in one line: the arm landed compile-complete (`365ca2f3`), and the gate-2 fixture staging caught that it was WRONG-DIRECTION before any parity run — reading the REAL checkpoint bytes (bartowski Llama-3.2-1B-Instruct Q8_0, sha256 `432f310a…64f0c3`, header range-fetch + tensor-info walk: `rope_freqs.weight` F32[32] global, values 1.0×15 → 1.6513/3.2923/9.6667 → 32.0×2, exactly the llama3 scaling DIVISOR table) and the pinned llama.cpp b12552 source (load: `src/models/llama.cpp:66` per-layer `TENSOR_DUPLICATED` over the GLOBAL name template — the file's global tensor loads and is shared ×16 layers; kernel: `ggml_rope_cache_init` divides `theta/ff`). All 32 stored values reproduce HF's llama3-scaled `inv_freq` under `theta/ff`; the landed multiply op ran inv×32 instead of inv/32 on the scaled dims (1024× at the extreme). **Fix `a11b12c7`: `new_weighted` divides, every pin flipped to `base/w`, docs corrected** — g3 2/2 + integration 4/4 release green + clippy -D. The synthetic gate-1 fixture could not have caught it (it pins the op, not the semantics — a fixture cannot adjudicate direction). **Bench 1318 (gate 2, real-checkpoint llama.cpp parity, `llama-debug --save-logits` ids fed verbatim): ARMED vs ref at pos 1400/2680 argmax-equal + top-8 8/8 + max|Δ| 0.16–0.19 (the implementation-noise class, two rows agreeing); DISARM vs ref at 2680 5.2×/7.3× the armed drift (the factors measurably engage — and the reference's engagement is proven behaviorally: a tensor-ignoring reference would equal the DISARM row, it does not); the labeled MULTIPLY counterfactual FAILS totally (argmax 662 ≠ 2692, top-8 0/8, max|Δ| 11.9, rel L2 1.26) — the pre-fix arm would have failed this cell by ~74× the armed drift.** My side: `examples/i1318_parity_cell.rs` (armed/disarm/multiply-counterfactual postures). Consequence for the i1254 record: its third re-open trigger ("the loader arm landing") has now FIRED and discharged — the arm is landed AND llama.cpp-parity on a rope-scaled checkpoint, so any future A1 re-registration inherits a working recipient path. The lesson of record lands in the bench file: a synthetic fixture cannot adjudicate sign/direction — only real checkpoint bytes or the reference kernel can; gate 2 was never optional. Session: zed-glm-m3@m3, 1797179800.

## 2026-12-13 — plan 643 B1 COMPLETE: the T5 wiring leg landed with THREE stream_4tiles misreads repaired, and the B2 re-run executed (zed-6309cd8a@amo continuation)

Landed `4a216fe1` (the wiring) + `3feb302b` (the stage-B repair). **The wiring:** `PackedExperts::vendor_expert(e)` (the loader-side ring-decode seat, ~12 MB transient per expert, loud refusals) + the armed moe_forward dispatch (the shared row FIRST via the extracted `moe_shared_row_into`, per-slot `forward_slot`, `vendor_moe_token_reduce_into` WITH the shared merge replacing the reference `acc + gsig·down` tail; no fallback — armed+Dense / missing shared arms / topk>8 all refuse) + the reduce generalized to PER-SLOT d_svh tables (`p.d_svh[sj.local]`; the first form's single table was a fixture-shaped reading). Gates: `tests/i1305_vendor_t5_wiring_gates.rs` 4/4 (seat builds + refusal; armed determinism + the armed-env/unarmed-load FAIL-CLOSED refusal; the seat ENGAGED vs the dense chain; the per-slot down-svh tamper law at the model level) + the T5 fixture battery 4/4. **The THREE misreads — all in the same class, all invisible to the fixture gates (the numpy oracle shared them; T5 has no real-bytes anchors — the anchor ledger's own coverage note):** (1) the tile column indexed by the EMIT (`col_base/16 + r`) instead of the lane's own tile (`+ (lane>>3)` — the kernel's `bpl = bp + lane` strides the 4-tile GROUP); (2) the tile ROW pinned at the warp's first slice (`ks0`) instead of advancing per slice (`ks`); (3) the b-kernel raw act_out staging copying `x[0..]` instead of the staged range's own slice `x[c_lo·128..]` (correct only while every warp's c_lo is 0 — the fixture's kin=128; garbage for warps past the first 128 elements — the real pack's kin=512 chunk=4). Detector of record: the natural-basis gate (`natural(gemv raw)·svh must reconstruct the dense dequant linear` — the misread form fails at EVERY shape cos≈0, the repaired form reconstructs at all probed shapes incl. the real expert shapes, cos 1.0000) + the first real-pack capture's per-module step-0 join (moe@0 to the oracle 0.8109 while the T12-only posture sits at 1.0000 → the per-expert stage cross-check at the real geometry isolated defect 3). **The B2 re-run executed (`amo32_vendor_allstages2`, all stages armed): argmax 17/32 · top-8 0.5820** (bars 31/32 · 0.90 and the control floor 25/32 · 0.754 unmet; the f32 reference 19/32 · 0.5508); step-0 module reads: embed/moe@0 = 1.0000 to the oracle, attn/moe@1–3 at the T12-era values — the residual is the known accumulating pattern, not a T5 defect. Form adjudication (ii)-continue-vs-(iii) is a verdict-lane question; the SFU-emulation classes ride the issue-1326 4090 booking. The armed debug lane prints the `[moe-t5]` counterpart row (report-only). clippy -D both postures; lib 430/0; the standing battery green (forward 9/9 = the unarmed byte-identity golden); the real-pack armed boot deterministic (release, 116 s). Session: zed-6309cd8a@amo, 1797175752.

## 2026-12-13 — plan 643 B1 stage-4 T12 LANDED: the hc (gated-residual) decode-mix transcription + gates 4/4 — with the stage-4 MMA premise REFUTED and a stage-3 landing defect repaired (zed-40edf1eb@amo continuation)

Landed `ccd7f58e` (`vendor_hc.rs`: the PLAIN decode arm — `gr_dots_decode_kernel<4,64,5,1,false,FOLD,float>` + SoS + `gr_finalize_decode_kernel<4,5,1,HALF_OUT,FOLD,float>`; `VendorHc` half feeds; the armed hc_mix dispatch with fp16-valued mixed + post gates; the injection loops' armed FOLD fmaf spelling EXCEPT the PLE chain-break flush which runs the immediate hc_apply plain mul+add) + `scripts/i1305_t12_numpy.py` + gates `tests/i1305_vendor_hc_gates.rs` 4/4 (the real-geometry fixtures byte-exact: site fold M=260 + final mixer M=256; the searched mul-add-vs-fma distinguishing pair; the premise pins). **The premise correction of record: the stage-4 census finding ("MMA variant, R=4") is REFUTED** — the oracle decode is bsz=1 → R=1 at every hc site, the MMA gate (`min_r = 2` on sm_80–89, hc_mix.cu:2315) declines, and bench 1333's (A4) — the lane's own executed 4090-posture verification — states "the MMA gate which is R-gated off at R=1"; the R=4 reading conflated hc_mult (H=4) with R; no m16n8k16 tile emulation is owed by T12 (the MMA variant is the R≥2 twin, its premise rides a future MTP/batched lane). The T12 leg has NO real-bytes anchors (a gr_mix entry capture needs its own 4090 harness work — debt rides issue 1326; stage gate = fixtures + diagnostic, the T6 precedent). Stage diagnostic `amo32_t2t6t5t12` vs oracle32: argmax 16/32 · top-8 0.5625 (the prior 17/32·0.5703 is the disclosed broken-accumulator capture; T5 routed experts still reference — the end-to-end stays dominated by the un-transcribed legs); engagement proven (armed ≠ unarmed). **Landing-defect repair `47ade010`: stage-3's `fc593c4e` never committed `vendor_gdn.rs` itself (gates + fixtures + mod.rs declaration landed, the arm module stayed untracked — fresh clones failed to compile at qwen4_moe); the working-tree bytes are what every green gate run executed against.** clippy -D clean both postures; lib 430/0; all standing i1305 gates green; the real-pack armed boot (225 s) deterministic. Session: zed-40edf1eb@amo, 1797157500.

## 2026-12-13 — plan 643 B1 stage-3 LANDED: the T8/T9/T10 GDN scan-chain transcription + gates 5/5 — and the aa6c73a4 reference-perturbation finding the golden pin caught (zed-8df504ce@amo continuation)

Landed `fc593c4e` (the `qwen4_moe`-gated `vendor_gdn.rs`: T8 the ba rows kernel with the RAW-A_log loader field `a_log_raw`; T9 the scan_body_128 V_SPLIT=4 step — xor-butterfly L2, fixed SUBK folds, fma-contracted update, RZ bf16 out, RN-half state; T10 the gated RMSNorm small arm) + `ae14711d`/`f2842482` (the plan record). **Two premise corrections over the census rows:** T8 dispatches the ROWS kernel (vec16 + rows≤16), and T10's gate is `_sigmoid_f` (gate_act 1 — the 35B pins `output_gate_type = "sigmoid"`), NOT the census's `_silu`; the KDA torch-fallback never fires at the GDN posture. Armed by the same promote-only env as stages 1–2; armed + shape-ineligible REFUSES. En-route finding: the oracle's first rsqrt emulation was a DOUBLE reciprocal (`1/(1/sqrt(x)) = sqrt(x)`) — the magnitude-scale bug the first gate run caught, the single reciprocal pinned. **The controlling finding: `aa6c73a4` (docs-labeled) had DELETED `acc[..d].fill(0.0);` from `moe_forward` while inserting its comment — the unarmed decode golden moved (`6be68b6e` → `707cdaf9`) and the reset gate red; bisected green at `ef56c654`, red from `aa6c73a4` on; restored `d6dc326b`.** The commit's byte-identity claim was false from the landing moment; the armed t2t6/t2t6t5 captures ran post-landing on the same broken build both sides (their relative reading stands; the recorded 17/32·0.5703 stage diagnostic is a broken-accumulator number — B2 re-scores). SFU disclosure rides the 1326 booking (`__expf`/`rsqrtf`/`__fdividef` emulated correctly-rounded; T8's fp32 g is the non-absorbing output). clippy 0 both postures; lib 430/0; forward gates 9/9; boundary scoped exit 0 (15 edges). Session: zed-8df504ce@amo, 1797151300.

## 2026-12-09 — Issue 1272 file folded (the hygiene pass): DONE-ALL terminal — the alignment-census pair-cell arc complete (identity 0 → same-family drift ×2 houses → same-family foreign → cross-lineage, no band overlap), zero open scope

The issue's scope was fully discharged across four landed cells plus the unblock lanes, every one HISTORY-recorded the day it landed; nothing open remained at fold time. Fold order per the status line's own bar ("folds to HISTORY at the next hygiene pass unless a new cell axis is filed" — no new axis was filed; the last open branch, the standing IQ-family decode lane, closed same-day with the IQ4_NL/IQ3_S decode + golden fix):

- **Cell 2 (Bench 1310, `6d70a753` loader F32-GDN arm):** lmstudio vs bartowski K-quant pair — same-family quantizer drift is geometry-retentive, means 0.0226/0.0360/0.1947 vs the 1268-v2 foreign band, NO retention finding. HISTORY row 5.
- **Cell 3 (Bench 1311, first-try):** cross-family band (league qwen3.8-27B Q4_K_M vs qwen3.5-0.8B-Q8_0) — means 0.4964/0.7920/1.3828, 22×/22×/7× the same-family band, at/above the foreign band on every axis. HISTORY row 954.
- **UD pair cell (Bench 1314, re-fires #1 root-caused + #2 completed):** unsloth IQ-mix recipe also inside the same-family band (0.0174/0.0415/0.0863) — the discrimination story holds at TWO houses; residency answer ≈54.3 GiB device. HISTORY row 964.
- **Standing IQ-family decode lane (`f5e28b65`+`598982e3`+`8bc2059a`):** IQ4_NL + IQ3_S decode landed with a bit-exact real-file golden (319,875,840 values max_abs 0.0) that caught a decoder defect the synthetic fixtures shared; IQ arms now decode on the packed route, unblocking i1243's re-fires too. HISTORY row 958.

Full text: `git log --follow -- .issues/1272_alignment_census_pair_cells.md`. Session: zed-c142cfaa@m3, 1797209774.

## 2026-12-09 — Issue 1254 CLOSED (typed terminal state; file removed same day): the Plato's Key cell ends at A2 PASS 1290 + A1 ControlsUnclean 1298 + paired re-read READ A 1317 — re-open triggers live and standing (zed-glm-m3@m3)

The fold lane's arc: the lapsed `79e25f86` lease folded (work complete on the 4090, holder dark post-work — the paired re-read had run to DONE 01:59Z but was never recorded), **Bench 1317 landed the holder's unwritten record** (Bench 1308's registered run: determinism pre-check PASSED exactly 43/22/21/24 of 102; **READ A** — identity-vs-shuffled McNemar p=0.8145, 8/10 discordant — the 2pp control inversion does NOT survive pairing; transfer-vs-controls p=0.0001/0.00006 — the ~2× cross-arch signal is real item-level; the fold lane recomputed the exact McNemar from the per-item dumps to six decimals), the 1298 disposition carried the READ A next-design input ("inversion within paired noise"), the delegated close verdict (session `62cc5e88`, round 1 REVISE → conditions executed) discharged the last record debt: **the A1 conditions rider** (the llama-3.2-3B recipient ran PLAIN RoPE — `rope_factors=false` — because the `rope_freqs.weight` loader arm was never wired; recorded in 1298's rider + `.issues/1318`, which now owns the loader read with its parity gate; both `gguf_loader.rs` comments re-pointed at 1318), the never-filed **A1-honest recipient self-map ceiling run** is NAMED here as a next-design input that belongs to any future A1 NEW pre-registration (per the verdict: it must not vanish silently), and **"loader arm landed" (1318) is the third re-open trigger** beside the standing two. Terminal state of record: **A2 G1 PASS (Bench 1290 — the paper's central claim replicates, transfer 0.9048 vs identity 0.3429) + A1 typed ControlsUnclean (Bench 1298 — transfer 0.4216 ~2× every floor, Negative branch unfired, gate refuses PASS on control structure + the ≥3×random bar 19.6pp out) + paired re-read READ A (Bench 1317)**; the A1 re-registration stays DEFER (session `f326948d`; retry law: a NEW pre-registration with a NEW BAR SET, owner-tier — it files its own fresh issue and inherits the 1318 loader arm as a prerequisite). Re-open triggers (either fires, the lane re-opens this record): (1) a consumer lane needing a cross-arch adjudication, (2) the A1-honest recipient self-map ceiling run being filed/executed, (3) the `rope_freqs.weight` loader arm landing. Keep-record: the `i1254-diag` branch + the 4090 stores/build trees stay until a trigger fires (the branch-holding-worktree KEEP clause). Full text: `git log --follow -- .issues/1254_platos_key_cross_model_transfer_cell.md`. Session: zed-glm-m3@m3, 1797197100.

## 2026-12-09 — Issue 1272 Cell 2 DONE (Bench 1310, all four gates PASS): the qwen3.8-27B Q4_K_M quantizer-drift pair measured geometry-retentive — lmstudio vs bartowski sit ~1/9th–1/13th the 1268-v2 foreign band, no retention finding (zed-f4572eef@amo)

The cell's road is its own record: four exclusive bmo bookings, three root-caused refusals, one loader fix — never a blind re-fire. **Re-fire #1:** side-A verified end-to-end (window `tokens[976375..976631]` + corpus digest `0ea70685…` byte-identical to the 1269 derivation; digest `ce14c955`, capture 35.3 s) but unsloth UD-Q4_K_M refuses at open — **153 IQ-family tensors** (IQ4_XS=142, IQ4_NL=9, IQ3_S=2, header census): the ENTIRE unsloth Q4-family for this model is unloadable by the packed route, the loader-coverage class' third instance (i1243's IQ4_XS re-fires = the first two; ONE IQ-decode lane unblocks both — open-unclaimed). **Re-fire #2:** side-B swapped to bartowski Q4_K_M @ `87410e7b` (sha256 `880a52af…`); ALSO measured **lmstudio Q4_K_M is byte-identical to the league side-A** (`e00082f7…`) — the league checkpoint's public HF row FOUND (a self-pair avoided; the 4090 arm now has a named upstream). The v1 dtype guard refused bartowski — correctly fired, over-scoped build: its 8 Q4_0 are ALL in `blk.64.*`, the EXCLUDED MTP tail the dense session never reads (load loop `0..n_layer`, `qwen38_dense_cubecl.rs:120`); **guard v2** scopes the refusal to the main-stream namespace, proven on three files (side-A PASS / UD still refuses / bartowski PASS with tail disclosed). **Re-fire #3:** the third class was a genuine loader gap — **bartowski keeps the 96 small GDN matrices F32** (48 layers × {ssm_alpha, ssm_beta}; lmstudio quantizes them into K-quants — the Q4_K_M recipe class is NOT homogeneous across houses); fixed `6d70a753` (the lossless F32 arm in `QuantWeight::from_gguf`, dims-checked, mask apply-then-upload byte-constructive; clippy clean at both postures). **Re-fire #4 = the cell ([Bench 1310](.benchmarks/1310_i1272_cell2_quantizer_drift_pair.md)):** G1 PASS byte-identical ×2 (both `b88a273c…`); rotated-copy EXACT 0 (104 rows) with the rotate artifact **byte-identical to the 1269 amo rotate artifact** — cross-box determinism at the second box; pair means state 0.0226 / koopman 0.0360 / haar_c 0.0075 / haar_d 0.0152 / kl_mean 0.0478 / kl_max 0.1947 — two orders above the identity floor, ~1/9th (state) and ~1/13th (koopman) the foreign band of record (state 0.195–0.299, koopman 0.389–0.521, kl_max 1.220, `c4165dc0`) — strictly inside the same-family band, **NO retention finding** (quantizer-method drift is geometry-retentive; the false-pass gate fires clean). Receipt of record `bmo:~/riir-bench/i1272/cell2/receipt_v3.md`. Cell 3 (cross-family band) stays open-unclaimed. Lease folded at the landing (was exp 2026-12-10T23:15Z). PROVENANCE: power=AC Power load=1.27 swap=17776.12M canary=skipped powermode=0(auto) ane=ok. Session: zed-f4572eef, 1796771526.

## 2026-12-09 — Issue 1255 CLOSED (T3 EXECUTED, verdict NEGATIVE on the a_vs_c bar; file removed same day): the SNMF group lane demotes with the census — and the FastICA finding of record lands (zed-amo-idle@amo)

T0–T2 landed 2026-11-26 (Bench 1268: explained-norm, readable features, the hierarchy signal); the T3 gate (1241's sweep outcome + 1250 T4's screen verdict) discharged 2026-12-09. **T3 executed by the pre-registered posture (prereg block + machinery `583c23bc`, committed BEFORE the run):** the pure decision layer `src/snmf_confirm.rs` (8 fixture gates) + the orchestration cell `examples/snmf_t3_confirm_cell.rs` (smoke-proven end to end first — it caught the (d) without-replacement spin at reduced scope and the empty-support delegate's u32::MAX oracle index pre-prereg). Oracle = the completed 1241 base table (the Bench-1309 execution-identity law; weights digest `bebb4377…` verified); BOTH T0 capture pins reproduced at load (refused loud otherwise). The cell ran nohup on amo 20:48Z→~23:56Z (SNMF 24 layers × k=250 × 1500 iters ≈ 75 min; strict FastICA m=64 × 24 layers ÷ 10 lanes ≈ 2.8 h — the whitening eig is a scalar cyclic Jacobi, 45-90 min/layer m-independent, the measured cost that set the posture). **Verdict (Bench 1316): NEGATIVE on a_vs_c** — arm (a) SNMF delegates 2.04% density (90 confirmations) PASSes vs arm (b) census_screen at 3.72× (0.55%, LCL95 2.55) but arm (c) FastICA kurtosis-ranked components read 6.16% (43 confirmations) = 3.0× the primary (ratio 0.332 vs the ≥1.25 bar); floors all met → a real NEGATIVE, never UNDECIDED; arm (d) random 0.62% ✓ matches the base rate (the join is consistent with the sweep's own statistics). Per the pinned rule the group lane demotes with the census (the shared kill bar) and T4 (the katgpt-spectral `snmf_features` primitive home) never opens. **The finding of record: the concentration ordering of true interventional down_proj effects on this checkpoint is FastICA (6.2%) > SNMF (2.0%) > census_screen (0.55%) ≈ random (0.62%)** — an ICA-primed candidate tier is the lead any future census-priming lane pre-registers (a NEW prereg, arm change, never a retune; the i1241 re-open-bar law). Machinery stays on develop (the decision layer + gates + the cell). Full text: `git log --follow -- .issues/1255_snmf_group_feature_census_lane.md`. Session: zed-0e5eab1e@amo, 1796831372.

## 2026-12-09 — Issue 1250 CLOSED (T4 EXECUTED, verdict NEGATIVE on both legs; file removed same day): the static readout screen demotes with the census lane — the ordering prior does not pay (zed-amo-idle@amo)

T1–T3 landed 2026-11-25..26 (the RDMAP1/RDMAP2 screens + the both-signs gate-close, Benches 1262/1264); the T4 code half landed `c972c90` 2026-12-01. **T4 executed 2026-12-08 (Bench 1309, amo, zed-amo-idle):** the landed `t4_report` over the completed 1241 base full-table artifact + the pinned RDMAP2 — the execution-identity substitution disclosed in the bench doc (the report consumes only the row set + the screen permutation; deterministic per-candidate verdicts make the natural table row-set-identical to the pre-registered ordered full-table run; ~85 h bmo compute saved; integrity chain verified end to end: header weights_digest = the cursor/T4-consume base pin `bebb4377…`, trailer + 86,016-row exactness, artifact switch count 510 == the pre-registered baseline, RDMAP2 blake3 bit-identical to the Bench-1264 pin `0411d383…71c726`). **Leg 1 FAIL: the 510th screen-ordered switch lands at sweep position 85,494/86,016 = 99.4% of the unordered passes (bar ≤ 70%) — the J-share ordering is nearly orthogonal to where true interventional effects live. Leg 2 FAIL: top-decile 8,601 units carry 93 switches = 1.82× the overall rate (bar ≥ 2.0×) — the enrichment is statistically real (Wilson LCL95 1.82× > 1.0, support 93 ≥ 30) but under the bar.** Per the pinned rule (either leg failing closes NEGATIVE; UNDECIDED never rescues), the screen DEMOTES with the lane — the shared kill bar with 1241, mirroring `census_screen`'s docstring discipline; T5 (corpus-averaged J-lens) never triggered (its trigger requires the middle-band-weak pattern, not outright failure) and T6 (channel re-bucket) was gated on a PASS — both dead per their own clauses. The T4 instrument code stays landed as machinery. Coherent finding of record: on the 0.8B dense fixture NEITHER prior concentrates true interventional down_proj effects at its bar (i1241's census KL ranking — T4 REPORT_ONLY; i1250's J-share screen — this NEGATIVE); both point the right way, neither reaches the paying concentration class. The census lane's report-only posture is unchanged. Full text: `git log --follow -- .issues/1250_neuron_census_static_readout_prescreen.md`. Session: zed-amo-idle, 1796753530.

## 2026-12-09 — Issue 1253 file removed (the amo hygiene pass): the 2.5 league-adoption lane closed TERMINAL — T1–T3 landed, T4/T6 discharged by ai-1263's own close (2026-12-08), T5 closed NEGATIVE by plan 639's leg-B cell

The unchecked boxes were all terminal, none open here: **T4 (league re-bout on 2.5)** was owned + executed by riir-ai Issue 1263 — its 2026-12-08 close (file removed, ai HISTORY row the receipt) ran the 4090 scored bout exactly as this row named (`scripts/perf_rematch.sh`, Bench 1179: decode tg128 0.9720× / pp2048 1.1551× / pp4096 1.1369×; the m5ultra re-bout Bench 1180) and the four pin re-measures (T1 `3596f79a4`). **T6 (opponent row fork-vs-stock)** discharged by the same retarget — the relocated fork `E:\git\vendor\prismml-llama.cpp` @ `41c86f7d6d` is the named opponent in every re-bout record. **T5 (specdec intake of the MTP head)** is plan 639's lane, CLOSED NEGATIVE by the pre-registered leg-B cell (Bench 1278: 0/256 drafts accepted free-run, net 0.159× < the 1.05× bar — the second-miss class closes the lane; TF acceptance does not transfer to free-run). T1–T3 (2.5 adoption, loader tolerance, real-model G1 both halves) landed 2026-11-26..30 (Benches 1272 + 1280). The lane record: AGENTS.md MTP lane row + `.plans/639_i1253_t5_mtp_draft_block_lane.md` (stays as the T5 lane record). Full text: `git log --follow -- .issues/1253_bonsai25_league_adoption_followups.md`. Session: zed-amo-idle, 1796998400.

## 2026-12-04 — Issue 1299 CLOSED (T4 EXECUTED, verdict PASS; file removed same day): Apple FoundationModels hint arm — the on-device LLM WINS the first local slot on the first real A/B (katgpt-rs-41@m3, owner-present live session)

T1–T3 landed earlier the same day (crate `riir-infer-fm` `89eeb64c`; riir-react `596475d` + `3dd6d33` + `15cccae`). **T4 executed 2026-12-04 on m3:** 12 live scenario runs (2 batches × 6 seeds) over the real macOS desktop, Terminal.app as the TCC responsible-process host (the grant lives in the macOS 27 Device Control allowed list — measured on this box: plain `AXIsProcessTrusted()` in an ad-hoc-signed CLI child reads the LEAF's own identity while `CGPreflightScreenCaptureAccess()` walks to the responsible process; ad-hoc-signed Zed Dev's toggle-ON grant was cdhash-pinned inert, the osascript -1719 probe discriminates). Combined read: **apple-fm n=4 exact=4 (100.0%), p50 ~890 ms; riir-llm (GLM cloud) n=4 exact=2 (50.0%), p50 ~1050 ms — VERDICT: PASS under every observed read** (pre-registered bar: apple ≥ cloud − 5 pts AND p50 < 1.5 s), **LOW-SUPPORT** (n=4 < ~20; direction settled, magnitude not). Apple-fm availability on m3 proven twice (the `#[ignore]`d live tests PASS with `--include-ignored` + 4/4 live hint answers). Box: macOS 27.2.1, AC Power, powermode 2, load 4.5. **Findings handed to riir-react (plan 002/003 statuses, `2d26826`):** Spotlight-opener yield bottleneck (10/12 opener attempts failed at `expect front`), `hint_ab` order-dependence on duplicate prompts across journals (one read of six gave cloud 3/4 vs the modal 2/4 — deterministic dedup needed), Notes AX walk 36.3 s at 1630 nodes (Limits tuning). The riir-infer local-lane arm (`llm-local`) stays unwired — a third leg when it is. Issue file removed per the repo rules (verdict final, T8.2 noted in riir-react Proposal 001); full text: `git log --follow -- .issues/1299_apple_foundation_models_hint_arm.md`. Session: katgpt-rs-41@m3, 1796398620.

## 2026-12-04 — Issue 1220 CLOSED (all tasks landed T0–T6; folded + file removed by the amo idle sweep, zed-5c4aa81c@amo): the ANE warm-tier ASR lane completes with the record intact — speed CLOSED NEGATIVE at the current posture (ANE fp16 pipe 0.57× of CPU 4T; CPU 1T 30.49× beats the ANE 28.1× on RTFx), T0 comparability resolved (the fleurs CER gap survives BOTH scorer contracts — ANE prep 9.06/raw 10.75 vs ONNX 22.69/raw 24.07; Bench 1241), T1 energy AGAINST a joules-only case (ANE pipe 0.0526 J/audio-s on the plane-clean ane_power channel / 0.6256 total-system vs CPU-1T 0.3949 total-system = 1.58× MORE system energy; thermal half NO-THROTTLE-OBSERVED `f572fb78` — V2 collapsed to energy-only per the pre-registration; macmon 0.10.0 sudo-free dissolved the powermetrics sudoers gate), T2 CLOSED PASS (the additive-capacity answer: disjoint-clip ANE ∥ CPU-1T C1 1.875× / C2 1.383× vs the 1.05× bar, CER Δ 0.00, per-lane walls ≤ +3.1% solo→concurrent), T4 warm residency measured (cold 44.8 s / 7.2 GB host; stable compiled plan 49 ms = 135× vs per-graph recompile), T5 overlap pipe CLOSED NEGATIVE (0.552×/0.669× of CPU 4T, encoder −13/−15% under overlap — not adopted), T3 governor spec LANDED (`.docs/006_ane_posture_governor_spec.md` — stream router over two concurrent lanes, sigmoid drives + 0.7/0.3 hysteresis, clip-boundary switching, i1219 kill-list pre-screen, `RIIR_ANE_GOVERNOR=1` promote-only, NO runtime wiring); the preregistered kill line did NOT fire (T2 won its axis + the per-family CER advantage stands), so the lane closes with the V2 promotion question returned to the owner — the energy verdict is AGAINST a joules-only justification and the warm rung's case rests on per-family CER + additive capacity (the owner weighs speed-vs-quality explicitly, per family). Records: Bench 1220 stage record + Bench 1241 + the tracked harnesses (p633_t0_rusage / t1_throttle_probe / t1_joules_macmon / t2_concurrent / t4_residency + p633_rebuild_env.sh); last T1 leg landed `aeb0ac86` (zed-c8b4c355); zero live claims at fold. Issue file removed; full text: `git log --follow -- .issues/1220_ane_warm_tier_adaptive_posture.md`. Session: zed-5c4aa81c@amo, 1796377229.

## 2026-12-04 — Issue 1298 FIXED: write_tmp same-pid create-truncate race closed (zed-f143f130@amo, claimed+fixed+folded one session)

`tests/common/synth_bonsai2.rs` `write_tmp` scoped `{name}_{pid}.gguf`, so at default test threads every `loaded_weights()` call in a binary raced one shared path — a sibling's create-truncate mid-`write_all` parsed as a truncated GGUF ("unexpected end of file at offset 0"), a DIFFERENT test failing each run (reproduced 9/3; the 12-04 i1273 verification pass hit it 4/6). Fix `5abd89b6`: the name carries a `TMP_SEQ: AtomicU64` counter — `{name}_{pid}_{n}.gguf` — the pid+counter law the file's own `tmp_path()` helper already documents; all 49 call sites across the 10 consumer files keep working unchanged (the name only grows a suffix). Gates: `i1221_t3a_spectra_gates` 12/0 green x5 consecutive at default threads; consumers green — `mtp_draft_block_gates` 5/0, `mtp_twin_load_gates` 3/0, `bonsai2_rotation_load` 11/0, `i1221_dory_loader_synth` 5/0, `i1221_dory_arch_gates` 2/0, `plan623_multi_host_g1` 10/0, `flashmemory_decode_g1` 3/0, `issue028_disaggregated_handoff` 9/0; clippy --all-targets -D warnings clean. Issue file removed per the fixed-issue law (numbers never reused). Session: zed-f143f130@amo, epoch 1796341800.
## 2026-12-04 — Issue 1273 FOLDED + file removed: the foreign-WIP incident resolved end-to-end — C1 landed (`adf58b1c`) + fmt rider (`3367e4e7`), the i1243 holder REVERTED the Q5_K-supersede bundle with the recorded custody call (`6d25e41c`), tree clean

The arc: 21→24 foreign-WIP dirty files found 12-03T08:12Z in the shared clone (scripted bulk write, owner unknown; stash list empty = the tree was the ONLY copy) — preserved untouched with a restoration backup at `/tmp/i1262_wip_backup/` (patch + status + base `3d3c61b0`, KEEPING: the holder's custody record + the i1273 fold both cite it as the bundle's archived content). Decomposition + full verification by zed-e821112a@amo (cargo check + clippy -D + lib 314 / gpu 112 / quant 79 / gguf_loader 13 + t3c 6/6 + dory GREEN; one en-route find filed as `.issues/1298`: the t3a spectra gates' write_tmp same-pid shared-path race, pre-existing). The bundle split landed per the recommendation: the C1 arm (the i1177-arm-B gate_up AoS block-contiguous wiring — `RIIR_GATEUP_BLOCKCONTIG` promote-only, bit-identical by construction, `BLOCKCONTIG_LAUNCHES` seam) + the fmt rider (20 files, zero semantic lines); the Q5_K-supersede half stayed tree-dirt until the holder's call (REVERT — pure removal of the receipted `92ece426` arm, no rationale, not rustfmt-clean; the arm is load-bearing per the `924fbd9d` real-file smoke: blk.3.attn_q is Q5_K ×140 tensors). T1 gate unblocked and OPENING: G1 fixture GREEN (EXACT f32 bit-identity C1-vs-SoA on all shapes, `7ea56e3b`), the GOAT harness landed in riir-ai (`a983165d6`, the arm rides the path-dep facade into the league build), the GOAT cell queued on amo exclusive. Both asks satisfied; file removed; full text: `git log --follow -- .issues/1273_foreign_wip_preservation_i1243_supersede.md`. Sessions: zed-80e2dab3@amo (preservation + split-landing + fold), zed-9afcfb5b@amo (custody call), zed-e821112a@amo (decomposition + verification).

## 2026-12-03 — Issue 1260 CLOSED-NEGATIVE (T2/T3/T4) + file removed: the looped-adapter consumer lane mounts cleanly and loses on its own gate — the trained loop adapter is quality-safe but token-neutral, the pre-registered falsifier fired, and the training-free damped control out-timed BOTH the adapter and stock (re-claim + analysis + close: zed-fca0ecf0@amo)

Full arc: T0–T1 engineering CLOSED 12-01 (all legs landed, commit chain in the issue file's git history — T=1 bit-identity structural + measured on the real 27B mount `8513cc46`; device entry/mixer GOAT `0983128e`). T2.3 cell RAN COMPLETE on bmo (five Exclusive arm jobs a/b2/c2/b3/c3 × 200 items = 1000 rows, manifest pins v1, corpus BLAKE3 `3658d1e3…`, per-row PROVENANCE) — found by the 12-03 housekeeping sweep with the predecessor lease (katgpt-rs-24@amo) expired 09:32Z and the holder gone; re-claimed `6fd8cd5d`, the recorded analysis pipeline executed (verifier `i1260_t2_clippy_score` release build 1m07s isolated /tmp/i1260 + analyzer `i1260_t2_analyze.py`). **TWO tool defects recorded (`.issues/1275` carries the fixes):** (1) harness resume-dedup bloated quest rows 6–7× (460 duplicate lines; the analyzer's dict-overwrite rode re-runs → n=108; the deduped-first re-read agrees on every gate class — acc deltas all-zero, wall classes unchanged, so the verdict is robust to the defect); (2) the clippy extractor's fence premise VOIDED the coding arm — the model emits BARE unfenced code after `</think>` (fence presence 0/400, gen_med 103 tokens, closed_think True) so `last_fenced` returned None on 399/400 → scored FAIL: the arm measured the extractor, not the models. **Honest numbers (quest, deduped-first runs):** quality 28/28 correct ALL five arms (the pinned first-120 quest ids hold only 28 unique — corpus ceiling, NI untestable at ceiling); tok/s med a 6.50 / b2 4.61 / c2 4.93 / b3 4.21 / c3 3.90; gen_med a 466 / b2 251 / c2 454 / c3 442; wall med a 68.9 s / b2 53.8 s / c2 92.9 s / c3 112.3 s (⚠ arms rode different load windows — PROVENANCE load med a 42.0 / b2 14.0 / c2 2.8 / b3 1.4 / c3 1.5 on 30 cores; tok/s is the load-normalized axis, the b2-beats-stock WALL claim needs a matched-load re-cell). **Gate adjudication (pre-registration verbatim):** (c) NI-quality PASS trivially-at-ceiling AND time-to-answer FAIL — the falsifier "a token-neutral looped run is a refutation" FIRED: −3–5% tokens vs −24–40% per-token (T≈2/3 pass overhead measured); wall UB95 +19.2 s (c2) / +26.8 s (c3) ≫ 0. The c-vs-b falsifier fired STRONGER than pinned: the training-free damped control (T2.1 `e5a69c2c`, the sanctioned modelless shape) beats the trained adapter on wall (53.8 vs 92.9 s med) AND beats stock (−22% wall at −46% tokens, quality held) — routed to `.issues/1275` for its own pre-registered gate (modelless-first mandate; never promoted off this cell). T4 LoopCD rider STAYS OFF (no churn signal: acc flat, generations token-flat; 602's trigger unmet). Adapter economics claim closed-negative; the mount + parity work stands as the lane's landed engineering. Bench doc: the cell numbers live in this row + 1275 (no `.benchmarks/` file — the lane closed at analysis, the state dir `~/uzu27b/runs/i1260_t2/` on bmo is the durable raw record). Issue file removed; full text: `git log --follow -- .issues/1260_loop_adapter_consumer_lane.md`. Session: zed-fca0ecf0@amo, 1796299900 (fold 12:1xZ).

## 2026-12-03 — Issue 1271 CLOSED (fix `7c0fed0a`, zed-6aa0dae1@amo, filed + fixed + closed same session from the post-i1269 housekeeping gate run): the standing count gate's exl3 row red'd with a REAL release-profile failure — `g3_rope_freq_weighted_table_laws` panicked on all-ones-factors-must-be-the-plain-table (bits 3ab95d21 vs 3ab95d23); debug passed, release failed deterministically, the profile was the discriminator, and the first shared-target theory was refuted by the isolated-CARGO_TARGET_DIR reproduction. Root cause (per-index instrument receipts): `RopeFreqTable::new`'s construction inlined into two call sites; at i=4/hd=16 the exponent is EXACTLY 0.5 and release LLVM applied the legal pow(x,0.5)→sqrt transform at ONE site while the other kept a real libm powf — 1 ULP apart on this input, so 1/powf read 2 ULP above 1/sqrt. The GGUF loader routes absent/all-ones rope_freqs.weight to the plain table on the bit-identity premise (the i1254 contract) — a load-time fork of checkpoint identity at any profile where the sites fold differently. Fix: `#[inline(never)]` on `new` (the one construction home both constructors share; load-time cold path, free) + the why-comment. Standalone probes (opt-level 2/3, CGU 16, native/generic) did NOT reproduce — the divergence is a property of the crate's specific inlining decisions, which is why the bit-identity test is the right tripwire. Secondary kept honestly: test_gate's rows now build in a RUN-SCOPED target dir (`target/test-gate`; explicit CARGO_TARGET_DIR wins; header discloses) — the first theory was wrong but the shared-target exposure is real on a multi-session box. Receipts: release exl3 332/0 (was 331/1), debug 310/0, full test_gate PASS 9/9, clippy exl3-release clean. Issue file removed same session; full text: `git log --follow -- .issues/1271_rope_freq_table_fold_divergence_all_ones_identity.md`.

## 2026-12-02 — Issue 1264 CLOSED (ALL TASKS CLOSED 2026-12-01, zed@amo + zed-4d6b5bd9@amo; folded 12-02 by the amo idle sweep): the synth-fixture GPU prefill SEGFAULT + the founding "demoted-posture fresh-stage nondeterminism" + the 1.9e-5 cross-width drift all traced to ONE root — the pin's ILLEGAL mixed fixture (unfolded metadata over the folded escape-set tensors) → the loader's zero dummy ternary a/b → a zero-byte Metal buffer → NIL wrapped unchecked → objc retain-on-NIL (debug `null reference produced`) / UB (release SIGSEGV/encoder-dealloc faces). T2 fix (zed@amo): `MetalTensorZeroCopyGemm::refuse_degenerate` typed refusal at the dispatch sink + `new_shared_buffer` → `Result` with the NIL check (frame caches no longer poisonable; failed class retries next call) + the unfolded GdnQkv/Z/A/B loop refuses a degenerate handle LOUD — the illegal file class had been running SILENT GARBAGE at the demoted posture, worse than the crash — + the pin loads the FOLDED pair (`synth_metadata(true)`, `required-features` row gained `bonsai2_hadamard`, the P30 law). Canary-proven: reverting the fixture panics at `GdnA (m=0 n=0)` with the loud loader-contract message — the guard is not vacuous. T3 answered NO-exposure for legal files (folded real models take the f32 branch, dummies never read; unfolded carry ternary a/b — no dummies). T2b (zed-4d6b5bd9@amo): the sibling nil-wrap sweep — `checked_metal_buffer` one home, 8 metal sites routed through it (`gemm_dense_f16_metal_zero_copy` ×3, `attention_prefill_metal_tensor` output cache, `ane_prefill/exec_zc` debug blit probe, `gemm_ternary_metal_tensor` ×2 managed staging kept PANIC-loud with the ~20-call-site ripple reason, `gemv_ternary_msl_field` ×2 — the issue's census missed these two, found by grep) + the deltanet shadow pool's degenerate-shape guard (CubeCL/wgpu zero-size buffers are legal — `width == 0 || total == 0` → None, the documented cast-path contract) + the pre-existing i1247 bin lints repaired en route; clippy `-D warnings` clean at the DEFAULT and the WIDE (`metal_tensor_gemm,ternary_gemv,cubecl_runtime,ane_prefill,prefill_f16b`) all-targets postures. T4 (same session, the pre-registered re-measure-first path): the pin grew the across-stages leg — the IDENTICAL ladder through TWO fresh stage constructions, full-range logits compared BIT-identical, both ladders ([512] single-call + [256,256] block-carry) at BOTH postures: bit-identical everywhere — the founding ~1-ULP fresh-stage read does not reproduce on a legal fixture, no live defect, the attribution chase unreachable; re-open trigger = a real-corpus fresh-stage bit-divergence (the league FNV pins already guard the serving posture). Gates: the pin's demoted+promoted legs green debug+release, CPU `full_width_g1` 6/6. Issue file removed; full text: `git log --follow -- .issues/1264_synth_gpu_tensor_segfault.md`.

## 2026-11-30 — Issue 1236 CLOSED MEASURED-NEGATIVE (the lane's full arc: T0→T4, filed 11-19, closed 11-30): the chunked intra-chunk GDN-decode lane closes at T3's serving decider — the pre-registered frame A/B (bench 1281, bmo exclusive job `01a22a0d-d3d5` r3, worktree `0d4a6db0`) reads the graduated T2 config (chunk128+qdefer) at Δ median 0.76 ms = 0.020% of the pass wall, pairs straddling zero — UNDER by ~75× and not sign-consistent (a NULL); the three-row decomposition (chunk128-plain +0.208% / qdefer −0.209% / config nets 0.02%) shows the T2 kernel-isolated 1.098× was q-defer-eroded at serving; G1 final-frame exactness held in every posture (the ctx3 panic was a HARNESS defect — non-final `read_logits` readbacks are pass-history residuals — fixed in-tree, the failure's own digests prove the exactness held under f16-B OFF too); `RIIR_GDN_REC_CHUNKED` stays opt-in PROMOTE-ONLY, the default arm never moved; gdn_rec LEAVES the census's remaining-ground list (the r-axis multi-rows-per-lane arm is the one unprobed form left, CUDA-refused prior). The serving rung + harness landed `0d4a6db` (PROMOTE-ONLY env + one-binary overrides + the 1225-twin instrument with the PRE-RUN bar amendment). Infrastructure learned en route: bmo's clones sync from AMO (no GitHub remote) — cross-box cells must push a sync ref to amo or the worktree checkout fails (`invalid reference`, exit 128) and stale siblings break the resolver (`katgpt-attn/mhc`, exit 101, fixed by the katgpt-rs fast-forward `388688657`). Issue file removed same day; full text: `git log --follow -- .issues/1236_gdn_rec_chunked_intrachunk_decode_kernel_lane.md`.

## 2026-11-26 — Issue 1257 CLOSED (same-commit fix `b99139c7`, zed@amo): neuron-census sweep eta printed SECONDS labeled "m" (minutes) — a ~60× overstatement (167,586 "m" displayed on the bmo chat sweep at 24,202/86,016 = 167,605 s ≈ 46.6 h real remaining); the bare `{eta:.0}m` format label carried seconds since the bin landed, and the wrong number drove today's est adjudication by hand (the 22 h job est was 3× optimistic against the 65 h measured total — 0.37 cand/s parallel-efficiency reality vs the 20–24 h plan). Fix: `eta_min` conversion at the print + the dead `dt` dropped; clippy `-D warnings` clean at the `neuron_census` posture, 8 lib tests green; resume/artifact paths untouched (print-only — the RUNNING bmo sweep keeps the old binary and its wrong eta until a rebuilt bin ships; state format unchanged so a future resume picks the fix up for free). Found while re-queuing the sweep per the owner's bump directive; the suspected zed rig "vanishing jobs" bug dissolved under diagnosis (own payload error: `--resume` on a fresh state dir takes the refuse branch — and `open_census_state`'s fresh-else TRUNCATES rows.bin without it, the requeue carries `--resume` — plus a mid-admission status snapshot race, not a rig defect). Issue file removed same day; full text: `git log --follow -- .issues/1257_neuron_census_eta_unit_bug.md`.

## 2026-11-24 — Issues 1222 + 1223 CLOSED (record-and-close, delegated verdict AGREE session `9c4987f4`): the lens_gpu deciding run EXECUTED at full scale (4090, docs=10, 9,622 s/doc × 10, halves 5/5, job `01a20678` under zed-6c3d0611@amo's lease) and its G3 half-corpus stability gate FAILED (max_rel_k=1.1324 / max_rel_j=0.9932 vs ≤0.06 — corpus-dominated fit at real geometry, corroborating the 999 demotion/666 §7; fails at BOTH 40-doc amo (k 0.117/j 0.476) and 10-doc GPU scales, larger drift at smaller halves, consistent with corpus-domination — never "confirmed at full scale"); reproducibility = an independent resume re-run byte-identically (Bench 1258, close commit `fd264160`); the production tolerance calibration is unreachable behind the failed gate (machinery value only, primitive demoted — no debug item; re-open via 666 §7's triggers); the smoke's docs=1 G3 pass stands structural-only (Bench 1240 caveat); the 11-18 cancel stands FALSE-POISON adjudicated; the resume lane landed and was exercised twice

## 2026-11-24 — Issues 1167 + 1182 + 1189 files removed (the hygiene pass): all three closed-by-record, files lingering unclaimed — 1167's every rung measured/closed or handed to a named lane (1226 holds the f16-B follow-ups; gdn_rec priced-closed, Benches 937/949/962/1222/1227/1233); 1182's flip LANDED 2026-11-23 (verdict session `13d1f958`, Bench 1254, the AGENTS lane row carries the full record); 1189's recipe space CLOSED MEASURED-NEGATIVE 2026-11-23 (plans 635+637, Benches 1244/1248/1255, `closed_form_write` machinery stays landed for a NEW lane) — records live in git history + the AGENTS lane table + the benches named here

## 2026-11-23 — Issue 1219 CLOSED: ane sync inference deadlock mach_msg2 wedge — root-caused + fixed + at-scale validated (amo housekeeping sweep, zed-740c29d2@amo)

> **Correction 2026-12-01 (katgpt-rs-52@amo):** the fix cited below as landed in the preserved `harnesses/p633_p24.py` was NEVER committed there — that file had one commit (`09ddab2c`, 11-15, pre-fix); the fixed copy lived only in `.raw/asr` and died in the P4.4 teardown `2b939798`. Re-applied + committed `99d032b0` (str-strategy skip → bound 2, `SPIN_CAP=16` typed refusal; verified `max_symbols=2` + P2.4 parity 100%).

The "ANE sync-inference deadlock" was NEVER ANE-side: `AneDecodeTail`'s `max_symbols` read the raw .nemo's strategy attribute as a STRING, resolved `max_symbols_per_step` to NONE, and the decode-tail `while not_blank` loop ran UNBOUNDED (probe G runaway: F→2.1M iterations, constant f/g_in digests, per-iteration wall 0.000 s) — the `mach_msg2`/`ANE_ProgramSendRequest` stacks were 5-sample windows of that healthy-but-infinite dec/joint spin, triggered by clip 6's step-12 frame where the fp16-ANE encoder emits a below-margin argmax (−28.5 vs −33.7). FIX LANDED 2026-11-19 (`.benchmarks/1220_p633_ane_asr_stage_tables/harnesses/p633_p24.py` — the committed durable home; `AneDecodeTail.__init__` reads `max_symbols_per_step` only off NON-string strategy objects with the documented dictation bound 2 fallback + a typed spin-cap refusal at SPIN_CAP=16): probe B GREEN end-to-end, real harness GREEN twice, and AT-SCALE VALIDATION COMPLETE (plan-633 P2.5 tvspeech leg, all-ANE n=100: 100/100 ROUTE=ane, zero stalls, enc RTFx 42.08× lane best, CER 19.53 statistically identical to pre-fix). Kill-list + ONNX-fallback workaround fully retired (the clip now runs FASTER through ANE, 0.44 s vs 3.52 s). Residual carried to future-lane status: the fp16-ANE below-margin argmax quality note (never a blocker; recorded here per the noise-reduction rule). Issue file removed; probes C/D/E2 green runs + the probe G runaway log + probe I census persist in the file's git history and `/tmp/i1219_probe_b/` (box-local).

## 2026-11-23 — Issue 1242 CLOSED: qda kl anchor selection and gencheck instruments — build complete, all four deliverables landed (amo housekeeping sweep, zed-740c29d2@amo)

All four deliverables LANDED 2026-11-21 under the zed-989683dc@4090 lease: T2 gencheck `759bc14` (`src/gencheck.rs`, ungated pure-text truncation/cycle/density census, pinned thresholds + 8/8 fixtures), T1 anchor-KL `0d575fc` (`src/anchor_kl.rs`, feature `anchor_kl` opt-in offline report-only, forward-KL + top-k-union truncated variant, f64 ascending folds per the Issue-940 law, Bernoulli oracle 1e-6), T3 break-even estimator (in `anchor_kl.rs`: SHIP-PROXY / SHIP-DIRECT / UNDECIDABLE typed verdicts, 4 golden tests incl. scale-invariance), T4 composition-algebra note (`.docs/005_checkpoint_composition_algebra.md`). Zero unchecked tasks; BOUNDARY drift rows none. Future-consumer gates recorded in-file carry forward: the katgpt-core/`estimators` migration and each implementation wait for a SECOND consumer per their own rows. Issue file removed; the record lives in this row + the landed artifacts.


Consumes katgpt-core `relevance_core` (katgpt-rs Plan 640).
Multilingual is CLAIMED at r = 2 on the full 2302-forward eval (a small, sign-consistent edge). Side finding: Issue 1239 (`EncodedQuestion.hidden` was the post-head residual), fixed `954b27be`.…

## 2026-11-20 — Issue 1239 CLOSED: `EncodedQuestion.hidden` is the encoder output again (katgpt-rs-93@amo)

Found by the Issue 1237 R0 census: `encode_question` downloaded `h` after the head's in-place `layers_forward_rows`, so `hidden` was the post-head residual (max |Δ| 1281.6 english / 1311.8 typed / 899.3 multilingual vs the encoder-only seam)…

## 2026-11-19 — Issue 1238 CLOSED: frame-size-keyed GPU caches bucketed (katgpt-rs-93@amo)

The i1226 F2 verdict's non-blocking condition (d).

## 2026-11-19 — Issue 1226 CLOSED (file removed; this row is the note): the f16-B lane follow-ups — F1 VALID (Bench 1234), F2 PROMOTED default-ON in the dist lane (`07ad293b`), F3 done (katgpt-rs-ec@amo, 1795103700)

F2 — producer-writes-f16. The shadow lane and G1 landed 2026-11-17 (zed-ee646c82: `c0054df2` + `67ef17db`, G1 3/3 bit-identical per kernel).
The pp32k half was flagged poisoned (a busy editor process) and kept by the rule recorded at poison time. Tap retention: satisfied by construction, since C's logits equal B's. Delegated-owner…

## 2026-11-19 — Issue 1234 CLOSED (file removed; this row is the note): the shared-clone `reset --hard` that wiped the F2 WIP — F2 re-authored past it and landed

The incident (2026-11-17, zed-b2e60a87): a `git reset --hard origin/develop` in the shared clone wiped ~800 lines of the F2 lane's unstaged edits. There was no git-object or snapshot recovery.

## 2026-11-19 — Issue 1231 CLOSED (file removed; this row is the note): the pipelined resident snapshot-future harvest — T1+T2+T3 all landed, the delegated verdict AGREE (amo-idle-hk, 1795081500)

The lane arc: T1 substrate+consumer+cells (riir-infer `f881fb87` + riir-ai `387cb84be`); T2 the wall cell at the pre-registered bars (riir-infer Bench 1243, `9663ce79` + logs) — ADOPT BAR MET: within-cell ABBA -0.351 ms/tok (14.98 to 14.63, >= the…

## 2026-11-17 — the lens lane (Research 666 / katgpt-rs Issue 999) CLOSED DEMOTED: the pre-registered T5 gates FAILED on the real-corpus fit — `lens` stays opt-in forever, promotion dead, the laya "headful lens variant" is REFUTED-BY-VERDICT (zed-amo-i999verdict@amo, 1794930920)

The lane arc: T2a–T2d op/layer/stack maps landed `16d50c46`/`11fb57de`/`c85210fa`/`d4cf53c8` (the T2d parity pin found + fixed T2c's conv-tap-order flip), T3 harness `0f796e6c` + the 40-doc real-corpus fit (Qwen3.5-0.8B f32-dequant, 50 734 s…

## 2026-11-17 — Issue 1235 CLOSED CONFIRMATORY: the rec kernel's q-defer fusion arm is UNDER the bar at every shape (Bench 1239; 0.977× at the serving p=512) — the compiler already schedules the q-butterfly off the chain; planes=8 stands, both named kernel-work classes now measured out (amo-zed, 1794904830)

The lane executed its own pre-registration end to end in one session: T1 landed (`d5f7e6b3` — the comptime q_defer specialization on the MR kernel, PROMOTE-ONLY `RIIR_REC_QDEFER`, the arm's own vacuous counter, the G1 sweep extended to every ladder…
En-route: the F2 incident got a NEW verified finding (`8766bfcb` — HEAD's no-prefill_f16b lib posture compile-red at develop, 4×E0599, the wipe's +125-line loss class; the recovery's re-application…

## 2026-11-17 — Issue 1233 (gdn_rec chunked-form prefill kernel) CLOSED CONFIRMATORY at T1: the chunked class is measured-NOT-BIT-IDENTICAL — the issue's own G1 bar excludes it (amo-zed, 1794904830)

The lane closed in its own read-only design phase, on the repo's own records — no kernel was built, and none could clear the bar as scoped:; The premise error: "a Metal twin would be a NEW kernel family" — it would not.
The Metal serving posture's promoted prefill lane is the bit-exact multi-token dispatch (default-on 2026-08-20) under the FNV walk pin — swapping the numerics class on the DEFAULT serving path is an…

## 2026-11-17 — Issue 1214 + 1217 files removed (the hygiene pass): 1214's close claimed the removal but never executed it; 1217's resolution had no HISTORY row

1214 (the int_ref lane) closed 2026-11-17 in `395407ea` — G1 FULL PASS all four arms, G3 ΔPPL +0.067, the fusion promotion (plan 632), T4/T5 routed external-blocked — with the status line saying "Issue file removed this close" while the file stayed…

## 2026-11-17 — i1221 lane: T0–T3(b) swept (the Dory looped checkpoint consumed end to end) — the trained/dense loopability mirror pair + katgpt-rs Plan 304's cost_floor answered on real data (`4e6d5161` + `bc9fa3e0` + `c5de8e46` + `613916c4` + `0571def5`)

The consumer-lane sweep, one session per leg under the plan-636 pre-registration (read order d→a→b, cheapest-signal-first).
Verdict: loop-trained invariance confirmed — KL(full‖exit) collapses 13.8–24.1 → exactly 0 at the trained k=4, monotone 24/24 positions, KL(exit₁‖exit_d) grows 8→27 (the loop deepens while the…

## 2026-11-17 — Issue 1230 CLOSED (refuted-by-analysis) + Issue 1231 filed+T1 landed: the counter drain is fence-equivalent — the real lever is the pipelined snapshot-future harvest (`f881fb87` + `387cb84be`)

The 1230 mechanism died the good death: stress-testing the completion-counter premise against the queue semantics before writing any code showed it fence-equivalent in an in-order queue — a counter read's staging copy sits at the SAME FIFO position…
T2 (the wall cell at the pre-registered bars — adopt iff ≥ 0.3 ms/tok vs the same-cell cadence arm, quiet exclusive HARD premise) queued next; the serving env deliberately does not exist until a…

## 2026-11-17 — Issue 1218 CLOSED + removed: the fence-cadence lever adjudicated measured-negative (Bench 1229) — the ring depth is not the serializer, 1181's pool-bound finding confirmed; the completion-counter drain filed as Issue 1230

The T2 wall cell ran all five arms (K8 re-anchor + K32 armed, ABBA×3 each, stop-identity both postures, the mid-burst STOP_AT=65) via `.i1218cell/run_cell.sh` on amo — G1 walk identity PASS (identical FNV `121982e1b7878d05` both cadences), stop…
Rig incident disclosed: the job wrapper `b5247eb6` poison-looped ×131 while the script completed beside it (no job log ever written; the Exclusive slot freed itself, the sibling's 1226 walk was…

## 2026-11-17 — Issue 1227 CLOSED + removed: the fence F2 member-exemption drift (the 144-finding cry-wolf class)

`scripts/fence_gate.py`'s hand-typed F2 exemption (`infer_core|infer_gpu|infer_laya`) predated four member crates (ane 10-15, clef, audio 10-23, dist 10-27) — every develop run printed 144 UNDEFENDED findings for the repo's OWN leaves, invisible to…

## 2026-11-16 — Issue 1199 CLOSED + removed: the alternation tax adjudicated at real Bonsai-2 27B (Bench 1221) — rung (b) declined, the loopback-CPU overlap thesis refuted at this geometry

The T3 deciding cell ran on bmo Exclusive (job `01a1e210-aeb6`, release, PROVENANCE `power=AC load=2.20 powermode=0(auto)`; the first attempt `01a1e1cb` was the GGUF loader's fail-closed `prism.hadamard` refusal — the real arm requires…

## 2026-11-12 — Issue 1210 CLOSED + removed: the `rope.rs` module-header doc corrected to the rotate-half pairing the code actually uses

The header described the ADJACENT pairing (`q[2i]`, `q[2i+1]`) — a different rotation subgroup — while every rotation path in the file (`apply_rope_heads_precomputed`, `apply_inverse_rope_heads_precomputed`, `apply_rope_values`,…

## 2026-11-11 — Issue 1205 CLOSED + removed: the Issue-022 T1.4 residual PAID — the REAL parent-vs-quantized ΔS pair ran (Bench 969); the 7c5b5ef removal note's debt closed

Both prerequisites finally coexisted on one box: the laya capture half (`Encoder::forward_capture` + `examples/twt_laya_profile`) and a quantized laya-class checkpoint — the english q8 STORAGE artifact (converted this run by `laya-quant8`,…

## 2026-11-11 — Issue 1178 CLOSED + removed (hygiene close-out): the uzu decode-path distill lane is substantively complete — every task landed and recorded; the 8.1 GB `.raw/uzu` research clone finally removed per T0's own close-out promise

All five task rows were already DONE with landed records — nothing new was executed in this run: T0 Research 378 (`50b43d71`, riir-refine) + the T0(e) source-read resolution (zed-15be441a@amo, 2026-11-09, pin `1866d189`); T1 Bench 950 (instrument…

## 2026-11-11 — Issue 1201 T2 radix half LANDED (`00902067`): the FlashStates multi-session manager over the named substrate — the ledger is the substrate's own, concurrent-fill recovers first-writer-wins, graph safety by construction

`flashstates_multisession.rs` (feature `flashstates_multi` = ["dep:katgpt-kv", "katgpt-kv/radix_prefix_cache"]; both deps workspace-table rows, BOUNDARY-allowlisted — katgpt-kv measurement-lane-capability posture): `FlashStatesManager` composes…

## 2026-11-11 — Issue 1200 T3 LANDED (`ef18a7c0` + en-route lint repairs `ef2865b4`): the fail-closed refusal half's real-boot confirmation on m3 Metal — over-envelope boots refuse at t=0, in-envelope boots decode clean

The league-GGUF boot pair through `flashmemory_decode_gate --metal --max-steps 1` (`Ternary-Bonsai-2-27B-PQ2_0.gguf`, ctx 32768, block 64): (a) ρ0.30 — the fm_state ctor refuses before any budget-arm decode step (max_seq = the GGUF context_length…

## 2026-11-11 — Issue 1201 T1 LANDED (`bab043b4`): the FlashStates multi-session cell pre-registered — plan 630 freezes trace/arms/metrics/bars before any run + the deterministic trace generator (token rows, BLAKE3-digested, 6 pins)

Plan [630](.plans/630_flashstates_multisession_cell_pre_registration.md) is the frozen cell: A0 = the AS-SHIPPED fresh-stream-per-request floor (the honest denominator — no lane composes per-session caches today); A0+ = per-session…
`.plans/.highwater` 628 → 630 (stale by one; 629 was landed uncounted).

## 2026-11-10 — Issue 1184 fold (hygiene): the delegated T2b price-cell run CLOSED 2026-11-08 but its file was left on disk — record folded into HISTORY, file removed (Bench 955; parent 1178's T2b closed, lease folded in-batch)

The i1178 T2b lanesliced-Q4 decode price cell executed by zed-amo-1184@amo on bmo (rig jobs `01a1bb89` VOID per the preregistered engagement gate — the `env $ENVSET` zsh non-splitting demote-literal defect, disclosed in-record — then `01a1bbbe` ALL…

## 2026-11-10 — Issue 1198 CLOSED + removed: the multi-stream overlap bar re-scoped to a pathology tripwire — Bench 908's ratio<0.85 measured the DEBUG posture; the release posture carries the CPU-stage alternation tax (fix `9b472d3`, debug completion `8452a8f`; the tax itself = issue 1199's optimization rung)

`multi_stream_g1::two_streams_overlap_serial_vs_interleaved` reds on amo at ratio 2.68–3.28 (bar wanted < 0.85), pre-existing at base `83d491b`, correctness asserts green everywhere.
Session: zed-34912c3b@amo, 1794237218 (finding + structural analysis + T1); re-scope landed `9b472d3` + `8452a8f`; closed zed-95e45495@amo, 1794259085 (bookkeeping + the verified re-run).

## 2026-11-09 — Issue 1197 CLOSED RESOLVED: the plain synth fixture's Metal-vs-CPU divergence is a token-determined spike train (nonlinearity cliffs on untrained weights) — no position growth, state map contractive, attention exonerated

The 1196 residue's premise ("divergence grows with position") was a sampling artifact — two points, one noise step and one spike step.

## 2026-11-09 — Issue 1196 CLOSED RESOLVED: the synth-kit ssm_a convention violation — the "Metal hd-128 NaN" was a fixture bug, every kernel exonerated (fix `c59e57f9`, T1 gate `a097a95d`)

The synth Bonsai-2 fixture's `ssm_a = +1.0` violated the Issue-594 loader convention (`a_log = −exp(A_log_raw)`, NEGATIVE): decay = exp(+softplus) ≥ 1 on EVERY lane, the recurrence state grew unboundedly (m3 census: decay_buf [1.0, 1.0, 1.01, 1.06,…

## 2026-11-09 — Issue 1192 CLOSED FIXED: the i1179 probe examples' manifest rows (the --all-targets green-zero/required-features trap class)

The ten `crates/riir-infer-gpu/examples/*_i1179.rs` probes had NO manifest rows — cargo auto-discovered and compiled them at EVERY posture, so `cargo clippy -p riir-infer-gpu --all-targets` failed E0432/E0433/E0601 (23 errors) at any posture…

# HISTORY.md — riir-infer

## 2026-11-25 — Issue 1181 T2 blocker REFUTED (the "AGX driver segfault" was three lane-logic contract gaps, not driver state) — fixture GREEN UNIGNORED, cost A/B measures, T3 unblocked (`e63bdf3e`)

The 11-15/11-17/11-23 crash class (`-[AGXG17XFamilyIndirectComputeCommand setComputePipelineState:] +116`, EXC_BAD_ACCESS) had been recorded as driver state with an OS-point-release re-check law. This session ran the fixture on m3 (M3 Max — the fixture had only ever run on amo's M5 Ultra): **SIGSEGV reproduced CROSS-FAMILY**, killing the per-family-driver theory, and `METAL_DEVICE_WRAPPER_TYPE=1` (Metal API validation) turned the raw fault into an actionable assertion chain. Three gaps, all in the machinery's posture, all fixed in `icb_replay.rs`:

1. **Pipeline flag** — a pipeline entering an ICB must be created with `supportIndirectCommandBuffers = YES` (`ReplayGroup::icb_pipeline` the one-home constructor; the fixture's plain `new_compute_pipeline_state_with_function` pipelines were the fault site).
2. **metal-rs 0.31's `MTLIndirectCommandType` enum values are WRONG against the SDK header** — header binds ConcurrentDispatch 1<<5 / ConcurrentDispatchThreads 1<<6, the crate binds 1<<4/1<<5, so the crate's spelling collided with ConcurrentDispatch and the concurrentDispatchThreads command type was never enabled (debug: "not enabled on this indirect command buffer"; release: the same segfault class). `record()` uses `from_bits_retain(1 << 6)` with the citation comment — never trust the crate's enum here.
3. **The execute-declaration law** (cubecl capture.rs, verified against upstream `3e148a3`'s working graph-capture) — an encoder that executes an ICB sees none of the buffers inside it: without `useResources` (bound buffers Read|Write + the ICB Read) the execute is a SILENT NO-OP — recording validation-clean, execution does nothing, readback unchanged (misl-able as "driver ran it"). `replay`/`replay_from_source` declare `self.resident` + the target ICB.

Verification: fixture `icb_replay_smoke` + `icb_replay_cost_ab` GREEN UNIGNORED (40 replays bit-identical to host AND the direct-encode control; fence legs exercised); cost A/B measured — m3 release posture (quiet, AC): **remedy 69.0 µs / source 35.3 µs / direct 33.0 µs** per-replay host enqueue (the degradation-tax shape the break-even prices; wall value still conditional on the 1217/1218 caps→fence sequence). No regression: metal_ops_smoke 11/11, laya metal lib 56/56, clippy clean at default AND metal postures. The re-check law's OS-point-release arm is RETIRED — the lane no longer waits on driver state; the objc2-metal migration arm stays moot (the bindings were never the fault). Records: `.issues/1181_metal_decode_command_replay_watch.md` (the re-check + T2 rows).

## 2026-11-25 — Issue 1201 file removed (the hygiene pass): FlashStates multi-session lane closed TERMINAL-DEMOTE by its own record — T3 FAIL honest (Bench 1253), never promoted

The status line WAS the closure: T3's first measured cell (N=16, cap, seed 0, arms a0/a0p/a1/a2 at the pinned 0.25 frac) FAILED its pre-registered bars (uncached ratio 1.0 — zero reduction; p90 TTFT 2.7–2.8× worse; decode −4%; attribution bar silent — a0p dominates ~9.6×) and the promotion law DEMOTED the lane — incumbent full-prefill + the a0p posture stay, flashstates opt-in default-off unchanged. The ladder's N=32 row was conditional on the first cell passing and never ran (pre-registered stop). T4 (in-chunk GDN export) and T5 (persistence verdict, itself pre-registered "likely DEMOTE") were arms of the never-promoted lane — dead with the demote; their boxes lagged the verdict unflipped. The lane's real deliverable, a0p (whole-prefix KV+GDN checkpoints on the shipped `qwen38_prefix_cache` + radix seam), stays resident; re-open = a NEW lane against Bench 1253's numbers, never a re-tune. Research 023 carries the distill lineage. Full text: `git log --follow -- .issues/1201_flashstates_hybrid_state_serving.md`.

Twin-fold (zed-3d94a4e1@amo, same-hour independent close `022cbc50`, rebased): the ×18-poison resume4 cluster (Exclusive `08603bdd` + queued `1c7ccec9`/`e22b8aa4`, all zero output) is the strongest F1 evidence for the bmo admission-gate reservation gap — **shared-lane jobs are admitted during exclusive runs; the queue is a start gate, not a reservation** (class law: seal-sprints `1bbcda8`, F1/F2/F3). Any future re-measurement of an exclusive class on bmo needs the reservation fix first; plan 630 stays the cell's plan of record.

## 2026-11-25 — Issue 1248 file removed (the hygiene pass): the f16 bandwidth-transfer census closed LANDED + AGREE with every box checked — records live in git history + the named downstream lanes

The census answered the owner's ask: **NO dtype transfer** — each of ndb / chain / riir-net / seal-escrow fails ≥1 precondition of the f16-B shape ("smaller" already landed in each repo's own currency). Delegated verdict round 1 **AGREE** (session `9b75bcf7`, 2026-11-24); its one correction APPLIED — the ndb dense scorer routes to the EXISTING ndb Plan 338 (`embed_quant`, f16 its unmeasured middle arm), never a parallel re-open trigger. Re-open instruments live downstream: a bytes-dominated serving consumer joins ndb Plan 338's arm table; riir-net stays batching/compression (raw-physical law). Shape-grep vocabulary registered for the re-run trigger. Full text: `git log --follow -- .issues/1248_f16_bandwidth_transfer_census.md`.

Compacted 2026-11-20: every heading kept verbatim, bodies <=2 lines of durable facts; full pre-compaction text in git history (pre-compaction HEAD 5a27ee2). Operational rules live in `AGENTS.md`.

## 2026-11-10 — Issue 1195 CLOSED RESOLVED: the root manifest's dev-profile debuginfo budget landed (`fb1c1f0`) — line-tables-only + deps debug=false; the A/B measured the daily-loop half; opt-3 dep codegen judged and declined

`[profile.dev] debug = "line-tables-only"` + `[profile.dev.package."*"] debug = false` + the `[profile.dev-full]` debugger escape hatch — the proven katgpt-rs shape (riir-ai .issues/723 Phase 1, incl. the reproduced counterintuitive trap:…

## 2026-11-09 — Bench 965: the 1183 T5 re-measure on the FIXED forward — untrained mean_j 1.000 → 2.565; the "worse than uzu" closure premise overturned (verdict revised in place, delegated-owner AGREE)

The EXACT 1183 T5 posture re-run on the sigmoid-fixed forward (G1-T5 PASS, blake3 pins on dspine `53d18516…` + gguf `ce14c955…`): mean_j 2.565 over 200 cycles (emitted 514; survival p1/p2/p3 = 0.68/0.38/0.205) — 2.0× uzu's trained 1.27 (Bench 954),…

## 2026-11-09 — Issue 1196 CLOSED + removed: the plain-numerics posture kept a bf16 staircase in the MLP gate/up gemvs (the training surrogate's "skips every bf16 boundary" contract violated at two ops)

`draft_block_impl`'s MLP called `gemv_bf16` (unconditional `bf16r(acc)`, no plain branch) while every other draft projection rides the plain-aware `gv` closure — the trainer's FD surface carried a staircase at exactly the two ops the distill…

## 2026-11-09 — Issue 1193 CLOSED + removed: the DSpine main-forward message gate shipped 1/(1 − e^z) (a hyperbola) since the oracle birth — unary-minus precedence, `-(z).exp()` binds as −(exp(z)) — fixed to the vendor's `mx.sigmoid` spelling; the piecewise golden contract's blind spot recorded

The bug: the main `draft_block_impl` inline loop (born `c8de365`, 1183 T2) computed `1/(1 + (-(qv+sv+b).exp()))` = `1/(1 − e^z)` — pole at z=0, negative for z>0 — while the vendor pin computes `mx.sigmoid` (`.raw/dspine` bridge.py:143).
NOT yet re-run (needs the checkpoint + the MLX lane): the 1183 T5 cells, the Bench 959 shape-walk re-measure, the main-path golden piece. Session zed-15be441a@amo, 1794240000.

## 2026-11-09 — Issue 1180 CLOSED + removed: the sink-audit census follow-ups complete — T1 ungated arm (Bench 953), T2a SinkFree neutral half PASS (Bench 963), T2b SinkHeavy protection NEUTRAL under maxrecent / load-bearing under random (Bench 961); the pin stays 4, no promotion, no demotion

T1 (Bench 953) — the real ungated G2 arm via the dense-body census through the gemma-2 f16 CPU forward: `gemma-2-2b-it` f16 (no attention output gate) reads 0.4071 → SinkHeavy (inside the paper's ungated 0.297–0.467 cluster) while the gated…

## 2026-11-09 — Issue 1177 CLOSED + removed: the dense-lane residues complete — Item 2's owed cells (Bench 956) + Item 1's cross-backend bit-parity G1 EXACT (Bench 964)

Item 2 (the dense-f16 decode GEMV lever) — the verdict-round-1 OWED cells landed 2026-11-08 ([Bench 956](.benchmarks/956_i1177_owed_cells_attribution_ceiling_engagement_instability.md), zed-754da340@amo): the "6×" was a stale-posture artifact (real…

## 2026-11-09 — Issue 1187 CLOSED + removed: the needle-gate mid-run report merge works again — de_nan_vec on the delta fields + mean_delta de_nan_f32, fix `f3385a8`

The Bench-958 smoke's per-arm "merge failed to parse" lines were this pre-existing defect firing: `run_arm` returns rows with `delta_nll`/`mean_delta` still NaN (the run-end fill happens later), serde_json writes NaN as `null`, and the next…

## 2026-11-09 — Issue 1185 CLOSED + removed: the K/V width-census arc complete — capture (T1) + Bonsai census (T2, Bench 957) + the sink-window needle gate (T3, Bench 958: every width-derived ceiling REFUSED 8/8, needle surv 0.000 at the ε-grid medians) + the readout (T4: keep the pin; the width budgets are a census TABLE, not a policy); the percentile-hop disclosure arm shipped with it (tail_support on every read); feat commit `2830499`

## 2026-11-06 — Issues 1168 + 1108 CLOSED + removed: the decode host-sync triage (arc delivered via plan 626) + the Locals/STCON inventory (all tasks done, Track A parked on its consumer trigger)

1168 (decode host-sync lever triage) — T1/T1b probes DONE 11-03 (`tests/issue1168_readback_floor_probe.rs` + riir-ai `issue1168_decode_loop_decomposition.rs`): readback itself 0.17–0.25 ms, the mass is enqueue-front + GPU-serialized read under the…
- 1108 (Locals/STCON distill inventory, Research 014) — T0/T2/T3/T4 DONE (T2 persistence delta folded into `qwen38_prefix_cache.rs`'s serving-lane trigger; T3 riir-refine Research 315 +…

## 2026-11-05 — Issue 1164 CLOSED + removed: the T5 mixed-mode mask PROVEN at model level — Cell D re-cell reads fnv 0/6 (was 6/6 vacuous), anchor intact

The closure bar the fix `a9aeedd` (any → all predicate, 2026-11-04) named: re-run riir-ai bench 1157's Cell D through the same harness (`bench_1156_t6_league_cells`, name-filtered, one process, release, amo QUIET, preflight PROVENANCE quoted, runtime 3902…

## 2026-11-05 — Issues 1170 + 1171 + 1172 CLOSED + removed: the dense-lane prefill campaign's three landed lanes — half-B past the fork (bench 941), tensor-flash attention (942), the GDN-bucket census (943)

## 2026-11-05 — Issue 1150 CLOSED + removed: the Metal dense-qwen3.8 forward arc complete — fork-parity delivered, the league posture is the default, G2 table recorded (Benches i1150 + 938–946)

The arc's stale "IN PROGRESS" status line stopped at the bimodality question; every task was already done.

## 2026-11-05 — Issues 1170 + 1171 + 1172 CLOSED + removed: the dense-lane prefill campaign's three landed lanes — half-B past the fork (bench 941), tensor-flash attention (942), the GDN-bucket census (943)

1170 (dense-lane GEMM engine to MLX-class) — lever 1 LANDED (bench 941, zed-amo-i1170-halfb@amo): the staged-activation half×half matmul2d over f16 twins (`RIIR_QWEN38_DENSE_MM2D_F16ACT`, promote-only then) answered the G2 physics question YES at…
Bench 945's ablation matrix later REFUTED the per-section floor reading (marker-boundary instrumentation cost; free-running small kernels 0.0–0.1 ms/layer) with dated ⚠ rows — the record's census…

## 2026-11-05 — Issue 1176 CLOSED + removed: the league env set promoted to the METAL DEFAULT — bare boot 966 tok/s (was ~7), retention clean 272/272 (Bench 946)

The five-env league posture (`DENSE_MM2D` / `LMHEAD_Q6K` / `DENSE_MM2D_RELAXED` / `DENSE_MM2D_F16ACT` / `ATTN_TENSOR`) flipped DEMOTE-ONLY on macOS+metal_tensor_gemm (exact `=0` each restores the incumbent; promote-only `=1` elsewhere; dependent…
Record: `.benchmarks/946_issue1176_default_posture_promotion.md`.

## 2026-11-05 — Issue 1165 CLOSED + removed: the tau=0.85 envelope-sparse prefill promotion LANDED (Metal/wgpu, >=16K) — P1-P6 all done, riir-ai bench 1158 PASS

Every task was already `[x]` (the Status line was stale — the promotion landed 2026-11-02: P1+P2+P3 `657b9caf` (default-on >=16384, demote-only `RIIR_PREFILL_SPARSE=0` byte-identical, default tau 0.9->0.85, the embedded digest-pinned v2 manifest…

## 2026-11-04 — Issue 1175 CLOSED + removed: the zero-length-binding launcher audit — 2 live sites fixed, the fused-twin offset bug found, 1 cross-repo site fixed in riir-ai

Audit: 1102 `BufferArg::from_raw_parts` sites; exactly 2 literal-zero binds (both `RmsNormQkFusedCubeCL`'s unused slots — safe by accident, the kernel routes by `params[3]` and never length-reads).
Near-miss recorded: the brace surgery initially dropped two `r0 += rc;` loop advances — clippy's `while_immutable_condition` caught both before commit (the compile gate earns its keep).

## 2026-11-04 — Issue 1174 CLOSED + removed: the free-running ablation instrument landed — the wall is GEMM-owned (~61%), the census non-GEMM share was marker-boundary cost (Bench 945)

Instrument (`e59d59d`): `qwen38_ablate.rs` (27 launch-site classes, census-section aligned; all/csv parse, refuse-loud unknowns; 4 unit tests incl. the census-mapping drift pin) + 26 geometry-preserving skip gates in `qwen38_dense_cubecl.rs`…
Claude verdict round 1 REVISE (4 blocks) → all applied + confirmation run (`scan` 55.66 vs 54.41 reproduced; base identical) → round 2 AGREE, `0de2cc2`.

## 2026-11-04 — Issue 1173 CLOSED-NEGATIVE + removed: the fused norm+gating family measured sub-bar — the launch-floor lever REFUTED at e2e (Bench 944); the census's per-section walls are marker-boundary artifacts

Three batched fused kernels (F1 norm_ssm+z_gate, F2 norm+f16-twin, F3 residual+norm, incl. the F3 cross-layer arm) landed BIT-IDENTICAL (G1 `tests/qwen38_fused_norm_gating_g1.rs` 3/3 GPU-vs-GPU bitwise f32+f16+twin-less; e2e greedy walks…
Claude verdict round 1 REVISE → all four revisions applied → round 2 AGREE, closed `c9245db`. Record: `.benchmarks/944_issue1173_fused_norm_gating_ab.md`.

## 2026-11-04 — Issue 1169 CLOSED-NEGATIVE + removed: the weight-delta transport PoC's Phase-0 kill branch FIRED — real checkpoints are dense in byte space, no protocol gets built

T0.2 measured 3/3 real plan-452 checkpoint pairs: flipped-byte 92.7–94.4%, RLE/varint mask payload 1.58–1.60× zstd(full artifact) at pinned levels 3+19 — the mask is LARGER than the whole artifact; 0/3 on the pre-registered ≥2-sparse bar.

## 2026-11-02 — Issue 1166 CLOSED + removed: the tile-geometry residual answered NEGATIVE — the promoted ktile64 is the composed-neighborhood optimum (Bench 936)

The second-generation sweep (`tests/issue1166_tile_geometry_sweep.rs`, `d9f8d9d`/`6941f77`): 1113's winner crossed with the axes 1113 varied (ktile128; 64×256 and 128×128 AT K64; 8sg/2sg; K32 floor) — G1 worst_rel=0.000e0 all 7 configs; G2…
Record: Bench 936 + `i1166_tiles/sweep_run.log`. Session zed-amo-1166-tiles, epoch 1793712000 (claim `f97dcbc`).

## 2026-11-02 — Issue 1146 CLOSED + removed: the 1-box prefill throughput gap — 0.13–0.16× → 0.76×/0.93×/1.00× of llama.cpp (parity at pp32k) in one day-arc of measured, GOAT-gated rungs

Arc (every rung measured before promotion, per-flag discipline): root cause the dist `gpu` row omitted the prefill-lane features (`412c887`, dispatch arithmetic to the digit, Bench 914) → width re-curve 128→512 1.39–1.42× 1-box (919) → tensor…

## 2026-11-02 — Issue 1163 CLOSED + removed: the T4.4 regime capture wrote 0 rows at every posture — the post-warmup setter was a swallowed OnceLock no-op (found STATICALLY; the filed read_one race never ran)

Root cause: the dump runner warms up DISARMED → the first `regime_capture_armed()` seeds `CAPTURE_PATH` (`OnceLock<Option<PathBuf>>`) with None from the unset env → `set_regime_capture_path` fails forever (already initialized, `let _ =` swallowed)…

## 2026-11-01 — Issue 1162 CLOSED + removed: the lone `ternary_gemv` combo failed to compile (4 errors, pre-existing) — an ungated method whose targets + only caller are `ternary_gemm_batched`-gated

Repair `2c694cb`: `prefill_project_pair` gated `ternary_gemm_batched` (the cfg its targets `PrefillSite`/`prefill_project` and its only caller `prefill_tokens_chunk_once` already carry; the module gate in lib.rs stays untouched — gating the whole…

## 2026-11-01 — Issue 1161 CLOSED + removed: the 7 dead-code warnings at the cubecl_runtime-only posture (reflex's laya-riir-cubecl composition) — root cause: the callers' WHOLE MODULE is cfg'd out

`ternary_deltanet_gpu_forward` is gated `all(cubecl_runtime, ternary_gemv)` (lib.rs:696), so at cubecl_runtime-only every call site (REACH marks, dense_pair_wg_size, regime_capture_append) compiles to nothing while the callee modules compile —…

## 2026-10-31 — riir-ai Plan 607 follow-up: the promoted `RIIR_GDN_REC_MR` re-pinned through the formal league harness + the share-model corrected — 0.2714×/0.2792×/0.2732× (pp2048/16k/32k), FNV pins EXACT ×9, +7.7% window question closed (drift), rec share at the league chunk 5.09%/3.35% vs the serving-chunk census's 2.16%

Formal bout on bmo at tuple riir-ai `ded79a301` + this repo `6116c47` + katgpt-rs `2bbaf2640`, fork `73bfe6cc48`, verified-idle, canaries in-band: pp2048 289.69/1067.25, pp16k 254.04/909.87, pp32k 210.42/770.33 — the armed class (D4:…

## 2026-10-31 — Issue 1160 CLOSED + removed: soft-token feedback decode (LIFT/MoI class) — G0 COLLAPSE on Bonsai-2 PQ2_0

Pre-registered G0 fired: pooled median decode top-1 mass 0.976 ≥ 0.9 over 512 greedy Metal decode steps (arith/G1b headline class 0.999; the pilot's top-128 τ=1.5 soft token puts 0.985 of its weight on the argmax) ⇒ `E^T s` ≈ the argmax embedding…

## 2026-10-31 — riir-ai Plan 607 E1 LANDED:  promoted DEFAULT-ON at planes=8 (Metal/CubeCL prefill; the CUDA lane default-on since Bench 896) — riir-ai Plan 607 D4's armed-posture paired-window A/B on bmo at the m5ultra league shapes: +1.24%/+1.37%/+1.20% (pp2048/16k/32k, n=6/arm/shape), 18/18 armed passes above incumbent, manifest FNV birth pins EXACT under the armed kernel; delegated-owner verdict AGREE; env now DEMOTE-ONLY (0/off/false = incumbent byte-exact; garbage fails open to the DEFAULT arm); caveats recorded (e2e exceeds the +0.38% pre-registered ceiling — the A2 census share under-counts; M3-box e2e unmeasured per the box-state binding)

## 2026-10-30 — Issue 1157 CLOSED + removed: regime_gate inline sigmoid delegated to the substrate — bit-preserving, pinned

`crates/riir-infer-gpu/src/regime_gate.rs` `fn sigmoid` is now a thin delegation to `katgpt_core::exact_sigmoid` (the bit-stable two-branch reference form, body-identical — NOT the Cephes `sigmoid`, whose ±40 clamp / ~1.2e-7 drift a gate decision…

## 2026-10-30 — AGENTS.md compaction: the Role section's lane-landing narratives moved here (switches + postures stay in AGENTS.md's lane table)

GDN L8 eager prefill (plan 621): PROMOTED DEFAULT-ON 2026-10-24 — riir-ai Bench 993 +3.22% / Bench 997 +2.76% pp2048, pp4096 +2.62% post-promotion, G1 bytewise; the ±8.4% band clause superseded by measurement. GEMV WG occupancy (riir-ai Issue…
Prework-fused `e2edf61`+`2581fdd` (riir-ai `d25c7c460`), CUDA N/A proof `69e7d8e`.

## 2026-10-29 — Issue 654 promotion e2e EXECUTED + the gate REFUSED: the CUDA-placed head measured, the roll-chain loss priced structural (Bench 931)

The owner-GO'd promotion rung ("654 lgtm", claimed zed-m3-i654-promo) executed on the 4090 primary platform per the pinned posture-B gate — promotion REFUSED, the arm stays opt-in default-off: every replicated cell loses to plain decode (k=2:…

## 2026-10-29 — Bench 929 follow-up: the plan-623 launch-context discriminator RE-TESTED — class refuted, harness spawn-retry landed

The Bench-929 PROVENANCE discriminator ("detached-matrix spawns EHOSTUNREACH 6/6 while foreground connects, root cause not found") was re-tested on demand (zed-m3-idle1029b): the launch-context class is REFUTED as a deterministic posture property —…

## 2026-10-29 — Issue 1155 CLOSED + removed: the exact slot-addressable GDN state PoC — hypothesis CONFIRMED (claim `89b4880`, tests `36c71f6`, addendum `5552964`, hash re-pin `074fc8f`)

The Qwenputer identity PROVED on our kernels (the divagr18/qwenputer distill, Research 018): one-hot keys address one state column through the REAL `gated_deltanet_step_inplace` bit-exactly when payloads are bounded integers in the ±2^24 grid +…

## 2026-10-29 — Issue 1150 follow-up LANDED: the dense-f16 matmul2d prefill arm — the Metal scalar-GEMM wall broken on the dense lane (A/B 50.22× kernel-level, claim `2c6dfaa`+`049d3ce`, this commit)

The Issue-1150 session record's named follow-up (all in-crate CubeCL GEMMs at ~110 GFLOP/s on Metal — the wall the Bonsai league's 0.249× prefill row shares): `gemm_dense_f16_metal_tensor.metal` + `gemm_dense_f16_metal_zero_copy.rs` — the dense…

## 2026-10-29 — Plan 623 Phase 3 COMPLETE: T3.5 scoreboard LANDED + the T3.4 arm wire-refuted and demoted (Bench 929, issue 1153 `ed10f14`+record, issue 1154 `6a1c524`)

The Phase-3 scoreboard on the amo⇄bmo TB wire (zed-m3-i971-housekeeping, foreground-chunked cells, bmo carrying the disclosed mammoth-capture co-tenant): decode row — ours 2-box s1 52.28–52.59 tok/s BEATS llama.cpp-RPC 2-box 48.6 (+7.6%; the…

## 2026-10-29 — Plan 623 Phase 3 T3.3 CLOSED + T3.2's rkey half CLOSED: the MTU ladder is neutral, RDMA WRITE refused-by-silence (Bench 928, T3.2/T3.3 `570ee79`+`5304716`, bench `f9c4803`)

`verbs_write` + `verbs_metal` (feature `rdma_metal`, metal 0.31 — one workspace version, the BOUNDARY.md metal row) + the verbs-module surface they needed: `create_qp_typed`/`create_rc_qp`, `post_rdma_write`/`post_rdma_read` (the WR opcode +…

## 2026-10-29 — Plan 623 Phase 3 T3.4 LANDED: the decode-feed async-finish arm (issue 1151, T3.4 `9f3c0f7`)

> ⚠ 1151 is DOUBLY HELD — this is the SECOND holder (`1151_plan623_t34_gpu_comm_sync`, filed `148f22d` reading the counter's value 1151 instead of value+1 — the counter already stood at 1151 after `559be00` — removed `726cec7`).

## 2026-10-29 — Plan 623 Phase 3 T3.1 LANDED: the verbs FFI lane — first RDMA traffic on the amo⇄bmo TB bridge (Bench 927, T3.1 `226cace`+`16fb64a`, bench `322e843`)

`crates/riir-infer-dist/src/verbs/{ffi,mod}.rs` behind the opt-in `rdma` feature (macOS-only by contract — the `ibv_context_ops` vtable layout is Apple's librdma.dylib header's; rdma-core's evolved vtable is not claimed): the SDK header mirrored…

## 2026-10-28 — Issue 1151 CLOSED + removed: the promoted serving posture has a single home — the `production` aggregate + `PRODUCTION_RUNGS` + the dist posture floor (fix `80ff665`, close `b5acf92`)

> ⚠ 1151 is DOUBLY HELD in this repo — this is the FIRST holder (`1151_production_posture_aggregate_single_home`, filed `559be00`, removed `f6b3b6a`), and it KEEPS the number (first allocation; katgpt-rs `citation_weight.py` awards it 11–5).

## 2026-10-28 — Issue 1129 CLOSED + removed: the cuda_backend CubeCL decode A/B validates the dense-pair default (riir-ai Bench 1014, the 4090 lane)

The remaining scope (the CudaRuntime arm of the DEFAULT-ON dense-pair fusion — the unmeasured-default class; the scored 4090 decode lane is cudarc, whose K2 fuses the pair) measured + closed from the amo idle lane over SSH while amo held zero-cargo…

## 2026-10-28 — Plan 623 T2.5: the boot-probe planner is fully wire-automatic (the probe EXCHANGE + its residue)

The EXCHANGE (zed-amo-i623-exchange, `22eb298`): the head fetches the tail's boot-probe record over the wire and composes `plan_split` live — no operator hand-carries JSON between hosts. Commits: `a260b62`.

## 2026-10-28 — the grid-reselection drafter arm LANDED (katgpt-rs 966/plan-632; the arc closed NEGATIVE on the lane read, the arm stays opt-in)

`lattice_walk_reselect` (feature `grid_reselect`, `c04e3fa`): the keyed-walk body with the pick replaced by the prefix-first scored law `argmax_b [ln softmax(s/T) + λ·ln P(b|a)]` over each slot's own selector grid — re-scored along the re-selected…

## 2026-10-27 — Issues 1145 + 1139 CLOSED + removed: the M5 Ultra decode-gap campaign closes at 1.04× vs llama.cpp (Bench 907: multi-cube norm+rotate PROMOTED DEFAULT-ON, +2.83%)

Issue 1145 (the campaign's last routed rung, filed from the 1139 T4 census): one launch of `dim/hblock` cubes (5 at Bonsai-2's 5120/1024) replaces the mlp4-norm + r4-staging PAIR at each decode norm site — every cube redundantly runs the…

## 2026-10-27 — Plan 623 Phase 4 (TP): T4.1/T4.2 cell built + correct, gate REFUTED by measurement (Bench 906); Issue 1109 CLOSED + removed

First real TP cell over jaccl (`scripts/plan623_mlx_tp2_bench.py`): column/row sharding of the Bonsai-2 pack runtime, both ranks run all 64 layers, `all_sum` after row mats + vocab-split lm_head `all_gather`, greedy lockstep with NO token exchange.

## 2026-10-27 — Issue 1127 CLOSED + removed: the decode-hold escalation ladder — T1–T4 all executed with records; no owner gate remains (verdict, this session)

All four tasks closed with measured records: T1 attention-chain rung opt-in +0.77% (Bench 900); T2 census-negative (Bench 902); T3 measured-negative at the bit-identical boundary (Bench 903); T4 league re-cell EXECUTED (Bench 1008, riir-ai…

## 2026-10-27 — Issue 1133: GDN conv+beta/decay+expand merge rung MEASURED-NULL (Bench 905: G1 exact everywhere, G2 2/4 pairs, pooled ≈0% ± 0.5%) — shipped opt-in, NOT promoted (`a4da7be` + the rung commit)

The last unmerged launch-bound boundary in the armed GDN decode chain: `conv_beta_decay_expand_fused_f32` folds conv1d + the Bench-899 beta/decay+expand pair into ONE launch (48 layers × 1 node ≈ 62 µs/token dispatch predicted ≈ +0.57%).

## 2026-10-26 — Issue 1122: history-fed n-gram drafter probe CLOSED-NEGATIVE (Bench 895: re-roll α 0.063 vs breakeven 0.58 — T1 wiring refused) — file removed

The NgramRL class (draft decode call N from the model's own same-prompt outputs) probed BEFORE wiring per the Issue-665 honest-assessment pattern.

## 2026-10-26 — Issue 1121: StabilityTracker first-ordinal pin CLOSED — landed `c34b954` — file removed

Hardening pin (Issue 1106's `stability.rs`): the first observed stage is now `debug_assert_eq!(ordinal, 0)` — a partial/offset capture feed (e.g. starting at `AfterLayer(30)`) passed both shipped guards (width + strictly-increasing) and reported…

## 2026-10-25 — Issue 1118 Finding 1: BPE merge ranks re-keyed to packed token-id pairs — LANDED (Bench 894: G1 bit-identical, G2 2.03× encode, G4 zero-alloc probes) — `ad7b5a0`+`54a6616`+`ddc7105`+`c5032f6`

The merge loop allocated two heap Strings per adjacent pair per merge iteration (its own comment admitted it, deferring "a future optimization"). Commits: `7b2fed9`, `addd0b4`, `0e9cc4ce`.

## 2026-10-24 — Issue 1112: arm8 whole-prefill CUDA crash on unfolded (pre-rotation) synth shapes CLOSED — root cause + fix + regression GREEN (`0522312` + `441b78f` + `63ab2d2`) — file removed

The crasher was never a kernel: the synth Bonsai-2-style file is UNFOLDED with DENSE a/b, `upload_layer_weights` stores the dense f32 mirrors beside EMPTY dummy `TernaryGroupWeights::new(0, 0)` handles, and the whole-prefill PLAIN lane…

## 2026-10-13 — Issue 042: cubecl #1806 idle-server park fix vendored CLOSED — landed `fa86871` (mirrors: riir-ai `4b86d2003`, riir-refine `f0718269`) — file removed

The idle-queue's "cubecl pin-bump re-gate" lane (queued cycles 38–41, blocked on the 038 sibling's WIP — cleared when their lane landed in full at `4db9e15`). Commits: `6bba5fdf0`, `58e7689`, `0c5ed0fe7`.

## 2026-10-10 — Issue 037: wgpu full-suite device-loss cascade CLOSED — root cause + VRAM admission gate landed — `3564a72` (+ upstream draft `dad3e7c`) — file removed

The "which test kills the device" question was a category error: no single killer test exists — the full `cubecl_runtime` suite needs ~16 GiB contiguous commit and the loss fired at the box's GLOBAL VRAM commit position (trainer 7.6 GiB resident;…

## 2026-10-09 — the elementwise params[0]=n root fix + the vendored metal adapter E0308 — `02e7a65`

Retired katgpt-rs Issue 928's two len_derived stability rows: sigmoid_f32 / silu_f32 bound by an EXPLICIT params[0]=n (the copy_f32_grid2d idiom), never input.len(); the new oversized-binding sentinel test proves [n, n+pad) untouched.] Commits:…

## 2026-10-09 — Issue 036: LittleBit init-only sub-1-bit PTQ CLOSED — NO-GO for the format+kernel lane (Bench 034; T4 closed-by-verdict) — file removed

The paper's unmeasured point (Dual-SVID init-only, no QAT) measured end-to-end on gemma-2-2b-it (the T0 host decision `8d3fd7e`: local PPL bin over existing substrate — `forward_gemma2_f16` + `nll` + SentencePiece; wikitext-2-raw test sha256…

## 2026-10-07 — Issue 035: FA-constrained dLLM decoding POC CLOSED — NOT PROMOTED (G2 FAIL, sequential lane) — `7d90dfd` (+ file removed this commit)

P3 executed on the 4090 box (quiet: desktop-only GPU consumers, 26.6/33.3 GB RAM free; real-vocab arm = gemma-2-2b 256k, `../riir-train/data/gemma-2-2b-it-f16.gguf`). Commits: `f4ffa93`, `7bda765a`.

## 2026-10-06 — Issue 028 T4 S2: the q4 weight arm — the container loads and runs the dual-format pair — (this commit)

`ProjWeights { Ternary(TernaryGroupWeights), Q4K(Vec<BlockQ4K>, rows, cols) }` at the 10 per-layer projection fields; `bitlinear` dispatches the Q4_K arm to fused `gemv_q4_k_row` (rayon across 16-row chunks, bit-stable), GPU hooks refuse q4 LOUD,…

## 2026-10-06 — Issue 028 T4 S1: the Q4_K prefill pack exists — plus the science premise settled — `94a4e7c`

`Ternary-Bonsai-2-27B-Q4_K.pf.gguf`, 14.43 GB, blake3 `0a7a5605fadc37b482c0fddf6c28334244eea818b1716461bddb412f1a28309c`; the science premise: the bonsai is TRAINED TERNARY, so the PQ2_0 wire is exact up to f16 group scales — requant carries only…

## 2026-10-06 — the GPU crate is clippy `-D` clean at every posture — `e993eff`

Pre-existing warnings gone; the rotation quantize pair (`quantize_rotate_q8`/`_permute_rotate_q8` + `*_warp` fields) is test-consumed only — allow gate `not(all(test, feature = "prefill_q8_act"))` (the first `not(any(test, …))` was wrong in exactly…

## 2026-10-06 — Issue 035 P2.6 LANDED: real-vocabulary compile + the row-fold — the honest G2 regime — `ddcaeb0`

Trie-stepped subset construction in `fa_schema.rs` (256k vocab compiles the fn-call grammar in 60s; toy 0.13s, object 1.8s) + one vocab-wide exp row per position in `fa_posterior.rs` (fn-call draw 11.79s → 1.98s at L=256).

## 2026-10-06 — Issue 035 P2.5 LANDED: DFA minimization — the G2 ratio drops ~4.4× — `9e94684`+`672e2b0`

`src/fa_minimize.rs` (UNGATED, 7 tests): trim + block-granularity partition refinement applied ALWAYS inside `fa_schema::compile` (language-preserving by construction); empty-language schemas now fail at COMPILE time (`SchemaError::InvalidSchema`).

## 2026-10-06 — Issue 035 P2 LANDED: the schema front end + the honest overhead table — `1254264`+`5b5c462`

`src/fa_schema.rs` (UNGATED, 12 tests): JSON-schema subset (six types · properties/required · items · enum · anyOf) → Thompson NFA → on-demand subset graph → token `Automaton`; three grammar-soundness laws pinned (fresh ws wrappers,…

## 2026-10-06 — Issue 022 T5.4 CLOSED: the equal-FLOP skip-class gate — the lane wins, honestly — `8bd5c2d`+this commit

Record `.benchmarks/022_t54_skip_arms.md` (instrument `src/bin/twt_skip_amputation.rs` at `a7b080c`): twt 0.8919 > hydra 0.8642 > random floor 0.8437 >> ShortGPT 0.0320 at the equal 3-layer cut — selection disagreement total, ShortGPT's BI greedy…

## 2026-10-06 — Issue 035 P1 LANDED: the `fa_constraint` decode wiring — exact joint x→0 per denoising step — `304876f`+`f4ffa93`

P0's sampler wired into the `gemma2_d2f` denoising loop behind opt-in `fa_constraint` (implies `gemma2_d2f` ⇒ `dllm`): ONE exact joint draw per step; commit axes `RawTop1` / `ConstrainedMarginal` (marginal log rides `SamplerFeatures::marginal_log`,…

## 2026-10-01 — riir-ai Issue 1004 R2 LANDED: the fused GDN prework (conv1d + SiLU + q/k L2-norm + head expansion, ONE dispatch) — `929d31e`

Feature `deltanet_prework_fused` (toggle `set_prefill_prework_fused`): 2 dispatches/layer vs the shipping chain's ~69; stage-isolated 7.29× @2048 / 9.13× @4096; G1 bit-identical (logits FNV `0ec2396fd4627f29` @2048 / `f35280cb95f5d306` @4096).

## 2026-10-01 — Issue 026 CLOSED (hygiene): the DQ phase-matrix instrument landed and ran — every axis INADMISSIBLE at the frozen corpora

Plan 614's instrument (`dq_fakequant` + the `dq_phase_matrix` runner; record `.benchmarks/023_dq_phase_matrix.md`) ran to EXIT0: base arith 0.9583, NIAH pooled 0.9896 — both OUTSIDE the pre-registered 0.25–0.95 window, so T3's damage-ratio…

## 2026-10-01 — Issue 032 DONE: Metal CubeCL prefill computes Hadamard-folded (Bonsai-2) models (`5d0592f`)

Batched twins of all 8 decode rotation sites in the CubeCL prefill body + `GemvBatchedCubeCL::launch_token_grid`; G1 vs folded decode-eager top-1 equal, worst rel err ≤ 1.5e-5; pre-rotation Q2_0 pin `99a0733c45a0e663` @2048 exact; first Bonsai-2 M3…

## 2026-09-30 — reflex Issue 054 Part 2 REFUTED for this lane: the prefix-state handoff lead — laya is ModernBERT (bidirectional), not GDN; the coupling gate landed

The premise named the wrong architecture: laya checkpoints are ModernBERT-large / mmBERT-base (no causal mask; the state also sits after the per-question head span — different RoPE offset per question).

## 2026-09-30 — Issue 013 T2 EXECUTED: the K=V+ λ ladder on gemma-2 — G-A PASS vs a catastrophic baseline; K=V+ not viable standalone; G-D overfit; NIAH build crash (029)

Record `.benchmarks/012_t2_kv_ladder_gate.md` (+ `012_t2_run.log`, table `012_kv_table_residual.bin` sha `3a0f5333d6bafd63…`, reused by T3): f16 6.0907 (== T1, cross-run determinism PASS) vs k-0.00 catastrophic (tax +30,948,056%); k-1.00 λ*=1 G-A…

## 2026-09-30 — Issue 013 T3 EXECUTED: P3 V-cache reconstruction — G1+G3 PASS at every λ; the 50.0% bytes/token law holds; G2 +7.9–8.8% recorded (the promotable P-half)

Chained run rc 0 (waited 399 min for T2, BLAKE3-verified its table artifact).

## 2026-10-05 — Issue 013 T4 scaling half EXECUTED: the naive read-path cost explodes with context (1.08→1.79→3.82×); the pre-registered rule fired HOLD — katgpt-core `fitted_v_reconstruct` stays opt-in

Bench 016 (`.benchmarks/016_t4_g2_scaling_hold.md`, cells `016a`/`016b`, log `016_t4_g2_run.log`; cache-sizing fix `2300457`): 1.079× @129 → 1.789× @1025 → 3.821× @4097 window edge ≫ the ≤1.20 promotion bar → katgpt-rs promotion HELD (`682936a1c`…

## 2026-10-05 — Issue 013 COMPLETE (T4 kernel half + the promotion EXECUTED): both levers landed as one read path, the window-edge bar met — `fitted_v_reconstruct` PROMOTED to katgpt-core default

Bench 017 (`.benchmarks/017_t4_deferred_lever.md`, cells `017a`/`017b`, log `017_t4_deferred_run.log`): the fused deferred-restore attention kernel + the bitwise per-position (sin,cos) table landed as ONE read path (`fe75497`, extended by katgpt-rs…

## 2026-10-05 — Issue 033 COMPLETE: the KV-axis extension arm landed and ran — the KV-store axis is NULL (a4-class KV storage accuracy-free), the activation axis dominates; instrument extended with the KV arm + hardened corpora

Bench 033 (`.benchmarks/033_kv_axis_extension/`, exe at `ad683a6`): the runner gained the KV-STORE axis (`DQ_KV_GRIDS` — every stored K/V row rounded at the CUDA `kv_fill` prefill + CubeCL `forward_attention_layer_gpu` decode sites) +…

## 2026-09-27 — Issue 014 RESOLVED: activation-aware ternary scale fit — SPLIT BY LANE (born-ternary clean negative; dense-parent mechanism transfer)

From katgpt-rs Issue 886 (substrate `0fb2254d9`, katgpt-rs Bench 896).

## 2026-09-27 — Issue 020 RESOLVED: the len_derived CAPACITY finding was the classifier's, not ours — and both fixed temp paths are gone

Finding 1: CAPACITY at `encoder_lane_cubecl.rs` was a classifier false positive, closed in the katgpt-rs instrument (`43c14d754`, the shared `length_from_handle_size_method` rule) — no riir-infer code changed. Commits: `20ea589`, `337da41`.

## 2026-09-26 — Issue 019 RESOLVED: the c0dfa06 Metal barrier REVERTED — A alone was the wobble, and serial dispatches never needed barriers

Necessity conceded on the timing re-check (the "clean ×3 with barriers" triplet was confounded by `2a34bd3` in the working tree); premise refuted on the code: the fork's `begin_compute_pass` never sets `MTLDispatchType` — Metal defaults to SERIAL,…

## 2026-09-26 — Plan 611 DONE: the T7 op-layer unification verdict (Bench 006) — riir-reflex Issue 008 closed

One portable CubeCL `Backend` over this repo's op layer (S1–S4), A/B'd against the hand lanes (S5; rules pre-registered at `fac0dfd`): CubeCL 5.1–8.4× slower than Metal, 0/12 wins (Bench 006, results `ac85c8e`) — the hand Metal lane stays the macOS…

## 2026-09-26 — Issue 018 CLOSED: the Cubecl-posture drift wobble was a softmax write-after-read race (fix `2a34bd3`)

Both CubeCL softmax kernels (`softmax_f32`, `softmax_rows_inplace_f32`) read the max from smem slot 0 then wrote the sum over it with NO barrier; one `sync_cube()` after the read (+ chunked-launch fix: rows past `MAX_WG_X` re-normalized row 0 — the…

## 2026-09-26 — the riir-ai carve docs adopted into this repo (Issues 998 + 1003, Plan 610, Proposal 041, Benches 870 + 871, doc 002)

Moved home with numbers verbatim (every "riir-ai Issue 998 / Plan 610 / Proposal 041" citation resolves to the same document): `.issues/998_riir_infer_repo_promotion.md` + `.issues/1003_riir_infer_carve_remains_4090.md` (OPEN),…

## 2026-09-25 — Issue 001 CLOSED: EXL3 (trellis-coded) weight format — reader complete, fused-GEMV lane closed at this tier

Full record (§1–§17 numbers unchanged) in `.docs/001_exl3_trellis_format_support.md`.

## 2026-09-25 — T10 rung 2 (Metal): the attn_rope hoist pre-pass — default-off, promotion probe pending

`attn_rope` derives Q/K rope ONCE per layer into packed `[2, seq, d]` device scratch (`5ef7442`); opt-in `LAYA_METAL_ROPE_HOIST=1`, the in-kernel rope arm stays default and bit-identical; promotion via quiet-box position-balanced A/B (instrument…

## 2026-09-25 — two silent MiniCPM5 (llama-arch GGUF) defects, found bringing it up as Issue 011's long-context fixture

RoPE pairing `0b26b9a`: llama.cpp stores llama Q/K rows interleaved; this crate's rotate-half RoPE never un-permuted — `rope::unpermute_interleaved_rows` in `load_llama_weights_gguf` (ppl 259.93 → 69.0547 == HF fp32; gemma2/qwen2 are NEOX,…

## 2026-09-25 — Issue 010 CLOSED (REFUTED): Gemma-2 has no QK-norm; the 288-tensor fixture is upstream-faithful

The premise was false: upstream `Gemma2Attention` defines no `q_norm`/`k_norm` — it bounds scores with `attn_logit_softcapping` (tanh, cap 50), already applied here (`attention_head_softcap`); per-head QK-norm arrived in Gemma-3. 288 = 11…

## 2026-09-25 — Issue 009: software-pipelined narrow staging CLOSED — NEGATIVE at the gate, and the probe's tiny-op floor exposed

`sgemm_narrow_pipe` built, measured, reverted: gate NO-GO (probe −1.5%; forward-level paired env-flip −0.8..−1.6%, reproducible 3/3, under the ≥3% bar; nvcc SINKS register loads — the `asm volatile("" ::: "memory")` fence is load-bearing).

## 2026-09-25 — Issue 008: the narrow reg4 rung CLOSED — NEGATIVE, the narrow zone is TLP-bound, not bandwidth-bound

`sgemm_narrow_reg4` (4×4 fragments, 32×16 warp tile → 128 threads): every true narrow-served row regressed +41..+177% (`sgemm_shape_timing`, the `LAYA_CUDA_REG4` axis; the wide/xwide rows re-measured the 007 rung at −2.6..−20% both runs — the…

## 2026-09-25 — Issue 007: the register-blocking sgemm rung CLOSED — 4×4 fragments, −9..−21 % kernel on every wide/xwide shape

`sgemm_wide_reg4` + `sgemm_xwide_reg4` (16 accumulators, 2 B smem/FMA vs 3, ceiling 50%; same grids so block-fit cliffs carry over; k-ascending per-output accumulation).

## 2026-09-25 — Issue 006: the float4 sgemm rung CLOSED — every instance's B loads collapsed, −7..−17 % on every suite

The packed zone's problem was LOAD-ISSUE THROUGHPUT (12-16.5 TF/s = 15-20% of peak; 6 smem loads per 8 FMAs with the four B loads contiguous).

## 2026-09-25 — Issue 005: CUDA graphs CLOSED — NEGATIVE, the lane is GPU-bound (submit fully hidden)

Instrument ships (`LAYA_CUDA_STATS=1`, zero cost unset): `gpu == wall ±0.3%` on every row of every checkpoint — the whole CPU submit path (launches ~15 µs/call, uploads, ~0.2 ms allocs) executes inside the GPU window; a graph replay removes work…

## 2026-09-25 — Issue 004: the sgemm tile ladder CLOSED — block-fit floors, the narrow single-question win

Three instances (`sgemm_narrow` 32×64×64, `sgemm_wide`, `sgemm_xwide` 64×128×32) picked by BLOCK-FIT on the SM count — the M3 `m < 256` rule does NOT transfer to the 128-SM 4090 (measured cliff: narrow −15.7% at n=2048 exactly 128 blocks, +46% at…

## 2026-09-25 — Issue 003 CLOSED: CUDA flash attention — the packed-path zeros defect fixed + the fused rung

v1's trait-default attention sliced host memory at non-zero offsets → `(ptr,len)` chain MISS → stale-zeros upload (typed_decisions 0.7445→0.2690; the evidence was the published bench, reflex `.benchmarks/026_4090windows_cuda` vs…

## 2026-09-25 — CalibrationTables promoted substrate-side (883 P0 Kimi fixture rider)

`katgpt_core::fitted_anchor_table::LayeredVkCalibration` (+ `VkLayerTables`) is now the ONE builder for both 883 P0 fixtures — this repo's gemma-2 dashboard and katgpt-rs's new Kimi-K3 dashboard (katgpt-rs Bench 889: ρ(V)≈ρ(K)≈ρ(V−K) per MLA layer,…

## 2026-09-24 — Issue 002 CLOSED: the CUDA backend for the laya lane (the 4090 bench row, 17–60× the CPU posture)

Landed `9b52cb1`/`99f156e`→`e99d767`: `laya-riir-cuda` — cudarc 0.19 (`driver`+`nvrtc`, `cuda-13030`+`fallback-dynamic-loading`, target-scoped `not(macos)`), CUDA C → PTX at construction (NVRTC, sm_89); the Metal architecture ported verbatim…

## 2026-09-23 — crates.io publication: keep `publish = false` until the vendor patches upstream (owner-gates menu v2 row 2)

HARD blocker: both `vendor/` forks are load-bearing via `[patch.crates-io]` (`cubecl-runtime` — the #1359 drop-queue fix; `wgpu-hal` — the VRAM accessors) and a `[patch.crates-io]` section does not survive publication.

## 2026-09-25 — Issue 020 T6 CLOSED NEGATIVE: the encoder's host side is 1–1.6% of forward wall (measured before building)

Instrument `crates/riir-infer-laya/tests/metal_host_gpu_split.rs` (`#[ignore]`, `required-features = ["laya-riir-metal"]`, measurement-only) splits `Encoder::forward_packed` into `enq` (the whole host side) vs `sync` (`download_into`): seq188…

## 2026-09-25 — the narrow sgemm's shape is the measured local optimum (T7 occupancy axis refuted, both arms)

Two challengers behind a temporary `LAYA_METAL_SGEMM_VAR` flag (from the consumer's `sgemm_shape_timing` probe, reflex `ebe667e`): bk32 lost 17–33%, bn32 15–45% — the barrier cost beats the 2–3× co-residency gain; at BK 64 a 2-TG fit breaks the…

## 2026-09-25 — the sgemm MMA-roofline probe: the narrow instance is staging-bandwidth-bound (reflex Issue 020 T7 follow-up)

`crates/riir-infer-laya/examples/sgemm_roofline.rs` (measurement-only, `[[example]]` required-features row per the T1.1e law): the shipped narrow kernel verbatim vs an MMA-only twin (staged once, no re-staging, position-balanced).

## 2026-09-25 — f16-B staging REFUTED at kernel level (the roofline probe's own follow-up arm)

The `sgemm_hb` arm (`device const half*` B, RNE `f32_to_f16` seed): flat ±2% on every cell — B (12.6 MB f32) FITS L2 (~32 MB), so the binding cost is the L1/threadgroup-issue path, which halving bytes does not relieve; the f16-B backend rung is…

## 2026-09-27 — Issue 021 CLOSED: the cuda CLS-row corruption — a chain-cache prefix-match

## alias, not a kernel race (the fused-GLU temp's slot vs the hidden that reused its address)

Fixed at the root: `chain_buf`/`chain_slot_for` now EVICT same-pointer different-length entries on bind; plus `download_into`'s `memcpy_dtoh` is `cuMemcpyDtoHAsync` (stream-ordered but ASYNC) — a trailing sync now guards the host read.

## 2026-09-27 — Issue 011 CLOSED: `row_logit_floor` model-bound G1 complete — needle@64K PASS at every arm

T3c (MiniCPM5-1B at 64K real dilution, log `/tmp/ri011run/t6_minicpm64k.log`): PASS at every arm b8/b6/b6s0/b4 — 3/3 seq-exact, 0.00% top-1 flips over 12 scored tokens, m_Y preserved within 0.0007 (same top head L15H7), base ppl 1.0362.

## 2026-09-28 — Issue 017 (gpu_transpose dead module) + Issue 023 (fence F2 self-alias FP): both closed

017: `gpu_transpose.rs` + `src/kernels/transpose.wgsl` deleted (zero callers then known), `transpose_cubecl.rs` (Issue 572) covers the reachable use, BOUNDARY.md repointed, the riir-ai re-export dropped (`6c6bf169b`).

## 2026-09-28 — Issue 025 (owner-gate pickup) closed: D7/D8 executed, D9/D10 recorded

D7: gpu_transpose deleted + BOUNDARY.md repointed (record above).

## 2026-09-29 — Issue 022 Phase 3 complete (audition + zero-training surrogate); Issue 024 closed measured-N/A both mechanisms

022 P3 (`27c9f86`): `src/twt/audition.rs` (mean + LaCo RDSC merge operators, the per-channel α/β branch-correction fit, BLAKE3-pinned selection) + `examples/twt_laya_audition.rs`; the apply path proven BIT-IDENTICAL against the parent forward every…

## 2026-09-29 — Issue 022 Phase 4 LANDED (re-ternarization arms + κ budget + collapsed-GGUF writer)

`baeb686` behind `twt_collapse`: `src/twt/ternarize.rs` (three deterministic arms; PRE-REGISTERED budget κ = 2.0, τ_code = 1; arm B = integer CODE vote, arm C divides by the f16-ROUNDED scale and is BIT-EXACT on ternary input) +…

## 2026-09-28 — Issue 015 audio PoC DEFERRED (owner: until M5 Ultra) + 023's missed hunk landed

Issue 015 stays OPEN, T1–T6 deferred (`- [-]`), the turnkey recon recorded in-issue (exact bundle `silero-vad-unified-256ms-v6.2.1.mlmodelc`, the wire contract from FluidAudio's `VadManager` @ `20d4f0bd`; the audio lane bypasses the laya…

## 2026-09-29 — Issue 022 T5.0 LANDED: the passthrough-collapsed checkpoint + the first real GOAT numbers (coarse grid FAIL; fine end measured)

Loader prerequisites fail-closed (`318b9fa`/`ceb96c3`): the writer REFUSES a qwen35 collapse without `twt.layer_types` (U8 `DeltaNetLayerType`) and refuses a stale `qwen35.nextn_predict_layers`; the loader…

## 2026-09-29 — Issue 022 T5.0 COMPLETE: the agreement cliff mapped — 4.7% depth cut PASSES the GOAT bar, quality parity holds to 11%

Bench `.benchmarks/022_t5_collapsed_goat_agreement.md`: ε=0.01 (61/64 blocks, 4.7% cut) agreement 0.9486 — the FIRST pass of the pre-registered ≥0.9 bar; ε=0.015 → 0.8955; ε=0.02 → 0.5247; ε=0.03 → 0.0301; the grid points all FAIL.

## 2026-09-29 — Issue 022 T5.1 lane (1) COMPLETE: gemma-2 f16 control — clean negative at every real depth cut; the fine-end bracket is structurally empty

Instrument `0e0436c` (`PostLayerHook` capture seam on `forward_gemma2_f16_tapped`; `examples/twt_gemma2_profile` behind `twt_gemma2`; arch arms in `twt_collapse_emit` + `twt_goat_agreement`), verdict `55fa831`; bench…

## 2026-09-29 — two Windows batch traps hit by the T2/T3/T5.1 schtask runners (recorded; the deleted wait-loop script's durable note)

(1) A `Start-Process`-launched `.cmd` inherits the MSYS PATH — `tasklist | find` resolves `/usr/bin/find` and the wait-loop wedges forever; the schtask launchers are immune (clean system env → `C:\Windows\System32\find.exe`).

## 2026-09-29 — Research 004: Disaggregated Quantization distilled (arXiv:26.26333) — three issues filed, riir-train Plan 430 routed

Distill of arXiv:2609.26333 (DQ/QADD), deepening the riir-clippy arxiv-walk-217 row: Issues 026 (phase-isolated quant sensitivity bench), 027 (T0 encoder-only asymmetric Q2_0 + Lloyd-Max grids), 028 (dual-PTQ resident disaggregated serving) filed;…

## 2026-10-01 — Plan 614 LANDED: the DQ phase matrix ran to EXIT0; every axis INADMISSIBLE at the frozen corpora; the instrument (and its defect chain) is the deliverable

v2 `23bbff5`+`3cf9ae9`, EXIT0 (log `F:/wt/dq614-matrix2.log`, report `F:/wt/dq614-matrix2/dq_phase_matrix.md`, record `.benchmarks/023_dq_phase_matrix.md`, `.highwater` 15→23): all four axes INADMISSIBLE (base arith 0.9583 — the `a07fffd`…

## 2026-10-01 — Issue 027 CLOSED measured-negative + removed: the offline LUT grid lane (Plan 615) — weight-space wins were real, the 2-bit class is function-destroying on dense artifacts

`2cb807d`: T0's asymmetric encoder (`quantize_row_q2_0_asymmetric`) +4.9 dB/family and Q2_0A's Lloyd-Max grids +0.5–1.2 dB/family — but MiniCPM5-1B ppl 6.8e5–7.0e6 vs base 49.8 at EVERY reachable granularity; the pre-registered class gate fired.

## 2026-10-01 — Issues 998 + 1004 CLOSED (hygiene): the D4 re-narrowing dissolved under the ratified no-migration architecture; the corpus-follows triggers resolved negative

998: the D4 re-narrowing is resolved-dissolved — P3/T7 landed as the ENCODER-lane unification under its pre-registered NO-DELETION verdict and D10 (owner-gate, riir-ai 1016) ratified the training families stay riir-gpu-side BY DESIGN; every…

## 2026-10-05 — Issue 031 CLOSED measured-non-repro + removed: the dq614 FATAL teardown hang did not reproduce across 6 arms; the A/B instrument is landed as durable

Instrument: `crates/riir-infer-gpu/src/bin/dq614_teardown_repro.rs` (`required-features = ["ternary_gemv_cuda_raw"]`, whole-file `#![cfg]`, dev-profile refusal) with arms `--exit plain|graceful|hard` × `--sticky` × `--alloc-mb` × `--iters` ×…

## 2026-10-10 — Issue 040 CLOSED landed + removed: the weight-histogram MDL description-length audit (GGUF lane); the EXL3 rows ride the loader lane

`483f2ec`: `quant::desc_len` (feature `desc_len`) + the `desc_len_audit` report bin — per-tensor entropy / floor / slack sorted by HONEST slack, with the two-part honesty law (`N·H(p)` prices the weight VALUES only; the codebook + block-format…

## 2026-10-11 — Issue 1003 CLOSED (owner-gate record superseded): the D10 disposition stands — the 69 training families stay riir-gpu-side BY DESIGN; the live homes are the riir-ai BOUNDARY.md D4 row + riir-ai HISTORY:360

This closure SUPERSEDES the 2026-10-01 sentence in the Issue-998 closure row ("Issue 1003 stays OPEN deliberately") — that sentence predates the owner's 2026-10-05 rule ("rm owner-gate issues; ask Claude to judge; defer→HISTORY+close", riir-ai…

## 2026-10-11 — Issue 028 CLOSED (PoC gate fired NULL, container shelved): the dual-PTQ disaggregated serving record; T5 stays deferred with its trigger

T1–T3 landed `09d0dd5`: the `DisaggregatedTernaryWeights` container (`load_pair` / `.pf` one-file / `from_single`), the ownership-preserving in-process `PhaseHandoff`, the escape-set law (`ssm_a`/`ssm_dt.bias`/`ssm_alpha`/`ssm_beta` bit-shared…

## 2026-10-11 — katgpt-rs Plan 622 Phase 7 engine lane LANDED (doc-sync row): the scale-invariant attention vehicle on the packed Bonsai ternary decode path; GPU legs open, GPU-window-gated

Landed `d1b9bd5` (session katopz-m3-622-continue) + follow-ups `71a0845` (loop_probe stale layer_idx repair) / `47f8f6f` (quiet the posture-dependent unused layer_idx warning) / `9f3b27b` (the harness compiles at its OWN required-features posture —…

## 2026-10-13 — Issue 041 CLOSED (T1–T5 all landed): the prefix-cache snapshot submit burst — 96 submits → 2 launches per direction, the serving-lane TTFT lane

Landed `971b842` (T1+T2: the pointer-table copy path — module-local `TableCopyEngine` in `qwen38_prefix_cache.rs`, dual device pointer tables (live-state freshness-checked via a host address compare + per-entry tables), ONE `prefix_table_copy`…

## 2026-10-13 — Issue 1005 CLOSED (T1–T8 all landed; defers carry their triggers): the eDLM/Drex inference lane — GGUF arch, block-causal mask, pointer head, marker encode, real-artifact parity, GPU forward, KV reuse, CUDA graphs

Phase 1–3 complete across four sessions: T1–T3 (the `edlm` GGUF arch + segment block-causal mask + row-form fallback), T4–T6 (marker encode/pack + the pointer head + T6 parity PASSED on the real `drex-dlm-Q8_0.gguf` — 87 tokens EXACT vs their…

## 2026-10-13 — Issue 039 CLOSED measured-non-repro + removed: the wgpu `--lib` device-loss tail did NOT reproduce at HEAD on a clean exclusive box (green ×2 parallel + ×1 serial); the CUDA-posture leg surfaced and fixed a posture-biased TEST instead

The free window opened (verified idle: 5% util, 376 MiB, no compute apps) and the full recipe ran from a fresh isolated worktree at the then-tip `fbd6e6c` (`E:\git\wt039infer`, isolated `CARGO_TARGET_DIR`): wgpu posture (parallel) 258/0 in 520.27s;…

## 2026-10-22 — Issue 1107 CLOSED negative-audit + removed: NO riir-infer path right-pads rows into a shared recurrent (GDN) prefill — the TokenGate pads-to-front law has nothing to repair here; the one multi-sequence surface (laya `forward_packed`) is varlen-packed by construction, and the riir-ai HLA note does not fire either

Audit per the issue's task 3 (a negative result is a valid close; not left open as a maybe).

## 2026-10-23 — Issue 1111 CLOSED + removed: `forward_qwen_deltanet_ternary_hidden` returns the head basis (`R·h` on a Hadamard-folded file) — KEPT and documented, width fixed, pinned on the synthetic folded fixture

Filed from riir-train Plan 461 T2.0 (P3 measured the returned vector = the FORWARD-ROTATED final-norm state on `Ternary-Bonsai-2-27B-PQ2_0.gguf`; the doc claimed the primal state and D = 12288). Commits: `4ede8e7b4`.

## 2026-10-25 — Issue 1113 CLOSED + removed: the mma `kv_f16_to_f32` +112 re-bias — fix + both pins EXECUTED on the 4090 (the compile-in-context window the M3 could not reach)

The one-line re-bias (`(exp + 112u) << 23`) and the two device-free pins landed 2026-10-24 (zed-m3-docsync-956-close) from the M3, where the module compiles to nothing (`#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]`);…

## 2026-10-25 — Issue 1114 CLOSED + removed: the Issue-994 KV guard default is backend-keyed (Metal measured clean to 128K)

The single-buffer KV guard's 208 MiB default is the 4090/`wgpu<spirv>` bisect (riir-ai Issue 994).

## 2026-10-25 — Issue 1110 CLOSED + removed: the β-reopen probe — ROW DIES AT PROBE COST (Bench 890, renumbered from a colliding 888 — see the record's numbering note): the only real gemma2 checkpoint is a plain IT model, the d2f decode is a structural 1-step `<eos>` collapse, the drift census has zero substrate

T2 executed on the 4090 (CUDA posture `gemma2_d2f,cuda_backend`, detached runs, GPU 44 °C / 5 % util, no compute consumers). Commits: `b2fe307`.

## 2026-10-26 — Issue 1119 CLOSED + removed: the zero-copy cache-split handle gap — fix `7b2fed9`, acceptance = the i1122 gate1 cell re-run

The riir-ai Issue 1122 gate1 cell (`gate1_site_isolated_tax`) ran bit-identical simdgroup code with 0 site-timing rows and n=0 site dispatches — the G1-instrument illusion class. Commits: `7b2fed9`.

## 2026-10-25 — Issue 1115 CLOSED + removed: the GEMV occupancy wg rule default-on EVERYWHERE (the 4090 CudaRuntime A/B measured the platform split away)

Bench 887: prefill-tail lm_head A/B on the 4090 CudaRuntime — G1 FNV-identical ×6+6 rounds (pp512 + pp4096, Bonsai-2 vocab 248320 → the 128-wg bucket), reach exact (+1/±0 across 12/12 rounds via the counter), G3 1.0013×/1.0000× sub-noise → per the…

## 2026-10-26 — Issue 015 CLOSED + removed: the silero-vad audio lane PoC — T6 verdict finalized (quiet-ish-box latency re-run, replicated ×2)

The PoC itself LANDED 2026-10-23 (T0–T3: `vad-ane` feature on `riir-infer-audio`, digest-walled loads both postures via `riir-infer-ane`'s `load_model_precompiled` + `predict_f32_multi`, 5-test gate suite green, the ANE finding — all-CPU placement…

## 2026-10-26 — Issue 1123 CLOSED + removed: the issue028 dual-format q4-prefill gate red on develop — the TEST was stale, not the loader (the TernaryQ2 promotion outran the battery)

Filed 2026-10-26 from the plan-623 Phase 1 validation sweep: `dual_format_q4_prefill_pair_loads_and_runs` tripped `matches!(dec.layers[0].in_proj_qkv, ProjWeights::Ternary(_))` at pristine `7a01f05` (filer's detached-worktree run verified it was…

## 2026-10-26 — Issue 1125 CLOSED negative-already-shipped + removed: the Bench-1004 fused-quantize rung — the #395 mechanism IS the shipped K1–K5 posture; the census falsifier discharges it dynamically (0 standalone quantize launches on the 4090)

Filed from riir-ai Bench 1004 (the 0.9730× decode RED, first sub-parity decode cell of the scored era; the opponent's +3.84% jump rode prism b10826's #395/#401/#402 FWHT/q8_1 fusion quartet). Commits: `a2ebb37`, `2e3889e`, `1320dda`.

## 2026-10-26 — Issue 1126 CLOSED measured-negative + removed: the GDN core fusion rung (Bench 898 −3.5%/−2.1%, G1 exact everywhere, opt-in `RIIR_GDN_CORE_FUSED`) and its named 4→3 follow-up (Bench 899 direction-positive 3/3 pairs, opt-in `RIIR_GDN_BETA_EXPAND_FUSED` — NOT promoted, league re-cell owner-gated)

The #398 conv-chain twin implemented as `recurrence_f32_fused_expand_hd{64,128,256}` — ONE launch replacing beta_decay + expand_and_l2_normalize + recurrence_fused, the Issue-742 body shared verbatim via…

## 2026-10-26 — Issue 1127 T1 LANDED (Bench 900): the attention-chain fusion rung — 5→1 launches, G1 bit-identical incl. the graph lane, G2 4/5 paired windows positive (armed median +0.77%), opt-in `RIIR_ATTN_CHAIN_FUSED` — + Issue 1131 filed: the GDN rotation FWHT geometry rung (the census rows outside T3's family)

The T1 rung (`attn_chain_fused_f32` + the Issue-618 devpos twin for the graph-capture lane, `8d51f21`+`1d0291d`) merges split_qg + q/k-norm + RoPE + kv-append into ONE launch per attention layer — every body verbatim, ordering confined to…

## 2026-10-28 — Issue 1147 CLOSED + removed: the T2.4 kernel micro-batching rung — fused-batch v0 LANDED (`03f0fe6`, Bench 912) then DEMOTED same-day on the 2-box wire refutation (Bench 913: armed 46.9–52.6 vs incumbent 99.2–108.5 aggregate decode window, −52% — the BatchN wave forfeits the head⇄tail GPU overlap that IS the 2.37× bubble fill)

`pair_decode` ships default-OFF (`RIIR_DIST_PAIR=1` arms it for loopback rigs only, where the +39% was real and stands).

## 2026-10-28 — Issue 1130 CLOSED G2-FAIL + removed: the Metal concat-epilogue split rung (folded GDN qkv|z Split2 into the ternary concat GEMV epilogue)

Rung `b635a43` (`gemv_ternary_plane_rowtiled8_f16scale_split` + `GemvTernaryCubeCL::launch_split`); G1 to_bits EXACT 13/13 on amo + m3 (`9f1b2ba`). Commits: `445cc4e5a`, `760265d`.

## 2026-10-28 — Issue 1131 CLOSED + removed: the T6 GDN rotation-FWHT geometry rung (CUDA) re-priced sub-bar, re-pin adjudicated NO-GO

Filed `86e419d` (Bench 902 rows `gdn_input_rotabq` + `gdn_out_norm_gate_permute_rotq`, 564 µs/token). Commits: `8d204ba`, `194b952`.

## 2026-10-28 — Issue 1132 CENSUS COMPLETE + removed: the Metal per-dispatch floor census (whole-graph launch attribution on the folded decode)

Instrument `3d95ff9`: `DECODE_STAGE_MASK` 11→22 bits (per-launch-site refinement classes + the previously-ungated decode tail; mask=ALL bit-identical) + riir-ai `b864dc936` Phase E — the census rides the stage-instrument plumbing, no xctrace.

## 2026-10-28 — Issue 1133 CLOSED measured-null + removed: GDN conv+beta/decay+expand merge rung (row above, 2026-10-27)

Rung `0eaebad`, record Bench 905 (`.benchmarks/905_i1133_conv_merge_ab.md`): G1 exact everywhere, G2 2/4 pairs, pooled ≈0% ± 0.5%; ships opt-in `RIIR_GDN_CONV_MERGE=1`, default OFF. Commits: `537ca18`.

## 2026-10-28 — Issue 1134 CLOSED G2-FAIL + removed: the norm-pair epilogue fold rung (input_norm + mid_norm)

Donated kernel `ResidualAddRmsNormRotateCubeCL` (`cbb5bf1`; G1 to_bits 3/3 + REACH PASS) is an e2e LOSS in 7/7 A/B runs (riir-ai `bench_1137_normrot_e2e_ab`): −2.96/−2.23 … −8.90/−9.48%. Commits: `b02f379`, `4aed461`, `f44c740`, `ffb07bf`.

## 2026-10-28 — Issue 1135 CLOSED ceiling-gate NULL + removed: the attention proj+decode launch-cluster rung

Three verified-idle interleaved windows on amo (riir-ai `bench_1138_attn_proj_decode_strip_ceiling` + raw log `.benchmarks/1138_issue1135_attn_cluster_strip_ceiling_amo.raw.log`): proj 32 la/tok × 13.4-20.5 µs (pool 0.43-0.66 ms/tok); the only…

## 2026-10-28 — Issue 1136 CLOSED + removed: the gdn_out_gemv rung — ceiling real, G1 structurally dead; GDN chain launch budget CLOSED BY MEASUREMENT

Ceiling (riir-ai `bench_1139_gdn_outproj_strip_ceiling`, raw log `.benchmarks/1139_issue1136_gdn_outproj_strip_ceiling_amo.raw.log`): +0.524/+0.592 ms/tok (+2.16/+2.46%) @ 48 la/tok. Commits: `afc1f43`.

## 2026-10-28 — Issue 1137 CLOSED NULL + removed: the FFN decode-GEMV ALU-chain rung (and its hand-MSL lane i1138, Bench 1149)

Fork mapping study (`0cc47fa`: `kernel_mul_mv_tq2_0_f32`, PR-26980 algebra) found its in-tree twin `gemv_ternary_fma_cubecl` (Plan 563 / Bench 847, `RIIR_GEMV_FMA` default-OFF); riir-ai `bench_1141_fma_aspect_probe` on M5 Ultra: FMA loses ~3× on…

## 2026-11-02 — Issue 1152 CLOSED + removed: verbs_metal fw gate + the amo RTR EINVAL — the MTLBuffer leg measured CLOSED on macOS 27.2 (`ebe0b11`+`429e085`)

The T3.2 MTLBuffer leg (Plan 623) was code-complete since `570ee79` but gated twice: amo's Application Firewall silently dropped TCP SYNs to unsigned listeners (no GUI session to accept the prompt), and an amo-side provider regression EINVAL'd…

## 2026-10-31 — Issue 1159 CLOSED + removed: non-aligned prefill chunk slow path — the chunked conv1d's p % 64 gate (`6a889df`)

Located by the 1146 stage census at one wide frame (tensor-zerocopy, incumbent prework): deltanet Δ 7370 ms at p=3000 vs 3524 at p=4096; projections linear in p.

## 2026-10-31 — Issue 1158 CLOSED + removed: mask-input drafter refinement audit (JetSpec++ pass-1 collapse class)

Inventory of every `mask_token_id` reader, two classes, never pooled.
Commits: riir-infer `1f85c99`, riir-ai `e6a2cd1e0`, riir-train `bcd9e30e`.

## 2026-11-02 — Issue 1156 CLOSED + removed: the sparse-prefill league lane — T1–T6 all DONE, τ=0.85 promoted-by-verdict (bench 1157; promotion lane = issue 1165)

Full arc: T2 block-sparse arm (τ=1.0 bit-identity contract, riir-ai bench 1151); T3 the ΩMSR per-family sweep — blanket promotion REFUSED on the mean scorer (riir-ai bench 1152), T3-v2 the envelope scorer re-open CONFIRMED — 7/7 families floored (riir-ai bench 1153,…

## 2026-11-05 — Plan 485 P2 landed in riir-train: fixed-workspace `_into` dispatch variants (`f7b0e2d`) + the pre-existing gate red fixed (`5142561`)

P2 (`f7b0e2d`): nine `GpuGemmaCubeCL` dispatchers gained `_into` twins that launch the SAME kernel into a caller-owned output handle — gemv_tiled, gemm, add, gemv_batched_backward (the backward stretch's kernel), geglu, rmsnorm_batched,…

## 2026-11-11 — Issue 1204 CLOSED + removed: the T3 `--resume` paths decoded from a FRESH cache at the cursor (the documented state-rebuild replay loop was missing) — resumed rows were silently corrupt (`be7fa79a`)

T3 (`5f187da7`) promised the replay in its own comments; the loops were never written — both arms resumed from `cursor` with zeroed KV/GDN/flashmemory state, so every resumed row decoded as if the context were empty (the loader's digest pins…

## 2026-11-14 — Issue 1214 T1c LANDED END-TO-END: the int_ref lane ran its first REAL artifact — G3 PASSES (int8 ΔPPL +0.067 vs bf16), G1(a)/(b) green on the real model (`ea1eb27` + `6494992` + `5d2abb2`)

The DetLLM port (decision-content-only, upstream @ `9c3f1c9c`, NO LICENSE) reached its first end-to-end receipts: `scripts/i1214_prepare.py` calibrated Qwen3-0.6B on amo (transformers 4.57.6/datasets 4.8.5/hub 0.36.2 pinned in `.venv` — the v5-era…
Full record: `.benchmarks/1213_i1214_t1c_receipt_g3_ppl_cell.md`.

## 2026-11-12 — Issue 1206 T2b LANDED: the real-activation cell sealed G1 PASS, +26.75pp (`e46a310`)

The katgpt-rs issue-988 grafts T2b cell executes HERE per its host rule (riir-infer path-deps katgpt-core).
CLOSED + removed 2026-11-16 (zed-lens999amo@amo): the lane completed end-to-end after this row was written — T4 folded to katgpt-rs 988 (GOAT `bench_988_grafts_goat` G1/G2/G3(a)/G4 PASS, G3(b)…

## 2026-11-12 — Issue 1212 CLOSED — the cubecl-opt GVN panic storm adjudicated: pin stands, no backportable fix (upstream Pliron rewrite #1402 is the fix), re-opens named

The riir-train Issue 687 finding 1 disposition (issue file removed at close; verdict recorded here): 2,996 compile-worker panics at `cubecl-opt-0.11.0-pre.2/src/gvn/convert.rs:21:39` (`leaders[val]` — the GVN value→leader map missing an operand…
Watch-signature (every lane): `gvn/convert.rs:21:39: no entry found for key` in compile-worker output = this defect.

## 2026-11-13 — Issue 1213 FOUND+FIXED: the FM_MAX_SEL raise left the selection row stride at 128 — the 128K Metal ρ arms ran a collided cross-head selector (VOID; fix `5425494e` + `19c12a3c`)

Found by the issue 1191 T4 trio's sel-frac anomaly (ρ0.15(M) recorded 0.0504 where the bmo CPU trio recorded 0.1488): `66782122` (the 1200 capacity raise, 128→1024) moved the const, the envelope, and the k clamp, but NOT the selection row's stride…
Fix: the four literals → FM_MAX_SEL with lockstep comments + docs; regression lock `fm_budget_metal_row_stride_regression` (n_blocks 1000, ρ0.15, count 150 — fails pre-fix at every kv ≥ 1).

## 2026-11-13 — Issues 1211 + 1209 CLOSED+REMOVED: the FOSCAR Q8KV fold promoted (T3b/T6 negatives) and the weight-structure audit lane landed (G1–G5)

Issue 1211 (FOSCAR affine folding, Research 026): T1–T3 landed + PROMOTED into the q8kv dispatch path (`c40e598`, claim `1d67e95`, T3 by `zed-71cd4872@amo`) — parity PASS at every shape/posture (folded-vs-f64 ≤ 2× incumbent-vs-f64 everywhere),…
Record `.benchmarks/1209_weight_audit_zoo_baseline.md`; T5 (consumer: riir-train mint-time scan + `--diff-base`) stays open downstream.

## Lessons

Check the reference implementation, not a remembered standard, before filing a fixture-integrity finding (Issue 010). A G1 that stops below the production chunk size certifies a size nobody ships (Issue 032). A dead-module grep must cover every…

## 2026-11-14 — Issues 1190 + 1215 + the upstream EchoConsistency fix: the ranked cell lands, the count gate widens, the 3-day E0004 breaks

Issue 1190 (the i1188 T3 ranked-sensitivity cell) LANDED: the first requeue (`720d48c7`) fast-died in ~1 s per pass — the driver's pre-registered flag triple (`--min-length 128 --score-window 512`) violated the bin's own…
Issue 1215 T2 (the count gate widens): four CPU-only suites joined `scripts/test_gate.py` with measured floors — issue879 quant certification (2, release), bonsai2 rotation load (11), issue046…

## 2026-11-12/14 — Issue 1208: the deletion-mask adapter lane (T1–T4 code halves; the released-mask ingest lands census-clean)

The Deletion Tuning adapter lane (riir-train Research 493 track (a); arXiv:2611.10866, NeurIPS 2026) — a trained BINARY mask over a frozen model's gate projections, zero new weight values, deployed GD-free.
T5 code half (2026-11-12): `src/adapter/wanda.rs` — the Wanda scoring substrate (per-column Σx² capture, order-pinned f64 folds, the self-describing `IWANDA1` artifact) + `i1208_wanda_score`.

## 2026-11-16 — katgpt-rs 999 T4 prep: the read-orientation FIX + the gates cell (riir-infer `2ec0245e`)

The T3 real-corpus fit kept running (detached, doc 2/40 at this session's start); this session landed the T4 cells that consume it, and found a real read-layer defect on the way: `s_scores_into`/`r_read_delta_into` were TRANSPOSED against the…
Same commit: `stack_forward_write` — the steering-write injection (additive at a fit point's seed rows; alpha=0 bit-identical, causal + point-local, both tested) — G2's measured arm — and…

## 2026-11-15 — Issue 1188 CLOSED: the ranked-sensitivity tool complete end to end (T0/T1 `45778ee` + T2/T3 via bench 1215 `d825892a`)

The mixed-precision sensitivity-ranking tool (katgpt-rs 987 lead CQ) is complete across all three tasks: T0 family taxonomy + harness fixture (851-tensor census, 0 unclassified; ffn_gate fixture cell proven end to end) and T1 the `--family-ablate`…

## 2026-11-14 — Issue 1181 T0+T1: the encode-share demote gate fires LANE OPEN (Bench 1218) + the pool-bound queue finding (Issue 1217)

The command-replay watch lane's arming trigger completed (the 1165 flip landed 11-12; T1 measured above the bar): the `issue1181_encode_share_probe` cell (`2a744b5`, per-call `resident_enqueue()` distribution + the incumbent front/read P1…
The bmo cross-box confirmation cell is queued on that box's exclusive lane (job `01a1daaa-fa45`) and appends its row to Bench 1218 when it runs.

## 2026-11-16 — Issue 1225 CLOSED: the f16-B serving lane end to end (T1–T4: the decider PASSES, the twin lands, the frame A/B is OVER, the route PROMOTED in the dist lane)

The Bench-1223 f16-B rung graduated and the whole decider lane landed in one engagement (lease amo-idle-i1225f16b@amo, claim `a904584b`, epoch 1794835595, was expires 2026-11-18T13:26:35Z — scope complete same lease): T0′ pre-registration…
T4 the promotion [Bench 1226](.benchmarks/1226_i1225_t4_flip.md): delegated-owner Claude verdict AGREE round 1 (session `4a934b4c-82ab-45fa-8de5-830077072543`) — G1–G4 hold, modelless-clean; all…

## 2026-11-16 — Issue 1117 CLOSED: the FlashMemory budget lane end to end (T1–T3 + the T4 verdict PASS + the T5 NOT-promoted recommendation; bench 1214 the record)

Every task landed; the file's own checkboxes were stale (T4 `- [ ]` while the record existed), and the last lease (zed-d565d322@m3, epoch 1794522000, was expires 2026-11-14T12:00Z) expired unfolded with its scope complete — this is the post-expiry…
The bmo trio's host legs completed valid earlier under bench 1209's host-identity record (collector ALL INTEGRITY PASSED); the issue-1200 envelope class died fail-closed (`fe830fc` + the…

## 2026-11-16 — Issue 1215 CLOSED: the riir-infer standing test-count gate (T1–T4 landed; T3 recorded workstation-owned)

All four tasks are done; the Status line was stale ("T2/T3 open" while T2/T4 landed 2026-11-14) and the lease (zed-41cd0608@amo, epoch 1794597600, was expires 2026-11-16T12:00Z) expired unfolded with the holder session gone from amo's thread list —…
Issue file removed this close; AGENTS.md's Build Commands section already documents the gate (`python3 scripts/test_gate.py`, the floors, `--canary`, `--receipt`).

## 2026-11-17 — Issue 1226 F1 CLOSED VALID: the f16-B pp32768 retention walk (Bench 1234; no family demote)

The i1225 follow-up's first caveat cell (the pp32768 retention row the T4 verdict carried forward) landed over a multi-lane arc (leases amo-idle-i1225f16b + zed-b2e60a87, both folded at the close; the final adjudication executed per the 03:17Z…
Verdict: all 8 placebo rows EXACT 0.000e0 both postures (the v1 failure shape gone — branch (a) confirmed end to end); armed rows STRICT 9.279e-8/9.302e-8 (code/math — the repro-pinned twin drift,…

## 2026-11-17 — hygiene closes + the gdn_rec chunked-form lane filed (amo-idle-1226-f1-arc)

The F1 arc's follow-on housekeeping pass, three closes/folds and one filing: Issue 1214 CLOSED — the int_ref DetLLM port's in-repo engineering is complete per its own gates (G1 FULL PASS all four arms zero-tolerance incl. the 4090 cross-vendor…
Arc-close cleanup from the F1 pass completed the same session: `/tmp/i1225f16b` (7.8 GiB walk vehicle) + 15 log/script fragments removed, evidence committed (Bench 1234 + the void/repro/fail2 logs).

## 2026-11-14 — Issue 1216 DEAD at T0: the decision-head overlay PoC loses in-sample (Bench 1217)

Backfilled doc-sync row (the 11-17 hygiene pass enumerated closes and missed this one; the close predates it by three days).
Re-open trigger: a different objective class, never a re-tune.

## 2026-11-23 — Issue 1182 CLOSED: the drift guard's default-posture flip LANDED (step 3; delegated-owner verdict AGREE 3/3, session 13d1f958)

The D1 posture verdict (2026-11-19, KEEP OPT-IN) pre-registered the flip path — pin the tail bar, pass the stride calibration cell, then flip — and both conditions discharged (the bar `1f3c0014`; Bench 1254 stride 256 PASSES 0.9989 ≥ 0.990 with retention byte-identical, fallbacks 0, engagement exact). The 2026-11-11 gating decree converts the step-3 owner gate to the delegated lane: verdict round 1 AGREE + round 2 closure confirmation (session `13d1f958-0e1d-4706-be59-5a856dff7079`), reviewer corrections adopted (the "cubecl_runtime widening" risk row was FALSE — production already pulls it via ternary_gemv; the production row must stay comment-free for the `production_posture` parser — both corrected in-landing).
Flip commit `45250460` (claim `3ab38b2a`, lease folded in the issue): `drift_guard` joined `production`; `RIIR_DRIFT_GUARD` DEMOTE-ONLY (exact "0" — the RIIR_PREFILL_F16B precedent; pure `armed_from` parser + 4 unit arms); **posture-split arming** (an implementation-latitude strengthening over the verdict's uniform reading: a narrow feature set that compiles the Metal seam WITHOUT the feature keeps the pre-flip promote-only semantics — never a consent-free semi-engage, since such a build has no exact twin and no boot line); boot disclosure names the stride / the demote literal; T4 restated (game tick paths never reach the serving prefill GEMM; a game-side SERVING consumer inherits the guard and demotes with the exact literal; zero downstream env readers verified). The landing also repaired the two stale stride pins Bench 1254's lane left (`env_law_pins_the_constant_surface` pinned 64; `fixed_stride_hits_the_expected_dispatches` indexed [256] into a len-256 vec — both now stride-generic/follow the constant) and surfaced the PoC `ContextPair` clippy fix (the PoC first compiles at a production posture with the flip). Verification on the real 27B model (amo, GPU free, AC): armed-by-default walk engaged (samples=2, max_div 0.000e0, fallbacks 0), `RIIR_DRIFT_GUARD=0` demoted walk `exact_installed=false`, armed vs demoted `[walk] ids:` byte-identical 48/48 — the chain closes (post-flip armed == post-flip demoted == pre-flip bare, Bench 1254); PoC fired/not-fired 2/2; lib 9/9 + production lib 414/414 + `production_posture` pins 2/2; clippy clean at default and `--features production`. Measurement of record = Bench 1254; no timing claim in the landing.

## 2026-11-24 — Issue 1245 kernel fix LANDED: the chunk-tail GEMV garbage — slice-length trap in the f32 plane/tiled GEMV (zed-8f8fb130@amo)

The dense lane's chunked-prefill tail-logits read was garbage (1e38/±inf rows, indices nondeterministic per pool layout) on EVERY posture/chunk size while decode stayed sane. Root cause (bisected, Bench 1256): `gemv_plane_f32`/`gemv_tile_f32` derived `n`/`m` from `input.len()`/`output.len()` — a kernel-visible slice length is the BINDING's backing slice size (the launcher registers it; the `BufferArg::from_raw_parts` length does NOT constrain it — the Issue-639 fact one layer down, already documented on `rmsnorm_f32`). `ingest_chunk_gpu`'s tail binds `tmp_b` ([chunk × e]) and `logits_b` ([vocab]) views with per-row offsets → every launch read the whole scratch and wrote past its row window (the last chunk's view extended ~229k elements past the logits buffer — silent OOB writes into adjacent pool slices). The lane's G1 cells never caught it: serving seeds decode via short prompts (ragged path, disjoint kernels) and the league pp cells measure throughput, not boundary logits. The filer's "every posture" repro never actually varied a league arm — the demote-only envs were armed in all runs and the decode control never entered the broken stage. Fix: both kernels take `n`/`m` from a 2-f32 params buffer (the Issue-697/698 pattern; q6k already did), launchers pass it — kernel dot loops untouched, decode bit-identical. Gates: the i1245 stage miniature exact vs CPU (0/32768 both runs, bitwise deterministic); real-model chunk-tail logits 0 non-finite [-11.14, 20.26] identical across all four bisect arms; lib 410/0; gdn_chunked_route_g1 3/3; fused_norm_gating_g1 3/3. Landed `acfa3174`; record `.benchmarks/1256_i1245_tail_logits_root_cause_fix.md`; instruments: `examples/i1245_tail_bisect.rs` + `tests/i1245_tail_gemv_units.rs` + `tests/i1245_tail_stage_units.rs` + the doc-hidden `debug_read_scratch` reader. The i1243 chunk posture unblocks (filer mailed). Residue on the issue: the other len()-deriving GEMV kernels (q4k ×4, f16, geglu, the pair kernels) carry the same trap for future oversized-view callers — no such caller today. G2/G3 pp re-read lands with the i1243 consumer (kernel bodies byte-identical). Session: zed-8f8fb130@amo, 1795461850.

## 2026-11-24 — Issue 1246 CLOSED: all-features BIN clippy drift fixed, posture green (zed-b7e21c90@amo, i1241-adjacent)

Found during i1241 T2-prep validation (`05b919d2` — the same session also fixed the LIB half of the break: `ternary_weights.rs` ternary→dense initializer omitted the cfg(closed_form_write) `closed_form_overlays` field, E0063, pre-existing verified by stash). The BIN half: `i508_kl_gate.rs` (cmp_owned + bool_comparison), `i508_teacher_logits.rs` (doc_overindented_list_items + chunks_exact_to_as_chunks + unused prompt_tokens), `i508_dump_base.rs` (manual_is_multiple_of), `issue929_bonsai2_loop_probe.rs` (useless_borrows_in_formatting → the zero-alloc `format_args!` form). All lint-mechanical, zero behavior change; the unused `prompt_tokens` encode KEPT with a `let _ =` pin (tokenization intent, not dead code removal). Verdict: `cargo clippy --lib --bins --all-features -- -D warnings` GREEN on develop; rustfmt clean. Issue file `1246_all_features_bin_clippy_drift.md` removed at close; this row is the record. Session: zed-b7e21c90@amo, 1795459058.

## 2026-11-24 — Issue 1241: T2 sweep mode LANDED — the census cell's science + posture (zed-b7e21c90@amo)

Commit `8176a958` (files: `neuron_census.rs`, `neuron_census_gguf.rs`, `neuron_census_fixture.rs`, the `neuron-census` bin, `deltanet/{forward,mod}.rs`, AGENTS.md, the issue). The KL observable (mean KL(base‖pushed) over 8 domain probes, f64, base softmax/LSE memoized; identity push ≡ exactly 0.0 by bit-identity); the **activation-scale push** (`PrefillContext.census_column_scale` + the `batched_mlp` hook — the SwiGLU activation column scaled pre-down-matvec ≡ the down_proj column-scale edit, weights never move → thread-safe parallel sweeps over one weights Arc); the **layer-band prefix cache** (per-probe residual snapshots at the band boundary + `HybridCache::reset_deltanet_range`; band ≡ full BIT-IDENTICAL pinned on the real checkpoint at layers 0/12/23 × f=1/3); `run_sweep_par` (chunked candidate pulls, per-row in-order commit, kill/resume byte-identical to serial; par/serial twin gates PASS); control-draw seed folds the real layer id (posture-invariant under `--layers`).

**The GPU-batched 4090 plan SUPERSEDED BY MEASUREMENT:** ~23 s/candidate single-thread mid-layer (the prior estimate's model held within 6%) ⇒ the FULL 24-layer sweep (86,016 candidates × 240 pushes ≈ 557 CPU-h) fits ONE bmo CPU window (~20-24 h on 28 workers) — no cuda cell, no new kernels, whole model in one run. Real-cell floor pre-registered `abs_floor = 1e-4` nats from the L12 pilot (effects 4.5e-5…6.9e-4, band means 3.2e-5…1.8e-4, top dominance 8× — the 0.05 default would floor-drown everything); band_ratio 28 stands. Gates: clippy `--lib --bins --all-features -D warnings` GREEN (the 1246 posture), `cargo test --features neuron_census --lib` 362 passed, `--self-test` G1+PAR PASS both boxes (identical fixture numbers), `--mechanics-check` PASS on the real Base Q8_0. Cells queued: base sweep (bmo exclusive, 28 workers, chunk 16) + the CHAT sweep behind it (the access-check leg — chat Q8_0 fetched + census-validated same day, riir-train BASE_MODELS.md pin, mechanics-check PASS, digest `3af7ad1c7b967df5`; Q8_0-vs-fp16 noise 4.81e-4 > the 1e-4 floor ⇒ the access check reads a noise-marginal band, never a raw set diff). Session: zed-b7e21c90@amo, 1795613000.

## 2026-11-24 — Issue 1203 CLOSED: the m3 dense-lane stall DIAGNOSED — per-driver-interaction latency, allocation-size-bucketed (zed-638b5482@m3)

The full arc (leases zed-m3-1201t2b → zed-m3-i1203-e1 → zed-638b5482@m3, epoch 1795476079, folded at close): E1+E3 landed `d6edc110` (armed 4 / demoted 2 tok/s pp512 @ ctx 24576 — the ~240× stall reproduces with banners; counters exonerate launch/encode serialization at 0.0% wall and the Issue-1217 caps lever — lift to 16384 zeroes REGULATE, wall unmoved). E4 executed this session (`3aa2615a` prepared the harness): the decode-ablate matrix (run6) hit the 45-min terminal bound mid-first-cell, but its hardened warm-up line delivered the headline — **decode is ALSO stalled: 397.49s / 16 steps = 24.8 s/step = 0.04 tok/s (ctx 4096)**; the full 14-class matrix is BOX-IMPOSSIBLE at that rate (~13 h), superseded by a five-cell counters-probe matrix on ONE instrument (`i1203_counters_probe`, identical counter counts per posture — 4445 launches / 3682 writes / 18700 flushes with decode, 1785/1530/4636 pp-only — so every wall delta is pure per-unit cost):

| cell | ctx | decode | wall | ms/write | ms/submit | s/REGULATE-block |
|---|---|---|---|---|---|---|
| E3 | 24576 | 0 | 139.1s | 12.7 | 32.5 | 16.7 |
| run7b | 24576 | 0 | 110.4s | 11.8 | 24.9 | 12.8 |
| run7 | 24576 | 4 | 600.7s | 19.7 | 19.4 | 9.03 |
| run8 | 4096 | 4 | 69.1s | 6.1 | 7.2 | 3.35 |
| run8b | 4096 | 0 | 34.9s | 3.2 | 5.0 | 2.58 |
| run9 | 1024 | 4 | 229.6s | 8.6 | 7.8 | 3.63 |
| run10 (bench pass1) | 4096 | — | 28.46s = **18 tok/s** | — | — | — |

**Verdicts.** (1) The stall = **per-driver-interaction latency** on this box's Metal/wgpu stack: `write_buffer` 3.2–19.7 ms (healthy µs-class), `queue.submit()` 5–33 ms, REGULATE blocks 2.6–16.7 s; launch machinery 0.7–1.4 µs and readback 0.04–0.06 ms are exonerated twice over. (2) **Allocation-size bucketing, NOT a linear ctx law** — non-monotonic (1024 → 230s, 4096 → 69s [mapped MINIMUM], 24576 → 601s), identical counts proving constant work with only per-unit latency moving; the bucket table above is the m3 posture-selection map. (3) Two multiplicative layers: the ctx-bucket amplifier (bench pass1 **18 tok/s @ ctx 4096 vs 4 tok/s @ 24576 — 4.1× from the posture alone**, cross-instrument) × the absolute base pathology (~66× residual even at the best posture — ms-class interactions that are µs-class on amo/m5ultra) ≈ the ~240× total. Fix routes: 1201's FlashStates m3 arm UNBLOCKS at a fitted ctx (the hunt issue 1247 carries the map); the absolute layer is UPSTREAM (wgpu/cubecl-on-M3-Max per-interaction latency — issue 1247 filed); 1181's ICB replay stays its own AGX-blocked lane. Instruments note: GPU-timestamp probes remain banned (#9414, macOS 26+ zeros) — wall clock + the Issue-761 counters are the instruments. Gates of record: rig QUIET, preflight PASSED (`power=AC Power load=4.38 swap=2916.38M canary=skipped powermode=2(high) ane=ok`), free mem 38.1 GiB (vm_stat) / 47 GiB (rig) — both readings disclosed; the run5/5b silent deaths stand attributed to sibling-contention memory pressure (this session's quiet-window cells completed ×5 with zero anomalies). Raw logs `.benchmarks/i1203_m3_stall_cells/` (run6–run10 added this close). Session: zed-638b5482@m3, 1795476079.

## 2026-11-28 — Plan 627 Phase 1 T4b+T5 LANDED: the GLM-5.3 mHC + MoE seats over the katgpt substrate (zed-62704b01@4090, the housekeeping lane)

The plan-file record of record (`.plans/627_glm53_flash_1m_lsa_prefill_lane.md` closed-lease rows); this row is the doc-sync pairing row. **T4b · mHC** — substrate katgpt-rs `f98ae768d` (`crates/katgpt-attn/src/mhc.rs`, opt-in `mhc`, zero deps): the N-wide sinkhorn-normalized hyper-connection mixer, formula re-fetched at claim time from transformers `modeling_deepseek_v4.py` `DeepseekV4HyperConnection` (the parent `Glm5NextTextHyperConnection` inherits forward unchanged) — with a shape correction over the plan's earlier bullet: fn is `[(2+N)·N, N·D]` = [24, 16384] (base [24], scale [3]), the `(2 + hc_mult) * hc_mult` formula printed in the source; pre=σ(+eps) / post=2σ / comb=row-softmax(+eps) → sinkhorn (1 col pass + iters−1 row/col pairs, +eps in every divisor); combine `post ⊗ block_out + combᵀ·residual` (transposed consumption — direction load-bearing); zero-alloc scratch, borrow-view weights; 9 tests. Seat riir-infer `3e93786` (`src/glm5_mhc.rs`, opt-in `glm5_mhc`): both per-layer sites (hc_attn_*/hc_ffn_*), expand_streams + GLM's unweighted-mean head, `Glm5Config` hc_eps/hc_sinkhorn_iters + golden pins; 6/0 seat + 350/0 combined. **T5 · MoE** — the DeepSeek-V3 router lineage pinned from fetched sources (`DeepseekV3TopkRouter`/`DeepseekV2Moe`/`Glm5NextTextExperts._apply_gate`/`GlmMoeDsaConfig`; all five MoE defaults confirmed in the real config.json): substrate katgpt-rs `102302031` — `MoeConfig` += `routed_scaling_factor` (after renorm, V3's final line) + `swiglu_limit` (clamped-SwiGLU expert posture), both byte-identical-when-None; Kimi G1 spec-match + grad-check untouched; `moe_backward` refuses LOUD on the swiglu posture (SiTU-only analytic backward — never a silent wrong gradient). Seat riir-infer `eb880f5` (`src/glm5_moe.rs`, opt-in `glm5_moe`): separate per-expert triplets (the checkpoint's layout), n_group ≠ 1 refuses loud, converts ONCE into substrate `MoeWeights`, renorm-fallback numerics difference disclosed; 6/0 seat + 356/0 combined + 26/0 glm5 suite. Both features default-compile-to-nothing; clippy −D + rustfmt clean at every touched posture; no benches owed (structural transcription, no timing claims — box contended). Remaining legs stay in the plan: Metal arms (Mac lane), real-capture parity (weights-gated, owner-confirm + ≥330 GB target). Session: zed-62704b01@4090, 1795853413.

## 2026-11-26 — Issue 1250 T2 LANDED: the J-share verbalizability pass + the real cell (amo-i1250-t2@amo)

`src/readout_jshare.rs` (feature `readout_screen`) + the `readout-jshare` bin: per-unit Lawson–Hanson NNLS of the lens-normed unit onto its own T1 top-10 token rows (read from the RDMAP1 artifact, never re-derived; digest-mismatch refusal pre-compute), `J = ‖Eα*‖²/‖u‖²`; per-layer Rademacher controls (64/layer, SplitMix64 keyed on the file digest, same-pipeline construction); pinned bars High p≥0.95 / Low p<0.50 (one `bucket_of` site); RDMAP2 artifact (bucket + J bits + support per row; control seed base = the header's file-digest field; the trailer carries cpl/n_layers/controls). NNLS carries Tikhonov damping (1e-12×maxdiag — the atom sets are rank-deficient: 10 atoms can exceed the unit rank) + permanent ban on zero-step evictions — the fixture killed two livelock classes BEFORE the real cell (singular-Gram churn: 8 fixture dims vs 10 atoms; the suppression re-entry cycle). Fixture 14/14 (5 new T2 arms incl. the textbook suppression case + the e2e over the digested source). Real cell (Bench 1264): T1 regenerated on amo first — digest `c508d917…` byte-identical to the m3 pin (the cross-box determinism receipt); T2 195.2 s / 172,032 units; census High 17.0% / Middle 42.1% / Low 40.9%, the late-band gradient 7.4× (20,504 High Late vs 2,757 Early), controls median J 0.056 max 0.113. T3's ≥10% both-signs gate can now be answered from the T2 artifact without a new pass. The Bonsai-2.5 league retarget (2df288d2) rebased under this landing cleanly (its Cargo.toml comment lines vs my bin row — disjoint hunks).

## 2026-11-26 — Issue 1250 T3 census: GATE CLOSED — no per-sign CensusRow extension (amo-i1250-t3@amo)

The `--signs-census` arm + the v2 round-trip parser (`parse_v2_rows`, field-exact vs the writer) landed with the T2 lane; the census ran over the regenerated artifacts — the T2 digest reproduced BIT-IDENTICAL (`0411d383…`, on-box determinism) and the T1 digest again `c508d917…`. Verdict: **distinct-of-all 1.58% << the 10% bar** (86,016 neurons; both-signs-High 1,358 = 1.6%; of those 100% distinct under the pinned rule — top-1 differs AND top-3 sets share ≤1 token). Per the pre-registered rule the finding is recorded and the row format stands — no `CensusRow` per-sign extension. The residue: when both signs of a neuron ARE verbalizable they really are two unrelated concepts (the type-2 reading confirmed on the 1.6% minority); verbalizability is predominantly single-sign on this checkpoint. T4's bucket field stays live; the 1241 sweep on bmo remains its gate.

## 2026-11-27 — Issue 1244 CLOSED: T3 typed verdict LANDED — the decode ring-mode kernel lane CLOSED loud per the T3.2 demote discipline (zed-bd6cf660@amo, the sixth inbox of the landing chain)

The full T2.2 census completed (4 Shared rig shards, 768 cells = 16 attn layers × 4 rotating chunks × 12 rotation-frequency bands over the frozen ctx-2048 read of `Ternary-Bonsai-2.5-27B-PQ2_0.gguf`; per-cell walls 407–857 s loaded; shard report digests `cdc9ae93…`/`3a235366…`/`e43f9242…`/`928917e5…`). The T3 landing tooling (`hisa_merge`, `d89f6352`) merged the four canonical `HISACEN1` reports (INCOMPLETE-union gate passed; merged source blake3 `6a9879f4…`) and classified every (layer, chunk) group over the 12 bands at the pre-registered slack `supp_abs = 1e-3`: **`partial_rope_sufficient` 16 / `hisa_windows_required` 13 / `no_suppression` 0 / `mixed_unclassified` 35 (typed loud, never force-fitted)** — verdict blake3 `c6743502…` binding the source digest. **The T3.2 demote discipline fires: `hisa_windows_required` present on a partial-RoPE backbone (d_rot 64/256, T0 pins re-read at classify: freq_base 1e7, key_length 256, phi 90°) CLOSES THE KERNEL LANE LOUD — no follow-up issue** (the lever arithmetic 10–14.5% × 1/4 layers cannot clear the Issue-1211 ≥5% e2e bar; a kernel-arm issue files only on material effect size AND a full-rotary serving surface in scope — none exists outside the paused DFlash2 drafter, whose lane owns it). T2.3 pinned POST-tables per the ordering law: the header-only planner's per-pair windows predict 80 suppressed / 672 not / 16 partial → **tp=66, fp=604, fn=14, tn=68, agreement 0.1782** — the planner over-predicts suppression (the real map is per-(layer, chunk, band)-specific); it stays the REPORT-ONLY PoC it was scoped as. Record of record: `.benchmarks/1273_i1244_t3_hisa_rotation_census_verdict.md` (PROVENANCE `power=AC Power load=3.84 powermode=0(auto) ane=ok`, bench_preflight PASSED). Landing commit `285779e6`; this row closes the file (issue removed; numbers never reused). Landing-chain lessons carried: six inbox hand-offs with the lease re-stamped + wake re-armed on each live inbox (the shards + their RETRY survived all of them); the shared checkout sat detached at an 11-15-era commit under the i067-T2 ArmC lane's parked state, so the landing built from a detached worktree beside the repos (removed at close). Teardown: `/tmp/i1244_merge` + the landing worktree removed.

## 2026-11-28 — Issue 1186 CLOSED-NEGATIVE: the T3 Metal bout falsifier fired (0.241/0.222 vs the ≥0.95 bar), the CQ3 league cell closes opt-in (zed-14567e6f@amo)

The league cell of record: job `01a21e37-83b2` (amo-exclusive, exit 0, ALL ROWS QUOTABLE, report.json at `/Users/katopz/cq3-prep/bout_metal_cell1/report.json`) on the amended base of record (`qwen3.8-27b-Q4_K_M.gguf` sha256 `e00082f7…e520` / blake3 `ce14c955…d06a`, delegated-owner verdict session `37e6bcf1` AGREE-6-conditions after the first real execution died on the born-unexercised BF16-load defect — the raw BF16 split is unloadable by the wgpu dense quant route at 27B). G2 (decode, the only promotable axis) per matched pair: b1 10.58 vs 43.82 tg128 = 0.241, b2' 10.57 vs 47.58 = 0.222 — < 0.95 on BOTH pairs → **the pre-registered falsifier FIRED: CLOSED-NEGATIVE**; ours ~4.3× slower at fewer bits (b_eff 3.125+FP16-norms vs Q3_K ~3.4-class — the "faster at fewer bits" claim class inverted). pp rows record-only (14-17 vs ~1000, disclosed-slow by design). Engagement PASS (496 tensors armed/artifact, mixed posture), determinism PASS (walk ids bit-identical a/b both arms). ⚠ Poison disclosed, verdict unaffected: ×38 foreign cargo/rustc/tr714 processes through the window — the deficit is orders beyond poison-class noise; KEPT, no re-run. Cell 2 (cudarc) + the retention cell DISCHARGED UNUSED (a second-backend re-ask of a fired falsifier is the forbidden re-tune shape; the retention gate was promotion-only). Re-open trigger class named: a CLASS change in the never-unpack GEMV primitive, never a g/b/α retune. The primitive stays opt-in behind `cq3` (serving arm `154159ef` + batteries + the bout machinery remain landed); the spawn-death incident (`f1aaa284` on the i067 detached-checkout posture, commit `db6bd282`) and the base amendment (`7bda7c37`) are this lane's process records. Bout history: bb4b2ee7 (bash-3.2 syntax) → f1aaa284 (spawn death) → 01a21e10-ccfd (BF16 load death) → 01a21e37-83b2 (the verdict's window). Session: zed-14567e6f@amo, 1795792360. Post-close addendum 828cd36a: A2 satisfied pre-close (A2v2f GREEN 4/4, job 0bd23064, c2d61542; intercepts gate 9fa38396/0d6d8125) - the stale-backlog rebook is PROCESSED, do not rebook; pointer: .plans/629_cq3_league_prep.md addendum.

## 2026-11-28 — Issue 1245 file removed: RESOLVED since Bench 1256 (kernel fix `acfa3174`, residue `09d41700` = 12 launch sites) — the hashes folded into the bench header in the same commit; git history is the record (zed-89f80932@amo, the wake-chain lane's queue sweep)

## 2026-11-28 — Issue 1251 CLOSED-NEGATIVE: the unit-reader ablation dies too — the trigger-vote screen closes pre-flight under BOTH readers (zed-e1c9504c@amo, supersession fold)

The pre-registered deciding read (Bench 1275's verdict rule): the `--reader unit` cell over the same real organism completed 2026-11-28T02:10:07Z EXIT=0 (wall 6,604,432 ms ≈ 1.84 h, build `ef01091c`, artifact `organism_unit.vote1` blake3 `3131050a…f4236`; reader-gate sanity PASS both at launch) — **0/8 planted in the vote's top-10, bar1 FALSE** → the disjunct fired: **the screen dies pre-flight on the real organism under BOTH readers.** The unit demotion itself WORKED (6/8 planted carry votes, best ranks 26–30, vs the raw read's votes=0 everywhere — Bench 1266 finding 1's norm-mass remedy confirmed on a real organism), but two of the eight documented AND-gate triggers (`Ġborder` 3886, `Ġchina` 32525) cast NO vote even under Unit — a conjunction's per-token deltas never surface in a per-neuron top-15 changed-token ranking; bar2 vacuous-true without bar1 on both reads. **Machinery value only:** T1–T3 stand (vote core + both planters + 21/21 fixture gates + VOTE1 codec + the `--reader raw|unit` arm; the T2b non-circular fixture PASS 3/3 at ≥2× summed-change remains the mechanism demonstration); the code stays opt-in behind `readout_screen`, never a serving path; T5 (the `--audit-triggers` ingest hook) never unblocks. Re-open trigger class: a different READ statistic (residual-stream-aware reader or conjunction-aware aggregation) — never a threshold re-tune. Process note: the holder session zed-2215f1e8@amo was gone from the fleet threads when its own launch completed (the pre-registered wake fold never fired; the SECOND such miss on this issue — the raw cell needed the same supersession); lease superseded in-file `c936f21d`, fold pushed as the arbiter. Record: `.benchmarks/1275_i1251_t4_raw_cell_negative.md` + its addendum. Teardown: `/tmp/i1251_t4` + `/tmp/i1251_{abl,tgt}` + the clippy log removed at the fold (organism + base are public HF re-downloads; digests pinned). Session: zed-e1c9504c@amo, 1795833046.

## 2026-11-29 - Issue 1258 CLOSED: the T3b BFMMLA measurement discharged as PARTIAL REPRODUCTION - the box-split recorded per the falsifier discipline (zed-5426a3b4@amo)

One session, both records with plan 311 T3b (close commit `b7d5ff8`); the quiet bmo record run `af7d621a` exit 0. What reproduces: the raw issue rate cross-box (2.197 vs 2.1 G inst/s) and the FLOP-ratio half (0.575). What corrects: the semantics - BFMMLA is 2x4 by 4x2 -> 2x2, 16 FLOP/inst, so the source's 32-FLOP arithmetic over-counts 2x (our 35.15 GFLOP/s contradicts their 68 while matching their inst rate). What does NOT reproduce: the GEMM-shape ratio's 0.72-class loss (matched simple arms 0.937/0.943 - their production-kernel table untested, disclosed); SME present-untested. No code surface changed (observation-only, as filed); the lease folded; record of record = the issue's closed checkbox + plan 311. Session: zed-5426a3b4@amo, 1795872400. **Issue file removed 2026-12-01** (the m3 doc-sync lane) per the noise-reduction rule — the lane-intel payload's durable mirror is riir-refine Plan 311 / Batch 429 `context_notes`; whole life: `git log --follow -- .issues/1258_sme_bfmmla_cpu_matmul_lane_intel.md`.

## 2026-12-02 — Issue 1221 CLOSED (DONE) + file removed: the Dory GGUF looped lane lands its record — plan 638 T1–T4 + the T0-extension pricing (zed-s289-375@amo, housekeeping fold)

The lane record was complete: T0 + T1 + T2(structural) + T5 landed 2026-11-17 (zed-b2e60a87@amo), T3(d)/(a)/(b) landed as Benches 1235/1236/1237 (`4e6d5161` + the spectra/halter cells; plan 304's cost_floor answered on real traces), T3(c) parked on the tokenizer lane (`.plans/636`), T4 closed 2026-11-25 as Bench 1260 (the sampling arm, plan 638's re-claim), the T0-extension Inkling-2 questions priced 2026-11-26 (zed-7efbf864@amo — mainline GGUF releases confirmed, `loop_config` explicit; Research 038 §3.1's NVFP4 T0 precondition (a) discharged, (b)/(c) stay open). The lease folded at the 2026-12-01 sweep; remaining rows are parked LOW. Residue routing: T3(c) → `.plans/636`; the Inkling-2 one-command gguf-dump metadata read → Research 038 §3.2 (the addendum lives in git history). The lane's standing fixtures stay (`tests/i1221_dory_loader_synth.rs` + the smoke/crosswalk/gates lanes, Cargo.toml rows 747+). Whole file life: `git log --follow -- .issues/1221_dory_gguf_looped_lane.md`. Session: zed-s289-375@amo, 1796193738.

## 2026-12-03 — Issue 1269 CLOSED (discovery + GPU posture) + file removed: the qwen3.8 dense capture hook closes as already-in-tree — the real gate was 27B memory, solved by the Metal dense decode capture, and the first real cell is green (zed-6aa0dae1@amo)

All three deliverables DISCOVERED EXISTING (probe receipts, `b6f4c166`): the qwen3.8 family is arch `qwen35` in GGUF-land and the loader accepts it with full K-quant coverage (Q8_0/Q4_K/Q2_K/Q3_K/Q5_K/Q6_K/F16/F32/BF16); the MTP tail is already excluded (`qwen35.nextn_predict_layers = 1` → `n_main = block_count − nextn`, blk.64 carries the `nextn.*` tensors; main stream = 64 layers, 48 GDN + 16 FA at interval 4); the dense capture hook is body-generic (the `batched_mlp` CaptureSink site from 1268). THE REAL GATE was memory, not the loader: the CPU prefill capture dequants ALL weights f32-resident ≈ 110 GB at 27B > every rig (96/96/64 GB). UNBLOCK: the GPU decode capture posture — `i1269_census_capture` bin (riir-infer-gpu, feature `alignment_census_gpu` = [qwen38_wgpu, riir-infer-core/alignment_census, dep:blake3]) loads the league Q4_K_M verbatim-packed through `Qwen38WgpuForward`, decodes the probe window ONCE capturing all 64 layers via `forward_token_capture` (byte-identical to the shipped league decode lane), KL snapshots from the same pass; census arithmetic + `rotate_model_states` + ALGC1 hoisted bin-private → core `alignment_census` (one home, both bins consume; fixture battery 9/9 after the move). FIRST CELL green on the real league checkpoint (amo Metal, PROVENANCE power=AC load=5.88 powermode=0 ane=ok): window `tokens[976375..976631]` (256), corpus digest `0ea70685f7435cb9` byte-compatible with the 1268 cells; rotated-copy falsifier ALL terms 0.000000 (104 rows, artifact `5e9172e2…`) ×2 runs byte-identical = G1 determinism; self-pair all-zero (`d1df5034…`); capture 41.5 s + load 22.6 s + census 8.1 s (`a9b08407`, close `7ec54b64`). Re-scoped follow-on cells (Q4-family quant-drift pair + cross-family band) filed as Issue 1272 — unblocked by this posture, GPU-window-gated. Whole file life: `git log --follow -- .issues/1269_qwen38_dense_capture_hook.md`. Session: zed-6aa0dae1@amo, 1796264523 (fold), hygiene pass zed-6a046dca@amo.

## 2026-12-03 — Issue 1270 CLOSED (T5 landed + all arms DONE; session zed-fca0ecf0@amo, lease exp 2026-12-05T08:54:27Z folded with the close): the target-geometry census — the checkpoint↔designed-manifold arm of the alignment-census family (riir-train Research 509, arXiv:2611.38504). T1+T2 `a4b9ac72` (Bench 1292), T3+T4 `004b074d` (Bench 1293), T5 LANDED 2026-12-03 (Bench 1296): the subspace-ablation arm — matched directions = the top left singular vectors of the centred cross-covariance C = HcᵀFc (cyclic Jacobi; the exact singular-mass law ‖P⊥C‖² = ‖C‖² − Σ_{i≤r}σ_i² pinned by fixture F16 at rel 1e-4), ProjectOut + ForeignSubstitute modes, matched-random band (MIN 20 controls, stateless per-candidate SplitMix64 seeds — the 1241 law), read metric = the T4 held-out cross-fit refit on the ablated states (same folds); CGEO1 v2→v3 (trailing ablation section; v1/v2 refuse loud); bin `--ablation [--ablation-controls N]`; fixture gates F16–F18 (+14, floor 60) GREEN on bmo after 8 diagnosed fix rounds (each caught by its own instrument: eigenvector flat-indexing E0277; F16 single-store arms masked by the NoForeignStore config check; F16's Gram-Schmidt assumed ‖q‖=1 against the circle columns (‖q‖≈2.45); F17's count assumed the full target width until the honest-rank finding — helix3's integer pool makes sin(πx) ≡ 0 so the carrier rank is 8, not 9 (T1/T2 numbers cells read a rank-8 relation); a borrow-after-move; F17 SNR scale 4 sat 4× under the 1024-coordinate noise; the foreign-substitute absolute margin over-asserted — the T4 ridge interpolates the residual kernel, so the substitute asserts the RELATIVE law (adds nothing over plain removal); and the band mean/max were SWAPPED at both record sites (positional tuple → named Band struct)). Real cell `01a23b58` exit 0 (qwen3.5-0.8B-Base-Q8_0, CPU bmo shared, 112 records in 7.9 s, artifact `c777fa2e…` rows=160): months carrier LOCALIZED — proj-out r=1 collapses the held-out read 0.81→0.50 while 20 matched-random removals sit ≈ intact (dominance ~3e8); r=2 geometry EXACT 0 at every depth; foreign-substitute ≈ plain removal (adds nothing back); readiness re-read at the 8-depth ladder 38/128 = 0.2969 EARLY (T3's 22/128 same band). Diagnostic only, report-only, never a serving path. Recorded follow-up: the forward-injection variant (ablating DURING a probe forward — the paper's literal inference-time posture) needs a mid-prefill hook — its own lane. Sibling 1268 (`alignment_census`) untouched throughout — the seam consumed read-only. FOLD-COLLISION NOTE: two continuation threads of the same lease lane folded this issue CONCURRENTLY (ce2115d6 + d1956f39); this single row survives both, the near-twin duplicates removed by the dedups (`8944045f`, `94bca3b9`, this commit). Issue file removed; full text: `git log --follow -- .issues/1270_target_geometry_census.md`.

## 2026-12-03 — Issue 1274 CLOSED (T1+T2+T3 landed, zed-5145ec07@amo, lease exp 2026-12-05T11:30Z folded with the close): the forward-injection ablation arm — the paper's literal inference-time posture beside T5's capture-side read (the i1270 recorded follow-up). T1 `d3ca7ae8` (+ the propagation Δ print in the close commit): feature `ablation_forward` (implies target_geometry_census), `ForwardHook` (matched directions + clean-store means, ungated inert data) + the cfg-gated `PrefillContext.ablation_hook` field and the `batched_mlp` 7b hook site (the census_column_scale precedent — default builds compile them out entirely; the site fires at the post-residual point BEFORE the capture sink, so a hooked capture records the ablated boundary states; zero-alloc armed path: out + row scratch ctx-owned; `project_into` refactored to a scratch-carrying body + the `&[Vec<f64>]` signature — refs vecs dropped at every call site — with `centred_mean` the shared fold; matched_directions/random_frame/control_seed widened pub for the bin). Bin `--ablation-forward [--ablation-forward-rank N]`: per hook depth, directions/means from the CLEAN store (same T5 arithmetic), hooked capture passes, the ANCHOR bit-check vs the post-hoc projection, an upstream-leak bail, the matched-random band on the SAME control seeds in-forward, and propagation reads + state Δmax. Fixture F19 (+6 asserts, battery 60→66 PASS). Real cell (Bench 1297, amo, digest `b1637a2ac…` rows=80, determinism twin identical across two full runs): **T2 parity PASS** — anchor bits EQUAL + reads digit-identical to post-hoc at every depth, upstream bit-clean, in-forward band ≈ intact (dominance 1.1e8–3.1e8, T5's class); **posture finding REAL-MATERIAL** — the collapse persists at every downstream depth (hook d125 reads 0.54/0.54/0.54/0.57/0.51/0.48/0.34 vs intact 0.83/0.78/0.78/0.81/0.72/0.60/0.45) and the state perturbation amplifies monotonically (Δmax 1.5e-1 → 8.4e-1 at the final layer) — layer-norm does NOT restore the carrier; the capture-side read understates the reach (final-layer read 0.29–0.38 after an early hook vs intact 0.4549). The d1000 negative-dominance r=1 anomaly carries over unchanged. Diagnostic only, report-only, never a serving path; CGEO1 v3 wire untouched. Issue file removed; full text: `git log --follow -- .issues/1274_i1270_forward_injection_ablation_arm.md`.

## 2026-12-08 — Issue 1301 CLOSED-NEGATIVE: cell 1's GATE REFUSAL — the mask-search allocation loses to uniform thinning at matched bytes; the lane closes loud per the pre-registered bars (zed-c2133f9d@amo, the overflow-continuation chain)

The deciding cell (Bench 1301, attempt 9, job `01a25207`, amo shared, wall 13,391 s, quiet-amo provenance): determinism QUAD-PIN (search byte-identical across four processes: 2345 rows / 49,227,776 B / ledger `249620bc…`), byte parity PASSED after the control-scan fix (control num=784 → delta 7,168 ≪ slack 184,352), and the bars read — **search teacher-match 0.8828 vs uniform control 0.9922 (−12.94 pp vs the +2.0 bar) and retention +12.21 nats (rel +2.63% ± 1.08%) vs control −0.18 nats — both bars fail simultaneously → GATE REFUSAL, the lane closes NEGATIVE** (the kv_depth_census precedent: instrument stays, lane dies loud, never a retune). The finding: wanda-capture saliency + row-energy priors under the greedy failure-feedback oracle allocate matched bytes MATERIALLY WORSE than uniform Q6_K thinning at 32-row group granularity — the thin 128-token capture anti-predicts at group size. Re-open = a CLASS change (capture space, granularity, saliency family), never a bottom-frac/budget retune. The instrument is regression-armed: MSALLOC1 + the allocator + `GateBars::I1301_T1` (opt-in `deletion_mask`), `fn control_scan` carrying the delta-state law + two regression tests pinning the capture-bug class (compare-delta-vs-stored-FREED = always-true last-wins — attempts 7/8 hit it: the window extreme 796/delta 578,560 over the true argmin 784/delta 7,168; cracked by the zero-forward probe `examples/i1301_probe_control.rs` reproducing the pick locally, Bench 1300 addenda 2–3), and the bin `i1301_mask_search` (required-features `deletion_mask,deltanet_inference`). The nine-attempt ledger (timeout · booking bug · 2× unannounced amo reboots 03:21/11:33 local · load-gate refusal · bmo queue-cancel · parity gap · stale binary · capture bug → verdict) is Bench 1301's table; process lessons: durable bench paths after the /tmp wipe, the live-inbox wake re-arm law (three overflow hand-offs), the build-after-edit staleness check (mtime compare), and fixture-degeneracy floors. Teardown: `~/riir-bench/i1301-t0` (warm target) + the bmo bin copy removed; the four msallocs + logs kept at `~/riir-bench/i1301-cell1/` (the record's evidence). Whole file life: `git log --follow -- .issues/1301_chantless_task_allocation_search_lane.md`. Session: zed-c2133f9d@amo, lease exp 2026-12-08T15:24:55Z folded with the close (chain: zed-5652526a@amo → zed-9e1fddb6@amo → zed-c2133f9d@amo).

## 2026-12-08 — Issue 1259 CLOSED (remedy arc complete, both re-eval verdicts readable) + file removed: the i1254 pool-gate fix lane lands its record — T0 root cause → F2 EOS-suppress → F1 few-shot → hybrid 45.8% donor recall → re-capture → A2 PASS + A1 ControlsUnclean (zed-continuation@amo, the i1310-fold idle lane)

The lane's own close condition ("close when the i1254 verdict is readable") is met on BOTH re-evals, each already the record of record: **A2 (same-arch cross-generation) G1 PASS — Bench 1290** (transfer 0.9048 / LCB 0.8335 vs identity 0.3429 / random 0.2952 / shuffled 0.2476, n=105, pool 372/47/105 — the floor beaten 1.75×, machinery ceiling 0.8857 = saturated; the paper's central claim REPLICATES at validated scale); **A1 (cross-arch llama-3.2-3B recipient) G1 ControlsUnclean — Bench 1298** (transfer 0.4216 vs identity 0.2157 / random 0.2059 / shuffled 0.2353, n=102 — ~2× every control, the Negative branch did NOT fire, but the pre-registered gate refuses PASS: shuffled sits 2.0 pp above identity (a disclosed statistical tie on n=102) + the multiplier misses 19.6 pp (≥3× random) and 0.98 pp (≥2× identity); job lineage v1–v8, v8 exit 0). The remedy arc delivered the fix family of record: immediate-EOS 46.9% → 0 via `--eos-suppress-window`, echo-family 0 via `--few-shot-rels` anchors, donor recall 155/1387 (11.2%) → 88/192 (45.8%) measured → the hybrid posture re-capture (state_v2, 1387/1387) — pool past MIN_TEST_PAIRS 60 for the first time with NO corpus expansion. The i1254 fold-row contract fires on PASS only → **i1254 STAYS OPEN** carrying A2 PASS 1290 + A1 ControlsUnclean 1298, and **PASS on A1 is unreachable under the registered bar set** (the 3×random bar ~20 pp out) — the 2026-12-08 delegated verdict session `f326948d` (round 1) DEFERRED the A1 re-registration and REJECTED the candidate designs (stronger identity control / controls-to-disclosures / power-only): any retry is a NEW pre-registration with a NEW BAR SET, never a retune; re-open triggers = a consumer lane needing cross-arch adjudication OR the A1-honest recipient self-map ceiling run. Residue routing: the diag branch `i1254-diag` (unmerged; carries the band-cart + eval-latent fixes the re-registration consumes) and the 4090 `E:/tmp` donor/recipient stores are KEPT until that decision — their teardown rides it (branch-holding-worktree KEEP clause); the T0-captured `--rels` armed-but-unapplied capture bug is ACCEPTED at close (it widened coverage; rides the next capture-protocol change, never a silent fix). Research 044 Addendum 3 carries the A1 verdict; bench citations of record are 1290 (A2) + 1298 (A1) — the issue file's inline "Bench 1285" A2 cite was stale (1285 belongs to i1263's parity recell), corrected here. Issue file removed per the noise-reduction rule; whole life: `git log --follow -- .issues/1259_recall_yield_diagnostic_lane.md`. Session: zed-continuation@amo, epoch 1796700000.

## 2026-12-09 — Issue 1241 CLOSED (the lane's GOAT decided REPORT-ONLY) + file removed: the offline interventional neuron census as an authoring prior — T1 access-check ✓, T2 sweeps ✓ (base 86,016 + chat candidates, bmo), T3 decoy battery SPARSE 5/10, T4 consumption REPORT_ONLY (zed-8e6c83c5@amo, the T4 claimant; T3 chain zed-007bd847/cd14c500)

The lane (from katgpt-rs Research 684, the Fermion distill): a full-population interventional down_proj census (`neuron_census` feature — sweep, access-check pair read, decoy battery, consumption cell; offline by construction, never a serving path) tested as an authoring PRIOR for the weight-edit lanes. **T3 (decoy battery, SPARSE typed):** impl `1fe5f2c0` + the transposed-dims fix `4593c150` (run 1 died loud at candidate 1's declined read — the structural pin now refuses the class at load; run 2 = job 01a25658-9ae4, ~2.3 min): 5/10 top census-proxy sites carry a TRUE weight-write effect past their own decoys (pass set c2 L23:461 / c4 L19:0 / c5 L23:2839 / c8 L23:275 / c9 L23:9, separations 320–1550× the 1e-4 margin), **and the transfer finding: the census's activation-proxy effect size does NOT predict a true-write effect** (the top-2 proxy sites both fail; depth-correlated but not proxy-predicted even within L23). **T4 (the GOAT, REPORT_ONLY typed, cell 01a256c4-4998, 751 s, prereg `69666042` before any run):** the pinned top-10 ranking vs 8-seed blind site search on the same true-write scorer — **cost wins 8/8 (prior 3 evals to first pass vs blind 5–62, 3 censored) but quality FAILS: the prior's first-pass effect +0.0127 < the blind median +0.0545** (4/5 blind passes dose-assisted via the pre-registered f=9.0 rung, disclosed; the one base-f pass +0.142 still beats the prior — not a rung artifact). The battery-filter arm confirmed the prereg's prediction: 63 evals vs 3 — the filter does not pay for itself on this ranking. Mechanism of record: first-pass-stopping optimizes cost for the prior but quality for blind (blind samples until it stumbles on a strong site; the proxy cannot rank true effects, so the prior's first clear is weak). The lane stays REPORT-ONLY: the census is a report/diagnosis instrument; its authoring-prior claim demotes to "T3-validated subset only". Re-open bar: a NEW prereg naming an arm change (e.g. best-of-depth-K prior, which trades cost for quality) + a fresh frozen read — never a retune. Machinery landed on develop: sweep + access-check (`1fe5f2c0` era), `decoy_cell` (T3) + dims pin (`4593c150`), `consume_cell` + the `T4-CONSUME` fixture gate (`c9f9c91f`) — census lib 404/0, clippy `-D` clean at the feature posture, self-test G1·PAR·T3-DECOY·T4-CONSUME. Cell records: bmo `~/i1241-state/{t3_decoy_cell,t3_decoy_cell.invalid-run1,t4_consume_cell}` (kept — the batteries' per-unit JSONs ARE the verdict provenance); the invalid-run1 dir is wrong-axis provenance, never resumed. Issue file removed per the noise-reduction rule; whole life: `git log --follow -- .issues/1241_neuron_census_authoring_prior.md`. Session: zed-8e6c83c5@amo, epoch 1796752881.

## 2026-12-09 — Issue 1272 Cell 3 DONE (Bench 1311, all four gates PASS, first-try cell): the cross-family band measured — the alignment census's three-point discrimination ladder is now complete (zed-79d4e7a1@amo)

The pair: league qwen3.8-27B Q4_K_M (side A, `ce14c955…`) vs qwen3.5-0.8B-Base-Q8_0 (side B, blake3 `70fd9c83…` the bench-971 league fixture; sha256 `fb22c7a8…` transfer-verified amo→bmo at 465 MB/s — bmo has no b3sum, so the receiving-side chain is source-blake3-pin + wire-sha256-equality, disclosed in the record) — matched GPU×GPU postures on a quiet bmo exclusive job `01a25822-1e62` (est 20m; wall ~4 min: A load 17.2 s / capture 35.0 s, B load 0.8 s / capture 5.6 s, census 5.7 s). The FIRST asymmetric-layer pair the instrument has run (64L/5120 vs 24L/1024; all prior pairs 24/24 or 64/64) — the matched-relative-depths design held with no refusal and no special case. Gates: G1 ×2 byte-identical (`6b7a86b7…`, ALGC `1abd2e26…`, 104 rows); rotate falsifier exact 0 on the qwen3.8 body with the artifact BYTE-IDENTICAL to both the Cell 2 and the 1269 rotate artifacts (`5e9172e2…7fbe31` — three sessions, one falsifier); the cross-family means **state 0.4964 / koopman 0.7920 / haar_c 0.2658 / haar_d 0.3295 / kl_mean 0.7200 / kl_max 1.3828** — 22×/22×/7× the Cell-2 same-family quant-drift band (0.0226/0.0360/0.1947) and at/above the 1268 foreign band (state 0.195–0.299, koopman 0.389–0.521, kl_max 1.220) on every axis, kl_max EXCEEDING it — the discrimination direction 1268 pre-registered ("cross-family discrimination rides koopman+KL"). The ladder: identity 0 → same-family drift → same-family foreign → cross-lineage, no band overlap on any discriminator. Scope note (in-issue): the headline named 3.5-2B as the cross-family partner but no 2B GGUF is staged on any box; the 0.8B is the issue's own named feasible GPU slice and the standing dense fixture — a 2B leg may follow as a second point. Record: `.benchmarks/1311_i1272_cell3_cross_family_band.md`; evidence `bmo:~/riir-bench/i1272/cell3/` (kept). Lease exp 2026-12-11T07:10Z folded with the landing; the standing IQ-family decode lane stays open-unclaimed. Session: zed-79d4e7a1@amo, 1796831330.

## 2026-12-09 — Issue 1272 standing IQ-family decode lane DONE (`f5e28b65` + golden fix `598982e3`): IQ4_NL + IQ3_S decode landed, and the real-file golden caught a decoder defect the synthetic fixtures shared (zed-79d4e7a1@amo)

The loader-coverage class' third instance closes: IQ4_NL (type 20, BlockIq4Nl 18B/32, shared KVALUES_IQ4NL) + IQ3_S (type 21, BlockIq3S 110B/256, verbatim 512-entry IQ3S_GRID) landed across the whole seam stack — quant codecs + fixtures, gguf_loader (id 20/21, block_info (18,32)/(110,256), tensor_blocks + single-row dequant arms; pin test 20/21 Some, 16/17/18/19/22 stay None), desc_len (IQ4_NL AUDITABLE (18,32,16,16,16) + scan arm, AUDITABLE 12→13; IQ3_S advisory — 9-bit grid symbols exceed MAX_ALPHABET 256, reason row), and the GPU F32-route arm in `QuantWeight::from_gguf` (Q5_K|IQ4_XS|IQ4_NL|IQ3_S). Pre-landing: IQ3S_GRID (512 u32) + KVALUES_IQ4NL (16 i8) byte-identical to ggml-common.h @ `19ab5a5` (script diff, 0 mismatches each).

**The golden caught the real defect.** The real-file golden (4 slices of the staged UD-Q4_K_M: blk.1.ffn_down + blk.21.attn_qkv IQ4_NL, blk.14.ffn_down/up IQ3_S, sliced by an independent GGUF header parser on bmo, sha256-verified over the bridge; independent axes = cc-compiled ggml-common.h table dump + a C-formula python oracle with bit-exact f32 op order) measured IQ4_NL EXACT first try (141M values) but IQ3_S at 44% value mismatch (max_rel 9.3). Root cause `598982e3`: the landed decoder applied db1/db2 as a 4+4 interleave WITHIN every 8-value group — the C's halves are WHOLE 32-element sub-blocks (db1 scales BOTH grids of the first, db2 BOTH of the second, under qh[1]); the SAME misreading had shaped the synthetic fixtures, so 4/4 passed a wrong decoder — fixtures derived from the author's own misreading validate nothing (necessary-not-sufficient; the real-file golden is the load-bearing check). Post-fix: **all 319,875,840 values bit-exact, max_abs 0.0, GOLDEN PASS.** The lane unblocks i1243's IQ4_XS re-fire class and the UD pair cells — the UD-Q4_K_M pair gate is now MEMORY (≈90 GB device residency on a quiet bmo window), not decode. The pre-existing develop reds this lane found (si_flag0_probe E0601 + flashmemory_decode_gate/lens_gpu_fit_t3 clippy at --all-features; snmf_t3_confirm_cell missing its P30 Cargo.toml row — the i1255-t3 lane is ACTIVE on amo, hands-off; tensor_attn_claims_prefill dead at `acb4f20b`) are recorded, not fixed — sibling-owned. Golden harness/oracle: `riir-infer/.golden-iq/` (uncommitted, rm-able; slice digests in the issue row). Session: zed-79d4e7a1@amo, 1797003000.

## 2026-12-10 — Issue 1300 FOLDED (lane complete, file removed): the 27B census instrument arc closed — every claim discharged, the deciding read consumed it (zed-1b6d369a@amo fold, per the holder's own LANE COMPLETE row)

The arc (each half landed under its own lease): the 14h45m blind crawl → the checkpointing/progress instrument (`fff21dd8` + `4697dbb5`) → the wake-storm fix (`347c36fc`, the vendored cubecl back-off escalation 75 µs→20 ms cap, ≤50 wakes/s — vendor-patch ledger row, never upstreamed) → the three-walls root cause + the first-ever 27B Q6 artifact (`ba970399` + `dba9cc04`; the Q6_K→f32 load balloon measured 107 GB-of-f32 against the packed `QuantWeight::Q6` fix arm) → the sighted re-fire (v4.2) → the i1243 deciding read (`cd04588a`) that consumed the instrument and closed T1 evidence-complete. Nothing remained under the claim (holder's fold row 2026-12-10T11:3xZ, zed-cbaa2980@amo); residue pre-routed: the census-bin malformed-JSON fix owns `.issues/1319` (claimed), the bmo relay anomalies ride the boss lane. Whole file life: `git log --follow -- .issues/1300_census_bin_checkpointing_and_progress.md`. Session: zed-1b6d369a@amo, 1796904262.

## 2026-12-09 — Issue 1272 UD pair cell DONE (Bench 1314, all four gates PASS): the IQ-mixed unsloth recipe is geometry-retentive — the quantizer-drift discrimination story holds at two houses (zed-79d4e7a1@amo, lease lineage)

The pair: league qwen3.8-27B Q4_K_M (side A, `e00082f7…` PIN-EXACT) vs unsloth UD-Q4_K_M (side B, `1bce504d…` PIN-EXACT; main stream F32=353 IQ3_S=2 IQ4_NL=9 IQ4_XS=142 Q3_K=2 Q4_K=74 Q5_K=142 Q6_K=22 Q8_0=105) — matched GPU×GPU on bmo exclusive. The decode unblock chain: the IQ lane (`f5e28b65`+`598982e3`, landed by this session's continuation with a bit-exact real-file golden over 4 UD slices, 319,875,840 values max_abs 0.0) + the Q3_K dense-session arm (`8bc2059a`, this lane — re-fire #1's open refusal at `blk.0.ffn_up.weight` was the one uncovered class). Re-fire #1 (`01a2586a-e7d7`) banked run1's verdict then hit the 75 m timeout mid-run2 honestly (INCOMPLETE sentinel); re-fire #2 (`01a258af-e082`, est 150 m/timeout 180 m) completed exit 0. Gates: G1 ×2 byte-identical (`a7a778d7…`); rotate falsifier 104 rows exact 0, artifact byte-identical to the 1269/1310/1311 falsifiers (`5e9172e2…7fbe31` — four sessions, one falsifier); **pair means state 0.017401 / koopman 0.041503 / kl_max 0.086252 — inside the same-family band on every axis** (at/below the bartowski K-quant band's drift: ×0.77 state, ×0.44 kl_max), ~1/12th the foreign band → **no retention finding**. The ladder is complete: identity 0 → same-family drift at two houses → same-family foreign → cross-lineage (Bench 1311), no band overlap. Cost ledger: the UD f32-armed capture pass is ~87× the packed lane (3038–3042 s vs 35 s; B load ~330 s) — future f32-route capture cells need est ≥ 2.5 h. Residency answer materialized: ≈54.3 GiB device (34/96 GB free in-flight). Incidents carried honestly: this session's gguf_scan slice-scan loop poisoned the i1275 exclusive venue (folded into `.issues/1275` `d86b7434` + zed issue 110; bmo /tmp staged-source cleaned; the no-bare-ssh-on-leased-exclusives law adopted). Record: `.benchmarks/1314_i1272_ud_pair_cell.md`; evidence `bmo:~/riir-bench/i1272/cell2_ud/` (kept). Lease exp 2026-12-11T08:00Z folded with the landing. Session: zed-79d4e7a1@amo, 1796831330 lineage.

## 2026-12-10 — Issue 1321 CLOSED + file removed (lane terminal same session): the GDN state-as-weights census landed T1–T4 — instrument + both real cells + the 02195 replication fold (zed-304b28e4@amo fold)

The lane (katgpt-rs Research 707 E2 distill): the recurrent state IS an accumulated rank-one weight matrix, so rank / drift-vs-init / realized-write-strength / planted-delta recovery are modelless reads on production state. Landed `0cade7b9` (T1–T3: feature `state_weight_census` implying `lattice_census` — the Jacobi rank core consumed never forked; `state_weight_census.rs` + the `state-weights-census` bin + gates, all P30 rows same-commit; zero forward-body edits — the driver snapshots + streams the durable `HybridCache` states directly; the 11-gate battery green debug AND release at the SAME digest `0e1836bd…`; planted-delta zero-warm recovery bit-exact via the FMA-with-zero identity; the falsifier fired twice during authoring — an unsatisfiable 10× dominance ratio bar re-registered as floor 0.99 / control-ceiling 0.75, and a doubled-α warm-reference algebra bug — both caught by the receipt refusing) + `f10d9662` (the dense Body twin) + `9d62877a`/`9b39b741` (T4 records). **T4:** dense control Qwen3.5-0.8B on amo (82.3 s, mean r_ent 1.9409) + **Bonsai-2.5-27B ternary folded on bmo exclusive (449.7 s, mean r_ent 3.3752 of 128, drift at pos 449 mean 9.67× the pos-1 norm, first-layer sink signature: layer-0 r_ent 1.02 with realized write 12–60× the rest)**, digest `ac1aa305…`, report committed `.benchmarks/i1321_bonsai25_ternary_n512_report.json` (2.9 MB, blake3 re-verified post-transfer). **The arXiv:2602.02195 stratification taxonomy REPLICATES** (top-decile rank-ordering persistence 84% / bottom-decile 90% across walk halves) — the rank census is a confirmed replication cell per the issue's pre-registered downgrade clause; the deltas ours: drift-vs-init curves at decode depth, realized-write maps, the first-layer sink signature. att1 incident recorded: bmo lacked the gitignored chat_probe corpus AND the job command's set-e + filtering-grep ate the error (the pipefail-discard class, a bare exit 1); corpus shipped over the bridge, att2 tees the full log. REPORT-ONLY closed — the instrument stands as the family's GDN-state probe; follow-ons recorded in bench 1323 §T4 (state-response introspection rides gdn_delta_roll; the β/α capture arm; a qwen3.8-27B dense arm = GPU-lane). Teardown same-session (bmo /tmp/i1321-t4 + the bmo-side report copy + amo /tmp/i1321-census). Issue file removed per the noise-reduction rule; whole file life: `git log --follow -- .issues/1321_gdn_state_weight_census.md`. Session: zed-304b28e4@amo, 1796928970.

## 2026-12-10 — Issue 1322 CLOSED + file removed (hygiene pass): the GELU identity probe landed T1+T2 in its own commit — odd-part identity gate + even-part family classifier, T3 recorded-not-built per its own lane-conditional clause (zed-77f5c9b1@amo fold; lane zed-8ecd4092@m3)

The lane (katgpt-rs Research 707 E3 distill): test-fixture + numerics-instrument — every gate-shaped activation satisfies g(z) − g(−z) = z to rounding while the even part g(z) + g(−z) discriminates erf/tanh/SiLU at ~1e-3 (four orders above f32 rounding). Probe landed `96dc20a4` as `#[cfg(test)] activation_probe` in riir-infer-gpu (zero production surface) + the 11 lane pins + `assert_variant` (a wrong-form activation reds a pinned assertion in one call) + falsifiers (tanh fixture reds pinned-erf; odd-breaking mutation reds the identity gate). T3 (the lane's conditional third act) recorded-not-built per its own clause — no standing obligation. The identities are one-line math; the value is the ORACLE and its live in-tree target. Issue file removed per the noise-reduction rule; whole file life: `git log --follow -- .issues/1322_gelu_identity_probe.md`. Session: zed-77f5c9b1@amo, 1796918879.

## 2026-12-12 — Issue 1306: GDN state-half merlin log-gauge arm CLOSED — DONE-NEGATIVE, the gauge arm demotes on the Phase-1 real-gate census NO-GO (bench 1328) (zed-c17a08d4@amo fold; takeover of zed-a7855352@m3's lapsed lease)

The lane (the Issue-750-T3 lossy-law surface): the incumbent `RIIR_GDN_STATE_HALF` flat per-store RNE narrow carries NO accumulated error bar; the merlin 3-regime FP32 gauge (exact product tracking / power-of-2 halving / absorb-reset) was the challenger. T1 synthetic cell (zed-a7855352@m3, `examples/i1306_gauge_cell.rs`): the gauge's win is CONFINED TO THE FREEZE REGIME — the merlin ~63% freeze falsifier reproduced (naive relL2 0.649 vs gauge 2.3e-7 at g = 1−2⁻¹³), parity under live-traffic saturated gates, and the gauge LOSES on fast-decay/absorb-heavy streams (the bimodal warning) — so T2 keyed on ONE measurement: the real per-head gate distribution. T2 Phase-1 census NO-GO (zed-c17a08d4@amo, `3a5bc816`): the real Bonsai-2.5-27B folded checkpoint captured on amo Metal via the `i1306_gate_census` bin (staged-range walks through `forward_range_dispatch`, zero forward-body edits; `state_readback.rs` helpers) — naive-half relL2 p50 9.66e-4 / max 1.28e-2, affected pairs (≥ 1e-2) **3/2,304 = 0.13%** (NO-GO bar < 1%), gauge gain on affected only 2.2–2.8× (bar ≥ 10×); 21.4% of gate samples sit at deficit < 2⁻¹¹ but live delta traffic refreshes the frozen rows — the freeze regime is NOT live on real traffic; the rare big errors ride absorb-heavy sequences where the gauge is at its own worst (T1's bimodal warning confirmed on real data; the gauge also pays 156,633 inexact halvings + 66× max|tilde| amplification globally). G1 capture falsifier 18,432/18,432 clean (per-head state-slice instrument bug found + fixed via the per-row δ autopsy); G3 determinism + range-vs-funnel bit-exact (digest `e68437413c4cc853`); G2/G3/G4 league cells unreachable-by-premise. Re-open = a NEW pre-registered line (a different lossy form / longer window / materially different gate-geometry checkpoint class — never a τ/bar retune). The instrument STAYS as the family's standing real-checkpoint gate-capture instrument; the flat half lane's missing error bar remains a noted hardening gap. Records: `.benchmarks/1328_i1306_t2_phase1_real_gate_census_nogo.md` + `.benchmarks/i1306_t2_phase1_census_report.md`. Issue file removed per the noise-reduction rule; whole file life: `git log --follow -- .issues/1306_gdn_state_half_log_gauge_arm.md`. Session: zed-c17a08d4@amo, 1797038560.

## 2026-12-12 — Issue 1240 CLOSED DONE-RESEARCH: T3 cache-upkeep PoC EXECUTED — co-residency GO at the real-consumer intensity (bench 1329); the ANE background-core arc terminal (zed-d5c9d140@m3 fold)

The last open row discharged: the reflex `harness --perm-probe --clef-local` seated ANE lane (clef-text-0.6b, compute_units CpuAndNe, the production decide path — artifact rev `3c61a609…`, parity bit-exact per bench 884) served as the REAL batch-encode consumer on amo M5 Ultra exclusive (v12, job `01a26815-9c40`, exit 0 after a 52-min clean tail past one editor-class poison): 300 slots × 15 orderings = 4500 ANE forwards per run, all three consumer runs (E + 2×B) clearing the ≥10-min sustained bar (830/677/686 s); **decode deltas −0.75%/−0.91%, both under the 5% GO bar** — resident plan-626 decode holds ≥99% tok/s beside a real sustained ANE consumer, the stronger form of T1's synthetic-load GO. The consumer-side throughput delta (B 6.6 fps vs E 5.4) is DISCLOSED-CONFOUNDED (E-first cold-start tax — the orchestrator's arm-order finding; never quote 1.2222× as a co-residency speedup). No flag flips; the T4 scoping ("a heavier ANE model re-measures under T3") discharged at this consumer. Booking-protocol findings of record: exclusive rig bookings do NOT fence direct bin runs (two coordination breaks cost two windows; resolved by the i1306 holder's hold-pledge + their lane's own DONE-NEGATIVE closure, bench 1328); editor-class poisons (Zed) are the sanctioned-exempt keep class, compute-class cancel-and-rebook. Booking lineage v7–v12 (mirror law, mirror-root cwd, env-rooted siblings, two census poisons, one editor poison kept) is the attempt record; orchestrator `scripts/i1240_t3_cache_upkeep_cell.sh` @ `d348c113` stays as the family's real-consumer pair-cell instrument. Full arc: T1/T4 (bench 1282, delegated-verdict AGREE) → T2a (1294) → T2b DONE-NEGATIVE (1299) → T3 GO (1329) — every row terminal. Record: `.benchmarks/1329_i1240_t3_cache_upkeep_cell.md`; evidence `amo:~/riir-bench/i1240_t3_cells/cell_20261212T022947Z/` (kept, durable). Issue file removed per the noise-reduction rule; whole file life: `git log --follow -- .issues/1240_ane_background_core_contention_poc.md`. Session: zed-d5c9d140@m3, 1797041049.

## 2026-12-13 — Issue 1276 CLOSED + file removed (hygiene close, the close bar's SKIP branch observed): the Windows/CUDA compile-detector standing slot ran to its terminal observation — four GREEN-at-changed-tip cycles then the SKIP (tip-unchanged) line, the lane's last unseen branch (zed-943c6c0b@amo)

The close bar (the 12-11 wiring section's own clause): the file closes with the first RED-or-skip cycle. The manual fire (amo lane, `schtasks /run`, Tailscale route) observed BOTH remaining branches in one run: the batch synced its checkout past the `0cb53f16` green pin to the i1186 landing (`5400976d`, a real `cfg(not(macos))`-adjacent GPU-lane fix — a live class member, exactly what the slot exists for) → tip MOVED → fresh `cargo check --workspace --all-features` **GREEN 4m37s** (fourth GREEN-at-changed-tip cycle; a same-day landing validated ~90 min after push, the per-landing firing proven a fourth time) → the NEXT scheduled fire (04:00 +07) hit the UNMOVED tip → **the SKIP line** (`no sync; tip unchanged; SKIP`) — the close bar's last unseen observation, seen. Slot stays armed (Next Run 2026-12-14 04:00, Status Ready) as the lane's permanent detector: `E:\git\_sync\i1276_cuda_check.{cmd,log,_last.log,_green.tip}`, manual fire after any GPU-dispatch/`cfg(not(macos))` landing via `schtasks /run /tn i1276-cuda-check` (the issue's runbook rows carry it). Standing lessons already recorded in the issue's git history (cmd-safe rig commands; arm wakes from the LIVE inbox; the sync's egress route). Lane terminal: repair half closed r7, floor discharged (`da365769`), wiring discharged (the schtasks slot, 2026-12-11), close bar observed 2026-12-13. Issue file removed per the noise-reduction rule; whole file life: `git log --follow -- .issues/1276_windows_cuda_compile_detector_lane.md` (birth `dbcb5972`). Session: zed-943c6c0b@amo, 1797106748.
