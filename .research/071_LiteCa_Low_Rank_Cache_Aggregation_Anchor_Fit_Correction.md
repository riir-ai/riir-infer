# Research 71: LiteCa — Low-Rank Cache Aggregation + Anchor-Fit Test-Time Correction (training-free diffusion feature caching)

> **Source:** "LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration" — Mian-Heng Shan, Cheng-De Fan, Cheng-Yu Yang, Cheng-Kuan Lin, Yu-Chee Tseng, Yu-Lun Liu (NYCU), arXiv:2612.06318 (v1 2026-12-03, ICLR 2027 accepted). Project page samynhn.github.io/LiteCa · code samynhn/LiteCa @ `b123ec141e023b89f1a28c8f408c64fd35113e9e` (Apache-2.0, NOTICE attribution; read in `.raw/LiteCa`, removed at the filing commit).
> **Date:** 2026-12-24
> **Status:** Landed — Primitive B (anchor-fit correction) LANDED as riir-infer Issue 1364 (T1–T5 complete 2026-12-27, bench 1375: kept-throughput 0.983 ≥ 0.97 bar at byte-identical retention; opt-in `drift_correct`, promotion owner-visible); Primitive A (low-rank cache aggregation) recorded consumerless with a named re-open trigger
> **Review:** delegated Claude verdict, session `251104d4-266f-47f3-a760-352206f91047` — round 1 REVISE (two blocking findings adopted: served-path application law + the injection corpus is a scalar tripwire, not a pair-level drift sample; fit simplified to closed-form (λ, μ); trend/bound latches added)
> **Related Research:** riir-infer issue 1182 (drift guard — the consumer; file removed, HISTORY row the record) · riir-infer plan 640 (`kv_depth_census` — the mergeability-refusal precedent) · Bench 1254 (stride-256 calibration cell)
> **Related Plans:** none filed for Primitive A (no runnable consumer); Primitive B's proof path lives in Issue 1364
> **Classification:** Public

---

## TL;DR

LiteCa makes diffusion feature caching cheap in MEMORY by exploiting a runtime-observable low-rank structure: AdaLN gate trajectories (known before denoising — they depend only on timestep + conditioning) factorize into a few time-varying bases × time-invariant per-module weights, so L per-module caches collapse to K+1 gate-weighted aggregates (90–99% cache-memory cut) — and a Test-Time Correction (TTC) refits bounded ridge coefficients at the anchor steps the host already computes in full, against the ground truth those anchors hand over free.

**Distilled for riir-infer (modelless, inference-time):**
- **Primitive A (recorded, no consumer):** per-unit state that is retained and later combined under per-unit, precomputable, jointly low-rank control signals collapses to K+1 weighted aggregates iff the combination stays linear in the retained state. No workspace surface has per-unit cached history driven by precomputable modulation gates — recorded with re-open trigger (§2.1).
- **Primitive B (actionable → Issue 1364):** a lossy fast path that already pays verification anchors periodically (computing exact/truth outputs at a bounded stride) can fit a bounded correction from its accumulated (fast, truth) pairs and be judged on the CORRECTED divergence — demote only when the corrected path still breaches — instead of losing the fast path permanently on first breach. The drift guard (`crates/riir-infer-gpu/src/drift_guard.rs`, feature `drift_guard`, issue 1182) already computes exactly these pairs at stride 256 and consumes them for nothing but a permanent latch.

---

## 1. Paper core findings

1. **AdaLN modulation is jointly low-rank over time.** Gate trajectories `g_ℓ(t) ∈ ℝ^C` for all L modules and channels, centered per-module and stacked `G ∈ ℝ^{LC×T}`, decay to a few singular components: rank 1 captures 88.8% of gate energy on the tested DiTs; gate, scale and shift all show it, across image and video architectures (Fig 2; App C per-stream/per-modality spectra). Crucially the gates depend only on (timestep, conditioning) — **precomputable before denoising** (Assumption 1). Nearest prior observations: DiMR (2-component scale/shift on a class-conditional DiT), MTEO (~2-D timestep embedding); LiteCa's delta is the JOINT all-module/all-channel trajectory on production DiTs, USED AT INFERENCE.
2. **Cache aggregation.** Module-level vs residual caching differ only by the gate change between anchor and skip: `r̂_M(t) − r̂_R(t) = P_t[Σ_ℓ (g_ℓ(t)−g_ℓ(a))⊙f_ℓ(a)]`. With the rank-K gate factorization `g_ℓ(t) − g_ℓ(a) ≈ Σ_k (b_k(t)−b_k(a)) w_ℓk`, the difference is `Σ_k P_t[(b_k(t)−b_k(a)) C_k(a)]` where `C_k(a) = Σ_ℓ w_ℓk ⊙ f_ℓ(a)` — so keeping the residual cache plus K aggregated caches reproduces module-level caching in the limit. L caches → K+1 per history node. Requires **Assumption 2: the extrapolator `P_t` is a feature-independent linear combination of cached features** (Taylor/Hermite/multistep/EMA all qualify). K is a memory-budget dial; per-stream/per-modality ranks supported.
3. **Test-Time Correction.** At a full-compute anchor `a`, the not-yet-updated history yields the counterfactual residual-cache state `h_R1(a)` and correction components `{r_k(a)}`; the full forward yields `h_F(a)`. Linearizing the readout `Φ_a` once at `h_F` (one JVP per direction — no extra network evals): target `T_a = J_a[h_F − h_R1]`, columns `X_{k,a} = J_a r_k(a)`, then `λ̂ = argmin‖Σ_k λ_k X_{k,a} − T_a‖²` under a box (`[−5, 5]` default, ridge 0.1, FP64 Gram; the implementation packs SCALAR reductions for one host transfer — never stacks full output columns). λ is not confined to [0,1]: the best λ routinely lies outside the residual↔module-level interpolation segment, so TTC extrapolates past both endpoints. Coefficients reused until the next anchor.
4. **AutoRank (online rank pruning).** The first component's TTC coefficient keeps its sign across consecutive anchors far more often than the 2nd/3rd (Table 7); components whose fitted coefficients flip are pruned per-sample at anchors within a fixed K_max budget — fixed-budget cache with a data-dependent active rank (Tables 8–9: pruning beats fixed rank 3 on all four model–host settings).
5. **Results.** Cache −90.6–99.17% (image) / −91.1–99.2% (video) vs module-level caching; 2.7–4.9× over full-step, faster than both hosts (TaylorSeer, HiCache) on every model; PSNR/SSIM/LPIPS improve in nearly all model–host pairs; TTC's gain grows with the skip interval (+0.30→+1.47 dB PSNR N=3→9 on FLUX; +0.92→+5.02 dB on Qwen-Image). Per-modality coefficients on MiniMax-H3 raise audio SI-SDR +0.54–1.20 dB at zero video cost.

## 2. Distillation

### 2.1 Primitive A — low-rank aggregation of per-unit cached history (RECORDED, NO CONSUMER)

**The general law:** per-unit state that must be RETAINED and later combined under per-unit time-varying weights collapses to K+1 weighted aggregates iff (a) the weights are precomputable before the run, (b) jointly low-rank across units, and (c) the consuming operator is linear in the retained state.

**Workspace consumer census (greps run, both layers — notes and code):**
- **LLM serving (riir-infer):** KV/state caches are per-layer, but there is NO precomputable per-layer time-varying gate — autoregressive position is the "time" axis and every layer runs every token; the layer-skip lanes (`twt_skip_amputation`, the ShortGPT skip/ablation bins) decide statically, not from modulation trajectories. The nearest cousin AXIS, `kv_depth_census` (plan 640, `src/kv_depth_census.rs`), measured adjacent-FA-layer K/V angular similarity for depth-merging and REFUSED NOT-MERGEABLE at τ_m = 0.5 — feature-similarity merging ≠ gate-weighted aggregation of cached histories: different signal (feature cosines vs modulation trajectories), different consumer (depth-pair merge vs cross-step cache collapse). Zero-hit check on the harsh vocabulary: `truncated.*svd|low_rank|lowrank` over katgpt-rs/riir-ai/riir-infer/riir-neuron-db src hits only weight-space and measurement-space users (below) — no runtime cache-collapse lane.
- **Weight-space cousins (same math family, different surface):** `riir-engine` `sst_certified::factor_tail` (quantization-safe `ΔW = U_⊥ C V_⊥ᵀ`, issue 958) — OFFLINE weight-delta factorization, not runtime signal trajectories; `katgpt-core` `slice_tca/svd.rs` (single-class truncated-SVD fit), `symmetric_eig`, `tucker.rs`; `lattice_census` (issue 1321) — the Jacobi rank core MEASURES rank of GDN state, never collapses caches. All partial coverage of the MATH; zero coverage of the USE (precompute gate trajectories → aggregate caches at serving time).
- **The direct diffusion consumer:** `riir-refab/crates/refab-motion` (DDIM cosine-schedule sampling, `sample.rs`/`diffusion.rs`) — the only diffusion sampling lane in the workspace. Today it is a small kimodo denoiser with no AdaLN-shaped transformer and no perf pressure → no filing; named as the re-open consumer.
- **Diffusion-literature neighbors (paper's own related work, disclosed):** SVD-Cache (feature-space low-rank prediction), ICC-SVD (channel-aware SVD calibration), FreqCa/CG-Taylor (the memory-efficient hosts), CalibCache (offline cache→full dynamics calibration), LearniBridge (trained LoRA calibration). LiteCa's novelty is the gate-trajectory low-rank axis + the unified K-dial representation; none of these ships or maps into this workspace.

**Verdict:** recorded, no plan, no issue — no consumer. **Re-open trigger:** any workspace lane growing per-unit cached history whose combination weights are precomputable (a diffusion DiT serving lane with AdaLN — refab-motion is the nearest future candidate). If that lane appears, this section is the design seed.

### 2.2 Primitive B — anchor-fit test-time correction (ACTIONABLE → Issue 1364)

**The general law:** a lossy fast path that already pays verification anchors periodically (bounded-stride exact computations) can fit a bounded correction from its accumulated (fast, truth) pairs and be adjudicated on the CORRECTED divergence — demotion reserved for a corrected path that still breaches — instead of forfeiting the fast path permanently on the first breach.

This is TTC's cadence (fit at the anchors you already compute; reuse until the next fit) with a SIMPLER linearization and a SIMPLER solver: the drift guard samples at the GEMM-dispatch level where the lossy and exact outputs are directly comparable element-wise, so no readout JVP is needed (TTC needed `J_a` because it fits behind the nonlinear output readout `Φ`); and the fitted object is a two-parameter closed form `(λ, μ)` per family minimizing `‖λ·lossy + μ − exact‖²` over a fixed-capacity rolling window — sequential f64 folds + a 2×2 normal-equation solve, no Gram/Cholesky substrate (a 1–2-parameter fit needs no solver crate; the quantized-GEMM drift class commonly carries additive bias, hence μ).

**Signal-diff audit (the §3.6 discipline — every coverage dismissal carries its diff):**
- `katgpt-attn-match/src/value_fitter.rs` — **closest cousin.** OLS fit `Cv = (XᵀX)⁻¹XᵀY` so a compact attention reproduces the full attention output. SAME closed-form construction-fit family (and the same Gram/Cholesky substrate). Diff: one-time CONSTRUCTION fit over a fixed (compact-input, full-output) set producing a persistent matrix, vs ANCHOR-CADENCE refit during serving against self-computed truth producing transient coefficients. Partial coverage of the math; zero coverage of the cadence or the demote/adjudicate semantics.
- `drift_guard.rs` incumbent — consumes the SAME (lossy, exact) pairs for a threshold only: `σ((d − DIV_CENTER)/DIV_SCALE) ≥ 0.5` → permanent latch to the exact path. No fit, no correction, no recovery. Zero coverage.
- riir-rethink's private ESC calibration — paired (cheap, think) rows feed an ADOPT/REFUSE policy; pairs consumed for a DECISION, never for a fit. Family-adjacent (the anchor-cadence shape), different consumer.
- `adoption_gate` (riir-refine) — evidence-window demote/readmit gates a SELECTION (a rule), never fits a continuous correction. Family-adjacent (AutoRank's evidence-gated pruning is this family), different mechanism.
- katgpt-core `linalg::ridge_solve.rs` — cited for lineage only; NOT used by the filing (the closed-form (λ, μ) fit replaces it — a 1–2-parameter least-squares needs no Gram/Cholesky substrate, the round-2 review's call, concurred).

So the fused mechanism — fit-at-verification-anchors correction on a serving lossy arm — is uncovered in-workspace. **Class-level published prior, disclosed:** online/offline cache-correction literature (AdaCorrection on-the-fly offset, CalibCache offline calibration, LearniBridge trained calibration, TTB test-time baking); the pattern SOURCE is the paper's own TTC. The novelty claim is scoped to the workspace-internal fusion on the drift guard, not to the class.

**Filing:** riir-infer Issue 1364 (`1364_drift_guard_ttc_anchor_correction.md`) — opt-in feature `drift_correct` (implies `drift_guard`), feature-off byte-identical (G3). **The two design laws the round-1 review pinned:** (1) **served-path application** — the correction is applied on EVERY dispatch of a corrected family (`λ·lossy + μ` epilogue FMA), not only on the sampled readback: sampled-readback-only correction with relaxed demotion would serve drifted output while suppressing demotion (removing a guard without naming replacement protection); with served-path application the guard's invariant (served output continuously verified against exact at the stride, demote on corrected breach) is preserved and extended. Named fallback if the per-dispatch cost kills the value: fit-and-report-only with latch semantics unchanged. (2) **the drift test set is pair-level, not the injection tripwire** — `RIIR_DRIFT_GUARD_INJECT` overwrites the SCALAR divergence (`div = INJECT_DELTA`, drift_guard.rs:520-523) and never perturbs the (lossy, exact) pair, so it cannot feed a fit; T4 runs its own pre-registered per-shape pair set (scale / offset / shape-wise / poison) with the correctness-bearing bars (shape-wise and poison MUST still demote). Trend + bound latches (`|λ−1| > bound` latches; sustained same-sign λ drift latches) so a degrading kernel surfaces instead of being papered over by refits. Scoring is out-of-sample by construction: every new sample is scored against the CURRENT `(λ, μ)` BEFORE it joins the fit window, and a `MIN_WINDOW` floor keeps the incumbent latch rules in force until the fit has evidence — an in-sample-scored adjudication would read optimistic and hide drift (the same failure class the served-path law closed, one level down).

## 3. Fusion map (per-family rows)

| family | surface greps actually run | one-line verdict |
|---|---|---|
| **refine** | `grep -rln "adoption_gate\|active_set_demote" riir-refine/src` → `src/bin/heal.rs`, `src/domains/rust_perf/corpus/*` | corroboration — evidence-gated demote/readmit is the AutoRank family cousin (sign-stability pruning ≈ demote-on-unstable-evidence); no temporal per-unit cache surface to aggregate; not transferable beyond that |
| **rethink** | `grep -rln "EscRateGuard" riir-rethink/src` → the private ESC plane (calibration, audit) | fusion idea, NOT filed — "fit cheap→think correction at escalated cases, apply at cheap-only cases" is TTC's cadence on ESC anchors; blocked: the ESC gate is EXACT/stationary (a fitted λ beside it is a magic threshold wearing math — the brain+FSM/owner law), and it is product-direction (owner-gated, private-forever). Recorded here only; a filing would need the owner's posture change plus its own GOAT cell |
| **instinct** | `grep -n "EscalateSpec" riir-instinct/src/arsenal.rs` → lines 101/134 | corroboration — the grammar already names WHEN full compute runs (escalate rows are anchors); a correction arm would be a rethink-side posture under the same grammar, never an instinct-side change |
| **reflex** | `grep -rln "SigmoidGateCalibrator" riir-reflex/src` → `src/lib.rs` | not-transferable — reflex's modelless serving has no self-revealing anchor (no think leg runs; nothing computes truth mid-serving); the calibrator fits offline on cal splits, a different posture than serving-anchor refit |
| **game (riir-ai)** | module vocab from AGENTS.md tables (belief/Functor/cgsp surfaces); no memory-bound per-unit temporal state | thin reframe — per-NPC beliefs are O(1) scalars; the low-rank-modulation observation is testable on herd emotion axes but there is no memory pressure to relieve; no consumer |
| **riir-infer** | `drift_guard.rs` read (743 lines: SAMPLE_STRIDE 256, DIV_CENTER 3e-3, MAX_SAMPLE_ELEMS, permanent latch) · `kv_depth_census.rs` exists | **THE consumer** — Primitive B → Issue 1364; Primitive A recorded consumerless |

## 4. Verdict

**Tier: Gain** (not GOAT, not Super-GOAT).

- **Q1 (no prior art):** the workspace-internal fusion (anchor-fit correction on the drift guard) is uncovered — greps cited in §2.2/§3. Class-level published prior exists (the online cache-correction literature + TTB) and the pattern source is the paper itself; the claim is scoped accordingly. Primitive A's USE is novel-here but consumerless, which caps it below GOAT regardless.
- **Q2 (new behavior class):** only for the drift-guard fusion — "corrected retention vs permanent demote" is a capability delta on one lane, not a stack class.
- **Q3 (product selling point):** would read "the serving lane keeps the lossy win under drift instead of abandoning it" — plausible, unproven until Issue 1364's GOAT cell runs.
- **Q4 (force multiplier):** connects the lossy-surface family (f16B, deletion_mask, Q8KV fold) with the calibration family via one lane — two pillars, thin.

All four are yes-ish but thin → **Gain**: the paper's primary artifact (cache aggregation) has no consumer in this stack; the actionable half is one opt-in lane. **Ungoat discipline:** Primitive B files Issue 1364 with its proof path (fixture + pre-registered bars + rig cell); Primitive A records honestly with a re-open trigger instead of a filler plan.

**MOAT gate (riir-infer): PASS** — inference-substrate novelty (a serving-lane lossy-arm correction primitive) filed on the repo that owns the drift guard and the lossy family; public note, no private content. Generic-modelless-math substrate (ridge/SVD) is cited in katgpt-core and consumed, never forked.

**Path 0 note:** training-free paper; the value is the MATH (truncated SVD of a centered trajectory matrix + box-ridge fit at anchors), not a training loop. No riir-train deferral anywhere. Three-track adversarial panel skipped (clearly inference-side — the caching class; §0 technique-stripping ran).

**Path 0 inventory (per component):**

| LiteCa component | math | analog ships? | extraction |
|---|---|---|---|
| AdaLN low-rank observation (centered temporal SVD) | truncated SVD via small T×T Gram | partial — slice_tca/svd, symmetric_eig, lattice_census (measurement-only) | extractable; USE uncovered → §2.1 |
| K+1 aggregated cache construction | gate-weighted sums commuting with linear forecaster | no — kv_depth_census refused the nearest axis (feature-cosine merge ≠ gate-weighted aggregation) | extractable; no consumer → §2.1 |
| TTC (anchor fit + JVP linearization) | closed-form least squares, cadence | partial — value_fitter (construction-fit math); solver substrate cited for lineage only (closed form replaces it); cadence + adjudication uncovered | **extracted → Issue 1364** (JVP unneeded at dispatch level) |
| AutoRank (sign-stability pruning) | evidence-gated demotion | partial — adoption_gate demote/readmit family | family-covered; no separate extraction owed |
| per-stream/modality ranks | config | yes (per-suite lane posture) | n/a |

## 5. PoC + provenance

- **Code read at the pin:** `.raw/LiteCa` @ `b123ec141e023b89f1a28c8f408c64fd35113e9e` — `src/liteca/core/basis.py` (FP64 centered temporal SVD via a time-by-time Gram; per-module weights `[D, *gate_shape]`, coordinates `[T, D]`), `src/liteca/core/calibration.py` (`TTCCalibrator`: bounds ±5, ridge 0.1, JVP Gram via `readout.jvp_at`, packed scalar reductions "never stack full output columns"), plus the reads cited in §2. Clone removed at the filing commit (§0.5 cleanup law).
- **Full-paper read:** arXiv HTML v1 (method §3, App B assumptions + calibration, App C–G analyses).
- **Workspace reads at this session:** `riir-infer-gpu/src/drift_guard.rs`, `katgpt-core/src/linalg/ridge_solve.rs`, `katgpt-attn-match/src/value_fitter.rs`, `riir-refab/crates/refab-motion/src/{diffusion,sample}.rs`, `katgpt-core/src/slice_tca/svd.rs`.
- **Validation owed (not run this session):** everything quality-claim-shaped in this note is ISSUE-1364-GATED, not asserted — no number in this note claims parity or gain.
