# Research 60: SCoL — Self-Consolidating Language Models (Test-Time Consolidation Distilled)

> **Source:** [Self-Consolidating Language Models: Continual Knowledge Incorporation from Context](https://arxiv.org/abs/2605.07076) — Zekun Wang, Anant Gupta, Zihan Dong, Christopher J. MacLellan (Georgia Tech), 2026. Paper page (illustrated edition): ndrsn0208.github.io/blog/self-consolidating-language-models, 2026-09-25. No code release noted.
> **Date:** 2026-12-18
> **Verdict:** Claude reviewer AGREE round 2 (session 33b4784f-bd28-4c1b-8e81-3768046bedd4; round 1 REVISE — five fixes folded: Fisher arm made primary, squared-difference estimator pinned, strict bar vs uniform last-k + random-k control, premise-strength paragraph, Phase-2 ledger decoupled). Round 1 round-1 fix evidence in the same session thread.
> **Status:** Active — Gain. PoC filed: `.issues/1339_scol_modelless_consolidation_poc.md`
> **Related Research:** riir-train Research 401 (SEAL — the parent framework, routed training-side), katgpt-rs Research 435 (latent-layer consolidation gate), katgpt-rs Research 062 (SHINE hypernetwork — SEAL comparison), katgpt-rs Research 233 (Attention-Matching KV compaction — same author lineage)
> **Classification:** Public

---

## TL;DR

SCoL is the SEAL follow-up: instead of learning *what* self-edit data to generate, it meta-RL-trains the model to emit *where* to adapt (a list of up to B=10 Transformer layer indices per context), attaches LoRA adapters to the selected layers, commits the best of K=10 candidates by an acquisition-minus-forgetting reward, and merges the winner into running weights — a stream of contexts consolidated into parameters with no retrieval at inference. Headlines: SQuAD immediate 35.4% / retention 20.5% vs SEAL-continual 13.7% / 1.3%; learned selections align with layerwise diagonal Fisher information (recall@k 45.1% vs 35.7% random); the forgetting reward is what stabilizes retention (without it retention decays monotonically).

**Distilled for riir-infer (the write-lane consumer):**

The trained artifact is the *selection policy* (IPO over a drifting model state). But the paper's own analysis shows the policy is chasing a **closed-form signal**: sparse selections that track layerwise Fisher information. The test-time half of SCoL decomposes into components our stack can run without any policy training — and the one component with no shipped analog in this workspace is precisely **automatic site selection for consolidation writes**: the closed_form_write cell (Issue 1189) takes explicit `--layers` (authored battle positions, plan 637), and no importance-by-gradient signal exists anywhere in the workspace (grep: only Fisher-Yates shuffle + Fisher-z conditional independence). The fusion: **training-free importance-rank site selection + a sequential retention ledger for the fact-write lane**, with SCoL's likelihood-reward shapes (ΔLL acquisition, normalized degradation retention) as the verification vocabulary.

---

## 1. Paper Core Findings

1. **Continual context consolidation formalized**: reward `r = u(θ'; c_t) − λ·f(θ'; D<t)` — acquisition of the current context minus degradation of past consolidated material, each measured against a per-context first-consolidation baseline. Meta-RL over a *drifting* policy: every committed update changes the model that generates the next selection, so the outer loop (IPO, β=0.5, preference pairs from K=10 candidate scores) trains the round-start policy, not the drifted end state.
2. **Two reward regimes**: supervised (QA accuracy vs cached per-passage baselines) and sparse/intrinsic (Δlog-likelihood of the current context; forgetting = mean fractional LL degradation on past contexts, normalized per-passage by pre-adaptation LL then rescaled by the mean — so no passage dominates the retention signal by its baseline entropy).
3. **Results**: SQuAD stream (100 passages): SCoL 35.4% immediate / 20.46% retention; λ=0 variant 34.3% / 14.6%; SEAL-continual 13.7% / 1.3%; fixed last-10 control 28.8% / 20.1%; middle-10 25.3% / 19.8%. LongBench v2: SCoL 42.3% short (16k–32k, best), 37.0% long (32k–64k, beats Sequential-FT 23.0%, loses to Batch-TTT 41.5% — batch access wins when full context is available; SCoL's value is the online no-full-context setting). Meta-trained on short streams generalizes to 2× longer.
4. **Fisher alignment**: learned selections reach recall@k 45.1±1.6 vs 35.7 random — selections are not prompt-format artifacts; they route plasticity toward loss-sensitive layers. Selections concentrate on L27 (late layers = factual storage, Geva/Meng lineage), avoid L8/L9.
5. **Mode collapse** (the limitation): beyond R2–R3 IPO rounds, distinct selections fall 82 → 5 and accuracy destabilizes (module granularity: 35.1% → 6.7% at R3). IPO's finite margin preserves diversity longer than SFT/ReST but not indefinitely. Deployment cost: ~15–20 s/context (K=1) on a 96 GB GPU — test-time GD adaptation, far outside any of our serving envelopes.

## 2. Path 0 — §3.5 decomposition (per component, not per paper)

Research 401 (SEAL) failed all three modelless paths **for SEAL's learned self-edit-generation policy**. SCoL is a different decomposition: only the outer policy is a trained artifact; its test-time components are closed-form.

| SCoL component | Class | Analog / Extracted / Deferred | Signal-diff vs nearest shipped cousin |
|---|---|---|---|
| (A) *Where*: learned layer-selection policy | trained policy (IPO) | **Extracted (premise-pinned by the paper)**: layer-granularity importance rank = deterministic selection. Workspace grep (`fisher\|Fisher` over all `*.rs`): only Fisher-Yates + Fisher-z — **no gradient/importance site signal ships**. Forward-side cousins exist: `WandaGateCapture` (\|W\|·‖x‖ per armed layer, `src/adapter/wanda.rs`), `mech_attribution::ActivationInfluenceProxy` (activation-side influence, katgpt-pruners), `neuron_census` dose-grid (interventional KL pushes, Issue 1241). | WANDA consumes forward activations; Fisher consumes loss gradients (backward-side); dose-grid consumes intervention effect on KL (ROME-causal-tracing class). Three distinct signal families; none is wired to *write-site selection* — the write cell's layers are authored `--layers`. |
| (B) Acquisition reward u = ΔLL(current ctx) | closed-form likelihood eval | **Extracted**: forward-only. The write cell already measures margins at battle positions (plan 637 `--margin-target`, `battle_of`). | Same signal (likelihood delta), different site: ours is per-fact answer margins; SCoL's is whole-context LL. |
| (C) Retention penalty f = normalized degradation on past contexts | closed-form + normalization | **Extracted (partial)**: the write cell reports "G3 league retention" tables (post-write fixed-set check) but no **per-step sequential retention ledger** (SCoL's M[i,j] shape: accuracy on fact j after edits through fact i) and no fractional normalization for heterogeneous material. | Reflex's harness already uses the *normalized-ratio shape* for gains (`echo_gates.retention_at_gate = corrupted Δ / clean Δ`, `derived_echo_probe.retention_ratio` ≥ 0.5 bar) — SCoL applies the same normalization shape to losses. Same intent (treat each item comparably), opposite direction, different surface (harness evals vs write lane). |
| (D) K-candidate search + argmax commit | deterministic search | **Extracted**: with a deterministic selector, trying top-k selector sets and committing by (u − λf) is plain search — no policy. | — |
| (E) Commit = merge winning LoRA into running weights | GD-trained adapter (inner CLM, AdamW, 10 epochs) | **Deferred (training-side)** with a modelless application path already shipped: our write lane applies **closed-form rank-r FP overlays** (`katgpt_core::closed_form_weight_write` solve, `QuantErrorLora` pairs, overlay-at-dequant, base BLAKE3-sealed, exact undo) and riir-ai ships the deterministic `LoraPair`/`LoRAHotSwap` apply half. Acquisition parity between closed-form writes and GD-LoRA is **NOT claimed** — only the selection+verification machinery transfers. | Closed-form solve (ours, Issue 1189) vs gradient LoRA (theirs): different application class; both are "bounded low-rank write at selected sites". |
| (F) IPO outer loop over drifting state | training loop | **Deferred** → riir-train-method reference (track below). No modelless analog and none needed: (A)+(D) replace it deterministically. | vs Research 401's ReST-EM record: SCoL's outer loop is IPO (preference-pair, finite log-ratio margin) not ReST-SFT; the drift-state framing is new lineage. |

## 3. Fusion map — per-family rows (greps actually run, 2026-12-18)

| Family | Surface grep | Verdict |
|---|---|---|
| **riir-refine** | `consolidat\|retention\|forgetting` over `riir-refine/src/**/*.rs` → `adoption_gate.rs` (challenger-vs-incumbent retention window at the swap seat, Plan 633), `corpus_gap.rs` (gap-key retention — different meaning), redact noise | **Pattern corroboration, not transferable**: the u−λf shape exists at behavior level (swap seats score challenger retention), but the rulewright's memory is corpus + trajectories refreshed by lease — no weight writes to consolidate. No consumer. |
| **riir-rethink** | same grep (page 1 reflex-dominant; rethink ESC lanes known from AGENTS: `esc_audit` drift windows, vessel A1 bytes-are-runtime) | **Not transferable at serve**: serving posture is frozen signed vessels; a consolidated checkpoint would be a new mint (riir-train act), never a serve-time write. The ESC audit's demote/recover window is the drift-watch analog at behavior level. |
| **riir-instinct** | same grep → `swap_gate.rs` (adoption/retention gate, consumer half of Plan 633) | **Same as refine** — retention gate at the swap seat exists; weight writes don't apply to lane seating. |
| **riir-reflex** | same grep → `harness/runner/echo_gates.rs` (`retention_at_gate = corrupted Δ / clean Δ`), `derived_echo_probe.rs` (`retention_ratio` ≥ 0.5 bar), `truncation_probe.rs` (½-depth retention ≥ 0.95) | **Corroboration**: the normalized-ratio retention machinery ships in the harness for gains/depth; SCoL's contribution to this family would be applying the shape to *losses over consolidated material* — a measurement-law note, not a new surface. |
| **riir-ai (game)** | `grep -rln "LoraPair\|LoRAHotSwap\|dispatch_lora_merge" riir-ai/crates` → `riir-gpu/src/lora/mod.rs`, `forward/dispatch.rs`, `batched_dispatch.rs` | **The deterministic application half ships** (overlay/LoRA hot-swap). No live lane wants test-time GD consolidation (NPC knowledge = freeze/thaw + latent state per the modelless mandate); the closed-form write path (Issue 1189) is the modelless analog. Watch trigger: a future lane wanting persistent per-NPC knowledge acquisition re-opens the training track. |

## 4. Cousins (read, not title-judged)

- **riir-train Research 401 (SEAL, arXiv:2506.10943)** — the parent. 401's §3.5 table failed all three modelless paths for the learned *self-edit-generation* policy. SCoL shifts the artifact to *where*-selection and adds the forgetting reward — and its own Fisher analysis hands us the closed-form selector premise. 401's posture (training-method reference, no plan) carries over to SCoL's outer loop (track below).
- **katgpt-rs Research 435 (Temporal-Derivative Neocortical)** — consolidation at the **latent** layer: memory writes gated by fast/slow derivative mismatch (Plan 053 write gate). Orthogonal layer: 435 gates latent-memory writes; SCoL selects weight-write sites. Compose: a future consolidation stream could use 435's write gate to decide *when* and an importance rank to decide *where*.
- **katgpt-rs Research 062 (SHINE)** — hypernetwork LoRA-weight *prediction* (cites SEAL); SCoL predicts *location*, not delta. Third point on the "predict-the-adaptation" spectrum: predict weights (SHINE) / predict location (SCoL) / select location by closed-form rank (our extraction).
- **In-workspace importance scorers**: `adapter/wanda.rs` (forward saliency + `IWANDA1` artifacts + `WandaGateCapture` per-layer capture), `adapter/mint.rs` Wanda-τ keep, `mech_attribution` influence proxies + census screen (AUROC vs scrambled controls), `neuron_census` interventional dose-grid. None wired to write-site selection; all forward/interventional, none gradient-side.
- **Published prior art (class level — kills the raw-Fisher-selector novelty claim)**: BLS "Bayesian Layer Selection for Test-Time Adaptation of LLMs" (Aalto); LEAST "Layerwise Early Stopping for TTA" (arXiv:2404.03784); CrossEarth-Gate Fisher-guided adaptive module selection (CVPR 2026); "Selective Layer Adaptation" family (Fisher/gradient-norm layer ranking for adaptation); ROME/MEMIT (closed-form fact edits at causally-traced sites); CaMeLS (meta-learned token-weight adaptation); Transformer-Squared (task-conditioned self-adaptation). **"Select which layers to adapt at test time" is published prior art — we claim only the workspace-level gap (no such selector ships here; the write cell's sites are authored) and the specific fusion with the closed-form write lane.**

## 5. Verdict — per track

### Track (a) modelless / inference substrate — **GAIN** (not Super-GOAT, not PASS)

- Q1 no prior art: **No** at class level (BLS/LEAST/CrossEarth-Gate/ROME above); **partial yes** at mechanism level — gradient/dose-signal *write-site selection for the closed-form write lane* is absent in-workspace and the exact composition (importance-rank sites + sequential fractional retention ledger on closed-form fact writes) is not in the found literature.
- Q2 new behavior class: No — improves an existing lane (write site selection + retention verification), not a new capability.
- Q3 selling point: weak ("our fact writes pick their own layers") — an engineering gain, not a moat sentence.
- Q4 force multiplier: No — single consumer (the write cell); the importance-rank scorer would be reusable but is unproven until the PoC runs.

→ **Gain.** Actionable improvements filed: `.issues/1339_scol_modelless_consolidation_poc.md` (site selector + sequential retention ledger + deterministic K-set commit in the closed_form_write cell, flag-off byte-identical). Proof path: pre-registered selector arms + falsifier in the issue. A landed primitive that fails its gate is demoted in the same commit per the ungoat law.

**Premise strength (pre-registered honesty):** the paper's own Fisher evidence is WEAK alignment — recall@k 45.1±1.6 vs 35.7 random means Fisher explains a minority of what the learned policy selects (the paper itself shows the learned policy beats the Fisher-aligned story's obvious baseline, fixed last-10, by only +6.6 pp immediate at equal retention). A closed-form Fisher-type selector may therefore recover only part of that margin, and a **≤ 0 gain vs our authored battle positions is the pre-registered expected-negative branch, not a surprise** (issue falsifier). The selector claim is tested as a STRICT bar vs uniform last-k (not vs authored alone), with random-k as the control — non-inferiority alone earns nothing; a tie vs authored is recorded as "removes authoring", never as an acquisition gain. The **retention ledger (Phase 2) gates independently** and is the deliverable that survives a selector refutation.

**CLOSED NEGATIVE 2026-12-24 (Bench 1362, the T3 5-arm cell):** the pre-registered falsifier FIRED — no training-free arm reaches the authored arm's acquisition on the 5-fact same-frame battle corpus (every bar fails; fisher −108.3 vs authored −74.6 nats/probe; fit=0.000 on every fact in every arm; the installed pairs flood the probe family with the injected key tokens, fractional retention 0-to-negative everywhere). The finding is BELOW the selector question: the closed-form write's precision envelope at rank 16 does not carry five competing same-frame facts in one 4-layer band — the site choice is not the binding constraint, the write capacity is. `consolidation_sites.rs` demoted REPORT-ONLY (arms stay compiled as the measurement instrument, flag-off byte-identical, no promotion claimed); authored sites NOT loosened; the retention ledger (Phase 2) survives — it measured the collapse and flagged material loss with negative fractions, and the fractional-normalization measurement-law note (P2) is filed on that evidence. Re-open: a NEW signal family, never a threshold retune; any re-run must first establish a corpus inside the write lane's envelope (fit > 0 is the premise gate).

### Track (c) training — **PASS with PASS-Redirects rider on Research 401**

SCoL's outer loop (IPO meta-RL over drifting state) is a training-method artifact; per 401's standing posture (training-method reference, no plan opened — no consumer at our envelopes: 15–20 s/context TTT vs the L4-fixer precedent 191 s/fix, closed 0/60 EM), no riir-train plan opens. Delta vs 401's record, recorded in 401's rider: IPO (finite-margin preference pairs) replacing ReST-EM; the λ-forgetting reward; meta-RL over drifting model state; Fisher-alignment diagnostic; mode-collapse limitation beyond R2–R3. Re-open trigger: a named consumer lane wanting learned *where*-policies (e.g., consolidation of NPC knowledge into a persistent game model), never a retune.

## 6. Routing + files

- Note: `riir-infer/.research/060_SCoL_Test_Time_Consolidation.md` (this file) — the consumer repo is the inference substrate (write lane); public.
- Issue: `riir-infer/.issues/1339_scol_modelless_consolidation_poc.md`.
- Rider: one-line PASS-Redirects update on `riir-train/.research/401_seal_self_adapting_llms_rest_em_lora.md` (arXiv:2605.07076 + full title, so future greps hit from the training side).
- No katgpt-rs primitives change; no feature-flag promotion; the generic importance-rank primitive is a PoC outcome, not a filed claim.

## 7. Priority (P0–P3)

- **P0** — Issue 1338 T1–T2: importance-probe module (FD-Fisher arm PRIMARY — the squared-one-sided-Δ estimator over seeded directions, testing the paper's premise; WANDA-layer arm as the fact-agnostic forward CONTROL, testing whether an existing scorer suffices) + sequential retention ledger in the cell (independent gate), hermetic fixtures, flag-off byte-identical. Cheap, on existing harnesses (Cell A, Qwen3.5-0.8B dense).
- **P1** — T3 selector-arm cell + pre-registered adjudication vs authored battle positions (acquisition margins non-inferior, retention non-regressing).
- **P2** — the fractional-normalization measurement-law note for drift/retention metrics over heterogeneous material (extends reflex's normalized-ratio shape to losses); only if the PoC lands.
- **P3** — training track: dormant behind the re-open trigger above.

## References

- arXiv:2605.07076 (SCoL) · arXiv:2506.10943 (SEAL, Research 401) · arXiv:2404.03784 (LEAST) · BLS thesis (Aalto) · CrossEarth-Gate (CVPR 2026) · ROME arXiv:2202.05262 · IPO arXiv:2310.12036 · katgpt-rs Research 435/062/233 · riir-infer Issue 1189 (closed_form_write), Issue 1208 T5 (wanda), Issue 1241 (neuron census), plan 637 (margin-target), Issue 1182 (drift guard) · katgpt-rs Plan 633 / Issue 220 (adoption gate).
