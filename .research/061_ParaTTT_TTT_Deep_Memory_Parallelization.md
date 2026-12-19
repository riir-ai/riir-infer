# Research 61: ParaTTT — Parallelizing Test-Time Training Layers with Deep Memories (Distilled)

> **Source:** [ParaTTT: Parallelizing Test-Time Training Layers with Deep Memories](https://arxiv.org/abs/2610.38255) — Noel Loo, Neehal Tumma, T. Konstantin Rusch, Mathias Lechner, Alexander Amini, Daniela Rus (MIT CSAIL + Liquid AI + MPI-IS), arXiv:2610.38255, 2026-10-28. Blog: liquid.ai/blog/parattt (2026-12-18). Code: github.com/ntumm120/paraTTT (MIT, live, full kernels + 340M/1.3B configs + FLAME recipes) and fla-org/flash-linear-attention PR #2157 (open, unmerged, 2026-12-16). **No trained weights released** as of 2026-12-19 (nothing on the repo, the blog, or HF).
> **Date:** 2026-12-19
> **Verdict:** Gain (track a) / training plan filed (track c) — **AGREE round 3** (session `bad5297f-f3e6-42e4-953f-ef428aa8b16e`, claude_code backend; rounds 1–2 REVISE — 8 fixes + the T1-shape pin — all folded; AGREE landed ON the cap round 3 of 3, so the closing `final_round` call is mechanically refused per the cap-round rule and this line is the verdict of record).
> **Status:** Active — Gain. Training track filed: riir-train Plan 766 (T0/T1 paired cell). Inference arm filed consumer-gated: `.issues/1350_parattt_ttt_arm_consumer_gated.md`.
> **Related Research:** riir-infer Research 060 (SCoL — the same-folder genus cousin: test-time writes to OUTER weights), katgpt-rs Research 019 (TTT-Discover — TTT as an RL objective), katgpt-rs Research 387 (Fast-weight PKM), riir-train Research 323/401 (S-TTT test-time fine-tuning, SEAL)
> **Related Plans:** riir-train Plan 766 (this paper's cell), katgpt-rs Plan 408 (PKM), katgpt-rs Plan 154 (sleep consolidation)
> **Classification:** Public

---

## TL;DR

TTT layers make a recurrent model's state the WEIGHTS of a small MLP trained online by gradient descent while reading (the nonlinear generalization of the delta rule our GDN lane already computes for a linear memory). The blocker was parallelism: TTT-MLP/LaCT evaluate block-wise at shared stale weights (approximate, block-sequential). ParaTTT parameterizes each token's hidden-layer update by one unknown vector (the hidden pre-activation gradient, d unknowns reconstructing a d×d rank-1 write), guesses it, then refines all T guesses in parallel with three chunkwise passes — a feature pass (gated-linear-attention form), an EXACT gated-delta-rule readout pass, and a backward costate pass — damped Picard iteration λ=0.8. The exact sequential recurrence is the fixed point (geometric convergence proven for two layers); two rounds suffice; decode needs no iteration (one exact step from cached weights; N affects prefill only).

**Distilled for riir-infer (the GDN lane's home):** the inner readout pass IS our exact chunkwise GDN kernel with feature-shaped operands — the identity "TTT readout with frozen features ≡ Gated DeltaNet" means our bit-parity-pinned deltanet chunked prefill is the prerequisite substrate for any future TTT arm, and the delta-rule body variant only changes the intra-chunk masking convention (strict-lower for keys/predictions vs diagonal for queries/outputs — the shifted/unshifted law). The single most transferable NON-algorithm finding is a governance law our own lossy-surface promotion rule already states: serving MORE exactness than the training window made recall WORSE (SWDE 62.8% → 44.4% at N=10) — the model adapts to the approximation it was trained with. External corroboration, paper's own falsifier, recorded below.

---

## 1. Paper Core Findings (verified against the full text)

1. **The parallelization identity.** Conditioned on per-token hidden-layer gradients D = (δz_t), every layer's fast-weight trajectory Eq. 3 is a LINEAR recurrence: hidden layers are gated linear attention (keys = layer inputs, values = −η·δz, gates α), the readout is exactly a Gated DeltaNet on corrected values ṽ = v − W0·φ. Each ParaTTT round is three chunkwise scans over all T tokens; the nonlinearity lives only in the self-consistency condition D determines the trajectory and the trajectory determines D, solved by damped Picard iteration from D = 0.
2. **Fixed point + convergence.** Proposition 1: the sequential recurrence's gradient sequence is a fixed point; undamped, N ≥ T reproduces it exactly (strict causality — shifted reads). Theorem 1: two-layer variant contracts geometrically with rate ρ ≤ (10c_σ² + 3h_σ)·ε·Q², ε = η/(1−α), independent of sequence length. In practice on real text: N=2 ≈ 94% top-1 agreement with exact GD; N=8 hits the bf16 noise floor.
3. **Efficiency.** Inner-loop trajectory 32× faster than TTT-MLP at matched error (4K ctx); full 340M model trains 4.9× faster (37.9k vs 7.8k tok/s, one node); one layer at N=2 costs 4.7× a GDN layer; peak activation memory 2.5× GDN. Decode ~flat vs context (one exact step per token; 14 ms/token at 340M on MI325X — their box).
4. **Quality.** 340M (15.7B tok) and 1.3B (100B tok), NO attention layers, same recipe/seed as baselines: best recurrent ppl at both scales; recall beats GDN/Mamba-2 (SWDE 41.9 vs 32.5 at 340M; 62.8 vs 59.0 at 1.3B); Transformer still leads (54.6 / 75.3).
5. **The window-crutch finding.** With a 2048-token sliding window added, LaCT ≈ ParaTTT (58.4 vs 59.8 SWDE); WITHOUT it LaCT collapses to 0.1% (Wiki ppl 463) while ParaTTT keeps pure-recurrence recall (41.9). Prior TTT hybrids lean on the window; ParaTTT does not.
6. **The approximation-adaptation finding (the governance law).** Serving the N=2-trained model at N=10 made SWDE WORSE (62.8 → 44.4); training with VARYING round counts lost only 1.7 pp and made the model robust; "getting closer to the sequential computation can actually make its answers worse."
7. **Design choices that matter (ablated).** Hidden-layer delta rule (erases stale writes along iterates; correction vanishes at the fixed point) vs plain linear attention: SWDE 41.9 vs 28.4, 32K NIAH 32.6 vs 7.2 — at 13–17% throughput cost. Centered readout (f − f₀; zero output at sequence start, nonzero Jacobian) vs learned-init-uncentered vs zero-init: a strict ladder on recall + LAMBADA at identical parameter count.

## 2. Path 0 — per-component inventory (analog / extracted / deferred)

| # | Component | Class | Verdict | Signal-diff vs nearest shipped cousin |
|---|---|---|---|---|
| 1 | Exact gated-delta-rule chunkwise readout pass | kernel | **Analog SHIPS** — `riir-infer` deltanet chunked prefill, exactness-pinned (riir-infer plan 641 §0 item 4: GDN state carries across ascending-`base_pos` chunk calls bit-identically — the chunk driver's own law; plan 641 §7: DeltaNet-layer ROWS bit-identical across block widths while full-range logits stay lossy ~1.9e-5 under the pre-registered KL treatment — itself a lossy-vs-vehicle instance of the same genus as row 7); kernels quoted in riir-refine kernel_opt corpus Batch 28 | Identical recurrence; ParaTTT passes feature-shaped operands and (optionally) swaps the intra-chunk mask. Our exactness pins are PREREQUISITE infrastructure: an inexact kernel yields a fixed point of the WRONG recurrence, silently. |
| 2 | Three-pass damped fixed-point refinement (λ = 0.8) | inference algorithm | **Extracted** (future-lane algorithm; no consumer checkpoint exists) — zero internal coverage (greps below) | None ships: no workspace lane iterates a gradient-trajectory estimate to a fixed point. |
| 3 | Rank-1 update reconstruction (d unknowns → d×d per token) | algebra | **Extracted** (note-level) | Linear-attention algebra; no analog needed. |
| 4 | Shifted/unshifted masking law (strict-lower for key-side prediction reads, diagonal for query-side output reads) | kernel semantics | **Extracted** — a correctness LAW for any future delta-rule kernel work; the paper notes the STANDARD GDN form already follows this convention implicitly — our chunked kernel inherits the form, but no fixture of ours pins it; the extract is making the two masks explicit + fixture-pinned both directions | Our chunked GDN implements one convention, implicitly; no fixture names the law. |
| 5 | Geometric convergence + runtime contraction estimator | math / guard | **Extracted** (estimator over consecutive round residuals with typed `CONTRACTED`/`SLOW`/`DIVERGENT` verdicts — future-lane guard; theorem cited, not re-proven) | No analog; the estimator is closed-form instrumentation over mutated round state (stationary-surface safe — the iteration IS the mutated state). |
| 6 | Decode = one exact GD step from cached weights; N affects prefill only | architecture law | **Extracted** (design law for a future TTT arm) | No analog (our GDN decode updates a linear state; same shape, different memory). |
| 7 | Approximation-generation pairing (serve the approximation you trained; over-exactness at serve can hurt) | training↔serving law | **Extracted as external corroboration** of the house lossy-surface promotion rule (riir-ai/katgpt-rs AGENTS: deployed-path behavior, per-family conditional retention — aggregate parity can hide family flips). The paper's N=10 regression is its own falsifier. | Our law states the principle; ParaTTT is a measured external instance (varying-round training = train-at-the-served-approximation). Corroboration recorded; no law fork. |
| 8 | Round-count curriculum training | training recipe | **Deferred → riir-train Plan 766** (T1 arm 3) | Not shipped; the T1 cell tests it (G4). |
| 9 | Ternary fast-weight dead zone (online GD updates absorbed by the ternary requant grid when smaller than half the requant step) | compatibility analysis | **INFERRED, UNMEASURED** — league PQ2_0/g128 checkpoints cannot host online-updated fast weights as ternary; the memory plane needs ≥ fp16. Fixture-gated if ever pursued; never cited as measured. | Analysis, not a shipped instrument. |
| 10 | Pure-recurrence recall (no sliding window) + LaCT collapse | evaluation finding | **Recorded** (model-tied; informs any future TTT arm's window policy) | No harness surface for SWDE-class recall in the decision family (reflex has no generation-shaped suite). |

## 3. Fusion map — per-family rows (greps actually run, 2026-12-19)

| Family | Surface grep | Verdict |
|---|---|---|
| **riir-refine** | `delta.rule\|deltanet\|fast.weight\|test-time training\|TTT` over `riir-refine/src/**/*.rs` → ANE DeltaNet numerics law rows (`domains/ane/corpus.rs`), deltanet kernel clusters (`entries_gpu_01/02`, incl. the chunkwise-parallel prefill cluster quoting riir-gpu `deltanet_chunked_cubecl.rs`), NVIDIA "TTT with KV Binding Is Secretly Linear Attention" rules (`entries_gpu_08`) | **Corroboration + lead.** The kernel-rule corpus already mines the DeltaNet family; ParaTTT's fixed-point iteration is a training-side algorithm, not a fixer rule. LEAD (separate distill lane, not this verdict): the shifted/unshifted masking law is a plausible kernel_opt rule minable from the paraTTT repo. |
| **riir-rethink** | `deltanet\|fast.weight\|test.time.train\|ttt\|memory.layer` over `riir-rethink/src/**/*.rs` → **zero hits** | **Not transferable.** Rethink serves frozen signed encoder vessels; no TTT checkpoints exist publicly (weights unreleased), so there is nothing to seat. A trained TTT encoder model would enter the serving family as a rethink-charter arm, never a public lane. |
| **riir-instinct** | same grep → **zero hits** | **Not transferable.** Grammar/seam/arena surfaces carry no fast-weight memory; `EscalateSpec` seating is orthogonal. |
| **riir-reflex** | same grep → **zero hits** | **Not transferable now.** The modelless corpus-is-the-model engine has no fast-weight surface, and its harness has no generation-shaped recall suite (SWDE-class eval is a possible future eval family for the harness owners — lead only, not filed). |
| **riir-ai (game)** | `deltanet\|delta_rule\|DeltaNet` over `riir-ai/crates/**/*.rs` → `riir-agents/babel_author.rs` (ternary DeltaNet decode, CPU + `riir_gpu::TernaryDeltanetGpuForward`), `riir-engine/deltanet` (hybrid forward, `bonsai2_g1_walk.rs`), GDN kernel clusters via the refine corpus | **Watch-item only.** The game side ships GDN as the league substrate; a TTT upgrade is an architecture-level future lane. Decode cost (paper: ~14 ms/token at 340M) is far over any per-NPC 20 Hz budget, and our own POC record (`riir-poc/adajepa_poc.rs` L32) already defends "no test-time training needed to recover from dynamics shift — without running GD at all" for the cognition lane. The nearer game-side fast-weight surface remains GDN2/HLA (katgpt-rs), which this paper does not displace. |
| **katgpt-rs** | `test-time training\|TTT-MLP\|LaCT\|fast.weight\|Titans\|ATLAS` over `**/*.md` → Research 019 (TTT-Discover), Plan 408/Research 387 (PKM), Plan 154 (sleep consolidation → GDN2), `.docs/03_memory/` | **No collision.** The fast-weight family ships (GDN2 default-on via sleep consolidation; PKM promoted default) but both are offline-bake/retrieval-style — no online-GD MLP memory, no fixed-point parallelization. TTT-Discover is TTT as an RL objective (different class). Nothing in katgpt-rs changes; no modelless primitive is extracted (the iteration is gradient-of-state math, not a modelless op). |

## 4. Cousins (read, not title-judged)

- **riir-infer Research 060 (SCoL, arXiv:2605.07076)** — the same-folder genus cousin, filed yesterday. SCoL consolidates contexts into the OUTER model's weights (learned which-layer selection, LoRA merge, sequential retention ledger); ParaTTT's memory is PER-SEQUENCE fast-weight state (reset every sequence, no persisted weight writes). Both are "test-time GD", mechanism-distinct: SCoL = where-to-adapt outer weights; ParaTTT = a token-mixing layer whose state learns. Compose, never merge.
- **katgpt-rs Research 019 (TTT-Discover)** — TTT as a discovery/RL objective (RS-GRPO class) for agent training, not a memory-layer architecture.
- **riir-train Plan 323 / S-TTT (arXiv:2607.09415)** — test-time FINE-TUNING of the outer model on curated spans (LoRA + AdamW); its own record notes naive-TTT-on-random-spans hurts. ParaTTT never touches outer weights. Same name, different axis.
- **katgpt-rs Research 387 / Plan 408 (PKM) + Plan 154 (sleep consolidation, GDN2)** — shipped fast-weight memories: product-key retrieval memory and offline KV→GDN2 bake at eviction. Linear/retrieval-style; neither runs online GD on an MLP memory nor needs the fixed-point machinery.
- **External landscape (prior-art agent sweep, session in Provenance):** block-approximation camp (TTT-MLP, Titans, LaCT, In-Place TTT, End-to-end TTT), training-paradigm camp (TNT chunkwise resets; E²-TTT arXiv:2608.21308 closed-form chunk-end-exact updates), **exact-recovery camp (ParaTTT; GradLev arXiv:2609.34174 — one month EARLIER, uncited by ParaTTT, exact recovery via a LEARNED costate predictor instead of fixed-point iteration — priority gray zone)**, Newton-on-states lineage (DEER ICLR 2024 → ELK → ParaRNN ICLR 2026, cited by ParaTTT), MesaNet (per-chunk CG solve), Jacobi family (Wu et al. EMNLP 2025 — the finite-step-exactness ancestor ParaTTT credits), Schöne et al. ICML 2025 (implicit SSM-as-RNN; same "approximate convergence suffices in training" observation family). Class-level published prior art exists and kills any PAPER-novelty framing; this verdict never rests on paper novelty — it routes and extracts.

## 5. Verdict — per track

### Track (a) inference substrate — **GAIN** (not Super-GOAT, not GOAT, not PASS)

- Q1 no prior art: mechanism-level **absent internally** (family + code greps above); class-level **published prior art exists** (DEER lineage, GradLev, E²-TTT) — no paper-novelty claim made or needed.
- Q2 new behavior class: **No** — nothing about the currently shipped stack gains a capability; this is a future-architecture watch item.
- Q3 product selling point: **No** current sentence ("our recall models…" requires a trained checkpoint that does not exist and no lane wants).
- Q4 force multiplier: weak — connects the GDN lane (pass 1 identity) and the lossy-surface law (row 7), but with zero live consumers.

→ **Gain.** Files: this note; consumer-gated `.issues/1350_parattt_ttt_arm_consumer_gated.md` (the hermetic fixture battery + CPU reference solver, gated on a trained checkpoint). The two zero-cost carries recorded here: (i) the approximation-generation corroboration of the lossy-surface promotion rule; (ii) the shifted/unshifted masking law as a fixture-pinned extract for any future delta-rule kernel work.

### Track (c) training — **Path 0.5 APPLICABLE → riir-train Plan 766 filed**

The recipe is concrete and bounded (architecture-row swap on the GDN lineage; 3 LR param groups extending the shipped `connection_scalars` pattern; K-round curriculum; fp32 fast weights), and the honest cell is cheap to falsify: **T0** spike + 124M/200M-token smoke (6–10 GPU-h), **T1** paired 3-arm GOAT at 1.75B tokens (45–90 GPU-h, 2–4 exclusive 4090 days) with six pre-registered gates vs the GDN arm at matched budget — the recall-gap gate (G2, +10 pp at ≥2048 distance) being decisive. The **expected-negative branch is pre-registered**: a G2 miss closes the cell negative and demotes the lane; no re-tune without a class change. Honest ceiling even on a pass: second place to attention at matched scale (paper: 75.3 vs 62.8 SWDE at 1.3B), and no league impact at any budget one 4090 affords — the plan says so. Day-one blocker: the Triton-on-Windows/WSL2 spike on the 4090 before any training spend.

### MOAT gate

`riir-infer` in-scope (public substrate: architectures/kernels) — the note and the consumer-gated arm live here; public. Not katgpt-rs (no modelless primitive extracted). Not riir-ai (no game consumer; decode cost over budget). Not rethink/instinct/reflex (zero-hit greps, no checkpoints to seat).

## 6. Routing + files

- Note: `riir-infer/.research/061_ParaTTT_TTT_Deep_Memory_Parallelization.md` (this file) — public.
- Issue: `riir-infer/.issues/1350_parattt_ttt_arm_consumer_gated.md` — the opt-in `ttt` arm (hermetic fixtures + CPU reference first), gated on Plan 766 Phase 1.
- Plan: `riir-train/.plans/766_parattt_t0_t1_paired_cell.md` — T0/T1 paired cell, cross-repo link back here.
- No katgpt-rs changes; no feature-flag promotion anywhere; the kernel_opt masking-rule lead is NOT filed here (distill lane's call).

## 7. Priority (P0–P3)

- **P0** — none executable now (no consumer). Carried: the two laws above; Issue 1350 filed gated.
- **P1** — riir-train Plan 766 Phase 0 (Triton spike + T0 smoke, 6–10 GPU-h). Cheap; unblocks everything.
- **P2** — Plan 766 Phase 1 T1 cell (2–4 exclusive 4090 days) — needs box availability + the pre-registered gates standing.
- **P3** — riir-infer `ttt` arm (claim Issue 1350 ONLY on a T1 G2 pass); kernel_opt masking-law distill from the paraTTT repo (separate lane); harness-side SWDE-class recall eval family (eval owners' call).

## Provenance

- Full text read: arXiv HTML v1 (2026-12-19). Blog read (2026-12-18 post).
- Sub-agent sessions (one parallel round): prior-art sweep `f1b346a6-93d2-4cee-8ebd-36cf9ffbce0b`; no-GD advocate `2d228cda-1ce2-4101-8765-2670b8463f2a`; model-based advocate `014ba291-7880-4975-bcfd-046228e5b9ce`. Advocate-reported code facts spot-checked by coordinator grep before citation: `riir-train-engine/src/deltanet/backward.rs` (`gated_deltanet_forward_save`/`gated_deltanet_bptt*`), `base_pretrain.rs`, `connection_scalars.rs`, no `flash-linear-attention` dep in any riir-train manifest, `scripts/i508_kd_train.py` + `scripts/plan344_phase0_full_bandwidth.py` on disk.
- Workspace census: 24 `.research/` dirs derived by `ls`; riir-infer `.research` highwater 60 → this note 61; `.issues` highwater 1349 → issue 1350; riir-train `.plans` highwater 765 → plan 766 (post-pull at origin/develop `60f8a131e`).
- Reviewer: request_verdict session `bad5297f-f3e6-42e4-953f-ef428aa8b16e` (claude_code backend) — round 1 REVISE, 8 fixes (all folded: note rows 1/4 citation-anchor + wording; Plan 766 chinchilla arithmetic, head-dim shape, resumability T0.6, uv-not-pip, G4 pass-bar split); round 2 REVISE, 1 residual (T1 shape conflict across T0.2/T1.1/T1.2 — folded: w = 64 pinned throughout, state arithmetic redone for the trained 12L × 12H × 64² shape at B=16 ≈ 72 MiB); round 3 **AGREE** (cap round 3/3 — the AGREE is the verdict of record; closing final_round call mechanically refused per the cap-round rule, recorded here instead).
