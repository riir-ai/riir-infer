# Research 056: TransLatent — Unified Coordinate Frame for Cross-Model Residual Translation

> **Source:** "TransLatent: A Unified Coordinate Frame for the Shared Geometry of Residual
> Layer Activations in Language Models" — Greenhalgh, Phute, Cho, Hull, Helbling, Peng, Chau
> (Polo Club, Georgia Tech), arXiv:2612.09098 (cs.LG; v1 2026-12-05, v3 2026-12-10 per the
> §4 search agents' arXiv verification). Code: github.com/poloclub/TransLatent — **MIT**;
> cloned to `.raw/translatent` @ `3ce7836c294ac3db888aa0ac36947197a17debec` this session
> (README + docs/method.md read verbatim from the clone; clone removed at the filing commit).
> Numbers below are as-published-repo, NOT reproduced here. **The paper's Appendix A2.2.7
> reimplements the Plato's Key protocol and benchmarks its frame against it — this paper is
> the direct published successor of our riir-infer Research 044 lane.**
> **Date:** 2026-12-12
> **Status:** DISTILLED — **Gain** (the deltas recorded; NO new cell — the i1254 terminal
> state stands and the A1 re-registration stays DEFER (retry = a new pre-registration via
> delegated verdict); see §7 for the trigger adjudication)
> **Related Research:** riir-infer 044 (Plato's Key — the parent lane; i1254 cell), 045/046
> (WSM/Sketchpad transfer-context rows), riir-train 508 (geometric imprinting — the
> alignment-census distill), 509 (manifold pretraining); katgpt-rs 646 (PRH JEPA proof — the
> theory arc; the ρ alignability floor), 540 (vec2vec); riir-ai Issue 1265 (cross_game
> Procrustes estimator upgrade — the N-rotation functor cousin)
> **Related Plans/Issues:** riir-infer `.issues/1254` — CLOSED 2026-12-09, typed terminal
> state (A2 G1 PASS Bench 1290 · A1 ControlsUnclean Bench 1298 · paired re-read READ A Bench
> 1317; three standing re-open triggers); `.issues/1268` alignment census — PARKED of record
> (2026-12-11 survey-pass re-adjudication `74977ed5`)
> **Classification:** Public (riir-infer)

## TL;DR

TransLatent scales the cross-model activation-transfer idea from pairwise fact-keys
(Plato's Key) to a **unified coordinate frame**: each model carries `{mean μ, diagonal
units T, norm scalar n, orthogonal map Q}` into ONE shared 4096-dim frame, fit by
generalized Procrustes on the cross-moments of every pair of models at char-offset-paired
positions of shared documents; a state of model A becomes a state of model B by one
read–write map composition, and the receiver continues next-token prediction from the
translated mid-depth state, recovering **89.9% of the loss gap** (between a mean-state
baseline and the receiver's own states) single-source, 93.5% pooled over five sources,
against 92.4% for a loss-trained linear stitch. Twenty models from ten families
(135M–72B, widths 576–8192) join; held-out models attach to the frozen frame with ONE map
each (90.7%/88.6% as source/receiver). The fit works **without paired text** (86.1–86.5%
vs VecMap 82.1% — OT-matched minibatches + Procrustes). **The language models' weights
never change** — pure inference-time latent-to-latent math, and the round trip is exact up
to numerical precision for equal-dim streams (orthogonal maps compose invertibly).

For this stack: the generic fit primitive ships (`katgpt_spectral::procrustes`, Bench 562
GOAT; consumed in-repo by `kv_share_align.rs`), the unpaired-alignment machinery class
ships (`leakage_probe`, Issue 736 — whitening + CSLS-Sinkhorn + Procrustes polar factor),
and the measurement instrument ships (the alignment census, i1268). What does NOT ship is
the frame: N-way generalized-Procrustes fitting, gain-aware per-coordinate units, char
offset cross-tokenizer position pairing, held-out attach against frozen frame coordinates,
and the state-replace stitch on develop. Those are recorded here as the **candidate design
inputs for the deferred A1 re-registration** — no cell files this session.

---

## 1. Paper core findings (numbers of record, as published)

| Finding | Number |
|---|---|
| Next-token loss-gap recovery, one source → one receiver | **89.9%** (of the mean-state→own-states gap) |
| Pooling five sources | **93.5%** (loss-trained linear stitch baseline: 92.4%) |
| Held-out models attached to the frozen frame (14 models, 135M–72B) | **90.7%** as sources / **88.6%** as receivers |
| Unpaired fit (no two models read the same text) | **86.1–86.5%**; strongest published aligner evaluated (VecMap) **82.1%** |
| Round trip (equal dims) | exact to numerical precision; ridge maps/loss-trained stitches keep **48%** of residual variance after a round trip |
| Factual transfer (facts the receiver does not know) | source's answer ranked **first 21%**, **top-10 65%** |
| Cross-modality (text-only model describing photos via a multimodal model's states) | top-1 **29%** of 100, top-10 **58%** |
| Shared SAE dictionary (one TopK-16 SAE on pooled aligned passage states, 6 models) | **478/507 = 94%** features shared by all six (pairwise corr ≥ 0.7 held-out); separately-trained dictionaries or a crosscoder: **13%** at the same size |
| Frozen dictionary on attached models | leave-one-out **94.8%**; across 14 attached models **84.9%** |
| Model-agnostic steering (shared feature through each model's write map, AxBench-style judge) | **0.58** vs each model's own difference-of-means **0.48**, random **0.07** |
| Supervised steering-vector transfer | reaches **97%** of the score of receiver-computed directions |
| Cross-family cosine, token-identity removed | **0.41** for token-varying content → **0.77** for content persisting > 64 tokens; two training runs of the same arch: **0.83** |
| Shared feature vs neuron level | feature activations correlate **0.91** across families; matched neurons **0.38**; their write directions median cosine **0.06** |

Mechanism (docs/method.md, read from the clone): `read_m = diag(t_m) Q_m / n_m`,
`write_m = n_m Q_mᵀ diag(1/t_m)`; `t = g^(1/2) · s^(−1/2)` where s is the coordinate's
standard deviation and g the gain of the normalization through which the NEXT BLOCK reads
the stream (gains clamped to [1/16, 16]× median). Q_m is d×K (K = 4096, the widest core
model): orthonormal rows when d ≤ K (Gemma 3,840 sits in a subspace), orthonormal columns
when wider (5120/8192 compressed into the frame). Fit: generalized Procrustes over the
cross-moments of every model pair at paired positions, sweeping every model's Q to ≤ 2e-3
relative change (30-sweep cap); the paper's joint frame adds one more rotation per model
for token+passage agreement over exactly 12 sweeps — deliberately NOT run to convergence,
and the released frame is THE artifact ("do not refit it to convergence without
regenerating everything downstream" — the freeze/thaw artifact law in their own words).
Positions pair across tokenizers by character offset: each token of one model pairs with
the last token of the other ending at or before it; position 0 never paired. Unpaired fit:
optimal transport between minibatches in the current frame, then Procrustes against the
matched points; seed kept by lowest held-out transport cost. Attach: own mean/units/scale
+ one rotation fitted against the frame coordinates of the other models at paired
positions, those held fixed.

Appendix A2.2.7 (the Plato's Key comparison): TransLatent reimplemented the report's
protocol (CounterFact facts, subject-key swap) on seven report pairs + their 30 pairs —
the document-fitted frame beats the fact-fitted rotation on whole-document loss recovery
(**0.899 vs 0.041**) while **matching it on key swaps at selected depths (0.288 vs
0.286)**, and calls the blog "concurrent work … the most similar to ours". The appendix
`negative_results` folder records their reruns of earlier work that found little shared
structure.

---

## 2. Internal prior art — the controlling records (grep-verified this session)

**Instrument proof (the zero-hit-sweep discipline):** `procrustes|Procrustes` hits
abundantly before any zero trusted (katgpt-spectral `procrustes.rs`, canon Bench 562,
riir-infer `alignment_census.rs` + `kv_share_align.rs`, reflex `basis_cert`/`rho_suite`,
riir-ai 1265); `sinkhorn|wasserstein` hits the leakage_probe/gw_alignment/KVarN family.
Workspace greps for the paper itself: `2612\.09098` and `TransLatent|Trans-Latent` over
`**/.research/**` → **zero** (no prior distillation; this note is first). Sweep sets run:
`char_offset|position_pair|pair_positions|tokenizer_align|offset_align` (all hits are
wgpu `min_storage_buffer_offset_alignment` — unrelated), `state_replace|replace_state|
stitch|Procrustes` over riir-infer/src, `checkpoint|model_swap|swap_model|
drafter_checkpoint` over riir-refine/src, `checkpoint|model_id|encoder_id|swap|
lane_backend` over riir-rethink/src, `checkpoint` over riir-instinct/src,
`residual_stream|hidden_state|activation` over riir-reflex/src. `rg` unavailable in this
shell (the Plato's Key trap); all sweeps ran through the workspace grep tool.

| TransLatent component | Closest shipped analog | Where | Delta (signal-diff, §3.6) |
|---|---|---|---|
| Orthogonal map fit | `orthogonal_procrustes` + `ProcrustesAdapter` (canon, Bench 562 GOAT: round-trip 4.47e-8, 16.17 µs @ d=256, 0 allocs hot path); in-repo consumer `kv_share_align.rs` (RoPE-commuting variant, i1251) | katgpt-spectral; riir-infer | Same PRIMITIVE. TransLatent fits N maps via **generalized Procrustes on pairwise cross-moments to a shared frame** (an N-way objective, iterated to fixed point); canon fits ONE pairwise map from anchor pairs. Different fit data (document states at paired positions vs steering/intent directions) and different objective (shared-frame consistency vs per-pair alignment) |
| Normalization stack (μ, T, n) | alignment census standardizes token-centered unit-Frobenius batches (d_Proc is width- AND coordinate-frame invariant, `/k` normalized) | riir-infer `alignment_census.rs` | The census MEASURES frame-invariant distance; TransLatent CONSTRUCTS the frame. T's gain term (`t = g^½ s^−½`, the NEXT BLOCK's RMSNorm gain) ships nowhere — the census normalizes by batch norm, not per-coordinate gain-aware units. A real numeric delta |
| Unpaired fit (OT + Procrustes + held-out seed selection) | **`leakage_probe`** (Issue 736): PCA whitening → CSLS-corrected entropic Sinkhorn → orthogonal-Procrustes polar factor, deterministic multi-start against wrong-basin lock-in — cites vec2vec **arXiv:2505.12540**; `gw_alignment` (Issue 743) structure-only Gromov–Wasserstein | katgpt-rs | Same mechanism CLASS (unpaired OT→Procrustes alignment). Different SURFACE: leakage_probe is a cross-space ATTRIBUTE-LEAK audit over embedding spaces (a security instrument); TransLatent fits frames for FUNCTIONAL state translation at residual mid-depth over text corpora, with held-out attach. The fit kernel half exists; the functional-translation frame does not |
| Char-offset cross-tokenizer position pairing | NONE ships (grep above — all hits are wgpu buffer-offset alignment) | — | Genuine gap. Our cross-dim pairing lived in the i1254 band-cart (equal-band join precondition) — an index-band contract, not a character-offset law |
| Held-out attach to a frozen frame | canon adapters fit per-pair; `SubspaceAdapter` joint-SVD shared subspace | katgpt-canon | No N-way frame with frozen coordinates + one-map attach exists. The frame (N maps, not N(N−1)) is the delta |
| State-replace stitch (receiver continues from a translated state) | capture seams ship on develop (`closed_form_write` CaptureSink; Issue-594 ternary hook `forward_qwen_deltanet_ternary_with_capture`; the census taps ride them); **the replace/stitch seam does NOT ship on develop** — it lives in the i1254 cell branches (`i1254-diag` unmerged, keep-record) | riir-infer | The 044/045 record stands: Procrustes fit primitive ships, the state-REPLACE seam is cell-code only |
| Shared SAE dictionary + steering through the frame | trained component (TopK SAE, gradient descent) — deliberately not our modelless surface; our steering lanes (latent_steering_bridge, Plan 391; canon direction adapters) fit modelless | riir-ai/katgpt-rs | Optional trained lane of the paper. The steering result transfers through SUPERVISED directions too (97%) — a modelless path exists around the SAE |
| Plato's Key replication | **i1254 A2 G1 PASS (Bench 1290)**: closed-form orthogonal-Procrustes map on paired-recall keys carries factual recall across training generations at **0.9048** vs identity 0.3429 — the paper's central predecessor claim replicates HERE | riir-infer Bench 1290 | Our A2 fit on FACT KEYS; TransLatent's appendix says the document-fitted frame matches fact-fit on swaps (0.288 ≈ 0.286) while winning ~22× on document loss (0.899 vs 0.041). Directly informs any re-registration's fit-data choice |
| Displacement-direction shared functor space | riir-ai Issue 1265 (`cross_game` Procrustes estimator upgrade, landed `ff4bfc109`): N rotations into ONE shared functor space, the chaining law | riir-ai | 1265 is the DISPLACEMENT-direction cousin (per-pair displacements share one rotation); TransLatent is the STATE frame (whole residual states). Complementary constructions of the same N-way insight; the chaining datum (A→B→C ≈ 99% of A→C, 044's table) is the shared premise |

**Citation correction owed (this session):** riir-infer 044 and riir-train 508 cite
vec2vec as arXiv:**2505.21840** — wrong. vec2vec ("Harnessing the Universal Geometry of
Embeddings", Jha, Zhang, Shmatikov, Morris) is **arXiv:2505.12540** (verified on arXiv
this session; katgpt-rs `opt_in_features.md` §95 already cites it correctly). Both notes
fixed in the same commit as this note (one-token edits, the PRH-ID-correction precedent).

---

## 3. External prior art (the §4 search agents' findings, condensed)

Two parallel search agents ran 2026-12-12 (~40 works located, IDs arXiv-verified). The
landscape is DENSE — TransLatent is the strongest instance of a class, not a vacuum:

- **Model stitching lineage:** Lenc & Vedaldi 2015 (arXiv:1411.5908); Bansal et al.
  NeurIPS 2021 (arXiv:2106.07682 — the loss-gap recovery protocol TransLatent follows);
  **Chen et al. NeurIPS 2025 (arXiv:2506.06609)** — affine residual-stream maps transfer
  SAE weights/probes/steering vectors across LM sizes (the "linear stitch" baseline
  TransLatent beats); "Functional Alignment Can Mislead" (ICML 2025) — the caveat paper
  motivating orthogonal-only maps. Smith/Mannering/Marcu per the agent.
- **Cross-model activation maps:** Oozeer et al. ICML 2025 (arXiv:2503.04429, learned
  linear maps transfer safety interventions); Armstrong et al. (arXiv:2611.12675, pairwise
  ridge maps on unlabeled prompts); Zhou et al. (arXiv:2608.27115, Procrustes on parallel
  sentences between monolingual models); Bagheri (arXiv:2612.00530 — the NO-map
  identity-transfer question, fails across independent pretrains); CRT refusal transfer
  (arXiv:2612.11053 — gradient-free orthogonal map + closed-form weight edit; cites
  Plato's Key).
- **One-shared-frame precedents (the not-literally-first finding):** **Multi-Way
  Representation Alignment (arXiv:2602.06205, ICML 2026)** — N-way joint fitting of
  coordinate frames among many models (CIFAR-100); **Five Architectures One Shared Space
  (arXiv:2610.33495)** — GPA, no fixed reference, five frozen models, final-layer
  retrieval 0.91–0.93, NEGATIVE on mid-layer transfer; **Universal Activation Bus
  (arXiv:2608.09521)** — one learned adapter pair per model into a shared space across
  five LMs, including cross-model prediction from frozen upper layers (learned linear,
  matched-text, not orthogonal/unpaired). TransLatent's specific combination (orthogonal
  maps + next-token function transfer + unpaired option + 20 models + in-frame
  dictionary/steering) is the scale claim; the one-map-per-model IDEA has published
  ancestors (Alaux et al. 2019 hyperalignment, arXiv:1811.01124; Gower GPA 1975).
- **PRH follow-ups:** Gröger & Brbić "Aristotelian View" (arXiv:2602.14486, ICML 2026 —
  the local-vs-global pushback); Balestriero et al. (arXiv:2610.39302) + Ziyin et al.
  (arXiv:2507.01098) — convergence proofs; GeoWarP (arXiv:2610.09411 — Wasserstein
  Procrustes, pair-free cross-modal); Jacobian-space PRH (arXiv:2611.33304 — whitened
  cross-model rotation transfer in J-space; a Plato's-Key-family follow-on).
- **vec2vec = arXiv:2505.12540** (ID correction above); mini-vec2vec (arXiv:2510.02348 —
  the linear-map successor).
- **Shared dictionaries:** Anthropic crosscoder (Transformer Circuits Thread, Oct 2024 —
  no arXiv); SharedSAE (arXiv:2609.04344); Universal SAE (arXiv:2502.03714, ICML 2025);
  Lan et al. (arXiv:2410.06981 — feature universality census; "geometrically similar even
  when individual features do not line up one-to-one" — the neurons-differ finding's
  precedent).
- **Steering transfer:** AxBench = arXiv:2501.17148 (confirmed); Huang et al.
  (arXiv:2501.02009, linear-transform steering transfer); cross-architecture steering
  systematic evaluation (arXiv:2608.05164); truthfulness hyperplane (arXiv:2407.08582).
  **Published counter-datum to direction-cosine-only transfer claims:** transfer succeeds
  through maps even where raw direction agreement is low — TransLatent's own
  neurons-differ numbers (write-dir cos 0.06, feature corr 0.91) say the same.
- **Plato's Key status:** still blog-only (no arXiv) as of 2026-12-12; documented
  follow-ons: TransLatent (2612.09098), the J-space paper (2611.33304), CRT (2612.11053).

---

## 4. Distillation — modelless component inventory (Path 0, compact)

The value is the MATH (frame construction), not a training loop — the fit is
closed-form-per-sweep (thin SVD per Q update), deterministic given the data, and the LM
weights never move. **MODELLESS-VALIDABLE wholesale.** The panel skip is disclosed: this
is an inference-side paper (§0 technique-stripping pass ran; no optimizer/loss/RL framing
in the abstract; the one trained component is the optional SAE dictionary, marked below —
no riir-train routing question arises, so the three-track adversarial panel was skipped
per the skill's inference-side exemption).

| Component | Analog ships? | Extraction without GD |
|---|---|---|
| μ/T/n/Q fit (N-way GPA) | partial — pairwise Procrustes ships (canon); N-way GPA does not | YES — closed-form per sweep, deterministic; the frame is a frozen artifact (BLAKE3-sealable) |
| Gain-aware diagonal units (next-block norm gain) | no | YES — one stats pass per model over its own states + the block's gain vector |
| Char-offset position pairing | no | YES — pure string index alignment |
| Unpaired OT fit | partial — leakage_probe ships the Sinkhorn→Procrustes class | YES — OT matching + Procrustes iterate; seed by held-out transport cost |
| Held-out attach | partial — canon fits per-pair maps; no frozen-frame attach | YES — one Procrustes against frozen frame coordinates, others held fixed |
| State-replace stitch | no (cell branches only) | YES — one matmul + one copy at (layer, position), the i1254 seam shape |
| Shared SAE dictionary | no | NO — trained (TopK SAE). Optional: supervised directions transfer through the frame at 97% (paper), and our steering lanes are modelless — the SAE is skippable |

---

## 5. Fusion — what TransLatent × this stack produces that neither has alone

1. **The N-way frame is the constructive upgrade to the parked pairwise lane.** i1254's
   design (pairwise Procrustes on fact keys, band-cart pairing) maps onto TransLatent's
   frame directly: fit document states (not fact keys) at half depth, N maps into one
   frame, attach held-out checkpoints with one map. The paper's own appendix supplies the
   fit-data law: **document-frame ≈ fact-rotation on key swaps (0.288 vs 0.286) while
   winning 0.899 vs 0.041 on document loss** — a re-registration that fits documents does
   not pay for generality on the fact-transfer metric. The chaining datum (Plato's Key:
   A→B→C composed ≈ 99% of A→C) is the frame's premise made constructive.
2. **League-retarget bridging (the concrete future consumer).** The alignment census's
   same-lineage pair (Bonsai-2 vs Bonsai-2.5, Bench 1313: state 0.127, late blocks
   diverge most) is exactly the pair class a frame would bridge — the census MEASURES the
   generation gap; the frame CLOSES it, letting per-generation instruments (census
   fixtures, capture pins, decision heads) compose across retargets instead of re-pinning.
   Depth agreement: their half-depth read matches our census finding that late blocks
   diverge most, and Plato's Key's transfer-selected band (22–38% depth; our A2 selected
   ℓ=24/64 ≈ 37.5%). A frozen league frame (BLAKE3-sealed, "do not refit" law — theirs
   and ours) is the named artifact.
3. **The pairing law upgrade.** Char-offset pairing replaces the band-cart's equal-band
   precondition — one of the control-structure weaknesses the A1 ControlsUnclean verdict
   flagged lived in pairing/control structure, not in the transfer signal (which read
   ~2× every control, p=0.0001 paired).
4. **The 424–427 reconciliation (recorded, not a re-open claim).** riir-train Benches
   424–427 closed cross-arch modelless direction transfer NEGATIVE on the
   direction-COSINE-AGREEMENT axis (G6 ≥ 0.5 agreement); the closure bar names
   "non-hidden-state construction" as the re-open condition. TransLatent IS
   hidden-state construction, so no trigger fires — but its numbers reconcile the two
   metrics: raw write-direction cosine across families is structurally LOW (median 0.06)
   even while functional transfer through the frame reaches 97%. Our negative measured
   the agreement metric; the frame lane's claim lives on the functional-transfer metric.
   Any future re-registration should pre-register the functional axis, not agreement.
5. **The measurement complement.** The alignment census (i1268) and 646's paired-alignment
   metric law measure alignability; the frame is the constructive counterpart. 646's ρ
   floor (Procrustes-on-k-anchors is the only certifying metric) is the acceptance
   instrument any frame fit would be gated by here.
6. **The loader-arm prerequisite is already discharged.** The Bench 1298 rider named the
   `rope_freqs.weight` loader arm "a prerequisite for any honest A1 retry"; Bench 1318
   landed it AND proved llama.cpp parity on a rope-scaled checkpoint — a future
   registration inherits a working recipient path and must not re-list it as a blocker.

---

## 6. Decision-family + game-context reframes (per-family rows, greps cited)

- **refine:** grep `checkpoint|model_swap|swap_model|drafter_checkpoint` over
  `riir-refine/src` → hits are kernel-corpus rule STRINGS (mined training-checkpoint
  vocabulary) + a compose_screen alias table. The fixer serves ONE ternary drafter; rule
  corpora are modelless-embedded. **Not-transferable** — no multi-model surface; a frame
  would add a rotation per model with zero consumers.
- **rethink:** grep `checkpoint|model_id|encoder_id|swap|lane_backend` over
  `riir-rethink/src` → `ENC_CHECKPOINT_LABEL` ("ONE checkpoint serves today"), the
  `ckpt:<checkpoint>` worker registry, heads refusing cross-checkpoint width mismatches
  loud (the private encoder arm: "a different checkpoint? refuse loud"). **Corroboration +
  not-transferable now:** the frame premise (one shared space) is exactly what makes
  heads checkpoint-portable — the NAMED future consumer is a second encoder checkpoint
  family (multilingual, or a model upgrade) landing in rethink; today head refit is
  cheap and one checkpoint is seated, so no action. The `ckpt:` worker-registry seam is
  where a per-model map would mount if that day comes.
- **instinct:** grep `checkpoint` over `riir-instinct/src` → zero hits. Winners are
  per-suite head artifacts inside one checkpoint family. **Not-transferable** (same
  head-refit economics).
- **reflex:** grep `residual_stream|hidden_state|activation` over `riir-reflex/src` →
  zero hits. The modelless engine carries no LM latent states at all. **Not-applicable**
  — the frame's surface does not exist there.
- **Game (riir-ai):** cognition is hand-designed modelless latent space (sigmoid drives,
  FSM) — no trained residual streams, so TransLatent's premise (independently TRAINED
  models converge) has no target. The 1265 cross_game upgrade is the displacement cousin
  (recorded in §2). **Corroboration, no consumer.**
- **riir-train:** Plan 391 (the vec2vec trained arm) — TransLatent's unpaired
  closed-form frame is the modelless rival to a trained translator (86% unpaired, no
  GD, frozen artifact); design-input note only, no plan owed (the ungoat discipline).

---

## 7. Verdict

**Gain** — the deltas are real and recorded; NOT GOAT/Super-GOAT, and explicitly NOT a
new cell. Reasons, in the 044 precedent's shape:

1. The generic fit primitive already ships (canon Bench 562; in-repo consumption via
   `kv_share_align.rs`), and the unpaired-alignment class ships (`leakage_probe`,
   `gw_alignment`) — the paper is itself the mechanism class's published prior art at
   scale.
2. **No i1254 re-open trigger fires.** The closed cell's triggers are (1) a consumer
   lane needing a cross-arch adjudication — TransLatent is a publication, not a
   consumer lane; (2) the A1-honest recipient self-map ceiling run being filed/executed —
   it is not; (3) the rope_freqs.weight loader arm landing — FIRED and DISCHARGED
   2026-12-09 (Bench 1318) before this paper existed. The A1 re-registration remains
   DEFER ("a NEW pre-registration with a NEW BAR SET, never a retune" — adjudicated via
   delegated Claude verdict per the gating law; the close HISTORY row's 'owner-tier'
   gloss is a gate nobody set and is corrected here).
3. The alignment census's PARK stands (2026-12-11 re-adjudication): TransLatent changes
   neither the pre-selector's premise nor its ≥10×-fewer-forwards bar.
4. No Super-GOAT wording anywhere: this note files NO new primitive claim — the
   constructive frame ships nowhere and has no consumer; tiers re-grade ONLY on a
   passing cell.

**MOAT gate:** riir-infer — public inference-substrate novelty (cross-model residual
translation protocol), upstream-clean, no game/chain/cognition semantics. Fits, same as
044's gate. katgpt-rs owes no new primitive (the fit kernel + unpaired-alignment class
already ship there; consume, never fork — any future cell imports
`katgpt_spectral::procrustes` exactly as `kv_share_align.rs` does).

**Smallest-artifact rationale (ungoat discipline):** the distillation itself is the
durable artifact. Files this commit: this note; one-line vec2vec ID fixes in riir-infer
044 + riir-train 508; Addendum 4 on 044 (the parent lane's pointer). No issue, no plan —
**no trigger fires, so there is no consumer and nothing to run**; the deltas are design
inputs for whichever future lane re-opens the record (a new pre-registration, adjudicated
by delegated verdict). The re-registration design inputs (document-state fit, char-offset pairing,
half-depth, N-way frame + attach, functional-axis bars, leakage_probe-class unpaired
arm, 646 ρ acceptance) live in §5 and are the property any future A1 pre-registration
should cite.

**Falsifiers:** N/A this round — no cell ran; the paper's numbers are quoted, not
reproduced. The next falsifier set belongs to the deferred re-registration, and
must be pre-registered fresh per the close verdict's retry law.

---

## References

- TransLatent paper arXiv:2612.09098 (v3 2026-12-10); repo github.com/poloclub/TransLatent
  @ `3ce7836c294ac3db888aa0ac36947197a17debec` (MIT) — README + docs/method.md +
  paper/experiments/appendix/{fact_fitted_rotation,negative_results} read from the clone
  this session; clone removed at the filing commit. Numbers as-published, not reproduced.
- riir-infer: `.research/044` (Plato's Key + Addenda 1–3; A2 PASS Bench 1290, A1
  ControlsUnclean Bench 1298, READ A Bench 1317, loader arm Bench 1318);
  `.benchmarks/1290…1298…1317…1318…1281`; `src/alignment_census.rs` (i1268),
  `src/kv_share_align.rs` (the in-repo procrustes consumer), `src/closed_form_write.rs`
  (the CaptureSink seam), `.issues/1268` (PARK of record).
- katgpt-rs: `crates/katgpt-spectral/src/procrustes.rs` (Bench 562),
  `leakage_probe` (Issue 736; `opt_in_features.md` §95 — cites vec2vec 2505.12540
  correctly), `gw_alignment` (Issue 743), `.research/646` (PRH JEPA proof + ρ floor),
  `.research/540` (vec2vec), `.docs/05_adaptation/canonical_intent_space.md`.
- riir-train: `.research/508` (geometric imprinting; ID fixed this commit),
  `.research/509`; `.benchmarks/424–427` (the cross-arch direction-transfer negative —
  repo-qualified citation), Plan 391.
- riir-ai: Issue 1265 (cross_game Procrustes estimator upgrade, `ff4bfc109`).
- §4 search agents' key citations (IDs arXiv-verified): 1411.5908, 2106.07682, 2506.06609,
  2503.04429, 2611.12675, 2608.27115, 2612.00530, 2612.11053, 2602.06205, 2610.33495,
  2608.09521, 1811.01124, 2602.14486, 2610.39302, 2507.01098, 2610.09411, 2611.33304,
  2505.12540, 2510.02348, 2609.04344, 2502.03714, 2410.06981, 2501.17148, 2501.02009,
  2608.05164, 2407.08582; Transformer Circuits Thread crosscoder (Oct 2024, no arXiv).
