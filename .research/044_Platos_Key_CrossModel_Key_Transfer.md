# Research 044: Plato's Key — Cross-Model Key Transfer by Closed-Form Rotation

> **Source:** "Plato's Key" — Hazy Research (Stanford) blog, 2026-11-25,
> <https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key> (Vivien Cheng et al.;
> blog-first, no arXiv ID surfaced as of 2026-11-26). Base hypothesis: Huh, Cheung,
> Wang, Isola, "The Platonic Representation Hypothesis" (ICML 2024,
> arXiv:2405.07987 — ID corrected 2026-12-02; this note's original 2405.14850
> resolves to an unrelated math paper). Adjacent: Jha et al., "Harnessing the Universal Geometry of
> Embeddings" (vec2vec, **arXiv:2505.12540** — ID corrected 2026-12-12; this note's original
> 2505.21840 resolves to a different work; `katgpt-rs/.docs/09_feature_catalog/opt_in_features.md`
> §95 cites the correct ID).
> **Date:** 2026-11-26
> **Status:** Active — PoC cell filed at `riir-infer/.issues/1254_platos_key_cross_model_transfer_cell.md`
> **Related Research:** katgpt-rs Research 459 (canonical intent space — the `katgpt-canon`
> adapter substrate this consumes); this repo's 041/043 are unrelated lanes
> **Related Plans:** none yet (issue-first per the ungoat discipline; a plan follows only if the cell passes)
> **Classification:** Public (riir-infer is a sanctioned public substrate repo; the paper is public)

---

## TL;DR

A **rotation + one global scale, fit in closed form** (orthogonal Procrustes on
paired-recall keys, thin SVD), lets one frozen LLM use another's representations:
a donor's hidden state at the last subject token, rotated and scaled, swapped in
for the recipient's own state at the corresponding layer, flips the recipient's
factual-recall answer (median transfer accuracy 41% vs 55% self-swap, 20 model
pairs, 12 base LLMs, eight families, 1.5B–27B). Rotations chain (A→B→C retains
99% of A→C) and compress (256 principal components retain 74%) — consistent with
LLMs being rotated views of one shared lower-dimensional key space. A rotated
donor key recovers **18% of the recipient's dark memories** (facts it stores but
fails to recall), with no weight updates.

**Distilled for this stack (modelless, inference-time):** the whole protocol is
GD-free by construction — closed-form SVD fit offline per model pair, frozen as a
BLAKE3-sealed artifact, applied at serving as one matmul + one state replace at a
chosen (layer, position). The generic fit primitive ALREADY SHIPS upstream:
`katgpt_spectral::procrustes` (`orthogonal_procrustes`, mean-centering built in,
`ProcrustesConfig { center, force_det }`), GOAT-gated as `katgpt-canon`'s
`ProcrustesAdapter` (Bench 562: residual 0.0000%, round-trip 4.47e-8, BLAKE3
bit-identical, 16.17 µs @ d=256, 0 allocs hot path). What does NOT ship is the
protocol around it: paired-recall fact mining, subject-token key capture, the
recipient-side state-REPLACE seam, functional transfer eval, dark-memory probes.

---

## 1. Paper core findings (numbers of record, as published 2026-11-25)

| Finding | Number |
|---|---|
| Transfer accuracy (rotation map, 20 pairs) | median **41%** (range 34–46%) |
| Self-swap reference (recipient's own other-fact key) | median 55% → rotation retains median **73%** (60–93%) |
| Flexible maps (ridge w/o rescale, whitened rotation, MLP) beat the rotation | only **7%** of comparisons (Holm-corrected p < 0.05) |
| Unsupervised (no paired facts) Wasserstein Procrustes | median 87% of the supervised rotation |
| Layer selection by mKNN (the PRH geometric metric) instead of transfer-val | median transfer **4.5%** — ~1/10th; mKNN peaks in the first 5% of depth, transfer peaks at **22–38%** |
| Chained rotations (A→B→C, composed, B never run) | median **99%** of direct A→C (40/47 chains ≥ 95%, none < 92%) |
| Compressed keys (256 PCs per LLM) | median **74%** of full rotation; 16 PCs → 4%, 512 PCs → 87% |
| Dark memories among donor-recalls/recipient-misses | **56%** qualify (ICL / paraphrase / rank-1-of-≤50 checks) |
| Rotated donor key recovers dark memories | **18%** (267/1,463); best control ≤ 1.1% |

Mechanism frame: factual recall as key–value lookup — early-to-middle layers build
a key at the last subject token; later layers retrieve the value from the weights.
The paper swaps the **key**, never the value, never the weights. Scale matters:
keeping the recipient's usual spread beats least-squares-fitted scales.

## 2. Internal prior art — the controlling records (grep-verified this session)

The first-pass `rg` sweep returned zero and was WRONG — the authoritative workspace
grep surfaced three load-bearing internal records. The §1.5 verdict below is graded
against them.

**(a) The generic fit primitive ships — twice.** `katgpt-spectral/src/procrustes.rs`
ships `orthogonal_procrustes(a, b, n, d, out_rotation, scratch)` with
`ProcrustesConfig::center` (default true — the paper's mean-centering) and
det enforcement; `katgpt-canon` wraps it as `ProcrustesAdapter` plus
`SubspaceAdapter` (joint SVD, cross-arch shared subspace) and `MaskAdapter`
(katgpt-rs `.docs/05_adaptation/canonical_intent_space.md`; GOAT G1/G2/G4 PASS,
Bench 562, 2026-07-28).
**Signal-diff (§3.6):** canon fits its map from anchor pairs of **steering/intent
directions** for snapshot-swap and steering adapters; Plato's Key fits from
**paired-recall fact keys** and evaluates **functional recall transfer by state
replacement**. Different fit data (directions vs subject-token keys), different
eval (direction agreement vs argmax flip), different apply site (adapter output vs
mid-forward state replace). Coverage of the FIT is real; coverage of the PROTOCOL
is not. No new primitive needed — the PoC consumes or locally reimplements the fit
(issue_925 test-local one-sided Jacobi precedent).

**(b) riir-train Benches 424–427: the stack's own cross-arch NEGATIVE — the burden this note carries.**
(Ownership corrected after verdict round 1: the canon demotion benches live in
RIIR-TRAIN — `424_canon_p3_rust_discrimination`, `425_canon_p3b_gemma_layer_sweep`,
`426_canon_p3c_corpus_and_length`, `427_canon_p4_recipe_d_length_matched` —
referenced unqualified from katgpt-rs `.docs/05_adaptation/canonical_intent_space.md`;
katgpt-rs's OWN 424–427 are unrelated benches — dd_tree / gdn_tree / tilr /
manifold_erasure / mance_svd. Bench 562 (canon GOAT) IS katgpt-rs.) katgpt-canon's
cross-arch Super-GOAT headline is PERMANENTLY DEMOTED: four
hidden-state methods failed G6 ≥ 0.5 cross-arch agreement — per-model centroid +
Procrustes **−0.33**, difference-of-means +0.46 (token-count confound), intermediate-layer
probe +0.19, length-detrended −0.15, length-matched corpus +0.009 — "the failure is
cross-arch disagreement, structurally ~0, not length, not noise"; the modelless path
was declared exhausted, "reopens only on non-hidden-state construction" (Proposal 010 draft).
**Signal-diff:** 424–427 measured **steering-direction agreement** (cosine between
per-model derived directions, unsupervised alignment). Plato's Key measures
**functional recall transfer** (paired-recall supervised fit, layer selection by
validation transfer at 22–38% depth, argmax flip on held-out facts). Different
measurement — BUT the demotion is the falsifier context the PoC cell must carry.
⛔ Scale discipline (verdict round 1): the PRIMARY cell must run IN the paper's
validated range (1.5–27B) — a below-floor null cannot settle architecture vs
scale, so it cannot extend 424–427. Primary pair: Ternary-Bonsai-2.5-27B
(`qwen35` GDN hybrid, header-verified) × Gemma-2-2B (dense, restore-gated per
riir-train Issue 617) — cross-arch, both in range; a same-arch in-range pair
(Bonsai-2 ↔ Bonsai-2.5, both header-verified `qwen35` 64-block) isolates
training variance from architecture; the 0.8B × 1B pair is demoted to a cheap
smoke whose null is pre-registered INCONCLUSIVE-below-floor. A pass does NOT
auto-reopen canon's steering claim (different measurement, different task); an
in-range null DOES extend the negative to a third measurement class (steering
directions, probe layers, now functional keys).

**(c) The forward-intervention seam exists in kind.** `PrefillContext.census_column_scale:
Option<(layer, column, f)>` + the `batched_mlp` hook (`src/deltanet/forward.rs`,
feature `neuron_census`, Issue 1241) is a **multiplicative activation push**,
single model, census readout.
**Signal-diff:** the swap needs **REPLACEMENT of one position's full state** under a
**cross-model map** with a **recall consumer**. Sibling seam shape (set-once before
a read, cleared after), not coverage — a `state_replace`-shaped hook is new, small,
and naturally test-level first.

**(d) Adjacent lanes on the factual-memory axis.** `closed_form_write_cell`
(Issue 1189) writes facts into ONE model's weights in closed form (construct →
sealed envelope → demote/reload identity) — no cross-model map, no runtime swap.
`readout_screen` (Issue 1250) is a weights-only logit-lens readout — the paper's
dark-memory rank probe is forward-side, a different instrument. Specdec lanes
(1179/1183) are two-model runtime cooperation at the TOKEN level (draft/verify),
not the state level. Deletion-mask lane (1208) ships the artifact-law template this
idea borrows: base-BLAKE3 binding, RLE+zstd, optional Ed25519, router-frozen,
monotonic mount — the exact freeze shape a donor-key table should wear.

**(e) Matrix machinery all exists:** one-sided Jacobi SVD (test-local f64,
`katgpt-attn/tests/issue_925_procrustes_probe.rs`), symmetric Jacobi
(`katgpt-core` `SymmetricEigScratch`), PCA/compression via katgpt-core spectral
(`basis_split` whitening + rank truncation). Zero new linear algebra required.

*Verification note:* §2's internal records were grep-verified this session with the
workspace grep tool after a first-pass `rg` sweep returned false zeros; the 424–427
REPO ownership and the donor-file-on-disk claims were corrected in verdict round 1
(the reviewer checked disk; the coordinator re-ran `ls` on both `.benchmarks/` dirs
and `riir-train/data/` to confirm — MiniCPM5-1B-F16.gguf is ABSENT despite the
riir-train AGENTS.md LOCAL-KEEP row, which is stale vs disk). Verdict round 2 added
the ARCHITECTURE LAW: a model's architecture is read from `general.architecture`
in the GGUF header (probe `scripts/plan402_gguf_probe.py`), never from the filename —
the round-2 draft paired a DFLASH DRAFT HEAD (`Qwen3.8-27B-DFlash2`, 5-block,
non-causal, cannot recall) as if it were a full LM, and every in-range model on
disk is `qwen35`-family, so the in-range cross-arch pair requires the restore-gated
gemma-2-2b (coordinator re-ran the header probe on all three files to confirm).
Tool note (reworded per verdict round 3): `rg` was not ABSENT — it resolves
through a shell-function wrapper that a non-interactive shell can fail to
resolve; the first-pass zero-hit sweeps were tool-RESOLUTION artifacts. The
lesson stands: a zero-hit result from a tool that may not have run is not
evidence — the workspace grep tool is the verification instrument of record.

## 3. External prior art (searched 2026-11-26)

- **PRH** (arXiv:2405.07987, ICML 2024): geometric similarity (mKNN) across models
  — the paper itself shows mKNN layer selection yields ~4.5% transfer: geometric
  similarity ≠ functional interchangeability. Plato's Key is the functional test.
- **vec2vec** (arXiv:2505.21840): unsupervised translation between embedding
  spaces via TRAINED adapters — no functional recall swap, no closed form.
- **ROT** (Du et al., 2026): rotating hidden states toward contextual vectors —
  WITHIN-model hidden-state correction for recall; no cross-model map.
- **Cross-Architecture Semantic Geometry** (SSRN 2026): PCA + orthogonal
  Procrustes on residual activations — geometric pipeline, no functional swap.
- **Hazy's MLPs-as-key-value-memories line** ("Stuffing MLPs Full of Facts",
  2025-11-28 blog): the memory frame the paper operationalizes.
- Nothing found (2 searches + landscape sweep) that does the functional
  cross-model recall swap or the dark-memory unlock before 2026-11-25.

## 4. Distillation — modelless component inventory (Path 0, compact)

The paper is already GD-free, so every component is modelless-validable; the
table records what ships vs what the cell adds.

| Component | Modelless | Ships today | Delta for the cell |
|---|---|---|---|
| Rotation fit (Procrustes, centered) | closed-form SVD | YES — `katgpt_spectral::procrustes` (or test-local Jacobi, issue_925 precedent) | none |
| Global scale (spread match) | closed form | report norms exist | ~10-line addition (paper's scale law, NOT least-squares — the paper shows LS scales underperform) |
| Paired-recall fact mining | forward probes | CPU forwards ship | fact set (16 relations), direct-prompt recall filter |
| Donor key capture @ (layer, subject pos) | forward read | forwards ship | residual readout at position |
| Recipient state REPLACE @ (layer, pos) | forward hook | sibling of `census_column_scale` (multiplicative, scale≠replace) | test-level replace hook |
| Layer selection ℓA/ℓB | validation sweep offline | — | sweep 22–38% depth band + mKNN contrast arm |
| Transfer eval + controls (identity / random rotation / shuffled keys) | argmax walks | league walk machinery | fixture |
| Dark-memory detection (ICL / paraphrase / rank-1) | forward probes | rank surfaces near readout_screen | three checks, report-only arm |
| Chained rotations (compose R·R) | matmul | — | free |
| Key compression to k PCs | spectral | katgpt-core `basis_split`/Jacobi | truncation arm |

**Track separation (one verdict per track):** modelless track — everything above,
PRIMARY, filed as Issue 1254. Training track — "donor-rotated keys as distillation
targets" **audited discard**: the distill lanes' teachers are text-output models;
a pre-answer hidden state is not a supervision target without a consumer that
consumes representations, and the paper shows closed-form ≈ trained maps (MLP
rarely better), so there is no training gain to chase. Self-adaptive track — the
fit is offline-per-pair, not runtime-adaptive; no EMA/refinement loop is claimed.

## 5. Fusion — what paper × stack produces that neither has alone

1. **The adjudication cell (primary value).** riir-train's Benches 424–427
   measured cross-arch hidden-state agreement ≈ 0; the paper measures functional
   transfer succeeding. Running the paper's protocol on OUR in-range cross-arch
   pair (Bonsai-2.5-27B × Gemma-2-2B — the 4090/amo rig lane, never m3)
   adjudicates the tension: pass ⇒ paired-recall functional eval is the missing
   ingredient (and the canon demotion's scope note gains a measured boundary);
   in-range null ⇒ the negative extends to a third measurement class. Either
   result is a durable record — this is why the cell is pre-registered with BOTH
   outcomes.
2. **Frozen donor-key table (the serving primitive, post-cell).** Fit once per
   model pair offline; freeze {R, s, means, ℓA, ℓB, donor-key rows for a subject
   set} as a BLAKE3-sealed artifact in the deletion-mask RIMSK shape (base-BLAKE3
   binding, monotonic mount, no runtime minting); at serving, a **sigmoid-gated**
   low-confidence recall (never softmax) consults the table and swaps — the donor
   model never runs at serving time. Zero weight writes, one matmul, armed
   promote-only, unarmed boots byte-identical (env-switch law).
3. **Chained-rotation hub law.** One map per checkpoint into a shared space
   instead of pairwise tables (the paper's 99% chain retention) — matters when N
   serving checkpoints each need donor tables; composes with (2).

## 6. Game-context and consumer-context reframes (honest, thin)

**⚠ Challenge Addendum (2026-11-26, owner challenge: "closed form should hit
modelless way too?") — the game-reframe grade below was WRONG and is corrected
to MODERATE.** The first sweep missed the closest modelless-stack cousin
because the code-vocab grep explicitly FILTERED OUT `cross_game` hits (meant to
exclude false positives, it excluded the real one — the same tool-trust failure
as the rg zero-hits). `riir-ai/crates/riir-engine/src/latent_functor/cross_game.rs`
(shipped, Super-GOAT-gated, Plan 303 T5.5) ALREADY implements the paper's
pattern on the modelless game stack: paired cross-domain latents → estimate a
transfer functor → apply to held-out latents → evaluate. Signal-diff at
estimator granularity: its `estimate_cross_game_functor` is a MEAN-DISPLACEMENT
+ cosine-coherence fit (ONE direction vector; per-pair displacements must share
one direction), while Plato's Key's estimator is orthogonal Procrustes + global
scale (a full rotation map, one thin SVD, deterministic) — strictly more
expressive exactly where the paper says the shared space is a ROTATED view
(per-pair displacements point in many directions related by one rotation;
mean-displacement coherence ≈ 0 there, Procrustes residual tiny). The paper's
chaining law (A→B→C ≈ 99% of A→C) also collapses an N² pairwise functor table
to N rotations into one shared functor space. Upgrade cell filed as
**riir-ai Issue 1265** (`1265_cross_game_procrustes_estimator_upgrade.md`,
landed `ff4bfc109`; first filed as 1264 in a shared checkout and renumbered
after origin independently allocated 1264 — INDEPENDENT dual allocation,
renumber note in the file). The rulewright/consumer half below STAYS
thin — grep-confirmed: no embedder-version/seed machinery exists in
reflex+refine src (one embedder, shared by all corpora), and the determinism
law (BLAKE3 byte-identity pins on frozen picks) fights an approximate
rotation-ported corpus; auth fingerprints carry no versioning surface either.
The original thin-grade text is kept below for the record.

- **Game:** the stack's NPC cognition is modelless latent belief kernels, not LLM
  forwards — the analog (two environment variants' belief geometries aligned by
  one rotation into a shared KG space) exists conceptually but no consumer asks
  for it; recorded, not filed.
- **Consumer (rulewright, the priority-1 two-sided check):** retrieval corpora all
  share ONE embedder (`ModellessEmbedder`), so rule-corpus spaces are already
  co-geometric — no rotation is needed anywhere on the rulewright path. The
  mechanism does not improve the self-evolve stack; it serves the inference-perf
  league (fusion-priority 3). Recorded honestly: the ladder orders effort, and
  this files at priority 3.

## 7. Verdict

**Gain** — mechanism externally proven (paper, fresh 2026-11-25) and actionable
for the stack; NOT Super-GOAT: the generic primitive already ships (canon, Bench
562), the paper is itself the mechanism's published prior art, and the product
selling point ("serving models rescue recall with another model's frozen keys")
has **no consumer lane in the serving stack today** — the decision family serves
classifications, not factual recall. Fusion idea (frozen key-table serving +
adjudication value) is novelty-TBD and is filed as the issue below — no
Super-GOAT wording is claimed, and tiers re-grade ONLY on a passing cell.

Not PASS: three concrete unblocks exist — the adjudication cell (424–427
tension), the replace-shaped sibling seam, and the artifact-law template the
serving primitive would wear.

**MOAT gate:** riir-infer — public inference-substrate novelty (cross-model state
transfer protocol + forward-state intervention seam), upstream-clean, no
game/chain/cognition semantics. Fits. katgpt-rs — no new primitive owed (canon
ships it); this note is NOT filed there. Boundary note: `katgpt-spectral` is not
yet in riir-infer's dep allowlist — the cell is TEST-LOCAL first (the
`issue_925_procrustes_probe.rs` precedent), and any production promotion adds the
allowlist row + BOUNDARY.md edit in the same commit as the dep.

**Falsifiers (pre-registered, full gates in Issue 1254):**
- PASS: swap transfer ≥ 15% absolute AND ≥ 3× the random-rotation control AND ≥ 2×
  the identity control, controls clean (no NaN, no all-flip pathology) — measured
  on the PRIMARY in-range pair (Ternary-Bonsai-2.5-27B × Llama-3.2-3B BASE,
  cross-dim fit in the shared top-256-PC space per the paper's compression
  protocol; recipient amended from gemma-2-2b to the llama BASE model by the
  delegated verdict below).
- FAIL/NEGATIVE: in-range transfer ≤ random-rotation control + noise ⇒ the
  cross-arch negative (riir-train Benches 424–427) extends to functional key
  transfer at validated scale; record NEGATIVE, demote, close. The below-floor
  0.8B × 1B arm can NEVER drive the negative (scale-confounded by construction).
- Scale-law check: the paper's spread-match scale vs a least-squares scale — the
  LS-underperforms claim leans on the blog alone; if LS ≈ spread on our pair,
  record the divergence (no demote).
- G3 byte-identity: hook-compiled-unarmed forward is bit-identical (FNV/argmax
  walk pins). G4: swap apply alloc-free at serving shape.
- mKNN contrast arm expected to underperform transfer-selected layers (~4.5%
  paper) — adjudicates geometric-vs-functional on our pair.

### PoC decision addendum (2026-11-26)

Delegated verdict (session `5b062d19`, round 1 AGREE, closed round 2): A1's
recipient of record is **Llama-3.2-3B BASE** (F16 GGUF, HF-fetched, sha256 +
source URL recorded, Llama 3.2 Community License — LOCAL USE ONLY, never a
shipped artifact), not the archived gemma-2-2b-it checkpoint. Reason: the
riir-infer owner law (2026-10-26) — "no new gemma-2-2b execution cells
anywhere" — forbids the gemma arm under its text (the offline-research-cell
reading is exactly what it was written to stop); arm B also removes the
IT-vs-BASE protocol deviation. Reviewer findings folded into the cell: the
llama path needs its own `PostLayerHook` fork (the Issue-395 seam shape, G3
tested); llama3 RoPE scaling (`rope_freqs.weight`) must be loaded and applied
(per-dim freq factors, fail-loud on shape mismatch — never a silent fallback);
the A1 run is gated on a recipient baseline recall floor before any transfer
number. A is rejected, not deferred — the gemma archive stays unrestored.
Full amendment: `../.issues/1254` (the runnable cell of record).

## References

- Plato's Key blog (2026-11-25) — fetched verbatim this session; numbers above are
  as-published-blog, NOT reproduced here (blog-first; arXiv/code TBD — re-verify
  against the paper when it lands).
- arXiv:2405.07987 (PRH — ID corrected 2026-12-02; the original entry here,
  2405.14850, resolves to an unrelated math paper), **arXiv:2505.12540 (vec2vec — ID corrected
    2026-12-12, TransLatent session; the original 2505.21840 here was wrong)**.
- riir-train: `.benchmarks/424_canon_p3_rust_discrimination.md` … `427_canon_p4_recipe_d_length_matched.md`
  (the canon cross-arch demotion; 423_canon_p1 is the same family — note both repos
  hold a 423, a historical cross-repo collision number); `data/BASE_MODELS.md`
  (Bonsai lineage: 2.5 = agentic retrain of Qwen3.8-27B); `scripts/plan402_gguf_probe.py`
  (the header probe — architecture is read from the GGUF header, never a filename).
- katgpt-rs: `.docs/05_adaptation/canonical_intent_space.md` (references the
  riir-train benches unqualified), Bench 562 (`562_katgpt_canon_goat.md`),
  `.benchmarks/125_reexport_map.md`, `crates/katgpt-spectral/src/procrustes.rs`,
  `crates/katgpt-attn/tests/issue_925_procrustes_probe.rs`.
- riir-infer: `src/deltanet/forward.rs` (`census_column_scale`), `examples/closed_form_write_cell.rs`,
  Issues 1189 / 1208 / 1241 / 1250.

## Addendum (2026-11-30) — the PoC cell ran to a pre-registered gate refusal

The runnable cell (`.issues/1254`, branch `i1254-p0a-p0b`) completed its arc at **Bench 1281**: both arms (A1 cross-arch Llama-3.2-3B × Ternary-Bonsai-2.5-27B; A2 ternary same-arch) hit the **pre-registered POOL GATE REFUSAL** — paired test pool 35 < MIN_TEST_PAIRS 60. No G1 verdict exists; the transfer mechanism was never exercised at adjudicable depth. The arithmetic: donor recall 155/1387 (11.2%) caps the paired pool; the gate's named remedy is corpus expansion (~2× at this recall rate clears the floor). Recorded yield: donor-recall ceiling 155/1387; ternary same-arch recipient baselines (val 0.9252 / test 0.8824); cross-arch pairing works at the code level (the `6a5b378` band-contract fix — the as-written absolute-index refusal would have made the A1 primary arm unadjudicable forever; caught fail-loud in 1s); the falsifiers remain UNFIRED — never reached. Re-open bar: corpus expansion or a donor-recall improvement. Full arc (six dispatches, three real defects caught fail-loud, one box OOM): `.benchmarks/1281_i1254_platos_key_pool_gate_refusal.md`.

## Addendum 2 (2026-12-01) — the re-open bar FIRED and the A2 verdict is a PASS (Bench 1290)

The re-open bar ("a donor-recall improvement") fired within hours: the i1259 lane diagnosed the donor-recall ceiling to its root cause — **the Bonsai-2.5 greedy raw-completion decode collapses on this prompt family (immediate-EOS 46.9% + echo degeneration), not knowledge absence** — and fixed it with a two-lever capture protocol: `--eos-suppress-window` (masked-argmax continuation) + `--few-shot-rels` (same-relation train-split exemplar anchors, per-relation arming). Donor recall **155/1387 (11.2%) → measured 88/192 (45.8%) on the diagnostic sample**; the full-corpus re-capture at the hybrid posture reached the eval with **paired test pool 105 ≥ 60** (the floor beaten 1.75×, no corpus expansion needed).

**A2 verdict (Bench 1290, pre-registered gates verbatim): G1 PASS — transfer 0.9048 (LCB 0.8335) vs identity 0.3429 / random-rotation 0.2952 / shuffled 0.2476, n=105; machinery ceiling 0.8857 (transfer ≈ ceiling — machinery-saturated); selected (ℓA 24, ℓB 24) val 0.9149; scale-law divergence recorded (spread 1.238 vs LS 0.781); chained round-trip 0.849.** The paper's central claim REPLICATES on this stack at validated scale for the same-arch cross-generation pair: the closed-form orthogonal-Procrustes map (fit on train-split paired states, PC-compressed, spread-scaled) carries factual recall across training generations at 90% where the identity control reads 34%. The falsifiers (≤ random + noise) did not come close to firing.

**Still open:** the A1 cross-arch verdict (llama × Bonsai-2.5) rides the band-cart lane — the `join_paired` equal-band precondition vs the (ℓA, ℓB)-combo design (pre-registered in `.issues/1254`; the fix is shaped, unfixed). The addendum-1 arithmetic ("~2× corpus at this recall") is superseded: the recall FIX, not corpus expansion, was the lever (45.8% ≫ the ~2× that 22% expansion would have needed). The donor-protocol finding is the record's second result: a chat/agentic-retrained ternary fails raw-completion factual recall from generation-protocol collapse, not knowledge absence — the fix family generalizes to any capture-of-recall protocol on such models. Full arc: `.benchmarks/1290_i1259_hybrid_recapture_a2_g1_pass.md` (+ the interim watch 1284, the parent refusal 1281).

## Addendum 3 (2026-12-08) — the A1 cross-arch verdict is readable: ControlsUnclean (Bench 1298); the remedy lane closes

The band-cart LANDED and the A1 G1 read executed at the hybrid donor store (Bonsai-2.5-27B donor → llama-3.2-3B recipient; job lineage v1–v8, frozen read v8 `01a24b4e-37da` exit 0, eval diag tip `87d9276561a1`, mode A1, n_test 102 ≥ 60 — the pool lifted past the floor for the first time: train 368 · val 44 · test 102): **`G1_OUTCOME ControlsUnclean` — transfer 0.4216 (LCB 0.3303) vs identity 0.2157 / random-rotation 0.2059 / shuffled 0.2353; selection (ℓA 24, ℓB 9) at val 0.6364; recipient greedy baselines ~0.87–0.91.** The Negative branch did NOT fire (transfer beats random + 2pp by 19.6 pp — the cross-arch signal is real, ~2× every control), but the pre-registered gate refuses PASS on the control structure: shuffled sits 2.0 pp ABOVE identity (a statistical tie on n=102 — overlapping Wilson LCBs, disclosed) and the multiplier bars miss by 19.6 pp (≥3× random: needs 0.6177, has 0.4216) and 0.98 pp (≥2× identity: needs 0.4314, has 0.4216). Typed verdict — neither PASS nor Negative; per the gate's own semantics `ControlsUnclean` precedes the bar ladder. Addendum 2's "Still open" rider is SUPERSEDED: the band-cart fix landed (join presence-check + absolute-recipient-layer resolution, merge `10732474929a` + `a790d470bdae`/`87d9276561a1` diag fixes) and the read ran.

**Disposition of record (2026-12-08, delegated verdict session `f326948d` round 1 — DEFER):** the i1254 fold-row contract fires on PASS only — i1254 STAYS OPEN carrying A2 G1 PASS (Bench 1290) + A1 G1 ControlsUnclean (Bench 1298), and **PASS on A1 is unreachable under the registered bar set** (the 3×random bar is ~20 pp out; a stronger identity control or more rounds cannot close it; moving tripped controls to disclosures is outcome-driven). The verdict REJECTED the candidate designs (a) stronger cross-arch-honest identity control, (b) controls-to-disclosures, (c) power-only; any retry is a NEW pre-registration with a NEW BAR SET — never a retune. **Re-open triggers:** a consumer lane needing a cross-arch adjudication, OR the A1-honest recipient self-map ceiling run (filed in Bench 1298's Disposition). **Keep-record:** the `i1254-diag` branch (unmerged; carries the band-cart + eval-latent fixes), the donor/recipient stores and the warm build trees stay until a trigger fires or a later lane retires them with an explicit record. The i1259 remedy lane (the pool-gate fix arc: T0 root cause → F2 EOS-suppress → F1 few-shot → hybrid 45.8% donor recall → re-capture → both re-evals) CLOSED 2026-12-08 with both verdicts readable; A2's paper-claim replication (the cross-generation same-arch PASS at 0.9048) stands as the cell's headline result. Per-item note: the eval's arm files persist aggregates only — the verdict's paired shuffled-vs-identity offline re-read is NOT rig-free (a per-item dump on the diag branch precedes it). Records: `.benchmarks/1298_i1259_a1v2_cross_arch_g1_read.md` (+ 1290, 1284, 1281); the i1259 issue file's whole life: `git log --follow -- .issues/1259_recall_yield_diagnostic_lane.md`.

## Addendum 4 (2026-12-12) — TransLatent (arXiv:2612.09098) is this lane's published successor; the deltas are re-registration design inputs

TransLatent (Polo Club / Georgia Tech, MIT; distill: **riir-infer `.research/056`**) builds
the unified-frame version of this lane: N orthogonal maps (one per model, μ/T/n
normalization with a gain-aware diagonal, char-offset cross-tokenizer position pairing,
held-out attach with one map each) into one shared 4096-dim frame; 20 models from 10
families, 135M–72B; next-token loss-gap recovery 89.9% single-source (93.5% pooled-5);
unpaired fit 86.1–86.5% vs VecMap 82.1%; LM weights never change; round trip exact for
equal dims. Its Appendix A2.2.7 reimplements THIS note's protocol and reports the
fit-data law: document-frame ≈ fact-rotation on key swaps (0.288 vs 0.286) while winning
~22× on whole-document loss (0.899 vs 0.041) — **fit document states, not fact keys, in
any future A1 registration**. Trigger adjudication: **none of i1254's three standing
re-open triggers fires** — TransLatent is a publication, not a consumer lane needing a
cross-arch adjudication (trigger 1); it does not file the A1-honest recipient self-map
ceiling run (trigger 2); the loader-arm trigger already FIRED and DISCHARGED 2026-12-09
(Bench 1318, trigger 3). The A1 re-registration stays DEFER (retry = a NEW pre-registration
with a NEW BAR SET, adjudicated via delegated Claude verdict per the gating law — the
close record's 'owner-tier' gloss is a gate nobody set and is corrected here); the design
inputs (N-way frame + attach, unpaired OT arm, char-offset pairing, half-depth fit,
functional-axis bars per the riir-train 424–427 reconciliation, and the Bench 1298
loader-arm prerequisite already discharged by Bench 1318) are recorded in 056 §5.
vec2vec's ID corrected in this note's header + references the same session
(2505.21840 → 2505.12540, arXiv-verified). Session: zed-m3-translatent, 1797069078.
