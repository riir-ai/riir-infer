# Research 59: SoloSpec — LoRA Self-Speculation, the League Decode Lever

> **Source:** "SoloSpec: Turning Any LLM into Its Own Diffusion Drafter" — NVIDIA, Dec 2026 (27pp, not on arXiv). Project page nvlabs.github.io/SoloSpec · PDF nvlabs.github.io/SoloSpec/downloads/SoloSpec.pdf · code NVlabs/SoloSpec @ `aa145d6dd803230bbb76cb178a88358a56f60d4c` (MIT NVIDIA-original; Apache-2.0 patch modifications; upstream third-party terms per THIRD-PARTY.txt) · HF collection nvidia/solospec.
> **Date:** 2026-12-15
> **Status:** Active — adoption lane; the corpus half lives at riir-refine `.research/538` (staged plan 538)
> **Related Research:** riir-refine 538 (distill verdict, same source); riir-infer 043 (Bonsai 2.5 retarget); riir-refine 429/494 (magnitude, the first trigger-(3) notice)
> **Related Plans:** riir-train 762 (the training recipe, Path 0.5); riir-refine 538 (staged mining batch, UNCLAIMED)
> **Cross-ref (riir-ai / riir-chain / riir-neuron-db):** none — league context only (riir-ai `.docs/09_performance/perf_rematch_league.md`)
> **Classification:** Public

---

## TL;DR

A frozen AR LLM becomes its own speculative drafter: train **only a LoRA on attention (+ GDN/Mamba) projections**; draft with the adapter on + bidirectional attention inside a block, verify with the adapter off + causal attention over the same prefix KV cache; sample-and-match acceptance keeps the output distribution exactly the target's, so every lossy draft lever (NVFP4/FP8 draft copies, block-shared MoE routing, sparse draft attention) is a pure throughput gate. Accepted length 4.2–8.3 tokens/verification across 7 targets (paper-reported), up to 3.07× AR at batch 1 — the self-drafting class our paused specdec lanes name as their re-open trigger. **Distilled for riir-infer:** the recipe + five serving mechanisms are transcribable here (the corpus slate is staged in riir-refine plan 538), and the released Qwen3.8-27B two-pass adapter + LiteTree head are the concrete first artifacts a lane can consume without any training.

**Distilled for riir-infer (the adoption shape):**

1. **The exactness theorem drives everything.** Verification samples from the target `p`; the draft is a proposal. So the draft pass may be lossy in ANY way (precision, expert routing, attention sparsity) and the committed tokens stay exact — the lossy-surface law (per-family conditional retention) governs retention, never correctness.
2. **The one missing ingredient in our closed lanes is the training signal.** Plan 639's leg-B falsified free-run MTP acceptance (0/256 drafts, net 0.159×) and Bench 954 closed Path A at mean_j 1.27 (head-only, untrained). SoloSpec's online on-policy loop trains the drafter ON the verifier's own accepted predictions (accepted prefix + first rejection only — supervising the rejected tail costs 27.8% AL). That is re-open trigger (3)'s "new draft-head objective/architecture with its own pre-registered stop line", now fired as a training RECIPE (the 2026-12-09 magnitude notice fired it as an architecture family).
3. **Second-copy lossy drafting maps to shipped riir-infer shapes.** The paper merges LoRA into a second weight copy at lower draft precision (Qwen3.8: NVFP4 copies, 13.6 GiB; runtime adapter costs ≤3%). On our ternary base this is the f16b serving-twin shape (Issue 1225) and the Issue-996 side-patch law binds it: a ternary base takes the runtime side-patch shape, NEVER an fp merge into ternary rows.
4. **The verifier harvests for the drafter for free.** The sparse draft attention keeps the highest-scoring key tiles the VERIFY pass already computed (its kernel stores per-32-key-tile max logits) — no extra pass. Prediction carry reuses the verifier's top-k distributions at rejected positions as soft embeddings, shifted by the committed count. Both are zero-training runtime mechanisms.

---

## 1. Paper core findings (paper-reported throughout — provenance, never our measurements)

| Finding | Paper number | Our relevance |
|---|---|---|
| Accepted length vs best released drafter | 1.3–2.3× (4.2–8.3 tokens/verify) | the acceptance bar class |
| Speedup over AR, batch 1, T=1 | 1.31–3.07× two-pass; up to 3.65× one-pass | the league decode lever class |
| Drafter size | 92–402M params vs 845M–1.9B (MTP/DFlash/DSpark) — up to 19× fewer | no second model, no drafter KV |
| Placement > size | all attention+GDN projections beats o_proj-only by +9.6% AL at rank 128; +3.5% AL at rank 32 | Bonsai hybrid is the home turf |
| Train large, compress small | rank 512 → SVD to deployed rank: +10.5% AL at rank 32 vs training at deployed rank | rank chosen by draft cost alone |
| Expected-length loss | +2.9% over TV+CE (published-adjacent: LK losses arXiv:2602.23881, arXiv:2609.24150) | riir-train plan 762 |
| Prediction carry (verifier top-k) | +2–4% AL | zero-owner corpus axis |
| LiteTree learned 2-gram tree head + hedge | +2–12% AL, +2–11% speed on 5 targets | genuinely unpublished (EAGLE-2 concept-level prior only) |
| Lossy draft (NVFP4 copies / block-shared experts / sparse attention) | +5–12% / +13–17% / +8–35% at 128K | pure throughput gates under exact verify |
| One-pass schedule | up to 43% faster than two-pass with a one-pass-trained adapter | TiDAR shape on a frozen target — no published instance found |
| Online on-policy training | 71–204M generated tokens (~200× fewer than Uno's 14.7B) | the plan-762 affordability row |

Component prior art (two web searches run 2026-12-15): EL loss and lossy-draft/exact-verify PUBLISHED (arXiv:2602.23881, arXiv:2609.24150, QSpec arXiv:2410.11305, ML-SpecQD arXiv:2503.13565); prediction carry via verifier HIDDEN STATES published (DFlow arXiv:2609.06498, cited by the paper) — verifier top-k DISTRIBUTIONS as soft embeddings: none found; learned tree head + noise-keyed hedge: none found; one-pass frozen+LoRA: none found. **Uncited same-class prior art recorded:** SparseSpec arXiv:2512.01278 (closest same-model self-speculation predating SoloSpec), SWIFT arXiv:2410.06916, SparseSpec-L arXiv:2607.27735, WFD arXiv:2609.23033, DVI arXiv:2510.05421, S2D2 arXiv:2603.25702, SSD arXiv:2510.04147, D3D arXiv:2611.06425. The Clover "exact only at T=0" characterization is the paper's claim, not independently verified by us (Clover TR arXiv:2611.24636 unread).

## 2. Distillation — Path 0 inventory

| Component | Analog ships? | Extractable modelless? | Home |
|---|---|---|---|
| sample-and-match acceptance | YES (positive instance) — katgpt-rs Bench 634 pins distribution-preserving acceptance; riir-infer verify seams exist (Issue-717 G3b) | YES (pure runtime) | existing |
| α = 1 − TV bound + block cost model AL/(c_d+c_v) | partial (spec_cost_model/CaDDTree own tree budgets; the L* argmax form not wired) | YES | katgpt-speculative / spec_drafter_floor |
| prediction carry (verifier top-k → soft embeddings, shifted by committed count) | **NO** (zero-owner greps A1/A2/A3 = 0 in the corpus; riir-infer carry hits are arithmetic) | YES | riir-infer decode lane (corpus rule R1, refine 538) |
| LiteTree parent-conditioned tree re-rank | **NO** (gpu_02's dependent-chain walk scores from the drafter's own lattice — different mechanism) | stub YES (bigram/passthrough); trained head = riir-train | DDTree scaffold + corpus rule R5 |
| hedge (verifier-noise-keyed tree tilt) | keying LAW owned: `gumbel-noise-keyed-seed-position-id-shared-draft-verify` (entries_gpu_173) → the hedge is its FACE | YES (runtime RNG) | face on gpu_173 |
| block-shared MoE draft routing (pooled probs, ν depth-decay, reserve slots) | **NO** (gpu_10 expert-cache / entries_171 stage-fit adjacent-distinct) | YES (fixed table) | riir-infer MoE draft pass (corpus rule R2) |
| sparse draft attention from verify top tiles | **NO** (riir-infer SinkWindowPolicy is a census classifier, not a draft-pass tile cache) | YES (runtime state) | riir-infer attention lane (corpus rule R3) |
| one-pass verify+draft schedule | **NO** (no packed verify+draft pass in the workspace) | YES (kernel scheduling) | riir-infer GPU lane |
| lossy draft second copies | partial — f16b twin (Issue 1225) is the shape; draft-only-NVFP4 copies not wired | YES (offline requant) | riir-infer loader/quant lanes |
| EL loss / online loop / SVD compression | NO (training) | NO | **riir-train plan 762** |
| served-pair digest binding (adapter+head+embedding SHA256 matched pair, litetree_head.py :21-72) | substrate cousins (vessel pin, SstCertificate); no corpus owner | YES | note in refine 538 |

**Fusion map per-family rows (the §Rosetta artifact requirement — greps run 2026-12-15):**

| Family | Surface grep | Verdict |
|---|---|---|
| refine | corpus dedup greps (A1-A3, B1, C1, D2-D4, E1, G1, H1; this note §2 + refine 538) | fusion — the corpus slate + staged plan |
| rethink | `speculative|kv cache|token.*decode` in src: **0 files** | not-transferable — ESC planes serve classification decisions, no token decode |
| instinct | same grep: **0 files** | not-transferable — lane/seat grammar, no decode |
| reflex | same grep: 3 incidental files (harness prose; laya is per-doc forwards) | not-transferable — the decision_wire engine answers one decision per call, never batch-1 token decode |
| riir-engine (game) | `speculative|kv_cache` in src: 19 incidental hits (latent cognition, no decode path) | not-transferable — NPC cognition is latent-state, not token generation |
| riir-infer | 62 files carry dflash/speculative seams | **fusion — the adopting repo** (mtp_draft_block, spec_drafter_floor, speculative_decode feature, Issue-717 G3b verify seam, qwen38_specdec_t1 G1-T1 parity pattern) |
| katgpt-speculative | DDTree/Leviathan/D2f verifiers/belief_drafter/CaDDTree | fusion — the tree-scaffold + acceptance-math home |

## 3. Verdict

**Gain (adoption + recipe distillation; no Super-GOAT claim — we claim no novel mechanism, we adopt and transcribe).**

**MOAT gate (riir-infer):** inference-substrate novelty in the decode serving lane — the recipe and mechanisms map directly onto the GDN/attention/MoE/quant lanes this repo owns, and the league decode rows are the standing consumer. Fits. The training half is riir-train's charter (plan 762); the corpus half is riir-refine's (538).

**League context (provenance-only):** the league opponent (`-mtp` PrismML draft heads, 1.5–1.8× decode, league doc 2026-11-25 note, specdec-lane intake) carries specdec; our decode rows (m5ultra 0.894× tg128, 4090 0.9720× Bench 1179-rebout) have none. SoloSpec's numbers are paper-reported on different GPUs/models — never league-transferable; only a same-box bout scores.

## Proof paths

- Adoptable-today artifact: HF `nvidia/Qwen3.8-27B-SoloSpec` (two-pass adapter + LiteTree head, released) — a lane can consume it through the existing verify seam with the G1-T1 parity pattern before ANY training.
- Training plan: riir-train 762 (pre-registered promote ≥3.2 held-out mean_j + explicit stop line + Phase-0 memory probe with fallback ladder; 4090 CUDA via `rig run --needs cuda --est`).
- Corpus slate: riir-refine 538 (staged UNCLAIMED; verdict gate session `9d6ade3b-38c3-4b20-8cab-0835ed440886` r1 AGREE + r2 close).
- Lane notice: the 1183 row in [WAITING.md](WAITING.md) points to the second fired-trigger notice (2026-12-15); the 1179 mirror lives in HISTORY.md beside the refract pointer.
