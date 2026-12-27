# Research 069: Design Debt in Neural Retrieval — Encoders Should Read Like BM25 (Racine)

> **Source:** "Design Debt in Neural Retrieval: Encoders Should Read Like BM25" — arXiv:2612.31336 (v1, 2026-12-18). Authors: Pierre Erbacher, Thibault Formal, Paulo Roberto Moura Junior, Cosimo Rulli, Sebastian Bruch (Linkup Platform). Release: the Racine family — 14 open models + 2 fine-tuning datasets, HF collection `Linkup-Platform/racine`.
> **Date:** 2026-12-23
> **Status:** Active
> **Related Research:** katgpt-rs Research 565 (SentencePiece normalizer parity — the measured NFKC-negative counter-cousin), riir-rethink Research 014 (paraphrase-slice instrument), riir-refine Research 311 (tokenizer-fertility law row)
> **Classification:** Public

---

## Training route update, 2026-12-27

riir-train Plan 769 stopped at the Phase 0 census. Both tested existing BPE vocabularies
lost match recall and precision after normalization on the public documentation sample.
No encoder was trained. This result does not test a tokenizer trained on normalized text.
The routing and handoff notes below describe the original intake.

## TL;DR

Retrieval encoders inherit *design debt* from general-purpose pretraining: cased, lossless subword tokenizers over raw text. The paper tests the **Racine Hypothesis** — first-stage matching is coarse-grained, so a BM25-style normalized view (N0→N5 ladder: casefold → lexical rules → Snowball stemming → stopword removal keeping `no`/`not` → punctuation removal) applied to the ENTIRE pipeline (tokenizer training, pretraining, fine-tuning, inference) makes smaller encoders better retrievers: match recall of raw BPE tokenizers is only **0.52** (half of term-variant documents share no tokens with the query term), normalization raises it to **0.98**, and a bigger vocabulary does NOT fix it. Controlled pretraining at 17M/68M/150M: normalized encoders win Recall@100 in 9/9 scale×paradigm cells (+2.6 avg), with gains largest at small scale (17M dense +7.1 nDCG@10) — exactly our serving envelope. The released Racine-late (150M, 64-dim) reports 58.7 nDCG@10 BEIR-15, +1.5 over LateOn (independently corroborated), with a 61% smaller index and 2.0–3.1× faster CPU retrieval.

**Distilled for the stack (modelless-first):** three transferable halves — (1) a **deterministic N0–N5 normalization ladder** (rule-based, CPU-cheap, no training), (2) **tokenizer-fitness metrics** (match precision/recall, fertility, token-to-term entropy — computable without training any model), (3) a **training recipe** (normalized corpus → tiny MLM → contrastive → distill) for the model-based track. Our stack ships only N1-class normalization (casefold + edge-punctuation + optional ~25-word stopword) **on the BM25 layer only**; stemming is deferred-by-design with a recorded caveat; **none of the intrinsic metrics is implemented anywhere**; no embedder carries a normalization option.

---

## 1. Paper core findings (verified against the v1 HTML)

- **Tokenization debt is intrinsic, not a scale artifact.** Raw-BPE match recall 0.52 at 8K vocab, still 0.52 at 131K — vocabulary growth adds surface variants, not terms. N5 at 50K holds 2.2× more distinct terms than N0 at 50K.
- **Normalization ladder N0–N5** (additive): N1 surface (NFKC, quote/dash unification, accent strip, casefold, punctuation split); N2 lexical (contractions, possessives, hyphen split, letter-run caps, British→American); N3 +Snowball (Porter2); N4 +stopwords (33, **keeping no/not**); N5 +punctuation removal. Deterministic, rule-based, built INTO the tokenizer.
- **Effectiveness (controlled, equal token budgets):** N5 > N0 Recall@100 in 9/9 cells; nDCG@10 in 8/9. Ablations kill the confounds: text-matched N0 (+0.3) and masking-matched N0 (+0.7) both stay ~6 points below N5; Ettin (100× budget, raw) is beaten by N5 on recall in 9/9.
- **Scale law:** gains shrink with scale (17M: +4.0 BEIR-13 nDCG avg → 150M: +0.6); dense benefits most consistently; late interaction least at large scale (MaxSim already recovers subword splits); sparse flips negative at 150M.
- **Efficiency:** 45% fewer tokens; encoding up to 2.3× faster (super-linear at long docs — quadratic attention); late-interaction index −61% on disk (64-dim + shorter sequences); N5 Pareto-dominates N0 and Ettin on GFLOPs-per-document.
- **Known failure modes (lossy normalization):** stopwords that are content words ("when did the second *it* movie come out"), erased title/proper-noun markers ("The Office (US)"), conflated syntax/word senses (useful→use). Late interaction pays these costs most.
- **Scaled release (Racine):** 520B-token MLM → contrastive on 665M pairs (GradCache, batch 16K) → SFT on 1.87M pairs with NV-Retriever false-negative filtering + zerank-2 KL distillation + 20K long-query pairs. Racine-late-xs (17M) beats all compared ≤33M late-interaction baselines.
- **Provenance (verified 2026-12-23):** all 8 models **Apache-2.0**, ModernBERT-family configs confirmed from safetensors/config (22L/768 @149M; 7L/256 @16.8M; vocab 50,368/50,370). ⚠ **Both fine-tuning datasets are UNLICENSED** (no license tag or README field) over heterogeneous public-source-derived rows — do not train on them. BEIR-15 phrasing discipline: "SOTA among open ≤150M late-interaction models, author-evaluated baselines, two independently corroborated (LateOn 57.22, GTE-ModernColBERT 54.67)"; no MTEB leaderboard entries exist (model-index null); no critiques/replications in the 5-day window.

## 2. Internal census (what the stack already ships — greps run this session)

| Surface | What ships | Paper delta |
|---|---|---|
| `riir-neuron-db/src/bm25.rs` (Plan 323) | `Tokenizer` trait; `WhitespaceTokenizer` (whitespace + ASCII lowercase); `CodeTokenizer` (identifier-safe, the riir-rag default since Issue 589); `StopWordTokenizer::english` (~25 words). **Porter stemmer named a future extension**; `.docs/10_local_kv/bm25_search.md`: "over-stemming hurts on short game text". | Stemming absent (paper: N3 lifts match recall 0.70→0.98); accent/NFKC absent; stopword set lacks the paper's no/not pinning question. |
| `riir-refine/src/ragplane/bm25.rs` | A same-shape copy of the ndb tokenizer family (lowercase, stopword, future-stemmer note). Deliberate no-dep posture (default build stays katgpt-core-only); a landed stemmer must decide crate-side vs mirror. | Same as above. |
| `riir-reflex/src/embed.rs` + `bm25_floor.rs` | Hashed-feature embedder: ASCII-lowercase folded in-hash; edge-trim punctuation only. The BM25 floor uses the same word rule ("apples-to-apples" by design) — so **the floor is N1-class, weaker than a standard BM25 pipeline**. | Stemming/stopword absent → both the embedder lever AND the floor's strength are open arms. |
| `riir-infer/src/tokenizer.rs` | BPE + SentencePiece-unigram (Viterbi); normalization = space-escaping only, with the measured Research-565 law: "a generic NFKC prepass would introduce divergence" (gemma parity). **No fitness metrics.** | Census instrument + retrieval-scoped normalization both absent. |
| laya lane (`riir-infer-laya/src/laya/`) | ModernBERT-large / mmBERT-base checkpoints; HF-tokenizer delegation; mask neutralization only. | **Same architecture family as Racine** — a Racine-class checkpoint is loadable in principle (G5 parity gate rides any new checkpoint). |
| Failure-mode instruments | Rethink Research 014 paraphrase-slice (content-token overlap after CodeTokenizer + stopword removal) + ndb Bench 476 as read there (BM25 1.000→0.041 on synonym variants); katgpt-rs LIMIT fixture (BM25 −89% recall@2 across the switch, Benches 576/636); seal-game-editor Bench 008 (trigram tokenizer promoted over the word tokenizer, measured GOAT — the one measured tokenizer-choice cell). | The failure mode is **measured at home three times**; the remedy class (normalization-aware pipelines + fitness metrics) has zero coverage. |
| Normalization cousins | katgpt-core engram `canonicalize_bytes` (NFKC→lowercase, memory hashing — not retrieval); engramer-rs NFKC+casefold before embedding lookup (closest code cousin); seal-game-editor `unicode61 remove_diacritics 2` (FTS5); SpecHop ~90-word stopword list. | Normalization-for-retrieval exists only in scattered lexical lanes; never on an encoder/embedder path. |

## 3. Distillation — Path 0 inventory

| Component | Modelless analog / extraction | Disposition |
|---|---|---|
| N0–N5 normalization ladder | Deterministic Rust module (NFKC + rule tables + Porter2/Snowball port). Zero training. | **Extracted** → riir-infer Issue 1360 (module + census), ndb Issue 656 (stemmer tokenizer) |
| Match precision/recall, fertility, token-to-term entropy | Pure corpus×tokenizer statistics; no model. Instrument-grade, OFFLINE, report-only (the sink_audit/weight_audit posture). | **Extracted** → riir-infer Issue 1360 |
| Controlled pretraining study | The STUDY is training; its findings are recipe items + a served-scale prior (gains largest ≤150M — our envelope). | Recipe → private training plan (riir-train, Path 0.5) |
| Contrastive + distillation recipe (665M pairs, zerank-2 KL, Matryoshka sparse) | Not modelless (gradient training on pairs). Applicable to fleet-owned corpora only — **the released fine-tuning datasets are unlicensed, never ingest them**. | Private training plan (Path 0.5) |
| Racine checkpoints (Apache-2.0) | Loadable artifacts; consumption = comparison lane only (a retrieval encoder, not a decision scorer; rethink serving swap would be an unproven downgrade for the think leg). | Optional follow-up, reflex-side, owner-gated — not filed this session |
| NFKC-for-parity | **Counter-cousin honored:** Research 565 measured NFKC divergence on the gemma-2 parity path (charsmap near-identity). Scoping law: normalization enters RETRIEVAL lanes only, never a serving forward's parity contract. | Recorded as a standing constraint in Issue 1360 |

**§3.6 signal-diff notes:** "covered" claims made nowhere; every gap above is pinned by reading the named formula/site (bm25.rs tokenizer trait + the bm25_search.md future-extension section; embed.rs fnv1a path; tokenizer.rs space-escaping law). Negative-coverage claims (no stemmer ships; no metric ships) carry the grep set: `stemm|Porter|Snowball|casefold|NFKC|accent|stopword|match recall|token entropy|fertility` across all workspace repos, noise classes filtered by reading (TransportError/importer, snow art, UI accent colors, LayerNorm/RMSNorm, L2 vector normalization, decode-time token entropy — agent census, counts recorded in session).

## 4. Fusion — per-family rows (grep + verdict)

| Family | Surface greps run | Verdict |
|---|---|---|
| **refine** | `ragplane/bm25.rs` (tokenizer copy), `op_tokenizer.rs` lowercase, Research 311 fertility row | **Corroboration + caution.** Rulewright corpora are CODE; the paper explicitly excludes code/math ("we leave for future work") — stemming identifiers is wrong; no code-lane transfer. The ragplane copy is a boundary posture (no-dep default build), noted for follow-through if the ndb stemmer lands. |
| **rethink** | Research 005/014 (encoder candidates, paraphrase slice, Bench 476), laya arch = ModernBERT family | **Recipe transfer candidate via training, not a serving swap.** The decision think-leg matches on content words (banking77 intents) — the coarse-matching argument plausibly applies — but the served encoder is decision-trained; a Racine checkpoint swap is unproven. R014's paraphrase-slice rule is the pre-registered instrument if the recipe ever reaches the think-leg encoder. Private-repo follow-up only. |
| **instinct** | arsenal.rs / EscalateSpec / arena heads (no text-matching surface) | **Not transferable.** No corpus/text-matching surface in the open stack's grammar/seam/arena tier. |
| **reflex** | embed.rs (fnv1a lowercase path), bm25_floor.rs (word rule), harness suites, Research 679 floor doctrine + Issue 121 instruments | **Fusion (filed).** Two arms: (1) report-only stemmed-floor arm — the floor is currently N1-class, weaker than standard BM25, so existing FLOOR-PARITY verdicts may be measured against a handicapped baseline; (2) opt-in normalized feature-hash embedder lever (stem + stopword-minus-no/not in-hash), pre-registered A/B, one frozen read. → reflex Issue 151. |
| *(ndb — routing row)* | bm25.rs tokenizers, bm25_search.md, riir-scenelab trace_index consumers | **Fusion (filed).** Snowball/Porter2 `Tokenizer` impl, opt-in via the existing `with_tokenizer` seam, default OFF (the game-text over-stemming caveat stands, and the paper's own failure modes — proper nouns, hyphenated names — corroborate default-off for game content). → ndb Issue 656. |
| *(riir-train — routing row)* | training_data_pipeline.md (corpus→LoRA + trajectory lanes; no from-scratch tiny-encoder lane exists) | **Plan (filed — pointer only, content private).** The recipe is applicable to corpus-owned encoder training; the gate shape follows the existing GOAT-R pattern. Private repo. |

## 5. Verdict

**Per-track (no cascade):**
- **Track (a) modelless — GAIN.** Normalization ladder + tokenizer-fitness census are modelless instruments; BM25 stemmer is an evidence-backed landed-gap fill (the crate's own future-extension row). No new capability class → not GOAT; concrete and actionable → not PASS.
- **Track (c) training — PLAN (Path 0.5, applied).** Recipe applicable to corpus-owned encoder training; affordable (<100 4090-hour class at 17M); private plan filed in riir-train.
- **Serving (Racine checkpoints)** — optional comparison-lane candidate, deliberately NOT filed this session (no measured value yet; unlicensed datasets adjacent; avoid noise).

**MOAT gate:** riir-infer = public-substrate instrument ✓; ndb = storage/retrieval index novelty ✓; reflex = decision-serving measurement honesty ✓; riir-train = trained-asset moat ✓. No tier reroutes.

**Novelty:** no Super-GOAT claim — the paper IS the prior art; every filed item is consumption/fusion of a published result into a measured home gap. §4 external search (agent-run): paper's scoped "no prior full-pipeline normalization work" claim verified with named partial precedents (BERT-uncased; CharacterBERT/Zhuang & Zuccon typo work; closest neighbor Lassance et al. ECIR 2023, arXiv:2301.10444).

**PoC status:** none run this session — no quality-parity claim is made; the filed items carry pre-registered A/B gates as their proof paths (per §3.6, PoC is mandatory only for parity claims, none of which are asserted).

## 6. Files created this session

- `riir-infer/.research/069_Racine_Retrieval_Normalization_Design_Debt.md` (this note)
- `riir-infer/.issues/1360_racine_tokenizer_fitness_census.md`
- `riir-neuron-db/.issues/656_bm25_stemmer_tokenizer.md`
- `riir-reflex/.issues/151_normalization_arms_bm25_floor_embedder.md`
- `riir-train` — one plan filed in the private training repo (Path 0.5; pointer only — content private)

## Summary

**(1) original task:** distill arXiv:2612.31336 (Racine) + the HF release into the stack per the research workflow.
**(2) accomplished:** full pre-flight (7/7), internal cousin sweep (28 .research folders, zero prior distill), external prior-art + license verification (agents), Path 0 decomposition, per-family fusion map, Gain verdict per track, 5 files created (highwaters bumped).
**(3) what remains:** the four filed items are unclaimed/unstarted; verdict ping-pong pending before commit.
**(4) active plan state:** riir-train Plan 769 (private); issues 1360/656/151 open with proof paths.
**(5) suggested next actions:** claim ndb Issue 656 first (smallest, evidence-complete); reflex Issue 151 arms are report-only first; riir-train Plan 769 awaits a 4090 window and the T0 corpus/licensing census; Racine-checkpoint comparison lane only if a consumer asks.
