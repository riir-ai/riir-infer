# Issue 1360: Tokenizer-fitness census + N-level normalization module (Racine distill)

**Status:** CLOSED — LANDED on develop (T1–T4; see the verdict below)
**Lease closed:** zed-20c2c5ee@amo, 1797965583, expiry 2026-12-24T18:53Z (landed inside the window)
**Routing:** riir-infer tokenizer lane (`src/tokenizer.rs`, BPE/SentencePiece owners) — claimable, no lease held
**Source:** [riir-infer/.research/069_Racine_Retrieval_Normalization_Design_Debt.md](../.research/069_Racine_Retrieval_Normalization_Design_Debt.md) (arXiv:2612.31336, Linkup Racine, Apache-2.0)
**Date:** 2026-12-23

## Problem

`riir-infer` ships BPE + SentencePiece tokenizers (`src/tokenizer.rs`) with **no intrinsic retrieval-fitness measurement and no text-normalization option** (space-escaping only, per the Research-565 parity law). We currently cannot answer: *how badly does a production tokenizer split query-term variants relative to document variants?* The Racine paper (§2) shows raw-BPE match recall is only 0.52 — half the documents containing a variant of a query term share no tokens with it — and that this does NOT improve with vocabulary size. We have three measured instances of the failure mode at home (ndb Bench 476, read via rethink Research 014: BM25 synonym collapse 1.000→0.041; katgpt-rs LIMIT fixture −89% recall@2; seal-game-editor Bench 008 trigram-vs-word GOAT) and zero instrumentation for it.

## Deliverables

- [x] **T1. Normalization ladder module** (`src/text_norm.rs`, opt-in feature `text_norm`): the paper's additive levels N0–N5 — N1 surface (NFKC, quote/dash unification, accent strip, casefold), N2 lexical rules, N3 Snowball (Porter2) stemming (`src/snowball_english.rs`), N4 stopword removal (**33-word Lucene set, keeping `no`/`not`** — both halves fixture-guarded), N5 punctuation removal. Deterministic, allocation-light, CPU-cheap, `#[cfg(test)]` fixture battery per level (11 module tests). **One recorded deviation:** the N2 caps-run split fires at the N1 split phase on the CASED word — post-casefold the rule is unreachable (the paper's site is inside tokenization where case still exists); documented at `emit_word`. **SCOPING LAW (Research 565):** retrieval/measurement lanes only — the module never touches a serving forward; the space-escaping normalizer is untouched.
- [x] **T2. Census instrument** (`src/tokenizer_census.rs` + the `tokenizer-census` bin, feature `text_norm`, OFFLINE report-only — the `weight_audit` posture, zero serving-path cost): per (tokenizer, corpus, ARM) triple — the pair universe is the N5 variant relation (FIXED across arms), each arm N0/N5 normalizes BOTH sides before encoding — match precision/recall, macro term recall, fertility (arm-relative), token-to-term entropy (per-token-type term-distribution entropy, weight-split, mean+max), distinct-terms-per-ladder-level census. Fixed-precision canonical JSON + BLAKE3 digest.
- [x] **T3. Fixture gates** (`tests/i1360_tokenizer_census_gates.rs`, 7 tests): a piece-aware toy tokenizer (authored Ġ-asymmetries plant the failure classes) over a 7-doc natural-language corpus — per-pair KNOWN deltas (case fold, accent strip, hyphen split, inflection/stemming, the constant spacing class) + the strict ordering pin **raw < casefolded < hyphen-split < stemmed** (exact planted hit counts 10 < 12 < 14 < 15 of 19 pairs) + unk-exclusion pin (a shared unknown never manufactures a hit) + pair-universe-invariance + real-`BpeTokenizer` smoke + run-to-run determinism (artifact digest equality). Ordering only, never absolute-number parity with the paper.
- [x] **T4. Real census rows** (report-only, disclosed posture): 274 natural-language docs from this repo's own README + `.docs` (fenced code stripped; corpus digest `8e056a4278b67460…`), gpt2-family BPE vocabularies from three GGUFs (metadata only, tensors never read). Artifact blake3 `d8d98c290e1edd609b1064bfa34782436052550a10687f962a44d171842389aa`.

## T4 verdict (the reading — a diagnostic, not a bar)

| tokenizer | vocab | N0 recall | N5 recall | fertility N0→N5 | shared-token types N0→N5 |
|---|---|---|---|---|---|
| Qwen3.5-0.8B-Base-Q8_0 | 248,320 | 0.6001 | 0.4095 | 2.080 → 1.557 (−25%) | 2,576 → 539 |
| Ternary-Bonsai-2.5-27B-PQ2_0 | 248,320 | identical rows (same qwen-lineage vocab — byte-identical census) | | | |
| NVIDIA-Nemotron-Dory-4B-Q5_K_M (control, different vocab) | 131,072 | 0.6192 | 0.4336 | 2.130 → 1.580 | 2,523 → 535 |

Findings:
1. **The raw-pipeline failure mode is REAL at home**: ~40% of term-variant (doc, term) pairs share NO token even at N0 (recall 0.60/0.62 on our two production vocabularies) — the paper's 0.52 raw-BPE reading transfers.
2. **Post-hoc ladder application to an UNMODIFIED vocab REDUCES match recall** (0.60 → 0.41; 0.62 → 0.43) while cutting fertility −25% — the paper's effectiveness axis does NOT transfer without vocab retraining; only its efficiency axis lands. This is consistent with the paper's own design (normalization built INTO tokenizer training) and sharpens Path 0.5: the remedy is a normalized-vocabulary retrain (riir-train), never a text prepass on a generation-facing vocab.
3. The census DISCRIMINATES vocabularies (Dory control row differs from the qwen rows) and arms (the ordering gate fires) — the instrument is sound per T3's falsifier.

## DRY follow-up (filed)

The Porter2 port now exists in TWO leaf repos (ndb 656's BM25 lane + here) — both are leaves over katgpt-core with no inter-dep edge, so the duplication is structural. The recorded remedy: hoist the stemmer into katgpt-core behind an opt-in feature, both lanes consume it (filed katgpt-rs issue — see the commit message).

## Proof path

T3's planted-variant battery is the falsifier: if the census cannot distinguish a case-splitting tokenizer from a normalized one on planted pairs, the instrument is void and the lane dies pre-landing. **Held**: every planted class produced its known delta, and the ordering pin held with exact counts.

## Caveats

- Code/identifier corpora are out of scope (paper excludes code; `CodeTokenizer` semantics must never be stemmed).
- The Racine fine-tuning datasets are UNLICENSED — never ingest them as census corpora.
