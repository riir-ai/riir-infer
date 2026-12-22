# Issue 1360: Tokenizer-fitness census + N-level normalization module (Racine distill)

**Status:** Open — claimed
**Claimed:** zed-20c2c5ee@amo, 1797965583, expires 2026-12-24T18:53Z
**Routing:** riir-infer tokenizer lane (`src/tokenizer.rs`, BPE/SentencePiece owners) — claimable, no lease held
**Source:** [riir-infer/.research/069_Racine_Retrieval_Normalization_Design_Debt.md](../.research/069_Racine_Retrieval_Normalization_Design_Debt.md) (arXiv:2612.31336, Linkup Racine, Apache-2.0)
**Date:** 2026-12-23

## Problem

`riir-infer` ships BPE + SentencePiece tokenizers (`src/tokenizer.rs`) with **no intrinsic retrieval-fitness measurement and no text-normalization option** (space-escaping only, per the Research-565 parity law). We currently cannot answer: *how badly does a production tokenizer split query-term variants relative to document variants?* The Racine paper (§2) shows raw-BPE match recall is only 0.52 — half the documents containing a variant of a query term share no tokens with it — and that this does NOT improve with vocabulary size. We have three measured instances of the failure mode at home (ndb Bench 476, read via rethink Research 014: BM25 synonym collapse 1.000→0.041; katgpt-rs LIMIT fixture −89% recall@2; seal-game-editor Bench 008 trigram-vs-word GOAT) and zero instrumentation for it.

## Deliverables

- [ ] **T1. Normalization ladder module** (`src/text_norm.rs` or under `tokenizer.rs`, opt-in feature `text_norm`): the paper's additive levels N0–N5 — N1 surface (NFKC, quote/dash unification, accent strip, casefold), N2 lexical rules, N3 Snowball (Porter2) stemming, N4 stopword removal (**33-word Lucene set, keeping `no`/`not`**), N5 punctuation removal. Deterministic, allocation-light, CPU-cheap, `#[cfg(test)]` fixture battery per level. **SCOPING LAW (Research 565):** retrieval/measurement lanes only — never wire a normalization prepass into a serving forward's parity path (gemma charsmap measured near-identity; blanket NFKC introduces divergence there).
- [ ] **T2. Census instrument** (same feature or `tokenizer_census`, OFFLINE report-only bin, the `weight_audit` posture — zero serving-path cost): per (tokenizer, corpus) pair compute the paper's metrics — **match precision/recall** (term = N5 form; `precision(w) = |D_tok ∩ D_term| / |D_tok|`, `recall(w) = |D_tok ∩ D_term| / |D_term|`), **fertility** (tokens/word), optional token-to-term entropy. Fixed-precision canonical output + BLAKE3 digest (the family artifact law).
- [ ] **T3. Fixture gates** (`tests/i1360_tokenizer_census_gates.rs`): planted variant pairs (case fold, inflection, hyphen split, accent) with known recall deltas; the qualitative ordering pin — raw-BPE recall < casefolded recall < stemmed recall on a natural-language sample — **ordering only, never absolute-number parity** with the paper (our corpora differ).
- [ ] **T4. One real census row** (report-only, disclosed posture): our GGUF tokenizers (Bonsai-2 / qwen3.8) over a natural-language corpus slice. Expectation is a reading, not a bar — this is a diagnostic, and GGUF serving tokenizers are generation-facing, not retrieval-facing.

## Proof path

T3's planted-variant battery is the falsifier: if the census cannot distinguish a case-splitting tokenizer from a normalized one on planted pairs, the instrument is void and the lane dies pre-landing.

## Caveats

- Code/identifier corpora are out of scope (paper excludes code; `CodeTokenizer` semantics must never be stemmed).
- The Racine fine-tuning datasets are UNLICENSED — never ingest them as census corpora.
