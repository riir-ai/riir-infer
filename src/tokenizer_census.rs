//! Tokenizer-fitness census (Issue 1360 T2, distilled from the Racine
//! retrieval-normalization paper, arXiv:2612.31336 — Research 069): the
//! intrinsic match precision/recall, fertility and token-to-term entropy of
//! a production tokenizer over a natural-language corpus, computed without
//! training any model.
//!
//! The **pair universe is fixed by the N5 variant relation**: a pair is
//! (canonical term, doc) where the doc contains a surface word whose N5
//! form is the term. The `level` parameter is the census ARM — both sides
//! of every pair are normalized to it before encoding (term side: the
//! surface variant's N-level words, each encoded, unioned; doc side: the
//! N-level document text). `N0` measures the paper's headline failure mode
//! (raw BPE match recall ≈ 0.52 — half of the term-variant documents share
//! NO token with the term); the N0 → N5 recall delta is the normalized-
//! pipeline reading (the paper: → 0.98).
//!
//! Metrics (paper §2): **match recall** (pairs sharing ≥ 1 token / pairs),
//! **match precision** (mean |T_w ∩ D_tok| / |D_tok|), **macro term
//! recall** (mean |T_w ∩ D_tok| / |T_w|), **fertility** (produced tokens /
//! input words, arm-relative), and **token-to-term entropy** (per shared
//! token type, the entropy of the term distribution whose encodings carry
//! it — weight-split across a term's tokens; unweighted mean over types +
//! max).
//!
//! OFFLINE, REPORT-ONLY — the `weight_audit` posture: zero serving-path
//! cost, never a serving-forward input. **Scoping law (Research 565):**
//! measurement lanes only; this instrument never wires a normalization
//! prepass into a parity path.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use blake3::Hasher;

use crate::text_norm::{NormLevel, TextNormalizer};

/// A tokenizer the census can encode with. `unk_id` tokens are excluded
/// from both sides of every intersection (unknown-byte noise must not
/// manufacture shared tokens).
pub trait CensusEncode {
    fn encode_tokens(&self, text: &str) -> Vec<u32>;
    /// The id produced for unknown text, if the tokenizer has one.
    fn unk_id(&self) -> Option<u32> {
        None
    }
    /// Stable tokenizer name for the artifact row.
    fn name(&self) -> &str;
}

/// One census measurement over one (tokenizer, corpus, arm) triple.
#[derive(Debug, Clone)]
pub struct CensusRow {
    pub tokenizer: String,
    /// The arm level both sides were normalized to before encoding.
    pub level: NormLevel,
    pub docs: usize,
    /// Canonical-term × doc pairs (the N5 variant relation).
    pub pairs: usize,
    /// Pairs sharing ≥ 1 token. `match_recall = hits / pairs`.
    pub hits: usize,
    pub match_recall: f64,
    pub match_precision: f64,
    pub macro_term_recall: f64,
    /// Arm tokens / arm words over the whole corpus.
    pub fertility: f64,
    pub fertility_tokens: u64,
    pub fertility_words: u64,
    /// Distinct words per ladder level (N0 raw … N5 full) — the paper's
    /// vocabulary-coverage axis, read on our ladder rather than a retrained
    /// vocab.
    pub distinct_terms_per_level: [usize; 6],
    pub token_types: usize,
    pub token_term_entropy_mean: f64,
    pub token_term_entropy_max: f64,
}

/// Per-pair detail (the falsifier surface: planted-variant gates read these).
#[derive(Debug, Clone)]
pub struct PairRecord {
    pub term: String,
    pub doc_index: usize,
    /// The surface variant in the doc whose N5 form is the term.
    pub surface: String,
    pub shared_tokens: usize,
    pub hit: bool,
}

/// Census result: the aggregate row plus the per-pair detail.
#[derive(Debug, Clone)]
pub struct CensusReport {
    pub row: CensusRow,
    pub pairs: Vec<PairRecord>,
}

/// Run the census: `docs` (natural-language documents; code/identifier text
/// is out of scope — the paper excludes it), tokenizer, arm level.
pub fn run_census<E: CensusEncode + ?Sized>(
    tokenizer: &E,
    docs: &[String],
    level: NormLevel,
) -> CensusReport {
    let canon = TextNormalizer::new(NormLevel::N5);
    let arm = TextNormalizer::new(level);
    let unk = tokenizer.unk_id();
    let mut words_buf: Vec<String> = Vec::with_capacity(64);

    // Per doc: canonical term set (N5 — the fixed universe), first surface
    // form per term, and the arm-level doc token set.
    let mut term_docs: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    let mut surface_of: Vec<HashMap<String, String>> = Vec::with_capacity(docs.len());
    let mut doc_tokens: Vec<BTreeSet<u32>> = Vec::with_capacity(docs.len());
    let mut fertility_tokens = 0u64;
    let mut fertility_words = 0u64;

    for (idx, doc) in docs.iter().enumerate() {
        let mut surfaces: HashMap<String, String> = HashMap::new();
        for word in doc.split_whitespace() {
            for term in canon.terms_of_word(word) {
                surfaces
                    .entry(term.clone())
                    .or_insert_with(|| word.to_string());
                term_docs.entry(term).or_default().insert(idx);
            }
        }
        surface_of.push(surfaces);
        arm.normalize_into(doc, &mut words_buf);
        fertility_words += words_buf.len() as u64;
        let arm_text = words_buf.join(" ");
        let ids = tokenizer.encode_tokens(&arm_text);
        fertility_tokens += ids.len() as u64;
        let set: BTreeSet<u32> = ids.into_iter().filter(|t| Some(*t) != unk).collect();
        doc_tokens.push(set);
    }

    // Pairs + shared-token counts + token→term weights.
    let mut pairs: Vec<PairRecord> = Vec::new();
    let mut precision_sum = 0f64;
    let mut term_recall_sum = 0f64;
    let mut hits = 0usize;
    // (token, term) accumulation weights: each pair contributes 1/|T_w| to
    // every token of the term's encoding.
    let mut token_term_weight: BTreeMap<(u32, String), f64> = BTreeMap::new();

    for (term, doc_set) in &term_docs {
        for &d in doc_set {
            let surface = surface_of[d]
                .get(term)
                .cloned()
                .unwrap_or_else(|| term.clone());
            // Term side: encode each arm-level word of the surface, union.
            arm.normalize_into(&surface, &mut words_buf);
            let mut term_ids: BTreeSet<u32> = BTreeSet::new();
            for w in &words_buf {
                term_ids.extend(
                    tokenizer
                        .encode_tokens(w)
                        .into_iter()
                        .filter(|t| Some(*t) != unk),
                );
            }
            let doc_ids = &doc_tokens[d];
            if term_ids.is_empty() {
                // Nothing encodable — count as a miss with zero tokens.
                pairs.push(PairRecord {
                    term: term.clone(),
                    doc_index: d,
                    surface,
                    shared_tokens: 0,
                    hit: false,
                });
                continue;
            }
            let inter: Vec<u32> = term_ids.intersection(doc_ids).copied().collect();
            let shared = inter.len();
            let hit = shared > 0;
            precision_sum += shared as f64 / doc_ids.len().max(1) as f64;
            term_recall_sum += shared as f64 / term_ids.len() as f64;
            if hit {
                hits += 1;
                let w = 1.0 / term_ids.len() as f64;
                for t in inter {
                    *token_term_weight.entry((t, term.clone())).or_default() += w;
                }
            }
            pairs.push(PairRecord {
                term: term.clone(),
                doc_index: d,
                surface,
                shared_tokens: shared,
                hit,
            });
        }
    }

    // Token-to-term entropy: per token type with accumulated weight, the
    // entropy of p(term | token); mean unweighted over types + max.
    let mut per_token: HashMap<u32, Vec<(&String, f64)>> = HashMap::new();
    for ((t, term), w) in &token_term_weight {
        per_token.entry(*t).or_default().push((term, *w));
    }
    let mut entropies: Vec<f64> = Vec::with_capacity(per_token.len());
    for dist in per_token.values() {
        let total: f64 = dist.iter().map(|(_, w)| w).sum();
        let h: f64 = dist
            .iter()
            .map(|(_, w)| {
                let p = w / total;
                -p * p.ln()
            })
            .sum();
        entropies.push(h);
    }
    let entropy_mean = if entropies.is_empty() {
        0.0
    } else {
        entropies.iter().sum::<f64>() / entropies.len() as f64
    };
    let entropy_max = entropies.iter().cloned().fold(0.0, f64::max);

    // Distinct-word counts per ladder level (arm-independent).
    let mut distinct_terms_per_level = [0usize; 6];
    let levels = [
        NormLevel::N0,
        NormLevel::N1,
        NormLevel::N2,
        NormLevel::N3,
        NormLevel::N4,
        NormLevel::N5,
    ];
    for (slot, lvl) in levels.iter().enumerate() {
        let norm = TextNormalizer::new(*lvl);
        let mut scratch = Vec::new();
        let mut set = BTreeSet::new();
        for doc in docs {
            norm.normalize_into(doc, &mut scratch);
            set.extend(scratch.iter().cloned());
        }
        distinct_terms_per_level[slot] = set.len();
    }

    let pairs_n = pairs.len();
    let row = CensusRow {
        tokenizer: tokenizer.name().to_string(),
        level,
        docs: docs.len(),
        pairs: pairs_n,
        hits,
        match_recall: if pairs_n == 0 {
            0.0
        } else {
            hits as f64 / pairs_n as f64
        },
        match_precision: if pairs_n == 0 {
            0.0
        } else {
            precision_sum / pairs_n as f64
        },
        macro_term_recall: if pairs_n == 0 {
            0.0
        } else {
            term_recall_sum / pairs_n as f64
        },
        fertility: if fertility_words == 0 {
            0.0
        } else {
            fertility_tokens as f64 / fertility_words as f64
        },
        fertility_tokens,
        fertility_words,
        distinct_terms_per_level,
        token_types: entropies.len(),
        token_term_entropy_mean: entropy_mean,
        token_term_entropy_max: entropy_max,
    };
    CensusReport { row, pairs }
}

/// Round to 6 decimal places (the artifact's fixed precision).
pub fn round6(x: f64) -> f64 {
    if !x.is_finite() {
        return 0.0;
    }
    (x * 1_000_000.0).round() / 1_000_000.0
}

/// The canonical artifact: fixed-precision JSON + its BLAKE3 digest (the
/// family artifact law — the digest is the census's identity).
pub fn canonical_artifact(rows: &[CensusRow], corpus_digest: &str) -> (String, String) {
    #[derive(serde::Serialize)]
    struct RowOut {
        tokenizer: String,
        level: &'static str,
        docs: usize,
        pairs: usize,
        hits: usize,
        match_recall: f64,
        match_precision: f64,
        macro_term_recall: f64,
        fertility: f64,
        fertility_tokens: u64,
        fertility_words: u64,
        distinct_terms_per_level: [usize; 6],
        token_types: usize,
        token_term_entropy_mean: f64,
        token_term_entropy_max: f64,
    }
    #[derive(serde::Serialize)]
    struct Artifact<'a> {
        instrument: &'a str,
        artifact_version: u32,
        corpus_digest: &'a str,
        rows: Vec<RowOut>,
    }
    let level_name = |l: NormLevel| match l {
        NormLevel::N0 => "N0",
        NormLevel::N1 => "N1",
        NormLevel::N2 => "N2",
        NormLevel::N3 => "N3",
        NormLevel::N4 => "N4",
        NormLevel::N5 => "N5",
    };
    let out: Vec<RowOut> = rows
        .iter()
        .map(|r| RowOut {
            tokenizer: r.tokenizer.clone(),
            level: level_name(r.level),
            docs: r.docs,
            pairs: r.pairs,
            hits: r.hits,
            match_recall: round6(r.match_recall),
            match_precision: round6(r.match_precision),
            macro_term_recall: round6(r.macro_term_recall),
            fertility: round6(r.fertility),
            fertility_tokens: r.fertility_tokens,
            fertility_words: r.fertility_words,
            distinct_terms_per_level: r.distinct_terms_per_level,
            token_types: r.token_types,
            token_term_entropy_mean: round6(r.token_term_entropy_mean),
            token_term_entropy_max: round6(r.token_term_entropy_max),
        })
        .collect();
    let json = serde_json::to_string(&Artifact {
        instrument: "riir-infer tokenizer-census i1360",
        artifact_version: 1,
        corpus_digest,
        rows: out,
    })
    .expect("serialize census artifact");
    let mut hasher = Hasher::new();
    hasher.update(json.as_bytes());
    let digest = hasher.finalize().to_hex().to_string();
    (json, digest)
}

/// BLAKE3 of corpus bytes (the artifact binds the census to its corpus).
pub fn corpus_digest_of(bytes: &[u8]) -> String {
    let mut hasher = Hasher::new();
    hasher.update(bytes);
    hasher.finalize().to_hex().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// A piece-aware toy: whitespace pieces, non-first pieces Ġ-prefixed,
    /// authored overrides, fallback = fnv1a32 of the de-prefixed piece (so
    /// unauthored pieces self-consistently share across their Ġ forms).
    struct Toy(HashMap<&'static str, Vec<u32>>);
    impl Toy {
        fn new(rows: &[(&'static str, Vec<u32>)]) -> Self {
            Self(rows.iter().map(|(k, v)| (*k, v.clone())).collect())
        }
    }
    impl CensusEncode for Toy {
        fn encode_tokens(&self, text: &str) -> Vec<u32> {
            let mut out = Vec::new();
            for (i, piece) in text.split_whitespace().enumerate() {
                let prefixed = if i == 0 {
                    piece.to_string()
                } else {
                    format!("Ġ{piece}")
                };
                if let Some(v) = self.0.get(prefixed.as_str()) {
                    out.extend_from_slice(v);
                } else {
                    let key = prefixed.strip_prefix('Ġ').unwrap_or(prefixed.as_str());
                    out.push(fnv1a32(key));
                }
            }
            out.shrink_to_fit();
            out
        }
        fn name(&self) -> &str {
            "toy"
        }
    }
    fn fnv1a32(s: &str) -> u32 {
        let mut h: u32 = 0x811c_9dc5;
        for b in s.as_bytes() {
            h ^= u32::from(*b);
            h = h.wrapping_mul(0x0100_0193);
        }
        h
    }

    #[test]
    fn metrics_on_a_two_pair_corpus() {
        // Both docs collapse to the canonical term `run` (N5 stems `runs`);
        // token 7 is the shared run token.
        let toy = Toy::new(&[
            ("run", vec![7]),
            ("Ġrun", vec![8, 7]),
            ("runs", vec![8, 7]),
            ("Ġruns", vec![8, 7]),
        ]);
        let docs = vec!["run".to_string(), "runs run".to_string()];
        let report = run_census(&toy, &docs, NormLevel::N5);
        assert_eq!(report.row.pairs, 2);
        assert_eq!(report.row.docs, 2);
        // (run,d1): [7] vs [7]; (run,d2): [7] vs {8,7} → both hit.
        assert_eq!(report.row.hits, 2);
        assert!((report.row.match_recall - 1.0).abs() < 1e-9);
        // Precision: 1/1 and 1/2 → mean 0.75.
        assert!((report.row.match_precision - 0.75).abs() < 1e-9);
        // Macro term recall: |T_w| = 1 on both pairs → 1.0.
        assert!((report.row.macro_term_recall - 1.0).abs() < 1e-9);
        // One canonical term only → no token carries two terms.
        assert!(report.row.token_term_entropy_max.abs() < 1e-12);
    }

    #[test]
    fn shared_token_carries_positive_entropy() {
        // "walking" → N5 "walk"; its encoding shares token 7 with "run" →
        // token 7's term distribution is non-degenerate.
        let toy = Toy::new(&[
            ("run", vec![7]),
            ("Ġrun", vec![8, 7]),
            ("walk", vec![7, 9]),
            ("Ġwalk", vec![10, 7, 9]),
        ]);
        let docs = vec!["run".to_string(), "walking".to_string()];
        let report = run_census(&toy, &docs, NormLevel::N5);
        assert_eq!(report.row.pairs, 2);
        assert_eq!(report.row.hits, 2);
        assert!(report.row.token_term_entropy_mean > 0.01);
        assert!(report.row.token_term_entropy_max >= report.row.token_term_entropy_mean);
    }

    #[test]
    fn singleton_corpus_has_zero_entropy() {
        let toy = Toy::new(&[("run", vec![7]), ("Ġrun", vec![8, 7])]);
        let docs = vec!["run".to_string()];
        let report = run_census(&toy, &docs, NormLevel::N5);
        assert_eq!(report.row.pairs, 1);
        assert_eq!(report.row.hits, 1);
        assert!(report.row.token_term_entropy_max.abs() < 1e-12);
    }

    #[test]
    fn canonical_artifact_is_deterministic() {
        let toy = Toy::new(&[("run", vec![7]), ("Ġrun", vec![8, 7])]);
        let docs = vec!["run".to_string(), "runs".to_string()];
        let a = run_census(&toy, &docs, NormLevel::N5).row;
        let b = run_census(&toy, &docs, NormLevel::N5).row;
        let (j1, d1) = canonical_artifact(&[a], "c");
        let (j2, d2) = canonical_artifact(&[b], "c");
        assert_eq!(j1, j2);
        assert_eq!(d1, d2);
    }

    #[test]
    fn round6_pins_fractional_noise() {
        assert_eq!(round6(0.1234564999), 0.123456);
        assert_eq!(round6(1.0), 1.0);
        assert_eq!(round6(f64::NAN), 0.0);
    }
}
