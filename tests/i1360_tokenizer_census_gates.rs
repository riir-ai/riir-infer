//! Issue 1360 T3 — the tokenizer-census fixture gates (the lane's
//! falsifier): planted variant pairs with KNOWN recall deltas (case fold,
//! inflection, hyphen split, accent strip) and the qualitative ordering pin
//! raw < casefolded < hyphen-split < stemmed on a natural-language sample.
//! Ordering + per-pair flags only — never absolute-number parity with the
//! paper (our corpora differ).

use std::collections::HashMap;

use riir_infer_core::text_norm::{NormLevel, TextNormalizer};
use riir_infer_core::tokenizer::BpeTokenizer;
use riir_infer_core::tokenizer_census::{
    CensusEncode, CensusReport, canonical_artifact, run_census,
};

/// fnv1a32 — the toy's fallback id for unauthored pieces (deterministic,
/// collision-free for this corpus's tiny alphabet of names).
fn fnv1a32(s: &str) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for b in s.as_bytes() {
        h ^= u32::from(*b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// A piece-aware toy tokenizer: whitespace pieces, non-first pieces
/// Ġ-prefixed (the GPT-2 pretokenizer's leading-space convention),
/// authored overrides, fallback = fnv1a32 of the de-Ġ'd piece (unauthored
/// pieces self-consistently share across their Ġ forms, like a real vocab's
/// subword tokens; authored asymmetries plant the failure classes).
struct Toy {
    overrides: HashMap<&'static str, Vec<u32>>,
    unk: Option<u32>,
}

impl Toy {
    fn new(rows: &[(&'static str, Vec<u32>)]) -> Self {
        Self {
            overrides: rows.iter().map(|(k, v)| (*k, v.clone())).collect(),
            unk: None,
        }
    }
    fn with_unk(mut self, unk: u32) -> Self {
        self.unk = Some(unk);
        self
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
            if let Some(v) = self.overrides.get(prefixed.as_str()) {
                out.extend_from_slice(v);
            } else if let Some(u) = self.unk {
                // With a planted unk, UNAUTHORED pieces read unknown — the
                // unk-exclusion gate's noise model.
                out.push(u);
            } else {
                let key = prefixed.strip_prefix('Ġ').unwrap_or(prefixed.as_str());
                out.push(fnv1a32(key));
            }
        }
        out.shrink_to_fit();
        out
    }
    fn unk_id(&self) -> Option<u32> {
        self.unk
    }
    fn name(&self) -> &str {
        "toy"
    }
}

/// The planted corpus (natural-language sample; 7 docs). Planted classes:
/// case fold (`Silver`), inflection (`running`/`runs`), hyphen split
/// (`state-of-the-art`), accent strip (`café`), spacing asymmetry (`Ġdog`
/// never sharing bare `dog`), stopwords + punctuation (the/a/is/of/and/.).
fn planted_corpus() -> Vec<String> {
    [
        "the dog is running fast .",
        "a dog runs and runs quickly .",
        "a Silver dog slept . Silver end .",
        "a state-of-the-art dam .",
        "the state dam .",
        "a cafe with decor .",
        "a parisienne café .",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
}

/// The planted vocab. Authored ids are hand-chosen; the asymmetries plant
/// the failure classes (bare/Ġ pairs that never share, whole-word tokens
/// with no subword pieces). `Ġcafé` and bare `Silver` are deliberately
/// UNAUTHORED: with no unk the fallback hashes make `café`≠`Ġcafé`-forms
/// share nothing while `Silver`'s Ġ-form is a planted atomic id.
fn planted_vocab() -> Vec<(&'static str, Vec<u32>)> {
    vec![
        ("the", vec![11, 12, 13]),
        ("Ġthe", vec![10, 11, 12, 13]),
        ("dog", vec![40]),
        ("Ġdog", vec![140]),
        ("fast", vec![42]),
        ("Ġfast", vec![142]),
        ("running", vec![41]),
        ("Ġrunning", vec![10, 44, 45]),
        ("run", vec![44]),
        ("Ġrun", vec![10, 44]),
        ("runs", vec![44, 46]),
        ("Ġruns", vec![10, 44, 46]),
        ("state", vec![51, 52, 53, 54, 55]),
        ("Ġstate", vec![10, 51, 52, 53, 54, 55]),
        ("state-of-the-art", vec![60]),
        ("Ġstate-of-the-art", vec![61]),
        ("cafe", vec![71, 72, 73, 74]),
        ("Ġcafe", vec![10, 71, 72, 73, 74]),
        ("café", vec![80]),
        ("ĠSilver", vec![90]),
    ]
}

fn pair<'a>(
    report: &'a CensusReport,
    term: &str,
    doc_index: usize,
) -> &'a riir_infer_core::tokenizer_census::PairRecord {
    report
        .pairs
        .iter()
        .find(|p| p.term == term && p.doc_index == doc_index)
        .unwrap_or_else(|| panic!("pair ({term}, doc {doc_index}) absent from the universe"))
}

#[test]
fn ladder_basics_across_levels() {
    let n1 = TextNormalizer::new(NormLevel::N1);
    assert_eq!(n1.normalize("Ｃafé CAFÉ"), ["cafe", "cafe"]);
    assert_eq!(n1.normalize("hello, world."), ["hello", ",", "world", "."]);
    assert_eq!(n1.normalize("don’t"), ["don't"]);

    let n2 = TextNormalizer::new(NormLevel::N2);
    assert_eq!(n2.normalize("don't run"), ["do", "not", "run"]);
    assert_eq!(
        n2.normalize("state-of-the-art"),
        ["state", "of", "the", "art"]
    );
    assert_eq!(n2.normalize("the dog's bone"), ["the", "dog", "bone"]);

    let n3 = TextNormalizer::new(NormLevel::N3);
    assert_eq!(n3.normalize("running"), n3.normalize("runs"));

    let n4 = TextNormalizer::new(NormLevel::N4);
    assert_eq!(n4.normalize("the dog is not a cat"), ["dog", "not", "cat"]);
    assert_eq!(n4.normalize("no"), ["no"]);
    assert_eq!(n4.normalize("not"), ["not"]);

    let n5 = TextNormalizer::new(NormLevel::N5);
    assert_eq!(n5.normalize("hello, world."), ["hello", "world"]);
}

#[test]
fn census_pairs_are_the_n5_variant_relation() {
    let toy = Toy::new(&planted_vocab());
    let docs = planted_corpus();
    let report = run_census(&toy, &docs, NormLevel::N0);
    // dog: d1,d2,d3 · run: d1,d2 · fast: d1 · quick: d2 · slept: d3 ·
    // silver: d3 · end: d3 · state: d4,d5 · art: d4 · dam: d4,d5 ·
    // cafe: d6,d7 · decor: d6 · parisienne: d7 → 19 pairs.
    assert_eq!(report.row.pairs, 19);
    assert_eq!(report.row.docs, 7);
}

#[test]
fn planted_variant_pairs_carry_known_deltas() {
    let toy = Toy::new(&planted_vocab());
    let docs = planted_corpus();
    let n0 = run_census(&toy, &docs, NormLevel::N0);
    let n1 = run_census(&toy, &docs, NormLevel::N1);
    let n2 = run_census(&toy, &docs, NormLevel::N2);
    let n3 = run_census(&toy, &docs, NormLevel::N3);

    // CASE FOLD: (silver, d3) — `Silver` never shares at N0 (planted
    // atomic ĠSilver vs hashed bare form), hits at N1.
    assert!(!pair(&n0, "silver", 2).hit, "case pair must miss at N0");
    assert!(pair(&n1, "silver", 2).hit, "case pair must hit at N1");

    // ACCENT STRIP: (cafe, d7) — `café` misses at N0, hits at N1.
    assert!(!pair(&n0, "cafe", 6).hit, "accent pair must miss at N0");
    assert!(pair(&n1, "cafe", 6).hit, "accent pair must hit at N1");

    // HYPHEN SPLIT: (state, d4) and (art, d4) — the whole-word hyphenated
    // token misses at N0/N1, the split words hit at N2.
    assert!(!pair(&n0, "state", 3).hit, "hyphen pair must miss at N0");
    assert!(!pair(&n1, "state", 3).hit, "hyphen pair must miss at N1");
    assert!(pair(&n2, "state", 3).hit, "hyphen pair must hit at N2");
    assert!(!pair(&n0, "art", 3).hit);
    assert!(pair(&n2, "art", 3).hit);

    // INFLECTION / STEMMING: (run, d1) — the whole-word `running` token
    // misses through N2, the stemmed form hits at N3.
    assert!(!pair(&n0, "run", 0).hit, "inflection pair must miss at N0");
    assert!(!pair(&n1, "run", 0).hit, "inflection pair must miss at N1");
    assert!(!pair(&n2, "run", 0).hit, "inflection pair must miss at N2");
    assert!(pair(&n3, "run", 0).hit, "inflection pair must hit at N3");

    // SPACING ASYMMETRY (the constant failure class): (dog, d1) never
    // shares — the Ġ-prefixed doc form and the bare term token are planted
    // disjoint at every arm.
    for r in [&n0, &n1, &n2, &n3] {
        assert!(
            !pair(r, "dog", 0).hit,
            "spacing pair must miss at every arm"
        );
    }
}

#[test]
fn recall_ordering_raw_below_normalized_strict() {
    let toy = Toy::new(&planted_vocab());
    let docs = planted_corpus();
    let arms: [(NormLevel, usize); 4] = [
        (NormLevel::N0, 10),
        (NormLevel::N1, 12),
        (NormLevel::N2, 14),
        (NormLevel::N3, 15),
    ];
    let mut prev = 0usize;
    for (level, hits) in arms {
        let report = run_census(&toy, &docs, level);
        assert_eq!(
            report.row.hits, hits,
            "planted hit count moved at {level:?} — the corpus or vocab drifted"
        );
        assert!(
            report.row.hits > prev,
            "ordering pin violated at {level:?}: {hits} must exceed {prev}"
        );
        prev = report.row.hits;
    }
    // The head-line reads as fractions (ordering only, never paper parity):
    let n0 = run_census(&toy, &docs, NormLevel::N0);
    let n3 = run_census(&toy, &docs, NormLevel::N3);
    assert!(
        n3.row.match_recall > n0.row.match_recall,
        "stemmed recall must exceed raw recall"
    );
}

#[test]
fn distinct_terms_fall_across_the_ladder() {
    let toy = Toy::new(&planted_vocab());
    let docs = planted_corpus();
    let report = run_census(&toy, &docs, NormLevel::N0);
    let lv = report.row.distinct_terms_per_level;
    assert!(
        lv[5] < lv[0],
        "N5 must hold fewer distinct ladder words than N0 on this corpus (stems + removals): {lv:?}"
    );
    assert!(lv[0] > 0 && lv[5] >= 10, "level census degenerate: {lv:?}");
}

#[test]
fn unk_tokens_never_manufacture_shared_tokens() {
    // Both sides encode to the planted unk id; the census must exclude it
    // (a shared unknown is noise, not a match).
    let toy = Toy::new(&[("x", vec![999]), ("Ġx", vec![999])]).with_unk(999);
    let docs = vec!["x".to_string(), "x".to_string()];
    let report = run_census(&toy, &docs, NormLevel::N0);
    // Both docs hold the term (two self-pairs); the shared encoding is the
    // planted unk, excluded on both sides → nothing encodable, both miss.
    assert_eq!(report.row.pairs, 2);
    assert_eq!(report.row.hits, 0, "a shared unk must not count as a hit");
    assert_eq!(pair(&report, "x", 1).shared_tokens, 0);
}

#[test]
fn production_bpe_smoke_and_determinism() {
    // The census runs against the REAL BpeTokenizer path: a full byte-level
    // vocab (all 256 GPT-2 byte-unicode chars, no merges) encodes any text.
    let (byte_to_unicode, _) = BpeTokenizer::byte_table_for_test();
    let vocab: Vec<String> = byte_to_unicode.values().cloned().collect();
    assert_eq!(vocab.len(), 256);
    let bpe = BpeTokenizer::from_parts_for_test(vocab, &[]);

    let docs = planted_corpus();
    let r0 = run_census(&bpe, &docs, NormLevel::N0);
    assert!(r0.row.pairs > 0);
    assert!(
        (0.0..=1.0).contains(&r0.row.match_recall),
        "recall out of range: {}",
        r0.row.match_recall
    );
    let r0b = run_census(&bpe, &docs, NormLevel::N0);
    let (json_a, digest_a) = canonical_artifact(std::slice::from_ref(&r0.row), "corpus");
    let (json_b, digest_b) = canonical_artifact(&[r0b.row], "corpus");
    assert_eq!(
        digest_a, digest_b,
        "census must be run-to-run deterministic"
    );
    assert_eq!(json_a, json_b);

    // The N5 arm runs too (the real census runs both and reads the delta).
    let r5 = run_census(&bpe, &docs, NormLevel::N5);
    assert_eq!(
        r5.row.pairs, r0.row.pairs,
        "arm level must not move the pair universe"
    );
}
