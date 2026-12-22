//! Retrieval text normalization ladder N0–N5 (Issue 1360 T1, distilled from
//! the Racine retrieval-normalization paper, arXiv:2612.31336 — Research
//! 069). The paper's additive levels:
//!
//! - **N0** raw: whitespace words, nothing else.
//! - **N1** surface: NFKC, quote/dash unification, accent strip (NFKD +
//!   combining-mark removal), casefold — then split on punctuation, keeping
//!   intra-word apostrophes and hyphens attached (`don't`,
//!   `state-of-the-art` survive as single words so N2's lexical rules can
//!   see them).
//! - **N2** lexical: contraction expansion, possessive strip, hyphen split,
//!   letter-run split (camel/cap-run boundaries), British→American table.
//! - **N3** + Snowball (Porter2) stemming.
//! - **N4** + stopword removal (the 33-word Lucene English set **keeping
//!   `no`/`not`** — the paper's design pins them as content-bearing).
//! - **N5** + punctuation-token removal.
//!
//! Deterministic, rule-based, zero training. **Scoping law (Research 565):
//! retrieval/measurement lanes only** — never wire a normalization prepass
//! into a serving forward's parity path (a blanket NFKC measured divergence
//! on the gemma charsmap; the served forward's space-escaping normalizer is
//! load-bearing and stays untouched).

use unicode_normalization::UnicodeNormalization;

use crate::snowball_english::stem;

/// The additive normalization levels (N0 raw … N5 full).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum NormLevel {
    /// Raw whitespace words.
    N0,
    /// + surface forms: NFKC, quote/dash unification, accent strip,
    ///   casefold — then punctuation split (word-internal apostrophes and
    ///   hyphens kept).
    N1,
    /// + lexical rules: contractions, possessives, hyphen split,
    ///   letter-run split, British→American table.
    N2,
    /// + Snowball (Porter2) stemming.
    N3,
    /// + stopword removal (33-word Lucene set, keeping `no`/`not`).
    N4,
    /// + punctuation-token removal.
    N5,
}

/// The paper's 33-word Lucene English stop set with `no`/`not` PINNED IN
/// (kept) — removal set is 31 words. A stopword-negation pin test guards
/// both halves.
pub const STOPWORDS_REMOVING_KEEPS_NO_NOT: [&str; 31] = [
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in", "into", "is", "it",
    "of", "on", "or", "such", "that", "the", "their", "then", "there", "these", "they", "this",
    "to", "was", "will", "with",
];

/// The full 33-word Lucene English set (the two kept negations included) —
/// the fixture asserts membership of `no`/`not` here and absence above.
pub const LUCENE_ENGLISH_33_WITH_NO_NOT: [&str; 33] = [
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in", "into", "is", "it",
    "no", "not", "of", "on", "or", "such", "that", "the", "their", "then", "there", "these",
    "they", "this", "to", "was", "will", "with",
];

/// Exact-word contraction expansions (checked whole-word BEFORE the suffix
/// rules). The `n't` family plus the irregular spellings.
const CONTRACTIONS: &[(&str, &str)] = &[
    ("can't", "can not"),
    ("won't", "will not"),
    ("shan't", "shall not"),
    ("don't", "do not"),
    ("doesn't", "does not"),
    ("didn't", "did not"),
    ("isn't", "is not"),
    ("aren't", "are not"),
    ("wasn't", "was not"),
    ("weren't", "were not"),
    ("hasn't", "has not"),
    ("haven't", "have not"),
    ("hadn't", "had not"),
    ("wouldn't", "would not"),
    ("shouldn't", "should not"),
    ("couldn't", "could not"),
    ("mustn't", "must not"),
    ("needn't", "need not"),
    ("mightn't", "might not"),
];

/// Suffix contraction rules: `(suffix, expansion word)` — longest first
/// so `'ve` never falls into `'e`-class mishandling. Applied when the whole
/// word was not in [`CONTRACTIONS`].
const CONTRACTION_SUFFIXES: &[(&str, &str)] = &[
    ("'ll", " will"),
    ("'ve", " have"),
    ("'re", " are"),
    ("'m", " am"),
];

/// A small British→American table (the paper's N2 rule, table form —
/// derivational suffix rules like -ise→-ize are deliberately absent: too
/// aggressive on short game/product text).
const BRITISH_AMERICAN: &[(&str, &str)] = &[
    ("colour", "color"),
    ("colours", "colors"),
    ("coloured", "colored"),
    ("behaviour", "behavior"),
    ("behaviours", "behaviors"),
    ("favourite", "favorite"),
    ("favourites", "favorites"),
    ("centre", "center"),
    ("centres", "centers"),
    ("analyse", "analyze"),
    ("organise", "organize"),
    ("optimise", "optimize"),
    ("licence", "license"),
    ("defence", "defense"),
    ("grey", "gray"),
    ("neighbour", "neighbor"),
    ("labour", "labor"),
    ("travelling", "traveling"),
];

/// Word-level character class: alphanumeric plus the two word-internal
/// joiners N1 keeps attached (apostrophe, hyphen). Everything else splits.
#[inline]
fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '\'' || c == '-'
}

/// A standalone punctuation/other token (N5's removal class).
#[inline]
fn is_punct_token(w: &str) -> bool {
    !w.chars().any(is_word_char)
}

/// N1 surface pre-form of `text`: NFKC → quote/dash unification → accent
/// strip (NFKD, drop combining diacritics). CASE IS PRESERVED here — the
/// caps-run split needs it (post-casefold the rule is unreachable); the
/// casefold happens per word in [`TextNormalizer::normalize_into`].
fn surface_pre(text: &str) -> String {
    let nfkc: String = text.nfkc().collect();
    let unified: String = nfkc
        .chars()
        .map(|c| match c {
            '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' => '\'',
            '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{201F}' => '"',
            '\u{2013}' | '\u{2014}' | '\u{2212}' => '-',
            '\u{2026}' => '.',
            other => other,
        })
        .collect();
    unified
        .nfkd()
        .filter(|c| {
            // Combining diacritical marks blocks: U+0300–036F, U+1AB0–1AFF,
            // U+1DC0–1DFF, U+20D0–20F0. NFKD decomposes é → e + U+0301, so
            // dropping the marks strips accents deterministically.
            let u = *c as u32;
            !((0x0300..=0x036F).contains(&u)
                || (0x1AB0..=0x1AFF).contains(&u)
                || (0x1DC0..=0x1DFF).contains(&u)
                || (0x20D0..=0x20F0).contains(&u))
        })
        .collect()
}

/// Casefold one word (ASCII fast path).
#[inline]
fn casefold(word: &str) -> String {
    if word.is_ascii() {
        word.to_ascii_lowercase()
    } else {
        word.to_lowercase()
    }
}

/// N2 lexical rules on ONE word: contraction table → contraction suffixes →
/// possessive strip → hyphen split → letter-run split → British→American.
/// Returns 1..n words (expansions and splits yield multiples).
fn lexical_rules(word: &str) -> Vec<String> {
    // Whole-word contraction table.
    if let Some((_, expansion)) = CONTRACTIONS.iter().find(|(k, _)| *k == word) {
        return expansion.split(' ').map(str::to_string).collect();
    }
    // Contraction suffixes ('ll / 've / 're / 'm), then possessive 's.
    // Expansion order: [expansion words..., stem] — the stem lands where the
    // word was, the auxiliary words go in ahead of it.
    let mut word = word.to_string();
    if let Some((suffix, expansion)) = CONTRACTION_SUFFIXES
        .iter()
        .find(|(s, _)| word.ends_with(s) && word.len() > s.len())
    {
        let stem = word[..word.len() - suffix.len()].to_string();
        return expansion
            .split_whitespace()
            .map(str::to_string)
            .chain(std::iter::once(stem))
            .collect();
    }
    if word.ends_with("'s") && word.len() > 2 {
        word.truncate(word.len() - 2);
    }
    // Hyphen split: alphanumeric on both sides of every hyphen.
    let mut out: Vec<String> = if word.contains('-')
        && word
            .split('-')
            .all(|p| !p.is_empty() && p.chars().any(|c| c.is_alphanumeric()))
    {
        word.split('-').map(str::to_string).collect()
    } else {
        vec![word]
    };
    // British→American table on each resulting word.
    for w in out.iter_mut() {
        if let Some((_, american)) = BRITISH_AMERICAN.iter().find(|(k, _)| k == w) {
            *w = american.to_string();
        }
    }
    out
}

/// Letter-run split: insert boundaries at lower→upper transitions
/// (`iPhone` → `i Phone`) and between an upper-run and an upper+lower pair
/// (`NASDAQComposite` → `NASDAQ Composite`). Digits keep their runs.
fn letter_run_split(word: &str) -> Vec<String> {
    let cs: Vec<char> = word.chars().collect();
    if cs.len() < 2 || !cs.iter().all(|c| c.is_alphanumeric()) {
        return vec![word.to_string()];
    }
    let mut out: Vec<String> = Vec::with_capacity(2);
    let mut start = 0usize;
    for i in 1..cs.len() {
        let boundary = cs[i - 1].is_lowercase() && cs[i].is_uppercase()
            || (cs[i - 1].is_uppercase()
                && cs[i].is_uppercase()
                && cs.get(i + 1).is_some_and(|c| c.is_lowercase()));
        if boundary {
            out.push(cs[start..i].iter().collect());
            start = i;
        }
    }
    out.push(cs[start..].iter().collect());
    out.shrink_to_fit();
    out
}

/// The N0–N5 normalization ladder over text → word sequence.
#[derive(Debug, Clone, Copy)]
pub struct TextNormalizer {
    level: NormLevel,
}

impl Default for TextNormalizer {
    fn default() -> Self {
        Self::new(NormLevel::N5)
    }
}

impl TextNormalizer {
    pub fn new(level: NormLevel) -> Self {
        Self { level }
    }

    pub fn level(&self) -> NormLevel {
        self.level
    }

    /// Normalize `text` into the word sequence at this level.
    pub fn normalize_into(&self, text: &str, out: &mut Vec<String>) {
        out.clear();
        if self.level == NormLevel::N0 {
            out.extend(text.split_whitespace().map(str::to_string));
            return;
        }
        let surface = surface_pre(text);
        // Punctuation split: word chars stay glued; every maximal non-word
        // run becomes its own standalone token (N5 removes these).
        let mut word = String::with_capacity(16);
        for c in surface.chars() {
            if is_word_char(c) {
                word.push(c);
            } else if c.is_whitespace() {
                if !word.is_empty() {
                    self.emit_word(&word, out);
                    word.clear();
                }
            } else {
                // Punctuation: emit the pending word, then the punct token.
                if !word.is_empty() {
                    self.emit_word(&word, out);
                    word.clear();
                }
                let punct: String = c.to_string();
                self.emit_word(&punct, out);
            }
        }
        if !word.is_empty() {
            self.emit_word(&word, out);
        }
        if self.level >= NormLevel::N4 {
            out.retain(|w| !STOPWORDS_REMOVING_KEEPS_NO_NOT.contains(&w.as_str()));
        }
        if self.level >= NormLevel::N5 {
            out.retain(|w| !is_punct_token(w));
        }
    }

    /// Emit one N1 word: the caps-run split (on the CASED word — the
    /// paper's N2 rule is unreachable post-casefold, and its true site is
    /// inside tokenization where case still exists), casefold, then the
    /// level's remaining stages. N2/N3 may expand one word into several.
    fn emit_word(&self, word: &str, out: &mut Vec<String>) {
        // Trim word-edge apostrophes/hyphens (quote-leftovers like 'hello').
        let trimmed = word.trim_matches(|c| c == '\'' || c == '-');
        if trimmed.is_empty() {
            if self.level < NormLevel::N5 {
                // A pure-joiner token still surfaces as punctuation.
                out.push(word.to_string());
            }
            return;
        }
        for piece in letter_run_split(trimmed) {
            self.emit_lowered_word(&casefold(&piece), out);
        }
    }

    /// The post-casefold half of [`Self::emit_word`] (N2 lexical rules →
    /// N3 stemming).
    fn emit_lowered_word(&self, lowered: &str, out: &mut Vec<String>) {
        if self.level == NormLevel::N1 {
            out.push(lowered.to_string());
            return;
        }
        for w in lexical_rules(lowered) {
            if self.level >= NormLevel::N3 {
                out.push(stem(&w));
            } else {
                out.push(w);
            }
        }
    }

    pub fn normalize(&self, text: &str) -> Vec<String> {
        let mut out = Vec::with_capacity(text.len() / 5 + 1);
        self.normalize_into(text, &mut out);
        out
    }

    /// The term list of ONE surface word at this level — the census's
    /// variant-relation key (called at N5 there: canonical terms). A word
    /// may map to several terms (`don't` → `do`, `not`), one (`running` →
    /// `run`), or none (pure punctuation at N5).
    pub fn terms_of_word(&self, word: &str) -> Vec<String> {
        let mut out = Vec::with_capacity(2);
        self.normalize_into(word, &mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn n0_is_raw_whitespace_split() {
        let n = TextNormalizer::new(NormLevel::N0);
        assert_eq!(
            n.normalize("The Dog  ran-fast!"),
            ["The", "Dog", "ran-fast!"]
        );
    }

    #[test]
    fn n1_casefold_fullwidth_and_accents() {
        let n = TextNormalizer::new(NormLevel::N1);
        // NFKC: fullwidth → ASCII; accent strip: café → cafe; casefold.
        assert_eq!(n.normalize("Ｃafé"), ["cafe"]);
        assert_eq!(n.normalize("CAFÉ"), ["cafe"]);
        // Quote/dash unification: curly quotes → ', em dash → -.
        assert_eq!(n.normalize("don’t"), ["don't"]);
        assert_eq!(n.normalize("a–b"), ["a-b"]);
        // Punctuation split: punct becomes its own token, apostrophe kept.
        assert_eq!(n.normalize("hello, world."), ["hello", ",", "world", "."]);
    }

    #[test]
    fn n1_decomposed_accent_matches_composed() {
        let n = TextNormalizer::new(NormLevel::N1);
        let composed = "café";
        let decomposed = "cafe\u{0301}";
        assert_eq!(n.normalize(composed), n.normalize(decomposed));
        assert_eq!(n.normalize(composed), ["cafe"]);
    }

    #[test]
    fn n2_contractions_and_possessives() {
        let n = TextNormalizer::new(NormLevel::N2);
        assert_eq!(n.normalize("don't run"), ["do", "not", "run"]);
        assert_eq!(n.normalize("we'll go"), ["will", "we", "go"]);
        assert_eq!(n.normalize("the dog's bone"), ["the", "dog", "bone"]);
        assert_eq!(n.normalize("I'm in"), ["am", "i", "in"]);
    }

    #[test]
    fn n2_hyphen_letterrun_british() {
        let n = TextNormalizer::new(NormLevel::N2);
        assert_eq!(
            n.normalize("state-of-the-art"),
            ["state", "of", "the", "art"]
        );
        // The caps-run split fires on the cased word (its only reachable
        // site — post-casefold it would be vacuous).
        assert_eq!(n.normalize("NASDAQComposite"), ["nasdaq", "composite"]);
        assert_eq!(n.normalize("colour"), ["color"]);
    }

    #[test]
    fn n3_stems_inflection() {
        let n = TextNormalizer::new(NormLevel::N3);
        assert_eq!(n.normalize("running"), ["run"]);
        assert_eq!(n.normalize("runs"), ["run"]);
        // Regular-suffix variants collapse (Porter2 is rule-based —
        // irregulars like ran stay unstemmed by design).
        assert_eq!(n.normalize("indexed"), n.normalize("indexing"));
    }

    #[test]
    fn n4_removes_stopwords_keeps_no_not() {
        let n = TextNormalizer::new(NormLevel::N4);
        let out = n.normalize("the dog is not a cat");
        assert_eq!(out, ["dog", "not", "cat"]);
        // The negation pins: kept at every removal posture.
        assert_eq!(n.normalize("no"), ["no"]);
        assert_eq!(n.normalize("not"), ["not"]);
    }

    #[test]
    fn stopword_sets_are_consistent() {
        // The removal set is exactly the 33-word Lucene set minus no/not.
        for w in STOPWORDS_REMOVING_KEEPS_NO_NOT {
            assert!(LUCENE_ENGLISH_33_WITH_NO_NOT.contains(&w));
            assert_ne!(w, "no");
            assert_ne!(w, "not");
        }
        let removed = LUCENE_ENGLISH_33_WITH_NO_NOT
            .iter()
            .filter(|w| !STOPWORDS_REMOVING_KEEPS_NO_NOT.contains(w))
            .count();
        assert_eq!(removed, 2);
    }

    #[test]
    fn n5_drops_punctuation() {
        let n = TextNormalizer::new(NormLevel::N5);
        assert_eq!(n.normalize("hello, world."), ["hello", "world"]);
        assert_eq!(n.normalize("fast."), ["fast"]);
    }

    #[test]
    fn ladder_additivity_level_order() {
        // Each level strictly refines the previous (variant collapse
        // monotone: N3 output ⊆ N2-output-stemmed shape).
        let text = "The Dogs ran-fast, don't they?";
        let n2 = TextNormalizer::new(NormLevel::N2).normalize(text);
        let n3 = TextNormalizer::new(NormLevel::N3).normalize(text);
        assert_eq!(n2.len(), n3.len());
        // N3 stems each N2 word (same count, stemmed forms).
        for (a, b) in n2.iter().zip(n3.iter()) {
            assert_eq!(crate::snowball_english::stem(a), *b);
        }
    }

    #[test]
    fn normalization_is_deterministic() {
        let n = TextNormalizer::new(NormLevel::N5);
        let a = n.normalize("Ｃafé Running state-of-the-art");
        let b = n.normalize("Ｃafé Running state-of-the-art");
        assert_eq!(a, b);
    }
}
