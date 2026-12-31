//! Issue 1397 T0 — the reader-share grid gates. The tokenizer here is a
//! BYTE closure (token count = byte count, token index = char index) —
//! the gates pin the BUILDER and the span-derivation LOGIC; the real
//! tokenizer's decoded-content verification rides the freeze run (the
//! bin, which owns the tokenizer) and is recorded in the frozen corpus.

use riir_infer_core::kv_token_class::{
    READER_SHARE_LENGTH_SLACK, READER_SHARE_MULTI_KEY_COUNTS, READER_SHARE_TRIALS_PER_BAND,
    ReaderShareTask, build_reader_share_grid, reader_share_token_spans,
};

/// The byte tokenizer: deterministic, char-boundary trivial (every byte
/// is a token, and every ASCII char is one byte — the corpus text is
/// ASCII by construction: the templates, the digits and the filler
/// chunks from the recipe are ASCII).
fn byte_encode(s: &str) -> Vec<usize> {
    s.bytes().map(|b| b as usize).collect()
}

const RECIPE: &str = "The weather today is calm and the road home was quiet and the fields stretched to the horizon. \
A second filler line carrying its own words so the pool has more than one chunk to pick from this morning. \
The third chunk keeps the smoke tests honest and the grid deterministic across rebuilds and machines.";

fn grid(target: usize) -> Vec<riir_infer_core::kv_token_class::ReaderShareTrial> {
    build_reader_share_grid(RECIPE, &byte_encode, target).expect("grid builds")
}

#[test]
fn grid_is_deterministic_and_counts_its_trials() {
    let a = grid(1024);
    let b = grid(1024);
    assert_eq!(a, b, "the same seed rebuilds the same bytes");
    // 2 tasks × 3 bands × 7 trials.
    assert_eq!(a.len(), 2 * 3 * READER_SHARE_TRIALS_PER_BAND);
    for (i, t) in a.iter().enumerate() {
        let want_task = if i < 3 * READER_SHARE_TRIALS_PER_BAND {
            ReaderShareTask::SingleKey
        } else {
            ReaderShareTask::MultiKey
        };
        assert_eq!(t.task, want_task, "trial {i} task order");
        assert_eq!(t.band, (i / READER_SHARE_TRIALS_PER_BAND) % 3);
        if want_task == ReaderShareTask::SingleKey {
            assert_eq!(t.key_count, 1);
        }
    }
}

#[test]
fn multi_key_counts_cycle_and_keys_stay_distinct() {
    let g = grid(1024);
    let multi: Vec<_> = g.iter().skip(3 * READER_SHARE_TRIALS_PER_BAND).collect();
    for (i, t) in multi.iter().enumerate() {
        // The count cycle is per band (ti 0..7 inside each band), so
        // each band carries counts [2, 3, 4, 6, 2, 3, 4].
        let ti = i % READER_SHARE_TRIALS_PER_BAND;
        assert_eq!(
            t.key_count,
            READER_SHARE_MULTI_KEY_COUNTS[ti % READER_SHARE_MULTI_KEY_COUNTS.len()],
            "trial {i} key count cycle"
        );
        // The queried key name appears exactly once (the other needles
        // carry distinct words, the gold digits are unique within the
        // trial).
        let needle_text = &t.text[t.needle_char_span.0..t.needle_char_span.1];
        let word = &t.text[t.query_char_span.0..t.query_char_span.1];
        assert!(needle_text.contains(word));
        assert_eq!(
            t.text
                .matches(&format!("special magic number for {word}?"))
                .count(),
            1,
            "the question names the queried key exactly once"
        );
        assert_eq!(
            t.text.matches(&t.gold).count(),
            1,
            "the gold digits appear exactly once"
        );
    }
}

#[test]
fn spans_carry_their_content_and_sit_on_char_boundaries() {
    let g = grid(1024);
    for t in &g {
        let (ns, ne) = t.needle_char_span;
        let (gs, ge) = t.gold_char_span;
        let (qs, qe) = t.query_char_span;
        for (a, b) in [(ns, ne), (gs, ge), (qs, qe)] {
            assert!(t.text.is_char_boundary(a));
            assert!(t.text.is_char_boundary(b));
            assert!(a < b);
        }
        let needle = &t.text[ns..ne];
        assert!(needle.starts_with("One of the special magic numbers for "));
        assert!(needle.ends_with('.'));
        assert_eq!(&t.text[gs..ge], t.gold);
        assert!(ns <= gs && ge <= ne, "gold inside the needle");
        // The token spans derive twice, identically.
        let s1 = reader_share_token_spans(t, &byte_encode).expect("token spans");
        let s2 = reader_share_token_spans(t, &byte_encode).expect("token spans");
        assert_eq!(s1, s2);
        assert!(s1.needle.0 <= s1.gold.0 && s1.gold.1 <= s1.needle.1);
        // The byte tokenizer makes token spans byte spans: the token
        // span covers the char span (start may walk back over one
        // space; end matches).
        assert!(s1.needle.1 == ne, "byte-token end == char end");
        assert!(s1.needle.0 == ns || s1.needle.0 + 1 == ns);
    }
}

#[test]
fn bands_walk_the_needle_forward() {
    let g = grid(1024);
    for task in [ReaderShareTask::SingleKey, ReaderShareTask::MultiKey] {
        let mean_start: Vec<f64> = (0..3usize)
            .map(|b| {
                let sel: Vec<_> = g.iter().filter(|t| t.task == task && t.band == b).collect();
                assert_eq!(sel.len(), READER_SHARE_TRIALS_PER_BAND, "band {b} count");
                sel.iter().map(|t| t.needle_char_span.0 as f64).sum::<f64>() / sel.len() as f64
            })
            .collect();
        assert!(
            mean_start[0] < mean_start[1] && mean_start[1] < mean_start[2],
            "{:?} band depth ordering: {mean_start:?}",
            task.name()
        );
    }
}

#[test]
fn trials_land_at_the_target_length() {
    for target in [1024usize, 2048] {
        for t in grid(target) {
            let ptoks = byte_encode(&t.text).len();
            assert!(
                ptoks <= target,
                "trial text {ptoks} tokens over the target {target}"
            );
            assert!(
                ptoks + READER_SHARE_LENGTH_SLACK >= target,
                "trial text {ptoks} tokens more than the slack below {target}"
            );
        }
    }
}

#[test]
fn builder_refuses_a_degenerate_target() {
    assert!(build_reader_share_grid(RECIPE, &byte_encode, 128).is_err());
}
