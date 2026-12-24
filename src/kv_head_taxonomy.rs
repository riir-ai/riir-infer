//! Issue 1356 T5 — the per-head role taxonomy (the sink/record/matcher
//! census). `kv_read_census.rs` grew past the 3200-line cap on the T4
//! landing, so T5 lives beside it under the SAME `kv_read_census` feature.
//!
//! Per full-attention layer and head, over one capture corpus:
//! - **previous-token mass** — mean attention mass on the immediately
//!   preceding position (the "record" axis);
//! - **first-token mass** — mean attention mass on position 0 (the
//!   "sink" axis; query 0 is excluded — its row is trivially p(0)=1);
//! - **induction lift** — pooled attention mass on the earlier
//!   continuations of the current bigram divided by the pooled
//!   uniform-causal baseline `1/(t+1)` (the "matcher" axis; the
//!   Olsson-style induction definition, strictly earlier occurrences
//!   only). The known-answer corpus is a seeded repeated-random token
//!   block (`induction_corpus`), where every second-half query is
//!   eligible and trained checkpoints read lifts far above 1.
//!
//! Output: the per-head table + the per-layer roster (sink = argmax
//! first-token mass, record = argmax previous-token mass, matcher =
//! lift ≥ [`MATCHER_LIFT_BAR`]) — the head-grain targeting map that
//! extends `readout_screen` from neurons to heads. The T1
//! `attn_prob_row` reader is the whole substrate: no new forward
//! machinery; the rows materialize on demand and nothing caches the
//! O(N²·H) map.
//!
//! Controls (the lane's law — the instrument is indicted, never the
//! checkpoint): the T1 identity gate runs first on the primary corpus;
//! per-row mass conservation is tracked (max |Σp − 1|); the lift
//! arithmetic carries a fixture-exact known answer in the module tests +
//! the bin `--self-test`; the taxonomy re-run over the same capture must
//! reproduce its payload bit-identically; an induction corpus with zero
//! eligible queries refuses loud (a known-answer corpus cannot be
//! degenerate). The real-model lift ≥ 100 row is a DISCLOSED SHAPE, not
//! a refusal (falsifier 1: the census reports whatever it measures).

use std::collections::HashMap;

use crate::kv_read_census::ReadCensus;
use crate::quant::kvq_harness::SplitMix64;

/// The canonical T5 artifact magic (KVREAD5 — version-refusing readers,
/// the KVREAD1 class).
pub const KVREAD5_MAGIC: &str = "kvread5";

/// The matcher roster bar: pooled induction lift ≥ 2.0 — the head reads
/// bigram continuations at twice the uniform-causal rate. Regime data,
/// disclosed in the payload beside the raw per-head table so any
/// downstream cut re-derives its own.
pub const MATCHER_LIFT_BAR: f64 = 2.0;

/// The induction known-answer expectation on the repeated-random corpus
/// (the issue's "lifts 100+ there") — a DISCLOSED SHAPE row, never a
/// refusal (falsifier 1).
pub const INDUCTION_KNOWN_ANSWER_BAR: f64 = 100.0;

/// Seed for [`induction_corpus`] — pinned so the corpus is
/// byte-reproducible across boxes (the global-RNG law: every draw
/// carries its pin).
pub const INDUCTION_CORPUS_SEED: u64 = 0x1356_0000_0005;

/// The bigram → earlier-continuation index over the scored window.
/// `targets(t)` returns the positions `j+1 < t` with
/// `tokens[j] == tokens[t-1] && tokens[j+1] == tokens[t]`, ascending —
/// the earlier occurrences a matcher head would attend to.
pub struct BigramIndex {
    map: HashMap<(usize, usize), Vec<u32>>,
    n: usize,
}

impl BigramIndex {
    /// Build over the first `n` tokens. Refuses when fewer than `n`
    /// tokens are given (a torn window must not read silently short).
    pub fn build(tokens: &[usize], n: usize) -> Result<Self, String> {
        if tokens.len() < n || n < 2 {
            return Err(format!(
                "bigram index needs {n} tokens (n >= 2), got {}",
                tokens.len()
            ));
        }
        let mut map: HashMap<(usize, usize), Vec<u32>> = HashMap::new();
        // j+1 pushed ascending by construction (j ascending).
        for j in 0..n - 1 {
            map.entry((tokens[j], tokens[j + 1]))
                .or_default()
                .push((j + 1) as u32);
        }
        Ok(Self { map, n })
    }

    /// The eligible earlier-continuation positions for query `t`
    /// (strictly below `t`, ascending). Empty when the bigram never
    /// repeated earlier.
    pub fn targets(&self, t: usize, tokens: &[usize]) -> &[u32] {
        if t == 0 || t >= self.n {
            return &[];
        }
        let key = (tokens[t - 1], tokens[t]);
        match self.map.get(&key) {
            Some(v) => {
                let cut = v.partition_point(|&p| (p as usize) < t);
                &v[..cut]
            }
            None => &[],
        }
    }
}

/// One head's taxonomy row over one capture corpus.
#[derive(Debug, Clone, PartialEq)]
pub struct HeadRow {
    /// The model layer index of the full-attention slot.
    pub layer: usize,
    pub head: usize,
    /// Mean mass on position `t-1` over queries `1..n`.
    pub prev_mass: f64,
    /// Mean mass on position 0 over the same queries.
    pub first_mass: f64,
    /// Pooled induction mass over eligible queries.
    pub induction_mass: f64,
    /// Pooled uniform-causal baseline `Σ 1/(t+1)` over the same queries.
    pub induction_baseline: f64,
    /// Eligible (bigram-repeated) query count.
    pub eligible_queries: usize,
}

impl HeadRow {
    /// Pooled lift = mass / baseline. `None` when no query was eligible
    /// (a typed absence, never a fabricated zero).
    #[must_use]
    pub fn induction_lift(&self) -> Option<f64> {
        if self.eligible_queries == 0 {
            return None;
        }
        Some(self.induction_mass / self.induction_baseline)
    }

    #[must_use]
    pub fn is_matcher(&self) -> bool {
        self.induction_lift().is_some_and(|l| l >= MATCHER_LIFT_BAR)
    }
}

/// Aggregate one head's taxonomy over per-query probability rows
/// supplied by `prob_row` (row `t` has `t+1` entries; the closure owns
/// its scratch). The pure seam both the [`ReadCensus`] driver and the
/// fixture known-answer tests drive. Folds ascend `t`; within a query,
/// the mass fold ascends position. `max_dev` accumulates the worst
/// |Σp − 1| seen (the mass-conservation census).
pub fn head_row_over_queries(
    layer: usize,
    head: usize,
    n_positions: usize,
    tokens: &[usize],
    bigram: &BigramIndex,
    mut prob_row: impl FnMut(usize, &mut Vec<f64>) -> Result<(), String>,
    max_dev: &mut f64,
) -> Result<HeadRow, String> {
    if n_positions < 2 {
        return Err(format!("taxonomy window {n_positions} < 2"));
    }
    if tokens.len() < n_positions {
        return Err(format!(
            "taxonomy needs {n_positions} tokens, got {}",
            tokens.len()
        ));
    }
    let queries = n_positions - 1; // t in 1..n_positions
    let mut row = HeadRow {
        layer,
        head,
        prev_mass: 0.0,
        first_mass: 0.0,
        induction_mass: 0.0,
        induction_baseline: 0.0,
        eligible_queries: 0,
    };
    let mut probs = Vec::new();
    for t in 1..n_positions {
        prob_row(t, &mut probs)?;
        if probs.len() != t + 1 {
            return Err(format!(
                "prob row at query {t} holds {} entries, want {}",
                probs.len(),
                t + 1
            ));
        }
        let sum: f64 = probs.iter().sum();
        let dev = (sum - 1.0).abs();
        if dev > *max_dev {
            *max_dev = dev;
        }
        // Ascending-t fold; positions ascend within the row slices.
        row.prev_mass += probs[t - 1];
        row.first_mass += probs[0];
        let targets = bigram.targets(t, tokens);
        if !targets.is_empty() {
            row.eligible_queries += 1;
            for &p in targets {
                let p = p as usize;
                if p > t {
                    return Err(format!(
                        "bigram target {p} above query {t} — index corruption"
                    ));
                }
                row.induction_mass += probs[p];
            }
            row.induction_baseline += 1.0 / (t + 1) as f64;
        }
    }
    row.prev_mass /= queries as f64;
    row.first_mass /= queries as f64;
    Ok(row)
}

/// The per-layer roster: the sink head (argmax first-token mass), the
/// record head (argmax previous-token mass), and the matcher heads
/// (lift ≥ [`MATCHER_LIFT_BAR`], ascending). Argmax ties resolve to the
/// lowest head id (the pinned strict tie rule).
#[derive(Debug, Clone, PartialEq)]
pub struct LayerRoster {
    pub layer: usize,
    pub sink_head: usize,
    pub sink_first_mass: f64,
    pub record_head: usize,
    pub record_prev_mass: f64,
    pub matchers: Vec<usize>,
}

/// Derive one layer's roster from its per-head rows (the caller's slice
/// must be that layer's rows in ascending head order).
#[must_use]
pub fn derive_roster(rows: &[HeadRow]) -> Option<LayerRoster> {
    let first = rows.first()?;
    let layer = first.layer;
    let mut sink_head = 0usize;
    let mut sink_first_mass = f64::NEG_INFINITY;
    let mut record_head = 0usize;
    let mut record_prev_mass = f64::NEG_INFINITY;
    for r in rows {
        if r.layer != layer {
            return None; // mixed rows refuse by typed absence
        }
        // Strict > keeps the LOWEST head on ties.
        if r.first_mass > sink_first_mass {
            sink_first_mass = r.first_mass;
            sink_head = r.head;
        }
        if r.prev_mass > record_prev_mass {
            record_prev_mass = r.prev_mass;
            record_head = r.head;
        }
    }
    let matchers = rows
        .iter()
        .filter(|r| r.is_matcher())
        .map(|r| r.head)
        .collect();
    Some(LayerRoster {
        layer,
        sink_head,
        sink_first_mass,
        record_head,
        record_prev_mass,
        matchers,
    })
}

/// One corpus's full taxonomy.
#[derive(Debug, Clone, PartialEq)]
pub struct HeadTaxonomy {
    /// `text` | `induction` — the corpus kind (deterministic label; a
    /// path is a box-local fact and never rides the payload).
    pub corpus_kind: &'static str,
    pub n_positions: usize,
    pub rows: Vec<HeadRow>,
    pub rosters: Vec<LayerRoster>,
    /// Worst |Σp − 1| over every row read (mass conservation).
    pub mass_max_dev: f64,
}

impl HeadTaxonomy {
    /// The taxonomy over a [`ReadCensus`] capture + the corpus's token
    /// ids. Reads every FA slot × head × query probability row on demand
    /// (the T1 reader); nothing caches the O(N²·H) map.
    pub fn over(
        read: &ReadCensus,
        tokens: &[usize],
        corpus_kind: &'static str,
    ) -> Result<Self, String> {
        let n = read.n_positions;
        let bigram = BigramIndex::build(tokens, n)?;
        let mut rows = Vec::with_capacity(read.attn_layers.len() * read.n_head);
        let mut max_dev = 0.0f64;
        for (slot, &layer) in read.attn_layers.iter().enumerate() {
            for head in 0..read.n_head {
                let mut scores = Vec::new();
                let row = head_row_over_queries(
                    layer,
                    head,
                    n,
                    tokens,
                    &bigram,
                    |q, dst| read.attn_prob_row(slot, head, q, &mut scores, dst),
                    &mut max_dev,
                )?;
                rows.push(row);
            }
        }
        let rosters = layer_rosters(&rows);
        Ok(Self {
            corpus_kind,
            n_positions: n,
            rows,
            rosters,
            mass_max_dev: max_dev,
        })
    }

    /// The largest induction lift on any head (`None` when no head had
    /// eligible queries anywhere).
    #[must_use]
    pub fn max_lift(&self) -> Option<f64> {
        self.rows
            .iter()
            .filter_map(|r| r.induction_lift())
            .fold(None, |acc: Option<f64>, l| {
                Some(match acc {
                    Some(m) if m >= l => m,
                    _ => l,
                })
            })
    }
}

/// Rosters per distinct layer, layer-ascending (rows must be
/// layer-ascending with heads ascending within a layer — the
/// [`HeadTaxonomy::over`] shape).
#[must_use]
pub fn layer_rosters(rows: &[HeadRow]) -> Vec<LayerRoster> {
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < rows.len() {
        let layer = rows[start].layer;
        let mut end = start + 1;
        while end < rows.len() && rows[end].layer == layer {
            end += 1;
        }
        if let Some(r) = derive_roster(&rows[start..end]) {
            out.push(r);
        }
        start = end;
    }
    out
}

/// The seeded repeated-random known-answer corpus: a block of
/// `need.div_ceil(2)` uniform ids repeated twice, truncated to `need` —
/// every second-half query then has its bigram strictly earlier. Ids
/// draw from a special-safe range (`[1024, vocab−1024)` when the
/// vocabulary is large enough for the guard, else the full range for
/// tiny fixtures) via the pinned [`INDUCTION_CORPUS_SEED`] SplitMix64
/// stream — byte-reproducible across boxes.
#[must_use]
pub fn induction_corpus(n_positions: usize, vocab_size: usize) -> Vec<usize> {
    let need = n_positions + 1;
    let block = need.div_ceil(2);
    let lo = if vocab_size >= 4096 { 1024 } else { 0 };
    let span = vocab_size.saturating_sub(lo).max(1);
    let mut rng = SplitMix64(INDUCTION_CORPUS_SEED);
    let first: Vec<usize> = (0..block)
        .map(|_| lo + (rng.next_u64() % span as u64) as usize)
        .collect();
    let mut v = Vec::with_capacity(need);
    v.extend_from_slice(&first);
    v.extend_from_slice(&first);
    v.truncate(need);
    v
}

/// The T5 cell report: the text-corpus roster + the induction known-
/// answer roster + the controls. One KVREAD5 payload, one digest.
#[derive(Debug, Clone, PartialEq)]
pub struct TaxonomyPairReport {
    pub text: HeadTaxonomy,
    pub induction: HeadTaxonomy,
    /// Max induction-corpus lift ≥ [`INDUCTION_KNOWN_ANSWER_BAR`] — the
    /// issue's "lifts 100+ there" expectation, a disclosed shape (never
    /// a refusal).
    pub known_answer_ok: bool,
    /// The taxonomy re-run over the same captures reproduced the
    /// payload bit-identically.
    pub determinism_ok: bool,
}

impl TaxonomyPairReport {
    /// The ×2 determinism control: re-run both taxonomies over the same
    /// captures and compare bytes.
    pub fn check_determinism(
        text_read: &ReadCensus,
        text_tokens: &[usize],
        ind_read: &ReadCensus,
        ind_tokens: &[usize],
    ) -> Result<bool, String> {
        let t1 = HeadTaxonomy::over(text_read, text_tokens, "text")?;
        let i1 = HeadTaxonomy::over(ind_read, ind_tokens, "induction")?;
        let a = pair_payload_parts(&t1, &i1);
        let t2 = HeadTaxonomy::over(text_read, text_tokens, "text")?;
        let i2 = HeadTaxonomy::over(ind_read, ind_tokens, "induction")?;
        let b = pair_payload_parts(&t2, &i2);
        Ok(a == b)
    }
}

/// The shared payload body (rows + rosters + summary), so the determinism
/// control compares exactly what ships.
fn pair_payload_parts(text: &HeadTaxonomy, induction: &HeadTaxonomy) -> String {
    let mut s = String::with_capacity(4096);
    for (tag, t) in [("text", text), ("induction", induction)] {
        for row in &t.rows {
            let lift = match row.induction_lift() {
                Some(l) => format!("{l:.9}"),
                None => "NA".to_string(),
            };
            s.push_str(&format!(
                "{tag}_head layer={} head={} prev={:.9} first={:.9} ind={:.9} base={:.9} lift={lift} elig={}\n",
                row.layer,
                row.head,
                row.prev_mass,
                row.first_mass,
                row.induction_mass,
                row.induction_baseline,
                row.eligible_queries,
            ));
        }
        for r in &t.rosters {
            let matchers = if r.matchers.is_empty() {
                "none".to_string()
            } else {
                r.matchers
                    .iter()
                    .map(|h| h.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            };
            s.push_str(&format!(
                "{tag}_roster layer={} sink={}:{:.9} record={}:{:.9} matchers={matchers}\n",
                r.layer, r.sink_head, r.sink_first_mass, r.record_head, r.record_prev_mass,
            ));
        }
    }
    let ind_max = induction
        .max_lift()
        .map(|l| format!("{l:.9}"))
        .unwrap_or_else(|| "NA".to_string());
    s.push_str(&format!(
        "summary text_matchers={} ind_matchers={} ind_max_lift={ind_max}\n",
        text.rows.iter().filter(|r| r.is_matcher()).count(),
        induction.rows.iter().filter(|r| r.is_matcher()).count(),
    ));
    s
}

/// The canonical KVREAD5 payload — fixed precision, deterministic byte
/// layout; a re-run over the same checkpoint + corpora + window must
/// reproduce it byte-for-byte.
#[must_use]
pub fn taxonomy_canonical_payload(r: &TaxonomyPairReport) -> String {
    let mut s = String::with_capacity(8192);
    s.push_str(&format!(
        "{} n={} bar={:.9}\n",
        KVREAD5_MAGIC, r.text.n_positions, MATCHER_LIFT_BAR,
    ));
    s.push_str(&pair_payload_parts(&r.text, &r.induction));
    s.push_str(&format!(
        "controls mass_dev={:.3e} known_answer={} determinism={}\n",
        r.text.mass_max_dev.max(r.induction.mass_max_dev),
        if r.known_answer_ok {
            "PASS"
        } else {
            "below-bar"
        },
        if r.determinism_ok { "PASS" } else { "FAIL" },
    ));
    s
}

/// The BLAKE3 pin over the canonical KVREAD5 payload.
#[must_use]
pub fn taxonomy_report_digest(r: &TaxonomyPairReport) -> [u8; 32] {
    *blake3::hash(taxonomy_canonical_payload(r).as_bytes()).as_bytes()
}

#[cfg(all(test, feature = "kv_read_census"))]
mod tests {
    use super::*;

    const SCALE: f32 = 10.0;

    /// A fixture prob-row source over hand-built keys: `keys_for[pos]`
    /// is the head_dim-wide key; the query's own q vector is
    /// `q_for[t]`. kv_dim == head_dim (dense single-head synth).
    fn fixture_rows<'a>(
        q_for: &'a [Vec<f32>],
        keys_for: &'a [Vec<f32>],
    ) -> impl FnMut(usize, &mut Vec<f64>) -> Result<(), String> + 'a {
        move |t: usize, dst: &mut Vec<f64>| {
            let hd = q_for[t].len();
            let mut keys = Vec::new();
            for k in keys_for.iter().take(t + 1) {
                keys.extend_from_slice(k);
            }
            let mut scores = Vec::new();
            crate::kv_read_census::attn_prob_row_from_rows(
                &q_for[t],
                &keys,
                t,
                hd,
                0,
                hd,
                SCALE,
                &mut scores,
                dst,
            )
        }
    }

    // ── the known-answer lift ──────────────────────────────────────────

    /// The known-answer fixture: scores are hand-placed so every
    /// softmax value is analytic. Keys (hd=1, SCALE=10, q_t = +1):
    /// pos 0 key 0 → score 0 (weight e^0 = 1); positions 1–3 key
    /// ln(3)/10 → score ln 3 (weight ≈ 3); positions 4–7 key −100 →
    /// score −1000, whose exp UNDERFLOWS to exactly 0.0 in f64. So for
    /// a query t with the high positions 1..=3 in range: p(0) =
    /// 1/(1+3·m) and each high position reads 3/(1+3·m), m = min(t, 3)
    /// — every number below hand-derived.
    #[test]
    fn known_answer_lift_is_exact_on_a_constructed_matcher() {
        let n = 8usize;
        let tokens: Vec<usize> = vec![1, 2, 3, 4, 1, 2, 3, 4, 1];
        let bigram = BigramIndex::build(&tokens, n).expect("index");
        let ln3 = 3.0f64.ln() as f32 / 10.0;
        let q_for: Vec<Vec<f32>> = (0..n).map(|_| vec![1.0f32]).collect();
        let keys_for: Vec<Vec<f32>> = (0..n)
            .map(|pos| {
                vec![match pos {
                    0 => 0.0f32,
                    1..=3 => ln3,
                    _ => -100.0, // score = 10 · 1 · (−100) = −1000 → exp 0.0
                }]
            })
            .collect();
        let mut max_dev = 0.0f64;
        let row = head_row_over_queries(
            3,
            0,
            n,
            &tokens,
            &bigram,
            fixture_rows(&q_for, &keys_for),
            &mut max_dev,
        )
        .expect("row folds");
        assert!(max_dev < 1e-9, "mass dev {max_dev}");

        // Eligible queries: t = 5,6,7 (targets {1},{2},{3} — the
        // strictly-earlier test pins the index's exact vectors).
        assert_eq!(row.eligible_queries, 3);
        // Pooled induction mass = 3 · 3/(1+9) = 0.9 (m = 3 high
        // positions in range at every eligible query); baseline =
        // 1/6+1/7+1/8. Lift > bar.
        //
        // Tolerance note: the analytic values assume the EXACT score
        // ln 3, but the fixture's f32 key stores ln(3.0) rounded (a
        // ~6e-8 relative score error), which propagates ~2e-7 into the
        // softmax weights. The AGGREGATION arithmetic under test is
        // f64-exact; 1e-6 is the softmax-quantization floor here.
        const TOL: f64 = 1e-6;
        let want_mass = 3.0 * (3.0 / 10.0);
        let want_base = 1.0 / 6.0 + 1.0 / 7.0 + 1.0 / 8.0;
        let lift = row.induction_lift().expect("eligible");
        assert!(
            (row.induction_mass - want_mass).abs() < TOL,
            "induction mass {} != analytic {want_mass}",
            row.induction_mass
        );
        assert!((row.induction_baseline - want_base).abs() < 1e-12);
        assert!((lift - want_mass / want_base).abs() < TOL);
        assert!(
            lift > MATCHER_LIFT_BAR,
            "fixture lift {lift} must clear the bar"
        );
        assert!(row.is_matcher());

        // first_mass = mean of p(0) over t=1..7 with m = min(t,3) high
        // positions in range: t=1 → 1/4; t=2 → 1/7; t=3..7 → 1/10.
        let want_first = (1.0 / 4.0 + 1.0 / 7.0 + 5.0 * (1.0 / 10.0)) / 7.0;
        assert!((row.first_mass - want_first).abs() < TOL);
        // prev_mass = mean of p(t−1): t=1 → p0 = 1/4; t=2 → p1 = 3/7;
        // t=3 → p2 = 3/10; t=4 → p3 = 3/10; t=5,6,7 → low positions 4,5,6
        // read exactly 0.0 (exp underflow).
        let want_prev = (1.0 / 4.0 + 3.0 / 7.0 + 2.0 * (3.0 / 10.0)) / 7.0;
        assert!((row.prev_mass - want_prev).abs() < TOL);
    }

    #[test]
    fn non_matcher_rows_read_lift_at_or_below_the_bar() {
        let n = 6usize;
        let tokens: Vec<usize> = vec![7, 8, 9, 7, 8, 9, 7];
        let bigram = BigramIndex::build(&tokens, n).expect("index");
        // Uniform attention → lift = 1.0 exactly (mass = baseline).
        let q_for: Vec<Vec<f32>> = (0..n).map(|_| vec![0.0f32]).collect();
        let keys_for: Vec<Vec<f32>> = (0..n).map(|_| vec![0.0f32]).collect();
        let mut max_dev = 0.0f64;
        let row = head_row_over_queries(
            3,
            1,
            n,
            &tokens,
            &bigram,
            fixture_rows(&q_for, &keys_for),
            &mut max_dev,
        )
        .expect("row folds");
        let lift = row.induction_lift().expect("eligible");
        assert!((lift - 1.0).abs() < 1e-12, "uniform lift = 1, got {lift}");
        assert!(!row.is_matcher());
        // prev/first mass under uniform rows: 1/(t+1) averaged.
        let want_prev: f64 = (1..n).map(|t| 1.0 / (t + 1) as f64).sum::<f64>() / (n - 1) as f64;
        assert!((row.prev_mass - want_prev).abs() < 1e-12);
        assert!((row.first_mass - want_prev).abs() < 1e-12);
    }

    // ── the bigram index ──────────────────────────────────────────────

    #[test]
    fn bigram_index_finds_strictly_earlier_continuations() {
        let n = 8usize;
        let tokens: Vec<usize> = vec![1, 2, 3, 4, 1, 2, 3, 4, 1];
        let bigram = BigramIndex::build(&tokens, n).expect("index");
        // Query 5 (tokens[4]=1, tokens[5]=2): earlier bigram (1,2) at
        // j=0 → target 1. Also j=4 is the query's own prev (4+1=5, not
        // < 5) — excluded.
        assert_eq!(bigram.targets(5, &tokens), &[1]);
        // Query 6: (2,3) earlier at j=1 → target 2.
        assert_eq!(bigram.targets(6, &tokens), &[2]);
        // Query 4 (tokens[3]=4, tokens[4]=1): bigram (4,1) earlier? No
        // occurrence strictly before 4 (only at j=3 → 4, not < 4).
        assert!(bigram.targets(4, &tokens).is_empty());
        // Query 0 and out-of-range refuse as empty (never panic).
        assert!(bigram.targets(0, &tokens).is_empty());
        assert!(bigram.targets(n, &tokens).is_empty());
        // Torn builds refuse.
        assert!(BigramIndex::build(&tokens[..5], n).is_err());
        assert!(BigramIndex::build(&tokens, 1).is_err());
    }

    // ── the roster ────────────────────────────────────────────────────

    #[test]
    fn roster_argmax_prefers_lowest_head_on_ties_and_matchers_ascend() {
        let mk = |layer: usize, head: usize, prev: f64, first: f64, lift: f64| HeadRow {
            layer,
            head,
            prev_mass: prev,
            first_mass: first,
            induction_mass: lift * 0.5,
            induction_baseline: 0.5,
            eligible_queries: 1,
        };
        let rows = vec![
            mk(3, 0, 0.1, 0.9, 1.0),
            mk(3, 1, 0.9, 0.1, 3.0),
            mk(3, 2, 0.1, 0.1, 2.0),
            mk(3, 3, 0.1, 0.1, 1.9), // below the bar
            mk(3, 4, 0.1, 0.1, 2.0), // tie with head 2, both above bar
        ];
        let roster = derive_roster(&rows).expect("roster");
        assert_eq!(roster.layer, 3);
        assert_eq!(roster.sink_head, 0);
        assert_eq!(roster.record_head, 1);
        // matchers ascend: 1, 2, 4 (head 3 below the bar; tie 2<4 order).
        assert_eq!(roster.matchers, vec![1, 2, 4]);
        // Mixed-layer slices refuse by typed absence.
        let mut mixed = rows.clone();
        mixed.push(mk(7, 5, 0.0, 0.0, 0.0));
        assert!(derive_roster(&mixed).is_none());
        assert!(derive_roster(&[]).is_none());
        // layer_rosters splits the layer-major table.
        let all = vec![rows, vec![mk(7, 0, 0.5, 0.5, 5.0)]].concat();
        let rosters = layer_rosters(&all);
        assert_eq!(rosters.len(), 2);
        assert_eq!(rosters[1].sink_head, 0);
        assert_eq!(rosters[1].matchers, vec![0]);
    }

    // ── the induction corpus ──────────────────────────────────────────

    #[test]
    fn induction_corpus_is_deterministic_repeated_and_special_safe() {
        let a = induction_corpus(64, 151_936);
        let b = induction_corpus(64, 151_936);
        assert_eq!(a.len(), 65);
        assert_eq!(a, b, "seeded corpus must be byte-reproducible");
        // The repeat property: the second half mirrors the first block.
        let block = 65usize.div_ceil(2);
        for i in block..65 {
            assert_eq!(a[i], a[i - block], "repeated block at {i}");
        }
        // Special-safe range on a large vocabulary.
        assert!(a.iter().all(|&t| (1024..151_936).contains(&t)));
        // Tiny fixture vocabulary falls back to the full range.
        let tiny = induction_corpus(8, 64);
        assert!(tiny.iter().all(|&t| t < 64));
        // Eligibility: every second-half query has a strictly-earlier
        // bigram under this corpus (queries 34..=63 — t−33 ≥ 1). Random
        // first-block collisions can only ADD eligible queries.
        let bigram = BigramIndex::build(&a, 64).expect("index");
        let eligible = (1..64)
            .filter(|&t| !bigram.targets(t, &a).is_empty())
            .count();
        assert!(eligible >= 30, "repeated corpus must arm the matcher axis");
    }

    // ── the payload ───────────────────────────────────────────────────

    fn synth_taxonomy(kind: &'static str) -> HeadTaxonomy {
        let mk = |layer: usize, head: usize| HeadRow {
            layer,
            head,
            prev_mass: 0.1 + head as f64 * 0.01,
            first_mass: 0.9 - head as f64 * 0.2,
            induction_mass: 1.5 + head as f64,
            induction_baseline: 0.5,
            eligible_queries: 7,
        };
        let mut rows = Vec::new();
        for layer in 0..2usize {
            for head in 0..3usize {
                rows.push(mk(3 + layer * 4, head));
            }
        }
        HeadTaxonomy {
            corpus_kind: kind,
            n_positions: 512,
            mass_max_dev: 1e-13,
            rosters: layer_rosters(&rows),
            rows,
        }
    }

    #[test]
    fn taxonomy_payload_is_deterministic_and_names_its_controls() {
        let report = TaxonomyPairReport {
            text: synth_taxonomy("text"),
            induction: synth_taxonomy("induction"),
            known_answer_ok: true,
            determinism_ok: true,
        };
        let p1 = taxonomy_canonical_payload(&report);
        let p2 = taxonomy_canonical_payload(&report);
        assert_eq!(p1, p2);
        assert!(p1.starts_with(KVREAD5_MAGIC));
        assert!(p1.contains("bar=2.000000000"));
        assert!(p1.contains("text_head layer=3 head=0 prev=0.100000000 first=0.900000000"));
        assert!(p1.contains("text_roster layer=3 sink=0:0.900000000 record=2:0.120000000"));
        assert!(p1.contains(
            "induction_roster layer=7 sink=0:0.900000000 record=2:0.120000000 matchers=0,1,2"
        ));
        assert!(p1.contains("controls mass_dev=1.000e-13 known_answer=PASS determinism=PASS"));
        let d1 = taxonomy_report_digest(&report);
        let d2 = taxonomy_report_digest(&report);
        assert_eq!(d1, d2);

        // NA lift is typed (an ineligible head never fabricates 0.0).
        let mut na = report.clone();
        na.text.rows[0].eligible_queries = 0;
        na.text.rosters = layer_rosters(&na.text.rows);
        let p = taxonomy_canonical_payload(&na);
        assert!(p.contains("lift=NA elig=0"));

        // Content-sensitive: a control flip changes the bytes.
        let mut bad = report.clone();
        bad.determinism_ok = false;
        assert_ne!(p1, taxonomy_canonical_payload(&bad));
    }

    #[test]
    fn max_lift_reads_the_largest_head_and_none_when_ineligible() {
        let mut t = synth_taxonomy("induction");
        assert!((t.max_lift().unwrap() - (1.5 + 2.0) / 0.5).abs() < 1e-12);
        for r in &mut t.rows {
            r.eligible_queries = 0;
        }
        assert!(t.max_lift().is_none());
    }
}
