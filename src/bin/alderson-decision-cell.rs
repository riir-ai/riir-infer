//! Issue 1396 front: does our decision layer decide what upstream's engine
//! decides?
//!
//! `--bundle <dir> --events <events.jsonl> --oracle <oracle.jsonl>` replays the
//! events in order through one engine and compares line by line. Exits 1 on
//! any miss, on a line-count mismatch, or on a corpus too thin to prove the
//! claim (G1c).
//!
//! `--bench` (with `--bundle` and `--events`) times each exit. Report only.
//!
//! An event line is `{"op":"score", ...ScoreEventRequest}` or
//! `{"op":"feedback","tenant_id","surface","is_false_positive","entity_id"}`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use riir_infer_core::alderson::decision::{
    DecisionEngine, Exit, ScoreDecision, ScoreEventRequest, Screened, Tier,
};
use serde::Deserialize;

/// G1n: largest absolute score difference allowed.
const SCORE_BAR: f32 = 1e-3;
/// G1: fewest scored events that count as a run.
const MIN_EVENTS: usize = 2_000;
/// G1c: fewest events per tier.
const MIN_PER_TIER: usize = 20;
const TIERS: [Tier; 6] = [
    Tier::Allow,
    Tier::Watch,
    Tier::Verify,
    Tier::IncidentPage,
    Tier::AutoBlock,
    Tier::Allowlisted,
];
const SURFACES: [&str; 4] = ["http_waf", "cloud_iam", "host_ebpf", "mcp_agent"];
const EARLY_EXITS: [Exit; 3] = [Exit::Fastpath, Exit::Lexical, Exit::Prefilter];
const SHOWN: usize = 20;

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Event {
    Score(ScoreEventRequest),
    Feedback {
        tenant_id: String,
        surface: String,
        is_false_positive: bool,
        entity_id: Option<String>,
    },
}

/// Upstream's `ScoreDecision`, minus its latency.
#[derive(Deserialize)]
struct OracleScore {
    tenant_id: String,
    entity_id: String,
    target_id: String,
    ts: f64,
    dt_sec: f32,
    surface: String,
    tier: String,
    event_score: f32,
    entity_score: f32,
    target_entity_score: f32,
    base_score: f32,
    syntax_hit: bool,
    syntax_evidence: String,
    active_stages: Vec<(String, f32)>,
    top_evidence: Vec<OracleEvidence>,
}

#[derive(Deserialize)]
struct OracleEvidence {
    ts: f64,
    surface: String,
    top_stage: String,
    syntax_evidence: String,
}

#[derive(Deserialize)]
struct OracleFeedback {
    tenant_id: String,
    surface: String,
    is_false_positive: bool,
    threshold_offset: f32,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = |flag: &str| -> Result<PathBuf> {
        args.iter()
            .position(|a| a == flag)
            .and_then(|p| args.get(p + 1))
            .map(PathBuf::from)
            .with_context(|| {
                format!(
                    "{flag} <path> is required\nusage: alderson-decision-cell --bundle <dir> \
                     --events <events.jsonl> (--oracle <oracle.jsonl> | --bench)"
                )
            })
    };
    let bundle = path("--bundle")?;
    let events: Vec<Event> = read_jsonl(&path("--events")?)?;
    let mut engine = DecisionEngine::load(&bundle)?;
    if args.iter().any(|a| a == "--bench") {
        return bench(&mut engine, &events);
    }
    parity(&mut engine, &events, &path("--oracle")?)
}

fn read_jsonl<T: serde::de::DeserializeOwned>(path: &Path) -> Result<Vec<T>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    text.lines()
        .enumerate()
        .map(|(i, l)| {
            serde_json::from_str(l).with_context(|| format!("{} line {}", path.display(), i + 1))
        })
        .collect()
}

/// Everything the run found, printed at the end.
#[derive(Default)]
struct Report {
    /// Mismatched fields under a pinned bar: `(event, field, ours, upstream)`.
    misses: Vec<(usize, &'static str, String, String)>,
    /// Fields outside the pinned bars, listed but not judged.
    notes: Vec<(usize, &'static str, String, String)>,
    max_diff: [(f32, usize); 4],
    scored: usize,
    feedback: usize,
    tiers: BTreeMap<Tier, usize>,
    surfaces: BTreeMap<&'static str, usize>,
    exits: BTreeMap<Exit, usize>,
}

const SCORE_NAMES: [&str; 4] = [
    "event_score",
    "entity_score",
    "target_entity_score",
    "base_score",
];

impl Report {
    fn exact<T: PartialEq<U> + std::fmt::Debug, U: std::fmt::Debug>(
        &mut self,
        at: usize,
        field: &'static str,
        ours: T,
        theirs: U,
    ) {
        if ours != theirs {
            self.misses
                .push((at, field, format!("{ours:?}"), format!("{theirs:?}")));
        }
    }

    fn compare(&mut self, at: usize, ours: &ScoreDecision, up: &OracleScore) {
        self.scored += 1;
        *self.tiers.entry(ours.tier).or_default() += 1;
        *self.surfaces.entry(ours.surface).or_default() += 1;
        *self.exits.entry(ours.exit).or_default() += 1;

        self.exact(at, "tier", ours.tier.as_str(), up.tier.as_str());
        self.exact(at, "surface", ours.surface, up.surface.as_str());
        self.exact(at, "target_id", &ours.target_id, &up.target_id);
        self.exact(at, "syntax_hit", ours.syntax_hit, up.syntax_hit);
        self.exact(
            at,
            "syntax_evidence",
            &ours.syntax_evidence,
            &up.syntax_evidence,
        );
        let stages: Vec<&str> = ours.active_stages.iter().map(|s| s.0).collect();
        let up_stages: Vec<&str> = up.active_stages.iter().map(|s| s.0.as_str()).collect();
        self.exact(at, "stages", stages, up_stages);
        self.exact(at, "tenant_id", &ours.tenant_id, &up.tenant_id);
        self.exact(at, "entity_id", &ours.entity_id, &up.entity_id);
        self.exact(at, "ts", ours.ts, up.ts);
        self.exact(at, "dt_sec", ours.dt_sec, up.dt_sec);

        let pairs = [
            (ours.event_score, up.event_score),
            (ours.entity_score, up.entity_score),
            (ours.target_entity_score, up.target_entity_score),
            (ours.base_score, up.base_score),
        ];
        for (k, (a, b)) in pairs.into_iter().enumerate() {
            let diff = (a - b).abs();
            if diff > self.max_diff[k].0 {
                self.max_diff[k] = (diff, at);
            }
            // written so that a NaN on either side is a miss
            let within = diff <= SCORE_BAR;
            if !within {
                self.misses
                    .push((at, SCORE_NAMES[k], a.to_string(), b.to_string()));
            }
        }

        let evidence: Vec<_> = ours
            .top_evidence
            .iter()
            .map(|e| (e.ts, e.surface, e.top_stage, e.syntax_evidence.as_str()))
            .collect();
        let up_evidence: Vec<_> = up
            .top_evidence
            .iter()
            .map(|e| {
                (
                    e.ts,
                    e.surface.as_str(),
                    e.top_stage.as_str(),
                    e.syntax_evidence.as_str(),
                )
            })
            .collect();
        if evidence != up_evidence {
            self.notes.push((
                at,
                "top_evidence",
                format!("{evidence:?}"),
                format!("{up_evidence:?}"),
            ));
        }
    }

    /// Print, and say whether every pinned bar holds.
    fn finish(&self) -> bool {
        println!("events: {} scored, {} feedback", self.scored, self.feedback);
        println!("tiers: {:?}", self.tiers);
        println!("surfaces: {:?}", self.surfaces);
        println!("exits: {:?}", self.exits);
        for (name, (diff, at)) in SCORE_NAMES.iter().zip(&self.max_diff) {
            println!("max |diff| {name}: {diff:.3e} (event {at})");
        }

        let mut per_field: BTreeMap<&str, usize> = BTreeMap::new();
        for m in &self.misses {
            *per_field.entry(m.1).or_default() += 1;
        }
        println!("mismatches: {} {per_field:?}", self.misses.len());
        for (at, field, ours, theirs) in self.misses.iter().take(SHOWN) {
            println!("  event {at} {field}: ours {ours} upstream {theirs}");
        }
        println!(
            "outside the bars, top_evidence differs: {}",
            self.notes.len()
        );
        for (at, field, ours, theirs) in self.notes.iter().take(3) {
            println!("  event {at} {field}: ours {ours} upstream {theirs}");
        }

        let numeric = |f: &str| SCORE_NAMES.contains(&f);
        let g1 = self.scored >= MIN_EVENTS && !per_field.keys().any(|f| !numeric(f));
        let g1n = !per_field.keys().any(|f| numeric(f));
        let g1c = TIERS
            .iter()
            .all(|t| self.tiers.get(t).is_some_and(|&n| n >= MIN_PER_TIER))
            && SURFACES.iter().all(|s| self.surfaces.contains_key(s))
            && EARLY_EXITS.iter().all(|e| self.exits.contains_key(e))
            && self.feedback > 0;
        let word = |ok: bool| if ok { "PASS" } else { "FAIL" };
        println!("G1 equal decisions on >= {MIN_EVENTS} events: {}", word(g1));
        println!("G1n scores within {SCORE_BAR:e}: {}", word(g1n));
        println!("G1c corpus coverage: {}", word(g1c));
        g1 && g1n && g1c
    }
}

fn parity(engine: &mut DecisionEngine, events: &[Event], oracle: &Path) -> Result<()> {
    let oracle: Vec<serde_json::Value> = read_jsonl(oracle)?;
    ensure!(
        oracle.len() == events.len(),
        "{} events but {} oracle lines",
        events.len(),
        oracle.len()
    );
    let mut report = Report::default();
    for (at, (event, want)) in events.iter().zip(oracle).enumerate() {
        match event {
            Event::Score(req) => {
                let up: OracleScore = serde_json::from_value(want)
                    .with_context(|| format!("oracle for event {at} is not a decision"))?;
                let ours = engine
                    .score_event(req)
                    .with_context(|| format!("event {at}"))?;
                report.compare(at, &ours, &up);
            }
            Event::Feedback {
                tenant_id,
                surface,
                is_false_positive,
                entity_id,
            } => {
                let up: OracleFeedback = serde_json::from_value(want)
                    .with_context(|| format!("oracle for event {at} is not feedback"))?;
                let offset = engine.record_feedback(
                    tenant_id,
                    surface,
                    *is_false_positive,
                    entity_id.as_deref(),
                );
                report.feedback += 1;
                report.exact(at, "threshold_offset", offset, up.threshold_offset);
                report.exact(
                    at,
                    "feedback echo",
                    (tenant_id, surface, *is_false_positive),
                    (&up.tenant_id, &up.surface, up.is_false_positive),
                );
            }
        }
    }
    if !report.finish() {
        bail!("parity bars missed");
    }
    Ok(())
}

/// Per-event cost by exit. An event the network-free exits settle is screened
/// `REPS` times and its median counts once; one that needs the network is
/// scored once, because scoring moves the state.
fn bench(engine: &mut DecisionEngine, events: &[Event]) -> Result<()> {
    const REPS: usize = 21;
    let mut by_exit: BTreeMap<Exit, Vec<f64>> = BTreeMap::new();
    for event in events {
        let Event::Score(req) = event else { continue };
        let mut exit = None;
        let mut us = Vec::with_capacity(REPS);
        for _ in 0..REPS {
            let t0 = Instant::now();
            let screened = engine.screen(std::hint::black_box(req))?;
            us.push(t0.elapsed().as_secs_f64() * 1e6);
            if let Screened::Decided(d) = std::hint::black_box(screened) {
                exit = Some(d.exit);
            }
        }
        if exit.is_none() {
            let t0 = Instant::now();
            std::hint::black_box(engine.score_event(req)?);
            let us = t0.elapsed().as_secs_f64() * 1e6;
            by_exit.entry(Exit::Neural).or_default().push(us);
        }
        if let Some(exit) = exit {
            us.sort_by(f64::total_cmp);
            by_exit.entry(exit).or_default().push(us[REPS / 2]);
        }
    }
    ensure!(!by_exit.is_empty(), "no event to time");
    for (exit, us) in &mut by_exit {
        us.sort_by(f64::total_cmp);
        let n = us.len();
        println!(
            "{exit:?}: {n} events, median {:.2} us, min {:.2} us, max {:.2} us",
            us[n / 2],
            us[0],
            us[n - 1]
        );
    }
    Ok(())
}
