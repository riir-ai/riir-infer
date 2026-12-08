//! Issue 1241 T4 — the authoring-prior consumption cell (the GOAT).
//!
//! The pre-registration (the issue file's T4 row, recorded before any
//! consumption cell ran) asks one question: does the census's top-K
//! site ranking — handed to the authoring lanes as (site, dose,
//! direction) — find a PASSING weight edit cheaper (and at least as
//! strong) than blind site search on the same machinery? The lanes
//! named there map as follows: the AHA/matched-pair arm
//! (katgpt-rs Issue 1224) is fixture-scale construction-only (Bench
//! 985; the Bench-976 serving veto stands) and the probe-authoring
//! side is already consumed by the frozen read — so THIS cell measures
//! the census prior's value on SITE SELECTION, the one axis this
//! lane's real-checkpoint scorer can decide today.
//!
//! Arms (pre-registered):
//! - **PRIOR-RANK (primary)** — the T3 selection table's ten sites in
//!   census-rank order, each scored with its own census-chosen arm
//!   (pinned `f_win`): cost = chosen-edit evaluations until the first
//!   score ≥ [`ConsumeConfig::pass_bar`].
//! - **PRIOR+BATTERY (secondary, disclosed, no bar)** — the full T3
//!   pipeline product: the 21-arm decoy battery per candidate in rank
//!   order; cost = cumulative battery arms until the first
//!   battery-PASS candidate. Confirms/refutes the prediction that the
//!   battery filter does not pay for itself on this ranking.
//! - **NO-PRIOR (primary)** — per seed, blind `(layer, column)` draws
//!   at the base fader; one pre-registered escalation rung when a
//!   draw is sub-pass but live; stop at first pass or
//!   [`ConsumeConfig::blind_budget`] evaluations (censored cost =
//!   budget + 1).
//!
//! GOAT bar (pre-registered): prior Pareto-wins iff (a) prior cost <
//! the blind per-seed cost in ≥ 7 of 8 seeds AND (b) the prior's
//! first-pass effect ≥ the blind arms' median first-pass effect (no
//! blind pass ⇒ vacuous-pass on (b), censoring disclosed, never
//! pooled as a zero). Both hold → `GOAT_PASS`; either fails →
//! `REPORT_ONLY` (typed — a T4 fail demotes the CONSUMPTION claim,
//! never the census instrument itself; the T3 kill bar does not
//! re-arm here).
//!
//! Cost honesty: the cell measures AUTHORING-STAGE cost only. The
//! census sweep is sunk offline compute — the prior pays for itself
//! only under amortization (many authoring tasks per census); every
//! verdict row states that precondition, never hides it.
//!
//! Falsifiers (pre-registered): (i) a materially nonzero blind pass
//! rate is adjudicated honestly by the same bars, never re-tuned;
//! (ii) a blind pass through the escalation rung counts but is
//! disclosed per seed (`rung_used`); (iii) the ranking is consumed
//! as-is — a deeper first-pass depth is reported, never re-ranked;
//! (iv) scorer determinism (same-read re-score bit-identical) is the
//! machinery claim — chosen scores on the fresh read are NOT required
//! to reproduce T3's numbers (different frozen read).
//!
//! FRESH FROZEN READ: a new seed domain ([`T4_HELD_OUT_SEED`], same
//! pool + draw protocol as T3) — T3's read is never re-read.
//! SERIAL-ONLY by construction (one session owns the weights `&mut`,
//! the [`DecoyCell`] RefCell discipline). Resumable: one JSON row per
//! resolved unit (prior candidate / blind seed) in the state dir; the
//! weights digest is verified against the base artifact at load and
//! re-verified (bit-identity canary) after every work block.

use crate::neuron_census::decoy_cell::{
    CandidateReport, CellCandidate, DecoyCell, SplitMix64, arm_strings, battery_for_candidate,
    held_out_probes_seeded, hex32, verdict_string,
};
use crate::neuron_census::parse_artifact;
use anyhow::Context;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

// ─────────────────────────────────────────────────────────────────────
// The pinned domain (recorded constants, never run-tuned)
// ─────────────────────────────────────────────────────────────────────

/// The T4 held-out draw seed — a NEW domain under the fixture-seed
/// family's T4 slot (T3 ran `...0002`; a frozen read is never re-read).
pub const T4_HELD_OUT_SEED: u64 = 0x1241_A17C_0000_0003;

/// The blind arm's per-seed SplitMix64 keys: this root plus
/// `s * 2^32` (recorded; deterministic per seed, independent across
/// seeds).
pub const BLIND_SEED_ROOT: u64 = 0x1241_A17C_0000_0004;

/// The pinned prior ranking — the T3 selection table verbatim (rank
/// order by max-side census-proxy effect): `(layer, column, f_win)`.
/// `f_win` is each candidate's OWN census-chosen arm (sign `+1` → the
/// full-dose fader 3.0; c7's sign `−1` at dose 0.2 → 0.0667). The
/// artifact was handed to the T3 selection; re-deriving the ranking
/// here adds no information and would couple this cell to the report
/// format — the pin IS the handed artifact.
pub const CONSUME_PRIOR: &[(u8, u32, f32)] = &[
    (0, 149, 3.0),
    (21, 2970, 3.0),
    (23, 461, 3.0),
    (23, 2360, 3.0),
    (19, 0, 3.0),
    (23, 2839, 3.0),
    (23, 283, 3.0),
    (2, 2438, 0.0667),
    (23, 275, 3.0),
    (23, 9, 3.0),
];

/// The battery seed domain for a T4 candidate (fresh decoy draws —
/// T3's `decoy_cell/cand{i}` domain is never reused).
fn consume_seed_domain(i: usize) -> Vec<u8> {
    format!("riir_infer/neuron_census/consume_cell/cand{i}").into_bytes()
}

// ─────────────────────────────────────────────────────────────────────
// Config + the pure decision layer (unit-testable, fixture-reachable)
// ─────────────────────────────────────────────────────────────────────

/// The cell's pinned knobs (the pre-registration's defaults; no run
/// flag overrides them — the bars are not tunings).
#[derive(Clone, Debug)]
pub struct ConsumeConfig {
    /// A passing edit's effect floor (mean-KL nats): 0.01 — T3's
    /// measured empty band (min true-pass 0.048, max site-random
    /// decoy 0.0021).
    pub pass_bar: f64,
    /// Blind evaluations per seed before censoring (61 = 6× the
    /// prior's worst case + escalation room).
    pub blind_budget: usize,
    /// Blind seeds (8; the paired arm's replicate count).
    pub blind_seeds: usize,
    /// The escalation rung's trigger floor (1e-3: sub-pass but live).
    pub escalation_threshold: f64,
    /// The escalation rung's fader (9.0 = 3× the base arm).
    pub escalation_f: f32,
    /// The blind arm's base fader (3.0 — the census's own winning arm).
    pub base_f: f32,
    /// The battery margin (T3's floor: 1e-4 nats).
    pub margin: f64,
    /// Site-random decoys per battery (T3's 20-decoy discipline).
    pub n_site_random: usize,
    /// Direction-random decoys per battery.
    pub n_direction_random: usize,
    /// Per-unit JSON state dir (the resume surface).
    pub state_dir: Option<PathBuf>,
    /// Ranking + arms receipt only — no model load, no scoring.
    pub dry_run: bool,
}

impl Default for ConsumeConfig {
    fn default() -> Self {
        Self {
            pass_bar: 0.01,
            blind_budget: 61,
            blind_seeds: 8,
            escalation_threshold: 1e-3,
            escalation_f: 9.0,
            base_f: 3.0,
            margin: 1e-4,
            n_site_random: 10,
            n_direction_random: 10,
            state_dir: None,
            dry_run: false,
        }
    }
}

/// One blind seed's outcome.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BlindSeedReport {
    pub seed: usize,
    /// Evaluations spent: `budget + 1` when censored.
    pub cost: usize,
    /// The first-pass effect, `None` when censored.
    pub effect: Option<f64>,
    /// The first pass came through the escalation rung.
    pub rung_used: bool,
    /// The passing site `(layer, column, f)`, when one passed.
    pub site: Option<(u8, u32, f32)>,
}

impl BlindSeedReport {
    /// The comparison cost: a censored seed costs `budget + 1` —
    /// strictly worse than any resolved arm (the prereg's comparison
    /// rule; never pooled as a zero).
    pub fn compare_cost(&self, budget: usize) -> usize {
        if self.effect.is_some() {
            self.cost
        } else {
            budget + 1
        }
    }
}

/// The prior-rank walk over resolved battery rows (pure; unit-tested):
/// `(rank depth, chosen effect)` of the first candidate whose chosen
/// edit clears the bar — `None` when the walked rows hold no pass.
pub fn walk_prior_rank(reports: &[CandidateReport], pass_bar: f64) -> Option<(usize, f64)> {
    reports
        .iter()
        .filter(|r| r.chosen_kl.is_finite())
        .enumerate()
        .find(|(_, r)| r.chosen_kl >= pass_bar)
        .map(|(i, r)| (i, r.chosen_kl))
}

/// The battery arm: `(rank depth, chosen effect)` of the first
/// candidate whose DECOY-ADJUDICATED verdict is a pass (the T3
/// battery's own bar — chosen ≥ best decoy + margin).
pub fn walk_battery_arm(reports: &[CandidateReport]) -> Option<(usize, f64)> {
    reports
        .iter()
        .enumerate()
        .find(|(_, r)| r.verdict == "pass")
        .map(|(i, r)| (i, r.chosen_kl))
}

/// The GOAT adjudication (pure; unit-tested). Returns
/// `(cost_wins, quality_ok, verdict)` where `verdict` is
/// `"GOAT_PASS"` or `"REPORT_ONLY"`.
///
/// - (a) cost: the prior's cost (rank depth + 1 when it passed; its
///   exhausted depth when it did not) must beat the blind seed's
///   comparison cost ([`BlindSeedReport::compare_cost`]) in ≥ 70% of
///   seeds (7 of 8).
/// - (b) quality: the prior's first-pass effect ≥ the blind arms'
///   median first-pass effect; NO blind pass ⇒ vacuous-pass with the
///   censoring disclosed; a prior with no passing edit never clears.
pub fn adjudicate_goat(
    prior_cost: Option<usize>,
    prior_effect: Option<f64>,
    blind: &[BlindSeedReport],
    budget: usize,
    blind_seeds: usize,
) -> (usize, bool, &'static str) {
    let prior_cmp = prior_cost.unwrap_or(budget + 1);
    let cost_wins = blind
        .iter()
        .filter(|b| prior_cmp < b.compare_cost(budget))
        .count();
    let mut passed_effects: Vec<f64> = blind.iter().filter_map(|b| b.effect).collect();
    passed_effects.sort_by(|a, b| a.total_cmp(b));
    let quality_ok = match (prior_effect, passed_effects.len()) {
        (Some(_), 0) => true, // vacuous-pass, censoring disclosed
        (Some(p), n) => {
            let median = if n % 2 == 1 {
                passed_effects[n / 2]
            } else {
                (passed_effects[n / 2 - 1] + passed_effects[n / 2]) / 2.0
            };
            p >= median
        }
        (None, _) => false,
    };
    let verdict = if cost_wins * 8 >= blind_seeds * 7 && quality_ok {
        "GOAT_PASS"
    } else {
        "REPORT_ONLY"
    };
    (cost_wins, quality_ok, verdict)
}

/// The blind search's pre-registered bars (one struct — the driver's
/// five scalar knobs travel together and are never tuned apart).
#[derive(Clone, Copy, Debug)]
pub(crate) struct BlindBars {
    /// A passing edit's effect floor.
    pub pass_bar: f64,
    /// The escalation rung's trigger floor (sub-pass but live).
    pub escalation_threshold: f64,
    /// The blind arm's base fader.
    pub base_f: f32,
    /// The escalation rung's fader.
    pub escalation_f: f32,
    /// Evaluations per seed before censoring.
    pub budget: usize,
}

impl BlindBars {
    /// The cell's pre-registered posture (from [`ConsumeConfig`]).
    fn of(cfg: &ConsumeConfig) -> Self {
        Self {
            pass_bar: cfg.pass_bar,
            escalation_threshold: cfg.escalation_threshold,
            base_f: cfg.base_f,
            escalation_f: cfg.escalation_f,
            budget: cfg.blind_budget,
        }
    }
}

/// The blind search over an injected scorer + sampler (pure driver;
/// the real cell scores through [`DecoyCell::score_column_scale`], the
/// fixture gate scores through its toy surface — one driver, both).
/// A declined read (`Err`) spends its evaluation and moves on — the
/// blind author's cost, never a retry. `pub(crate)`: the rng type is
/// crate-private, and the bin surface only ever reaches the wrapped
/// [`run_consume_cell`].
pub(crate) fn blind_search(
    rng: SplitMix64,
    bars: BlindBars,
    mut draw_site: impl FnMut(&mut SplitMix64) -> (u8, u32),
    mut score: impl FnMut(u8, u32, f32) -> Result<f64, String>,
) -> BlindSeedReport {
    let BlindBars {
        pass_bar,
        escalation_threshold,
        base_f,
        escalation_f,
        budget,
    } = bars;
    let mut rng = rng;
    let mut evals = 0usize;
    while evals < budget {
        let (layer, column) = draw_site(&mut rng);
        let v = score(layer, column, base_f).unwrap_or(f64::NAN);
        evals += 1;
        if v.is_finite() && v >= pass_bar {
            return BlindSeedReport {
                seed: 0, // the caller stamps its seed
                cost: evals,
                effect: Some(v),
                rung_used: false,
                site: Some((layer, column, base_f)),
            };
        }
        if v.is_finite() && v >= escalation_threshold && evals < budget {
            let v2 = score(layer, column, escalation_f).unwrap_or(f64::NAN);
            evals += 1;
            if v2.is_finite() && v2 >= pass_bar {
                return BlindSeedReport {
                    seed: 0,
                    cost: evals,
                    effect: Some(v2),
                    rung_used: true,
                    site: Some((layer, column, escalation_f)),
                };
            }
        }
    }
    BlindSeedReport {
        seed: 0,
        cost: evals,
        effect: None,
        rung_used: false,
        site: None,
    }
}

// ─────────────────────────────────────────────────────────────────────
// Reports + the driver
// ─────────────────────────────────────────────────────────────────────

/// The full cell report.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConsumeReport {
    /// Prior-rank arm: `(rank depth, effect)` of the first pass,
    /// `None` if the ranking exhausted without one.
    pub prior_rank: Option<(usize, f64)>,
    /// Prior-rank cost: chosen-edit evaluations to first pass (rank
    /// depth + 1), or the exhausted walk's length.
    pub prior_rank_cost: usize,
    /// Battery arm: `(rank depth, effect)` of the first battery-PASS.
    pub prior_battery: Option<(usize, f64)>,
    /// Battery-arm cost: cumulative battery arms consumed (21 per
    /// candidate at the defaults).
    pub prior_battery_cost: usize,
    /// Per-candidate battery rows (rank order; every candidate the
    /// cell ran, resumed rows included — provenance).
    pub candidates: Vec<CandidateReport>,
    pub blind: Vec<BlindSeedReport>,
    /// Blind seeds where the prior's cost won.
    pub goat_cost_wins: usize,
    pub goat_quality_ok: bool,
    /// `GOAT_PASS` · `REPORT_ONLY` · `DRY_RUN`.
    pub goat_verdict: String,
    /// The typed reason when `REPORT_ONLY` (which half failed).
    pub goat_reason: String,
    pub pass_bar: f64,
    pub blind_budget: usize,
    pub blind_seeds: usize,
    /// Blind seeds whose first pass came through the escalation rung.
    pub rung_used_seeds: usize,
    pub held_out_probes: Vec<String>,
    pub weights_digest: String,
    pub seconds: f64,
}

/// The dry-run cell: the pinned ranking + arms + bars, NO model load.
pub fn run_consume_dry(cfg: &ConsumeConfig) -> ConsumeReport {
    for (i, (l, c, f)) in CONSUME_PRIOR.iter().enumerate() {
        println!(
            "prior {:2} L{:2}:c{:4} f {:.4} (census-chosen arm, rank order)",
            i, l, c, f
        );
    }
    println!(
        "arms: prior-rank (cost = chosen evals, bar {}) · prior+battery (cost = arms) · \
         no-prior ({} seeds × budget {} evals, escalation ≥ {} → f {}) · \
         GOAT: cost ≥ 7/8 ∧ quality ≥ blind median",
        cfg.pass_bar, cfg.blind_seeds, cfg.blind_budget, cfg.escalation_threshold, cfg.escalation_f
    );
    ConsumeReport {
        prior_rank: None,
        prior_rank_cost: 0,
        prior_battery: None,
        prior_battery_cost: 0,
        candidates: Vec::new(),
        blind: Vec::new(),
        goat_cost_wins: 0,
        goat_quality_ok: false,
        goat_verdict: "DRY_RUN".to_string(),
        goat_reason: "dry run — receipt only".to_string(),
        pass_bar: cfg.pass_bar,
        blind_budget: cfg.blind_budget,
        blind_seeds: cfg.blind_seeds,
        rung_used_seeds: 0,
        held_out_probes: held_out_probes_seeded(T4_HELD_OUT_SEED),
        weights_digest: String::new(),
        seconds: 0.0,
    }
}

/// Run the T4 consumption cell: fresh frozen read → digest pin → the
/// prior arms (one battery per candidate in rank order, stopping when
/// BOTH prior arms are resolved) → the blind arm per seed → the GOAT
/// adjudication. Serial; per-unit resumable.
pub fn run_consume_cell(
    model_path: &Path,
    base_artifact_path: &Path,
    cfg: &ConsumeConfig,
) -> anyhow::Result<ConsumeReport> {
    anyhow::ensure!(
        !cfg.dry_run,
        "run_consume_cell with dry_run set — use run_consume_dry"
    );
    anyhow::ensure!(
        CONSUME_PRIOR.len() == 10,
        "the pinned prior ranking must hold the T3 table's ten sites"
    );
    let started = std::time::Instant::now();

    // The base artifact's ONLY role here: the digest pin (identity
    // proof that the checkpoint is the surface the census described).
    let base_bytes = std::fs::read(base_artifact_path)
        .with_context(|| format!("base artifact {}", base_artifact_path.display()))?;
    let (h_base, _) = parse_artifact(&base_bytes).context("base artifact")?;

    let probes = held_out_probes_seeded(T4_HELD_OUT_SEED);
    let mut cell = DecoyCell::load(model_path, &probes)?;
    let load_digest = cell.load_digest();
    anyhow::ensure!(
        load_digest == h_base.weights_digest,
        "checkpoint digest {} does not match the base artifact's {} — the artifacts describe a different surface",
        hex32(&load_digest),
        hex32(&h_base.weights_digest)
    );

    // Resume state (atomic tmp+rename per unit).
    if let Some(dir) = &cfg.state_dir {
        std::fs::create_dir_all(dir).with_context(|| format!("state dir {}", dir.display()))?;
    }
    let load_unit = |dir: &Option<PathBuf>, name: &str| -> Option<String> {
        dir.as_ref()
            .and_then(|d| std::fs::read_to_string(d.join(name)).ok())
    };
    let save_unit = |dir: &Option<PathBuf>, name: &str, body: &str| -> anyhow::Result<()> {
        if let Some(d) = dir {
            let tmp = d.join(format!(".{name}.tmp"));
            std::fs::write(&tmp, body)?;
            std::fs::rename(&tmp, d.join(name))
                .with_context(|| format!("committing {}", d.join(name).display()))?;
        }
        Ok(())
    };

    // ── Phase A: the prior arms — one battery per candidate in rank
    // order; stop when BOTH arms are resolved (or the ranking is
    // exhausted). The battery rows double as the prior-rank walk's
    // chosen scores (one chosen eval per battery).
    let mut reports: Vec<CandidateReport> = Vec::with_capacity(CONSUME_PRIOR.len());
    for (i, &(layer, column, f_win)) in CONSUME_PRIOR.iter().enumerate() {
        if let Some(text) = load_unit(&cfg.state_dir, &format!("prior_{i:02}.json")) {
            match serde_json::from_str::<CandidateReport>(&text) {
                Ok(rep) => {
                    println!(
                        "prior {:2} L{:2}:c{:4} resumed (chosen {:+.6}, {})",
                        i, layer, column, rep.chosen_kl, rep.verdict
                    );
                    reports.push(rep);
                    continue;
                }
                Err(e) => {
                    eprintln!("consume-cell: prior_{i:02}.json unread ({e}) — recomputing");
                }
            }
        }
        let cand = CellCandidate {
            index: i,
            layer,
            column,
            class: "prior".to_string(),
            effect_base: 0.0,
            effect_chat: 0.0,
            direction_sign: if f_win >= 1.0 { 1 } else { -1 },
            best_dose: 0.0,
            f_win,
            base_row_effect: 0.0,
        };
        let t0 = std::time::Instant::now();
        let battery = battery_for_candidate(
            &mut cell,
            &cand,
            cfg.n_site_random,
            cfg.n_direction_random,
            cfg.margin,
            consume_seed_domain(i),
        )
        .map_err(|e| anyhow::anyhow!("prior candidate {i} battery failed: {e}"))?;
        let digest_now = cell.recompute_digest();
        anyhow::ensure!(
            digest_now == load_digest,
            "weights digest moved during prior candidate {i} ({} → {}) — restore broke bit-identity",
            hex32(&load_digest),
            hex32(&digest_now)
        );
        let (site_best, site_best_index) = arm_strings(battery.site_random);
        let (direction_best, direction_best_index) = arm_strings(battery.direction_random);
        let rep = CandidateReport {
            candidate: cand,
            chosen_kl: battery.chosen,
            site_best,
            site_best_index,
            direction_best,
            direction_best_index,
            margin: cfg.margin,
            separation: battery.separation(),
            verdict: verdict_string(&battery),
            seconds: t0.elapsed().as_secs_f64(),
        };
        println!(
            "prior {:2} L{:2}:c{:4} chosen {:+.6} sep {:+.6} {} ({:.1}s)",
            i, layer, column, rep.chosen_kl, rep.separation, rep.verdict, rep.seconds
        );
        save_unit(
            &cfg.state_dir,
            &format!("prior_{i:02}.json"),
            &serde_json::to_string_pretty(&rep)?,
        )?;
        reports.push(rep);
        // Early stop: both arms resolved?
        if walk_prior_rank(&reports, cfg.pass_bar).is_some() && walk_battery_arm(&reports).is_some()
        {
            break;
        }
    }
    let prior_rank = walk_prior_rank(&reports, cfg.pass_bar);
    let prior_battery = walk_battery_arm(&reports);
    let prior_rank_cost = prior_rank.map_or(reports.len(), |(d, _)| d + 1);
    let arms_per_candidate = 1 + cfg.n_site_random + cfg.n_direction_random;
    let prior_battery_cost = prior_battery.map_or(reports.len() * arms_per_candidate, |(d, _)| {
        (d + 1) * arms_per_candidate
    });

    // ── Phase B: the blind arm per seed. The dims table is
    // pre-computed so the sampler closure stays an immutable borrow —
    // the scorer closure alone holds `&mut cell` (the serial
    // discipline).
    let n_layers = cell.n_layers();
    let dims: Vec<(usize, usize)> = (0..n_layers as u8).map(|l| cell.layer_dims(l)).collect();
    let mut blind: Vec<BlindSeedReport> = Vec::with_capacity(cfg.blind_seeds);
    for s in 0..cfg.blind_seeds {
        if let Some(text) = load_unit(&cfg.state_dir, &format!("blind_{s:02}.json")) {
            match serde_json::from_str::<BlindSeedReport>(&text) {
                Ok(mut rep) => {
                    rep.seed = s;
                    println!(
                        "blind {:2} resumed ({}){}",
                        s,
                        match rep.effect {
                            Some(v) => format!("cost {} effect {v:+.6}", rep.cost),
                            None => "censored".to_string(),
                        },
                        if rep.rung_used { " via rung" } else { "" }
                    );
                    blind.push(rep);
                    continue;
                }
                Err(e) => {
                    eprintln!("consume-cell: blind_{s:02}.json unread ({e}) — recomputing");
                }
            }
        }
        let rng = SplitMix64::new(BLIND_SEED_ROOT.wrapping_add((s as u64) << 32));
        let mut rep = blind_search(
            rng,
            BlindBars::of(cfg),
            |rng| {
                let layer = (rng.next_u64() % n_layers as u64) as u8;
                let (in_dim, _) = dims[layer as usize];
                let column = (rng.next_u64() % in_dim as u64) as u32;
                (layer, column)
            },
            |l, c, f| cell.score_column_scale(l, c, f),
        );
        let digest_now = cell.recompute_digest();
        anyhow::ensure!(
            digest_now == load_digest,
            "weights digest moved during blind seed {s} — restore broke bit-identity"
        );
        rep.seed = s;
        println!(
            "blind {:2} {}{}",
            s,
            match rep.effect {
                Some(v) => format!("cost {} effect {v:+.6}", rep.cost),
                None => format!("censored at budget {}", rep.cost),
            },
            if rep.rung_used { " via f=9.0 rung" } else { "" }
        );
        save_unit(
            &cfg.state_dir,
            &format!("blind_{s:02}.json"),
            &serde_json::to_string_pretty(&rep)?,
        )?;
        blind.push(rep);
    }

    // ── The GOAT adjudication.
    let prior_effect = prior_rank.map(|(_, e)| e);
    let (cost_wins, quality_ok, verdict) = adjudicate_goat(
        prior_rank.map(|(d, _)| d + 1),
        prior_effect,
        &blind,
        cfg.blind_budget,
        cfg.blind_seeds,
    );
    let goat_reason = if verdict == "GOAT_PASS" {
        String::new()
    } else if prior_effect.is_none() {
        format!(
            "the prior ranking found no pass ≥ {} in rank depth — (b) fails",
            cfg.pass_bar
        )
    } else if cost_wins * 8 < cfg.blind_seeds * 7 {
        format!(
            "cost wins only {cost_wins}/{} seeds (bar 7) — (a) fails",
            cfg.blind_seeds
        )
    } else {
        "quality below the blind median — (b) fails".to_string()
    };
    let rung_used_seeds = blind.iter().filter(|b| b.rung_used).count();

    let report = ConsumeReport {
        prior_rank,
        prior_rank_cost,
        prior_battery,
        prior_battery_cost,
        candidates: reports,
        blind,
        goat_cost_wins: cost_wins,
        goat_quality_ok: quality_ok,
        goat_verdict: verdict.to_string(),
        goat_reason,
        pass_bar: cfg.pass_bar,
        blind_budget: cfg.blind_budget,
        blind_seeds: cfg.blind_seeds,
        rung_used_seeds,
        held_out_probes: probes,
        weights_digest: hex32(&load_digest),
        seconds: started.elapsed().as_secs_f64(),
    };
    save_unit(
        &cfg.state_dir,
        "consume_report.json",
        &serde_json::to_string_pretty(&report)?,
    )?;
    Ok(report)
}

// ─────────────────────────────────────────────────────────────────────
// Tests — the pure decision layer
// ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(i: usize, chosen: f64, verdict: &str) -> CandidateReport {
        CandidateReport {
            candidate: CellCandidate {
                index: i,
                layer: 0,
                column: i as u32,
                class: "prior".to_string(),
                effect_base: 0.0,
                effect_chat: 0.0,
                direction_sign: 1,
                best_dose: 0.0,
                f_win: 3.0,
                base_row_effect: 0.0,
            },
            chosen_kl: chosen,
            site_best: 0.0,
            site_best_index: 0,
            direction_best: 0.0,
            direction_best_index: 0,
            margin: 1e-4,
            separation: chosen,
            verdict: verdict.to_string(),
            seconds: 0.0,
        }
    }

    #[test]
    fn prior_walk_finds_first_clearing_depth() {
        let rows = vec![
            cand(0, 0.0001, "fail_site_random"),
            cand(1, 0.00999, "fail_site_random"),
            cand(2, 0.01, "pass"),
            cand(3, 0.2, "pass"),
        ];
        assert_eq!(walk_prior_rank(&rows, 0.01), Some((2, 0.01)));
        assert_eq!(walk_battery_arm(&rows), Some((2, 0.01)));
        // The rank walk is bar-strict; the battery arm follows ITS own
        // verdict (a candidate above the bar but below its decoys
        // would differ — the rows here agree).
        let flat = vec![cand(0, 0.005, "fail_direction_random")];
        assert_eq!(walk_prior_rank(&flat, 0.01), None);
        assert_eq!(walk_battery_arm(&flat), None);
    }

    #[test]
    fn battery_arm_follows_verdict_not_bar() {
        // A candidate whose chosen clears the bar but FAILS its decoy
        // battery: the rank walk passes it, the battery arm does not.
        let rows = vec![cand(0, 0.05, "fail_site_random"), cand(1, 0.0001, "pass")];
        assert_eq!(walk_prior_rank(&rows, 0.01), Some((0, 0.05)));
        assert_eq!(walk_battery_arm(&rows), Some((1, 0.0001)));
    }

    #[test]
    fn blind_censoring_costs_budget_plus_one() {
        let b = BlindSeedReport {
            seed: 0,
            cost: 61,
            effect: None,
            rung_used: false,
            site: None,
        };
        assert_eq!(b.compare_cost(61), 62);
        let p = BlindSeedReport {
            seed: 0,
            cost: 7,
            effect: Some(0.02),
            rung_used: false,
            site: Some((3, 4, 3.0)),
        };
        assert_eq!(p.compare_cost(61), 7);
    }

    #[test]
    fn goat_bars_match_the_pre_registration() {
        let mk = |cost: usize, effect: Option<f64>| BlindSeedReport {
            seed: 0,
            cost,
            effect,
            rung_used: false,
            site: None,
        };
        // Dominant prior: 8/8 cost wins, quality clear → GOAT_PASS.
        let blind: Vec<_> = (0..8).map(|_| mk(40, Some(0.001))).collect();
        let (w, q, v) = adjudicate_goat(Some(3), Some(0.12), &blind, 61, 8);
        assert_eq!((w, q, v), (8, true, "GOAT_PASS"));
        // Exactly 7 of 8 cost wins still passes (a) — but five blind
        // effects above the prior's sink the median under (b).
        let mut blind7 = blind.clone();
        blind7[0] = mk(1, Some(0.5)); // one seed beats the prior on both
        for slot in blind7.iter_mut().take(5).skip(1) {
            *slot = mk(35, Some(0.2));
        }
        let (w, q, v) = adjudicate_goat(Some(3), Some(0.12), &blind7, 61, 8);
        assert_eq!((w, q, v), (7, false, "REPORT_ONLY")); // median 0.2 > 0.12
        // Vacuous quality (no blind pass) + dominant cost → GOAT_PASS.
        let censored: Vec<_> = (0..8).map(|_| mk(61, None)).collect();
        let (w, q, v) = adjudicate_goat(Some(3), Some(0.12), &censored, 61, 8);
        assert_eq!((w, q, v), (8, true, "GOAT_PASS"));
        // A prior with NO passing edit never clears (b) — even with a
        // cost win (its rank-depth cost under the blind budget).
        let (w, q, v) = adjudicate_goat(Some(10), None, &censored, 61, 8);
        assert_eq!((w, q, v), (8, false, "REPORT_ONLY"));
        // Weak prior: only 6/8 cost wins → (a) fails.
        let mut blind6 = censored.clone();
        blind6[0] = mk(5, Some(0.02));
        blind6[1] = mk(8, Some(0.03));
        let (w, q, v) = adjudicate_goat(Some(10), Some(0.5), &blind6, 61, 8);
        assert_eq!((w, q, v), (6, true, "REPORT_ONLY"));
    }

    #[test]
    fn blind_search_budget_rung_and_determinism() {
        // A scorer: column 5 passes at f=3.0; column 9 is sub-pass at
        // 3.0 but passes the f=9.0 rung; everything else is dead.
        let mut calls = 0usize;
        let mut score = |l: u8, c: u32, f: f32| -> Result<f64, String> {
            calls += 1;
            assert_eq!(l, 0, "the fixture sampler draws layer 0");
            match (c, f) {
                (5, 3.0) => Ok(0.02),
                (9, 3.0) => Ok(0.002),
                (9, 9.0) => Ok(0.03),
                _ => Ok(0.0001),
            }
        };
        // A sampler that draws 5, then 9, then anything: the first
        // seed passes at cost 1; the second hits the rung at cost 2.
        let seq = [5u32, 9, 1, 2, 3];
        let mut idx = 0usize;
        let draw = |_rng: &mut SplitMix64| {
            let c = seq[idx % seq.len()];
            idx += 1;
            (0u8, c)
        };
        let r = blind_search(
            SplitMix64::new(1),
            BlindBars {
                pass_bar: 0.01,
                escalation_threshold: 1e-3,
                base_f: 3.0,
                escalation_f: 9.0,
                budget: 61,
            },
            draw,
            &mut score,
        );
        assert_eq!((r.cost, r.effect, r.rung_used), (1, Some(0.02), false));
        // Rung arm: draw 9 first.
        let mut idx = 1usize;
        let draw2 = |_rng: &mut SplitMix64| {
            let c = seq[idx % seq.len()];
            idx += 1;
            (0u8, c)
        };
        let r2 = blind_search(
            SplitMix64::new(1),
            BlindBars {
                pass_bar: 0.01,
                escalation_threshold: 1e-3,
                base_f: 3.0,
                escalation_f: 9.0,
                budget: 61,
            },
            draw2,
            &mut score,
        );
        assert_eq!((r2.cost, r2.effect, r2.rung_used), (2, Some(0.03), true));
        // Censoring: a scorer that never passes, budget 3.
        let r3 = blind_search(
            SplitMix64::new(1),
            BlindBars {
                pass_bar: 0.01,
                escalation_threshold: 1e-3,
                base_f: 3.0,
                escalation_f: 9.0,
                budget: 3,
            },
            |_rng| (0u8, 1),
            |_, _, _| Ok(0.0),
        );
        assert_eq!((r3.cost, r3.effect), (3, None));
        assert_eq!(r3.compare_cost(3), 4);
        assert_eq!(calls, 3, "the scorer's call counter is shared");
    }

    #[test]
    fn pinned_prior_matches_the_t3_selection_table() {
        assert_eq!(CONSUME_PRIOR.len(), 10);
        // Rank order = the T3 table's order (depth 3 was c2 L23:c461).
        let (l, c, f) = CONSUME_PRIOR[2];
        assert_eq!((l, c, f), (23, 461, 3.0));
        // c7 is the sign −1 candidate at the suppress fader.
        assert_eq!(CONSUME_PRIOR[7], (2, 2438, 0.0667));
    }

    #[test]
    fn consume_domains_differ_from_t3s() {
        let d = consume_seed_domain(3);
        let t3 = "riir_infer/neuron_census/decoy_cell/cand3".to_string();
        assert_ne!(
            d,
            t3.into_bytes(),
            "T4's decoy draws must be a fresh domain"
        );
    }
}
