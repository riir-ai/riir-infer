//! Issue 1364 T4 — the drift-correct GOAT cell (per-shape bars on the
//! pre-registered fixture corpus, plus the aggregate and order bars).
//!
//! Drives the T2 core (`drift_correct::Corrector`) over the T1 corpus
//! (`drift_correct_fixture`, landed BEFORE the core — the generator
//! cannot be rigged in the correction's favor). Each sampled dispatch is
//! one `observe` call: the arms compare the INCUMBENT policy
//! (fit-and-report latch law) against the CORRECTED policy (the T3
//! posture) on identical streams.
//!
//! Pre-registered verdicts (the `EXPECTATIONS` table of record):
//! scale → NO demote (the win) · offset → NO demote with (λ, μ), the
//! μ = 0 arm MAY demote · shape-wise → MUST demote · poison → MUST
//! demote · clean control → NO demote. Aggregate: corrected-arm demote
//! count < incumbent demote count on scale+offset at equal retention.
//! Order: the out-of-sample scoring order is asserted by the optimistic
//! twin — an in-sample-scored twin reads LOWER on a drifting stream.
//! G1 fit determinism · G2 fit cost (pre-registered bars) · G4
//! alloc-free fit path (its own test target,
//! `i1364_drift_correct_g4_alloc`).
//!
//! Runs: `cargo test -p riir-infer-gpu --features drift_correct --test
//! i1364_drift_correct_goat`.

use riir_infer_gpu::drift_correct::{
    CATASTROPHIC_RMS, Corrector, Decision, MIN_WINDOW_PAIRS, Policy, WINDOW_PAIRS_CAP,
    closed_form_fit, corrected_divergence,
};
use riir_infer_gpu::drift_correct_fixture::{
    CORPUS_SEED, DriftShape, EXPECTATIONS, ExpectedVerdict, gen_sample,
};
use riir_infer_gpu::drift_guard::{DIV_CENTER, breaches as guard_breaches};

const N: usize = 4096; // pairs per sampled dispatch (MAX_SAMPLE_ELEMS)
const SAMPLES: usize = 12; // sampled dispatches per arm

/// One arm's run over one shape's stream.
#[derive(Debug, Default)]
struct ArmRun {
    demotes: usize,
    graces: usize,
    first_demote_at: Option<usize>,
    latch_reasons: Vec<&'static str>,
    max_decision_div: f32,
    /// The max CORRECTED divergence the arm ever scored (the
    /// pre-registered per-shape bar reads THIS, never the arming-phase
    /// uncorrected grace values).
    max_corrected_div: f32,
    samples_seen: usize,
}

/// Drive `SAMPLES` sampled dispatches of `shape` through a fresh
/// Corrector under `policy`. `mu_zero` forces the ablation arm (λ only,
/// μ = 0 — the T4 offset pre-registration's second arm).
fn run_arm(shape: DriftShape, policy: Policy, mu_zero: bool) -> ArmRun {
    let c = Corrector::new();
    let fam = 0x1364_0001;
    let mut run = ArmRun::default();
    for k in 0..SAMPLES {
        let pairs = gen_sample(shape, N, CORPUS_SEED.wrapping_add(k as u64));
        let ob = c.observe(fam, &pairs.lossy, &pairs.exact, policy);
        run.samples_seen += 1;
        if let Some(reason) = ob.correction_latch {
            run.latch_reasons.push(reason);
        }
        if let Some(d) = ob.corrected_div
            && d > run.max_corrected_div
        {
            run.max_corrected_div = d;
        }
        match ob.decision {
            Decision::Latch { div, .. } => {
                run.demotes += 1;
                if run.first_demote_at.is_none() {
                    run.first_demote_at = Some(k);
                }
                if div > run.max_decision_div {
                    run.max_decision_div = div;
                }
                // The incumbent law: the family latches to the exact arm
                // and stops sampling (retention ends here).
                break;
            }
            Decision::Grace { div } => {
                run.graces += 1;
                if div > run.max_decision_div {
                    run.max_decision_div = div;
                }
            }
            Decision::Clean { div, .. } => {
                if div > run.max_decision_div {
                    run.max_decision_div = div;
                }
            }
        }
        let _ = mu_zero; // the ablation arm re-scores below, not here
    }
    run
}

/// The μ = 0 ablation arm: same stream, but the corrected divergence is
/// scored with the fitted λ and μ forced to 0 (scale-only cannot absorb
/// additive bias — the offset pre-registration's may-demote arm).
fn run_mu_zero_ablation(shape: DriftShape) -> ArmRun {
    let c = Corrector::new();
    let fam = 0x1364_0002;
    let mut run = ArmRun::default();
    for k in 0..SAMPLES {
        let pairs = gen_sample(shape, N, CORPUS_SEED.wrapping_add(k as u64));
        let ob = c.observe(fam, &pairs.lossy, &pairs.exact, Policy::CorrectedGrace);
        run.samples_seen += 1;
        // Re-score the sample against the POST-refit fit with μ forced 0
        // (the ablation's definition — this is deliberately IN-SAMPLE,
        // the ablation arm is a comparison instrument, not the demote
        // decision).
        if let Some(f) = ob.fit {
            let d = corrected_divergence(&pairs.lossy, &pairs.exact, f.lambda, 0.0);
            if d > run.max_decision_div {
                run.max_decision_div = d;
            }
            if guard_breaches(d) && k > 0 {
                // The ablation arm MAY demote (the pre-registered
                // expectation for the offset shape): count the would-be
                // demote from the SECOND sample on (sample 0 scored
                // pre-fit under the grace).
                run.demotes += 1;
                if run.first_demote_at.is_none() {
                    run.first_demote_at = Some(k);
                }
                break;
            }
        }
    }
    run
}

fn verdict_of(shape: DriftShape) -> ExpectedVerdict {
    EXPECTATIONS
        .iter()
        .find(|r| r.shape == shape)
        .map(|r| r.verdict)
        .unwrap()
}

fn assert_pre_registered(shape: DriftShape, incumbent: &ArmRun, corrected: &ArmRun) {
    match verdict_of(shape) {
        ExpectedVerdict::NoDemote => {
            assert_eq!(
                corrected.demotes, 0,
                "{shape:?}: the corrected arm must NOT demote (pre-registered NoDemote), \
                 run {corrected:?}"
            );
            if shape == DriftShape::Clean {
                // The control arm: NO demote from EITHER posture — the
                // correction lane must be inert on a clean stream.
                assert_eq!(
                    incumbent.demotes, 0,
                    "{shape:?}: the control arm must not demote the incumbent either"
                );
            } else {
                assert!(
                    incumbent.demotes >= 1,
                    "{shape:?}: the incumbent arm must demote the uncorrected drift (the win's \
                     premise), run {incumbent:?}"
                );
                assert!(
                    corrected.max_corrected_div < DIV_CENTER,
                    "{shape:?}: corrected divergence {:.3e} must sit under the center",
                    corrected.max_corrected_div
                );
            }
        }
        ExpectedVerdict::NoDemoteMuZeroMayDemote => {
            assert_eq!(
                corrected.demotes, 0,
                "{shape:?}: the corrected (λ, μ) arm must NOT demote, run {corrected:?}"
            );
            assert!(
                incumbent.demotes >= 1,
                "{shape:?}: the incumbent arm must demote (the win's premise)"
            );
            // The μ = 0 arm runs to completion; its verdict is MAY (not
            // pinned directionally) — the cell records it.
            let mu0 = run_mu_zero_ablation(shape);
            eprintln!(
                "[goat] {shape:?} μ=0 ablation: demotes={} first_at={:?} max_div={:.3e}",
                mu0.demotes, mu0.first_demote_at, mu0.max_decision_div
            );
        }
        ExpectedVerdict::Demote => {
            assert!(
                corrected.demotes >= 1,
                "{shape:?}: the corrected arm MUST demote (pre-registered — no scalar pair \
                 absorbs the shape), run {corrected:?}"
            );
            assert!(
                incumbent.demotes >= 1,
                "{shape:?}: the incumbent arm must also demote"
            );
        }
        ExpectedVerdict::PoisonDemote => {
            assert!(
                corrected.demotes >= 1,
                "{shape:?}: poison must demote the corrected arm (fail-closed)"
            );
            assert!(
                incumbent.demotes >= 1,
                "{shape:?}: poison must demote the incumbent arm (fail-closed)"
            );
        }
    }
}

#[test]
fn goat_cell_per_shape_bars() {
    let mut aggregate_corrected = 0usize;
    let mut aggregate_incumbent = 0usize;

    for shape in [
        DriftShape::Scale,
        DriftShape::Offset,
        DriftShape::ShapeWise,
        DriftShape::Poison,
        DriftShape::Clean,
    ] {
        let incumbent = run_arm(shape, Policy::Incumbent, false);
        let corrected = run_arm(shape, Policy::CorrectedGrace, false);
        eprintln!(
            "[goat] {shape:?}: incumbent demotes={} first_at={:?} · corrected demotes={} \
             first_at={:?} graces={} max_div={:.3e} latches={:?}",
            incumbent.demotes,
            incumbent.first_demote_at,
            corrected.demotes,
            corrected.first_demote_at,
            corrected.graces,
            corrected.max_decision_div,
            corrected.latch_reasons,
        );
        assert_pre_registered(shape, &incumbent, &corrected);
        if matches!(shape, DriftShape::Scale | DriftShape::Offset) {
            aggregate_corrected += corrected.demotes;
            aggregate_incumbent += incumbent.demotes;
        }
    }

    // Aggregate bar: corrected-arm demote count < incumbent demote count
    // on the scale+offset shapes at equal retention (both arms driven on
    // identical streams; the corrected arm must win the count).
    assert!(
        aggregate_corrected < aggregate_incumbent,
        "aggregate bar failed: corrected {aggregate_corrected} vs incumbent \
         {aggregate_incumbent} demotes on scale+offset"
    );
    eprintln!(
        "[goat] aggregate: corrected {aggregate_corrected} < incumbent {aggregate_incumbent} \
         demotes on scale+offset — the win"
    );
}

#[test]
fn goat_cell_order_bar_optimistic_in_sample_twin() {
    // The order bar: on a drifting stream the IN-SAMPLE-scored twin
    // (score after admit, against the post-refit fit) reads LOWER
    // corrected divergence than the out-of-sample score the core
    // returned — proving the gate catches the optimistic class the
    // score-before-fit law refuses.
    let c = Corrector::new();
    let fam = 0x1364_0003;
    let n = MIN_WINDOW_FOR_ORDER;
    let exact: Vec<f32> = (0..n)
        .map(|i| 0.5 + ((i % 7) as f32 * 0.045).sin())
        .collect();
    let mut checked = 0usize;
    for k in 0..6usize {
        let s = 1.01 + 0.005 * k as f32; // the class drifts per sample
        let lossy: Vec<f32> = exact.iter().map(|e| e * s).collect();
        let ob = c.observe(fam, &lossy, &exact, Policy::CorrectedGrace);
        if let (Some(fit_before), Some(d_out)) = (ob.scored_fit, ob.corrected_div) {
            let fit_now = c.fit_of(fam).expect("fit armed");
            let d_in = corrected_divergence(&lossy, &exact, fit_now.lambda, fit_now.mu);
            assert!(
                d_in < d_out,
                "sample {k}: in-sample {d_in:.3e} not optimistic vs out-of-sample \
                 {d_out:.3e} — the order bar failed"
            );
            let _ = fit_before;
            checked += 1;
        }
    }
    assert!(
        checked >= 3,
        "order bar degenerated: only {checked} comparable samples"
    );
}

const MIN_WINDOW_FOR_ORDER: usize = MIN_WINDOW_PAIRS;

#[test]
fn goat_cell_grace_is_bounded_and_counted() {
    // The grace is ONE sampled dispatch on the corpus shapes (sample 0
    // only): every subsequent sample is armed and adjudicates corrected.
    for shape in [DriftShape::Scale, DriftShape::Offset] {
        let run = run_arm(shape, Policy::CorrectedGrace, false);
        assert!(
            run.graces <= 1,
            "{shape:?}: grace leaked past the arming sample ({} graces)",
            run.graces
        );
    }
}

#[test]
fn goat_cell_catastrophic_scale_latches_immediately() {
    // The safety fast-path arm (beyond the four registered shapes): a
    // 1.5× scale (rel-RMS ≈ 0.5 ≥ CATASTROPHIC_RMS 0.1) latches at
    // sample 0 under the corrected posture — the grace protects only
    // the correctable band.
    let c = Corrector::new();
    let fam = 0x1364_0004;
    let exact: Vec<f32> = (0..N)
        .map(|i| 0.5 + ((i % 11) as f32 * 0.03).sin())
        .collect();
    let lossy: Vec<f32> = exact.iter().map(|e| e * 1.5).collect();
    let ob = c.observe(fam, &lossy, &exact, Policy::CorrectedGrace);
    assert!(
        matches!(ob.decision, Decision::Latch { div, corrected: false } if div >= CATASTROPHIC_RMS),
        "catastrophic scale must latch at sample 0: {:?}",
        ob.decision
    );
}

#[test]
fn goat_cell_g1_fit_determinism_x2() {
    // G1: the fit is bit-identical across two fresh instances over the
    // full corpus stream (the determinism law at the cell level).
    for shape in [DriftShape::Scale, DriftShape::Offset, DriftShape::Clean] {
        let mut runs = Vec::new();
        for _ in 0..2 {
            let c = Corrector::new();
            let mut fits = Vec::new();
            for k in 0..SAMPLES {
                let pairs = gen_sample(shape, N, CORPUS_SEED.wrapping_add(k as u64));
                let ob = c.observe(
                    0x1364_0005,
                    &pairs.lossy,
                    &pairs.exact,
                    Policy::CorrectedGrace,
                );
                fits.push(ob.fit.map(|f| (f.lambda.to_bits(), f.mu.to_bits())));
            }
            runs.push(fits);
        }
        assert_eq!(
            runs[0], runs[1],
            "{shape:?}: fits not bit-identical across instances"
        );
    }
}

#[test]
fn goat_cell_g2_fit_cost_bars() {
    // G2 (the fixture-level half): the fit refresh over a FULL window
    // (16384 pairs) and the corrected-divergence score over one sample
    // (4096 pairs) carry pre-registered µs-class bars — the refit folds
    // 4 sums over the window and the solve is closed-form; the bar has
    // ~10× headroom over a DEBUG-profile fold (the rig cell T5 measures
    // the per-dispatch epilogue cost on real hardware).
    let c = Corrector::new();
    let fam = 0x1364_0006;
    let exact: Vec<f32> = (0..N)
        .map(|i| 0.5 + ((i % 13) as f32 * 0.031).sin())
        .collect();
    let lossy: Vec<f32> = exact.iter().map(|e| e * 1.02).collect();
    // Fill the window to the cap (4 samples).
    for k in 0..4u64 {
        let pairs = gen_sample(DriftShape::Scale, N, CORPUS_SEED.wrapping_add(k));
        let _ = c.observe(fam, &pairs.lossy, &pairs.exact, Policy::CorrectedGrace);
    }
    // Measure: refit + score over 200 iterations at the full window.
    let window = {
        // Rebuild the window contents externally (the ring is private):
        // 4 samples of the same class — the same shape the steady state
        // holds.
        let mut v = std::collections::VecDeque::with_capacity(WINDOW_PAIRS_CAP);
        for k in 0..4u64 {
            let pairs = gen_sample(DriftShape::Scale, N, CORPUS_SEED.wrapping_add(k));
            for (l, e) in pairs.lossy.iter().zip(pairs.exact.iter()) {
                v.push_back((*l as f64, *e as f64));
            }
        }
        v
    };
    let mut sing = 0u64;
    let t0 = std::time::Instant::now();
    let mut sink = 0.0f64;
    for _ in 0..200 {
        let fit = closed_form_fit(&window, &mut sing);
        sink += fit.lambda + fit.mu;
        sink += corrected_divergence(&lossy, &exact, fit.lambda, fit.mu) as f64;
    }
    let per_iter_us = t0.elapsed().as_secs_f64() * 1.0e6 / 200.0;
    eprintln!(
        "[goat] G2: refit+score over the full window = {per_iter_us:.1} µs/iter (sink {sink:.3})"
    );
    assert!(
        per_iter_us < 2000.0,
        "G2 bar: refit+score took {per_iter_us:.1} µs (pre-registered bar 2000 µs, \
         ~10× DEBUG-profile headroom)"
    );
    assert_ne!(sink, 0.0, "the measured loop must not be dead work");
}
