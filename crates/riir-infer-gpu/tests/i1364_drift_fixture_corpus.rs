//! Issue 1364 T1 — the drift-fixture corpus property gates.
//!
//! Pins the pre-registered corpus (`drift_correct_fixture`) BEFORE the
//! fit core exists: determinism, the defining expressions of each shape,
//! and — via an independent closed-form oracle solver defined HERE (the
//! corpus adjudicator deliberately not shared with the `drift_correct`
//! core) — the corpus-level absorbability facts each T4 verdict rests
//! on (scale/offset absorbable, shape-wise NOT, poison fail-closed).

use riir_infer_gpu::drift_correct_fixture::{
    ALL_SHAPES, DriftShape, EXPECTATIONS, OFFSET_B, SCALE_S, SHAPE_B, SHAPE_PERIOD, SIGNAL_MEAN,
    SplitMix64, gen_sample,
};
use riir_infer_gpu::drift_guard::{DIV_CENTER, breaches, rel_rms_divergence};

const N: usize = 4096;

/// The independent closed-form (λ, μ) adjudicator (test-local by
/// design): least squares over f64 folds, relative singularity guard,
/// scale-only fallback — the same MATH the T2 core must implement,
/// computed here so the corpus verdicts never depend on it.
fn oracle_fit(lossy: &[f32], exact: &[f32]) -> (f64, f64) {
    let mut s_ll = 0.0f64;
    let mut s_le = 0.0f64;
    let mut s_l = 0.0f64;
    let mut s_e = 0.0f64;
    for (l, e) in lossy.iter().zip(exact.iter()) {
        let (l, e) = (*l as f64, *e as f64);
        s_ll += l * l;
        s_le += l * e;
        s_l += l;
        s_e += e;
    }
    let n = lossy.len() as f64;
    let det = s_ll * n - s_l * s_l;
    if det <= 1.0e-12 * (s_ll * n).max(1.0) {
        // singular: scale-only fallback, μ = 0
        let lambda = if s_ll > 0.0 { s_le / s_ll } else { 1.0 };
        return (lambda, 0.0);
    }
    let lambda = (s_le * n - s_l * s_e) / det;
    (lambda, (s_e - lambda * s_l) / n)
}

/// The oracle's best achievable corrected rel-RMS (f64, sequential
/// folds — the class bound no implementation may beat).
fn oracle_corrected_rms(lossy: &[f32], exact: &[f32]) -> f64 {
    let (lambda, mu) = oracle_fit(lossy, exact);
    let mut acc = 0.0f64;
    let mut norm = 0.0f64;
    for (l, e) in lossy.iter().zip(exact.iter()) {
        let (l, e) = (*l as f64, *e as f64);
        let d = lambda * l + mu - e;
        acc += d * d;
        norm += e * e;
    }
    (acc / (norm + 1.0e-12)).sqrt()
}

fn bit_eq(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn corpus_is_bit_deterministic() {
    for shape in ALL_SHAPES {
        for salt in [0u64, 1, 7, 0xDEAD_BEEF] {
            let a = gen_sample(shape, N, salt);
            let b = gen_sample(shape, N, salt);
            assert!(bit_eq(&a.lossy, &b.lossy), "{shape:?} salt {salt} lossy");
            assert!(bit_eq(&a.exact, &b.exact), "{shape:?} salt {salt} exact");
        }
    }
    // The Box-Muller stream itself is seeded and total.
    let mut r = SplitMix64::new(42);
    let first: [f64; 8] = core::array::from_fn(|_| r.next_normal());
    let mut r2 = SplitMix64::new(42);
    let second: [f64; 8] = core::array::from_fn(|_| r2.next_normal());
    assert_eq!(first, second, "splitmix64 stream not reproducible");
}

#[test]
fn scale_shape_is_exact_scaling_and_absorbable() {
    let s = gen_sample(DriftShape::Scale, N, 0);
    assert_ne!(SCALE_S, 1.0, "scale arm degenerated");
    for (l, e) in s.lossy.iter().zip(s.exact.iter()) {
        assert_eq!(*l, *e * SCALE_S, "lossy is not the declared scale of exact");
    }
    // Incumbent premise: the UNCORRECTED divergence must breach — the
    // drift class is real enough to demote the uncorrected arm.
    let div = rel_rms_divergence(&s.lossy, &s.exact);
    assert!(
        div >= DIV_CENTER && breaches(div),
        "scale arm uncorrected div {div:.3e} must breach (premise of the NoDemote win)"
    );
    // Class fact: the best scalar pair absorbs the drift to ~0.
    let residual = oracle_corrected_rms(&s.lossy, &s.exact);
    assert!(
        residual < 1.0e-6,
        "scale arm oracle residual {residual:.3e} — a scalar pair must absorb it"
    );
}

#[test]
fn offset_shape_is_constant_shift_and_absorbable() {
    let s = gen_sample(DriftShape::Offset, N, 0);
    for (l, e) in s.lossy.iter().zip(s.exact.iter()) {
        assert_eq!(
            *l,
            *e + OFFSET_B,
            "lossy is not exact + the declared offset"
        );
    }
    let div = rel_rms_divergence(&s.lossy, &s.exact);
    assert!(
        div >= DIV_CENTER && breaches(div),
        "offset arm uncorrected div {div:.3e} must breach (premise of the NoDemote win)"
    );
    let residual = oracle_corrected_rms(&s.lossy, &s.exact);
    assert!(
        residual < 1.0e-6,
        "offset arm oracle residual {residual:.3e} — (λ≈1, μ≈−b) must absorb it"
    );
}

#[test]
fn shape_wise_is_structured_error_and_unabsorbable() {
    let s = gen_sample(DriftShape::ShapeWise, N, 0);
    for (i, (l, e)) in s.lossy.iter().zip(s.exact.iter()).enumerate() {
        let c = SHAPE_B * (i as f32 / SHAPE_PERIOD as f32 * core::f32::consts::TAU).sin();
        assert_eq!(
            *l,
            *e + c,
            "lossy is not exact + the declared shape error at {i}"
        );
    }
    let div = rel_rms_divergence(&s.lossy, &s.exact);
    assert!(
        div >= DIV_CENTER && breaches(div),
        "shape-wise arm uncorrected div {div:.3e} must breach"
    );
    // Class fact: NO scalar pair absorbs — the oracle's best residual
    // stays above the breach center (the MUST-demote pre-registration,
    // pinned at the corpus level before the fit core exists).
    let residual = oracle_corrected_rms(&s.lossy, &s.exact);
    assert!(
        residual >= DIV_CENTER as f64,
        "shape-wise arm oracle residual {residual:.3e} fell under the center \
         {DIV_CENTER:.1e} — the MUST-demote class fact failed"
    );
    // The shape's error is not a scale artifact: the oracle's λ sits at 1
    // and its μ absorbs only the (near-zero) mean of the sine error.
    let (lambda, mu) = oracle_fit(&s.lossy, &s.exact);
    assert!(
        (lambda - 1.0).abs() < 5.0e-3,
        "shape-wise oracle λ {lambda} drifted from 1 — the error is not scale-shaped"
    );
    assert!(
        mu.abs() <= SHAPE_B as f64,
        "shape-wise oracle μ {mu} exceeded the error magnitude — the sine mean leaked"
    );
}

#[test]
fn poison_shape_fails_closed() {
    let s = gen_sample(DriftShape::Poison, N, 0);
    let nan_exact = s.exact.iter().filter(|e| e.is_nan()).count();
    assert_eq!(nan_exact, 1, "poison arm must carry exactly one NaN exact");
    assert!(
        s.lossy.iter().all(|l| l.is_finite()),
        "poison arm lossy must stay finite (the exact side is the poison)"
    );
    let div = rel_rms_divergence(&s.lossy, &s.exact);
    assert!(div.is_nan(), "rel-RMS over a NaN exact must be NaN");
    assert!(breaches(div), "NaN divergence must breach (fail-closed)");
}

#[test]
fn clean_control_stays_clean() {
    let s = gen_sample(DriftShape::Clean, N, 0);
    assert!(
        bit_eq(&s.lossy, &s.exact),
        "clean arm lossy must equal exact"
    );
    let div = rel_rms_divergence(&s.lossy, &s.exact);
    assert_eq!(div, 0.0, "clean arm divergence must be exactly 0");
    assert!(!breaches(div), "clean arm must not breach");
    let residual = oracle_corrected_rms(&s.lossy, &s.exact);
    assert!(
        residual < 1.0e-9,
        "clean arm oracle residual {residual:.3e}"
    );
}

#[test]
fn expectations_table_is_complete_and_pinned() {
    assert_eq!(EXPECTATIONS.len(), ALL_SHAPES.len(), "table population");
    for shape in ALL_SHAPES {
        let rows: Vec<_> = EXPECTATIONS.iter().filter(|r| r.shape == shape).collect();
        assert_eq!(
            rows.len(),
            1,
            "shape {shape:?} must carry exactly one verdict"
        );
    }
    // The pre-registration itself (issue 1364 T4, quoted verbatim):
    let verdict_of = |s: DriftShape| {
        EXPECTATIONS
            .iter()
            .find(|r| r.shape == s)
            .map(|r| r.verdict)
            .unwrap()
    };
    assert_eq!(
        verdict_of(DriftShape::Scale),
        riir_infer_gpu::drift_correct_fixture::ExpectedVerdict::NoDemote
    );
    assert_eq!(
        verdict_of(DriftShape::Offset),
        riir_infer_gpu::drift_correct_fixture::ExpectedVerdict::NoDemoteMuZeroMayDemote
    );
    assert_eq!(
        verdict_of(DriftShape::ShapeWise),
        riir_infer_gpu::drift_correct_fixture::ExpectedVerdict::Demote
    );
    assert_eq!(
        verdict_of(DriftShape::Poison),
        riir_infer_gpu::drift_correct_fixture::ExpectedVerdict::PoisonDemote
    );
    assert_eq!(
        verdict_of(DriftShape::Clean),
        riir_infer_gpu::drift_correct_fixture::ExpectedVerdict::NoDemote
    );
}

#[test]
fn signal_mean_exercises_the_joint_solve() {
    // SIGNAL_MEAN keeps Σ exact nonzero — the 2×2 solve must handle a
    // nonzero-mean signal (a scale-only fit would otherwise pass the
    // offset arm by accident). Direct pin on the corpus's Σ exact.
    let s = gen_sample(DriftShape::Offset, N, 0);
    let sum_e: f64 = s.exact.iter().map(|e| *e as f64).sum();
    assert!(
        sum_e.abs() > N as f64 * SIGNAL_MEAN * 0.5,
        "corpus exact signal lost its mean (Σ={sum_e:.1}) — the joint-solve premise broke"
    );
}
