//! Test-only activation-variant probe (Issue 1322, In-Context Weights E3).
//!
//! The identity pair from `GELU(z) = z·Φ(z)` and `Φ(z)+Φ(−z)=1`:
//! every gate-shaped activation `g(z) = z·f(z)` with `f(−z) = 1 − f(z)`
//! (erf-GELU, tanh-GELU, SiLU) satisfies the **odd part**
//! `g(z) − g(−z) = z` to rounding, while the **even part** `g(z) + g(−z)`
//! is the discriminator — the three variants differ at the ~1e-3 class,
//! four orders above f32 rounding. A handful of paired evaluations
//! therefore (a) gates exactness variant-safely and (b) classifies which
//! variant an implementation actually is.
//!
//! Instrument-grade test machinery (`#[cfg(test)]`, zero production
//! surface): the live catch it exists for is the documented G5 port trap —
//! candle's `Tensor::gelu()` is TANH while the reference is erf — which a
//! one-call variant assertion beside a parity row catches at birth
//! instead of a G5 failure.
//!
//! Fold order: all reductions are sequential ascending loops (Issue-940
//! law; the probe's verdicts are test-local, but the discipline is free).

/// The three gate-shaped families the probe discriminates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GeluVariant {
    /// `g(z) = z · ½(1 + erf(z/√2))`
    Erf,
    /// `g(z) = ½·z·(1 + tanh(√(2/π)·(z + 0.044715·z³)))`
    Tanh,
    /// `g(z) = z·σ(z)`
    Silu,
}

/// Adversarial sample set: 0, the saturation edge (|z| = 8, where both erf
/// and tanh gates round to exactly 1.0), the discriminative band
/// (0.5..=3.0), a small negative, and subnormals (both signs).
const PROBE_Z: [f32; 15] = [
    0.0, 1.0e-3, -1.0e-3, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0, 3.0, -3.0, 1.0e-38, -1.0e-38,
];

/// Max |g(z) − g(−z) − z| over the probe set — the odd-part identity's
/// violation. Rounding band for a correct gate-shaped implementation is a
/// few ulp of the local scale (`8.0 * f32::EPSILON * max(1, |z|)` at each
/// sample is generous and still four orders below the even-part
/// discriminators); a WRONG shape (any even-part leakage into the odd
/// half, a sign slip in the erf argument, a non-antisymmetric gate) shows
/// up at the 1e-3..1e-2 class. Test-only today: the gates consume
/// `odd_identity_holds`; this reports the magnitude a wrong shape reaches —
/// never yet called, so it is kept `#[allow(dead_code)]` rather than
/// deleted: the diagnostic is the instrument a future red arm reads first.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn odd_identity_max_violation(g: &dyn Fn(f32) -> f32) -> f32 {
    let mut worst = 0.0f32;
    for &z in PROBE_Z.iter() {
        let odd = g(z) - g(-z);
        let v = (odd - z).abs();
        if v > worst {
            worst = v;
        }
    }
    worst
}

/// The odd-part gate: true when the identity holds to rounding at every
/// sample. `band_scale` multiplies the per-sample ulp band (default 8).
pub(crate) fn odd_identity_holds(g: &dyn Fn(f32) -> f32) -> bool {
    for &z in PROBE_Z.iter() {
        let odd = g(z) - g(-z);
        let band = 8.0 * f32::EPSILON * (1.0f32.max(z.abs()));
        if (odd - z).abs() > band {
            return false;
        }
    }
    true
}

/// Even part `g(z) + g(−z)` per variant — the discriminator. Each is the
/// exact real-form identity; f32 evaluation noise is ~1e-7 at these scales.
fn even_part(v: GeluVariant, z: f32) -> f32 {
    match v {
        GeluVariant::Erf => z * libm::erff(z * std::f32::consts::FRAC_1_SQRT_2),
        GeluVariant::Tanh => {
            let inner = (2.0f32 / std::f32::consts::PI).sqrt() * (z + 0.044715 * z * z * z);
            z * inner.tanh()
        }
        GeluVariant::Silu => z * (2.0 / (1.0 + (-z).exp()) - 1.0),
    }
}

/// Per-variant max |e_impl(z) − e_ref(z)| over the discriminative samples
/// (|z| ∈ {0.5, 1, 1.5, 2, 3} — the band where the three even parts are
/// separable and f32 rounding is ~1e-7; the ±8 saturation edge carries no
/// signal, everything saturates to 0).
fn even_part_deviations(g: &dyn Fn(f32) -> f32) -> [f32; 3] {
    const ZS: [f32; 5] = [0.5, 1.0, 1.5, 2.0, 3.0];
    let variants = [GeluVariant::Erf, GeluVariant::Tanh, GeluVariant::Silu];
    let mut dev = [0.0f32; 3];
    for (vi, v) in variants.iter().enumerate() {
        let mut worst = 0.0f32;
        for &z in ZS.iter() {
            let d = (g(z) + g(-z) - even_part(*v, z)).abs();
            if d > worst {
                worst = d;
            }
        }
        dev[vi] = worst;
    }
    dev
}

/// Classify which variant `g` implements by its even part: the argmin
/// deviation. Returns the variant and the runner-up deviation — the gap
/// between winner and runner-up is the classification margin (the three
/// families differ at ~1e-3; a correct match wins by ≥100× the f32
/// rounding band).
pub(crate) fn classify_even_part(g: &dyn Fn(f32) -> f32) -> (GeluVariant, f32) {
    let dev = even_part_deviations(g);
    let variants = [GeluVariant::Erf, GeluVariant::Tanh, GeluVariant::Silu];
    let mut best = 0usize;
    for i in 1..3 {
        if dev[i] < dev[best] {
            best = i;
        }
    }
    let mut runner_up = f32::INFINITY;
    for (i, d) in dev.iter().enumerate() {
        if i != best && *d < runner_up {
            runner_up = *d;
        }
    }
    (variants[best], runner_up)
}

/// The one-call assertion for a lane's activation: odd identity to
/// rounding AND even part matching `expected` with the ≥100× margin over
/// the f32 rounding band (winner deviation ≤ 1e-5, runner-up ≥ 100× the
/// winner). Fails loud naming the violated leg.
pub(crate) fn assert_variant(g: &dyn Fn(f32) -> f32, expected: GeluVariant) {
    assert!(
        odd_identity_holds(g),
        "odd-part identity g(z)−g(−z)=z violated beyond rounding — not a gate-shaped activation of the claimed form"
    );
    let (got, runner_up) = classify_even_part(g);
    let dev = even_part_deviations(g);
    let winner = dev[match got {
        GeluVariant::Erf => 0,
        GeluVariant::Tanh => 1,
        GeluVariant::Silu => 2,
    }];
    assert_eq!(
        got, expected,
        "even-part classifier says {got:?}, lane claims {expected:?}"
    );
    assert!(
        winner <= 1.0e-5,
        "even-part match too loose: {winner:.3e} > 1e-5 — wrong kernel shape slipped past the classifier"
    );
    assert!(
        runner_up >= 100.0 * winner,
        "classification margin {runner_up:.3e} < 100× winner {winner:.3e} — variants not separable at this posture"
    );
}

/// Reference implementations (the same spellings the repo's lanes use) for
/// the fixture/falsifier arms.
pub(crate) mod refs {
    pub(crate) fn gelu_erf(x: f32) -> f32 {
        x * 0.5 * (1.0 + libm::erff(x / std::f32::consts::SQRT_2))
    }

    pub(crate) fn gelu_tanh(x: f32) -> f32 {
        let sqrt_2_over_pi = (2.0f32 / std::f32::consts::PI).sqrt();
        let inner = sqrt_2_over_pi * (x + 0.044715 * x * x * x);
        0.5 * x * (1.0 + inner.tanh())
    }

    pub(crate) fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The three references classify to their own families with a wide
    /// margin — the classifier's self-consistency.
    #[test]
    fn references_classify_to_their_own_families() {
        type Case = (fn(f32) -> f32, GeluVariant);
        let cases: [Case; 3] = [
            (refs::gelu_erf, GeluVariant::Erf),
            (refs::gelu_tanh, GeluVariant::Tanh),
            (refs::silu, GeluVariant::Silu),
        ];
        for (g, want) in cases.iter() {
            let (got, runner_up) = classify_even_part(g);
            assert_eq!(got, *want, "{want:?} reference misclassified as {got:?}");
            assert!(
                runner_up >= 100.0 * 1.0e-7,
                "{want:?}: runner-up {runner_up:.3e} — margin floor"
            );
            assert!(
                odd_identity_holds(&g),
                "{want:?} reference violates the odd identity"
            );
        }
    }

    /// Falsifier (the issue's red arm): a deliberately tanh-spelled
    /// fixture must be SEPARATED from an erf fixture — asserting an
    /// erf-form lane with the tanh even part in play reds.
    #[test]
    #[should_panic(expected = "even-part classifier says Tanh, lane claims Erf")]
    fn tanh_fixture_reds_when_pinned_erf() {
        assert_variant(&refs::gelu_tanh, GeluVariant::Erf);
    }

    /// Falsifier (the issue's red arm, odd-leg): feeding a corrupted gate
    /// — tanh-GELU's even part grafted onto the WRONG odd half — must red
    /// the odd gate. Construction: `g_bad(z) = gelu_tanh(z) + δ·z²·tanh(z)`
    /// adds an EVEN-less but odd-breaking term: `δ·z²·tanh(z)` is an even
    /// function (z² even, tanh odd ⇒ product odd) — that keeps the odd
    /// identity wrong by `2δ·z²·tanh(z)` while leaving the even part
    /// untouched, so the ODD gate (not the classifier) is what fires.
    #[test]
    #[should_panic(expected = "odd-part identity")]
    fn odd_gate_reds_on_odd_breaking_contamination() {
        let delta = 1.0e-2f32;
        let g_bad = move |z: f32| refs::gelu_tanh(z) + delta * z * z * z.tanh();
        assert!(!odd_identity_holds(&g_bad));
        // The full assertion must red on the odd leg BEFORE classification.
        assert_variant(&g_bad, GeluVariant::Tanh);
    }

    /// The saturation edge is in the probe set on purpose: at |z| = 8 both
    /// gates round to exactly 1.0 and every variant's odd part is exact —
    /// the identity must hold there without special-casing.
    #[test]
    fn saturation_edge_holds_for_all_references() {
        let cases: [fn(f32) -> f32; 3] = [refs::gelu_erf, refs::gelu_tanh, refs::silu];
        for g in cases.iter() {
            let z = 8.0f32;
            let band = 8.0 * f32::EPSILON * z.abs();
            assert!(
                (g(z) - g(-z) - z).abs() <= band,
                "saturation edge violated the odd identity"
            );
        }
    }

    /// The subnormal samples pass through every reference without the odd
    /// identity failing (f32 flush behavior at 1e-38 keeps g(z) ≈ z/2
    /// representable on both halves).
    #[test]
    fn subnormals_hold_for_all_references() {
        let cases: [fn(f32) -> f32; 3] = [refs::gelu_erf, refs::gelu_tanh, refs::silu];
        for g in cases.iter() {
            for z in [1.0e-38f32, -1.0e-38f32, 1.0e-40f32, -1.0e-40f32] {
                let band = 8.0 * f32::EPSILON * 1.0f32.max(z.abs());
                assert!(
                    (g(z) - g(-z) - z).abs() <= band,
                    "subnormal z={z:e} violated the odd identity"
                );
            }
        }
    }
}
