//! The LiteCa anchor-fit correction core over the drift guard's
//! `(lossy, exact)` sample pairs (issue 1364 T2; pattern source: LiteCa
//! Test-Time Correction, arXiv:2612.06318 §3.2.2 / riir-infer
//! `.research/071` §2.2).
//!
//! The drift guard (issue 1182) samples 1-in-256 prefill GEMM dispatches
//! through the exact twin and latches a family (shape bucket) whose
//! rel-RMS divergence breaches the sigmoid center — the (lossy, exact)
//! pairs are consumed for nothing but the latch. This module keeps a
//! fixed-capacity rolling pair window per family and refits a closed-form
//! correction `(λ, μ)` minimizing `‖λ·lossy + μ − exact‖²` at every
//! sampled dispatch — the anchor-cadence fit: coefficients are fit ONLY
//! at the anchors you already compute in full and reused in between.
//!
//! # Laws (the issue-1364 text)
//!
//! - **Closed form.** One 2×2 normal-equation solve over Issue-940
//!   sequential f64 folds; a singular determinant falls back to
//!   scale-only `μ = 0`, counted. No Gram/Cholesky substrate — a
//!   1–2-parameter fit needs none.
//! - **Score-before-fit (out-of-sample adjudication).** Every new sample
//!   is scored against the PRE-admission fit, then joins the window and
//!   the fit refreshes — the demote adjudication never reads a pair that
//!   is already in the fit window. The production path's score is pinned
//!   to the same order by the wiring's debug assertion against
//!   [`Observe::scored_fit`] (the round-3 review's optional check,
//!   adopted).
//! - **MIN_WINDOW floor.** Below [`MIN_WINDOW_PAIRS`] the fit never arms;
//!   a fit on a handful of samples is overfitting.
//! - **Latch arms.** `|λ − 1| > LAMBDA_BOUND` LATCHES (a correction that
//!   large is a kernel defect, not a calibration); a trend latch fires on
//!   [`TREND_N`] consecutive same-sign λ deltas beyond [`TREND_FLOOR`]
//!   across refits — a degrading kernel must surface, never be papered
//!   over by refits. Both route the family to the exact arm (fail-safe
//!   direction only). Deliberate conservatism: after a kernel-class
//!   change the window keeps converging toward the new class for up to
//!   `CAP / MIN_WINDOW_PAIRS` samples, so a same-sign run can continue
//!   past the change — a late latch costs one family's throughput, never
//!   correctness; an oscillating kernel (alternating delta signs) resets
//!   the run and is left to the λ-bound arm.
//! - **Non-finite refusal.** A sample carrying any non-finite element is
//!   skipped loud and counted (never a silent zero — the DIV_EPS guard's
//!   sibling); the decision reads NaN and breaches fail-closed under
//!   BOTH policies — a NaN/garbage exact output still latches the family.
//! - **Determinism.** Fixed admission order + sequential f64 folds →
//!   bit-identical refits (test-pinned ×2).
//! - **G4.** The steady-state observe path is allocation-free: the window
//!   ring is reserved once at family birth and never resized (the G4 test
//!   target proves the measured section at zero allocations).
//!
//! # Policies (the posture split — ONE home, shared by the cell and the
//! production wiring)
//!
//! - [`Policy::Incumbent`] — the **fit-and-report posture** (production
//!   until the served-path epilogue, issue-1364 T3): latch semantics
//!   byte-identical to the incumbent — an uncorrected breach latches,
//!   always; the fit and the corrected divergence are observability
//!   (report-only). The λ-bound/trend correction latches ADD demotes on
//!   new evidence (fail-safe direction); they never weaken one.
//! - [`Policy::CorrectedGrace`] — the **corrected posture** (the T4 GOAT
//!   cell adjudicates it; T3 ships it beside the served-path epilogue):
//!   once the fit is armed the corrected divergence decides — demote only
//!   if it breaches. During ARMING (no fit yet) a moderate uncorrected
//!   breach is a [`Decision::Grace`] (counted, no latch — the pairs are
//!   feeding the fit; one sample's exposure, disclosed), while a
//!   catastrophic breach (NaN, or `≥ CATASTROPHIC_RMS` — an order of
//!   magnitude over the center) latches immediately. Without the grace
//!   the corrected arm would latch on its first sample, before any fit
//!   existed, and the aggregate win (corrected demotes < incumbent
//!   demotes) would be structurally unreachable — the grace is what the
//!   T4 aggregate bar implies and it is recorded on the issue at the T2
//!   landing.
//!
//! Posture choice is the CALLER's: the wiring seam passes
//! [`Policy::Incumbent`] until T3, [`Policy::CorrectedGrace`] after; the
//! core never consults the environment for the posture.

use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, OnceLock};

/// `RIIR_DRIFT_GUARD_CORRECT` — PROMOTE-ONLY per the env-switch law:
/// arms only on the exact literals `1` / `true` / `on`; unset (and any
/// other value) keeps the incumbent byte-identically. A typo'd value
/// fails SAFE (the correction stays off). The pure parser is split out
/// so the law is unit-testable without a process-global env round-trip.
fn correct_armed_from(env: Option<&str>) -> bool {
    matches!(env, Some("1") | Some("true") | Some("on"))
}

/// Whether the correction lane is armed for this process (read once).
pub fn correct_armed() -> bool {
    static ARMED: OnceLock<bool> = OnceLock::new();
    *ARMED.get_or_init(|| {
        correct_armed_from(std::env::var("RIIR_DRIFT_GUARD_CORRECT").as_deref().ok())
    })
}

/// Correction arming floor in PAIRS: below this the fit never arms. One
/// sampled dispatch contributes up to `drift_guard::MAX_SAMPLE_ELEMS`
/// (4096) pairs, so the floor is crossed within the first full sample —
/// it exists to keep a partial/tiny feed from arming a fit (the
/// overfitting failure class in miniature).
pub const MIN_WINDOW_PAIRS: usize = 2048;

/// Fixed per-family window capacity in pairs (4 full samples at the
/// calibrated stride). Bounded memory per family: `16 B/pair × cap`.
/// The ring is reserved once at family birth and never resized (G4).
pub const WINDOW_PAIRS_CAP: usize = 16384;

/// Latch bound on the fitted scale: `|λ − 1|` beyond this is a kernel
/// defect class (a 25% scale error is orders outside the f16-relaxed
/// noise floor), not a calibration — the family latches to the exact
/// arm instead of serving a corrected approximation of a broken kernel.
pub const LAMBDA_BOUND: f64 = 0.25;

/// Trend-latch run length: N consecutive refits whose λ delta carries
/// the SAME sign and exceeds [`TREND_FLOOR`].
pub const TREND_N: usize = 4;

/// Trend-latch per-refit floor on the λ delta.
pub const TREND_FLOOR: f64 = 1.0e-3;

/// The corrected posture's arming-phase fail-fast floor: an uncorrected
/// rel-RMS divergence at or above this (or NaN) latches IMMEDIATELY,
/// before any fit exists — the grace protects only the correctable band.
/// 0.1 is an order of magnitude over the sigmoid center (3e-3) and ~2.2×
/// the fixture corpus's worst moderate drift (the offset arm's 4.5e-2).
pub const CATASTROPHIC_RMS: f32 = 0.1;

/// The demote policy (see the module doc's posture split).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    /// Fit-and-report: latch semantics byte-identical to the incumbent.
    Incumbent,
    /// Corrected: armed samples adjudicate on the corrected divergence;
    /// arming-phase moderate breaches are grace, catastrophic latch.
    CorrectedGrace,
}

/// What the caller executes for this sampled dispatch. The demote logic
/// lives HERE (one home) — the caller matches and acts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Decision {
    /// Breach verdict material: `breaches(div)` is true and the caller
    /// MUST latch the family to the exact arm. `corrected` names which
    /// divergence decided (the report line's provenance).
    Latch { div: f32, corrected: bool },
    /// CorrectedGrace arming phase: a moderate uncorrected breach
    /// (`div ≥ DIV_CENTER`, `< CATASTROPHIC_RMS`) while the fit arms.
    /// The caller counts and moves on — NEVER latches.
    Grace { div: f32 },
    /// No breach this dispatch (the divergence is reported for stats).
    Clean { div: f32, corrected: bool },
}

/// A fitted `(λ, μ)` correction (the served epilogue applies
/// `λ·lossy + μ`; f64 coefficients, applied at the consumer's precision).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fit {
    pub lambda: f64,
    pub mu: f64,
}

/// One sampled dispatch's observation outcome.
#[derive(Debug, Clone)]
pub struct Observe {
    /// The decision to execute ([`Decision`]).
    pub decision: Decision,
    /// The corrected rel-RMS of THIS sample against the PRE-admission
    /// fit (report; `None` when no fit scored this sample).
    pub corrected_div: Option<f32>,
    /// The fit the score used (the PRE-admission fit — the
    /// score-before-fit law's witness; the production wiring debug-pins
    /// its own score against this).
    pub scored_fit: Option<Fit>,
    /// The fit AFTER this observation's admission + refit (report).
    pub fit: Option<Fit>,
    /// A correction latch fired at THIS refit (λ-bound or trend) — the
    /// caller MUST latch the family to the exact arm.
    pub correction_latch: Option<&'static str>,
    /// The non-finite guard fired: this sample was skipped loud and
    /// counted (the decision reads NaN and breaches fail-closed).
    pub skipped_nonfinite: bool,
}

/// Per-family correction state (the window ring + the fit + the latch
/// trackers + the counts).
struct FamilyCorrection {
    window: VecDeque<(f64, f64)>,
    fit: Option<Fit>,
    prev_lambda: Option<f64>,
    trend_sign: Option<i8>,
    trend_run: usize,
    admissions: u64,
    refits: u64,
    singular_fallbacks: u64,
    skipped_nonfinite: u64,
    grace_breaches: u64,
    correction_latches: u64,
    max_corrected_div: f32,
}

impl FamilyCorrection {
    fn new() -> Self {
        Self {
            window: VecDeque::with_capacity(WINDOW_PAIRS_CAP),
            fit: None,
            prev_lambda: None,
            trend_sign: None,
            trend_run: 0,
            admissions: 0,
            refits: 0,
            singular_fallbacks: 0,
            skipped_nonfinite: 0,
            grace_breaches: 0,
            correction_latches: 0,
            max_corrected_div: 0.0,
        }
    }
}

/// The correction state over every family. One process-wide instance
/// ([`corrector`]); a fresh instance for test cells ([`Corrector::new`]).
pub struct Corrector {
    families: Mutex<HashMap<u64, FamilyCorrection>>,
}

impl Default for Corrector {
    fn default() -> Self {
        Self::new()
    }
}

impl Corrector {
    pub fn new() -> Self {
        Self {
            families: Mutex::new(HashMap::new()),
        }
    }

    /// One sampled dispatch's pairs under `policy`. Score-first
    /// (out-of-sample against the pre-admission fit), then admit, then
    /// refit. See the module doc for the laws; the returned [`Observe`]
    /// carries the decision and everything the report needs.
    pub fn observe(&self, family: u64, lossy: &[f32], exact: &[f32], policy: Policy) -> Observe {
        debug_assert_eq!(lossy.len(), exact.len());
        let mut map = self.families.lock().expect("drift-correct families lock");
        let fc = map.entry(family).or_insert_with(FamilyCorrection::new);

        // Non-finite refusal: skip the fit loud, count, and hand the
        // caller a NaN decision — breaches(NaN) is true under both
        // policies (fail-closed latch preserved).
        if lossy.iter().chain(exact.iter()).any(|v| !v.is_finite()) {
            fc.skipped_nonfinite += 1;
            return Observe {
                decision: Decision::Latch {
                    div: f32::NAN,
                    corrected: false,
                },
                corrected_div: None,
                scored_fit: None,
                fit: fc.fit,
                correction_latch: None,
                skipped_nonfinite: true,
            };
        }

        // Score FIRST: the pre-admission fit (out-of-sample law).
        let fit_before = fc.fit;
        let corrected_div = fit_before.map(|f| corrected_divergence(lossy, exact, f.lambda, f.mu));
        if let Some(d) = corrected_div
            && (d > fc.max_corrected_div)
        {
            fc.max_corrected_div = d;
        }

        // The decision (pre-admission state — the order law).
        let uncorrected = uncorrected_divergence(lossy, exact);
        let decision = match (fit_before, policy) {
            // Armed (either policy): the corrected divergence decides.
            (Some(_), _) => {
                let d = corrected_div.unwrap();
                if breaches(d) {
                    Decision::Latch {
                        div: d,
                        corrected: true,
                    }
                } else {
                    Decision::Clean {
                        div: d,
                        corrected: true,
                    }
                }
            }
            // Not armed + incumbent policy: byte-identical latch law.
            (None, Policy::Incumbent) => {
                if breaches(uncorrected) {
                    Decision::Latch {
                        div: uncorrected,
                        corrected: false,
                    }
                } else {
                    Decision::Clean {
                        div: uncorrected,
                        corrected: false,
                    }
                }
            }
            // Not armed + corrected grace: moderate breach = grace,
            // catastrophic/NaN = fail-fast latch.
            (None, Policy::CorrectedGrace) => {
                if breaches(uncorrected)
                    && (uncorrected.is_nan() || uncorrected >= CATASTROPHIC_RMS)
                {
                    Decision::Latch {
                        div: uncorrected,
                        corrected: false,
                    }
                } else if breaches(uncorrected) {
                    fc.grace_breaches += 1;
                    Decision::Grace { div: uncorrected }
                } else {
                    Decision::Clean {
                        div: uncorrected,
                        corrected: false,
                    }
                }
            }
        };

        // Admit: the sample's pairs join the window (oldest evicted at
        // the cap; the ring was reserved at family birth — no resize).
        for (l, e) in lossy.iter().zip(exact.iter()) {
            fc.window.push_back((*l as f64, *e as f64));
            if fc.window.len() > WINDOW_PAIRS_CAP {
                fc.window.pop_front();
            }
        }
        fc.admissions += 1;

        // Refit (only at/above the arming floor) + the latch arms.
        let mut correction_latch = None;
        if fc.window.len() >= MIN_WINDOW_PAIRS {
            let new_fit = closed_form_fit(&fc.window, &mut fc.singular_fallbacks);
            let prev = fc.prev_lambda;
            fc.prev_lambda = Some(new_fit.lambda);
            fc.refits += 1;
            if (new_fit.lambda - 1.0).abs() > LAMBDA_BOUND {
                fc.correction_latches += 1;
                correction_latch = Some("lambda-bound");
            } else if let Some(prev) = prev {
                let delta = new_fit.lambda - prev;
                let sign = if delta > TREND_FLOOR {
                    Some(1i8)
                } else if delta < -TREND_FLOOR {
                    Some(-1i8)
                } else {
                    None
                };
                match (sign, fc.trend_sign) {
                    (Some(s), Some(prev_s)) if s == prev_s => fc.trend_run += 1,
                    (Some(s), _) => {
                        fc.trend_sign = Some(s);
                        fc.trend_run = 1;
                    }
                    (None, _) => fc.trend_run = 0,
                }
                if fc.trend_run >= TREND_N {
                    fc.correction_latches += 1;
                    correction_latch = Some("lambda-trend");
                }
            }
            fc.fit = Some(new_fit);
        }

        Observe {
            decision,
            corrected_div,
            scored_fit: fit_before,
            fit: fc.fit,
            correction_latch,
            skipped_nonfinite: false,
        }
    }

    /// Per-family report row (summary/observability; never printed per
    /// dispatch).
    pub fn family_report(&self, family: u64) -> Option<String> {
        let map = self.families.lock().expect("drift-correct families lock");
        map.get(&family).map(|fc| {
            format!(
                "window={} fit={} admissions={} refits={} singular={} skips={} \
                 grace={} latches={} max_corr_div={:.3e}",
                fc.window.len(),
                fc.fit
                    .map(|f| format!("(λ={:.6}, μ={:.3e})", f.lambda, f.mu))
                    .unwrap_or_else(|| "none".into()),
                fc.admissions,
                fc.refits,
                fc.singular_fallbacks,
                fc.skipped_nonfinite,
                fc.grace_breaches,
                fc.correction_latches,
                fc.max_corrected_div,
            )
        })
    }

    /// The current fit for a family (test + wiring seam).
    pub fn fit_of(&self, family: u64) -> Option<Fit> {
        self.families
            .lock()
            .expect("drift-correct families lock")
            .get(&family)
            .and_then(|fc| fc.fit)
    }

    /// Window length for a family (test seam).
    pub fn window_len_of(&self, family: u64) -> usize {
        self.families
            .lock()
            .expect("drift-correct families lock")
            .get(&family)
            .map(|fc| fc.window.len())
            .unwrap_or(0)
    }

    /// The non-finite skip count for a family (test seam).
    pub fn skips_of(&self, family: u64) -> u64 {
        self.families
            .lock()
            .expect("drift-correct families lock")
            .get(&family)
            .map(|fc| fc.skipped_nonfinite)
            .unwrap_or(0)
    }

    /// The max corrected divergence seen for a family (test + cell
    /// seam; `None` before the first scored sample).
    pub fn max_corrected_div_of(&self, family: u64) -> Option<f32> {
        self.families
            .lock()
            .expect("drift-correct families lock")
            .get(&family)
            .map(|fc| fc.max_corrected_div)
    }

    /// The grace-breach count for a family (test seam).
    pub fn graces_of(&self, family: u64) -> u64 {
        self.families
            .lock()
            .expect("drift-correct families lock")
            .get(&family)
            .map(|fc| fc.grace_breaches)
            .unwrap_or(0)
    }
}

static CORRECTOR: OnceLock<Corrector> = OnceLock::new();

/// The process-wide corrector.
pub fn corrector() -> &'static Corrector {
    CORRECTOR.get_or_init(Corrector::new)
}

/// The uncorrected rel-RMS divergence over f64 sequential folds (the
/// Issue-940 order; the DIV_EPS guard's f64 sibling). The core computes
/// this itself so the arming-phase grace decision shares ONE home with
/// the corrected decision.
pub fn uncorrected_divergence(lossy: &[f32], exact: &[f32]) -> f32 {
    debug_assert_eq!(lossy.len(), exact.len());
    let mut acc = 0.0f64;
    let mut norm = 0.0f64;
    for (l, e) in lossy.iter().zip(exact.iter()) {
        let (l, e) = (*l as f64, *e as f64);
        let d = l - e;
        acc += d * d;
        norm += e * e;
    }
    (acc / (norm + 1.0e-12)).sqrt() as f32
}

/// The corrected rel-RMS divergence: `relRMS(λ·lossy + μ, exact)` over
/// f64 sequential folds (Issue-940 order), the DIV_EPS guard retained
/// for an all-zero exact sample. Allocation-free.
pub fn corrected_divergence(lossy: &[f32], exact: &[f32], lambda: f64, mu: f64) -> f32 {
    debug_assert_eq!(lossy.len(), exact.len());
    let mut acc = 0.0f64;
    let mut norm = 0.0f64;
    for (l, e) in lossy.iter().zip(exact.iter()) {
        let (l, e) = (*l as f64, *e as f64);
        let d = lambda * l + mu - e;
        acc += d * d;
        norm += e * e;
    }
    (acc / (norm + 1.0e-12)).sqrt() as f32
}

/// The closed-form `(λ, μ)` least-squares fit over the window, folded in
/// queue order (Issue-940 sequential folds — bit-identical refits). A
/// singular determinant (all lossy equal — the f64 rounding class
/// included) falls back to scale-only `μ = 0`, counted via the out-param.
pub fn closed_form_fit(window: &VecDeque<(f64, f64)>, singular_fallbacks: &mut u64) -> Fit {
    let mut s_ll = 0.0f64;
    let mut s_le = 0.0f64;
    let mut s_l = 0.0f64;
    let mut s_e = 0.0f64;
    for (l, e) in window {
        s_ll += l * l;
        s_le += l * e;
        s_l += l;
        s_e += e;
    }
    let n = window.len() as f64;
    let det = s_ll * n - s_l * s_l;
    if det <= 1.0e-12 * (s_ll * n).max(1.0) {
        *singular_fallbacks += 1;
        let lambda = if s_ll > 0.0 { s_le / s_ll } else { 1.0 };
        return Fit { lambda, mu: 0.0 };
    }
    let lambda = (s_le * n - s_l * s_e) / det;
    Fit {
        lambda,
        mu: (s_e - lambda * s_l) / n,
    }
}

/// The breach predicate re-exported from the guard (one threshold law —
/// the correction lane never carries a second center).
pub use super::drift_guard::breaches;

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_bits(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * b.abs().max(1.0)
    }

    #[test]
    fn env_law_is_promote_only() {
        assert!(!correct_armed_from(None));
        assert!(!correct_armed_from(Some("")));
        assert!(!correct_armed_from(Some("0")));
        assert!(!correct_armed_from(Some("on1")));
        assert!(!correct_armed_from(Some("TRUE")));
        assert!(!correct_armed_from(Some("yes")));
        assert!(correct_armed_from(Some("1")));
        assert!(correct_armed_from(Some("true")));
        assert!(correct_armed_from(Some("on")));
    }

    #[test]
    fn closed_form_recovers_scale_and_offset() {
        // Scale: exact = clean signal, lossy = s·exact → λ = 1/s, μ = 0.
        // (The pairs are f32-rounded, so the fit error is ~1e-7 relative —
        // the f32 conversion floor, far under the 3e-3 decision center.)
        let n = 4096;
        let exact: Vec<f32> = (0..n)
            .map(|i| 0.5 + ((i % 13) as f32 * 0.031).sin())
            .collect();
        let s = 1.02f32;
        let lossy: Vec<f32> = exact.iter().map(|e| e * s).collect();
        let mut sing = 0u64;
        let fit = closed_form_fit(
            &lossy
                .iter()
                .zip(exact.iter())
                .map(|(l, e)| (*l as f64, *e as f64))
                .collect::<VecDeque<_>>(),
            &mut sing,
        );
        assert_eq!(sing, 0);
        assert!(
            approx_bits(fit.lambda, 1.0 / s as f64, 1.0e-6),
            "scale λ {} vs 1/s {}",
            fit.lambda,
            1.0 / s as f64
        );
        assert!(fit.mu.abs() < 1.0e-6, "scale μ {} must be ~0", fit.mu);
        // Corrected divergence vanishes to the f32 conversion floor.
        let d = corrected_divergence(&lossy, &exact, fit.lambda, fit.mu);
        assert!(d < 1.0e-5, "scale corrected divergence {d:.3e}");

        // Offset: lossy = exact + b → λ = 1, μ = −b.
        let b = 0.05f32;
        let lossy: Vec<f32> = exact.iter().map(|e| e + b).collect();
        let fit = closed_form_fit(
            &lossy
                .iter()
                .zip(exact.iter())
                .map(|(l, e)| (*l as f64, *e as f64))
                .collect::<VecDeque<_>>(),
            &mut sing,
        );
        assert_eq!(sing, 0);
        assert!(
            approx_bits(fit.lambda, 1.0, 1.0e-6),
            "offset λ {}",
            fit.lambda
        );
        assert!(
            approx_bits(fit.mu, -(b as f64), 1.0e-5),
            "offset μ {} vs −b {}",
            fit.mu,
            -b as f64
        );
        let d = corrected_divergence(&lossy, &exact, fit.lambda, fit.mu);
        assert!(d < 1.0e-5, "offset corrected divergence {d:.3e}");
    }

    #[test]
    fn singular_window_falls_back_scale_only_and_counts() {
        // All lossy equal → det == 0 → scale-only μ = 0, counted.
        let window = VecDeque::from(vec![(2.0f64, 1.0f64); 64]);
        let mut sing = 0u64;
        let fit = closed_form_fit(&window, &mut sing);
        assert_eq!(sing, 1, "singular fallback must be counted");
        assert!(
            approx_bits(fit.lambda, 0.5, 1.0e-12),
            "scale-only λ {}",
            fit.lambda
        );
        assert_eq!(fit.mu, 0.0, "scale-only fallback keeps μ = 0");
    }

    #[test]
    fn min_window_floor_gates_arming() {
        let c = Corrector::new();
        let fam = 0xA;
        let small = vec![1.0f32; MIN_WINDOW_PAIRS / 2];
        let ob = c.observe(fam, &small, &small, Policy::CorrectedGrace);
        assert!(matches!(
            ob.decision,
            Decision::Clean {
                corrected: false,
                ..
            }
        ));
        assert!(
            ob.corrected_div.is_none(),
            "below the floor the fit must not arm"
        );
        assert!(c.fit_of(fam).is_none());
        // Cross the floor: the fit arms (identical pairs → λ = 1, μ = 0),
        // but the CROSSING dispatch scored pre-fit.
        let full = vec![1.0f32; MIN_WINDOW_PAIRS];
        let ob = c.observe(fam, &full, &full, Policy::CorrectedGrace);
        assert!(
            ob.corrected_div.is_none(),
            "the CROSSING dispatch scores pre-fit"
        );
        assert!(c.fit_of(fam).is_some(), "the floor crossed: fit armed");
        let fit = c.fit_of(fam).unwrap();
        assert!(approx_bits(fit.lambda, 1.0, 1.0e-12));
        assert_eq!(fit.mu, 0.0);
    }

    #[test]
    fn score_before_fit_is_out_of_sample() {
        // A stream whose scale drifts per sample: observe(k) must score
        // against the fit from k−1 — verified against both fits, and the
        // optimistic twin (in-sample score) must read LOWER.
        let c = Corrector::new();
        let fam = 0xB;
        let n = MIN_WINDOW_PAIRS;
        let exact: Vec<f32> = (0..n)
            .map(|i| 0.5 + ((i % 7) as f32 * 0.045).sin())
            .collect();
        let scales = [1.01f32, 1.02, 1.03, 1.04];
        let mut prev_fit: Option<Fit> = None;
        for (k, s) in scales.iter().enumerate() {
            let lossy: Vec<f32> = exact.iter().map(|e| e * s).collect();
            let ob = c.observe(fam, &lossy, &exact, Policy::CorrectedGrace);
            let fit_now = c.fit_of(fam);
            match (prev_fit, ob.corrected_div) {
                (Some(f), Some(d)) => {
                    // The score must equal the PRE-admission fit's — not
                    // the post-refit fit (which absorbed THIS sample).
                    let d_prev = corrected_divergence(&lossy, &exact, f.lambda, f.mu);
                    assert_eq!(
                        d.to_bits(),
                        d_prev.to_bits(),
                        "sample {k} scored the wrong fit"
                    );
                    // The production-path ordering witness: scored_fit IS
                    // the pre-admission fit.
                    assert_eq!(
                        ob.scored_fit.map(|f| f.lambda.to_bits()),
                        Some(f.lambda.to_bits()),
                        "scored_fit must carry the pre-admission fit"
                    );
                    if let Some(f_now) = fit_now {
                        let d_now = corrected_divergence(&lossy, &exact, f_now.lambda, f_now.mu);
                        assert!(
                            d_now < d,
                            "sample {k}: in-sample score {d_now:.3e} not optimistic vs \
                             out-of-sample {d:.3e} — ordering law inverted"
                        );
                    }
                }
                (None, None) => {}
                _ => panic!("sample {k}: unexpected adjudication state"),
            }
            prev_fit = fit_now;
        }
    }

    #[test]
    fn window_cap_evicts_oldest_and_tracks_the_recent_class() {
        let c = Corrector::new();
        let fam = 0xC;
        let n = WINDOW_PAIRS_CAP / 2; // two samples fill the window
        let exact: Vec<f32> = (0..n)
            .map(|i| 0.5 + ((i % 11) as f32 * 0.021).sin())
            .collect();
        // Phase 1: scale 1.05 (fills the window).
        let lossy1: Vec<f32> = exact.iter().map(|e| e * 1.05).collect();
        c.observe(fam, &lossy1, &exact, Policy::CorrectedGrace);
        c.observe(fam, &lossy1, &exact, Policy::CorrectedGrace);
        assert_eq!(c.window_len_of(fam), WINDOW_PAIRS_CAP);
        let fit1 = c.fit_of(fam).unwrap();
        assert!(
            approx_bits(fit1.lambda, 1.0 / 1.05, 1.0e-6),
            "phase-1 fit λ {} vs 1/1.05",
            fit1.lambda
        );
        // Phase 2: the kernel class CHANGES to scale 1.15 — two samples
        // of the new class evict the old phase entirely; the fit must
        // track the recent class (the window is not a history).
        let lossy2: Vec<f32> = exact.iter().map(|e| e * 1.15).collect();
        c.observe(fam, &lossy2, &exact, Policy::CorrectedGrace);
        c.observe(fam, &lossy2, &exact, Policy::CorrectedGrace);
        let fit2 = c.fit_of(fam).unwrap();
        assert!(
            approx_bits(fit2.lambda, 1.0 / 1.15, 1.0e-6),
            "phase-2 fit λ {} vs 1/1.15 — the window must track the recent class",
            fit2.lambda
        );
        assert_eq!(c.window_len_of(fam), WINDOW_PAIRS_CAP, "cap enforced");
    }

    #[test]
    fn lambda_bound_latches_a_kernel_defect() {
        let c = Corrector::new();
        let fam = 0xD;
        let n = MIN_WINDOW_PAIRS;
        let exact: Vec<f32> = (0..n)
            .map(|i| 0.5 + ((i % 5) as f32 * 0.05).sin())
            .collect();
        // 1.6× scale: λ ≈ 0.625 → |λ − 1| = 0.375 > 0.25 → latch at the
        // first refit (the λ-bound arm — the exact arm serves instead of
        // a corrected approximation of a broken kernel).
        let lossy: Vec<f32> = exact.iter().map(|e| e * 1.6).collect();
        // The λ-bound arm needs no history: it fires at the FIRST refit
        // (the crossing dispatch itself).
        let ob = c.observe(fam, &lossy, &exact, Policy::CorrectedGrace);
        assert_eq!(
            ob.correction_latch,
            Some("lambda-bound"),
            "λ-bound must latch at the first refit"
        );
    }

    #[test]
    fn trend_latch_fires_on_consecutive_same_sign_drift() {
        let c = Corrector::new();
        let fam = 0xE;
        let n = MIN_WINDOW_PAIRS;
        let exact: Vec<f32> = (0..n)
            .map(|i| 0.5 + ((i % 9) as f32 * 0.03).sin())
            .collect();
        // λ deltas of ~−5e-3 per sample (s growing → λ = 1/s shrinking):
        // same sign, beyond TREND_FLOOR 1e-3; the latch fires when the
        // run reaches TREND_N = 4.
        let scales = [1.005f32, 1.010, 1.015, 1.020, 1.025, 1.030];
        let mut latched_at: Option<usize> = None;
        for (k, s) in scales.iter().enumerate() {
            let lossy: Vec<f32> = exact.iter().map(|e| e * s).collect();
            let ob = c.observe(fam, &lossy, &exact, Policy::CorrectedGrace);
            if ob.correction_latch.is_some() {
                latched_at = Some(k);
                break;
            }
        }
        assert!(latched_at.is_some(), "trend latch never fired");
        let k = latched_at.unwrap();
        assert!(
            k >= 3,
            "latched too early at sample {k} (run must reach {TREND_N})"
        );
    }

    #[test]
    fn trend_run_resets_on_sign_alternation() {
        // The latch counts CONSECUTIVE same-sign deltas; an oscillating
        // kernel (the fit moving both ways) resets the run. (A same-scale
        // step does NOT reset it: the window composition keeps converging
        // toward the current class, so the fit keeps moving in the same
        // direction — the latch is deliberately conservative there: it
        // routes to the exact arm, never weakening a guard.)
        let c = Corrector::new();
        let fam = 0xF;
        let n = MIN_WINDOW_PAIRS;
        let exact: Vec<f32> = (0..n)
            .map(|i| 0.5 + ((i % 9) as f32 * 0.03).sin())
            .collect();
        // +δ, +δ, +δ (run builds toward TREND_N), then a bigger −δ step
        // (sign flip: run resets), then +δ, +δ, +δ — the second run
        // reaches only 3.
        let scales = [1.005f32, 1.010, 1.015, 0.990, 0.995, 1.000, 1.005];
        for (k, s) in scales.iter().enumerate() {
            let lossy: Vec<f32> = exact.iter().map(|e| e * s).collect();
            let ob = c.observe(fam, &lossy, &exact, Policy::CorrectedGrace);
            assert!(
                ob.correction_latch.is_none(),
                "trend latch fired at sample {k} despite the sign alternation"
            );
        }
    }

    #[test]
    fn nonfinite_sample_skips_loud_and_never_enters_the_window() {
        let c = Corrector::new();
        let fam = 0x10;
        let n = MIN_WINDOW_PAIRS;
        let exact: Vec<f32> = (0..n)
            .map(|i| 0.5 + ((i % 7) as f32 * 0.04).sin())
            .collect();
        let lossy: Vec<f32> = exact.iter().map(|e| e * 1.01).collect();
        c.observe(fam, &lossy, &exact, Policy::CorrectedGrace); // arm the fit
        let fit_before = c.fit_of(fam);
        let mut poison = exact.clone();
        poison[n / 2] = f32::NAN;
        let ob = c.observe(fam, &lossy, &poison, Policy::CorrectedGrace);
        assert!(ob.skipped_nonfinite, "poison sample must skip");
        assert!(
            matches!(ob.decision, Decision::Latch { div, corrected: false } if div.is_nan()),
            "poison decision must be a NaN latch (fail-closed)"
        );
        assert_eq!(ob.correction_latch, None);
        assert_eq!(c.skips_of(fam), 1, "skip must be counted");
        // The window must NOT contain the poisoned pairs: the fit is
        // unchanged (a refit over a poisoned window would read NaN λ).
        let fit_after = c.fit_of(fam);
        assert_eq!(
            fit_before.map(|f| f.lambda.to_bits()),
            fit_after.map(|f| f.lambda.to_bits()),
            "poisoned sample changed the fit"
        );
        // A clean sample after the poison still scores out-of-sample.
        let ob = c.observe(fam, &lossy, &exact, Policy::CorrectedGrace);
        assert!(!ob.skipped_nonfinite);
        assert!(ob.corrected_div.is_some(), "recovery sample must score");
    }

    #[test]
    fn incumbent_policy_is_byte_identical_latch_semantics() {
        // Policy::Incumbent: an uncorrected breach LATCHES even while the
        // fit is arming (fit-and-report posture — never a relaxed demote).
        let c = Corrector::new();
        let fam = 0x12;
        let n = MIN_WINDOW_PAIRS;
        let exact: Vec<f32> = (0..n)
            .map(|i| 0.5 + ((i % 11) as f32 * 0.03).sin())
            .collect();
        let lossy: Vec<f32> = exact.iter().map(|e| e * 1.02).collect();
        let ob = c.observe(fam, &lossy, &exact, Policy::Incumbent);
        assert!(
            matches!(
                ob.decision,
                Decision::Latch {
                    corrected: false,
                    ..
                }
            ),
            "incumbent policy must latch the first breach (byte-identical law)"
        );
        // Same stream under the grace policy: grace, NOT latch.
        let c2 = Corrector::new();
        let ob = c2.observe(0x13, &lossy, &exact, Policy::CorrectedGrace);
        assert!(
            matches!(ob.decision, Decision::Grace { .. }),
            "grace policy: the same moderate breach feeds the fit"
        );
        assert_eq!(c2.graces_of(0x13), 1, "grace must be counted");
    }

    #[test]
    fn catastrophic_breach_latches_before_arming() {
        // A 1.5× scale (rel-RMS 0.5 ≫ CATASTROPHIC_RMS 0.1): the grace
        // policy must latch at sample 0 — the grace protects only the
        // correctable band.
        let c = Corrector::new();
        let n = MIN_WINDOW_PAIRS;
        let exact: Vec<f32> = (0..n)
            .map(|i| 0.5 + ((i % 11) as f32 * 0.03).sin())
            .collect();
        let lossy: Vec<f32> = exact.iter().map(|e| e * 1.5).collect();
        let ob = c.observe(0x14, &lossy, &exact, Policy::CorrectedGrace);
        assert!(
            matches!(ob.decision, Decision::Latch { div, corrected: false } if div >= CATASTROPHIC_RMS),
            "catastrophic drift must latch immediately (div={:?})",
            ob.decision
        );
    }

    #[test]
    fn armed_grace_posture_adjudicates_on_corrected() {
        // After arming, the grace policy's decision reads the corrected
        // divergence: a moderate uncorrected breach with a good fit is a
        // Clean verdict (the corrected output is under the center).
        let c = Corrector::new();
        let fam = 0x15;
        let n = MIN_WINDOW_PAIRS;
        let exact: Vec<f32> = (0..n)
            .map(|i| 0.5 + ((i % 11) as f32 * 0.03).sin())
            .collect();
        let lossy: Vec<f32> = exact.iter().map(|e| e * 1.02).collect();
        // Sample 0: grace (arming).
        let ob = c.observe(fam, &lossy, &exact, Policy::CorrectedGrace);
        assert!(matches!(ob.decision, Decision::Grace { .. }));
        assert!(c.fit_of(fam).is_some(), "armed after sample 0");
        // Sample 1: armed → corrected div ~1e-7 → Clean{corrected: true}.
        let ob = c.observe(fam, &lossy, &exact, Policy::CorrectedGrace);
        assert!(
            matches!(ob.decision, Decision::Clean { corrected: true, div } if div < 1.0e-4),
            "armed corrected posture must clean-adjudicate a fitted scale drift: {:?}",
            ob.decision
        );
    }

    #[test]
    fn determinism_two_instances_bit_identical() {
        let n = MIN_WINDOW_PAIRS;
        let exact: Vec<f32> = (0..n)
            .map(|i| 0.5 + ((i % 13) as f32 * 0.033).sin())
            .collect();
        let scales = [1.01f32, 1.02, 1.03];
        let a = Corrector::new();
        let b = Corrector::new();
        for s in scales {
            let lossy: Vec<f32> = exact.iter().map(|e| e * s).collect();
            let oa = a.observe(0x11, &lossy, &exact, Policy::CorrectedGrace);
            let ob_ = b.observe(0x11, &lossy, &exact, Policy::CorrectedGrace);
            assert_eq!(
                oa.fit.map(|f| f.lambda.to_bits()),
                ob_.fit.map(|f| f.lambda.to_bits()),
                "λ not bit-identical across instances"
            );
            assert_eq!(
                oa.fit.map(|f| f.mu.to_bits()),
                ob_.fit.map(|f| f.mu.to_bits()),
                "μ not bit-identical across instances"
            );
            if let (Some(da), Some(db)) = (oa.corrected_div, ob_.corrected_div) {
                assert_eq!(da.to_bits(), db.to_bits());
            }
        }
    }

    #[test]
    fn corrected_divergence_math_pins() {
        // Identical pairs → exactly 0.
        let v = vec![1.0f32, 2.0, 3.0, 4.0];
        let d = corrected_divergence(&v, &v, 1.0, 0.0);
        assert_eq!(d, 0.0);
        // NaN exact → NaN (fail-closed even through the correction lane).
        let mut bad = v.clone();
        bad[2] = f32::NAN;
        let d = corrected_divergence(&v, &bad, 1.0, 0.0);
        assert!(d.is_nan());
        // Known affine: exact = (2, 4), lossy = (1, 2), (λ, μ) = (2, 0)
        // → residual 0.
        let d = corrected_divergence(&[1.0, 2.0], &[2.0, 4.0], 2.0, 0.0);
        assert_eq!(d, 0.0);
        // All-zero exact: the DIV_EPS guard keeps it finite.
        let d = corrected_divergence(&[0.0, 0.0], &[0.0, 0.0], 1.0, 0.0);
        assert!(d.is_finite() && d >= 0.0);
        // uncorrected_divergence: identical pairs → 0; the affine sibling.
        assert_eq!(uncorrected_divergence(&v, &v), 0.0);
    }

    #[test]
    fn family_report_renders() {
        let c = Corrector::new();
        assert!(c.family_report(0x99).is_none());
        let n = MIN_WINDOW_PAIRS;
        let exact: Vec<f32> = (0..n)
            .map(|i| 0.5 + ((i % 7) as f32 * 0.04).sin())
            .collect();
        let lossy: Vec<f32> = exact.iter().map(|e| e * 1.01).collect();
        c.observe(0x99, &lossy, &exact, Policy::CorrectedGrace);
        let row = c.family_report(0x99).expect("report after admission");
        assert!(row.contains("window="), "row: {row}");
        assert!(row.contains("admissions=1"), "row: {row}");
        assert!(row.contains("grace="), "row: {row}");
    }
}
