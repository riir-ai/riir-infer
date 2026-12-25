//! Issue 1364 T1 — the pre-registered pair-level drift fixture corpus.
//!
//! The corpus the drift-correct GOAT cell (T4) is adjudicated against,
//! landed BEFORE the fit core (T2) so the generator cannot be rigged in
//! the correction's favor: each shape's `(lossy, exact)` pair stream is
//! defined here against the drift CLASS alone, and each shape carries a
//! pre-registered verdict ([`ExpectedVerdict`], the issue-1364 T4 text)
//! the T4 cell asserts — never re-derived from an implementation run.
//!
//! Determinism: seeded splitmix64 (the fixture house law — no RNG, no
//! HashMap iteration); two runs are bit-identical (test-pinned in
//! `tests/i1364_drift_fixture_corpus.rs`). Pure CPU, zero GPU types: the
//! corpus adjudicates the fit MATH, not the device path (T5 is the rig
//! cell's job). The `(λ, μ)` oracle lives in the TEST (an independent
//! closed-form adjudicator), never here — the corpus must not depend on
//! the code it adjudicates.
//!
//! Shapes (the issue-1364 T1 pre-registration):
//! - [`DriftShape::Scale`] — `lossy = s·exact`, `s ≠ 1`: a pure scale
//!   drift the scalar pair `(1/s, 0)` absorbs exactly → NO demote.
//! - [`DriftShape::Offset`] — `lossy = exact + b`: a pure offset the
//!   pair `(1, −b)` absorbs → NO demote; the `μ = 0` ablation arm MAY
//!   demote (scale-only cannot absorb additive bias — not pinned).
//! - [`DriftShape::ShapeWise`] — `lossy = exact + c_i`,
//!   `c_i = b·sin(2πi/period)`: structured error NO single `(λ, μ)`
//!   absorbs (the best scalar fit leaves ≈ b/√2 RMS residual) → MUST
//!   demote (the correctness-bearing negative).
//! - [`DriftShape::Poison`] — the exact sample carries NaN: fail-closed
//!   breach under BOTH postures → MUST demote; the non-finite admission
//!   skip is counted, never a silent zero.
//! - [`DriftShape::Clean`] — no drift: the control arm (both postures
//!   stay clean; the fit reads `(1, 0)`).

/// The corpus seed (the issue number, salted per sampled dispatch — each
/// dispatch is an independent draw from the same drift class).
pub const CORPUS_SEED: u64 = 0x1364_0000_0000_0001;

/// Scale drift magnitude. `|s − 1| = 2e-2` sits well above
/// `drift_guard::DIV_CENTER` (3e-3), so the incumbent MUST demote on the
/// uncorrected divergence while the corrected pair absorbs the drift.
pub const SCALE_S: f32 = 1.02;

/// Offset drift magnitude. `b / rms(exact) ≈ 4.5e-2` — same demote
/// premise as the scale arm.
pub const OFFSET_B: f32 = 0.05;

/// Shape-wise error magnitude: `b/√2 / rms(exact) ≈ 1.3e-2` — the
/// residual the best scalar fit CANNOT remove, above the center.
pub const SHAPE_B: f32 = 0.02;

/// The shape-wise error's period (cycles per sampled dispatch must be
/// whole so the error mean over the sample is ~0 — the fit's μ must not
/// accidentally absorb the shape by soaking a nonzero mean).
pub const SHAPE_PERIOD: usize = 64;

/// The exact signal's mean (keeps `Σ lossy` nonzero so the joint
/// `(λ, μ)` solve is exercised — a zero-mean signal would let a
/// scale-only fit pass the offset arm by accident).
pub const SIGNAL_MEAN: f64 = 0.5;

/// One sampled dispatch's worth of (lossy, exact) pairs.
#[derive(Debug, Clone, PartialEq)]
pub struct PairStream {
    pub lossy: Vec<f32>,
    pub exact: Vec<f32>,
}

/// The four drift shapes of the pre-registration + the clean control arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriftShape {
    Scale,
    Offset,
    ShapeWise,
    Poison,
    Clean,
}

/// All corpus shapes (the EXPECTATIONS table's population).
pub const ALL_SHAPES: [DriftShape; 5] = [
    DriftShape::Scale,
    DriftShape::Offset,
    DriftShape::ShapeWise,
    DriftShape::Poison,
    DriftShape::Clean,
];

/// The pre-registered per-shape verdict (the issue-1364 T4 text, pinned
/// at registration time from the drift CLASS — never from a run).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpectedVerdict {
    /// The scalar pair absorbs the drift: the corrected arm must NOT demote.
    NoDemote,
    /// No scalar pair absorbs: BOTH arms must demote.
    Demote,
    /// The `(λ, μ)` fit may absorb; the `μ = 0` ablation arm MAY demote
    /// (pre-registered expectation: scale-only cannot absorb additive
    /// bias — direction deliberately not pinned).
    NoDemoteMuZeroMayDemote,
    /// Fail-closed poison: MUST demote; the non-finite admission skip is
    /// counted loud.
    PoisonDemote,
}

/// One pre-registered row of the verdict table.
#[derive(Debug, Clone, Copy)]
pub struct ShapeExpectation {
    pub shape: DriftShape,
    pub verdict: ExpectedVerdict,
}

/// The registration of record (T1): the T4 GOAT cell asserts THIS table.
pub const EXPECTATIONS: &[ShapeExpectation] = &[
    ShapeExpectation {
        shape: DriftShape::Scale,
        verdict: ExpectedVerdict::NoDemote,
    },
    ShapeExpectation {
        shape: DriftShape::Offset,
        verdict: ExpectedVerdict::NoDemoteMuZeroMayDemote,
    },
    ShapeExpectation {
        shape: DriftShape::ShapeWise,
        verdict: ExpectedVerdict::Demote,
    },
    ShapeExpectation {
        shape: DriftShape::Poison,
        verdict: ExpectedVerdict::PoisonDemote,
    },
    ShapeExpectation {
        shape: DriftShape::Clean,
        verdict: ExpectedVerdict::NoDemote,
    },
];

/// Deterministic splitmix64 (the fixture house law).
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform [0, 1).
    pub fn next_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    /// Standard normal via Box-Muller (deterministic given the stream).
    pub fn next_normal(&mut self) -> f64 {
        let u1 = self.next_unit().max(1.0e-12);
        let u2 = self.next_unit();
        (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos()
    }
}

/// Generate one sampled dispatch's pairs for `shape`. `salt` varies per
/// sampled dispatch (`CORPUS_SEED + k`) — every dispatch is an
/// independent draw from the SAME drift class (the window's premise:
/// the fit must generalize across draws, not memorize one).
pub fn gen_sample(shape: DriftShape, n_pairs: usize, salt: u64) -> PairStream {
    let mut rng = SplitMix64::new(CORPUS_SEED ^ salt);
    let mut exact = Vec::with_capacity(n_pairs);
    let mut lossy = Vec::with_capacity(n_pairs);
    for i in 0..n_pairs {
        let e = (SIGNAL_MEAN + rng.next_normal()) as f32;
        let l = match shape {
            DriftShape::Scale => e * SCALE_S,
            DriftShape::Offset => e + OFFSET_B,
            DriftShape::ShapeWise => {
                e + SHAPE_B * (i as f32 / SHAPE_PERIOD as f32 * core::f32::consts::TAU).sin()
            }
            DriftShape::Poison | DriftShape::Clean => e,
        };
        exact.push(e);
        lossy.push(l);
    }
    if shape == DriftShape::Poison {
        exact[n_pairs / 2] = f32::NAN;
    }
    PairStream { lossy, exact }
}
