//! Issue 1255 T3 — the SNMF group-candidate confirmation GOAT decision layer.
//!
//! PURE decision layer: joins each arm's nominated (layer, column) set
//! against the completed interventional census table (Issue 1241 base
//! sweep, the confirmation oracle — deterministic per-candidate verdicts
//! at the pinned floor/band posture), computes per-arm confirmation
//! densities, the two deciding ratios, their seeded-bootstrap 95% lower
//! bounds, and applies the issue's PRE-STATED bars verbatim:
//!
//! - primary arm (a) ≥ 2× confirmation density vs (b);
//! - primary arm (a) ≥ 1.25× density vs (c);
//! - bootstrap LCL95 > 1.0 on BOTH deciding comparisons;
//! - ≥ [`MIN_CONFIRMATIONS`] interventional confirmations per deciding
//!   arm (fewer on ANY deciding arm → UNDECIDED, never PASS);
//! - failing EITHER deciding comparison → NEGATIVE (one clear failure
//!   decides; UNDECIDED elsewhere never rescues).
//!
//! Bootstrap form (pre-registered): PARAMETRIC — 10k resamples, each
//! resample drawing both arms' confirmation counts as Binomial(nominees,
//! measured density) through the seeded stream, ratio percentile LCL at
//! the 2.5th point. The arms are disjoint candidate sets, so per-arm
//! independence holds by construction; at n ≥ 30 per deciding arm the
//! parametric form is isomorphic to the nominee resample at this
//! resolution and keeps the layer pure (no oracle re-evaluation).
//!
//! Determinism (Issue 940 law): every fold sequential in a fixed order;
//! the bootstrap is SplitMix64 keyed on the caller-provided digest — no
//! unseeded-global draw anywhere. No I/O, no feature gates, no GPU.

/// Pre-registered confirmation floor per DECIDING arm (the issue's T3
/// row; the sibling lane's 1250 leg-2 reading — confirmed candidates,
/// never attempts).
pub const MIN_CONFIRMATIONS: usize = 30;

/// Pre-registered deciding bars (the issue's T3 row, verbatim).
pub const BAR_A_VS_B: f64 = 2.0;
pub const BAR_A_VS_C: f64 = 1.25;
/// Bootstrap resample count (pinned).
pub const BOOTSTRAP_RESAMPLES: usize = 10_000;

/// One arm's nominee set joined against the table.
#[derive(Clone, Debug, PartialEq)]
pub struct ArmConfirm {
    /// Arm name ("a" / "b" / "c" / "d").
    pub name: &'static str,
    /// Nominees AFTER dedupe (first occurrence by the caller's rank
    /// order — the dedupe law lives with the nomination, the density
    /// reads the deduped set).
    pub nominees: usize,
    /// Nominees BEFORE dedupe (disclosed when they differ).
    pub nominated: usize,
    /// SwitchFound verdicts among the nominees.
    pub confirmed: usize,
    /// confirmed / nominees (0 when the deduped set is empty).
    pub density: f64,
}

/// The deciding comparison's readout.
#[derive(Clone, Debug, PartialEq)]
pub struct Comparison {
    /// Density ratio (a / other).
    pub ratio: f64,
    /// Seeded-bootstrap 95% lower bound on the ratio.
    pub lcl95: f64,
    /// Cross-check: Wilson-95%-LCL of arm (a)'s proportion ÷ the other
    /// arm's point density (the 1250 leg-2 form, one-sided).
    pub wilson_crosscheck: f64,
    /// ratio ≥ bar.
    pub bar_met: bool,
    /// lcl95 > 1.0.
    pub lcl_met: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum T3Verdict {
    /// Every deciding bar met on ≥-floor support. (T4 opens.)
    Pass,
    /// At least one deciding comparison failed where it ran.
    Negative { failed: Vec<&'static str> },
    /// A deciding arm sat under the confirmation floor.
    Undecided { short: Vec<&'static str> },
}

pub struct T3Outcome {
    pub a: ArmConfirm,
    pub b: ArmConfirm,
    pub c: ArmConfirm,
    pub d: ArmConfirm,
    pub vs_b: Comparison,
    pub vs_c: Comparison,
    pub verdict: T3Verdict,
    /// Bootstrap parameters echo (provenance).
    pub resamples: usize,
    pub seed: u64,
}

/// A nominee as the join sees it: the census table's (layer, column).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Nominee {
    pub layer: u8,
    pub column: u32,
}

/// The confirmation oracle: `oracle(nominee) == true` iff the completed
/// table's verdict for that candidate is SwitchFound.
pub type Oracle<'a> = dyn Fn(Nominee) -> bool + 'a;

/// SplitMix64 — the workspace's stateless seeded stream (the T2 control
/// convention; never an unseeded-global draw).
pub struct SplitMix64(pub u64);

impl SplitMix64 {
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49B1_3311_1E85);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// Wilson 95% bounds on a proportion (z = 1.959964; the 1250 leg-2 form).
fn wilson(n: usize, p: usize) -> (f64, f64) {
    let z = 1.959_964_f64;
    let n = n as f64;
    let p = p as f64;
    let center = (p + z * z / 2.0) / (n + z * z);
    let half = z * (p * (n - p) / n / n + z * z / 4.0).sqrt() / (n + z * z);
    ((center - half).max(0.0), (center + half).min(1.0))
}

fn arm_confirm(
    name: &'static str,
    nominated: usize,
    set: &[Nominee],
    oracle: &Oracle,
) -> ArmConfirm {
    let mut seen = std::collections::BTreeSet::new();
    let mut nominees = 0usize;
    let mut confirmed = 0usize;
    for cand in set {
        if seen.insert(*cand) {
            nominees += 1;
            if oracle(*cand) {
                confirmed += 1;
            }
        }
    }
    let density = if nominees == 0 {
        0.0
    } else {
        confirmed as f64 / nominees as f64
    };
    ArmConfirm {
        name,
        nominees,
        nominated,
        confirmed,
        density,
    }
}

/// Run the pre-registered decision. Each slice is one arm's nominees IN
/// RANK ORDER (the dedupe keeps first occurrence). `seed` keys the
/// bootstrap (digest-keyed at the call site).
pub fn run_confirm(
    order_a: &[Nominee],
    order_b: &[Nominee],
    order_c: &[Nominee],
    order_d: &[Nominee],
    oracle: &Oracle,
    seed: u64,
) -> T3Outcome {
    let a = arm_confirm("a", order_a.len(), order_a, oracle);
    let b = arm_confirm("b", order_b.len(), order_b, oracle);
    let c = arm_confirm("c", order_c.len(), order_c, oracle);
    let d = arm_confirm("d", order_d.len(), order_d, oracle);

    let vs_b = comparison(&a, &b, BAR_A_VS_B, seed);
    let vs_c = comparison(&a, &c, BAR_A_VS_C, seed);

    // Floors: every DECIDING arm ((a), (b), (c)) at ≥ MIN_CONFIRMATIONS.
    // (d) is the floor control — never deciding, never floored.
    let mut short = Vec::new();
    if a.confirmed < MIN_CONFIRMATIONS {
        short.push("a");
    }
    if b.confirmed < MIN_CONFIRMATIONS {
        short.push("b");
    }
    if c.confirmed < MIN_CONFIRMATIONS {
        short.push("c");
    }

    let verdict = if !short.is_empty() {
        T3Verdict::Undecided { short }
    } else {
        let mut failed = Vec::new();
        if !vs_b.bar_met || !vs_b.lcl_met {
            failed.push("a_vs_b");
        }
        if !vs_c.bar_met || !vs_c.lcl_met {
            failed.push("a_vs_c");
        }
        if failed.is_empty() {
            T3Verdict::Pass
        } else {
            T3Verdict::Negative { failed }
        }
    };

    T3Outcome {
        a,
        b,
        c,
        d,
        vs_b,
        vs_c,
        verdict,
        resamples: BOOTSTRAP_RESAMPLES,
        seed,
    }
}

fn comparison(a: &ArmConfirm, other: &ArmConfirm, bar: f64, seed: u64) -> Comparison {
    let ratio = if other.density > 0.0 {
        a.density / other.density
    } else if a.density > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };
    let lcl95 = bootstrap_lcl(a, other, seed);
    let (la, _) = wilson(a.nominees, a.confirmed);
    let wilson_crosscheck = if other.density > 0.0 {
        la / other.density
    } else {
        f64::INFINITY
    };
    Comparison {
        ratio,
        lcl95,
        wilson_crosscheck,
        bar_met: ratio >= bar,
        lcl_met: lcl95 > 1.0,
    }
}

/// Seeded parametric bootstrap on the density ratio: each resample draws
/// both arms' confirmation counts as Binomial(nominees, measured
/// density) through one seeded stream (exact u64-threshold Bernoulli
/// draws — no float modulo), recomputes the ratio; LCL = the 2.5th
/// percentile of the ratio distribution. A resample with a zero baseline
/// density reads 0/0 → 0 (the conservative convention — it can only
/// push the LCL down).
fn bootstrap_lcl(a: &ArmConfirm, other: &ArmConfirm, seed: u64) -> f64 {
    let mut rng = SplitMix64(seed);
    let thresh_a = (a.density * u64::MAX as f64).min(u64::MAX as f64) as u128;
    let thresh_b = (other.density * u64::MAX as f64).min(u64::MAX as f64) as u128;
    let mut ratios = vec![0.0f64; BOOTSTRAP_RESAMPLES];
    for r in ratios.iter_mut() {
        let ca = (0..a.nominees)
            .filter(|_| {
                let draw = rng.next_u64() as u128;
                draw < thresh_a
            })
            .count();
        let cb = (0..other.nominees)
            .filter(|_| {
                let draw = rng.next_u64() as u128;
                draw < thresh_b
            })
            .count();
        let da = ca as f64 / a.nominees.max(1) as f64;
        let db = cb as f64 / other.nominees.max(1) as f64;
        *r = if db > 0.0 {
            da / db
        } else if da > 0.0 {
            f64::INFINITY
        } else {
            0.0
        };
    }
    ratios.sort_by(|x, y| x.total_cmp(y));
    let idx = ((BOOTSTRAP_RESAMPLES as f64 * 0.025) as usize).min(BOOTSTRAP_RESAMPLES - 1);
    ratios[idx]
}
