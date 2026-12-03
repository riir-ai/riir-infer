//! The target-geometry T5 subspace-ablation arm (riir-infer Issue 1270,
//! deferred until T1–T4 green — they are, `004b074d`): the swap-collapse
//! provenance read. The paper's 49%→2% collapse (arXiv:2611.38504) is an
//! INFERENCE-time result; this arm prices whether the target-geometry
//! READ-OUT subspace is LOCALIZABLE in our checkpoints — diagnostic only,
//! report-only, offline by construction, never a serving path.
//!
//! # Reading of the issue's two modes (derive, never invent)
//!
//! - **Project out** — remove the CKA-matched target directions from the
//!   residual states. Those directions are the top left singular vectors of
//!   the centred cross-covariance `C = Hcᵀ Fc` (d × df): the singular
//!   spectrum of `C` partitions the CKA numerator exactly, so removing the
//!   top-r of them removes that share of the relation carrier (`P_⊥C` has
//!   Frobenius norm² `‖C‖²_F − Σ_{i≤r} σ_i²` — the fixture's exact law).
//! - **Cross-substitute** — the CARRIER reading: remove the target
//!   directions and add the residual's component along the FOREIGN
//!   concept's matched directions of the same rank (the state-space
//!   analogue of the paper's swapping another concept's coordinates; the
//!   coordinate-substitution reading is already the T4 shuffled-target
//!   control). Requires a second concept's store — typed refusal otherwise.
//!
//! The control band is the 1241/neuron_census matched-random pattern: the
//! same procedure with RANDOM orthonormal frames of the same rank, drawn
//! per candidate (stateless SplitMix64 keyed on the probe digest + record
//! identity + control index — draw history must not matter, kill/resume
//! bit-identity is the G1 law). [`MIN_CONTROLS`] pins the band floor; a
//! thinner band refuses at parse.
//!
//! # The dose
//!
//! The dose is the removed RANK `r ∈ 1..=rank(C)` — bounded by the target's
//! own width (2 for the months circle, ≤ 11 for the helices), so the 1241
//! `min_doses ≥ 5` floor does not transfer; the ladder runs to the carrier
//! rank instead. Mode-2 records stop at `min(df, df_foreign)`.
//!
//! # Metrics (both per record)
//!
//! - `ablated_geometry_cka` — `CKA(H_ablated, F)`, the geometry collapse.
//! - `ablated_read_cka` — the T4 held-out cross-fit read-out refitted on
//!   the ablated states (SAME folds — folds key on the probe digest), read
//!   against the clean target: the probe-read collapse. The matched-random
//!   band is priced on THIS metric only (the candidate metric; geometry
//!   per-control would add 20× O(n·d²) work for no extra content).
//!
//! Dominance (rendered, never stored): `(intact − ablated) /
//! max(intact − control_max, 1e-9)` — target effect over the WORST
//! matched-random control effect, the conservative band edge.
//!
//! # The forward-injection arm (Issue 1274 T1, feature `ablation_forward`)
//!
//! The T5 arm above ablates POST-HOC on captured states (the census's own
//! posture). The paper's posture is intervention at inference time:
//! [`ForwardHook`] carries the matched directions + the clean-store means
//! into the forward, and the `batched_mlp` hook site (the
//! `census_column_scale` precedent) projects EVERY prompt row onto the
//! complement of the directions at the hook layer's boundary — the same
//! post-residual point the capture sink reads, and it fires BEFORE the
//! sink, so a capture pass over a hooked forward records the ablated
//! boundary states. [`project_into`] is the shared arithmetic for both
//! postures, so the boundary rows of a hooked forward are BIT-IDENTICAL
//! to the post-hoc projection of the clean rows (the T2 parity anchor);
//! everything DOWNSTREAM diverges — layer-norm renormalization and
//! attention consume the ablated stream in-forward — and that divergence
//! is the posture finding, never a silent one. The hook allocates
//! nothing on the armed path (row scratch + output are ctx-owned); the
//! `PrefillContext` field and the site are cfg-gated so a default build
//! compiles them out entirely; unarmed forwards are byte-identical.

use anyhow::{Context as _, Result, bail};

use crate::alignment_census_fixture::SplitMix64;
use crate::target_geometry_census::{
    Concept, ConceptStore, Cursor, ItemReadout, SelfReadFit, self_read_folds, target_matrix,
};
use katgpt_core::data_probe::{LinearCkaScratch, linear_cka_into};

/// Domain tag hashed into every control draw's seed — a SEPARATE stream
/// from every census/readiness draw (the FOLD_SEED_TAG pattern).
const ABLATION_SEED_TAG: u64 = 0x1270_7505_AB1E_0000;
/// Fewest matched-random controls pricing a band (the 1241 20-control-band
/// pattern; the payload refuses a thinner band at parse — never a quiet 3).
pub const MIN_CONTROLS: usize = 20;
/// Default control count.
pub const DEFAULT_CONTROLS: usize = MIN_CONTROLS;
/// The paper's swap collapse (arXiv:2611.38504): substituting another
/// concept's coordinates drops the read 49% → 2%. PROVENANCE only —
/// rendered beside the mode-2 rows, never a measured-here claim.
pub const PAPER_SWAP_COLLAPSE: (f64, f64) = (0.49, 0.02);
/// Singular-value floor for a direction to count as carrier: `σ_i >
/// CARRIER_SIGMA_REL × σ₁`. Directions at/below it are dropped — the
/// carrier rank is the honest rank of `C`, not the target's width.
const CARRIER_SIGMA_REL: f64 = 1e-6;

/// The typed ablation refusals (loud, never a silent zero reading).
#[derive(Clone, Debug, PartialEq)]
pub enum AblationRefusal {
    /// No concept-foreign store in the run — mode 2 is unpriced.
    NoForeignStore { concept: &'static str },
    /// The cross-covariance carries no relation carrier (σ₁ ≈ 0 — e.g.
    /// item-constant states): no directions to ablate.
    NoRelationCarrier { concept: &'static str },
    /// The intact (pre-ablation) cross-fit read-out has a degenerate fold.
    IntactFoldDegenerate { depth_frac_x1000: u32 },
    /// An ablated state batch refits to a degenerate fold.
    AblatedFoldDegenerate { depth_frac_x1000: u32, mode_id: u8 },
    /// A matched-random control frame could not be orthonormalized.
    ControlFrameDegenerate { rank: u8 },
    /// A matched-random control refit is degenerate — a band hole is a
    /// refusal, never a skipped control.
    ControlFoldDegenerate { depth_frac_x1000: u32, rank: u8 },
    /// A state batch was never validated (run AFTER `run_census`, which
    /// validates first): non-finite values.
    UnvalidatedStore { concept: &'static str },
    /// `layers` does not match the store's depth count.
    DepthMismatch { concept: &'static str },
}

impl std::fmt::Display for AblationRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoForeignStore { concept } => write!(
                f,
                "{concept}: the foreign-substitute mode needs a SECOND concept's store in the \
                 same run (run --concept all, or disable the foreign mode explicitly)"
            ),
            Self::NoRelationCarrier { concept } => write!(
                f,
                "{concept}: the cross-covariance with the target carries no carrier \
                 (σ₁ below the carrier floor) — no directions to ablate"
            ),
            Self::IntactFoldDegenerate { depth_frac_x1000 } => write!(
                f,
                "intact cross-fit read-out degenerate at depth {depth_frac_x1000}/1000"
            ),
            Self::AblatedFoldDegenerate {
                depth_frac_x1000,
                mode_id,
            } => write!(
                f,
                "ablated states (mode {mode_id}) refit degenerate at depth \
                 {depth_frac_x1000}/1000"
            ),
            Self::ControlFrameDegenerate { rank } => {
                write!(f, "matched-random control frame degenerate at rank {rank}")
            }
            Self::ControlFoldDegenerate {
                depth_frac_x1000,
                rank,
            } => write!(
                f,
                "matched-random control refit degenerate at depth {depth_frac_x1000}/1000 \
                 rank {rank} — a band hole is a refusal, never a skipped control"
            ),
            Self::UnvalidatedStore { concept } => write!(
                f,
                "{concept}: run_ablation needs run_census-validated stores (finite, \
                 non-zero centred energy at every depth)"
            ),
            Self::DepthMismatch { concept } => {
                write!(f, "{concept}: layers length != the store's depth count")
            }
        }
    }
}

impl std::error::Error for AblationRefusal {}

/// Ablation mode (the wire id).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AblationMode {
    /// Project the matched target directions OUT of the states.
    TargetProjectOut = 0,
    /// Remove the target directions, add the residual's component along the
    /// FOREIGN concept's matched directions (the carrier-substitution
    /// reading).
    ForeignSubstitute = 1,
}

impl AblationMode {
    pub fn from_id(id: u8) -> Option<Self> {
        match id {
            0 => Some(Self::TargetProjectOut),
            1 => Some(Self::ForeignSubstitute),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::TargetProjectOut => "project-out",
            Self::ForeignSubstitute => "foreign-sub",
        }
    }
}

/// One ablation record (payload v3 trailing section, fixed 61-byte row).
#[derive(Clone, Debug, PartialEq)]
pub struct AblationRecord {
    pub concept: Concept,
    pub readout: ItemReadout,
    pub depth_frac_x1000: u32,
    pub layer: u16,
    pub mode: AblationMode,
    /// Mode 2 only: the substituted carrier's concept.
    pub foreign_concept: Option<Concept>,
    /// The removed rank `r` (mode 2 adds back at the same rank).
    pub rank_removed: u8,
    /// Held-out read-out CKA on the UNablated states (the intact baseline;
    /// recomputed here so the record is self-contained).
    pub intact_read_cka: f64,
    /// Held-out read-out CKA on the ablated states.
    pub ablated_read_cka: f64,
    /// `CKA(H_ablated, F)` — the geometry collapse (secondary metric).
    pub ablated_geometry_cka: f64,
    /// The matched-random band on the read metric at the same rank, same
    /// procedure (min / mean / max over the controls).
    pub control_min: f64,
    pub control_max: f64,
    pub control_mean: f64,
    pub n_controls: u16,
}

impl AblationRecord {
    /// The conservative dominance ratio (rendered only, never stored):
    /// target effect over the WORST control effect.
    pub fn dominance(&self) -> f64 {
        let denom = (self.intact_read_cka - self.control_max).max(1e-9);
        (self.intact_read_cka - self.ablated_read_cka) / denom
    }

    pub(crate) fn put(&self, b: &mut Vec<u8>) {
        b.push(self.concept.id());
        b.push(self.readout.id());
        b.extend_from_slice(&self.depth_frac_x1000.to_le_bytes());
        b.extend_from_slice(&self.layer.to_le_bytes());
        b.push(self.mode as u8);
        b.push(self.foreign_concept.map_or(0, Concept::id));
        b.push(self.rank_removed);
        for v in [
            self.intact_read_cka,
            self.ablated_read_cka,
            self.ablated_geometry_cka,
            self.control_min,
            self.control_max,
            self.control_mean,
        ] {
            b.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        b.extend_from_slice(&self.n_controls.to_le_bytes());
    }

    /// Parse one record; the structural laws re-run at parse (a tampered
    /// band, a thin control count, or a foreign id on mode 0 refuses loud).
    pub(crate) fn parse(c: &mut Cursor<'_>) -> Result<Self> {
        let Some(concept) = Concept::from_id(c.u8()?) else {
            bail!("CGEO ablation: unknown concept id");
        };
        let Some(readout) = ItemReadout::from_id(c.u8()?) else {
            bail!("CGEO ablation: unknown readout id");
        };
        let depth_frac_x1000 = c.u32()?;
        let layer = c.u16()?;
        let Some(mode) = AblationMode::from_id(c.u8()?) else {
            bail!("CGEO ablation: unknown mode id");
        };
        let foreign_raw = c.u8()?;
        let foreign_concept = match foreign_raw {
            0 => None,
            x => Some(Concept::from_id(x).context("CGEO ablation: unknown foreign concept id")?),
        };
        let rank_removed = c.u8()?;
        let intact = c.f64()?;
        let ablated = c.f64()?;
        let geo = c.f64()?;
        let cmin = c.f64()?;
        let cmax = c.f64()?;
        let cmean = c.f64()?;
        let n_controls = c.u16()?;
        if rank_removed == 0 {
            bail!("CGEO ablation: rank_removed must be ≥ 1");
        }
        match (mode, foreign_concept) {
            (AblationMode::TargetProjectOut, None) => {}
            (AblationMode::ForeignSubstitute, Some(fc)) if fc != concept => {}
            (AblationMode::ForeignSubstitute, _) => bail!(
                "CGEO ablation: foreign-substitute record without a foreign concept distinct \
                 from the record's own"
            ),
            (AblationMode::TargetProjectOut, Some(_)) => {
                bail!("CGEO ablation: foreign concept set on a project-out record")
            }
        }
        for v in [intact, ablated, geo, cmin, cmax, cmean] {
            if !v.is_finite() || !(-1e-9..=1.0 + 1e-9).contains(&v) {
                bail!("CGEO ablation: CKA value {v} outside [0, 1]");
            }
        }
        if usize::from(n_controls) < MIN_CONTROLS {
            bail!(
                "CGEO ablation: {n_controls} controls < MIN_CONTROLS {MIN_CONTROLS} — a band \
                 this thin prices nothing"
            );
        }
        // The mean of values within [min, max] stays within up to fp
        // rounding — allow one ulp-scale tolerance, never a real excursion.
        if cmean < cmin - 1e-12 || cmean > cmax + 1e-12 {
            bail!("CGEO ablation: control mean {cmean} outside its own band [{cmin}, {cmax}]");
        }
        Ok(Self {
            concept,
            readout,
            depth_frac_x1000,
            layer,
            mode,
            foreign_concept,
            rank_removed,
            intact_read_cka: intact,
            ablated_read_cka: ablated,
            ablated_geometry_cka: geo,
            control_min: cmin,
            control_max: cmax,
            control_mean: cmean,
            n_controls,
        })
    }
}

/// Ablation configuration.
#[derive(Clone, Debug)]
pub struct AblationConfig {
    /// Matched-random controls per band (`≥ MIN_CONTROLS`).
    pub controls: usize,
    /// Price the foreign-substitute mode (needs a second concept's store).
    pub foreign_mode: bool,
}

impl Default for AblationConfig {
    fn default() -> Self {
        Self {
            controls: DEFAULT_CONTROLS,
            foreign_mode: true,
        }
    }
}

/// The centred cross-covariance Frobenius norm SQUARED of a validated batch
/// (f64 sequential folds) — the CKA numerator's scale and the fixture's
/// exact singular-mass law anchor.
pub fn cross_cov_frobenius_sq(h: &[f32], f: &[f64], n: usize, d: usize, df: usize) -> f64 {
    let mut mu_h = vec![0.0f64; d];
    for i in 0..n {
        for (m, &x) in mu_h.iter_mut().zip(&h[i * d..(i + 1) * d]) {
            *m += x as f64;
        }
    }
    mu_h.iter_mut().for_each(|m| *m /= n as f64);
    let mut mu_f = vec![0.0f64; df];
    for i in 0..n {
        for (m, &x) in mu_f.iter_mut().zip(&f[i * df..(i + 1) * df]) {
            *m += x;
        }
    }
    mu_f.iter_mut().for_each(|m| *m /= n as f64);
    let mut acc = 0.0f64;
    for j in 0..df {
        for p in 0..d {
            let mut dot = 0.0f64;
            for i in 0..n {
                let hv = h[i * d + p] as f64 - mu_h[p];
                let fv = f[i * df + j] - mu_f[j];
                dot += hv * fv;
            }
            acc += dot * dot;
        }
    }
    acc
}

/// The matched target directions: the left singular vectors of the centred
/// cross-covariance `C = Hcᵀ Fc` (d × df), descending σ. Exact up to the
/// Jacobi convergence floor; Gram–Schmidt (ascending index order) cleans fp
/// drift. Directions with `σ_i ≤ CARRIER_SIGMA_REL × σ₁` are dropped — the
/// returned list's length is the honest carrier rank, `sigma` its spectrum.
pub fn matched_directions(
    h: &[f32],
    f: &[f64],
    n: usize,
    d: usize,
    df: usize,
    concept: Concept,
) -> Result<(Vec<Vec<f64>>, Vec<f64>), AblationRefusal> {
    // Column means.
    let mut mu_h = vec![0.0f64; d];
    for i in 0..n {
        for (m, &x) in mu_h.iter_mut().zip(&h[i * d..(i + 1) * d]) {
            *m += x as f64;
        }
    }
    mu_h.iter_mut().for_each(|m| *m /= n as f64);
    let mut mu_f = vec![0.0f64; df];
    for i in 0..n {
        for (m, &x) in mu_f.iter_mut().zip(&f[i * df..(i + 1) * df]) {
            *m += x;
        }
    }
    mu_f.iter_mut().for_each(|m| *m /= n as f64);
    // C = Hcᵀ Fc (d × df), f64 sequential folds.
    let mut c = vec![0.0f64; d * df];
    for j in 0..df {
        for p in 0..d {
            let mut dot = 0.0f64;
            for i in 0..n {
                let hv = h[i * d + p] as f64 - mu_h[p];
                let fv = f[i * df + j] - mu_f[j];
                dot += hv * fv;
            }
            c[p * df + j] = dot;
        }
    }
    // G = CᵀC (df × df), then its eigen-decomposition (deterministic).
    let mut g = vec![0.0f64; df * df];
    for a in 0..df {
        for b in 0..=a {
            let mut dot = 0.0f64;
            for p in 0..d {
                dot += c[p * df + a] * c[p * df + b];
            }
            g[a * df + b] = dot;
            g[b * df + a] = dot;
        }
    }
    // Centred-energy anchors: the carrier floor is RELATIVE to the data's
    // own scale — σ₁ ≤ 1e-6 × ‖Hc‖·‖Fc‖ means the relation carries ≤ 1e-12
    // of the CKA numerator scale (f32-rounding residue class), no carrier.
    let mut h_frob2 = 0.0f64;
    for i in 0..n {
        for (m, &x) in mu_h.iter().zip(&h[i * d..(i + 1) * d]) {
            let v = x as f64 - m;
            h_frob2 += v * v;
        }
    }
    let mut f_frob2 = 0.0f64;
    for j in 0..df {
        for i in 0..n {
            let v = f[i * df + j] - mu_f[j];
            f_frob2 += v * v;
        }
    }
    let (lambdas, vecs) = sym_eigen_descending(&g, df);
    let sigma: Vec<f64> = lambdas.iter().map(|l| l.max(0.0).sqrt()).collect();
    let denom = h_frob2.sqrt() * f_frob2.sqrt();
    if sigma[0] <= 1e-6 * denom {
        return Err(AblationRefusal::NoRelationCarrier {
            concept: concept.label(),
        });
    }
    // Left singular vectors u_i = C v_i / σ_i, Gram–Schmidt ascending,
    // dropping the below-floor tail.
    let mut us: Vec<Vec<f64>> = Vec::with_capacity(df);
    for (i, &s) in sigma.iter().enumerate() {
        if s <= CARRIER_SIGMA_REL * sigma[0] {
            break;
        }
        let mut u: Vec<f64> = (0..d)
            .map(|p| {
                let mut dot = 0.0f64;
                for j in 0..df {
                    dot += c[p * df + j] * vecs[i][j];
                }
                dot / s
            })
            .collect();
        for q in &us {
            let proj: f64 = q.iter().zip(&u).map(|(a, b)| a * b).sum();
            for (x, qi) in u.iter_mut().zip(q) {
                *x -= proj * qi;
            }
        }
        let norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm <= 1e-10 {
            break; // fp-degenerate direction — the honest rank stops here
        }
        u.iter_mut().for_each(|x| *x /= norm);
        us.push(u);
    }
    if us.is_empty() {
        return Err(AblationRefusal::NoRelationCarrier {
            concept: concept.label(),
        });
    }
    Ok((us, sigma))
}

/// Cyclic Jacobi eigen-decomposition of a small symmetric matrix (k ≤ 16),
/// ascending (p, q) sweep order, f64 sequential folds — deterministic.
/// Returns eigenvalues DESCENDING (original-index tie-break) and the
/// matching eigenvectors (`vecs[j][i]` = component i of the vector for the
/// j-th returned eigenvalue).
fn sym_eigen_descending(g: &[f64], k: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut a = g.to_vec();
    let mut v = vec![0.0f64; k * k];
    for i in 0..k {
        v[i * k + i] = 1.0;
    }
    let scale = a
        .iter()
        .step_by(k + 1)
        .map(|x| x.abs())
        .fold(0.0f64, f64::max)
        .max(1e-300);
    for _sweep in 0..64 {
        let mut off = 0.0f64;
        for p in 0..k {
            for q in (p + 1)..k {
                off += a[p * k + q] * a[p * k + q];
            }
        }
        if off.sqrt() <= 1e-15 * scale {
            break;
        }
        for p in 0..k {
            for q in (p + 1)..k {
                let apq = a[p * k + q];
                if apq.abs() <= 1e-300 {
                    continue;
                }
                let theta = (a[q * k + q] - a[p * k + p]) / (2.0 * apq);
                let t = if theta >= 0.0 {
                    1.0 / (theta + (theta * theta + 1.0).sqrt())
                } else {
                    -1.0 / (-theta + (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for i in 0..k {
                    let aip = a[i * k + p];
                    let aiq = a[i * k + q];
                    a[i * k + p] = c * aip - s * aiq;
                    a[i * k + q] = s * aip + c * aiq;
                }
                for j in 0..k {
                    let apj = a[p * k + j];
                    let aqj = a[q * k + j];
                    a[p * k + j] = c * apj - s * aqj;
                    a[q * k + j] = s * apj + c * aqj;
                }
                for i in 0..k {
                    let vip = v[i * k + p];
                    let viq = v[i * k + q];
                    v[i * k + p] = c * vip - s * viq;
                    v[i * k + q] = s * vip + c * viq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&i, &j| {
        a[j * k + j]
            .partial_cmp(&a[i * k + i])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(i.cmp(&j))
    });
    let lambdas: Vec<f64> = order.iter().map(|&i| a[i * k + i]).collect();
    let vecs: Vec<Vec<f64>> = order
        .iter()
        .map(|&i| (0..k).map(|row| v[row * k + i]).collect())
        .collect();
    (lambdas, vecs)
}

/// A deterministic orthonormal r-frame in d dims (Gram–Schmidt over the
/// seeded gaussian stream; degenerate draws skipped, bounded retries).
pub fn random_frame(d: usize, r: usize, seed: u64) -> Result<Vec<Vec<f64>>, AblationRefusal> {
    let mut rng = SplitMix64(seed);
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(r);
    for _attempt in 0..(r + 64) {
        let mut v: Vec<f64> = (0..d).map(|_| rng.gaussian()).collect();
        for q in &cols {
            let proj: f64 = q.iter().zip(&v).map(|(a, b)| a * b).sum();
            for (x, qi) in v.iter_mut().zip(q) {
                *x -= proj * qi;
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-10 {
            v.iter_mut().for_each(|x| *x /= norm);
            cols.push(v);
            if cols.len() == r {
                return Ok(cols);
            }
        }
    }
    Err(AblationRefusal::ControlFrameDegenerate { rank: r as u8 })
}

/// Per-control seed: stateless, keyed on the probe digest + the record's
/// full identity + the control index (the 1241 law — draw history must not
/// matter; `sub` separates the two frames of a substitution control).
pub fn control_seed(
    probe_digest_hex: &str,
    depth_frac_x1000: u32,
    mode_id: u8,
    rank: u8,
    control: usize,
    sub: u8,
) -> u64 {
    let mut h = blake3::Hasher::new();
    h.update(b"CGEO-ABL");
    h.update(probe_digest_hex.as_bytes());
    h.update(&depth_frac_x1000.to_le_bytes());
    h.update(&[mode_id, rank, sub]);
    h.update(&(control as u64).to_le_bytes());
    h.update(&ABLATION_SEED_TAG.to_le_bytes());
    u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().expect("8 bytes"))
}

/// Project rows of `h` (f32) onto the complement of `remove` (and, when
/// `add` is given, add the residual's component along those directions),
/// keeping the per-feature mean. f64 arithmetic, one cast back. The rows
/// are independent — the per-row fold order is what both ablation postures
/// (T5 post-hoc and the 1274 forward hook) must share to stay bit-identical.
pub fn project_into(
    h: &[f32],
    mu_h: &[f64],
    remove: &[Vec<f64>],
    add: &[Vec<f64>],
    out: &mut Vec<f32>,
) {
    let mut scratch = Vec::new();
    project_into_scratch(h, mu_h, remove, add, out, &mut scratch);
}

/// [`project_into`] with a caller-owned row scratch — the forward hook's
/// zero-alloc path (the scratch carries one centred row at a time; with
/// capacity `d = mu_h.len()` nothing allocates).
fn project_into_scratch(
    h: &[f32],
    mu_h: &[f64],
    remove: &[Vec<f64>],
    add: &[Vec<f64>],
    out: &mut Vec<f32>,
    scratch: &mut Vec<f64>,
) {
    let d = mu_h.len();
    out.clear();
    let n = h.len() / d;
    for i in 0..n {
        let row = &h[i * d..(i + 1) * d];
        scratch.clear();
        for (&x, &m) in row.iter().zip(mu_h) {
            scratch.push(x as f64 - m);
        }
        for u in remove {
            let proj: f64 = u.iter().zip(scratch.iter()).map(|(a, b)| a * b).sum();
            for (x, ui) in scratch.iter_mut().zip(u) {
                *x -= proj * ui;
            }
        }
        for w in add {
            let proj: f64 = w.iter().zip(scratch.iter()).map(|(a, b)| a * b).sum();
            for (x, wi) in scratch.iter_mut().zip(w) {
                *x += proj * wi;
            }
        }
        for (x, &m) in scratch.iter().zip(mu_h) {
            out.push((x + m) as f32);
        }
    }
}

/// The centred column means of a `[n × d]` row-major batch, the exact fold
/// order every projection consumer shares (sequential rows, one divide).
pub fn centred_mean(h: &[f32], n: usize, d: usize) -> Vec<f64> {
    let mut mu = vec![0.0f64; d];
    for i in 0..n {
        for (m, &x) in mu.iter_mut().zip(&h[i * d..(i + 1) * d]) {
            *m += x as f64;
        }
    }
    mu.iter_mut().for_each(|m| *m /= n as f64);
    mu
}

/// The matched-random band — named fields: the positional tuple had its
/// mean/max swapped at the record sites once already (gates attempt 8).
struct Band {
    min: f64,
    mean: f64,
    max: f64,
}

/// The matched-random band: `controls` draws of a rank-r random frame, the
/// SAME procedure applied, the read metric min/mean/max. Stateless
/// per-candidate seeds (G1 — kill/resume bit-identity by construction).
/// The pricing closure receives the control index (mode 2 needs it for its
/// second frame's seed) and the drawn frame.
fn random_band(
    probe_digest_hex: &str,
    depth_frac_x1000: u32,
    mode: AblationMode,
    rank: u8,
    d: usize,
    controls: usize,
    mut price: impl FnMut(usize, &[Vec<f64>]) -> Result<Option<f64>, AblationRefusal>,
) -> Result<Band> {
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    let mut acc = 0.0f64;
    for c in 0..controls {
        let seed = control_seed(probe_digest_hex, depth_frac_x1000, mode as u8, rank, c, 0);
        let frame = random_frame(d, rank as usize, seed)?;
        let v = price(c, &frame)?.ok_or(AblationRefusal::ControlFoldDegenerate {
            depth_frac_x1000,
            rank,
        })?;
        min = min.min(v);
        max = max.max(v);
        acc += v;
    }
    Ok(Band {
        min,
        mean: acc / controls as f64,
        max,
    })
}

/// Run the ablation arm over `stores` (run_census-validated), at the
/// matched `layers`. Records come out ordered (store, depth, rank, mode) —
/// the payload's fixed order.
pub fn run_ablation(
    stores: &[ConceptStore],
    layers: &[usize],
    cfg: &AblationConfig,
) -> Result<Vec<AblationRecord>> {
    if cfg.controls < MIN_CONTROLS {
        bail!(
            "ablation: {} controls < MIN_CONTROLS {MIN_CONTROLS}",
            cfg.controls
        );
    }
    if stores.is_empty() {
        bail!("ablation: no concept stores");
    }
    let mut records = Vec::new();
    for store in stores {
        let n = store.values.len();
        let d = store.n_embd;
        let df = store.concept.target_dims();
        if store.states.len() != layers.len() {
            return Err(AblationRefusal::DepthMismatch {
                concept: store.concept.label(),
            }
            .into());
        }
        // Foreign store: the first concept-distinct store (deterministic
        // ascending order; the census lane runs at most two concepts).
        let foreign = stores.iter().find(|s| s.concept != store.concept);
        if cfg.foreign_mode && foreign.is_none() {
            return Err(AblationRefusal::NoForeignStore {
                concept: store.concept.label(),
            }
            .into());
        }
        let f = target_matrix(store.concept, &store.values);
        let folds = self_read_folds(n, &store.probe_digest_hex);
        for (j, h) in store.states.iter().enumerate() {
            let frac = ((j + 1) * 1000 / layers.len()) as u32;
            let layer = layers[j] as u16;
            // Stand-alone validation (the census validates first; a direct
            // caller gets the typed refusal, never a silent zero reading).
            if h.iter().any(|x| !x.is_finite()) {
                return Err(AblationRefusal::UnvalidatedStore {
                    concept: store.concept.label(),
                }
                .into());
            }
            let mut scratch = LinearCkaScratch::with_capacity(n, d, df);
            // Intact baseline: the T4 held-out read on the raw states.
            let intact_fit = SelfReadFit::held_out(h, n, d, &folds).ok_or(
                AblationRefusal::IntactFoldDegenerate {
                    depth_frac_x1000: frac,
                },
            )?;
            let intact_read = intact_fit.cka(&f, n, df).value;
            let (us, _sigmas) = matched_directions(h, &f, n, d, df, store.concept)?;
            let mu_h = centred_mean(h, n, d);
            // Foreign directions (once per depth, the whole foreign carrier).
            let foreign_dirs: Option<(Concept, Vec<Vec<f64>>)> = match foreign {
                Some(fs) if cfg.foreign_mode => {
                    if fs.states[j].iter().any(|x| !x.is_finite()) {
                        return Err(AblationRefusal::UnvalidatedStore {
                            concept: fs.concept.label(),
                        }
                        .into());
                    }
                    let ff = target_matrix(fs.concept, &fs.values);
                    let dff = fs.concept.target_dims();
                    let (dirs, _fsig) = matched_directions(
                        &fs.states[j],
                        &ff,
                        fs.values.len(),
                        fs.n_embd,
                        dff,
                        fs.concept,
                    )?;
                    Some((fs.concept, dirs))
                }
                _ => None,
            };
            let mut hab = Vec::with_capacity(h.len());
            let mut hctl = Vec::with_capacity(h.len());
            for (ri, _u) in us.iter().enumerate() {
                let r = ri + 1;
                // ── mode 0: project out ─────────────────────────────
                project_into(h, &mu_h, &us[..r], &[], &mut hab);
                let fit = SelfReadFit::held_out(&hab, n, d, &folds).ok_or(
                    AblationRefusal::AblatedFoldDegenerate {
                        depth_frac_x1000: frac,
                        mode_id: AblationMode::TargetProjectOut as u8,
                    },
                )?;
                let ablated_read = fit.cka(&f, n, df).value;
                let geo = linear_cka_into(&hab, &f, n, d, df, &mut scratch).value;
                let band = random_band(
                    &store.probe_digest_hex,
                    frac,
                    AblationMode::TargetProjectOut,
                    r as u8,
                    d,
                    cfg.controls,
                    |_c, frame| {
                        project_into(h, &mu_h, frame, &[], &mut hctl);
                        Ok(SelfReadFit::held_out(&hctl, n, d, &folds)
                            .map(|f2| f2.cka(&f, n, df).value))
                    },
                )?;
                records.push(AblationRecord {
                    concept: store.concept,
                    readout: store.readout,
                    depth_frac_x1000: frac,
                    layer,
                    mode: AblationMode::TargetProjectOut,
                    foreign_concept: None,
                    rank_removed: r as u8,
                    intact_read_cka: intact_read,
                    ablated_read_cka: ablated_read,
                    ablated_geometry_cka: geo,
                    control_min: band.min,
                    control_max: band.max,
                    control_mean: band.mean,
                    n_controls: cfg.controls as u16,
                });
                // ── mode 1: foreign substitute (rank-capped) ────────────
                if let Some((fconcept, fus)) = &foreign_dirs
                    && r <= fus.len()
                {
                    project_into(h, &mu_h, &us[..r], &fus[..r], &mut hab);
                    let fit = SelfReadFit::held_out(&hab, n, d, &folds).ok_or(
                        AblationRefusal::AblatedFoldDegenerate {
                            depth_frac_x1000: frac,
                            mode_id: AblationMode::ForeignSubstitute as u8,
                        },
                    )?;
                    let ablated_read = fit.cka(&f, n, df).value;
                    let geo = linear_cka_into(&hab, &f, n, d, df, &mut scratch).value;
                    let mode_id = AblationMode::ForeignSubstitute as u8;
                    let rank = r as u8;
                    let band = random_band(
                        &store.probe_digest_hex,
                        frac,
                        AblationMode::ForeignSubstitute,
                        rank,
                        d,
                        cfg.controls,
                        |c, frame| {
                            // Substitution control: remove one random
                            // frame, add an independent one.
                            let seed_b =
                                control_seed(&store.probe_digest_hex, frac, mode_id, rank, c, 1);
                            let fb = random_frame(d, rank as usize, seed_b)?;
                            project_into(h, &mu_h, frame, &fb, &mut hctl);
                            Ok(SelfReadFit::held_out(&hctl, n, d, &folds)
                                .map(|f2| f2.cka(&f, n, df).value))
                        },
                    )?;
                    records.push(AblationRecord {
                        concept: store.concept,
                        readout: store.readout,
                        depth_frac_x1000: frac,
                        layer,
                        mode: AblationMode::ForeignSubstitute,
                        foreign_concept: Some(*fconcept),
                        rank_removed: rank,
                        intact_read_cka: intact_read,
                        ablated_read_cka: ablated_read,
                        ablated_geometry_cka: geo,
                        control_min: band.min,
                        control_max: band.max,
                        control_mean: band.mean,
                        n_controls: cfg.controls as u16,
                    });
                }
            }
        }
    }
    Ok(records)
}

/// Issue 1274 T1 (`ablation_forward`): the mid-prefill forward-injection
/// hook payload — the matched target `directions` and the clean-store
/// centred means `mu_h` (both computed by the caller with the SAME T5
/// arithmetic the post-hoc arm uses: [`matched_directions`] +
/// [`centred_mean`] on the clean states), applied at `layer`'s boundary
/// in-forward. The struct itself is inert data (public API so any
/// consumer can carry it); the ARMED path — the `PrefillContext` field
/// and the `batched_mlp` site — is cfg-gated: a default build compiles
/// the lane out entirely and forwards stay byte-identical.
///
/// The posture is the paper's literal inference-time intervention
/// (arXiv:2611.38504): EVERY prompt row at the boundary is projected onto
/// the complement of the directions — the global-removal reading, not a
/// readout-row-only variant — so downstream layers renormalize and attend
/// over the ablated stream. Because the site fires at the same
/// post-residual point the capture sink reads and BEFORE it, a capture
/// pass over a hooked forward records the ablated boundary states, and
/// those rows are bit-identical to the post-hoc projection of the clean
/// rows ([`project_into`] is the shared arithmetic — the T2 parity
/// anchor). `apply` allocates nothing given a scratch of capacity
/// `mu_h.len()` and an output of capacity `rows.len()` (both ctx-owned).
#[derive(Clone, Debug, PartialEq)]
pub struct ForwardHook {
    /// The layer whose boundary the hook fires at (0-based, the forward's
    /// own `layer_idx`). One firing per forward; a range pass that covers
    /// the layer fires it there.
    pub layer: usize,
    /// The clean-store centred column means (length `d`).
    pub mu_h: Vec<f64>,
    /// The directions to project out, most-significant first (the top-r
    /// [`matched_directions`] output; rank = `remove.len()`).
    pub remove: Vec<Vec<f64>>,
}

impl ForwardHook {
    /// Fire the hook: when `layer_idx` matches, project every row of
    /// `rows` (`[k × d]` row-major) onto the complement of `remove` IN
    /// PLACE (through `out` + `scratch`, both caller-owned scratch — no
    /// allocation given the capacity contract above). A non-matching
    /// layer is a no-op, bit-for-bit.
    pub fn apply(
        &self,
        layer_idx: usize,
        rows: &mut [f32],
        out: &mut Vec<f32>,
        scratch: &mut Vec<f64>,
    ) {
        if layer_idx != self.layer || rows.is_empty() {
            return;
        }
        project_into_scratch(rows, &self.mu_h, &self.remove, &[], out, scratch);
        debug_assert_eq!(out.len(), rows.len());
        rows.copy_from_slice(out);
    }
}
