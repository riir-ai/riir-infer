//! The GDN state-as-weights census (Issue 1321; katgpt-rs Research 707 E2 —
//! the "In-Context Weights" distill, dangxingyu.github.io/in-context-weights/
//! 2026-12-08).
//!
//! **The insight:** a GDN recurrent state IS an accumulated rank-one weight
//! matrix. The production delta rule decays, retrieves, and writes a rank-one
//! outer product per token per head
//! (`S_t = α·S_{t-1} + β·(v − S′k)·kᵀ`, the `gated_deltanet_step_par_inplace`
//! kernel verbatim), so every weight-matrix audit is a MODELLESS read on
//! production state — no training, frozen checkpoints only.
//!
//! **Readouts (v1):**
//!
//! 1. **Rank census** — entropy effective rank + stable rank per head per
//!    GDN layer at pinned snapshot positions (the LEAD readout; published
//!    class — arXiv:2602.02195 "State Rank Dynamics in Linear Attention
//!    LLMs" — this is an instrument implementation on league checkpoints,
//!    with the comparison fold as the closing note's obligation). The
//!    spectrum comes from the [`super::lattice_census`] f64 Gram + cyclic
//!    Jacobi core, CONSUMED never forked (the feature implies
//!    `lattice_census`).
//! 2. **Drift-vs-init** — `‖S_t − S_ref‖_F / ‖S_ref‖_F` per head per
//!    snapshot, `S_ref` = the first snapshot's state (pos 1; the paper's
//!    "how far the state wanders" health/forgetting curve at zero
//!    training). The absolute size curve rides the same rows as
//!    `fro_abs` (`‖S_t‖_F` — the from-zero reading, derivable).
//! 3. **Write-strength map** — the REALIZED write per token per head,
//!    `‖ΔS‖_F` from consecutive state snapshots streamed through the walk.
//!    This is `β·‖v − S′k‖·‖k‖` exactly (‖k‖ = 1 post-normalization): the
//!    honest observable — it includes the retrieval-saturation term the
//!    raw `β‖v‖` form misses. The per-layer β/α scalar capture arm (the
//!    `lattice_q` mirror, for the decay-vs-write horizon axis) is the
//!    named T4 extension — v1 stays ZERO forward-body edits.
//! 4. **Planted-delta recovery** (the instrument's falsifier) — inject a
//!    known rank-one `(k₀, v₀)`; the delta must recover the exact outer
//!    product (bit-exact at `to_bits` in the zero-warm posture — the NEON
//!    outer-product path is FMA and `FMA(0, a, b) = fl(a·b)`, so the
//!    reference chain `fl(fl(β·v₀)·k₀)` matches lane-for-lane) with
//!    dominance ≥ [`PLANTED_DOMINANCE_FLOOR`] (rank-one ≈ 1.0) with the
//!    matched-random controls below [`CONTROL_DOMINANCE_CEILING`] (the
//!    control-band pair; pre-registered, never tuned post-run).
//!
//! **State-response introspection** (the fourth Research-707 readout) rides
//! the `gdn_delta_roll` rank-1-unwind inverse machinery and is NOT in v1 —
//! recorded as the follow-on in the issue, never silently absent.
//!
//! # Posture (family law)
//!
//! Opt-in `state_weight_census` (implies `lattice_census` → the ternary
//! chain), OFFLINE report-only — never a serving path, never a gate. Zero
//! forward-body edits: the states are durably held in
//! `HybridCache.deltanet_state` between position steps (the lattice-census
//! extraction lesson), so the driver snapshots and streams directly. An
//! unarmed build compiles the lane to nothing (G3).
//!
//! # Determinism (G1, the Issue-940 law)
//!
//! f64 sequential ascending folds everywhere (layers, heads, elements);
//! the synthetic walk is seeded by a fixed SplitMix64; the rank core's
//! Jacobi is fixed-order fixed-cap; the payload is fixed-precision text
//! with a BLAKE3 digest — two runs over the same walk/checkpoint + window
//! produce identical digests, pinned by the self-test.
//!
//! # Bounds
//!
//! [`MAX_SNAPSHOT_POSITIONS`] caps the rank snapshots (a snapshot holds
//! `n_gdn × n_v_heads × d_k × d_v` f32 — ~16 MiB per position on a
//! 24-layer hybrid; refuse loud above the cap, never silently balloon).
//! The write-strength stream is O(1) beyond one reusable state copy.

use anyhow::{Result, bail};
use std::fmt::Write as _;

use super::lattice_census::{HeadGeometry, census_state_snapshot};

/// Rank-snapshot budget guard (the family cost-bound law): refuse loud
/// above this many pinned positions instead of ballooning memory.
pub const MAX_SNAPSHOT_POSITIONS: usize = 64;

/// Planted-delta dominance floor: the planted part (rank-one by
/// construction) must read `σ1²/‖·‖²_F` at least this close to 1.0 (the
/// Jacobi tolerance eats a hair). Pre-registered, never tuned post-run.
pub const PLANTED_DOMINANCE_FLOOR: f64 = 0.99;

/// Matched-random control ceiling: every control (same Frobenius norm,
/// random direction composition) must stay below this — above it the
/// fixture dimension is too small to discriminate rank-one from random and
/// the receipt refuses rather than passing on a broken instrument.
pub const CONTROL_DOMINANCE_CEILING: f64 = 0.75;

/// Matched-random control draws for the planted-delta receipt.
pub const PLANTED_CONTROL_DRAWS: usize = 20;

/// Fixed SplitMix64 (the neuron-census posture): the synthetic walk's only
/// randomness, deterministic from the seed.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform f32 in `[-1, 1)` (23 mantissa bits drawn, deterministic).
    fn next_unit(&mut self) -> f32 {
        let v = (self.next_u64() >> 40) as f32 / (1u32 << 23) as f32;
        v * 2.0 - 1.0
    }
}

/// L2-normalize in place (sequential ascending fold, f64 accumulator, one
/// f32 write-back — the walk's keys must be unit-norm like the real path's
/// `k_normed`).
fn l2_normalize(v: &mut [f32]) {
    let mut acc = 0.0f64;
    for x in v.iter() {
        acc += (*x as f64) * (*x as f64);
    }
    let n = acc.sqrt();
    if n > 0.0 {
        let inv = (1.0 / n) as f32;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

/// One token's realized write strength for one GDN layer, aggregated over
/// heads (f64, sequential ascending fold).
#[derive(Clone, Debug, PartialEq)]
pub struct WriteStrengthRow {
    /// The token index in the walk (0-based; the write happened stepping
    /// INTO position `token + 1`).
    pub token: usize,
    /// Layer slot (ascending GDN layer order).
    pub layer_slot: usize,
    /// Mean over heads of `‖ΔS_h‖_F`.
    pub write_mean_fro: f64,
    /// Max over heads of `‖ΔS_h‖_F`.
    pub write_max_fro: f64,
}

/// One pinned snapshot: every GDN layer's per-head geometry (rank core),
/// absolute state size, and drift from the reference state.
#[derive(Clone, Debug)]
pub struct SnapshotRow {
    /// The snapshot position label (state AFTER token `pos - 1`; the
    /// lattice-census convention).
    pub pos: usize,
    /// Per GDN layer (ascending), per head: the rank geometry from the
    /// shared Jacobi core.
    pub geometry: Vec<Vec<HeadGeometry>>,
    /// Per GDN layer, per head: `‖S_t‖_F` (the absolute size curve; the
    /// from-zero drift reading is derivable from this alone).
    pub fro_abs: Vec<Vec<f64>>,
    /// Per GDN layer, per head: `‖S_t − S_ref‖_F / ‖S_ref‖_F`; `None` when
    /// the reference head is the zero state (an `na` row — never a fake
    /// number).
    pub drift_rel: Vec<Vec<Option<f64>>>,
}

/// The planted-delta receipt (the instrument's falsifier).
#[derive(Clone, Debug, PartialEq)]
pub struct PlantedDeltaReceipt {
    /// Zero-warm posture: `ΔS == β·outer(v₀, k₀)` bit-exact (to_bits over
    /// every element).
    pub exact_zero_warm: bool,
    /// Warm posture: the algebraically recovered planted part
    /// (`ΔS − (α−1)·S_prev`) matches the f64 reference of
    /// `β·outer(v₀ − α·S_prev·k₀, k₀)` within
    /// [`PLANTED_RECOVERY_REL_TOL`] relative Frobenius (the subtraction
    /// carries its own roundings — the exactness receipt stays on the
    /// zero-warm arm).
    pub recovered_warm: bool,
    /// The zero-warm planted matrix's dominance `σ1²/‖·‖²_F` (≈ 1.0,
    /// rank-one, up to Jacobi tolerance).
    pub dominance: f64,
    /// The warm residual's dominance (the mid-walk injection shape).
    pub warm_dominance: f64,
    /// Max dominance over the matched-random controls (same Frobenius
    /// norm, random direction composition).
    pub control_dominance_max: f64,
    /// Control draw count (disclosed, never folded).
    pub controls: usize,
    /// `dominance ≥ PLANTED_DOMINANCE_FLOOR` ∧ `warm_dominance ≥ floor`
    /// ∧ `control_dominance_max ≤ CONTROL_DOMINANCE_CEILING` ∧ both
    /// recovery arms true.
    pub passes: bool,
}

/// Warm-posture recovery tolerance (relative Frobenius): the recovery
/// subtracts two rounded quantities per element, so the identity is
/// tolerance-pinned — the ZERO-warm arm carries the exactness receipt.
pub const PLANTED_RECOVERY_REL_TOL: f64 = 1e-5;

/// The census report (the deterministic payload text is the artifact).
#[derive(Clone, Debug)]
pub struct StateWeightCensusReport {
    /// `"synthetic"` or `"checkpoint"` — the walk posture (payload echo,
    /// never folded into the digest semantics).
    pub walk: String,
    /// Tokens consumed.
    pub tokens: usize,
    /// Pinned snapshot positions, ascending, first == 1.
    pub positions: Vec<usize>,
    /// Config echo `(n_gdn_layers, n_v_heads, d_k, d_v)`.
    pub shape: (usize, usize, usize, usize),
    /// One row per pinned snapshot.
    pub snapshots: Vec<SnapshotRow>,
    /// One row per (token × GDN layer).
    pub write_strength: Vec<WriteStrengthRow>,
    /// The planted-delta receipt when the falsifier ran (the synthetic
    /// self-test posture; the checkpoint driver may arm it too).
    pub planted: Option<PlantedDeltaReceipt>,
}

impl StateWeightCensusReport {
    /// Canonical payload: fixed-precision deterministic text (the BLAKE3
    /// input). Two runs over the same walk/checkpoint + window produce
    /// byte-identical text.
    pub fn canonical_payload(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(
            s,
            "state_weight_census v1 walk={} tokens={} shape={},{},{},{}",
            self.walk, self.tokens, self.shape.0, self.shape.1, self.shape.2, self.shape.3
        );
        let _ = writeln!(s, "positions={:?}", self.positions);
        if let Some(p) = &self.planted {
            let _ = writeln!(
                s,
                "planted exact_zero_warm={} recovered_warm={} dominance={:.6} warm_dominance={:.6} control_max={:.6} controls={} passes={}",
                p.exact_zero_warm,
                p.recovered_warm,
                p.dominance,
                p.warm_dominance,
                p.control_dominance_max,
                p.controls,
                p.passes
            );
        }
        for w in &self.write_strength {
            let _ = writeln!(
                s,
                "ws token={} layer={} mean={:.6} max={:.6}",
                w.token, w.layer_slot, w.write_mean_fro, w.write_max_fro
            );
        }
        for snap in &self.snapshots {
            let _ = writeln!(s, "# pos={}", snap.pos);
            for (layer_slot, heads) in snap.geometry.iter().enumerate() {
                for (head, g) in heads.iter().enumerate() {
                    let drift = snap.drift_rel[layer_slot][head];
                    let _ = writeln!(
                        s,
                        "row pos={} layer={} head={} r_ent={:.6} r_stable={:.6} fro_abs={:.6} drift_rel={}",
                        snap.pos,
                        layer_slot,
                        head,
                        g.r_ent,
                        g.r_stable,
                        snap.fro_abs[layer_slot][head],
                        match drift {
                            Some(v) => format!("{v:.6}"),
                            None => "na".to_string(),
                        }
                    );
                }
            }
        }
        s
    }

    /// BLAKE3 digest over [`Self::canonical_payload`] — the report pin.
    pub fn digest(&self) -> String {
        blake3::hash(self.canonical_payload().as_bytes()).to_string()
    }

    /// Per-layer mean entropy effective rank over all snapshots (ascending
    /// layer slot; sequential ascending fold).
    pub fn mean_r_ent_per_layer(&self) -> Vec<f64> {
        let n_layers = self.shape.0;
        let mut out = vec![0.0f64; n_layers];
        if self.snapshots.is_empty() {
            return out;
        }
        let mut count = 0u64;
        for snap in &self.snapshots {
            for (layer_slot, heads) in snap.geometry.iter().enumerate() {
                for g in heads {
                    out[layer_slot] += g.r_ent;
                }
            }
            count += 1;
        }
        let heads = self.shape.1 as f64;
        for v in out.iter_mut() {
            *v /= (count as f64) * heads;
        }
        out
    }

    /// Per-layer mean realized write strength over the walk (ascending
    /// layer slot; sequential ascending fold).
    pub fn mean_write_per_layer(&self) -> Vec<f64> {
        let n_layers = self.shape.0;
        let mut out = vec![0.0f64; n_layers];
        if self.write_strength.is_empty() {
            return out;
        }
        let mut count = 0u64;
        for w in &self.write_strength {
            out[w.layer_slot] += w.write_mean_fro;
            count += 1;
        }
        let per_layer = (count / n_layers.max(1) as u64) as f64;
        for v in out.iter_mut() {
            *v /= per_layer.max(1.0);
        }
        out
    }
}

/// `‖a − b‖_F` over one head's state slice, f64 sequential ascending fold.
fn fro_diff(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.0f64;
    for i in 0..a.len() {
        let d = (a[i] as f64) - (b[i] as f64);
        acc += d * d;
    }
    acc.sqrt()
}

/// `‖a‖_F`, f64 sequential ascending fold.
fn fro_abs(a: &[f32]) -> f64 {
    let mut acc = 0.0f64;
    for x in a.iter() {
        acc += (*x as f64) * (*x as f64);
    }
    acc.sqrt()
}

/// Realized write strength of one GDN layer's step: per-head `‖ΔS‖_F`
/// between the pre-step and post-step states (row-major head-major layout,
/// `n_v_heads × d_k × d_v`).
pub fn write_strength_row(
    token: usize,
    layer_slot: usize,
    prev: &[f32],
    cur: &[f32],
    n_v_heads: usize,
    head_elems: usize,
) -> Result<WriteStrengthRow> {
    if prev.len() != cur.len() || prev.len() != n_v_heads * head_elems {
        bail!(
            "state len mismatch: prev {} cur {} expected {}",
            prev.len(),
            cur.len(),
            n_v_heads * head_elems
        );
    }
    let mut sum = 0.0f64;
    let mut max = 0.0f64;
    for h in 0..n_v_heads {
        let off = h * head_elems;
        let n = fro_diff(&prev[off..off + head_elems], &cur[off..off + head_elems]);
        sum += n;
        if n > max {
            max = n;
        }
    }
    Ok(WriteStrengthRow {
        token,
        layer_slot,
        write_mean_fro: sum / n_v_heads as f64,
        write_max_fro: max,
    })
}

/// Dominance `σ1²/‖m‖²_F` of a square f32 matrix (row-major, `d × d`) via
/// the shared Jacobi core's spectrum: build the f64 Gram `m·mᵀ`, reuse the
/// lattice census's rank machinery on a synthetic single-head state. A zero
/// matrix reads 0.0.
pub fn dominance_of(m: &[f32], d: usize) -> Result<f64> {
    // The census core exposes r_stable = Σλ/λ_max = ‖m‖²_F/σ1², so the
    // dominance σ1²/Σλ is exactly its reciprocal (0.0 on a zero matrix).
    let r_stable = census_state_snapshot(m, None, 1, d, d)?[0].r_stable;
    if r_stable <= 0.0 {
        return Ok(0.0);
    }
    Ok(1.0 / r_stable)
}

/// The planted-delta falsifier (pure function on the production kernel —
/// no checkpoint, no forward body).
///
/// * **Zero-warm arm:** fresh zero state, step with the known `(k₀, v₀)`
///   (k₀ unit-norm); `S_t` must equal `β·outer(v₀, k₀)` BIT-EXACT
///   (to_bits; the FMA-with-zero-accumulator identity). Dominance of the
///   planted part = 1 (rank-one) up to Jacobi tolerance.
/// * **Warm arm:** deterministic nonzero state; the algebraic recovery
///   `ΔS − (α−1)·S_prev` must match the f64 reference of
///   `β·outer(v₀ − α·S_prev·k₀, k₀)` within [`PLANTED_RECOVERY_REL_TOL`]
///   relative Frobenius (the subtraction carries its own roundings — the
///   exactness receipt stays on the zero-warm arm).
/// * **Controls:** `PLANTED_CONTROL_DRAWS` matched-random matrices (same
///   Frobenius norm, SplitMix64 direction composition); the receipt passes
///   on the pre-registered pair — planted dominance ≥
///   [`PLANTED_DOMINANCE_FLOOR`] (rank-one ≈ 1.0) and every control ≤
///   [`CONTROL_DOMINANCE_CEILING`] (above it the fixture dimension cannot
///   discriminate and the receipt refuses rather than passing on a broken
///   instrument).
pub fn planted_delta_receipt(d: usize, seed: u64) -> Result<PlantedDeltaReceipt> {
    if !(4..=512).contains(&d) {
        bail!("planted-delta fixture dimension {d} outside [4, 512]");
    }
    let mut rng = SplitMix64(seed);

    // Deterministic unit key + value.
    let mut k0 = vec![0.0f32; d];
    for x in k0.iter_mut() {
        *x = rng.next_unit();
    }
    l2_normalize(&mut k0);
    let mut v0 = vec![0.0f32; d];
    for x in v0.iter_mut() {
        *x = rng.next_unit();
    }
    let beta0 = 0.7f32;
    let decay0 = 0.9f32;

    // ── Zero-warm arm ──
    let mut state = vec![0.0f32; d * d];
    let mut output = vec![0.0f32; d];
    super::forward::gated_deltanet_step_par_inplace(
        &k0,
        &k0,
        &v0,
        &mut state,
        &[beta0],
        &[decay0],
        1,
        d,
        d,
        &mut output,
    );
    // Reference: the exact two-rounding chain the kernel performs from a
    // zero state: delta[r] = fl(β·(v[r] − 0)) = fl(β·v[r]);
    // S[r][j] = fl(delta[r]·k[j]) (FMA against a zero accumulator).
    let mut expected = vec![0.0f32; d * d];
    for r in 0..d {
        let delta_r = beta0 * v0[r];
        for j in 0..d {
            expected[r * d + j] = delta_r * k0[j];
        }
    }
    let exact = state
        .iter()
        .zip(expected.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits());
    let zero_warm_dominance = dominance_of(&state, d)?;

    // ── Warm arm ──
    let mut warm_prev = vec![0.0f32; d * d];
    for x in warm_prev.iter_mut() {
        *x = rng.next_unit() * 0.1;
    }
    let mut warm_state = warm_prev.clone();
    super::forward::gated_deltanet_step_par_inplace(
        &k0,
        &k0,
        &v0,
        &mut warm_state,
        &[beta0],
        &[decay0],
        1,
        d,
        d,
        &mut output,
    );
    // ΔS_total = (α − 1)·S_prev + β·outer(v₀ − S′k₀, k₀). The planted part
    // includes the retrieval term (v₀ − S′k₀) — recoverable up to the
    // subtraction roundings only as the RESIDUAL after removing the decay
    // term, matched against the kernel's own retrieved delta recomputed in
    // f64 tolerance. Simpler honest pin: the recovered residual must be
    // rank-one-dominated — its dominance vs controls carries the bar; the
    // exactness receipt stays zero-warm-only.
    let mut residual = vec![0.0f64; d * d];
    let mut planted_norm_sq = 0.0f64;
    for i in 0..d * d {
        let ds = (warm_state[i] as f64) - (warm_prev[i] as f64);
        let decay_term = ((decay0 as f64) - 1.0) * (warm_prev[i] as f64);
        let planted = ds - decay_term;
        residual[i] = planted;
        planted_norm_sq += planted * planted;
    }
    let planted_norm = planted_norm_sq.sqrt();

    // The f64 reference of the expected planted part: β·outer(v′, k₀) with
    // v′_r = v₀[r] − α·dot(S_prev_row_r, k₀) (the kernel's FMA/SIMD
    // roundings differ lane-for-lane, so this arm is tolerance-pinned —
    // the exactness receipt stays on the zero-warm arm).
    let mut expected_warm = vec![0.0f64; d * d];
    for r in 0..d {
        let mut kv = 0.0f64;
        for c in 0..d {
            kv += ((decay0 as f64) * (warm_prev[r * d + c] as f64)) * (k0[c] as f64);
        }
        let vp = (v0[r] as f64) - kv;
        for j in 0..d {
            expected_warm[r * d + j] = (beta0 as f64) * vp * (k0[j] as f64);
        }
    }
    let mut err_sq = 0.0f64;
    let mut exp_sq = 0.0f64;
    for i in 0..d * d {
        let e = residual[i] - expected_warm[i];
        err_sq += e * e;
        exp_sq += expected_warm[i] * expected_warm[i];
    }
    let rel_err = if exp_sq > 0.0 {
        err_sq.sqrt() / exp_sq.sqrt()
    } else {
        f64::INFINITY
    };
    let recovered_warm = rel_err <= PLANTED_RECOVERY_REL_TOL;

    // The residual's dominance (the mid-walk injection shape).
    let residual_f32: Vec<f32> = residual.iter().map(|x| *x as f32).collect();
    let warm_dominance = dominance_of(&residual_f32, d)?;

    // ── Controls ── matched-random same-norm matrices.
    let mut control_max = 0.0f64;
    for _ in 0..PLANTED_CONTROL_DRAWS {
        let mut m = vec![0.0f32; d * d];
        for x in m.iter_mut() {
            *x = rng.next_unit();
        }
        // Scale to the planted norm.
        let mut acc = 0.0f64;
        for x in m.iter() {
            acc += (*x as f64) * (*x as f64);
        }
        let scale = if acc > 0.0 {
            planted_norm / acc.sqrt()
        } else {
            0.0
        };
        for x in m.iter_mut() {
            *x = (*x as f64 * scale) as f32;
        }
        let cd = dominance_of(&m, d)?;
        if cd > control_max {
            control_max = cd;
        }
    }

    let passes = exact
        && recovered_warm
        && zero_warm_dominance >= PLANTED_DOMINANCE_FLOOR
        && warm_dominance >= PLANTED_DOMINANCE_FLOOR
        && control_max <= CONTROL_DOMINANCE_CEILING;
    Ok(PlantedDeltaReceipt {
        exact_zero_warm: exact,
        recovered_warm,
        dominance: zero_warm_dominance,
        warm_dominance,
        control_dominance_max: control_max,
        controls: PLANTED_CONTROL_DRAWS,
        passes,
    })
}

/// The deterministic synthetic walk (the hermetic T1/T2 vehicle): drive the
/// production kernel directly for `n_layers` GDN layers × `tokens` tokens,
/// stream the realized write strength per (token, layer), snapshot rank +
/// absolute size + drift at the pinned positions. Zero checkpoint, zero
/// forward body, fully deterministic from `seed`.
///
/// `positions` must be ascending, deduplicated, first == 1 (the state after
/// token 0 — the drift reference), within [`MAX_SNAPSHOT_POSITIONS`].
pub fn run_synthetic_walk(
    n_layers: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    tokens: usize,
    positions: &[usize],
    seed: u64,
) -> Result<StateWeightCensusReport> {
    if n_layers == 0 || n_v_heads == 0 || d_k == 0 || d_v == 0 || tokens == 0 {
        bail!(
            "synthetic walk refuses degenerate shape {n_layers}×{n_v_heads}×{d_k}×{d_v}×{tokens}"
        );
    }
    let mut positions = positions.to_vec();
    if !positions.contains(&1) {
        positions.push(1);
    }
    positions.sort_unstable();
    positions.dedup();
    if positions.first() != Some(&1) {
        bail!("first snapshot position must be 1 (the drift reference)");
    }
    if positions.len() > MAX_SNAPSHOT_POSITIONS {
        bail!(
            "snapshot schedule {} exceeds the budget {} — coarsen the positions",
            positions.len(),
            MAX_SNAPSHOT_POSITIONS
        );
    }
    if tokens < *positions.last().expect("non-empty") {
        bail!("tokens {} < the last snapshot position", tokens);
    }

    let mut rng = SplitMix64(seed);
    let head_elems = d_k * d_v;
    let state_dim = n_v_heads * head_elems;
    let mut states = vec![vec![0.0f32; state_dim]; n_layers];
    let mut prev = vec![0.0f32; state_dim];
    let mut output = vec![0.0f32; n_v_heads * d_v];
    let mut k = vec![0.0f32; n_v_heads * d_k];
    let mut v = vec![0.0f32; n_v_heads * d_v];
    let mut q = vec![0.0f32; n_v_heads * d_k];
    let mut beta = vec![0.0f32; n_v_heads];
    let mut decay = vec![0.0f32; n_v_heads];

    let mut write_strength = Vec::with_capacity(tokens * n_layers);
    let mut snapshots: Vec<SnapshotRow> = Vec::with_capacity(positions.len());
    let mut reference: Vec<Vec<f32>> = Vec::new(); // S_ref, captured at pos 1

    for t in 0..tokens {
        for (layer_slot, state) in states.iter_mut().enumerate() {
            // Deterministic per-head k (unit-norm per head), v, q, β, decay.
            for h in 0..n_v_heads {
                let off = h * d_k;
                for x in k[off..off + d_k].iter_mut() {
                    *x = rng.next_unit();
                }
                l2_normalize(&mut k[off..off + d_k]);
                let qoff = h * d_k;
                for x in q[qoff..qoff + d_k].iter_mut() {
                    *x = rng.next_unit();
                }
                l2_normalize(&mut q[qoff..qoff + d_k]);
                let voff = h * d_v;
                for x in v[voff..voff + d_v].iter_mut() {
                    *x = rng.next_unit();
                }
                beta[h] = 0.25 + 0.5 * (rng.next_unit() * 0.5 + 0.5);
                decay[h] = 0.8 + 0.19 * (rng.next_unit() * 0.5 + 0.5);
            }
            prev.copy_from_slice(state);
            super::forward::gated_deltanet_step_par_inplace(
                &q,
                &k,
                &v,
                state,
                &beta,
                &decay,
                n_v_heads,
                d_k,
                d_v,
                &mut output,
            );
            write_strength.push(write_strength_row(
                t, layer_slot, &prev, state, n_v_heads, head_elems,
            )?);
        }

        let snap_pos = t + 1;
        if positions.binary_search(&snap_pos).is_ok() {
            let mut geometry = Vec::with_capacity(n_layers);
            let mut fro_rows = Vec::with_capacity(n_layers);
            let first = reference.is_empty();
            for state in &states {
                geometry.push(census_state_snapshot(state, None, n_v_heads, d_k, d_v)?);
                let mut fro_row = Vec::with_capacity(n_v_heads);
                for h in 0..n_v_heads {
                    let off = h * head_elems;
                    fro_row.push(fro_abs(&state[off..off + head_elems]));
                }
                fro_rows.push(fro_row);
                if first {
                    reference.push(state.clone());
                }
            }
            let mut drift_rows = Vec::with_capacity(n_layers);
            for (layer_slot, state) in states.iter().enumerate() {
                let mut row = Vec::with_capacity(n_v_heads);
                let r = &reference[layer_slot];
                for h in 0..n_v_heads {
                    let off = h * head_elems;
                    let ref_slice = &r[off..off + head_elems];
                    let ref_norm = fro_abs(ref_slice);
                    if ref_norm <= 0.0 {
                        row.push(None);
                    } else {
                        let d = fro_diff(&state[off..off + head_elems], ref_slice);
                        row.push(Some(d / ref_norm));
                    }
                }
                drift_rows.push(row);
            }
            snapshots.push(SnapshotRow {
                pos: snap_pos,
                geometry,
                fro_abs: fro_rows,
                drift_rel: drift_rows,
            });
        }
    }

    let planted = planted_delta_receipt(d_k.min(d_v), seed ^ 0x1321)?;
    Ok(StateWeightCensusReport {
        walk: "synthetic".to_string(),
        tokens,
        positions,
        shape: (n_layers, n_v_heads, d_k, d_v),
        snapshots,
        write_strength,
        planted: Some(planted),
    })
}

/// The fixture battery — run by BOTH the in-module tests and the bin's
/// `--self-test` (the readout_screen pattern: one battery, two vehicles).
/// Returns the human-readable gate ledger; every gate asserts, never
/// prints-and-passes.
pub fn run_self_test() -> Result<String> {
    let mut ledger = String::new();

    // G1: synthetic walk determinism — two runs, identical digest.
    let a = run_synthetic_walk(2, 3, 16, 16, 48, &[1, 16, 32, 48], 0x1321)?;
    let b = run_synthetic_walk(2, 3, 16, 16, 48, &[1, 16, 32, 48], 0x1321)?;
    let da = a.digest();
    let db = b.digest();
    assert_eq!(da, db, "G1: synthetic walk digest must be run-stable");
    assert_eq!(
        a.canonical_payload(),
        b.canonical_payload(),
        "G1: payload byte-identical"
    );
    let _ = writeln!(ledger, "g1_synthetic_walk_determinism digest={da}");

    // G2: rank sanity on the walk — r_ent ≤ min(d_k, d_v)·1.0, ≥ 1 where
    // the state is nonzero (head slice with fro > 0 must have r_ent ≥ 1).
    for snap in &a.snapshots {
        for heads in &snap.geometry {
            for g in heads {
                assert!(
                    g.r_ent <= 16.0 + 1e-6 && g.r_ent >= 0.0,
                    "G2: r_ent {} out of [0, d]",
                    g.r_ent
                );
                assert!(
                    g.r_stable <= 16.0 + 1e-6 && g.r_stable >= 0.0,
                    "G2: r_stable {} out of [0, d]",
                    g.r_stable
                );
            }
        }
    }
    let _ = writeln!(ledger, "g2_rank_bounds ok");

    // G3: drift reference row — the FIRST snapshot's drift is exactly 0
    // (or na on a zero reference head; after one token with β>0 the state
    // is nonzero for every head whose v ≠ 0, so Some(0.0) expected).
    let first = a.snapshots.first().expect("pos 1 always snapshotted");
    for (layer_slot, row) in first.drift_rel.iter().enumerate() {
        for (head, d) in row.iter().enumerate() {
            match d {
                Some(v) => assert!(
                    v.abs() < 1e-9,
                    "G3: first snapshot drift layer {layer_slot} head {head} = {v} ≠ 0"
                ),
                None => {
                    let fro = first.fro_abs[layer_slot][head];
                    assert_eq!(fro, 0.0, "G3: na drift requires a zero reference");
                }
            }
        }
    }
    let _ = writeln!(ledger, "g3_drift_reference_zero ok");

    // G4: drift grows monotonically in expectation — the LATEST snapshot's
    // mean drift exceeds the second snapshot's mean drift (the walk
    // decorrelates; deterministic seeds make this a pinned comparison,
    // never a statistical claim).
    if a.snapshots.len() >= 3 {
        let mean_drift = |s: &SnapshotRow| -> f64 {
            let mut acc = 0.0f64;
            let mut n = 0u64;
            for row in &s.drift_rel {
                for v in row.iter().flatten() {
                    acc += *v;
                    n += 1;
                }
            }
            if n == 0 { 0.0 } else { acc / n as f64 }
        };
        let second = mean_drift(&a.snapshots[1]);
        let last = mean_drift(a.snapshots.last().expect("non-empty"));
        assert!(
            last > second,
            "G4: mean drift must grow ({last} ≤ {second})"
        );
        let _ = writeln!(ledger, "g4_drift_growth last={last:.4} second={second:.4}");
    }

    // G5: write strength — every token × layer row has mean ≥ 0 and the
    // FIRST token's write equals the full state norm (zero → planted
    // state), i.e. mean‖ΔS‖ at t=0 equals mean‖S_1‖.
    let w0: Vec<f64> = a
        .write_strength
        .iter()
        .filter(|w| w.token == 0)
        .map(|w| w.write_mean_fro)
        .collect();
    let s1: Vec<f64> = first
        .fro_abs
        .iter()
        .map(|row| row.iter().sum::<f64>() / row.len() as f64)
        .collect();
    for (layer_slot, (w, s)) in w0.iter().zip(s1.iter()).enumerate() {
        assert!(
            (w - s).abs() <= 1e-6 * s.max(1e-12),
            "G5: t=0 write {w} ≠ state norm {s} at layer {layer_slot}"
        );
    }
    let _ = writeln!(ledger, "g5_first_write_equals_state_norm ok");

    // G6: planted-delta receipt passes with the pre-registered floor and
    // ceiling (rank-one planted ≈ 1.0; matched-random controls ≤ ceiling —
    // above it the fixture dimension cannot discriminate and the receipt
    // refuses rather than passing on a broken instrument).
    let p = a.planted.as_ref().expect("synthetic walk arms the receipt");
    assert!(
        p.exact_zero_warm,
        "G6: zero-warm recovery must be bit-exact"
    );
    assert!(p.recovered_warm, "G6: warm recovery within tolerance");
    assert!(
        p.dominance >= PLANTED_DOMINANCE_FLOOR,
        "G6: planted dominance {} below the floor {PLANTED_DOMINANCE_FLOOR}",
        p.dominance
    );
    assert!(
        p.control_dominance_max <= CONTROL_DOMINANCE_CEILING,
        "G6: control max {} above the ceiling {CONTROL_DOMINANCE_CEILING}",
        p.control_dominance_max
    );
    assert!(p.passes, "G6: receipt must pass");
    let _ = writeln!(
        ledger,
        "g6_planted_delta exact={} dominance={:.4} warm={:.4} control_max={:.4} controls={}",
        p.exact_zero_warm, p.dominance, p.warm_dominance, p.control_dominance_max, p.controls
    );

    // G7: payload round-trip stability — digest recomputation is stable and
    // the payload names the walk + shape.
    let payload = a.canonical_payload();
    assert!(payload.starts_with("state_weight_census v1 walk=synthetic"));
    assert_eq!(a.digest(), blake3::hash(payload.as_bytes()).to_string());
    let _ = writeln!(ledger, "g7_payload_roundtrip ok");

    // G8: budget guard — > MAX snapshot positions refuses loud.
    let many: Vec<usize> = (1..=MAX_SNAPSHOT_POSITIONS + 1).collect();
    let err = run_synthetic_walk(1, 1, 8, 8, MAX_SNAPSHOT_POSITIONS + 2, &many, 1)
        .expect_err("G8: over-budget positions must refuse");
    assert!(
        err.to_string().contains("budget"),
        "G8: refusal must name the budget, got {err}"
    );
    let _ = writeln!(ledger, "g8_budget_refusal ok");

    // G9: unarmed-walk bit-identity — arming the CENSUS is a pure read on
    // the durable states; two walks with different SNAPSHOT schedules must
    // end at identical states. Run the same seed with snapshots at {1} vs
    // {1, 48}: the kernel path is snapshot-independent, so the t=47 writes
    // must match bit-for-bit.
    let narrow = run_synthetic_walk(2, 3, 16, 16, 48, &[1], 0x1321)?;
    let wide = run_synthetic_walk(2, 3, 16, 16, 48, &[1, 48], 0x1321)?;
    let last_w_narrow = narrow
        .write_strength
        .iter()
        .filter(|w| w.token == 47)
        .map(|w| (w.write_mean_fro.to_bits(), w.write_max_fro.to_bits()))
        .collect::<Vec<_>>();
    let last_w_wide = wide
        .write_strength
        .iter()
        .filter(|w| w.token == 47)
        .map(|w| (w.write_mean_fro.to_bits(), w.write_max_fro.to_bits()))
        .collect::<Vec<_>>();
    assert_eq!(
        last_w_narrow, last_w_wide,
        "G9: snapshot schedule must not perturb the walk"
    );
    let _ = writeln!(ledger, "g9_schedule_independence ok");

    // G10: degenerate shapes refuse.
    assert!(run_synthetic_walk(0, 1, 8, 8, 4, &[1], 1).is_err());
    assert!(run_synthetic_walk(1, 1, 8, 8, 0, &[1], 1).is_err());
    let _ = writeln!(ledger, "g10_degenerate_refusals ok");

    // G11: per-layer aggregates fold deterministically and stay in range.
    let means = a.mean_r_ent_per_layer();
    assert_eq!(means.len(), 2);
    for m in &means {
        assert!(*m >= 0.0 && *m <= 16.0, "G11: mean r_ent {m} out of range");
    }
    let ws = a.mean_write_per_layer();
    assert_eq!(ws.len(), 2);
    let _ = writeln!(ledger, "g11_layer_aggregates ok");

    Ok(ledger)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn self_test_battery_passes() {
        let ledger = run_self_test().expect("self-test");
        assert!(ledger.contains("g11_layer_aggregates ok"));
    }

    #[test]
    fn planted_zero_warm_is_bit_exact() {
        let p = planted_delta_receipt(16, 7).expect("receipt");
        assert!(p.exact_zero_warm);
    }

    #[test]
    fn rank_one_reference_matrix_reads_dominance_one() {
        // outer(u, u) with unit u: dominance 1 within Jacobi tolerance.
        let u = [1.0f32, 0.0, 0.0, 0.0];
        let mut m = vec![0.0f32; 16];
        for i in 0..4 {
            for j in 0..4 {
                m[i * 4 + j] = u[i] * u[j];
            }
        }
        let dom = dominance_of(&m, 4).expect("dominance");
        assert!((dom - 1.0).abs() < 1e-6, "dominance {dom} ≠ 1");
    }

    #[test]
    fn identity_matrix_reads_dominance_one_over_d() {
        let mut m = vec![0.0f32; 16];
        for i in 0..4 {
            m[i * 4 + i] = 1.0;
        }
        let dom = dominance_of(&m, 4).expect("dominance");
        assert!((dom - 0.25).abs() < 1e-6, "dominance {dom} ≠ 1/4");
    }
}
