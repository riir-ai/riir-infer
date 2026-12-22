//! The alignment census (riir-infer Issue 1268 — riir-train Research 508,
//! the geometric-imprinting distill's measurement half): closed-form
//! cross-checkpoint geometry at matched relative depths — Procrustes
//! nuclear-norm distance, Koopman ΔH (the same metric on layer-to-layer
//! increments), Haar dyadic pooling along the sequence, and sparse top-32
//! logit KL. Offline by construction (a census instrument, never a serving
//! path); unarmed builds compile the lane to nothing.
//!
//! # The distance (the one design decision the whole lane rides)
//!
//! `d_Proc(Ĥ_A, Ĥ_B) = 2 − 2·‖ŨᵀṼ‖_*/k` over the top-**k token-space**
//! singular bases of the token-centered, unit-Frobenius state batches.
//! Both models run the SAME probe window, so both bases live in R^S —
//! this is what makes the term **width-invariant** (the source's own
//! claim: "all four are coordinate-frame- and width-invariant"; the five
//! frontier families it measures have different widths, so a width-space
//! ŨᵀṼ could not deliver it) and **coordinate-frame invariant** (a
//! feature-space rotation leaves the token Gram unchanged, so the
//! rotated-copy falsifier reads exactly 0). The `/k` normalization is
//! what pins the range to [0, 2] — identical subspaces → Σσ = k → 0,
//! fully orthogonal subspaces → 2. The issue line omits the
//! normalization; the falsifier math requires it (recorded on the issue).
//!
//! Determinism: pure f64 arithmetic over f32 stores, the
//! `katgpt_core::linalg::symmetric_eig` Householder+QL solver (deterministic
//! sweep order, Issue 186), a fixed top-k selection rule (eigenvalue DESC,
//! index ASC tie-break), and distances stored as f32 bits in the canonical
//! payload. The distance itself is invariant to the solver's eigenvector
//! sign/order choices (sign flips and column permutations of a basis leave
//! the singular values of ŨᵀṼ unchanged) — G1 bit-identity is structural,
//! not a hope.
//!
//! Capture: the `closed_form_write` CaptureSink seam is CONSUMED, never
//! forked (the sink_audit extraction lesson) — the bin harvests
//! layer-output residual rows (the residual stream) from the whole-prompt
//! prefill. The TERNARY posture (i1268, `alignment_census_ternary`)
//! consumes the DECODE body's Issue-594 capture hook
//! (`forward_qwen_deltanet_ternary_with_capture` — the same post-layer
//! residual tap, one token per call) instead: the ternary body is
//! decode-driven, and the decode pass yields the KL prefix logits at every
//! position for free (no re-decode), while the cache is bounded to exactly
//! the probe window (the Issue-929 lesson).

use anyhow::{Context as _, Result, bail};

/// Canonical payload magic (the census-family convention: RDMAP1/VOTE1/
/// SNMFM1/NEUCEN1 shapes).
pub const ALGC_MAGIC: &[u8; 5] = b"ALGC1";
/// Payload format version (bumped with the golden fixture, never silently).
/// v2 (2026-12-02, the FIRST REAL foreign cell's finding): per-row `k`
/// carried in the payload + the `k ≤ rows/2` subspace cap. v1 pooled rows
/// whose subspace width approached the token-window size, where any two
/// subspaces coincide by dimensionality (codim ≤ 1) and the distance reads
/// ≈ 0 for ANY pair — the deep Haar bands read exact 0.000000 on a real
/// qwen3.5-0.8B vs 2B FOREIGN pair. Nothing shipped under v1; v1 refuses
/// loud at the version check, never parses half.
pub const FORMAT_VERSION: u8 = 2;
/// Default subspace width cap for the token-space bases.
pub const DEFAULT_K_MAX: usize = 32;
/// Default matched relative-depth count (the source's M).
pub const DEFAULT_MATCHED_DEPTHS: usize = 8;
/// Default KL prefix positions (fresh short prefills, whole-prompt capture
/// stays intact — the capture sink rides the whole prompt only).
pub const DEFAULT_KL_POSITIONS: usize = 8;
/// Top-k support for the sparse logit KL (the source's teacher top-32).
pub const KL_TOP_K: usize = 32;
/// Haar descent stops when a band has fewer rows than this (a subspace
/// narrower than the fixture's k floor reads noise, not geometry).
pub const HAAR_MIN_ROWS: usize = 8;
/// Eigenvalue rank floor, relative to the largest eigenvalue (the centered
/// Gram's constant direction and numeric dust fall below it).
const RANK_FLOOR_REL: f64 = 1e-10;
/// QL iteration cap (the Issue-931 caller posture).
const EIG_MAX_ITERS: usize = 200;

/// The seeded Givens rotation chain over every state row (two mixing
/// passes over `n_embd` rotations each, keyed on the first state row's
/// bytes — the fixture's construction at real width). The rotated-copy
/// falsifier's shared construction: both capture postures (the CPU bin's
/// --rotate-copy and the i1269 GPU bin's) consume THIS one home, never a
/// per-bin copy (a divergent rotation would compare different falsifier
/// models).
pub fn rotate_model_states(states: &[Vec<f32>], cols: usize) -> Result<Vec<Vec<f32>>> {
    let first = states
        .first()
        .ok_or_else(|| anyhow::anyhow!("rotate: empty state set"))?
        .to_vec();
    let first = &first[..first.len().min(4096)];
    let mut bytes = Vec::with_capacity(first.len() * 4);
    for x in first {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    let h = blake3::hash(&bytes);
    let seed = u64::from_le_bytes(h.as_bytes()[..8].try_into().expect("8-byte slice"));
    let mut rng = crate::alignment_census_fixture::SplitMix64(seed);
    let mut out: Vec<Vec<f32>> = states.to_vec();
    for _pass in 0..2 {
        for _step in 0..cols {
            let i = (rng.next_u64() as usize) % cols;
            let j = (rng.next_u64() as usize) % cols;
            if i == j {
                continue;
            }
            let angle = 0.1 * std::f64::consts::PI + 0.3 * std::f64::consts::PI * rng.unit().abs();
            let (c, s) = (angle.cos() as f32, angle.sin() as f32);
            // Every ROW of every layer (chunks of `cols`) — the flat-buffer
            // trap: iterating the layer vec directly walks LAYERS, and
            // indexing one with i/j < cols touches only row 0 (the G3
            // fixture arm caught exactly that class).
            for layer in &mut out {
                for chunk in layer.chunks_mut(cols) {
                    let xi = chunk[i];
                    let xj = chunk[j];
                    chunk[i] = c * xi - s * xj;
                    chunk[j] = s * xi + c * xj;
                }
            }
        }
    }
    Ok(out)
}

/// One model's captured probe store (the census input; built by the bin's
/// capture pass or synthesized by the fixture gates).
#[derive(Clone, Debug)]
pub struct ModelStore {
    /// Checkpoint identity (the file bytes' BLAKE3 hex; a synthetic store
    /// names itself, a rotated-copy arm spells `rotated@<digest>` — the
    /// provenance is typed, never implied).
    pub digest_hex: String,
    /// Captured layer count (the whole stack).
    pub n_layer: usize,
    /// Residual width (may differ across the two stores — the token-space
    /// distance is width-invariant by construction).
    pub n_embd: usize,
    /// Probe window S (rows per layer, in position order).
    pub window: usize,
    /// Per captured layer: states `[window × n_embd]` row-major.
    pub states: Vec<Vec<f32>>,
    /// Per KL prefix position: full-vocab logits (sparsity is applied at
    /// the KL term, not at the store — the reference's top-32 ids need the
    /// other side's logits at ids its own top-32 may not carry).
    pub kl: Vec<KlSnapshot>,
}

/// One KL prefix position's logits.
#[derive(Clone, Debug)]
pub struct KlSnapshot {
    /// The prefix length the logits answer (position `prefix − 1` given
    /// the first `prefix` probe tokens).
    pub prefix: usize,
    /// Full-vocab logits.
    pub logits: Vec<f32>,
}

/// Census knobs (the fixture and the bin pin the same defaults).
#[derive(Clone, Copy, Debug)]
pub struct CensusConfig {
    /// Token-space subspace width cap.
    pub k_max: usize,
    /// Matched relative depths (the source's M).
    pub matched_depths: usize,
    /// KL temperature (a measurement pin — the source's training-loss
    /// temperature is a training constant, never imported; regime caveat).
    pub kl_temperature: f32,
}

impl Default for CensusConfig {
    fn default() -> Self {
        Self {
            k_max: DEFAULT_K_MAX,
            matched_depths: DEFAULT_MATCHED_DEPTHS,
            kl_temperature: 1.0,
        }
    }
}

/// The four census terms (payload discriminants, fixed by v1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CensusTerm {
    /// d_Proc on the states at a matched relative depth.
    State = 1,
    /// d_Proc on the single-layer increments ending at a matched depth.
    Koopman = 2,
    /// d_Proc on a Haar coarse band (dyadic average pooling).
    HaarCoarse = 3,
    /// d_Proc on a Haar detail band (dyadic difference pooling).
    HaarDetail = 4,
}

impl CensusTerm {
    fn id(self) -> u8 {
        self as u8
    }

    fn from_id(id: u8) -> Option<Self> {
        match id {
            1 => Some(CensusTerm::State),
            2 => Some(CensusTerm::Koopman),
            3 => Some(CensusTerm::HaarCoarse),
            4 => Some(CensusTerm::HaarDetail),
            _ => None,
        }
    }

    /// The payload row label (the report's term column).
    pub fn label(self) -> &'static str {
        match self {
            CensusTerm::State => "state",
            CensusTerm::Koopman => "koopman",
            CensusTerm::HaarCoarse => "haar_c",
            CensusTerm::HaarDetail => "haar_d",
        }
    }
}

/// One payload row: a distance at a matched relative depth (and, for the
/// Haar terms, a dyadic level).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CensusRow {
    pub term: CensusTerm,
    /// The matched fraction ×1000 (1..=matched_depths mapped to 1/7..1.0
    /// — `depth_frac_x1000 = j * 1000 / matched_depths`).
    pub depth_frac_x1000: u32,
    /// Dyadic level for the Haar terms (0 for State/Koopman rows).
    pub level: u8,
    /// The subspace width actually compared (the shared top-k token-space
    /// bases after the rank census and the `k ≤ rows/2` cap). Distances are
    /// only comparable across rows of similar k — the consumer reads this,
    /// never guesses it (v2; v1's blind pooling of rows whose k → rows was
    /// the deep-band collapse the first foreign cell caught).
    pub k: u16,
    /// The distance, fixed-precision (f64 arithmetic, f32 bits stored).
    pub distance: f32,
}

/// Per-term aggregates (f32 bits in the payload; f64 arithmetic).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct CensusMeans {
    pub state: f32,
    pub koopman: f32,
    pub haar_coarse: f32,
    pub haar_detail: f32,
    /// KL mean/max over the KL positions.
    pub kl_mean: f32,
    pub kl_max: f32,
}

/// The canonical census artifact (v2 — v1's blind deep-band pooling is
/// superseded; see FORMAT_VERSION).
#[derive(Clone, Debug)]
pub struct CensusArtifact {
    pub format_version: u8,
    pub digest_hex_a: String,
    pub digest_hex_b: String,
    pub corpus_digest_hex: String,
    pub window: usize,
    pub k_max: usize,
    pub matched_depths: usize,
    pub layers_a: usize,
    pub layers_b: usize,
    pub embd_a: usize,
    pub embd_b: usize,
    pub rows: Vec<CensusRow>,
    pub means: CensusMeans,
    /// KL prefix positions actually compared.
    pub kl_positions: usize,
}

/// Matched layer index for fraction `j / matched_depths` (j = 1..=M):
/// `ceil(r·L) − 1`, clamped to `[0, L−1]`. Deterministic; cross-layer-count
/// pairs map per model (relative depth is the pairing, never the absolute
/// layer).
pub fn layer_at_fraction(j: usize, matched_depths: usize, n_layer: usize) -> usize {
    debug_assert!(j >= 1 && j <= matched_depths);
    debug_assert!(n_layer >= 1);
    let r = j as f64 / matched_depths as f64;
    let idx = (r * n_layer as f64).ceil() as isize - 1;
    idx.clamp(0, n_layer as isize - 1) as usize
}

/// Token-centered, unit-Frobenius normalization → f64 `out` `[rows × cols]`.
/// Column means subtracted (the token batch's common mode), then a single
/// Frobenius scale. A zero norm (all rows identical) refuses typed — a
/// degenerate batch has no geometry to align.
fn centered_unit_frobenius(h: &[f32], rows: usize, cols: usize) -> Result<Vec<f64>> {
    if rows == 0 || cols == 0 {
        bail!("alignment census: empty matrix (rows={rows} cols={cols})");
    }
    debug_assert_eq!(h.len(), rows * cols, "state buffer shape");
    let mut out = vec![0.0f64; rows * cols];
    // Column means.
    let mut mean = vec![0.0f64; cols];
    for r in 0..rows {
        let row = &h[r * cols..(r + 1) * cols];
        for (c, &x) in row.iter().enumerate() {
            mean[c] += x as f64;
        }
    }
    for m in &mut mean {
        *m /= rows as f64;
    }
    // Center + Frobenius norm in one pass.
    let mut frob2 = 0.0f64;
    for r in 0..rows {
        let row = &h[r * cols..(r + 1) * cols];
        let out_row = &mut out[r * cols..(r + 1) * cols];
        for (c, &x) in row.iter().enumerate() {
            let v = x as f64 - mean[c];
            frob2 += v * v;
            out_row[c] = v;
        }
    }
    let norm = frob2.sqrt();
    if norm <= 0.0 || !norm.is_finite() {
        bail!("alignment census: degenerate batch (zero Frobenius norm after centering)");
    }
    let inv = 1.0 / norm;
    for v in &mut out {
        *v *= inv;
    }
    Ok(out)
}

/// Top-k token-space singular basis of the centered unit-Frobenius matrix:
/// the Gram `C·Cᵀ` `[rows × rows]`, Householder+QL eigendecomposition, the
/// fixed selection rule (eigenvalue DESC, index ASC), the rank floor.
/// `centered` is `[rows × cols]` row-major. Returns the row-major basis
/// `[rows × k]` and `k`.
fn token_basis_with_cols(
    centered: &[f64],
    rows: usize,
    cols: usize,
    k_max: usize,
) -> Result<(Vec<f64>, usize)> {
    let mut gram = vec![0.0f64; rows * rows];
    for i in 0..rows {
        let ri = &centered[i * cols..(i + 1) * cols];
        for j in i..rows {
            let rj = &centered[j * cols..(j + 1) * cols];
            // Sequential ascending fold (the Issue-940 discipline: any
            // reduction crossing a pinned artifact folds in a fixed order).
            let mut acc = 0.0f64;
            for c in 0..cols {
                acc += ri[c] * rj[c];
            }
            gram[i * rows + j] = acc;
            gram[j * rows + i] = acc;
        }
    }
    let mut eigvals = vec![0.0f64; rows];
    let mut eigvecs = vec![0.0f64; rows * rows];
    {
        let mut scratch = katgpt_core::linalg::SymmetricEigScratch::new();
        katgpt_core::linalg::symmetric_eig(
            &mut eigvals,
            &mut eigvecs,
            &gram,
            &mut scratch,
            rows,
            EIG_MAX_ITERS,
        );
    }
    // Selection order: eigenvalue DESC, index ASC (fixed tie rule).
    let mut order: Vec<usize> = (0..rows).collect();
    order.sort_by(|&a, &b| {
        eigvals[b]
            .partial_cmp(&eigvals[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let max_eig = eigvals[order[0]];
    if max_eig <= 0.0 || !max_eig.is_finite() {
        bail!("alignment census: degenerate Gram (no positive eigenvalue)");
    }
    let floor = RANK_FLOOR_REL * max_eig;
    let rank = order.iter().filter(|&&i| eigvals[i] > floor).count();
    // The discriminative-regime cap: `k ≤ rows/2`. At `k → rows` the two
    // compared subspaces coincide by dimensionality alone (codim ≤ 1 — the
    // principal angles vanish and d_Proc reads ≈ 0 for ANY pair, foreign
    // included): the FIRST REAL foreign cell read exactly this collapse at
    // the deep Haar bands (32/16/8-row bands with k_max=32 → k=31/15/7 →
    // exact 0.000000 on qwen3.5-0.8B vs 2B). rows/2 keeps at least half
    // the token window OUT of both subspaces, where the principal-angle
    // statistic discriminates (independent ≈ 0.85–0.9, aligned ≈ 0).
    let k = rank.max(1).min(k_max).min((rows / 2).max(1));
    let mut basis = vec![0.0f64; rows * k];
    for (col, &src) in order[..k].iter().enumerate() {
        for r in 0..rows {
            basis[r * k + col] = eigvecs[r * rows + src];
        }
    }
    Ok((basis, k))
}

/// `d_Proc` from two row-major bases sharing `k` columns: nuclear norm of
/// `U_Aᵀ·U_B` (via the eig of `MᵀM`, the singular values' squares), then
/// `2 − 2·(Σσ)/k`.
fn procrustes_from_bases(u_a: &[f64], u_b: &[f64], k: usize) -> f64 {
    // M = U_Aᵀ U_B [k × k].
    let mut m = vec![0.0f64; k * k];
    // The bases are [rows × k]; rows is recoverable from the buffer length.
    let rows = u_a.len() / k;
    for i in 0..k {
        for j in 0..k {
            let mut acc = 0.0f64;
            for r in 0..rows {
                acc += u_a[r * k + i] * u_b[r * k + j];
            }
            m[i * k + j] = acc;
        }
    }
    // H = Mᵀ M [k × k] — singular values of M as sqrt of its eigenvalues.
    let mut h = vec![0.0f64; k * k];
    for i in 0..k {
        for j in i..k {
            let mut acc = 0.0f64;
            for t in 0..k {
                acc += m[t * k + i] * m[t * k + j];
            }
            h[i * k + j] = acc;
            h[j * k + i] = acc;
        }
    }
    let mut eigvals = vec![0.0f64; k];
    let mut eigvecs = vec![0.0f64; k * k];
    let mut scratch = katgpt_core::linalg::SymmetricEigScratch::new();
    katgpt_core::linalg::symmetric_eig(
        &mut eigvals,
        &mut eigvecs,
        &h,
        &mut scratch,
        k,
        EIG_MAX_ITERS,
    );
    let mut nuclear = 0.0f64;
    for &lambda in &eigvals {
        // Clamp into [0, 1]: numerical dust below 0 and rounding above 1
        // are both out of range for singular values of an orthonormal
        // product (the fixture's exact-0 arm lives on this clamp).
        let sigma = lambda.clamp(0.0, 1.0).sqrt();
        nuclear += sigma;
    }
    2.0 - 2.0 * nuclear / k as f64
}

/// `d_Proc` between two state matrices of possibly DIFFERENT widths
/// (token-space bases; the width-invariance law), plus the subspace width
/// actually compared (v2 rows carry it — distances are only comparable
/// across rows of similar k).
///
/// * `a`/`b` — `[rows × a_cols]` / `[rows × b_cols]` row-major (the same
///   probe rows in the same order — the pairing Research 646 demands).
/// * `k_max` — the subspace width cap.
pub fn procrustes_distance_k(
    a: &[f32],
    a_cols: usize,
    b: &[f32],
    b_cols: usize,
    rows: usize,
    k_max: usize,
) -> Result<(f64, u16)> {
    if k_max == 0 {
        bail!("alignment census: k_max must be ≥ 1");
    }
    if a_cols == 0 || b_cols == 0 {
        bail!("alignment census: zero column width");
    }
    let c_a = centered_unit_frobenius(a, rows, a_cols)?;
    let c_b = centered_unit_frobenius(b, rows, b_cols)?;
    let (u_a, k_a) = token_basis_with_cols(&c_a, rows, a_cols, k_max)?;
    let (u_b, k_b) = token_basis_with_cols(&c_b, rows, b_cols, k_max)?;
    let k = k_a.min(k_b);
    // Truncate both bases to the shared k (leading columns — the selection
    // order put the strongest directions first on both sides).
    let t_a = truncate_basis(&u_a, k_a, k, rows);
    let t_b = truncate_basis(&u_b, k_b, k, rows);
    let d = procrustes_from_bases(&t_a, &t_b, k);
    let k16 =
        u16::try_from(k).map_err(|_| anyhow::anyhow!("alignment census: k {k} overflows u16"))?;
    Ok((d, k16))
}

/// The distance alone (the pre-v2 callers and the test lanes).
pub fn procrustes_distance(
    a: &[f32],
    a_cols: usize,
    b: &[f32],
    b_cols: usize,
    rows: usize,
    k_max: usize,
) -> Result<f64> {
    Ok(procrustes_distance_k(a, a_cols, b, b_cols, rows, k_max)?.0)
}

fn truncate_basis(u: &[f64], k_full: usize, k: usize, rows: usize) -> Vec<f64> {
    debug_assert!(k <= k_full);
    let mut out = vec![0.0f64; rows * k];
    for r in 0..rows {
        out[r * k..(r + 1) * k].copy_from_slice(&u[r * k_full..r * k_full + k]);
    }
    out
}

/// One Haar band: (term, level, rows, row-major matrix).
pub type HaarBand = (CensusTerm, u8, usize, Vec<f32>);

/// Haar dyadic bands along the token axis: coarse level 0 = the input,
/// then per level `j ≥ 1` the coarse average pair `(x[2i] + x[2i+1])/√2`
/// and the detail difference `(x[2i] − x[2i+1])/√2` (per dimension).
/// The window must be a power of two (the bin enforces it; the fixture
/// synthesizes dyadic windows). Bands stop below `min_rows`.
/// Returns `[(term, level, rows, matrix)]` in deterministic order.
pub fn haar_bands(h: &[f32], rows: usize, cols: usize, min_rows: usize) -> Result<Vec<HaarBand>> {
    if !rows.is_power_of_two() {
        bail!("alignment census: Haar needs a power-of-two window, got rows={rows}");
    }
    let mut bands = Vec::new();
    let mut coarse = h.to_vec();
    let mut level_rows = rows;
    let mut level: u8 = 0;
    bands.push((CensusTerm::HaarCoarse, 0, level_rows, coarse.clone()));
    while level_rows >= 2 && level_rows / 2 >= min_rows {
        let half = level_rows / 2;
        let mut c = vec![0.0f32; half * cols];
        let mut d = vec![0.0f32; half * cols];
        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
        for i in 0..half {
            let r0 = &coarse[(2 * i) * cols..(2 * i + 1) * cols];
            let r1 = &coarse[(2 * i + 1) * cols..(2 * i + 2) * cols];
            let co = &mut c[i * cols..(i + 1) * cols];
            let de = &mut d[i * cols..(i + 1) * cols];
            for (t, (&x0, &x1)) in r0.iter().zip(r1.iter()).enumerate() {
                co[t] = (x0 + x1) * inv_sqrt2;
                de[t] = (x0 - x1) * inv_sqrt2;
            }
        }
        level += 1;
        bands.push((CensusTerm::HaarDetail, level, half, d));
        bands.push((CensusTerm::HaarCoarse, level, half, c.clone()));
        coarse = c;
        level_rows = half;
    }
    Ok(bands)
}

/// The single-layer increment ending at a matched depth: `states[ℓ] −
/// states[ℓ − 1]` (each model's own adjacent layers — "the same metric on
/// ΔH between consecutive depths"). Refuses (returns None) at `ℓ = 0`,
/// where no predecessor layer exists.
fn koopman_delta(store: &ModelStore, layer: usize) -> Option<Vec<f32>> {
    if layer == 0 {
        return None;
    }
    let prev = &store.states[layer - 1];
    let cur = &store.states[layer];
    debug_assert_eq!(prev.len(), cur.len(), "layer state widths must match");
    Some(cur.iter().zip(prev.iter()).map(|(&c, &p)| c - p).collect())
}

/// Top-KL ids: the reference's top-32 logits, descending, ties to the
/// lower id (the fixed tie rule). Returns `[(id, logit)]`.
fn top_k_ids(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    idx.into_iter().take(k).map(|i| (i, logits[i])).collect()
}

/// Temperature-scaled KL(P_A ‖ P_B) over the reference's top-32 support:
/// both sides softmax over THE SAME ids (A's), renormalized on that
/// support — the sparse form (full-vocab softmax would let the tails
/// dominate a comparison the source defines as sparse).
pub fn kl_divergence(a: &KlSnapshot, b: &KlSnapshot, temperature: f32) -> Result<f64> {
    if a.logits.len() != b.logits.len() {
        bail!(
            "alignment census: KL vocab mismatch ({} vs {})",
            a.logits.len(),
            b.logits.len()
        );
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        bail!("alignment census: KL temperature must be > 0");
    }
    let ids = top_k_ids(&a.logits, KL_TOP_K);
    let t = temperature as f64;
    // Softmax over the shared support, numerically stable (subtract the
    // support max first; f64 sequential fold — Issue 940).
    let a_sel: Vec<f64> = ids.iter().map(|&(_, l)| l as f64 / t).collect();
    let b_sel: Vec<f64> = ids.iter().map(|&(id, _)| b.logits[id] as f64 / t).collect();
    let max_a = a_sel.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let max_b = b_sel.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut exp_a = Vec::with_capacity(a_sel.len());
    let mut exp_b = Vec::with_capacity(b_sel.len());
    for (&x, &y) in a_sel.iter().zip(b_sel.iter()) {
        exp_a.push((x - max_a).exp());
        exp_b.push((y - max_b).exp());
    }
    let z_a: f64 = exp_a.iter().sum();
    let z_b: f64 = exp_b.iter().sum();
    let mut kl = 0.0f64;
    for i in 0..exp_a.len() {
        let p = exp_a[i] / z_a;
        let q = exp_b[i] / z_b;
        kl += p * ((p / q).ln());
    }
    Ok(kl)
}

/// The full census over two stores. Windows must match (the same probe
/// rows pair the models); widths may differ.
pub fn run_census(
    a: &ModelStore,
    b: &ModelStore,
    cfg: &CensusConfig,
    corpus_digest_hex: &str,
) -> Result<CensusArtifact> {
    if a.window != b.window {
        bail!(
            "alignment census: window mismatch ({} vs {}) — the models must run the SAME probe rows",
            a.window,
            b.window
        );
    }
    if a.states.len() != a.n_layer || b.states.len() != b.n_layer {
        bail!("alignment census: store layer count vs states length mismatch");
    }
    if a.kl.len() != b.kl.len() {
        bail!(
            "alignment census: KL position count mismatch ({} vs {})",
            a.kl.len(),
            b.kl.len()
        );
    }
    let s = a.window;
    let m = cfg.matched_depths.max(1);
    let mut rows = Vec::new();
    let mut sum_state = 0.0f64;
    let mut n_state = 0usize;
    let mut sum_koop = 0.0f64;
    let mut n_koop = 0usize;
    let mut sum_hc = 0.0f64;
    let mut n_hc = 0usize;
    let mut sum_hd = 0.0f64;
    let mut n_hd = 0usize;
    for j in 1..=m {
        let la = layer_at_fraction(j, m, a.n_layer);
        let lb = layer_at_fraction(j, m, b.n_layer);
        let frac_x1000 = (j * 1000 / m) as u32;
        // State term.
        let (d, k_state) = procrustes_distance_k(
            &a.states[la],
            a.n_embd,
            &b.states[lb],
            b.n_embd,
            s,
            cfg.k_max,
        )
        .with_context(|| format!("state term at fraction {j}/{m}"))?;
        rows.push(CensusRow {
            term: CensusTerm::State,
            depth_frac_x1000: frac_x1000,
            level: 0,
            k: k_state,
            distance: d as f32,
        });
        sum_state += d;
        n_state += 1;
        // Koopman term (skipped at ℓ = 0 on either side — typed guard,
        // disclosed by the row count, never guessed).
        if let (Some(da), Some(db)) = (koopman_delta(a, la), koopman_delta(b, lb)) {
            let (dk, k_koop) = procrustes_distance_k(&da, a.n_embd, &db, b.n_embd, s, cfg.k_max)
                .with_context(|| format!("koopman term at fraction {j}/{m}"))?;
            rows.push(CensusRow {
                term: CensusTerm::Koopman,
                depth_frac_x1000: frac_x1000,
                level: 0,
                k: k_koop,
                distance: dk as f32,
            });
            sum_koop += dk;
            n_koop += 1;
        }
        // Haar terms at the matched depth: bands compared at matching
        // (term, level) — the same window makes the row counts equal.
        let bands_a = haar_bands(&a.states[la], s, a.n_embd, HAAR_MIN_ROWS)?;
        let bands_b = haar_bands(&b.states[lb], s, b.n_embd, HAAR_MIN_ROWS)?;
        for ((ta, lv, ra, ma), (tb, lvb, rb, mb)) in bands_a.iter().zip(bands_b.iter()) {
            if ta != tb || lv != lvb || ra != rb {
                bail!(
                    "alignment census: Haar band mismatch at fraction {j}/{m} \
                     (({ta:?},{lv},{ra}) vs ({tb:?},{lvb},{rb}))"
                );
            }
            let (dh, k_h) = procrustes_distance_k(ma, a.n_embd, mb, b.n_embd, *ra, cfg.k_max)
                .with_context(|| format!("haar term {ta:?} level {lv} at fraction {j}/{m}"))?;
            let row = CensusRow {
                term: *ta,
                depth_frac_x1000: frac_x1000,
                level: *lv,
                k: k_h,
                distance: dh as f32,
            };
            match ta {
                CensusTerm::HaarCoarse => {
                    sum_hc += dh;
                    n_hc += 1;
                }
                CensusTerm::HaarDetail => {
                    sum_hd += dh;
                    n_hd += 1;
                }
                _ => unreachable!("haar_bands yields only Haar terms"),
            }
            rows.push(row);
        }
    }
    // KL term over the paired prefix positions.
    let mut kl_sum = 0.0f64;
    let mut kl_max = 0.0f64;
    let mut kl_n = 0usize;
    for (sa, sb) in a.kl.iter().zip(b.kl.iter()) {
        if sa.prefix != sb.prefix {
            bail!(
                "alignment census: KL prefix mismatch ({} vs {})",
                sa.prefix,
                sb.prefix
            );
        }
        let kl = kl_divergence(sa, sb, cfg.kl_temperature)
            .with_context(|| format!("KL at prefix {}", sa.prefix))?;
        kl_sum += kl;
        kl_max = kl_max.max(kl);
        kl_n += 1;
    }
    let mean = |sum: f64, n: usize| (if n == 0 { 0.0 } else { sum / n as f64 }) as f32;
    let mut artifact = CensusArtifact {
        format_version: FORMAT_VERSION,
        digest_hex_a: a.digest_hex.clone(),
        digest_hex_b: b.digest_hex.clone(),
        corpus_digest_hex: corpus_digest_hex.to_string(),
        window: s,
        k_max: cfg.k_max,
        matched_depths: m,
        layers_a: a.n_layer,
        layers_b: b.n_layer,
        embd_a: a.n_embd,
        embd_b: b.n_embd,
        rows,
        means: CensusMeans {
            state: mean(sum_state, n_state),
            koopman: mean(sum_koop, n_koop),
            haar_coarse: mean(sum_hc, n_hc),
            haar_detail: mean(sum_hd, n_hd),
            kl_mean: mean(kl_sum, kl_n),
            kl_max: kl_max as f32,
        },
        kl_positions: kl_n,
    };
    artifact.rows.sort_by(|x, y| {
        x.term
            .id()
            .cmp(&y.term.id())
            .then(x.depth_frac_x1000.cmp(&y.depth_frac_x1000))
            .then(x.level.cmp(&y.level))
    });
    Ok(artifact)
}

impl CensusArtifact {
    /// Canonical bytes: magic + version + fixed-width header + rows (f32
    /// as-bits) + means, in the pinned field order. Deterministic by
    /// construction (no HashMap, no float formatting).
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(ALGC_MAGIC);
        b.push(self.format_version);
        b.extend_from_slice(&(self.window as u32).to_le_bytes());
        b.extend_from_slice(&(self.k_max as u32).to_le_bytes());
        b.extend_from_slice(&(self.matched_depths as u32).to_le_bytes());
        b.extend_from_slice(&(self.layers_a as u32).to_le_bytes());
        b.extend_from_slice(&(self.layers_b as u32).to_le_bytes());
        b.extend_from_slice(&(self.embd_a as u32).to_le_bytes());
        b.extend_from_slice(&(self.embd_b as u32).to_le_bytes());
        b.extend_from_slice(&(self.kl_positions as u32).to_le_bytes());
        for field in [
            &self.digest_hex_a,
            &self.digest_hex_b,
            &self.corpus_digest_hex,
        ] {
            b.extend_from_slice(&(field.len() as u32).to_le_bytes());
            b.extend_from_slice(field.as_bytes());
        }
        b.extend_from_slice(&(self.rows.len() as u32).to_le_bytes());
        for row in &self.rows {
            b.push(row.term.id());
            b.extend_from_slice(&row.depth_frac_x1000.to_le_bytes());
            b.push(row.level);
            b.extend_from_slice(&row.k.to_le_bytes());
            b.extend_from_slice(&row.distance.to_le_bytes());
        }
        for m in [
            self.means.state,
            self.means.koopman,
            self.means.haar_coarse,
            self.means.haar_detail,
            self.means.kl_mean,
            self.means.kl_max,
        ] {
            b.extend_from_slice(&m.to_le_bytes());
        }
        b.shrink_to_fit();
        b
    }

    /// BLAKE3 over the canonical bytes (the artifact's digest pin).
    pub fn digest(&self) -> [u8; 32] {
        *blake3::hash(&self.canonical_bytes()).as_bytes()
    }

    /// The artifact file: canonical bytes + the 32-byte BLAKE3 trailer.
    pub fn artifact_bytes(&self) -> Vec<u8> {
        let mut b = self.canonical_bytes();
        b.extend_from_slice(&self.digest());
        b
    }

    /// Parse + verify (magic, version, trailer) — a torn or foreign file
    /// refuses loud, never parses half.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let body_len = bytes
            .len()
            .checked_sub(32)
            .context("alignment census artifact: too short for the BLAKE3 trailer")?;
        let (body, trailer) = bytes.split_at(body_len);
        let expect = blake3::hash(body);
        if trailer != expect.as_bytes() {
            bail!("alignment census artifact: BLAKE3 trailer mismatch (torn or foreign file)");
        }
        if body.len() < 5 + 1 + 4 * 8 {
            bail!("alignment census artifact: header truncated");
        }
        if &body[..5] != ALGC_MAGIC {
            bail!("alignment census artifact: bad magic");
        }
        if body[5] != FORMAT_VERSION {
            bail!(
                "alignment census artifact: format version {} unsupported (this reader pins v{FORMAT_VERSION})",
                body[5]
            );
        }
        let mut cur = &body[6..];
        let rd_u32 = |cur: &mut &[u8]| -> u32 {
            let v = u32::from_le_bytes([cur[0], cur[1], cur[2], cur[3]]);
            *cur = &cur[4..];
            v
        };
        let window = rd_u32(&mut cur) as usize;
        let k_max = rd_u32(&mut cur) as usize;
        let matched_depths = rd_u32(&mut cur) as usize;
        let layers_a = rd_u32(&mut cur) as usize;
        let layers_b = rd_u32(&mut cur) as usize;
        let embd_a = rd_u32(&mut cur) as usize;
        let embd_b = rd_u32(&mut cur) as usize;
        let kl_positions = rd_u32(&mut cur) as usize;
        let rd_str = |cur: &mut &[u8]| -> Result<String> {
            if cur.len() < 4 {
                bail!("alignment census artifact: string header truncated");
            }
            let len = rd_u32(cur) as usize;
            if cur.len() < len {
                bail!("alignment census artifact: string body truncated");
            }
            let s = std::str::from_utf8(&cur[..len])
                .context("alignment census artifact: digest field not UTF-8")?
                .to_string();
            *cur = &cur[len..];
            Ok(s)
        };
        let digest_hex_a = rd_str(&mut cur)?;
        let digest_hex_b = rd_str(&mut cur)?;
        let corpus_digest_hex = rd_str(&mut cur)?;
        if cur.len() < 4 {
            bail!("alignment census artifact: row count truncated");
        }
        let n_rows = rd_u32(&mut cur) as usize;
        // v2 rows are 12 bytes (term + depth + level + k + distance); v1's
        // 10-byte rows refuse at the version check above.
        if cur.len() < n_rows * 12 {
            bail!("alignment census artifact: row body truncated");
        }
        let mut rows = Vec::with_capacity(n_rows);
        for _ in 0..n_rows {
            let term = CensusTerm::from_id(cur[0])
                .context("alignment census artifact: unknown term id")?;
            let depth_frac_x1000 = u32::from_le_bytes([cur[1], cur[2], cur[3], cur[4]]);
            let level = cur[5];
            let k = u16::from_le_bytes([cur[6], cur[7]]);
            let distance = f32::from_le_bytes([cur[8], cur[9], cur[10], cur[11]]);
            rows.push(CensusRow {
                term,
                depth_frac_x1000,
                level,
                k,
                distance,
            });
            cur = &cur[12..];
        }
        if cur.len() < 6 * 4 {
            bail!("alignment census artifact: means truncated");
        }
        let rd_f32 = |cur: &mut &[u8]| {
            let v = f32::from_le_bytes([cur[0], cur[1], cur[2], cur[3]]);
            *cur = &cur[4..];
            v
        };
        let means = CensusMeans {
            state: rd_f32(&mut cur),
            koopman: rd_f32(&mut cur),
            haar_coarse: rd_f32(&mut cur),
            haar_detail: rd_f32(&mut cur),
            kl_mean: rd_f32(&mut cur),
            kl_max: rd_f32(&mut cur),
        };
        if !cur.is_empty() {
            bail!(
                "alignment census artifact: {} trailing bytes after the means",
                cur.len()
            );
        }
        Ok(Self {
            format_version: FORMAT_VERSION,
            digest_hex_a,
            digest_hex_b,
            corpus_digest_hex,
            window,
            k_max,
            matched_depths,
            layers_a,
            layers_b,
            embd_a,
            embd_b,
            rows,
            means,
            kl_positions,
        })
    }

    /// Write `alignment_census.algc` into `dir`, return the digest hex.
    pub fn write(&self, dir: &std::path::Path) -> Result<String> {
        std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        let path = dir.join("alignment_census.algc");
        std::fs::write(&path, self.artifact_bytes())
            .with_context(|| format!("write {}", path.display()))?;
        let hex: String = self.digest().iter().map(|b| format!("{b:02x}")).collect();
        Ok(hex)
    }

    /// The text report (deterministic; numbers only — the bands come from
    /// the first real cells, the report never verdicts).
    pub fn render(&self, title_a: &str, title_b: &str) -> String {
        let mut out = String::new();
        out.push_str("alignment census (Procrustes nuclear-norm / Koopman / Haar / top-32 KL)\n");
        out.push_str(&format!(
            "  a: {title_a} (digest {})\n  b: {title_b} (digest {})\n",
            self.digest_hex_a, self.digest_hex_b
        ));
        out.push_str(&format!(
            "  corpus digest {} | window {} | k_max {} | matched depths {} | layers {}/{} | embd {}/{} | kl positions {}\n",
            self.corpus_digest_hex,
            self.window,
            self.k_max,
            self.matched_depths,
            self.layers_a,
            self.layers_b,
            self.embd_a,
            self.embd_b,
            self.kl_positions,
        ));
        out.push_str("  term     depth  level     k  d\n");
        for row in &self.rows {
            out.push_str(&format!(
                "  {:<8} {:>4}.{:03} {:>5} {:>5}   {:.6}\n",
                row.term.label(),
                row.depth_frac_x1000 / 1000,
                row.depth_frac_x1000 % 1000,
                row.level,
                row.k,
                row.distance
            ));
        }
        out.push_str(&format!(
            "  means: state {:.6} | koopman {:.6} | haar_c {:.6} | haar_d {:.6} | kl_mean {:.6} | kl_max {:.6}\n",
            self.means.state,
            self.means.koopman,
            self.means.haar_coarse,
            self.means.haar_detail,
            self.means.kl_mean,
            self.means.kl_max,
        ));
        out
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// The TERNARY capture posture (i1268 item 1 — the Bonsai-2 vs 2.5 pair).
//
// The ternary body is DECODE-driven (`run_census_ternary`'s shape: one
// token per `forward_qwen_deltanet_ternary` call), so the posture consumes
// the body's own Issue-594 capture hook — the same post-layer residual tap
// the dense CaptureSink observes, zero new forward write-sites. Two
// posture facts are load-bearing:
//
// 1. The cache is bounded to EXACTLY the probe window (the Issue-929
//    lesson: a 27B hybrid's unbounded cache demands >100 GiB).
// 2. The decode pass yields the logits after EVERY position, so the KL
//    prefix snapshots ride the capture pass for free — the dense posture
//    needs fresh prefix prefills because its capture sink is
//    whole-prompt-only; the decode posture has no such constraint, and
//    `KlSnapshot.prefix` is defined as exactly "logits at position
//    prefix − 1 given the first `prefix` probe tokens".
// ─────────────────────────────────────────────────────────────────────────────
#[cfg(feature = "alignment_census_ternary")]
pub mod ternary_posture {
    use super::KlSnapshot;
    use crate::deltanet::effective_rotary_dim;
    use crate::deltanet::forward::{HybridCache, HybridForwardScratch};
    use crate::deltanet::ternary_forward::forward_qwen_deltanet_ternary_with_capture;
    use crate::deltanet::ternary_weights::QwenDeltaNetTernaryWeights;
    use crate::rope::RopeFreqTable;
    use crate::types::Config;

    /// One ternary model's captured probe store inputs: the per-layer
    /// residual states (`[window × n_embd]` row-major per layer, position
    /// order — the `ModelStore.states` slab) + the KL prefix snapshots
    /// harvested from the same decode pass.
    pub struct TernaryCaptureOut {
        pub states: Vec<Vec<f32>>,
        pub kl: Vec<KlSnapshot>,
    }

    /// Capture a ternary checkpoint's residual states over `seq` via the
    /// decode body's capture hook, harvesting the KL prefix logits from the
    /// same pass. Deterministic (the decode body is arithmetic-stable under
    /// the pool posture); the capture hook is a pure observer —
    /// `Some(buf)` is bit-identical to `None` (the 594 contract, gated
    /// again by the fixture).
    ///
    /// `progress_every > 0` prints one `pos k/window` line per k positions
    /// (the i1300 law: a long cell never crawls blind).
    pub fn capture_states_ternary(
        weights: &QwenDeltaNetTernaryWeights,
        config: &Config,
        seq: &[usize],
        kl_positions: usize,
        progress_every: usize,
    ) -> Result<TernaryCaptureOut, String> {
        let window = seq.len();
        if window == 0 {
            return bail_str("census window is empty");
        }
        if !window.is_power_of_two() {
            return bail_str(format!(
                "census window {window} must be a power of two (the Haar descent needs a dyadic window)"
            ));
        }
        if kl_positions == 0 {
            return bail_str("kl_positions must be >= 1");
        }

        // The census posture: block_size = the window (the sink_audit
        // census_posture shape; the Issue-929 lesson keeps the 27B cache
        // bounded to the window, never the model's 128k-class block).
        let mut posture = config.clone();
        posture.block_size = window;
        let cache = HybridCache::with_layer_types_bounded(&posture, &weights.layer_types, window);
        let mut cache = cache;
        let mut scratch = HybridForwardScratch::new(&posture);
        let rope = RopeFreqTable::new(posture.rope_theta, effective_rotary_dim(&posture));

        let n = config.n_embd;
        let n_layers = config.n_layer;
        // The 594 hook's pre-sized capture buffer (no allocation in the
        // capture path): per layer, one token's residual row.
        let mut capture_buf: Vec<Vec<f32>> = vec![vec![0.0f32; n]; n_layers];
        // The state slab: [layer][window × n] row-major — the ModelStore
        // contract.
        let mut states: Vec<Vec<f32>> = vec![vec![0.0f32; window * n]; n_layers];

        // The KL prefix set — the dense convention (prefix = window·p/kl).
        let mut kl_prefixes: Vec<usize> = Vec::with_capacity(kl_positions);
        for p in 1..=kl_positions {
            let prefix = window * p / kl_positions;
            if prefix == 0 || prefix > window || kl_prefixes.last() == Some(&prefix) {
                continue;
            }
            kl_prefixes.push(prefix);
        }

        let vocab = config.vocab_size;
        let mut logits = vec![0.0f32; vocab];
        let mut kl: Vec<KlSnapshot> = Vec::with_capacity(kl_prefixes.len());
        let mut kl_next = 0usize;

        let t0 = std::time::Instant::now();
        for (pos, &token) in seq.iter().enumerate() {
            forward_qwen_deltanet_ternary_with_capture(
                &mut logits,
                weights,
                &mut cache,
                token,
                pos,
                &posture,
                &mut scratch,
                &rope,
                Some(&mut capture_buf),
            );
            for (l, row) in capture_buf.iter().enumerate() {
                states[l][pos * n..(pos + 1) * n].copy_from_slice(&row[..n]);
            }
            if kl_next < kl_prefixes.len() && pos + 1 == kl_prefixes[kl_next] {
                kl.push(KlSnapshot {
                    prefix: kl_prefixes[kl_next],
                    logits: logits.clone(),
                });
                kl_next += 1;
            }
            if progress_every > 0 && (pos + 1) % progress_every == 0 {
                let sp = t0.elapsed().as_secs_f32() / (pos + 1) as f32;
                println!(
                    "# ternary capture: pos {}/{} · {:.3} s/pos · elapsed {:.1}s",
                    pos + 1,
                    window,
                    sp,
                    t0.elapsed().as_secs_f32()
                );
            }
        }

        if kl.len() != kl_prefixes.len() {
            return bail_str(format!(
                "KL harvest mismatch: {} snapshots for {} prefixes",
                kl.len(),
                kl_prefixes.len()
            ));
        }
        Ok(TernaryCaptureOut { states, kl })
    }

    fn bail_str(msg: impl std::fmt::Display) -> Result<TernaryCaptureOut, String> {
        Err(msg.to_string())
    }
}
