//! Issue 1357 — SwiGLU symmetry teleportation as a quantize-export
//! pre-conditioner (POC, opt-in `swiglu_teleport`, measurement-only).
//!
//! The diagonal SwiGLU symmetry `(W_up[k,:], W_down[:,k]) ↦ (c_k·W_up[k,:],
//! c_k⁻¹·W_down[:,k])` is iso-loss in exact arithmetic (`silu(g)·(c·u)·c⁻¹ =
//! silu(g)·u`); in fp32 it is exact up to rounding (asserted ≤ 1e-6
//! relative, never bit-identity — `(c·a)(c⁻¹·b)` rounds unless `c` is a
//! power of two). This module carries:
//!
//! - the typed balance-exponent table ([`SymmetryFamily`] →
//!   [`BalanceExponents`], `c* = (r₁/r₂)^(1/(2(a+b)))` — never a hardcoded
//!   1/4; riir-train Research 516 B3);
//! - the probe-moment accumulator ([`PairProbe`]) — per-channel squared
//!   gradient norms of both sides of the pair, EMA over calibration batches
//!   (bias-corrected; α ≈ 0.05 class). **Proxy disclosure:** riir-infer has
//!   no backward pass, so the upstream gradient at the MLP output is taken
//!   ISOTROPIC (`E[g gᵀ] = σ²I`) and the per-channel norms are its closed-form
//!   expectation — `‖G_up[k,:]‖² ∝ ‖W_down[:,k]‖²·Σ silu(g_k)²‖x‖²`,
//!   `‖G_down[:,k]‖² ∝ n_out·Σ h_k²` (σ² cancels in the ratio). The bias:
//!   real loss gradients are anisotropic across output channels; the proxy
//!   weights every output direction equally;
//! - the damped scale solve ([`solve_scales_into`] — geomean-centred, `^α`,
//!   clamped; Research 516 B5) and the pair rescale ([`apply_pair_scale`]);
//! - the mandatory AWQ-class control arm ([`awq_search`] — the cheapest
//!   faithful form: `s_k = mean|h_k|^α`, grid over α, minimum calibration
//!   output error of the quantized down projection; the `mean|h|` statistic
//!   is katgpt-core's `act_channel_moments`, consumed, never forked);
//! - the quantization round trip over the lane's existing encoders
//!   ([`QuantFormat`] — `Q4_K` ggml-exact, `Q2_0` symmetric RTN — the
//!   Ternary-Bonsai wire format, absmax per 128-weight group). The `Q3_K`
//!   round-trip FIXTURE encoder is NOT usable here: it pins `d = 1` and a
//!   ≥ 1 sub-scale, so real-magnitude weights round to zero (measured
//!   relative error 1.0 on qwen3.5-0.8B in the first cell run);
//! - the FFN-input row capture the dense forward fills ([`FfnInputCapture`]).
//!
//! Decision-relevant reductions (the AWQ α pick) use pinned sequential
//! folds (per-row f64 partials stored by index, folded ascending — the
//! Issue-940 law); the scale solve is elementwise. Hot loops write into
//! caller scratch.

use crate::quant::q2_0::{BlockQ2_0, dequantize_row_q2_0, quantize_row_q2_0_symmetric};
use crate::quant::q4k::{BlockQ4K, QK_K, dequantize_row_q4_k, quantize_row_q4_k};
use rayon::prelude::*;

// ---------------------------------------------------------------------------
// Typed balance-exponent table
// ---------------------------------------------------------------------------

/// The weight exponents `(a, −b)` of a paired-rescale symmetry: the first
/// side scales by `c^a`, the second by `c^−b`. Under the rescale the
/// relative gradient norms move as `(c^(−2a), c^(+2b))`, so equalization
/// gives `c* = (r₁/r₂)^(1/(2(a+b)))`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BalanceExponents {
    pub a: u8,
    pub b: u8,
}

impl BalanceExponents {
    /// `1 / (2(a+b))`.
    pub const fn exponent(self) -> f64 {
        1.0 / (2.0 * (self.a as f64 + self.b as f64))
    }
}

/// The paired-rescale symmetry families the exponent law covers.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SymmetryFamily {
    /// SwiGLU diagonal (W_up row ·c, W_down column ·c⁻¹): (1, 1) → 1/4.
    SwiGlu = 0,
    /// ReLU² (W_fc ·c, W_proj ·c⁻²): (1, 2) → 1/6.
    ReluSquared = 1,
}

/// The const table, indexed by `SymmetryFamily as usize`.
pub const FAMILY_EXPONENTS: [BalanceExponents; 2] = [
    BalanceExponents { a: 1, b: 1 },
    BalanceExponents { a: 1, b: 2 },
];

impl SymmetryFamily {
    pub const fn exponents(self) -> BalanceExponents {
        FAMILY_EXPONENTS[self as usize]
    }
}

/// The scale-solve configuration (Research 516 B5 defaults).
#[derive(Clone, Copy, Debug)]
pub struct TeleportConfig {
    pub family: SymmetryFamily,
    /// The damping exponent α in `c = (c*/geomean(c*))^α`.
    pub damping: f64,
    pub clamp_lo: f64,
    pub clamp_hi: f64,
}

impl TeleportConfig {
    /// The pre-registered posture: SwiGLU, ^0.25, clamp [0.5, 2.0].
    pub const PRE_REGISTERED: Self = Self {
        family: SymmetryFamily::SwiGlu,
        damping: 0.25,
        clamp_lo: 0.5,
        clamp_hi: 2.0,
    };
}

// ---------------------------------------------------------------------------
// Probe moments (isotropic-upstream proxy, EMA over batches)
// ---------------------------------------------------------------------------

#[inline]
fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// Per-channel squared probe-gradient norms of one SwiGLU pair, EMA over
/// calibration batches (bias-corrected).
#[derive(Clone, Debug)]
pub struct PairProbe {
    d_ff: usize,
    n_out: usize,
    alpha: f64,
    steps: u32,
    batch_rows: u32,
    ema_up: Vec<f64>,
    ema_down: Vec<f64>,
    batch_up: Vec<f64>,
    batch_down: Vec<f64>,
}

impl PairProbe {
    pub fn new(d_ff: usize, n_out: usize, alpha: f64) -> Self {
        assert!(alpha > 0.0 && alpha <= 1.0, "pair probe: alpha in (0, 1]");
        Self {
            d_ff,
            n_out,
            alpha,
            steps: 0,
            batch_rows: 0,
            ema_up: vec![0.0; d_ff],
            ema_down: vec![0.0; d_ff],
            batch_up: vec![0.0; d_ff],
            batch_down: vec![0.0; d_ff],
        }
    }

    /// Fold one token: `x` the FFN input (norm-applied), `gate_pre` the
    /// pre-activation gate row, `h` the SwiGLU hidden row, `down_col_sq`
    /// the per-column `‖W_down[:,k]‖²`.
    pub fn observe(&mut self, x: &[f32], gate_pre: &[f32], h: &[f32], down_col_sq: &[f64]) {
        debug_assert_eq!(gate_pre.len(), self.d_ff);
        debug_assert_eq!(h.len(), self.d_ff);
        debug_assert_eq!(down_col_sq.len(), self.d_ff);
        let mut x_sq = 0.0f64;
        for &v in x {
            x_sq += (v as f64) * (v as f64);
        }
        let n_out = self.n_out as f64;
        for k in 0..self.d_ff {
            let s = silu(gate_pre[k]) as f64;
            self.batch_up[k] += down_col_sq[k] * s * s * x_sq;
            let hk = h[k] as f64;
            self.batch_down[k] += n_out * hk * hk;
        }
        self.batch_rows += 1;
    }

    /// Close one calibration batch: EMA-fold the batch means.
    pub fn end_batch(&mut self) {
        if self.batch_rows == 0 {
            return;
        }
        let inv = 1.0 / self.batch_rows as f64;
        let a = self.alpha;
        for k in 0..self.d_ff {
            self.ema_up[k] = (1.0 - a) * self.ema_up[k] + a * self.batch_up[k] * inv;
            self.ema_down[k] = (1.0 - a) * self.ema_down[k] + a * self.batch_down[k] * inv;
            self.batch_up[k] = 0.0;
            self.batch_down[k] = 0.0;
        }
        self.batch_rows = 0;
        self.steps += 1;
    }

    pub fn steps(&self) -> u32 {
        self.steps
    }

    /// Bias-corrected EMA of `‖G_up[k,:]‖²` (unit-free: σ² dropped).
    pub fn up_sq_into(&self, out: &mut [f64]) {
        let corr = self.bias_correction();
        for (o, &v) in out.iter_mut().zip(&self.ema_up) {
            *o = v * corr;
        }
    }

    /// Bias-corrected EMA of `‖G_down[:,k]‖²`.
    pub fn down_sq_into(&self, out: &mut [f64]) {
        let corr = self.bias_correction();
        for (o, &v) in out.iter_mut().zip(&self.ema_down) {
            *o = v * corr;
        }
    }

    fn bias_correction(&self) -> f64 {
        assert!(self.steps > 0, "pair probe: read before any batch closed");
        1.0 / (1.0 - (1.0 - self.alpha).powi(self.steps as i32))
    }
}

/// `σ(log v)` — the population std of `log v` over channels with the
/// Research-516 floor `v ≥ max(v)·1e-12` (the chord/deficit diagnostic).
pub fn log_spread(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut vmax = 0.0f64;
    for &x in v {
        if x > vmax {
            vmax = x;
        }
    }
    let floor = (vmax * 1e-12).max(f64::MIN_POSITIVE);
    let n = v.len() as f64;
    let mut mean = 0.0f64;
    for &x in v {
        mean += x.max(floor).ln();
    }
    mean /= n;
    let mut var = 0.0f64;
    for &x in v {
        let d = x.max(floor).ln() - mean;
        var += d * d;
    }
    (var / n).sqrt()
}

// ---------------------------------------------------------------------------
// Scale solve + pair rescale
// ---------------------------------------------------------------------------

/// Per-row `‖W[k,:]‖²` of a row-major `[rows, cols]` matrix.
pub fn row_sq_norms_into(w: &[f32], rows: usize, cols: usize, out: &mut [f64]) {
    assert_eq!(w.len(), rows * cols);
    assert_eq!(out.len(), rows);
    for (k, o) in out.iter_mut().enumerate() {
        let mut s = 0.0f64;
        for &v in &w[k * cols..(k + 1) * cols] {
            s += (v as f64) * (v as f64);
        }
        *o = s;
    }
}

/// Per-column `‖W[:,k]‖²` of a row-major `[rows, cols]` matrix.
pub fn col_sq_norms_into(w: &[f32], rows: usize, cols: usize, out: &mut [f64]) {
    assert_eq!(w.len(), rows * cols);
    assert_eq!(out.len(), cols);
    out.fill(0.0);
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        for (o, &v) in out.iter_mut().zip(row) {
            *o += (v as f64) * (v as f64);
        }
    }
}

/// The damped teleport scales: `r_up = ‖G_up‖/‖W_up‖`, `r_down =
/// ‖G_down‖/‖W_down‖`, `c* = (r_up/r_down)^(1/(2(a+b)))`, then `c =
/// (c*/geomean(c*))^α` clamped to `[lo, hi]`. Inputs are SQUARED norms.
/// Returns `|mean(log c)|` before the clamp (the scale-preservation read,
/// `< 1e-12` by construction when no channel clamps).
pub fn solve_scales_into(
    up_grad_sq: &[f64],
    down_grad_sq: &[f64],
    up_row_sq: &[f64],
    down_col_sq: &[f64],
    cfg: TeleportConfig,
    out: &mut [f32],
) -> f64 {
    let d = out.len();
    assert!(
        up_grad_sq.len() == d
            && down_grad_sq.len() == d
            && up_row_sq.len() == d
            && down_col_sq.len() == d,
        "solve_scales: width mismatch"
    );
    let e = cfg.family.exponents().exponent();
    const TINY: f64 = 1e-300;
    // log c* per channel (kept in f64 inside `out`'s pass via two folds).
    let mut mean_log = 0.0f64;
    for k in 0..d {
        let r_up = (up_grad_sq[k].max(TINY) / up_row_sq[k].max(TINY)).sqrt();
        let r_dn = (down_grad_sq[k].max(TINY) / down_col_sq[k].max(TINY)).sqrt();
        mean_log += e * (r_up / r_dn).ln();
    }
    mean_log /= d as f64;
    let mut post_mean = 0.0f64;
    for k in 0..d {
        let r_up = (up_grad_sq[k].max(TINY) / up_row_sq[k].max(TINY)).sqrt();
        let r_dn = (down_grad_sq[k].max(TINY) / down_col_sq[k].max(TINY)).sqrt();
        let log_c = cfg.damping * (e * (r_up / r_dn).ln() - mean_log);
        post_mean += log_c;
        out[k] = log_c.exp().clamp(cfg.clamp_lo, cfg.clamp_hi) as f32;
    }
    (post_mean / d as f64).abs()
}

/// Apply the pair rescale in place: `W_up[k,:] *= c_k`, `W_down[:,k] /=
/// c_k`. `up` is `[d_ff, n_in]`, `down` is `[n_out, d_ff]`, row-major.
pub fn apply_pair_scale(up: &mut [f32], down: &mut [f32], n_in: usize, n_out: usize, c: &[f32]) {
    let d_ff = c.len();
    assert_eq!(up.len(), d_ff * n_in, "apply_pair_scale: up shape");
    assert_eq!(down.len(), n_out * d_ff, "apply_pair_scale: down shape");
    for (k, &ck) in c.iter().enumerate() {
        for v in &mut up[k * n_in..(k + 1) * n_in] {
            *v *= ck;
        }
    }
    for r in 0..n_out {
        for (v, &ck) in down[r * d_ff..(r + 1) * d_ff].iter_mut().zip(c) {
            *v /= ck;
        }
    }
}

// ---------------------------------------------------------------------------
// Quantization round trip (the lane's existing encoders)
// ---------------------------------------------------------------------------

/// The target formats. Both are row-group formats along the INPUT axis
/// (Q4_K super-block 256 / sub-block 32; Q2_0 group 128): a W_up row
/// rescale is absorbed by that row's scales; a W_down column rescale cuts
/// across groups.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantFormat {
    /// `Q4_K` — ggml-exact port, 4.5 bpw.
    Q4K = 0,
    /// `Q2_0` — symmetric RTN ternary (`{-d, 0, +d}`, `d = f16(amax)` per
    /// 128-weight group), 2.125 bpw.
    Q2_0Sym = 1,
}

impl QuantFormat {
    pub const ALL: [Self; 2] = [Self::Q4K, Self::Q2_0Sym];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Q4K => "q4_k",
            Self::Q2_0Sym => "q2_0_sym",
        }
    }

    pub const fn bpw(self) -> f64 {
        match self {
            Self::Q4K => 144.0 * 8.0 / 256.0,
            Self::Q2_0Sym => 34.0 * 8.0 / 128.0,
        }
    }
}

/// Reusable block buffers for one row width.
#[derive(Clone, Debug)]
pub struct QuantScratch {
    q4: Vec<BlockQ4K>,
    q2: Vec<BlockQ2_0>,
}

impl QuantScratch {
    pub fn for_width(cols: usize) -> Self {
        assert!(
            cols.is_multiple_of(QK_K),
            "quant scratch: width {cols} not a multiple of {QK_K}"
        );
        let nb = cols / QK_K;
        Self {
            q4: vec![bytemuck::Zeroable::zeroed(); nb],
            q2: Vec::with_capacity(cols / 128),
        }
    }
}

/// Quantize + dequantize one row into `dst`.
pub fn round_trip_row(fmt: QuantFormat, src: &[f32], dst: &mut [f32], s: &mut QuantScratch) {
    match fmt {
        QuantFormat::Q4K => {
            quantize_row_q4_k(src, &mut s.q4);
            dequantize_row_q4_k(&s.q4, dst);
        }
        QuantFormat::Q2_0Sym => {
            s.q2.clear();
            quantize_row_q2_0_symmetric(src, &mut s.q2);
            dequantize_row_q2_0(&s.q2, dst);
        }
    }
}

/// Round-trip a whole row-major matrix (rows in parallel; each row is
/// independent so the result is order-free).
pub fn round_trip_matrix(fmt: QuantFormat, w: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(w.len(), rows * cols);
    let mut out = vec![0.0f32; w.len()];
    out.par_chunks_mut(cols)
        .zip(w.par_chunks(cols))
        .for_each_init(
            || QuantScratch::for_width(cols),
            |s, (dst, src)| round_trip_row(fmt, src, dst, s),
        );
    out
}

// ---------------------------------------------------------------------------
// AWQ-class control arm
// ---------------------------------------------------------------------------

/// The AWQ pick for one down projection.
#[derive(Clone, Debug)]
pub struct AwqPick {
    pub alpha: f32,
    /// Per-input-channel scales (geomean-normalized); fold as
    /// `W_down[:,k] *= s_k`, `W_up[k,:] /= s_k` — i.e. `apply_pair_scale`
    /// with `c_k = 1/s_k`.
    pub s: Vec<f32>,
    /// Calibration output error per grid point (sequential fold).
    pub err: Vec<f64>,
}

/// `s_k(α) = mean|h_k|^α / geomean` into `out`.
fn awq_scales_into(mean_abs: &[f32], alpha: f32, out: &mut [f32]) {
    let mut mean_log = 0.0f64;
    for (o, &m) in out.iter_mut().zip(mean_abs) {
        let lv = (m.max(1e-8) as f64).ln() * alpha as f64;
        *o = lv as f32;
        mean_log += lv;
    }
    mean_log /= out.len() as f64;
    for o in out.iter_mut() {
        *o = ((*o as f64) - mean_log).exp() as f32;
    }
}

/// The AWQ-class grid search: for each α, `err(α) = Σ_r Σ_t ((Q(w_r⊙s)/s −
/// w_r)·h_t)²` over the calibration hidden rows `h` (`[t, d_ff]`). Rows run
/// in parallel; per-row partials land by index and are folded ascending
/// (pinned order); ties keep the FIRST (smallest) α. `grid` must start at
/// 0.0 (the incumbent) so the pick is never worse than incumbent on the
/// calibration objective.
pub fn awq_search(
    fmt: QuantFormat,
    down: &[f32],
    n_out: usize,
    d_ff: usize,
    h: &[f32],
    mean_abs: &[f32],
    grid: &[f32],
) -> AwqPick {
    assert_eq!(down.len(), n_out * d_ff);
    assert!(h.len().is_multiple_of(d_ff) && !h.is_empty());
    assert_eq!(mean_abs.len(), d_ff);
    assert!(
        !grid.is_empty() && grid[0] == 0.0,
        "awq grid must start at 0"
    );
    let t = h.len() / d_ff;
    let mut s = vec![0.0f32; d_ff];
    let mut partial = vec![0.0f64; n_out];
    let mut err = Vec::with_capacity(grid.len());
    let mut best = (f64::INFINITY, 0usize);
    for (gi, &alpha) in grid.iter().enumerate() {
        awq_scales_into(mean_abs, alpha, &mut s);
        let s_ref = &s;
        partial.par_iter_mut().enumerate().for_each_init(
            || {
                (
                    QuantScratch::for_width(d_ff),
                    vec![0.0f32; d_ff],
                    vec![0.0f32; d_ff],
                )
            },
            |(qs, scaled, deq), (r, out)| {
                let row = &down[r * d_ff..(r + 1) * d_ff];
                for k in 0..d_ff {
                    scaled[k] = row[k] * s_ref[k];
                }
                round_trip_row(fmt, scaled, deq, qs);
                for k in 0..d_ff {
                    deq[k] = deq[k] / s_ref[k] - row[k];
                }
                let mut acc = 0.0f64;
                for ti in 0..t {
                    let hr = &h[ti * d_ff..(ti + 1) * d_ff];
                    let mut dot = 0.0f64;
                    for k in 0..d_ff {
                        dot += deq[k] as f64 * hr[k] as f64;
                    }
                    acc += dot * dot;
                }
                *out = acc;
            },
        );
        let mut total = 0.0f64;
        for &p in &partial {
            total += p;
        }
        err.push(total);
        if total < best.0 {
            best = (total, gi);
        }
    }
    awq_scales_into(mean_abs, grid[best.1], &mut s);
    AwqPick {
        alpha: grid[best.1],
        s,
        err,
    }
}

// ---------------------------------------------------------------------------
// FFN-input row capture (filled by the dense forward)
// ---------------------------------------------------------------------------

/// Bounded per-layer capture of the post-norm FFN input rows: the first
/// `cap` tokens per layer, in token order.
#[derive(Clone, Debug)]
pub struct FfnInputCapture {
    n_embd: usize,
    cap: usize,
    rows: Vec<Vec<f32>>,
}

impl FfnInputCapture {
    pub fn new(n_layer: usize, n_embd: usize, cap: usize) -> Self {
        Self {
            n_embd,
            cap,
            rows: (0..n_layer)
                .map(|_| Vec::with_capacity(cap * n_embd))
                .collect(),
        }
    }

    #[inline]
    pub fn capture(&mut self, layer: usize, x: &[f32]) {
        let buf = &mut self.rows[layer];
        if buf.len() < self.cap * self.n_embd {
            buf.extend_from_slice(&x[..self.n_embd]);
        }
    }

    /// The captured rows of `layer` (`[t, n_embd]`).
    pub fn rows(&self, layer: usize) -> &[f32] {
        &self.rows[layer]
    }

    pub fn into_rows(self) -> Vec<Vec<f32>> {
        self.rows
    }
}

// ---------------------------------------------------------------------------
// Layer-local SwiGLU evaluation helpers
// ---------------------------------------------------------------------------

/// `y = W · x` for a row-major `[rows, cols]` `w` (plain loop; the cell's
/// SIMD path rides `Proj::matmat`).
pub fn matvec_into(w: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) {
    for (r, o) in y.iter_mut().enumerate().take(rows) {
        let row = &w[r * cols..(r + 1) * cols];
        let mut s = 0.0f32;
        for (a, b) in row.iter().zip(x) {
            s += a * b;
        }
        *o = s;
    }
}

/// The fp32 SwiGLU MLP of one token into `y` (scratch `g`, `u` of width
/// `d_ff`).
#[allow(clippy::too_many_arguments)]
pub fn swiglu_mlp_into(
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    n: usize,
    d_ff: usize,
    x: &[f32],
    g: &mut [f32],
    u: &mut [f32],
    y: &mut [f32],
) {
    matvec_into(gate, d_ff, n, x, g);
    matvec_into(up, d_ff, n, x, u);
    for k in 0..d_ff {
        u[k] *= silu(g[k]);
    }
    matvec_into(down, n, d_ff, u, y);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
    }

    #[test]
    fn exponent_table_matches_the_law() {
        assert_eq!(SymmetryFamily::SwiGlu.exponents().exponent(), 0.25);
        assert!((SymmetryFamily::ReluSquared.exponents().exponent() - 1.0 / 6.0).abs() < 1e-15);
    }

    /// G1: the teleported fp32 MLP output matches the original ≤ 1e-6
    /// relative, per transformed matrix and per pair.
    #[test]
    fn g1_teleport_is_iso_output_within_fp32_rounding() {
        let (n, d_ff, t) = (64usize, 256usize, 16usize);
        let mut seed = 7u64;
        let gate: Vec<f32> = (0..d_ff * n).map(|_| lcg(&mut seed)).collect();
        let up0: Vec<f32> = (0..d_ff * n).map(|_| lcg(&mut seed)).collect();
        let down0: Vec<f32> = (0..n * d_ff).map(|_| lcg(&mut seed)).collect();
        let c: Vec<f32> = (0..d_ff)
            .map(|_| 0.5 + 1.5 * (lcg(&mut seed) + 0.5))
            .collect();
        let (mut up, mut down) = (up0.clone(), down0.clone());
        apply_pair_scale(&mut up, &mut down, n, n, &c);
        let (mut g, mut u, mut y0, mut y1) =
            (vec![0.0; d_ff], vec![0.0; d_ff], vec![0.0; n], vec![0.0; n]);
        let mut u_ref = vec![0.0; d_ff];
        for _ in 0..t {
            let x: Vec<f32> = (0..n).map(|_| lcg(&mut seed)).collect();
            // per matrix: up' x == c ⊙ (up x)
            matvec_into(&up0, d_ff, n, &x, &mut u_ref);
            matvec_into(&up, d_ff, n, &x, &mut u);
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for k in 0..d_ff {
                let want = (u_ref[k] * c[k]) as f64;
                num += (u[k] as f64 - want).powi(2);
                den += want * want;
            }
            assert!((num / den).sqrt() <= 1e-6, "up rel {}", (num / den).sqrt());
            // the pair
            swiglu_mlp_into(&gate, &up0, &down0, n, d_ff, &x, &mut g, &mut u, &mut y0);
            swiglu_mlp_into(&gate, &up, &down, n, d_ff, &x, &mut g, &mut u, &mut y1);
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for i in 0..n {
                num += (y1[i] as f64 - y0[i] as f64).powi(2);
                den += (y0[i] as f64).powi(2);
            }
            assert!(
                (num / den).sqrt() <= 1e-6,
                "pair rel {}",
                (num / den).sqrt()
            );
        }
    }

    #[test]
    fn solve_is_geomean_locked_and_clamped() {
        let d = 512;
        let mut seed = 3u64;
        let gu: Vec<f64> = (0..d)
            .map(|_| (lcg(&mut seed) as f64 + 0.6).powi(2))
            .collect();
        let gd: Vec<f64> = (0..d)
            .map(|_| (lcg(&mut seed) as f64 + 0.6).powi(2))
            .collect();
        let ones = vec![1.0f64; d];
        let mut c = vec![0.0f32; d];
        let drift = solve_scales_into(
            &gu,
            &gd,
            &ones,
            &ones,
            TeleportConfig::PRE_REGISTERED,
            &mut c,
        );
        assert!(drift < 1e-12, "geomean drift {drift}");
        assert!(c.iter().all(|&v| (0.5..=2.0).contains(&v)));
        // balance direction: larger up-gradient ⇒ c > 1
        let k = (0..d)
            .max_by(|&a, &b| (gu[a] / gd[a]).total_cmp(&(gu[b] / gd[b])))
            .unwrap();
        assert!(c[k] > 1.0);
    }

    #[test]
    fn awq_alpha_zero_is_incumbent_and_pick_never_worse() {
        let (n_out, d_ff, t) = (8usize, 256usize, 6usize);
        let mut seed = 11u64;
        let down: Vec<f32> = (0..n_out * d_ff).map(|_| lcg(&mut seed)).collect();
        let h: Vec<f32> = (0..t * d_ff)
            .map(|i| lcg(&mut seed) * if i % 37 == 0 { 20.0 } else { 1.0 })
            .collect();
        let mut mean_abs = vec![0.0f32; d_ff];
        for ti in 0..t {
            for k in 0..d_ff {
                mean_abs[k] += h[ti * d_ff + k].abs() / t as f32;
            }
        }
        let grid = [0.0f32, 0.25, 0.5, 0.75, 1.0];
        let pick = awq_search(QuantFormat::Q4K, &down, n_out, d_ff, &h, &mean_abs, &grid);
        assert!(
            pick.err
                .iter()
                .all(|&e| e >= pick.err[(pick.alpha * 4.0) as usize])
        );
        // α = 0 scales are all 1 (the incumbent)
        let mut s = vec![0.0f32; d_ff];
        awq_scales_into(&mean_abs, 0.0, &mut s);
        assert!(s.iter().all(|&v| (v - 1.0).abs() < 1e-6));
    }

    #[test]
    fn up_row_rescale_is_absorbed_by_q4k_row_scales() {
        // the pre-registered row-absorption analysis: scaling a whole row
        // changes its round-trip error only through f16 scale rounding.
        let cols = 512;
        let mut seed = 5u64;
        let row: Vec<f32> = (0..cols).map(|_| lcg(&mut seed)).collect();
        let mut s = QuantScratch::for_width(cols);
        let (mut a, mut b) = (vec![0.0f32; cols], vec![0.0f32; cols]);
        round_trip_row(QuantFormat::Q4K, &row, &mut a, &mut s);
        let scaled: Vec<f32> = row.iter().map(|v| v * 1.37).collect();
        round_trip_row(QuantFormat::Q4K, &scaled, &mut b, &mut s);
        let (mut ea, mut eb) = (0.0f64, 0.0f64);
        for k in 0..cols {
            ea += (a[k] - row[k]) as f64 * (a[k] - row[k]) as f64;
            let bk = b[k] / 1.37;
            eb += (bk - row[k]) as f64 * (bk - row[k]) as f64;
        }
        assert!(
            (ea - eb).abs() / ea < 0.02,
            "row rescale moved error {ea} -> {eb}"
        );
    }

    #[test]
    fn every_format_round_trips_real_magnitude_weights() {
        // the Q3_K-fixture failure class: a format that zeroes weights of
        // real magnitude (~1e-2) must never pass as a target format.
        let cols = 512;
        let mut seed = 9u64;
        let row: Vec<f32> = (0..cols).map(|_| lcg(&mut seed) * 0.04).collect();
        let mut s = QuantScratch::for_width(cols);
        let mut out = vec![0.0f32; cols];
        for fmt in QuantFormat::ALL {
            round_trip_row(fmt, &row, &mut out, &mut s);
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for k in 0..cols {
                num += ((out[k] - row[k]) as f64).powi(2);
                den += (row[k] as f64).powi(2);
            }
            assert!(num / den < 0.6, "{} rel err {}", fmt.name(), num / den);
        }
    }

    #[test]
    fn log_spread_of_constant_is_zero() {
        assert_eq!(log_spread(&[2.0; 8]), 0.0);
        assert!(log_spread(&[1.0, 10.0, 100.0]) > 0.9);
    }
}
