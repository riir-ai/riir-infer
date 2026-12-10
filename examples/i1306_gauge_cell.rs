//! Issue 1306 T1 -- GDN state-half lane: the merlin log-gauge arm (FP16 rows
//! + per-head FP32 gauge), the CPU design cell.
//!
//! POC lane -- a standalone design instrument, NOT a serving path: no lib
//! surface, no feature, no runtime wiring. T2 owns the model cell on the
//! m5ultra posture with pre-registered owner bars; T3 the Metal arm.
//!
//! Port of merlin's `compute_head_gauge_step` (existential-birds/merlin @
//! ee0de667, deltanet.metal:548+) through the distilled corpus rule
//! `fp32-log-gauge-fp16-recurrent-state` (riir-refine entries_gpu_184 R1):
//! the FP16 rows carry S_tilde, the per-head FP32 gauge carries the exact
//! decay product (S_h = alpha_h * S_tilde_h, alpha in [0.5, 1.0]), and the
//! three-regime rescale (>= 0.5: mul = 1; [0.25, 0.5): exact power-of-2
//! halving; < 0.25: absorb + reset) is the load-bearing content.
//!
//! Reduction (deliberate, documented): the real GDN state is per-head
//! [d_k x d_v]; the gauge is ONE FP32 scalar per HEAD shared by the whole
//! matrix, and the freeze/gauge mechanics are per-element identical under a
//! shared scalar -- the cell runs ONE head as a d=128 vector state with the
//! scalar-v delta-rule step (s <- g*s + beta*k*(v - k.s)); the matrix
//! generalizes columnwise.
//!
//! Lane models: `run_naive` is the INCUMBENT RIIR_GDN_STATE_HALF seam's
//! model -- the GPU kernel computes in f32 registers and the state buffer
//! stores one RNE f32->f16 round per write (the download path widens
//! exactly, so the rounding recurs every step). There is no accumulated
//! error bar, no per-layer bar, and no freeze guard on that lane today
//! (T0 finding: the only consumers are the cudarc seam itself).
//!
//! The FP16 converters are ported verbatim from the incumbent seam
//! (crates/riir-infer-gpu/src/ternary_deltanet_gpu_forward_cudarc.rs -- the
//! PTX-matched hand-rolled bits; `half` is dep-gated there, the same
//! std-only reasoning applies here).
//!
//! D3 scoping law: every bound this cell prints is THIS cell's measured
//! provenance at THESE constants (its gate streams, beta = 1, d = 128,
//! 4096 steps) -- never a universal property. The real Bonsai-2.5 gate
//! distribution lands with T2's model cell.
//!
//! Run: CARGO_TARGET_DIR=/tmp/i1306-target cargo run --release --example i1306_gauge_cell

use std::fmt::Write as _;

const STEPS: usize = 4096;
const HEAD_DIM: usize = 128;
const BETA: f32 = 1.0;

// ---- FP16 converters (ported from the incumbent seam, PTX-matched) ----

/// f16 bits -> f32 (exact widen; normals AND subnormals).
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = match exp {
        0 => {
            if frac == 0 {
                sign // +-0
            } else {
                // Subnormal: normalize (f16 subnormal value = frac * 2^-24).
                let mut k = 0u32;
                let mut f = frac;
                while f & 0x400 == 0 {
                    f <<= 1;
                    k += 1;
                }
                let mant10 = f & 0x3ff;
                sign | ((113 - k) << 23) | (mant10 << 13)
            }
        }
        0x1f => {
            if frac == 0 {
                sign | 0x7f80_0000 // +-inf
            } else {
                sign | 0x7f80_0000 | (frac << 13) // NaN (payload preserved)
            }
        }
        e => sign | ((e + 127 - 15) << 23) | (frac << 13),
    };
    f32::from_bits(bits)
}

/// f32 -> f16 bits, round-to-nearest-even (matches PTX `cvt.rn.f16.f32`).
fn f32_to_f16_bits_rn(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let frac = b & 0x007f_ffff;
    if exp == 0xff {
        // inf / NaN (quiet the NaN)
        return sign | 0x7c00 | (u16::from(frac != 0)) << 9;
    }
    let unbiased = exp - 127;
    if unbiased >= 16 {
        // Overflow under RN -> +-inf.
        return sign | 0x7c00;
    }
    if unbiased >= -14 {
        // Normal f16 window: round the 23-bit mantissa to 10 bits, RNE.
        let round_bit = 1u32 << 12;
        let rem = frac & (round_bit | (round_bit - 1));
        let mut f = frac >> 13;
        let mut e = (unbiased + 15) as u32;
        if rem > round_bit || (rem == round_bit && (f & 1) == 1) {
            f += 1;
            if f == 0x400 {
                f = 0;
                e += 1;
            }
            if e >= 0x1f {
                return sign | 0x7c00;
            }
        }
        return sign | ((e << 10) as u16) | f as u16;
    }
    // Subnormal / underflow window: target k = mant * 2^(unbiased+1), RNE.
    let mant = (1u32 << 23) | frac;
    let shift = (-(unbiased + 1)) as u32;
    if shift > 24 {
        return sign; // strictly below the half-tip -> +-0
    }
    let keep = mant >> shift;
    let rem = mant & ((1u32 << shift) - 1);
    let half = 1u32 << (shift - 1);
    let mut k = keep;
    if rem > half || (rem == half && (k & 1) == 1) {
        k += 1; // may carry into 0x400 = the smallest NORMAL -- correct
    }
    sign | k as u16
}

/// The store boundary: one RNE narrow per write, exact widen back.
fn f16_round(x: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits_rn(x))
}

// ---- deterministic streams (SplitMix64; no rand dep) ----

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

struct Stream {
    gates: Vec<f32>,
    ks: Vec<f32>, // STEPS * HEAD_DIM
    vs: Vec<f32>,
}

fn streams(arm: &str, seed: u64) -> Stream {
    let mut rng = Rng::new(seed);
    let gates: Vec<f32> = match arm {
        // The freeze falsifier: the gate deficit (2^-13) sits below the f16
        // half-ULP at |s| ~ 1 (2^-11), so every naive store rounds back to
        // itself while the truth decays. k = v = 0 isolates the decay path
        // (merlin's orthogonal-needle posture).
        "freeze" => vec![1.0 - 1.0 / 8192.0; STEPS],
        // The merlin regime: slow-decay-dominated gates.
        "slow" => (0..STEPS).map(|_| 0.98 + 0.019 * rng.uniform()).collect(),
        // Anti-regime stress: bimodal fast/slow thrashes the absorb arm.
        "bimodal" => (0..STEPS)
            .map(|_| if rng.uniform() < 0.1 { 0.05 } else { 0.995 })
            .collect(),
        // Wide mixed.
        "wide" => (0..STEPS).map(|_| 0.05 + 0.9499 * rng.uniform()).collect(),
        // The serving-relevant worst case: a SATURATED gate (deficit below
        // the f16 half-ULP) under LIVE delta traffic -- the decay component
        // freezes per naive store while the deltas keep the state alive.
        "saturated" => vec![1.0 - 1.0 / 16384.0; STEPS],
        other => unreachable!("unknown arm {other}"),
    };
    let live = arm != "freeze";
    let mut ks = vec![0f32; STEPS * HEAD_DIM];
    let mut vs = vec![0f32; STEPS];
    if live {
        // Contractive k: the delta rule overshoots when beta*||k||^2 > 1
        // (d = 128 uniform k blows past f16 range in ~hundreds of steps);
        // real GDN keeps beta*||k||^2 bounded -- normalize each step's k to
        // norm 0.5.
        for t in 0..STEPS {
            let row = t * HEAD_DIM;
            let mut norm = 0f32;
            for i in 0..HEAD_DIM {
                ks[row + i] = rng.uniform() * 2.0 - 1.0;
                norm += ks[row + i] * ks[row + i];
            }
            let scale = 0.5 / norm.sqrt();
            for i in 0..HEAD_DIM {
                ks[row + i] *= scale;
            }
        }
        for x in vs.iter_mut() {
            *x = rng.uniform() * 2.0 - 1.0;
        }
    }
    Stream { gates, ks, vs }
}

// ---- the three lanes ----

/// f64 reference (the truth the D3 bounds are measured against).
#[allow(clippy::needless_range_loop)] // the recurrence reads clearest index-wise
fn run_f64(st: &Stream) -> Vec<f64> {
    let mut s = vec![1f64; HEAD_DIM];
    for t in 0..STEPS {
        let mut kt = 0f64;
        for i in 0..HEAD_DIM {
            kt += st.ks[t * HEAD_DIM + i] as f64 * s[i];
        }
        let delta = BETA as f64 * (st.vs[t] as f64 - kt);
        for i in 0..HEAD_DIM {
            s[i] = st.gates[t] as f64 * s[i] + st.ks[t * HEAD_DIM + i] as f64 * delta;
        }
    }
    s
}

/// The incumbent seam's model: f32 compute, ONE RNE f16 round per store.
/// Returns (final state, fraction of writes that stored back the exact
/// input -- the freeze census).
#[allow(clippy::needless_range_loop)] // the recurrence reads clearest index-wise
fn run_naive(st: &Stream) -> (Vec<f32>, f64) {
    let mut s = vec![1f32; HEAD_DIM];
    let mut frozen: u64 = 0;
    let mut writes: u64 = 0;
    for t in 0..STEPS {
        let mut kt = 0f32;
        for i in 0..HEAD_DIM {
            kt += st.ks[t * HEAD_DIM + i] * s[i];
        }
        let delta = BETA * (st.vs[t] - kt);
        for i in 0..HEAD_DIM {
            let upd = st.gates[t] * s[i] + st.ks[t * HEAD_DIM + i] * delta;
            let stored = f16_round(upd);
            if stored == s[i] {
                frozen += 1;
            }
            writes += 1;
            s[i] = stored;
        }
    }
    (s, frozen as f64 / writes as f64)
}

/// The merlin 3-regime gauge: FP16 rows + per-head FP32 gauge.
struct GaugeStats {
    slow: u64,
    pow2: u64,
    absorb: u64,
    pow2_inexact: u64, // must stay 0: a halving is exact for f16 normals
    max_tilde: f32,
    nan_rows: bool,
}

/// The merlin 3-regime gauge: FP16 rows + per-head FP32 gauge.
#[allow(clippy::needless_range_loop)] // the recurrence reads clearest index-wise
fn run_gauge(st: &Stream) -> (Vec<f32>, GaugeStats) {
    let mut tilde = vec![1f32; HEAD_DIM]; // carries exact f16 values
    let mut alpha = 1.0f32;
    let mut gstats = GaugeStats {
        slow: 0,
        pow2: 0,
        absorb: 0,
        pow2_inexact: 0,
        max_tilde: 0.0,
        nan_rows: false,
    };
    for t in 0..STEPS {
        let prod = st.gates[t] * alpha;
        // The NaN bit-pattern guard (verbatim): a NaN passes through rather
        // than being clamped into a fake 1.0; else min(prod, 1.0).
        let alpha_raw = if prod.is_nan() { prod } else { prod.min(1.0) };
        let (s_mul, alpha_new) = if !alpha_raw.is_nan() && alpha_raw >= 0.5 {
            gstats.slow += 1;
            (1.0f32, alpha_raw)
        } else if !alpha_raw.is_nan() && alpha_raw >= 0.25 {
            gstats.pow2 += 1;
            (0.5f32, alpha_raw * 2.0)
        } else {
            // Fast decay or reset: absorb full decay directly, gauge -> 1.
            gstats.absorb += 1;
            (alpha_raw, 1.0f32)
        };
        // Rescale the rows first: 1.0 no-op; 0.5 the exact power-of-2 arm
        // (assert it stays exact); absorb the one paid FP16 rounding.
        if s_mul == 0.5 {
            for i in 0..HEAD_DIM {
                let pre = tilde[i];
                let half = f16_round(pre * 0.5);
                // A halving is exact for f16 NORMALS (the rule's claim is
                // scoped to normals); a subnormal may legitimately round.
                if pre.abs() >= 1.22e-4 && half * 2.0 != pre {
                    gstats.pow2_inexact += 1;
                }
                tilde[i] = half;
            }
        } else if s_mul != 1.0 {
            for i in 0..HEAD_DIM {
                tilde[i] = f16_round(tilde[i] * s_mul);
            }
        }
        // The invariant is now S = alpha_new * tilde -- advance the gauge
        // BEFORE reading S (the kt term must use the post-rescale gauge).
        alpha = alpha_new;
        // The delta folds beta * inv_alpha (the consumers' tg_beta_inv_alpha):
        // S = alpha * tilde, so k.S = alpha * (k.tilde) and the row update
        // adds k*delta / alpha.
        let mut kt = 0f32;
        for i in 0..HEAD_DIM {
            kt += st.ks[t * HEAD_DIM + i] * tilde[i];
        }
        kt *= alpha;
        let delta = BETA * (st.vs[t] - kt);
        let inv = 1.0 / alpha_new;
        for i in 0..HEAD_DIM {
            let upd = tilde[i] + st.ks[t * HEAD_DIM + i] * delta * inv;
            tilde[i] = f16_round(upd);
            let a = tilde[i].abs();
            if a > gstats.max_tilde {
                gstats.max_tilde = a;
            }
            if tilde[i].is_nan() {
                gstats.nan_rows = true;
            }
        }
    }
    let s: Vec<f32> = tilde.iter().map(|&x| alpha * x).collect();
    (s, gstats)
}

// ---- reporting ----

fn rel_l2(a: &[f32], r: &[f64]) -> f64 {
    let num: f64 = a
        .iter()
        .zip(r)
        .map(|(&x, &y)| {
            let d = x as f64 - y;
            d * d
        })
        .sum();
    let den: f64 = r.iter().map(|&y| y * y).sum();
    if den == 0.0 {
        return num.sqrt();
    }
    num.sqrt() / den.sqrt()
}

fn main() {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "i1306 T1 design cell -- merlin log-gauge port, CPU-expressible form"
    );
    let _ = writeln!(
        out,
        "constants: STEPS={STEPS} HEAD_DIM={HEAD_DIM} BETA={BETA} (D3: bounds are THIS cell's provenance at THESE constants)"
    );
    let _ = writeln!(out);

    for (idx, arm) in ["freeze", "saturated", "slow", "bimodal", "wide"].iter().enumerate() {
        let st = streams(arm, 0x1306_0000 + idx as u64);
        let refr = run_f64(&st);
        let (naive, frozen_frac) = run_naive(&st);
        let (gauge, gs) = run_gauge(&st);
        let _ = writeln!(
            out,
            "arm {arm}: naive relL2={:.3e} (frozen-writes {:.1}%) | gauge relL2={:.3e}",
            rel_l2(&naive, &refr),
            frozen_frac * 100.0,
            rel_l2(&gauge, &refr)
        );
        let _ = writeln!(
            out,
            "         regimes: slow={} pow2={} absorb={} pow2_inexact={} max|tilde|={:.3} nan_rows={}",
            gs.slow, gs.pow2, gs.absorb, gs.pow2_inexact, gs.max_tilde, gs.nan_rows
        );
    }

    // alpha_end probe for the freeze arm (the merlin assert: alpha in [0.5, 1]).
    let stf = streams("freeze", 0x1306_0000);
    let mut alpha = 1.0f32;
    for &g in &stf.gates {
        let prod = g * alpha;
        let raw = if prod.is_nan() { prod } else { prod.min(1.0) };
        alpha = if !raw.is_nan() && raw >= 0.5 {
            raw
        } else if !raw.is_nan() && raw >= 0.25 {
            raw * 2.0
        } else {
            1.0
        };
    }
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "freeze-arm gauge alpha_end={alpha:.6} (merlin assert: alpha in [0.5, 1.0]); truth decay e^{{-0.5}}={:.6}",
        (-0.5f64).exp()
    );

    print!("{out}");
}
