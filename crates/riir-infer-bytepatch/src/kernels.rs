//! Element-wise kernels: NEON exp/erf/GELU/softmax/LayerNorm (+ scalar fallbacks).

// ───────── math helpers ─────────
pub fn erf_f32(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    sign * (1.0
        - t * (0.254_829_6
            + t * (-0.28449672 + t * (1.4214138 + t * (-1.453_152_1 + t * 1.0614054))))
            * (-x * x).exp())
}
// ───────── NEON vector math (exp / erf / softmax / GELU / LayerNorm) ─────────
// The bit-identity constraint is lifted here: exp / erf / softmax / reductions
// are vectorized + reassociated, so results drift ~1e-6. The 9-row anchor
// table was RE-RECORDED (see .benchmarks/1313 §"order-changing pass"); the
// run is still deterministic (fixed order per lane, THREADS=2 shard split
// unchanged).
#[cfg(target_arch = "aarch64")]
pub mod neon {
    use std::arch::aarch64::*;

    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const LN2_C1: f32 = 0.693_359_4;
    const LN2_C2: f32 = -2.121_944_4e-4;

    /// 4-lane expf: Cody–Waite reduction + degree-7 Taylor Horner
    /// (Σ tᵏ/k!; next-term rel err ≈ 5e-9 at |t| ≤ ln2/2), exponent applied
    /// by bit construction and clamped so stray lanes stay finite.
    #[inline]
    /// exp via the NEON algorithmic sequence; safe for any finite input
    /// (the callers feed finite logits).
    ///
    /// # Safety
    /// NEON intrinsics are memory-safe; the name is a Rust convention for
    /// target-specific code, not a validity contract.
    pub unsafe fn exp_v4(x: float32x4_t) -> float32x4_t {
        unsafe {
            let r = vmulq_n_f32(x, LOG2E);
            let magic = vdupq_n_f32(12582912.0); // 1.5·2²³: add rounds to nearest-even
            let nf = vsubq_f32(vaddq_f32(r, magic), magic);
            let nc = vminq_f32(vmaxq_f32(nf, vdupq_n_f32(-126.0)), vdupq_n_f32(127.0));
            let ni = vcvtq_s32_f32(nc);
            let t = vfmsq_f32(x, nc, vdupq_n_f32(LN2_C1));
            let t = vfmsq_f32(t, nc, vdupq_n_f32(LN2_C2));
            // Horner (vfmaq(a,b,c) = a + b*c, so the constant leads and the
            // running polynomial is the multiplied operand):
            // p = 1/5040·t + 1/720 → … → p·t + 1 (exp(t) = Σ tᵏ/k!, k ≤ 7;
            // next-term rel err ≈ 5e-9 at |t| ≤ ln2/2)
            let mut p = vdupq_n_f32(1.0 / 5040.0);
            p = vfmaq_f32(vdupq_n_f32(1.0 / 720.0), t, p);
            p = vfmaq_f32(vdupq_n_f32(1.0 / 120.0), t, p);
            p = vfmaq_f32(vdupq_n_f32(1.0 / 24.0), t, p);
            p = vfmaq_f32(vdupq_n_f32(1.0 / 6.0), t, p);
            p = vfmaq_f32(vdupq_n_f32(0.5), t, p);
            p = vfmaq_f32(vdupq_n_f32(1.0), t, p);
            p = vfmaq_f32(vdupq_n_f32(1.0), t, p);
            let scale = vreinterpretq_f32_u32(vshlq_n_u32(
                vreinterpretq_u32_s32(vaddq_s32(ni, vdupq_n_s32(127))),
                23,
            ));
            vmulq_f32(p, scale)
        }
    }

    /// 4-lane Abramowitz–Stegun 7.1.26 erf, same constants as `erf_f32`.
    #[inline]
    /// erf via the NEON algorithmic sequence (same contract as `exp_v4`).
    ///
    /// # Safety
    /// NEON intrinsics are memory-safe.
    pub unsafe fn erf_v4(x: float32x4_t) -> float32x4_t {
        unsafe {
            let ax = vabsq_f32(x);
            let t = vdivq_f32(
                vdupq_n_f32(1.0),
                vfmaq_n_f32(vdupq_n_f32(1.0), ax, 0.327_591_1),
            );
            // Horner over t (same constant-leads shape as exp_v4)
            let mut p = vdupq_n_f32(1.061_405_4);
            p = vfmaq_f32(vdupq_n_f32(-1.453_152_1), t, p);
            p = vfmaq_f32(vdupq_n_f32(1.421_413_8), t, p);
            p = vfmaq_f32(vdupq_n_f32(-0.284_496_72), t, p);
            p = vfmaq_f32(vdupq_n_f32(0.254_829_6), t, p);
            let p = vmulq_f32(p, t);
            let e = exp_v4(vnegq_f32(vmulq_f32(ax, ax)));
            let r = vsubq_f32(vdupq_n_f32(1.0), vmulq_f32(p, e));
            let neg = vcltq_f32(x, vdupq_n_f32(0.0));
            vbslq_f32(neg, vnegq_f32(r), r)
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub fn gelu_inplace(v: &mut [f32]) {
    unsafe {
        use std::arch::aarch64::*;
        let rs = vdupq_n_f32(std::f32::consts::SQRT_2);
        let half = vdupq_n_f32(0.5);
        let one = vdupq_n_f32(1.0);
        let (chunks, rem) = v.as_chunks_mut::<4>();
        for ch in chunks {
            let x = vld1q_f32(ch.as_ptr());
            let e = neon::erf_v4(vdivq_f32(x, rs));
            vst1q_f32(
                ch.as_mut_ptr(),
                vmulq_f32(vmulq_f32(x, half), vaddq_f32(one, e)),
            );
        }
        for x in rem {
            *x = 0.5 * *x * (1.0 + erf_f32(*x / std::f32::consts::SQRT_2));
        }
    }
}
#[cfg(not(target_arch = "aarch64"))]
pub fn gelu_inplace(v: &mut [f32]) {
    for x in v.iter_mut() {
        *x = 0.5 * *x * (1.0 + erf_f32(*x / std::f32::consts::SQRT_2));
    }
}
/// The pixel port's softmax spelling: rows under 16 go scalar (std exp);
/// longer rows vectorize with scalar + std-exp remainders. The two frozen
/// ports carry different softmax reductions — omni always vectorizes (see
/// [`softmax_row_omni`]) — so each runtime surface calls ITS port's
/// spelling: the pixel surface and the shared eval/decode use this, the
/// Omni surface uses [`softmax_row_omni`].
#[cfg(target_arch = "aarch64")]
pub fn softmax_row(xs: &mut [f32]) {
    let n = xs.len();
    if n < 16 {
        let m = xs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0.0f32;
        for v in xs.iter_mut() {
            *v = (*v - m).exp();
            s += *v;
        }
        for v in xs.iter_mut() {
            *v /= s;
        }
        return;
    }
    unsafe {
        use std::arch::aarch64::*;
        let mut mv = vdupq_n_f32(f32::NEG_INFINITY);
        let (c, crem) = xs.as_chunks::<4>();
        for ch in c {
            mv = vmaxq_f32(mv, vld1q_f32(ch.as_ptr()));
        }
        let mut m = vmaxvq_f32(mv);
        for &v in crem {
            m = m.max(v);
        }
        let mvv = vdupq_n_f32(m);
        let mut sv = vdupq_n_f32(0.0);
        let (ec, erem) = xs.as_chunks_mut::<4>();
        for ch in ec {
            let e = neon::exp_v4(vsubq_f32(vld1q_f32(ch.as_ptr()), mvv));
            vst1q_f32(ch.as_mut_ptr(), e);
            sv = vaddq_f32(sv, e);
        }
        let mut s = vaddvq_f32(sv);
        for v in erem {
            let e = (*v - m).exp();
            *v = e;
            s += e;
        }
        let inv = 1.0 / s;
        let iv = vdupq_n_f32(inv);
        let (dc2, drem2) = xs.as_chunks_mut::<4>();
        for ch in dc2 {
            vst1q_f32(ch.as_mut_ptr(), vmulq_f32(vld1q_f32(ch.as_ptr()), iv));
        }
        for v in drem2 {
            *v *= inv;
        }
    }
}
#[cfg(not(target_arch = "aarch64"))]
pub fn softmax_row(xs: &mut [f32]) {
    let m = xs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0.0f32;
    for v in xs.iter_mut() {
        *v = (*v - m).exp();
        s += *v;
    }
    for v in xs.iter_mut() {
        *v /= s;
    }
}

/// Scaled masked softmax over one padded score row: lanes `j < np` with
/// `valid[j] != 0` get `softmax(scale · srow)` over the valid set; every other
/// lane (masked keys and the `n..np` padding) becomes exactly 0. A row with no
/// valid key is all zeros. `np` is a multiple of 4; `valid[n..np]` must be 0.
#[cfg(target_arch = "aarch64")]
pub fn masked_softmax_scaled(srow: &mut [f32], valid: &[u32], np: usize, scale: f32) {
    debug_assert!(np.is_multiple_of(4) && srow.len() >= np && valid.len() >= np);
    unsafe {
        use std::arch::aarch64::*;
        let row = &mut srow[..np];
        let sc = vdupq_n_f32(scale);
        let ninf = vdupq_n_f32(f32::NEG_INFINITY);
        let mut mv = ninf;
        for (ch, vm) in row
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(valid.as_chunks::<4>().0)
        {
            let x = vmulq_f32(vld1q_f32(ch.as_ptr()), sc);
            vst1q_f32(ch.as_mut_ptr(), x);
            mv = vmaxq_f32(mv, vbslq_f32(vld1q_u32(vm.as_ptr()), x, ninf));
        }
        let m = vmaxvq_f32(mv);
        if !m.is_finite() {
            row.fill(0.0);
            return;
        }
        let mvv = vdupq_n_f32(m);
        let zero = vdupq_n_f32(0.0);
        let mut sv = zero;
        for (ch, vm) in row
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(valid.as_chunks::<4>().0)
        {
            // masked lanes hold finite scores, so exp_v4 stays finite there; the
            // select then zeroes them exactly
            let e = neon::exp_v4(vsubq_f32(vld1q_f32(ch.as_ptr()), mvv));
            let e = vbslq_f32(vld1q_u32(vm.as_ptr()), e, zero);
            vst1q_f32(ch.as_mut_ptr(), e);
            sv = vaddq_f32(sv, e);
        }
        let iv = vdupq_n_f32(1.0 / vaddvq_f32(sv));
        for ch in row.as_chunks_mut::<4>().0 {
            vst1q_f32(ch.as_mut_ptr(), vmulq_f32(vld1q_f32(ch.as_ptr()), iv));
        }
    }
}
#[cfg(not(target_arch = "aarch64"))]
pub fn masked_softmax_scaled(srow: &mut [f32], valid: &[u32], np: usize, scale: f32) {
    let row = &mut srow[..np];
    let mut m = f32::NEG_INFINITY;
    for (v, &ok) in row.iter_mut().zip(valid) {
        *v *= scale;
        if ok != 0 && *v > m {
            m = *v;
        }
    }
    if !m.is_finite() {
        row.fill(0.0);
        return;
    }
    let mut s = 0.0f32;
    for (v, &ok) in row.iter_mut().zip(valid) {
        *v = if ok != 0 { (*v - m).exp() } else { 0.0 };
        s += *v;
    }
    let inv = 1.0 / s;
    for v in row.iter_mut() {
        *v *= inv;
    }
}
/// dst += src, element-wise (4-lane NEON; same per-element op, bit-identical).
#[cfg(target_arch = "aarch64")]
pub fn vadd_slice(dst: &mut [f32], src: &[f32]) {
    unsafe {
        use std::arch::aarch64::*;
        let (d, drem) = dst.as_chunks_mut::<4>();
        let (s, srem) = src.as_chunks::<4>();
        for (dc, sc) in d.iter_mut().zip(s) {
            let y = vaddq_f32(vld1q_f32(dc.as_ptr()), vld1q_f32(sc.as_ptr()));
            vst1q_f32(dc.as_mut_ptr(), y);
        }
        for (dv, &sv) in drem.iter_mut().zip(srem) {
            *dv += sv;
        }
    }
}
#[cfg(not(target_arch = "aarch64"))]
pub fn vadd_slice(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}
/// dst rows [m][cols] += bias (4-lane NEON; same per-element op, bit-identical).
#[cfg(target_arch = "aarch64")]
pub fn bias_rows(dst: &mut [f32], cols: usize, bias: &[f32]) {
    unsafe {
        use std::arch::aarch64::*;
        for row in dst.chunks_exact_mut(cols) {
            let (r, rrem) = row.as_chunks_mut::<4>();
            let (b, brem) = bias.as_chunks::<4>();
            for (rc, bc) in r.iter_mut().zip(b) {
                let y = vaddq_f32(vld1q_f32(rc.as_ptr()), vld1q_f32(bc.as_ptr()));
                vst1q_f32(rc.as_mut_ptr(), y);
            }
            for (rv, &bv) in rrem.iter_mut().zip(brem) {
                *rv += bv;
            }
        }
    }
}
#[cfg(not(target_arch = "aarch64"))]
pub fn bias_rows(dst: &mut [f32], cols: usize, bias: &[f32]) {
    for row in dst.chunks_exact_mut(cols) {
        for (rv, &bv) in row.iter_mut().zip(bias) {
            *rv += bv;
        }
    }
}
#[cfg(target_arch = "aarch64")]
pub fn mean_var_row(row: &[f32], h: usize) -> (f32, f32) {
    unsafe {
        use std::arch::aarch64::*;
        let mut sv = vdupq_n_f32(0.0);
        let (c, crem) = row.as_chunks::<4>();
        for ch in c {
            sv = vaddq_f32(sv, vld1q_f32(ch.as_ptr()));
        }
        let mut mean = vaddvq_f32(sv);
        for &v in crem {
            mean += v;
        }
        mean /= h as f32;
        let mv = vdupq_n_f32(mean);
        let mut qv = vdupq_n_f32(0.0);
        for ch in c {
            let d = vsubq_f32(vld1q_f32(ch.as_ptr()), mv);
            qv = vfmaq_f32(qv, d, d);
        }
        let mut var = vaddvq_f32(qv);
        for &v in crem {
            var += (v - mean) * (v - mean);
        }
        var /= h as f32;
        (mean, var)
    }
}
#[cfg(not(target_arch = "aarch64"))]
pub fn mean_var_row(row: &[f32], h: usize) -> (f32, f32) {
    let mut mean = 0.0f32;
    for &v in row {
        mean += v;
    }
    mean /= h as f32;
    let mut var = 0.0f32;
    for &v in row {
        var += (v - mean) * (v - mean);
    }
    var /= h as f32;
    (mean, var)
}
#[cfg(target_arch = "aarch64")]
pub fn apply_ln_row(row: &mut [f32], w: &[f32], b: &[f32], mean: f32, inv: f32) {
    unsafe {
        use std::arch::aarch64::*;
        let m = vdupq_n_f32(mean);
        let iv = vdupq_n_f32(inv);
        let (r, rrem) = row.as_chunks_mut::<4>();
        let (wc, wrem) = w.as_chunks::<4>();
        let (bc, brem) = b.as_chunks::<4>();
        for (rc, (wch, bch)) in r.iter_mut().zip(wc.iter().zip(bc.iter())) {
            let x = vsubq_f32(vld1q_f32(rc.as_ptr()), m);
            let y = vaddq_f32(
                vmulq_f32(vmulq_f32(x, iv), vld1q_f32(wch.as_ptr())),
                vld1q_f32(bch.as_ptr()),
            );
            vst1q_f32(rc.as_mut_ptr(), y);
        }
        for ((v, &wi), &bi) in rrem.iter_mut().zip(wrem.iter()).zip(brem.iter()) {
            *v = (*v - mean) * inv * wi + bi;
        }
    }
}
#[cfg(not(target_arch = "aarch64"))]
pub fn apply_ln_row(row: &mut [f32], w: &[f32], b: &[f32], mean: f32, inv: f32) {
    for (v, (&wi, &bi)) in row.iter_mut().zip(w.iter().zip(b)) {
        *v = (*v - mean) * inv * wi + bi;
    }
}
pub fn layernorm_fwd(x: &mut [f32], w: &[f32], b: &[f32], h: usize, eps: f32) {
    for row in x.chunks_mut(h) {
        let (mean, var) = mean_var_row(row, h);
        let inv = 1.0 / (var + eps).sqrt();
        apply_ln_row(row, w, b, mean, inv);
    }
}

pub fn par_ranges(m: usize, threads: usize) -> Vec<(usize, usize)> {
    let nt = threads.max(1);
    let mut out = Vec::new();
    if nt == 1 || m < 64 {
        out.push((0, m));
        return out;
    }
    let chunk = m.div_ceil(nt);
    let mut lo = 0;
    while lo < m {
        let hi = (lo + chunk).min(m);
        out.push((lo, hi));
        lo = hi;
    }
    out.shrink_to_fit();
    out
}

// ───────── argmax (first-index tie rule, upstream torch.argmax semantics) ─────────
pub fn argmax_row(row: &[f32]) -> usize {
    let mut am = 0usize;
    for (i, &v) in row.iter().enumerate() {
        if v > row[am] {
            am = i;
        }
    }
    am
}

/// The Omni port's softmax spelling (NEON for every row length; the ragged
/// tail through the same vector exp — short causal rows are the common
/// case). The two ports carry different softmax reductions — pixel-rs goes
/// scalar under 16 rows and uses scalar + std-exp remainders above, omni
/// always vectorizes — so each runtime surface calls ITS port's spelling to
/// stay bit-faithful: the pixel surface (and the shared eval/decode) uses
/// [`softmax_row`], the Omni surface uses this.
#[cfg(target_arch = "aarch64")]
pub fn softmax_row_omni(xs: &mut [f32]) {
    if xs.is_empty() {
        return;
    }
    unsafe {
        use std::arch::aarch64::*;
        let mut mv = vdupq_n_f32(f32::NEG_INFINITY);
        let (c, crem) = xs.as_chunks::<4>();
        for ch in c {
            mv = vmaxq_f32(mv, vld1q_f32(ch.as_ptr()));
        }
        let mut m = vmaxvq_f32(mv);
        for &v in crem {
            m = m.max(v);
        }
        let mvv = vdupq_n_f32(m);
        let mut sv = vdupq_n_f32(0.0);
        let (ec, erem) = xs.as_chunks_mut::<4>();
        for ch in ec {
            let e = neon::exp_v4(vsubq_f32(vld1q_f32(ch.as_ptr()), mvv));
            vst1q_f32(ch.as_mut_ptr(), e);
            sv = vaddq_f32(sv, e);
        }
        let mut s = vaddvq_f32(sv);
        // ragged tail through the same vector exp (short causal rows are the
        // common case): pad lanes with the max (exp(0) = 1, discarded)
        if !erem.is_empty() {
            let mut t = [m; 4];
            t[..erem.len()].copy_from_slice(erem);
            let mut o = [0.0f32; 4];
            vst1q_f32(
                o.as_mut_ptr(),
                neon::exp_v4(vsubq_f32(vld1q_f32(t.as_ptr()), mvv)),
            );
            for (v, &e) in erem.iter_mut().zip(&o) {
                *v = e;
                s += e;
            }
        }
        let iv = vdupq_n_f32(1.0 / s);
        let (dc2, drem2) = xs.as_chunks_mut::<4>();
        for ch in dc2 {
            vst1q_f32(ch.as_mut_ptr(), vmulq_f32(vld1q_f32(ch.as_ptr()), iv));
        }
        let inv = 1.0 / s;
        for v in drem2 {
            *v *= inv;
        }
    }
}
#[cfg(not(target_arch = "aarch64"))]
pub fn softmax_row_omni(xs: &mut [f32]) {
    let m = xs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0.0f32;
    for v in xs.iter_mut() {
        *v = (*v - m).exp();
        s += *v;
    }
    for v in xs.iter_mut() {
        *v /= s;
    }
}
