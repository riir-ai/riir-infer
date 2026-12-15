//! GEMM: NEON 4x16 register tiles (nt / ata / nn) and the opt-in Accelerate arm.

use crate::kernels::par_ranges;

// ───────── GEMM: C[M,N] = A[M,K] · W[N,K]^T ─────────
/// 4x16 register tile shared by nt/nn/ata: acc[r][q] += Σ_kk ap[kk*4 + r] · bp[kk*bs + 4q..],
/// ascending kk, ONE fused chain per output lane (the reduction order every caller pins,
/// so loop-nest restructuring around this kernel stays bit-identical).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(clippy::missing_safety_doc)] // deliberate: missing_safety_doc flagged here
pub unsafe fn mk4x16(
    ap: *const f32,
    bp: *const f32,
    bs: usize,
    kn: usize,
    acc: &mut [[std::arch::aarch64::float32x4_t; 4]; 4],
) {
    use std::arch::aarch64::*;
    unsafe {
        let [mut r0, mut r1, mut r2, mut r3] = *acc;
        for kk in 0..kn {
            let av = vld1q_f32(ap.add(kk * 4));
            let b = bp.add(kk * bs);
            let bv = [
                vld1q_f32(b),
                vld1q_f32(b.add(4)),
                vld1q_f32(b.add(8)),
                vld1q_f32(b.add(12)),
            ];
            for q in 0..4 {
                r0[q] = vfmaq_laneq_f32::<0>(r0[q], bv[q], av);
                r1[q] = vfmaq_laneq_f32::<1>(r1[q], bv[q], av);
                r2[q] = vfmaq_laneq_f32::<2>(r2[q], bv[q], av);
                r3[q] = vfmaq_laneq_f32::<3>(r3[q], bv[q], av);
            }
        }
        *acc = [r0, r1, r2, r3];
    }
}

/// Pack the 16-column blocks of W[N,K] k-major for [`nt_block`]:
/// `wpf[(j*k + kk)*16 + cc] = w[(j*16 + cc)*k + kk]`. Done ONCE per GEMM call
/// and shared read-only by every worker (each worker used to re-pack all of W).
#[cfg(target_arch = "aarch64")]
pub fn pack_nt16(w: &[f32], k: usize, n: usize) -> Vec<f32> {
    let nb = n / 16;
    let mut wpf = vec![0.0f32; nb * k * 16];
    for j in 0..nb {
        // row-wise walk: each W row is read contiguously, scattered 16-strided
        for cc in 0..16 {
            let wr = &w[(j * 16 + cc) * k..(j * 16 + cc + 1) * k];
            let dst = &mut wpf[j * k * 16..(j + 1) * k * 16];
            for (kk, &v) in wr.iter().enumerate() {
                dst[kk * 16 + cc] = v;
            }
        }
    }
    wpf
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)] // kernel signature: the packed W rides beside its source
pub fn nt_block(
    a: &[f32],
    w: &[f32],
    wpf: &[f32],
    m0: usize,
    m1: usize,
    k: usize,
    n: usize,
    c: &mut [f32],
) {
    use std::arch::aarch64::*;
    // Loop nest is row-group OUTER / column-block INNER over a W packed once
    // for the whole call: one 4-row A group (k*4 floats) and the packed W stay
    // L1-resident, where the old column-outer order swept the whole packed A
    // (L2-sized) once per 16-column block. Per-element kk order unchanged.
    let nb = n / 16;
    let groups = (m1 - m0) / 4;
    debug_assert_eq!(wpf.len(), nb * k * 16);
    let mut ag = vec![0.0f32; k * 4];
    for g in 0..groups {
        let mm = m0 + g * 4;
        for r in 0..4 {
            for (kk, &v) in a[(mm + r) * k..(mm + r + 1) * k].iter().enumerate() {
                ag[kk * 4 + r] = v;
            }
        }
        for j in 0..nb {
            let mut acc = unsafe { [[vdupq_n_f32(0.0); 4]; 4] };
            unsafe {
                mk4x16(
                    ag.as_ptr(),
                    wpf[j * k * 16..(j + 1) * k * 16].as_ptr(),
                    16,
                    k,
                    &mut acc,
                )
            };
            for (r, accr) in acc.iter().enumerate() {
                let dst = &mut c[(mm - m0 + r) * n + j * 16..(mm - m0 + r) * n + j * 16 + 16];
                for (q, &v) in accr.iter().enumerate() {
                    unsafe {
                        vst1q_f32(dst.as_mut_ptr().add(q * 4), v);
                    }
                }
            }
        }
    }
    for mi in m0 + groups * 4..m1 {
        for j in 0..nb {
            for kk in 0..k {
                let av = a[mi * k + kk];
                let row = &mut c[(mi - m0) * n + j * 16..(mi - m0) * n + j * 16 + 16];
                for (cv, &wv) in row
                    .iter_mut()
                    .zip(&wpf[(j * k + kk) * 16..(j * k + kk) * 16 + 16])
                {
                    *cv += av * wv;
                }
            }
        }
    }
    let mut n0 = nb * 16;
    let mut wp = vec![0.0f32; k * 8];
    while n0 < n {
        let nw = 8.min(n - n0);
        for kk in 0..k {
            for cc in 0..nw {
                wp[kk * 8 + cc] = w[(n0 + cc) * k + kk];
            }
        }
        let mut mm = m0;
        while mm + 4 <= m1 {
            let mut acc = unsafe { [[vdupq_n_f32(0.0); 2]; 4] };
            for kk in 0..k {
                let w0 = unsafe { vld1q_f32(wp[kk * 8..].as_ptr()) };
                let w1 = unsafe { vld1q_f32(wp[kk * 8 + 4..].as_ptr()) };
                for r in 0..4 {
                    let av = unsafe { vdupq_n_f32(a[(mm + r) * k + kk]) };
                    acc[r][0] = unsafe { vfmaq_f32(acc[r][0], av, w0) };
                    acc[r][1] = unsafe { vfmaq_f32(acc[r][1], av, w1) };
                }
            }
            for r in 0..4 {
                let dst = &mut c[(mm - m0 + r) * n + n0..(mm - m0 + r) * n + n0 + nw];
                if nw == 8 {
                    unsafe {
                        vst1q_f32(dst.as_mut_ptr(), acc[r][0]);
                        vst1q_f32(dst.as_mut_ptr().add(4), acc[r][1]);
                    }
                } else {
                    let mut t = [0.0f32; 8];
                    unsafe {
                        vst1q_f32(t.as_mut_ptr(), acc[r][0]);
                        vst1q_f32(t.as_mut_ptr().add(4), acc[r][1]);
                    }
                    dst.copy_from_slice(&t[..nw]);
                }
            }
            mm += 4;
        }
        for mi in mm..m1 {
            for kk in 0..k {
                let av = a[mi * k + kk];
                let row = &mut c[(mi - m0) * n + n0..(mi - m0) * n + n0 + nw];
                for cc in 0..nw {
                    row[cc] += av * wp[kk * 8 + cc];
                }
            }
        }
        n0 += 8;
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)] // same signature as the aarch64 kernel
pub fn nt_block(
    a: &[f32],
    w: &[f32],
    _wpf: &[f32],
    m0: usize,
    m1: usize,
    k: usize,
    n: usize,
    c: &mut [f32],
) {
    let mut wt = vec![0.0f32; k * n];
    for ni in 0..n {
        for kk in 0..k {
            wt[kk * n + ni] = w[ni * k + kk];
        }
    }
    for mi in m0..m1 {
        let crow = &mut c[(mi - m0) * n..(mi - m0 + 1) * n];
        for (kk, &av) in a[mi * k..mi * k + k].iter().enumerate() {
            let wrow = &wt[kk * n..kk * n + n];
            for (cv, &wv) in crow.iter_mut().zip(wrow) {
                *cv += av * wv;
            }
        }
    }
}

pub fn gemm_nt(a: &[f32], w: &[f32], m: usize, k: usize, n: usize, c: &mut [f32], threads: usize) {
    assert_eq!(c.len(), m * n);
    #[cfg(target_arch = "aarch64")]
    let wpf = pack_nt16(w, k, n);
    #[cfg(not(target_arch = "aarch64"))]
    let wpf: Vec<f32> = Vec::new();
    let wpf = &wpf[..];
    let ranges = par_ranges(m, threads);
    let rows_per = ranges[0].1 - ranges[0].0;
    run_row_ranges(&ranges, c.chunks_mut(rows_per * n), n, |lo, hi, part| {
        nt_block(a, w, wpf, lo, hi, k, n, part)
    });
}

/// A packed W form for [`gemm_nt_packed`]: [`pack_nt16`]'s output held for
/// reuse across calls — the decode arms' session cache (Issue 1333). The
/// bytes are [`pack_nt16`]'s own, so the tile body consumes the identical
/// input it would have packed per call — bit-identical by construction. On
/// non-aarch64 the pack is empty (the nt walk there transposes `w` inline;
/// there is no separate pass to hoist) and the packed entry point runs the
/// same plain kernel.
pub struct PackedNt16 {
    #[cfg(target_arch = "aarch64")]
    wpf: Vec<f32>,
}

impl PackedNt16 {
    pub fn pack(w: &[f32], k: usize, n: usize) -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            Self {
                wpf: pack_nt16(w, k, n),
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = (w, k, n);
            Self {}
        }
    }
}

/// [`gemm_nt`] against an already-packed W (the decode arms' session cache,
/// Issue 1333): skips the per-call `pack_nt16` alloc + scatter, runs the SAME
/// tile body on the SAME packed bytes — bit-identical outputs by construction.
/// `w` still feeds the n%16 tail blocks on aarch64 and is the working weights
/// on non-aarch64; callers hold it (the packed form never replaces the
/// parameters, it sits beside them for the session).
#[allow(clippy::too_many_arguments)] // kernel signature: mirrors gemm_nt with the packed W beside its source
pub fn gemm_nt_packed(
    a: &[f32],
    w: &[f32],
    packed: &PackedNt16,
    m: usize,
    k: usize,
    n: usize,
    c: &mut [f32],
    threads: usize,
) {
    assert_eq!(c.len(), m * n);
    #[cfg(target_arch = "aarch64")]
    let wpf: &[f32] = &packed.wpf;
    #[cfg(not(target_arch = "aarch64"))]
    let wpf: &[f32] = &[];
    debug_assert_eq!(wpf.len(), (n / 16) * k * 16);
    let ranges = par_ranges(m, threads);
    let rows_per = ranges[0].1 - ranges[0].0;
    run_row_ranges(&ranges, c.chunks_mut(rows_per * n), n, |lo, hi, part| {
        nt_block(a, w, wpf, lo, hi, k, n, part)
    });
}

/// Run `f(lo, hi, rows)` over every row range: ranges 1.. on scoped workers,
/// range 0 on the CALLING thread (it used to spawn every range and then sit
/// idle in the join — one wasted spawn + one parked core per GEMM call).
/// Each range owns its disjoint output rows, so the result is unchanged.
fn run_row_ranges<'c, F>(
    ranges: &[(usize, usize)],
    mut parts: std::slice::ChunksMut<'c, f32>,
    n: usize,
    f: F,
) where
    F: Fn(usize, usize, &mut [f32]) + Sync,
{
    let first = parts.next().unwrap();
    assert_eq!(first.len(), (ranges[0].1 - ranges[0].0) * n);
    if ranges.len() == 1 {
        f(ranges[0].0, ranges[0].1, first);
        return;
    }
    let f = &f;
    std::thread::scope(|s| {
        for (lo, hi) in &ranges[1..] {
            let part = parts.next().unwrap();
            assert_eq!(part.len(), (hi - lo) * n);
            s.spawn(move || f(*lo, *hi, part));
        }
        f(ranges[0].0, ranges[0].1, first);
    });
}

// ───────── optional system-BLAS arm (PIXEL_GEMM=accelerate, macOS only) ─────────
// Routes the three GEMM entry points through Accelerate's cblas_sgemm — the
// BLAS PyTorch's macOS wheels call. A measurement arm that isolates "kernel
// vs everything else"; the default path stays the hand-written NEON kernels
// (reduction order differs here, so this arm has its own outputs).

// ───────── GEMM: C[M,N] = A[M,K] · B[K,N]  (dX = dY · W; B row-major [K,N]) ─────────
#[cfg(target_arch = "aarch64")]
pub fn nn_block(a: &[f32], b: &[f32], m0: usize, m1: usize, k: usize, n: usize, c: &mut [f32]) {
    use std::arch::aarch64::*;
    // Row-group OUTER / column-block INNER (see nt_block): B is read in place
    // with row stride n, one packed 4-row A group stays L1-resident.
    let nb = n / 16;
    let groups = (m1 - m0) / 4;
    let mut ag = vec![0.0f32; k * 4];
    for g in 0..groups {
        let mm = m0 + g * 4;
        for r in 0..4 {
            for (kk, &v) in a[(mm + r) * k..(mm + r + 1) * k].iter().enumerate() {
                ag[kk * 4 + r] = v;
            }
        }
        for j in 0..nb {
            let mut acc = unsafe { [[vdupq_n_f32(0.0); 4]; 4] };
            assert!((k - 1) * n + j * 16 + 16 <= b.len());
            unsafe { mk4x16(ag.as_ptr(), b.as_ptr().add(j * 16), n, k, &mut acc) };
            for (r, accr) in acc.iter().enumerate() {
                let dst = &mut c[(mm - m0 + r) * n + j * 16..(mm - m0 + r) * n + j * 16 + 16];
                for (q, &v) in accr.iter().enumerate() {
                    unsafe {
                        vst1q_f32(dst.as_mut_ptr().add(q * 4), v);
                    }
                }
            }
        }
    }
    for mi in m0 + groups * 4..m1 {
        for j in 0..nb {
            let n0 = j * 16;
            for kk in 0..k {
                let av = a[mi * k + kk];
                let row = &mut c[(mi - m0) * n + n0..(mi - m0) * n + n0 + 16];
                for (cv, &bv) in row.iter_mut().zip(&b[kk * n + n0..kk * n + n0 + 16]) {
                    *cv += av * bv;
                }
            }
        }
    }
    let mut n0 = nb * 16;
    while n0 < n {
        let nw = 8.min(n - n0);
        if nw < 8 {
            // small tail (tiny-n callers): fused scalar mul_add matches the
            // vector body's fma accumulation per lane bit-for-bit
            for mi in m0..m1 {
                for kk in 0..k {
                    let av = a[mi * k + kk];
                    let crow = &mut c[(mi - m0) * n + n0..(mi - m0) * n + n0 + nw];
                    for (cv, &bv) in crow.iter_mut().zip(&b[kk * n + n0..kk * n + n0 + nw]) {
                        *cv = av.mul_add(bv, *cv);
                    }
                }
            }
            break;
        }
        let mut mm = m0;
        while mm + 4 <= m1 {
            let mut acc = unsafe { [[vdupq_n_f32(0.0); 2]; 4] };
            for kk in 0..k {
                let b0 = unsafe { vld1q_f32(b[kk * n + n0..].as_ptr()) };
                let b1 = unsafe { vld1q_f32(b[kk * n + n0 + 4..].as_ptr()) };
                for r in 0..4 {
                    let av = unsafe { vdupq_n_f32(a[(mm + r) * k + kk]) };
                    acc[r][0] = unsafe { vfmaq_f32(acc[r][0], av, b0) };
                    acc[r][1] = unsafe { vfmaq_f32(acc[r][1], av, b1) };
                }
            }
            for r in 0..4 {
                let dst = &mut c[(mm - m0 + r) * n + n0..(mm - m0 + r) * n + n0 + nw];
                if nw == 8 {
                    unsafe {
                        vst1q_f32(dst.as_mut_ptr(), acc[r][0]);
                        vst1q_f32(dst.as_mut_ptr().add(4), acc[r][1]);
                    }
                } else {
                    let mut t = [0.0f32; 8];
                    unsafe {
                        vst1q_f32(t.as_mut_ptr(), acc[r][0]);
                        vst1q_f32(t.as_mut_ptr().add(4), acc[r][1]);
                    }
                    dst.copy_from_slice(&t[..nw]);
                }
            }
            mm += 4;
        }
        for mi in mm..m1 {
            for kk in 0..k {
                let av = a[mi * k + kk];
                let row = &mut c[(mi - m0) * n + n0..(mi - m0) * n + n0 + nw];
                for cc in 0..nw {
                    row[cc] += av * b[kk * n + n0 + cc];
                }
            }
        }
        n0 += 8;
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn nn_block(a: &[f32], b: &[f32], m0: usize, m1: usize, k: usize, n: usize, c: &mut [f32]) {
    for mi in m0..m1 {
        for kk in 0..k {
            let av = a[mi * k + kk];
            let row = &mut c[(mi - m0) * n..(mi - m0 + 1) * n];
            for (cv, &bv) in row.iter_mut().zip(&b[kk * n..kk * n + n]) {
                *cv += av * bv;
            }
        }
    }
}

/// C[M,N] = A[M,K] · B[K,N]; c is ZEROED by this call.
pub fn gemm_nn(a: &[f32], b: &[f32], m: usize, k: usize, n: usize, c: &mut [f32], threads: usize) {
    assert_eq!(c.len(), m * n);
    let ranges = par_ranges(m, threads);
    let rows_per = ranges[0].1 - ranges[0].0;
    run_row_ranges(&ranges, c.chunks_mut(rows_per * n), n, |lo, hi, part| {
        nn_block(a, b, lo, hi, k, n, part)
    });
}
