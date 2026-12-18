//! Alternate implementations of gemm::mk4x16 for the isolated probe.
//! Only the NT caller is redirected. It starts each 4×16 group at zero.
use std::arch::aarch64::*;

type Tile = [[float32x4_t; 4]; 4];

/// Four independent positions in the lanes, one accumulator per output column.
#[inline(always)]
pub(super) unsafe fn positions(
    a: *const f32,
    b: *const f32,
    stride: usize,
    k: usize,
    out: &mut Tile,
) {
    // SAFETY: the enclosing NT block provides k four-row groups and k panels
    // with 16 readable columns. q selects a complete four-column subpanel.
    unsafe {
        for q in 0..4 {
            let mut cols = [vdupq_n_f32(0.0); 4];
            for t in 0..k {
                let x = vld1q_f32(a.add(t * 4));
                let w = vld1q_f32(b.add(t * stride + 4 * q));
                cols[0] = vfmaq_laneq_f32::<0>(cols[0], x, w);
                cols[1] = vfmaq_laneq_f32::<1>(cols[1], x, w);
                cols[2] = vfmaq_laneq_f32::<2>(cols[2], x, w);
                cols[3] = vfmaq_laneq_f32::<3>(cols[3], x, w);
            }
            let l = vzip1q_f32(cols[0], cols[1]);
            let h = vzip2q_f32(cols[0], cols[1]);
            let r = vzip1q_f32(cols[2], cols[3]);
            let s = vzip2q_f32(cols[2], cols[3]);
            let rows = [
                vcombine_f32(vget_low_f32(l), vget_low_f32(r)),
                vcombine_f32(vget_high_f32(l), vget_high_f32(r)),
                vcombine_f32(vget_low_f32(h), vget_low_f32(s)),
                vcombine_f32(vget_high_f32(h), vget_high_f32(s)),
            ];
            for (dst, row) in out.iter_mut().zip(rows) {
                dst[q] = row;
            }
        }
    }
}

/// Four output columns in the lanes, one accumulator per position.
#[inline(always)]
pub(super) unsafe fn four(a: *const f32, b: *const f32, stride: usize, k: usize, out: &mut Tile) {
    // SAFETY: same complete panels as positions.
    unsafe {
        for q in 0..4 {
            let mut rows = [vdupq_n_f32(0.0); 4];
            for t in 0..k {
                let x = vld1q_f32(a.add(t * 4));
                let w = vld1q_f32(b.add(t * stride + 4 * q));
                rows[0] = vfmaq_laneq_f32::<0>(rows[0], w, x);
                rows[1] = vfmaq_laneq_f32::<1>(rows[1], w, x);
                rows[2] = vfmaq_laneq_f32::<2>(rows[2], w, x);
                rows[3] = vfmaq_laneq_f32::<3>(rows[3], w, x);
            }
            for (dst, row) in out.iter_mut().zip(rows) {
                dst[q] = row;
            }
        }
    }
}

/// Each register holds [r0c0,r0c1,r1c0,r1c1]. Unroll adjacent 2×2 tiles
/// together so the four FMAs can issue independently on shared inputs.
#[inline(always)]
pub(super) unsafe fn two<const PANELS: usize>(
    a: *const f32,
    b: *const f32,
    stride: usize,
    k: usize,
    out: &mut Tile,
) {
    const { assert!(PANELS == 1 || PANELS == 4) };
    // SAFETY: PANELS divides the four complete panels.
    unsafe {
        for first in (0..4).step_by(PANELS) {
            let mut blocks = [[vdupq_n_f32(0.0); 4]; PANELS];
            for t in 0..k {
                let x = vld1q_f32(a.add(t * 4));
                let top = vzip1q_f32(x, x);
                let bottom = vzip2q_f32(x, x);
                for (offset, block) in blocks.iter_mut().enumerate() {
                    let w = vld1q_f32(b.add(t * stride + 4 * (first + offset)));
                    let left = vcombine_f32(vget_low_f32(w), vget_low_f32(w));
                    let right = vcombine_f32(vget_high_f32(w), vget_high_f32(w));
                    block[0] = vfmaq_f32(block[0], top, left);
                    block[1] = vfmaq_f32(block[1], top, right);
                    block[2] = vfmaq_f32(block[2], bottom, left);
                    block[3] = vfmaq_f32(block[3], bottom, right);
                }
            }
            for (offset, block) in blocks.iter().enumerate() {
                let q = first + offset;
                for (dst, pair) in out
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(block.as_chunks::<2>().0)
                {
                    dst[0][q] = vcombine_f32(vget_low_f32(pair[0]), vget_low_f32(pair[1]));
                    dst[1][q] = vcombine_f32(vget_high_f32(pair[0]), vget_high_f32(pair[1]));
                }
            }
        }
    }
}
