//! The base Pixel model's runtime forward — the pixel port's exact surface:
//! the fixed 3-byte-patch input path (RGB), next-byte and BPE token inputs,
//! and the chain-rule channel head with observed-next conditioning.
//!
//! Ported from the frozen pixel-rs port (`model.rs` forward + `stem_conv`).
//! The block loop lives in the shared [`crate::trunk`]; this module adds the
//! embedding/position/heads and the RGB stem arm. Bit-parity surface: the
//! committed fixtures replay this forward bit-identically at the ports' pins.

use crate::gemm::gemm_nt;
use crate::kernels::{argmax_row, bias_rows, layernorm_fwd, softmax_row, vadd_slice};
use crate::layout::{Layout, STEM_K};
use crate::trunk::{Cache, Fwd, stack_forward};

/// Causal per-channel depthwise conv over the packed [m, 3] byte stream
/// (row-major r,g,b triples; row r's pixel index within its sequence is
/// `r % t`). Tap `j` (oldest→newest) reads the pixel `STEM_K-1-j` positions
/// back; positions before the sequence start contribute nothing (zero left
/// pad — the exact +0 is skipped, finite taps make that bit-neutral).
/// Ascending (row, channel, tap) folds — pinned order. Identity-init taps
/// (`[0,0,0,1]` per channel) make the stem the baseline model at init.
fn stem_conv(l: &Layout, p: &[f32], x3: &[f32], m: usize, t: usize, out: &mut [f32]) {
    let dwi = l.off(l.offs.len() - 1);
    for r in 0..m {
        let back = r % t;
        for c in 0..3 {
            let mut acc = 0.0f32;
            for j in 0..STEM_K {
                let age = STEM_K - 1 - j;
                if age <= back {
                    acc += p[dwi + c * STEM_K + j] * x3[(r - age) * 3 + c];
                }
            }
            out[r * 3 + c] = acc;
        }
    }
}

/// The base-model forward over `b` rows of `t` positions.
///
/// * RGB kind: `x3` is the normalized byte stream (`byte/127.5 - 1.0`), flat
///   `[b*t][3]`; the optional stem runs first (layout-armed).
/// * Token kind: `ids` carries the token id per row (`[b*t]`), `x3` unused.
///
/// The RGB head conditions G/B on the OBSERVED next pixel p+1 (teacher
/// forcing), the last position on its own greedy R then G — the pixel
/// port's exact semantics (the Omni decoder's conditioning differs; see
/// `omni`).
pub fn forward(
    l: &Layout,
    p: &[f32],
    x3: &[f32],
    ids: &[u32],
    b: usize,
    t: usize,
    th: usize,
) -> Fwd {
    forward_inner(l, p, x3, ids, b, t, th, None)
}

/// Classifier readout for one sequence. Keep the full causal trunk and vocabulary.
#[cfg(feature = "projection_probe")]
pub fn token_logits_at(l: &Layout, p: &[f32], ids: &[u32], pos: usize, th: usize) -> Vec<f32> {
    assert_eq!(l.kind, crate::Kind::Token);
    assert!(pos < ids.len());
    forward_inner(l, p, &[], ids, 1, ids.len(), th, Some(pos)).lg1
}

#[allow(clippy::too_many_arguments)]
fn forward_inner(
    l: &Layout,
    p: &[f32],
    x3: &[f32],
    ids: &[u32],
    b: usize,
    t: usize,
    th: usize,
    readout: Option<usize>,
) -> Fwd {
    let h = l.h;
    let m = b * t;
    let (emb_w, emb_b) = l.s(0);
    let (pos_i, _) = l.s(2);
    let mut x0 = vec![0.0f32; m * h];
    let mut cx3_cache: Vec<f32> = Vec::new();
    match l.kind {
        crate::Kind::Rgb => {
            if l.stem {
                let mut cx = vec![0.0f32; m * 3];
                stem_conv(l, p, x3, m, t, &mut cx);
                gemm_nt(&cx, &p[emb_w..emb_w + h * 3], m, 3, h, &mut x0, th);
                cx3_cache = cx;
            } else {
                gemm_nt(&x3[..m * 3], &p[emb_w..emb_w + h * 3], m, 3, h, &mut x0, th);
            }
            bias_rows(&mut x0, h, &p[emb_b..emb_b + h]);
        }
        crate::Kind::Token => {
            for r in 0..m {
                let id = ids[r] as usize;
                x0[r * h..(r + 1) * h].copy_from_slice(&p[emb_w + id * h..emb_w + (id + 1) * h]);
            }
        }
    }
    for r in 0..m {
        let pos = r % t;
        bias_rows(
            &mut x0[r * h..(r + 1) * h],
            h,
            &p[pos_i + pos * h..pos_i + (pos + 1) * h],
        );
    }
    let (xf, blocks) = stack_forward(l, p, x0, b, t, th, softmax_row);
    let lnfw = l.off(3 + l.layers * 12);
    let lnfb = l.off(4 + l.layers * 12);
    let mut xn = xf.clone();
    layernorm_fwd(&mut xn, &p[lnfw..lnfw + h], &p[lnfb..lnfb + h], h, 1e-5);
    let head_base = 5 + l.layers * 12;
    let mut lg3 = [Vec::new(), Vec::new(), Vec::new()];
    let mut lg1 = Vec::new();
    let (mut gh, mut bh, mut rsel, mut gsel) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    match l.kind {
        crate::Kind::Rgb => {
            // p(R,G,B | ctx) = p(R|ctx) p(G|ctx,R) p(B|ctx,R,G) (upstream PR #4):
            // position p conditions G/B on the OBSERVED next pixel p+1 (teacher
            // forcing), the last position on its own greedy R then G.
            let head = |c: usize, x: &[f32]| {
                let hwi = l.off(head_base + c * 2);
                let hbi = l.off(head_base + c * 2 + 1);
                let mut lg = vec![0.0f32; m * 256];
                gemm_nt(x, &p[hwi..hwi + 256 * h], m, h, 256, &mut lg, th);
                bias_rows(&mut lg, 256, &p[hbi..hbi + 256]);
                lg
            };
            let byte_at = |r: usize, pos: usize, ch: usize| -> u8 {
                ((x3[(r * t + pos) * 3 + ch] + 1.0) * 127.5)
                    .round()
                    .clamp(0.0, 255.0) as u8
            };
            let pick = |lg: &[f32], ch: usize, row: usize, out: &mut Vec<u8>| {
                let _ = ch;
                for ri in 0..row {
                    for pos in 0..t {
                        let mrow = ri * t + pos;
                        out.push(if pos + 1 < t {
                            byte_at(ri, pos + 1, ch)
                        } else {
                            argmax_row(&lg[mrow * 256..(mrow + 1) * 256]) as u8
                        });
                    }
                }
            };
            let er = l.off(head_base + 6);
            let eg = l.off(head_base + 7);
            let red = head(0, &xn);
            pick(&red, 0, b, &mut rsel);
            gh = xn.clone();
            for (mi, &rv) in rsel.iter().enumerate() {
                let e = er + rv as usize * h;
                vadd_slice(&mut gh[mi * h..(mi + 1) * h], &p[e..e + h]);
            }
            let green = head(1, &gh);
            pick(&green, 1, b, &mut gsel);
            bh = gh.clone();
            for (mi, &gv) in gsel.iter().enumerate() {
                let e = eg + gv as usize * h;
                vadd_slice(&mut bh[mi * h..(mi + 1) * h], &p[e..e + h]);
            }
            let blue = head(2, &bh);
            lg3 = [red, green, blue];
        }
        crate::Kind::Token => {
            let hwi = l.off(head_base);
            let hbi = l.off(head_base + 1);
            let w = &p[hwi..hwi + l.v * h];
            if let Some(pos) = readout {
                let x = &xn[pos * h..(pos + 1) * h];
                // Mirror nt_block: complete ARM 4x16 tiles use FMA. The row
                // tails, and portable kernels, round twice.
                let grouped = cfg!(target_arch = "aarch64")
                    && crate::kernels::par_ranges(m, th)
                        .into_iter()
                        .any(|(lo, hi)| pos >= lo && pos < lo + (hi - lo) / 4 * 4);
                lg1 = w
                    .chunks_exact(h)
                    .map(|row| {
                        if grouped {
                            row.iter()
                                .zip(x)
                                .fold(0f32, |acc, (&w, &a)| w.mul_add(a, acc))
                        } else {
                            row.iter().zip(x).fold(0f32, |acc, (&w, &a)| acc + a * w)
                        }
                    })
                    .collect();
            } else {
                lg1 = vec![0.0; m * l.v];
                gemm_nt(&xn, w, m, h, l.v, &mut lg1, th);
            }
            bias_rows(&mut lg1, l.v, &p[hbi..hbi + l.v]);
        }
    }
    Fwd {
        lg3,
        lg1,
        cache: Cache {
            b,
            t,
            x_final: xf,
            blocks,
            xn,
            gh,
            bh,
            rsel,
            gsel,
            cx3: cx3_cache,
        },
    }
}
