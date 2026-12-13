//! The shared transformer trunk: the causal block stack both runtime
//! surfaces consume.
//!
//! Ported from the frozen reference ports' block loop (identical code in
//! both; the pixel port inlines it, the Omni port factored it into
//! `stack_forward`). The scale spelling is the pixel port's (`/ sq`): bit-
//! identical to the reciprocal-multiply form for every divisor in play
//! (dh ∈ {16, 64} are powers of two), and the pixel surface is the strict
//! bit-parity bar. Reduction orders (the fused 4×16 GEMM tile, ascending kk;
//! per-lane softmax folds) are pinned — see `gemm`/`kernels`.

use crate::gemm::{gemm_nn, gemm_nt};
use crate::kernels::{bias_rows, gelu_inplace, layernorm_fwd, vadd_slice};

// ───────── forward ─────────
pub struct BkCache {
    pub x_in: Vec<f32>,
    pub n1: Vec<f32>,
    pub qkv: Vec<f32>,
    pub probs: Vec<f32>,
    pub attn: Vec<f32>,
    pub x_mid: Vec<f32>,
    pub n2: Vec<f32>,
    /// post-GELU activations (the trainer's f2 weight gradient reads these;
    /// the runtime keeps the slot so the layout stays port-identical)
    pub f1: Vec<f32>,
    /// pre-GELU activations (GELU's derivative is a function of its INPUT)
    pub f1pre: Vec<f32>,
}
pub struct Cache {
    pub b: usize,
    pub t: usize,
    pub x_final: Vec<f32>,
    pub blocks: Vec<BkCache>,
    pub xn: Vec<f32>,
    /// RGB only: green/blue head inputs (xn + E_r[r], + E_g[g]) and the
    /// conditioning bytes per position (observed next pixel; greedy at the
    /// end)
    pub gh: Vec<f32>,
    pub bh: Vec<f32>,
    pub rsel: Vec<u8>,
    pub gsel: Vec<u8>,
    /// RGB + stem only: the depthwise-conv output that fed the embedding
    /// GEMM (empty when the stem is off)
    pub cx3: Vec<f32>,
}

pub struct Fwd {
    pub lg3: [Vec<f32>; 3],
    pub lg1: Vec<f32>,
    pub cache: Cache,
}

/// Gather head `off..off+dh` of segment `seg` (0=q,1=k,2=v) for batch row
/// `bi` into a [dh][tp] transposed buffer (tp = t rounded up to 4, padding
/// zeroed).
#[allow(clippy::too_many_arguments)] // port signature: flat args keep the ported call shape readable
pub fn gather_t(
    qkv: &[f32],
    bi: usize,
    t: usize,
    h: usize,
    seg: usize,
    off: usize,
    dh: usize,
    tp: usize,
    out: &mut [f32],
) {
    out[..dh * tp].fill(0.0);
    for c in 0..t {
        let base = (bi * t + c) * 3 * h + seg * h + off;
        for i in 0..dh {
            out[i * tp + c] = qkv[base + i];
        }
    }
}

/// Gather head `off..off+dh` of segment offset `seg_off` for batch row `bi`
/// into ROW-major [t][dh] (`stride` = the source's row stride: 3h for qkv, h
/// for dpo).
pub fn gather_rows(
    v: &[f32],
    bi: usize,
    t: usize,
    stride: usize,
    seg_off: usize,
    dh: usize,
    out: &mut [f32],
) {
    for c in 0..t {
        let base = (bi * t + c) * stride + seg_off;
        out[c * dh..(c + 1) * dh].copy_from_slice(&v[base..base + dh]);
    }
}

/// The causal block stack: x0 ([m][h]) → (x_final, per-block caches).
///
/// `softmax` is the PORT'S OWN spelling (`kernels::softmax_row` for the
/// pixel surface + shared eval, `kernels::softmax_row_omni` for the Omni
/// surface): the two frozen ports carry different softmax reductions, and
/// bit-fidelity is per surface.
pub fn stack_forward(
    l: &crate::Layout,
    p: &[f32],
    x0: Vec<f32>,
    b: usize,
    t: usize,
    th: usize,
    softmax: fn(&mut [f32]),
) -> (Vec<f32>, Vec<BkCache>) {
    let h = l.h;
    let heads = l.heads;
    let dh = h / heads;
    let ffn = l.ffn;
    let m = b * t;
    let mut blocks: Vec<BkCache> = Vec::with_capacity(l.layers);
    let mut xf = x0;
    for li in 0..l.layers {
        let base = 3 + li * 12;
        let ln1w = l.off(base);
        let ln1b = l.off(base + 1);
        let qkvwi = l.off(base + 2);
        let projwi = l.off(base + 4);
        let ln2w = l.off(base + 6);
        let ln2b = l.off(base + 7);
        let f1wi = l.off(base + 8);
        let f1bi = l.off(base + 9);
        let f2wi = l.off(base + 10);
        let f2bi = l.off(base + 11);
        let x_in = xf;
        let mut n1 = x_in.clone();
        layernorm_fwd(&mut n1, &p[ln1w..ln1w + h], &p[ln1b..ln1b + h], h, 1e-5);
        let mut qkv = vec![0.0f32; m * 3 * h];
        gemm_nt(&n1, &p[qkvwi..qkvwi + 3 * h * h], m, h, 3 * h, &mut qkv, th);
        let mut probs = vec![0.0f32; b * heads * t * t];
        let mut attn = vec![0.0f32; m * h];
        let sq = (dh as f32).sqrt();
        let tp = t.div_ceil(4) * 4;
        // attention as small GEMMs + vector softmax (order-changing pass:
        // S = Q·Kᵀ tiles, the per-key axpy chain is gone; sb is zeroed past
        // the causal prefix so O = P·V adds exact +0 terms outside the mask)
        let mut kt = vec![0.0f32; dh * tp];
        let mut qb = vec![0.0f32; t * dh];
        let mut vb = vec![0.0f32; tp * dh]; // [k=tp][dh]: rows ≥ t stay zero (O = P·V reads k=tp)
        let mut sb = vec![0.0f32; t * tp];
        let mut ob = vec![0.0f32; t * dh];
        for bi in 0..b {
            for hd in 0..heads {
                let off = hd * dh;
                // nn accumulates on its remainder paths: these buffers are
                // reused across (bi, hd), so each pass starts from zero
                sb.fill(0.0);
                ob.fill(0.0);
                gather_t(&qkv, bi, t, h, 1, off, dh, tp, &mut kt);
                gather_rows(&qkv, bi, t, 3 * h, off, dh, &mut qb);
                gather_rows(&qkv, bi, t, 3 * h, 2 * h + off, dh, &mut vb);
                gemm_nn(&qb, &kt, t, dh, tp, &mut sb, 1);
                for pp in 0..t {
                    let srow = &mut sb[pp * tp..pp * tp + tp];
                    for s in srow[..pp + 1].iter_mut() {
                        *s /= sq;
                    }
                    softmax(&mut srow[..pp + 1]);
                    for z in srow[pp + 1..].iter_mut() {
                        *z = 0.0;
                    }
                    let pb = ((bi * heads + hd) * t + pp) * t;
                    probs[pb..pb + pp + 1].copy_from_slice(&srow[..pp + 1]);
                }
                gemm_nn(&sb, &vb, t, tp, dh, &mut ob, 1);
                for pp in 0..t {
                    let o0 = (bi * t + pp) * h + off;
                    attn[o0..o0 + dh].copy_from_slice(&ob[pp * dh..(pp + 1) * dh]);
                }
            }
        }
        let mut po = vec![0.0f32; m * h];
        gemm_nt(&attn, &p[projwi..projwi + h * h], m, h, h, &mut po, th);
        let mut x_mid = po;
        vadd_slice(&mut x_mid, &x_in);
        let mut n2 = x_mid.clone();
        layernorm_fwd(&mut n2, &p[ln2w..ln2w + h], &p[ln2b..ln2b + h], h, 1e-5);
        let mut f1 = vec![0.0f32; m * ffn];
        gemm_nt(&n2, &p[f1wi..f1wi + ffn * h], m, h, ffn, &mut f1, th);
        bias_rows(&mut f1, ffn, &p[f1bi..f1bi + ffn]);
        let f1pre = f1.clone();
        gelu_inplace(&mut f1);
        let mut f2o = vec![0.0f32; m * h];
        gemm_nt(&f1, &p[f2wi..f2wi + h * ffn], m, ffn, h, &mut f2o, th);
        bias_rows(&mut f2o, h, &p[f2bi..f2bi + h]);
        let mut x_out = x_mid.clone();
        vadd_slice(&mut x_out, &f2o);
        blocks.push(BkCache {
            x_in,
            n1,
            qkv,
            probs,
            attn,
            x_mid,
            n2,
            f1,
            f1pre,
        });
        xf = x_out;
    }
    (xf, blocks)
}
