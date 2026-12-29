//! Muse Glimmer dense transformer — the `muse-glimmer_text` GGUF arch arm
//! (Issue 1365 T1; owner GO 2026-12-24: Loyal Puli 30B as league candidate).
//!
//! Reference graph: llama.cpp `src/models/muse-glimmer.cpp`, verified at the
//! local b13685-2 checkout (the arch code carries no forward-math change
//! since the b13638 opponent the converter repo verified — only a chat
//! parser and a vision-tower accumulation change). Arch facts:
//! 52 layers · n_embd 6656 · 32 Q / 2 KV heads (GQA) · head_dim 128 ·
//! n_ff 19968 · vocab 202048 · sliding window 2048 on layers where
//! `il % pattern < pattern - 1` (pattern 4, dense-LAST: layers 3, 7, … are
//! the full-attention layers); RoPE applied ONLY on the SWA layers (theta
//! from `rope.freq_base_swa`; the full-attention layers carry NO positional
//! rotation — `has_rope(il) == is_swa(il)`); QK-norm over head_dim with the
//! GGUF-synthesized gammas (`attn_q_norm` = `qk_scale_factor` broadcast,
//! `attn_k_norm` = ones); sigmoid attention-output gate from the
//! pre-attention hidden state (gate between attn_out and wo); post-norms at
//! eps 1e-8 applied BEFORE the residual add (separate from
//! `f_norm_rms_eps`); SiLU SwiGLU FFN; separate lm_head scaled by
//! `logit_scale`; final tanh softcap 20.
//!
//! Quant posture: the Q4_K_M GGUF mixes Q4_K / Q8_0 / F32 tensors. Weights
//! stay BLOCKED (dequant-to-f32 would need ~111 GB); every projection runs
//! a fused dequant+dot row-parallel matvec
//! (`quant::q4k::gemv_q4_k_row` / `quant::q8kv::gemv_q8_0_row`). Parity vs
//! llama.cpp is the G5 contract (logits cosine + greedy-walk identity),
//! never bitwise — the dequant values are identical, the accumulation order
//! differs from ggml's q8-activation pairing.
//!
//! Opt-in `muse_glimmer_inference`; feature-off compiles the lane to
//! nothing (the green-zero rule: the [[bin]]/[[test]] rows carry
//! required-features in the same commit).

use std::path::Path;

use anyhow::{Context, Result, bail};

use crate::closed_form_write::WriteOverlays;
use crate::gguf_loader::{GgmlType, GgufFile, GgufValue};
use crate::quant::puli_t1::{BlockPuliT1, dequantize_row_puli_t1};
use crate::quant::q4k::{BlockQ4K, gemv_q4_k_row};
use crate::quant::q8kv::{BlockQ8_0, gemv_q8_0_row};
use crate::rope::RopeFreqTable;
use crate::types::matmul_parallel;
use katgpt_transformer::{KVCache, MultiLayerKVCache};

use super::ForwardContext;
use super::attention::attention_heads_parallel;

/// llama.cpp's hard-coded post-norm epsilon (`post_norm_eps`) — separate
/// from `f_norm_rms_eps` and never read from GGUF.
const POST_NORM_EPS: f32 = 1e-8;

/// Default `attention.sliding_window_pattern` when the GGUF omits the key
/// (llama.cpp `load_swa_pattern(ml, 4)`, dense-last).
const DEFAULT_SWA_PATTERN: usize = 4;

/// The reserved layer id the READOUT overlay table mounts under (i1378
/// T1-pre): a real muse layer index never collides (n_layer = 52), and
/// `usize::MAX` cannot be a valid layer index.
pub const READOUT_OVERLAY_LAYER: usize = usize::MAX;

/// The opponent-parity matvec posture: llama.cpp's CPU mul_mat quantizes
/// the f32 activations to Q8_0 (per 32-block d + i8) before every
/// quantized-weight dot, so its matvec is integer-block-exact against the
/// ACTIVATION QUANT, not exact-f32. The parity gate replays that posture
/// when this is set; the exact posture stays the default.
static LLAMA_ACT_QUANT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_llama_act_quant(on: bool) {
    LLAMA_ACT_QUANT.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn llama_act_quant() -> bool {
    LLAMA_ACT_QUANT.load(std::sync::atomic::Ordering::Relaxed)
}

/// llama.cpp caches K/V in F16 by default (`-ctk/-ctv f16`): the stored
/// row is the f16-rounded value. The parity posture rounds on store.
#[inline]
fn f16_round(v: f32) -> f32 {
    f32::from(half::f16::from_f32(v))
}

/// Muse Glimmer's RoPE is `LLAMA_ROPE_TYPE_NORM` (llama-model.cpp
/// llama_model_rope_type: MUSE_GLIMMER sits in the NORMAL group — "pairs
/// of consecutive head values"): dims (2i, 2i+1) rotate by angle
/// pos·freq[i]. This is the INTERLEAVED pairing, NOT the gemma/NEOX
/// rotate-half the shared `apply_partial_rope` implements (the mismatch
/// was the Issue 1365 T2 parity bug: pos-0 cos 0.99999, monotone decay to
/// 0.995 by pos 16 — the rotate-half corruption at every pos > 0).
pub fn apply_interleaved_rope(buf: &mut [f32], pos: usize, head_dim: usize, freq_table: &[f32]) {
    let n_heads = buf.len() / head_dim;
    let half = head_dim / 2;
    debug_assert!(freq_table.len() >= half);
    let pos_f = pos as f32;
    let mut cs = vec![0.0f32; half * 2];
    for i in 0..half {
        let (sin_a, cos_a) = (pos_f * freq_table[i]).sin_cos();
        cs[i] = cos_a;
        cs[half + i] = sin_a;
    }
    for h in 0..n_heads {
        let off = h * head_dim;
        for i in 0..half {
            let x0 = buf[off + 2 * i];
            let x1 = buf[off + 2 * i + 1];
            let c = cs[i];
            let sn = cs[half + i];
            buf[off + 2 * i] = x0 * c - x1 * sn;
            buf[off + 2 * i + 1] = x0 * sn + x1 * c;
        }
    }
}

/// Quantize one 32-wide slice the way `ggml_quantize_q8_0` does
/// (d = amax/127, nearest-int, clamp). Returns (d, 32 i8 values written
/// into `out8`).
#[inline]
fn q8_quant_block(x: &[f32], out8: &mut [i8]) -> f32 {
    let amax = x.iter().fold(0.0f32, |a, v| a.max(v.abs()));
    let d = amax / 127.0;
    if d == 0.0 {
        for o in out8.iter_mut() {
            *o = 0;
        }
        return 0.0;
    }
    let inv = 127.0 / amax;
    for (o, v) in out8.iter_mut().zip(x) {
        let q = (v * inv).round();
        *o = q.clamp(-127.0, 127.0) as i8;
    }
    d
}

/// The Q8_0-weight block dot against a q8-quantized activation block:
/// `d_w * d_x * sum(w8 * x8)` (ggml_vec_dot_q8_0_q8_0 per-block form,
/// f32 accumulation per block in ascending order).
#[inline]
fn q8_dot_block(wq: &[i8], dq: f32, xq: &[i8], dx: f32) -> f32 {
    let mut sumi = 0i32;
    for i in 0..32 {
        sumi += wq[i] as i32 * xq[i] as i32;
    }
    dq * dx * sumi as f32
}

/// One q8_K 256-wide superblock: the activation quantization ggml's CPU
/// mul_mat actually uses for Q4_K weights (`quantize_row_q8_K`: ONE scale
/// `d = amax/127` per 256 elements, `roundf(x·127/amax)` into i8, per-32
/// `bsums` for the dmin correction) — NOT the per-32 q8_0 grid an earlier
/// revision of this latch emulated (the i1381 T3 root cause: the finer
/// grid made our parity dot quieter than the opponent's real arithmetic,
/// a systematic ~1e-3 nats/row drift that crossed 11 near-ties at 1.5).
struct Q8kActivation {
    x8: Vec<i8>,
    d: Vec<f32>,
    bsums: Vec<i32>,
}

fn q8k_quantize(x: &[f32]) -> Q8kActivation {
    let nb = x.len() / 256;
    let mut x8 = vec![0i8; x.len()];
    let mut d = vec![0.0f32; nb];
    let mut bsums = vec![0i32; nb * 8];
    for b in 0..nb {
        let xb = &x[b * 256..(b + 1) * 256];
        let amax = xb.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        let scale = amax / 127.0;
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        d[b] = scale;
        for j in 0..8 {
            let mut s = 0i32;
            for k in 0..32 {
                let q = (xb[j * 32 + k] * id).round() as i8;
                x8[b * 256 + j * 32 + k] = q;
                s += q as i32;
            }
            bsums[b * 8 + j] = s;
        }
    }
    Q8kActivation { x8, d, bsums }
}

/// The Q4_K-weight row dot against a q8_K-quantized activation row —
/// ggml_vec_dot_q4_K_q8_K's integer/f32 fold: per 256 block, sub-block
/// dots accumulate into i32 `isum` under their integer scales and the min
/// side into `isum_m` under `m·bsums`, then ONE f32 term
/// `d4·d8·isum − dmin4·d8·isum_m` per block. Noise-class faithful (the
/// quantization grid matches ggml; the f32 fold order follows the generic
/// reference — the NEON kernels reorder floating ops, disclosed).
fn q4k_dot_row_q8k(blocks: &[BlockQ4K], a: &Q8kActivation) -> f32 {
    let mut sumf = 0.0f32;
    for (b, block) in blocks.iter().enumerate() {
        let d = f32::from(half::f16::from_bits(block.d));
        let dmin = f32::from(half::f16::from_bits(block.dmin));
        let d8 = a.d[b];
        let qs = &block.qs;
        let scales = &block.scales;
        let mut isum = 0i32;
        let mut isum_m = 0i32;
        for pair in 0..4 {
            let (sc, m) = get_scale_min_k4_pub(pair * 2, scales);
            let (sc1, m1) = get_scale_min_k4_pub(pair * 2 + 1, scales);
            let qs_base = pair * 32;
            let x_base = b * 256 + pair * 64;
            let mut sumi1 = 0i32;
            let mut sumi2 = 0i32;
            for l in 0..32 {
                sumi1 += (qs[qs_base + l] & 0x0F) as i32 * a.x8[x_base + l] as i32;
                sumi2 += (qs[qs_base + l] >> 4) as i32 * a.x8[x_base + 32 + l] as i32;
            }
            isum += sc as i32 * sumi1 + sc1 as i32 * sumi2;
            isum_m += m as i32 * a.bsums[b * 8 + pair * 2]
                + m1 as i32 * a.bsums[b * 8 + pair * 2 + 1];
        }
        sumf += d * d8 * isum as f32 - dmin * d8 * isum_m as f32;
    }
    sumf
}

/// `crate::quant::q4k::get_scale_min_k4` re-exported shape (the module fn
/// is pub; wrap to keep this call site terse).
fn get_scale_min_k4_pub(j: usize, scales: &[u8; crate::quant::q4k::K_SCALE_SIZE]) -> (u8, u8) {
    crate::quant::q4k::get_scale_min_k4(j, scales)
}

/// A projection weight kept in its GGUF block form; every use dequantizes
/// on the fly. `rows` is the output width, `cols` the input width; the
/// block run for output row `r` is `blocks[r * blocks_per_row ..]`.
#[derive(Clone)]
pub enum QuantMat {
    F32 {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
    Q8 {
        rows: usize,
        cols: usize,
        blocks: Vec<BlockQ8_0>,
    },
    Q4K {
        rows: usize,
        cols: usize,
        blocks: Vec<BlockQ4K>,
    },
    /// Loyal Puli ternary (Issue 1365 T3): 29 B per 128 weights; the
    /// `.ref`/`.d` aux tensors ride the layer's [`PuliAux`], never here.
    PuliT1 {
        rows: usize,
        cols: usize,
        blocks: Vec<BlockPuliT1>,
    },
    /// ggml `Q4_1`: 20 B per 32 weights (f16 d, f16 m, 16 nibble bytes).
    /// The PULI file's head / embedding / k_proj / v_proj class.
    Q41 {
        rows: usize,
        cols: usize,
        blocks: Vec<BlockQ4_1>,
    },
}

/// ggml `Q4_1` block — 20 bytes per 32 weights: f16 scale `d`, f16 offset
/// `m`, 16 nibble bytes (low nibble = weight `j`, high = weight `j + 16`);
/// value = `d·q + m` over q ∈ 0..16 (ggml reference `block_q4_1`).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BlockQ4_1 {
    /// f16 scale (bit pattern, little-endian in the file).
    pub d: u16,
    /// f16 offset (bit pattern, little-endian in the file).
    pub m: u16,
    /// 16 B packed nibbles.
    pub qs: [u8; 16],
}
const _: () = assert!(std::mem::size_of::<BlockQ4_1>() == 20);

impl QuantMat {
    pub fn rows(&self) -> usize {
        match self {
            QuantMat::F32 { rows, .. } => *rows,
            QuantMat::Q8 { rows, .. } => *rows,
            QuantMat::Q4K { rows, .. } => *rows,
            QuantMat::PuliT1 { rows, .. } => *rows,
            QuantMat::Q41 { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            QuantMat::F32 { cols, .. } => *cols,
            QuantMat::Q8 { cols, .. } => *cols,
            QuantMat::Q4K { cols, .. } => *cols,
            QuantMat::PuliT1 { cols, .. } => *cols,
            QuantMat::Q41 { cols, .. } => *cols,
        }
    }

    /// Diagnostic tag (the variant name) for typed refusals / logs.
    pub fn kind(&self) -> &'static str {
        match self {
            QuantMat::F32 { .. } => "F32",
            QuantMat::Q8 { .. } => "Q8_0",
            QuantMat::Q4K { .. } => "Q4_K",
            QuantMat::PuliT1 { .. } => "PuliT1",
            QuantMat::Q41 { .. } => "Q4_1",
        }
    }

    /// The raw block-container length (diagnostics; block SIZE is
    /// variant-specific — Q8_0/Q4_K/Q4_1 32 weights, PuliT1 128).
    pub fn blocks_len(&self) -> usize {
        match self {
            QuantMat::F32 { data, .. } => data.len(),
            QuantMat::Q8 { blocks, .. } => blocks.len(),
            QuantMat::Q4K { blocks, .. } => blocks.len(),
            QuantMat::PuliT1 { blocks, .. } => blocks.len(),
            QuantMat::Q41 { blocks, .. } => blocks.len(),
        }
    }

    /// `out = self @ x` — one dot product per output row, fully inside one
    /// task (disjoint writes, no cross-thread reduction), so the result is
    /// deterministic at any rayon thread count.
    pub fn matvec_into(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols(), "matvec input width");
        debug_assert_eq!(out.len(), self.rows(), "matvec output width");
        match self {
            QuantMat::F32 { rows, cols, data } => {
                matmul_parallel(out, data, x, *rows, *cols);
            }
            QuantMat::Q8 { rows, blocks, .. } => {
                let bpr = x.len() / 32;
                debug_assert_eq!(blocks.len(), rows * bpr, "q8_0 block count");
                if llama_act_quant() {
                    // opponent posture: quantize the activation row once,
                    // then integer block dots (the same q8 blocks every row
                    // pairs against — quantize outside the row loop).
                    let mut x8 = vec![0i8; x.len()];
                    let mut dx = vec![0.0f32; bpr];
                    for (b, xb) in x.chunks(32).enumerate() {
                        dx[b] = q8_quant_block(xb, &mut x8[b * 32..(b + 1) * 32]);
                    }
                    use rayon::prelude::*;
                    out.par_iter_mut().enumerate().for_each(|(r, o)| {
                        let row = &blocks[r * bpr..(r + 1) * bpr];
                        let mut acc = 0.0f32;
                        for (b, block) in row.iter().enumerate() {
                            let d = f32::from(half::f16::from_bits(block.d));
                            acc += q8_dot_block(&block.qs, d, &x8[b * 32..(b + 1) * 32], dx[b]);
                        }
                        *o = acc;
                    });
                    return;
                }
                use rayon::prelude::*;
                out.par_iter_mut().enumerate().for_each(|(r, o)| {
                    *o = gemv_q8_0_row(&blocks[r * bpr..(r + 1) * bpr], x);
                });
            }
            QuantMat::Q4K { rows, blocks, .. } => {
                let bpr = x.len() / 256;
                debug_assert_eq!(blocks.len(), rows * bpr, "q4_k block count");
                if llama_act_quant() {
                    // opponent posture: q8_K activation quant (per-256 grid +
                    // bsums), quantized once outside the row loop
                    let a = q8k_quantize(x);
                    use rayon::prelude::*;
                    out.par_iter_mut().enumerate().for_each(|(r, o)| {
                        *o = q4k_dot_row_q8k(&blocks[r * bpr..(r + 1) * bpr], &a);
                    });
                    return;
                }
                use rayon::prelude::*;
                out.par_iter_mut().enumerate().for_each(|(r, o)| {
                    *o = gemv_q4_k_row(&blocks[r * bpr..(r + 1) * bpr], x);
                });
            }
            QuantMat::PuliT1 { rows, blocks, .. } => {
                let bpr = x.len() / crate::quant::puli_t1::PULI_T1_BLOCK_SIZE;
                debug_assert_eq!(blocks.len(), rows * bpr, "puli_t1 block count");
                use rayon::prelude::*;
                out.par_iter_mut().enumerate().for_each(|(r, o)| {
                    let row = &blocks[r * bpr..(r + 1) * bpr];
                    let mut acc = 0.0f32;
                    for (b, block) in row.iter().enumerate() {
                        let d = crate::quant::puli_t1::puli_t1_log_scale(block.s);
                        let xchunk = &x[b * 128..(b + 1) * 128];
                        // Dequant-fused dot: trit·gain·d · x, sequential over
                        // the 128-element group (one f32 accumulator per block
                        // — the group scale rides every element already).
                        let mut s = 0.0f32;
                        for (j, xv) in xchunk.iter().enumerate() {
                            let trit = crate::quant::puli_t1::puli_t1_element_trit(block, j) as f32;
                            let gain = crate::quant::puli_t1::GAIN_LUT
                                [crate::quant::puli_t1::puli_t1_element_gain(block, j)];
                            s += trit * gain * d * xv;
                        }
                        acc += s;
                    }
                    *o = acc;
                });
            }
            QuantMat::Q41 { rows, blocks, .. } => {
                let bpr = x.len() / 32;
                debug_assert_eq!(blocks.len(), rows * bpr, "q4_1 block count");
                use rayon::prelude::*;
                out.par_iter_mut().enumerate().for_each(|(r, o)| {
                    let row = &blocks[r * bpr..(r + 1) * bpr];
                    let mut acc = 0.0f32;
                    for (b, block) in row.iter().enumerate() {
                        let d = f32::from(half::f16::from_bits(block.d));
                        let m = f32::from(half::f16::from_bits(block.m));
                        let xchunk = &x[b * 32..(b + 1) * 32];
                        let mut s = 0.0f32;
                        let mut sm = 0.0f32;
                        for (j, &q) in block.qs.iter().enumerate() {
                            let xv0 = xchunk[j];
                            let xv1 = xchunk[j + 16];
                            s += f32::from(q & 0x0F) * xv0 + f32::from(q >> 4) * xv1;
                            sm += xv0 + xv1;
                        }
                        acc += d * s + m * sm;
                    }
                    *o = acc;
                });
            }
        }
    }

    /// Dequantize output row `r` into `scratch` (grown once by the caller's
    /// buffer). Used for the embedding row read.
    fn row<'b>(&'b self, r: usize, scratch: &'b mut Vec<f32>) -> &'b [f32] {
        let (rows, cols) = (self.rows(), self.cols());
        debug_assert!(r < rows);
        match self {
            QuantMat::F32 { data, .. } => &data[r * cols..(r + 1) * cols],
            QuantMat::Q8 { blocks, .. } => {
                let bpr = cols / 32;
                if scratch.len() < cols {
                    scratch.resize(cols, 0.0);
                }
                // Dequantize EXACTLY cols (the scratch may be a larger
                // reused buffer — e.g. ctx.hidden sized n_ff).
                crate::quant::q8kv::dequantize_row_q8_0(
                    &blocks[r * bpr..(r + 1) * bpr],
                    &mut scratch[..cols],
                );
                &scratch[..cols]
            }
            QuantMat::Q4K { blocks, .. } => {
                let bpr = cols / 256;
                if scratch.len() < cols {
                    scratch.resize(cols, 0.0);
                }
                crate::quant::q4k::dequantize_row_q4_k(
                    &blocks[r * bpr..(r + 1) * bpr],
                    &mut scratch[..cols],
                );
                &scratch[..cols]
            }
            QuantMat::PuliT1 { blocks, .. } => {
                let bpr = cols / crate::quant::puli_t1::PULI_T1_BLOCK_SIZE;
                if scratch.len() < cols {
                    scratch.resize(cols, 0.0);
                }
                dequantize_row_puli_t1(&blocks[r * bpr..(r + 1) * bpr], &mut scratch[..cols]);
                &scratch[..cols]
            }
            QuantMat::Q41 { blocks, .. } => {
                let bpr = cols / 32;
                if scratch.len() < cols {
                    scratch.resize(cols, 0.0);
                }
                let out = &mut scratch[..cols];
                for (b, block) in blocks[r * bpr..(r + 1) * bpr].iter().enumerate() {
                    let d = f32::from(half::f16::from_bits(block.d));
                    let m = f32::from(half::f16::from_bits(block.m));
                    let base = b * 32;
                    for (j, &q) in block.qs.iter().enumerate() {
                        out[base + j] = d * f32::from(q & 0x0F) + m;
                        out[base + j + 16] = d * f32::from(q >> 4) + m;
                    }
                }
                &scratch[..cols]
            }
        }
    }
}

/// PULI_T1 posture aux for ONE weight matrix: the per-input-channel sign
/// `.d` (F16 aux tensor, len = cols = K) and the optional per-output-row
/// `.ref` scale (len = rows; only the ternary PULI_T1 matrices carry one —
/// fork `docs/puli.md` + `muse-glimmer.cpp` `load_arch_tensors`). Empty
/// vecs are the plain-posture default (no aux, no transform).
#[derive(Clone, Default)]
pub struct PuliAux {
    /// Per-input-channel sign vector (len = K); empty when absent.
    pub d: Vec<f32>,
    /// Per-output-row reference scale (len = rows); empty when absent.
    pub ref_: Vec<f32>,
}

/// Per-layer aux set, keyed by the matrix the forward consumes. Field
/// names mirror the layer's QuantMat fields; every entry absent in the
/// plain (Q4_K_M) posture.
#[derive(Clone, Default)]
pub struct LayerPuli {
    pub wq: PuliAux,
    pub wk: PuliAux,
    pub wv: PuliAux,
    pub wo: PuliAux,
    pub gate: PuliAux,
    pub ffn_gate: PuliAux,
    pub ffn_up: PuliAux,
    pub ffn_down: PuliAux,
}

/// Model-level PULI_T1 posture: the shared normalized Hadamard matrix
/// (F16 in the GGUF → f32 here, row-major 512×512), the embedding and
/// output `.d` signs. Present iff `puli.hadamard` exists in the file;
/// `None` = the plain posture, byte-identical behavior (G3).
#[derive(Clone)]
pub struct PuliWeights {
    /// Row-major 512×512, f32 expanded from the file's F16.
    pub hadamard: Vec<f32>,
    pub tok_embd_d: Vec<f32>,
    pub output: PuliAux,
}

/// The Hadamard chunk width — the fork pins `HADAMARD_SIZE 512` and every
/// weight K in the wild file is a multiple of 512 (6656, 4096, 19968); the
/// loader refuses anything else loud.
pub const PULI_HADAMARD_N: usize = 512;

/// `z = H @ x` per 512-chunk, `z` disjoint from `x`. Sequential f32 fold
/// per output element (Issue 940 order pinning; the parity contract is
/// cosine-class but the fold order stays pinned for determinism).
pub fn hadamard_apply(h: &[f32], x: &[f32], z: &mut [f32]) {
    debug_assert_eq!(h.len(), PULI_HADAMARD_N * PULI_HADAMARD_N);
    debug_assert_eq!(z.len(), x.len());
    debug_assert!(x.len().is_multiple_of(PULI_HADAMARD_N));
    let n_chunks = x.len() / PULI_HADAMARD_N;
    for c in 0..n_chunks {
        let xc = &x[c * PULI_HADAMARD_N..(c + 1) * PULI_HADAMARD_N];
        let zc = &mut z[c * PULI_HADAMARD_N..(c + 1) * PULI_HADAMARD_N];
        for (i, zi) in zc.iter_mut().enumerate() {
            let row = &h[i * PULI_HADAMARD_N..(i + 1) * PULI_HADAMARD_N];
            let mut acc = 0.0f32;
            for (hh, xv) in row.iter().zip(xc.iter()) {
                acc += hh * xv;
            }
            *zi = acc;
        }
    }
}

/// In-place variant via a stack chunk (`x` and the H output alias, so each
/// 512-chunk stages through fixed scratch — zero allocation).
pub fn hadamard_in_place(x: &mut [f32], h: &[f32]) {
    debug_assert_eq!(h.len(), PULI_HADAMARD_N * PULI_HADAMARD_N);
    debug_assert!(x.len().is_multiple_of(PULI_HADAMARD_N));
    let mut chunk = [0f32; PULI_HADAMARD_N];
    let n_chunks = x.len() / PULI_HADAMARD_N;
    for c in 0..n_chunks {
        let xc = &mut x[c * PULI_HADAMARD_N..(c + 1) * PULI_HADAMARD_N];
        chunk.copy_from_slice(xc);
        for (i, xi) in xc.iter_mut().enumerate() {
            let row = &h[i * PULI_HADAMARD_N..(i + 1) * PULI_HADAMARD_N];
            let mut acc = 0.0f32;
            for (hh, xv) in row.iter().zip(chunk.iter()) {
                acc += hh * xv;
            }
            *xi = acc;
        }
    }
}

/// The per-matrix PULI matvec: `out = ref ⊙ (mat @ (H @ (d ⊙ x)))` —
/// the fork's `puli_mm` (`puli_act` then `build_lora_mm` then the ref
/// scale). `z` is the caller's scratch (len ≥ x.len()); the ref scale is
/// skipped when the aux carries none (Q4_1/Q8_0 matrices).
pub fn puli_matvec_into(
    mat: &QuantMat,
    aux: &PuliAux,
    hadamard: &[f32],
    x: &[f32],
    z: &mut [f32],
    out: &mut [f32],
) {
    debug_assert_eq!(aux.d.len(), x.len(), "puli .d width vs input");
    let k = x.len();
    {
        let zd = &mut z[..k];
        for (i, zi) in zd.iter_mut().enumerate() {
            *zi = x[i] * aux.d[i];
        }
    }
    hadamard_in_place(&mut z[..k], hadamard);
    mat.matvec_into(&z[..k], out);
    if !aux.ref_.is_empty() {
        debug_assert_eq!(aux.ref_.len(), out.len(), "puli .ref height vs output");
        for (o, r) in out.iter_mut().zip(&aux.ref_) {
            *o *= r;
        }
    }
}

/// Per-layer weights. Norm vectors are f32 (tiny); the projections + the
/// attention gate stay blocked.
pub struct MuseGlimmerLayerWeights {
    pub attn_norm: Vec<f32>,
    pub attn_post_norm: Vec<f32>,
    pub attn_q_norm: Vec<f32>, // [head_dim]
    pub attn_k_norm: Vec<f32>, // [head_dim]
    pub ffn_norm: Vec<f32>,
    pub ffn_post_norm: Vec<f32>,
    pub attn_wq: QuantMat,   // [n_head*head_dim, n_embd]
    pub attn_wk: QuantMat,   // [n_kv_head*head_dim, n_embd]
    pub attn_wv: QuantMat,   // [n_kv_head*head_dim, n_embd]
    pub attn_wo: QuantMat,   // [n_embd, n_head*head_dim]
    pub attn_gate: QuantMat, // [n_head*head_dim, n_embd]
    pub ffn_gate: QuantMat,  // [n_ff, n_embd]
    pub ffn_up: QuantMat,    // [n_ff, n_embd]
    pub ffn_down: QuantMat,  // [n_embd, n_ff]
    pub is_swa: bool,
    /// PULI_T1 posture aux (all-empty in the plain posture).
    pub puli: LayerPuli,
}

pub struct MuseGlimmerTransformerWeights {
    pub tok_embd: QuantMat, // [vocab, n_embd]
    pub output_norm: Vec<f32>,
    pub output: QuantMat, // [vocab, n_embd]
    pub layers: Vec<MuseGlimmerLayerWeights>,
    /// Present iff the file carries `puli.hadamard` (the PULI_T1 posture).
    pub puli: Option<PuliWeights>,
}

#[derive(Debug, Clone)]
pub struct MuseGlimmerParams {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub vocab_size: usize,
    pub sliding_window: usize,
    pub swa_pattern: usize,
    pub rms_eps: f32,
    pub logit_scale: f32,
    pub softcap: f32,
    pub rope_theta_swa: f32,
}

impl MuseGlimmerParams {
    /// llama.cpp `set_swa_pattern(n, dense_first=false)`:
    /// `is_swa_impl[il] = il % n < n - 1` — the pattern's LAST slot is the
    /// full-attention layer. And `rope_pattern = is_swa_impl`: RoPE rides
    /// exactly the SWA layers.
    pub fn is_swa(&self, il: usize) -> bool {
        il % self.swa_pattern < self.swa_pattern - 1
    }

    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_head * self.head_dim
    }
}

/// Caller-owned scratch (rope table + attention score window + the SWA ring
/// gather buffers). Construct once with the model's `max_positions` and
/// reuse across decode steps — zero steady-state allocation.
pub struct MuseGlimmerScratch {
    pub rope_freq: RopeFreqTable,
    /// Per-head attention score scratch for `attention_heads_parallel`.
    pub window_scores: Vec<f32>,
    pub ring_gather_k: Vec<f32>,
    pub ring_gather_v: Vec<f32>,
    /// PULI_T1 input-transform scratch (len = max K = n_ff); inert in the
    /// plain posture.
    pub puli_z: Vec<f32>,
    /// Read-only per-layer drift capture (i1378 T0(a)): when `Some`, the
    /// post-layer residual stream (`ctx.x` after the layer's residual add)
    /// is copied here per layer — `cap[il]` must be pre-sized `[n_embd]`.
    /// `None` keeps the forward byte-identical (the copy observes, never
    /// writes the stream).
    pub drift_capture: Option<Vec<Vec<f32>>>,
    /// The mounted overlay tables (i1378 T1-pre): `overlay_down` folds
    /// additively after each layer's `ffn_down` matvec; `overlay_readout`
    /// folds after the final `output` (lm_head) matvec. `None` keeps the
    /// forward byte-identical (the i1189 overlay-at-dequant law — the
    /// packed base never moves).
    pub overlay_down: Option<WriteOverlays>,
    pub overlay_readout: Option<WriteOverlays>,
    /// Fold scratch, the mounted `max_rank` wide (the caller sizes it once
    /// at mount; the G4 discipline — zero allocation in the hot path).
    pub overlay_rank_scratch: Vec<f32>,
}

impl MuseGlimmerScratch {
    pub fn new(params: &MuseGlimmerParams, max_positions: usize) -> Self {
        Self {
            rope_freq: RopeFreqTable::new(params.rope_theta_swa, params.head_dim),
            window_scores: vec![0.0; params.n_head * max_positions.max(1)],
            ring_gather_k: Vec::new(),
            ring_gather_v: Vec::new(),
            puli_z: vec![0.0; params.n_ff.max(params.n_embd)],
            drift_capture: None,
            overlay_down: None,
            overlay_readout: None,
            overlay_rank_scratch: Vec::new(),
        }
    }
}

/// Single-token decode forward. `pos` is the absolute position of `token`
/// in the sequence; the KV cache must already hold rows for positions
/// `0..pos` on every layer. Returns the final logits slice.
#[allow(clippy::too_many_arguments)]
pub fn forward_muse_glimmer<'a>(
    ctx: &'a mut ForwardContext,
    weights: &MuseGlimmerTransformerWeights,
    params: &MuseGlimmerParams,
    cache: &mut MultiLayerKVCache,
    scratch: &mut MuseGlimmerScratch,
    token: usize,
    pos: usize,
) -> &'a mut [f32] {
    let n = params.n_embd;
    let q_dim = params.q_dim();
    let kvd = params.kv_dim();
    let n_head = params.n_head;
    let n_kv = params.n_kv_head;
    let hd = params.head_dim;
    let n_ff = params.n_ff;

    // 1. Embedding row (GGUF [vocab, n_embd] row-major) + UNWEIGHTED RMS
    //    norm — no sqrt(n_embd) scaling (muse is not the gemma convention;
    //    llama.cpp `build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1)`).
    //    PULI posture: the embedding rows are stored as (E·H)·d — H FIRST,
    //    then the sign multiply (the fork's embedding path order, the
    //    OPPOSITE of the weight-matrix `puli_act` d-then-H order).
    {
        let emb_row = weights.tok_embd.row(token, &mut ctx.hidden);
        let x = &mut ctx.x[..n];
        x.copy_from_slice(&emb_row[..n]);
        if let Some(puli) = &weights.puli {
            debug_assert_eq!(puli.tok_embd_d.len(), n, "tok_embd .d width");
            let z = &mut scratch.puli_z[..n];
            hadamard_apply(&puli.hadamard, x, z);
            for (xi, (zi, di)) in x.iter_mut().zip(z.iter().zip(&puli.tok_embd_d)) {
                *xi = zi * di;
            }
        }
        rms_normalize_unweighted(x, params.rms_eps);
    }

    let kq_scale = 1.0 / (hd as f32).sqrt();

    for (il, layer) in weights.layers.iter().enumerate() {
        // inpSA = inpL (the attention block's residual).
        ctx.xr[..n].copy_from_slice(&ctx.x[..n]);

        // a. Pre-attention norm (gamma, eps = f_norm_rms_eps).
        rmsnorm_gamma_llama(&mut ctx.x[..n], &layer.attn_norm, params.rms_eps);

        // attn_inp — saved for the output gate; lives in ctx.gate[..n] (the
        // FFN reuses gate only after the attention block closes).
        ctx.gate[..n].copy_from_slice(&ctx.x[..n]);

        // b. QKV projections (PULI posture: each matrix transforms its own
        //    copy of the input — the per-matrix `.d` signs differ).
        let x_in = &ctx.x[..n];
        if let Some(puli) = &weights.puli {
            let had = &puli.hadamard;
            let z = &mut scratch.puli_z[..n];
            puli_matvec_into(
                &layer.attn_wq,
                &layer.puli.wq,
                had,
                x_in,
                z,
                &mut ctx.q[..q_dim],
            );
            puli_matvec_into(
                &layer.attn_wk,
                &layer.puli.wk,
                had,
                x_in,
                z,
                &mut ctx.k[..kvd],
            );
            puli_matvec_into(
                &layer.attn_wv,
                &layer.puli.wv,
                had,
                x_in,
                z,
                &mut ctx.v[..kvd],
            );
        } else {
            layer.attn_wq.matvec_into(x_in, &mut ctx.q[..q_dim]);
            layer.attn_wk.matvec_into(x_in, &mut ctx.k[..kvd]);
            layer.attn_wv.matvec_into(x_in, &mut ctx.v[..kvd]);
        }
        // NOTE: no V pre-norm here (that is the gemma-4 Issue-397 shape;
        // the muse graph stores raw V).

        // c. QK-norm per head (eps = f_norm_rms_eps, gammas from GGUF).
        for h in 0..n_head {
            let off = h * hd;
            rmsnorm_gamma_llama(
                &mut ctx.q[off..off + hd],
                &layer.attn_q_norm,
                params.rms_eps,
            );
        }
        for h in 0..n_kv {
            let off = h * hd;
            rmsnorm_gamma_llama(
                &mut ctx.k[off..off + hd],
                &layer.attn_k_norm,
                params.rms_eps,
            );
        }

        // d. RoPE — SWA layers only (has_rope == is_swa); full rotation
        //    (n_rot == head_dim); full-attention layers carry none.
        if layer.is_swa {
            apply_interleaved_rope(&mut ctx.q[..q_dim], pos, hd, scratch.rope_freq.as_slice());
            apply_interleaved_rope(&mut ctx.k[..kvd], pos, hd, scratch.rope_freq.as_slice());
        }

        // e. Cache store + window slice (plain-modulo ring for SWA layers,
        //    bounded linear store for full layers).
        let sw_cache = cache.sliding_capacity[il];
        let layer_cache = &mut cache.layers[il];
        let (t_start, t_n_eff) = if sw_cache > 0 {
            let ring_off = (pos % sw_cache) * kvd;
            debug_assert!(
                ring_off + kvd <= layer_cache.key.len(),
                "swa layer {il}: ring write overflows the 1x buffer"
            );
            if llama_act_quant() {
                for (dst, src) in layer_cache.key[ring_off..ring_off + kvd]
                    .iter_mut()
                    .zip(&ctx.k[..kvd])
                {
                    *dst = f16_round(*src);
                }
                for (dst, src) in layer_cache.value[ring_off..ring_off + kvd]
                    .iter_mut()
                    .zip(&ctx.v[..kvd])
                {
                    *dst = f16_round(*src);
                }
            } else {
                layer_cache.key[ring_off..ring_off + kvd].copy_from_slice(&ctx.k[..kvd]);
                layer_cache.value[ring_off..ring_off + kvd].copy_from_slice(&ctx.v[..kvd]);
            }
            let mut start = pos.saturating_sub(params.sliding_window.saturating_sub(1));
            let mut len = pos - start + 1;
            if len > sw_cache {
                start = pos + 1 - sw_cache;
                len = sw_cache;
            }
            (start, len)
        } else {
            debug_assert!(
                (pos + 1) * kvd <= layer_cache.key.len(),
                "full layer {il}: position {pos} exceeds the bounded cache"
            );
            let off = pos * kvd;
            if llama_act_quant() {
                for (dst, src) in layer_cache.key[off..off + kvd]
                    .iter_mut()
                    .zip(&ctx.k[..kvd])
                {
                    *dst = f16_round(*src);
                }
                for (dst, src) in layer_cache.value[off..off + kvd]
                    .iter_mut()
                    .zip(&ctx.v[..kvd])
                {
                    *dst = f16_round(*src);
                }
            } else {
                layer_cache.key[off..off + kvd].copy_from_slice(&ctx.k[..kvd]);
                layer_cache.value[off..off + kvd].copy_from_slice(&ctx.v[..kvd]);
            }
            (0, pos + 1)
        };

        let (k_window, v_window): (&[f32], &[f32]) = if sw_cache > 0 {
            let rs = t_start % sw_cache;
            let re = pos % sw_cache;
            if rs <= re {
                (
                    &layer_cache.key[rs * kvd..(re + 1) * kvd],
                    &layer_cache.value[rs * kvd..(re + 1) * kvd],
                )
            } else {
                let head_len = (sw_cache - rs) * kvd;
                let tail_len = (re + 1) * kvd;
                let total = head_len + tail_len;
                debug_assert_eq!(total, t_n_eff * kvd);
                if scratch.ring_gather_k.len() < total {
                    scratch.ring_gather_k.resize(total, 0.0);
                }
                if scratch.ring_gather_v.len() < total {
                    scratch.ring_gather_v.resize(total, 0.0);
                }
                scratch.ring_gather_k[..head_len]
                    .copy_from_slice(&layer_cache.key[rs * kvd..rs * kvd + head_len]);
                scratch.ring_gather_k[head_len..total]
                    .copy_from_slice(&layer_cache.key[..tail_len]);
                scratch.ring_gather_v[..head_len]
                    .copy_from_slice(&layer_cache.value[rs * kvd..rs * kvd + head_len]);
                scratch.ring_gather_v[head_len..total]
                    .copy_from_slice(&layer_cache.value[..tail_len]);
                (
                    &scratch.ring_gather_k[..total],
                    &scratch.ring_gather_v[..total],
                )
            }
        } else {
            (
                &layer_cache.key[t_start * kvd..],
                &layer_cache.value[t_start * kvd..],
            )
        };

        // f. Attention — kq_scale = 1/sqrt(head_dim), NO softcap, GQA.
        ctx.attn_out[..q_dim].fill(0.0);
        let scores_cap = scratch.window_scores.len() / n_head;
        unsafe {
            attention_heads_parallel(
                &ctx.q,
                k_window,
                v_window,
                &mut ctx.attn_out,
                &mut scratch.window_scores,
                n_head,
                n_kv,
                kvd,
                hd,
                t_n_eff,
                kq_scale,
                0.0,
                scores_cap,
            );
        }

        // g. Sigmoid output gate: gate = sigmoid(attn_gate @ attn_inp);
        //    attn_out *= gate; x = wo @ gated. (ctx.up is free until the
        //    FFN block — it is the gate scratch here.)
        if let Some(puli) = &weights.puli {
            let had = &puli.hadamard;
            puli_matvec_into(
                &layer.attn_gate,
                &layer.puli.gate,
                had,
                &ctx.gate[..n],
                &mut scratch.puli_z[..n],
                &mut ctx.up[..q_dim],
            );
        } else {
            layer
                .attn_gate
                .matvec_into(&ctx.gate[..n], &mut ctx.up[..q_dim]);
        }
        for g in ctx.up[..q_dim].iter_mut() {
            *g = sigmoid_f32(*g);
        }
        for (o, g) in ctx.attn_out[..q_dim].iter_mut().zip(&ctx.up[..q_dim]) {
            *o *= *g;
        }
        if let Some(puli) = &weights.puli {
            puli_matvec_into(
                &layer.attn_wo,
                &layer.puli.wo,
                &puli.hadamard,
                &ctx.attn_out[..q_dim],
                &mut scratch.puli_z[..q_dim],
                &mut ctx.x[..n],
            );
        } else {
            layer
                .attn_wo
                .matvec_into(&ctx.attn_out[..q_dim], &mut ctx.x[..n]);
        }

        // h. Post-attention norm (eps 1e-8, BEFORE the residual add).
        rms_normalize_unweighted(&mut ctx.x[..n], POST_NORM_EPS);
        rmsnorm_gamma_llama(&mut ctx.x[..n], &layer.attn_post_norm, POST_NORM_EPS);
        for i in 0..n {
            ctx.x[i] += ctx.xr[i];
        }

        // i. FFN block — residual 2 = ffn_inp.
        ctx.xr2[..n].copy_from_slice(&ctx.x[..n]);
        rmsnorm_gamma_llama(&mut ctx.x[..n], &layer.ffn_norm, params.rms_eps);

        // j. SiLU SwiGLU: down @ (silu(gate) * up).
        let x_in = &ctx.x[..n];
        if let Some(puli) = &weights.puli {
            let had = &puli.hadamard;
            puli_matvec_into(
                &layer.ffn_gate,
                &layer.puli.ffn_gate,
                had,
                x_in,
                &mut scratch.puli_z[..n],
                &mut ctx.gate[..n_ff],
            );
            puli_matvec_into(
                &layer.ffn_up,
                &layer.puli.ffn_up,
                had,
                x_in,
                &mut scratch.puli_z[..n],
                &mut ctx.up[..n_ff],
            );
        } else {
            layer.ffn_gate.matvec_into(x_in, &mut ctx.gate[..n_ff]);
            layer.ffn_up.matvec_into(x_in, &mut ctx.up[..n_ff]);
        }
        {
            // silu(z) = z / (1 + exp(-z)), fused with the up multiply.
            let g = &mut ctx.gate[..n_ff];
            let u = &ctx.up[..n_ff];
            for (gi, ui) in g.iter_mut().zip(u) {
                *gi = *gi * sigmoid_f32(*gi) * *ui;
            }
        }
        if let Some(puli) = &weights.puli {
            puli_matvec_into(
                &layer.ffn_down,
                &layer.puli.ffn_down,
                &puli.hadamard,
                &ctx.gate[..n_ff],
                &mut scratch.puli_z[..n_ff],
                &mut ctx.x[..n],
            );
        } else {
            layer
                .ffn_down
                .matvec_into(&ctx.gate[..n_ff], &mut ctx.x[..n]);
        }
        // i1378 T1-pre / i1189: the mounted overlay pairs fold after the
        // down-projection matvec (overlay-at-dequant; None = byte-identical
        // demote — the packed base never moves).
        if let Some(t) = scratch.overlay_down.as_ref() {
            t.apply(
                il,
                &ctx.gate[..n_ff],
                &mut ctx.x[..n],
                &mut scratch.overlay_rank_scratch,
            );
        }

        // k. Post-FFN norm (eps 1e-8, BEFORE the residual add).
        rms_normalize_unweighted(&mut ctx.x[..n], POST_NORM_EPS);
        rmsnorm_gamma_llama(&mut ctx.x[..n], &layer.ffn_post_norm, POST_NORM_EPS);
        for i in 0..n {
            ctx.x[i] += ctx.xr2[i];
        }
        if let Some(cap) = &mut scratch.drift_capture {
            cap[il].copy_from_slice(&ctx.x[..n]);
        }
    }

    // 3. Final norm (eps = f_norm_rms_eps), lm_head, logit scale, softcap.
    rmsnorm_gamma_llama(&mut ctx.x[..n], &weights.output_norm, params.rms_eps);
    if let Some(puli) = &weights.puli {
        puli_matvec_into(
            &weights.output,
            &puli.output,
            &puli.hadamard,
            &ctx.x[..n],
            &mut scratch.puli_z[..n],
            &mut ctx.logits[..params.vocab_size],
        );
    } else {
        weights
            .output
            .matvec_into(&ctx.x[..n], &mut ctx.logits[..params.vocab_size]);
    }
        // i1378 T1-pre / i1189: the readout overlay pairs fold after the
        // lm_head matvec (the readout half of the fold-site/readout seam;
        // None = byte-identical demote).
        if let Some(t) = scratch.overlay_readout.as_ref() {
            t.apply(
                READOUT_OVERLAY_LAYER,
                &ctx.x[..n],
                &mut ctx.logits[..params.vocab_size],
                &mut scratch.overlay_rank_scratch,
            );
        }
    if params.logit_scale != 1.0 {
        for l in ctx.logits[..params.vocab_size].iter_mut() {
            *l *= params.logit_scale;
        }
    }
    if params.softcap > 0.0 {
        let cap = params.softcap;
        let inv = 1.0 / cap;
        for l in ctx.logits[..params.vocab_size].iter_mut() {
            *l = cap * (*l * inv).tanh();
        }
    }

    &mut ctx.logits[..params.vocab_size]
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `x *= 1 / sqrt(mean(x^2) + eps)` — the unweighted RMS norm (no gamma).
/// ggml's CPU rms_norm accumulates the sum of squares in f64
/// (`ggml_float sum`, ops.cpp rms_norm_f32) and lands the mean/scale in
/// f32; the lane mirrors that accumulation — the f32 fold version drifted
/// cos 0.99999 → 0.995 over 17 positions against llama.cpp (measured,
/// Issue 1365 T2) purely from the accumulator width, amplified through the
/// 52-layer residual stack.
#[inline]
fn rms_normalize_unweighted(x: &mut [f32], eps: f32) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let sum_sq: f64 = x.iter().map(|v| (*v as f64) * (*v as f64)).sum();
    let inv_rms = 1.0 / ((sum_sq / n as f64 + eps as f64).sqrt() as f32);
    for v in x.iter_mut() {
        *v *= inv_rms;
    }
}

/// The gamma norm with ggml-parity f64 sum-of-squares (same posture as
/// [`rms_normalize_unweighted`]; the shared
/// `types::rmsnorm_with_gamma_eps` keeps its Issue-940 f32 fold — this
/// lane's parity contract needs the opponent's accumulator width).
#[inline]
fn rmsnorm_gamma_llama(x: &mut [f32], gamma: &[f32], eps: f32) {
    let n = x.len();
    debug_assert_eq!(n, gamma.len());
    let sum_sq: f64 = x.iter().map(|v| (*v as f64) * (*v as f64)).sum();
    let inv_rms = 1.0 / ((sum_sq / n as f64 + eps as f64).sqrt() as f32);
    for (v, g) in x.iter_mut().zip(gamma) {
        *v *= inv_rms * g;
    }
}

// ── GGUF loading ────────────────────────────────────────────────────────

/// Load a `muse-glimmer` GGUF (Q4_K / Q8_0 / F32 tensor mix) with weights
/// kept BLOCKED. Metadata keys carry the `muse-glimmer.` prefix; defaults
/// follow the llama.cpp loader (`load_swa_pattern(ml, 4)`, rope SWA base
/// falling back to the plain freq base, logit scale 1.0, softcap 0 = off).
pub fn load_muse_glimmer_gguf(
    path: &Path,
) -> Result<(MuseGlimmerParams, MuseGlimmerTransformerWeights)> {
    let gguf = GgufFile::open(path)?;

    let arch = gguf.architecture().unwrap_or("unknown").to_string();
    if arch != "muse-glimmer" {
        bail!("expected muse-glimmer architecture, got '{arch}'");
    }

    let p = |k: &str| format!("muse-glimmer.{k}");
    let n_layer = gguf
        .metadata_u64(&p("block_count"))
        .context("missing muse-glimmer.block_count")? as usize;
    let n_embd = gguf
        .metadata_u64(&p("embedding_length"))
        .context("missing muse-glimmer.embedding_length")? as usize;
    let n_ff = gguf
        .metadata_u64(&p("feed_forward_length"))
        .context("missing muse-glimmer.feed_forward_length")? as usize;
    // No `vocab_size` key in the wild file (llama.cpp derives it from the
    // tokenizer/token_embd): read the token_embd tensor's row count.
    let vocab_size = gguf
        .metadata_u64(&p("vocab_size"))
        .map(|v| v as usize)
        .or_else(|| {
            gguf.tensor_info("token_embd.weight")
                .map(|i| i.shape.last().copied().unwrap_or(0))
        })
        .context("cannot derive vocab_size (no metadata key, no token_embd)")?;
    let n_head = gguf
        .metadata_u64(&p("attention.head_count"))
        .context("missing muse-glimmer.attention.head_count")? as usize;
    let n_kv_head = gguf
        .metadata_u64(&p("attention.head_count_kv"))
        .unwrap_or(n_head as u64) as usize;
    let head_dim = gguf
        .metadata_u64(&p("attention.key_length"))
        .map(|v| v as usize)
        .unwrap_or(n_embd / n_head);
    let sliding_window =
        gguf.metadata_u64(&p("attention.sliding_window"))
            .context("missing muse-glimmer.attention.sliding_window")? as usize;
    // `attention.sliding_window_pattern` ships as a per-layer BOOL ARRAY in
    // the wild file (llama.cpp `get_arr` first, scalar fallback). The array
    // is validated against block_count when present (a wrong length is a
    // loud refusal — a mis-read pattern silently scrambles rope + window).
    let swa_flags: Option<Vec<bool>> = gguf
        .metadata_array(&p("attention.sliding_window_pattern"))
        .map(|arr| {
            arr.iter()
                .map(|v| !matches!(v, GgufValue::Bool(false)))
                .collect()
        });
    let swa_pattern: usize = swa_flags
        .as_ref()
        .and_then(|flags| infer_swa_pattern(flags))
        .or_else(|| {
            gguf.metadata_u64(&p("attention.sliding_window_pattern"))
                .map(|v| v as usize)
        })
        .unwrap_or(DEFAULT_SWA_PATTERN);
    if let Some(flags) = &swa_flags {
        anyhow::ensure!(
            flags.len() == n_layer,
            "attention.sliding_window_pattern: {} flags for {n_layer} layers",
            flags.len()
        );
        for (il, &flag) in flags.iter().enumerate() {
            anyhow::ensure!(
                (il % swa_pattern < swa_pattern - 1) == flag,
                "attention.sliding_window_pattern: the inferred period {swa_pattern} disagrees with the array at layer {il}"
            );
        }
    }
    let rms_eps = gguf
        .metadata_f64(&p("attention.layer_norm_rms_epsilon"))
        .unwrap_or(1e-5) as f32;
    let logit_scale = gguf
        .metadata_f64(&p("logit_scale"))
        .map(|v| v as f32)
        .unwrap_or(1.0);
    let softcap = gguf
        .metadata_f64(&p("final_logit_softcapping"))
        .map(|v| v as f32)
        .unwrap_or(0.0);
    let rope_theta_swa = gguf
        .metadata_f64(&p("rope.freq_base_swa"))
        .or_else(|| gguf.metadata_f64(&p("rope.freq_base")))
        .map(|v| v as f32)
        .unwrap_or(500_000.0);

    let params = MuseGlimmerParams {
        n_layer,
        n_embd,
        n_head,
        n_kv_head,
        head_dim,
        n_ff,
        vocab_size,
        sliding_window,
        swa_pattern,
        rms_eps,
        logit_scale,
        softcap,
        rope_theta_swa,
    };

    // Aux-tensor readers (PULI_T1 posture): `.d` is REQUIRED, `.ref`
    // optional (present only on the ternary matrices). Both read F16 aux
    // tensors through the generic dequant path.
    let load_aux_d = |name: &str, len: usize| -> Result<Vec<f32>> {
        let v = gguf
            .try_dequant_f16_to_f32(&format!("{name}.d"))?
            .with_context(|| format!("PULI posture: missing aux tensor '{}.d'", name))?;
        anyhow::ensure!(
            v.len() == len,
            "aux '{}.d': {} elements, expected {len}",
            name,
            v.len()
        );
        Ok(v)
    };
    let load_aux_ref = |name: &str, len: usize| -> Result<Vec<f32>> {
        match gguf.try_dequant_f16_to_f32(&format!("{name}.ref")) {
            Ok(Some(v)) => {
                anyhow::ensure!(
                    v.len() == len,
                    "aux '{}.ref': {} elements, expected {len}",
                    name,
                    v.len()
                );
                Ok(v)
            }
            Ok(None) => Ok(Vec::new()),
            Err(e) => Err(e),
        }
    };

    let tok_embd = load_quant_mat(&gguf, "token_embd.weight", vocab_size, n_embd)?;
    let output_norm = gguf.dequant_f16_to_f32("output_norm.weight")?;
    let output = load_quant_mat(&gguf, "output.weight", vocab_size, n_embd)?;

    // ── PULI_T1 posture discovery ──────────────────────────────────
    // `puli.hadamard` present ⇒ every weight matrix carries a `.d` sign
    // (and the ternary ones a `.ref`); the whole file is wired or the load
    // refuses loud — a half-wired file would silently corrupt the forward.
    let puli = if gguf.tensor_info("puli.hadamard").is_some() {
        let had_info = gguf.tensor_info("puli.hadamard").unwrap();
        anyhow::ensure!(
            had_info.ggml_type == GgmlType::F16,
            "puli.hadamard: expected F16, got {:?}",
            had_info.ggml_type
        );
        let hadamard = gguf.dequant_f16_to_f32("puli.hadamard")?;
        anyhow::ensure!(
            hadamard.len() == PULI_HADAMARD_N * PULI_HADAMARD_N,
            "puli.hadamard: {} elements, expected {}×{}",
            hadamard.len(),
            PULI_HADAMARD_N,
            PULI_HADAMARD_N
        );
        // Layout guards against an f16→f32 read-order mishap: the Walsh
        // matrix is symmetric with unit-norm rows.
        {
            let nw = PULI_HADAMARD_N;
            for i in 0..4 {
                for j in 0..4 {
                    anyhow::ensure!(
                        (hadamard[i * nw + j] - hadamard[j * nw + i]).abs() < 1e-6,
                        "puli.hadamard: not symmetric at ({i},{j}) — layout misread"
                    );
                }
            }
            let row0_norm: f32 = hadamard[..nw].iter().map(|v| v * v).sum::<f32>().sqrt();
            anyhow::ensure!(
                (row0_norm - 1.0).abs() < 1e-2,
                "puli.hadamard: row 0 norm {row0_norm} != 1 (not normalized by sqrt(512))"
            );
        }

        Some(PuliWeights {
            hadamard,
            tok_embd_d: load_aux_d("token_embd.weight", n_embd)?,
            output: PuliAux {
                d: load_aux_d("output.weight", n_embd)?,
                // The head is Q4_1 (non-ternary) in the wild file — no .ref.
                ref_: load_aux_ref("output.weight", vocab_size)?,
            },
        })
    } else {
        None
    };

    let mut layers = Vec::with_capacity(n_layer);
    for i in 0..n_layer {
        let b = |suffix: &str| format!("blk.{i}.{suffix}");
        let is_swa = params.is_swa(i);
        let layer = MuseGlimmerLayerWeights {
            attn_norm: gguf.dequant_f16_to_f32(&b("attn_norm.weight"))?,
            // gemma-family GGUF spellings (llama.cpp
            // LLM_TENSOR_ATTN_POST_NORM -> "post_attention_norm",
            // LLM_TENSOR_FFN_POST_NORM -> "post_ffw_norm").
            attn_post_norm: gguf.dequant_f16_to_f32(&b("post_attention_norm.weight"))?,
            attn_q_norm: gguf.dequant_f16_to_f32(&b("attn_q_norm.weight"))?,
            attn_k_norm: gguf.dequant_f16_to_f32(&b("attn_k_norm.weight"))?,
            ffn_norm: gguf.dequant_f16_to_f32(&b("ffn_norm.weight"))?,
            ffn_post_norm: gguf.dequant_f16_to_f32(&b("post_ffw_norm.weight"))?,
            attn_wq: load_quant_mat(&gguf, &b("attn_q.weight"), n_head * head_dim, n_embd)?,
            attn_wk: load_quant_mat(&gguf, &b("attn_k.weight"), n_kv_head * head_dim, n_embd)?,
            attn_wv: load_quant_mat(&gguf, &b("attn_v.weight"), n_kv_head * head_dim, n_embd)?,
            attn_wo: load_quant_mat(&gguf, &b("attn_output.weight"), n_embd, n_head * head_dim)?,
            attn_gate: load_quant_mat(&gguf, &b("attn_gate.weight"), n_head * head_dim, n_embd)?,
            ffn_gate: load_quant_mat(&gguf, &b("ffn_gate.weight"), n_ff, n_embd)?,
            ffn_up: load_quant_mat(&gguf, &b("ffn_up.weight"), n_ff, n_embd)?,
            ffn_down: load_quant_mat(&gguf, &b("ffn_down.weight"), n_embd, n_ff)?,
            is_swa,
            puli: LayerPuli::default(),
        };
        layers.push(layer);
    }

    // PULI_T1 aux wiring: every layer's aux set loads only in the posture,
    // and the ternary/non-ternary `.ref` expectations are validated against
    // the ACTUAL tensor types (ref required iff the matrix is PuliT1).
    if puli.is_some() {
        let q_rows = n_head * head_dim;
        let kv_rows = n_kv_head * head_dim;
        for (i, layer) in layers.iter_mut().enumerate() {
            let b = |suffix: &str| format!("blk.{i}.{suffix}");
            let n_embd_d = n_embd;
            layer.puli = LayerPuli {
                wq: PuliAux {
                    d: load_aux_d(&b("attn_q.weight"), n_embd_d)?,
                    ref_: load_aux_ref(&b("attn_q.weight"), q_rows)?,
                },
                wk: PuliAux {
                    d: load_aux_d(&b("attn_k.weight"), n_embd_d)?,
                    ref_: load_aux_ref(&b("attn_k.weight"), kv_rows)?,
                },
                wv: PuliAux {
                    d: load_aux_d(&b("attn_v.weight"), n_embd_d)?,
                    ref_: load_aux_ref(&b("attn_v.weight"), kv_rows)?,
                },
                wo: PuliAux {
                    d: load_aux_d(&b("attn_output.weight"), q_rows)?,
                    ref_: load_aux_ref(&b("attn_output.weight"), n_embd_d)?,
                },
                gate: PuliAux {
                    d: load_aux_d(&b("attn_gate.weight"), n_embd_d)?,
                    ref_: load_aux_ref(&b("attn_gate.weight"), q_rows)?,
                },
                ffn_gate: PuliAux {
                    d: load_aux_d(&b("ffn_gate.weight"), n_embd_d)?,
                    ref_: load_aux_ref(&b("ffn_gate.weight"), n_ff)?,
                },
                ffn_up: PuliAux {
                    d: load_aux_d(&b("ffn_up.weight"), n_embd_d)?,
                    ref_: load_aux_ref(&b("ffn_up.weight"), n_ff)?,
                },
                ffn_down: PuliAux {
                    d: load_aux_d(&b("ffn_down.weight"), n_ff)?,
                    ref_: load_aux_ref(&b("ffn_down.weight"), n_embd_d)?,
                },
            };
            // K divisibility for every aux-carrying matrix (the Hadamard
            // chunk width) — the fork pins 512 and refuses otherwise.
            let ks = [
                ("attn_q.weight", layer.attn_wq.cols()),
                ("attn_k.weight", layer.attn_wk.cols()),
                ("attn_v.weight", layer.attn_wv.cols()),
                ("attn_output.weight", layer.attn_wo.cols()),
                ("attn_gate.weight", layer.attn_gate.cols()),
                ("ffn_gate.weight", layer.ffn_gate.cols()),
                ("ffn_up.weight", layer.ffn_up.cols()),
                ("ffn_down.weight", layer.ffn_down.cols()),
            ];
            for (name, k) in ks {
                anyhow::ensure!(
                    k.is_multiple_of(PULI_HADAMARD_N),
                    "PULI posture: tensor 'blk.{i}.{name}' K {k} is not a multiple of {PULI_HADAMARD_N}"
                );
            }
            // `.ref` presence must match the tensor type exactly.
            let ref_expect = [
                (&layer.puli.wq, &layer.attn_wq, "attn_q.weight"),
                (&layer.puli.wk, &layer.attn_wk, "attn_k.weight"),
                (&layer.puli.wv, &layer.attn_wv, "attn_v.weight"),
                (&layer.puli.wo, &layer.attn_wo, "attn_output.weight"),
                (&layer.puli.gate, &layer.attn_gate, "attn_gate.weight"),
                (&layer.puli.ffn_gate, &layer.ffn_gate, "ffn_gate.weight"),
                (&layer.puli.ffn_up, &layer.ffn_up, "ffn_up.weight"),
                (&layer.puli.ffn_down, &layer.ffn_down, "ffn_down.weight"),
            ];
            for (aux, mat, name) in ref_expect {
                let is_ternary = matches!(mat, QuantMat::PuliT1 { .. });
                let kind = match mat {
                    QuantMat::F32 { .. } => "F32",
                    QuantMat::Q8 { .. } => "Q8_0",
                    QuantMat::Q4K { .. } => "Q4_K",
                    QuantMat::PuliT1 { .. } => "PULI_T1",
                    QuantMat::Q41 { .. } => "Q4_1",
                };
                anyhow::ensure!(
                    aux.ref_.is_empty() != is_ternary,
                    "PULI posture: tensor 'blk.{i}.{name}' .ref presence ({}) mismatches its type ({kind})",
                    !aux.ref_.is_empty(),
                );
            }
        }
    }

    Ok((
        params,
        MuseGlimmerTransformerWeights {
            tok_embd,
            output_norm,
            output,
            layers,
            puli,
        },
    ))
}

/// Load one projection keeping its GGUF block form. F32/F16/BF16 expand to
/// an f32 mat (norm-scale tensors only); Q8_0 and Q4_K stay blocked. Any
/// other type refuses loud — the Q4_K_M recipe ships Q4_K/Q8_0/F32 only,
/// and a silent expand would multiply the resident set.
fn load_quant_mat(gguf: &GgufFile, name: &str, rows: usize, cols: usize) -> Result<QuantMat> {
    let info = gguf
        .tensor_info(name)
        .with_context(|| format!("tensor '{name}' not found in GGUF file"))?;
    let n_elements = rows * cols;
    anyhow::ensure!(
        info.n_elements() == n_elements,
        "tensor '{name}': shape mismatch (gguf {} elements, expected {n_elements})",
        info.n_elements()
    );
    let slice = gguf
        .tensor_slice(name)
        .with_context(|| format!("tensor '{name}' data out of bounds"))?;
    match info.ggml_type {
        GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => Ok(QuantMat::F32 {
            rows,
            cols,
            data: gguf.dequant_f16_to_f32(name)?,
        }),
        GgmlType::Q8_0 => {
            anyhow::ensure!(
                cols.is_multiple_of(32),
                "tensor '{name}': cols {cols} not a Q8_0 row multiple"
            );
            let blocks: &[BlockQ8_0] = bytemuck::cast_slice(slice);
            anyhow::ensure!(
                blocks.len() == n_elements / 32,
                "tensor '{name}': q8 block count {} != {}",
                blocks.len(),
                n_elements / 32
            );
            Ok(QuantMat::Q8 {
                rows,
                cols,
                blocks: blocks.to_vec(),
            })
        }
        GgmlType::Q4_K => {
            anyhow::ensure!(
                cols.is_multiple_of(256),
                "tensor '{name}': cols {cols} not a Q4_K row multiple"
            );
            let blocks: &[BlockQ4K] = bytemuck::cast_slice(slice);
            anyhow::ensure!(
                blocks.len() == n_elements / 256,
                "tensor '{name}': q4_k block count {} != {}",
                blocks.len(),
                n_elements / 256
            );
            Ok(QuantMat::Q4K {
                rows,
                cols,
                blocks: blocks.to_vec(),
            })
        }
        GgmlType::PuliT1 => {
            anyhow::ensure!(
                cols.is_multiple_of(crate::quant::puli_t1::PULI_T1_BLOCK_SIZE),
                "tensor '{name}': cols {cols} not a PULI_T1 row multiple"
            );
            let blocks: &[BlockPuliT1] = bytemuck::cast_slice(slice);
            anyhow::ensure!(
                blocks.len() == n_elements / crate::quant::puli_t1::PULI_T1_BLOCK_SIZE,
                "tensor '{name}': puli_t1 block count {} != {}",
                blocks.len(),
                n_elements / crate::quant::puli_t1::PULI_T1_BLOCK_SIZE
            );
            Ok(QuantMat::PuliT1 {
                rows,
                cols,
                blocks: blocks.to_vec(),
            })
        }
        GgmlType::Q4_1 => {
            anyhow::ensure!(
                cols.is_multiple_of(32),
                "tensor '{name}': cols {cols} not a Q4_1 row multiple"
            );
            let blocks: &[BlockQ4_1] = bytemuck::cast_slice(slice);
            anyhow::ensure!(
                blocks.len() == n_elements / 32,
                "tensor '{name}': q4_1 block count {} != {}",
                blocks.len(),
                n_elements / 32
            );
            Ok(QuantMat::Q41 {
                rows,
                cols,
                blocks: blocks.to_vec(),
            })
        }
        other => bail!(
            "tensor '{name}': unsupported GGML type {other:?} for the blocked muse-glimmer loader"
        ),
    }
}

/// Infer the SWA period from a per-layer flag array: the smallest `n` that
/// reproduces `il % n < n - 1` for every layer (llama.cpp's scalar form),
/// or None when no period fits (the loader then keeps the array verbatim —
/// but the muse forward derives `is_swa` from a PERIOD, so a non-periodic
/// array refuses via the validation above; this helper returning None with
/// a present array makes that refusal fire by construction).
fn infer_swa_pattern(flags: &[bool]) -> Option<usize> {
    (2..=64).find(|&n| {
        flags
            .iter()
            .enumerate()
            .all(|(il, &f)| (il % n < n - 1) == f)
    })
}

// ── cache + context construction ────────────────────────────────────────

/// Build the per-layer KV cache for a muse-glimmer model: SWA layers get a
/// `sliding_window`-capacity plain-modulo ring, full layers a
/// `max_positions`-row linear store. Assembled from the substrate's public
/// fields (`layers` + `sliding_capacity`); `fill_pos` stays at the fresh
/// zero (the muse forward does not read it).
pub fn build_kv_cache(params: &MuseGlimmerParams, max_positions: usize) -> MultiLayerKVCache {
    let kvd = params.kv_dim();
    let layers = (0..params.n_layer)
        .map(|il| {
            let rows = if params.is_swa(il) {
                params.sliding_window
            } else {
                max_positions
            };
            KVCache {
                key: vec![0.0; rows * kvd],
                value: vec![0.0; rows * kvd],
            }
        })
        .collect();
    let mut cache = MultiLayerKVCache::new_with_per_layer_kv_dim_bounded(
        &carrier_config(params, max_positions),
        &vec![kvd; params.n_layer],
        max_positions,
    );
    cache.layers = layers;
    cache.sliding_capacity = (0..params.n_layer)
        .map(|il| {
            if params.is_swa(il) {
                params.sliding_window
            } else {
                0
            }
        })
        .collect();
    cache
}

/// The carrier Config for cache/context constructors.
fn carrier_config(params: &MuseGlimmerParams, max_positions: usize) -> crate::types::Config {
    crate::types::Config {
        vocab_size: params.vocab_size,
        block_size: max_positions,
        n_embd: params.n_embd,
        n_head: params.n_head,
        head_dim: params.head_dim,
        mlp_hidden: params.n_ff,
        n_layer: params.n_layer,
        n_kv_head: params.n_kv_head,
        rms_norm_eps: params.rms_eps as f64,
        rope_theta: params.rope_theta_swa,
        final_logit_softcapping: params.softcap,
        sliding_window: params.sliding_window,
        attn_logit_softcapping: 0.0,
        ..Default::default()
    }
}

/// Bounded `ForwardContext` for a muse-glimmer model. A carrier `Config`
/// (the shared `ForwardContext::new` sizes from it); the muse forward reads
/// its shapes from `MuseGlimmerParams` directly.
pub fn build_forward_context(params: &MuseGlimmerParams, max_positions: usize) -> ForwardContext {
    ForwardContext::new(&carrier_config(params, max_positions))
}

#[cfg(all(test, feature = "muse_glimmer_inference"))]
mod q8k_latch_tests {
    // i1381 T3: the parity latch's q8_K activation quantization must replay
    // ggml's quantize_row_q8_K reference exactly (amax/127 scale, 127/amax
    // reciprocal, roundf, per-32 bsums of the QUANTIZED values) — the latch
    // is measurement-posture code, so these fixtures are its correctness
    // guard; the exact (default) posture is untouched by construction.
    use super::*;

    fn block_of_256(seed: u64) -> Vec<f32> {
        // deterministic values spanning positive/negative with an outlier
        let mut s = SplitMix64ish(seed);
        (0..256)
            .map(|i| {
                let v = s.next();
                let base = ((v >> 11) as f32) / ((1u64 << 53) as f32) - 0.5;
                if i == 7 {
                    base * 40.0 // the amax outlier
                } else {
                    base * 2.0
                }
            })
            .collect()
    }

    struct SplitMix64ish(u64);
    impl SplitMix64ish {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    }

    /// The ggml quantize_row_q8_K reference, spelled from the C source.
    fn ggml_q8k_ref(x: &[f32]) -> (Vec<i8>, f32, Vec<i32>) {
        let amax = x.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        let d = amax / 127.0;
        let id = if d > 0.0 { 127.0 / amax } else { 0.0 };
        let q: Vec<i8> = x.iter().map(|&v| (v * id).round() as i8).collect();
        let bsums: Vec<i32> = q.chunks(32).map(|c| c.iter().map(|&v| v as i32).sum()).collect();
        (q, d, bsums)
    }

    #[test]
    fn q8k_quantize_matches_ggml_reference() {
        for seed in [0x1381u64, 7, 99, 1 << 20] {
            let x = block_of_256(seed);
            let a = q8k_quantize(&x);
            let (qr, dr, br) = ggml_q8k_ref(&x);
            assert_eq!(a.x8, qr, "q values seed {seed:#x}");
            assert_eq!(a.d[0], dr, "block scale seed {seed:#x}");
            assert_eq!(a.bsums, br, "bsums seed {seed:#x}");
            // the amax element must quantize to exactly ±127
            let amax_pos = x.iter().enumerate().max_by(|a, b| {
                a.1.abs().total_cmp(&b.1.abs())
            }).unwrap().0;
            assert_eq!(a.x8[amax_pos].abs(), 127, "amax maps to 127");
        }
    }

    #[test]
    fn q8k_dot_row_scales_through_d8_once() {
        // the integer fold + ONE f32 term per block: scaling every activation
        // by a power of two must scale the dot by the same factor (the grid's
        // structural property; a per-32 grid would NOT scale exactly)
        let x = block_of_256(0x51CE);
        let a1 = q8k_quantize(&x);
        let blocks = one_q4k_block_match(&x);
        let r1 = q4k_dot_row_q8k(&blocks, &a1);
        let x2: Vec<f32> = x.iter().map(|v| v * 4.0).collect();
        let a2 = q8k_quantize(&x2);
        let r2 = q4k_dot_row_q8k(&blocks, &a2);
        let ratio = r2 / r1;
        assert!(ratio > 3.99 && ratio < 4.01, "ratio {ratio}");
    }

    /// A single Q4_K block whose nibbles encode the quantized activations —
    /// the dot then reads back the square of the quantized row (enough
    /// structure for the fold law above; the value-level G1 lives in the
    /// quant module's tests). scales = sc 1 / m 0 for all 8 sub-blocks:
    /// [1,1,1,1] for j<4 scales, [0,0,0,0] for j<4 mins, [1,1,1,1] for the
    /// j≥4 low-nibble scales (high nibble 0 keeps m 0; no 6-bit carries).
    fn one_q4k_block_match(x: &[f32]) -> Vec<BlockQ4K> {
        let mut b = BlockQ4K {
            d: half::f16::to_bits(half::f16::from_f32(1.0)),
            dmin: half::f16::to_bits(half::f16::from_f32(0.0)),
            scales: [1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1],
            qs: [0; 128],
        };
        let a = q8k_quantize(x);
        for (i, &q) in a.x8.iter().enumerate() {
            let v = q.clamp(0, 15) as u8;
            if i % 2 == 0 {
                b.qs[i / 2] |= v;
            } else {
                b.qs[i / 2] |= v << 4;
            }
        }
        b.scales = [1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1];
        vec![b]
    }
}
