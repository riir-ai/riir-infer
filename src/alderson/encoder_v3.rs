//! The Alderson v3 event encoder (Issue 1395), transcribed from the v3.0.0
//! `encoder.onnx`. It shares nothing with v1's encoder but the vocabulary,
//! the width and the pooling idea; Research 076 carries the full recipe.
//!
//! Shape: one token-level block that merges every 4 tokens into a span, then
//! three transformer blocks over the spans.
//!
//! What differs from v1, each one silent if missed:
//! - embeddings are used **raw**: there is no embedding norm, and block 0's
//!   attention takes no norm either;
//! - block norms are **RMSNorm** (`x / sqrt(mean(x²) + 1e-5) · w`), no mean
//!   subtraction; only the final event norm is a LayerNorm with bias;
//! - GELU is the **tanh approximation** (`FastGelu`), not the erf form;
//! - attention is bidirectional with a pad mask of −10000 (not `f32::MIN`),
//!   and there is no ±64 window;
//! - upper blocks rotate by the span's first token position (0, 4, 8, …);
//! - `base_logit` = binary head + a SiLU MLP (`head_delta`).

use anyhow::{Context, Result, ensure};
use katgpt_types::simd::{simd_dot_f32, simd_exp_inplace, simd_exp_sum_inplace, simd_sum_sq};

use super::onnx_weights::{OnnxWeights, WeightSource};
use super::{
    ATTN_SCALE, EncoderInput, EncoderOutput, N_HEADS, NEG_SCORE, POOL_HEADS, check_batch,
    layer_norm_row, matmul_into, matmul_w_into, sigmoid,
};

const DIM: usize = 256;
const HEAD: usize = 64;
const HALF: usize = HEAD / 2;
const MLP: usize = 384;
const DELTA: usize = 64;
/// Tokens per span.
const SPAN: usize = 4;
/// Rows in the graph's rotary caches.
const ROPE_ROWS: usize = 2048;
const RMS_EPS: f32 = 1e-5;
/// √(2/π), the FastGelu constant.
const GELU_K: f32 = 0.797_884_6;

/// One block. Matrices keep the graph's `[in, out]` layout.
#[derive(Debug, Clone)]
pub struct BlockV3 {
    /// RMSNorm before attention; `None` for block 0.
    pub attn_norm: Option<Vec<f32>>,
    pub wqkv: Vec<f32>,     // [256, 768]
    pub wo: Vec<f32>,       // [256, 256]
    pub mlp_norm: Vec<f32>, // [256]
    pub wi: Vec<f32>,       // [256, 768]: act half, then gate half
    pub mlp_wo: Vec<f32>,   // [384, 256]
}

#[derive(Debug, Clone)]
pub struct EncoderV3Weights {
    pub tok_emb: Vec<f32>, // [vocab, 256]
    pub vocab: usize,
    pub rope_cos: Vec<f32>, // [2048, 32]
    pub rope_sin: Vec<f32>,
    pub block0: BlockV3,
    pub span_h: Vec<f32>, // [256]
    pub span_h_b: f32,
    pub span_a: Vec<f32>,  // [256]
    pub max_mix: Vec<f32>, // [256]
    pub upper: Vec<BlockV3>,
    pub final_norm: Vec<f32>,
    /// Already softmaxed in the graph.
    pub fuse: [f32; 3],
    pub attn_u: Vec<f32>, // [256, 128]
    pub attn_u_b: Vec<f32>,
    pub attn_v: Vec<f32>, // [128]
    pub attn_v_b: f32,
    pub pool_proj: Vec<f32>, // [768, 256]
    pub pool_proj_b: Vec<f32>,
    pub norm_w: Vec<f32>,
    pub norm_b: Vec<f32>,
    pub binary_head: Vec<f32>, // [256]
    pub binary_head_b: f32,
    pub delta0: Vec<f32>, // [256, 64]
    pub delta0_b: Vec<f32>,
    pub delta2: Vec<f32>, // [64]
    pub delta2_b: f32,
}

/// Fetch a tensor by name, checked against a shape.
type GetTensor<'a> = dyn FnMut(&str, &[usize]) -> Result<Vec<f32>> + 'a;

/// Scalar constants the graph stores as float initializers. They carry no
/// weights, so they are checked against the values this port hard-codes.
const GRAPH_SCALARS: [(&str, f32); 5] = [
    ("c_zero_f", 0.0),
    ("f0", 0.0),
    ("f05", 0.5),
    ("f1", 1.0),
    ("neg_inf", NEG_SCORE),
];

impl EncoderV3Weights {
    /// Load from the v3 `encoder.onnx`. Any missing, extra or reshaped float
    /// tensor means a different graph, and refuses.
    pub fn load(src: &OnnxWeights) -> Result<Self> {
        let mut used = std::collections::HashSet::new();
        let mut get = |name: &str, shape: &[usize]| -> Result<Vec<f32>> {
            let got = src
                .shape(name)
                .with_context(|| format!("initializer {name} missing"))?;
            ensure!(
                got == shape,
                "initializer {name} shape {got:?} != {shape:?}"
            );
            used.insert(name.to_owned());
            src.tensor_f32(name)
        };
        for (name, want) in GRAPH_SCALARS {
            let got = get(name, &[1])?[0];
            ensure!(got == want, "graph constant {name} is {got}, not {want}");
        }
        ensure!(
            get("z_skip_d", &[1, 1, DIM])?.iter().all(|&v| v == 0.0),
            "graph constant z_skip_d is not zero"
        );
        let vocab = 50_368;
        let block =
            |get: &mut GetTensor<'_>, p: &str, an: Option<&str>, mn: &str| -> Result<BlockV3> {
                Ok(BlockV3 {
                    attn_norm: an.map(|n| get(n, &[DIM])).transpose()?,
                    wqkv: get(&format!("{p}_Wqkv"), &[DIM, 3 * DIM])?,
                    wo: get(&format!("{p}_Wo"), &[DIM, DIM])?,
                    mlp_norm: get(mn, &[DIM])?,
                    wi: get(&format!("{p}_Wi"), &[DIM, 2 * MLP])?,
                    mlp_wo: get(&format!("{p}_mlp_Wo"), &[MLP, DIM])?,
                })
            };
        let block0 = block(&mut get, "l0", None, "l0_mlp_norm")?;
        let upper = (0..3)
            .map(|i| {
                let p = format!("u{i}");
                block(&mut get, &p, Some(&format!("{p}_an")), &format!("{p}_mn"))
            })
            .collect::<Result<Vec<_>>>()?;
        let out = Self {
            tok_emb: get("emb_w", &[vocab, DIM])?,
            vocab,
            rope_cos: get("cos_cache", &[ROPE_ROWS, HALF])?,
            rope_sin: get("sin_cache", &[ROPE_ROWS, HALF])?,
            block0,
            span_h: get("span_sh_w", &[DIM, 1])?,
            span_h_b: get("span_sh_b", &[1])?[0],
            span_a: get("span_sa_w", &[DIM, 1])?,
            max_mix: get("max_mix", &[1, 1, DIM])?,
            upper,
            final_norm: get("fin_n", &[DIM])?,
            fuse: [
                get("lw_0", &[1])?[0],
                get("lw_1", &[1])?[0],
                get("lw_2", &[1])?[0],
            ],
            attn_u: get("au_w", &[DIM, POOL_HEADS])?,
            attn_u_b: get("au_b", &[POOL_HEADS])?,
            attn_v: get("av_w", &[POOL_HEADS, 1])?,
            attn_v_b: get("av_b", &[1])?[0],
            pool_proj: get("pp_w", &[3 * DIM, DIM])?,
            pool_proj_b: get("pp_b", &[DIM])?,
            norm_w: get("on_w", &[DIM])?,
            norm_b: get("on_b", &[DIM])?,
            binary_head: get("bh_w", &[DIM, 1])?,
            binary_head_b: get("bh_b", &[1])?[0],
            delta0: get("hd0_w", &[DIM, DELTA])?,
            delta0_b: get("hd0_b", &[DELTA])?,
            delta2: get("hd2_w", &[DELTA, 1])?,
            delta2_b: get("hd2_b", &[1])?[0],
        };
        let mut extra: Vec<&str> = src.float_names().filter(|n| !used.contains(*n)).collect();
        extra.sort_unstable();
        ensure!(
            extra.is_empty(),
            "unexpected initializers {extra:?}: not the v3.0.0 graph"
        );
        Ok(out)
    }

    /// Run the encoder. Every event is independent, so the batch is a loop.
    pub fn forward(
        &self,
        inputs: &[EncoderInput],
        sc: &mut EncoderV3Scratch,
    ) -> Result<EncoderOutput> {
        check_batch(inputs, self.vocab)?;
        let mut event_emb = Vec::with_capacity(inputs.len() * DIM);
        let mut base_logit = Vec::with_capacity(inputs.len());
        for (i, inp) in inputs.iter().enumerate() {
            // Positions past the last real token are masked as attention keys
            // (exp(−10000) is exactly 0) and fall in spans the graph zeroes
            // and masks, so dropping them changes no output bit.
            let real = inp.mask.iter().rposition(|&m| m).map_or(1, |p| p + 1);
            let len = real.next_multiple_of(SPAN);
            ensure!(len <= ROPE_ROWS, "input {i}: {len} tokens > {ROPE_ROWS}");
            self.embed(inp, len, sc);
            self.merge_spans(len, sc);
            for (l, block) in self.upper.iter().enumerate() {
                if l > 0 {
                    // the taps are the outputs of upper blocks 0 and 1
                    add_scaled(&mut sc.fused, &sc.x, self.fuse[l - 1]);
                }
                let norm = block.attn_norm.as_deref();
                self.attention(block, norm, SPAN, sc);
                sc.proj.resize(sc.x.len(), 0.0);
                matmul_into(&sc.ctx, sc.x.len() / DIM, DIM, &block.wo, DIM, &mut sc.proj);
                add(&mut sc.x, &sc.proj);
                mlp(block, sc);
            }
            rms_norm_into(&sc.x, &self.final_norm, &mut sc.n);
            add_scaled(&mut sc.fused, &sc.n, self.fuse[2]);
            base_logit.push(self.pool_and_score(sc, &mut event_emb));
        }
        Ok(EncoderOutput {
            event_emb,
            base_logit,
            taxonomy_logits: Vec::new(),
        })
    }

    fn embed(&self, inp: &EncoderInput, len: usize, sc: &mut EncoderV3Scratch) {
        sc.x.clear();
        sc.x.resize(len * DIM, 0.0);
        sc.mask.clear();
        sc.mask.resize(len, false);
        // a length that is not a multiple of 4 is padded with zero vectors
        for (p, (&id, &m)) in inp.ids.iter().zip(&inp.mask).take(len).enumerate() {
            let off = id as usize * DIM;
            sc.x[p * DIM..(p + 1) * DIM].copy_from_slice(&self.tok_emb[off..off + DIM]);
            sc.mask[p] = m;
        }
    }

    /// Block 0: token attention, then each span of 4 tokens becomes one row.
    fn merge_spans(&self, len: usize, sc: &mut EncoderV3Scratch) {
        self.attention(&self.block0, None, 1, sc);
        let spans = len / SPAN;
        sc.merged.clear();
        sc.merged.resize(spans * DIM, 0.0);
        sc.act.clear();
        sc.act.resize(spans * DIM, 0.0);
        sc.span_mask.clear();
        for s in 0..spans {
            let mask = &sc.mask[s * SPAN..(s + 1) * SPAN];
            let open = mask.contains(&true);
            sc.span_mask.push(open);
            if !open {
                continue; // the graph multiplies an empty span by 0
            }
            let tok = &sc.x[s * SPAN * DIM..(s + 1) * SPAN * DIM];
            let ctx = &sc.ctx[s * SPAN * DIM..(s + 1) * SPAN * DIM];
            let mut w = [0.0f32; SPAN];
            for (t, w) in w.iter_mut().enumerate() {
                let r = t * DIM..(t + 1) * DIM;
                *w = simd_dot_f32(&tok[r.clone()], &self.span_h, DIM)
                    + self.span_h_b
                    + simd_dot_f32(&ctx[r], &self.span_a, DIM)
                    + pad_score(mask[t]);
            }
            softmax_row(&mut w);
            let h = &mut sc.merged[s * DIM..(s + 1) * DIM];
            let a = &mut sc.act[s * DIM..(s + 1) * DIM];
            for j in 0..DIM {
                let mut mean = 0.0f32;
                let mut att = 0.0f32;
                let mut max = f32::NEG_INFINITY;
                for t in 0..SPAN {
                    let v = tok[t * DIM + j];
                    mean += w[t] * v;
                    att += w[t] * ctx[t * DIM + j];
                    max = max.max(v + pad_score(mask[t]));
                }
                h[j] = mean + self.max_mix[j] * (max - mean);
                a[j] = att;
            }
        }
        sc.x.resize(spans * DIM, 0.0);
        matmul_into(&sc.act, spans, DIM, &self.block0.wo, DIM, &mut sc.x);
        add(&mut sc.x, &sc.merged);
        for (row, &open) in sc.x.as_chunks_mut::<DIM>().0.iter_mut().zip(&sc.span_mask) {
            if !open {
                row.fill(0.0);
            }
        }
        std::mem::swap(&mut sc.mask, &mut sc.span_mask);
        mlp(&self.block0, sc);
        sc.fused.clear();
        sc.fused.resize(spans * DIM, 0.0);
    }

    /// Bidirectional multi-head attention over `sc.x` into `sc.ctx`, before
    /// the output projection. Row `r` rotates by position `r · stride`.
    fn attention(
        &self,
        block: &BlockV3,
        norm: Option<&[f32]>,
        stride: usize,
        sc: &mut EncoderV3Scratch,
    ) {
        let n = sc.x.len() / DIM;
        let src = match norm {
            Some(w) => {
                rms_norm_into(&sc.x, w, &mut sc.n);
                &sc.n
            }
            None => &sc.x,
        };
        sc.qkv.resize(n * 3 * DIM, 0.0);
        matmul_into(src, n, DIM, &block.wqkv, 3 * DIM, &mut sc.qkv);
        sc.ctx.resize(n * DIM, 0.0);
        for v in [&mut sc.q, &mut sc.k, &mut sc.v, &mut sc.head_ctx] {
            v.resize(n * HEAD, 0.0);
        }
        sc.scores.resize(n * n, 0.0);
        for head in 0..N_HEADS {
            for r in 0..n {
                let row = &sc.qkv[r * 3 * DIM..(r + 1) * 3 * DIM];
                let dst = r * HEAD..(r + 1) * HEAD;
                let at = |plane: usize| {
                    let off = plane * DIM + head * HEAD;
                    &row[off..off + HEAD]
                };
                let rot = r * stride * HALF..(r * stride + 1) * HALF;
                let (cos, sin) = (&self.rope_cos[rot.clone()], &self.rope_sin[rot]);
                rotate(at(0), cos, sin, &mut sc.q[dst.clone()]);
                rotate(at(1), cos, sin, &mut sc.k[dst.clone()]);
                sc.v[dst].copy_from_slice(at(2));
            }
            matmul_w_into(&sc.q, n, HEAD, &sc.k, n, &mut sc.scores);
            for row in sc.scores.chunks_exact_mut(n) {
                for (s, &open) in row.iter_mut().zip(&sc.mask) {
                    *s = *s * ATTN_SCALE + pad_score(open);
                }
                softmax_row(row);
            }
            matmul_into(&sc.scores, n, n, &sc.v, HEAD, &mut sc.head_ctx);
            for r in 0..n {
                let dst = r * DIM + head * HEAD;
                sc.ctx[dst..dst + HEAD].copy_from_slice(&sc.head_ctx[r * HEAD..(r + 1) * HEAD]);
            }
        }
    }

    /// Pool the fused spans into one event embedding (appended to `emb_out`)
    /// and return its base logit.
    fn pool_and_score(&self, sc: &mut EncoderV3Scratch, emb_out: &mut Vec<f32>) -> f32 {
        let n = sc.mask.len();
        let open = sc.mask.iter().filter(|&&m| m).count();
        sc.pool_u.resize(n * POOL_HEADS, 0.0);
        matmul_into(&sc.fused, n, DIM, &self.attn_u, POOL_HEADS, &mut sc.pool_u);
        sc.scores.resize(n, 0.0);
        for (r, s) in sc.scores.iter_mut().enumerate() {
            let row = &mut sc.pool_u[r * POOL_HEADS..(r + 1) * POOL_HEADS];
            for (v, b) in row.iter_mut().zip(&self.attn_u_b) {
                *v = (*v + b).tanh();
            }
            *s =
                simd_dot_f32(row, &self.attn_v, POOL_HEADS) + self.attn_v_b + pad_score(sc.mask[r]);
        }
        softmax_row(&mut sc.scores[..n]);

        // [mean ‖ max ‖ attention]
        let mut cat = [0.0f32; 3 * DIM];
        let (mean, rest) = cat.split_at_mut(DIM);
        let (max, att) = rest.split_at_mut(DIM);
        max.fill(if open > 0 { f32::NEG_INFINITY } else { 0.0 });
        for (r, row) in sc.fused.as_chunks::<DIM>().0.iter().enumerate() {
            add_scaled(att, row, sc.scores[r]);
            if sc.mask[r] {
                for j in 0..DIM {
                    mean[j] += row[j];
                    max[j] = max[j].max(row[j]);
                }
            }
        }
        let inv = 1.0 / open.max(1) as f32;
        mean.iter_mut().for_each(|v| *v *= inv);

        let mut emb = [0.0f32; DIM];
        matmul_into(&cat, 1, 3 * DIM, &self.pool_proj, DIM, &mut emb);
        add(&mut emb, &self.pool_proj_b);
        let mut tmp = [0.0f32; DIM];
        fast_gelu_inplace(&mut emb, &mut tmp);
        add(&mut emb, &cat[..DIM]);
        layer_norm_row(&mut emb, &self.norm_w, Some(&self.norm_b));
        emb_out.extend_from_slice(&emb);

        let mut delta = [0.0f32; DELTA];
        matmul_into(&emb, 1, DIM, &self.delta0, DELTA, &mut delta);
        for (v, b) in delta.iter_mut().zip(&self.delta0_b) {
            let z = *v + b;
            *v = z * sigmoid(z);
        }
        simd_dot_f32(&emb, &self.binary_head, DIM)
            + self.binary_head_b
            + simd_dot_f32(&delta, &self.delta2, DELTA)
            + self.delta2_b
    }
}

/// Reused buffers: no allocation in the layers once warm at a given length.
#[derive(Default)]
pub struct EncoderV3Scratch {
    x: Vec<f32>,
    n: Vec<f32>,
    qkv: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    scores: Vec<f32>,
    head_ctx: Vec<f32>,
    ctx: Vec<f32>,
    proj: Vec<f32>,
    merged: Vec<f32>,
    ff: Vec<f32>,
    act: Vec<f32>,
    tmp: Vec<f32>,
    fused: Vec<f32>,
    pool_u: Vec<f32>,
    mask: Vec<bool>,
    span_mask: Vec<bool>,
}

fn pad_score(open: bool) -> f32 {
    if open { 0.0 } else { NEG_SCORE }
}

fn add(dst: &mut [f32], src: &[f32]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}

fn add_scaled(dst: &mut [f32], src: &[f32], k: f32) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d += k * s;
    }
}

fn softmax_row(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    x.iter_mut().for_each(|v| *v -= max);
    let inv = 1.0 / simd_exp_sum_inplace(x);
    x.iter_mut().for_each(|v| *v *= inv);
}

/// `RotaryEmbedding(interleaved = 0)`: the first half pairs with the second.
fn rotate(src: &[f32], cos: &[f32], sin: &[f32], dst: &mut [f32]) {
    let (a, b) = src.split_at(HALF);
    let (da, db) = dst.split_at_mut(HALF);
    for i in 0..HALF {
        da[i] = a[i] * cos[i] - b[i] * sin[i];
        db[i] = b[i] * cos[i] + a[i] * sin[i];
    }
}

fn rms_norm_into(x: &[f32], w: &[f32], out: &mut Vec<f32>) {
    out.resize(x.len(), 0.0);
    for (src, dst) in x
        .as_chunks::<DIM>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<DIM>().0.iter_mut())
    {
        let inv = 1.0 / (simd_sum_sq(src, DIM) / DIM as f32 + RMS_EPS).sqrt();
        for j in 0..DIM {
            dst[j] = src[j] * inv * w[j];
        }
    }
}

/// `0.5·x·(1 + tanh(y))` with `y = √(2/π)·(x + 0.044715·x³)`, computed as the
/// identical `x / (1 + e^(−2y))` so the vector `exp` does the work.
fn fast_gelu_inplace(x: &mut [f32], tmp: &mut [f32]) {
    for (t, &v) in tmp.iter_mut().zip(x.iter()) {
        *t = -2.0 * GELU_K * (v + 0.044_715 * v * v * v);
    }
    simd_exp_inplace(tmp);
    for (v, t) in x.iter_mut().zip(tmp.iter()) {
        *v /= 1.0 + t;
    }
}

/// `x += Wo(gelu(act) · gate)` over `RMSNorm(x)`.
fn mlp(block: &BlockV3, sc: &mut EncoderV3Scratch) {
    let n = sc.x.len() / DIM;
    rms_norm_into(&sc.x, &block.mlp_norm, &mut sc.n);
    sc.ff.resize(n * 2 * MLP, 0.0);
    matmul_into(&sc.n, n, DIM, &block.wi, 2 * MLP, &mut sc.ff);
    sc.act.resize(n * MLP, 0.0);
    sc.tmp.resize(MLP, 0.0);
    for (ff, act) in sc
        .ff
        .as_chunks::<{ 2 * MLP }>()
        .0
        .iter()
        .zip(sc.act.as_chunks_mut::<MLP>().0.iter_mut())
    {
        let (inp, gate) = ff.split_at(MLP);
        act.copy_from_slice(inp);
        fast_gelu_inplace(act, &mut sc.tmp);
        for (a, g) in act.iter_mut().zip(gate) {
            *a *= g;
        }
    }
    sc.proj.resize(n * DIM, 0.0);
    matmul_into(&sc.act, n, MLP, &block.mlp_wo, DIM, &mut sc.proj);
    add(&mut sc.x, &sc.proj);
}
