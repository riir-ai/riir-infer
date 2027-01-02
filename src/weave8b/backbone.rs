//! Plan 645 P3 + P4c slice 3 — the Weave-8B dense-Qwen3 backbone prefill
//! with layer-20 `EvoformerPairFeedback` injection, `loop_bias` pair-grid
//! support, and layer-16 `IntrinsicPairBranch` pre-upper split capture
//! (verbatim contract: `keltokhy/weave` @ `e7641e6f`, `src/weave/model.py`
//! `_run_lower_backbone`, `_run_upper_backbone`, `WeaveModel::forward`).

use super::feedback::{compute_evo_feedback, compute_intrinsic_local};
use super::types::{
    EVO_LAYER, IntrinsicOutput, RMS_EPS, ROPE_THETA, SPLIT_LAYER, WeaveBackboneWeights, WeaveBatch,
    WeaveEvoFeedback, WeaveGeometry, WeavePairBias,
};

/// Full backbone forward output: post-final-norm hidden states (`[t][d]`),
/// pre-upper split hidden states (`h_split` at `split_layer`), and the
/// layer-16 `IntrinsicPairBranch::compute_local` output (when `head` is
/// supplied).
#[derive(Debug, Clone)]
pub struct BackboneOutput {
    pub hidden: Vec<Vec<f32>>,
    pub pre_upper_hidden: Vec<Vec<f32>>,
    pub intrinsic_out: Option<IntrinsicOutput>,
}

/// Optional layer-16 / layer-20 feedback hooks passed into
/// [`forward_backbone_with_feedback`].
pub struct BackboneFeedback<'a> {
    /// Head evo feedback module (`use_evoformer_feedback = true` in checkpoint).
    pub evo: Option<&'a WeaveEvoFeedback>,
    /// Mode id (`same=0/link=1/order=2/edge=3/signed_edge=4`) for `evo.mode_embed`.
    pub mode_id: usize,
    /// Optional per-item mask (defaults to all-true when `None`).
    pub item_mask: Option<&'a [bool]>,
    /// Optional recurrent loop pair-grid bias (`loop_steps=1` passes `None`).
    pub loop_bias: Option<&'a WeavePairBias>,
    /// Split layer index (`SPLIT_LAYER = 16` at real checkpoint; tiny fixtures
    /// may override so tests exercise layer-16 intrinsic + layer-20 evo at
    /// small layer counts).
    pub split_layer: usize,
    /// Evoformer injection layer (`EVO_LAYER = 20` at real checkpoint).
    pub evo_layer: usize,
    /// Optional intrinsic branch hook (`use_intrinsic_pair_residual = true`).
    pub run_intrinsic: bool,
}

/// Backwards-compatible P3 entrypoint: backbone forward with no head feedback
/// (`loop_bias = None`, `evo = None`, `intrinsic = None`). Bit-identical to
/// [`forward_backbone_with_feedback`] when `evo` and `loop_bias` are `None`.
pub fn forward_backbone(
    w: &WeaveBackboneWeights,
    batch: &WeaveBatch,
    geo: &WeaveGeometry,
) -> Vec<Vec<f32>> {
    forward_backbone_inner(w, batch, geo, None, None).0
}

/// Full P4c slice-3 backbone forward: runs lower layers `0..split_layer`,
/// computes `IntrinsicPairBranch::compute_local` on pre-upper hidden states
/// `h_split` (subject to the exact `model.py` L2721 early-cross gate:
/// skipped when `eff_cross_start < split_layer`), then runs upper layers
/// `split_layer..num_layers` with layer-20 `EvoformerPairFeedback` pair-grid
/// bias injected into every layer `li >= evo_layer`'s cross attention, plus
/// optional `loop_bias`, followed by final RMSNorm.
pub fn forward_backbone_with_feedback(
    w: &WeaveBackboneWeights,
    head: Option<&super::types::WeaveHeadWeights>,
    batch: &WeaveBatch,
    geo: &WeaveGeometry,
    fb: &BackboneFeedback<'_>,
) -> BackboneOutput {
    let (hidden, pre_upper_hidden) = forward_backbone_inner(w, batch, geo, Some(fb), head);
    let n = batch.n_items();
    let item_mask: Vec<bool> = match fb.item_mask {
        Some(m) => m.to_vec(),
        None => vec![true; n],
    };
    let intrinsic_out = if fb.run_intrinsic {
        head.map(|hw| {
            // Exact `model.py` L2718-2735 (`intrinsic_from_split` at batch=1):
            // when `eff_cross_start < split_layer` (i.e. `n_items <= 4`),
            // early cross-start already mixed items into `h_split`, so
            // intrinsic is skipped (zeroed `z_local`, `active = false`).
            let cross_start = batch.eff_cross_start(fb.split_layer);
            let active = cross_start >= fb.split_layer;
            compute_intrinsic_local(hw, &pre_upper_hidden, batch, &item_mask, geo.hidden, active)
        })
    } else {
        None
    };
    BackboneOutput {
        hidden,
        pre_upper_hidden,
        intrinsic_out,
    }
}

#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
fn forward_backbone_inner(
    w: &WeaveBackboneWeights,
    batch: &WeaveBatch,
    geo: &WeaveGeometry,
    fb: Option<&BackboneFeedback<'_>>,
    _head: Option<&super::types::WeaveHeadWeights>,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let t = batch.token_ids.len();
    let n = geo.hidden;
    let hd = geo.head_dim;
    let q_dim = geo.q_dim();
    let kv_dim = geo.kv_dim();
    let heads = geo.n_heads;
    let kv_heads = geo.n_kv_heads;
    let group = heads / kv_heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let eps = RMS_EPS as f64;

    // Embedding lookup (no scaling — llama/qwen3 family law).
    let mut h = vec![0.0f32; t * n];
    for (p, &tok) in batch.token_ids.iter().enumerate() {
        let off = tok as usize * n;
        h[p * n..(p + 1) * n].copy_from_slice(&w.embed_tokens[off..off + n]);
    }

    // RoPE table (theta = 1e6; no freq factors).
    let rope = crate::rope::RopeFreqTable::new(ROPE_THETA, hd);
    let freqs = rope.as_slice();

    // Cross stats + per-block cross start (computed once).
    let (log_t_foreign, log_key_len, has_foreign) = batch.cross_stats();
    let split_layer = fb.map(|f| f.split_layer).unwrap_or(SPLIT_LAYER);
    let evo_layer = fb.map(|f| f.evo_layer).unwrap_or(EVO_LAYER);
    let cross_start = batch.eff_cross_start(split_layer);
    let item_mask_default: Vec<bool> = match fb.and_then(|f| f.item_mask) {
        Some(m) => m.to_vec(),
        None => vec![true; batch.n_items()],
    };

    // Per-position scratch, reused across layers.
    let mut x = vec![0.0f32; n];
    let mut q_all = vec![0.0f32; t * q_dim];
    let mut k = vec![0.0f32; kv_dim];
    let mut v = vec![0.0f32; kv_dim];
    let mut attn = vec![0.0f32; q_dim];
    let mut attn_out = vec![0.0f32; n];
    let mut mlp = vec![0.0f32; geo.mlp_hidden];
    let mut gate_buf = vec![0.0f32; geo.mlp_hidden];
    let mut up_buf = vec![0.0f32; geo.mlp_hidden];
    let mut down_out = vec![0.0f32; n];
    let mut k_cache = vec![0.0f32; t * kv_dim];
    let mut v_cache = vec![0.0f32; t * kv_dim];
    let mut scores = vec![0.0f32; t];
    let mut acc = vec![0.0f32; hd];

    let mut pre_upper_hidden: Option<Vec<Vec<f32>>> = None;
    let mut evo_bias: Option<WeavePairBias> = None;
    let loop_bias = fb.and_then(|f| f.loop_bias);

    for (li, lw) in w.layers.iter().enumerate() {
        if li == split_layer && pre_upper_hidden.is_none() {
            pre_upper_hidden = Some(
                (0..t)
                    .map(|p| h[p * n..(p + 1) * n].to_vec())
                    .collect(),
            );
        }

        // EvoformerPairFeedback at layer `evo_layer` (20): runs on
        // `layer.input_layernorm(h)` and injects into every layer `li >= evo_layer`
        // (`model.py` L2217-2220).
        if let Some(f) = fb
            && let Some(evo_w) = f.evo
            && li == evo_layer
            && evo_bias.is_none()
        {
            let h_ln: Vec<Vec<f32>> = (0..t)
                .map(|p| {
                    let mut row = h[p * n..(p + 1) * n].to_vec();
                    crate::types::rmsnorm_with_gamma_eps(&mut row, &lw.input_norm, eps);
                    row
                })
                .collect();
            evo_bias = compute_evo_feedback(evo_w, &h_ln, batch, f.mode_id, &item_mask_default, n);
        }

        // Phase A: norms + QKV + QK-norm + RoPE + K/V/Q store, per position.
        // Saving RoPE'd Q in `q_all` eliminates Phase B's redundant matmul + alloc.
        for p in 0..t {
            x.copy_from_slice(&h[p * n..(p + 1) * n]);
            crate::types::rmsnorm_with_gamma_eps(&mut x, &lw.input_norm, eps);
            let qp = &mut q_all[p * q_dim..(p + 1) * q_dim];
            crate::types::matmul(qp, &lw.attn_wq, &x, q_dim, n);
            crate::types::matmul(&mut k, &lw.attn_wk, &x, kv_dim, n);
            crate::types::matmul(&mut v, &lw.attn_wv, &x, kv_dim, n);
            for hi in 0..heads {
                crate::types::rmsnorm_with_gamma_eps(
                    &mut qp[hi * hd..(hi + 1) * hd],
                    &lw.q_norm,
                    eps,
                );
            }
            for hi in 0..kv_heads {
                crate::types::rmsnorm_with_gamma_eps(
                    &mut k[hi * hd..(hi + 1) * hd],
                    &lw.k_norm,
                    eps,
                );
            }
            crate::rope::apply_rope_with_freq(qp, &mut k, p, hd, freqs);
            k_cache[p * kv_dim..(p + 1) * kv_dim].copy_from_slice(&k);
            v_cache[p * kv_dim..(p + 1) * kv_dim].copy_from_slice(&v);
        }

        // Phase B: OWN + CROSS attention + o_proj + residual, per position.
        let cross_active = li >= cross_start;
        for p in 0..t {
            let q = &q_all[p * q_dim..(p + 1) * q_dim];
            let seg_q = batch.segment_ids[p];

            // OWN attention: same-segment + header keys, causal (kk <= p),
            // diagonal always visible. Sequential f32 fold (Issue 940).
            for hi in 0..heads {
                let qs = &q[hi * hd..(hi + 1) * hd];
                let kv_hi = hi / group;
                for s in scores[..=p].iter_mut() {
                    *s = f32::NEG_INFINITY;
                }
                let mut running_max = f32::NEG_INFINITY;
                for kk in 0..=p {
                    let same = batch.segment_ids[kk] == seg_q;
                    let is_hdr = batch.segment_ids[kk] == 0;
                    if !(same || is_hdr) {
                        continue;
                    }
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qs[d] * k_cache[kk * kv_dim + kv_hi * hd + d];
                    }
                    let s = dot * scale;
                    scores[kk] = s;
                    if s > running_max {
                        running_max = s;
                    }
                }
                acc[..hd].fill(0.0);
                let mut denom = 0.0f32;
                for kk in 0..=p {
                    let s = scores[kk];
                    if s == f32::NEG_INFINITY {
                        continue;
                    }
                    let e = (s - running_max).exp();
                    denom += e;
                    for d in 0..hd {
                        acc[d] += e * v_cache[kk * kv_dim + kv_hi * hd + d];
                    }
                }
                let inv = 1.0 / denom;
                for d in 0..hd {
                    attn[hi * hd + d] = acc[d] * inv;
                }
            }

            // CROSS attention (analytic sink + optional loop_bias & evo_bias
            // pair grids, `model.py` L830-859 + L250-253).
            if cross_active && seg_q > 0 {
                let ltf = log_t_foreign[p];
                let hf = has_foreign[p];
                for hi in 0..heads {
                    let qs = &q[hi * hd..(hi + 1) * hd];
                    let kv_hi = hi / group;
                    let mult = (1.5 * (lw.weave_ssmax_scale[hi] * ltf / 1.5).tanh()).exp();
                    for s in scores[..t].iter_mut() {
                        *s = f32::NEG_INFINITY;
                    }
                    let mut running_max = f32::NEG_INFINITY;
                    let mut any_foreign = false;
                    for kk in 0..t {
                        let seg_k = batch.segment_ids[kk];
                        let foreign = seg_k != seg_q && batch.cross_valid[kk];
                        if !foreign {
                            continue;
                        }
                        any_foreign = true;
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += qs[d] * k_cache[kk * kv_dim + kv_hi * hd + d];
                        }
                        let lb = lw.weave_len_bias[hi] * log_key_len[kk];
                        let mut s = dot * scale * mult - lb;
                        if let Some(lb_grid) = loop_bias {
                            s += lb_grid.at(seg_q, seg_k);
                        }
                        if let Some(eb_grid) = &evo_bias {
                            s += eb_grid.at(seg_q, seg_k);
                        }
                        scores[kk] = s;
                        if s > running_max {
                            running_max = s;
                        }
                    }
                    if !any_foreign || !hf {
                        continue;
                    }
                    acc[..hd].fill(0.0);
                    let mut denom = 0.0f32;
                    for kk in 0..t {
                        let s = scores[kk];
                        if s == f32::NEG_INFINITY {
                            continue;
                        }
                        let e = (s - running_max).exp();
                        denom += e;
                        for d in 0..hd {
                            acc[d] += e * v_cache[kk * kv_dim + kv_hi * hd + d];
                        }
                    }
                    let lse = running_max + denom.ln();
                    let nulls = &lw.weave_null_key[hi * hd..hi * hd + hd];
                    let mut s0_dot = 0.0f32;
                    for d in 0..hd {
                        s0_dot += qs[d] * nulls[d];
                    }
                    let s0 = s0_dot * scale * mult + lw.weave_null_cnt[hi] * ltf
                        - lw.weave_null_bias[hi];
                    // sigmoid(lse - s0) = 1 / (1 + exp(s0 - lse))
                    let alpha = (1.0 / (1.0 + (s0 - lse).exp())) * (hf as u32 as f32);
                    let gate = lw.weave_cross_gate[hi].tanh();
                    let inv = 1.0 / denom;
                    for d in 0..hd {
                        attn[hi * hd + d] += gate * alpha * acc[d] * inv;
                    }
                }
            }

            crate::types::matmul(&mut attn_out, &lw.attn_wo, &attn, n, q_dim);
            for i in 0..n {
                h[p * n + i] += attn_out[i];
            }
        }

        // Phase C: SwiGLU MLP per position.
        for p in 0..t {
            x.copy_from_slice(&h[p * n..(p + 1) * n]);
            crate::types::rmsnorm_with_gamma_eps(&mut x, &lw.post_attn_norm, eps);
            crate::types::matmul(&mut gate_buf, &lw.gate_proj, &x, geo.mlp_hidden, n);
            crate::types::matmul(&mut up_buf, &lw.up_proj, &x, geo.mlp_hidden, n);
            crate::types::swiglu(&mut mlp, &gate_buf, &up_buf);
            crate::types::matmul(&mut down_out, &lw.down_proj, &mlp, n, geo.mlp_hidden);
            for i in 0..n {
                h[p * n + i] += down_out[i];
            }
        }
    }

    let pre_upper = pre_upper_hidden.unwrap_or_else(|| {
        (0..t)
            .map(|p| h[p * n..(p + 1) * n].to_vec())
            .collect()
    });

    // Final RMSNorm per position.
    for p in 0..t {
        x.copy_from_slice(&h[p * n..(p + 1) * n]);
        crate::types::rmsnorm_with_gamma_eps(&mut x, &w.final_norm, eps);
        h[p * n..(p + 1) * n].copy_from_slice(&x);
    }
    let hidden = (0..t).map(|p| h[p * n..(p + 1) * n].to_vec()).collect();
    (hidden, pre_upper)
}
