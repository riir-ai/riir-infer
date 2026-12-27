//! Issue 1356 T3/T4 on the packed ternary body: the read-depth substitution
//! and the KV-write lesion that `kv_read_census` arms.
//!
//! The dense body dispatches both at its attention call site. The ternary
//! per-layer body only sees its own KV cache, and a substituted read needs a
//! second layer's cache, so the dispatch sits in the main loop instead (the
//! `flashmemory` body precedent): an armed layer runs here end to end, every
//! other layer runs the incumbent body.
//!
//! One attention step serves both interventions. Q/K/V, QK-norm, `RoPE`,
//! store, gating and the folded output projection repeat
//! `forward_attention_layer_ternary`; the self-map control pins that copy to
//! the incumbent bit for bit.

use katgpt_core::{TernaryFfnHook, TernaryMatvecHook};

use super::forward::{AttentionLayerScratch, HybridForwardScratch, effective_rotary_dim};
use super::rotation::{TernaryRotationConfig, rotate_forward_inplace};
use super::ternary_forward::{bitlinear, bitlinear_n, ternary_post_attention_tail};
use super::ternary_weights::DeltaNetTernaryLayerWeights;
use crate::rope::RopeFreqTable;
use crate::transformer::KVCache;
use crate::types::{Config, rmsnorm_with_gamma_eps};

/// What the step changes relative to the incumbent.
enum Intervention<'a> {
    /// Attention reads this level's rows; `None` reads the layer's own.
    ReadFrom(Option<&'a KVCache>),
    /// The computed K/V rows are zeroed before the store.
    WriteZero,
    /// The computed K/V rows are replaced by these before the store.
    WriteMean { k: &'a [f32], v: &'a [f32] },
}

/// Runs the whole layer when the census armed it and returns `true`.
/// Returns `false` without touching anything otherwise. A lesion wins over a
/// substitution, as in the dense dispatch.
#[allow(clippy::too_many_arguments)] // the forward seam's own shape
pub(super) fn maybe_kv_read_layer_ternary(
    x: &mut [f32],
    layer: &DeltaNetTernaryLayerWeights,
    layers: &mut [KVCache],
    pos: usize,
    layer_idx: usize,
    config: &Config,
    scratch: &mut HybridForwardScratch,
    rope_freq: &RopeFreqTable,
    rotation: Option<&TernaryRotationConfig>,
    hook: Option<&dyn TernaryMatvecHook>,
    ffn_hook: Option<&dyn TernaryFfnHook>,
) -> bool {
    let lesion = scratch
        .write_lesion
        .as_ref()
        .and_then(|st| st.lesions.iter().position(|e| e.layer == layer_idx));
    let kept = scratch
        .read_depth
        .as_ref()
        .and_then(|st| st.map.get(layer_idx).copied().flatten());
    if lesion.is_none() && kept.is_none() {
        return false;
    }

    let n = config.n_embd;
    let x = &mut x[..n];
    scratch.residual[..n].copy_from_slice(x);
    rmsnorm_with_gamma_eps(x, &layer.input_norm, config.rms_norm_eps);

    let attention = &mut scratch.attention;
    let rotation_buf = &mut scratch.rotation_buf;
    let mut step = |own: &mut KVCache, what: Intervention<'_>| {
        attention_step(
            x,
            layer,
            own,
            what,
            pos,
            config,
            rope_freq,
            attention,
            hook,
            rotation,
            rotation_buf,
        );
    };
    if let (Some(i), Some(st)) = (lesion, scratch.write_lesion.as_mut()) {
        let e = &st.lesions[i];
        let what = if e.zero {
            Intervention::WriteZero
        } else {
            Intervention::WriteMean {
                k: &e.mean_k,
                v: &e.mean_v,
            }
        };
        step(&mut layers[layer_idx], what);
        st.events += 1;
    } else if let (Some(kept), Some(st)) = (kept, scratch.read_depth.as_mut()) {
        assert!(
            kept < layers.len(),
            "read-depth plan maps layer {layer_idx} to kept {kept} out of range ({})",
            layers.len()
        );
        if kept == layer_idx {
            step(&mut layers[layer_idx], Intervention::ReadFrom(None));
        } else if layer_idx < kept {
            let (left, right) = layers.split_at_mut(kept);
            step(
                &mut left[layer_idx],
                Intervention::ReadFrom(Some(&right[0])),
            );
        } else {
            let (left, right) = layers.split_at_mut(layer_idx);
            step(&mut right[0], Intervention::ReadFrom(Some(&left[kept])));
        }
        st.events += 1;
    }

    // `sink_audit` is implied by `kv_read_census`: same capture point as the
    // incumbent body, post-RoPE Q after the attention step.
    if let Some(cap) = scratch.sink_audit_q.as_mut() {
        cap.capture(layer_idx, &scratch.attention.q_buf);
    }
    ternary_post_attention_tail(x, layer, config, scratch, rotation, hook, ffn_hook);
    true
}

#[allow(clippy::too_many_arguments)] // the incumbent's own shape
fn attention_step(
    x: &mut [f32],
    layer: &DeltaNetTernaryLayerWeights,
    own: &mut KVCache,
    what: Intervention<'_>,
    pos: usize,
    config: &Config,
    rope_freq: &RopeFreqTable,
    scratch: &mut AttentionLayerScratch,
    hook: Option<&dyn TernaryMatvecHook>,
    rotation: Option<&TernaryRotationConfig>,
    rotation_buf: &mut [f32],
) {
    #[cfg(feature = "scale_invariant_attn")]
    assert!(
        scratch.scale_invariant.is_none(),
        "the KV-read census prices the plain softmax read; do not arm the scale-invariant session with it"
    );
    let n_embd = config.n_embd;
    let n_head = config.n_head;
    let n_kv = config.n_kv_head;
    let hd = config.head_dim;
    let q_dim = n_head * hd;
    let kvd = n_kv * hd;
    let rotary_dim = effective_rotary_dim(config);

    // 1. Q (+gate), K, V over the once-rotated input.
    let x_qkv: &[f32] = match rotation {
        Some(rot) => {
            rotation_buf[..n_embd].copy_from_slice(&x[..n_embd]);
            rotate_forward_inplace(
                &mut rotation_buf[..n_embd],
                rot.signs_for_width(n_embd),
                rot.block_size,
            );
            &rotation_buf[..n_embd]
        }
        None => &x[..n_embd],
    };
    bitlinear_n(
        [
            &mut scratch.qg_buf[..],
            &mut scratch.k_buf[..],
            &mut scratch.v_buf[..],
        ],
        [&layer.attn_wq, &layer.attn_wk, &layer.attn_wv],
        x_qkv,
        hook,
    );
    for h in 0..n_head {
        let src = h * 2 * hd;
        let dst = h * hd;
        scratch.q_buf[dst..dst + hd].copy_from_slice(&scratch.qg_buf[src..src + hd]);
        scratch.gate_buf[dst..dst + hd].copy_from_slice(&scratch.qg_buf[src + hd..src + 2 * hd]);
    }

    // 2. QK-norm.
    let eps = config.rms_norm_eps;
    for q in scratch.q_buf[..q_dim].chunks_exact_mut(hd) {
        rmsnorm_with_gamma_eps(q, &layer.attn_q_norm, eps);
    }
    for k in scratch.k_buf[..kvd].chunks_exact_mut(hd) {
        rmsnorm_with_gamma_eps(k, &layer.attn_k_norm, eps);
    }

    // 3. RoPE.
    if rotary_dim == hd {
        crate::rope::apply_rope_with_freq(
            &mut scratch.q_buf,
            &mut scratch.k_buf,
            pos,
            hd,
            rope_freq.as_slice(),
        );
    } else {
        crate::rope::apply_partial_rope_with_freq(
            &mut scratch.q_buf,
            &mut scratch.k_buf,
            pos,
            hd,
            rotary_dim,
            rope_freq.as_slice(),
        );
    }

    // 4. The write half of the intervention, then the store.
    match what {
        Intervention::ReadFrom(_) => {}
        Intervention::WriteZero => {
            scratch.k_buf[..kvd].fill(0.0);
            scratch.v_buf[..kvd].fill(0.0);
        }
        Intervention::WriteMean { k, v } => {
            // `copy_from_slice` panics on a torn calibration row.
            scratch.k_buf[..kvd].copy_from_slice(k);
            scratch.v_buf[..kvd].copy_from_slice(v);
        }
    }
    let row = pos * kvd..(pos + 1) * kvd;
    own.key[row.clone()].copy_from_slice(&scratch.k_buf[..kvd]);
    own.value[row].copy_from_slice(&scratch.v_buf[..kvd]);

    // 5. Attention over the read level's rows.
    let read: &KVCache = match what {
        Intervention::ReadFrom(Some(kept)) => kept,
        _ => own,
    };
    scratch.attn_out[..q_dim].fill(0.0);
    // SAFETY: the incumbent's contract. Both caches come from one
    // `HybridCache`, whose full-attention layers share `kvd` and capacity,
    // and the store above bounds-checked `pos`.
    unsafe {
        crate::transformer::attention_heads_parallel_bias(
            &scratch.q_buf,
            &read.key,
            &read.value,
            &mut scratch.attn_out,
            &mut scratch.head_scores,
            n_head,
            n_kv,
            kvd,
            hd,
            pos + 1,
            1.0 / (hd as f32).sqrt(),
            0.0,
            config.block_size,
            None,
        );
    }

    // 6–7. Output gating, then the folded output projection.
    for i in 0..q_dim {
        scratch.attn_out[i] *= crate::simd::fast_sigmoid(scratch.gate_buf[i]);
    }
    if let Some(rot) = rotation {
        rotate_forward_inplace(
            &mut scratch.attn_out[..q_dim],
            rot.signs_for_width(q_dim),
            rot.block_size,
        );
    }
    bitlinear(
        &mut x[..n_embd],
        &layer.attn_wo,
        &scratch.attn_out[..q_dim],
        hook,
    );
}
