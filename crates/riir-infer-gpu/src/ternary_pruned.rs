//! Plan 622 T5.4 — the TokenGate pruned prefill on the ternary CUDA/CubeCL
//! lane ([`TernaryDeltanetGpuForward`], the census's league side), the
//! dense-Metal T5.2 composition ([`crate::qwen38_dense_pruned`]) transposed
//! onto the Plan-623 stage seam.
//!
//! A host-side composition over the forward's stage seams — no new compute
//! kernel. The only GPU-side change the lane needs is the RoPE-position
//! split ([`TernaryDeltanetGpuForward::prefill_range_chunk_at`]: packed KV
//! slots + per-row ORIGINAL rotation positions via the existing
//! `launch_run` per contiguous kept run — the dense lane's shape).
//!
//! # The CPU reference's laws, transcribed
//! (`riir_infer_core::deltanet::forward::prefill_qwen_deltanet_pruned_into`)
//!
//! - **Layers `<= L`** see the FULL prompt (stock positions, stock slots),
//!   so their GDN state and KV rows are the unpruned run's at any K.
//! - **The prune point** (host): the scorer reads the layer-L output rows
//!   (the residual entering L+1); `select_kept_into` keeps scaffold ∪
//!   top-K (first-index ties, NaN worst) in ASCENDING original order.
//! - **Layers `> L`** see only kept rows: KV rows PACKED (`slot = kept
//!   rank` — `base_pos` of the stage call is the packed rank base), each
//!   rotated at its ORIGINAL position; GDN layers scan the packed rows in
//!   original order (with no bucket there ARE no pad rows, so the staged
//!   body's row-local GDN/FFN work over exactly the packed rows matches the
//!   CPU's real-row semantics by construction). Causality by slot ==
//!   causality by kept order, so a kept query's softmax is the full-prefill
//!   softmax with the pruned keys masked out.
//! - **Logits** read the last kept row (scaffold: the original final token
//!   — the selector refuses a dropped final token).
//!
//! # Exactness
//!
//! - **K = full** keeps every row: kept = `0..T`, one contiguous RoPE run
//!   at stock positions — the pruned call is BIT-identical to the stock
//!   staged cut at `L` (the same range composition; pinned by
//!   `tests/plan622_ternary_cuda_pruned.rs`). The uncut 1-box residual is
//!   reported and bounded by the same gate (the Issue-1260 law).
//!
//! # Honest scope (typed refusals, never silent)
//!
//! - `bucket = Some(_)` (the T2.2 pad-bias arm) is REFUSED on this lane's
//!   v1: pads would be live keys in the staged attention (no pad-bias
//!   wiring) AND the bucketed GDN stop (`real_len` under the recurrence)
//!   has no staged seam. The dense-Metal lane carries the same refusal;
//!   the kb-session pad-bias arm is the named follow-up (issue 1353 T-A).
//! - The batched attention arm is REQUIRED (`PREFILL_ATTENTION_BATCHED`,
//!   default-on — the stage entry panics typed otherwise).
//! - The T3.3 arm-(a) mass tap is not offered: the scorer sees hidden rows
//!   only (arms (b)/(c)).
//! - Decode fold (T5.3 / issue 1353 T-B) is a separate seam — this module
//!   is prefill-only (the clock struct records the state for it).
//! - Wall-clock is NOT a claim of this module (Phase-5 decision:
//!   quality-only comparisons across devices).

use crate::ternary_deltanet_gpu_forward::TernaryDeltanetGpuForward;
use riir_infer_core::deltanet::forward::PrunedPrefillPlan;
use riir_infer_core::multi_host::LayerRange;

/// The scorer seam: `(layer-L hidden rows [T × n_embd], scores out [T])` —
/// the CPU reference's [`riir_infer_core::deltanet::forward::PrunedScorer`]
/// minus the arm-(a) mass tap (see the module scope notes).
pub type TernaryScorer<'a> = dyn FnMut(&[f32], &mut [f32]) + 'a;

/// The decode-fold clock after a pruned prefill (T5.3's input, recorded —
/// the fold itself is issue 1353 T-B).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TernaryPrunedClock {
    /// `L`: the last layer that saw the full prompt.
    pub prune_at_layer: usize,
    /// `T`: the full prompt length (the rotation clock + layers `<= L` slots).
    pub full_len: usize,
    /// `K'`: the kept row count (layers `> L` slots).
    pub packed_len: usize,
    /// Decode steps taken since the prefill.
    pub step: usize,
}

/// Plan 622 T5.4 — pruned prefill of `tokens` on a ZEROED forward state
/// (call [`TernaryDeltanetGpuForward::reset_state`] first — the state is
/// carried, never zeroed, by this module). Returns the last-kept-row logits
/// `[vocab]` and the decode clock. `plan.kept` / `plan.scores` /
/// `plan.real_len` / `plan.padded_len` are written exactly as the CPU
/// reference writes them.
pub fn prefill_pruned(
    fwd: &mut TernaryDeltanetGpuForward,
    tokens: &[usize],
    plan: &mut PrunedPrefillPlan,
    scorer: &mut TernaryScorer<'_>,
) -> Result<(Vec<f32>, TernaryPrunedClock), String> {
    let n_layers = fwd.config.n_layer;
    let l = plan.prune_at_layer;
    let t = tokens.len();
    let e = fwd.config.n_embd;
    if t == 0 {
        return Err("prefill_pruned: empty prompt".into());
    }
    if l + 1 >= n_layers {
        return Err(format!(
            "prefill_pruned: prune_at_layer {l} must leave a layer above it (have {n_layers})"
        ));
    }
    if plan.bucket.is_some() {
        return Err(
            "prefill_pruned: bucket (T2.2 pad-bias) is refused on the ternary staged lane v1 — \
             no pad-bias wiring in the staged attention, and the bucketed GDN stop has no \
             staged seam; pass the kept rows unpadded (the dense-Metal lane carries the \
             same refusal; the kb-session arm is the named follow-up)"
                .into(),
        );
    }
    if t > fwd.config.block_size {
        return Err(format!(
            "prefill_pruned: prompt {t} exceeds block_size {} (the KV caches are allocated \
             at block_size rows)",
            fwd.config.block_size
        ));
    }
    let cap = crate::ternary_deltanet_gpu_forward::prefill_chunk_max_pub()
        .min(t)
        .max(1);

    // Phase A — layers 0..=L over the FULL prompt (stock clock), collecting
    // the layer-L output rows. Full chunks ride the chunk pass, the ragged
    // tail its own call — the stock chunk-driver split. `prompt_len` stays
    // the WHOLE prompt's length (the attention-arm gates key on it).
    let below = LayerRange::new(0, (l + 1) as u32);
    let mut hidden = Vec::with_capacity(t * e);
    let mut p = 0usize;
    while t - p >= cap {
        let rows = fwd.prefill_range_chunk(&tokens[p..p + cap], None, p, t, below, false);
        hidden.extend_from_slice(&rows);
        p += cap;
    }
    if p < t {
        let rows = fwd.prefill_range_chunk(&tokens[p..], None, p, t, below, false);
        hidden.extend_from_slice(&rows);
    }
    debug_assert_eq!(hidden.len(), t * e, "phase A hidden row count");

    // The prune point (host): score, select (the CPU reference's selector).
    plan.scores.clear();
    plan.scores.resize(t, 0.0);
    scorer(&hidden, &mut plan.scores);
    riir_infer_core::tokengate::select_kept_into(
        &plan.scores,
        plan.n_sink,
        plan.keep_prunable,
        &mut plan.kept,
    );
    let k = plan.kept.len();
    plan.real_len = k;
    plan.padded_len = k;
    if k == 0 || plan.kept[k - 1] != t - 1 {
        return Err("prefill_pruned: the selector dropped the final token (scaffold law)".into());
    }

    // Phase B — layers L+1.. over the PACKED kept rows: slot = kept rank
    // (the stage's base_pos), rotation = original position. One call when
    // the kept run fits the chunk cap; ascending chunks otherwise (state +
    // KV carry across calls exactly as the chunk driver's do).
    let above = LayerRange::new((l + 1) as u32, n_layers as u32);
    let mut logits = None;
    let mut j = 0usize;
    while j < k {
        let c = cap.min(k - j);
        let mut rows = Vec::with_capacity(c * e);
        for &src in &plan.kept[j..j + c] {
            rows.extend_from_slice(&hidden[src * e..(src + 1) * e]);
        }
        let last = j + c == k;
        let out = fwd.prefill_range_chunk_at(&rows, j, t, above, last, &plan.kept[j..j + c]);
        if last {
            logits = Some(out);
        }
        j += c;
    }
    let logits = logits.expect("k > 0 produced a final chunk");
    Ok((
        logits,
        TernaryPrunedClock {
            prune_at_layer: l,
            full_len: t,
            packed_len: k,
            step: 0,
        },
    ))
}

/// Plan 622 T5.4/T-B (the issue-1353 decode fold) — one decode step after
/// [`prefill_pruned`]: layers `<= L` at the full clock (`slot = rope =
/// T + s`), layers `> L` at the packed slot clock (`slot = K' + s`)
/// rotated at the full clock — the T2.3 CPU reference's band split, riding
/// the existing layer-range decode seam (`forward_range_dispatch` does NOT
/// advance `pos`; the composition schedules each window's clock) and the
/// decode rope override. Returns the step's logits `[vocab]` and advances
/// the clock.
pub fn decode_pruned_step(
    fwd: &mut TernaryDeltanetGpuForward,
    clock: &mut TernaryPrunedClock,
    weights: &riir_infer_core::deltanet::ternary_weights::QwenDeltaNetTernaryWeights,
    token: usize,
) -> Result<Vec<f32>, String> {
    let n_layers = fwd.config.n_layer;
    let l = clock.prune_at_layer;
    if l + 1 >= n_layers {
        return Err(format!(
            "decode_pruned_step: prune layer {l} leaves no layer above (have {n_layers})"
        ));
    }
    let full = clock.full_len + clock.step;
    let slot = clock.packed_len + clock.step;
    use riir_infer_core::multi_host::LayerRange;
    // Layers <= L at the full clock. set_pos BEFORE the window: the decode
    // body's KV append + causal range read self.pos.
    fwd.set_pos(full);
    fwd.set_input_token(weights, token);
    fwd.forward_range_dispatch(LayerRange::new(0, (l + 1) as u32));
    // Layers > L at the packed slot clock, rope at the full clock. The
    // fresh-input mark carries: the first window consumed nothing (a stage
    // body consumes at entry) — actually BOTH windows consume-fresh, so the
    // second needs its input re-marked; `mark_x_as_input` is the declared
    // authority for "x still holds this step's input".
    fwd.set_pos(slot);
    fwd.mark_x_as_input();
    fwd.set_decode_rope_pos(Some(full));
    fwd.forward_range_dispatch(LayerRange::new((l + 1) as u32, n_layers as u32));
    fwd.set_decode_rope_pos(None);
    clock.step += 1;
    Ok(fwd.read_logits())
}
