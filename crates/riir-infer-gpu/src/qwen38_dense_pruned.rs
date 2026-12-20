//! Plan 622 T5.2 / T5.3 — the TokenGate pruned prefill + decode fold on the
//! dense METAL lane ([`Qwen38WgpuForward`], the qwen38 dense f16 posture the
//! Phase-5 decision routes the 27B Q8_0 dense family to on amo).
//!
//! A host-side composition over the forward's layer-range seams — no new
//! compute kernel. The only GPU-side change the lane needs is the RoPE
//! position / KV slot split ([`Qwen38WgpuForward::ingest_chunk_range_at`],
//! [`Qwen38WgpuForward::forward_token_range_at`]).
//!
//! # The CPU reference's laws, transcribed
//! (`riir_infer_core::deltanet::forward::prefill_qwen_deltanet_pruned_into`)
//!
//! - **Layers `<= L`** see the FULL prompt (stock positions, stock slots),
//!   so their GDN state and KV rows are the unpruned run's at any K.
//! - **The prune point**: the scorer reads the layer-L output rows (the
//!   residual entering L+1); `select_kept_into` keeps scaffold ∪ top-K
//!   (first-index ties, NaN worst) in ASCENDING original order.
//! - **Layers `> L`** see only kept rows: KV rows PACKED (`slot = kept
//!   rank`), each rotated at its ORIGINAL position; GDN layers scan kept rows
//!   in original order. Causality by slot == causality by kept order, so a
//!   kept query's softmax is the full softmax with pruned keys masked.
//! - **Logits** read the last kept row (scaffold: the original final token).
//! - **Decode fold (T2.3)**: step `s` runs layers `<= L` at the full clock
//!   (`slot = rope = T + s`) and layers `> L` at the packed slot clock
//!   (`slot = K' + s`) rotated at the full clock (`rope = T + s`).
//!
//! # Exactness
//!
//! - **K = full** keeps every row: kept = `0..T`, one contiguous RoPE run
//!   per chunk at the stock base — so the pruned call is BIT-identical to
//!   the stock forward CUT at `L` (the same range composition; pinned by
//!   `tests/plan622_dense_metal_pruned.rs`). Against the UNCUT
//!   `ingest` it carries only the documented cross-layer residual+norm
//!   fusion residual (the Issue 1260 range-seam law).
//!
//! # Honest scope (typed refusals, never silent)
//!
//! - `bucket = Some(_)` (the T2.2 pad-bias arm) is REFUSED: the dense Metal
//!   attention carries no per-key bias table, so pads would be live keys.
//! - The T3.3 arm-(a) mass tap is not offered: the scorer sees hidden rows
//!   only (arms (b)/(c)); the mass arm needs an attention tap this lane
//!   does not plumb.
//! - Wall-clock is NOT a claim of this module (Phase-5 decision: quality-only
//!   comparisons across devices). Ragged rows (a tail shorter than a chunk)
//!   ride the decode body one row at a time, exactly as stock `ingest` does.

use crate::qwen38_dense_cubecl::Qwen38WgpuForward;
use riir_infer_core::deltanet::forward::PrunedPrefillPlan;

/// The scorer seam: `(layer-L hidden rows [T × n_embd], scores out [T])` —
/// the CPU reference's [`riir_infer_core::deltanet::forward::PrunedScorer`]
/// minus the arm-(a) mass tap (see the module scope notes).
pub type DenseScorer<'a> = dyn FnMut(&[f32], &mut [f32]) + 'a;

/// The decode-fold clock after a pruned prefill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DensePrunedClock {
    /// `L`: the last layer that saw the full prompt.
    pub prune_at_layer: usize,
    /// `T`: the full prompt length (the rotation clock + layers `<= L` slots).
    pub full_len: usize,
    /// `K'`: the kept row count (layers `> L` slots).
    pub packed_len: usize,
    /// Decode steps taken since the prefill.
    pub step: usize,
}

/// Plan 622 T5.2 — pruned prefill of `tokens` on a ZEROED forward state.
/// Returns the last-kept-row logits `[vocab]` and the decode clock.
/// `plan.kept` / `plan.scores` / `plan.real_len` / `plan.padded_len` are
/// written exactly as the CPU reference writes them.
pub fn prefill_pruned(
    fwd: &mut Qwen38WgpuForward,
    tokens: &[u32],
    plan: &mut PrunedPrefillPlan,
    scorer: &mut DenseScorer<'_>,
) -> Result<(Vec<f32>, DensePrunedClock), String> {
    let n_layers = fwd.n_layers();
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
            "prefill_pruned: bucket (T2.2 pad-bias) is refused on the dense Metal lane — \
             no per-key bias table, pads would be live keys"
                .into(),
        );
    }
    if t > fwd.max_ctx() {
        return Err(format!(
            "prefill_pruned: prompt {t} exceeds ctx {}",
            fwd.max_ctx()
        ));
    }
    let chunk = fwd.chunk_tokens();

    // Phase A — layers 0..=L over the FULL prompt (stock clock), collecting
    // the layer-L output rows. Full chunks ride the chunk pass, the ragged
    // tail the decode body — the stock `ingest` split.
    let below = 0..l + 1;
    let mut hidden = Vec::with_capacity(t * e);
    let mut p = 0usize;
    while t - p >= chunk {
        fwd.ingest_chunk_range(&tokens[p..p + chunk], p, below.clone())?;
        hidden.extend_from_slice(&fwd.chunk_hidden()?);
        p += chunk;
    }
    for (i, &tok) in tokens[p..].iter().enumerate() {
        fwd.forward_token_range(tok, p + i, below.clone())?;
        hidden.extend_from_slice(&fwd.token_hidden()?);
    }
    debug_assert_eq!(hidden.len(), t * e);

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

    // Phase B — layers L+1.. over the PACKED kept rows: slot = kept rank,
    // rotation = original position.
    let above = l + 1..n_layers;
    let mut rows = Vec::with_capacity(chunk * e);
    let mut toks = Vec::with_capacity(chunk);
    let mut logits = None;
    let mut j = 0usize;
    while k - j >= chunk {
        rows.clear();
        toks.clear();
        for &src in &plan.kept[j..j + chunk] {
            rows.extend_from_slice(&hidden[src * e..(src + 1) * e]);
            toks.push(tokens[src]);
        }
        fwd.set_chunk_hidden(&rows)?;
        fwd.ingest_chunk_range_at(&toks, j, &plan.kept[j..j + chunk], above.clone())?;
        j += chunk;
        if j == k {
            logits = Some(fwd.chunk_logits());
        }
    }
    while j < k {
        let src = plan.kept[j];
        fwd.set_token_hidden(&hidden[src * e..(src + 1) * e])?;
        fwd.forward_token_range_at(tokens[src], j, src, above.clone())?;
        j += 1;
        if j == k {
            logits = Some(fwd.token_logits());
        }
    }
    let logits = logits.expect("k > 0 produced a final row");
    Ok((
        logits,
        DensePrunedClock {
            prune_at_layer: l,
            full_len: t,
            packed_len: k,
            step: 0,
        },
    ))
}

/// Plan 622 T5.3 — one decode step after [`prefill_pruned`]: layers `<= L`
/// at the full clock, layers `> L` at the packed slot clock rotated at the
/// full clock. Returns the step's logits `[vocab]` and advances the clock.
pub fn decode_pruned_step(
    fwd: &mut Qwen38WgpuForward,
    clock: &mut DensePrunedClock,
    token: u32,
) -> Result<Vec<f32>, String> {
    let n_layers = fwd.n_layers();
    let l = clock.prune_at_layer;
    let full = clock.full_len + clock.step;
    let slot = clock.packed_len + clock.step;
    fwd.forward_token_range(token, full, 0..l + 1)?;
    fwd.forward_token_range_at(token, slot, full, l + 1..n_layers)?;
    clock.step += 1;
    Ok(fwd.token_logits())
}
