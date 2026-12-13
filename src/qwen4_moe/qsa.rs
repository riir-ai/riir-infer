//! Qwen4 Sparse Attention (QSA) — the CPU-reference full-attention layer with
//! its MQA token indexer (Issue 1305 T2).
//!
//! Transcription authority: HuggingFace `transformers`
//! `models/qwen4_moe/modeling_qwen4_moe.py` (Apache-2.0; the classes
//! `Qwen4MoeTextAttention`, `Qwen4MoeTextQSAIndexer` and
//! `select_compression_indices`, fetched 2026-12-10), cross-checked against
//! the pack author's serving engine
//! (exllamav3 `modules/qsa_indexer.py`, whose module doc pins the same law:
//! raw 128-D index keys cached unnormed and unroped; every COMPLETE
//! `compress_ratio` block of raw keys is mean-pooled in fp32, RMS-normed, and
//! roped at the block's START position; block scores = relu(q·k) summed over
//! the index heads / sqrt(head_dim); each query keeps the top
//! `token_budget / compress_ratio` blocks plus, always, the incomplete tail).
//!
//! Layer shape (35B): 16 Q heads / 2 KV heads × 256, partial RoPE 64/256 at
//! theta 1e7 (mrope collapses to plain partial rope for text-only — all three
//! mrope position dims carry the same position, so the interleaved T/H/W
//! recomposition is uniform), q/k RMSNorm per head with **1-centered** gamma
//! (`weight = 1 + raw`, HF `Qwen4MoeTextRMSNorm` — zero-init weights read as
//! plain RMSNorm), and a fused per-head output gate: `q_proj` emits
//! `[q | gate]` per head (the same per-head-contiguous layout the qwen35
//! substrate already pins — the HF `view(..., -1, head_dim * 2)` +
//! `chunk(2, dim=-1)` convention, NOT a flat q-then-gate split), gate applied
//! as `sigmoid` AFTER softmax-attention, BEFORE `o_proj`.
//!
//! Indexer (per layer): `index_qk_proj` emits `index_n_heads` query heads +
//! `indexer_kv_heads` (1) shared key head × `indexer_head_dim`. Queries are
//! normed (1-centered) and partially roped at the query position; raw keys are
//! cached un-normed/un-roped, grouped `compress_ratio`-at-a-time into
//! compressed keys (fp32 mean → norm → group-start rope) that are scored
//! `relu(q·k)` summed over heads / √head_dim; each query attends the top
//! `budget/compress_ratio` groups expanded to their token slots PLUS the
//! always-selected incomplete tail (the most recent `count % ratio` tokens).
//!
//! Decode-step scope (the T2 reference lane): one token per call, positions
//! strictly sequential from 0, batch 1, no padding and no packed sequences —
//! the packed-sequence logic of HF `select_compression_indices`
//! (`first_group`, cumulative-mask rank remap) reduces to identity here and is
//! documented, not carried. Prefill is a later lane leg (the GLM5 wrapper
//! precedent: decode first, chunked prefill its own leg).
//!
//! Determinism (Issue-940 law): every reduction folds sequentially in
//! ascending index order; the top-k group selection breaks ties to the FIRST
//! (lowest) index — HF `torch.topk` leaves ties unspecified, so the reference
//! pins its own law and discloses it. The step is allocation-free after
//! construction: every buffer lives in [`QsaScratch`] / [`QsaState`] with
//! preallocated capacities (the group/score buffers are sized to the caller's
//! `max_positions` bound at construction).

use crate::qwen4_moe::Qwen4TextConfig;
use crate::qwen4_moe::forward::{matvec, rmsnorm_1centered};
use crate::qwen4_moe::vendor::{QsaVendorLinears, vendor_site_forward_into};
use crate::rope::{RopeFreqTable, apply_partial_rope_with_freq};

// ---------------------------------------------------------------------------
// Per-layer state
// ---------------------------------------------------------------------------

/// Decode state for one QSA layer: the token KV cache, the compressed index
/// blocks, and the always-selected incomplete tail.
pub struct QsaState {
    /// Tokens cached so far (== the next write slot, 0-based).
    pub count: usize,
    /// Key cache `[count × kv_dim]` (post-norm, post-rope), bounded
    /// `[max_positions × kv_dim]` — positional slots, no growth (the
    /// Issue-929 bounded-cache law).
    pub k: Vec<f32>,
    /// Value cache, same shape law.
    pub v: Vec<f32>,
    /// Compressed index keys (normed + group-start roped), one
    /// `index_head_dim` row per COMPLETE block. Bounded
    /// `[max_positions/ratio × index_head_dim]`, filled left to right.
    pub groups: Vec<f32>,
    /// Complete-group count (`groups.len() / index_head_dim`).
    pub n_groups: usize,
    /// The incomplete tail's RAW index keys (un-normed, un-roped — they pool
    /// into the next block): at most `ratio − 1` rows.
    pub tail_k: Vec<f32>,
    /// The tail's positions (ascending; `tail_k[i]` sits at `tail_pos[i]`).
    pub tail_pos: Vec<usize>,
}

impl QsaState {
    pub(crate) fn new(
        index_head_dim: usize,
        ratio: usize,
        kv_dim: usize,
        max_positions: usize,
    ) -> Self {
        let max_groups = max_positions / ratio + 1;
        Self {
            count: 0,
            k: vec![0.0; max_positions * kv_dim],
            v: vec![0.0; max_positions * kv_dim],
            groups: vec![0.0; max_groups * index_head_dim],
            n_groups: 0,
            tail_k: vec![0.0; ratio * index_head_dim],
            tail_pos: Vec::with_capacity(ratio),
        }
    }

    /// Zero everything in place (the per-sequence reset; capacities keep).
    pub(crate) fn reset(&mut self) {
        self.count = 0;
        self.k.fill(0.0);
        self.v.fill(0.0);
        self.groups.fill(0.0);
        self.n_groups = 0;
        self.tail_k.fill(0.0);
        self.tail_pos.clear();
    }
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

/// One QSA layer's weights (f32 rows, row-major `[out, in]`).
///
/// `q_proj` carries the fused per-head gate: `[n_head × 2 × head_dim, hidden]`,
/// each head's rows laid out `[q(head_dim) | gate(head_dim)]`.
pub struct QsaLayerWeights {
    pub q_proj: Vec<f32>,
    pub k_proj: Vec<f32>,
    pub v_proj: Vec<f32>,
    pub o_proj: Vec<f32>,
    /// 1-centered RMSNorm raw gammas, per head: `[head_dim]` each.
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    /// Indexer projection: `[(index_n_heads + index_kv_heads) ×
    /// index_head_dim, hidden]`, queries first, then the shared key head(s)
    /// (the HF split order).
    pub index_qk_proj: Vec<f32>,
    /// Indexer norms, 1-centered raw gammas `[index_head_dim]` each.
    pub index_q_norm: Vec<f32>,
    pub index_k_norm: Vec<f32>,
    /// The vendor-exact T2 arms for this layer's five EXL3 projections
    /// (plan 643 stage-1 wiring; armed together at load, all-or-none — see
    /// [`QsaVendorLinears`] for the per-site C dtypes). `None` = the f32
    /// reference at every site.
    pub vendor: Option<QsaVendorLinears>,
}

impl QsaLayerWeights {
    /// Row-count sanity for every tensor (loud, named).
    pub fn validate_shapes(&self, cfg: &Qwen4TextConfig) -> Result<(), String> {
        let d = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let idx_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let checks = [
            ("q_proj", self.q_proj.len(), q_dim * 2 * d),
            ("k_proj", self.k_proj.len(), kv_dim * d),
            ("v_proj", self.v_proj.len(), kv_dim * d),
            ("o_proj", self.o_proj.len(), d * q_dim),
            ("q_norm", self.q_norm.len(), cfg.head_dim),
            ("k_norm", self.k_norm.len(), cfg.head_dim),
            ("index_qk_proj", self.index_qk_proj.len(), idx_dim * d),
            (
                "index_q_norm",
                self.index_q_norm.len(),
                cfg.indexer_head_dim,
            ),
            (
                "index_k_norm",
                self.index_k_norm.len(),
                cfg.indexer_head_dim,
            ),
        ];
        for (name, got, want) in checks {
            if got != want {
                return Err(format!(
                    "qsa {name}: {got} element(s), expected {want} (shape mismatch)"
                ));
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Group selection
// ---------------------------------------------------------------------------

/// Select the top `k` groups by score into `sel` (ascending group order).
///
/// Tie law (pinned, disclosed): a strictly-greater scan keeps the FIRST
/// (lowest) index on equal scores. `sel` is caller-owned scratch, cleared
/// here; entries are `(score, group)` descending by score — the caller sorts
/// by group for the expansion below.
fn select_top_groups(scores: &[f32], k: usize, sel: &mut Vec<(f32, usize)>) {
    sel.clear();
    for (g, &s) in scores.iter().enumerate() {
        if sel.len() < k {
            let pos = sel.partition_point(|&(gs, _): &(f32, usize)| gs >= s);
            sel.insert(pos, (s, g));
        } else if s > sel[k - 1].0 {
            let pos = sel.partition_point(|&(gs, _): &(f32, usize)| gs >= s);
            sel.insert(pos, (s, g));
            sel.pop();
        }
    }
}

// ---------------------------------------------------------------------------
// Scratch
// ---------------------------------------------------------------------------

/// Per-step scratch for the QSA layer. Capacities derive from the config and
/// the run's `max_positions` bound at construction; [`forward_qsa_step`]
/// allocates nothing.
pub struct QsaScratch {
    qg: Vec<f32>,
    q: Vec<f32>,
    gate: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    idx_qk: Vec<f32>,
    idx_q: Vec<f32>,
    idx_k_raw: Vec<f32>,
    /// Indexer scores over the complete groups (max-positions sized).
    scores: Vec<f32>,
    /// Top-group selection pairs (scratch for [`select_top_groups`]).
    sel_pairs: Vec<(f32, usize)>,
    /// The selected cache positions, ascending (the attention window).
    pub selected: Vec<usize>,
    /// The pooled block key (norm + rope happen in place here).
    pooled: Vec<f32>,
    /// Per-head attention scores over the selected window.
    attn_scores: Vec<f32>,
    attn_out: Vec<f32>,
}

impl QsaScratch {
    pub fn new(cfg: &Qwen4TextConfig, max_positions: usize) -> Self {
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let idx_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let max_groups = max_positions / cfg.indexer_compress_ratio + 1;
        let budget = cfg.indexer_budget
            + cfg.indexer_compress_ratio
            + cfg.indexer_budget / cfg.indexer_compress_ratio;
        Self {
            qg: vec![0.0; q_dim * 2],
            q: vec![0.0; q_dim],
            gate: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            idx_qk: vec![0.0; idx_dim],
            idx_q: vec![0.0; cfg.indexer_n_heads * cfg.indexer_head_dim],
            idx_k_raw: vec![0.0; cfg.indexer_kv_heads * cfg.indexer_head_dim],
            scores: vec![0.0; max_groups],
            sel_pairs: Vec::with_capacity(cfg.indexer_budget / cfg.indexer_compress_ratio + 1),
            selected: Vec::with_capacity(budget),
            pooled: vec![0.0; cfg.indexer_head_dim],
            attn_scores: vec![0.0; budget],
            attn_out: vec![0.0; q_dim],
        }
    }
}

// ---------------------------------------------------------------------------
// Layer forward
// ---------------------------------------------------------------------------

/// One QSA decode step (allocation-free after construction).
///
/// `pos` is the token's 0-based position (== `state.count` for a sequential
/// run; passed explicitly so the caller's clock is the single authority).
/// Writes the layer output to `out` (`[hidden]`).
#[allow(clippy::too_many_arguments)]
pub fn forward_qsa_step(
    cfg: &Qwen4TextConfig,
    w: &QsaLayerWeights,
    state: &mut QsaState,
    scratch: &mut QsaScratch,
    rope: &RopeFreqTable,
    x: &[f32],
    pos: usize,
    out: &mut [f32],
) {
    let d = cfg.hidden_size;
    let hd = cfg.head_dim;
    let n_h = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let q_per_kv = n_h / n_kv;
    let kv_dim = n_kv * hd;
    let rotary = (hd as f64 * cfg.partial_rotary_factor) as usize;
    let idx_hd = cfg.indexer_head_dim;
    let n_idx = cfg.indexer_n_heads;
    let ratio = cfg.indexer_compress_ratio;
    debug_assert_eq!(state.count, pos, "qsa state clock must be sequential");

    // 1. Projections: fused [q | gate] per head, then k, v — the
    //    vendor-exact T2 arms when armed (q/k/v are fp16-C sites, sig07/sig03).
    match &w.vendor {
        Some(v) => {
            vendor_site_forward_into(&mut scratch.qg, &v.q, x, true);
            vendor_site_forward_into(&mut scratch.k, &v.k, x, true);
            vendor_site_forward_into(&mut scratch.v, &v.v, x, true);
        }
        None => {
            matvec(&mut scratch.qg, &w.q_proj, x, d);
            matvec(&mut scratch.k, &w.k_proj, x, d);
            matvec(&mut scratch.v, &w.v_proj, x, d);
        }
    }
    for h in 0..n_h {
        let src = h * 2 * hd;
        scratch.q[h * hd..(h + 1) * hd].copy_from_slice(&scratch.qg[src..src + hd]);
        scratch.gate[h * hd..(h + 1) * hd].copy_from_slice(&scratch.qg[src + hd..src + 2 * hd]);
    }

    // 2. Per-head 1-centered q/k norms (pre-rope).
    let eps = cfg.rms_norm_eps;
    for h in 0..n_h {
        let off = h * hd;
        rmsnorm_1centered(&mut scratch.q[off..off + hd], &w.q_norm, eps);
    }
    for h in 0..n_kv {
        let off = h * hd;
        rmsnorm_1centered(&mut scratch.k[off..off + hd], &w.k_norm, eps);
    }

    // 3. Partial rope at the query position (text-only law above).
    apply_partial_rope_with_freq(
        &mut scratch.q,
        &mut scratch.k,
        pos,
        hd,
        rotary,
        rope.as_slice(),
    );

    // 4. KV cache write (positional slots, no growth — the Issue-929 law).
    let k_off = pos * kv_dim;
    state.k[k_off..k_off + kv_dim].copy_from_slice(&scratch.k);
    state.v[k_off..k_off + kv_dim].copy_from_slice(&scratch.v);
    state.count = pos + 1;

    // 5. Indexer projections: queries first, then the shared key head(s)
    //    (fp16 C when armed — sig05).
    match &w.vendor {
        Some(v) => vendor_site_forward_into(&mut scratch.idx_qk, &v.index_qk, x, true),
        None => matvec(&mut scratch.idx_qk, &w.index_qk_proj, x, d),
    }
    let q_rows = n_idx * idx_hd;
    scratch.idx_q.copy_from_slice(&scratch.idx_qk[..q_rows]);
    scratch.idx_k_raw[..idx_hd].copy_from_slice(&scratch.idx_qk[q_rows..q_rows + idx_hd]);

    // Queries: 1-centered norm per head, then partial rope at the query
    // position (HF broadcasts one cos/sin over the index heads — every head
    // carries the same rotation, so the head-major buffer ropes in place).
    for h in 0..n_idx {
        let off = h * idx_hd;
        rmsnorm_1centered(&mut scratch.idx_q[off..off + idx_hd], &w.index_q_norm, eps);
    }
    apply_rope_heads_only(&mut scratch.idx_q, n_idx, idx_hd, rotary, pos, rope);

    // 6. Indexer state update: append the raw key to the tail; complete a
    //    block when one exists (count % ratio == 0): fp32 mean over the
    //    block's raw keys, 1-centered norm, rope at the BLOCK START (HF
    //    `cos_groups[:, :, 0]`), appended to the compressed cache.
    state.tail_k[state.tail_pos.len() * idx_hd..(state.tail_pos.len() + 1) * idx_hd]
        .copy_from_slice(&scratch.idx_k_raw);
    state.tail_pos.push(pos);
    if state.tail_pos.len() == ratio {
        scratch.pooled.fill(0.0);
        for chunk in state.tail_k.chunks_exact(idx_hd) {
            for (acc, &v) in scratch.pooled.iter_mut().zip(chunk) {
                *acc += v;
            }
        }
        for v in scratch.pooled.iter_mut().take(idx_hd) {
            *v /= ratio as f32;
        }
        rmsnorm_1centered(&mut scratch.pooled, &w.index_k_norm, eps);
        let start = state.tail_pos[0];
        apply_rope_heads_only(&mut scratch.pooled, 1, idx_hd, rotary, start, rope);
        let g = state.n_groups * idx_hd;
        state.groups[g..g + idx_hd].copy_from_slice(&scratch.pooled);
        state.n_groups += 1;
        state.tail_pos.clear();
    }

    // 7. Scores: relu(q·k_group) summed over index heads / sqrt(head_dim).
    let score_scale = 1.0 / (idx_hd as f32).sqrt();
    let n_groups = state.n_groups;
    for g in 0..n_groups {
        let kg = &state.groups[g * idx_hd..(g + 1) * idx_hd];
        let mut acc = 0.0f32;
        for h in 0..n_idx {
            let qh = &scratch.idx_q[h * idx_hd..(h + 1) * idx_hd];
            let dot = crate::simd::simd_dot_f32(qh, kg, idx_hd);
            acc += dot.max(0.0);
        }
        scratch.scores[g] = acc * score_scale;
    }

    // 8. Selection: top budget/ratio groups expanded to token slots, then the
    //    always-attended tail. Every group fits ⇒ the ascending identity (the
    //    full causal prefix), no scoring order needed.
    let group_budget = cfg.indexer_budget / ratio;
    let selected_groups = group_budget.min(n_groups);
    scratch.selected.clear();
    let expand_group = |g: usize, out: &mut Vec<usize>| {
        let base = g * ratio;
        out.extend(base..base + ratio);
    };
    if selected_groups == n_groups {
        for g in 0..n_groups {
            expand_group(g, &mut scratch.selected);
        }
    } else {
        select_top_groups(
            &scratch.scores[..n_groups],
            selected_groups,
            &mut scratch.sel_pairs,
        );
        scratch.sel_pairs.sort_unstable_by_key(|&(_, g)| g);
        for &(_, g) in &scratch.sel_pairs {
            expand_group(g, &mut scratch.selected);
        }
    }
    let tail_base = n_groups * ratio;
    for t in 0..state.tail_pos.len() {
        scratch.selected.push(tail_base + t);
    }

    // 9. Main attention over the selected window (GQA: each KV head serves
    //    `q_per_kv` query heads; scaling = head_dim^-0.5 applied after the
    //    full dot, HF's association).
    let scale = 1.0 / (hd as f32).sqrt();
    let n_sel = scratch.selected.len();
    scratch.attn_out[..n_h * hd].fill(0.0);
    for h in 0..n_h {
        let kv_h = h / q_per_kv;
        let qh = &scratch.q[h * hd..(h + 1) * hd];
        let scores_row = &mut scratch.attn_scores[..n_sel];
        for (i, &p) in scratch.selected.iter().enumerate() {
            let kh = &state.k[p * kv_dim + kv_h * hd..p * kv_dim + (kv_h + 1) * hd];
            scores_row[i] = crate::simd::simd_dot_f32(qh, kh, hd) * scale;
        }
        // f32 softmax: max-subtract, ascending exp fold, ascending normalize.
        let mut m = scores_row[0];
        for &s in scores_row.iter().skip(1) {
            if s > m {
                m = s;
            }
        }
        let mut sum = 0.0f32;
        for s in scores_row.iter_mut() {
            *s = (*s - m).exp();
            sum += *s;
        }
        let inv = 1.0 / sum;
        let oh = h * hd;
        for (i, &p) in scratch.selected.iter().enumerate() {
            let pw = scores_row[i] * inv;
            let vh = &state.v[p * kv_dim + kv_h * hd..p * kv_dim + (kv_h + 1) * hd];
            for (o, &vv) in scratch.attn_out[oh..oh + hd].iter_mut().zip(vh) {
                *o += pw * vv;
            }
        }
    }

    // 10. Fused output gate: sigmoid per head element, then o_proj (fp32 C
    //     when armed — sig10).
    for (o, &g) in scratch.attn_out[..n_h * hd].iter_mut().zip(&scratch.gate) {
        *o *= crate::simd::fast_sigmoid(g);
    }
    match &w.vendor {
        Some(v) => vendor_site_forward_into(out, &v.o, &scratch.attn_out, false),
        None => matvec(out, &w.o_proj, &scratch.attn_out, n_h * hd),
    }
}

/// Partial rope over `n_heads` heads of `head_dim` in one buffer (the
/// indexer's q-only / pooled-key rope: HF applies one cos/sin per position to
/// every head, so a head-major buffer ropes head by head with the shared
/// tables). Same angle law as [`crate::rope::apply_partial_rope_with_freq`]
/// (`angle = pos × freq[i]`, rotate-half within the first `rotary_dim`).
fn apply_rope_heads_only(
    buf: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    pos: usize,
    rope: &RopeFreqTable,
) {
    if pos == 0 || rotary_dim == 0 {
        return;
    }
    let half_rot = rotary_dim / 2;
    let freq = rope.as_slice();
    let pos_f = pos as f32;
    for h in 0..n_heads {
        let off = h * head_dim;
        let head = &mut buf[off..off + rotary_dim];
        for i in 0..half_rot {
            let angle = pos_f * freq[i];
            let (sin_a, cos_a) = angle.sin_cos();
            let a = head[i];
            let b = head[half_rot + i];
            head[i] = a * cos_a - b * sin_a;
            head[half_rot + i] = a * sin_a + b * cos_a;
        }
    }
}

// ---------------------------------------------------------------------------
// In-module laws
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// The head-major partial rope matches the crate's `apply_partial_rope`
    /// convention: rotate-half within the first `rotary_dim` dims, `angle =
    /// pos × freq`, tail dims untouched.
    #[test]
    fn head_major_rope_matches_the_crate_convention() {
        let rope = RopeFreqTable::new(1_000_000.0, 8);
        let mut buf = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        apply_rope_heads_only(&mut buf, 1, 8, 8, 3, &rope);
        // Hand-compute: freq[i] = 1e6^(-2i/8); angle = 3·freq[i]; halves
        // [1,2,3,4] / [5,6,7,8].
        for i in 0..4 {
            let angle = 3.0f32 * (1.0 / 1_000_000f32.powf(2.0 * i as f32 / 8.0));
            let (sin_a, cos_a) = angle.sin_cos();
            let a = [1.0f32, 2.0, 3.0, 4.0][i];
            let b = [5.0f32, 6.0, 7.0, 8.0][i];
            assert_eq!(buf[i], a * cos_a - b * sin_a, "dim {i}");
            assert_eq!(buf[4 + i], a * sin_a + b * cos_a, "dim {}", 4 + i);
        }
    }

    /// Block completion: the pooled key = fp32 mean → 1-centered norm →
    /// group-START rope, appended in completion order; the tail empties.
    #[test]
    fn block_pooling_law() {
        // Config shell for the shapes the step needs.
        let cfg = fixture_cfg();
        let w = zero_qsa_weights(&cfg);
        let mut state = QsaState::new(
            cfg.indexer_head_dim,
            cfg.indexer_compress_ratio,
            cfg.num_key_value_heads * cfg.head_dim,
            16,
        );
        let mut scratch = QsaScratch::new(&cfg, 16);
        let rope = RopeFreqTable::new(
            cfg.rope_theta as f32,
            (cfg.head_dim as f64 * cfg.partial_rotary_factor) as usize,
        );
        let x = vec![0.0f32; cfg.hidden_size];
        let mut out = vec![0.0f32; cfg.hidden_size];

        // Feed ratio tokens with x = 0: the raw index key is ZERO — the
        // pooled mean is zero, the norm keeps it zero, and the rope of a
        // zero vector is zero: the appended group row must be all zeros. The
        // tail, after completion, must be empty.
        for pos in 0..cfg.indexer_compress_ratio {
            forward_qsa_step(&cfg, &w, &mut state, &mut scratch, &rope, &x, pos, &mut out);
        }
        assert_eq!(
            state.n_groups, 1,
            "one block completed at the ratio-th token"
        );
        assert!(state.tail_pos.is_empty());
        assert!(
            state.groups[..cfg.indexer_head_dim]
                .iter()
                .all(|&v| v == 0.0),
            "a zero raw key pools, norms and ropes to zero"
        );
        // And the selection at that position covers the full prefix
        // (1 group + no tail → tokens 0..4).
        assert_eq!(scratch.selected, vec![0, 1, 2, 3]);
    }

    /// Selection discrimination: at more groups than the budget the
    /// top-scoring groups win (scores readable from the same module).
    #[test]
    fn selection_respects_the_budget_and_picks_the_top_scores() {
        let cfg = fixture_cfg(); // budget 8, ratio 4 → group budget 2
        let w = zero_qsa_weights(&cfg);
        let mut state = QsaState::new(
            cfg.indexer_head_dim,
            cfg.indexer_compress_ratio,
            cfg.num_key_value_heads * cfg.head_dim,
            40,
        );
        let mut scratch = QsaScratch::new(&cfg, 40);
        let rope = RopeFreqTable::new(
            cfg.rope_theta as f32,
            (cfg.head_dim as f64 * cfg.partial_rotary_factor) as usize,
        );
        let x = vec![0.0f32; cfg.hidden_size];
        let mut out = vec![0.0f32; cfg.hidden_size];
        for pos in 0..20 {
            forward_qsa_step(&cfg, &w, &mut state, &mut scratch, &rope, &x, pos, &mut out);
        }
        assert_eq!(state.n_groups, 5);
        // Zero inputs → all scores tie at 0 → the tie law keeps the LOWEST
        // groups: [0,1] selected + the tail (tokens 20..? — 20 % 4 == 0, so
        // no tail).
        assert_eq!(scratch.selected.len(), 8);
        assert_eq!(scratch.selected, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        // Every selected index is causal.
        assert!(scratch.selected.iter().all(|&p| p < 20));
    }

    fn zero_qsa_weights(cfg: &Qwen4TextConfig) -> QsaLayerWeights {
        QsaLayerWeights {
            q_proj: vec![0.0; cfg.num_attention_heads * cfg.head_dim * 2 * cfg.hidden_size],
            k_proj: vec![0.0; cfg.num_key_value_heads * cfg.head_dim * cfg.hidden_size],
            v_proj: vec![0.0; cfg.num_key_value_heads * cfg.head_dim * cfg.hidden_size],
            o_proj: vec![0.0; cfg.hidden_size * cfg.num_attention_heads * cfg.head_dim],
            q_norm: vec![0.0; cfg.head_dim],
            k_norm: vec![0.0; cfg.head_dim],
            index_qk_proj: vec![
                0.0;
                (cfg.indexer_n_heads + cfg.indexer_kv_heads)
                    * cfg.indexer_head_dim
                    * cfg.hidden_size
            ],
            index_q_norm: vec![0.0; cfg.indexer_head_dim],
            index_k_norm: vec![0.0; cfg.indexer_head_dim],
            vendor: None,
        }
    }

    // The shared fixture config lives in the forward module's tests (same
    // crate, same test build).
    fn fixture_cfg() -> Qwen4TextConfig {
        crate::qwen4_moe::forward::tests::fixture_cfg()
    }
}
