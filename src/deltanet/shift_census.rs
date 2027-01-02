//! The per-layer one-token-shift conversion census (Issue 1324 T1a,
//! `shift_census`) — the async-decode eligibility instrument.
//!
//! The paper (arXiv:2612.13771, the async-attention distill behind the
//! Issue-1324 lane) delays the *use* of a layer's attention output by one
//! token: the output projection at step `t` consumes the post-gate attention
//! output from step `t − 1`, taking the whole attention step (QKV projections,
//! QK-norm, RoPE, cache write, scoring) off the decode critical path while the
//! model keeps consuming tokens. Causality is preserved (the consumed output
//! is from a strictly earlier, strictly causal step); the cost is a one-token
//! staleness in that layer's contribution. Training-free per-layer conversion
//! is priced by the paper at ≤ 3.0 pp except catastrophic layer choices.
//!
//! This census measures that cost per layer on OUR models, instrument-first:
//! a shifted variant of the dense hybrid decode forward
//! ([`forward_attention_layer_shifted`], the sanctioned near-copy precedent of
//! `forward_attention_layer_pruned`/`_evictable`) plus two suites — a
//! teacher-forced ΔNLL corpus read and a deterministic needle retrieval set —
//! producing per-layer rows and a frozen SHIFTC1 artifact ([`write_artifact`]).
//!
//! # Scope (the lane's own law)
//!
//! Full-attention layers ONLY ([`DeltaNetLayerType::Attention`]). A GDN
//! layer's recurrent-state update is sequential — delaying its *use* is a
//! different mechanism the paper does not cover; arming one is a typed
//! refusal ([`ShiftCensusState::new_armed`]). The ternary decode body (the
//! Bonsai lane) is the follow-up slice — this module instruments the dense
//! body only and the artifact carries `body = "dense"`.
//!
//! # Determinism (G1)
//!
//! Teacher-forced decode, positions ascending, layers ascending, sequential
//! f64 folds in fixed order (the Issue-940 law). No RNG on the hot path; the
//! needle builder is a seeded integer LCG (the `fill_random_weights`
//! convention). One frozen read per suite: every reported metric comes from
//! exactly one run per posture; the determinism repeat's readings are only
//! COMPARED (byte-identity floor), never reported. Same checkpoint + corpus +
//! needles → the same artifact bits.
//!
//! # Bit-exact canaries (the swap machinery's proof, all REFUSE on failure)
//!
//! By the shift-invariance law a layer's own inputs are upstream of its own
//! shift (its output feeds the residual stream *after* its attention step, and
//! teacher-forced decoding never feeds logits back into the token stream), so:
//!
//! 1. `fresh[t]` (pre-gate attention output) is bit-identical shifted vs
//!    capture for every armed layer and step.
//! 2. `consumed[t] == consumed[t − 1]` of the capture run for `t ≥ 1`, and
//!    `consumed[0]` equals the capture's own (`register` empty at step 0).
//! 3. Score-pass recomputation: attention re-scored from the captured
//!    post-RoPE Q rows ([`SinkAuditQCapture`], the named capture seam —
//!    consumed, never forked) against the run's own K/V cache through the
//!    incumbent kernel reproduces `fresh[t]` bit-exactly — proving the record
//!    point IS the pre-gate attention output.
//! 4. Disarm-inert: the armed-but-unshifted posture's step logits are
//!    bit-identical to the unarmed posture's (the swap-off path consumes its
//!    own output — the dispatch falls through to the incumbent call).
//! 5. Arming a DeltaNet layer refuses typed (never shifts a recurrence).
//!
//! # Sync boundary
//!
//! None — an offline diagnostic. Nothing is synced and nothing runs in a
//! serving loop: the swap rides an `Option` on [`HybridForwardScratch`] that
//! is `None` everywhere except the census pass, cfg-gated so a flag-off build
//! compiles the field itself out (the `sink_audit_q` precedent).

use crate::deltanet::forward::{HybridCache, HybridForwardScratch, forward_qwen_deltanet};
use crate::deltanet::sink_audit::SinkAuditQCapture;
#[cfg(feature = "deltanet_ternary_inference")]
use crate::deltanet::ternary_forward::forward_qwen_deltanet_ternary;
#[cfg(feature = "deltanet_ternary_inference")]
use crate::deltanet::ternary_weights::QwenDeltaNetTernaryWeights;
use crate::deltanet::weights::QwenDeltaNetWeights;
use crate::rope::RopeFreqTable;
use crate::tokenizer::BpeTokenizer;
use crate::transformer::KeyBiasLayout;
use crate::types::{Config, DeltaNetLayerType, rmsnorm_with_gamma_eps};

/// The artifact magic — `SHIFTC1` + version byte 1 + payload + blake3 trailer.
pub const SHIFT_CENSUS_MAGIC: &[u8; 7] = b"SHIFTC1";
pub const SHIFT_CENSUS_VERSION: u8 = 1;

/// The catastrophic-layer tripwire: a needle exact-match drop above this
/// refuses the layer (the paper's layer-35 class: 84.2 → 44.8 long-context).
pub const CATASTROPHIC_DROP: f64 = 0.15;

// ---------------------------------------------------------------------------
// Per-layer record + census state
// ---------------------------------------------------------------------------

/// One armed layer's census record: the pre-gate attention output (`fresh`)
/// and what the output projection actually consumed (`consumed`) per step,
/// plus the one-step register (the previous step's post-gate output).
pub struct ShiftLayerRecord {
    /// `[n_positions × q_dim]` pre-gate attention outputs, row per position.
    fresh: Vec<f32>,
    /// `[n_positions × q_dim]` post-o_proj-input rows, row per position.
    consumed: Vec<f32>,
    /// The register: the LAST step's post-gate output (q_dim wide).
    register: Vec<f32>,
    register_valid: bool,
    n_positions: usize,
    q_dim: usize,
}

impl ShiftLayerRecord {
    fn new(q_dim: usize, n_positions: usize) -> Self {
        Self {
            fresh: vec![0.0; n_positions * q_dim],
            consumed: vec![0.0; n_positions * q_dim],
            register: vec![0.0; q_dim],
            register_valid: false,
            n_positions,
            q_dim,
        }
    }

    /// Reset between independent sequences (needle instances): rows are
    /// scratch, the register is the load-bearing half — a stale register would
    /// make the first token of a new sequence consume the previous sequence's
    /// output, which is not the mechanism.
    fn reset(&mut self) {
        self.fresh.fill(0.0);
        self.consumed.fill(0.0);
        self.register.fill(0.0);
        self.register_valid = false;
    }

    fn row_off(&self, pos: usize) -> usize {
        assert!(
            pos < self.n_positions,
            "shift_census: pos {pos} beyond the record window {}",
            self.n_positions
        );
        pos * self.q_dim
    }

    /// The record rows taken out at harvest (`fresh`, `consumed`).
    fn snapshot(&self) -> RecordSnapshot {
        RecordSnapshot {
            fresh: self.fresh.clone(),
            consumed: self.consumed.clone(),
        }
    }
}

/// The harvested record rows for one armed layer (the corpus part's rows).
#[derive(Debug, Clone)]
pub struct RecordSnapshot {
    pub fresh: Vec<f32>,
    pub consumed: Vec<f32>,
}

impl RecordSnapshot {
    /// Bit-exact equality (to_bits — a NaN row must refuse, never compare
    /// NaN != NaN into a false pass).
    pub fn bits_eq(&self, other: &RecordSnapshot) -> bool {
        self.fresh.len() == other.fresh.len()
            && self.consumed.len() == other.consumed.len()
            && self
                .fresh
                .iter()
                .zip(other.fresh.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
            && self
                .consumed
                .iter()
                .zip(other.consumed.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }
}

/// Canary leg 2, THE one home (the driver and the fixture battery both call
/// this): `shift.consumed[t] == capture.consumed[t − 1]` for `t ≥ 1` and
/// `shift.consumed[0] == capture.consumed[0]` (the register-empty first
/// step), row-wise at the `q_dim` stride. The register holds the shift run's
/// OWN previous post-gate output; the gate multiply is deterministic on the
/// bit-identical fresh rows (leg 1), so the cross-run comparison is exact.
pub fn consumed_matches_shifted_of(
    shifted: &RecordSnapshot,
    capture: &RecordSnapshot,
    q_dim: usize,
) -> bool {
    if q_dim == 0
        || shifted.consumed.is_empty()
        || shifted.consumed.len() != capture.consumed.len()
        || !shifted.consumed.len().is_multiple_of(q_dim)
    {
        return false;
    }
    let rows = shifted.consumed.len() / q_dim;
    (0..rows).all(|t| {
        let (cur, prev) = if t == 0 { (0usize, 0usize) } else { (t, t - 1) };
        let a = &shifted.consumed[cur * q_dim..(cur + 1) * q_dim];
        let b = &capture.consumed[prev * q_dim..(prev + 1) * q_dim];
        a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
    })
}

/// The census state riding [`HybridForwardScratch`] (the `sink_audit_q`
/// precedent): armed layers carry records; everyone else runs the incumbent
/// path untouched.
pub struct ShiftCensusState {
    /// `true` for the shift runs (consume the previous step's post-gate
    /// output); `false` for the capture run (consume own — inert by law).
    pub shift: bool,
    /// `records[layer_idx]` is `Some` for armed FULL-ATTENTION layers.
    records: Vec<Option<ShiftLayerRecord>>,
}

impl ShiftCensusState {
    /// Arm `armed` layer indices. A DeltaNet layer or an out-of-range index
    /// refuses typed (canary leg 5) — the one-token-shift is an ATTENTION
    /// mechanism; a recurrent-state shift is a different lane.
    pub fn new_armed(
        config: &Config,
        layer_types: &[DeltaNetLayerType],
        n_positions: usize,
        shift: bool,
        armed: &[usize],
    ) -> Result<Self, String> {
        let q_dim = config.n_head * config.head_dim;
        let mut records: Vec<Option<ShiftLayerRecord>> =
            (0..layer_types.len()).map(|_| None).collect();
        for &l in armed {
            match layer_types.get(l) {
                Some(DeltaNetLayerType::Attention) => {
                    records[l] = Some(ShiftLayerRecord::new(q_dim, n_positions));
                }
                Some(DeltaNetLayerType::DeltaNet) => {
                    return Err(format!(
                        "shift_census: layer {l} is a DeltaNet (recurrent-state) layer — \
                         the one-token-shift is an attention mechanism; arming a GDN layer \
                         is a different mechanism this census does not cover (issue 1324 T1a)"
                    ));
                }
                None => {
                    return Err(format!(
                        "shift_census: layer {l} out of range (n_layer = {})",
                        layer_types.len()
                    ));
                }
            }
        }
        Ok(Self { shift, records })
    }

    /// Reset every record between independent sequences (needle instances).
    pub fn reset_rows(&mut self) {
        for r in self.records.iter_mut().flatten() {
            r.reset();
        }
    }

    /// The armed layer indices, ascending.
    pub fn armed_layers(&self) -> Vec<usize> {
        self.records
            .iter()
            .enumerate()
            .filter_map(|(l, r)| r.as_ref().map(|_| l))
            .collect()
    }

    /// Harvest one armed layer's record rows (`fresh` + `consumed`) — the
    /// T1-c engine-level tamper audit's read seam (`shift_canary`).
    pub fn record_snapshot(&self, layer_idx: usize) -> Option<RecordSnapshot> {
        self.records
            .get(layer_idx)
            .and_then(|r| r.as_ref().map(|rec| rec.snapshot()))
    }
}

// ---------------------------------------------------------------------------
// The shifted attention step (the sanctioned near-copy)
// ---------------------------------------------------------------------------

/// [`crate::deltanet::forward::forward_attention_layer`] with the one-token
/// output shift mounted: steps 1–5 and the gate multiply are VERBATIM copies
/// (the `forward_attention_layer_pruned`/`_evictable` precedent — the frozen
/// bodies keep their exact arithmetic, the delta is visible here), the record
/// point sits between scoring and the gate multiply, and the register swap
/// sits between the gate multiply and the output projection.
///
/// By the shift-invariance law steps 1–6 produce bit-identical values shifted
/// vs unshifted (the layer's own inputs are upstream of its own shift), so
/// `fresh` rows are the census's cross-run anchor, not an approximation.
#[allow(clippy::too_many_arguments)]
pub fn forward_attention_layer_shifted(
    x: &mut [f32],
    layer: &crate::deltanet::weights::DeltaNetLayerWeights,
    cache: &mut crate::transformer::KVCache,
    pos: usize,
    config: &Config,
    rope_freq: &crate::rope::RopeFreqTable,
    scratch: &mut crate::deltanet::forward::AttentionLayerScratch,
    key_bias: Option<(&[f32], KeyBiasLayout)>,
    record: &mut ShiftLayerRecord,
    shift: bool,
) {
    let n_embd = config.n_embd;
    let n_head = config.n_head;
    let n_kv = config.n_kv_head;
    let hd = config.head_dim;
    let q_dim = n_head * hd;
    let kvd = n_kv * hd;
    // Issue 594: partial RoPE dimension count. 0 = sentinel for full head_dim.
    let rotary_dim = crate::deltanet::forward::effective_rotary_dim(config);

    // 1. Gated Q projection + K + V projections (verbatim).
    layer.attn_wq.matvec(&x[..n_embd], &mut scratch.qg_buf);
    for h in 0..n_head {
        let src = h * 2 * hd;
        let dst = h * hd;
        scratch.q_buf[dst..dst + hd].copy_from_slice(&scratch.qg_buf[src..src + hd]);
        scratch.gate_buf[dst..dst + hd].copy_from_slice(&scratch.qg_buf[src + hd..src + 2 * hd]);
    }
    layer.attn_wk.matvec(&x[..n_embd], &mut scratch.k_buf);
    layer.attn_wv.matvec(&x[..n_embd], &mut scratch.v_buf);

    // 2. QK-norm (verbatim).
    let eps = config.rms_norm_eps;
    for h in 0..n_head {
        let off = h * hd;
        rmsnorm_with_gamma_eps(&mut scratch.q_buf[off..off + hd], &layer.attn_q_norm, eps);
    }
    for h in 0..n_kv {
        let off = h * hd;
        rmsnorm_with_gamma_eps(&mut scratch.k_buf[off..off + hd], &layer.attn_k_norm, eps);
    }

    // 3. Partial (or full) RoPE (verbatim).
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

    // 4. Store K, V in cache (verbatim).
    let pos_off = pos * kvd;
    unsafe {
        std::ptr::copy_nonoverlapping(
            scratch.k_buf.as_ptr(),
            cache.key.as_mut_ptr().add(pos_off),
            kvd,
        );
        std::ptr::copy_nonoverlapping(
            scratch.v_buf.as_ptr(),
            cache.value.as_mut_ptr().add(pos_off),
            kvd,
        );
    }

    // 5. Multi-head attention with GQA (verbatim) — `attn_out` is now the
    //    FRESH pre-gate attention output.
    let scale = 1.0 / (hd as f32).sqrt();
    scratch.attn_out[..q_dim].fill(0.0);
    let t_n = pos + 1;
    unsafe {
        crate::transformer::attention_heads_parallel_bias(
            &scratch.q_buf,
            &cache.key,
            &cache.value,
            &mut scratch.attn_out,
            &mut scratch.head_scores,
            n_head,
            n_kv,
            kvd,
            hd,
            t_n,
            scale,
            0.0, // no logit softcapping for Qwen3.5
            config.block_size,
            key_bias,
        );
    }

    // RECORD (fresh pre-gate) — the census's cross-run anchor row.
    let row = record.row_off(pos);
    record.fresh[row..row + q_dim].copy_from_slice(&scratch.attn_out[..q_dim]);

    // 6. Output gating (verbatim): attn_out *= sigmoid(gate) — now the FRESH
    //    post-gate output.
    for i in 0..q_dim {
        scratch.attn_out[i] *= crate::simd::fast_sigmoid(scratch.gate_buf[i]);
    }

    // THE SHIFT: the output projection consumes the PREVIOUS step's post-gate
    // output when the register holds one; the fresh post-gate goes into the
    // register for the next step. At step 0 (register empty) the layer
    // consumes its own output — a sequence's first attention step has no
    // earlier output to delay.
    if shift && record.register_valid {
        let row = record.row_off(pos);
        record.consumed[row..row + q_dim].copy_from_slice(&record.register);
        // Swap: attn_out takes the previous step's output, the register takes
        // the fresh post-gate (for the next step).
        scratch.attn_out[..q_dim].swap_with_slice(&mut record.register);
    } else {
        let row = record.row_off(pos);
        record.consumed[row..row + q_dim].copy_from_slice(&scratch.attn_out[..q_dim]);
        if shift {
            record.register.copy_from_slice(&scratch.attn_out[..q_dim]);
            record.register_valid = true;
        }
    }

    // 7. Output projection (verbatim) — over the possibly-swapped output.
    layer
        .attn_wo
        .matvec(&scratch.attn_out[..q_dim], &mut x[..n_embd]);
}

/// The decode body's dispatch helper: runs the shifted step when `state`
/// arms `layer_idx`, else falls through to the incumbent call. Returns
/// `true` when the shifted step ran (the caller skips the incumbent).
/// Two disjoint borrows of `scratch` fields are taken here by the caller
/// (`attention` + `shift_census`) — legal field-level disjointness.
#[allow(clippy::too_many_arguments)]
pub(crate) fn maybe_shifted_attention_step(
    x: &mut [f32],
    layer: &crate::deltanet::weights::DeltaNetLayerWeights,
    cache: &mut crate::transformer::KVCache,
    pos: usize,
    config: &Config,
    rope_freq: &crate::rope::RopeFreqTable,
    scratch: &mut crate::deltanet::forward::AttentionLayerScratch,
    key_bias: Option<(&[f32], KeyBiasLayout)>,
    layer_idx: usize,
    state: Option<&mut ShiftCensusState>,
) -> bool {
    let Some(state) = state else {
        return false;
    };
    match state.records.get_mut(layer_idx) {
        Some(Some(record)) => {
            forward_attention_layer_shifted(
                x,
                layer,
                cache,
                pos,
                config,
                rope_freq,
                scratch,
                key_bias,
                record,
                state.shift,
            );
            true
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// The ternary shifted step (the same near-copy contract, the packed body)
// ---------------------------------------------------------------------------

/// [`crate::deltanet::ternary_forward::forward_attention_layer_ternary`] with
/// the one-token output shift mounted — the TERNARY near-copy twin of
/// [`forward_attention_layer_shifted`], the Bonsai census's seam (T1a's
/// completion half). Steps 1–6 and the output projection are VERBATIM copies
/// of the incumbent (projections via `bitlinear_n` with the fold rotation,
/// QK-norm, partial RoPE, cache write, plain scoring, gate multiply; the
/// o_proj input rotation applied to WHATEVER output the projection consumes
/// — the swap sits before the rotation, so the register holds the PRE-rotation
/// post-gate output, the same contract point as the dense register).
///
/// The scale-invariant / HiSA sessions are REFUSED loud: the incumbent
/// dispatches over them, the shifted variant takes the plain path, and a
/// census posture mounting either alongside the shift state would silently
/// diverge from the incumbent it claims to mirror (the same refusal shape
/// the incumbent's own HiSA assert pins).
#[cfg(feature = "deltanet_ternary_inference")]
#[allow(clippy::too_many_arguments)]
pub fn forward_attention_layer_shifted_ternary(
    x: &mut [f32],
    layer: &crate::deltanet::ternary_weights::DeltaNetTernaryLayerWeights,
    cache: &mut crate::transformer::KVCache,
    pos: usize,
    config: &Config,
    rope_freq: &crate::rope::RopeFreqTable,
    scratch: &mut crate::deltanet::forward::AttentionLayerScratch,
    hook: Option<&dyn katgpt_core::TernaryMatvecHook>,
    rotation: Option<&crate::deltanet::rotation::TernaryRotationConfig>,
    rotation_buf: &mut [f32],
    key_bias: Option<(&[f32], KeyBiasLayout)>,
    record: &mut ShiftLayerRecord,
    shift: bool,
) {
    #[cfg(feature = "scale_invariant_attn")]
    assert!(
        scratch.scale_invariant.is_none(),
        "shift_census: the scale-invariant session is a full-row logit affine — undefined under the shift census; do not combine the lanes"
    );
    #[cfg(feature = "hisa_census")]
    assert!(
        scratch.hisa_census.is_none(),
        "shift_census: the HiSA census arm replaces the attention call — undefined under the shift census; do not combine the lanes"
    );

    let n_embd = config.n_embd;
    let n_head = config.n_head;
    let n_kv = config.n_kv_head;
    let hd = config.head_dim;
    let q_dim = n_head * hd;
    let kvd = n_kv * hd;
    let rotary_dim = crate::deltanet::forward::effective_rotary_dim(config);

    let x_in = &x[..n_embd];

    // 1. Gated Q projection + K + V (ternary, folded) — VERBATIM.
    let rotated_qkv = rotation.is_some();
    if rotated_qkv {
        let rot = rotation.unwrap();
        let signs = rot.signs_for_width(n_embd);
        rotation_buf[..n_embd].copy_from_slice(x_in);
        crate::deltanet::rotation::rotate_forward_inplace(
            &mut rotation_buf[..n_embd],
            signs,
            rot.block_size,
        );
    }
    let x_qkv: &[f32] = if rotated_qkv {
        &rotation_buf[..n_embd]
    } else {
        x_in
    };
    crate::deltanet::ternary_forward::bitlinear_n(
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

    // 2. QK-norm (dense fields) — VERBATIM.
    let eps = config.rms_norm_eps;
    for h in 0..n_head {
        let off = h * hd;
        rmsnorm_with_gamma_eps(&mut scratch.q_buf[off..off + hd], &layer.attn_q_norm, eps);
    }
    for h in 0..n_kv {
        let off = h * hd;
        rmsnorm_with_gamma_eps(&mut scratch.k_buf[off..off + hd], &layer.attn_k_norm, eps);
    }

    // 3. Partial (or full) RoPE — VERBATIM.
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

    // 4. Store K, V in cache — VERBATIM.
    let pos_off = pos * kvd;
    unsafe {
        std::ptr::copy_nonoverlapping(
            scratch.k_buf.as_ptr(),
            cache.key.as_mut_ptr().add(pos_off),
            kvd,
        );
        std::ptr::copy_nonoverlapping(
            scratch.v_buf.as_ptr(),
            cache.value.as_mut_ptr().add(pos_off),
            kvd,
        );
    }

    // 5. Multi-head attention with GQA — the PLAIN incumbent arm (the census
    //    posture mounts no si/HiSA session; the refusals above pin that).
    let scale = 1.0 / (hd as f32).sqrt();
    scratch.attn_out[..q_dim].fill(0.0);
    let t_n = pos + 1;
    unsafe {
        crate::transformer::attention_heads_parallel_bias(
            &scratch.q_buf,
            &cache.key,
            &cache.value,
            &mut scratch.attn_out,
            &mut scratch.head_scores,
            n_head,
            n_kv,
            kvd,
            hd,
            t_n,
            scale,
            0.0,
            config.block_size,
            key_bias,
        );
    }

    // RECORD (fresh pre-gate) — the same contract point as the dense seam.
    let row = record.row_off(pos);
    record.fresh[row..row + q_dim].copy_from_slice(&scratch.attn_out[..q_dim]);

    // 6. Output gating — VERBATIM; then THE SHIFT (the same register law).
    for i in 0..q_dim {
        scratch.attn_out[i] *= crate::simd::fast_sigmoid(scratch.gate_buf[i]);
    }
    if shift && record.register_valid {
        let row = record.row_off(pos);
        record.consumed[row..row + q_dim].copy_from_slice(&record.register);
        scratch.attn_out[..q_dim].swap_with_slice(&mut record.register);
    } else {
        let row = record.row_off(pos);
        record.consumed[row..row + q_dim].copy_from_slice(&scratch.attn_out[..q_dim]);
        if shift {
            record.register.copy_from_slice(&scratch.attn_out[..q_dim]);
            record.register_valid = true;
        }
    }

    // 7. Output projection (ternary, folded) — VERBATIM over the possibly-
    //    swapped output: the rotation is o_proj INPUT prep, applied fresh
    //    each step to whatever buffer feeds bitlinear.
    if let Some(rot) = rotation {
        let signs = rot.signs_for_width(q_dim);
        crate::deltanet::rotation::rotate_forward_inplace(
            &mut scratch.attn_out[..q_dim],
            signs,
            rot.block_size,
        );
    }
    crate::deltanet::ternary_forward::bitlinear(
        &mut x[..n_embd],
        &layer.attn_wo,
        &scratch.attn_out[..q_dim],
        hook,
    );
}

/// The ternary body's dispatch helper — the decode-body twin of
/// [`maybe_shifted_attention_step`] (ONE incumbent call site kept; unarmed
/// builds compile the dispatch out).
#[cfg(feature = "deltanet_ternary_inference")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn maybe_shifted_attention_step_ternary(
    x: &mut [f32],
    layer: &crate::deltanet::ternary_weights::DeltaNetTernaryLayerWeights,
    cache: &mut crate::transformer::KVCache,
    pos: usize,
    config: &Config,
    rope_freq: &crate::rope::RopeFreqTable,
    scratch: &mut crate::deltanet::forward::AttentionLayerScratch,
    hook: Option<&dyn katgpt_core::TernaryMatvecHook>,
    rotation: Option<&crate::deltanet::rotation::TernaryRotationConfig>,
    rotation_buf: &mut [f32],
    layer_idx: usize,
    state: Option<&mut ShiftCensusState>,
) -> bool {
    let Some(state) = state else {
        return false;
    };
    match state.records.get_mut(layer_idx) {
        Some(Some(record)) => {
            forward_attention_layer_shifted_ternary(
                x,
                layer,
                cache,
                pos,
                config,
                rope_freq,
                scratch,
                hook,
                rotation,
                rotation_buf,
                None,
                record,
                state.shift,
            );
            true
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Needle retrieval set (deterministic builder)
// ---------------------------------------------------------------------------

/// The two needle families. `Tight`: the answer immediately follows the
/// repeated cue — the retrieval output lands on the very token the shift
/// delays (the "+1→+2" shape). `Deep`: filler sentences between the fact and
/// the query — the multi-hop-retrieval class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeedleFamily {
    Tight,
    Deep,
}

/// One needle instance: the token sequence plus the answer span. Scored
/// positions are the in-sequence positions `p` whose NEXT token is an answer
/// token (`answer_start ≤ p + 1 < answer_start + answer_len`).
#[derive(Debug, Clone)]
pub struct NeedleInstance {
    pub tokens: Vec<usize>,
    pub answer_start: usize,
    pub answer_len: usize,
    pub family: NeedleFamily,
}

/// The deterministic needle set (digest-pinned in the artifact).
pub struct NeedleSet {
    pub instances: Vec<NeedleInstance>,
    pub digest: [u8; 32],
}

/// Deterministic integer LCG (the `fill_random_weights` convention — no RNG
/// crate, integer math only, identical bits on every platform).
struct Lcg(u64);

impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
}

/// Build `count_per_family` tight + `count_per_family` deep needle instances.
/// Vault ids, codes and fillers are drawn from the seeded LCG; the prompt and
/// the answer are encoded SEGMENT-WISE (prompt then answer) so the answer
/// span's token positions are exact by construction.
pub fn build_needles(tokenizer: &BpeTokenizer, count_per_family: usize, seed: u64) -> NeedleSet {
    let mut lcg = Lcg(seed | 1);
    const FILLERS: [&str; 4] = [
        "The market stalls opened at dawn and the harbor bells rang twice.",
        "A courier left the north gate before the fog lifted.",
        "The innkeeper counted the lamps along the lower wall.",
        "Rain pooled on the terrace steps until the afternoon watch.",
    ];
    let mut instances = Vec::with_capacity(count_per_family * 2);
    for i in 0..count_per_family {
        let vault = lcg.next_u32() % 8;
        let code = 1000 + (lcg.next_u32() % 9000);
        let code_s = format!("{code}");
        for family in [NeedleFamily::Tight, NeedleFamily::Deep] {
            let mut text = String::new();
            match family {
                NeedleFamily::Tight => {
                    text.push_str(&format!(
                        "The access code for vault {vault} is {code_s}. \
                         The access code for vault {vault} is "
                    ));
                }
                NeedleFamily::Deep => {
                    let f0 = FILLERS[(lcg.next_u32() % FILLERS.len() as u32) as usize];
                    let f1 = FILLERS[(lcg.next_u32() % FILLERS.len() as u32) as usize];
                    text.push_str(&format!(
                        "{f0} The access code for vault {vault} is {code_s}. {f1} \
                         Some time later, the access code for vault {vault} is "
                    ));
                }
            }
            let mut tokens = tokenizer.encode(&text);
            let answer = tokenizer.encode(&code_s);
            let answer_start = tokens.len();
            let answer_len = answer.len();
            tokens.extend_from_slice(&answer);
            instances.push(NeedleInstance {
                tokens,
                answer_start,
                answer_len,
                family,
            });
        }
        let _ = i;
    }
    // Digest: canonical bytes — every token as u32 LE + the family tag +
    // the answer span, in instance order.
    let mut bytes = Vec::with_capacity(instances.len());
    for inst in &instances {
        bytes.extend_from_slice(&(inst.tokens.len() as u32).to_le_bytes());
        for &t in &inst.tokens {
            bytes.extend_from_slice(&(t as u32).to_le_bytes());
        }
        bytes.push(match inst.family {
            NeedleFamily::Tight => 0u8,
            NeedleFamily::Deep => 1u8,
        });
        bytes.extend_from_slice(&(inst.answer_start as u32).to_le_bytes());
        bytes.extend_from_slice(&(inst.answer_len as u32).to_le_bytes());
    }
    let digest: [u8; 32] = *blake3::hash(&bytes).as_bytes();
    NeedleSet { instances, digest }
}

impl NeedleSet {
    /// The longest instance length (the cache/record sizing bound).
    pub fn max_len(&self) -> usize {
        self.instances
            .iter()
            .map(|i| i.tokens.len())
            .max()
            .unwrap_or(0)
    }
}

// ---------------------------------------------------------------------------
// Posture runs (the one driver both the bin cell and the fixture reuse)
// ---------------------------------------------------------------------------

/// The decode body the census instruments — ONE driver over both bodies so
/// the canary machinery cannot drift between them (the fixture exercises
/// both; the dense/ternary seam pair shares every record/swap/score-pass
/// helper).
pub enum CensusBody<'a> {
    Dense(&'a QwenDeltaNetWeights),
    #[cfg(feature = "deltanet_ternary_inference")]
    Ternary(&'a QwenDeltaNetTernaryWeights),
}

impl CensusBody<'_> {
    fn layer_types(&self) -> &[DeltaNetLayerType] {
        match self {
            CensusBody::Dense(w) => &w.layer_types,
            #[cfg(feature = "deltanet_ternary_inference")]
            CensusBody::Ternary(w) => &w.layer_types,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_step<'s>(
        &self,
        logits: &'s mut [f32],
        cache: &mut HybridCache,
        token: usize,
        pos: usize,
        config: &Config,
        scratch: &'s mut HybridForwardScratch,
        rope_freq: &RopeFreqTable,
    ) -> &'s mut [f32] {
        match self {
            CensusBody::Dense(w) => {
                forward_qwen_deltanet(logits, w, cache, token, pos, config, scratch, rope_freq)
            }
            #[cfg(feature = "deltanet_ternary_inference")]
            CensusBody::Ternary(w) => forward_qwen_deltanet_ternary(
                logits, w, cache, token, pos, config, scratch, rope_freq,
            ),
        }
    }
}

/// Needle-suite metrics for one posture (f64 folds in instance order, then
/// position order — the Issue-940 law).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeedleMetrics {
    /// Fraction of instances with EVERY scored position exact.
    pub exact: f64,
    /// Mean per-token NLL over all scored positions.
    pub pooled_nll: f64,
    /// Within-family exact fractions (0.0 when a family is empty).
    pub exact_tight: f64,
    pub exact_deep: f64,
    pub instances: usize,
    pub scored_positions: usize,
}

/// One posture run's readings.
#[derive(Debug, Clone)]
pub struct PostureResult {
    /// Mean per-token NLL over the corpus window's scored positions.
    pub corpus_pooled_nll: f64,
    pub corpus_scored: usize,
    /// Sequential blake3 over every step's logits (the byte-identity probe
    /// for the disarm-inert and determinism canaries).
    pub logits_digest: [u8; 32],
    pub needles: NeedleMetrics,
    /// The corpus part's records per armed layer (empty when not wanted).
    pub records: Vec<RecordSnapshot>,
    /// Canary leg 3 per armed layer: the score-pass recomputation matched
    /// `fresh` bit-exactly (empty when records not wanted).
    pub score_pass_ok: Vec<bool>,
}

/// The token suites one posture run consumes: the corpus window (one
/// sequence) plus the needle instances (independent sequences — reset between).
pub struct SuiteTokens<'a> {
    pub corpus: &'a [usize],
    pub needles: &'a [NeedleInstance],
}

impl<'a> SuiteTokens<'a> {
    fn max_len(&self) -> usize {
        self.corpus.len().max(
            self.needles
                .iter()
                .map(|i| i.tokens.len())
                .max()
                .unwrap_or(0),
        )
    }
}

/// First-index strict-greater argmax (the Issue-940 tie rule).
fn argmax_first(logits: &[f32]) -> usize {
    let mut best = 0usize;
    let mut top = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > top {
            top = v;
            best = i;
        }
    }
    best
}

/// Canary leg 3: re-score layer `layer_idx`'s attention from the captured
/// post-RoPE Q rows against the run's own K/V cache through the incumbent
/// kernel and compare bit-exactly against the recorded `fresh` rows. This is
/// the proof the record point IS the pre-gate attention output.
#[allow(clippy::too_many_arguments)]
fn score_pass_matches(
    config: &Config,
    cache: &HybridCache,
    qcap: &SinkAuditQCapture,
    snap: &RecordSnapshot,
    layer_idx: usize,
    out: &mut [f32],
    head_scores: &mut [f32],
) -> bool {
    let Some(slot) = qcap.attn_layers.iter().position(|&l| l == layer_idx) else {
        return false;
    };
    let q_dim = config.n_head * config.head_dim;
    let kvd = config.n_kv_head * config.head_dim;
    let hd = config.head_dim;
    let scale = 1.0 / (hd as f32).sqrt();
    let layer_cache = &cache.kv_cache.layers[layer_idx];
    let n = qcap.n_positions.min(snap.fresh.len() / q_dim.max(1));
    for t in 0..n {
        let t_n = t + 1;
        out[..q_dim].fill(0.0);
        let q_row = &qcap.q_rows[slot][t * q_dim..(t + 1) * q_dim];
        unsafe {
            crate::transformer::attention_heads_parallel_bias(
                q_row,
                &layer_cache.key,
                &layer_cache.value,
                out,
                head_scores,
                config.n_head,
                config.n_kv_head,
                kvd,
                hd,
                t_n,
                scale,
                0.0,
                config.block_size,
                None,
            );
        }
        let fresh_row = &snap.fresh[t * q_dim..(t + 1) * q_dim];
        for (a, b) in out[..q_dim].iter().zip(fresh_row.iter()) {
            if a.to_bits() != b.to_bits() {
                return false;
            }
        }
    }
    true
}

/// Run ONE posture: the corpus window (one teacher-forced sequence) then the
/// needle instances (independent sequences, cache + register reset between).
/// `armed` names the armed FULL-ATTENTION layers; `shift` selects consume-own
/// (capture) vs consume-previous (shift); `want_records` harvests the corpus
/// part's records and runs the score-pass canary (requires the Q capture,
/// which this arms iff `want_records`).
#[allow(clippy::too_many_arguments)]
pub fn run_posture(
    body: &CensusBody<'_>,
    config: &Config,
    rope_freq: &RopeFreqTable,
    suites: &SuiteTokens<'_>,
    armed: &[usize],
    shift: bool,
    want_records: bool,
) -> Result<PostureResult, String> {
    let layer_types = body.layer_types();
    let max_positions = suites.max_len();
    if max_positions == 0 {
        return Err("shift_census: empty suites".to_string());
    }
    let state = if armed.is_empty() {
        None
    } else {
        Some(ShiftCensusState::new_armed(
            config,
            layer_types,
            max_positions,
            shift,
            armed,
        )?)
    };
    let mut cache = HybridCache::with_layer_types_bounded(config, layer_types, max_positions);
    let mut scratch = HybridForwardScratch::new(config);
    if want_records {
        scratch.sink_audit_q = Some(SinkAuditQCapture::new(config, layer_types, max_positions));
    }
    scratch.shift_census = state;
    let mut logits = vec![0.0f32; config.vocab_size];
    let mut golden = crate::golden_nll::GoldenNllScratch::with_vocab(config.vocab_size);
    let mut hasher = blake3::Hasher::new();

    // --- corpus part (one sequence; records accumulate here) ---
    let mut nll_sum = 0.0f64;
    let mut scored = 0usize;
    for (pos, &tok) in suites.corpus.iter().enumerate() {
        if let Some(cap) = scratch.sink_audit_q.as_mut() {
            cap.pos = pos;
        }
        let out = body.forward_step(
            &mut logits,
            &mut cache,
            tok,
            pos,
            config,
            &mut scratch,
            rope_freq,
        );
        if pos + 1 < suites.corpus.len() {
            let r = golden.read_target(out, suites.corpus[pos + 1]);
            nll_sum += r.nll;
            scored += 1;
        }
        let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
        hasher.update(&bytes);
    }
    let logits_digest: [u8; 32] = *hasher.finalize().as_bytes();
    let corpus_pooled_nll = if scored > 0 {
        nll_sum / scored as f64
    } else {
        0.0
    };

    // --- harvest the corpus part's records + the score-pass canary BEFORE
    //     the needle part resets the cache (the canary reads this run's K/V).
    let (records, score_pass_ok) = if want_records {
        let state = scratch
            .shift_census
            .as_mut()
            .ok_or("shift_census: records wanted but the state vanished")?;
        let qcap = scratch
            .sink_audit_q
            .take()
            .ok_or("shift_census: records wanted but the Q capture vanished")?;
        let armed_layers = state.armed_layers();
        let mut snaps = Vec::with_capacity(armed_layers.len());
        let mut ok = Vec::with_capacity(armed_layers.len());
        for l in armed_layers {
            let record = state
                .records
                .get(l)
                .and_then(|r| r.as_ref())
                .ok_or("shift_census: armed record vanished")?;
            snaps.push(record.snapshot());
            let mut re_out = vec![0.0f32; config.n_head * config.head_dim];
            let mut re_scores = vec![0.0f32; config.n_head * config.block_size];
            ok.push(score_pass_matches(
                config,
                &cache,
                &qcap,
                snaps.last().expect("just pushed"),
                l,
                &mut re_out,
                &mut re_scores,
            ));
        }
        (snaps, ok)
    } else {
        (Vec::new(), Vec::new())
    };

    // --- needle part (independent sequences: reset cache + register) ---
    let mut exact_hits = 0usize;
    let mut tight_hits = 0usize;
    let mut tight_total = 0usize;
    let mut deep_hits = 0usize;
    let mut deep_total = 0usize;
    let mut needle_nll = 0.0f64;
    let mut needle_scored = 0usize;
    for inst in suites.needles {
        cache.reset();
        if let Some(st) = scratch.shift_census.as_mut() {
            st.reset_rows();
        }
        let mut inst_exact = true;
        let tight = inst.family == NeedleFamily::Tight;
        for (pos, &tok) in inst.tokens.iter().enumerate() {
            let out = body.forward_step(
                &mut logits,
                &mut cache,
                tok,
                pos,
                config,
                &mut scratch,
                rope_freq,
            );
            let predicts_answer =
                pos + 1 >= inst.answer_start && pos + 1 < inst.answer_start + inst.answer_len;
            if predicts_answer {
                if argmax_first(out) != inst.tokens[pos + 1] {
                    inst_exact = false;
                }
                let r = golden.read_target(out, inst.tokens[pos + 1]);
                needle_nll += r.nll;
                needle_scored += 1;
            }
        }
        if inst_exact {
            exact_hits += 1;
            if tight {
                tight_hits += 1;
            } else {
                deep_hits += 1;
            }
        }
        if tight {
            tight_total += 1;
        } else {
            deep_total += 1;
        }
    }
    let needles = NeedleMetrics {
        exact: if suites.needles.is_empty() {
            0.0
        } else {
            exact_hits as f64 / suites.needles.len() as f64
        },
        pooled_nll: if needle_scored > 0 {
            needle_nll / needle_scored as f64
        } else {
            0.0
        },
        exact_tight: if tight_total > 0 {
            tight_hits as f64 / tight_total as f64
        } else {
            0.0
        },
        exact_deep: if deep_total > 0 {
            deep_hits as f64 / deep_total as f64
        } else {
            0.0
        },
        instances: suites.needles.len(),
        scored_positions: needle_scored,
    };

    Ok(PostureResult {
        corpus_pooled_nll,
        corpus_scored: scored,
        logits_digest,
        needles,
        records,
        score_pass_ok,
    })
}

/// The full-attention layer indices, ascending (the census's eligible set).
pub fn fa_layers(layer_types: &[DeltaNetLayerType]) -> Vec<usize> {
    layer_types
        .iter()
        .enumerate()
        .filter_map(|(l, lt)| (*lt == DeltaNetLayerType::Attention).then_some(l))
        .collect()
}

// ---------------------------------------------------------------------------
// T1b — the cumulative multi-layer census (the T2a licence: single-layer
// retention ≠ multi-layer retention; the stacked-error read)
// ---------------------------------------------------------------------------

/// The retention band: the paper's training-free evidence covers ≤3.0pp
/// per-layer; T1b's ladder stops at the cumulative needle-exact-drop edge
/// of the same size (the pre-registered band, never a silent retune).
pub const CUMULATIVE_RETENTION_BAND: f64 = 0.03;

/// One ladder step's read (one frozen read per step — the T1a law).
#[derive(Debug, Clone)]
pub struct T1bLadderRow {
    /// The set size AFTER this addition (|𝒦| candidate).
    pub set_size: usize,
    /// The layer this step ADDED (the damage-ascending order).
    pub added: usize,
    /// The candidate set (the prefix of the order), ascending-damage order.
    pub set: Vec<usize>,
    pub corpus_nll: f64,
    pub dnll: f64,
    pub needle_exact: f64,
    /// cumulative drop = base.exact − this run's exact (f64).
    pub exact_drop: f64,
    pub verdict: ShiftVerdict,
}

/// The T1b verdict: the largest retention-passing set + the full ladder.
#[derive(Debug, Clone)]
pub struct T1bCensus {
    pub meta: CensusMeta,
    pub base_corpus_nll: f64,
    pub base_needle_exact: f64,
    /// The ladder rows in execution order (one frozen read each).
    pub ladder: Vec<T1bLadderRow>,
    /// The largest retention-passing set (the last passing prefix), as
    /// layer indices in damage-ascending order.
    pub k_set: Vec<usize>,
    /// The pinned KV share: (|𝒦| / n_fa) × the arithmetic read share.
    pub s_k: f64,
    /// The read share the S_K formula used (disclosed beside the number).
    pub read_share: f64,
    /// The band the ladder stopped at (disclosed beside the number).
    pub band: f64,
    /// Whether the ladder ended by the band edge (false = every prefix
    /// passed — the full set is 𝒦).
    pub stopped_at_band: bool,
}

/// The T1b cumulative census: add layers in `order` (ascending
/// retention-damage — the T1a rows' order), RE-READ needle + ΔNLL after
/// each addition, stop at the retention-band edge. One frozen read per
/// ladder step. The base = the unshifted run (armed empty).
#[allow(clippy::too_many_arguments)]
pub fn run_census_cumulative(
    body: &CensusBody<'_>,
    config: &Config,
    rope_freq: &RopeFreqTable,
    suites: &SuiteTokens<'_>,
    meta: CensusMeta,
    order: &[usize],
    band: f64,
) -> Result<T1bCensus, String> {
    if order.is_empty() {
        return Err("shift_census t1b: empty conversion order".to_string());
    }
    let layer_types = body.layer_types();
    let fa = fa_layers(layer_types);
    if order.iter().any(|l| !fa.contains(l)) {
        return Err("shift_census t1b: the order names a non-FA layer".to_string());
    }
    let n_fa = fa.len();

    // The base read (unshifted).
    let base = run_posture(body, config, rope_freq, suites, &[], false, false)?;

    let mut ladder = Vec::with_capacity(order.len());
    let mut k_set: Vec<usize> = Vec::new();
    let mut stopped_at_band = false;
    for &l in order.iter() {
        let mut set = k_set.clone();
        set.push(l);
        let run = run_posture(body, config, rope_freq, suites, &set, true, false)?;
        let dnll = run.corpus_pooled_nll - base.corpus_pooled_nll;
        let drop = base.needles.exact - run.needles.exact;
        let verdict = if drop > band {
            ShiftVerdict::RefusedCatastrophic
        } else {
            ShiftVerdict::Pass
        };
        ladder.push(T1bLadderRow {
            set_size: set.len(),
            added: l,
            set: set.clone(),
            corpus_nll: run.corpus_pooled_nll,
            dnll,
            needle_exact: run.needles.exact,
            exact_drop: drop,
            verdict,
        });
        if drop > band {
            stopped_at_band = true;
            break;
        }
        k_set = set;
    }

    // The pinned KV share (the T1b law: S_K = (|𝒦|/n_fa) × the arithmetic
    // read share; the share value rides the caller's posture record).
    let read_share = meta.read_share;
    let s_k = (k_set.len() as f64 / n_fa as f64) * read_share;

    Ok(T1bCensus {
        meta,
        base_corpus_nll: base.corpus_pooled_nll,
        base_needle_exact: base.needles.exact,
        ladder,
        s_k,
        k_set,
        read_share,
        band,
        stopped_at_band,
    })
}

impl T1bCensus {
    /// The canonical payload bytes (everything before the blake3 trailer).
    fn payload_bytes(&self) -> Vec<u8> {
        const T1B_MAGIC_VERSION: u8 = 1;
        let mut b = Vec::new();
        b.push(T1B_MAGIC_VERSION);
        b.extend_from_slice(&(self.ladder.len() as u32).to_le_bytes());
        b.extend_from_slice(&(self.meta.window as u32).to_le_bytes());
        b.extend_from_slice(&self.base_corpus_nll.to_le_bytes());
        b.extend_from_slice(&self.base_needle_exact.to_le_bytes());
        b.extend_from_slice(&self.s_k.to_le_bytes());
        b.extend_from_slice(&self.read_share.to_le_bytes());
        b.extend_from_slice(&self.band.to_le_bytes());
        b.push(self.stopped_at_band as u8);
        b.extend_from_slice(&(self.k_set.len() as u32).to_le_bytes());
        for &l in &self.k_set {
            b.extend_from_slice(&(l as u32).to_le_bytes());
        }
        for s in [
            self.meta.model_path.as_str(),
            self.meta.model_digest.as_str(),
            self.meta.corpus_digest.as_str(),
            self.meta.needle_digest.as_str(),
            self.meta.config_digest.as_str(),
        ] {
            b.extend_from_slice(&(s.len() as u32).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        }
        for row in &self.ladder {
            b.extend_from_slice(&(row.set_size as u32).to_le_bytes());
            b.extend_from_slice(&(row.added as u32).to_le_bytes());
            for v in [row.corpus_nll, row.dnll, row.needle_exact, row.exact_drop] {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b.push(row.verdict.as_u8());
        }
        b.shrink_to_fit();
        b
    }

    /// Write the T1BC1 artifact: magic + version + payload + blake3 trailer.
    pub fn write_artifact(&self, path: &std::path::Path) -> std::io::Result<Vec<u8>> {
        const T1B_MAGIC: &[u8; 6] = b"T1BC1\x01";
        let payload = self.payload_bytes();
        let mut out = Vec::with_capacity(payload.len() + T1B_MAGIC.len() + 32);
        out.extend_from_slice(T1B_MAGIC);
        out.extend_from_slice(&payload);
        let digest = blake3::hash(&payload);
        out.extend_from_slice(digest.as_bytes());
        std::fs::write(path, &out)?;
        Ok(digest.as_bytes().to_vec())
    }
}

// ---------------------------------------------------------------------------
// Census verdicts + artifact
// ---------------------------------------------------------------------------

/// The per-layer eligibility verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShiftVerdict {
    Pass,
    RefusedCatastrophic,
}

impl ShiftVerdict {
    pub fn as_u8(self) -> u8 {
        match self {
            ShiftVerdict::Pass => 0,
            ShiftVerdict::RefusedCatastrophic => 1,
        }
    }
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(ShiftVerdict::Pass),
            1 => Some(ShiftVerdict::RefusedCatastrophic),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            ShiftVerdict::Pass => "Pass",
            ShiftVerdict::RefusedCatastrophic => "RefusedCatastrophic",
        }
    }
}

/// One armed layer's census row (the eligibility table's DATA row).
#[derive(Debug, Clone)]
pub struct ShiftLayerRow {
    pub layer_idx: usize,
    pub corpus_nll_base: f64,
    pub corpus_nll_shift: f64,
    pub needle_exact_base: f64,
    pub needle_exact_shift: f64,
    pub needle_nll_base: f64,
    pub needle_nll_shift: f64,
    pub tight_exact_base: f64,
    pub tight_exact_shift: f64,
    pub deep_exact_base: f64,
    pub deep_exact_shift: f64,
    pub verdict: ShiftVerdict,
}

/// The canary verdicts (every one must be true — a false refuses the census).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CanaryVerdicts {
    /// determinism ×2: the capture repeat's records + logits digest
    /// byte-identical to the first capture run.
    pub determinism_x2: bool,
    /// score-pass recomputation matched for every armed layer.
    pub score_pass: bool,
    /// fresh bit-identity capture vs shift, every armed layer.
    pub fresh_bit_identity: bool,
    /// consumed == previous step's consumed (register law), every armed layer.
    pub consumed_is_previous: bool,
    /// the armed-unshifted posture is bit-inert vs the unarmed posture.
    pub disarm_inert: bool,
}

/// Census-level metadata (digest-pinned in the artifact).
#[derive(Debug, Clone)]
pub struct CensusMeta {
    pub model_path: String,
    pub model_digest: String,
    pub corpus_digest: String,
    pub needle_digest: String,
    pub config_digest: String,
    pub window: usize,
    pub body: &'static str,
    /// The arithmetic KV read share at the serving posture (the T1b S_K
    /// formula's share term — 0.72 at the f32 posture per the POSTURE
    /// AMENDMENT; disclosed beside the number, never assumed).
    pub read_share: f64,
}

/// The complete census verdict.
#[derive(Debug, Clone)]
pub struct ShiftCensus {
    pub meta: CensusMeta,
    pub base: PostureMetrics,
    pub rows: Vec<ShiftLayerRow>,
    pub canaries: CanaryVerdicts,
}

/// The base (unshifted) posture's readings the rows diff against.
#[derive(Debug, Clone, Copy)]
pub struct PostureMetrics {
    pub corpus_pooled_nll: f64,
    pub needle_exact: f64,
    pub needle_nll: f64,
    pub needle_exact_tight: f64,
    pub needle_exact_deep: f64,
}

fn digest_hex(d: &[u8; 32]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// The full census: base capture + determinism repeat + one shift run per
/// full-attention layer + the disarm-inert check, all canaries enforced
/// (any false → typed refusal, never a wrong verdict). One frozen read per
/// suite: every reported metric comes from exactly one run.
#[allow(clippy::too_many_arguments)]
pub fn run_census(
    body: &CensusBody<'_>,
    config: &Config,
    rope_freq: &RopeFreqTable,
    suites: &SuiteTokens<'_>,
    meta: CensusMeta,
) -> Result<ShiftCensus, String> {
    let layer_types = body.layer_types();
    let fa = fa_layers(layer_types);
    if fa.is_empty() {
        return Err("shift_census: no full-attention layers in the model".to_string());
    }

    // Run A — the base capture (all FA layers armed, shift = false).
    let base = run_posture(body, config, rope_freq, suites, &fa, false, true)?;
    // Run A' — the determinism repeat.
    let repeat = run_posture(body, config, rope_freq, suites, &fa, false, true)?;

    let determinism_x2 = repeat.corpus_pooled_nll.to_bits() == base.corpus_pooled_nll.to_bits()
        && repeat.logits_digest == base.logits_digest
        && repeat
            .records
            .iter()
            .zip(base.records.iter())
            .all(|(a, b)| a.bits_eq(b))
        && repeat.records.len() == base.records.len();
    // Canary leg 3 — the score-pass recomputation (both capture runs).
    let score_pass =
        base.score_pass_ok.iter().all(|&ok| ok) && repeat.score_pass_ok.iter().all(|&ok| ok);

    // The disarm-inert check — an unarmed posture must be bit-identical to
    // the armed-but-unshifted capture (the swap-off path consumes own).
    let unarmed = run_posture(body, config, rope_freq, suites, &[], false, false)?;
    let disarm_inert = unarmed.logits_digest == base.logits_digest
        && unarmed.corpus_pooled_nll.to_bits() == base.corpus_pooled_nll.to_bits()
        && unarmed.needles.exact == base.needles.exact
        && unarmed.needles.pooled_nll.to_bits() == base.needles.pooled_nll.to_bits();

    let mut rows = Vec::with_capacity(fa.len());
    let mut fresh_bit_identity = true;
    let mut consumed_is_previous = true;
    for (slot, &l) in fa.iter().enumerate() {
        let shift_run = run_posture(body, config, rope_freq, suites, &[l], true, true)?;
        let snap = shift_run
            .records
            .first()
            .ok_or("shift_census: shift run produced no record")?;
        let base_snap = &base.records[slot];

        // Canary leg 1: fresh bit-identity.
        let fresh_ok = snap.fresh.len() == base_snap.fresh.len()
            && snap
                .fresh
                .iter()
                .zip(base_snap.fresh.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits());
        fresh_bit_identity &= fresh_ok;

        // Canary leg 2: consumed[t] == base.consumed[t − 1] (t ≥ 1);
        // consumed[0] == base.consumed[0] (register empty at step 0) — the
        // ONE helper home (the fixture battery calls the same fn).
        let q = config.n_head * config.head_dim;
        let consumed_ok = consumed_matches_shifted_of(snap, base_snap, q);
        consumed_is_previous &= consumed_ok;

        let drop = base.needles.exact - shift_run.needles.exact;
        let verdict = if drop > CATASTROPHIC_DROP {
            ShiftVerdict::RefusedCatastrophic
        } else {
            ShiftVerdict::Pass
        };
        rows.push(ShiftLayerRow {
            layer_idx: l,
            corpus_nll_base: base.corpus_pooled_nll,
            corpus_nll_shift: shift_run.corpus_pooled_nll,
            needle_exact_base: base.needles.exact,
            needle_exact_shift: shift_run.needles.exact,
            needle_nll_base: base.needles.pooled_nll,
            needle_nll_shift: shift_run.needles.pooled_nll,
            tight_exact_base: base.needles.exact_tight,
            tight_exact_shift: shift_run.needles.exact_tight,
            deep_exact_base: base.needles.exact_deep,
            deep_exact_shift: shift_run.needles.exact_deep,
            verdict,
        });
    }

    let canaries = CanaryVerdicts {
        determinism_x2,
        score_pass,
        fresh_bit_identity,
        consumed_is_previous,
        disarm_inert,
    };
    if !(determinism_x2 && score_pass && fresh_bit_identity && consumed_is_previous && disarm_inert)
    {
        return Err(format!(
            "shift_census: canary floor refused — determinism={} score_pass={} fresh={} consumed={} disarm={}",
            determinism_x2, score_pass, fresh_bit_identity, consumed_is_previous, disarm_inert
        ));
    }

    Ok(ShiftCensus {
        meta,
        base: PostureMetrics {
            corpus_pooled_nll: base.corpus_pooled_nll,
            needle_exact: base.needles.exact,
            needle_nll: base.needles.pooled_nll,
            needle_exact_tight: base.needles.exact_tight,
            needle_exact_deep: base.needles.exact_deep,
        },
        rows,
        canaries,
    })
}

impl ShiftCensus {
    /// The canonical payload bytes (everything before the blake3 trailer).
    fn payload_bytes(&self) -> Vec<u8> {
        let mut b = Vec::new();
        b.push(SHIFT_CENSUS_VERSION);
        b.extend_from_slice(&(self.rows.len() as u32).to_le_bytes());
        b.extend_from_slice(&(self.meta.window as u32).to_le_bytes());
        b.extend_from_slice(&(self.base.corpus_pooled_nll.to_le_bytes()));
        for v in [
            self.base.needle_exact,
            self.base.needle_nll,
            self.base.needle_exact_tight,
            self.base.needle_exact_deep,
        ] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        let canaries = self.canaries;
        for ok in [
            canaries.determinism_x2,
            canaries.score_pass,
            canaries.fresh_bit_identity,
            canaries.consumed_is_previous,
            canaries.disarm_inert,
        ] {
            b.push(ok as u8);
        }
        for s in [
            self.meta.model_path.as_str(),
            self.meta.model_digest.as_str(),
            self.meta.corpus_digest.as_str(),
            self.meta.needle_digest.as_str(),
            self.meta.config_digest.as_str(),
            self.meta.body,
        ] {
            b.extend_from_slice(&(s.len() as u32).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        }
        for row in &self.rows {
            b.extend_from_slice(&(row.layer_idx as u32).to_le_bytes());
            for v in [
                row.corpus_nll_base,
                row.corpus_nll_shift,
                row.needle_exact_base,
                row.needle_exact_shift,
                row.needle_nll_base,
                row.needle_nll_shift,
                row.tight_exact_base,
                row.tight_exact_shift,
                row.deep_exact_base,
                row.deep_exact_shift,
            ] {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b.push(row.verdict.as_u8());
        }
        b.shrink_to_fit();
        b
    }

    /// Write the SHIFTC1 artifact: magic + version + payload + blake3 trailer.
    pub fn write_artifact(&self, path: &std::path::Path) -> std::io::Result<Vec<u8>> {
        let payload = self.payload_bytes();
        let mut out = Vec::with_capacity(payload.len() + SHIFT_CENSUS_MAGIC.len() + 1 + 32);
        out.extend_from_slice(SHIFT_CENSUS_MAGIC);
        out.push(SHIFT_CENSUS_VERSION);
        out.extend_from_slice(&payload);
        let digest = blake3::hash(&payload);
        out.extend_from_slice(digest.as_bytes());
        std::fs::write(path, &out)?;
        Ok(digest.as_bytes().to_vec())
    }

    /// Read back + verify an artifact (round-trip check; refuses on any
    /// digest/shape mismatch). Returns the parsed census-level fields.
    pub fn read_artifact(path: &std::path::Path) -> Result<ShiftCensusReadback, String> {
        let raw = std::fs::read(path).map_err(|e| format!("read artifact: {e}"))?;
        if raw.len() < SHIFT_CENSUS_MAGIC.len() + 1 + 32 + 1 {
            return Err("shift_census artifact: too short".to_string());
        }
        if &raw[..SHIFT_CENSUS_MAGIC.len()] != SHIFT_CENSUS_MAGIC {
            return Err("shift_census artifact: magic mismatch".to_string());
        }
        if raw[SHIFT_CENSUS_MAGIC.len()] != SHIFT_CENSUS_VERSION {
            return Err(format!(
                "shift_census artifact: version {} unsupported",
                raw[SHIFT_CENSUS_MAGIC.len()]
            ));
        }
        let trailer_start = raw.len() - 32;
        let payload = &raw[SHIFT_CENSUS_MAGIC.len() + 1..trailer_start];
        let expect = blake3::hash(payload);
        if expect.as_bytes() != &raw[trailer_start..] {
            return Err("shift_census artifact: blake3 trailer mismatch".to_string());
        }
        let mut c = Cursor::new(payload);
        let version = c.read_u8()?;
        if version != SHIFT_CENSUS_VERSION {
            return Err(format!("shift_census payload version {version}"));
        }
        let n_rows = c.read_u32()? as usize;
        let window = c.read_u32()? as usize;
        let base_nll = c.read_f64()?;
        let mut base = [0.0f64; 4];
        for v in base.iter_mut() {
            *v = c.read_f64()?;
        }
        let mut canaries = [false; 5];
        for ok in canaries.iter_mut() {
            *ok = c.read_u8()? == 1;
        }
        let mut strings = Vec::with_capacity(6);
        for _ in 0..6 {
            let len = c.read_u32()? as usize;
            let bytes = c.read_bytes(len)?;
            strings.push(String::from_utf8(bytes).map_err(|_| "artifact string not utf8")?);
        }
        let mut rows = Vec::with_capacity(n_rows);
        for _ in 0..n_rows {
            let layer_idx = c.read_u32()? as usize;
            let mut vals = [0.0f64; 10];
            for v in vals.iter_mut() {
                *v = c.read_f64()?;
            }
            let verdict =
                ShiftVerdict::from_u8(c.read_u8()?).ok_or("artifact verdict byte out of range")?;
            rows.push(ShiftLayerRow {
                layer_idx,
                corpus_nll_base: base_nll,
                corpus_nll_shift: vals[1],
                needle_exact_base: vals[2],
                needle_exact_shift: vals[3],
                needle_nll_base: vals[4],
                needle_nll_shift: vals[5],
                tight_exact_base: vals[6],
                tight_exact_shift: vals[7],
                deep_exact_base: vals[8],
                deep_exact_shift: vals[9],
                verdict,
            });
        }
        Ok(ShiftCensusReadback {
            window,
            base_corpus_nll: base_nll,
            base_needle_exact: base[0],
            base_needle_nll: base[1],
            base_needle_exact_tight: base[2],
            base_needle_exact_deep: base[3],
            canaries,
            model_path: strings[0].clone(),
            model_digest: strings[1].clone(),
            corpus_digest: strings[2].clone(),
            needle_digest: strings[3].clone(),
            config_digest: strings[4].clone(),
            body: strings[5].clone(),
            rows,
        })
    }

    /// The digest hex of the payload (the artifact's identity beside the file).
    pub fn payload_digest(&self) -> String {
        let d: [u8; 32] = *blake3::hash(&self.payload_bytes()).as_bytes();
        digest_hex(&d)
    }
}

/// The parsed artifact (the round-trip readback).
#[derive(Debug, Clone)]
pub struct ShiftCensusReadback {
    pub window: usize,
    pub base_corpus_nll: f64,
    pub base_needle_exact: f64,
    pub base_needle_nll: f64,
    pub base_needle_exact_tight: f64,
    pub base_needle_exact_deep: f64,
    pub canaries: [bool; 5],
    pub model_path: String,
    pub model_digest: String,
    pub corpus_digest: String,
    pub needle_digest: String,
    pub config_digest: String,
    pub body: String,
    pub rows: Vec<ShiftLayerRow>,
}

/// A minimal little-endian cursor over the payload bytes.
struct Cursor<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Cursor<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, i: 0 }
    }
    fn read_u8(&mut self) -> Result<u8, String> {
        if self.i >= self.b.len() {
            return Err("artifact payload truncated".to_string());
        }
        let v = self.b[self.i];
        self.i += 1;
        Ok(v)
    }
    fn read_u32(&mut self) -> Result<u32, String> {
        if self.i + 4 > self.b.len() {
            return Err("artifact payload truncated".to_string());
        }
        let mut t = [0u8; 4];
        t.copy_from_slice(&self.b[self.i..self.i + 4]);
        self.i += 4;
        Ok(u32::from_le_bytes(t))
    }
    fn read_f64(&mut self) -> Result<f64, String> {
        if self.i + 8 > self.b.len() {
            return Err("artifact payload truncated".to_string());
        }
        let mut t = [0u8; 8];
        t.copy_from_slice(&self.b[self.i..self.i + 8]);
        self.i += 8;
        Ok(f64::from_le_bytes(t))
    }
    fn read_bytes(&mut self, len: usize) -> Result<Vec<u8>, String> {
        if self.i + len > self.b.len() {
            return Err("artifact payload truncated".to_string());
        }
        let v = self.b[self.i..self.i + len].to_vec();
        self.i += len;
        Ok(v)
    }
}

// ---------------------------------------------------------------------------
// Config digest helper (the run-level pin)
// ---------------------------------------------------------------------------

/// The config pin: the fields the forward arithmetic reads, canonical LE
/// bytes (the census posture's identity beside the model digest).
pub fn config_digest(config: &Config, layer_types: &[DeltaNetLayerType]) -> [u8; 32] {
    let mut b = Vec::new();
    for v in [
        config.vocab_size as u64,
        config.block_size as u64,
        config.n_embd as u64,
        config.n_head as u64,
        config.head_dim as u64,
        config.mlp_hidden as u64,
        config.n_layer as u64,
        config.n_kv_head as u64,
    ] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b.extend_from_slice(&config.rope_theta.to_le_bytes());
    b.extend_from_slice(&config.rms_norm_eps.to_bits().to_le_bytes());
    for lt in layer_types {
        b.push(match lt {
            DeltaNetLayerType::DeltaNet => 0,
            DeltaNetLayerType::Attention => 1,
        });
    }
    *blake3::hash(&b).as_bytes()
}
