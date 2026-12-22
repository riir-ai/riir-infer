//! The closed-form fact-write lane (riir-infer Issue 1189) — overlay-at-dequant
//! apply + the teacher-forced capture sink + the [`FactWriteModel`] adapter.
//!
//! Posture (the issue's boundary, verbatim in law):
//!
//! - **The base artifact never moves.** A write is a rank-r FP overlay pair
//!   ([`katgpt_core::quant_error_lora::QuantErrorLora`], reused — never forked)
//!   folded AFTER the down-proj matvec/matmat at the MLP site. Undo is exact
//!   (drop the overlay table), provenance stays clean (the sealed envelope
//!   pins the base BLAKE3 — [`mount`] verifies it against the loaded weights
//!   and refuses a mismatch loud).
//! - **Demote is byte-identical.** `closed_form_overlays: None` (and the
//!   feature off entirely) leaves every forward untouched; the armed path is
//!   one `Option::is_some` branch per layer per MLP block.
//! - **The solve lives katgpt-core-side** ([`katgpt_core::closed_form_weight_write`],
//!   feature-gated there): this module only implements the [`FactWriteModel`]
//!   seam over the loaded dense weights + captures keys/residual through the
//!   batched prefill (the capture-sink pattern of Issue 981's `sink_audit` —
//!   the sink rides [`crate::deltanet::forward::PrefillContext`], cfg-gated,
//!   `None` = never read or written).
//!
//! Cell A = `Qwen3.5-0.8B-Base-Q8_0.gguf` (the qwen35-hybrid dense lane —
//! the `needle_eviction_gate` posture); Cell B = `qwen3.8-27b-Q4_K_M.gguf`
//! (Metal, a later slice — the GPU arm's overlay apply is its own rung).
//! Both postures apply at dequant on structural grounds (R648 §6); the
//! in-lattice pair on Cell A is T4's one honest fragility measurement.

use crate::deltanet::weights::QwenDeltaNetWeights;
use crate::types::Config;
use katgpt_core::quant_error_lora::QuantErrorLora;

/// The mounted overlay table: per-EDITED-layer rank-r pairs in the sealed
/// envelope's canonical order. The fold scratch is CALLER-owned (the
/// forward's reused buffers — the G4 scratch discipline).
///
/// The forward reads `Option<&WriteOverlays>` off the weights struct (decode)
/// and off the prefill context (batched MLP — the adapter arms the ctx field
/// from the weights table before each teacher-forced pass). Empty per-layer
/// pair lists are legal (a no-op layer).
#[derive(Clone)]
pub struct WriteOverlays {
    /// `(edited_layer, pairs)` ascending by layer. Pairs in canonical
    /// (fact-asc) order — the envelope's `pairs_all` order.
    layers: Vec<(usize, Vec<QuantErrorLora>)>,
    /// The edited layer ids (ascending) — the stable slice the
    /// `FactWriteModel::edited_layers` seam hands the constructor.
    edited: Vec<usize>,
    /// Max rank across all mounted pairs. The fold's `[rank]` scratch is
    /// CALLER-owned (the forward's reused buffers — the G4 scratch
    /// discipline); this bound pins the debug check.
    max_rank: usize,
}

impl WriteOverlays {
    /// The edited layers this table carries (ascending).
    pub fn edited_layers(&self) -> &[usize] {
        &self.edited
    }

    /// Consume the table back into raw `(layer, pair)` rows — the
    /// re-mount path (`set_layer_overlays`'s replace-this-layer arm).
    pub fn into_rows(self) -> Vec<(usize, QuantErrorLora)> {
        let mut rows = Vec::new();
        for (l, pairs) in self.layers {
            for p in pairs {
                rows.push((l, p));
            }
        }
        rows
    }

    /// Widest mounted rank — the caller sizes the fold scratch to this.
    pub fn max_rank(&self) -> usize {
        self.max_rank
    }

    /// Fold every pair mounted for `layer` into `y`: `y += B·(A·key)` per
    /// pair, canonical order, caller scratch. `layer` not mounted = no-op.
    ///
    /// Deterministic fold order (ascending pair index) per the Issue-940
    /// reduction-order law — the sum crosses no sync boundary today, but the
    /// sidecar/e2e cells compare bit-for-bit, so the order is pinned anyway.
    /// `scratch` must be `>= pair.rank` wide (the forward's reused buffer;
    /// zero-allocation hot path).
    #[inline]
    pub fn apply(&self, layer: usize, key: &[f32], y: &mut [f32], scratch: &mut [f32]) {
        for (l, pairs) in &self.layers {
            if *l != layer {
                continue;
            }
            for pair in pairs.iter() {
                debug_assert!(pair.rank <= self.max_rank, "pair rank past the mount bound");
                debug_assert!(scratch.len() >= pair.rank, "fold scratch too narrow");
                pair.apply_correction_into(key, y, scratch);
            }
            break;
        }
    }
}

/// Build the overlay table from the sealed envelope's pairs, verifying the
/// envelope's base-weights digest against `weights` (the envelope pins the
/// BLAKE3 the solve was constructed over — a mismatched base refuses loud).
///
/// `pairs` is the envelope's [`pairs_all`](katgpt_core::closed_form_weight_write::ClosedFormWriteEnvelope::pairs_all)
/// output: `(edited_layer, pair)` in canonical (fact-asc, layer-asc) order.
pub fn mount_from_envelope(
    weights: &QwenDeltaNetWeights,
    envelope: &katgpt_core::closed_form_weight_write::ClosedFormWriteEnvelope,
) -> Result<WriteOverlays, String> {
    let digest = weights_digest(weights);
    let expected = envelope.base_digest();
    if digest != expected {
        return Err(format!(
            "closed_form_write: envelope base digest {:02x?} != loaded weights {:02x?} — refusing to mount",
            &expected[..4],
            &digest[..4]
        ));
    }
    let pairs = pairs_in_layer_fold_order(envelope.pairs_all());
    Ok(mount(pairs))
}

/// The envelope's [`pairs_all`](katgpt_core::closed_form_weight_write::ClosedFormWriteEnvelope::pairs_all)
/// order is fact-asc then layer-asc; the armed table's canonical order is
/// LAYER-grouped (a layer's pairs adjacent, fact-asc within — the
/// `install_fact` composition order the Issue-940 fold pin reads). One
/// STABLE sort restores it: a multi-fact envelope fed to [`mount`] unsorted
/// would trip the ascending-groups assert (and in a release build, silently
/// fold only the first fact's pair at every shared layer). Single-fact
/// envelopes are already in fold order — the sort is a no-op there.
pub fn pairs_in_layer_fold_order(
    mut pairs: Vec<(usize, QuantErrorLora)>,
) -> Vec<(usize, QuantErrorLora)> {
    pairs.sort_by_key(|(layer, _)| *layer);
    pairs
}

/// Build the overlay table from raw `(edited_layer, pair)` rows (the T2
/// harness path; the envelope-verified path is [`mount_from_envelope`]).
/// Refuses an empty table (mounting nothing is `None`, not an empty table —
/// the demote posture is explicit at the call site).
pub fn mount(pairs: Vec<(usize, QuantErrorLora)>) -> WriteOverlays {
    assert!(
        !pairs.is_empty(),
        "closed_form_write: empty mount — use None"
    );
    let mut layers: Vec<(usize, Vec<QuantErrorLora>)> = Vec::new();
    let mut max_rank = 0usize;
    for (layer, pair) in pairs {
        max_rank = max_rank.max(pair.rank);
        match layers.last_mut() {
            Some((l, ps)) if *l == layer => ps.push(pair),
            _ => layers.push((layer, vec![pair])),
        }
    }
    debug_assert!(
        layers.windows(2).all(|w| w[0].0 < w[1].0),
        "mount: layer rows must ascend (canonical envelope order)"
    );
    let edited: Vec<usize> = layers.iter().map(|(l, _)| *l).collect();
    WriteOverlays {
        layers,
        edited,
        max_rank,
    }
}

/// BLAKE3 over the loaded dense weights — the SAME canonical fold the GGUF
/// artifact digest uses is not available here (the weights are dequantized
/// in-memory), so this digest is defined as: BLAKE3 over the streamed
/// f32 little-endian bytes of (wte, final_norm, lm_head, per-layer weights
/// in field order). The envelope must be constructed over the SAME function's
/// output (`FactWriteModel::base_weights_digest` below) — the constructor
/// reads the digest through the seam, so the two sides cannot disagree.
pub fn weights_digest(weights: &QwenDeltaNetWeights) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    let feed = |h: &mut blake3::Hasher, s: &[f32]| {
        for v in s {
            h.update(&v.to_le_bytes());
        }
    };
    feed(&mut h, &weights.wte);
    feed(&mut h, &weights.final_norm);
    // lm_head is tied to wte for Qwen 3.5 — feed it anyway so a future untie
    // is caught by the digest, not by a silent provenance hole. A cfg-aware
    // match, not `if let` — with the ternary arm compiled out the single
    // Dense variant makes `if let` irrefutable (clippy irrefutable_let_patterns).
    match &weights.lm_head {
        crate::deltanet::weights::Proj::Dense { data, .. } => feed(&mut h, data),
        #[cfg(feature = "deltanet_ternary_inference")]
        crate::deltanet::weights::Proj::Ternary(_) => {}
    }
    for layer in &weights.layers {
        feed_layer(&mut h, layer);
    }
    *h.finalize().as_bytes()
}

fn feed_layer(h: &mut blake3::Hasher, layer: &crate::deltanet::weights::DeltaNetLayerWeights) {
    let feed = |h: &mut blake3::Hasher, p: &crate::deltanet::weights::Proj| match p {
        crate::deltanet::weights::Proj::Dense { data, .. } => {
            for v in data.iter() {
                h.update(&v.to_le_bytes());
            }
        }
        #[cfg(feature = "deltanet_ternary_inference")]
        crate::deltanet::weights::Proj::Ternary(_) => {}
    };
    feed(h, &layer.in_proj_qkv);
    feed(h, &layer.in_proj_z);
    feed(h, &layer.in_proj_a);
    feed(h, &layer.in_proj_b);
    feed(h, &layer.out_proj);
    feed(h, &layer.gate_proj);
    feed(h, &layer.up_proj);
    feed(h, &layer.down_proj);
    for v in layer.conv1d_weight.iter() {
        h.update(&v.to_le_bytes());
    }
    // GDN gate + norm parameters — every learned per-layer vector feeds the
    // digest so an added gate parameter cannot silently escape provenance.
    for v in layer.a_log.iter() {
        h.update(&v.to_le_bytes());
    }
    for v in layer.dt_bias.iter() {
        h.update(&v.to_le_bytes());
    }
    for v in layer.linear_norm.iter() {
        h.update(&v.to_le_bytes());
    }
    for v in layer.attn_q_norm.iter() {
        h.update(&v.to_le_bytes());
    }
    for v in layer.attn_k_norm.iter() {
        h.update(&v.to_le_bytes());
    }
    feed(h, &layer.attn_wq);
    feed(h, &layer.attn_wk);
    feed(h, &layer.attn_wv);
    feed(h, &layer.attn_wo);
    for v in layer.input_norm.iter() {
        h.update(&v.to_le_bytes());
    }
    for v in layer.post_attn_norm.iter() {
        h.update(&v.to_le_bytes());
    }
}

/// Fold the mounted overlays for `layer` into a just-computed down-proj output.
/// The ONE helper every MLP call site rides; `None` = zero work.
///
/// Sites (all dense decode bodies + the batched prefill MLP):
/// - `forward_qwen_deltanet_body` / `_pruned_body` / `_evictable_body`
/// - `batched_mlp` (per-position slab rows)
#[inline]
pub fn apply_down_proj(
    overlays: Option<&WriteOverlays>,
    layer: usize,
    key: &[f32],
    y: &mut [f32],
    scratch: &mut [f32],
) {
    if let Some(t) = overlays {
        t.apply(layer, key, y, scratch);
    }
}

// ─── T1: the teacher-forced capture sink (the raw-row tap) ─────────────────

/// Raw-row capture of the MLP tap depth during a whole-prompt prefill — the
/// T1 seam feeding [`katgpt_core::closed_form_weight_write::LayerCapture`].
///
/// The sink rides [`crate::deltanet::forward::PrefillContext`] (the
/// `sink_audit` pattern: `None` = never read or written; the serving path
/// constructs it `None`). While mounted, `batched_mlp` appends, for every
/// EDITED layer, the down-proj input rows (the "key", `[seq_len × mlp]`)
/// and the layer-output residual rows (`[seq_len × n]`) — the exact tensors
/// the solve reads. Only the whole-prompt prefill path captures (chunked
/// prefill never mounts the sink — `capture_at` is a one-shot teacher-forced
/// pass).
#[derive(Clone, Default)]
pub struct CaptureSink {
    /// Edited layers to capture (ascending; the adapter's `edited_layers`).
    pub layers: Vec<usize>,
    /// Per captured layer, in `layers` order: keys `[rows × mlp]` row-major
    /// (rows appended in position order).
    pub keys: Vec<Vec<f32>>,
    /// Per captured layer, in `layers` order: layer-output residual rows
    /// `[rows × n]` row-major.
    pub resids: Vec<Vec<f32>>,
    /// Positions captured so far (the harvest's row count).
    pub rows: usize,
    /// mlp width (the key row width) — pinned by the first observe.
    pub mlp: usize,
    /// Residual width — pinned by the first observe.
    pub n: usize,
}

impl CaptureSink {
    /// A sink for `layers` (ascending). Panics loud on an empty set —
    /// capturing nothing is a caller bug, not a demote posture.
    pub fn new(mut layers: Vec<usize>) -> Self {
        assert!(!layers.is_empty(), "capture sink: empty layer set");
        layers.sort_unstable();
        layers.dedup();
        Self {
            layers,
            keys: Vec::new(),
            resids: Vec::new(),
            rows: 0,
            mlp: 0,
            n: 0,
        }
    }

    /// Observe one layer's MLP slab (called from `batched_mlp`): keys from
    /// the down-proj input slab, resids from the post-residual-add slab.
    /// Rows append in position order across layers — the sink holds ALL
    /// captured layers' slabs for THIS prefill; the harvest slices positions.
    pub fn observe_layer(
        &mut self,
        layer: usize,
        keys: &[f32],
        resids: &[f32],
        seq_len: usize,
        mlp: usize,
        n: usize,
    ) {
        if !self.layers.contains(&layer) {
            return;
        }
        if self.mlp == 0 {
            self.mlp = mlp;
            self.n = n;
        }
        debug_assert_eq!(self.mlp, mlp, "capture sink: mlp width changed mid-prefill");
        debug_assert_eq!(
            self.n, n,
            "capture sink: residual width changed mid-prefill"
        );
        let idx = self.layers.iter().position(|&l| l == layer).unwrap();
        // First observed layer sizes the row bookkeeping; every layer observes
        // the same seq_len rows in the same prefill.
        while self.keys.len() < self.layers.len() {
            self.keys.push(Vec::new());
            self.resids.push(Vec::new());
        }
        self.keys[idx].extend_from_slice(keys);
        self.resids[idx].extend_from_slice(resids);
        self.rows = seq_len;
    }

    /// Harvest `positions` (ascending, in-bounds) into the constructor's
    /// `LayerCapture` rows — one capture per edited layer, in `layers` order
    /// (`FactWriteModel::edited_layers` order).
    pub fn harvest(
        &self,
        positions: &[usize],
    ) -> Vec<katgpt_core::closed_form_weight_write::LayerCapture> {
        assert_eq!(
            self.keys.len(),
            self.layers.len(),
            "capture sink: harvest before every edited layer observed"
        );
        positions
            .iter()
            .copied()
            .reduce(|a, b| if b > a { b } else { a })
            .map(|max_p| {
                assert!(
                    max_p < self.rows,
                    "capture harvest: position past the prefill"
                )
            })
            .unwrap_or(());
        self.layers
            .iter()
            .enumerate()
            .map(|(i, _)| {
                let mut keys = Vec::with_capacity(positions.len() * self.mlp);
                let mut resid = Vec::with_capacity(positions.len() * self.n);
                for &p in positions {
                    keys.extend_from_slice(&self.keys[i][p * self.mlp..(p + 1) * self.mlp]);
                    resid.extend_from_slice(&self.resids[i][p * self.n..(p + 1) * self.n]);
                }
                katgpt_core::closed_form_weight_write::LayerCapture {
                    keys,
                    resid,
                    n_pos: positions.len(),
                }
            })
            .collect()
    }
}

// ─── T3: the FactWriteModel adapter (the constructor's seam, riir-infer half)

/// The adapter that lets katgpt-core's closed-form constructor drive THIS
/// repo's dense qwen35-hybrid forward. Owns the model state for the
/// construction session (weights stay shared — the base artifact never
/// moves; overlays mount/demount through the weights struct's
/// `closed_form_overlays` field).
///
/// Gated with the module (`closed_form_write`, which forwards
/// katgpt-core's constructor feature) — without the feature this module
/// does not compile and nothing here can arm.
pub struct QwenFactWriteModel<'a> {
    pub weights: &'a mut QwenDeltaNetWeights,
    pub config: &'a Config,
    pub cache: crate::deltanet::forward::HybridCache,
    pub scratch: crate::deltanet::forward::HybridForwardScratch,
    pub prefill_ctx: crate::deltanet::forward::PrefillContext,
    pub rope: crate::rope::RopeFreqTable,
    /// Edited layers (ascending) — the solve's layer spread.
    pub edited: Vec<usize>,
}

impl<'a> QwenFactWriteModel<'a> {
    /// Bind the adapter: fresh session state (cache/scratch/prefill ctx),
    /// the final-norm scale measured once (`norm(ones)` per the seam doc).
    pub fn bind(
        weights: &'a mut QwenDeltaNetWeights,
        config: &'a Config,
        edited: Vec<usize>,
    ) -> Self {
        assert!(!edited.is_empty(), "fact-write: empty edited-layer set");
        assert!(
            edited.windows(2).all(|w| w[0] < w[1]),
            "fact-write: edited layers must ascend"
        );
        assert!(
            *edited.last().unwrap() < config.n_layer,
            "fact-write: edited layer past the model"
        );
        Self {
            cache: crate::deltanet::forward::HybridCache::with_layer_types(
                config,
                &weights.layer_types,
            ),
            scratch: crate::deltanet::forward::HybridForwardScratch::new(config),
            prefill_ctx: crate::deltanet::forward::PrefillContext::new(config, 4096),
            rope: crate::rope::RopeFreqTable::new(
                config.rope_theta,
                crate::deltanet::effective_rotary_dim(config),
            ),
            weights,
            config,
            edited,
        }
    }

    /// Teacher-forced prefill over `seq`; returns the last-position logits.
    /// Arms the prefill context's overlay + scratch fields from the weights
    /// table (the batched MLP fold reads the ctx, not the weights — the
    /// params-free gated plumbing), disarms after. `pub(crate)` for the
    /// importance-probe lane (consolidation_sites, Issue 1339) — the probe
    /// arm re-uses the exact same session-state law, never a re-derived one.
    pub(crate) fn prefill_logits(&mut self, seq: &[u32]) -> Vec<f32> {
        // Session-state law: every adapter pass starts from a fresh cache.
        // `construct` and the probe loop run MANY independent teacher-forced
        // sequences against ONE binding — a stale GDN recurrence would poison
        // every capture after the first (Issue 838 H1's per-call reset).
        self.cache.reset();
        let tokens: Vec<usize> = seq.iter().map(|&t| t as usize).collect();
        let v = self.config.vocab_size;
        let mut logits = vec![0.0f32; v];
        self.prefill_ctx.closed_form_capture = None;
        self.prefill_ctx.closed_form_overlays = self.weights.closed_form_overlays.clone();
        crate::deltanet::forward::prefill_qwen_deltanet_into(
            self.weights,
            self.config,
            &mut self.cache,
            &tokens,
            &mut self.scratch,
            &self.rope,
            &mut self.prefill_ctx,
            &mut logits,
            None,
        );
        self.prefill_ctx.closed_form_overlays = None;
        logits
    }
}

impl katgpt_core::closed_form_weight_write::FactWriteModel for QwenFactWriteModel<'_> {
    fn dim(&self) -> usize {
        self.config.n_embd
    }

    fn key_dim(&self) -> usize {
        self.config.mlp_hidden
    }

    fn edited_layers(&self) -> &[usize] {
        &self.edited
    }

    fn base_weights_digest(&self) -> [u8; 32] {
        weights_digest(self.weights)
    }

    fn base_layer_norm(&self, layer: usize) -> f64 {
        let w = &self.weights.layers[layer].down_proj;
        // Frobenius norm of the base down_proj — the 25% delta cap's reference.
        match w {
            crate::deltanet::weights::Proj::Dense { data, .. } => {
                // Sequential f64 fold (Issue-940 order pin).
                let mut acc = 0.0f64;
                for v in data.iter() {
                    acc += (*v as f64) * (*v as f64);
                }
                acc.sqrt()
            }
            #[cfg(feature = "deltanet_ternary_inference")]
            crate::deltanet::weights::Proj::Ternary(_) => {
                panic!("fact-write: the dense lane requires dense down_proj")
            }
        }
    }

    fn final_norm_scale(&self) -> Vec<f32> {
        // `norm(ones)` per dim: the RMSNorm row scale a ones-vector sees.
        let n = self.config.n_embd;
        let eps = self.config.rms_norm_eps as f32;
        let inv = (n as f32 + eps).sqrt();
        self.weights.final_norm.iter().map(|g| g / inv).collect()
    }

    fn token_out_embedding(&self, token: u32) -> Vec<f32> {
        let n = self.config.n_embd;
        let off = token as usize * n;
        self.weights.wte[off..off + n].to_vec()
    }

    fn capture_at(
        &mut self,
        seq: &[u32],
        positions: &[usize],
    ) -> Vec<katgpt_core::closed_form_weight_write::LayerCapture> {
        assert!(
            positions.windows(2).all(|w| w[0] < w[1]),
            "capture_at: positions must ascend"
        );
        assert!(
            positions.last().copied().unwrap_or(0) < seq.len(),
            "capture_at: position past the sequence"
        );
        let tokens: Vec<usize> = seq.iter().map(|&t| t as usize).collect();
        let v = self.config.vocab_size;
        let mut logits = vec![0.0f32; v];
        let edited = self.edited.clone();
        self.cache.reset();
        self.prefill_ctx.closed_form_capture = Some(CaptureSink::new(edited));
        self.prefill_ctx.closed_form_overlays = self.weights.closed_form_overlays.clone();
        crate::deltanet::forward::prefill_qwen_deltanet_into(
            self.weights,
            self.config,
            &mut self.cache,
            &tokens,
            &mut self.scratch,
            &self.rope,
            &mut self.prefill_ctx,
            &mut logits,
            None,
        );
        self.prefill_ctx.closed_form_overlays = None;
        let sink = self.prefill_ctx.closed_form_capture.take().unwrap();
        sink.harvest(positions)
    }

    fn token_logprob(&mut self, seq: &[u32], pos: usize) -> f64 {
        assert!(pos >= 1, "token_logprob: pos must be >= 1");
        assert!(pos < seq.len(), "token_logprob: pos past the sequence");
        // ln p(seq[pos] | seq[..pos]): teacher-forced prefill over the
        // prefix, f64 log-softmax of the last-position logits, sequential
        // fold (Issue-940 order pin).
        let logits = self.prefill_logits(&seq[..pos]);
        let target = seq[pos] as usize;
        assert!(target < logits.len(), "token_logprob: token past vocab");
        let mut max = f32::NEG_INFINITY;
        for l in logits.iter() {
            if *l > max {
                max = *l;
            }
        }
        let mut lse = 0.0f64;
        for l in logits.iter() {
            lse += ((*l - max) as f64).exp();
        }
        let lse = lse.ln() + max as f64;
        logits[target] as f64 - lse
    }

    fn free_generate(&mut self, prefix: &[u32], max_new: usize, stop: Option<u32>) -> Vec<u32> {
        assert!(!prefix.is_empty(), "free_generate: empty prefix");
        let v = self.config.vocab_size;
        // Prefill bootstraps the caches; the last position's logits pick the
        // first generated token (first-index argmax — the tie law).
        let logits = self.prefill_logits(prefix);
        let mut generated = Vec::with_capacity(max_new);
        let mut next_tok = argmax_first(&logits);
        let mut pos = prefix.len();
        loop {
            // "Stopping BEFORE stop": the stop token is excluded from the
            // suffix, even when it is the first pick.
            if Some(next_tok) == stop {
                break;
            }
            generated.push(next_tok);
            if generated.len() >= max_new {
                break;
            }
            let mut x = vec![0.0f32; v.max(self.config.n_embd)];
            let out = crate::deltanet::forward::forward_qwen_deltanet(
                &mut x,
                self.weights,
                &mut self.cache,
                next_tok as usize,
                pos,
                self.config,
                &mut self.scratch,
                &self.rope,
            );
            next_tok = argmax_first(out);
            pos += 1;
        }
        generated.shrink_to_fit();
        generated
    }

    fn set_layer_overlays(&mut self, layer: usize, pairs: &[QuantErrorLora]) {
        if pairs.is_empty() {
            // Demount THIS layer's pairs: rebuild the table without it.
            match self.weights.closed_form_overlays.take() {
                None => {}
                Some(t) => {
                    let rows: Vec<(usize, QuantErrorLora)> = t.into_rows();
                    let kept: Vec<_> = rows.into_iter().filter(|(l, _)| *l != layer).collect();
                    self.weights.closed_form_overlays = (!kept.is_empty()).then(|| mount(kept));
                }
            }
            return;
        }
        // Arm/extend: mount pairs for this layer over any existing table
        // (replace this layer's rows, keep the others — the constructor's
        // wholesale-per-layer contract).
        let existing: Vec<(usize, QuantErrorLora)> = self
            .weights
            .closed_form_overlays
            .take()
            .map(|t| t.into_rows())
            .unwrap_or_default();
        let mut rows: Vec<(usize, QuantErrorLora)> =
            existing.into_iter().filter(|(l, _)| *l != layer).collect();
        rows.extend(pairs.iter().map(|p| (layer, p.clone())));
        rows.sort_by_key(|(l, _)| *l);
        self.weights.closed_form_overlays = Some(mount(rows));
    }
}

/// Greedy first-index argmax over `logits` (the tie law: the FIRST maximal
/// index wins — `free_generate`'s pick and every decode consumer's).
fn argmax_first(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, l) in logits.iter().enumerate() {
        if *l > best_v {
            best_v = *l;
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair(rank: usize, out_dim: usize, in_dim: usize, seed: u64) -> QuantErrorLora {
        // A deterministic rank-r pair: A rows unit-norm-ish, B rows seeded.
        let mut a = Vec::with_capacity(rank * in_dim);
        let mut b = Vec::with_capacity(out_dim * rank);
        let mut s = seed;
        let mut next = move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (u32::MAX as f32)) - 0.5
        };
        for _ in 0..rank * in_dim {
            a.push(next() * 0.1);
        }
        for _ in 0..out_dim * rank {
            b.push(next() * 0.1);
        }
        QuantErrorLora {
            a,
            b,
            alpha: 1.0,
            rank,
            in_dim,
            out_dim,
        }
    }

    #[test]
    fn mount_groups_by_layer_and_orders_canonically() {
        // Canonical input (the envelope's pairs_all order — layer-asc within
        // a fact pass; mount groups consecutive equal layers and PINS the
        // ascending order, it does not sort).
        let t = mount(vec![
            (1, pair(4, 8, 16, 2)),
            (3, pair(2, 8, 16, 1)),
            (3, pair(2, 8, 16, 3)),
        ]);
        let ls = t.edited_layers();
        assert_eq!(ls, [1, 3], "layer rows ascend, per-layer pairs grouped");
        assert_eq!(t.max_rank, 4, "scratch sized to the widest rank");
    }

    #[test]
    fn apply_folds_pairs_in_order_and_other_layers_noop() {
        let in_dim = 16usize;
        let out_dim = 8usize;
        let p1 = pair(2, out_dim, in_dim, 11);
        let p2 = pair(2, out_dim, in_dim, 22);
        let t = mount(vec![(2, p1.clone()), (2, p2.clone())]);

        let key: Vec<f32> = (0..in_dim).map(|i| (i as f32) * 0.05 - 0.4).collect();
        let mut y = vec![1.0f32; out_dim];
        let mut want = y.clone();
        // The pinned order: pair 1 then pair 2 (canonical envelope order).
        let mut scr = vec![0f32; 2];
        p1.apply_correction_into(&key, &mut want, &mut scr);
        p2.apply_correction_into(&key, &mut want, &mut scr);

        let mut scratch = vec![0f32; t.max_rank()];
        t.apply(2, &key, &mut y, &mut scratch);
        assert_eq!(y, want, "fold order + arithmetic pinned");

        // A different layer is a no-op.
        let mut y2 = vec![7.0f32; out_dim];
        t.apply(5, &key, &mut y2, &mut scratch);
        assert_eq!(y2, vec![7.0f32; out_dim]);
    }

    #[test]
    fn apply_down_proj_none_is_zero_work() {
        let mut y = vec![3.5f32; 4];
        apply_down_proj(None, 0, &[0.0; 8], &mut y, &mut []);
        assert_eq!(y, vec![3.5f32; 4], "demote = byte-identical");
    }

    #[test]
    #[should_panic(expected = "empty mount")]
    fn mount_refuses_empty() {
        let _ = mount(Vec::new());
    }

    /// Deterministic HEALTHY filler over every dense surface the forward
    /// reads: weights POSITIVE in [0.125, 0.375) and norm gammas pinned to
    /// 1.0. An all-signed random seed drove the residual stream into a
    /// degenerate denormal state by layer 1's MLP (key_norm2 ~ 1e-63 — the
    /// gate round 9/10 probes caught it: sign cancellation through the
    /// norm/recurrence stack), which made the engagement arm vacuous — the
    /// correction B·(A·~0) is ~0 no matter the pair. A positive-bounded
    /// fixture keeps the stream O(1) so the fold's delta lands. Shared by
    /// the adapter-level tests (the session-state-law pin).
    fn seeded_dense_fixture(
        cfg: &crate::types::Config,
    ) -> crate::deltanet::weights::QwenDeltaNetWeights {
        let mut w = crate::deltanet::weights::QwenDeltaNetWeights::zeros(cfg);
        let mut s = 0x9E3779B97F4A7C15u64;
        let fill = |buf: &mut [f32], s: &mut u64| {
            for v in buf.iter_mut() {
                *s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *v = 0.125 + ((*s >> 40) as f32 / (u32::MAX as f32)) * 0.25;
            }
        };
        let fill_norm_ones = |buf: &mut [f32]| {
            for v in buf.iter_mut() {
                *v = 1.0;
            }
        };
        use crate::deltanet::weights::Proj;
        let fill_proj = |p: &mut Proj, s: &mut u64| match p {
            Proj::Dense { data, .. } => fill(data, s),
            // The dense fixture never fills a ternary projection — this
            // arm exists because the `spike_code_census` feature chain
            // (1252 A2) compiles deltanet_ternary_inference into the same
            // build, materializing the variant. Refuse loud, never fill a
            // ternary projection with the dense ladder's numbers.
            // (En-route repair, i1256 rung 2: the arm carried no cfg and
            // broke every non-ternary posture at --all-targets — the
            // variant is cfg-gated weights-side.)
            #[cfg(feature = "deltanet_ternary_inference")]
            Proj::Ternary(_) => {
                panic!("closed_form_write fixture: ternary Proj in the dense fixture — caller bug")
            }
        };
        fill(&mut w.wte, &mut s);
        fill_norm_ones(&mut w.final_norm);
        fill_proj(&mut w.lm_head, &mut s);
        for layer in w.layers.iter_mut() {
            fill_proj(&mut layer.in_proj_qkv, &mut s);
            fill_proj(&mut layer.in_proj_z, &mut s);
            fill_proj(&mut layer.in_proj_a, &mut s);
            fill_proj(&mut layer.in_proj_b, &mut s);
            fill_proj(&mut layer.out_proj, &mut s);
            fill_proj(&mut layer.gate_proj, &mut s);
            fill_proj(&mut layer.up_proj, &mut s);
            fill_proj(&mut layer.down_proj, &mut s);
            fill(&mut layer.conv1d_weight, &mut s);
            // The GDN decay: a_log NEGATIVE small (decay < 1 — the state
            // forgets slowly instead of blowing up); dt_bias positive
            // small; per-head norm 1.
            for v in layer.a_log.iter_mut() {
                *v = -0.5;
            }
            fill(&mut layer.dt_bias, &mut s);
            fill_norm_ones(&mut layer.linear_norm);
            fill_proj(&mut layer.attn_wq, &mut s);
            fill_proj(&mut layer.attn_wk, &mut s);
            fill_proj(&mut layer.attn_wv, &mut s);
            fill_proj(&mut layer.attn_wo, &mut s);
            fill_norm_ones(&mut layer.attn_q_norm);
            fill_norm_ones(&mut layer.attn_k_norm);
            fill_norm_ones(&mut layer.input_norm);
            fill_norm_ones(&mut layer.post_attn_norm);
        }
        w
    }

    /// The forward-level G3: with the overlay table MOUNTED but every pair
    /// mounted for a layer the prompt never reaches (or after demount), the
    /// full prefill + decode path is byte-identical to the never-mounted
    /// run; with a pair mounted on a REACHED layer, the logits move. This is
    /// the demote-identity + engagement-proof pair on the real forward.
    /// Weights are LCG-SEEDED, NOT zeros: with zeros every down-proj input is
    /// `swiglu(0,0) = 0`, so the overlay's correction `B·(A·0) = 0` and the
    /// engagement arm is vacuous (the round-5 gate caught exactly that).
    #[test]
    fn forward_demote_byte_identical_and_apply_engages() {
        use crate::deltanet::forward::{
            HybridCache, HybridForwardScratch, PrefillContext, forward_qwen_deltanet,
            prefill_qwen_deltanet_into,
        };
        use crate::deltanet::weights::QwenDeltaNetWeights;

        // The unit-test config (the Issue-47 lesson: the real qwen_deltanet
        // preset allocates multi-GiB wte TWICE — shrink vocab/mlp/block only;
        // n_embd and the head geometry stay real).
        let cfg = crate::deltanet::unit_test_config(
            4,
            vec![
                crate::types::DeltaNetLayerType::DeltaNet,
                crate::types::DeltaNetLayerType::Attention,
                crate::types::DeltaNetLayerType::DeltaNet,
                crate::types::DeltaNetLayerType::Attention,
            ],
        );

        let rope = crate::rope::RopeFreqTable::new(
            cfg.rope_theta,
            crate::deltanet::effective_rotary_dim(&cfg),
        );
        let prompt: Vec<usize> = vec![3, 1, 4, 1, 5];
        let v = cfg.vocab_size;

        let run = |w: &QwenDeltaNetWeights,
                   ctx_overlays: Option<&crate::closed_form_write::WriteOverlays>|
         -> (Vec<f32>, Vec<u32>) {
            let mut cache = HybridCache::with_layer_types(&cfg, &w.layer_types);
            let mut scratch = HybridForwardScratch::new(&cfg);
            let mut ctx = PrefillContext::new(&cfg, 64);
            // The adapter's arming law, mirrored: the batched-MLP fold reads
            // the CTX field, cloned from the weights table (the decode leg
            // below reads the weights field directly).
            ctx.closed_form_overlays = ctx_overlays.cloned();
            let mut logits = vec![0.0f32; v];
            prefill_qwen_deltanet_into(
                w,
                &cfg,
                &mut cache,
                &prompt,
                &mut scratch,
                &rope,
                &mut ctx,
                &mut logits,
                None,
            );
            let mut toks = Vec::new();
            let mut next = argmax_first(&logits);
            for pos in prompt.len()..prompt.len() + 3 {
                toks.push(next);
                let mut x = vec![0.0f32; v.max(cfg.n_embd)];
                let out = forward_qwen_deltanet(
                    &mut x,
                    w,
                    &mut cache,
                    next as usize,
                    pos,
                    &cfg,
                    &mut scratch,
                    &rope,
                );
                next = argmax_first(out);
            }
            (logits.clone(), toks)
        };

        // Baseline: no table mounted. Each arm rebuilds via zeros() + the
        // same seeded filler — the struct is GB-class for real models and
        // deliberately NOT Clone, and the seed keeps every byte comparable.
        let base_w = seeded_dense_fixture(&cfg);
        let (base_logits, base_toks) = run(&base_w, None);

        // Demote posture: mount then demount — the exact-undo law (the table
        // is gone; the forward must be the never-mounted run, bit-for-bit).
        let mut demount_w = seeded_dense_fixture(&cfg);
        let pair_off = pair(2, cfg.n_embd, cfg.mlp_hidden, 7);
        demount_w.closed_form_overlays = Some(mount(vec![(1, pair_off.clone())]));
        demount_w.closed_form_overlays = None; // demount
        let (d_logits, d_toks) = run(&demount_w, None);
        assert_eq!(d_logits, base_logits, "demount = byte-identical logits");
        assert_eq!(d_toks, base_toks, "demount = byte-identical tokens");

        // Engage: mount a real pair on layer 1 (reached) — logits MUST move
        // (engagement proof; the Issue-1124 lesson). The run() closure is the
        // RAW forward API: the batched-MLP fold reads the CTX field (armed by
        // the adapter in production), so the test arms it here — mirroring
        // prefill_logits exactly (clone from the weights table; the decode
        // leg reads the weights field directly).
        let mut armed_w = seeded_dense_fixture(&cfg);
        armed_w.closed_form_overlays = Some(mount(vec![(1, pair_off)]));
        let (a_logits, _a_toks) = run(&armed_w, armed_w.closed_form_overlays.as_ref());
        let moved = a_logits
            .iter()
            .zip(base_logits.iter())
            .any(|(a, b)| a.to_bits() != b.to_bits());
        assert!(moved, "armed overlay must move the logits (engagement)");
    }

    /// The adapter's session-state law: `construct` and the probe loop run
    /// MANY independent teacher-forced sequences against ONE binding; every
    /// capture must start from a fresh GDN recurrence (a stale state would
    /// poison every capture after the first — the T3-harness defect class).
    #[test]
    fn repeated_capture_at_is_stateless() {
        use katgpt_core::closed_form_weight_write::FactWriteModel;

        let cfg = crate::deltanet::unit_test_config(
            4,
            vec![
                crate::types::DeltaNetLayerType::DeltaNet,
                crate::types::DeltaNetLayerType::Attention,
                crate::types::DeltaNetLayerType::DeltaNet,
                crate::types::DeltaNetLayerType::Attention,
            ],
        );
        let seq_a: Vec<u32> = vec![3, 1, 4, 1, 5];
        let seq_b: Vec<u32> = vec![9, 9, 2, 7];
        let pos_a: Vec<usize> = vec![0, 2, 4];
        let pos_b: Vec<usize> = vec![1, 3];

        let mut w = seeded_dense_fixture(&cfg);
        let cap_b_first = {
            let mut m = QwenFactWriteModel::bind(&mut w, &cfg, vec![1, 2]);
            m.capture_at(&seq_b, &pos_b)
        };
        let cap_a_after_b = {
            let mut m = QwenFactWriteModel::bind(&mut w, &cfg, vec![1, 2]);
            m.capture_at(&seq_a, &pos_a)
        };
        let cap_a_cold = {
            let mut m = QwenFactWriteModel::bind(&mut w, &cfg, vec![1, 2]);
            m.capture_at(&seq_a, &pos_a)
        };
        let key_bits = |c: &[katgpt_core::closed_form_weight_write::LayerCapture]| {
            c[0].keys.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        };
        assert_eq!(
            key_bits(&cap_a_after_b),
            key_bits(&cap_a_cold),
            "capture after an unrelated sequence must equal a cold capture (fresh session state)"
        );
        // Sanity: a different sequence must NOT reproduce the same keys (the
        // fixture is discriminative; guards a vacuous always-equal pass).
        assert_ne!(
            key_bits(&cap_b_first),
            key_bits(&cap_a_cold),
            "fixture must be discriminative"
        );
    }

    /// `mount_from_envelope`'s order law: a multi-fact envelope's `pairs_all`
    /// (fact-asc, layer-asc) must fold into the LAYER-grouped armed order —
    /// the stable pass keeps fact-asc within a layer (the fold pin) and the
    /// grouped rows satisfy mount's ascending-groups assert.
    #[test]
    fn pairs_fold_order_groups_shared_layers_stably() {
        // Two facts sharing layers 5 and 9; fact 0's pairs rank 2, fact 1's
        // rank 3 — pairs_all order is fact-asc/layer-asc, NOT layer-grouped.
        let raw = vec![
            (5usize, pair(2, 8, 16, 1)),
            (9usize, pair(2, 8, 16, 2)),
            (5usize, pair(3, 8, 16, 3)),
            (9usize, pair(3, 8, 16, 4)),
        ];
        let folded = pairs_in_layer_fold_order(raw);
        let ls: Vec<usize> = folded.iter().map(|(l, _)| *l).collect();
        assert_eq!(
            ls,
            [5, 5, 9, 9],
            "layer groups ascend, shared layers adjacent"
        );
        let ranks: Vec<usize> = folded.iter().map(|(_, p)| p.rank).collect();
        assert_eq!(
            ranks,
            [2, 3, 2, 3],
            "stable pass keeps fact-asc within a layer (the fold pin)"
        );
        // The folded rows satisfy mount's ascending-groups assert.
        let t = mount(folded);
        assert_eq!(t.edited_layers(), [5, 9]);
        assert_eq!(t.max_rank, 3);
    }
}
