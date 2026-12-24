//! kv_read_census — Issue 1356 T1: the KV layer-READING census's capture +
//! identity-control lane (Research 066, arXiv:2611.36917 — the CAUSAL
//! depth-axis instrument; the correlational cousin `kv_depth_census`
//! (plan 640 T0.2, NOT-MERGEABLE) prices merge substitution, this prices
//! restricted READS).
//!
//! T1 scope: the census capture posture over the EXISTING `sink_audit`
//! seam (per-layer K/V extraction from the census cache + the armed
//! per-head Q capture — consumed, never forked, no new forward hooks),
//! plus the per-head attention-map reader over that capture, plus the
//! IDENTITY GATE that makes the instrument trustworthy before any
//! restriction arm (T2 reach / T3 depth / T4 lesion) is allowed to
//! score a ΔNLL:
//!
//! **Identity gate (the `spike_census_t3_kv_ab` f16-arm G0 pattern):**
//! the census-posture pass — window-sized cache (`block_size = N`, the
//! sink_audit `census_posture`) with the Q capture armed — must
//! reproduce the plain forward's per-token NLLs at
//! [`IDENTITY_TOLERANCE`] mean |Δ| (1e-4 nats/token, f64 golden
//! readings on both arms). A miss refuses the run LOUD: the instrument
//! is indicted, never the checkpoint. Both arms score the SAME fixed
//! corpus slice teacher-forced (position `p` predicts token `p+1`),
//! so the pair is exactly the posture delta (cache sizing + capture
//! side-band) and nothing else.
//!
//! # Posture
//!
//! Opt-in `kv_read_census` (implies `sink_audit` + `golden_nll`);
//! REPORT-ONLY + OFFLINE, zero serving-path cost — unarmed builds
//! compile the lane to nothing. Full-attention layers only (GDN layers
//! have no per-position KV to restrict; their state axis belongs to
//! `state_weight_census`).
//!
//! # Determinism (G1)
//!
//! One fixed order everywhere: dots fold ascending `d`, softmax folds
//! ascending position, NLL readings fold ascending token, per-layer
//! norms fold ascending position — all sequential `+=` into f64 (the
//! Issue-940 law). No RNG, no wall clock. Same checkpoint + corpus +
//! window → the same capture reads and the same canonical payload
//! bytes (the bin pins this with a BLAKE3 digest).
//!
//! # Sync boundary
//!
//! None — an offline diagnostic. Nothing here is synced and nothing
//! runs in a serving loop.
//!
//! # What this lane is NOT
//!
//! It does not merge or evict anything (the plan-640 closure stands) and
//! never prices a policy. T1 is the capture + identity instrument; the
//! T2 reach arm below is the FIRST restriction arm — and it prices
//! dependence, never prescribes a design (the reliance-vs-redesign
//! disclosure rides every artifact).
//!
//! # T2 — the read-REACH sweep (added in place, same feature)
//!
//! Restrict each full-attention layer's reads to the nearest-N positions
//! (N ∈ the caller's reach set — the issue pins {16, 64, 256, 1024}) by
//! KV-CONTENT intervention: before the query at step `pos` runs, the
//! single row that just fell out of its window (`pos − N`) is rewritten
//! in the cache — [`ReachArm::MaskZero`] writes exact zeros,
//! [`ReachArm::MeanReplace`] writes the held-out calibration mean row.
//! The intervention touches ONLY rows the current query may no longer
//! read, so the posture delta over the plain pass is the restriction and
//! nothing else; the corrupted rows are never rewritten by the forward
//! (each step writes only its own row). ΔNLL is scored per query
//! position and banded into fixed quartiles of the scored window.
//!
//! Controls, in refusal order:
//! 1. **Null control** — a reach ≥ the scored window must reproduce the
//!    plain series BIT-identically (the intervention machinery is a
//!    no-op when never triggered).
//! 2. **Liveness canary** (the engagement-proof law) — the smallest
//!    reach's mask-zero arm must move the overall mean ΔNLL off exact
//!    zero, and its last corrupted row must still hold the replacement
//!    bytes on read-back. A zero Δ at the smallest reach means either a
//!    dead instrument or a checkpoint that reads nothing beyond N —
//!    both refuse the run loud.
//! 3. **Ordering control** (the issue's deliberately-strict fleet bar)
//!    — the mask-zero and mean-replace arms must rank the reach set
//!    IDENTICALLY by overall mean ΔNLL. Any disagreement indicts the
//!    instrument; per-band flips are disclosed with magnitude but only
//!    the overall ranking refuses (near-zero bands can order
//!    spuriously without measuring different things).
//! 4. **Determinism** — one arm re-run must reproduce its per-token
//!    series bit-identically.
//!
//! The calibration mean folds the held-out slice's captured K/V rows
//! per layer (f64 ascending-position, rounded to f32 once). The seam
//! note vs the issue's filing: `DiagKvCache` carries max/Σx² census
//! machinery, not a mean row, so the mean folds over the SAME T1
//! extraction path (`SinkAuditKVCapture`) instead — the intervention
//! bytes are the captured rows' mean either way; `kv_sink_window`'s
//! Sink/Window/Stale classes are eviction-side vocabulary, so the
//! band axis here is fixed quartiles, disclosed in the payload.

//! # T3 — the read-DEPTH sweep (added in place, same feature)
//!
//! Restrict reads to a kept SET of KV levels: `KeepLast(k)` keeps the last
//! k FA levels, `KeepFirst(k)` the first k; every dropped FA level reads
//! the nearest kept level (the fleet translation of the paper's read-map
//! remap). The substitution rides the forward's census-gated dispatch
//! (`HybridForwardScratch::read_depth` — the shift_census hook shape): the
//! layer's own K/V path runs VERBATIM and only the attention read differs,
//! consuming the mapped kept level's cached rows. Keeping the own write is
//! what buys the SELF-MAP control — every FA level mapped to itself must
//! reproduce plain BIT-identically (the substituted step's arithmetic is
//! the incumbent's; the no-op null cannot prove this). Controls, in
//! refusal order: self-map EXACT, null EXACT (the dispatch is a no-op
//! when idle), engagement census (every restricted pass counts
//! `dropped × window` substituted layer-steps; any zero refuses),
//! liveness (at k=1 at least one arm moves off exact zero), determinism
//! (anchor re-run bit-identical). The grid runs EQUAL-budget pairs
//! (`keep_first(k)` vs `keep_last(k)` — matched kept count) and derives
//! the paper's off-by-one pairing from the same rows; the depth shape
//! itself (keep-last cheaper, the paper's 2.5–5.4×) is the EXPECTATION,
//! never the bar — the census reports whatever it measures (falsifier
//! #1). No calibration slice: substitution reads real kept rows, never
//! synthetic replacement bytes. KVREAD3 payload + BLAKE3.

//! # T4 — the KV-WRITE lesion battery (added in place, same feature)
//!
//! Zero / mean-replace ONE full-attention layer's K/V contribution (the
//! cache-policy class; the fleet refinement of the paper's
//! whole-contribution residual lesion): the layer's computed rows are
//! replaced by the null rows BEFORE the store — its own attention reads
//! null rows (the zero arm's uniform softmax over identical zero keys ×
//! zero values outputs exactly zero; the residual MECHANISM stays
//! intact) and no downstream step ever reads an informative row from
//! that level. The mean arm writes the held-out calibration mean row
//! (T2's `mean_replace` convention). Controls, in refusal order: null
//! EXACT (hook armed, empty set), per-pass read-back pair (the
//! lesioned layer's cache holds the null bytes; a non-lesioned FA
//! layer's rows are NOT null), engagement census (`window` steps per
//! lesioned pass), the positive control (the EARLIEST FA layer ranks
//! costliest in the zero arm — the issue's "layer 1" translated per its
//! scope note: the sweep covers FA layers only), liveness, determinism.
//! The `twt_skip_amputation` delta arm is the parked follow-up (its own
//! posture machinery). KVREAD4 payload + BLAKE3.

use crate::deltanet::forward::{HybridCache, HybridForwardScratch, forward_qwen_deltanet};
use crate::deltanet::sink_audit::{SinkAuditKVCapture, SinkAuditQCapture};
use crate::deltanet::ternary_forward::forward_qwen_deltanet_ternary;
use crate::deltanet::ternary_weights::QwenDeltaNetTernaryWeights;
use crate::deltanet::weights::QwenDeltaNetWeights;
use crate::golden_nll::GoldenNllScratch;
use crate::rope::RopeFreqTable;
use crate::types::{Config, DeltaNetLayerType, kv_dim};

/// The canonical artifact magic (the NEUCEN1/RICRT1 class — version
/// refusing readers).
pub const KVREAD1_MAGIC: &str = "kvread1";

/// The identity-gate bar (nats/token, mean |Δ| over the scored window)
/// — the `spike_census_t3_kv_ab` G0 harness control's number. The
/// honest expectation is EXACT zero (the capture is a side-band copy);
/// the tolerance admits last-ULP posture differences without crediting
/// a perturbed forward.
pub const IDENTITY_TOLERANCE: f64 = 1e-4;

/// The body the census drives — the same two decode bodies `sink_audit`
/// covers. The dense-transformer bodies (gemma2/llama) are NOT in T1's
/// identity lane (the bin refuses them typed; the issue's first cell is
/// the qwen3.5-hybrid class).
pub enum ReadCensusBody<'a> {
    Dense(&'a QwenDeltaNetWeights),
    Ternary(&'a QwenDeltaNetTernaryWeights),
}

impl ReadCensusBody<'_> {
    pub(crate) fn layer_types(&self) -> &[DeltaNetLayerType] {
        match self {
            ReadCensusBody::Dense(w) => &w.layer_types,
            ReadCensusBody::Ternary(w) => &w.layer_types,
        }
    }

    #[allow(clippy::too_many_arguments)] // the forward seam's own shape (the shift_census twin carries the same allow)
    pub(crate) fn forward_step<'s>(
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
            ReadCensusBody::Dense(w) => {
                forward_qwen_deltanet(logits, w, cache, token, pos, config, scratch, rope_freq)
            }
            ReadCensusBody::Ternary(w) => forward_qwen_deltanet_ternary(
                logits, w, cache, token, pos, config, scratch, rope_freq,
            ),
        }
    }
}

/// The full-attention layer indices, ascending (lane-local helper — the
/// shift_census twin sits behind ITS feature, not consumed across lanes).
pub fn fa_layers(layer_types: &[DeltaNetLayerType]) -> Vec<usize> {
    layer_types
        .iter()
        .enumerate()
        .filter_map(|(idx, lt)| (*lt == DeltaNetLayerType::Attention).then_some(idx))
        .collect()
}

/// The T1 census capture: the full-attention K/V rows + the armed Q
/// capture, with the geometry every downstream read keys on. Consumed
/// from the sink_audit seam types — this struct adds NO new capture
/// write path.
pub struct ReadCensus {
    /// The census window's post-RoPE K rows per full-attention slot
    /// (the extraction the sink audit already performs at census-finish
    /// time — the cache's own bytes).
    pub kv: SinkAuditKVCapture,
    /// The armed per-head post-RoPE Q capture. `Some` on every lane the
    /// census itself drives; `None` only in synth fixtures.
    pub q: Option<SinkAuditQCapture>,
    /// The full-attention layer indices, ascending (== `kv.attn_layers`).
    pub attn_layers: Vec<usize>,
    /// The census window N every row buffer holds.
    pub n_positions: usize,
    /// Geometry the per-head map reader splits by.
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub kv_dim: usize,
}

impl ReadCensus {
    /// The attention scale (`1/√head_dim`) the map reader applies once
    /// per dot.
    #[inline]
    pub fn scale(&self) -> f32 {
        1.0 / (self.head_dim as f32).sqrt()
    }

    /// One per-head attention map row: the causal softmax probabilities
    /// this head at this query position puts on positions `0..=query`,
    /// recomputed deterministically from the capture (the captured
    /// post-RoPE Q row × the captured post-RoPE K rows — exactly the
    /// bytes the forward read). Probability rows materialize on demand;
    /// nothing caches the O(N²·H) full map. `dst` is reused (clear +
    /// fill). Fails loud on any torn capture shape.
    pub fn attn_prob_row(
        &self,
        slot: usize,
        head: usize,
        query: usize,
        scores: &mut Vec<f32>,
        dst: &mut Vec<f64>,
    ) -> Result<(), String> {
        let qcap = self
            .q
            .as_ref()
            .ok_or("attn_prob_row needs the Q capture (the census arms it)")?;
        if slot >= qcap.q_rows.len() {
            return Err(format!("slot {slot} out of range ({})", qcap.q_rows.len()));
        }
        if head >= self.n_head {
            return Err(format!("head {head} out of range ({})", self.n_head));
        }
        if query >= self.n_positions {
            return Err(format!("query {query} out of range ({})", self.n_positions));
        }
        let q_dim = self.n_head * self.head_dim;
        let q_off = query * q_dim + head * self.head_dim;
        let q_head = &qcap.q_rows[slot][q_off..q_off + self.head_dim];
        let kvh = head / (self.n_head / self.n_kv_head);
        let kvh_offset = kvh * self.head_dim;
        attn_prob_row_from_rows(
            q_head,
            &self.kv.key_rows[slot],
            query,
            self.kv_dim,
            kvh_offset,
            self.head_dim,
            self.scale(),
            scores,
            dst,
        )
    }
}

/// The per-head attention map row over explicit rows (the pure half of
/// [`ReadCensus::attn_prob_row`] — the fixture-testable seam). Scores
/// fold ascending `d` in f32 (`scale` applied once after the dot), the
/// softmax folds ascending position in f64 with a running max; two
/// calls over the same inputs are bit-identical. Any NaN score refuses
/// loud (the zero-mass guard), never a silent NaN row.
#[allow(clippy::too_many_arguments)]
pub fn attn_prob_row_from_rows(
    q_head: &[f32],
    key_rows: &[f32],
    query: usize,
    kv_dim: usize,
    kvh_offset: usize,
    head_dim: usize,
    scale: f32,
    scores: &mut Vec<f32>,
    dst: &mut Vec<f64>,
) -> Result<(), String> {
    if head_dim == 0 || q_head.len() != head_dim {
        return Err(format!(
            "q head width {} != head_dim {head_dim}",
            q_head.len()
        ));
    }
    if kv_dim < head_dim {
        return Err(format!("kv_dim {kv_dim} < head_dim {head_dim}"));
    }
    let n = query + 1;
    let want = n * kv_dim;
    if key_rows.len() < want {
        return Err(format!(
            "torn K rows: {} < the window span {want}",
            key_rows.len()
        ));
    }
    scores.clear();
    for pos in 0..n {
        let off = pos * kv_dim + kvh_offset;
        let mut dot = 0.0f32;
        for d in 0..head_dim {
            dot += q_head[d] * key_rows[off + d];
        }
        scores.push(scale * dot);
    }
    let mut max = f64::NEG_INFINITY;
    for &s in scores.iter() {
        let v = f64::from(s);
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f64;
    dst.clear();
    for &s in scores.iter() {
        let e = (f64::from(s) - max).exp();
        dst.push(e);
        sum += e;
    }
    // Zero/NaN mass refuses loud — a NaN score poisons `sum` here, an
    // all-saturated row zeroes it; either way the map is unreadable.
    // The negated-compare form is deliberate: `sum <= 0.0` would MISS a
    // NaN (all NaN comparisons are false), and a NaN row must refuse.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if !(sum > 0.0) {
        return Err("attention softmax collapsed to zero mass (NaN/-inf scores)".to_string());
    }
    for p in dst.iter_mut() {
        *p /= sum;
    }
    Ok(())
}

/// The identity-gate verdict over two paired per-token NLL series.
#[derive(Debug, Clone, PartialEq)]
pub struct IdentityReport {
    /// Scored positions (== both series' length).
    pub scored: usize,
    /// Mean plain-forward NLL (f64 ascending fold).
    pub plain_mean_nll: f64,
    /// Mean census-posture NLL (f64 ascending fold).
    pub census_mean_nll: f64,
    /// Mean |plain − census| per token — the G0 statistic.
    pub mean_abs_delta: f64,
    /// Max |plain − census| per token (disclosed beside the mean).
    pub max_abs_delta: f64,
    /// The bar this report was judged at (`IDENTITY_TOLERANCE` at the
    /// lane default).
    pub tolerance: f64,
    /// `mean_abs_delta <= tolerance`.
    pub passed: bool,
}

/// The identity gate over paired per-token NLL series (plain vs census
/// posture). Refuses loud on mismatched/empty series — a gate that
/// scored nothing proves nothing.
pub fn identity_gate(
    plain: &[f64],
    census: &[f64],
    tolerance: f64,
) -> Result<IdentityReport, String> {
    if plain.len() != census.len() {
        return Err(format!(
            "identity series length mismatch: plain {} vs census {}",
            plain.len(),
            census.len()
        ));
    }
    if plain.is_empty() {
        return Err("identity gate scored zero tokens".to_string());
    }
    let mut plain_sum = 0.0f64;
    let mut census_sum = 0.0f64;
    let mut abs_sum = 0.0f64;
    let mut max_abs = 0.0f64;
    for (a, b) in plain.iter().zip(census.iter()) {
        plain_sum += a;
        census_sum += b;
        let d = (a - b).abs();
        abs_sum += d;
        max_abs = max_abs.max(d);
    }
    let n = plain.len() as f64;
    let mean_abs = abs_sum / n;
    Ok(IdentityReport {
        scored: plain.len(),
        plain_mean_nll: plain_sum / n,
        census_mean_nll: census_sum / n,
        mean_abs_delta: mean_abs,
        max_abs_delta: max_abs,
        tolerance,
        passed: mean_abs <= tolerance,
    })
}

/// One full-attention layer's capture-side sanity row: the mean K-row
/// and V-row L2 norms over the window (f64 folds, ascending position).
#[derive(Debug, Clone, PartialEq)]
pub struct LayerNormRow {
    pub layer: usize,
    pub k_l2_mean: f64,
    pub v_l2_mean: f64,
}

/// The T1 report: shapes, the identity verdict, and the per-layer
/// capture sanity rows — the whole KVREAD1 payload's content.
#[derive(Debug, Clone, PartialEq)]
pub struct ReadCensusReport {
    pub n_positions: usize,
    pub attn_layers: Vec<usize>,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub kv_dim: usize,
    pub identity: IdentityReport,
    pub per_layer: Vec<LayerNormRow>,
}

/// Summarize a census + its identity verdict into the canonical report.
/// Refuses loud on any torn capture row (a length that no longer
/// matches `n_positions × kv_dim` indicts the capture, never the
/// checkpoint).
pub fn summarize(read: &ReadCensus, identity: &IdentityReport) -> Result<ReadCensusReport, String> {
    let n = read.n_positions;
    let kvd = read.kv_dim;
    let want = n * kvd;
    let mut per_layer = Vec::with_capacity(read.kv.key_rows.len());
    for (slot, &layer) in read.attn_layers.iter().enumerate() {
        let k_rows = read
            .kv
            .key_rows
            .get(slot)
            .ok_or_else(|| format!("torn capture: K slot {slot} missing"))?;
        let v_rows = read
            .kv
            .value_rows
            .get(slot)
            .ok_or_else(|| format!("torn capture: V slot {slot} missing"))?;
        if k_rows.len() != want || v_rows.len() != want {
            return Err(format!(
                "torn capture at layer {layer}: K {} V {} rows, want {want}",
                k_rows.len(),
                v_rows.len()
            ));
        }
        let side_mean = |rows: &[f32]| -> f64 {
            let mut sum = 0.0f64;
            for pos in 0..n {
                let off = pos * kvd;
                let mut sq = 0.0f64;
                for d in 0..kvd {
                    let x = f64::from(rows[off + d]);
                    sq += x * x;
                }
                sum += sq.sqrt();
            }
            sum / n as f64
        };
        per_layer.push(LayerNormRow {
            layer,
            k_l2_mean: side_mean(k_rows),
            v_l2_mean: side_mean(v_rows),
        });
    }
    Ok(ReadCensusReport {
        n_positions: n,
        attn_layers: read.attn_layers.clone(),
        n_head: read.n_head,
        n_kv_head: read.n_kv_head,
        head_dim: read.head_dim,
        kv_dim: read.kv_dim,
        identity: identity.clone(),
        per_layer,
    })
}

/// The canonical KVREAD1 payload — fixed-precision text, deterministic
/// order (header, then layers ascending). The BLAKE3 pin is taken over
/// these bytes; a re-run over the same checkpoint + corpus + window
/// must reproduce them byte-for-byte.
pub fn canonical_payload(r: &ReadCensusReport) -> String {
    let mut s = String::with_capacity(1024 + 96 * r.per_layer.len());
    s.push_str(&format!(
        "{} n={} fa_layers={} layers={} heads={} kv_heads={} head_dim={} kv_dim={} \
         scored={} plain_nll={:.9} census_nll={:.9} mean_abs_delta={:.9} \
         max_abs_delta={:.9} tolerance={:.1e} identity={}\n",
        KVREAD1_MAGIC,
        r.n_positions,
        r.attn_layers.len(),
        r.attn_layers
            .iter()
            .map(|l| l.to_string())
            .collect::<Vec<_>>()
            .join(","),
        r.n_head,
        r.n_kv_head,
        r.head_dim,
        r.kv_dim,
        r.identity.scored,
        r.identity.plain_mean_nll,
        r.identity.census_mean_nll,
        r.identity.mean_abs_delta,
        r.identity.max_abs_delta,
        r.identity.tolerance,
        if r.identity.passed { "PASS" } else { "FAIL" },
    ));
    for row in &r.per_layer {
        s.push_str(&format!(
            "layer {} k_l2_mean={:.9} v_l2_mean={:.9}\n",
            row.layer, row.k_l2_mean, row.v_l2_mean
        ));
    }
    s
}

/// The BLAKE3 pin over the canonical payload.
pub fn report_digest(r: &ReadCensusReport) -> [u8; 32] {
    *blake3::hash(canonical_payload(r).as_bytes()).as_bytes()
}

/// Run the T1 pair over ONE fixed corpus slice: the plain forward (the
/// checkpoint's own posture, cache bounded to the window) and the
/// census-posture forward (`block_size = N` + the armed Q capture —
/// the sink_audit census posture), both teacher-forced with f64 golden
/// readings, then the identity gate. Returns the census capture and
/// the verdict; a FAILED verdict is returned (not an Err) so the
/// caller can refuse with the numbers in hand.
///
/// The window needs `n_positions + 1` tokens (position `p` predicts
/// token `p+1`); fewer refuses loud.
pub fn run_identity_pair(
    body: &ReadCensusBody<'_>,
    config: &Config,
    rope_freq: &RopeFreqTable,
    tokens: &[usize],
    n_positions: usize,
) -> Result<(ReadCensus, IdentityReport), String> {
    if n_positions == 0 {
        return Err("census window 0".to_string());
    }
    if tokens.len() < n_positions + 1 {
        return Err(format!(
            "corpus encodes {} tokens < the identity window {} (n scored predictions need n+1 tokens)",
            tokens.len(),
            n_positions
        ));
    }
    let layer_types = body.layer_types().to_vec();

    // ── plain arm: the checkpoint's own posture, no capture ──
    let mut plain_nlls = Vec::with_capacity(n_positions);
    {
        let mut cache = HybridCache::with_layer_types_bounded(config, &layer_types, n_positions);
        let mut scratch = HybridForwardScratch::new(config);
        let mut logits = vec![0.0f32; config.vocab_size];
        let mut golden = GoldenNllScratch::with_vocab(config.vocab_size);
        for pos in 0..n_positions {
            let out = body.forward_step(
                &mut logits,
                &mut cache,
                tokens[pos],
                pos,
                config,
                &mut scratch,
                rope_freq,
            );
            let reading = golden.read_target(out, tokens[pos + 1]);
            plain_nlls.push(reading.nll);
        }
    }

    // ── census arm: the sink_audit census posture + the armed capture ──
    let (read, census_nlls) = run_census_capture(body, config, rope_freq, tokens, n_positions)?;

    let report = identity_gate(&plain_nlls, &census_nlls, IDENTITY_TOLERANCE)?;
    Ok((read, report))
}

/// One teacher-forced pass in the census posture (window-sized cache +
/// the armed Q capture), harvesting the capture and the census-posture
/// per-token NLLs. The census arm of [`run_identity_pair`], factored so
/// the T5 taxonomy can drive the SAME posture over a second corpus (the
/// induction known-answer corpus) — the posture is token-independent and
/// its identity is gated once per cell on the primary corpus.
pub fn run_census_capture(
    body: &ReadCensusBody<'_>,
    config: &Config,
    rope_freq: &RopeFreqTable,
    tokens: &[usize],
    n_positions: usize,
) -> Result<(ReadCensus, Vec<f64>), String> {
    if tokens.len() < n_positions + 1 {
        return Err(format!(
            "census pass needs {} tokens, got {}",
            n_positions + 1,
            tokens.len()
        ));
    }
    let layer_types = body.layer_types().to_vec();
    let kvd = kv_dim(config);
    let mut census_config = config.clone();
    census_config.block_size = n_positions;
    let mut cache =
        HybridCache::with_layer_types_bounded(&census_config, &layer_types, n_positions);
    let mut scratch = HybridForwardScratch::new(&census_config);
    scratch.sink_audit_q = Some(SinkAuditQCapture::new(
        &census_config,
        &layer_types,
        n_positions,
    ));
    let mut logits = vec![0.0f32; census_config.vocab_size];
    let mut golden = GoldenNllScratch::with_vocab(census_config.vocab_size);
    let mut census_nlls = Vec::with_capacity(n_positions);
    for pos in 0..n_positions {
        if let Some(cap) = scratch.sink_audit_q.as_mut() {
            cap.pos = pos;
        }
        let out = body.forward_step(
            &mut logits,
            &mut cache,
            tokens[pos],
            pos,
            &census_config,
            &mut scratch,
            rope_freq,
        );
        let reading = golden.read_target(out, tokens[pos + 1]);
        census_nlls.push(reading.nll);
    }

    // Harvest the capture (the side-band bytes) BEFORE the verdict — a
    // torn capture must refuse even when the identity would pass.
    let qcap = scratch
        .sink_audit_q
        .take()
        .ok_or_else(|| "census capture vanished".to_string())?;
    let attn_layers = qcap.attn_layers.clone();
    let kv = SinkAuditKVCapture::extract(
        &attn_layers,
        |slot| {
            let layer = &cache.kv_cache.layers[attn_layers[slot]];
            (layer.key.as_slice(), layer.value.as_slice())
        },
        n_positions,
        kvd,
        census_config.n_kv_head,
        census_config.head_dim,
    );
    let read = ReadCensus {
        kv,
        q: Some(qcap),
        n_positions,
        n_head: census_config.n_head,
        n_kv_head: census_config.n_kv_head,
        head_dim: census_config.head_dim,
        kv_dim: kvd,
        attn_layers,
    };
    Ok((read, census_nlls))
}

// ── T2 — the read-REACH sweep ──────────────────────────────────────────

/// The canonical T2 artifact magic (KVREAD2 — version-refusing readers,
/// the KVREAD1 class).
pub const KVREAD2_MAGIC: &str = "kvread2";

/// The fixed query-position band count (quartiles of the scored window;
/// integer edges `b·n/4`, disclosed in the payload).
pub const N_BANDS: usize = 4;

/// The reach arms — the issue's two replacement arms, both KV-CONTENT
/// interventions on the rows the forward reads (a score-mask arm is a
/// different instrument and is not built here).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReachArm {
    /// Out-of-reach K and V rows written to exact zero (+0.0 bits).
    MaskZero,
    /// Out-of-reach rows written to the held-out calibration mean row
    /// (per layer, per side).
    MeanReplace,
}

impl ReachArm {
    /// The arm order (fixed everywhere — payload rows and ranks).
    pub const ALL: [ReachArm; 2] = [ReachArm::MaskZero, ReachArm::MeanReplace];

    /// The payload spelling.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            ReachArm::MaskZero => "mask_zero",
            ReachArm::MeanReplace => "mean_replace",
        }
    }
}

/// The corruption schedule: the single position that becomes
/// out-of-window for the query at `pos` under nearest-N reads (query
/// `pos` reads rows `max(0, pos+1−N)..=pos`). One row per step — the
/// newly out-of-window row is `pos − N`. `None` while every row is
/// still in reach (`pos < N`) and for `reach == 0` (not a window; the
/// sweep refuses it at entry — the guard here keeps the schedule a
/// pure no-op rather than a current-row destroyer).
#[must_use]
pub fn corruption_target(pos: usize, reach: usize) -> Option<usize> {
    if reach == 0 || pos < reach {
        None
    } else {
        Some(pos - reach)
    }
}

/// The query-position band: fixed [`N_BANDS`] quartiles of the scored
/// window by integer math (`pos·N_BANDS / n`, clamped) — deterministic
/// at any window size, edges disclosed in the payload.
#[must_use]
pub fn band_of(pos: usize, n_positions: usize) -> usize {
    if n_positions == 0 {
        return 0;
    }
    ((pos * N_BANDS) / n_positions).min(N_BANDS - 1)
}

/// Write one replacement row (or zeros) into a cache side's row storage
/// (position-major, `pos·kvd`). The pure write the cache plumbing
/// calls — `replacement: None` is the mask-to-zero arm.
pub fn write_replacement_row(
    rows: &mut [f32],
    pos: usize,
    kvd: usize,
    replacement: Option<&[f32]>,
) -> Result<(), String> {
    if kvd == 0 {
        return Err("kv_dim 0".to_string());
    }
    let start = pos
        .checked_mul(kvd)
        .ok_or_else(|| "row offset overflow".to_string())?;
    let end = start + kvd;
    if rows.len() < end {
        return Err(format!(
            "row write out of range: {} f32 < row {pos} end {end}",
            rows.len()
        ));
    }
    match replacement {
        None => rows[start..end].fill(0.0),
        Some(mean) => {
            if mean.len() != kvd {
                return Err(format!("mean row width {} != kv_dim {kvd}", mean.len()));
            }
            rows[start..end].copy_from_slice(mean);
        }
    }
    Ok(())
}

/// Bit-exact row read-back (the corruption must SURVIVE the pass — a
/// rewritten row means the forward re-clobbered the cache and the
/// instrument measured nothing).
#[must_use]
fn row_bits_equal(rows: &[f32], pos: usize, kvd: usize, expected: &[f32]) -> bool {
    let start = pos * kvd;
    let end = start + kvd;
    if rows.len() < end || expected.len() != kvd {
        return false;
    }
    rows[start..end]
        .iter()
        .zip(expected.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits())
}

/// The held-out calibration mean: per full-attention slot, the mean
/// post-RoPE K row and V row over the held-out slice's capture (f64
/// ascending-position folds, rounded to f32 ONCE at construction — the
/// Issue-940 law). Non-finite or zero-norm mean rows refuse loud (a
/// degenerate held-out slice scored nothing and would replace content
/// with nothing).
pub fn calibrate_mean(
    kv: &SinkAuditKVCapture,
    n_positions: usize,
    kvd: usize,
) -> Result<CalibrationMean, String> {
    if n_positions == 0 {
        return Err("calibration slice scored 0 rows".to_string());
    }
    if kvd == 0 {
        return Err("calibration kv_dim 0".to_string());
    }
    let want = n_positions * kvd;
    let mut rows_k = Vec::with_capacity(kv.key_rows.len());
    let mut rows_v = Vec::with_capacity(kv.value_rows.len());
    for (slot, krows) in kv.key_rows.iter().enumerate() {
        let vrows = kv
            .value_rows
            .get(slot)
            .ok_or_else(|| format!("calibration: V slot {slot} missing"))?;
        if krows.len() < want || vrows.len() < want {
            return Err(format!(
                "calibration: torn rows at slot {slot} (K {} V {}, want {want})",
                krows.len(),
                vrows.len()
            ));
        }
        let mut mk = vec![0.0f64; kvd];
        let mut mv = vec![0.0f64; kvd];
        for pos in 0..n_positions {
            let off = pos * kvd;
            for d in 0..kvd {
                mk[d] += f64::from(krows[off + d]);
                mv[d] += f64::from(vrows[off + d]);
            }
        }
        let n = n_positions as f64;
        let rk: Vec<f32> = mk.iter().map(|&s| (s / n) as f32).collect();
        let rv: Vec<f32> = mv.iter().map(|&s| (s / n) as f32).collect();
        for (side, row) in [("K", &rk), ("V", &rv)] {
            if row.iter().any(|x| !x.is_finite()) {
                return Err(format!(
                    "calibration slot {slot}: non-finite {side} mean row"
                ));
            }
            let norm: f32 = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            // The negated-compare form is deliberate: `norm <= 0.0` would
            // MISS a NaN (all NaN comparisons are false), and a NaN norm
            // must refuse like a zero one.
            #[allow(clippy::neg_cmp_op_on_partial_ord)]
            if !(norm > 0.0) {
                return Err(format!(
                    "calibration slot {slot}: degenerate (zero-norm) {side} mean row — \
                     the held-out slice scored nothing usable"
                ));
            }
        }
        rows_k.push(rk);
        rows_v.push(rv);
    }
    Ok(CalibrationMean {
        rows_k,
        rows_v,
        n_rows: n_positions,
    })
}

/// The held-out calibration mean rows (per full-attention slot).
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationMean {
    /// Mean post-RoPE K row per slot (`kvd` wide).
    pub rows_k: Vec<Vec<f32>>,
    /// Mean post-RoPE V row per slot.
    pub rows_v: Vec<Vec<f32>>,
    /// Rows the mean folded over.
    pub n_rows: usize,
}

impl CalibrationMean {
    /// Per-slot K/V mean-row L2 norms — the payload's calibration
    /// provenance columns (f32 square-sum, ascending channel).
    #[must_use]
    pub fn norms(&self) -> Vec<(f32, f32)> {
        let norm = |row: &[f32]| -> f32 { row.iter().map(|x| x * x).sum::<f32>().sqrt() };
        self.rows_k
            .iter()
            .zip(self.rows_v.iter())
            .map(|(k, v)| (norm(k), norm(v)))
            .collect()
    }
}

/// One arm's ΔNLL summary over one reach.
#[derive(Debug, Clone, PartialEq)]
pub struct ArmResult {
    pub arm: ReachArm,
    pub reach: usize,
    /// Mean signed ΔNLL over ALL scored positions (arm − plain;
    /// positive = damage).
    pub overall_mean_dnll: f64,
    /// Mean signed ΔNLL per query-position band (fixed quartiles).
    pub per_band_mean_dnll: [f64; N_BANDS],
}

/// The mask-vs-mean ordering control's verdict.
#[derive(Debug, Clone, PartialEq)]
pub struct OrderingVerdict {
    /// The two arms ranked the reach set identically (the refuse bar).
    pub agreed: bool,
    /// Reach values ranked by mask-zero overall mean ΔNLL, descending,
    /// ties by reach ascending.
    pub mask_rank: Vec<usize>,
    /// Same ranking over the mean-replace arm.
    pub mean_rank: Vec<usize>,
    /// Per-band ranking disagreements — `(band, mask ranks, mean
    /// ranks)`, disclosed with the payload, never the refuse bar
    /// (near-zero bands can order spuriously at deterministic zero
    /// noise without measuring different things).
    pub band_flips: Vec<(usize, [usize; N_BANDS], [usize; N_BANDS])>,
}

/// Rank `keys` by `values` descending, ties by key ascending — the
/// deterministic ranking both arms share.
#[must_use]
pub fn rank_desc_by(values: &[f64], keys: &[usize]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..keys.len()).collect();
    idx.sort_by(|&a, &b| values[b].total_cmp(&values[a]).then(keys[a].cmp(&keys[b])));
    idx.into_iter().map(|i| keys[i]).collect()
}

/// The ordering verdict over one arm-pair set (reaches ascending,
/// mask/mean results interleaved per reach).
#[must_use]
pub fn ordering_verdict(reaches: &[usize], arms: &[ArmResult]) -> OrderingVerdict {
    let mask = ReachArm::MaskZero;
    let mean = ReachArm::MeanReplace;
    let mut mask_vals = Vec::with_capacity(reaches.len());
    let mut mean_vals = Vec::with_capacity(reaches.len());
    let mut band_mask = vec![[0.0f64; N_BANDS]; reaches.len()];
    let mut band_mean = vec![[0.0f64; N_BANDS]; reaches.len()];
    for (i, reach) in reaches.iter().enumerate() {
        for arm in arms {
            if arm.reach != *reach {
                continue;
            }
            if arm.arm == mask {
                mask_vals.push(arm.overall_mean_dnll);
                band_mask[i] = arm.per_band_mean_dnll;
            } else if arm.arm == mean {
                mean_vals.push(arm.overall_mean_dnll);
                band_mean[i] = arm.per_band_mean_dnll;
            }
        }
    }
    let mask_rank = rank_desc_by(&mask_vals, reaches);
    let mean_rank = rank_desc_by(&mean_vals, reaches);
    let mut band_flips = Vec::new();
    for band in 0..N_BANDS {
        let bm: Vec<f64> = band_mask.iter().map(|r| r[band]).collect();
        let nm: Vec<f64> = band_mean.iter().map(|r| r[band]).collect();
        let br_mask = rank_desc_by(&bm, reaches);
        let br_mean = rank_desc_by(&nm, reaches);
        if br_mask != br_mean {
            band_flips.push((
                band,
                br_mask.try_into().unwrap(),
                br_mean.try_into().unwrap(),
            ));
        }
    }
    OrderingVerdict {
        agreed: mask_rank == mean_rank,
        mask_rank,
        mean_rank,
        band_flips,
    }
}

/// The T2 report: the sweep's rows, every control's verdict, and the
/// calibration provenance — the whole KVREAD2 payload's content.
#[derive(Debug, Clone, PartialEq)]
pub struct ReachSweepReport {
    pub n_positions: usize,
    pub reaches: Vec<usize>,
    /// Mean plain-posture NLL (the sweep's own plain pass at the
    /// window-sized cache posture).
    pub plain_mean_nll: f64,
    /// `2 × reaches.len()` rows, reach-ascending, arms in
    /// [`ReachArm::ALL`] order.
    pub arms: Vec<ArmResult>,
    pub ordering: OrderingVerdict,
    /// A reach ≥ the window reproduced plain BIT-identically (vacuous
    /// `false` only when no reach covers the window — disclosed).
    pub null_control_exact: bool,
    pub null_control_checked: bool,
    /// The smallest reach's mask-zero arm moved off exact zero (the
    /// engagement proof).
    pub liveness_ok: bool,
    /// Every corrupted row still held its replacement bytes on
    /// read-back after its pass.
    pub readback_ok: bool,
    /// One arm re-run reproduced its per-token series bit-identically.
    pub determinism_ok: bool,
    pub calibration: CalibrationMean,
    pub cal_offset: usize,
}

/// One teacher-forced pass in the sweep posture (`block_size = n` —
/// the T1 identity proved NLL-identical at this window), with the
/// optional reach intervention applied per the corruption schedule.
/// Returns the per-token NLLs and whether every corrupted row still
/// held its replacement on read-back (vacuous `true` when nothing was
/// corrupted).
/// One teacher-forced pass in the census posture with the optional
/// reach restriction (the T2/T6 intervention seam; `pub(crate)` — the
/// T6 token-class slice drives it for its nearest-64 ΔNLL arm).
#[allow(clippy::too_many_arguments)] // the forward seam's own shape plus the intervention
pub(crate) fn census_pass(
    body: &ReadCensusBody<'_>,
    config: &Config,
    rope_freq: &RopeFreqTable,
    tokens: &[usize],
    n_positions: usize,
    restrict: Option<(usize, ReachArm, &CalibrationMean)>,
    fa_slots: &[usize],
    kvd: usize,
) -> Result<(Vec<f64>, bool), String> {
    if tokens.len() < n_positions + 1 {
        return Err(format!(
            "pass needs {} tokens, got {}",
            n_positions + 1,
            tokens.len()
        ));
    }
    let layer_types = body.layer_types().to_vec();
    let mut pass_config = config.clone();
    pass_config.block_size = n_positions;
    let mut cache = HybridCache::with_layer_types_bounded(&pass_config, &layer_types, n_positions);
    let mut scratch = HybridForwardScratch::new(&pass_config);
    let mut logits = vec![0.0f32; pass_config.vocab_size];
    let mut golden = GoldenNllScratch::with_vocab(pass_config.vocab_size);
    let mut nlls = Vec::with_capacity(n_positions);
    let mut corrupted_rows: Vec<usize> = Vec::new();
    for pos in 0..n_positions {
        if let Some((reach, arm, cal)) = restrict
            && let Some(j) = corruption_target(pos, reach)
        {
            for (slot_idx, &layer) in fa_slots.iter().enumerate() {
                let l = &mut cache.kv_cache.layers[layer];
                match arm {
                    ReachArm::MaskZero => {
                        write_replacement_row(&mut l.key, j, kvd, None)?;
                        write_replacement_row(&mut l.value, j, kvd, None)?;
                    }
                    ReachArm::MeanReplace => {
                        let k = cal
                            .rows_k
                            .get(slot_idx)
                            .ok_or_else(|| format!("calibration K slot {slot_idx} missing"))?;
                        let v = cal
                            .rows_v
                            .get(slot_idx)
                            .ok_or_else(|| format!("calibration V slot {slot_idx} missing"))?;
                        write_replacement_row(&mut l.key, j, kvd, Some(k))?;
                        write_replacement_row(&mut l.value, j, kvd, Some(v))?;
                    }
                }
            }
            corrupted_rows.push(j);
        }
        let out = body.forward_step(
            &mut logits,
            &mut cache,
            tokens[pos],
            pos,
            &pass_config,
            &mut scratch,
            rope_freq,
        );
        nlls.push(golden.read_target(out, tokens[pos + 1]).nll);
    }
    // Read-back: the LAST corrupted row (slot 0's evidence row — the
    // write path is identical per slot, one row read proves the class).
    let mut readback = true;
    if let (Some((_, arm, cal)), Some(&j)) = (restrict, corrupted_rows.last()) {
        let l = &cache.kv_cache.layers[fa_slots[0]];
        match arm {
            ReachArm::MaskZero => {
                let zero = vec![0.0f32; kvd];
                readback = row_bits_equal(&l.key, j, kvd, &zero)
                    && row_bits_equal(&l.value, j, kvd, &zero);
            }
            ReachArm::MeanReplace => {
                readback = row_bits_equal(&l.key, j, kvd, &cal.rows_k[0])
                    && row_bits_equal(&l.value, j, kvd, &cal.rows_v[0]);
            }
        }
    }
    Ok((nlls, readback))
}

/// Fold one arm's per-token ΔNLL series against plain into its
/// [`ArmResult`] (f64 ascending folds — the Issue-940 law).
pub fn arm_result_from_series(
    arm: ReachArm,
    reach: usize,
    plain: &[f64],
    series: &[f64],
    n_positions: usize,
) -> Result<ArmResult, String> {
    if plain.len() != series.len() || plain.len() != n_positions {
        return Err(format!(
            "series shape mismatch: plain {} arm {} window {}",
            plain.len(),
            series.len(),
            n_positions
        ));
    }
    let mut total = 0.0f64;
    let mut band_sums = [0.0f64; N_BANDS];
    let mut band_counts = [0usize; N_BANDS];
    for pos in 0..n_positions {
        let d = series[pos] - plain[pos];
        total += d;
        let band = band_of(pos, n_positions);
        band_sums[band] += d;
        band_counts[band] += 1;
    }
    let n = n_positions as f64;
    let mut per_band = [0.0f64; N_BANDS];
    for b in 0..N_BANDS {
        per_band[b] = if band_counts[b] == 0 {
            0.0
        } else {
            band_sums[b] / band_counts[b] as f64
        };
    }
    Ok(ArmResult {
        arm,
        reach,
        overall_mean_dnll: total / n,
        per_band_mean_dnll: per_band,
    })
}

/// Series bit-identity (the null control and the determinism leg's
/// exact statement — f64 `to_bits` equality, not a tolerance).
#[must_use]
fn series_bits_equal(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Run the T2 reach sweep: the sweep's plain pass, the held-out
/// calibration, every (reach, arm) posture, and all four controls.
/// Mechanical shape faults are `Err`; CONTROL verdicts ride the report
/// (the caller refuses with the numbers in hand — the identity-gate
/// convention).
///
/// `tokens` = the full token stream; positions `0..n_positions` are
/// scored (predicting `tokens[pos+1]`), the calibration slice is
/// `tokens[cal_offset..cal_offset+cal_rows]` and MUST start at or after
/// the scored window's last target (`cal_offset >= n_positions + 1`) —
/// held-out means positionally disjoint.
#[allow(clippy::too_many_arguments)] // the sweep's own declarative shape
pub fn run_reach_sweep(
    body: &ReadCensusBody<'_>,
    config: &Config,
    rope_freq: &RopeFreqTable,
    tokens: &[usize],
    n_positions: usize,
    reaches: &[usize],
    cal_offset: usize,
    cal_rows: usize,
) -> Result<ReachSweepReport, String> {
    let layer_types = body.layer_types().to_vec();
    let fa_slots = fa_layers(&layer_types);
    if fa_slots.is_empty() {
        return Err("no full-attention layers — nothing to restrict".to_string());
    }
    if reaches.is_empty() {
        return Err("reach sweep needs at least one reach".to_string());
    }
    if reaches.contains(&0) {
        return Err("reach 0 is not a valid window".to_string());
    }
    let mut reaches = reaches.to_vec();
    reaches.sort_unstable();
    reaches.dedup();
    let kvd = kv_dim(config);
    if n_positions == 0 {
        return Err("census window 0".to_string());
    }
    if tokens.len() < n_positions + 1 {
        return Err(format!(
            "scored window needs {} tokens, corpus encodes {}",
            n_positions + 1,
            tokens.len()
        ));
    }
    if cal_rows == 0 {
        return Err("calibration slice 0 rows".to_string());
    }
    if cal_offset < n_positions + 1 {
        return Err(format!(
            "calibration offset {cal_offset} overlaps the scored window \
             (must be >= {}) — held-out means positionally disjoint",
            n_positions + 1
        ));
    }
    if tokens.len() < cal_offset + cal_rows {
        return Err(format!(
            "calibration slice [{cal_offset}, {}) exceeds corpus {}",
            cal_offset + cal_rows,
            tokens.len()
        ));
    }

    // 1. The sweep's plain pass (window-sized cache posture, no
    //    intervention).
    let (plain_nlls, _) = census_pass(
        body,
        config,
        rope_freq,
        tokens,
        n_positions,
        None,
        &fa_slots,
        kvd,
    )?;
    let plain_mean = plain_nlls.iter().sum::<f64>() / n_positions as f64;

    // 2. The held-out calibration (its own plain pass + the T1
    //    extraction path). The pass needs `cal_rows` tokens to fill the
    //    cache rows; the target-side read is not scored here (the mean
    //    prices the ROWS, not the slice's loss), so no +1 token is
    //    consumed beyond the rows themselves.
    let cal_tokens = &tokens[cal_offset..cal_offset + cal_rows];
    let (cache, _) = {
        let mut cal_config = config.clone();
        cal_config.block_size = cal_rows;
        let mut c = HybridCache::with_layer_types_bounded(&cal_config, &layer_types, cal_rows);
        let mut scratch = HybridForwardScratch::new(&cal_config);
        let mut logits = vec![0.0f32; cal_config.vocab_size];
        for (pos, &tok) in cal_tokens.iter().enumerate() {
            let _out = body.forward_step(
                &mut logits,
                &mut c,
                tok,
                pos,
                &cal_config,
                &mut scratch,
                rope_freq,
            );
        }
        (c, ())
    };
    let cal_capture = SinkAuditKVCapture::extract(
        &fa_slots,
        |slot| {
            let layer = &cache.kv_cache.layers[fa_slots[slot]];
            (layer.key.as_slice(), layer.value.as_slice())
        },
        cal_rows,
        kvd,
        config.n_kv_head,
        config.head_dim,
    );
    let calibration = calibrate_mean(&cal_capture, cal_rows, kvd)?;
    drop(cache);

    // 3. Every (reach, arm) posture. The determinism anchor (the first
    //    reach's mean-replace arm) keeps its series for the control leg.
    let mut arms = Vec::with_capacity(reaches.len() * ReachArm::ALL.len());
    let mut null_exact = true;
    let mut null_checked = false;
    let mut all_readback = true;
    let mut anchor_series: Option<Vec<f64>> = None;
    for &reach in &reaches {
        for arm in ReachArm::ALL {
            let (series, readback) = census_pass(
                body,
                config,
                rope_freq,
                tokens,
                n_positions,
                Some((reach, arm, &calibration)),
                &fa_slots,
                kvd,
            )?;
            all_readback &= readback;
            if reach >= n_positions {
                null_checked = true;
                null_exact &= series_bits_equal(&plain_nlls, &series);
            }
            if reach == reaches[0] && arm == ReachArm::MeanReplace {
                anchor_series = Some(series.clone());
            }
            arms.push(arm_result_from_series(
                arm,
                reach,
                &plain_nlls,
                &series,
                n_positions,
            )?);
        }
    }

    // 4. Controls. Liveness: the smallest reach's mask-zero arm must
    //    move off exact zero. Determinism: the anchor arm re-run must
    //    reproduce its series bit-identically.
    let liveness = arms
        .iter()
        .find(|a| a.reach == reaches[0] && a.arm == ReachArm::MaskZero)
        .map(|a| a.overall_mean_dnll > 0.0)
        .unwrap_or(false);
    let (det_series, _) = census_pass(
        body,
        config,
        rope_freq,
        tokens,
        n_positions,
        Some((reaches[0], ReachArm::MeanReplace, &calibration)),
        &fa_slots,
        kvd,
    )?;
    let determinism_ok = anchor_series
        .map(|first| series_bits_equal(&first, &det_series))
        .unwrap_or(false);

    let ordering = ordering_verdict(&reaches, &arms);
    Ok(ReachSweepReport {
        n_positions,
        reaches,
        plain_mean_nll: plain_mean,
        arms,
        ordering,
        null_control_exact: null_exact,
        null_control_checked: null_checked,
        liveness_ok: liveness,
        readback_ok: all_readback,
        determinism_ok,
        calibration,
        cal_offset,
    })
}

/// The canonical KVREAD2 payload — fixed-precision text, deterministic
/// order (header, control lines, arm rows reach-ascending, calibration
/// norms per slot). The BLAKE3 pin is taken over these bytes; a re-run
/// over the same checkpoint + corpus + window must reproduce them
/// byte-for-byte.
#[must_use]
pub fn reach_canonical_payload(r: &ReachSweepReport) -> String {
    let mut s = String::with_capacity(2048);
    let band_edge = |b: usize| b * r.n_positions / N_BANDS;
    s.push_str(&format!(
        "{} n={} reaches={} bands={} band_edges={} cal_rows={} cal_offset={} plain_nll={:.9}\n",
        KVREAD2_MAGIC,
        r.n_positions,
        r.reaches
            .iter()
            .map(|x| x.to_string())
            .collect::<Vec<_>>()
            .join(","),
        N_BANDS,
        (0..N_BANDS)
            .map(band_edge)
            .map(|e| e.to_string())
            .collect::<Vec<_>>()
            .join(":"),
        r.calibration.n_rows,
        r.cal_offset,
        r.plain_mean_nll,
    ));
    for arm in &r.arms {
        s.push_str(&format!(
            "arm {} reach={} overall={:.9} bands={:.9}:{:.9}:{:.9}:{:.9}\n",
            arm.arm.name(),
            arm.reach,
            arm.overall_mean_dnll,
            arm.per_band_mean_dnll[0],
            arm.per_band_mean_dnll[1],
            arm.per_band_mean_dnll[2],
            arm.per_band_mean_dnll[3],
        ));
    }
    let rank_str = |rank: &[usize]| -> String {
        rank.iter()
            .map(|x| x.to_string())
            .collect::<Vec<_>>()
            .join(">")
    };
    s.push_str(&format!(
        "ordering agreed={} mask_rank={} mean_rank={} band_flips={}\n",
        r.ordering.agreed,
        rank_str(&r.ordering.mask_rank),
        rank_str(&r.ordering.mean_rank),
        r.ordering.band_flips.len(),
    ));
    for (band, mr, nr) in &r.ordering.band_flips {
        s.push_str(&format!(
            "band_flip band={band} mask_rank={} mean_rank={}\n",
            rank_str(mr),
            rank_str(nr),
        ));
    }
    s.push_str(&format!(
        "controls null={} liveness={} readback={} determinism={}\n",
        if !r.null_control_checked {
            "absent"
        } else if r.null_control_exact {
            "EXACT"
        } else {
            "FAIL"
        },
        if r.liveness_ok { "PASS" } else { "FAIL" },
        if r.readback_ok { "PASS" } else { "FAIL" },
        if r.determinism_ok { "PASS" } else { "FAIL" },
    ));
    for (slot, (kn, vn)) in r.calibration.norms().iter().enumerate() {
        s.push_str(&format!("cal_norm slot={slot} k={kn:.9} v={vn:.9}\n"));
    }
    s
}

/// The BLAKE3 pin over the canonical KVREAD2 payload.
#[must_use]
pub fn reach_report_digest(r: &ReachSweepReport) -> [u8; 32] {
    *blake3::hash(reach_canonical_payload(r).as_bytes()).as_bytes()
}

// ── T3 — the read-DEPTH sweep ──────────────────────────────────────────
//
// Restrict each full-attention layer's reads to a kept SET of KV levels:
// `KeepLast(k)` keeps the last k FA levels (every earlier FA level reads
// the earliest kept level — the nearest kept above it); `KeepFirst(k)`
// keeps the first k (every later FA level reads the latest kept level
// below it). The substitution rides the forward's census-gated dispatch
// (`HybridForwardScratch::read_depth`): the layer's own K/V path runs
// VERBATIM and only the attention read differs — reading the mapped
// kept level's cached rows. A dropped layer's cache keeps its own rows
// (coherent, never read), the kept level's cache is untouched (it is
// the real level's cache, not a copy).
//
// The paper's arm prices "keeping only the FIRST m+1 state levels costs
// 2.5–5.4× more than keeping only the LAST m" — the fleet grid runs the
// EQUAL-budget pairs `keep_first(k)` vs `keep_last(k)` (matched kept
// count — the fleet's matched-comparison law) and derives the paper's
// off-by-one pairing from the same rows (`first(m+1)/last(m)`), so one
// sweep answers both shapes.
//
// Controls, in refusal order:
// 1. **Self-map control** — every FA level mapped to ITSELF through the
//    substituted path must reproduce plain BIT-identically: the
//    substituted step's arithmetic is the incumbent's (the proof the
//    no-op null cannot make — this catches arithmetic drift: a wrong
//    rope phase, a missing norm, a changed fold order).
// 2. **Null control** — the identity map (hook armed, every entry
//    `None`) must reproduce plain BIT-identically: the dispatch is a
//    no-op when idle.
// 3. **Engagement census** — every restricted pass must count
//    substituted layer-steps (`events == dropped × window` expected;
//    any zero refuses: the hook never fired = dead instrument).
// 4. **Liveness canary** — at `k = 1` at least ONE of the two arms must
//    move the overall mean ΔNLL off exact zero. Both exactly zero with
//    engagement proven means every FA level's KV is interchangeably
//    readable — extraordinary on a trained checkpoint; refuse and
//    disclose.
// 5. **Determinism** — one arm re-run must reproduce its per-token
//    series bit-identically.
//
// The depth shape itself (keep-last cheaper than keep-first, the
// paper's 2.5–5.4×) is the EXPECTATION, never the bar — the census
// reports whatever it measures (falsifier #1: a hybrid/ternary
// checkpoint may concentrate differently).

/// The canonical artifact magic for the T3 depth sweep.
pub const KVREAD3_MAGIC: &str = "kvread3";

/// The census-side read-depth plan: per-layer mapped kept level plus the
/// engagement census. The forward's hook consumes `map`; the sweep reads
/// `events` back after each pass.
pub struct ReadDepthState {
    /// Per-layer entry: `Some(kept_layer_idx)` = this layer's attention
    /// reads the kept level's cached K/V rows instead of its own; `None`
    /// = keep own (and every non-FA layer is `None`). Indexed by layer.
    pub map: Vec<Option<usize>>,
    /// Substituted attention steps executed (per-layer per-token). The
    /// engagement census: zero in a restricted pass means the hook never
    /// fired — dead instrument, refuse.
    pub events: u64,
}

/// The T3 substitution hook the dense forward calls at its ONE attention
/// site. Disarmed (`state == None`) or no map entry for `layer_idx` →
/// `false` and the incumbent call site runs (the shift_census shape);
/// armed with `Some(kept)` → the substituted step (own K/V path verbatim,
/// attention reads the kept level's rows) and the engagement census
/// increments. A mapped kept index out of range is an authoring bug the
/// sweep's arm-time validation makes unreachable — it refuses loud here
/// anyway, never silently reads a wrong layer.
#[allow(clippy::too_many_arguments)] // the forward seam's own shape
pub(crate) fn maybe_substituted_attention_layer(
    x: &mut [f32],
    layer: &crate::deltanet::weights::DeltaNetLayerWeights,
    layers: &mut [crate::transformer::KVCache],
    pos: usize,
    config: &Config,
    rope_freq: &RopeFreqTable,
    scratch: &mut crate::deltanet::forward::AttentionLayerScratch,
    state: Option<&mut ReadDepthState>,
    layer_idx: usize,
) -> bool {
    let Some(st) = state else { return false };
    let Some(&Some(kept)) = st.map.get(layer_idx) else {
        return false;
    };
    if kept >= layers.len() {
        panic!(
            "read-depth plan maps layer {layer_idx} to kept {kept} out of range ({})",
            layers.len()
        );
    }
    if kept == layer_idx {
        crate::deltanet::forward::forward_attention_layer_substituted(
            x,
            layer,
            &mut layers[layer_idx],
            None,
            pos,
            config,
            rope_freq,
            scratch,
        );
    } else {
        // Distinct indices: split the layer slice so the own write and
        // the kept read are two disjoint borrows.
        let (own, kept_ref) = if layer_idx < kept {
            let (left, right) = layers.split_at_mut(kept);
            (&mut left[layer_idx], &right[0])
        } else {
            let (left, right) = layers.split_at_mut(layer_idx);
            (&mut right[0], &left[kept])
        };
        crate::deltanet::forward::forward_attention_layer_substituted(
            x,
            layer,
            own,
            Some(kept_ref),
            pos,
            config,
            rope_freq,
            scratch,
        );
    }
    st.events += 1;
    true
}

/// The T3 depth arm: which END of the FA-level list stays readable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DepthArm {
    /// Keep the last k FA levels; every earlier FA level reads the
    /// earliest kept level (the nearest kept above it).
    KeepLast,
    /// Keep the first k FA levels; every later FA level reads the latest
    /// kept level below it.
    KeepFirst,
}

impl DepthArm {
    /// The deterministic row order (`KeepLast` first).
    pub const ALL: [DepthArm; 2] = [DepthArm::KeepLast, DepthArm::KeepFirst];

    /// The payload's arm name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            DepthArm::KeepLast => "keep_last",
            DepthArm::KeepFirst => "keep_first",
        }
    }
}

/// Build the per-layer read map for one (arm, kept count). Every FA level
/// inside the kept set reads own (`None`); every dropped FA level reads
/// the nearest kept level; every non-FA layer is `None` (GDN layers have
/// no per-position KV).
pub fn depth_read_map(
    arm: DepthArm,
    kept_count: usize,
    fa_slots: &[usize],
    n_layers: usize,
) -> Result<Vec<Option<usize>>, String> {
    if fa_slots.is_empty() {
        return Err("no full-attention layers — nothing to restrict".to_string());
    }
    if kept_count == 0 || kept_count >= fa_slots.len() {
        return Err(format!(
            "kept count {kept_count} out of range 1..{} (full keep is the null arm)",
            fa_slots.len()
        ));
    }
    let mut map = vec![None; n_layers];
    let (kept, source) = match arm {
        DepthArm::KeepLast => {
            let kept = &fa_slots[fa_slots.len() - kept_count..];
            (kept, kept[0])
        }
        DepthArm::KeepFirst => {
            let kept = &fa_slots[..kept_count];
            (kept, kept[kept.len() - 1])
        }
    };
    for &slot in kept {
        map[slot] = None;
    }
    for &slot in fa_slots {
        if map[slot].is_none() && slot != source {
            // Kept levels keep own; dropped levels read the nearest kept.
            // `slot != source` guards the kept level that IS the source
            // (it was already set above — kept slots never map).
            if kept.contains(&slot) {
                continue;
            }
            map[slot] = Some(source);
        }
    }
    Ok(map)
}

/// One arm's folded result: overall + per-band mean signed ΔNLL and the
/// engagement census.
#[derive(Debug, Clone, PartialEq)]
pub struct DepthArmResult {
    pub arm: DepthArm,
    /// The kept FA-level count (the equal-budget axis).
    pub kept: usize,
    /// Mean signed ΔNLL over ALL scored positions (arm − plain;
    /// positive = damage).
    pub overall_mean_dnll: f64,
    /// Mean signed ΔNLL per query-position band (fixed quartiles).
    pub per_band_mean_dnll: [f64; N_BANDS],
    /// Substituted layer-steps executed (the engagement census).
    pub events: u64,
}

/// One equal-budget pair at kept count `k` plus the first/last ratio.
#[derive(Debug, Clone, PartialEq)]
pub struct DepthPairResult {
    pub kept: usize,
    pub last: DepthArmResult,
    pub first: DepthArmResult,
    /// `first.overall / last.overall` — `None` (payload `NA`) when the
    /// denominator is exactly zero (never a fabricated ratio).
    pub ratio_first_over_last: Option<f64>,
}

/// The T3 report: the equal-budget grid, the derived paper pairing, the
/// controls, and the sweep's own plain pass — the KVREAD3 payload.
#[derive(Debug, Clone, PartialEq)]
pub struct DepthSweepReport {
    pub n_positions: usize,
    /// The full-attention layer indices, ascending.
    pub fa_slots: Vec<usize>,
    /// The kept counts swept, ascending.
    pub kept_counts: Vec<usize>,
    pub plain_mean_nll: f64,
    /// One [`DepthPairResult`] per kept count, ascending.
    pub pairs: Vec<DepthPairResult>,
    /// The derived paper pairing: `(m, first(m+1)/last(m))` for m in
    /// `1..fa_slots.len()-1` — `None` ratios typed NA. Empty when fewer
    /// than 3 FA levels (no off-by-one pair exists).
    pub paper_pairs: Vec<(usize, Option<f64>)>,
    /// Every FA level mapped to itself reproduced plain bit-identically
    /// (the substituted path's arithmetic proof).
    pub selfmap_exact: bool,
    /// The identity map (hook armed, all `None`) reproduced plain
    /// bit-identically (the dispatch no-op proof).
    pub null_exact: bool,
    /// Every restricted pass counted substituted events (the engagement
    /// census).
    pub engagement_ok: bool,
    /// At `k = 1` at least one arm moved off exact zero (the liveness
    /// canary).
    pub liveness_ok: bool,
    /// The anchor arm re-run reproduced its series bit-identically.
    pub determinism_ok: bool,
}

/// One teacher-forced pass in the census posture (`block_size = n` — the
/// T1 identity proved NLL-identical at this window), with the optional
/// read-depth map armed. Returns the per-token NLLs and the engagement
/// census (0 when disarmed).
#[allow(clippy::too_many_arguments)] // the forward seam's own shape
fn depth_pass(
    body: &ReadCensusBody<'_>,
    config: &Config,
    rope_freq: &RopeFreqTable,
    tokens: &[usize],
    n_positions: usize,
    map: Option<Vec<Option<usize>>>,
) -> Result<(Vec<f64>, u64), String> {
    if tokens.len() < n_positions + 1 {
        return Err(format!(
            "pass needs {} tokens, got {}",
            n_positions + 1,
            tokens.len()
        ));
    }
    let layer_types = body.layer_types().to_vec();
    let mut pass_config = config.clone();
    pass_config.block_size = n_positions;
    let mut cache = HybridCache::with_layer_types_bounded(&pass_config, &layer_types, n_positions);
    // Arm-time validation: every substituted pair must be two attention
    // layers with equal cache geometry (the hook's bounds panic is
    // otherwise unreachable; here the failure is a typed refusal).
    if let Some(map) = &map {
        for (li, entry) in map.iter().enumerate() {
            let Some(kept) = entry else { continue };
            if layer_types[li] != DeltaNetLayerType::Attention
                || layer_types[*kept] != DeltaNetLayerType::Attention
            {
                return Err(format!(
                    "read-depth pair ({li} reads {kept}) covers a non-attention layer"
                ));
            }
            let a = cache.kv_cache.layers[li].key.len();
            let b = cache.kv_cache.layers[*kept].key.len();
            if a != b {
                return Err(format!(
                    "read-depth pair ({li} reads {kept}) mismatches cache sizes {a} vs {b}"
                ));
            }
        }
    }
    let mut scratch = HybridForwardScratch::new(&pass_config);
    if let Some(map) = map {
        scratch.read_depth = Some(ReadDepthState { map, events: 0 });
    }
    let mut logits = vec![0.0f32; pass_config.vocab_size];
    let mut golden = GoldenNllScratch::with_vocab(pass_config.vocab_size);
    let mut nlls = Vec::with_capacity(n_positions);
    for pos in 0..n_positions {
        let out = body.forward_step(
            &mut logits,
            &mut cache,
            tokens[pos],
            pos,
            &pass_config,
            &mut scratch,
            rope_freq,
        );
        nlls.push(golden.read_target(out, tokens[pos + 1]).nll);
    }
    let events = scratch.read_depth.take().map_or(0, |st| st.events);
    Ok((nlls, events))
}

/// Fold one depth arm's per-token ΔNLL series against plain into its
/// [`DepthArmResult`] (f64 ascending folds — the Issue-940 law; the band
/// math is T2's [`band_of`]).
pub fn depth_arm_result_from_series(
    arm: DepthArm,
    kept: usize,
    plain: &[f64],
    series: &[f64],
    n_positions: usize,
    events: u64,
) -> Result<DepthArmResult, String> {
    if plain.len() != series.len() || plain.len() != n_positions {
        return Err(format!(
            "series shape mismatch: plain {} arm {} window {}",
            plain.len(),
            series.len(),
            n_positions
        ));
    }
    let mut total = 0.0f64;
    let mut band_sums = [0.0f64; N_BANDS];
    let mut band_counts = [0usize; N_BANDS];
    for pos in 0..n_positions {
        let d = series[pos] - plain[pos];
        total += d;
        let band = band_of(pos, n_positions);
        band_sums[band] += d;
        band_counts[band] += 1;
    }
    let n = n_positions as f64;
    let mut per_band = [0.0f64; N_BANDS];
    for b in 0..N_BANDS {
        per_band[b] = if band_counts[b] == 0 {
            0.0
        } else {
            band_sums[b] / band_counts[b] as f64
        };
    }
    Ok(DepthArmResult {
        arm,
        kept,
        overall_mean_dnll: total / n,
        per_band_mean_dnll: per_band,
        events,
    })
}

/// Run the T3 depth sweep: the plain pass, the self-map and null
/// controls, every (arm, kept) posture over `kept_counts`, the derived
/// paper pairing, and the controls. Mechanical shape faults are `Err`;
/// CONTROL verdicts ride the report (the caller refuses with the numbers
/// in hand — the identity-gate convention). No calibration slice: the
/// substitution reads real kept rows, never synthetic replacement bytes.
pub fn run_depth_sweep(
    body: &ReadCensusBody<'_>,
    config: &Config,
    rope_freq: &RopeFreqTable,
    tokens: &[usize],
    n_positions: usize,
    kept_counts: &[usize],
) -> Result<DepthSweepReport, String> {
    let layer_types = body.layer_types().to_vec();
    let fa_slots = fa_layers(&layer_types);
    if fa_slots.is_empty() {
        return Err("no full-attention layers — nothing to restrict".to_string());
    }
    let n_layers = layer_types.len();
    if kept_counts.is_empty() {
        return Err("depth sweep needs at least one kept count".to_string());
    }
    let mut kept = kept_counts.to_vec();
    kept.sort_unstable();
    kept.dedup();
    for &k in &kept {
        if k == 0 || k >= fa_slots.len() {
            return Err(format!(
                "kept count {k} out of range 1..{} (full keep is the null arm)",
                fa_slots.len()
            ));
        }
    }
    if n_positions == 0 {
        return Err("census window 0".to_string());
    }
    if tokens.len() < n_positions + 1 {
        return Err(format!(
            "scored window needs {} tokens, corpus encodes {}",
            n_positions + 1,
            tokens.len()
        ));
    }

    // 1. The sweep's plain pass.
    let (plain_nlls, _) = depth_pass(body, config, rope_freq, tokens, n_positions, None)?;
    let plain_mean = plain_nlls.iter().sum::<f64>() / n_positions as f64;

    // 2. The self-map control: every FA level mapped to itself through
    //    the substituted path — must reproduce plain BIT-identically.
    let mut selfmap = vec![None; n_layers];
    for &slot in &fa_slots {
        selfmap[slot] = Some(slot);
    }
    let (selfmap_nlls, selfmap_events) =
        depth_pass(body, config, rope_freq, tokens, n_positions, Some(selfmap))?;
    let selfmap_exact = series_bits_equal(&plain_nlls, &selfmap_nlls)
        && selfmap_events == (fa_slots.len() * n_positions) as u64;

    // 3. The null control: the identity map (hook armed, no entries).
    let (null_nlls, _) = depth_pass(
        body,
        config,
        rope_freq,
        tokens,
        n_positions,
        Some(vec![None; n_layers]),
    )?;
    let null_exact = series_bits_equal(&plain_nlls, &null_nlls);

    // 4. Every (arm, kept) posture, kept ascending, arms in ALL order.
    //    The determinism anchor (the first posture) keeps its series for
    //    the control leg.
    let mut pairs = Vec::with_capacity(kept.len());
    let mut engagement = true;
    let mut anchor_series: Option<Vec<f64>> = None;
    for &k in &kept {
        let mut results = [const { None::<DepthArmResult> }; 2];
        for (ai, arm) in DepthArm::ALL.iter().enumerate() {
            let map = depth_read_map(*arm, k, &fa_slots, n_layers)?;
            let expected_events = (fa_slots.len() - k) as u64 * n_positions as u64;
            let (series, events) =
                depth_pass(body, config, rope_freq, tokens, n_positions, Some(map))?;
            engagement &= events == expected_events;
            if k == kept[0] && *arm == DepthArm::KeepLast {
                anchor_series = Some(series.clone());
            }
            results[ai] = Some(depth_arm_result_from_series(
                *arm,
                k,
                &plain_nlls,
                &series,
                n_positions,
                events,
            )?);
        }
        let last = results[0].take().expect("KeepLast row built");
        let first = results[1].take().expect("KeepFirst row built");
        let ratio = (last.overall_mean_dnll != 0.0)
            .then(|| first.overall_mean_dnll / last.overall_mean_dnll);
        pairs.push(DepthPairResult {
            kept: k,
            last,
            first,
            ratio_first_over_last: ratio,
        });
    }

    // 5. The derived paper pairing: first(m+1)/last(m) off the same rows.
    let mut paper_pairs = Vec::new();
    for m in 1..fa_slots.len().saturating_sub(1) {
        let (f, l) = (m + 1, m);
        let first = pairs.iter().find(|p| p.kept == f);
        let last = pairs.iter().find(|p| p.kept == l);
        let ratio = match (first, last) {
            (Some(f), Some(l)) if l.last.overall_mean_dnll != 0.0 => {
                Some(f.first.overall_mean_dnll / l.last.overall_mean_dnll)
            }
            _ => None,
        };
        paper_pairs.push((m, ratio));
    }

    // 6. Controls. Liveness: at k = 1 at least one arm moves off exact
    //    zero. Determinism: the anchor posture re-run bit-identical.
    let k1 = pairs.iter().find(|p| p.kept == kept[0]);
    let liveness_ok = k1
        .is_some_and(|p| p.first.overall_mean_dnll > 0.0 || p.last.overall_mean_dnll > 0.0)
        || kept[0] != 1; // a sweep without k=1 cannot run the canary — the caller's set governs
    let (det_series, _) = {
        let map = depth_read_map(DepthArm::KeepLast, kept[0], &fa_slots, n_layers)?;
        depth_pass(body, config, rope_freq, tokens, n_positions, Some(map))?
    };
    let determinism_ok = anchor_series
        .map(|first| series_bits_equal(&first, &det_series))
        .unwrap_or(false);

    Ok(DepthSweepReport {
        n_positions,
        fa_slots,
        kept_counts: kept,
        plain_mean_nll: plain_mean,
        pairs,
        paper_pairs,
        selfmap_exact,
        null_exact,
        engagement_ok: engagement,
        liveness_ok,
        determinism_ok,
    })
}

/// The canonical KVREAD3 payload — fixed-precision text, deterministic
/// order (header, control lines, arm rows kept-ascending in ALL order,
/// equal-budget ratios, the derived paper pairing, the control verdicts).
/// The BLAKE3 pin is taken over these bytes; a re-run over the same
/// checkpoint + corpus + window must reproduce them byte-for-byte.
#[must_use]
pub fn depth_canonical_payload(r: &DepthSweepReport) -> String {
    let mut s = String::with_capacity(2048);
    let band_edge = |b: usize| b * r.n_positions / N_BANDS;
    s.push_str(&format!(
        "{} n={} fa={} kept={} bands={} band_edges={} plain_nll={:.9}\n",
        KVREAD3_MAGIC,
        r.n_positions,
        r.fa_slots
            .iter()
            .map(|x| x.to_string())
            .collect::<Vec<_>>()
            .join(":"),
        r.kept_counts
            .iter()
            .map(|x| x.to_string())
            .collect::<Vec<_>>()
            .join(","),
        N_BANDS,
        (0..N_BANDS)
            .map(band_edge)
            .map(|e| e.to_string())
            .collect::<Vec<_>>()
            .join(":"),
        r.plain_mean_nll,
    ));
    s.push_str(&format!(
        "control selfmap={} null={}\n",
        if r.selfmap_exact { "EXACT" } else { "FAIL" },
        if r.null_exact { "EXACT" } else { "FAIL" },
    ));
    for pair in &r.pairs {
        for res in [&pair.last, &pair.first] {
            s.push_str(&format!(
                "arm {} kept={} overall={:.9} bands={:.9}:{:.9}:{:.9}:{:.9} events={}\n",
                res.arm.name(),
                res.kept,
                res.overall_mean_dnll,
                res.per_band_mean_dnll[0],
                res.per_band_mean_dnll[1],
                res.per_band_mean_dnll[2],
                res.per_band_mean_dnll[3],
                res.events,
            ));
        }
        s.push_str(&format!(
            "ratio kept={} first_over_last={}\n",
            pair.kept,
            match pair.ratio_first_over_last {
                Some(v) => format!("{v:.9}"),
                None => "NA".to_string(),
            },
        ));
    }
    for (m, ratio) in &r.paper_pairs {
        s.push_str(&format!(
            "paper_pair m={m} first={} last={m} ratio={}\n",
            m + 1,
            match ratio {
                Some(v) => format!("{v:.9}"),
                None => "NA".to_string(),
            },
        ));
    }
    s.push_str(&format!(
        "controls liveness={} engagement={} determinism={}\n",
        if r.liveness_ok { "PASS" } else { "FAIL" },
        if r.engagement_ok { "PASS" } else { "FAIL" },
        if r.determinism_ok { "PASS" } else { "FAIL" },
    ));
    s
}

/// The BLAKE3 pin over the canonical KVREAD3 payload.
#[must_use]
pub fn depth_report_digest(r: &DepthSweepReport) -> [u8; 32] {
    *blake3::hash(depth_canonical_payload(r).as_bytes()).as_bytes()
}

// ── T4 — the KV-write lesion battery ──────────────────────────────
//
// Zero / mean-replace ONE full-attention layer's K/V contribution
// (the cache-policy class; the fleet refinement of the paper's
// whole-contribution residual lesion): the layer's computed rows are
// replaced by the null rows BEFORE the store — its own attention reads
// null rows (the zero arm's uniform softmax over zero keys × zero
// values outputs exactly zero; the residual MECHANISM stays intact) and
// no downstream step ever reads an informative row from that level.
// The mean arm writes the held-out calibration mean row (T2's
// `mean_replace` convention — post-norm post-RoPE space).
//
// Controls, in refusal order:
// 1. **Null control** — the hook armed with an EMPTY lesion set must
//    reproduce plain BIT-identically (the dispatch is a no-op when
//    idle; the substitution self-map already proved the arithmetic).
// 2. **Read-back** — every lesioned layer's cache must hold the null
//    bytes at pass end (the RIGHT layer was lesioned, and the forward
//    never re-clobbers it), and a non-lesioned FA layer's rows must
//    NOT be null (the write path is alive elsewhere).
// 3. **Engagement census** — every lesioned pass counts exactly
//    `lesions × window` lesion steps.
// 4. **Positive control** (the issue's, translated per its scope note:
//    the sweep covers FA layers only — the earliest FA layer is the
//    KV-carrying "layer 1" analogue on this hybrid) — the EARLIEST FA
//    layer must rank costliest in the zero arm (everything builds on
//    it). A violation indicts the instrument (or the checkpoint's
//    structure is extraordinary — the falsifier law governs: refuse,
//    then re-register with the named alternative before any re-run).
// 5. **Liveness** — the max zero-arm cost must move off exact zero.
// 6. **Determinism** — the anchor arm re-run bit-identical.

/// The canonical artifact magic for the T4 lesion battery.
pub const KVREAD4_MAGIC: &str = "kvread4";

/// The census-side KV-write lesion plan. One entry per lesioned layer
/// (the sweep arms exactly one layer per pass; the plan shape is a list
/// so a multi-layer posture stays expressible without a re-hook).
pub struct WriteLesionState {
    /// One entry per lesioned layer.
    pub lesions: Vec<LesionEntry>,
    /// Lesion steps executed (per-layer per-token). The engagement
    /// census: zero in a lesioned pass means the hook never fired.
    pub events: u64,
}

/// One layer's lesion: the target, the arm, and the arm's null rows
/// (the mean rows are resolved from the held-out calibration at
/// arm-build time — the hook never recomputes them).
pub struct LesionEntry {
    /// The lesioned layer index.
    pub layer: usize,
    /// `true` = exact zeros; `false` = the calibration mean row.
    pub zero: bool,
    /// The mean K row (post-norm post-RoPE space, `kvd` floats).
    pub mean_k: Vec<f32>,
    /// The mean V row (same space, `kvd` floats).
    pub mean_v: Vec<f32>,
}

/// The T4 lesion hook the dense forward calls at its ONE attention site,
/// consulted BEFORE the T3 substitution dispatch. Disarmed or no entry
/// for `layer_idx` → `false` (the incumbent runs); armed with an entry →
/// the lesioned step (the computed rows replaced by the null rows before
/// the store) and the engagement census increments.
#[allow(clippy::too_many_arguments)] // the forward seam's own shape
pub(crate) fn maybe_lesioned_attention_layer(
    x: &mut [f32],
    layer: &crate::deltanet::weights::DeltaNetLayerWeights,
    layers: &mut [crate::transformer::KVCache],
    pos: usize,
    config: &Config,
    rope_freq: &RopeFreqTable,
    scratch: &mut crate::deltanet::forward::AttentionLayerScratch,
    state: Option<&mut WriteLesionState>,
    layer_idx: usize,
) -> bool {
    let Some(st) = state else { return false };
    let Some(entry) = st.lesions.iter().find(|e| e.layer == layer_idx) else {
        return false;
    };
    if entry.layer >= layers.len() {
        panic!(
            "lesion plan targets layer {} out of range ({})",
            entry.layer,
            layers.len()
        );
    }
    crate::deltanet::forward::forward_attention_layer_lesioned(
        x,
        layer,
        &mut layers[layer_idx],
        pos,
        config,
        rope_freq,
        scratch,
        entry.zero,
        &entry.mean_k,
        &entry.mean_v,
    );
    st.events += 1;
    true
}

/// One lesion arm's folded result.
#[derive(Debug, Clone, PartialEq)]
pub struct LesionArmResult {
    /// The lesioned layer index.
    pub layer: usize,
    /// `true` = zero arm, `false` = mean arm.
    pub zero: bool,
    /// Mean signed ΔNLL over ALL scored positions (lesion − plain;
    /// positive = damage).
    pub overall_mean_dnll: f64,
    /// Mean signed ΔNLL per query-position band (fixed quartiles).
    pub per_band_mean_dnll: [f64; N_BANDS],
    /// Lesion steps executed (the engagement census).
    pub events: u64,
    /// The lesioned layer's cache held the null bytes at pass end AND a
    /// non-lesioned FA layer's rows were NOT null (the read-back pair).
    pub readback_ok: bool,
}

/// The T4 report: the lesion grid, the controls, the calibration
/// provenance — the KVREAD4 payload's content.
#[derive(Debug, Clone, PartialEq)]
pub struct LesionSweepReport {
    pub n_positions: usize,
    /// The full-attention layer indices, ascending.
    pub fa_slots: Vec<usize>,
    pub plain_mean_nll: f64,
    /// `2 × fa_slots.len()` rows, layer-ascending, arms in
    /// `[true /*zero*/, false /*mean*/]` order per layer.
    pub arms: Vec<LesionArmResult>,
    /// The identity posture (hook armed, empty lesion set) reproduced
    /// plain bit-identically.
    pub null_exact: bool,
    /// Every lesioned pass counted exactly `window` lesion steps (one
    /// layer per pass) and its read-back pair held.
    pub engagement_ok: bool,
    pub readback_ok: bool,
    /// The earliest FA layer ranked costliest in the zero arm (the
    /// issue's positive control, translated per its scope note).
    pub positive_control_ok: bool,
    /// The max zero-arm cost moved off exact zero.
    pub liveness_ok: bool,
    /// The anchor arm re-run reproduced its series bit-identically.
    pub determinism_ok: bool,
    pub calibration: CalibrationMean,
    pub cal_offset: usize,
}

/// One teacher-forced pass in the census posture with the optional
/// lesion plan armed. Returns the per-token NLLs, the engagement
/// census, and the read-back pair verdict (vacuously `true` when
/// disarmed).
#[allow(clippy::too_many_arguments)] // the forward seam's own shape
fn lesion_pass(
    body: &ReadCensusBody<'_>,
    config: &Config,
    rope_freq: &RopeFreqTable,
    tokens: &[usize],
    n_positions: usize,
    lesions: Option<Vec<LesionEntry>>,
    fa_slots: &[usize],
    kvd: usize,
) -> Result<(Vec<f64>, u64, bool), String> {
    if tokens.len() < n_positions + 1 {
        return Err(format!(
            "pass needs {} tokens, got {}",
            n_positions + 1,
            tokens.len()
        ));
    }
    let layer_types = body.layer_types().to_vec();
    let mut pass_config = config.clone();
    pass_config.block_size = n_positions;
    let mut cache = HybridCache::with_layer_types_bounded(&pass_config, &layer_types, n_positions);
    if let Some(lesions) = &lesions {
        for e in lesions {
            if layer_types[e.layer] != DeltaNetLayerType::Attention {
                return Err(format!(
                    "lesion target {} is not a full-attention layer",
                    e.layer
                ));
            }
            if e.mean_k.len() != kvd || e.mean_v.len() != kvd {
                return Err(format!(
                    "lesion mean rows {} / {} != kv_dim {kvd}",
                    e.mean_k.len(),
                    e.mean_v.len()
                ));
            }
        }
    }
    let mut scratch = HybridForwardScratch::new(&pass_config);
    if let Some(lesions) = lesions {
        scratch.write_lesion = Some(WriteLesionState { lesions, events: 0 });
    }
    let mut logits = vec![0.0f32; pass_config.vocab_size];
    let mut golden = GoldenNllScratch::with_vocab(pass_config.vocab_size);
    let mut nlls = Vec::with_capacity(n_positions);
    for pos in 0..n_positions {
        let out = body.forward_step(
            &mut logits,
            &mut cache,
            tokens[pos],
            pos,
            &pass_config,
            &mut scratch,
            rope_freq,
        );
        nlls.push(golden.read_target(out, tokens[pos + 1]).nll);
    }
    let mut events = 0u64;
    let mut readback = true;
    if let Some(st) = &scratch.write_lesion
        && !st.lesions.is_empty()
    {
        // Read-back pair: every lesioned layer's LAST cache row must hold
        // its null bytes, and the FIRST non-lesioned FA layer's last row
        // must NOT be null (the write path is alive elsewhere; trained
        // K/V rows are never all-zero — the zero-row check is sound
        // there).
        let last = (n_positions - 1) * kvd;
        for e in &st.lesions {
            let l = &cache.kv_cache.layers[e.layer];
            if e.zero {
                readback &= l.key[last..last + kvd].iter().all(|&x| x.to_bits() == 0)
                    && l.value[last..last + kvd].iter().all(|&x| x.to_bits() == 0);
            } else {
                readback &= l.key[last..last + kvd] == e.mean_k[..]
                    && l.value[last..last + kvd] == e.mean_v[..];
            }
        }
        if let Some(&untouched) = fa_slots
            .iter()
            .find(|&&s| !st.lesions.iter().any(|e| e.layer == s))
        {
            let l = &cache.kv_cache.layers[untouched];
            let not_null = !l.key[last..last + kvd].iter().all(|&x| x.to_bits() == 0);
            readback &= not_null;
        }
    }
    if let Some(st) = scratch.write_lesion.take() {
        events = st.events;
    }
    Ok((nlls, events, readback))
}

/// Run the T4 lesion battery: the plain pass, the identity control, the
/// calibration slice (T2's extraction), every (FA layer × zero/mean)
/// posture, and the controls. Mechanical shape faults are `Err`; CONTROL
/// verdicts ride the report (the caller refuses with the numbers in
/// hand — the identity-gate convention). The `twt_skip_amputation` delta
/// arm is the parked follow-up (its own posture machinery; the lesion
/// battery is self-contained).
pub fn run_lesion_sweep(
    body: &ReadCensusBody<'_>,
    config: &Config,
    rope_freq: &RopeFreqTable,
    tokens: &[usize],
    n_positions: usize,
    cal_offset: usize,
    cal_rows: usize,
) -> Result<LesionSweepReport, String> {
    let layer_types = body.layer_types().to_vec();
    let fa_slots = fa_layers(&layer_types);
    if fa_slots.is_empty() {
        return Err("no full-attention layers — nothing to lesion".to_string());
    }
    let kvd = kv_dim(config);
    if n_positions == 0 {
        return Err("census window 0".to_string());
    }
    if tokens.len() < n_positions + 1 {
        return Err(format!(
            "scored window needs {} tokens, corpus encodes {}",
            n_positions + 1,
            tokens.len()
        ));
    }
    if cal_rows == 0 {
        return Err("calibration slice 0 rows".to_string());
    }
    if cal_offset < n_positions + 1 {
        return Err(format!(
            "calibration offset {cal_offset} overlaps the scored window \
             (must be >= {}) — held-out means positionally disjoint",
            n_positions + 1
        ));
    }
    if tokens.len() < cal_offset + cal_rows {
        return Err(format!(
            "calibration slice [{cal_offset}, {}) exceeds corpus {}",
            cal_offset + cal_rows,
            tokens.len()
        ));
    }

    // 1. The sweep's plain pass.
    let (plain_nlls, _, _) = lesion_pass(
        body,
        config,
        rope_freq,
        tokens,
        n_positions,
        None,
        &fa_slots,
        kvd,
    )?;
    let plain_mean = plain_nlls.iter().sum::<f64>() / n_positions as f64;

    // 2. The identity control: the hook armed with an EMPTY lesion set.
    let (null_nlls, _, _) = lesion_pass(
        body,
        config,
        rope_freq,
        tokens,
        n_positions,
        Some(Vec::new()),
        &fa_slots,
        kvd,
    )?;
    let null_exact = series_bits_equal(&plain_nlls, &null_nlls);

    // 3. The held-out calibration (T2's extraction path) — the mean arm's
    //    null rows.
    let cal_tokens = &tokens[cal_offset..cal_offset + cal_rows];
    let (cache, _) = {
        let mut cal_config = config.clone();
        cal_config.block_size = cal_rows;
        let mut c = HybridCache::with_layer_types_bounded(&cal_config, &layer_types, cal_rows);
        let mut scratch = HybridForwardScratch::new(&cal_config);
        let mut logits = vec![0.0f32; cal_config.vocab_size];
        for (pos, &tok) in cal_tokens.iter().enumerate() {
            let _out = body.forward_step(
                &mut logits,
                &mut c,
                tok,
                pos,
                &cal_config,
                &mut scratch,
                rope_freq,
            );
        }
        (c, ())
    };
    let cal_capture = SinkAuditKVCapture::extract(
        &fa_slots,
        |slot| {
            let layer = &cache.kv_cache.layers[fa_slots[slot]];
            (layer.key.as_slice(), layer.value.as_slice())
        },
        cal_rows,
        kvd,
        config.n_kv_head,
        config.head_dim,
    );
    let calibration = calibrate_mean(&cal_capture, cal_rows, kvd)?;
    drop(cache);

    // 4. Every (FA layer × zero/mean) posture, layer-ascending, zero
    //    first. The determinism anchor (the first layer's zero arm)
    //    keeps its series for the control leg.
    let mut arms = Vec::with_capacity(fa_slots.len() * 2);
    let mut engagement = true;
    let mut readback_all = true;
    let mut anchor_series: Option<Vec<f64>> = None;
    for (slot_idx, &layer) in fa_slots.iter().enumerate() {
        for zero in [true, false] {
            let mk = calibration.rows_k[slot_idx].clone();
            let mv = calibration.rows_v[slot_idx].clone();
            let lesions = vec![LesionEntry {
                layer,
                zero,
                mean_k: mk,
                mean_v: mv,
            }];
            let (series, events, readback) = lesion_pass(
                body,
                config,
                rope_freq,
                tokens,
                n_positions,
                Some(lesions),
                &fa_slots,
                kvd,
            )?;
            engagement &= events == n_positions as u64;
            readback_all &= readback;
            if slot_idx == 0 && zero {
                anchor_series = Some(series.clone());
            }
            arms.push(lesion_arm_result_from_series(
                layer,
                zero,
                &plain_nlls,
                &series,
                n_positions,
                events,
                readback,
            )?);
        }
    }

    // 5. Controls. Positive control: the earliest FA layer ranks
    //    costliest in the ZERO arm. Liveness: the max zero-arm cost off
    //    exact zero. Determinism: the anchor re-run bit-identical.
    let zero_costs: Vec<f64> = arms
        .iter()
        .filter(|a| a.zero)
        .map(|a| a.overall_mean_dnll)
        .collect();
    let max_zero = zero_costs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let argmax_zero = zero_costs
        .iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then(ib.cmp(ia)))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let positive_control_ok = argmax_zero == 0; // fa_slots[0] = the earliest FA layer
    let liveness_ok = max_zero > 0.0;
    let (det_series, _, _) = {
        let mk = calibration.rows_k[0].clone();
        let mv = calibration.rows_v[0].clone();
        lesion_pass(
            body,
            config,
            rope_freq,
            tokens,
            n_positions,
            Some(vec![LesionEntry {
                layer: fa_slots[0],
                zero: true,
                mean_k: mk,
                mean_v: mv,
            }]),
            &fa_slots,
            kvd,
        )?
    };
    let determinism_ok = anchor_series
        .map(|first| series_bits_equal(&first, &det_series))
        .unwrap_or(false);

    Ok(LesionSweepReport {
        n_positions,
        fa_slots,
        plain_mean_nll: plain_mean,
        arms,
        null_exact,
        engagement_ok: engagement,
        readback_ok: readback_all,
        positive_control_ok,
        liveness_ok,
        determinism_ok,
        calibration,
        cal_offset,
    })
}

/// Fold one lesion arm's per-token ΔNLL series against plain into its
/// [`LesionArmResult`] (f64 ascending folds — the Issue-940 law; the band
/// math is T2's [`band_of`]).
#[allow(clippy::too_many_arguments)]
pub fn lesion_arm_result_from_series(
    layer: usize,
    zero: bool,
    plain: &[f64],
    series: &[f64],
    n_positions: usize,
    events: u64,
    readback_ok: bool,
) -> Result<LesionArmResult, String> {
    if plain.len() != series.len() || plain.len() != n_positions {
        return Err(format!(
            "series shape mismatch: plain {} arm {} window {}",
            plain.len(),
            series.len(),
            n_positions
        ));
    }
    let mut total = 0.0f64;
    let mut band_sums = [0.0f64; N_BANDS];
    let mut band_counts = [0usize; N_BANDS];
    for pos in 0..n_positions {
        let d = series[pos] - plain[pos];
        total += d;
        let band = band_of(pos, n_positions);
        band_sums[band] += d;
        band_counts[band] += 1;
    }
    let n = n_positions as f64;
    let mut per_band = [0.0f64; N_BANDS];
    for b in 0..N_BANDS {
        per_band[b] = if band_counts[b] == 0 {
            0.0
        } else {
            band_sums[b] / band_counts[b] as f64
        };
    }
    Ok(LesionArmResult {
        layer,
        zero,
        overall_mean_dnll: total / n,
        per_band_mean_dnll: per_band,
        events,
        readback_ok,
    })
}

/// The canonical KVREAD4 payload — fixed-precision text, deterministic
/// order (header, control lines, arm rows layer-ascending zero-first,
/// calibration norms per slot). The BLAKE3 pin is taken over these
/// bytes; a re-run over the same checkpoint + corpus + window must
/// reproduce them byte-for-byte.
#[must_use]
pub fn lesion_canonical_payload(r: &LesionSweepReport) -> String {
    let mut s = String::with_capacity(2048);
    let band_edge = |b: usize| b * r.n_positions / N_BANDS;
    s.push_str(&format!(
        "{} n={} fa={} bands={} band_edges={} cal_rows={} cal_offset={} plain_nll={:.9}\n",
        KVREAD4_MAGIC,
        r.n_positions,
        r.fa_slots
            .iter()
            .map(|x| x.to_string())
            .collect::<Vec<_>>()
            .join(":"),
        N_BANDS,
        (0..N_BANDS)
            .map(band_edge)
            .map(|e| e.to_string())
            .collect::<Vec<_>>()
            .join(":"),
        r.calibration.n_rows,
        r.cal_offset,
        r.plain_mean_nll,
    ));
    for arm in &r.arms {
        s.push_str(&format!(
            "arm {} layer={} overall={:.9} bands={:.9}:{:.9}:{:.9}:{:.9} events={} readback={}\n",
            if arm.zero { "zero" } else { "mean" },
            arm.layer,
            arm.overall_mean_dnll,
            arm.per_band_mean_dnll[0],
            arm.per_band_mean_dnll[1],
            arm.per_band_mean_dnll[2],
            arm.per_band_mean_dnll[3],
            arm.events,
            if arm.readback_ok { "ok" } else { "FAIL" },
        ));
    }
    s.push_str(&format!(
        "controls null={} engagement={} readback={} positive={} liveness={} determinism={}\n",
        if r.null_exact { "EXACT" } else { "FAIL" },
        if r.engagement_ok { "PASS" } else { "FAIL" },
        if r.readback_ok { "PASS" } else { "FAIL" },
        // The dense ordering prior — a DISCLOSED SHAPE row since the T4
        // amendment 1 (never a gate; the mechanical controls govern).
        if r.positive_control_ok {
            "match"
        } else {
            "INVERTED"
        },
        if r.liveness_ok { "PASS" } else { "FAIL" },
        if r.determinism_ok { "PASS" } else { "FAIL" },
    ));
    for (slot, (kn, vn)) in r.calibration.norms().iter().enumerate() {
        s.push_str(&format!("cal_norm slot={slot} k={kn:.9} v={vn:.9}\n"));
    }
    s
}

/// The BLAKE3 pin over the canonical KVREAD4 payload.
#[must_use]
pub fn lesion_report_digest(r: &LesionSweepReport) -> [u8; 32] {
    *blake3::hash(lesion_canonical_payload(r).as_bytes()).as_bytes()
}

#[cfg(all(test, feature = "kv_read_census"))]
mod tests {
    use super::*;

    const SCALE: f32 = 10.0; // the pure fn takes the scale explicitly

    fn probs(
        q: &[f32],
        keys: &[f32],
        query: usize,
        scores: &mut Vec<f32>,
        dst: &mut Vec<f64>,
    ) -> Result<(), String> {
        // kv_dim = head_dim rows (dense single-head synth).
        let hd = q.len();
        attn_prob_row_from_rows(q, keys, query, hd, 0, hd, SCALE, scores, dst)
    }

    #[test]
    fn uniform_scores_read_equal_probability_and_are_bit_deterministic() {
        let q = [1.0f32, 1.0, 1.0, 1.0];
        let mut keys = Vec::new();
        for _ in 0..3 {
            keys.extend_from_slice(&q);
        }
        let mut s1 = Vec::new();
        let mut d1 = Vec::new();
        let mut s2 = Vec::new();
        let mut d2 = Vec::new();
        probs(&q, &keys, 2, &mut s1, &mut d1).unwrap();
        probs(&q, &keys, 2, &mut s2, &mut d2).unwrap();
        assert_eq!(d1.len(), 3);
        // Determinism: two calls, identical bits.
        for (a, b) in d1.iter().zip(d2.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let sum: f64 = d1.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-12,
            "probabilities sum to 1, got {sum}"
        );
        for p in &d1 {
            assert!(
                (p - 1.0 / 3.0).abs() < 1e-12,
                "uniform scores read 1/n each, got {p}"
            );
        }
    }

    #[test]
    fn dominant_key_reads_near_one_and_the_rest_shares_the_tail() {
        let q = [1.0f32];
        let mut keys = vec![1.0f32, 0.0, 0.0]; // key0 aligned; keys 1-2 orthogonal
        let mut s = Vec::new();
        let mut d = Vec::new();
        probs(&q, &keys, 2, &mut s, &mut d).unwrap();
        keys.clear();
        // scores = (s·1, 0, 0) with s = 10 → p0 = 1/(1 + 2e^-10).
        let expect = 1.0 / (1.0 + 2.0 * (-10.0f64).exp());
        assert!((d[0] - expect).abs() < 1e-12, "p0 {} vs {expect}", d[0]);
        assert!(d[0] > 0.999, "dominant key reads > 0.999, got {}", d[0]);
    }

    #[test]
    fn torn_capture_shapes_refuse_loud() {
        let q = [1.0f32];
        let mut s = Vec::new();
        let mut d = Vec::new();
        // Query beyond the rows.
        let keys = vec![1.0f32, 0.0]; // 2 positions
        assert!(probs(&q, &keys, 2, &mut s, &mut d).is_err());
        // q width mismatch.
        let keys = vec![1.0f32];
        assert!(attn_prob_row_from_rows(&q, &keys, 0, 4, 0, 1, SCALE, &mut s, &mut d).is_err());
        // NaN scores refuse as zero mass (never a silent NaN row).
        let q_nan = [f32::NAN];
        let keys = vec![1.0f32];
        assert!(probs(&q_nan, &keys, 0, &mut s, &mut d).is_err());
    }

    #[test]
    fn identity_gate_judges_the_mean_and_refuses_mismatched_series() {
        let plain = vec![1.0f64, 2.0, 3.0, 4.0];
        // Identical series: exact pass, zero deltas.
        let r = identity_gate(&plain, &plain, IDENTITY_TOLERANCE).unwrap();
        assert!(r.passed);
        assert_eq!(r.mean_abs_delta, 0.0);
        assert_eq!(r.max_abs_delta, 0.0);
        assert_eq!(r.scored, 4);
        // Tiny noise under the bar: pass, max disclosed.
        let census: Vec<f64> = plain.iter().map(|v| v + 1e-5).collect();
        let r = identity_gate(&plain, &census, IDENTITY_TOLERANCE).unwrap();
        assert!(r.passed, "1e-5 noise passes the 1e-4 bar");
        assert!((r.max_abs_delta - 1e-5).abs() < 1e-15);
        // Noise over the bar: FAIL — the verdict, not an error.
        let census: Vec<f64> = plain.iter().map(|v| v + 1e-3).collect();
        let r = identity_gate(&plain, &census, IDENTITY_TOLERANCE).unwrap();
        assert!(!r.passed);
        // Structural refusals.
        assert!(identity_gate(&plain, &plain[..3], IDENTITY_TOLERANCE).is_err());
        assert!(identity_gate(&[], &[], IDENTITY_TOLERANCE).is_err());
    }

    fn synth_report() -> ReadCensusReport {
        ReadCensusReport {
            n_positions: 8,
            attn_layers: vec![2, 6],
            n_head: 4,
            n_kv_head: 2,
            head_dim: 16,
            kv_dim: 32,
            identity: IdentityReport {
                scored: 8,
                plain_mean_nll: 3.25,
                census_mean_nll: 3.25,
                mean_abs_delta: 0.0,
                max_abs_delta: 0.0,
                tolerance: IDENTITY_TOLERANCE,
                passed: true,
            },
            per_layer: vec![
                LayerNormRow {
                    layer: 2,
                    k_l2_mean: 4.5,
                    v_l2_mean: 3.5,
                },
                LayerNormRow {
                    layer: 6,
                    k_l2_mean: 5.5,
                    v_l2_mean: 4.5,
                },
            ],
        }
    }

    #[test]
    fn canonical_payload_and_digest_are_deterministic() {
        let a = canonical_payload(&synth_report());
        let b = canonical_payload(&synth_report());
        assert_eq!(a, b, "same report -> same bytes");
        assert!(a.starts_with("kvread1 "));
        assert_eq!(
            report_digest(&synth_report()),
            report_digest(&synth_report())
        );
        // A changed identity flips the payload (the pin is not vacuous).
        let mut c = synth_report();
        c.identity.passed = false;
        assert_ne!(a, canonical_payload(&c));
    }

    #[test]
    fn summarize_computes_layer_norms_with_known_answer() {
        // n=2 positions, kv_dim=4; K rows all 1.0 → every row L2 = 2.0
        // (sqrt(4·1)); V rows all 2.0 → every row L2 = 4.0.
        let kv = SinkAuditKVCapture {
            key_rows: vec![vec![1.0f32; 8]],
            value_rows: vec![vec![2.0f32; 8]],
            attn_layers: vec![5],
            n_positions: 2,
            kv_dim: 4,
            n_kv_head: 1,
            head_dim: 4,
        };
        let read = ReadCensus {
            kv,
            q: None,
            attn_layers: vec![5],
            n_positions: 2,
            n_head: 1,
            n_kv_head: 1,
            head_dim: 4,
            kv_dim: 4,
        };
        let identity = identity_gate(&[1.0, 2.0], &[1.0, 2.0], IDENTITY_TOLERANCE).unwrap();
        let report = summarize(&read, &identity).unwrap();
        assert_eq!(report.per_layer.len(), 1);
        let row = &report.per_layer[0];
        assert_eq!(row.layer, 5);
        assert!((row.k_l2_mean - 2.0).abs() < 1e-12, "k {}", row.k_l2_mean);
        assert!((row.v_l2_mean - 4.0).abs() < 1e-12, "v {}", row.v_l2_mean);
        assert_eq!(report.attn_layers, vec![5]);
        assert!(report.identity.passed);
    }

    #[test]
    fn summarize_refuses_torn_capture_rows() {
        // A ReadCensus whose K rows are short must refuse loud.
        let kv = SinkAuditKVCapture {
            key_rows: vec![vec![0.0f32; 4]], // torn: want n*kv_dim
            value_rows: vec![vec![0.0f32; 4]],
            attn_layers: vec![3],
            n_positions: 2,
            kv_dim: 4,
            n_kv_head: 1,
            head_dim: 4,
        };
        let read = ReadCensus {
            kv,
            q: None,
            attn_layers: vec![3],
            n_positions: 2,
            n_head: 1,
            n_kv_head: 1,
            head_dim: 4,
            kv_dim: 4,
        };
        let identity = identity_gate(&[1.0, 2.0], &[1.0, 2.0], IDENTITY_TOLERANCE).unwrap();
        let err = summarize(&read, &identity).unwrap_err();
        assert!(err.contains("torn capture"), "got {err}");
    }

    // ── T2 gates ───────────────────────────────────────────────

    #[test]
    fn corruption_schedule_fires_one_row_per_step_and_guards_reach_zero() {
        assert_eq!(corruption_target(0, 16), None);
        assert_eq!(corruption_target(15, 16), None);
        assert_eq!(corruption_target(16, 16), Some(0));
        assert_eq!(corruption_target(17, 16), Some(1));
        // The null posture: a reach at/over the window never fires.
        assert_eq!(corruption_target(511, 512), None);
        assert_eq!(corruption_target(511, 1024), None);
        // reach == 0 is refused at sweep entry and the schedule is a
        // no-op rather than a current-row destroyer.
        assert_eq!(corruption_target(7, 0), None);
    }

    #[test]
    fn band_of_is_fixed_quartiles_by_integer_math() {
        let n = 512;
        assert_eq!(band_of(0, n), 0);
        assert_eq!(band_of(127, n), 0);
        assert_eq!(band_of(128, n), 1);
        assert_eq!(band_of(383, n), 2);
        assert_eq!(band_of(384, n), 3);
        assert_eq!(band_of(511, n), 3);
        // Non-divisible windows clamp into the last band.
        assert_eq!(band_of(9, 10), 3);
    }

    #[test]
    fn write_replacement_row_zeros_copies_and_refuses_torn_shapes() {
        let kvd = 4;
        let mut rows = vec![1.0f32; 3 * kvd];
        write_replacement_row(&mut rows, 1, kvd, None).unwrap();
        assert!(rows[4..8].iter().all(|&x| x.to_bits() == 0.0f32.to_bits()));
        assert_eq!(rows[0], 1.0); // neighbours untouched
        let mean = [2.5f32, -1.0, 0.0, 7.0];
        write_replacement_row(&mut rows, 2, kvd, Some(&mean)).unwrap();
        assert_eq!(&rows[8..12], &mean);
        assert!(write_replacement_row(&mut rows, 9, kvd, None).is_err());
        assert!(write_replacement_row(&mut rows, 0, kvd, Some(&[1.0])).is_err());
    }

    #[test]
    fn calibrate_mean_folds_f64_refuses_degenerate_slices() {
        let kvd = 2;
        let n = 3;
        // K rows: [0,1], [2,3], [4,5] → mean [2,3]; V rows: all ones →
        // mean [1,1].
        let mut krows = Vec::new();
        for p in 0..n {
            krows.extend_from_slice(&[(2 * p) as f32, (2 * p + 1) as f32]);
        }
        let vrows = vec![1.0f32; n * kvd];
        let kv = SinkAuditKVCapture {
            key_rows: vec![krows],
            value_rows: vec![vrows],
            attn_layers: vec![3],
            n_positions: n,
            kv_dim: kvd,
            n_kv_head: 1,
            head_dim: 2,
        };
        let cal = calibrate_mean(&kv, n, kvd).unwrap();
        assert_eq!(cal.rows_k[0], vec![2.0f32, 3.0]);
        assert_eq!(cal.rows_v[0], vec![1.0f32, 1.0]);
        // Degenerate: zero rows refuse.
        let zero = SinkAuditKVCapture {
            key_rows: vec![vec![0.0f32; n * kvd]],
            value_rows: vec![vec![0.0f32; n * kvd]],
            attn_layers: vec![3],
            n_positions: n,
            kv_dim: kvd,
            n_kv_head: 1,
            head_dim: 2,
        };
        let err = calibrate_mean(&zero, n, kvd).unwrap_err();
        assert!(err.contains("degenerate"), "got {err}");
        // Torn capture refuses.
        let torn = SinkAuditKVCapture {
            key_rows: vec![vec![0.0f32; 2]],
            value_rows: vec![vec![0.0f32; n * kvd]],
            attn_layers: vec![3],
            n_positions: n,
            kv_dim: kvd,
            n_kv_head: 1,
            head_dim: 2,
        };
        assert!(calibrate_mean(&torn, n, kvd).is_err());
    }

    fn synth_arm(arm: ReachArm, reach: usize, overall: f64, bands: [f64; N_BANDS]) -> ArmResult {
        ArmResult {
            arm,
            reach,
            overall_mean_dnll: overall,
            per_band_mean_dnll: bands,
        }
    }

    #[test]
    fn ordering_verdict_agrees_on_matching_ranks_and_reports_band_flips() {
        let reaches = [16usize, 64, 256, 1024];
        let mut arms = Vec::new();
        for &r in &reaches {
            let v = 1.0 / r as f64; // strictly decreasing in reach
            arms.push(synth_arm(ReachArm::MaskZero, r, v, [v; N_BANDS]));
            arms.push(synth_arm(ReachArm::MeanReplace, r, v * 0.5, [v; N_BANDS]));
        }
        let v = ordering_verdict(&reaches, &arms);
        assert!(v.agreed);
        assert_eq!(v.mask_rank, vec![16, 64, 256, 1024]);
        assert_eq!(v.mean_rank, v.mask_rank);
        assert!(v.band_flips.is_empty());

        // One overall flip in the mean arm → refused (not agreed).
        let mut arms2 = arms.clone();
        for a in arms2.iter_mut() {
            if a.arm == ReachArm::MeanReplace && a.reach == 16 {
                a.overall_mean_dnll = 0.0; // drops below every other reach
            }
        }
        let v2 = ordering_verdict(&reaches, &arms2);
        assert!(!v2.agreed);
        assert_eq!(v2.mask_rank, vec![16, 64, 256, 1024]);
        assert_eq!(v2.mean_rank.first(), Some(&64));

        // Per-band flips disclose without refusing the overall.
        let mut arms3 = arms.clone();
        for a in arms3.iter_mut() {
            if a.arm == ReachArm::MeanReplace && a.reach == 16 {
                a.per_band_mean_dnll[0] = 0.0; // band-0 only flip
            }
        }
        let v3 = ordering_verdict(&reaches, &arms3);
        assert!(v3.agreed);
        assert_eq!(v3.band_flips.len(), 1);
        assert_eq!(v3.band_flips[0].0, 0);
    }

    #[test]
    fn rank_desc_by_is_deterministic_with_ascending_ties() {
        let keys = [10usize, 20, 30];
        assert_eq!(rank_desc_by(&[1.0, 3.0, 2.0], &keys), vec![20, 30, 10]);
        // Ties: equal values rank lower-key first.
        assert_eq!(rank_desc_by(&[2.0, 2.0, 1.0], &keys), vec![10, 20, 30]);
    }

    #[test]
    fn arm_result_folds_signed_deltas_into_fixed_bands() {
        let n = 8;
        let plain: Vec<f64> = (0..n).map(|p| 1.0 + p as f64).collect();
        // arm = plain + 1.0 everywhere → every delta exactly 1.0.
        let series: Vec<f64> = plain.iter().map(|&x| x + 1.0).collect();
        let row = arm_result_from_series(ReachArm::MaskZero, 4, &plain, &series, n).unwrap();
        assert!((row.overall_mean_dnll - 1.0).abs() < 1e-15);
        for b in 0..N_BANDS {
            assert!((row.per_band_mean_dnll[b] - 1.0).abs() < 1e-15);
        }
        // Shape mismatch refuses.
        assert!(arm_result_from_series(ReachArm::MaskZero, 4, &plain, &series[..4], n).is_err());
    }

    #[test]
    fn reach_payload_is_deterministic_and_names_its_controls() {
        let reaches = [16usize, 64];
        let mut arms = Vec::new();
        for &r in &reaches {
            let v = 1.0 / r as f64;
            arms.push(synth_arm(ReachArm::MaskZero, r, v, [v; N_BANDS]));
            arms.push(synth_arm(ReachArm::MeanReplace, r, v * 0.5, [v; N_BANDS]));
        }
        let report = ReachSweepReport {
            n_positions: 64,
            reaches: reaches.to_vec(),
            plain_mean_nll: 4.25,
            ordering: ordering_verdict(&reaches, &arms),
            null_control_exact: true,
            null_control_checked: true,
            liveness_ok: true,
            readback_ok: true,
            determinism_ok: true,
            calibration: CalibrationMean {
                rows_k: vec![vec![1.0f32, 2.0]],
                rows_v: vec![vec![0.5f32, 0.25]],
                n_rows: 32,
            },
            cal_offset: 65,
            arms,
        };
        let p1 = reach_canonical_payload(&report);
        let p2 = reach_canonical_payload(&report);
        assert_eq!(p1, p2);
        assert!(p1.starts_with(KVREAD2_MAGIC));
        assert!(p1.contains("ordering agreed=true"));
        assert!(p1.contains("controls null=EXACT liveness=PASS readback=PASS determinism=PASS"));
        let d1 = reach_report_digest(&report);
        let d2 = reach_report_digest(&report);
        assert_eq!(d1, d2);
    }

    #[test]
    fn series_bits_equal_is_bit_strict_not_tolerance() {
        let a = [1.0f64, 2.0];
        let b = [1.0f64, 2.0];
        // One representable ULP away (the gap AT 1.0 — 2.0 + EPSILON
        // rounds back to 2.0, which is why the carrier is 1.0).
        let c = [1.0f64, 1.0 + f64::EPSILON];
        assert!(series_bits_equal(&a, &b));
        assert!(!series_bits_equal(&a, &c));
        assert!(!series_bits_equal(&a, &[1.0]));
    }

    // ── T3 depth gates ─────────────────────────────────────────────────

    const FA6: [usize; 6] = [3, 7, 11, 15, 19, 23];

    #[test]
    fn depth_read_map_maps_dropped_levels_to_the_nearest_kept() {
        // keep-last-2: kept {19, 23}; every earlier FA level reads 19
        // (the nearest kept ABOVE it); the kept levels keep own; the
        // GDN layers stay None.
        let m = depth_read_map(DepthArm::KeepLast, 2, &FA6, 26).expect("map builds");
        assert_eq!(m.len(), 26);
        for &gdn in &[0usize, 1, 2, 4, 5, 6, 8, 9, 10, 24, 25] {
            assert_eq!(m[gdn], None, "GDN layer {gdn} must stay unmapped");
        }
        for &kept_slot in &[19usize, 23] {
            assert_eq!(m[kept_slot], None, "kept level keeps own read");
        }
        for &dropped in &[3usize, 7, 11, 15] {
            assert_eq!(m[dropped], Some(19), "dropped level reads nearest kept");
        }

        // keep-first-3: kept {3, 7, 11}; every later FA level reads 11
        // (the nearest kept BELOW it).
        let m = depth_read_map(DepthArm::KeepFirst, 3, &FA6, 26).expect("map builds");
        for &kept_slot in &[3usize, 7, 11] {
            assert_eq!(m[kept_slot], None, "kept level keeps own read");
        }
        for &dropped in &[15usize, 19, 23] {
            assert_eq!(m[dropped], Some(11), "dropped level reads nearest kept");
        }
    }

    #[test]
    fn depth_read_map_refuses_degenerate_kept_counts() {
        assert!(depth_read_map(DepthArm::KeepLast, 0, &FA6, 26).is_err());
        assert!(depth_read_map(DepthArm::KeepLast, 6, &FA6, 26).is_err());
        assert!(depth_read_map(DepthArm::KeepFirst, 7, &FA6, 26).is_err());
        assert!(depth_read_map(DepthArm::KeepLast, 1, &[], 0).is_err());
    }

    fn synth_depth_pair(kept: usize, last_overall: f64, first_overall: f64) -> DepthPairResult {
        DepthPairResult {
            kept,
            last: DepthArmResult {
                arm: DepthArm::KeepLast,
                kept,
                overall_mean_dnll: last_overall,
                per_band_mean_dnll: [last_overall; N_BANDS],
                events: 4 * 512,
            },
            first: DepthArmResult {
                arm: DepthArm::KeepFirst,
                kept,
                overall_mean_dnll: first_overall,
                per_band_mean_dnll: [first_overall; N_BANDS],
                events: 4 * 512,
            },
            ratio_first_over_last: (last_overall != 0.0).then(|| first_overall / last_overall),
        }
    }

    #[test]
    fn depth_payload_is_deterministic_names_controls_and_types_na_ratios() {
        let report = DepthSweepReport {
            n_positions: 512,
            fa_slots: FA6.to_vec(),
            kept_counts: vec![1, 2],
            plain_mean_nll: 4.25,
            pairs: vec![
                synth_depth_pair(1, 0.5, 2.5),
                synth_depth_pair(2, 0.25, 1.0),
            ],
            paper_pairs: vec![(1, Some(2.5 / 0.5)), (2, None)],
            selfmap_exact: true,
            null_exact: true,
            engagement_ok: true,
            liveness_ok: true,
            determinism_ok: true,
        };
        let p1 = depth_canonical_payload(&report);
        let p2 = depth_canonical_payload(&report);
        assert_eq!(p1, p2);
        assert!(p1.starts_with(KVREAD3_MAGIC));
        assert!(p1.contains("fa=3:7:11:15:19:23"));
        assert!(p1.contains("control selfmap=EXACT null=EXACT"));
        assert!(p1.contains("ratio kept=1 first_over_last=5.000000000"));
        // The NA ratio is typed, never a fabricated number.
        assert!(p1.contains("paper_pair m=2 first=3 last=2 ratio=NA"));
        assert!(p1.contains("controls liveness=PASS engagement=PASS determinism=PASS"));
        let d1 = depth_report_digest(&report);
        let d2 = depth_report_digest(&report);
        assert_eq!(d1, d2);

        // A control flip changes the bytes (content-sensitive).
        let mut bad = report.clone();
        bad.selfmap_exact = false;
        assert_ne!(p1, depth_canonical_payload(&bad));
    }

    #[test]
    fn depth_arm_result_folds_signed_deltas_into_fixed_bands() {
        let n = 8usize;
        let plain = vec![1.0f64; n];
        // Δ = +1 on the first half, −1 on the second half.
        let series: Vec<f64> = (0..n).map(|p| if p < 4 { 2.0 } else { 0.0 }).collect();
        let r = depth_arm_result_from_series(DepthArm::KeepLast, 2, &plain, &series, n, 16)
            .expect("folds");
        assert_eq!(r.overall_mean_dnll, 0.0);
        assert_eq!(r.per_band_mean_dnll[0], 1.0);
        assert_eq!(r.per_band_mean_dnll[1], 1.0);
        assert_eq!(r.per_band_mean_dnll[2], -1.0);
        assert_eq!(r.per_band_mean_dnll[3], -1.0);
        assert_eq!(r.events, 16);
        // Shape faults refuse.
        assert!(
            depth_arm_result_from_series(DepthArm::KeepLast, 2, &plain, &series[..4], n, 16)
                .is_err()
        );
    }

    // ── T4 lesion gates ───────────────────────────────────────────────

    fn synth_lesion_arm(layer: usize, zero: bool, overall: f64) -> LesionArmResult {
        LesionArmResult {
            layer,
            zero,
            overall_mean_dnll: overall,
            per_band_mean_dnll: [overall; N_BANDS],
            events: 512,
            readback_ok: true,
        }
    }

    #[test]
    fn lesion_arm_folds_signed_deltas_and_refuses_torn_shapes() {
        let n = 8usize;
        let plain = vec![1.0f64; n];
        let series: Vec<f64> = (0..n).map(|p| if p < 4 { 3.0 } else { 1.0 }).collect();
        let r = lesion_arm_result_from_series(3, true, &plain, &series, n, 8, true).expect("folds");
        assert_eq!(r.overall_mean_dnll, 1.0);
        assert_eq!(r.per_band_mean_dnll[0], 2.0);
        assert_eq!(r.per_band_mean_dnll[2], 0.0);
        assert!(r.readback_ok);
        assert!(lesion_arm_result_from_series(3, true, &plain, &series[..3], n, 8, true).is_err());
    }

    #[test]
    fn lesion_payload_is_deterministic_names_controls_and_positive_control_math() {
        // The positive control: the earliest FA layer must hold the zero
        // arm's argmax (ties resolve to the earliest index).
        let fa = [3usize, 7, 11];
        let mut arms = Vec::new();
        for (i, &layer) in fa.iter().enumerate() {
            arms.push(synth_lesion_arm(layer, true, 2.0 - i as f64 * 0.5));
            arms.push(synth_lesion_arm(layer, false, 1.0 - i as f64 * 0.25));
        }
        let report = LesionSweepReport {
            n_positions: 512,
            fa_slots: fa.to_vec(),
            plain_mean_nll: 4.25,
            arms,
            null_exact: true,
            engagement_ok: true,
            readback_ok: true,
            positive_control_ok: true,
            liveness_ok: true,
            determinism_ok: true,
            calibration: CalibrationMean {
                rows_k: vec![vec![1.0f32, 2.0]; 3],
                rows_v: vec![vec![0.5f32, 0.25]; 3],
                n_rows: 32,
            },
            cal_offset: 513,
        };
        let p1 = lesion_canonical_payload(&report);
        let p2 = lesion_canonical_payload(&report);
        assert_eq!(p1, p2);
        assert!(p1.starts_with(KVREAD4_MAGIC));
        assert!(p1.contains("arm zero layer=3 overall=2.000000000"));
        assert!(p1.contains("arm mean layer=7 overall=0.750000000"));
        assert!(p1.contains(
            "controls null=EXACT engagement=PASS readback=PASS positive=match liveness=PASS determinism=PASS"
        ));
        let d1 = lesion_report_digest(&report);
        let d2 = lesion_report_digest(&report);
        assert_eq!(d1, d2);

        // Content-sensitive: a shape flip changes the bytes (the
        // ordering row is a disclosed shape, never a gate).
        let mut bad = report.clone();
        bad.positive_control_ok = false;
        assert!(lesion_canonical_payload(&bad).contains("positive=INVERTED"));
        assert_ne!(p1, lesion_canonical_payload(&bad));

        // The argmax-tie rule itself: equal costs resolve to the
        // earliest FA layer.
        let zero_costs: Vec<f64> = vec![1.0, 1.0, 1.0];
        let argmax = zero_costs
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then(ib.cmp(ia)))
            .map(|(i, _)| i)
            .unwrap();
        assert_eq!(argmax, 0);
    }
}
