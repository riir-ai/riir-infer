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
//! It does not restrict reads (T2+ arms are not built here), does not
//! merge or evict anything (the plan-640 closure stands), and never
//! prices a policy — it is the capture + identity instrument the
//! restriction arms must pass through first.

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
    fn layer_types(&self) -> &[DeltaNetLayerType] {
        match self {
            ReadCensusBody::Dense(w) => &w.layer_types,
            ReadCensusBody::Ternary(w) => &w.layer_types,
        }
    }

    #[allow(clippy::too_many_arguments)] // the forward seam's own shape (the shift_census twin carries the same allow)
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
    let kvd = kv_dim(config);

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

    let report = identity_gate(&plain_nlls, &census_nlls, IDENTITY_TOLERANCE)?;
    Ok((read, report))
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
}
