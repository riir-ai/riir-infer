//! kv_depth_census — plan 640 Phase 0 T0.1: the depth-axis mergeability
//! census over FULL-ATTENTION KV pairs.
//!
//! REPORT-ONLY + OFFLINE (the sink_audit/weight_audit instrument posture):
//! per consecutive full-attention pair (the profile's `attn_layers` slot
//! order — gap-4 adjacency on a hybrid, (ℓ, ℓ+1) on a dense checkpoint),
//! per token, the angular (cosine) similarity of the pair's cached K rows
//! and cached V rows SEPARATELY, aggregated per position class
//! (sink / recent-W / middle — `katgpt_core::kv_sink_window`'s classes) and
//! per token bucket, with a fixed cosine histogram so any τ_m can be
//! derived at T0.2's pre-registration without a re-run. The BLAKE3 pin is
//! taken over the canonical payload bytes (fixed precision): the same
//! capture + window + classes must reproduce it byte-for-byte.
//!
//! NO pooling code lives behind this feature — the lane dies loud in Phase
//! 0 if the census refuses (plan 640's die-loud pre-flight). The capture
//! seam is the existing `SinkAuditKVCapture` (all full-attention layers,
//! the first `n_positions` rows, pure copies — no new forward hooks).
//! Zero serving-path cost: offline bins never link it unarmed.
//!
//! The self-copy arm rides every table: each layer's OWN rows through the
//! same read path — `cos(x, x)` folds dot and both norms in one pass, so
//! it reads 1.0 within one f64 ULP (the `sqrt(s)·sqrt(s)` round-trip);
//! the T0.2 pre-registration requires the drift ≤ 1e-12 before any pair
//! similarity is credited, and anything LARGER indicts the metric
//! itself, never the checkpoint (the katgpt-rs Bench-997 f32 confound
//! class).

use katgpt_core::kv_sink_window::SlotClass;

use crate::deltanet::sink_audit::SinkAuditKVCapture;

/// Fixed cosine histogram edges, ascending; bin `i` covers
/// `[EDGE[i], EDGE[i+1])` with the last bin saturating at 1.0 (a
/// self-copy's exact 1.0 lands there). 13 edges → 12 bins. The T0.2
/// pre-registration reads a "fraction above τ" off any edge — the census
/// never picks τ itself.
pub const COS_BIN_EDGES: [f32; 13] = [
    -1.0, -0.5, -0.1, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0001,
];

/// Number of histogram bins (= `COS_BIN_EDGES.len() - 1`).
pub const COS_BINS: usize = COS_BIN_EDGES.len() - 1;

/// The position classes the table cuts by — katgpt-core's `SlotClass`
/// verdicts, consumed verbatim (sink = kept unconditionally, window =
/// kept for now, stale = out of policy). The census's own naming in the
/// plan: sink / recent-W / middle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PositionClass {
    /// Absolute position `< n_sink` (the system prompt). Never merged.
    Sink,
    /// Inside the trailing recent window (`n_positions - window .. `).
    Recent,
    /// Between the two — the mergeable middle by the policy.
    Middle,
}

impl PositionClass {
    /// Fixed table order: Sink, Recent, Middle.
    pub const ORDER: [PositionClass; 3] = [
        PositionClass::Sink,
        PositionClass::Recent,
        PositionClass::Middle,
    ];

    /// Index into the fixed order.
    #[inline]
    pub const fn idx(self) -> usize {
        match self {
            PositionClass::Sink => 0,
            PositionClass::Recent => 1,
            PositionClass::Middle => 2,
        }
    }

    /// From katgpt-core's slot verdict (the policy's own classification —
    /// the census never re-derives it).
    #[inline]
    pub fn from_slot_class(c: SlotClass) -> PositionClass {
        match c {
            SlotClass::Sink => PositionClass::Sink,
            SlotClass::Window => PositionClass::Recent,
            SlotClass::Stale => PositionClass::Middle,
        }
    }
}

/// The census's class + bucket posture. Defaults: the Research 571 §B-8
/// shape (`n_sink` 4 / `window` 256 — `SinkWindowPolicy::default()`'s
/// numbers) and 64-token buckets.
#[derive(Clone, Copy, Debug)]
pub struct DepthCensusParams {
    /// Positions `[0, n_sink)` classify Sink.
    pub n_sink: usize,
    /// The trailing recent-window width.
    pub recent_window: usize,
    /// Token-bucket width for the per-bucket rows.
    pub bucket: usize,
}

impl Default for DepthCensusParams {
    fn default() -> Self {
        Self {
            n_sink: 4,
            recent_window: 256,
            bucket: 64,
        }
    }
}

impl DepthCensusParams {
    /// The katgpt-core policy shape this census's classes mirror (the
    /// classification source of truth is `SinkWindowPolicy` — these
    /// parameters must be built FROM it at the bin layer).
    #[inline]
    pub const fn from_policy(n_sink: usize, recent_window: usize, bucket: usize) -> Self {
        Self {
            n_sink,
            recent_window,
            bucket,
        }
    }
}

/// The class of one token position, via katgpt-core's own classifier —
/// `SinkWindowPolicy::classify` (sink-first precedence + the documented
/// unbounded-window guards), mapped onto the census's naming. The census
/// never re-derives the precedence.
#[inline]
pub fn position_class(pos: usize, n_positions: usize, p: &DepthCensusParams) -> PositionClass {
    let policy = katgpt_core::kv_sink_window::SinkWindowPolicy::new(p.n_sink, p.recent_window);
    PositionClass::from_slot_class(policy.classify(pos as u64, (n_positions - 1) as u64))
}

/// Similarity accumulator for one (pair, side, class): the token count,
/// the f64 cosine sum (sequential ascending-position fold — the
/// Issue-940 order discipline), and the fixed histogram.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClassStats {
    /// Tokens scored (zero-norm rows included, scored as cos 0.0).
    pub n: u64,
    /// Σ cos in f64, ascending position order.
    pub sum_cos: f64,
    /// The fixed 12-bin cosine histogram.
    pub hist: [u64; COS_BINS],
}

impl ClassStats {
    /// Mean cosine over the class's tokens (0.0 when empty — an empty
    /// class is a real cell in the table, never folded away).
    #[inline]
    pub fn mean_cos(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.sum_cos / self.n as f64
        }
    }

    /// Tokens at or above a histogram edge index (the T0.2 τ read: pass
    /// the edge INDEX, the census never names a τ).
    pub fn frac_at_or_above(&self, edge_idx: usize) -> f64 {
        if self.n == 0 {
            return 0.0;
        }
        let above: u64 = self.hist[edge_idx.min(COS_BINS - 1)..].iter().sum();
        above as f64 / self.n as f64
    }

    #[inline]
    fn push(&mut self, cos: f64) {
        self.n += 1;
        self.sum_cos += cos;
        self.hist[cos_bin(cos)] += 1;
    }
}

/// One (side, class) row of a pair: the whole-window aggregate plus one
/// `ClassStats` per token bucket.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SideClassRow {
    /// Whole-window aggregate over the class's tokens.
    pub stats: ClassStats,
    /// One cell per token bucket that overlaps the class (bucket `i` =
    /// positions `[i·bucket, (i+1)·bucket)`); empty classes carry an
    /// empty vec (a real shape, never padded).
    pub per_bucket: Vec<ClassStats>,
}

/// One full-attention pair: the layer indices and the K/V class rows.
#[derive(Clone, Debug)]
pub struct PairCensusRow {
    /// The lower full-attention layer index (absolute).
    pub layer_a: usize,
    /// The higher full-attention layer index (absolute; consecutive in
    /// the profile's FA slot order).
    pub layer_b: usize,
    /// K-side rows, indexed by `PositionClass::idx`.
    pub k: [SideClassRow; 3],
    /// V-side rows, indexed by `PositionClass::idx`.
    pub v: [SideClassRow; 3],
}

/// The depth census table: every full-attention pair's per-class
/// mergeability read, the self-copy drift control, and the geometry the
/// read was taken at.
#[derive(Clone, Debug)]
pub struct DepthCensusTable {
    /// `qwen35.full_attention_interval` from the checkpoint header
    /// (`None` on a dense checkpoint — true (ℓ, ℓ+1) adjacency). The
    /// plan requires the header read BEFORE any run; disclosed, never
    /// inferred.
    pub full_attention_interval: Option<u64>,
    /// The census window (tokens) every row was scored over.
    pub n_positions: usize,
    /// Packed-row geometry.
    pub kv_dim: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    /// The census posture (classes + buckets).
    pub params: DepthCensusParams,
    /// Self-copy control: max |1 − cos(x, x)| over every full-attention
    /// layer, both sides, all positions. ≤ ~1 f64 ULP (1e-15 class) when
    /// the metric is sound (one fold pass; the sqrt round-trip costs one
    /// ULP); anything larger indicts the instrument, never the
    /// checkpoint.
    pub self_copy_max_drift: f64,
    /// One row per consecutive FA pair, in profile slot order.
    pub pairs: Vec<PairCensusRow>,
}

/// Angular similarity of two rows (f64 accumulation, ascending element
/// order — the Issue-940 fold discipline; this is an offline instrument
/// and the canonical payload pins the order anyway). A near-zero norm on
/// either side scores 0.0 and is COUNTED (the `n` includes it).
#[inline]
fn row_cosine(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len(), "row length mismatch in kv depth census");
    let mut dot = 0.0f64;
    let mut sq_a = 0.0f64;
    let mut sq_b = 0.0f64;
    for i in 0..a.len() {
        let (x, y) = (a[i] as f64, b[i] as f64);
        dot += x * y;
        sq_a += x * x;
        sq_b += y * y;
    }
    let norm = sq_a.sqrt() * sq_b.sqrt();
    if norm < 1e-12 { 0.0 } else { dot / norm }
}

/// Histogram bin for a cosine value (the `[edge[i], edge[i+1])`
/// convention, last bin saturating).
#[inline]
fn cos_bin(cos: f64) -> usize {
    let v = cos as f32;
    COS_BIN_EDGES
        .partition_point(|&e| e <= v)
        .saturating_sub(1)
        .min(COS_BINS - 1)
}

/// Run the depth census over a capture. `attn_layers` must carry ≥ 2
/// entries for any pair row to exist (a single-FA-layer checkpoint is a
/// legal EMPTY-table shape — the lane refuses nothing there, it just has
/// no pairs to merge).
pub fn run_depth_census(
    kv: &SinkAuditKVCapture,
    full_attention_interval: Option<u64>,
    params: DepthCensusParams,
) -> Result<DepthCensusTable, String> {
    if params.bucket == 0 {
        return Err("bucket width 0".to_string());
    }
    let n = kv.n_positions;
    if n == 0 {
        return Err("empty census window".to_string());
    }
    let n_buckets = n.div_ceil(params.bucket);
    let kvd = kv.kv_dim;

    // The self-copy control first: every layer, both sides, every
    // position — the metric's own sanity arm (T0.2 requires ≈ 0).
    let mut self_copy_max_drift = 0.0f64;
    for slot in 0..kv.key_rows.len() {
        for pos in 0..n {
            let off = pos * kvd;
            let k_row = &kv.key_rows[slot][off..off + kvd];
            let v_row = &kv.value_rows[slot][off..off + kvd];
            let k_self = row_cosine(k_row, k_row);
            let v_self = row_cosine(v_row, v_row);
            self_copy_max_drift = self_copy_max_drift
                .max((1.0 - k_self).abs())
                .max((1.0 - v_self).abs());
        }
    }

    let mut pairs = Vec::with_capacity(kv.key_rows.len().saturating_sub(1));
    for w in kv.attn_layers.windows(2) {
        let (layer_a, layer_b) = (w[0], w[1]);
        let slot_a = kv
            .attn_layers
            .iter()
            .position(|&l| l == layer_a)
            .ok_or_else(|| format!("pair layer {layer_a} missing from capture slots"))?;
        let slot_b = slot_a + 1;
        debug_assert_eq!(kv.attn_layers[slot_b], layer_b, "slot order broken");

        let mut row = PairCensusRow {
            layer_a,
            layer_b,
            k: Default::default(),
            v: Default::default(),
        };
        // One scoring pass per side (K rows first, then V), same order.
        let score_side = |side_out: &mut [SideClassRow; 3], a: &[f32], b: &[f32]| {
            for pos in 0..n {
                let off = pos * kvd;
                let cos = row_cosine(&a[off..off + kvd], &b[off..off + kvd]);
                let class = position_class(pos, n, &params).idx();
                let bucket = pos / params.bucket;
                let cell = &mut side_out[class];
                cell.stats.push(cos);
                if cell.per_bucket.len() <= bucket {
                    cell.per_bucket.resize(n_buckets, ClassStats::default());
                }
                cell.per_bucket[bucket].push(cos);
            }
        };
        score_side(&mut row.k, &kv.key_rows[slot_a], &kv.key_rows[slot_b]);
        score_side(&mut row.v, &kv.value_rows[slot_a], &kv.value_rows[slot_b]);
        pairs.push(row);
    }

    Ok(DepthCensusTable {
        full_attention_interval,
        n_positions: n,
        kv_dim: kvd,
        n_kv_head: kv.n_kv_head,
        head_dim: kv.head_dim,
        params,
        self_copy_max_drift,
        pairs,
    })
}

/// The canonical payload — fixed-precision text, deterministic line order
/// (pairs ascending, K before V, classes in `PositionClass::ORDER` order,
/// buckets ascending). The BLAKE3 pin is taken over these bytes; a
/// re-run over the same capture + posture must reproduce them
/// byte-for-byte.
pub fn canonical_payload(t: &DepthCensusTable) -> String {
    let mut s = String::with_capacity(4096);
    s.push_str(&format!(
        "kvdepth1 interval={} n_positions={} kv_dim={} n_kv_head={} head_dim={} bucket={} n_sink={} recent_window={} self_copy_max_drift={:.12}\n",
        match t.full_attention_interval {
            Some(v) => v.to_string(),
            None => "none".to_string(),
        },
        t.n_positions,
        t.kv_dim,
        t.n_kv_head,
        t.head_dim,
        t.params.bucket,
        t.params.n_sink,
        t.params.recent_window,
        t.self_copy_max_drift,
    ));
    for p in &t.pairs {
        s.push_str(&format!("pair {} {}\n", p.layer_a, p.layer_b));
        for (side, rows) in [("K", &p.k), ("V", &p.v)] {
            for class in PositionClass::ORDER {
                let r = &rows[class.idx()];
                s.push_str(&format!(
                    " {} {} n={} mean={:.9} hist=",
                    side,
                    format!("{:?}", class).to_lowercase(),
                    r.stats.n,
                    r.stats.mean_cos()
                ));
                for (i, h) in r.stats.hist.iter().enumerate() {
                    if i > 0 {
                        s.push(':');
                    }
                    s.push_str(&h.to_string());
                }
                s.push_str(" buckets=");
                for (i, b) in r.per_bucket.iter().enumerate() {
                    if i > 0 {
                        s.push(',');
                    }
                    s.push_str(&format!("{:.9}", b.mean_cos()));
                }
                s.push('\n');
            }
        }
    }
    s
}

/// The BLAKE3 pin over the canonical payload.
pub fn table_digest(t: &DepthCensusTable) -> [u8; 32] {
    *blake3::hash(canonical_payload(t).as_bytes()).as_bytes()
}

#[cfg(all(test, feature = "kv_depth_census"))]
mod tests {
    use super::*;

    /// Deterministic row builder: `fill(layer, pos, dim)` → f32 value.
    fn make_capture(
        attn_layers: &[usize],
        n_positions: usize,
        kv_dim: usize,
        fill: impl Fn(usize, usize, usize) -> f32,
    ) -> SinkAuditKVCapture {
        let key_rows = attn_layers
            .iter()
            .map(|&layer| {
                let mut rows = Vec::with_capacity(n_positions * kv_dim);
                for pos in 0..n_positions {
                    for d in 0..kv_dim {
                        rows.push(fill(layer, pos, d));
                    }
                }
                rows
            })
            .collect::<Vec<Vec<f32>>>();
        SinkAuditKVCapture {
            key_rows: key_rows.clone(),
            value_rows: key_rows,
            attn_layers: attn_layers.to_vec(),
            n_positions,
            kv_dim,
            n_kv_head: 1,
            head_dim: kv_dim,
        }
    }

    #[test]
    fn self_copy_drift_is_within_one_f64_ulp() {
        let kv = make_capture(&[4, 8], 32, 8, |layer, pos, d| {
            ((layer * 31 + pos * 7 + d * 13) % 17) as f32 - 8.0
        });
        let t = run_depth_census(&kv, Some(4), DepthCensusParams::default()).unwrap();
        assert!(
            t.self_copy_max_drift <= 1e-12,
            "cos(x,x) is 1.0 within one ULP of the sqrt round-trip; got {}",
            t.self_copy_max_drift
        );
    }

    #[test]
    fn identical_pair_lands_every_token_in_the_top_bin() {
        let kv = make_capture(&[4, 8], 32, 8, |layer, pos, d| {
            // Same rows for both layers: the fill ignores `layer`.
            let _ = layer;
            ((pos * 7 + d * 13) % 17) as f32 - 8.0
        });
        let t = run_depth_census(&kv, None, DepthCensusParams::default()).unwrap();
        assert_eq!(t.pairs.len(), 1);
        let p = &t.pairs[0];
        assert_eq!((p.layer_a, p.layer_b), (4, 8));
        for class in PositionClass::ORDER {
            let r = &p.k[class.idx()];
            if r.stats.n > 0 {
                assert_eq!(
                    r.stats.hist[COS_BINS - 1],
                    r.stats.n,
                    "all tokens at cos 1.0"
                );
                assert!((r.stats.mean_cos() - 1.0).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn orthogonal_rows_score_exactly_zero() {
        // layer 4: alternating +1/-1; layer 8: all +1 → dot = 0 every row.
        let kv = make_capture(&[4, 8], 16, 8, |layer, _pos, d| {
            if layer == 4 {
                if d % 2 == 0 { 1.0 } else { -1.0 }
            } else {
                1.0
            }
        });
        let t = run_depth_census(&kv, None, DepthCensusParams::default()).unwrap();
        let p = &t.pairs[0];
        for class in PositionClass::ORDER {
            let r = &p.k[class.idx()];
            if r.stats.n > 0 {
                assert!((r.stats.mean_cos()).abs() < 1e-9);
                assert_eq!(
                    r.stats.hist[2], r.stats.n,
                    "bin [-0.1, 0.1) holds every token"
                );
            }
        }
    }

    #[test]
    fn class_partition_counts_every_token_once_per_side() {
        // n=16, bucket=4, sink=2, window=4: Sink 0..2, Recent 12..16,
        // Middle 2..12.
        let kv = make_capture(&[0, 1], 16, 4, |layer, pos, d| {
            ((layer * 5 + pos * 3 + d) % 11) as f32
        });
        let params = DepthCensusParams::from_policy(2, 4, 4);
        let t = run_depth_census(&kv, None, params).unwrap();
        let p = &t.pairs[0];
        let mut total_k = 0u64;
        for class in PositionClass::ORDER {
            let r = &p.k[class.idx()];
            total_k += r.stats.n;
            // Per-bucket cells sum back to the class aggregate.
            let bucket_n: u64 = r.per_bucket.iter().map(|b| b.n).sum();
            assert_eq!(bucket_n, r.stats.n, "bucket cells tile the class");
        }
        assert_eq!(total_k, 16);
        // Exact class sizes.
        assert_eq!(p.k[PositionClass::Sink.idx()].stats.n, 2);
        assert_eq!(p.k[PositionClass::Recent.idx()].stats.n, 4);
        assert_eq!(p.k[PositionClass::Middle.idx()].stats.n, 10);
        // V mirrors K by construction of the fixture.
        assert_eq!(p.v[PositionClass::Sink.idx()].stats.n, 2);
    }

    #[test]
    fn pair_adjacency_is_consecutive_fa_slots() {
        let kv = make_capture(&[2, 6, 10], 8, 4, |l, p, d| ((l + p + d) % 7) as f32 + 1.0);
        let t = run_depth_census(&kv, Some(4), DepthCensusParams::default()).unwrap();
        let got: Vec<(usize, usize)> = t.pairs.iter().map(|p| (p.layer_a, p.layer_b)).collect();
        assert_eq!(got, vec![(2, 6), (6, 10)]);
        assert_eq!(t.full_attention_interval, Some(4));
    }

    #[test]
    fn canonical_payload_and_digest_are_deterministic() {
        let kv = make_capture(&[1, 5], 24, 6, |l, p, d| {
            ((l * 3 + p + d * 2) % 13) as f32 - 6.0
        });
        let params = DepthCensusParams::from_policy(2, 8, 6);
        let t1 = run_depth_census(&kv, Some(4), params).unwrap();
        let t2 = run_depth_census(&kv, Some(4), params).unwrap();
        assert_eq!(canonical_payload(&t1), canonical_payload(&t2));
        assert_eq!(table_digest(&t1), table_digest(&t2));
        // The digest is stable across the payload text too.
        assert_eq!(
            table_digest(&t1),
            *blake3::hash(canonical_payload(&t1).as_bytes()).as_bytes()
        );
    }

    #[test]
    fn single_fa_layer_is_a_legal_empty_table() {
        let kv = make_capture(&[3], 8, 4, |l, p, d| ((l + p + d) % 5) as f32 + 1.0);
        let t = run_depth_census(&kv, None, DepthCensusParams::default()).unwrap();
        assert!(t.pairs.is_empty());
        assert!(t.self_copy_max_drift <= 1e-12);
    }

    #[test]
    fn zero_bucket_and_empty_window_refuse_loud() {
        let kv = make_capture(&[0, 1], 8, 4, |l, p, d| ((l + p + d) % 5) as f32 + 1.0);
        assert!(run_depth_census(&kv, None, DepthCensusParams::from_policy(1, 2, 0)).is_err());
        let empty = SinkAuditKVCapture {
            key_rows: vec![Vec::new()],
            value_rows: vec![Vec::new()],
            attn_layers: vec![0],
            n_positions: 0,
            kv_dim: 4,
            n_kv_head: 1,
            head_dim: 4,
        };
        assert!(run_depth_census(&empty, None, DepthCensusParams::default()).is_err());
    }

    #[test]
    fn histogram_edges_partition_the_unit_interval() {
        // Every cosine value lands in exactly one bin; the top bin holds
        // 1.0 exactly (the self-copy convention).
        let mut edges_hit = [0u64; COS_BINS];
        for b in 0..COS_BINS {
            let lo = COS_BIN_EDGES[b];
            let v = if b == COS_BINS - 1 {
                1.0f64
            } else {
                (lo as f64 + COS_BIN_EDGES[b + 1] as f64) / 2.0
            };
            let bin = cos_bin(v);
            assert_eq!(bin, b, "midpoint of bin {b} must land in bin {b}");
            edges_hit[bin] += 1;
        }
        assert_eq!(edges_hit[COS_BINS - 1], 1);
    }
}
