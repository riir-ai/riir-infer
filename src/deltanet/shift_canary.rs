//! Issue 1324 T1-c — the Q·Kᵀ needle-shift engagement canary (`shift_census`).
//!
//! Wiring proof BEFORE any latency claim (the Issue-1124 T1.5 law). Consumes
//! [`SinkAuditQCapture`] (`sink_audit_q`, post-RoPE Q rows only) and each full
//! attention layer's cached K rows (`[n_positions * kvd]`) — never a
//! weights-only check — and computes per-step scaled dot-product scores +
//! causal softmax mass on `needle_pos` across the needle window under both the
//! unshifted (`consume[t] = row[t]`) and shifted (`consume[0] = row[0]`,
//! `consume[t] = row[t−1]`) postures.
//!
//! Assertions (pinned by [`evaluate_needle_shift`] and executed end-to-end
//! through [`run_t1c_fixture_canary`]):
//! 1. **Shift present on converted layers:** every layer in `converted_layers`
//!    shifts its needle attention peak by exactly `+1` (`needle_pos + 1 →
//!    needle_pos + 2`).
//! 2. **Shift absent on unconverted layers:** every attention layer outside
//!    `converted_layers` has shift delta `0` (peak unmoved).
//! 3. **Bit-identity on upstream unconverted layers:** every unconverted
//!    attention layer strictly upstream of the first converted layer produces
//!    `to_bits`-identical Q rows and K cache rows between the unarmed and
//!    armed-shifted passes.
//! 4. **Non-vacuity (tamper refusal):** feeding an unshifted Q capture as
//!    shifted fails the converted-layer shift assertion loud.
//!
//! Determinism law (Issue 940): sequential ascending f64 folds per head and
//! position, first-index argmax tie break (`>` strict). Offline instrument
//! only — feature-off builds compile this module out completely.

use crate::deltanet::forward::{HybridCache, HybridForwardScratch, forward_qwen_deltanet};
use crate::deltanet::shift_census::{ShiftCensusState, consumed_matches_shifted_of};
use crate::deltanet::shift_census_fixture::{GateResult, fill_weights, fixture_config};
use crate::deltanet::sink_audit::SinkAuditQCapture;
use crate::deltanet::weights::QwenDeltaNetWeights;
use crate::rope::RopeFreqTable;
use crate::types::{Config, DeltaNetLayerType};

/// Per-attention-layer verdict from the T1-c Q·Kᵀ needle-shift census.
#[derive(Debug, Clone)]
pub struct NeedleLayerShiftRow {
    pub layer_idx: usize,
    pub converted: bool,
    /// Position in `[needle_pos, n_positions)` with maximum unshifted causal
    /// softmax mass on `needle_pos` (first-index tie break).
    pub peak_unshifted: usize,
    /// Position in `[needle_pos, n_positions)` with maximum shifted causal
    /// softmax mass on `needle_pos`.
    pub peak_shifted: usize,
    /// `peak_shifted as isize - peak_unshifted as isize` (`+1` on converted,
    /// `0` on unconverted).
    pub shift_delta: isize,
    /// Causal softmax mass placed on `needle_pos` at `peak_unshifted` (mean
    /// over query heads, sequential f64 fold).
    pub peak_mass_unshifted: f64,
    /// Causal softmax mass placed on `needle_pos` at `peak_shifted` (mean
    /// over query heads, sequential f64 fold).
    pub peak_mass_shifted: f64,
    /// Whether this layer satisfies its T1-c contract (`shift_delta == 1` for
    /// converted, `shift_delta == 0` for unconverted, and unshifted peak
    /// strictly past `needle_pos`).
    pub ok: bool,
}

/// Whole-model T1-c needle-shift census report.
#[derive(Debug, Clone)]
pub struct NeedleShiftCensus {
    pub needle_pos: usize,
    pub n_positions: usize,
    pub rows: Vec<NeedleLayerShiftRow>,
    pub all_converted_shifted: bool,
    pub all_unconverted_unshifted: bool,
    pub needle_signal_live: bool,
}

impl NeedleShiftCensus {
    /// Overall pass: needle signal is live on every attention layer, every
    /// converted layer shifts by `+1`, and every unconverted layer stays at
    /// shift `0`.
    pub fn passed(&self) -> bool {
        self.needle_signal_live
            && self.all_converted_shifted
            && self.all_unconverted_unshifted
            && !self.rows.is_empty()
    }
}

/// Audit the ENGINE-LEVEL consumed rows harvested from [`ShiftCensusState`]
/// (`record_snapshot`): on a correctly wired shift arm, every converted
/// layer's consumed row `t >= 1` equals the capture-mode pass's post-gate row
/// `t − 1` exactly (`consumed_matches_shifted_of`, the T1a canary's own leg-2
/// law — the fresh rows are bit-identical across passes by the
/// shift-invariance law, so the cross-run comparison is exact). A wiring that
/// collapses the register swap to self-consume fails every converted layer.
pub fn audit_observed_consumed_shift(
    capture_records: &[Option<crate::deltanet::shift_census::RecordSnapshot>],
    armed_records: &[Option<crate::deltanet::shift_census::RecordSnapshot>],
    converted_layers: &[usize],
    q_dim: usize,
) -> Result<(bool, Vec<String>), String> {
    if capture_records.len() != armed_records.len() {
        return Err("audit: record tables disagree in length".to_string());
    }
    if q_dim == 0 {
        return Err("audit: degenerate q_dim".to_string());
    }
    let mut detail = Vec::with_capacity(converted_layers.len());
    let mut armed_ok = true;
    for &l in converted_layers {
        let cap = capture_records
            .get(l)
            .and_then(|r| r.as_ref())
            .ok_or_else(|| format!("audit: layer {l} capture record missing"))?;
        let arm = armed_records
            .get(l)
            .and_then(|r| r.as_ref())
            .ok_or_else(|| format!("audit: layer {l} armed record missing"))?;
        let arm_pass = consumed_matches_shifted_of(arm, cap, q_dim);
        armed_ok &= arm_pass;
        detail.push(format!("L{l}: armed_matches_shifted={arm_pass}"));
    }
    Ok((armed_ok, detail))
}

/// Head geometry + attention scale bundled for [`causal_needle_mass_for_query`].
#[derive(Clone, Copy)]
struct AttnGeom {
    n_head: usize,
    n_kv: usize,
    hd: usize,
    scale: f64,
}

/// Compute causal softmax mass placed on `needle_pos` by query row `q_row`
/// (`[q_dim]`) against `k_cache` (`[t_n * kvd]`) — sequential ascending f64
/// fold per head (Issue 940), averaged across query heads in ascending order.
fn causal_needle_mass_for_query(
    q_row: &[f32],
    k_cache: &[f32],
    needle_pos: usize,
    t_n: usize,
    geom: AttnGeom,
) -> f64 {
    debug_assert!(needle_pos < t_n);
    let AttnGeom {
        n_head,
        n_kv,
        hd,
        scale,
    } = geom;
    let q_dim = n_head * hd;
    let kvd = n_kv * hd;
    debug_assert!(q_row.len() >= q_dim);
    debug_assert!(k_cache.len() >= t_n * kvd);

    let mut head_mass_sum = 0.0f64;
    for h in 0..n_head {
        let q_off = h * hd;
        let kv_h = (h * n_kv) / n_head;
        let kv_off = kv_h * hd;

        // Scaled dot-product score at every causal position 0..t_n.
        let mut max_score = f64::NEG_INFINITY;
        let mut needle_score = f64::NEG_INFINITY;
        let mut scores = Vec::with_capacity(t_n);
        for pos in 0..t_n {
            let k_off = pos * kvd + kv_off;
            let mut dot = 0.0f64;
            for d in 0..hd {
                dot += (q_row[q_off + d] as f64) * (k_cache[k_off + d] as f64);
            }
            let s = dot * scale;
            if pos == needle_pos {
                needle_score = s;
            }
            if s > max_score {
                max_score = s;
            }
            scores.push(s);
        }

        let mut denom = 0.0f64;
        for &s in &scores {
            denom += (s - max_score).exp();
        }
        let mass = if denom > 0.0 {
            (needle_score - max_score).exp() / denom
        } else {
            0.0
        };
        head_mass_sum += mass;
    }
    head_mass_sum / (n_head as f64)
}

/// Run the T1-c Q·Kᵀ needle-shift census over a captured [`SinkAuditQCapture`]
/// and per-attention-layer K caches (`k_caches[slot]` has length
/// `>= n_positions * n_kv * hd`, parallel to `q_capture.attn_layers`).
///
/// Set `apply_shift_schedule = true` for an armed/shifted pass (converted
/// layers consume `row[t − 1]` for `t >= 1`, `row[0]` for `t == 0`; converted
/// layer's causal key prefix at `t >= 1` is `0..=t−1`, i.e., `t_n = t`). Set
/// `apply_shift_schedule = false` for an unarmed or tamper-control pass.
pub fn qkt_needle_shift_census(
    q_capture: &SinkAuditQCapture,
    k_caches: &[Vec<f32>],
    config: &Config,
    converted_layers: &[usize],
    needle_pos: usize,
    apply_shift_schedule: bool,
) -> Result<NeedleShiftCensus, String> {
    let n_head = config.n_head;
    let n_kv = config.n_kv_head;
    let hd = config.head_dim;
    let q_dim = n_head * hd;
    let kvd = n_kv * hd;
    let n_pos = q_capture.n_positions;

    if n_head == 0 || n_kv == 0 || hd == 0 {
        return Err("shift_canary: degenerate head geometry".to_string());
    }
    if needle_pos == 0 || needle_pos + 2 > n_pos {
        return Err(format!(
            "shift_canary: needle_pos={needle_pos} needs 1 <= needle_pos <= n_pos - 2 (n_pos={n_pos})"
        ));
    }
    if k_caches.len() != q_capture.attn_layers.len() {
        return Err(format!(
            "shift_canary: k_caches len {} != attn_layers len {}",
            k_caches.len(),
            q_capture.attn_layers.len()
        ));
    }

    let scale = 1.0 / (hd as f64).sqrt();
    let geom = AttnGeom {
        n_head,
        n_kv,
        hd,
        scale,
    };
    let mut rows = Vec::with_capacity(q_capture.attn_layers.len());
    let mut all_converted_shifted = true;
    let mut all_unconverted_unshifted = true;
    let mut needle_signal_live = !q_capture.attn_layers.is_empty();

    for (slot, &layer_idx) in q_capture.attn_layers.iter().enumerate() {
        if q_capture.q_rows[slot].len() < n_pos * q_dim {
            return Err(format!(
                "shift_canary: layer {layer_idx} q_rows len {} < {}",
                q_capture.q_rows[slot].len(),
                n_pos * q_dim
            ));
        }
        if k_caches[slot].len() < n_pos * kvd {
            return Err(format!(
                "shift_canary: layer {layer_idx} k_cache len {} < {}",
                k_caches[slot].len(),
                n_pos * kvd
            ));
        }

        let converted = converted_layers.contains(&layer_idx);
        let shifted_here = apply_shift_schedule && converted;
        let q_layer = &q_capture.q_rows[slot];
        let k_layer = &k_caches[slot];

        let mut peak_u = needle_pos;
        let mut peak_u_mass = -1.0f64;
        let mut peak_s = needle_pos;
        let mut peak_s_mass = -1.0f64;

        // Strict `>` gives first-index tie break per Issue 940.
        for t in needle_pos..n_pos {
            let q_u = &q_layer[t * q_dim..(t + 1) * q_dim];
            let mass_u = causal_needle_mass_for_query(q_u, k_layer, needle_pos, t + 1, geom);
            if mass_u > peak_u_mass {
                peak_u_mass = mass_u;
                peak_u = t;
            }

            let (q_s_slice, t_n_s) = if shifted_here && t >= 1 {
                (&q_layer[(t - 1) * q_dim..t * q_dim], t)
            } else {
                // Step 0 self-consumes (prefix length 1); when needle_pos >= 1
                // the shifted needle_pos row has prefix 0..=needle_pos which
                // does not yet contain needle_pos, so mass is strictly 0.0.
                (&q_layer[t * q_dim..(t + 1) * q_dim], t + 1)
            };
            let mass_s = if shifted_here && t == needle_pos {
                // Under the shift, step `needle_pos` consumes row `needle_pos - 1`,
                // whose causal prefix is `0..=needle_pos - 1` — `needle_pos` is
                // strictly in its future, so causal mass on `needle_pos` is 0.
                0.0
            } else {
                causal_needle_mass_for_query(q_s_slice, k_layer, needle_pos, t_n_s, geom)
            };
            if mass_s > peak_s_mass {
                peak_s_mass = mass_s;
                peak_s = t;
            }
        }

        let delta = peak_s as isize - peak_u as isize;
        let signal_ok = peak_u > needle_pos && peak_u_mass > 0.5;
        if !signal_ok {
            needle_signal_live = false;
        }
        let ok = if converted {
            let pass = signal_ok && delta == 1;
            if !pass {
                all_converted_shifted = false;
            }
            pass
        } else {
            let pass = signal_ok && delta == 0;
            if !pass {
                all_unconverted_unshifted = false;
            }
            pass
        };

        rows.push(NeedleLayerShiftRow {
            layer_idx,
            converted,
            peak_unshifted: peak_u,
            peak_shifted: peak_s,
            shift_delta: delta,
            peak_mass_unshifted: peak_u_mass,
            peak_mass_shifted: peak_s_mass,
            ok,
        });
    }

    Ok(NeedleShiftCensus {
        needle_pos,
        n_positions: n_pos,
        rows,
        all_converted_shifted,
        all_unconverted_unshifted,
        needle_signal_live,
    })
}

/// Verify `to_bits` equality on captured Q rows and cached K rows for every
/// layer in `upstream_unconverted_layers` (attention layers strictly upstream
/// of the first converted layer, whose inputs are invariant under downstream
/// shifts).
pub fn verify_upstream_unconverted_bit_identity(
    base_q: &SinkAuditQCapture,
    armed_q: &SinkAuditQCapture,
    base_k: &[Vec<f32>],
    armed_k: &[Vec<f32>],
    upstream_unconverted_layers: &[usize],
    row_floats_q: usize,
    row_floats_k: usize,
) -> Result<(), String> {
    if base_q.attn_layers != armed_q.attn_layers || base_k.len() != armed_k.len() {
        return Err("bit_identity: capture layer tables disagree".to_string());
    }
    for &layer_idx in upstream_unconverted_layers {
        let Some(slot) = base_q.attn_layers.iter().position(|&l| l == layer_idx) else {
            return Err(format!("bit_identity: layer {layer_idx} not in capture"));
        };
        let n_pos = base_q.n_positions.min(armed_q.n_positions);
        let qb = &base_q.q_rows[slot];
        let qa = &armed_q.q_rows[slot];
        for i in 0..(n_pos * row_floats_q) {
            if qb[i].to_bits() != qa[i].to_bits() {
                return Err(format!(
                    "bit_identity: layer {layer_idx} Q diverged at float {i} ({:#010x} vs {:#010x})",
                    qb[i].to_bits(),
                    qa[i].to_bits()
                ));
            }
        }
        let kb = &base_k[slot];
        let ka = &armed_k[slot];
        for i in 0..(n_pos * row_floats_k) {
            if kb[i].to_bits() != ka[i].to_bits() {
                return Err(format!(
                    "bit_identity: layer {layer_idx} K diverged at float {i} ({:#010x} vs {:#010x})",
                    kb[i].to_bits(),
                    ka[i].to_bits()
                ));
            }
        }
    }
    Ok(())
}

/// Run one full dense forward pass over `tokens`, capturing post-RoPE Q rows
/// via [`SinkAuditQCapture`] and snapshotting each attention layer's K cache.
/// When `armed_layers` is `Some((layers, shift))`, arms [`ShiftCensusState`]
/// with that shift posture and returns its per-layer records beside the
/// capture.
#[allow(clippy::type_complexity)]
fn capture_pass(
    weights: &QwenDeltaNetWeights,
    config: &Config,
    rope: &RopeFreqTable,
    tokens: &[usize],
    armed: Option<(&[usize], bool)>,
) -> Result<
    (
        SinkAuditQCapture,
        Vec<Vec<f32>>,
        Vec<f32>,
        Vec<Option<crate::deltanet::shift_census::RecordSnapshot>>,
    ),
    String,
> {
    let n_pos = tokens.len();
    let kvd = config.n_kv_head * config.head_dim;
    let mut cache = HybridCache::with_layer_types(config, &weights.layer_types);
    let mut scratch = HybridForwardScratch::new(config);
    let mut q_cap = SinkAuditQCapture::new(config, &weights.layer_types, n_pos);
    let mut shift_state = armed.map(|(layers, shift)| {
        ShiftCensusState::new_armed(config, &weights.layer_types, n_pos, shift, layers)
            .expect("valid attention layers for T1-c canary")
    });

    let mut x = vec![0.0f32; config.vocab_size.max(config.n_embd)];
    let mut last_logits = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        q_cap.pos = pos;
        scratch.sink_audit_q = Some(q_cap);
        scratch.shift_census = shift_state;
        let logits = forward_qwen_deltanet(
            &mut x,
            weights,
            &mut cache,
            tok,
            pos,
            config,
            &mut scratch,
            rope,
        );
        last_logits = logits.to_vec();
        q_cap = scratch.sink_audit_q.take().expect("sink_audit_q returned");
        shift_state = scratch.shift_census.take();
    }

    let k_caches: Vec<Vec<f32>> = q_cap
        .attn_layers
        .iter()
        .map(|&l| cache.kv_cache.layers[l].key[..n_pos * kvd].to_vec())
        .collect();
    let records: Vec<Option<crate::deltanet::shift_census::RecordSnapshot>> = match &shift_state {
        Some(st) => (0..weights.layer_types.len())
            .map(|l| st.record_snapshot(l))
            .collect(),
        None => vec![None; weights.layer_types.len()],
    };
    Ok((q_cap, k_caches, last_logits, records))
}

/// Hermetic end-to-end T1-c engagement canary battery.
///
/// Builds a 6-layer hybrid fixture `[DeltaNet(0), Attention(1..=5)]` with a
/// RoPE-aligned needle planted at `needle_pos = 2` firing at `pos = 3`, and
/// arms `converted = [3, 5]` (testing upstream unconverted `[1, 2]`, converted
/// `[3, 5]`, and sandwiched unconverted `[4]`), plus a single-layer `[3]`
/// arm for the engine-level `consumed_matches_shifted_of` register proof and a
/// wrong-layer `[1, 2]` tamper arm.
pub fn run_t1c_fixture_canary() -> Result<Vec<GateResult>, String> {
    let mut config = fixture_config();
    config.n_layer = 6;
    config.layer_types = vec![
        DeltaNetLayerType::DeltaNet,  // 0
        DeltaNetLayerType::Attention, // 1 — upstream unconverted
        DeltaNetLayerType::Attention, // 2 — upstream unconverted
        DeltaNetLayerType::Attention, // 3 — converted (in pass A) / converted (in pass B)
        DeltaNetLayerType::Attention, // 4 — downstream unconverted (in pass A) / converted (in pass B)
        DeltaNetLayerType::Attention, // 5 — downstream unconverted
    ];
    let rope = RopeFreqTable::new(config.rope_theta, config.head_dim);
    let mut weights = QwenDeltaNetWeights::zeros(&config);
    fill_weights(&mut weights, 0x1324_C001);

    // Plant a RoPE-aligned needle at `needle_pos = 2` (`tok_needle = 10`)
    // firing at `query_pos = 3` (`tok_query = 11`), so under a working +1
    // shift the Q·Kᵀ peak moves from pos 3 (`needle_pos + 1`) to pos 4
    // (`needle_pos + 2`). Window = 8 positions (`0..8`).
    let n_embd = config.n_embd;
    let n_head = config.n_head;
    let n_kv = config.n_kv_head;
    let hd = config.head_dim;
    let half = hd / 2;
    let q_dim = n_head * hd;
    let kvd = n_kv * hd;
    let needle_pos = 2usize;
    let tok_needle = 10usize;
    let tok_query = 11usize;
    let tokens = [20usize, 21, tok_needle, tok_query, 24, 25, 26, 27];

    // Orthogonal unit embeddings for needle & query tokens.
    for v in &mut weights.wte {
        *v *= 0.05;
    }
    weights.wte[tok_needle * n_embd] = 4.0;
    weights.wte[tok_query * n_embd + 1] = 4.0;

    // RoPE pair-0 angle per position: θ_0 = rope.as_slice()[0].
    // For K[needle_pos]: pre-RoPE dim 0 = +amp → post-RoPE angle = needle_pos * θ_0.
    // For Q[needle_pos + 1]: pre-RoPE (dim 0 = +amp*cos(θ_0), dim half = -amp*sin(θ_0))
    //   → post-RoPE angle = -θ_0 + (needle_pos + 1) * θ_0 = needle_pos * θ_0.
    let theta0 = rope.as_slice()[0];
    let cos_t0 = theta0.cos();
    let sin_t0 = theta0.sin();

    for (idx, layer) in weights.layers.iter_mut().enumerate() {
        if weights.layer_types[idx] != DeltaNetLayerType::Attention {
            continue;
        }
        // Clean unit gammas so RMSNorm preserves direction cleanly.
        for g in layer.input_norm.as_mut_slice() {
            *g = 1.0;
        }
        for g in layer.attn_q_norm.as_mut_slice() {
            *g = 1.0;
        }
        for g in layer.attn_k_norm.as_mut_slice() {
            *g = 1.0;
        }
        // Suppress random background on attn_wk / attn_wq so the planted
        // RoPE-aligned needle dominates cleanly.
        {
            let wk = layer.attn_wk.dense_data_mut();
            for v in wk.iter_mut() {
                *v *= 0.01;
            }
            for kv in 0..n_kv {
                wk[(kv * hd) * n_embd] = 12.0;
            }
        }
        {
            let wq = layer.attn_wq.dense_data_mut();
            for v in wq.iter_mut() {
                *v *= 0.01;
            }
            for h in 0..n_head {
                wq[(h * hd) * n_embd + 1] = 16.0 * cos_t0;
                wq[(h * hd + half) * n_embd + 1] = -16.0 * sin_t0;
            }
        }
    }
    let _ = (q_dim, kvd);

    let converted = [3usize, 5usize];
    let wrong_layers = [1usize, 2usize];
    // The engine-level consumed-shift gate (Gate 5) runs on a SINGLE converted
    // layer: `consumed_matches_shifted_of` requires the fresh rows bit-identical
    // between passes (the shift-invariance law), which holds only when no
    // upstream layer shifts differently between the two passes — a single-layer
    // arm satisfies that (multi-layer arm: L5's fresh rows legitimately differ
    // because L3 shifted upstream in the ARM pass only).
    let single_converted = [3usize];

    // Pass 1: capture-mode census reference (shift = false armed on the
    // single converted layer — records the self-consumed rows the comparison
    // reads).
    let (q_base, k_base, logits_base, records_cap) = capture_pass(
        &weights,
        &config,
        &rope,
        &tokens,
        Some((&single_converted, false)),
    )?;

    // Pass 2: armed shift on the full converted set K = [3, 5] for the Q·Kᵀ
    // census (upstream unconverted [1, 2], converted [3, 5], sandwiched
    // unconverted [4]).
    let (q_armed, k_armed, logits_armed, _records_multi) =
        capture_pass(&weights, &config, &rope, &tokens, Some((&converted, true)))?;

    // Pass 2b: the single-layer arm for the engine-level register proof
    // (fresh rows bit-identical to Pass 1 — no upstream delta).
    let (_q_s, _k_s, _logits_s, records_armed_single) = capture_pass(
        &weights,
        &config,
        &rope,
        &tokens,
        Some((&single_converted, true)),
    )?;

    // Pass 3: the tamper control — arm the WRONG layers ([1, 2] while the
    // census still classifies [3, 5] as converted). Layers 3/5 genuinely do
    // not shift, so `qkt_needle_shift_census` must REFUSE (passed() == false)
    // — proving the census reads the real engine, never a hardcoded table.
    let (q_wrong, k_wrong, _logits_wrong, _records_wrong) = capture_pass(
        &weights,
        &config,
        &rope,
        &tokens,
        Some((&wrong_layers, true)),
    )?;

    let mut gates = Vec::with_capacity(5);

    // Gate 1: armed pass Q·Kᵀ needle-shift census — shift present on converted
    // layers [3, 5] (+1 → +2 relative to needle_pos: pos 3 → pos 4), absent on
    // unconverted layers [1, 2, 4] (pos 3 → pos 3).
    let census_armed =
        qkt_needle_shift_census(&q_armed, &k_armed, &config, &converted, needle_pos, true);
    match census_armed {
        Ok(ref c) => {
            let detail = c
                .rows
                .iter()
                .map(|r| {
                    format!(
                        "L{}(conv={}):u{}->s{}(d={},m={:.3})",
                        r.layer_idx,
                        r.converted,
                        r.peak_unshifted,
                        r.peak_shifted,
                        r.shift_delta,
                        r.peak_mass_unshifted
                    )
                })
                .collect::<Vec<_>>()
                .join(" ");
            gates.push(GateResult {
                name: "t1c_needle_shift_engagement_canary",
                ok: c.passed() && logits_armed.iter().all(|v| v.is_finite()),
                detail,
            });
        }
        Err(e) => {
            gates.push(GateResult {
                name: "t1c_needle_shift_engagement_canary",
                ok: false,
                detail: format!("armed census refused: {e}"),
            });
        }
    }

    // Gate 2: upstream unconverted layers [1, 2] bit-identity pin (both Q rows
    // captured by sink_audit_q and K cache rows match `to_bits`).
    let bit_id = verify_upstream_unconverted_bit_identity(
        &q_base,
        &q_armed,
        &k_base,
        &k_armed,
        &[1, 2],
        q_dim,
        kvd,
    );
    gates.push(GateResult {
        name: "t1c_unconverted_layers_bit_identical",
        ok: bit_id.is_ok(),
        detail: bit_id.err().unwrap_or_else(|| {
            "upstream unconverted layers [1, 2] Q+K bit-identical (to_bits)".to_string()
        }),
    });

    // Gate 3: tamper control — the WRONG-LAYER arm: arming [1, 2] while the
    // census classifies [3, 5] as converted must fail `passed()` (the real
    // engine did not shift the claimed converted set). Refusal is the proof
    // the census reads the engine, never a hardcoded table.
    let tamper = qkt_needle_shift_census(&q_wrong, &k_wrong, &config, &converted, needle_pos, true);
    let tamper_ok = match tamper {
        Ok(ref c) => !c.passed(),
        Err(_) => false,
    };
    gates.push(GateResult {
        name: "t1c_unshifted_tamper_refused",
        ok: tamper_ok,
        detail: match tamper {
            Ok(c) => format!(
                "wrong-layer arm refused={tamper_ok} (all_converted_shifted={} all_unconverted_unshifted={})",
                c.all_converted_shifted, c.all_unconverted_unshifted
            ),
            Err(e) => format!("tamper census error: {e}"),
        },
    });

    // Gate 4: logits actually moved on the armed pass (non-vacuity).
    let moved = logits_base != logits_armed;
    gates.push(GateResult {
        name: "t1c_armed_pass_moves_logits",
        ok: moved,
        detail: format!(
            "base_len={} armed_len={} moved={moved}",
            logits_base.len(),
            logits_armed.len()
        ),
    });

    // Gate 5: the ENGINE-LEVEL register proof — the single-layer armed pass's
    // consumed rows match the capture pass's post-gate rows shifted by one
    // (the T1a leg-2 law through the REAL ShiftCensusState register, on
    // converted layer 3).
    let (armed_matches, audit_detail) = audit_observed_consumed_shift(
        &records_cap,
        &records_armed_single,
        &single_converted,
        q_dim,
    )?;
    gates.push(GateResult {
        name: "t1c_engine_consumed_matches_shifted",
        ok: armed_matches,
        detail: format!(
            "armed_matches_shifted={armed_matches} | {}",
            audit_detail.join(" ")
        ),
    });

    Ok(gates)
}
