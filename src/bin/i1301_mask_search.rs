//! Issue 1301 T1 — the budgeted allocation-search bin over a real
//! checkpoint (the qwen35-hybrid dense lane, `deletion_mask` +
//! `deltanet_inference`): candidate-corpus capture (wanda saliency for
//! the gate tensors, static row-energy priors for up/down — disclosed),
//! the teacher-match probe objective measured through the REAL forward
//! (teacher = the checkpoint's own base logits; match = per-step argmax
//! agreement, first-index ties per the Issue-940 law), the greedy
//! search with the failure-feedback oracle (a probe-regression veto
//! reverts + blacklists the culprit — the neuron_census ledger shape),
//! the uniform-at-matched-bytes control, and the pre-registered
//! acceptance gate (`GateBars::I1301_T1`).
//!
//! The cell (falsifier-first, pre-registered in `.issues/1301`): the
//! search frees B bytes by re-tiering / dropping low-salience FFN row
//! groups; the control frees the SAME bytes uniformly (uniform tier on
//! a canonical group stride — by default Q6_K on every 2nd group and B
//! = exactly that control's freed bytes, so the arms match by
//! construction; `--budget-bytes` overrides B and picks the closest
//! (tier, stride) control). Gate: search teacher-match ≥ control by at
//! least 2.0 pp AND relative golden-NLL retention loss on the held-out
//! slice ≤ max(1.0%, 2.5·SE). A gate refusal is a VERDICT (the lane
//! closes loud — the kv_depth_census precedent), never a retune.
//!
//! Tier simulation: the checkpoint's tensors are already dequantized
//! f32 at load; a tier candidate simulates the target format with the
//! repo's own quantize→dequant round trip (Q4_K/Q6_K, `src/quant/`) —
//! the same encoders a real re-quantized build would carry. Byte
//! accounting projects groups with `GgmlType::tensor_bytes` (the same
//! formula both arms; real GGML re-blocking differs by the per-row
//! tail slack — disclosed in the report).
//!
//! Determinism: fixed token slices (BPE over the corpus text), f64
//! sequential NLL folds, no RNG, no clock reads in the decision path
//! (wall-clock only in the PROVENANCE lines). Same checkpoint + corpus
//! + flags → byte-identical artifacts on any box.
//!
//! Run (an amo/bmo afternoon — book `rig run --shared --est 2h`; each
//! worker clone costs ~3.1 GiB on the 0.8B):
//!   cargo run --release --features deletion_mask,deltanet_inference \
//!     --bin i1301_mask_search -- <model.gguf> <corpus.txt> <out.msalloc> [flags]
#![cfg(feature = "deletion_mask")]

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context, bail};
use bytemuck::Zeroable as _;
use riir_infer_core::adapter::mask_search::{
    AllocKind, AllocMask, AllocRow, Candidate, GateBars, TensorIndexEntry, accept_gate,
    corpus_digest, decode, plan, search_greedy,
};
use riir_infer_core::adapter::wanda::{WandaGateCapture, saliency_for};
use riir_infer_core::corpus_text::load_corpus_text;
use riir_infer_core::deltanet::forward::{
    HybridCache, HybridForwardScratch, forward_qwen_deltanet,
};
use riir_infer_core::deltanet::weights::{Proj, QwenDeltaNetWeights};
use riir_infer_core::gguf_loader::{GgmlType, GgufFile, load_qwen_deltanet_weights_gguf};
use riir_infer_core::quant::q4k::{BlockQ4K, dequantize_row_q4_k, quantize_row_q4_k};
use riir_infer_core::quant::q6k::{BlockQ6K, dequantize_row_q6_k, quantize_row_q6_k};
use riir_infer_core::rope::RopeFreqTable;
use riir_infer_core::tokenizer::BpeTokenizer;
use riir_infer_core::types::Config;

/// Tier vocabulary v1: the two k-quant cuts whose encoders ship. F16
/// upgrades (the reallocation cell) are the next leg, not this one.
const Q4K_CODE: u32 = 12;
const Q6K_CODE: u32 = 14;
/// The search group: this many consecutive output rows.
const ROWS_PER_GROUP: usize = 32;
/// The k-quant super-block (cols must divide it — asserted).
const KQUANT_BLOCK: usize = 256;
/// The default control tier (Q6_K — the mild uniform cut the control
/// thins to the search's operating point).
const CONTROL_TIER: u32 = Q6K_CODE;
/// The retention SE's chunk length (tokens).
const NLL_CHUNK: usize = 32;

fn hex(d: &[u8; 32]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

fn argmax_of(v: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate().skip(1) {
        if x > v[best] {
            best = i;
        }
    }
    best
}

fn load_avg_1m() -> f64 {
    if let Ok(txt) = std::fs::read_to_string("/proc/loadavg")
        && let Some(first) = txt.split_whitespace().next()
    {
        return first.parse().unwrap_or(f64::NAN);
    }
    if let Ok(out) = std::process::Command::new("sysctl")
        .args(["-n", "vm.loadavg"])
        .output()
    {
        let txt = String::from_utf8_lossy(&out.stdout);
        let nums: Vec<&str> = txt.trim_start_matches("{ ").split_whitespace().collect();
        if let Some(first) = nums.first() {
            return first.trim_end_matches(',').parse().unwrap_or(f64::NAN);
        }
    }
    f64::NAN
}

fn provenance(stage: &str) {
    let load1 = load_avg_1m();
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    println!("# PROVENANCE {stage}: load1={load1:.2} cores={cores}");
}

// ---------------------------------------------------------------------------
// The under-test set: the FFN projections (gate / up / down) per layer.
// Norms, conv/state params, and the tied embedding are out of scope v1.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FfnField {
    Gate,
    Up,
    Down,
}

impl FfnField {
    fn suffix(self) -> &'static str {
        match self {
            FfnField::Gate => ".ffn_gate.weight",
            FfnField::Up => ".ffn_up.weight",
            FfnField::Down => ".ffn_down.weight",
        }
    }
}

#[derive(Clone, Debug)]
struct UtTensor {
    name: String,
    layer: usize,
    field: FfnField,
    rows: usize,
    cols: usize,
    base_code: u32,
    groups: usize,
}

impl UtTensor {
    fn group_span(&self, group: u32) -> (usize, usize) {
        let r0 = group as usize * ROWS_PER_GROUP;
        (r0, r0 + ROWS_PER_GROUP)
    }
    /// Projected bytes of one group at GGML type `code` (the same
    /// `tensor_bytes` formula both arms use).
    fn group_bytes(&self, code: u32) -> anyhow::Result<u64> {
        let t = GgmlType::from_id(code).context("tier code not a known GGML type")?;
        let n = ROWS_PER_GROUP * self.cols;
        Ok(t.tensor_bytes(n) as u64)
    }
}

fn proj_mut<'a>(w: &'a mut QwenDeltaNetWeights, ut: &UtTensor) -> &'a mut Proj {
    let layer = &mut w.layers[ut.layer];
    match ut.field {
        FfnField::Gate => &mut layer.gate_proj,
        FfnField::Up => &mut layer.up_proj,
        FfnField::Down => &mut layer.down_proj,
    }
}

fn proj_data<'a>(w: &'a QwenDeltaNetWeights, ut: &UtTensor) -> &'a [f32] {
    let layer = &w.layers[ut.layer];
    let proj = match ut.field {
        FfnField::Gate => &layer.gate_proj,
        FfnField::Up => &layer.up_proj,
        FfnField::Down => &layer.down_proj,
    };
    proj.dense_data()
}

/// The eligible under-test tensors from the GGUF header (2D FFN names,
/// geometry divisible by the group rows and the k-quant block, base
/// type Q8_0 — the checkpoint class v1 covers).
fn under_test_set(gguf: &GgufFile, config: &Config) -> anyhow::Result<Vec<UtTensor>> {
    let mut uts = Vec::new();
    for l in 0..config.n_layer {
        for field in [FfnField::Gate, FfnField::Up, FfnField::Down] {
            let name = format!("blk.{l}{}", field.suffix());
            let Some(info) = gguf.tensor_infos.iter().find(|i| i.name == name) else {
                bail!("under-test tensor {name} missing from the GGUF header");
            };
            if info.shape.len() != 2 {
                bail!("{name}: expected a 2D tensor, found shape {:?}", info.shape);
            }
            // The config is the geometry oracle: accept either shape
            // recording order, refuse anything else (a transposed or
            // unexpected header must never become a wrong address
            // space).
            let (er, ec) = match field {
                FfnField::Down => (config.n_embd, config.mlp_hidden),
                _ => (config.mlp_hidden, config.n_embd),
            };
            let (r, c) = if info.shape[1] == er && info.shape[0] == ec {
                (er, ec)
            } else if info.shape[1] == ec && info.shape[0] == er {
                (ec, er)
            } else {
                bail!(
                    "{name}: header shape {:?} disagrees with the config geometry {er}x{ec}",
                    info.shape
                );
            };
            if r % ROWS_PER_GROUP != 0 {
                bail!("{name}: {r} rows not divisible by the group size {ROWS_PER_GROUP}");
            }
            if c % KQUANT_BLOCK != 0 {
                bail!("{name}: {c} cols not divisible by the k-quant block {KQUANT_BLOCK}");
            }
            let base_code = info.ggml_type.id();
            if base_code != 8 {
                bail!("{name}: base type id {base_code} — v1 covers Q8_0 checkpoints only");
            }
            uts.push(UtTensor {
                name,
                layer: l,
                field,
                rows: r,
                cols: c,
                base_code,
                groups: r / ROWS_PER_GROUP,
            });
        }
    }
    Ok(uts)
}

// ---------------------------------------------------------------------------
// The tier simulation + the byte deltas.
// ---------------------------------------------------------------------------

/// Quantize→dequantize one weight span through the target format's own
/// encoder (the exact effect a re-quantized build would carry).
fn requant_span(span: &mut [f32], code: u32, b4: &mut Vec<BlockQ4K>, b6: &mut Vec<BlockQ6K>) {
    debug_assert_eq!(span.len() % KQUANT_BLOCK, 0);
    match code {
        Q4K_CODE => {
            let n = span.len() / KQUANT_BLOCK;
            b4.clear();
            b4.resize(n, BlockQ4K::zeroed());
            quantize_row_q4_k(span, b4);
            dequantize_row_q4_k(b4, span);
        }
        Q6K_CODE => {
            let n = span.len() / KQUANT_BLOCK;
            b6.clear();
            b6.resize(n, BlockQ6K::zeroed());
            quantize_row_q6_k(span, b6);
            dequantize_row_q6_k(b6, span);
        }
        other => unreachable!("tier code {other} outside the v1 corpus vocabulary"),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Retier(u32),
    Drop,
}

impl Class {
    fn kind(self) -> AllocKind {
        match self {
            Class::Retier(_) => AllocKind::Tier,
            Class::Drop => AllocKind::Drop,
        }
    }
    fn payload(self) -> u32 {
        match self {
            Class::Retier(code) => code,
            Class::Drop => 0,
        }
    }
    fn from_row(row: &AllocRow) -> Class {
        match row.kind {
            AllocKind::Tier => Class::Retier(row.payload),
            AllocKind::Drop => Class::Drop,
            other => unreachable!("the corpus ships Tier/Drop rows only, got {other:?}"),
        }
    }
}

/// Apply one group's edit in place; the span's prior values land in
/// `saved` (revert copies them back). The buffers are caller-reused —
/// the measurement loop allocates nothing per candidate beyond the
/// saved span's first fill.
fn apply_group(
    w: &mut QwenDeltaNetWeights,
    ut: &UtTensor,
    group: u32,
    class: Class,
    saved: &mut Vec<f32>,
    b4: &mut Vec<BlockQ4K>,
    b6: &mut Vec<BlockQ6K>,
) {
    let data = proj_mut(w, ut).dense_data_mut();
    let (r0, r1) = ut.group_span(group);
    let span = &mut data[r0 * ut.cols..r1 * ut.cols];
    saved.clear();
    saved.extend_from_slice(span);
    match class {
        Class::Drop => span.fill(0.0),
        Class::Retier(code) => requant_span(span, code, b4, b6),
    }
}

fn revert_group(w: &mut QwenDeltaNetWeights, ut: &UtTensor, group: u32, saved: &[f32]) {
    let data = proj_mut(w, ut).dense_data_mut();
    let (r0, r1) = ut.group_span(group);
    let span = &mut data[r0 * ut.cols..r1 * ut.cols];
    span.copy_from_slice(saved);
}

// ---------------------------------------------------------------------------
// The walk: teacher-forced forward over a token slice. One cache per
// walk owner, reset per walk (the Issue-940 sequential fold law).
// ---------------------------------------------------------------------------

struct Walk {
    cache: HybridCache,
    scratch: HybridForwardScratch,
    x: Vec<f32>,
}

impl Walk {
    fn new(config: &Config, weights: &QwenDeltaNetWeights) -> Self {
        Self {
            cache: HybridCache::with_layer_types(config, &weights.layer_types),
            scratch: HybridForwardScratch::new(config),
            x: vec![0.0f32; config.vocab_size.max(config.n_embd) * 2],
        }
    }

    fn argmaxes(
        &mut self,
        weights: &QwenDeltaNetWeights,
        config: &Config,
        rope: &RopeFreqTable,
        tokens: &[usize],
    ) -> Vec<usize> {
        self.cache.reset();
        let mut out = Vec::with_capacity(tokens.len());
        for (step, &tok) in tokens.iter().enumerate() {
            let logits = forward_qwen_deltanet(
                &mut self.x,
                weights,
                &mut self.cache,
                tok,
                step,
                config,
                &mut self.scratch,
                rope,
            );
            out.push(argmax_of(&logits[..config.vocab_size]));
        }
        out.shrink_to_fit();
        out
    }

    /// NLL of every continuation (tokens[i+1] under the logits
    /// tokens[i] produced), f64 sequential fold, per-chunk sums for the
    /// retention SE.
    fn nll_chunks(
        &mut self,
        weights: &QwenDeltaNetWeights,
        config: &Config,
        rope: &RopeFreqTable,
        tokens: &[usize],
    ) -> Vec<f64> {
        assert!(tokens.len() >= 2, "an NLL walk needs at least 2 tokens");
        self.cache.reset();
        let mut chunks = vec![0.0f64; tokens.len().div_ceil(NLL_CHUNK)];
        for (step, &tok) in tokens.iter().enumerate() {
            let logits = forward_qwen_deltanet(
                &mut self.x,
                weights,
                &mut self.cache,
                tok,
                step,
                config,
                &mut self.scratch,
                rope,
            );
            let Some(&next) = tokens.get(step + 1) else {
                break;
            };
            // f64 log-sum-exp over the vocab, sequential order.
            let mut max = f64::NEG_INFINITY;
            for &v in &logits[..config.vocab_size] {
                let v = v as f64;
                if v > max {
                    max = v;
                }
            }
            let mut sum = 0.0f64;
            for &v in &logits[..config.vocab_size] {
                sum += ((v as f64) - max).exp();
            }
            let lse = max + sum.ln();
            chunks[step / NLL_CHUNK] -= (logits[next] as f64) - lse;
        }
        chunks
    }
}

fn match_fraction(argmaxes: &[usize], teacher: &[usize]) -> f64 {
    assert_eq!(argmaxes.len(), teacher.len(), "walk length drift");
    let hits = argmaxes.iter().zip(teacher).filter(|(a, t)| a == t).count();
    hits as f64 / teacher.len() as f64
}

// ---------------------------------------------------------------------------
// The candidate corpus: priors (wanda saliency for gate, static row
// energy for up/down) → the bottom groups → {Tier→Q4_K, Drop} specs.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct CandSpec {
    ut_idx: usize,
    group: u32,
    class: Class,
    delta: i64,
}

impl CandSpec {
    fn alloc_row(&self, ut: &UtTensor) -> AllocRow {
        AllocRow::new(
            ut.name.clone(),
            self.class.kind(),
            self.group,
            self.class.payload(),
        )
        .expect("corpus rows pass the artifact battery")
    }
}

/// Per-group priors, ascending (the bottom = the least salient).
fn group_priors(
    w: &QwenDeltaNetWeights,
    ut: &UtTensor,
    gate_norms: Option<&[f32]>,
) -> Vec<(f64, u32)> {
    let data = proj_data(w, ut);
    let saliency = if ut.field == FfnField::Gate {
        Some(saliency_for(
            data,
            gate_norms.expect("gate norms captured"),
            ut.cols,
        ))
    } else {
        None
    };
    let mut priors: Vec<(f64, u32)> = (0..ut.groups as u32)
        .map(|g| {
            let (r0, r1) = ut.group_span(g);
            let span = &data[r0 * ut.cols..r1 * ut.cols];
            let prior = if let Some(s) = &saliency {
                s[r0 * ut.cols..r1 * ut.cols]
                    .iter()
                    .map(|v| *v as f64)
                    .sum::<f64>()
            } else {
                span.iter().map(|v| (*v as f64).abs()).sum::<f64>()
            };
            (prior, g)
        })
        .collect();
    priors.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .expect("finite priors")
            .then(a.1.cmp(&b.1))
    });
    priors
}

// ---------------------------------------------------------------------------
/// The full uniform cut at `tier` (every group re-tiered): the byte
/// ceiling the density control scales from.
fn full_cut(uts: &[UtTensor], tier: u32) -> anyhow::Result<u64> {
    let mut freed = 0u64;
    for ut in uts {
        freed += (ut.group_bytes(ut.base_code)? - ut.group_bytes(tier)?) * ut.groups as u64;
    }
    Ok(freed)
}

/// The uniform density-thinned cut at `tier`: group `g` (canonical
/// order) is cut iff `(g·num) % DEN < num` — a Bresenham-uniform
/// subsample at density `num/DEN`, so ANY operating point is reachable
/// at ~DEN resolution (a pure stride lattice cannot: its smallest
/// nonzero cut is the stride-2 half). The control's cut predicate is
/// exactly this, so its freed bytes match the search's at the
/// subsample resolution.
const CONTROL_DEN: u64 = 1024;
type CutRows = Vec<(String, u32)>; // (tensor name, group index) per cut group
fn control_cut(uts: &[UtTensor], tier: u32, num: u64) -> anyhow::Result<(u64, CutRows)> {
    let mut freed = 0u64;
    let mut cut = Vec::new();
    let mut g = 0u64;
    for ut in uts {
        for gi in 0..ut.groups as u32 {
            if g * num % CONTROL_DEN < num {
                freed += ut.group_bytes(ut.base_code)? - ut.group_bytes(tier)?;
                cut.push((ut.name.clone(), gi));
            }
            g += 1;
        }
    }
    Ok((freed, cut))
}

/// The control thins to the operating point the search reached: freed
/// bytes are near-linear in density but not exactly (groups differ in
/// size), so the nearest-DENSITY lattice point can miss the
/// nearest-BYTES point by a whole step — the 6b cell hit exactly that
/// (search 49,227,776 vs control 49,425,408, slack 184,352, missed by
/// 13,280). Scan a window of ±8 densities around the rounded operating
/// point (pure arithmetic, no forwards) and keep the num whose freed
/// bytes land CLOSEST to the search's — ties keep the lowest num
/// (canonical).
///
/// The running state carries the DELTA, not the freed bytes: comparing
/// the next delta against the stored freed total is always-true (bytes
/// dwarf deltas by ~3 orders) and degenerates the scan to last-wins —
/// the capture bug attempts 7/8 hit (picked the window extreme 796,
/// delta 578,560, over the true argmin 784 at delta 7,168; the curve's
/// probe record lives in Bench 1300's addendum 2).
fn control_scan(
    uts: &[UtTensor],
    tier: u32,
    control_num0: u64,
    search_freed: u64,
) -> anyhow::Result<(u64, u64, CutRows)> {
    let scan_lo = control_num0.saturating_sub(8).max(1);
    let scan_hi = (control_num0 + 8).min(CONTROL_DEN);
    type ControlPick = (u64, u64, u64, CutRows); // num, freed, delta, plan
    let mut best: Option<ControlPick> = None;
    for num in scan_lo..=scan_hi {
        let (freed, plan) = control_cut(uts, tier, num)?;
        let d = freed.abs_diff(search_freed);
        if best.as_ref().is_none_or(|(_, _, bd, _)| d < *bd) {
            best = Some((num, freed, d, plan));
        }
    }
    let (num, freed, _, plan) = best.expect("control scan window is non-empty");
    Ok((num, freed, plan))
}

// ---------------------------------------------------------------------------
// The measurement worker: a weights clone + its own walk; apply /
// measure / revert per candidate (nothing else moves).
// ---------------------------------------------------------------------------

struct Worker {
    weights: QwenDeltaNetWeights,
    walk: Walk,
    saved: Vec<f32>,
    b4: Vec<BlockQ4K>,
    b6: Vec<BlockQ6K>,
}

impl Worker {
    fn new(base: &QwenDeltaNetWeights, config: &Config) -> Self {
        let weights = base.clone();
        Self {
            walk: Walk::new(config, &weights),
            weights,
            saved: Vec::new(),
            b4: Vec::new(),
            b6: Vec::new(),
        }
    }

    fn apply(&mut self, ut: &UtTensor, group: u32, class: Class) {
        let mut saved = std::mem::take(&mut self.saved);
        let mut b4 = std::mem::take(&mut self.b4);
        let mut b6 = std::mem::take(&mut self.b6);
        apply_group(
            &mut self.weights,
            ut,
            group,
            class,
            &mut saved,
            &mut b4,
            &mut b6,
        );
        self.saved = saved;
        self.b4 = b4;
        self.b6 = b6;
    }

    fn revert(&mut self, ut: &UtTensor, group: u32) {
        let saved = std::mem::take(&mut self.saved);
        revert_group(&mut self.weights, ut, group, &saved);
        self.saved = saved;
    }
}

// ---------------------------------------------------------------------------
// The oracle: the greedy's failure feedback — pure function of the
// mask (resume-safe): group-conflict refusals + the cumulative probe
// regression veto, measured through the REAL forward on the rank slice.
// ---------------------------------------------------------------------------

struct OracleState<'a> {
    weights: &'a mut QwenDeltaNetWeights,
    walk: Walk,
    config: &'a Config,
    rope: &'a RopeFreqTable,
    by_name: &'a BTreeMap<String, UtTensor>,
    applied: BTreeSet<(String, u32)>,
    saved_map: BTreeMap<(String, u32), Vec<f32>>,
    b4: Vec<BlockQ4K>,
    b6: Vec<BlockQ6K>,
    rank_tokens: &'a [usize],
    teacher_rank: &'a [usize],
    slack: f64,
}

impl<'a> OracleState<'a> {
    fn verify(&mut self, mask: &AllocMask) -> Result<(), String> {
        // One allocation row per group: a second row on the same
        // (tensor, group) is a hard conflict, whatever its kind.
        let mut seen: BTreeSet<(String, u32)> = BTreeSet::new();
        for r in &mask.rows {
            let key = (r.tensor_name.clone(), r.group_index);
            if !seen.insert(key) {
                return Err(format!(
                    "group conflict: {} group {} already allocated",
                    r.tensor_name, r.group_index
                ));
            }
        }
        // Diff the applied set against the mask (the greedy only adds
        // tentatively and pops on veto, so this is O(1) amortized).
        let desired = seen;
        let stale: Vec<(String, u32)> = self
            .applied
            .iter()
            .filter(|k| !desired.contains(*k))
            .cloned()
            .collect();
        for key in stale {
            let ut = self.by_name.get(&key.0).expect("applied tensor known");
            let saved = self.saved_map.remove(&key).expect("applied row saved");
            revert_group(self.weights, ut, key.1, &saved);
            self.applied.remove(&key);
        }
        for r in &mask.rows {
            let key = (r.tensor_name.clone(), r.group_index);
            if self.applied.contains(&key) {
                continue;
            }
            let ut = self.by_name.get(&key.0).expect("mask tensor known");
            let mut saved = Vec::new();
            apply_group(
                self.weights,
                ut,
                key.1,
                Class::from_row(r),
                &mut saved,
                &mut self.b4,
                &mut self.b6,
            );
            self.saved_map.insert(key.clone(), saved);
            self.applied.insert(key);
        }
        // The cumulative veto: the mask must not regress the probe
        // match on the rank slice past the slack (the teacher IS the
        // base, so the base match is 1.0).
        let m = self
            .walk
            .argmaxes(self.weights, self.config, self.rope, self.rank_tokens);
        let match_now = match_fraction(&m, self.teacher_rank);
        if match_now < 1.0 - self.slack {
            return Err(format!(
                "probe match regressed to {match_now:.4} (< {:.4})",
                1.0 - self.slack
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Args + the cell.
// ---------------------------------------------------------------------------

struct Args {
    model: String,
    corpus: String,
    out: String,
    budget_bytes: Option<u64>,
    probe_tokens: usize,
    rank_tokens: usize,
    retention_tokens: usize,
    workers: usize,
    bottom_frac: f64,
    bottom_min: usize,
    /// The oracle's cumulative-regression slack. `None` = auto: one
    /// rank-probe flip tolerated (1.02 / rank_len) — the minimum
    /// measurable regression on the slice, never a magic constant.
    oracle_slack: Option<f64>,
    control_tier: u32,
    /// The disclosed load-gate override (a mechanics smoke under a
    /// loaded box; measurement cells keep the default 12). Every
    /// overridden run prints the SMOKE-CLASS line — no numbers quoted
    /// from it are cell numbers.
    allow_load: Option<f64>,
}

fn arg_or_bail(rest: &[String], i: usize, name: &str) -> anyhow::Result<String> {
    rest.get(i + 1)
        .cloned()
        .with_context(|| format!("{name} needs a value"))
}

fn parse_args() -> anyhow::Result<Args> {
    let mut it = std::env::args().skip(1);
    let (model, corpus, out) = match (it.next(), it.next(), it.next()) {
        (Some(m), Some(c), Some(o)) => (m, c, o),
        _ => bail!(
            "usage: i1301_mask_search <model.gguf> <corpus.txt> <out.msalloc> \
             [--budget-bytes N] [--probe-tokens N] [--rank-tokens N] \
             [--retention-tokens N] [--workers N] [--bottom-frac F] [--bottom-min N] \
             [--slack F] [--control-tier q6k|q4k] [--allow-load N]"
        ),
    };
    let mut args = Args {
        model,
        corpus,
        out,
        budget_bytes: None,
        probe_tokens: 128,
        rank_tokens: 32,
        retention_tokens: 128,
        workers: 4,
        bottom_frac: 0.40,
        bottom_min: 8,
        oracle_slack: None,
        control_tier: CONTROL_TIER,
        allow_load: None,
    };
    let rest: Vec<String> = it.collect();
    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "--budget-bytes" => {
                args.budget_bytes = Some(
                    arg_or_bail(&rest, i, "--budget-bytes")?
                        .parse()
                        .context("bad --budget-bytes")?,
                );
                i += 2;
            }
            "--probe-tokens" => {
                args.probe_tokens = arg_or_bail(&rest, i, "--probe-tokens")?
                    .parse()
                    .context("bad --probe-tokens")?;
                i += 2;
            }
            "--rank-tokens" => {
                args.rank_tokens = arg_or_bail(&rest, i, "--rank-tokens")?
                    .parse()
                    .context("bad --rank-tokens")?;
                i += 2;
            }
            "--retention-tokens" => {
                args.retention_tokens = arg_or_bail(&rest, i, "--retention-tokens")?
                    .parse()
                    .context("bad --retention-tokens")?;
                i += 2;
            }
            "--workers" => {
                args.workers = arg_or_bail(&rest, i, "--workers")?
                    .parse()
                    .context("bad --workers")?;
                i += 2;
            }
            "--bottom-frac" => {
                args.bottom_frac = arg_or_bail(&rest, i, "--bottom-frac")?
                    .parse()
                    .context("bad --bottom-frac")?;
                i += 2;
            }
            "--bottom-min" => {
                args.bottom_min = arg_or_bail(&rest, i, "--bottom-min")?
                    .parse()
                    .context("bad --bottom-min")?;
                i += 2;
            }
            "--slack" => {
                args.oracle_slack = Some(
                    arg_or_bail(&rest, i, "--slack")?
                        .parse()
                        .context("bad --slack")?,
                );
                i += 2;
            }
            "--control-tier" => {
                args.control_tier = match arg_or_bail(&rest, i, "--control-tier")?.as_str() {
                    "q6k" => Q6K_CODE,
                    "q4k" => Q4K_CODE,
                    other => bail!("bad --control-tier {other} (q6k|q4k)"),
                };
                i += 2;
            }
            "--allow-load" => {
                args.allow_load = Some(
                    arg_or_bail(&rest, i, "--allow-load")?
                        .parse()
                        .context("bad --allow-load")?,
                );
                i += 2;
            }
            other => bail!("unknown flag {other}"),
        }
    }
    if !(1..=16).contains(&args.workers) {
        bail!("--workers out of range 1..=16 (each clone ~3.1 GiB on the 0.8B)");
    }
    if !(0.0..=1.0).contains(&args.bottom_frac) {
        bail!("--bottom-frac out of range 0..1");
    }
    Ok(args)
}

fn main() -> anyhow::Result<()> {
    let args = parse_args()?;
    provenance("start");
    let load1 = load_avg_1m();
    let load_gate = args.allow_load.unwrap_or(12.0);
    if load1 > load_gate {
        bail!(
            "load1 {load1:.1} > {load_gate} — the box is not quiet enough for a measurement cell \
             (a mechanics smoke may pass --allow-load <N>, disclosed)"
        );
    }
    if args.allow_load.is_some() {
        println!(
            "# DISCLOSED SMOKE-CLASS RUN: the load gate is overridden (--allow-load {load_gate}) — no number from this run is a cell number"
        );
    }
    let t_start = std::time::Instant::now();

    // ── load ───────────────────────────────────────────────────────────
    let path = std::path::Path::new(&args.model);
    let gguf = GgufFile::open(path).with_context(|| format!("open {}", args.model))?;
    let tokenizer = BpeTokenizer::from_gguf(&gguf).context("BPE tokenizer from GGUF")?;
    let (config, mut base_weights) = load_qwen_deltanet_weights_gguf(path)?;
    let uts = under_test_set(&gguf, &config)?;
    let mut by_name = BTreeMap::new();
    for ut in &uts {
        by_name.insert(ut.name.clone(), ut.clone());
    }
    let est_clone_gib =
        uts.iter().map(|u| u.rows * u.cols * 4).sum::<usize>() as f64 / (1u64 << 30) as f64;
    println!(
        "# model: {} layers, n_embd {}, mlp {} | under-test tensors {} ({} groups, ~{est_clone_gib:.2} GiB dense)",
        config.n_layer,
        config.n_embd,
        config.mlp_hidden,
        uts.len(),
        uts.iter().map(|u| u.groups).sum::<usize>(),
    );

    // ── corpus + token slices ──────────────────────────────────────────
    let text = load_corpus_text(std::path::Path::new(&args.corpus))
        .with_context(|| format!("corpus {}", args.corpus))?;
    let tokens: Vec<usize> = tokenizer.encode(&text).into_iter().collect();
    let probe_end = args.probe_tokens;
    let retain_end = probe_end + args.retention_tokens;
    if tokens.len() < retain_end + 1 {
        bail!(
            "corpus too short: {} tokens < probe {} + retention {} (+1)",
            tokens.len(),
            args.probe_tokens,
            args.retention_tokens
        );
    }
    let probe_tokens: Vec<usize> = tokens[..probe_end].to_vec();
    let rank_tokens: Vec<usize> = tokens[..args.rank_tokens.min(probe_end)].to_vec();
    let retention_tokens: Vec<usize> = tokens[probe_end..retain_end].to_vec();
    println!(
        "# corpus: {} tokens (probe {}, rank {}, retention {}) digest {}",
        tokens.len(),
        probe_tokens.len(),
        rank_tokens.len(),
        retention_tokens.len(),
        hex(&blake3::hash(
            &tokens
                .iter()
                .flat_map(|t| t.to_le_bytes())
                .collect::<Vec<u8>>()
        )
        .into())
    );

    // ── the base walks (teacher argmaxes + base NLL) ───────────────────
    let rope = RopeFreqTable::new(config.rope_theta, config.rope_dimension_count);
    let mut base_walk = Walk::new(&config, &base_weights);
    let teacher_probe = base_walk.argmaxes(&base_weights, &config, &rope, &probe_tokens);
    let teacher_rank = base_walk.argmaxes(&base_weights, &config, &rope, &rank_tokens);
    let base_nll = base_walk.nll_chunks(&base_weights, &config, &rope, &retention_tokens);
    let base_nll_total: f64 = base_nll.iter().sum();
    println!("# base: probe walk done, retention NLL {base_nll_total:.4} nats");

    // ── the wanda capture (gate saliency priors) ───────────────────────
    let layers_all: Vec<usize> = (0..config.n_layer).collect();
    let mut cap_cache = HybridCache::with_layer_types(&config, &base_weights.layer_types);
    let mut cap_scratch = HybridForwardScratch::new(&config);
    cap_scratch.wanda_gate_capture = Some(WandaGateCapture::new(&layers_all, config.n_embd));
    {
        let mut x = vec![0.0f32; config.vocab_size.max(config.n_embd) * 2];
        for (step, &tok) in probe_tokens.iter().enumerate() {
            forward_qwen_deltanet(
                &mut x,
                &base_weights,
                &mut cap_cache,
                tok,
                step,
                &config,
                &mut cap_scratch,
                &rope,
            );
        }
    }
    let capture = cap_scratch
        .wanda_gate_capture
        .take()
        .context("capture vanished during the sweep")?;
    drop(cap_cache);
    println!("# capture: {} tokens swept", capture.tokens_seen());

    // ── the candidate corpus ───────────────────────────────────────────
    let mut specs: Vec<CandSpec> = Vec::new();
    for (ut_idx, ut) in uts.iter().enumerate() {
        let norms = if ut.field == FfnField::Gate {
            capture.column_norms(ut.layer)
        } else {
            None
        };
        let priors = group_priors(&base_weights, ut, norms.as_deref());
        let bottom = ((ut.groups as f64 * args.bottom_frac) as usize)
            .max(args.bottom_min)
            .min(ut.groups);
        for (_prior, group) in priors.into_iter().take(bottom) {
            for class in [Class::Retier(Q4K_CODE), Class::Drop] {
                let freed = match class {
                    Class::Drop => ut.group_bytes(ut.base_code)?,
                    Class::Retier(code) => ut.group_bytes(ut.base_code)? - ut.group_bytes(code)?,
                };
                specs.push(CandSpec {
                    ut_idx,
                    group,
                    class,
                    delta: freed as i64,
                });
            }
        }
    }
    let available: i64 = specs.iter().map(|s| s.delta).sum();
    println!(
        "# corpus: {} candidates over {} groups-bottom, projected capacity {available} bytes",
        specs.len(),
        uts.iter().map(|u| u.groups).sum::<usize>(),
    );

    // ── the budget: the search's ceiling (default = the full uniform
    // cut — the control then thins to the operating point the search
    // actually reaches) ──────────────────────────────────────────
    let budget = match args.budget_bytes {
        Some(b) => b,
        None => full_cut(&uts, args.control_tier)?,
    };
    if available < budget as i64 {
        bail!(
            "candidate capacity {available} < budget {budget} — raise --bottom-frac or widen the corpus"
        );
    }
    println!(
        "# budget: {budget} bytes (search ceiling; the uniform control thins to the reached operating point)"
    );

    // ── the base digest (the artifact's BLAKE3 binding) — read-only ────
    let mut ckpt = blake3::Hasher::new();
    ckpt.update(b"i1301-base-v1");
    for ut in &uts {
        let data = proj_data(&base_weights, ut);
        ckpt.update(ut.name.as_bytes());
        ckpt.update(&(data.len() as u64).to_le_bytes());
        for v in data {
            ckpt.update(&v.to_le_bytes());
        }
    }
    let base_digest: [u8; 32] = *ckpt.finalize().as_bytes();
    println!("# base digest {}", hex(&base_digest));

    // The control clone comes off the PRISTINE base — before the oracle
    // takes its mutable borrow (the oracle's weights carry the search).
    let mut control_weights = base_weights.clone();

    // ── the marginal measurement (parallel over weight clones) ─────────
    let t0 = std::time::Instant::now();
    let mut damages: Vec<f64> = vec![0.0; specs.len()];
    {
        let chunk = specs.len().div_ceil(args.workers);
        let workers = args.workers.min(specs.len().div_ceil(chunk).max(1));
        let uts_ref = &uts;
        let config_ref = &config;
        let rope_ref = &rope;
        let rank_ref = &rank_tokens;
        let teacher_ref = &teacher_rank;
        std::thread::scope(|s| -> anyhow::Result<()> {
            let mut handles = Vec::new();
            for w_i in 0..workers {
                let lo = w_i * chunk;
                let hi = ((w_i + 1) * chunk).min(specs.len());
                if lo >= hi {
                    break;
                }
                let mut worker = Worker::new(&base_weights, &config);
                let slice = &specs[lo..hi];
                handles.push(s.spawn(move || -> anyhow::Result<Vec<f64>> {
                    let mut local = Vec::with_capacity(slice.len());
                    for spec in slice {
                        let ut = &uts_ref[spec.ut_idx];
                        worker.apply(ut, spec.group, spec.class);
                        let m =
                            worker
                                .walk
                                .argmaxes(&worker.weights, config_ref, rope_ref, rank_ref);
                        worker.revert(ut, spec.group);
                        local.push(match_fraction(&m, teacher_ref));
                    }
                    Ok(local)
                }));
            }
            for (w_i, h) in handles.into_iter().enumerate() {
                let local = h
                    .join()
                    .map_err(|_| anyhow::anyhow!("measurement worker panicked"))??;
                let lo = w_i * chunk;
                for (j, m) in local.into_iter().enumerate() {
                    damages[lo + j] = 1.0 - m;
                }
            }
            Ok(())
        })?;
        println!(
            "# marginals: {} candidates measured in {:.1} s (rank slice {} tokens, {workers} workers)",
            specs.len(),
            t0.elapsed().as_secs_f64(),
            rank_tokens.len(),
        );
    }

    // The candidates: marginal = measured rank-slice match (higher wins;
    // damage = 1 − match, so the ranking is ascending damage — the
    // Bench-991 measured-marginal law, never a fitted gain).
    let candidates: Vec<Candidate> = specs
        .iter()
        .zip(damages.iter())
        .map(|(spec, &damage)| {
            let ut = &uts[spec.ut_idx];
            Candidate::new(spec.alloc_row(ut), spec.delta, 1.0 - damage).expect("finite marginals")
        })
        .collect();
    let digest = corpus_digest(&candidates);
    println!("# corpus digest {}", hex(&digest));

    // ── the greedy search with the failure-feedback oracle ─────────────
    let oracle_slack = args.oracle_slack.unwrap_or_else(|| {
        // Auto: one rank-probe flip tolerated — the minimum measurable
        // regression on the slice (a zero-tolerance oracle starves the
        // budget below the probe granularity; measured in the smoke).
        1.02 / rank_tokens.len() as f64
    });
    println!(
        "# oracle: slack {oracle_slack:.4} ({})",
        match args.oracle_slack {
            Some(_) => "explicit",
            None => "auto: one rank-probe flip",
        }
    );
    let oracle_walk = Walk::new(&config, &base_weights);
    let mut oracle = OracleState {
        weights: &mut base_weights,
        walk: oracle_walk,
        config: &config,
        rope: &rope,
        by_name: &by_name,
        applied: BTreeSet::new(),
        saved_map: BTreeMap::new(),
        b4: Vec::new(),
        b6: Vec::new(),
        rank_tokens: &rank_tokens,
        teacher_rank: &teacher_rank,
        slack: oracle_slack,
    };
    let (mask, ledger) = search_greedy(digest, budget, &candidates, |m| oracle.verify(m))?;
    let accepted: i64 = mask
        .rows
        .iter()
        .map(|r| {
            let ut = &by_name[&r.tensor_name];
            match Class::from_row(r) {
                Class::Drop => ut.group_bytes(ut.base_code).unwrap() as i64,
                Class::Retier(code) => {
                    (ut.group_bytes(ut.base_code).unwrap() - ut.group_bytes(code).unwrap()) as i64
                }
            }
        })
        .sum();
    if mask.rows.is_empty() {
        bail!(
            "the search accepted nothing — the corpus cannot fill the budget, widen --bottom-frac"
        );
    }
    println!(
        "# search: {} rows accepted, {} net bytes freed (ceiling {budget}), {} episodes ({} vetoed), ledger {}",
        mask.rows.len(),
        accepted,
        ledger.episodes.len(),
        ledger
            .episodes
            .iter()
            .filter(|e| matches!(
                e.outcome,
                riir_infer_core::adapter::mask_search::EpisodeOutcome::Vetoed(_)
            ))
            .count(),
        hex(&ledger.ledger_digest()),
    );

    // Re-sync the oracle to the final mask (diffs away any vetoed
    // tentative still applied) — then the deciding walks.
    oracle.verify(&mask).expect("the accepted mask re-verifies");
    let search_probe =
        oracle
            .walk
            .argmaxes(oracle.weights, oracle.config, oracle.rope, &probe_tokens);
    let search_match = match_fraction(&search_probe, &teacher_probe);
    let search_nll = oracle.walk.nll_chunks(
        oracle.weights,
        oracle.config,
        oracle.rope,
        &retention_tokens,
    );

    // ── the uniform control (off the pristine clone): density-matched
    // Q6_K thinning at the operating point the search reached ──────────
    let search_freed = accepted as u64;
    let fullcut = full_cut(&uts, args.control_tier)?;
    if search_freed == 0 || fullcut == 0 {
        bail!(
            "the operating point is degenerate (search freed {search_freed}, full cut {fullcut})"
        );
    }
    let density = (search_freed as f64 / fullcut as f64).min(1.0);
    let control_num0 = ((density * CONTROL_DEN as f64).round() as u64).max(1);
    let (control_num, control_bytes_freed, control_plan) =
        control_scan(&uts, args.control_tier, control_num0, search_freed)?;
    println!(
        "# control: tier {control_tier_name} density {density:.4} ({control_num}/{CONTROL_DEN}) frees {control_bytes_freed} bytes vs search {search_freed}",
        control_tier_name = args.control_tier,
    );

    // Byte parity is the gate's precondition (uniform-AT-MATCHED-BYTES
    // vs search). The density thinning lands within the subsample
    // resolution; anything coarser than that plus one group's delta is
    // NO-VERDICT, disclosed loud — never a refusal at unequal bytes
    // dressed as one.
    let max_delta = candidates.iter().map(|c| c.delta_bytes).max().unwrap_or(0);
    let parity_slack = fullcut / CONTROL_DEN + max_delta as u64;
    if search_freed.abs_diff(control_bytes_freed) > parity_slack {
        let artifact_mask = AllocMask::new(base_digest, budget, mask.rows)?;
        let packed = artifact_mask.pack(None)?;
        std::fs::write(&args.out, &packed).with_context(|| format!("write {}", args.out))?;
        println!(
            "# VERDICT: NO-VERDICT — byte parity unmet: search freed {search_freed}, control {control_bytes_freed} \
             (slack {parity_slack}); inspect the operating point and rerun"
        );
        provenance("end");
        println!("# wall: {:.1} s", t_start.elapsed().as_secs_f64());
        return Ok(());
    }
    {
        let mut saved = Vec::new();
        let mut b4 = Vec::new();
        let mut b6 = Vec::new();
        let mut by_name_cut: BTreeMap<&str, &UtTensor> = BTreeMap::new();
        for ut in &uts {
            by_name_cut.insert(ut.name.as_str(), ut);
        }
        for (name, gi) in &control_plan {
            let ut = by_name_cut
                .get(name.as_str())
                .expect("control plan tensor known");
            apply_group(
                &mut control_weights,
                ut,
                *gi,
                Class::Retier(args.control_tier),
                &mut saved,
                &mut b4,
                &mut b6,
            );
        }
    }
    let mut control_walk = Walk::new(&config, &control_weights);
    let control_probe = control_walk.argmaxes(&control_weights, &config, &rope, &probe_tokens);
    let control_match = match_fraction(&control_probe, &teacher_probe);
    let control_nll = control_walk.nll_chunks(&control_weights, &config, &rope, &retention_tokens);
    let control_nll_total: f64 = control_nll.iter().sum();

    // ── the retention legs + the pre-registered gate ───────────────────
    // The pre-registered form: the SEARCH arm's retention Δ, relative
    // (post-apply vs pre-apply read of the same corpus), never vs the
    // control; the control's retention rides the report as context.
    let search_nll_total: f64 = search_nll.iter().sum();
    let chunks = search_nll.len();
    let chunk_losses: Vec<f64> = search_nll
        .iter()
        .zip(base_nll.iter())
        .map(|(s, b)| (s - b) / base_nll_total)
        .collect();
    let mean_chunk = chunk_losses.iter().sum::<f64>() / chunks as f64;
    let var = if chunks > 1 {
        chunk_losses
            .iter()
            .map(|l| (l - mean_chunk).powi(2))
            .sum::<f64>()
            / (chunks - 1) as f64
    } else {
        0.0
    };
    let se = var.sqrt() * (chunks as f64).sqrt();
    let retention_loss = (search_nll_total - base_nll_total) / base_nll_total;

    println!("# matches: base 1.0000 | search {search_match:.4} | control {control_match:.4}");
    println!(
        "# retention: search ΔNLL {search_delta:+.6} nats | control {control_delta:+.6} | search rel loss {retention_loss:+.6} ± {se:.6} ({chunks} chunks)",
        search_delta = search_nll_total - base_nll_total,
        control_delta = control_nll_total - base_nll_total,
    );

    let verdict = accept_gate(
        search_match,
        control_match,
        retention_loss,
        se,
        &GateBars::I1301_T1,
    );
    match &verdict {
        Ok(()) => println!(
            "# GATE PASS — search ≥ control + {:.1}pp margin held at matched bytes ({} vs {} freed), retention within the pre-registered bound",
            GateBars::I1301_T1.beat_control_pp,
            search_freed,
            control_bytes_freed,
        ),
        Err(reason) => println!(
            "# GATE REFUSAL — {reason} (bars: +{:.1}pp, retention ≤ max(1.0%, 2.5·SE)) — the lane closes loud, never a retune",
            GateBars::I1301_T1.beat_control_pp,
        ),
    }

    // ── the artifact + the plan sanity walk ────────────────────────────
    let artifact_mask = AllocMask::new(base_digest, budget, mask.rows)?;
    let packed = artifact_mask.pack(None)?;
    let decoded = decode(&packed, &base_digest, None)?;
    let mut index = BTreeMap::new();
    for ut in &uts {
        index.insert(
            ut.name.clone(),
            TensorIndexEntry {
                group_count: ut.groups as u32,
                row_count: ut.rows as u32,
                ggml_type: ut.base_code as u8,
            },
        );
    }
    let planned = plan(&decoded, &index)?;
    println!(
        "# artifact: {} ({} bytes, digest {}, plan edits {} noop-tiers {})",
        args.out,
        packed.len(),
        hex(&blake3::hash(&packed).into()),
        planned.edit_count(),
        planned.noop_rows,
    );
    std::fs::write(&args.out, &packed).with_context(|| format!("write {}", args.out))?;

    provenance("end");
    println!("# wall: {:.1} s", t_start.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod control_scan_tests {
    //! The capture-bug class regression (Bench 1300 addendum 2): the
    //! scan's running state must carry the DELTA. The bug compared the
    //! next delta against the stored FREED total (always-true: bytes
    //! dwarf deltas) and degenerated to last-wins — attempts 7/8 picked
    //! the window extreme 796 (delta 578,560) over the true argmin 784
    //! (delta 7,168). These tests pin correct behavior on hand-computed
    //! synthetic curves with the same shape.

    use super::*;

    // Hand-built UtTensors bypass under_test_set: name/layer/field are
    // identity fillers; groups × cols × ROWS_PER_GROUP drive group_bytes
    // through the real GgmlType math.
    fn ut(name: &str, cols: usize, groups: usize) -> UtTensor {
        UtTensor {
            name: name.to_string(),
            layer: 0,
            field: FfnField::Gate,
            rows: groups * ROWS_PER_GROUP,
            cols,
            base_code: 8, // Q8_0
            groups,
        }
    }

    fn freed_of(uts: &[UtTensor], tier: u32, num: u64) -> u64 {
        control_cut(uts, tier, num).unwrap().0
    }

    #[test]
    fn scan_picks_true_argmin_not_last_wins() {
        // Mixed per-group deltas (gate cols=1024 vs down cols=3584 give
        // different group sizes through the real Q8_0/Q6_K math) —
        // enough groups for a zig-zag curve with a well-separated argmin.
        // The target sits near a low-delta lattice point while the
        // window's LAST num frees the most; under the capture bug the
        // scan returns that last num (always-true comparison), never the
        // argmin.
        let uts = [ut("a", 1024, 96), ut("b", 1024, 96), ut("c", 3584, 32)];
        let tier = Q6K_CODE;
        let mut num0 = 300u64;
        let mut lo = num0.saturating_sub(8).max(1);
        let mut hi = (num0 + 8).min(CONTROL_DEN);
        let mut best_freed = (lo..=hi).map(|n| freed_of(&uts, tier, n)).min().unwrap();
        while freed_of(&uts, tier, hi) == best_freed {
            num0 += 1;
            lo = num0.saturating_sub(8).max(1);
            hi = (num0 + 8).min(CONTROL_DEN);
            best_freed = (lo..=hi).map(|n| freed_of(&uts, tier, n)).min().unwrap();
        }
        let target = best_freed;
        let lo = num0.saturating_sub(8).max(1);
        let hi = (num0 + 8).min(CONTROL_DEN);
        // The target sits exactly ON the window's minimum-freed lattice
        // point: the argmin is that point at delta 0, and the last num's
        // delta is the curve's local spread — strictly worse (the fixture
        // is non-degenerate exactly when the spread is nonzero, asserted
        // below; if the last num IS the min point, shift num0).
        let best_freed = (lo..=hi).map(|n| freed_of(&uts, tier, n)).min().unwrap();
        let target = best_freed;

        // Ground truth: reference argmin with an explicit best-delta
        // variable (the correct pattern the capture bug skipped).
        let mut best: Option<(u64, u64)> = None; // (num, delta)
        for num in lo..=hi {
            let d = freed_of(&uts, tier, num).abs_diff(target);
            if best.map_or(true, |(_, bd)| d < bd) {
                best = Some((num, d));
            }
        }
        let (want_num, want_delta) = best.unwrap();
        // The bug's signature makes the fixture non-degenerate: under
        // last-wins the pick would be `hi`, whose delta must be strictly
        // worse than the argmin's.
        let d_last = freed_of(&uts, tier, hi).abs_diff(target);
        assert!(
            d_last > want_delta,
            "fixture degenerate: last num's delta {d_last} not worse than argmin's {want_delta}"
        );

        let (got_num, got_freed, _plan) = control_scan(&uts, tier, num0, target).unwrap();
        assert_eq!(got_num, want_num, "scan must pick the window's true argmin");
        assert_eq!(got_freed, freed_of(&uts, tier, want_num));
    }

    #[test]
    fn scan_tie_keeps_lowest_num() {
        // The tie law (the real curve ties 784/789 at delta 7,168; the
        // canonical rule is lowest-first) pinned structurally: over every
        // window whose target sits exactly on a lattice point, the scan
        // must return the LOWEST num at the best-freed value — under the
        // capture bug the pick is the window's last num regardless.
        let uts = [ut("a", 1024, 96), ut("b", 3584, 32)];
        let tier = Q6K_CODE;
        let mut checked = 0usize;
        for num0 in 10..=(CONTROL_DEN - 10) {
            let target = freed_of(&uts, tier, num0);
            let lo = num0.saturating_sub(8).max(1);
            let hi = (num0 + 8).min(CONTROL_DEN);
            let best_freed = (lo..=hi).map(|n| freed_of(&uts, tier, n)).min().unwrap();
            if target != best_freed {
                continue; // only windows where num0 sits ON the best point
            }
            let lowest_at_best = (lo..=hi)
                .filter(|n| freed_of(&uts, tier, *n) == best_freed)
                .min()
                .unwrap();
            let (got_num, got_freed, _plan) = control_scan(&uts, tier, num0, target).unwrap();
            assert_eq!(
                got_num, lowest_at_best,
                "tie at num0={num0} must pick the lowest num"
            );
            assert_eq!(got_freed, best_freed);
            checked += 1;
        }
        assert!(
            checked >= 3,
            "fixture degenerate: only {checked} on-point windows found"
        );
    }
}
