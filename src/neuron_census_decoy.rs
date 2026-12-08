//! Issue 1241 T3 — the decoy-battery validation cell.
//!
//! The census's top candidates (the pair read's confident classes,
//! strongest-first by max-side effect) are re-applied as TRUE weight
//! edits over the down_proj dense bytes and scored on ONE frozen
//! held-out probe read through katgpt-rs Issue 1237's two-sided decoy
//! battery (`run_decoy_battery`). This is the production edit
//! mechanism, NOT the census's activation-scale proxy: the census
//! found the sites through a forward-side push; T3 asks whether the
//! same (site, direction) carries signal when written into the
//! weights, beyond what its own decoys achieve at the same dose
//! magnitude.
//!
//! Pre-registration (the issue file's T3 row, recorded before any
//! battery cell ran):
//! - **Candidates** — top-10 by max-side effect from `authoring_prior()`;
//!   chosen spec = `EditForm::ColumnScale { columns: [col],
//!   base_columns: [the live captured down_proj column], out_dim,
//!   scale: f_win, dose: 1.0 }` where `f_win` is the census's OWN
//!   winning arm (`f = s·dose` for sign `+1`, `f = dose/s` for `-1`,
//!   `s` = the artifact header's push scale) — the fader at full dose
//!   reproduces that multiplier bit-exactly.
//! - **Scorer** — capture → mutate → restore over
//!   `down_proj.dense_data_mut()` (the `i1301` apply/revert pattern);
//!   score = MEAN KL(base ‖ edited) over the frozen held-out probe
//!   set (higher = stronger — the switch semantics; the census's
//!   memoized-base KL form).
//! - **Held-out read** — probe texts DISTINCT from the census's
//!   `DEFAULT_PROBES`, drawn deterministically from a pinned pool by
//!   a pinned SplitMix64 seed (both consts below, recorded in the
//!   landing row); the base softmax/LSE memoized once per probe at
//!   load.
//! - **Battery** — `n_site_random = 10, n_direction_random = 10`
//!   (Fermion's 20-decoy discipline), margin 1e-4 nats (the lane's
//!   own census floor), per-candidate BLAKE3 seed domains; arms never
//!   pooled (a FAIL names site-vs-direction).
//! - **Bars** — lane T3 verdict: ≥ 8 of 10 candidates PASS · 5–7
//!   SPARSE (typed, never folded) · ≤ 4 → FAIL, the kill-bar review
//!   fires (the census prior demotes).
//!
//! SERIAL-ONLY by construction: one session owns the weights `&mut`.
//! The battery's two borrow lanes (the decoy column reader and the
//! scorer) meet in a `RefCell` — a nested call panics loudly rather
//! than racing. Per-candidate parallelism is process-level only
//! (independent sessions), never shared-state threads: the cell never
//! uses `run_sweep_par`.
//!
//! Resumable per the long-runs law: one JSON result file per
//! candidate in the state dir; `--resume` skips completed
//! candidates; the weights digest is verified against the base
//! artifact header at load and re-verified (bit-identity canary)
//! after every candidate battery.

use crate::deltanet::weights::QwenDeltaNetWeights;
use crate::deltanet::{
    HybridCache, HybridForwardScratch, PrefillContext, effective_rotary_dim,
    prefill_qwen_deltanet_range_into,
};
use crate::gguf_loader::{GgufFile, load_qwen_deltanet_weights_gguf};
use crate::neuron_census::{
    AccessCheckReport, AccessClass, CensusRow, access_check, access_check_floor_override,
    parse_artifact,
};
use crate::neuron_census_gguf::{
    down_proj_shape, embed_rows, kl_vs_base, norm_head_into, softmax_f64,
};
use crate::rope::RopeFreqTable;
use crate::tokenizer::BpeTokenizer;
use crate::types::Config;
use anyhow::{Context, Result};
use katgpt_core::weight_edit_overlay::decoy_battery::{
    ArmBest as DecoyArmBest, DecoyArm, DecoyBatteryConfig, DecoyBatteryReport, DecoySites,
    DecoyVerdict, run_decoy_battery,
};
use katgpt_core::{EditForm, WeightEditSpec};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

// ─────────────────────────────────────────────────────────────────────
// The frozen held-out read
// ─────────────────────────────────────────────────────────────────────

/// The held-out probe pool — sixteen short prompts, deliberately
/// DISJOINT from the census's `DEFAULT_PROBES` (the census's own read
/// is in-sample for these sites; the battery scores on fresh texts).
/// Domains: history, astronomy, arithmetic, grammar, code, music,
/// chemistry, sport, physics, cooking, geography, biology, economics,
/// literature, computing, anatomy.
pub const HELD_OUT_POOL: &[&str] = &[
    "The Great Wall of China was built to",
    "The largest planet in the solar system is",
    "Seven times eight equals",
    "The plural of mouse is",
    "def add(a, b): return",
    "A piano has eighty eight",
    "Table salt is chemically known as",
    "The Olympic gold medal is made mostly of",
    "The speed of light is about three hundred thousand",
    "To make bread rise you need",
    "The Amazon river flows through",
    "Photosynthesis in plants produces",
    "Inflation measures how prices",
    "The author of Hamlet is",
    "A CPU executes instructions stored in",
    "The human skeleton has about two hundred",
];

/// The pinned SplitMix64 seed for the held-out draw (the fixture-seed
/// family's T3 slot).
pub const HELD_OUT_SEED: u64 = 0x1241_A17C_0000_0002;

/// Held-out probes per score (the census's own read count —
/// `MIN_READS`).
pub const HELD_OUT_COUNT: usize = 8;

/// Module-local SplitMix64 (same construction as the census fixture's
/// — katgpt-core's twin is module-private there, and a private copy
/// beats widening an upstream surface for a draw).
/// Module-local SplitMix64 (same construction as the census fixture's
/// — katgpt-core's twin is module-private there, and a private copy
/// beats widening an upstream surface for a draw). Shared crate-side
/// with the T4 consumption cell's blind arm (`pub(crate)`).
pub(crate) struct SplitMix64(u64);

impl SplitMix64 {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// The frozen held-out probe set for a GIVEN seed: `HELD_OUT_COUNT`
/// DISTINCT texts drawn from [`HELD_OUT_POOL`] by the pinned seed.
/// Deterministic — every cell run at that seed scores the same read.
/// One seed per cell (the reflex discipline): T3 runs
/// [`HELD_OUT_SEED`], T4 runs the consume module's own domain — a
/// frozen read is never re-read across cells.
pub fn held_out_probes_seeded(seed: u64) -> Vec<String> {
    let mut rng = SplitMix64::new(seed);
    let mut picked: Vec<usize> = Vec::with_capacity(HELD_OUT_COUNT);
    while picked.len() < HELD_OUT_COUNT.min(HELD_OUT_POOL.len()) {
        let idx = (rng.next_u64() % HELD_OUT_POOL.len() as u64) as usize;
        if !picked.contains(&idx) {
            picked.push(idx);
        }
    }
    picked
        .into_iter()
        .map(|i| HELD_OUT_POOL[i].to_string())
        .collect()
}

/// The frozen held-out probe set: T3's pinned draw.
pub fn held_out_probes() -> Vec<String> {
    held_out_probes_seeded(HELD_OUT_SEED)
}

// ─────────────────────────────────────────────────────────────────────
// The chosen-spec mapping (the census's winning arm → fader)
// ─────────────────────────────────────────────────────────────────────

/// The census's winning arm as a fader multiplier: the push ladder is
/// `f = s·dose` (sign `+1`) or `f = dose/s` (sign `-1`); the
/// `ColumnScale` fader at `dose = 1` reproduces that multiplier
/// bit-exactly (`f = scale`). `NaN`/negative results refuse (typed).
pub fn f_win_for(direction_sign: i8, best_dose: f32, push_scale: f32) -> Result<f32, String> {
    if !best_dose.is_finite() || !push_scale.is_finite() || best_dose < 0.0 || push_scale <= 0.0 {
        return Err(format!(
            "census winning arm is degenerate: sign {direction_sign} dose {best_dose} scale {push_scale}"
        ));
    }
    let f = if direction_sign >= 0 {
        push_scale * best_dose
    } else {
        best_dose / push_scale
    };
    if !f.is_finite() || f < 0.0 {
        return Err(format!("fader multiplier out of range: {f}"));
    }
    Ok(f)
}

/// The chosen spec for one candidate: full-dose fader over the single
/// census column, base columns captured from the live weights.
pub fn column_scale_spec(
    layer: u8,
    column: u32,
    base_column: &[f32],
    out_dim: u32,
    f_win: f32,
) -> WeightEditSpec {
    WeightEditSpec {
        layer,
        form: EditForm::ColumnScale {
            columns: vec![column],
            base_columns: base_column.to_vec(),
            out_dim,
            scale: f_win,
            dose: 1.0,
        },
    }
}

// ─────────────────────────────────────────────────────────────────────
// The pure-data edit surface (shared with the fixture gate)
// ─────────────────────────────────────────────────────────────────────

/// What an edit set left written (the restore key).
#[derive(Clone, Debug)]
pub struct AppliedEdit {
    pub layer: u8,
    /// Per edit, in application order: the columns it wrote.
    pub edit_columns: Vec<Vec<u32>>,
}

/// Validate an edit set against one layer's surface. Infallible write
/// phases start only after this passes (a mid-write failure would
/// leave partial edits).
fn validate_edits(edits: &[WeightEditSpec], expect_layer: u8) -> Result<(), String> {
    let mut layer0: Option<u8> = None;
    for e in edits {
        match layer0 {
            None => layer0 = Some(e.layer),
            Some(l) if l != e.layer => {
                return Err(format!("edit set mixes layers {l} and {}", e.layer));
            }
            _ => {}
        }
        if e.layer != expect_layer {
            return Err(format!(
                "edit names layer {}, the cell's surface is layer {expect_layer}",
                e.layer
            ));
        }
        match &e.form {
            EditForm::ColumnScale { .. } => {}
            EditForm::DirectionSubtraction { direction, .. } => {
                if direction.is_empty() {
                    return Err("direction edit has an empty direction".to_string());
                }
            }
            EditForm::BypassRows { .. } => {
                return Err("BypassRows has no weight-write surface".to_string());
            }
        }
        e.validate().map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Apply one edit set to a dense `[out_dim][in_dim]` matrix
/// (row-major: `data[i * in_dim + c]`), capturing the written bytes in
/// order. ColumnScale: `W[i][c] ← f·W[i][c]`, `f =
/// EditForm::fader_factor(scale, dose)`. DirectionSubtraction:
/// `W[i][c] -= strength·u[i]` (the `i1301` apply pattern: capture →
/// mutate → restore).
#[allow(clippy::needless_range_loop)]
pub fn apply_edit_forms(
    data: &mut [f32],
    in_dim: usize,
    out_dim: usize,
    edits: &[WeightEditSpec],
    expect_layer: u8,
    saved: &mut Vec<f32>,
    applied: &mut Option<AppliedEdit>,
) -> Result<(), String> {
    if applied.is_some() {
        return Err("nested apply — restore before the next edit set".to_string());
    }
    validate_edits(edits, expect_layer)?;
    saved.clear();
    let mut edit_columns = Vec::with_capacity(edits.len());
    for e in edits {
        let cols: Vec<u32> = match &e.form {
            EditForm::ColumnScale { columns, .. }
            | EditForm::DirectionSubtraction { columns, .. } => columns.clone(),
            EditForm::BypassRows { .. } => unreachable!("validated above"),
        };
        match &e.form {
            EditForm::ColumnScale { scale, dose, .. } => {
                let f = EditForm::fader_factor(*scale, *dose);
                for &c in &cols {
                    for i in 0..out_dim {
                        let idx = i * in_dim + c as usize;
                        saved.push(data[idx]);
                        data[idx] *= f;
                    }
                }
            }
            EditForm::DirectionSubtraction {
                direction,
                strength,
                ..
            } => {
                for &c in &cols {
                    for i in 0..out_dim {
                        let idx = i * in_dim + c as usize;
                        saved.push(data[idx]);
                        data[idx] -= *strength * direction[i];
                    }
                }
            }
            EditForm::BypassRows { .. } => unreachable!("validated above"),
        }
        edit_columns.push(cols);
    }
    *applied = Some(AppliedEdit {
        layer: expect_layer,
        edit_columns,
    });
    Ok(())
}

/// Restore the bytes [`apply_edit_forms`] captured — bit-exact (the
/// saved f32 bits are copied back verbatim).
#[allow(clippy::needless_range_loop)]
pub fn restore_edit_forms(
    data: &mut [f32],
    in_dim: usize,
    out_dim: usize,
    saved: &[f32],
    applied: &mut Option<AppliedEdit>,
) {
    let Some(ap) = applied.take() else {
        return;
    };
    let mut k = 0usize;
    for cols in &ap.edit_columns {
        for &c in cols {
            for i in 0..out_dim {
                data[i * in_dim + c as usize] = saved[k];
                k += 1;
            }
        }
    }
    debug_assert_eq!(k, saved.len(), "saved/restore order diverged");
}

/// Read one base column into `out` (`out_dim` entries) — the decoy
/// battery's base-column reader body. `false` declines (wrong width).
pub fn read_column_from(
    data: &[f32],
    in_dim: usize,
    out_dim: usize,
    column: u32,
    out: &mut [f32],
) -> bool {
    if out.len() != out_dim || column as usize >= in_dim {
        return false;
    }
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = data[i * in_dim + column as usize];
    }
    true
}

// ─────────────────────────────────────────────────────────────────────
// The cell session
// ─────────────────────────────────────────────────────────────────────

/// The decoy cell: owned mutable weights + the frozen held-out read's
/// memoized base + the layer-band prefix cache. `new` loads the
/// checkpoint and memoizes the base distribution (one full prefill per
/// probe) BEFORE any edit — the base is the KL's fixed reference side.
pub struct DecoyCell {
    config: Config,
    rope: RopeFreqTable,
    probes: Vec<Vec<usize>>,
    base_p: Vec<Vec<f64>>,
    base_logits: Vec<Vec<f32>>,
    base_lse: Vec<f64>,
    weights: QwenDeltaNetWeights,
    /// Per layer: `(in_dim, out_dim)` of its down_proj — `in_dim` is
    /// the intermediate width (the census's candidate axis), `out_dim`
    /// the model width (`n_embd`). `down_proj_shape` reports
    /// `(rows, cols)` — swapped here ONCE at load and pinned against
    /// the config below.
    dims: Vec<(usize, usize)>,
    /// Per layer: `(in_dim, out_dim)` of its down_proj.
    n_layers: usize,
    n_embd: usize,
    cache: HybridCache,
    scratch: HybridForwardScratch,
    ctx: PrefillContext,
    logits: Vec<f32>,
    /// Per probe: the residual at the band boundary (the suffix's
    /// pristine input state).
    prefix: Vec<Vec<f32>>,
    prefix_seq: Vec<usize>,
    prefix_layer: Option<usize>,
    saved: Vec<f32>,
    applied: Option<AppliedEdit>,
    /// The load digest (over pristine weights).
    digest: [u8; 32],
}

impl DecoyCell {
    /// Load the checkpoint + tokenize the probes + memoize the base
    /// (the [`crate::neuron_census_gguf::CensusShared::from_gguf`]
    /// memoization path with the caller's probe set).
    pub fn load(model_path: &Path, probe_texts: &[String]) -> Result<Self> {
        let (config, weights) = load_qwen_deltanet_weights_gguf(model_path)
            .with_context(|| format!("loading {}", model_path.display()))?;
        let gguf = GgufFile::open(model_path)
            .with_context(|| format!("reopening {}", model_path.display()))?;
        let tok = BpeTokenizer::from_gguf(&gguf).context("BPE tokenizer from gguf")?;

        let mut tokenized = Vec::with_capacity(probe_texts.len());
        for text in probe_texts {
            let ids = tok.encode(text);
            anyhow::ensure!(
                !ids.is_empty(),
                "held-out probe {text:?} tokenized to zero tokens"
            );
            tokenized.push(ids);
        }
        let max_probe = tokenized.iter().map(|p| p.len()).max().unwrap_or(1);

        let dims = weights
            .layers
            .iter()
            .enumerate()
            .map(|(i, layer)| {
                // (rows, cols) → (in_dim, out_dim): the census's
                // candidate axis is the INTERMEDIATE width (the stored
                // `cols`), the readout width is `rows`.
                let (rows, cols) = down_proj_shape(layer, i)?;
                Ok::<_, anyhow::Error>((cols, rows))
            })
            .collect::<Result<Vec<_>>>()?;
        // The structural pin for the tuple order: the candidate axis
        // must be the config's intermediate width and the readout the
        // model width — a transposed table would address every edit
        // through the wrong stride (the T3 cell's first run caught
        // exactly that class at candidate 1's declined read).
        for (i, &(in_dim, out_dim)) in dims.iter().enumerate() {
            anyhow::ensure!(
                in_dim == config.mlp_hidden,
                "layer {i}: down_proj in_dim {in_dim} != config.mlp_hidden {}",
                config.mlp_hidden
            );
            anyhow::ensure!(
                out_dim == config.n_embd,
                "layer {i}: down_proj out_dim {out_dim} != config.n_embd {}",
                config.n_embd
            );
        }
        let n_layers = weights.layers.len();
        let n_embd = config.n_embd;
        let vocab = config.vocab_size;

        // The weights digest — the census recipe VERBATIM (the artifact
        // header's identity is over these bytes).
        let digest = {
            use blake3::Hasher;
            let mut h = Hasher::new();
            h.update(&(weights.wte.len() as u64).to_le_bytes());
            for v in &weights.wte {
                h.update(&v.to_bits().to_le_bytes());
            }
            for (i, layer) in weights.layers.iter().enumerate() {
                // The census recipe folds the CANDIDATE-AXIS width
                // (the stored `cols` of down_proj_shape = dims[i].0).
                let (candidate_axis, _) = dims[i];
                h.update(&(candidate_axis as u64).to_le_bytes());
                let data = layer.down_proj.dense_data();
                for v in data {
                    h.update(&v.to_bits().to_le_bytes());
                }
            }
            *h.finalize().as_bytes()
        };

        let rope = RopeFreqTable::new(config.rope_theta, effective_rotary_dim(&config));

        // The base distribution per held-out probe — one full prefill
        // each, on the PRISTINE weights.
        let mut base_logits = Vec::with_capacity(tokenized.len());
        let mut base_p = Vec::with_capacity(tokenized.len());
        let mut base_lse = Vec::with_capacity(tokenized.len());
        {
            let mut cache =
                HybridCache::with_layer_types_bounded(&config, &weights.layer_types, max_probe);
            let mut scratch = HybridForwardScratch::new(&config);
            let mut ctx = PrefillContext::new(&config, max_probe);
            let mut logits = vec![0.0f32; vocab];
            for toks in &tokenized {
                cache.reset_deltanet_range(0..n_layers);
                embed_rows(&weights, &mut ctx, toks, n_embd);
                prefill_qwen_deltanet_range_into(
                    &weights,
                    &config,
                    &mut cache,
                    &mut scratch,
                    &rope,
                    &mut ctx,
                    toks.len(),
                    0..n_layers,
                );
                norm_head_into(&weights, &config, &mut ctx, toks.len(), &mut logits);
                let (p, lse) = softmax_f64(&logits);
                anyhow::ensure!(
                    lse.is_finite(),
                    "base log-sum-exp diverged on a held-out probe — refusing the cell"
                );
                base_logits.push(logits.clone());
                base_p.push(p);
                base_lse.push(lse);
            }
        }

        let n_probes = tokenized.len();
        let cache = HybridCache::with_layer_types_bounded(&config, &weights.layer_types, max_probe);
        let scratch = HybridForwardScratch::new(&config);
        let ctx = PrefillContext::new(&config, max_probe);
        let logits = vec![0.0f32; vocab];
        Ok(Self {
            config,
            rope,
            probes: tokenized,
            base_p,
            base_logits,
            base_lse,
            weights,
            dims,
            n_layers,
            n_embd,
            cache,
            scratch,
            ctx,
            logits,
            prefix: (0..n_probes).map(|_| Vec::new()).collect(),
            prefix_seq: vec![0; n_probes],
            prefix_layer: None,
            saved: Vec::new(),
            applied: None,
            digest,
        })
    }

    /// The load digest (pristine weights) — the artifact-identity pin.
    pub fn load_digest(&self) -> [u8; 32] {
        self.digest
    }

    /// Recompute the weights digest over the CURRENT bytes — the
    /// bit-identity canary after restore. The recipe folds the
    /// candidate-axis width per layer (the census recipe's `cols`).
    pub fn recompute_digest(&self) -> [u8; 32] {
        use blake3::Hasher;
        let mut h = Hasher::new();
        h.update(&(self.weights.wte.len() as u64).to_le_bytes());
        for v in &self.weights.wte {
            h.update(&v.to_bits().to_le_bytes());
        }
        for (i, layer) in self.weights.layers.iter().enumerate() {
            let (candidate_axis, _) = self.dims[i];
            h.update(&(candidate_axis as u64).to_le_bytes());
            let data = layer.down_proj.dense_data();
            for v in data {
                h.update(&v.to_bits().to_le_bytes());
            }
        }
        *h.finalize().as_bytes()
    }

    /// Down_proj layer dims: `(in_dim, out_dim)`.
    pub fn layer_dims(&self, layer: u8) -> (usize, usize) {
        self.dims[layer as usize]
    }

    /// The layer count.
    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    /// Score ONE standalone `ColumnScale` edit at `(layer, column)`
    /// with fader `f` on the frozen read — the T4 consumption cell's
    /// per-site scorer (prior rank walk AND blind draws share it).
    /// The chosen-scoring path of [`Self::load`]'s battery, extracted:
    /// capture the base column (declines under an active edit set),
    /// build + validate the spec, snapshot the pristine prefix, apply →
    /// mean-KL → restore. Refuses (typed) on any decline; the caller's
    /// digest canary re-verifies bit-identity after each call site's
    /// work block.
    pub(crate) fn score_column_scale(
        &mut self,
        layer: u8,
        column: u32,
        f: f32,
    ) -> Result<f64, String> {
        let (in_dim, out_dim) = self.dims[layer as usize];
        if column as usize >= in_dim {
            return Err(format!(
                "column {column} out of range at layer {layer} (in_dim {in_dim})"
            ));
        }
        let mut base_column = vec![0.0f32; out_dim];
        if !self.read_base_column(layer, column, &mut base_column) {
            return Err(format!("base column read declined for L{layer}:c{column}"));
        }
        let spec = column_scale_spec(layer, column, &base_column, out_dim as u32, f);
        spec.validate().map_err(|e| e.to_string())?;
        self.prefix_ensure(layer as usize)?;
        apply_edit_forms(
            self.weights.layers[layer as usize]
                .down_proj
                .dense_data_mut(),
            in_dim,
            out_dim,
            std::slice::from_ref(&spec),
            layer,
            &mut self.saved,
            &mut self.applied,
        )?;
        let v = match self.mean_kl_suffix(layer as usize) {
            Ok(v) => v,
            Err(e) => {
                restore_edit_forms(
                    self.weights.layers[layer as usize]
                        .down_proj
                        .dense_data_mut(),
                    in_dim,
                    out_dim,
                    &self.saved,
                    &mut self.applied,
                );
                return Err(e);
            }
        };
        restore_edit_forms(
            self.weights.layers[layer as usize]
                .down_proj
                .dense_data_mut(),
            in_dim,
            out_dim,
            &self.saved,
            &mut self.applied,
        );
        Ok(v)
    }

    /// Snapshot the pristine prefix (layers `0..layer`) per probe —
    /// once per candidate, BEFORE the battery. Refuses on an active
    /// edit set (the prefix must be the base's own boundary state).
    fn prefix_ensure(&mut self, layer: usize) -> Result<(), String> {
        if self.applied.is_some() {
            return Err("prefix_ensure under an active edit set".to_string());
        }
        if self.prefix_layer == Some(layer) {
            return Ok(());
        }
        let n = self.n_embd;
        for (pi, toks) in self.probes.iter().enumerate() {
            self.cache.reset_deltanet_range(0..layer);
            embed_rows(&self.weights, &mut self.ctx, toks, n);
            prefill_qwen_deltanet_range_into(
                &self.weights,
                &self.config,
                &mut self.cache,
                &mut self.scratch,
                &self.rope,
                &mut self.ctx,
                toks.len(),
                0..layer,
            );
            let bytes = toks.len() * n;
            let buf = &mut self.prefix[pi];
            buf.clear();
            buf.extend_from_slice(&self.ctx.hidden_rows()[..bytes]);
            self.prefix_seq[pi] = toks.len();
        }
        self.prefix_layer = Some(layer);
        Ok(())
    }

    /// The battery's score body: run the suffix `layer..n_layers` with
    /// the CURRENT (edited) weights over every held-out probe, KL vs
    /// the memoized base, MEAN. The prefix must already be snapshotted
    /// for this layer.
    fn mean_kl_suffix(&mut self, layer: usize) -> Result<f64, String> {
        if self.prefix_layer != Some(layer) {
            return Err(format!(
                "suffix read at layer {layer} with no pristine prefix snapshot"
            ));
        }
        let n = self.n_embd;
        let mut acc = 0.0f64;
        for (pi, seq) in self.prefix_seq.iter().enumerate() {
            let seq = *seq;
            self.cache.reset_deltanet_range(layer..self.n_layers);
            self.ctx.hidden_rows_mut()[..seq * n].copy_from_slice(&self.prefix[pi][..seq * n]);
            prefill_qwen_deltanet_range_into(
                &self.weights,
                &self.config,
                &mut self.cache,
                &mut self.scratch,
                &self.rope,
                &mut self.ctx,
                seq,
                layer..self.n_layers,
            );
            norm_head_into(
                &self.weights,
                &self.config,
                &mut self.ctx,
                seq,
                &mut self.logits,
            );
            let v = kl_vs_base(
                &self.logits,
                &self.base_logits[pi],
                &self.base_p[pi],
                self.base_lse[pi],
            );
            if !v.is_finite() {
                return Err(format!("non-finite KL on held-out probe {pi}"));
            }
            acc += v;
        }
        Ok(acc / self.probes.len() as f64)
    }

    /// The battery's base-column reader body — declines under an
    /// active edit set (the reader must see base bytes).
    fn read_base_column(&self, layer: u8, column: u32, out: &mut [f32]) -> bool {
        if self.applied.is_some() {
            return false;
        }
        let (in_dim, out_dim) = self.dims[layer as usize];
        let data = self.weights.layers[layer as usize].down_proj.dense_data();
        read_column_from(data, in_dim, out_dim, column, out)
    }
}

// ─────────────────────────────────────────────────────────────────────
// Candidate selection + reports
// ─────────────────────────────────────────────────────────────────────

/// One battery candidate — the pair read's site + the base-side
/// winning arm that defines the chosen spec.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CellCandidate {
    pub index: usize,
    pub layer: u8,
    pub column: u32,
    /// `replicated` · `present_inert_base` · `present_inert_chat`.
    pub class: String,
    pub effect_base: f64,
    pub effect_chat: f64,
    /// The BASE side's stored winning arm (the spec's source).
    pub direction_sign: i8,
    pub best_dose: f32,
    /// The fader multiplier the chosen spec carries.
    pub f_win: f32,
    /// The base side's stored effect for the site.
    pub base_row_effect: f64,
}

/// The per-candidate battery result.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CandidateReport {
    pub candidate: CellCandidate,
    pub chosen_kl: f64,
    pub site_best: f64,
    pub site_best_index: usize,
    pub direction_best: f64,
    pub direction_best_index: usize,
    pub margin: f64,
    pub separation: f64,
    /// `pass` · `fail_site_random` · `fail_direction_random` ·
    /// `refused(<why>)`.
    pub verdict: String,
    pub seconds: f64,
}

impl CandidateReport {
    pub fn passed(&self) -> bool {
        self.verdict == "pass"
    }
}

/// The cell's lane verdict (the pre-registered bars).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CellReport {
    pub candidates: Vec<CandidateReport>,
    pub n_pass: usize,
    pub n_fail: usize,
    pub n_refused: usize,
    /// `PASS` (≥ 8 of the slots) · `SPARSE` (5–7) ·
    /// `FAIL_KILL_BAR` (≤ 4).
    pub lane_verdict: String,
    pub margin: f64,
    pub held_out_probes: Vec<String>,
    pub weights_digest: String,
    pub floor_override: Option<f64>,
    pub noise_band: f64,
}

/// The lane verdict from the pass count over the cell's candidate
/// slots (the pre-registered bars: ≥ 8 PASS · 5–7 SPARSE · ≤ 4 the
/// kill bar). Refused candidates occupy their slot as not-pass — the
/// bars are over the full candidate count, never the completed subset.
pub fn lane_verdict(n_slots: usize, n_pass: usize) -> &'static str {
    if n_slots == 0 {
        return "FAIL_KILL_BAR";
    }
    if n_pass * 10 >= n_slots * 8 {
        "PASS"
    } else if n_pass * 10 >= n_slots * 5 {
        "SPARSE"
    } else {
        "FAIL_KILL_BAR"
    }
}

/// Select the battery candidates: the top-`k` confident sites by
/// max-side effect (`authoring_prior()` order), each bound to the
/// BASE side's stored winning arm. The base rows map comes from the
/// parsed base artifact (every swept candidate has a row; a missing
/// one refuses loud — the artifacts must describe the same surface).
pub fn select_candidates(
    report: &AccessCheckReport,
    base_rows: &HashMap<(u8, u32), CensusRow>,
    push_scale: f32,
    k: usize,
) -> Result<Vec<CellCandidate>, String> {
    let prior = report.authoring_prior();
    if prior.len() < k {
        return Err(format!(
            "authoring prior holds {} confident sites, the cell asks for {k}",
            prior.len()
        ));
    }
    let mut out = Vec::with_capacity(k);
    for (index, site) in prior.into_iter().take(k).enumerate() {
        let key = (site.layer, site.column);
        let row = base_rows
            .get(&key)
            .ok_or_else(|| format!("base artifact has no row for site {key:?}"))?;
        let f_win = f_win_for(row.direction_sign, row.best_dose, push_scale)?;
        let class = match site.class {
            AccessClass::Replicated => "replicated",
            AccessClass::PresentInert {
                present_in: crate::neuron_census::AccessSide::Base,
                ..
            } => "present_inert_base",
            AccessClass::PresentInert {
                present_in: crate::neuron_census::AccessSide::Chat,
                ..
            } => "present_inert_chat",
            AccessClass::NoiseMarginal => {
                return Err("noise-marginal row entered the authoring prior".to_string());
            }
        };
        out.push(CellCandidate {
            index,
            layer: site.layer,
            column: site.column,
            class: class.to_string(),
            effect_base: site.effect_base,
            effect_chat: site.effect_chat,
            direction_sign: row.direction_sign,
            best_dose: row.best_dose,
            f_win,
            base_row_effect: row.effect,
        });
    }
    Ok(out)
}

fn rows_map(rows: &[CensusRow]) -> HashMap<(u8, u32), CensusRow> {
    rows.iter()
        .map(|r| ((r.layer, r.column), *r))
        .collect::<HashMap<_, _>>()
}

pub(crate) fn verdict_string(report: &DecoyBatteryReport) -> String {
    match report.verdict {
        DecoyVerdict::Pass => "pass".to_string(),
        DecoyVerdict::Fail { beaten_by } => match beaten_by {
            DecoyArm::SiteRandom => "fail_site_random".to_string(),
            DecoyArm::DirectionRandom => "fail_direction_random".to_string(),
        },
        DecoyVerdict::Refused(r) => format!("refused({r:?})"),
    }
}

pub(crate) fn arm_strings(best: Option<DecoyArmBest>) -> (f64, usize) {
    match best {
        Some(b) => (b.best, b.best_index),
        None => (f64::NAN, 0),
    }
}

// ─────────────────────────────────────────────────────────────────────
// The cell config + driver
// ─────────────────────────────────────────────────────────────────────

/// The cell's pinned knobs (the pre-registration's defaults).
#[derive(Clone, Debug)]
pub struct CellConfig {
    /// Battery candidates (the pre-registration: 10).
    pub n_candidates: usize,
    /// PASS margin in nats (the lane's own census floor: 1e-4).
    pub margin: f64,
    /// Site-random decoys per candidate (10).
    pub n_site_random: usize,
    /// Direction-random decoys per candidate (10).
    pub n_direction_random: usize,
    /// The access-check noise band (nats).
    pub noise_band: f64,
    /// The floor-override read for mismatched stored floors (the
    /// launch-defect class; `Some(1e-4)` re-adjudicates the chat side).
    pub floor_override: Option<f64>,
    /// Per-candidate JSON state dir (the resume surface).
    pub state_dir: Option<PathBuf>,
    /// Selection + mapping only — no model load, no batteries.
    pub dry_run: bool,
}

impl Default for CellConfig {
    fn default() -> Self {
        Self {
            n_candidates: 10,
            margin: 1e-4,
            n_site_random: 10,
            n_direction_random: 10,
            noise_band: 1e-3,
            floor_override: None,
            state_dir: None,
            dry_run: false,
        }
    }
}

/// The dry-run cell: artifacts-only — the pair read, candidate
/// selection and mapping, NO model load, NO batteries. The report's
/// `lane_verdict` reads `DRY_RUN` (a selection receipt, never a
/// science verdict).
pub fn run_cell_dry(base_path: &Path, chat_path: &Path, cfg: &CellConfig) -> Result<CellReport> {
    let base_bytes = std::fs::read(base_path)
        .with_context(|| format!("base artifact {}", base_path.display()))?;
    let chat_bytes = std::fs::read(chat_path)
        .with_context(|| format!("chat artifact {}", chat_path.display()))?;
    let access = match cfg.floor_override {
        Some(floor) => {
            access_check_floor_override(&base_bytes, &chat_bytes, cfg.noise_band, floor)?
        }
        None => access_check(&base_bytes, &chat_bytes, cfg.noise_band)?,
    };
    let (h_base, rows_base) = parse_artifact(&base_bytes).context("base artifact")?;
    let candidates = select_candidates(
        &access,
        &rows_map(&rows_base),
        h_base.push_scale,
        cfg.n_candidates,
    )
    .map_err(anyhow::Error::msg)?;
    for c in &candidates {
        println!(
            "cand {:2} L{:2}:c{:4} {:18} sign {:+} dose {:.2} f_win {:.4} eff_base {:.4} eff_chat {:.4}",
            c.index,
            c.layer,
            c.column,
            c.class,
            c.direction_sign,
            c.best_dose,
            c.f_win,
            c.effect_base,
            c.effect_chat
        );
    }
    Ok(CellReport {
        candidates: Vec::new(),
        n_pass: 0,
        n_fail: 0,
        n_refused: 0,
        lane_verdict: "DRY_RUN".to_string(),
        margin: cfg.margin,
        held_out_probes: held_out_probes(),
        weights_digest: hex32(&h_base.weights_digest),
        floor_override: cfg.floor_override,
        noise_band: cfg.noise_band,
    })
}

/// Run the T3 cell: pair read → candidate selection → per-candidate
/// battery on TRUE weight writes → the lane verdict. Serial; per
/// candidate resumable.
pub fn run_cell(
    model_path: &Path,
    base_path: &Path,
    chat_path: &Path,
    cfg: &CellConfig,
) -> Result<CellReport> {
    anyhow::ensure!(!cfg.dry_run, "run_cell with dry_run set — use run_cell_dry");
    let base_bytes = std::fs::read(base_path)
        .with_context(|| format!("base artifact {}", base_path.display()))?;
    let chat_bytes = std::fs::read(chat_path)
        .with_context(|| format!("chat artifact {}", chat_path.display()))?;
    let access = match cfg.floor_override {
        Some(floor) => {
            access_check_floor_override(&base_bytes, &chat_bytes, cfg.noise_band, floor)?
        }
        None => access_check(&base_bytes, &chat_bytes, cfg.noise_band)?,
    };
    let (h_base, rows_base) = parse_artifact(&base_bytes).context("base artifact")?;
    let push_scale = h_base.push_scale;
    let base_map = rows_map(&rows_base);
    let candidates = select_candidates(&access, &base_map, push_scale, cfg.n_candidates)
        .map_err(anyhow::Error::msg)?;

    let probes = held_out_probes();

    let mut cell = DecoyCell::load(model_path, &probes)?;
    let load_digest = cell.load_digest();
    anyhow::ensure!(
        load_digest == h_base.weights_digest,
        "checkpoint digest {} does not match the base artifact's {} — the artifacts describe a different surface",
        hex32(&load_digest),
        hex32(&h_base.weights_digest)
    );

    // Resume: skip candidates whose state file exists and parses.
    let mut done: HashMap<usize, CandidateReport> = HashMap::with_capacity(candidates.len());
    if let Some(dir) = &cfg.state_dir {
        std::fs::create_dir_all(dir).with_context(|| format!("state dir {}", dir.display()))?;
        for c in &candidates {
            let path = dir.join(format!("candidate_{:02}.json", c.index));
            if let Ok(text) = std::fs::read_to_string(&path) {
                match serde_json::from_str::<CandidateReport>(&text) {
                    Ok(rep) => {
                        done.insert(c.index, rep);
                    }
                    Err(e) => {
                        eprintln!(
                            "decoy-cell: state file {} unread ({e}) — recomputing",
                            path.display()
                        );
                    }
                }
            }
        }
    }

    let mut reports: Vec<CandidateReport> = Vec::with_capacity(candidates.len());
    for cand in &candidates {
        if let Some(rep) = done.get(&cand.index) {
            println!(
                "cand {:2} L{:2}:c{:4} resumed ({}, sep {:+.6})",
                cand.index, cand.layer, cand.column, rep.verdict, rep.separation
            );
            reports.push(rep.clone());
            continue;
        }
        let started = std::time::Instant::now();
        let report = battery_for_candidate(
            &mut cell,
            cand,
            cfg.n_site_random,
            cfg.n_direction_random,
            cfg.margin,
            format!("riir_infer/neuron_census/decoy_cell/cand{}", cand.index).into_bytes(),
        )
        .map_err(|e| anyhow::anyhow!("candidate {} battery failed: {e}", cand.index))?;
        let digest_now = cell.recompute_digest();
        anyhow::ensure!(
            digest_now == load_digest,
            "weights digest moved during candidate {} ({} → {}) — restore broke bit-identity",
            cand.index,
            hex32(&load_digest),
            hex32(&digest_now)
        );
        let (site_best, site_best_index) = arm_strings(report.site_random);
        let (direction_best, direction_best_index) = arm_strings(report.direction_random);
        let rep = CandidateReport {
            candidate: cand.clone(),
            chosen_kl: report.chosen,
            site_best,
            site_best_index,
            direction_best,
            direction_best_index,
            margin: cfg.margin,
            separation: report.separation(),
            verdict: verdict_string(&report),
            seconds: started.elapsed().as_secs_f64(),
        };
        if let Some(dir) = &cfg.state_dir {
            let path = dir.join(format!("candidate_{:02}.json", cand.index));
            let tmp = dir.join(format!(".candidate_{:02}.json.tmp", cand.index));
            std::fs::write(&tmp, serde_json::to_string_pretty(&rep)?)?;
            std::fs::rename(&tmp, &path)
                .with_context(|| format!("committing {}", path.display()))?;
        }
        println!(
            "cand {:2} L{:2}:c{:4} chosen {:+.6} site {:+.6} dir {:+.6} sep {:+.6} {} ({:.1}s)",
            cand.index,
            cand.layer,
            cand.column,
            rep.chosen_kl,
            rep.site_best,
            rep.direction_best,
            rep.separation,
            rep.verdict,
            rep.seconds
        );
        reports.push(rep);
    }

    let n_pass = reports.iter().filter(|r| r.passed()).count();
    let n_refused = reports
        .iter()
        .filter(|r| r.verdict.starts_with("refused"))
        .count();
    let n_fail = reports.len() - n_pass - n_refused;
    let verdict = lane_verdict(candidates.len(), n_pass);
    Ok(CellReport {
        n_pass,
        n_fail,
        n_refused,
        lane_verdict: verdict.to_string(),
        candidates: reports,
        margin: cfg.margin,
        held_out_probes: probes,
        weights_digest: hex32(&load_digest),
        floor_override: cfg.floor_override,
        noise_band: cfg.noise_band,
    })
}

/// One candidate's battery: capture the base column, build the chosen
/// spec, snapshot the pristine prefix, then run the two-sided battery
/// with the weights under a `RefCell` (the reader lane borrows
/// immutably between score calls; a nested call panics loudly).
/// `pub(crate)` — the T4 consumption cell drives the same battery over
/// the pinned prior ranking (its own `seed_domain`, fresh decoy
/// draws). The T3 caller passes the
/// `decoy_cell/cand{index}` domain it always did.
pub(crate) fn battery_for_candidate(
    cell: &mut DecoyCell,
    cand: &CellCandidate,
    n_site_random: usize,
    n_direction_random: usize,
    margin: f64,
    seed_domain: Vec<u8>,
) -> Result<DecoyBatteryReport, String> {
    let layer = cand.layer;
    let (in_dim, out_dim) = cell.layer_dims(layer);
    let mut base_column = vec![0.0f32; out_dim];
    if !cell.read_base_column(layer, cand.column, &mut base_column) {
        return Err(format!(
            "base column read declined for L{layer}:c{}",
            cand.column
        ));
    }
    let spec = column_scale_spec(layer, cand.column, &base_column, out_dim as u32, cand.f_win);
    spec.validate().map_err(|e| e.to_string())?;
    cell.prefix_ensure(layer as usize)?;

    let cellref = std::cell::RefCell::new(cell);
    // The decoy base-column reader — serial discipline: the battery
    // builds a decoy only after the previous score returned (its
    // borrow_mut released), so this immutable borrow never overlaps a
    // scorer borrow_mut. A violation panics (fail-closed), never races.
    let reader = |l: u8, column: u32, out: &mut [f32]| -> bool {
        let borrowed = cellref.borrow();
        borrowed.read_base_column(l, column, out)
    };
    let sites = DecoySites {
        in_dim: in_dim as u32,
        base_column: Some(&reader),
    };
    let bcfg = DecoyBatteryConfig {
        n_site_random,
        n_direction_random,
        margin,
        seed_domain,
    };
    let score = |edits: &[WeightEditSpec], _read: &()| -> f64 {
        let mut borrowed = cellref.borrow_mut();
        let c = &mut *borrowed;
        if let Err(e) = apply_edit_forms(
            c.weights.layers[layer as usize].down_proj.dense_data_mut(),
            c.dims[layer as usize].0,
            c.dims[layer as usize].1,
            edits,
            layer,
            &mut c.saved,
            &mut c.applied,
        ) {
            eprintln!("decoy-cell: score declined an edit set ({e})");
            return f64::NAN;
        }
        let v = match c.mean_kl_suffix(layer as usize) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("decoy-cell: score read failed ({e})");
                restore_edit_forms(
                    c.weights.layers[layer as usize].down_proj.dense_data_mut(),
                    c.dims[layer as usize].0,
                    c.dims[layer as usize].1,
                    &c.saved,
                    &mut c.applied,
                );
                return f64::NAN;
            }
        };
        restore_edit_forms(
            c.weights.layers[layer as usize].down_proj.dense_data_mut(),
            c.dims[layer as usize].0,
            c.dims[layer as usize].1,
            &c.saved,
            &mut c.applied,
        );
        v
    };
    let report = run_decoy_battery::<(), _>(&spec, &sites, &bcfg, &(), score);
    let cell = std::cell::RefCell::into_inner(cellref);
    if cell.applied.is_some() {
        return Err(format!("battery left an edit set applied on layer {layer}"));
    }
    Ok(report)
}

pub(crate) fn hex32(d: &[u8; 32]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

// ─────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn held_out_draw_is_deterministic_and_pinned() {
        let a = held_out_probes();
        let b = held_out_probes();
        assert_eq!(a, b, "the frozen read must be deterministic");
        assert_eq!(a.len(), HELD_OUT_COUNT);
        let distinct: std::collections::HashSet<&String> = a.iter().collect();
        assert_eq!(distinct.len(), a.len(), "probe draw produced duplicates");
        for p in &a {
            assert!(
                HELD_OUT_POOL.contains(&p.as_str()),
                "probe {p:?} is not from the pinned pool"
            );
        }
    }

    #[test]
    fn held_out_pool_is_disjoint_from_the_census_probes() {
        for p in HELD_OUT_POOL {
            assert!(
                !crate::neuron_census_gguf::DEFAULT_PROBES.contains(p),
                "held-out probe {p:?} duplicates a census DEFAULT_PROBES text"
            );
        }
    }

    #[test]
    fn f_win_is_the_census_winning_arm() {
        assert_eq!(f_win_for(1, 1.0, 3.0).unwrap(), 3.0);
        assert_eq!(f_win_for(-1, 1.0, 3.0).unwrap(), 1.0 / 3.0);
        assert_eq!(f_win_for(1, 0.5, 3.0).unwrap(), 1.5);
        assert_eq!(f_win_for(-1, 0.6, 3.0).unwrap(), 0.2);
        assert!(f_win_for(1, 0.0, 3.0).is_ok(), "dose 0 is the faithful arm");
        assert!(f_win_for(1, f32::NAN, 3.0).is_err());
        assert!(f_win_for(-1, 1.0, 0.0).is_err());
    }

    #[test]
    fn lane_verdict_bars_match_the_pre_registration() {
        assert_eq!(lane_verdict(10, 10), "PASS");
        assert_eq!(lane_verdict(10, 8), "PASS");
        assert_eq!(lane_verdict(10, 7), "SPARSE");
        assert_eq!(lane_verdict(10, 5), "SPARSE");
        assert_eq!(lane_verdict(10, 4), "FAIL_KILL_BAR");
        assert_eq!(lane_verdict(10, 0), "FAIL_KILL_BAR");
    }

    #[test]
    fn apply_restore_is_bit_exact_and_column_scoped() {
        let in_dim = 6usize;
        let out_dim = 4usize;
        let mut data: Vec<f32> = (0..in_dim * out_dim)
            .map(|i| (i as f32) * 0.25 - 1.0)
            .collect();
        let pristine = data.clone();
        let mut saved = Vec::new();
        let mut applied = None;
        let spec = WeightEditSpec {
            layer: 0,
            form: EditForm::ColumnScale {
                columns: vec![2],
                base_columns: (0..out_dim).map(|i| data[i * in_dim + 2]).collect(),
                out_dim: out_dim as u32,
                scale: 3.0,
                dose: 1.0,
            },
        };
        apply_edit_forms(
            &mut data,
            in_dim,
            out_dim,
            &[spec],
            0,
            &mut saved,
            &mut applied,
        )
        .unwrap();
        // Only column 2 moved.
        for i in 0..out_dim {
            assert_eq!(data[i * in_dim + 2], pristine[i * in_dim + 2] * 3.0);
        }
        for i in 0..out_dim {
            for c in 0..in_dim {
                if c != 2 {
                    assert_eq!(data[i * in_dim + c], pristine[i * in_dim + c]);
                }
            }
        }
        restore_edit_forms(&mut data, in_dim, out_dim, &saved, &mut applied);
        assert_eq!(data, pristine, "restore must be bit-exact");
        assert!(applied.is_none());
    }

    #[test]
    fn apply_refuses_nested_and_mixed_layer_sets() {
        let in_dim = 4usize;
        let out_dim = 3usize;
        let mut data = vec![1.0f32; in_dim * out_dim];
        let mut saved = Vec::new();
        let mut applied = None;
        let mk = |cols: Vec<u32>, layer: u8| WeightEditSpec {
            layer,
            form: EditForm::DirectionSubtraction {
                columns: cols,
                direction: vec![0.5; out_dim],
                strength: 0.1,
            },
        };
        apply_edit_forms(
            &mut data,
            in_dim,
            out_dim,
            &[mk(vec![1], 0)],
            0,
            &mut saved,
            &mut applied,
        )
        .unwrap();
        assert!(applied.is_some());
        let err = apply_edit_forms(
            &mut data,
            in_dim,
            out_dim,
            &[mk(vec![2], 0)],
            0,
            &mut saved,
            &mut applied,
        )
        .unwrap_err();
        assert!(err.contains("nested apply"), "got: {err}");
        restore_edit_forms(&mut data, in_dim, out_dim, &saved, &mut applied);
        let err = apply_edit_forms(
            &mut data,
            in_dim,
            out_dim,
            &[mk(vec![1], 0), mk(vec![2], 1)],
            0,
            &mut saved,
            &mut applied,
        )
        .unwrap_err();
        assert!(err.contains("mixes layers"), "got: {err}");
    }

    #[test]
    fn direction_subtraction_matches_the_form_contract() {
        let in_dim = 5usize;
        let out_dim = 3usize;
        let mut data = vec![1.0f32; in_dim * out_dim];
        let mut saved = Vec::new();
        let mut applied = None;
        let u = vec![0.5, -0.5, 1.0];
        let strength = 2.0f32;
        let spec = WeightEditSpec {
            layer: 0,
            form: EditForm::DirectionSubtraction {
                columns: vec![3],
                direction: u.clone(),
                strength,
            },
        };
        apply_edit_forms(
            &mut data,
            in_dim,
            out_dim,
            &[spec],
            0,
            &mut saved,
            &mut applied,
        )
        .unwrap();
        for i in 0..out_dim {
            let expect = 1.0f32 - strength * u[i];
            assert_eq!(data[i * in_dim + 3], expect);
        }
        restore_edit_forms(&mut data, in_dim, out_dim, &saved, &mut applied);
        assert!(data.iter().all(|&v| v == 1.0));
    }
}
