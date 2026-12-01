//! Looped-Qwen3.8 loop adapter: consumer lane T0 (Issue 1260, Research 049).
//!
//! Mounts the third-party "gated workspace" adapter (jasontitus/loopedqwen @
//! `7c8cecc`, MIT; HF `sliderforthewin/Looped-Qwen3.8-27B` `v3.1/ckpt_200`)
//! on OUR f32 qwen hybrid forward. It re-executes the core window
//! `[core_start, core_end)` T times per prompt. Pass 0 runs the stock core.
//! Each pass p ≥ 1 enters through [`WorkspaceEntry`], runs a
//! [`CrossPassMixer`] before every core layer, and owns its OWN core caches
//! (per-pass KV, never shared). The coda then runs once and the head reads
//! the last position.
//!
//! # Math (ported verbatim from `looped_qwen38.py`, pinned commit)
//!
//! ```text
//! slot(i)        = clamp(i, 0, min(max_passes − 2, T_max − 2))      // trained rows only
//! g(p, r)        = base + pass[slot(p−1)] + rem[slot(T−1−p)]          // per-pass gate tables
//! entry (p ≥ 1)  : ns = norm_s(m_prev), na = norm_a(anchor)
//!                  ŝ  = ns · rms(anchor)/rms(ns)                       // rms_match, ε = 1e-6
//!                  Δ  = entry_b · (entry_a · [ns; na])                 // rank 128
//!                  x₀ = anchor + tanh(g_state)·(ŝ − anchor) + g_mix·Δ
//! mixer (layer l): x ← x + g_dkappa·x + g_gamma·(mix_b · (mix_a · norm(m_prev)))
//! LoRA (proj)    : y += scale · B · ((1 + pass_delta[slot] + rem_delta[slot]) ⊙ (A · x))
//!                  scale = alpha / rank; pass 0 core OFF; coda LoRA only when T > 1
//! ```
//!
//! `norm*` is MLX `nn.RMSNorm` (ε = 1e-5, learned weight), the same form as
//! [`rmsnorm_with_gamma_eps`].
//!
//! # Identity (the ported Gate 1)
//!
//! At T = 1 the graph IS the stock graph, structurally: pass 0 runs no
//! adapter and the coda LoRA is gated on T > 1. At T ≥ 2 a zero-init
//! adapter (every gate 0, LoRA B = 0) reproduces the stock logits bit for
//! bit. `tanh(0) = 0` and the zero gates make the entry return the anchor
//! exactly and every mixer the identity. Each pass then re-runs the stock
//! core on fresh caches from the anchor. The tests pin both identities.
//!
//! # Guards
//!
//! - **SMELT guard (katgpt-rs `.research/073`):** bare mid-layer re-execution
//!   of a frozen checkpoint is refused. T > 1 needs an adapter.
//! - **Geometry guard:** every LoRA's `(in, out)` must match the base
//!   projection it wraps ([`HybridDims::from_config`]); a mismatch refuses.
//!
//! # The per-projection hook (Issue 1260 T0b)
//!
//! The f32 prefill forward carries an opt-in [`ArmedLora`] slot on
//! [`PrefillContext`] (`loop_lora`, compiled only under `loop_adapter`). When
//! armed, every wrapped projection adds its [`PassLora::add_into`] delta right
//! after the base GEMM (before any `closed_form_write` fold): attention q/k/v/o
//! and MLP up/down over the batched rows, GDN `in_proj_qkv`/`a`/`b` and
//! `out_proj` per token ([`forward_deltanet_layer_lora`]). The driver arms the
//! core table with the pass's slots for p ≥ 1 and the coda table (no slots)
//! at T > 1; pass 0, the prelude and every T = 1 run stay unarmed, so the slot
//! is `None` and the stock forward runs untouched. A LoRA with `B = 0`
//! contributes nothing and is skipped (the zero-init identity stays bit-exact).
//!
//! Report/instrument lane. Opt-in `loop_adapter`, nothing default-on.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use super::forward::{
    DeltaNetLayerScratch, HybridCache, HybridForwardScratch, PrefillContext,
    deltanet_layer_recurrent_body, prefill_qwen_deltanet_range_at_into,
};
use super::loopability::embed_prompt;
use super::weights::DeltaNetLayerWeights;
use super::weights::QwenDeltaNetWeights;
use crate::rope::RopeFreqTable;
use crate::safetensors_loader::parse_safetensors_header;
use crate::types::{Config, DeltaNetLayerType, rmsnorm_with_gamma_eps};

/// MLX `nn.RMSNorm` default ε: every learned adapter norm.
pub const ADAPTER_NORM_EPS: f64 = 1e-5;
/// `_rms_match` ε (inside the square root of the mean square).
pub const RMS_MATCH_EPS: f32 = 1e-6;

/// Lane errors. Every refusal names its cause; nothing degrades silently.
#[derive(Debug)]
pub enum LoopAdapterError {
    Io(std::io::Error),
    Parse(String),
    Config(String),
    Inventory {
        missing: Vec<String>,
        unexpected: Vec<String>,
        bad: Vec<String>,
    },
    Refused(String),
}

impl fmt::Display for LoopAdapterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "loop adapter io: {e}"),
            Self::Parse(m) => write!(f, "loop adapter parse: {m}"),
            Self::Config(m) => write!(f, "loop adapter config: {m}"),
            Self::Inventory {
                missing,
                unexpected,
                bad,
            } => write!(
                f,
                "loop adapter inventory mismatch: {} missing {:?}, {} unexpected {:?}, {} bad {:?}",
                missing.len(),
                missing.iter().take(4).collect::<Vec<_>>(),
                unexpected.len(),
                unexpected.iter().take(4).collect::<Vec<_>>(),
                bad.len(),
                bad.iter().take(4).collect::<Vec<_>>()
            ),
            Self::Refused(m) => write!(f, "loop adapter refused: {m}"),
        }
    }
}

impl std::error::Error for LoopAdapterError {}

impl From<std::io::Error> for LoopAdapterError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// The adapter's `LoopConfig` (`ckpt_*.json` v2). Only the
/// `gated_workspace` mode with `routing_and_out` targets is admitted. Those
/// are the shapes the pinned checkpoint ships, and anything else would be a
/// silent mis-mount.
#[derive(Clone, Debug, PartialEq)]
pub struct LoopConfig {
    pub core_start: usize,
    pub core_end: usize,
    pub max_passes: usize,
    /// `T_max` the checkpoint trained at: caps the gate-table slot.
    pub t_max: Option<usize>,
    pub mixer_rank: usize,
    pub entry_rank: usize,
    pub lora_rank: usize,
    pub lora_alpha: f32,
    pub coda_lora_rank: usize,
    pub coda_lora_layers: usize,
    pub per_pass_conditioning: bool,
}

impl LoopConfig {
    /// Parse a `ckpt_*.json`. Refuses v1 layouts, other modes/targets, and
    /// DFlash bridges (not part of this lane's inventory).
    pub fn from_ckpt_json(text: &str) -> Result<Self, LoopAdapterError> {
        let v: serde_json::Value =
            serde_json::from_str(text).map_err(|e| LoopAdapterError::Parse(e.to_string()))?;
        let version = v.get("version").and_then(|x| x.as_u64()).unwrap_or(1);
        if version < 2 {
            return Err(LoopAdapterError::Config(format!(
                "ckpt json version {version} < 2 (v1 layout is out of scope)"
            )));
        }
        let lc = v
            .get("loop_config")
            .ok_or_else(|| LoopAdapterError::Parse("missing loop_config".into()))?;
        let u = |k: &str| -> Result<usize, LoopAdapterError> {
            lc.get(k)
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .ok_or_else(|| LoopAdapterError::Parse(format!("loop_config.{k} missing")))
        };
        let s = |k: &str| lc.get(k).and_then(|x| x.as_str()).unwrap_or("");
        let b = |k: &str| lc.get(k).and_then(|x| x.as_bool()).unwrap_or(false);
        if s("mode") != "gated_workspace" {
            return Err(LoopAdapterError::Config(format!(
                "mode {:?} != gated_workspace",
                s("mode")
            )));
        }
        if s("lora_targets") != "routing_and_out" {
            return Err(LoopAdapterError::Config(format!(
                "lora_targets {:?} != routing_and_out",
                s("lora_targets")
            )));
        }
        if b("enable_dflash_bridges") {
            return Err(LoopAdapterError::Config(
                "enable_dflash_bridges is out of this lane's inventory".into(),
            ));
        }
        let t_max = v
            .get("T_max")
            .or_else(|| lc.get("T_max"))
            .and_then(|x| x.as_u64())
            .map(|x| x as usize);
        let cfg = Self {
            core_start: u("core_start")?,
            core_end: u("core_end")?,
            max_passes: u("max_passes")?,
            t_max,
            mixer_rank: u("mixer_rank")?,
            entry_rank: u("entry_rank")?,
            lora_rank: u("lora_rank")?,
            lora_alpha: lc
                .get("lora_alpha")
                .and_then(|x| x.as_f64())
                .ok_or_else(|| LoopAdapterError::Parse("loop_config.lora_alpha missing".into()))?
                as f32,
            coda_lora_rank: u("coda_lora_rank")?,
            coda_lora_layers: u("coda_lora_layers")?,
            per_pass_conditioning: b("per_pass_conditioning"),
        };
        if cfg.core_start == 0 || cfg.core_start >= cfg.core_end || cfg.max_passes < 2 {
            return Err(LoopAdapterError::Config(format!(
                "need 0 < core_start < core_end and max_passes >= 2 (got {cfg:?})"
            )));
        }
        Ok(cfg)
    }

    /// Per-pass gate-table rows (`max_passes − 1`), 0 when unconditioned.
    pub fn max_extra(&self) -> usize {
        if self.per_pass_conditioning {
            self.max_passes - 1
        } else {
            0
        }
    }

    /// The highest TRAINED slot (`T_max − 2`): rows above it never saw a
    /// gradient, so the source clamps to it.
    pub fn max_trained_slot(&self) -> Option<usize> {
        self.t_max.filter(|&t| t >= 2).map(|t| t - 2)
    }

    /// The source's `_clamp_slot` (precondition `max_extra() > 0`).
    pub fn slot(&self, idx: usize) -> usize {
        let mut cap = self.max_extra() - 1;
        if let Some(m) = self.max_trained_slot() {
            cap = cap.min(m);
        }
        idx.min(cap)
    }

    /// `(slot(p−1), slot(T−1−p))` for pass `p ≥ 1` of `t`.
    pub fn pass_slots(&self, p: usize, t: usize) -> (usize, usize) {
        debug_assert!(p >= 1 && p < t);
        (self.slot(p - 1), self.slot(t - 1 - p))
    }
}

/// The base model's projection geometry the adapter must match.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridDims {
    pub hidden: usize,
    /// GDN `in_proj_qkv` rows.
    pub gdn_qkv_out: usize,
    /// GDN `in_proj_a` / `in_proj_b` rows (value heads).
    pub gdn_ab_out: usize,
    /// GDN `out_proj` input (value dim).
    pub gdn_value_dim: usize,
    /// Attention `q_proj` rows (q + gate).
    pub attn_q_out: usize,
    pub attn_kv_out: usize,
    /// Attention `o_proj` input.
    pub attn_o_in: usize,
    pub mlp_hidden: usize,
    /// GDN key heads (`ssm.group_count`) and value heads
    /// (`ssm.time_step_rank`): the V-head layout remap's geometry.
    pub gdn_k_heads: usize,
    pub gdn_v_heads: usize,
}

impl HybridDims {
    /// The projection geometry `config` builds (the base the adapter wraps).
    pub fn from_config(c: &Config) -> Self {
        let gdn_key = c.deltanet_linear_n_heads * c.deltanet_linear_head_dim;
        let gdn_value_dim = c.deltanet_linear_n_value_heads * c.deltanet_linear_head_dim;
        let q = c.n_head * c.head_dim;
        Self {
            hidden: c.n_embd,
            gdn_qkv_out: 2 * gdn_key + gdn_value_dim,
            gdn_ab_out: c.deltanet_linear_n_value_heads,
            gdn_value_dim,
            attn_q_out: 2 * q,
            attn_kv_out: crate::types::kv_dim(c),
            attn_o_in: q,
            mlp_hidden: c.mlp_hidden,
            gdn_k_heads: c.deltanet_linear_n_heads,
            gdn_v_heads: c.deltanet_linear_n_value_heads,
        }
    }

    /// Qwen3.8-27B, verified against the `ckpt_200` header (2026-12-01).
    pub const QWEN38_27B: Self = Self {
        hidden: 5120,
        gdn_qkv_out: 10240,
        gdn_ab_out: 48,
        gdn_value_dim: 6144,
        attn_q_out: 12288,
        attn_kv_out: 1024,
        attn_o_in: 6144,
        mlp_hidden: 17408,
        gdn_k_heads: 16,
        gdn_v_heads: 48,
    };
}

/// The projections a `routing_and_out` adapter wraps (the source's
/// `_wrap_layer_lora`: GDN has no `in_proj_z` LoRA, MLP has no gate LoRA).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LoraTarget {
    GdnInProjQkv,
    GdnInProjA,
    GdnInProjB,
    GdnOutProj,
    AttnQ,
    AttnK,
    AttnV,
    AttnO,
    MlpUp,
    MlpDown,
}

impl LoraTarget {
    const GDN: [Self; 6] = [
        Self::GdnInProjQkv,
        Self::GdnInProjA,
        Self::GdnInProjB,
        Self::GdnOutProj,
        Self::MlpUp,
        Self::MlpDown,
    ];
    const ATTN: [Self; 6] = [
        Self::AttnQ,
        Self::AttnK,
        Self::AttnV,
        Self::AttnO,
        Self::MlpUp,
        Self::MlpDown,
    ];

    /// The targets a layer of `kind` carries.
    pub fn for_layer(kind: DeltaNetLayerType) -> &'static [Self] {
        match kind {
            DeltaNetLayerType::DeltaNet => &Self::GDN,
            DeltaNetLayerType::Attention => &Self::ATTN,
        }
    }

    /// The checkpoint key infix.
    pub fn key(self) -> &'static str {
        match self {
            Self::GdnInProjQkv => "linear_attn.in_proj_qkv",
            Self::GdnInProjA => "linear_attn.in_proj_a",
            Self::GdnInProjB => "linear_attn.in_proj_b",
            Self::GdnOutProj => "linear_attn.out_proj",
            Self::AttnQ => "self_attn.q_proj",
            Self::AttnK => "self_attn.k_proj",
            Self::AttnV => "self_attn.v_proj",
            Self::AttnO => "self_attn.o_proj",
            Self::MlpUp => "mlp.up_proj",
            Self::MlpDown => "mlp.down_proj",
        }
    }

    /// `(in_dim, out_dim)` of the wrapped projection.
    pub fn dims(self, d: &HybridDims) -> (usize, usize) {
        match self {
            Self::GdnInProjQkv => (d.hidden, d.gdn_qkv_out),
            Self::GdnInProjA | Self::GdnInProjB => (d.hidden, d.gdn_ab_out),
            Self::GdnOutProj => (d.gdn_value_dim, d.hidden),
            Self::AttnQ => (d.hidden, d.attn_q_out),
            Self::AttnK | Self::AttnV => (d.hidden, d.attn_kv_out),
            Self::AttnO => (d.attn_o_in, d.hidden),
            Self::MlpUp => (d.hidden, d.mlp_hidden),
            Self::MlpDown => (d.mlp_hidden, d.hidden),
        }
    }
}

/// `base + pass[pi] + rem[ri]` per-channel gate table (width `w`).
#[derive(Clone, Debug)]
pub struct GateTable {
    pub base: Vec<f32>,
    /// `[max_extra × w]`, empty when unconditioned.
    pub pass: Vec<f32>,
    pub rem: Vec<f32>,
}

impl GateTable {
    pub fn zeros(w: usize, extra: usize) -> Self {
        Self {
            base: vec![0.0; w],
            pass: vec![0.0; extra * w],
            rem: vec![0.0; extra * w],
        }
    }

    /// Write `g(pi, ri)` into `out` (width = `base.len()`).
    pub fn eval_into(&self, slots: Option<(usize, usize)>, out: &mut [f32]) {
        let w = self.base.len();
        out.copy_from_slice(&self.base);
        if let (Some((pi, ri)), false) = (slots, self.pass.is_empty()) {
            let (pr, rr) = (
                &self.pass[pi * w..(pi + 1) * w],
                &self.rem[ri * w..(ri + 1) * w],
            );
            for ((o, &a), &b) in out.iter_mut().zip(pr).zip(rr) {
                *o = *o + a + b;
            }
        }
    }

    fn is_zero(&self) -> bool {
        self.base
            .iter()
            .chain(&self.pass)
            .chain(&self.rem)
            .all(|&x| x == 0.0)
    }
}

/// Row-major `out[i] = Σ_j m[i·cols + j] · x[j]` (sequential fold).
fn matvec(m: &[f32], x: &[f32], out: &mut [f32]) {
    let cols = x.len();
    for (i, o) in out.iter_mut().enumerate() {
        let row = &m[i * cols..(i + 1) * cols];
        let mut acc = 0.0f32;
        for (&a, &b) in row.iter().zip(x) {
            acc += a * b;
        }
        *o = acc;
    }
}

fn rms(x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for &v in x {
        acc += v * v;
    }
    (acc / x.len() as f32 + RMS_MATCH_EPS).sqrt()
}

/// Pass-gated rank-r LoRA on one projection.
#[derive(Clone, Debug)]
pub struct PassLora {
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub scale: f32,
    /// `[rank × in_dim]`.
    pub a: Vec<f32>,
    /// `[out_dim × rank]`.
    pub b: Vec<f32>,
    /// `[max_extra × rank]` each; empty for the coda (unconditioned).
    pub pass_delta: Vec<f32>,
    pub rem_delta: Vec<f32>,
}

impl PassLora {
    /// `y += scale · B · (gate ⊙ (A · x))`. `h` is rank-sized scratch.
    /// `slots = None` skips the gate (the coda, or an unbound context).
    pub fn add_into(&self, x: &[f32], slots: Option<(usize, usize)>, h: &mut [f32], y: &mut [f32]) {
        matvec(&self.a, x, h);
        if let (Some((pi, ri)), false) = (slots, self.pass_delta.is_empty()) {
            let r = self.rank;
            let (pd, rd) = (
                &self.pass_delta[pi * r..(pi + 1) * r],
                &self.rem_delta[ri * r..(ri + 1) * r],
            );
            for ((hv, &p), &q) in h.iter_mut().zip(pd).zip(rd) {
                *hv *= 1.0 + p + q;
            }
        }
        for (i, yv) in y.iter_mut().enumerate() {
            let row = &self.b[i * self.rank..(i + 1) * self.rank];
            let mut acc = 0.0f32;
            for (&bv, &hv) in row.iter().zip(h.iter()) {
                acc += bv * hv;
            }
            *yv += self.scale * acc;
        }
    }

    pub fn is_inert(&self) -> bool {
        self.b.iter().all(|&x| x == 0.0)
    }
}

/// One layer's wrapped projections.
#[derive(Clone, Debug, Default)]
pub struct LayerLoras {
    pub slots: Vec<(LoraTarget, PassLora)>,
}

impl LayerLoras {
    pub fn get(&self, t: LoraTarget) -> Option<&PassLora> {
        self.slots.iter().find(|(k, _)| *k == t).map(|(_, l)| l)
    }
}

/// A run of consecutive layers' LoRAs starting at absolute layer `first`,
/// with a per-layer live mask (bit = `LoraTarget as u8`; `B = 0` → clear).
#[derive(Debug)]
pub struct LoraTable {
    layers: Arc<[LayerLoras]>,
    first: usize,
    live: Vec<u16>,
    max_rank: usize,
}

impl LoraTable {
    pub fn new(layers: Arc<[LayerLoras]>, first: usize) -> Self {
        let live = layers
            .iter()
            .map(|ls| {
                ls.slots
                    .iter()
                    .filter(|(_, p)| !p.is_inert())
                    .fold(0u16, |m, (t, _)| m | 1 << *t as u8)
            })
            .collect();
        let max_rank = layers
            .iter()
            .flat_map(|ls| ls.slots.iter().map(|(_, p)| p.rank))
            .max()
            .unwrap_or(0);
        Self {
            layers,
            first,
            live,
            max_rank,
        }
    }

    /// No live LoRA anywhere: arming it would be a no-op.
    pub fn is_inert(&self) -> bool {
        self.live.iter().all(|&m| m == 0)
    }

    #[inline]
    fn live_lora(&self, layer: usize, t: LoraTarget) -> Option<&PassLora> {
        let i = layer.checked_sub(self.first)?;
        if self.live.get(i)? & (1 << t as u8) == 0 {
            return None;
        }
        self.layers[i].get(t)
    }
}

/// The forward hook's armed state: one [`LoraTable`] bound to one pass's
/// slots, plus its rank scratch. Lives on [`PrefillContext`] (`loop_lora`).
#[derive(Debug)]
pub struct ArmedLora {
    table: Arc<LoraTable>,
    slots: Option<(usize, usize)>,
    h: Vec<f32>,
}

impl ArmedLora {
    pub fn new(table: Arc<LoraTable>, slots: Option<(usize, usize)>) -> Self {
        let h = vec![0.0; table.max_rank];
        Self { table, slots, h }
    }

    /// `y[r] += lora(x[r])` for `rows` row-major rows, when `layer` carries a
    /// live `t` LoRA (otherwise a no-op). Rows are strided by the LoRA's
    /// `in_dim` / `out_dim`; the buffers may be longer (capacity tails).
    #[inline]
    pub fn apply_rows(
        &mut self,
        layer: usize,
        t: LoraTarget,
        x: &[f32],
        y: &mut [f32],
        rows: usize,
    ) {
        let Some(p) = self.table.live_lora(layer, t) else {
            return;
        };
        let (i, o) = (p.in_dim, p.out_dim);
        let h = &mut self.h[..p.rank];
        for (xr, yr) in x[..rows * i]
            .chunks_exact(i)
            .zip(y[..rows * o].chunks_exact_mut(o))
        {
            p.add_into(xr, self.slots, h, yr);
        }
    }

    /// `true` when `layer` carries any live LoRA (selects the GDN split path).
    #[inline]
    pub fn covers(&self, layer: usize) -> bool {
        layer
            .checked_sub(self.table.first)
            .and_then(|i| self.table.live.get(i))
            .is_some_and(|&m| m != 0)
    }
}

/// [`super::forward::forward_deltanet_layer`] with the armed LoRA added after
/// each wrapped projection (`in_proj_qkv`, `in_proj_a`, `in_proj_b`,
/// `out_proj`; `in_proj_z` is not wrapped). Same projection order and the
/// same shared recurrent body, so an unwrapped projection is bit-identical.
#[allow(clippy::too_many_arguments)] // forward_deltanet_layer's shape + the hook
pub(super) fn forward_deltanet_layer_lora(
    x: &mut [f32],
    layer: &DeltaNetLayerWeights,
    state: &mut [f32],
    conv_state: &mut [f32],
    config: &Config,
    scratch: &mut DeltaNetLayerScratch,
    lora: &mut ArmedLora,
    layer_idx: usize,
) {
    let n = config.n_embd;
    let nv = config.deltanet_linear_n_value_heads;
    layer.in_proj_qkv.matvec(&x[..n], &mut scratch.qkv);
    lora.apply_rows(
        layer_idx,
        LoraTarget::GdnInProjQkv,
        &x[..n],
        &mut scratch.qkv,
        1,
    );
    layer.in_proj_z.matvec(&x[..n], &mut scratch.z);
    let (a, b) = scratch.ab_raw.split_at_mut(nv);
    layer.in_proj_a.matvec(&x[..n], a);
    lora.apply_rows(layer_idx, LoraTarget::GdnInProjA, &x[..n], a, 1);
    layer.in_proj_b.matvec(&x[..n], &mut b[..nv]);
    lora.apply_rows(layer_idx, LoraTarget::GdnInProjB, &x[..n], b, 1);

    deltanet_layer_recurrent_body(layer, state, conv_state, config, scratch);

    layer
        .out_proj
        .matvec(&scratch.recurrent_output, &mut x[..n]);
    lora.apply_rows(
        layer_idx,
        LoraTarget::GdnOutProj,
        &scratch.recurrent_output,
        &mut x[..n],
        1,
    );
}

/// Anchor-grounded recurrent entry for pass p ≥ 1.
#[derive(Clone, Debug)]
pub struct WorkspaceEntry {
    pub norm_s: Vec<f32>,
    pub norm_a: Vec<f32>,
    /// `[rank × 2·hidden]`.
    pub entry_a: Vec<f32>,
    /// `[hidden × rank]`.
    pub entry_b: Vec<f32>,
    pub g_state: GateTable,
    pub g_mix: GateTable,
}

/// One row's adapter scratch (hidden-sized + rank-sized), allocated once
/// per prefill. Public so a device lane can run the entry/mixer rows on the
/// host against the same oracle body (Issue 1260 T1 host arm).
pub struct RowScratch {
    a: Vec<f32>,
    b: Vec<f32>,
    cat: Vec<f32>,
    g1: Vec<f32>,
    g2: Vec<f32>,
    h: Vec<f32>,
}

impl RowScratch {
    /// Scratch for hidden width `d` and the larger of the entry/mixer ranks.
    pub fn new(d: usize, rank: usize) -> Self {
        Self {
            a: vec![0.0; d],
            b: vec![0.0; d],
            cat: vec![0.0; 2 * d],
            g1: vec![0.0; d],
            g2: vec![0.0; d],
            h: vec![0.0; rank],
        }
    }
}

impl WorkspaceEntry {
    /// `x₀ = anchor + tanh(g_state)·(ŝ − anchor) + g_mix·Δ` into `out`.
    pub fn apply_row(
        &self,
        anchor: &[f32],
        s_prev: &[f32],
        slots: Option<(usize, usize)>,
        sc: &mut RowScratch,
        out: &mut [f32],
    ) {
        let d = anchor.len();
        let rank = self.entry_b.len() / d;
        // ns, na: the learned norms; ŝ = rms_match(ns, anchor)
        sc.a.copy_from_slice(s_prev);
        rmsnorm_with_gamma_eps(&mut sc.a, &self.norm_s, ADAPTER_NORM_EPS);
        sc.b.copy_from_slice(anchor);
        rmsnorm_with_gamma_eps(&mut sc.b, &self.norm_a, ADAPTER_NORM_EPS);
        sc.cat[..d].copy_from_slice(&sc.a);
        sc.cat[d..].copy_from_slice(&sc.b);
        let h = &mut sc.h[..rank];
        matvec(&self.entry_a, &sc.cat, h);
        // Δ into sc.b (na is consumed)
        matvec(&self.entry_b, h, &mut sc.b);
        let ratio = rms(anchor) / rms(&sc.a);
        self.g_state.eval_into(slots, &mut sc.g1);
        self.g_mix.eval_into(slots, &mut sc.g2);
        for i in 0..d {
            let s_hat = sc.a[i] * ratio;
            out[i] = anchor[i] + sc.g1[i].tanh() * (s_hat - anchor[i]) + sc.g2[i] * sc.b[i];
        }
    }
}

/// Cross-pass message before one core layer.
#[derive(Clone, Debug)]
pub struct CrossPassMixer {
    pub norm: Vec<f32>,
    /// `[rank × hidden]`.
    pub mix_a: Vec<f32>,
    /// `[hidden × rank]`.
    pub mix_b: Vec<f32>,
    pub gamma: GateTable,
    pub dkappa: GateTable,
}

impl CrossPassMixer {
    /// `x ← x + g_dkappa·x + g_gamma·(mix_b · (mix_a · norm(m_prev)))`.
    pub fn apply_row(
        &self,
        x: &mut [f32],
        m_prev: &[f32],
        slots: Option<(usize, usize)>,
        sc: &mut RowScratch,
    ) {
        let d = x.len();
        let rank = self.mix_b.len() / d;
        sc.a.copy_from_slice(m_prev);
        rmsnorm_with_gamma_eps(&mut sc.a, &self.norm, ADAPTER_NORM_EPS);
        let h = &mut sc.h[..rank];
        matvec(&self.mix_a, &sc.a, h);
        matvec(&self.mix_b, h, &mut sc.b);
        self.gamma.eval_into(slots, &mut sc.g1);
        self.dkappa.eval_into(slots, &mut sc.g2);
        for ((xv, &dk), (&g, &delta)) in x.iter_mut().zip(&sc.g2).zip(sc.g1.iter().zip(&sc.b)) {
            *xv = *xv + dk * *xv + g * delta;
        }
    }
}

/// The whole adapter, mounted against one base geometry.
#[derive(Clone, Debug)]
pub struct LoopAdapter {
    pub cfg: LoopConfig,
    pub entry: WorkspaceEntry,
    /// One per core layer.
    pub mixers: Vec<CrossPassMixer>,
    /// One per core layer (shared: the forward hook arms it per pass).
    pub core_loras: Arc<[LayerLoras]>,
    /// One per wrapped coda layer (`coda[..coda_lora_layers]`).
    pub coda_loras: Arc<[LayerLoras]>,
}

/// The exact tensor inventory `cfg` implies over a base stack, as
/// `name → shape`. Pure: the hermetic pin of the loader's contract.
pub fn expected_inventory(
    cfg: &LoopConfig,
    layer_types: &[DeltaNetLayerType],
    dims: &HybridDims,
) -> Result<BTreeMap<String, Vec<usize>>, LoopAdapterError> {
    let n_layers = layer_types.len();
    if cfg.core_end >= n_layers {
        return Err(LoopAdapterError::Config(format!(
            "core_end {} must leave a nonempty coda in a {n_layers}-layer stack",
            cfg.core_end
        )));
    }
    let (d, x) = (dims.hidden, cfg.max_extra());
    let mut inv = BTreeMap::new();
    let mut put = |k: String, s: Vec<usize>| {
        inv.insert(k, s);
    };
    let we = "workspace_entry";
    put(format!("{we}.entry_a"), vec![cfg.entry_rank, 2 * d]);
    put(format!("{we}.entry_b"), vec![d, cfg.entry_rank]);
    for n in [
        "norm_a.weight",
        "norm_s.weight",
        "g_state_base",
        "g_mix_base",
    ] {
        put(format!("{we}.{n}"), vec![d]);
    }
    if x > 0 {
        for n in ["g_state_pass", "g_state_rem", "g_mix_pass", "g_mix_rem"] {
            put(format!("{we}.{n}"), vec![x, d]);
        }
    }
    let lora = |put: &mut dyn FnMut(String, Vec<usize>),
                pre: &str,
                kind: DeltaNetLayerType,
                rank: usize,
                extra: usize| {
        for &t in LoraTarget::for_layer(kind) {
            let (i, o) = t.dims(dims);
            let r = rank.min(i).min(o);
            let k = t.key();
            put(format!("{pre}.{k}.lora_a"), vec![r, i]);
            put(format!("{pre}.{k}.lora_b"), vec![o, r]);
            if extra > 0 {
                put(format!("{pre}.{k}.pass_delta"), vec![extra, r]);
                put(format!("{pre}.{k}.rem_delta"), vec![extra, r]);
            }
        }
    };
    for (i, l) in (cfg.core_start..cfg.core_end).enumerate() {
        let m = format!("core_steps.{i}.mixer");
        put(format!("{m}.mix_a"), vec![cfg.mixer_rank, d]);
        put(format!("{m}.mix_b"), vec![d, cfg.mixer_rank]);
        for n in ["norm.weight", "gamma", "delta_kappa"] {
            put(format!("{m}.{n}"), vec![d]);
        }
        if x > 0 {
            for n in ["gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"] {
                put(format!("{m}.{n}"), vec![x, d]);
            }
        }
        lora(
            &mut put,
            &format!("core_steps.{i}.layer"),
            layer_types[l],
            cfg.lora_rank,
            x,
        );
    }
    let n_coda = cfg.coda_lora_layers.min(n_layers - cfg.core_end);
    for i in 0..n_coda {
        lora(
            &mut put,
            &format!("coda.{i}"),
            layer_types[cfg.core_end + i],
            cfg.coda_lora_rank,
            0,
        );
    }
    Ok(inv)
}

/// The resolved tensor source: every inventory name → its f32 data, taken
/// exactly once while the adapter is built.
struct TensorSource(BTreeMap<String, Vec<f32>>);

impl TensorSource {
    fn take(&mut self, k: &str) -> Vec<f32> {
        self.0
            .remove(k)
            .unwrap_or_else(|| panic!("inventory names every key the builder reads: {k}"))
    }

    /// `take` when the table exists (`present`), else empty.
    fn take_if(&mut self, present: bool, k: &str) -> Vec<f32> {
        if present { self.take(k) } else { Vec::new() }
    }

    fn gate(&mut self, extra: usize, pre: &str, base: &str, pass: &str, rem: &str) -> GateTable {
        GateTable {
            base: self.take(&format!("{pre}.{base}")),
            pass: self.take_if(extra > 0, &format!("{pre}.{pass}")),
            rem: self.take_if(extra > 0, &format!("{pre}.{rem}")),
        }
    }

    fn layer_loras(
        &mut self,
        dims: &HybridDims,
        pre: &str,
        kind: DeltaNetLayerType,
        rank: usize,
        extra: usize,
        alpha: f32,
    ) -> LayerLoras {
        let slots = LoraTarget::for_layer(kind)
            .iter()
            .map(|&t| {
                let (i, o) = t.dims(dims);
                let r = rank.min(i).min(o);
                let k = t.key();
                let lora = PassLora {
                    in_dim: i,
                    out_dim: o,
                    rank: r,
                    // the source's `alpha / eff_rank`, or 1.0 for an unscaled (alpha = 0) adapter
                    scale: if alpha > 0.0 { alpha / r as f32 } else { 1.0 },
                    a: self.take(&format!("{pre}.{k}.lora_a")),
                    b: self.take(&format!("{pre}.{k}.lora_b")),
                    pass_delta: self.take_if(extra > 0, &format!("{pre}.{k}.pass_delta")),
                    rem_delta: self.take_if(extra > 0, &format!("{pre}.{k}.rem_delta")),
                };
                (t, lora)
            })
            .collect();
        LayerLoras { slots }
    }
}

impl LoopAdapter {
    /// Build from a tensor source keyed by the [`expected_inventory`]
    /// names. `get(name, shape)` returns the row-major f32 data. Used by
    /// both the artifact loader and the hermetic fixtures.
    pub fn from_source(
        cfg: LoopConfig,
        layer_types: &[DeltaNetLayerType],
        dims: &HybridDims,
        mut get: impl FnMut(&str, &[usize]) -> Vec<f32>,
    ) -> Result<Self, LoopAdapterError> {
        let inv = expected_inventory(&cfg, layer_types, dims)?;
        let mut src = TensorSource(
            inv.iter()
                .map(|(k, shape)| (k.clone(), get(k, shape)))
                .collect(),
        );
        let x = cfg.max_extra();
        let we = "workspace_entry";
        let entry = WorkspaceEntry {
            norm_s: src.take(&format!("{we}.norm_s.weight")),
            norm_a: src.take(&format!("{we}.norm_a.weight")),
            entry_a: src.take(&format!("{we}.entry_a")),
            entry_b: src.take(&format!("{we}.entry_b")),
            g_state: src.gate(x, we, "g_state_base", "g_state_pass", "g_state_rem"),
            g_mix: src.gate(x, we, "g_mix_base", "g_mix_pass", "g_mix_rem"),
        };
        let n_core = cfg.core_end - cfg.core_start;
        let mut mixers = Vec::with_capacity(n_core);
        let mut core_loras = Vec::with_capacity(n_core);
        for i in 0..n_core {
            let m = format!("core_steps.{i}.mixer");
            mixers.push(CrossPassMixer {
                norm: src.take(&format!("{m}.norm.weight")),
                mix_a: src.take(&format!("{m}.mix_a")),
                mix_b: src.take(&format!("{m}.mix_b")),
                gamma: src.gate(x, &m, "gamma", "gamma_pass", "gamma_rem"),
                dkappa: src.gate(x, &m, "delta_kappa", "dkappa_pass", "dkappa_rem"),
            });
            core_loras.push(src.layer_loras(
                dims,
                &format!("core_steps.{i}.layer"),
                layer_types[cfg.core_start + i],
                cfg.lora_rank,
                x,
                cfg.lora_alpha,
            ));
        }
        let n_coda = cfg.coda_lora_layers.min(layer_types.len() - cfg.core_end);
        let coda_loras = (0..n_coda)
            .map(|i| {
                src.layer_loras(
                    dims,
                    &format!("coda.{i}"),
                    layer_types[cfg.core_end + i],
                    cfg.coda_lora_rank,
                    0,
                    cfg.lora_alpha,
                )
            })
            .collect();
        debug_assert!(src.0.is_empty(), "every inventory tensor is consumed");
        Ok(Self {
            cfg,
            entry,
            mixers,
            core_loras: core_loras.into(),
            coda_loras,
        })
    }

    /// Load `ckpt.safetensors` + its `LoopConfig`. The name set must equal
    /// the [`expected_inventory`] EXACTLY (missing, unexpected and
    /// shape/dtype/range mismatches are all reported, never skipped). Every
    /// tensor is F32. The header parser does not bounds-check offsets, so
    /// every data range is checked against the file here, before a slice.
    pub fn load(
        safetensors: &Path,
        cfg: LoopConfig,
        layer_types: &[DeltaNetLayerType],
        dims: &HybridDims,
    ) -> Result<Self, LoopAdapterError> {
        let bytes = std::fs::read(safetensors)?;
        let (header_len, entries) = parse_safetensors_header(&bytes)
            .map_err(|e| LoopAdapterError::Parse(format!("{e:#}")))?;
        let body = 8 + header_len;
        let inv = expected_inventory(&cfg, layer_types, dims)?;
        let missing: Vec<String> = inv
            .keys()
            .filter(|k| !entries.contains_key(*k))
            .cloned()
            .collect();
        let unexpected: Vec<String> = entries
            .keys()
            .filter(|k| !inv.contains_key(*k))
            .cloned()
            .collect();
        let bad: Vec<String> = inv
            .iter()
            .filter_map(|(k, shape)| {
                let e = entries.get(k)?;
                let want = shape.iter().product::<usize>() * 4;
                let end = body
                    .checked_add(e.data_start)
                    .and_then(|s| s.checked_add(e.byte_len()));
                let in_file = e.byte_len() == want && end.is_some_and(|x| x <= bytes.len());
                (e.dtype != "F32" || e.shape != *shape || !in_file).then(|| {
                    format!(
                        "{k}: {} {:?} ({} B) vs F32 {shape:?} ({want} B, in-file {in_file})",
                        e.dtype,
                        e.shape,
                        e.byte_len()
                    )
                })
            })
            .collect();
        if !(missing.is_empty() && unexpected.is_empty() && bad.is_empty()) {
            return Err(LoopAdapterError::Inventory {
                missing,
                unexpected,
                bad,
            });
        }
        Self::from_source(cfg, layer_types, dims, |k, _| {
            let e = &entries[k];
            let s = body + e.data_start;
            bytes[s..s + e.byte_len()]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        })
        .map(|ad| ad.into_tiled_v_heads(dims))
    }

    /// Re-lay the GDN LoRAs from the checkpoint's GROUPED value-head order
    /// to OUR forward's TILED order.
    ///
    /// The adapter was trained on MLX/HF Qwen3.x, which expands K heads to V
    /// heads with `repeat` (grouped: V head `k·rep + r` reads K head `k`).
    /// Our forward expands them by tiling ([`super::forward::expand_heads_into`]:
    /// V head `r·n_k + k` reads K head `k`), the llama.cpp GGUF layout. A
    /// LoRA whose rows or columns index V heads must follow:
    /// `in_proj_qkv` B (the V block's rows), `in_proj_a` / `in_proj_b` B
    /// (one row per V head), and `out_proj` A (its V-dim columns). Q/K rows,
    /// the rank-space gates and every attention/MLP LoRA are layout-free.
    /// A no-op when `n_v == n_k`. [`LoopAdapter::load`] applies it, so a
    /// loaded adapter is forward-ready.
    pub fn into_tiled_v_heads(mut self, dims: &HybridDims) -> Self {
        let (nk, nv) = (dims.gdn_k_heads, dims.gdn_v_heads);
        if nk == 0 || nv == nk {
            return self;
        }
        let qk_rows = dims.gdn_qkv_out - dims.gdn_value_dim;
        let mut tmp = Vec::new();
        let mut tile = |x: &mut [f32]| {
            tmp.resize(x.len(), 0.0);
            super::rotation::permute_gdn_v_grouped_inverse_inplace(x, &mut tmp, nv, nk);
        };
        for table in [&mut self.core_loras, &mut self.coda_loras] {
            let layers = Arc::get_mut(table).expect("a freshly built adapter is unshared");
            for (t, p) in layers.iter_mut().flat_map(|ls| ls.slots.iter_mut()) {
                match t {
                    LoraTarget::GdnInProjQkv => tile(&mut p.b[qk_rows * p.rank..]),
                    LoraTarget::GdnInProjA | LoraTarget::GdnInProjB => tile(&mut p.b),
                    LoraTarget::GdnOutProj => p.a.chunks_exact_mut(p.in_dim).for_each(&mut tile),
                    _ => {}
                }
            }
        }
        self
    }

    /// Total f32 parameters (the card's 62,853,632 for `ckpt_200`).
    pub fn num_params(&self) -> usize {
        let g = |t: &GateTable| t.base.len() + t.pass.len() + t.rem.len();
        let l = |ls: &LayerLoras| {
            ls.slots
                .iter()
                .map(|(_, p)| p.a.len() + p.b.len() + p.pass_delta.len() + p.rem_delta.len())
                .sum::<usize>()
        };
        let e = &self.entry;
        e.norm_s.len()
            + e.norm_a.len()
            + e.entry_a.len()
            + e.entry_b.len()
            + g(&e.g_state)
            + g(&e.g_mix)
            + self
                .mixers
                .iter()
                .map(|m| m.norm.len() + m.mix_a.len() + m.mix_b.len() + g(&m.gamma) + g(&m.dkappa))
                .sum::<usize>()
            + self.core_loras.iter().map(l).sum::<usize>()
            + self.coda_loras.iter().map(l).sum::<usize>()
    }

    /// Refuse a LoRA whose `(in, out)` disagrees with the base projection
    /// it wraps — the hook would slice the wrong rows.
    pub fn check_geometry(&self, dims: &HybridDims) -> Result<(), LoopAdapterError> {
        for ls in self.core_loras.iter().chain(self.coda_loras.iter()) {
            for (t, p) in &ls.slots {
                if (p.in_dim, p.out_dim) != t.dims(dims) {
                    return Err(LoopAdapterError::Refused(format!(
                        "{} LoRA is {}x{} but the base projection is {:?}",
                        t.key(),
                        p.in_dim,
                        p.out_dim,
                        t.dims(dims)
                    )));
                }
            }
        }
        Ok(())
    }

    /// Every core and coda LoRA has `B = 0` (the zero-init state).
    pub fn lora_inert(&self) -> bool {
        self.core_loras
            .iter()
            .chain(self.coda_loras.iter())
            .all(|ls| ls.slots.iter().all(|(_, p)| p.is_inert()))
    }

    /// Every entry/mixer gate is zero: the structural-identity state.
    pub fn gates_zero(&self) -> bool {
        self.entry.g_state.is_zero()
            && self.entry.g_mix.is_zero()
            && self
                .mixers
                .iter()
                .all(|m| m.gamma.is_zero() && m.dkappa.is_zero())
    }
}

/// A looped sequence in flight (Issue 1260 T0c). Per-pass caches persist
/// across [`LoopedSession::step`] calls, so a prompt chunk followed by
/// one-token decode steps computes exactly what one whole-sequence step
/// would: every adapter op (entry, mixers, LoRA) is row-local, and the only
/// cross-token state is the per-pass caches the chunks continue
/// ([`prefill_qwen_deltanet_range_at_into`]).
///
/// `t = 1` is the stock graph, with or without an adapter. `t > 1` requires
/// an adapter (SMELT guard); its LoRA rides the forward hook. Pass p ≥ 1
/// runs on its own [`HybridCache`] for the core range. The prelude, pass 0
/// and the coda share cache 0 (the source's `make_loop_cache` layout).
pub struct LoopedSession<'w> {
    weights: &'w QwenDeltaNetWeights,
    config: &'w Config,
    /// `Some` only when the core loops (`t > 1`).
    looped: Option<LoopedArm<'w>>,
    /// `Some((K, u))` = the training-free damped control (T2 arm b): K
    /// damped sub-steps of the core, `u` the pre-iteration row snapshot.
    damped: Option<(usize, Vec<f32>)>,
    core: std::ops::Range<usize>,
    t: usize,
    caches: Vec<HybridCache>,
    ctx: PrefillContext,
    pos: usize,
    max_positions: usize,
    logits: Vec<f32>,
}

/// The `t > 1` state: the adapter, its armed tables and row scratch.
struct LoopedArm<'w> {
    adapter: &'w LoopAdapter,
    core: Arc<LoraTable>,
    coda: Arc<LoraTable>,
    sc: RowScratch,
    anchor: Vec<f32>,
    m_prev: Vec<f32>,
}

impl<'w> LoopedSession<'w> {
    /// Validate and allocate: `max_chunk` rows per step, `max_positions`
    /// over the whole sequence (the per-pass KV capacity).
    pub fn new(
        weights: &'w QwenDeltaNetWeights,
        config: &'w Config,
        adapter: Option<&'w LoopAdapter>,
        core: std::ops::Range<usize>,
        t: usize,
        max_chunk: usize,
        max_positions: usize,
    ) -> Result<Self, LoopAdapterError> {
        let n_layers = weights.layers.len();
        if t == 0 {
            return Err(LoopAdapterError::Refused("T must be >= 1".into()));
        }
        if core.start == 0 || core.start >= core.end || core.end >= n_layers {
            return Err(LoopAdapterError::Refused(format!(
                "core {core:?} must leave a nonempty prelude and coda in {n_layers} layers"
            )));
        }
        if max_chunk == 0 || max_chunk > max_positions {
            return Err(LoopAdapterError::Refused(format!(
                "chunk capacity {max_chunk} must be in 1..={max_positions}"
            )));
        }
        let ad = match (t, adapter) {
            (1, a) => a,
            (_, None) => {
                return Err(LoopAdapterError::Refused(
                    "bare mid-layer re-execution (T > 1 without an adapter) is the SMELT-refused \
                     arm (katgpt-rs .research/073)"
                        .into(),
                ));
            }
            (_, Some(a)) => Some(a),
        };
        if let Some(a) = ad {
            if a.cfg.core_start != core.start || a.cfg.core_end != core.end {
                return Err(LoopAdapterError::Refused(format!(
                    "adapter core {}..{} != requested {core:?}",
                    a.cfg.core_start, a.cfg.core_end
                )));
            }
            if t > a.cfg.max_passes {
                return Err(LoopAdapterError::Refused(format!(
                    "T={t} > max_passes={}",
                    a.cfg.max_passes
                )));
            }
            a.check_geometry(&HybridDims::from_config(config))?;
        }
        let n = config.n_embd;
        let looped = ad.filter(|_| t > 1).map(|a| LoopedArm {
            adapter: a,
            core: Arc::new(LoraTable::new(a.core_loras.clone(), core.start)),
            coda: Arc::new(LoraTable::new(a.coda_loras.clone(), core.end)),
            sc: RowScratch::new(n, a.cfg.entry_rank.max(a.cfg.mixer_rank)),
            anchor: vec![0.0; max_chunk * n],
            m_prev: vec![0.0; max_chunk * n],
        });
        Ok(Self {
            weights,
            config,
            looped,
            damped: None,
            core,
            t,
            caches: (0..t)
                .map(|_| {
                    HybridCache::with_layer_types_bounded(
                        config,
                        &weights.layer_types,
                        max_positions,
                    )
                })
                .collect(),
            ctx: PrefillContext::new(config, max_chunk),
            pos: 0,
            max_positions,
            logits: vec![0.0; config.vocab_size],
        })
    }

    /// The training-free damped control (Issue 1260 T2 arm b; the katgpt-rs
    /// `tf_loop` / Plan 136 shape): K damped sub-steps of the core from the
    /// prelude output, `x_{k+1} = x_k + (1/K)·(core_k(x_k) − x_k)`, iteration
    /// k on its own core cache (k = 0 shares cache 0 with the prelude and
    /// coda). No adapter — this is the SMELT-sanctioned modelless arm, and
    /// `K = 1` is the stock graph. The combine is evaluated as
    /// `y + (1/K − 1)·y + (1 − 1/K)·x` (the device kernel's op order).
    pub fn new_damped(
        weights: &'w QwenDeltaNetWeights,
        config: &'w Config,
        core: std::ops::Range<usize>,
        k: usize,
        max_chunk: usize,
        max_positions: usize,
    ) -> Result<Self, LoopAdapterError> {
        let mut s = Self::new(weights, config, None, core, 1, max_chunk, max_positions)?;
        if k == 0 {
            return Err(LoopAdapterError::Refused("K must be >= 1".into()));
        }
        s.caches = (0..k)
            .map(|_| {
                HybridCache::with_layer_types_bounded(config, &weights.layer_types, max_positions)
            })
            .collect();
        s.t = k;
        s.damped = (k > 1).then(|| (k, vec![0.0; max_chunk * config.n_embd]));
        Ok(s)
    }

    /// Positions consumed so far.
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Run `tokens` (absolute positions `pos..pos + len`) through the looped
    /// stack; returns the last row's logits.
    pub fn step(
        &mut self,
        tokens: &[usize],
        scratch: &mut HybridForwardScratch,
        rope_freq: &RopeFreqTable,
    ) -> Result<&[f32], LoopAdapterError> {
        let seq = tokens.len();
        if seq == 0 || seq > self.ctx.max_prompt_len() || self.pos + seq > self.max_positions {
            return Err(LoopAdapterError::Refused(format!(
                "step of {seq} tokens at pos {} exceeds chunk {} / positions {}",
                self.pos,
                self.ctx.max_prompt_len(),
                self.max_positions
            )));
        }
        let (w, c, pos0) = (self.weights, self.config, self.pos);
        let n = c.n_embd;
        let rows = seq * n;
        let n_layers = w.layers.len();
        let core = self.core.clone();
        let ctx = &mut self.ctx;
        let mut run = |cache: &mut HybridCache, ctx: &mut PrefillContext, r| {
            prefill_qwen_deltanet_range_at_into(w, c, cache, scratch, rope_freq, ctx, seq, pos0, r)
        };
        embed_prompt(w, c, ctx, tokens);
        ctx.loop_lora = None;
        run(&mut self.caches[0], ctx, 0..core.start);
        if let Some(arm) = self.looped.as_mut() {
            arm.anchor[..rows].copy_from_slice(&ctx.hidden_rows()[..rows]);
        }
        if let Some((k, u)) = self.damped.as_mut() {
            let (dk, g) = (1.0 / *k as f32 - 1.0, 1.0 - 1.0 / *k as f32);
            for cache in self.caches.iter_mut() {
                u[..rows].copy_from_slice(&ctx.hidden_rows()[..rows]);
                run(cache, ctx, core.clone());
                for (y, &x) in ctx.hidden_rows_mut()[..rows].iter_mut().zip(&u[..rows]) {
                    *y = *y + dk * *y + g * x;
                }
            }
        } else {
            // pass 0: the stock core
            run(&mut self.caches[0], ctx, core.clone());
        }

        if let Some(arm) = self.looped.as_mut() {
            let a = arm.adapter;
            arm.m_prev[..rows].copy_from_slice(&ctx.hidden_rows()[..rows]);
            let conditioned = a.cfg.max_extra() > 0;
            for (p, cache) in self.caches.iter_mut().enumerate().skip(1) {
                let slots = conditioned.then(|| a.cfg.pass_slots(p, self.t));
                ctx.loop_lora =
                    (!arm.core.is_inert()).then(|| ArmedLora::new(arm.core.clone(), slots));
                for (x, (anc, m)) in ctx.hidden_rows_mut()[..rows].chunks_exact_mut(n).zip(
                    arm.anchor[..rows]
                        .chunks_exact(n)
                        .zip(arm.m_prev[..rows].chunks_exact(n)),
                ) {
                    a.entry.apply_row(anc, m, slots, &mut arm.sc, x);
                }
                for (i, l) in core.clone().enumerate() {
                    for (x, m) in ctx.hidden_rows_mut()[..rows]
                        .chunks_exact_mut(n)
                        .zip(arm.m_prev[..rows].chunks_exact(n))
                    {
                        a.mixers[i].apply_row(x, m, slots, &mut arm.sc);
                    }
                    run(cache, ctx, l..l + 1);
                }
                arm.m_prev[..rows].copy_from_slice(&ctx.hidden_rows()[..rows]);
            }
            // The coda LoRA is unconditioned and live only when the core loops.
            ctx.loop_lora = (!arm.coda.is_inert()).then(|| ArmedLora::new(arm.coda.clone(), None));
        }
        run(&mut self.caches[0], ctx, core.end..n_layers);
        ctx.loop_lora = None;
        self.pos += seq;

        let last = (seq - 1) * n;
        let hidden = ctx.hidden_rows_mut();
        rmsnorm_with_gamma_eps(&mut hidden[last..last + n], &w.final_norm, c.rms_norm_eps);
        w.lm_head.matvec(&hidden[last..last + n], &mut self.logits);
        Ok(&self.logits)
    }
}

/// Looped prefill → last-position logits: a one-step [`LoopedSession`].
#[allow(clippy::too_many_arguments)]
pub fn looped_prefill_logits(
    weights: &QwenDeltaNetWeights,
    config: &Config,
    adapter: Option<&LoopAdapter>,
    core: std::ops::Range<usize>,
    prompt_tokens: &[usize],
    t: usize,
    scratch: &mut HybridForwardScratch,
    rope_freq: &RopeFreqTable,
) -> Result<Vec<f32>, LoopAdapterError> {
    let seq = prompt_tokens.len().max(1);
    let mut s = LoopedSession::new(weights, config, adapter, core, t, seq, seq)?;
    Ok(s.step(prompt_tokens, scratch, rope_freq)?.to_vec())
}

#[cfg(test)]
mod tests;
