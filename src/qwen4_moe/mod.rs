//! The Qwen4-35B-A3B loader/config lane (riir-infer Issue 1305 T1).
//!
//! `Qwen4MoeForConditionalGeneration` (HF `model_type: qwen4_moe`, December
//! 2026 open series; Apache-2.0). The EXL3 **format** is already in-tree
//! (`quant::exl3`, Issue-001-verified markers); the architecture is the gap.
//! T1 pins the three loader-side pieces the forward (T2) consumes:
//!
//! 1. **Config decode** ([`Qwen4MoeConfig::from_json`]) — strict reads of the
//!    official `config.json` with typed errors naming the missing key, and
//!    the cross-checks that hold the file together (`layer_types` length vs
//!    `num_hidden_layers`, the `full_attention_interval` consistency law,
//!    the PLE 1-based layer law, the n-gram vocab math).
//! 2. **Layer plan** ([`layer_plan`]) — the 10×(3×GDN→MoE)+1×(QSA→MoE)
//!    plan derived from the config's OWN `layer_types` array, never
//!    hardcoded: `linear_attention` → a Gated-DeltaNet + MoE block,
//!    `full_attention` → a Qwen-Sparse-Attention + MoE block.
//! 3. **N-gram table reader** ([`ngram`]) — the hashed tri-gram table's
//!    mmap-never-eager load path over the `exl3_ngram_trellis` safetensors
//!    sidecar (the 10.56 GB file; RAM posture law — rows are read from the
//!    mmap and dequantized per lookup, the table is never materialized).
//!
//! Every decode law below is pinned at source this session (upstream
//! `exllamav3` @ dev, the pack author's own engine; the bit-level row codec
//! was verified numerically against both their torch codec and their CUDA
//! kernel transcription before landing). The forward-side composition lives
//! beside this module since T2: `forward` (the model decode loop + GDN
//! flavor + gated residual + MoE), `qsa` (the sparse-attention family), and
//! `ple` (the n-gram injection — this module's hash + row reader consumed,
//! never re-derived).
//! Feature `qwen4_moe` (opt-in, implies `exl3`): unarmed builds compile the
//! module to nothing. The gates live at `tests/i1305_qwen4_config_gates.rs`
//! (config/loader) and `tests/i1305_qwen4_forward_gates.rs` (the T2 forward
//! lane) — required-features rows in the same commit — the P30 law.

pub mod forward;
pub mod ngram;
pub mod pack;
pub mod ple;
pub mod qsa;
pub mod vendor;
pub mod vendor_gdn;
pub mod vendor_hc;
pub mod vendor_mlp;

pub use ngram::NgramTable;
pub use pack::Qwen4PackedModel;

use serde_json::Value;

// ---------------------------------------------------------------------------
// Errors — every refusal names the offending key (the loader-refusal law)
// ---------------------------------------------------------------------------

/// Config-decode refusals. All loud; a partial config never boots.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct Qwen4ConfigError(String);

fn err(key: &str, why: impl std::fmt::Display) -> Qwen4ConfigError {
    Qwen4ConfigError(format!("config `{key}`: {why}"))
}

fn need_u64(tc: &Value, key: &str) -> Result<u64, Qwen4ConfigError> {
    tc.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| err(key, "missing or not an unsigned integer"))
}

fn need_f64(tc: &Value, key: &str) -> Result<f64, Qwen4ConfigError> {
    tc.get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| err(key, "missing or not a number"))
}

fn need_str<'a>(tc: &'a Value, key: &str) -> Result<&'a str, Qwen4ConfigError> {
    tc.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| err(key, "missing or not a string"))
}

// ---------------------------------------------------------------------------
// Layer kinds
// ---------------------------------------------------------------------------

/// One decoder block's attention half. The MoE half is common to both
/// (`use_moe` is a family property; the dense `qwen4` member is a different
/// arch string and refuses at decode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4LayerKind {
    /// `layer_types[i] == "linear_attention"` — Gated DeltaNet
    /// (`linear_attn.*` tensors) over the MoE block.
    Gdn,
    /// `layer_types[i] == "full_attention"` — Qwen Sparse Attention
    /// (`self_attn.*` tensors + the MQA indexer) over the MoE block.
    Qsa,
}

impl Qwen4LayerKind {
    /// The config spelling this kind decodes from.
    pub fn from_layer_type(s: &str) -> Result<Self, Qwen4ConfigError> {
        match s {
            "linear_attention" => Ok(Self::Gdn),
            "full_attention" => Ok(Self::Qsa),
            other => Err(err(
                "text_config.layer_types",
                format!("unknown spelling '{other}' (expected linear_attention | full_attention)"),
            )),
        }
    }

    pub fn is_gdn(self) -> bool {
        matches!(self, Self::Gdn)
    }

    pub fn is_qsa(self) -> bool {
        matches!(self, Self::Qsa)
    }
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// The decoded `config.json` text half — every field the loader/forward
/// reads, decoded strictly (T0 census values carried in the doc comments).
#[derive(Clone, Debug)]
pub struct Qwen4TextConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    /// The per-layer attention kinds, decoded verbatim from
    /// `text_config.layer_types` (40 entries on the 35B: 3×GDN+1×QSA ×10).
    pub layer_types: Vec<Qwen4LayerKind>,
    /// `full_attention_interval` (4) — a REDUNDANT encoding of the layer
    /// pattern; decoded and cross-checked against `layer_types`, never used
    /// to derive them (the explicit array is the authority).
    pub full_attention_interval: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f64,
    pub tie_word_embeddings: bool,
    pub max_position_embeddings: usize,
    /// `attention_bias` (false on the 35B — carried because it changes every
    /// projection's shape contract, refused when true until a pack asks).
    pub attention_bias: bool,

    // — full attention (QSA) —
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    /// `partial_rotary_factor` (0.25 → 64 of 256 dims rotated).
    pub partial_rotary_factor: f64,
    pub rope_theta: f64,
    /// `rope_parameters.mrope_section` ([11, 11, 10]; interleave pinned by
    /// `rope_parameters.mrope_interleaved == true` — refused otherwise).
    pub mrope_section: [usize; 3],

    // — QSA MQA indexer (the new attention family) —
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    /// `indexer_budget` (2048) — the selection budget in TOKENS.
    pub indexer_budget: usize,
    /// `indexer_compress_ratio` (4) — selected units = budget / ratio
    /// (= 512 blocks; the issue table's "budget 512 blocks" restated).
    pub indexer_compress_ratio: usize,

    // — Gated DeltaNet (linear attention) —
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    /// `output_gate_type` ("sigmoid" on the 35B; the GDN output-norm gate).
    pub output_gate_type: String,
    /// `mamba_ssm_dtype` ("float32" — the state-canonical f32 law; refused
    /// on any other spelling until a checkpoint needs one).
    pub mamba_ssm_dtype: String,

    // — MoE —
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub router_aux_loss_coef: f64,
    /// `norm_topk_prob` — ABSENT from the saved 35B config; the transformers
    /// class default (`true`) is decoded here and `false` REFUSES: the MoE
    /// forward renormalizes the kept router weights unconditionally, so a
    /// false-carrying pack would silently misroute (decode-time refusal
    /// until a pack asks — the `attention_bias` pattern).
    pub norm_topk_prob: bool,

    // — gated residual (hyper connections) —
    /// `hc_count` (4) — the fp32 stream-stack width (hc_mult).
    pub hc_count: usize,
    /// `hc_lowrank` (256) — the low-rank mix-gate bottleneck.
    pub hc_lowrank: usize,

    // — PLE / n-gram —
    /// `ple_layer_ids` — **1-BASED** HF layer numbers (the exllamav3 wiring
    /// reads `(idx + 1) in ple_layer_ids`; the 35B's `[2]` lands the PLE
    /// module at 0-based block 1, key `layers.1.ple` — matches the pack's
    /// tensor names and the separate table file).
    pub ple_layer_ids: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    /// `ngram_size` (3 = tri-grams; n-gram orders 2..=ngram_size are hashed).
    pub ngram_size: usize,
    /// `ngram_vocab_size_base` (10,000,000 — the per-head bucket base).
    pub ngram_vocab_size_base: usize,
    pub heads_per_ngram: usize,
    pub split_ngram_parts: usize,
    pub make_ngram_vocab_size_divisible_by: usize,

    // — MTP —
    pub mtp_num_hidden_layers: usize,
    pub mtp_use_dedicated_embeddings: bool,
    pub mtp_hybrid: bool,
    /// `mtp.layer_types` (["full_attention"] on the 35B).
    pub mtp_layer_types: Vec<String>,
    /// `eos_token_id` (text half; 248044 — the n-gram hash boundary id).
    pub eos_token_id: usize,
}

/// The decoded top-level config: the text half plus the multimodal token ids
/// the loader needs (vision tower itself stays DEFERRED per the issue).
#[derive(Clone, Debug)]
pub struct Qwen4MoeConfig {
    pub text: Qwen4TextConfig,
    pub image_token_id: usize,
    pub vision_start_token_id: usize,
    pub vision_end_token_id: usize,
    /// `vision_config` present (the 35B ships one; BF16 in every pack).
    /// Carried as a marker only — the tower decode is T5-deferred, and a
    /// text-only consumer ignores it.
    pub vision_present: bool,
}

impl Qwen4MoeConfig {
    /// The `architectures[0]` spelling this lane decodes.
    pub const ARCH_STRING: &'static str = "Qwen4MoeForConditionalGeneration";
    /// The `model_type` spelling (top level AND text half).
    pub const MODEL_TYPE: &'static str = "qwen4_moe";

    /// Strict decode of an official `config.json`. Every required field
    /// reads with a typed error naming the key; the cross-checks below
    /// hold the file together (a malformed config refuses before any
    /// tensor is opened).
    pub fn from_json(v: &Value) -> Result<Self, Qwen4ConfigError> {
        let arch = v
            .get("architectures")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_str)
            .ok_or_else(|| err("architectures", "missing or empty"))?;
        if arch != Self::ARCH_STRING {
            return Err(err(
                "architectures",
                format!("expected {}, got '{arch}'", Self::ARCH_STRING),
            ));
        }
        let model_type = need_str(v, "model_type")?;
        if model_type != Self::MODEL_TYPE {
            return Err(err(
                "model_type",
                format!("expected {}, got '{model_type}'", Self::MODEL_TYPE),
            ));
        }
        let tc = v
            .get("text_config")
            .filter(|t| t.is_object())
            .ok_or_else(|| err("text_config", "missing or not an object"))?;
        let text = Self::decode_text(tc)?;

        let image_token_id = need_u64(v, "image_token_id")? as usize;
        let vision_start_token_id = need_u64(v, "vision_start_token_id")? as usize;
        let vision_end_token_id = need_u64(v, "vision_end_token_id")? as usize;
        let vision_present = v.get("vision_config").is_some();

        Ok(Self {
            text,
            image_token_id,
            vision_start_token_id,
            vision_end_token_id,
            vision_present,
        })
    }

    /// Decode from the file's bytes.
    #[allow(clippy::should_implement_trait)] // the repo's decode-verb convention (from_json/from_str/from_dir)
    pub fn from_str(json: &str) -> Result<Self, Qwen4ConfigError> {
        let v: Value = serde_json::from_str(json)
            .map_err(|e| err("config.json", format!("not valid JSON: {e}")))?;
        Self::from_json(&v)
    }

    /// Decode from a pack/model directory's `config.json`.
    pub fn from_dir(dir: &std::path::Path) -> Result<Self, Qwen4ConfigError> {
        let path = dir.join("config.json");
        let s = std::fs::read_to_string(&path).map_err(|e| {
            err(
                "config.json",
                format!("failed to read {}: {e}", path.display()),
            )
        })?;
        Self::from_str(&s)
    }

    fn decode_text(tc: &Value) -> Result<Qwen4TextConfig, Qwen4ConfigError> {
        let model_type = need_str(tc, "model_type")?;
        if model_type != "qwen4_moe_text" {
            return Err(err(
                "text_config.model_type",
                format!("expected 'qwen4_moe_text', got '{model_type}'"),
            ));
        }

        // — core dims —
        let hidden_size = need_u64(tc, "hidden_size")? as usize;
        let num_hidden_layers = need_u64(tc, "num_hidden_layers")? as usize;
        let vocab_size = need_u64(tc, "vocab_size")? as usize;
        let rms_norm_eps = need_f64(tc, "rms_norm_eps")?;
        let tie_word_embeddings = tc
            .get("tie_word_embeddings")
            .and_then(Value::as_bool)
            .ok_or_else(|| err("text_config.tie_word_embeddings", "missing or not a bool"))?;
        let max_position_embeddings = need_u64(tc, "max_position_embeddings")? as usize;
        let attention_bias = tc
            .get("attention_bias")
            .and_then(Value::as_bool)
            .ok_or_else(|| err("text_config.attention_bias", "missing or not a bool"))?;
        if attention_bias {
            return Err(err(
                "text_config.attention_bias",
                "true carries per-projection biases this loader does not read yet",
            ));
        }

        // — layer plan (the explicit array is the authority) —
        let layer_arr = tc
            .get("layer_types")
            .and_then(Value::as_array)
            .ok_or_else(|| err("text_config.layer_types", "missing or not an array"))?;
        let mut layer_types = Vec::with_capacity(layer_arr.len());
        for (i, e) in layer_arr.iter().enumerate() {
            let s = e
                .as_str()
                .ok_or_else(|| err(&format!("text_config.layer_types[{i}]"), "not a string"))?;
            layer_types.push(Qwen4LayerKind::from_layer_type(s)?);
        }
        if layer_types.len() != num_hidden_layers {
            return Err(err(
                "text_config.layer_types",
                format!(
                    "{} entries vs num_hidden_layers {num_hidden_layers}",
                    layer_types.len()
                ),
            ));
        }
        let full_attention_interval = need_u64(tc, "full_attention_interval")? as usize;
        // The consistency law: the interval encoding and the explicit array
        // must agree — layer i is full attention iff (i+1) % interval == 0.
        for (i, lt) in layer_types.iter().enumerate() {
            let interval_says_full = (i + 1) % full_attention_interval == 0;
            if interval_says_full != lt.is_qsa() {
                return Err(err(
                    "text_config.full_attention_interval",
                    format!(
                        "disagrees with layer_types[{i}]: interval says \
                         full_attention={interval_says_full}, array says {}",
                        if lt.is_qsa() {
                            "full_attention"
                        } else {
                            "linear_attention"
                        }
                    ),
                ));
            }
        }

        // — QSA —
        let num_attention_heads = need_u64(tc, "num_attention_heads")? as usize;
        let num_key_value_heads = need_u64(tc, "num_key_value_heads")? as usize;
        let head_dim = need_u64(tc, "head_dim")? as usize;
        let partial_rotary_factor = need_f64(tc, "partial_rotary_factor")?;
        let rope = tc
            .get("rope_parameters")
            .filter(|r| r.is_object())
            .ok_or_else(|| err("text_config.rope_parameters", "missing or not an object"))?;
        let rope_theta = need_f64(rope, "rope_theta")?;
        let mrope_interleaved = rope
            .get("mrope_interleaved")
            .and_then(Value::as_bool)
            .ok_or_else(|| {
                err(
                    "text_config.rope_parameters.mrope_interleaved",
                    "missing or not a bool",
                )
            })?;
        if !mrope_interleaved {
            return Err(err(
                "text_config.rope_parameters.mrope_interleaved",
                "false (paired mrope) not decoded by this lane",
            ));
        }
        let mrope_arr = rope
            .get("mrope_section")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                err(
                    "text_config.rope_parameters.mrope_section",
                    "missing or not an array",
                )
            })?;
        if mrope_arr.len() != 3 {
            return Err(err(
                "text_config.rope_parameters.mrope_section",
                format!("expected 3 sections (t/h/w), got {}", mrope_arr.len()),
            ));
        }
        let mut mrope_section = [0usize; 3];
        for (i, e) in mrope_arr.iter().enumerate() {
            mrope_section[i] = e.as_u64().ok_or_else(|| {
                err(
                    &format!("text_config.rope_parameters.mrope_section[{i}]"),
                    "not an integer",
                )
            })? as usize;
        }
        // The rope-dims consistency law: sections sum to HALF the rotated
        // dim count (cos+sin halves), rotated dims = head_dim * partial
        // factor. 35B: (11+11+10)*2 = 64 = 256 * 0.25.
        let rotated = (head_dim as f64 * partial_rotary_factor) as usize;
        let section_sum: usize = mrope_section.iter().sum();
        if section_sum * 2 != rotated {
            return Err(err(
                "text_config.rope_parameters.mrope_section",
                format!(
                    "sections sum {section_sum} (x2 = {}) != rotated dims {rotated} \
                     (head_dim {head_dim} x partial {partial_rotary_factor})",
                    section_sum * 2
                ),
            ));
        }

        // — QSA MQA indexer —
        let indexer_n_heads = need_u64(tc, "indexer_n_heads")? as usize;
        let indexer_kv_heads = need_u64(tc, "indexer_kv_heads")? as usize;
        let indexer_head_dim = need_u64(tc, "indexer_head_dim")? as usize;
        let indexer_budget = need_u64(tc, "indexer_budget")? as usize;
        let indexer_compress_ratio = need_u64(tc, "indexer_compress_ratio")? as usize;

        // — GDN —
        let linear_num_key_heads = need_u64(tc, "linear_num_key_heads")? as usize;
        let linear_num_value_heads = need_u64(tc, "linear_num_value_heads")? as usize;
        let linear_key_head_dim = need_u64(tc, "linear_key_head_dim")? as usize;
        let linear_value_head_dim = need_u64(tc, "linear_value_head_dim")? as usize;
        let linear_conv_kernel_dim = need_u64(tc, "linear_conv_kernel_dim")? as usize;
        let output_gate_type = need_str(tc, "output_gate_type")?.to_string();
        if output_gate_type != "sigmoid" {
            return Err(err(
                "text_config.output_gate_type",
                format!("'{output_gate_type}' not decoded by this lane (35B pins sigmoid)"),
            ));
        }
        let mamba_ssm_dtype = need_str(tc, "mamba_ssm_dtype")?.to_string();
        if mamba_ssm_dtype != "float32" {
            return Err(err(
                "text_config.mamba_ssm_dtype",
                format!("'{mamba_ssm_dtype}' not decoded by this lane (35B pins float32)"),
            ));
        }

        // — MoE —
        let num_experts = need_u64(tc, "num_experts")? as usize;
        let num_experts_per_tok = need_u64(tc, "num_experts_per_tok")? as usize;
        let moe_intermediate_size = need_u64(tc, "moe_intermediate_size")? as usize;
        let shared_expert_intermediate_size =
            need_u64(tc, "shared_expert_intermediate_size")? as usize;
        let router_aux_loss_coef = need_f64(tc, "router_aux_loss_coef")?;
        // Optional (absent on the 35B): the class default `true`. An explicit
        // `false` refuses — the forward renormalizes unconditionally.
        let norm_topk_prob = tc
            .get("norm_topk_prob")
            .map(|b| {
                b.as_bool()
                    .ok_or_else(|| err("text_config.norm_topk_prob", "present but not a bool"))
            })
            .transpose()?
            .unwrap_or(true);
        if !norm_topk_prob {
            return Err(err(
                "text_config.norm_topk_prob",
                "false renorm-off routing is not decoded by this lane yet",
            ));
        }

        // — gated residual —
        let hc_count = need_u64(tc, "hc_count")? as usize;
        let hc_lowrank = need_u64(tc, "hc_lowrank")? as usize;

        // — PLE / n-gram —
        let ple_arr = tc
            .get("ple_layer_ids")
            .and_then(Value::as_array)
            .ok_or_else(|| err("text_config.ple_layer_ids", "missing or not an array"))?;
        let mut ple_layer_ids = Vec::with_capacity(ple_arr.len());
        for (i, e) in ple_arr.iter().enumerate() {
            let id = e
                .as_u64()
                .ok_or_else(|| err(&format!("text_config.ple_layer_ids[{i}]"), "not an integer"))?
                as usize;
            if id == 0 || id > num_hidden_layers {
                return Err(err(
                    "text_config.ple_layer_ids",
                    format!("[{i}] = {id} outside the 1-based layer range 1..={num_hidden_layers}"),
                ));
            }
            ple_layer_ids.push(id);
        }
        let ple_embed_dim = need_u64(tc, "ple_embed_dim")? as usize;
        let ple_conv_kernel_size = need_u64(tc, "ple_conv_kernel_size")? as usize;
        let ngram_size = need_u64(tc, "ngram_size")? as usize;
        if ngram_size < 2 {
            return Err(err(
                "text_config.ngram_size",
                format!("{ngram_size} < 2 (the hash emits orders 2..=ngram_size)"),
            ));
        }
        let ngram_vocab_size_base = need_u64(tc, "ngram_vocab_size_base")? as usize;
        let heads_per_ngram = need_u64(tc, "heads_per_ngram")? as usize;
        let split_ngram_parts = need_u64(tc, "split_ngram_parts")? as usize;
        let make_ngram_vocab_size_divisible_by =
            need_u64(tc, "make_ngram_vocab_size_divisible_by")? as usize;
        // The n-gram head law: (ngram_size - 1) orders x heads_per_ngram
        // heads; the table row width = ple_embed_dim / num_heads.
        let num_heads = (ngram_size - 1) * heads_per_ngram;
        if num_heads == 0 || !ple_embed_dim.is_multiple_of(num_heads) {
            return Err(err(
                "text_config.ple_embed_dim",
                format!(
                    "{ple_embed_dim} not divisible by the n-gram head count \
                     {num_heads} = (ngram_size {ngram_size} - 1) x heads_per_ngram {heads_per_ngram}"
                ),
            ));
        }

        // — MTP —
        let mtp_num_hidden_layers = need_u64(tc, "mtp_num_hidden_layers")? as usize;
        let mtp_use_dedicated_embeddings = tc
            .get("mtp_use_dedicated_embeddings")
            .and_then(Value::as_bool)
            .ok_or_else(|| {
                err(
                    "text_config.mtp_use_dedicated_embeddings",
                    "missing or not a bool",
                )
            })?;
        let mtp = tc
            .get("mtp")
            .filter(|m| m.is_object())
            .ok_or_else(|| err("text_config.mtp", "missing or not an object"))?;
        let mtp_hybrid = mtp
            .get("hybrid")
            .and_then(Value::as_bool)
            .ok_or_else(|| err("text_config.mtp.hybrid", "missing or not a bool"))?;
        let mtp_layer_arr = mtp
            .get("layer_types")
            .and_then(Value::as_array)
            .ok_or_else(|| err("text_config.mtp.layer_types", "missing or not an array"))?;
        let mut mtp_layer_types = Vec::with_capacity(mtp_layer_arr.len());
        for (i, e) in mtp_layer_arr.iter().enumerate() {
            let s = e
                .as_str()
                .ok_or_else(|| err(&format!("text_config.mtp.layer_types[{i}]"), "not a string"))?;
            mtp_layer_types.push(s.to_string());
        }
        let eos_token_id = tc
            .get("eos_token_id")
            .and_then(|e| match e {
                Value::Number(n) => n.as_u64(),
                Value::Array(a) => a.first().and_then(Value::as_u64),
                _ => None,
            })
            .ok_or_else(|| err("text_config.eos_token_id", "missing or not an integer/list"))?
            as usize;

        Ok(Qwen4TextConfig {
            hidden_size,
            num_hidden_layers,
            layer_types,
            full_attention_interval,
            vocab_size,
            rms_norm_eps,
            tie_word_embeddings,
            max_position_embeddings,
            attention_bias,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            partial_rotary_factor,
            rope_theta,
            mrope_section,
            indexer_n_heads,
            indexer_kv_heads,
            indexer_head_dim,
            indexer_budget,
            indexer_compress_ratio,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            output_gate_type,
            mamba_ssm_dtype,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            router_aux_loss_coef,
            norm_topk_prob,
            hc_count,
            hc_lowrank,
            ple_layer_ids,
            ple_embed_dim,
            ple_conv_kernel_size,
            ngram_size,
            ngram_vocab_size_base,
            heads_per_ngram,
            split_ngram_parts,
            make_ngram_vocab_size_divisible_by,
            mtp_num_hidden_layers,
            mtp_use_dedicated_embeddings,
            mtp_hybrid,
            mtp_layer_types,
            eos_token_id,
        })
    }

    // — derived views (the forward's geometry) —

    /// QSA indexer selected units per layer: budget / compress ratio
    /// (2048 / 4 = 512 blocks on the 35B).
    pub fn indexer_selected_units(&self) -> usize {
        self.text.indexer_budget / self.text.indexer_compress_ratio
    }

    /// N-gram hash heads: (ngram_size − 1) orders × heads_per_ngram
    /// (16 on the 35B: 8 bigram + 8 trigram).
    pub fn ngram_num_heads(&self) -> usize {
        (self.text.ngram_size - 1) * self.text.heads_per_ngram
    }

    /// N-gram per-head row width: ple_embed_dim / heads (128 on the 35B —
    /// the `exl3_ngram_trellis` file's `row_dim`).
    pub fn ngram_row_dim(&self) -> usize {
        self.text.ple_embed_dim / self.ngram_num_heads()
    }

    /// Whether 0-based decoder block `idx` carries the PLE / n-gram
    /// injection (the config's ids are 1-BASED).
    pub fn is_ple_layer(&self, idx: usize) -> bool {
        self.text.ple_layer_ids.contains(&(idx + 1))
    }
}

// ---------------------------------------------------------------------------
// Layer plan
// ---------------------------------------------------------------------------

/// The derived per-block plan: attention kind per block, in file order.
///
/// Derived from the config's OWN `layer_types` (never hardcoded) and
/// re-checked against the interval encoding (already done at decode).
/// Attribution debug gate (offline lane only): `RIIR_QWEN4_MOE_DEBUG=1` arms
/// the per-layer router-margin print inside `moe_forward`. Read once, cached.
pub fn moe_debug_armed() -> bool {
    static ARMED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ARMED.get_or_init(|| std::env::var("RIIR_QWEN4_MOE_DEBUG").as_deref() == Ok("1"))
}

/// The layer the direction-resolved sensitivity probe runs at
/// (`RIIR_QWEN4_MOE_PROBE_LAYER=<n>`), read once.
pub fn moe_debug_probe_layer() -> Option<usize> {
    static LAYER: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *LAYER.get_or_init(|| {
        std::env::var("RIIR_QWEN4_MOE_PROBE_LAYER")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
    })
}

pub fn layer_plan(config: &Qwen4MoeConfig) -> Result<Vec<Qwen4LayerKind>, Qwen4ConfigError> {
    let plan = config.text.layer_types.clone();
    if plan.len() != config.text.num_hidden_layers {
        return Err(err(
            "layer_plan",
            format!(
                "{} entries vs num_hidden_layers {}",
                plan.len(),
                config.text.num_hidden_layers
            ),
        ));
    }
    Ok(plan)
}

/// The PLE injection sites as 0-based block indices, ascending
/// (the 35B: `[1]` — the module keyed `layers.1.ple`).
pub fn ple_block_indices(config: &Qwen4MoeConfig) -> Vec<usize> {
    let mut v: Vec<usize> = config.text.ple_layer_ids.iter().map(|id| id - 1).collect();
    v.sort_unstable();
    v.dedup();
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pinned official text_config, ABRIDGED to 4 layers (the plan
    /// pattern kept; the full 40-layer file is the integration gate's
    /// golden — this fixture only has to decode).
    fn official_text_json() -> String {
        r#"{
            "model_type": "qwen4_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "vocab_size": 248320,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false,
            "max_position_embeddings": 1048576,
            "attention_bias": false,
            "layer_types": ["linear_attention","linear_attention","linear_attention","full_attention"],
            "full_attention_interval": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {
                "mrope_interleaved": true,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default"
            },
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "output_gate_type": "sigmoid",
            "mamba_ssm_dtype": "float32",
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "router_aux_loss_coef": 0.001,
            "hc_count": 4,
            "hc_lowrank": 256,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2048,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "ngram_vocab_size_base": 10000000,
            "heads_per_ngram": 8,
            "split_ngram_parts": 128,
            "make_ngram_vocab_size_divisible_by": 512,
            "mtp_num_hidden_layers": 1,
            "mtp_use_dedicated_embeddings": false,
            "mtp": {
                "hybrid": true,
                "layer_types": ["full_attention"],
                "mtp_use_hidden_state_from_layer": null,
                "num_hidden_layers": 1,
                "rope_theta": 10000000
            },
            "eos_token_id": 248044
        }"#
        .to_string()
    }

    fn top(text: &str) -> String {
        format!(
            r#"{{
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "model_type": "qwen4_moe",
                "image_token_id": 248056,
                "vision_start_token_id": 248053,
                "vision_end_token_id": 248054,
                "vision_config": {{"depth": 27}},
                "text_config": {text}
            }}"#
        )
    }

    #[test]
    fn decodes_the_official_shape() {
        let c = Qwen4MoeConfig::from_str(&top(&official_text_json())).expect("decodes");
        assert_eq!(c.text.hidden_size, 2048);
        assert_eq!(c.text.num_hidden_layers, 4);
        assert_eq!(c.text.layer_types.len(), 4);
        assert_eq!(c.indexer_selected_units(), 512);
        assert_eq!(c.ngram_num_heads(), 16);
        assert_eq!(c.ngram_row_dim(), 128);
        assert!(c.is_ple_layer(1));
        assert!(!c.is_ple_layer(0));
        assert!(c.vision_present);
        assert_eq!(c.text.eos_token_id, 248044);
    }

    #[test]
    fn interval_array_disagreement_refuses() {
        let text = official_text_json().replace(
            "\"full_attention_interval\": 4",
            "\"full_attention_interval\": 5",
        );
        let e = Qwen4MoeConfig::from_str(&top(&text)).expect_err("refuses");
        assert!(e.to_string().contains("full_attention_interval"), "{e}");
    }

    #[test]
    fn wrong_arch_refuses_by_name() {
        let json = top(&official_text_json()).replace(
            "Qwen4MoeForConditionalGeneration",
            "Qwen4ForConditionalGeneration",
        );
        let e = Qwen4MoeConfig::from_str(&json).expect_err("refuses");
        assert!(
            e.to_string().contains("Qwen4MoeForConditionalGeneration"),
            "{e}"
        );
    }

    #[test]
    fn missing_key_refuses_naming_the_key() {
        let text = official_text_json().replace("\"hc_count\": 4,", "");
        let e = Qwen4MoeConfig::from_str(&top(&text)).expect_err("refuses");
        assert!(e.to_string().contains("hc_count"), "{e}");
    }

    #[test]
    fn mrope_sections_must_sum_to_half_the_rotated_dims() {
        let text = official_text_json().replace("[11, 11, 10]", "[11, 11, 11]");
        let e = Qwen4MoeConfig::from_str(&top(&text)).expect_err("refuses");
        assert!(e.to_string().contains("mrope_section"), "{e}");
    }

    #[test]
    fn ple_ids_are_one_based_and_range_checked() {
        let text = official_text_json().replace("\"ple_layer_ids\": [2]", "\"ple_layer_ids\": [0]");
        let e = Qwen4MoeConfig::from_str(&top(&text)).expect_err("refuses");
        assert!(e.to_string().contains("1-based"), "{e}");
    }
}
