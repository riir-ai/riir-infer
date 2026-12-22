//! Issue 1305 T2 gates — the Qwen4 CPU-reference decode forward
//! (`qwen4_moe::forward` + `qsa` + `ple`).
//!
//! Required-features `qwen4_moe` (the P30 law: a `#![cfg]`-gated target
//! without its row prints `ok. 0 passed`, exit 0, forever).
//!
//! The gates pin the END-TO-END laws the in-module unit tests cannot see:
//! the decode→forward seam (the fixture config decodes through the strict
//! T1 decoder), validate refusal arms, run determinism, the reset identity,
//! the bounded-position refusal, the PLE ring/carry behavior, and the QSA
//! selection identity at short context — over a scaled-down Qwen4 fixture
//! (GDN 2k→4v interleave, QSA budget-8 indexer, 4-expert MoE, hc-4 streams,
//! PLE on block 1 + a synthetic n-gram side table).
//!
//! The real-capture parity bar (bit-exact vs an upstream reference at the
//! reference posture) is T3's lane — this file pins the reference's own
//! structural laws.

#![cfg(feature = "qwen4_moe")]

use riir_infer_core::qwen4_moe::forward::{
    ExpertStore, Qwen4DecodeState, Qwen4Expert, Qwen4ForwardScratch, Qwen4GdnLayer, Qwen4Hc,
    Qwen4LayerWeights, Qwen4ModelWeights, Qwen4MoeLayer,
};
use riir_infer_core::qwen4_moe::ngram::NgramTable;
use riir_infer_core::qwen4_moe::ple::PleWeights;
use riir_infer_core::qwen4_moe::qsa::QsaLayerWeights;
use riir_infer_core::qwen4_moe::{Qwen4LayerKind, Qwen4MoeConfig, Qwen4TextConfig, layer_plan};
use riir_infer_core::rope::RopeFreqTable;

// ————————————————————————————————————————————————————————————————————
// The fixture config, as JSON through the strict decoder (the
// decode→forward seam the reference consumes).
// ————————————————————————————————————————————————————————————————————

const FIXTURE_CONFIG_JSON: &str = r##"{
  "architectures": ["Qwen4MoeForConditionalGeneration"],
  "model_type": "qwen4_moe",
  "image_token_id": 248056,
  "vision_start_token_id": 248053,
  "vision_end_token_id": 248054,
  "vision_config": {"model_type": "qwen4_moe_vision", "depth": 1},
  "text_config": {
    "model_type": "qwen4_moe_text",
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "layer_types": ["linear_attention", "linear_attention", "full_attention", "linear_attention"],
    "full_attention_interval": 3,
    "vocab_size": 96,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": false,
    "max_position_embeddings": 4096,
    "attention_bias": false,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "partial_rotary_factor": 0.25,
    "rope_theta": 10000000,
    "rope_parameters": {
      "rope_type": "default",
      "mrope_interleaved": true,
      "mrope_section": [2, 1, 1],
      "partial_rotary_factor": 0.25,
      "rope_theta": 10000000
    },
    "indexer_n_heads": 2,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 8,
    "indexer_budget": 8,
    "indexer_compress_ratio": 4,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 8,
    "linear_value_head_dim": 8,
    "linear_conv_kernel_dim": 4,
    "output_gate_type": "sigmoid",
    "mamba_ssm_dtype": "float32",
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 16,
    "shared_expert_intermediate_size": 16,
    "router_aux_loss_coef": 0.001,
    "hc_count": 4,
    "hc_lowrank": 8,
    "ple_layer_ids": [2],
    "ple_embed_dim": 64,
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "ngram_vocab_size_base": 100,
    "heads_per_ngram": 2,
    "split_ngram_parts": 8,
    "make_ngram_vocab_size_divisible_by": 64,
    "mtp": {
      "hybrid": true,
      "layer_types": [],
      "mtp_use_hidden_state_from_layer": null,
      "num_hidden_layers": 0,
      "rope_theta": 10000000
    },
    "mtp_num_hidden_layers": 0,
    "mtp_use_dedicated_embeddings": false,
    "eos_token_id": 42
  }
}
"##;

/// xorshift64* filler — deterministic, no rand dep (the ngram lib-test law).
struct Fill(u64);

impl Fill {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        // Scale to ±0.25 — small weights keep softmaxes and norms sane.
        let v = (self.0 >> 11) as f32 / ((1u64 << 53) as f32);
        (v - 0.5) * 0.5
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next()).collect()
    }
}

// ————————————————————————————————————————————————————————————————————
// Weights fixtures
// ————————————————————————————————————————————————————————————————————

fn gdn_weights(cfg: &Qwen4TextConfig, f: &mut Fill) -> Qwen4GdnLayer {
    let d = cfg.hidden_size;
    let n_k = cfg.linear_num_key_heads;
    let n_v = cfg.linear_num_value_heads;
    let kd = cfg.linear_key_head_dim;
    let conv_dim = (2 * n_k + n_v) * kd;
    // a_log: the loader law — the container HOLDS −exp(A_log_raw); the
    // fixture picks A_log_raw ∈ [0.01, 1] and applies −exp once.
    let a_log: Vec<f32> = (0..n_v)
        .map(|h| -(0.05f32 + 0.05 * h as f32).exp())
        .collect();
    let a_log_raw: Vec<f32> = (0..n_v).map(|h| 0.05f32 + 0.05 * h as f32).collect();
    Qwen4GdnLayer {
        in_proj_qkv: f.vec(conv_dim * d),
        in_proj_z: f.vec(n_v * cfg.linear_value_head_dim * d),
        in_proj_a: f.vec(n_v * d),
        in_proj_b: f.vec(n_v * d),
        out_proj: f.vec(d * n_v * cfg.linear_value_head_dim),
        conv1d: f.vec(conv_dim * cfg.linear_conv_kernel_dim),
        a_log,
        a_log_raw,
        dt_bias: f.vec(n_v),
        norm: f.vec(cfg.linear_value_head_dim),
        vendor_out_proj: None,
        vendor_gdn_bundle: None,
    }
}

fn qsa_weights(cfg: &Qwen4TextConfig, f: &mut Fill) -> QsaLayerWeights {
    let d = cfg.hidden_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let idx_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
    QsaLayerWeights {
        q_proj: f.vec(q_dim * 2 * d),
        k_proj: f.vec(kv_dim * d),
        v_proj: f.vec(kv_dim * d),
        o_proj: f.vec(d * q_dim),
        q_norm: f.vec(cfg.head_dim),
        k_norm: f.vec(cfg.head_dim),
        index_qk_proj: f.vec(idx_dim * d),
        index_q_norm: f.vec(cfg.indexer_head_dim),
        index_k_norm: f.vec(cfg.indexer_head_dim),
        vendor: None,
    }
}

fn moe_weights(cfg: &Qwen4TextConfig, f: &mut Fill) -> Qwen4MoeLayer {
    let d = cfg.hidden_size;
    let si = cfg.shared_expert_intermediate_size;
    let mi = cfg.moe_intermediate_size;
    Qwen4MoeLayer {
        router: f.vec(cfg.num_experts * d),
        shared_gate: f.vec(d),
        shared_gate_proj: f.vec(si * d),
        shared_up_proj: f.vec(si * d),
        shared_down_proj: f.vec(d * si),
        experts: ExpertStore::Dense(
            (0..cfg.num_experts)
                .map(|_| Qwen4Expert {
                    gate_proj: f.vec(mi * d),
                    up_proj: f.vec(mi * d),
                    down_proj: f.vec(d * mi),
                })
                .collect(),
        ),
        vendor_shared_down: None,
        vendor_shared_gu: None,
    }
}

fn hc_weights(cfg: &Qwen4TextConfig, f: &mut Fill, site: bool) -> Qwen4Hc {
    let hc_hidden = cfg.hc_count * cfg.hidden_size;
    let rank = cfg.hc_lowrank;
    Qwen4Hc {
        hc_norm: f.vec(hc_hidden),
        mix_down: f.vec(rank * hc_hidden),
        mix_up: f.vec(hc_hidden * rank),
        inject: site.then(|| f.vec(cfg.hc_count * hc_hidden)),
        vendor_hc: None,
    }
}

fn ple_weights(cfg: &Qwen4TextConfig, f: &mut Fill) -> PleWeights {
    let hc_hidden = cfg.hc_count * cfg.hidden_size;
    PleWeights {
        key_proj: f.vec(hc_hidden * cfg.ple_embed_dim),
        value_proj: f.vec(cfg.hidden_size * cfg.ple_embed_dim),
        norm_key: f.vec(hc_hidden),
        norm_query: f.vec(hc_hidden),
        norm_conv: f.vec(hc_hidden),
        conv1d: f.vec(hc_hidden * cfg.ple_conv_kernel_size),
    }
}

/// The full fixture model over the decoded config (every block's weights
/// fresh from one deterministic filler).
fn fixture_model(cfg: &Qwen4TextConfig) -> Qwen4ModelWeights {
    let mut f = Fill(0x9E37_79B9_7F4A_7C15);
    let plan = layer_plan(&fixture_top(cfg)).expect("plan derives");
    assert_eq!(plan.len(), cfg.layer_types.len());
    let layers = cfg
        .layer_types
        .iter()
        .enumerate()
        .map(|(i, kind)| {
            let (gdn, qsa) = match kind {
                Qwen4LayerKind::Gdn => (Some(gdn_weights(cfg, &mut f)), None),
                Qwen4LayerKind::Qsa => (None, Some(qsa_weights(cfg, &mut f))),
            };
            Qwen4LayerWeights {
                kind: *kind,
                gdn,
                qsa,
                moe: moe_weights(cfg, &mut f),
                attn_hc: hc_weights(cfg, &mut f, true),
                mlp_hc: hc_weights(cfg, &mut f, true),
                ple: (i == 1).then(|| ple_weights(cfg, &mut f)),
            }
        })
        .collect();
    Qwen4ModelWeights {
        embed: f.vec(cfg.vocab_size * cfg.hidden_size),
        layers,
        final_mixer: hc_weights(cfg, &mut f, false),
        lm_head: f.vec(cfg.vocab_size * cfg.hidden_size),
        vendor_lm_head: None, // the reference posture — arming is a loader behavior
        ngram_table: None,    // mounted separately by the caller
    }
}

fn fixture_top(cfg: &Qwen4TextConfig) -> Qwen4MoeConfig {
    let mut top = Qwen4MoeConfig::from_str(FIXTURE_CONFIG_JSON).expect("fixture config decodes");
    top.text = clone_cfg(cfg);
    top
}

fn clone_cfg(cfg: &Qwen4TextConfig) -> Qwen4TextConfig {
    Qwen4TextConfig {
        hidden_size: cfg.hidden_size,
        num_hidden_layers: cfg.num_hidden_layers,
        layer_types: cfg.layer_types.clone(),
        full_attention_interval: cfg.full_attention_interval,
        vocab_size: cfg.vocab_size,
        rms_norm_eps: cfg.rms_norm_eps,
        tie_word_embeddings: cfg.tie_word_embeddings,
        max_position_embeddings: cfg.max_position_embeddings,
        attention_bias: cfg.attention_bias,
        num_attention_heads: cfg.num_attention_heads,
        num_key_value_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim,
        partial_rotary_factor: cfg.partial_rotary_factor,
        rope_theta: cfg.rope_theta,
        mrope_section: cfg.mrope_section,
        indexer_n_heads: cfg.indexer_n_heads,
        indexer_kv_heads: cfg.indexer_kv_heads,
        indexer_head_dim: cfg.indexer_head_dim,
        indexer_budget: cfg.indexer_budget,
        indexer_compress_ratio: cfg.indexer_compress_ratio,
        linear_num_key_heads: cfg.linear_num_key_heads,
        linear_num_value_heads: cfg.linear_num_value_heads,
        linear_key_head_dim: cfg.linear_key_head_dim,
        linear_value_head_dim: cfg.linear_value_head_dim,
        linear_conv_kernel_dim: cfg.linear_conv_kernel_dim,
        output_gate_type: cfg.output_gate_type.clone(),
        mamba_ssm_dtype: cfg.mamba_ssm_dtype.clone(),
        num_experts: cfg.num_experts,
        num_experts_per_tok: cfg.num_experts_per_tok,
        moe_intermediate_size: cfg.moe_intermediate_size,
        shared_expert_intermediate_size: cfg.shared_expert_intermediate_size,
        router_aux_loss_coef: cfg.router_aux_loss_coef,
        norm_topk_prob: cfg.norm_topk_prob,
        hc_count: cfg.hc_count,
        hc_lowrank: cfg.hc_lowrank,
        ple_layer_ids: cfg.ple_layer_ids.clone(),
        ple_embed_dim: cfg.ple_embed_dim,
        ple_conv_kernel_size: cfg.ple_conv_kernel_size,
        ngram_size: cfg.ngram_size,
        ngram_vocab_size_base: cfg.ngram_vocab_size_base,
        heads_per_ngram: cfg.heads_per_ngram,
        split_ngram_parts: cfg.split_ngram_parts,
        make_ngram_vocab_size_divisible_by: cfg.make_ngram_vocab_size_divisible_by,
        mtp_num_hidden_layers: cfg.mtp_num_hidden_layers,
        mtp_use_dedicated_embeddings: cfg.mtp_use_dedicated_embeddings,
        mtp_hybrid: cfg.mtp_hybrid,
        mtp_layer_types: cfg.mtp_layer_types.clone(),
        eos_token_id: cfg.eos_token_id,
    }
}

// ————————————————————————————————————————————————————————————————————
// The synthetic n-gram side table (the ngram lib-test's assembly law,
// scaled to the fixture's 4 heads × row_dim 8).
// ————————————————————————————————————————————————————————————————————

fn synth_table(path: &std::path::Path) {
    let k = 4usize;
    let dim = 16usize;
    let row_words = 1 + dim * k / 16; // 5
    let heads = 4usize;
    // Prime bucket sizes (distinct primes after 10) + cumulative offsets;
    // 60 rows total, the fixture's ids (any i64 % size) land inside.
    let sizes = [11i64, 13i64, 17i64, 19i64];
    let mut offsets = [0i64; 4];
    for h in 1..4 {
        offsets[h] = offsets[h - 1] + sizes[h - 1];
    }
    let rows: usize = sizes.iter().sum::<i64>() as usize; // 60
    let mult = [7i64, 11i64, 13i64];

    let mut f = Fill(0x1234_5678_9ABC_DEF0);
    // Packed trellis rows: word 0 = fp16 scale bits (1.0), then symbols.
    let mut packed = vec![0u16; rows * row_words];
    for r in 0..rows {
        packed[r * row_words] = 0x3C00;
        for w in 1..row_words {
            packed[r * row_words + w] = (f.next() * 30000.0) as i16 as u16;
        }
    }
    let bias: Vec<f32> = (0..heads * dim).map(|_| f.next()).collect();

    let bias_bytes: Vec<u8> = bias
        .iter()
        .flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes())
        .collect();
    let offs_bytes: Vec<u8> = offsets.iter().flat_map(|v| v.to_le_bytes()).collect();
    let sizes_bytes: Vec<u8> = sizes.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mult_bytes: Vec<u8> = mult.iter().flat_map(|v| v.to_le_bytes()).collect();
    let packed_bytes: Vec<u8> = packed.iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut header = serde_json::Map::new();
    header.insert(
        "__metadata__".into(),
        serde_json::json!({
            "format": "exl3_ngram_trellis",
            "version": "1",
            "K": k.to_string(),
            "codebook": "mul1",
            "row_dim": dim.to_string(),
            "rows": rows.to_string(),
            "shard_rows": rows.to_string(),
        }),
    );
    let mut offset = 0usize;
    let put = |h: &mut serde_json::Map<String, serde_json::Value>,
               name: &str,
               dtype: &str,
               shape: Vec<usize>,
               len: usize,
               offset: &mut usize| {
        h.insert(
            name.into(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [*offset, *offset + len],
            }),
        );
        *offset += len;
    };
    put(
        &mut header,
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.head_bias",
        "F16",
        vec![heads, dim],
        bias_bytes.len(),
        &mut offset,
    );
    put(
        &mut header,
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.head_offsets",
        "I64",
        vec![heads],
        offs_bytes.len(),
        &mut offset,
    );
    put(
        &mut header,
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.head_vocab_sizes",
        "I64",
        vec![heads],
        sizes_bytes.len(),
        &mut offset,
    );
    put(
        &mut header,
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.layer_multipliers",
        "I64",
        vec![3],
        mult_bytes.len(),
        &mut offset,
    );
    put(
        &mut header,
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.trellis",
        "I16",
        vec![rows, row_words],
        packed_bytes.len(),
        &mut offset,
    );

    let mut file: Vec<u8> = Vec::new();
    let mut hj = serde_json::to_string(&serde_json::Value::Object(header))
        .unwrap()
        .into_bytes();
    let pad = (8 - hj.len() % 8) % 8;
    hj.extend(std::iter::repeat_n(b' ', pad));
    file.extend_from_slice(&(hj.len() as u64).to_le_bytes());
    file.extend_from_slice(&hj);
    file.extend_from_slice(&bias_bytes);
    file.extend_from_slice(&offs_bytes);
    file.extend_from_slice(&sizes_bytes);
    file.extend_from_slice(&mult_bytes);
    file.extend_from_slice(&packed_bytes);
    std::fs::write(path, &file).unwrap();
}

// ————————————————————————————————————————————————————————————————————
// The gates
// ————————————————————————————————————————————————————————————————————

fn decoded_cfg() -> Qwen4TextConfig {
    let top = Qwen4MoeConfig::from_str(FIXTURE_CONFIG_JSON).expect("fixture config decodes");
    let cfg = &top.text;
    clone_cfg(cfg)
}

struct Run {
    cfg: Qwen4TextConfig,
    model: Qwen4ModelWeights,
    rope: RopeFreqTable,
    table_path: std::path::PathBuf,
}

fn fresh_run() -> Run {
    let cfg = decoded_cfg();
    let mut model = fixture_model(&cfg);
    let dir = std::env::temp_dir().join(format!(
        "i1305_fwd_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let table_path = dir.join("ngram_embedding.safetensors");
    synth_table(&table_path);
    model.ngram_table = Some(NgramTable::open(&table_path).expect("table opens"));
    let rotary = (cfg.head_dim as f64 * cfg.partial_rotary_factor) as usize;
    let rope = RopeFreqTable::new(cfg.rope_theta as f32, rotary);
    Run {
        cfg,
        model,
        rope,
        table_path,
    }
}

fn new_state(run: &Run, max_positions: usize) -> Qwen4DecodeState {
    run.model.new_state(&run.cfg, max_positions)
}

// ————————————————————————————————————————————————————————————————————
// The unarmed byte-identity tripwire (plan 643 B1 stage-1 wiring audit,
// obligation (a))
// ————————————————————————————————————————————————————————————————————

/// The reference decode's logits digest over the fixed 8-token fixture run,
/// pinned at the PRE-WIRING tree (zed-2f9e35b3@amo session 3, HEAD
/// 49624896). The vendor wiring commit must keep this green: the armed path
/// exists only behind vendor state the fixture never carries, so any digest
/// move names an unarmed-path perturbation (the env law's enforcement —
/// unset = the f32 reference, byte-identical boots).
const UNARMED_GOLDEN_DIGEST: &str =
    "6be68b6e430ba772a78da39f4daddbd88c551443363f9d3ec6ccccd733350cfe";

#[test]
fn unarmed_decode_golden_is_pinned() {
    let run = fresh_run();
    let mut state = new_state(&run, 64);
    let mut scratch = Qwen4ForwardScratch::new(&run.cfg, 64);
    let mut logits = vec![0.0f32; run.cfg.vocab_size];
    let mut hasher = blake3::Hasher::new();
    for t in 1..=8usize {
        run.model
            .forward_token_into(
                &run.cfg,
                &mut state,
                &mut scratch,
                &run.rope,
                t,
                &mut logits,
            )
            .unwrap();
        for v in &logits {
            hasher.update(&v.to_le_bytes());
        }
    }
    assert_eq!(
        hasher.finalize().to_string(),
        UNARMED_GOLDEN_DIGEST,
        "the unarmed reference decode moved — some change perturbed the \
         reference path (the vendor wiring must leave it byte-identical)"
    );
}

/// Validate passes end to end on the good fixture.
#[test]
fn validate_passes_on_the_good_fixture() {
    let run = fresh_run();
    run.model
        .validate_shapes(&run.cfg)
        .expect("the good fixture validates");
}

/// Refusal arms: a truncated embedding, a missing n-gram table with PLE
/// armed, a QSA layer carrying GDN weights, a wrong expert count — each
/// refusal names the fault.
#[test]
fn validate_refusals_name_the_fault() {
    let run = fresh_run();
    let cfg = &run.cfg;

    // Truncated embedding.
    let mut m = fixture_model(cfg);
    m.embed.truncate(64 * cfg.hidden_size - 1);
    let e = m.validate_shapes(cfg).unwrap_err();
    assert!(e.contains("embed"), "{e}");

    // PLE armed, no table (the T0 falsifier).
    let m = fixture_model(cfg);
    let e = m.validate_shapes(cfg).unwrap_err();
    assert!(e.contains("n-gram table"), "{e}");

    // QSA kind carrying GDN weights.
    let mut m = fixture_model(cfg);
    m.ngram_table = run
        .model
        .ngram_table
        .is_some()
        .then(|| NgramTable::open(&run.table_path).expect("table opens"));
    m.layers[2].qsa = None;
    let e = m.validate_shapes(cfg).unwrap_err();
    assert!(e.contains("layer 2"), "{e}");

    // Wrong expert count (the Dense arm shrinks by one).
    let mut m = fixture_model(cfg);
    if let ExpertStore::Dense(list) = &mut m.layers[0].moe.experts {
        list.pop();
    }
    let e = m.validate_shapes(cfg).unwrap_err();
    assert!(e.contains("experts"), "{e}");
}

/// The bounded-position law: a state built for 4 positions refuses the 5th
/// step loud (Issue-929: the run length is declared at construction).
#[test]
fn decode_refuses_past_the_declared_bound() {
    let run = fresh_run();
    let mut state = new_state(&run, 4);
    let mut scratch = Qwen4ForwardScratch::new(&run.cfg, 64);
    let mut logits = vec![0.0f32; run.cfg.vocab_size];
    for t in 0..4 {
        run.model
            .forward_token_into(
                &run.cfg,
                &mut state,
                &mut scratch,
                &run.rope,
                t,
                &mut logits,
            )
            .expect("within the bound");
    }
    let e = run
        .model
        .forward_token_into(
            &run.cfg,
            &mut state,
            &mut scratch,
            &run.rope,
            5,
            &mut logits,
        )
        .unwrap_err();
    assert!(e.contains("max_positions"), "{e}");
}

/// Run determinism: the same token sequence through two fresh states is
/// bit-identical, logits and QSA selections both.
#[test]
fn decode_is_bit_deterministic() {
    let run = fresh_run();
    let toks = [3usize, 17, 42, 8, 91, 1, 50, 23];

    let mut a = new_state(&run, 64);
    let mut scratch_a = Qwen4ForwardScratch::new(&run.cfg, 64);
    let mut logits_a = Vec::with_capacity(toks.len());
    let mut sel_a = Vec::with_capacity(toks.len());
    for &t in &toks {
        let mut l = vec![0.0f32; run.cfg.vocab_size];
        run.model
            .forward_token_into(&run.cfg, &mut a, &mut scratch_a, &run.rope, t, &mut l)
            .unwrap();
        logits_a.push(l);
        sel_a.push(scratch_a.qsa_scratch.selected.clone());
    }

    let mut b = new_state(&run, 64);
    let mut scratch_b = Qwen4ForwardScratch::new(&run.cfg, 64);
    let mut logits_b = Vec::with_capacity(toks.len());
    let mut sel_b = Vec::with_capacity(toks.len());
    for &t in &toks {
        let mut l = vec![0.0f32; run.cfg.vocab_size];
        run.model
            .forward_token_into(&run.cfg, &mut b, &mut scratch_b, &run.rope, t, &mut l)
            .unwrap();
        logits_b.push(l);
        sel_b.push(scratch_b.qsa_scratch.selected.clone());
    }

    assert_eq!(logits_a.len(), toks.len());
    for (i, (la, lb)) in logits_a.iter().zip(&logits_b).enumerate() {
        assert_eq!(la, lb, "logits diverge at step {i}");
    }
    assert_eq!(sel_a, sel_b, "qsa selections diverge");
}

/// The PLE ring law: the eos-initialized context shifts in every consumed
/// token (the hash sees [prev, prev, cur] with eos padding at the start).
#[test]
fn ple_ring_carries_and_shifts() {
    let run = fresh_run();
    let mut state = new_state(&run, 64);
    assert_eq!(state.ple_ctx, [42, 42], "eos-initialized");
    let mut scratch = Qwen4ForwardScratch::new(&run.cfg, 64);
    let mut logits = vec![0.0f32; run.cfg.vocab_size];
    run.model
        .forward_token_into(
            &run.cfg,
            &mut state,
            &mut scratch,
            &run.rope,
            7,
            &mut logits,
        )
        .unwrap();
    assert_eq!(state.ple_ctx, [42, 7]);
    run.model
        .forward_token_into(
            &run.cfg,
            &mut state,
            &mut scratch,
            &run.rope,
            9,
            &mut logits,
        )
        .unwrap();
    assert_eq!(state.ple_ctx, [7, 9]);
}

/// The reset identity: a reset state replays the same sequence
/// bit-identically (the per-sequence reset restores the fresh state).
#[test]
fn reset_restores_the_fresh_state() {
    let run = fresh_run();
    let toks = [5usize, 33, 12, 77];
    let mut scratch = Qwen4ForwardScratch::new(&run.cfg, 64);
    let mut logits = vec![0.0f32; run.cfg.vocab_size];

    let mut state = new_state(&run, 64);
    let mut first = Vec::with_capacity(toks.len());
    for &t in &toks {
        run.model
            .forward_token_into(
                &run.cfg,
                &mut state,
                &mut scratch,
                &run.rope,
                t,
                &mut logits,
            )
            .unwrap();
        first.push(logits.clone());
    }

    state.reset();
    assert_eq!(state.ple_ctx, [42, 42], "reset restores the eos ring");
    assert_eq!(state.pos, 0);
    let mut second = Vec::with_capacity(toks.len());
    for &t in &toks {
        run.model
            .forward_token_into(
                &run.cfg,
                &mut state,
                &mut scratch,
                &run.rope,
                t,
                &mut logits,
            )
            .unwrap();
        second.push(logits.clone());
    }
    assert_eq!(first, second);
}

/// The QSA selection identity: inside the budget every complete group is
/// selected and the selection is the full causal prefix (ascending, self
/// inclusive); at the group boundary the just-completed group is already
/// selected.
#[test]
fn qsa_selection_identity_inside_the_budget() {
    let run = fresh_run();
    let mut state = new_state(&run, 64);
    let mut scratch = Qwen4ForwardScratch::new(&run.cfg, 64);
    let mut logits = vec![0.0f32; run.cfg.vocab_size];
    // budget 8 = 2 groups × ratio 4: positions 0..8 keep the identity.
    for pos in 0..8 {
        run.model
            .forward_token_into(
                &run.cfg,
                &mut state,
                &mut scratch,
                &run.rope,
                pos + 1,
                &mut logits,
            )
            .unwrap();
        // Block 2 (index 2) is the QSA layer; its scratch rides the run's
        // qsa scratch (one QSA layer in the fixture).
        assert_eq!(
            scratch.qsa_scratch.selected,
            (0..=pos).collect::<Vec<_>>(),
            "selection at pos {pos}"
        );
    }
}

/// At the budget boundary the selection caps: 2 complete groups × 4 + the
/// tail, never more than budget + tail, and everything causal.
#[test]
fn qsa_selection_caps_at_the_budget() {
    let run = fresh_run();
    let mut state = new_state(&run, 64);
    let mut scratch = Qwen4ForwardScratch::new(&run.cfg, 64);
    let mut logits = vec![0.0f32; run.cfg.vocab_size];
    for pos in 0..20 {
        run.model
            .forward_token_into(
                &run.cfg,
                &mut state,
                &mut scratch,
                &run.rope,
                (pos % 95) + 1,
                &mut logits,
            )
            .unwrap();
        let sel = &scratch.qsa_scratch.selected;
        assert!(
            sel.len() <= 8 + 3,
            "selection {} past budget+tail at pos {pos}",
            sel.len()
        );
        assert!(
            sel.iter().all(|&p| p <= pos),
            "non-causal selection at pos {pos}"
        );
        assert!(
            sel.windows(2).all(|w| w[0] < w[1]),
            "selection not ascending"
        );
    }
    // 20 tokens: 5 complete groups, budget 2 → exactly 8 + 0 tail selected
    // at pos 19 (20 % 4 == 0).
    assert_eq!(scratch.qsa_scratch.selected.len(), 8);
}
