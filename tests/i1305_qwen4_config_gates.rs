//! Issue 1305 T1 — the Qwen4 loader/config gates.
//!
//! Three halves:
//!
//! 1. **The config golden**: the OFFICIAL `Qwen/Qwen4-35B-A3B` config.json
//!    (pinned verbatim at T0/T1 from the HF raw file; Apache-2.0) decodes
//!    with every census value asserted — the 10×(3×GDN→MoE)+1×(QSA→MoE)
//!    plan, the indexer geometry, the n-gram head math, the MTP half —
//!    and the PLE 1-based law reads block 1.
//! 2. **The refusal battery**: wrong arch (named), missing keys (named),
//!    the interval/layer_types consistency law, the mrope section sum, the
//!    1-based PLE range check, unsupported enum spellings.
//! 3. **The n-gram table reader**: exercised in the lib module's own
//!    `#[cfg(test)]` battery (`qwen4_moe::ngram::tests` — row codec round
//!    trip, the eos-segmented hash against a brute-force reference, and
//!    the format refusals on a synthetic `exl3_ngram_trellis` file); this
//!    integration gate pins the loader-level pieces the lib test cannot
//!    reach (the config↔table geometry handshake and the directory
//!    decode path).

#![cfg(feature = "qwen4_moe")]

use riir_infer_core::qwen4_moe::{Qwen4LayerKind, Qwen4MoeConfig, layer_plan, ple_block_indices};

/// The OFFICIAL config.json, pinned verbatim from
/// `https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json`
/// (T0/T1 census; Apache-2.0). Any edit here is a re-pin, never a drift.
const OFFICIAL_CONFIG_JSON: &str = r#"{
    "architectures": [
        "Qwen4MoeForConditionalGeneration"
    ],
    "image_token_id": 248056,
    "language_model_only": false,
    "model_type": "qwen4_moe",
    "text_config": {
        "attention_bias": false,
        "attention_dropout": 0.0,
        "bos_token_id": 248044,
        "dtype": "bfloat16",
        "eos_token_id": 248044,
        "full_attention_interval": 4,
        "hc_count": 4,
        "hc_lowrank": 256,
        "head_dim": 256,
        "heads_per_ngram": 8,
        "hidden_act": "silu",
        "hidden_size": 2048,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": 128,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 4,
        "initializer_range": 0.02,
        "layer_types": [
            "linear_attention", "linear_attention", "linear_attention", "full_attention",
            "linear_attention", "linear_attention", "linear_attention", "full_attention",
            "linear_attention", "linear_attention", "linear_attention", "full_attention",
            "linear_attention", "linear_attention", "linear_attention", "full_attention",
            "linear_attention", "linear_attention", "linear_attention", "full_attention",
            "linear_attention", "linear_attention", "linear_attention", "full_attention",
            "linear_attention", "linear_attention", "linear_attention", "full_attention",
            "linear_attention", "linear_attention", "linear_attention", "full_attention",
            "linear_attention", "linear_attention", "linear_attention", "full_attention",
            "linear_attention", "linear_attention", "linear_attention", "full_attention"
        ],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "make_ngram_vocab_size_divisible_by": 512,
        "mamba_ssm_dtype": "float32",
        "max_position_embeddings": 1048576,
        "model_type": "qwen4_moe_text",
        "moe_intermediate_size": 512,
        "mtp": {
            "hybrid": true,
            "layer_types": [
                "full_attention"
            ],
            "mtp_use_hidden_state_from_layer": null,
            "num_hidden_layers": 1,
            "rope_theta": 10000000
        },
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": false,
        "ngram_size": 3,
        "ngram_vocab_size_base": 10000000,
        "num_attention_heads": 16,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 40,
        "num_key_value_heads": 2,
        "output_gate_type": "sigmoid",
        "output_router_logits": false,
        "pad_token_id": null,
        "partial_rotary_factor": 0.25,
        "ple_conv_kernel_size": 4,
        "ple_embed_dim": 2048,
        "ple_layer_ids": [
            2
        ],
        "rms_norm_eps": 1e-06,
        "rope_parameters": {
            "mrope_interleaved": true,
            "mrope_section": [
                11,
                11,
                10
            ],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default"
        },
        "router_aux_loss_coef": 0.001,
        "shared_expert_intermediate_size": 512,
        "split_ngram_parts": 128,
        "tie_word_embeddings": false,
        "use_cache": true,
        "vocab_size": 248320
    },
    "tie_word_embeddings": false,
    "transformers_version": "5.26.0.dev0",
    "video_token_id": 248057,
    "vision_config": {
        "deepstack_visual_indexes": [],
        "depth": 27,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 1152,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 4304,
        "model_type": "qwen4_moe_vision",
        "num_heads": 16,
        "num_position_embeddings": 2304,
        "out_hidden_size": 2048,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2
    },
    "vision_end_token_id": 248054,
    "vision_start_token_id": 248053
}"#;

// ---------------------------------------------------------------------------
// 1. The config golden
// ---------------------------------------------------------------------------

#[test]
fn official_config_decodes_with_every_census_value() {
    let c = Qwen4MoeConfig::from_str(OFFICIAL_CONFIG_JSON).expect("official config decodes");

    // Core dims.
    assert_eq!(c.text.hidden_size, 2048);
    assert_eq!(c.text.num_hidden_layers, 40);
    assert_eq!(c.text.vocab_size, 248_320);
    assert_eq!(c.text.rms_norm_eps, 1e-6);
    assert!(!c.text.tie_word_embeddings);
    assert_eq!(c.text.max_position_embeddings, 1_048_576);

    // The layer plan: 10 × (3×GDN + 1×QSA).
    let plan = layer_plan(&c).expect("plan derives");
    assert_eq!(plan.len(), 40);
    let gdn = plan.iter().filter(|k| k.is_gdn()).count();
    let qsa = plan.iter().filter(|k| k.is_qsa()).count();
    assert_eq!(gdn, 30);
    assert_eq!(qsa, 10);
    for (i, k) in plan.iter().enumerate() {
        let want = if (i + 1) % 4 == 0 {
            Qwen4LayerKind::Qsa
        } else {
            Qwen4LayerKind::Gdn
        };
        assert_eq!(*k, want, "block {i}");
    }

    // QSA + indexer geometry.
    assert_eq!(c.text.num_attention_heads, 16);
    assert_eq!(c.text.num_key_value_heads, 2);
    assert_eq!(c.text.head_dim, 256);
    assert_eq!(c.text.partial_rotary_factor, 0.25);
    assert_eq!(c.text.rope_theta, 1e7);
    assert_eq!(c.text.mrope_section, [11, 11, 10]);
    assert_eq!(c.text.indexer_n_heads, 4);
    assert_eq!(c.text.indexer_kv_heads, 1);
    assert_eq!(c.text.indexer_head_dim, 128);
    assert_eq!(c.text.indexer_budget, 2048);
    assert_eq!(c.text.indexer_compress_ratio, 4);
    assert_eq!(c.indexer_selected_units(), 512);

    // GDN geometry.
    assert_eq!(c.text.linear_num_key_heads, 16);
    assert_eq!(c.text.linear_num_value_heads, 32);
    assert_eq!(c.text.linear_key_head_dim, 128);
    assert_eq!(c.text.linear_value_head_dim, 128);
    assert_eq!(c.text.linear_conv_kernel_dim, 4);
    assert_eq!(c.text.output_gate_type, "sigmoid");
    assert_eq!(c.text.mamba_ssm_dtype, "float32");

    // MoE.
    assert_eq!(c.text.num_experts, 256);
    assert_eq!(c.text.num_experts_per_tok, 8);
    assert_eq!(c.text.moe_intermediate_size, 512);
    assert_eq!(c.text.shared_expert_intermediate_size, 512);
    assert_eq!(c.text.router_aux_loss_coef, 1e-3);
    // norm_topk_prob: absent from the saved config → the class default.
    assert!(c.text.norm_topk_prob);

    // Gated residual.
    assert_eq!(c.text.hc_count, 4);
    assert_eq!(c.text.hc_lowrank, 256);

    // PLE / n-gram: the 1-based law reads block 1 (the pack's
    // `layers.1.ple` key + the separate table file).
    assert_eq!(c.text.ple_layer_ids, [2]);
    assert!(c.is_ple_layer(1));
    assert!(!c.is_ple_layer(0));
    assert_eq!(ple_block_indices(&c), [1]);
    assert_eq!(c.text.ple_embed_dim, 2048);
    assert_eq!(c.text.ple_conv_kernel_size, 4);
    assert_eq!(c.text.ngram_size, 3);
    assert_eq!(c.text.ngram_vocab_size_base, 10_000_000);
    assert_eq!(c.text.heads_per_ngram, 8);
    assert_eq!(c.text.split_ngram_parts, 128);
    assert_eq!(c.text.make_ngram_vocab_size_divisible_by, 512);
    assert_eq!(c.ngram_num_heads(), 16);
    assert_eq!(c.ngram_row_dim(), 128);

    // MTP.
    assert_eq!(c.text.mtp_num_hidden_layers, 1);
    assert!(!c.text.mtp_use_dedicated_embeddings);
    assert!(c.text.mtp_hybrid);
    assert_eq!(c.text.mtp_layer_types, ["full_attention"]);
    assert_eq!(c.text.eos_token_id, 248_044);

    // Multimodal token ids + the vision marker.
    assert_eq!(c.image_token_id, 248_056);
    assert_eq!(c.vision_start_token_id, 248_053);
    assert_eq!(c.vision_end_token_id, 248_054);
    assert!(c.vision_present);
}

#[test]
fn config_decodes_from_a_directory() {
    let dir = std::env::temp_dir().join(format!(
        "i1305_cfg_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("config.json");
    std::fs::write(&path, OFFICIAL_CONFIG_JSON).unwrap();
    let c = Qwen4MoeConfig::from_dir(&dir).expect("dir decode");
    assert_eq!(c.text.num_hidden_layers, 40);
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// 2. The refusal battery (every refusal NAMES what is wrong)
// ---------------------------------------------------------------------------

fn refuse(json: &str) -> String {
    match Qwen4MoeConfig::from_str(json) {
        Ok(_) => panic!("expected a refusal"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn wrong_arch_refuses_by_name() {
    let e = refuse(&OFFICIAL_CONFIG_JSON.replace(
        "Qwen4MoeForConditionalGeneration",
        "Qwen4ForConditionalGeneration",
    ));
    assert!(e.contains("Qwen4MoeForConditionalGeneration"), "{e}");
}

#[test]
fn wrong_model_type_refuses_by_name() {
    let e = refuse(
        &OFFICIAL_CONFIG_JSON.replace("\"model_type\": \"qwen4_moe\"", "\"model_type\": \"qwen4\""),
    );
    assert!(e.contains("model_type"), "{e}");
}

#[test]
fn missing_keys_refuse_naming_the_key() {
    for key in [
        "hc_count",
        "hc_lowrank",
        "indexer_budget",
        "ngram_size",
        "linear_num_value_heads",
        "mamba_ssm_dtype",
        "output_gate_type",
        "full_attention_interval",
    ] {
        let stripped = strip_json_key(OFFICIAL_CONFIG_JSON, key);
        let e = refuse(&stripped);
        assert!(e.contains(key), "key {key}: {e}");
    }
    // The array-valued key (a multi-line value; emptied instead of cut).
    // An EMPTY ple_layer_ids is lawful for the family (the dense member
    // carries none) — the decode SUCCEEDS with no PLE sites; the missing
    // n-gram TABLE is a loader concern, not a config one (T2's seam).
    let emptied = OFFICIAL_CONFIG_JSON.replacen(
        "\"ple_layer_ids\": [\n            2\n        ]",
        "\"ple_layer_ids\": []",
        1,
    );
    let c = Qwen4MoeConfig::from_str(&emptied).expect("empty ple_layer_ids decodes");
    assert!(c.text.ple_layer_ids.is_empty());
    assert!(!c.is_ple_layer(1));
}

/// Remove the FIRST occurrence of `"key": <single-line value>,?` from a
/// JSON string (sufficient for the flat keys the battery checks — every
/// one of them carries a single-line value in the official file).
fn strip_json_key(json: &str, key: &str) -> String {
    let needle = format!("\"{key}\":");
    let start = json.find(&needle).expect("key present");
    let rest = &json[start..];
    let end = rest
        .find([',', '\n'])
        .map(|i| {
            let byte = rest[i..].chars().next().unwrap();
            if byte == ',' { i + 1 } else { i }
        })
        .expect("single-line value");
    let mut out = String::from(&json[..start]);
    out.push_str(&rest[end..]);
    out
}

#[test]
fn interval_layer_types_disagreement_refuses() {
    let e = refuse(&OFFICIAL_CONFIG_JSON.replacen(
        "\"full_attention_interval\": 4",
        "\"full_attention_interval\": 5",
        1,
    ));
    assert!(e.contains("full_attention_interval"), "{e}");
}

#[test]
fn layer_types_length_mismatch_refuses() {
    let e = refuse(&OFFICIAL_CONFIG_JSON.replacen(
        "\"num_hidden_layers\": 40",
        "\"num_hidden_layers\": 41",
        1,
    ));
    assert!(e.contains("layer_types"), "{e}");
}

#[test]
fn mrope_section_sum_law_refuses() {
    let e = refuse(&OFFICIAL_CONFIG_JSON.replacen(
        "[\n                11,\n                11,\n                10\n            ]",
        "[\n                11,\n                11,\n                11\n            ]",
        1,
    ));
    assert!(e.contains("mrope_section"), "{e}");
}

#[test]
fn ple_ids_one_based_range_law_refuses() {
    for bad in ["[0]", "[41]", "[-1]"] {
        let json = OFFICIAL_CONFIG_JSON.replacen("[\n            2\n        ]", bad, 1);
        let e = refuse(&json);
        assert!(
            e.contains("1-based") || e.contains("not an integer"),
            "{bad}: {e}"
        );
    }
}

#[test]
fn unsupported_enum_spellings_refuse_by_name() {
    let gate = refuse(&OFFICIAL_CONFIG_JSON.replacen(
        "\"output_gate_type\": \"sigmoid\"",
        "\"output_gate_type\": \"silu\"",
        1,
    ));
    assert!(
        gate.contains("output_gate_type") && gate.contains("silu"),
        "{gate}"
    );
    let dtype = refuse(&OFFICIAL_CONFIG_JSON.replacen(
        "\"mamba_ssm_dtype\": \"float32\"",
        "\"mamba_ssm_dtype\": \"bfloat16\"",
        1,
    ));
    assert!(dtype.contains("mamba_ssm_dtype"), "{dtype}");
    let unknown = refuse(&OFFICIAL_CONFIG_JSON.replacen(
        "\"linear_attention\", \"linear_attention\", \"linear_attention\", \"full_attention\"",
        "\"sliding_attention\", \"linear_attention\", \"linear_attention\", \"full_attention\"",
        1,
    ));
    assert!(unknown.contains("sliding_attention"), "{unknown}");
}

#[test]
fn norm_topk_prob_false_refuses_until_a_pack_asks() {
    // The saved 35B config omits the key → the class default true (the
    // golden above pins it). An explicit false refuses: the MoE forward
    // renormalizes the kept weights unconditionally, so a false pack would
    // silently misroute.
    let gate = refuse(&OFFICIAL_CONFIG_JSON.replacen(
        "\"router_aux_loss_coef\": 0.001,",
        "\"router_aux_loss_coef\": 0.001, \"norm_topk_prob\": false,",
        1,
    ));
    assert!(gate.contains("norm_topk_prob"), "{gate}");
}

#[test]
fn attention_bias_true_refuses_until_a_pack_asks() {
    let e = refuse(&OFFICIAL_CONFIG_JSON.replacen(
        "\"attention_bias\": false",
        "\"attention_bias\": true",
        1,
    ));
    assert!(e.contains("attention_bias"), "{e}");
}

#[test]
fn garbage_json_refuses_as_json() {
    let e = refuse("{not json");
    assert!(e.contains("JSON"), "{e}");
}

// ---------------------------------------------------------------------------
// 3. The config ↔ table geometry handshake
// ---------------------------------------------------------------------------

#[test]
fn table_geometry_matches_the_config_views() {
    let c = Qwen4MoeConfig::from_str(OFFICIAL_CONFIG_JSON).expect("decodes");
    // The reader's pinned file facts (from the live T0/T1 header probe)
    // agree with the config-derived views.
    assert_eq!(c.ngram_row_dim(), 128); // the file metadata's row_dim
    assert_eq!(c.ngram_num_heads(), 16); // head_offsets/head_vocab_sizes len
    // Words per packed row at the file's K=4: 1 + 128*4/16 = 33 — the
    // shard tensors' second dim (pinned from the live header).
    let row_words = 1 + c.ngram_row_dim() * 4 / 16;
    assert_eq!(row_words, 33);
}
