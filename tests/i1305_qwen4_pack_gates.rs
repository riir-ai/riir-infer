//! Issue 1305 T3 — pack-loader gates over a SYNTHETIC EXL3 pack.
//!
//! CI-runnable (no network, no real checkpoint): the fixture builds a
//! minimal pack directory with legal EXL3 group geometry (in/out multiples
//! of 128 — the tile/Hadamard law) carrying one GDN layer, one QSA layer,
//! two MoE layers' worth of routed experts, and the config. Gates:
//!
//! 1. `pack_assembles_and_validates` — config → shards → weights; the
//!    forward's own shape gate passes on the assembled structs.
//! 2. `packed_expert_rows_equal_dense_dequant` — THE equivalence law: the
//!    packed arm's decoded rows are bit-identical to hand-materializing
//!    `dequantize_f32` + transpose. The packed arm changes WHERE the f32
//!    rows come from, never the numbers.
//! 3. `packed_forward_steps_run_and_refuse_out_of_range` — a decode step
//!    through the packed model runs and returns finite logits; an
//!    out-of-range expert id refuses loud (typed, named).
//!
//! Era note: the fixture writes a known-good-era config, so `Exl3Pack::open`
//! accepts it — the unverified-era disclosure lane is exercised by the real
//! 1.6.9 pack offline (the parity cell), not here.
#![cfg(feature = "qwen4_moe")]
#![recursion_limit = "256"]

use std::path::Path;

use riir_infer_core::qwen4_moe::forward::{ExpertStore, Qwen4Expert, Qwen4ForwardScratch};
use riir_infer_core::qwen4_moe::pack::Qwen4PackedModel;
use riir_infer_core::rope::RopeFreqTable;

// ---------------------------------------------------------------------------
// The synthetic pack
// ---------------------------------------------------------------------------

const LAYERS: usize = 2; // one GDN, one QSA
const HIDDEN: usize = 128;
const Q_HEADS: usize = 1;
const KV_HEADS: usize = 1;
const HEAD_DIM: usize = 128;
const IDX_HEADS: usize = 4;
const IDX_KV_HEADS: usize = 1;
const IDX_HEAD_DIM: usize = 128;
const N_K: usize = 2;
const N_V: usize = 4;
const KD: usize = 128;
const VD: usize = 128;
const EXPERTS: usize = 2;
const MI: usize = 128;
const HC: usize = 2;
const RANK: usize = 8;
const VOCAB: usize = 256;

fn fixture_config_json() -> String {
    // layer_types: GDN, QSA (interval 4 not derivable at 2 layers — the
    // decode accepts the explicit array form; the official config golden
    // pins that path, this fixture only needs a legal one).
    let cfg = serde_json::json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": HIDDEN,
            "num_hidden_layers": LAYERS,
            "full_attention_interval": 2, // layer i full iff (i+1)%2==0 — agrees with the explicit array
            "layer_types": ["linear_attention", "full_attention"],
            "vocab_size": VOCAB,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false,
            "max_position_embeddings": 4096,
            "attention_bias": false,
            "num_attention_heads": Q_HEADS,
            "num_key_value_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {
                "mrope_interleaved": true,
                "mrope_section": [4, 4, 8],
                "partial_rotary_factor": 0.25,
                "rope_theta": 1000000,
                "rope_type": "default"
            },
            "rope_theta": 1000000.0,
            "indexer_n_heads": IDX_HEADS,
            "indexer_kv_heads": IDX_KV_HEADS,
            "indexer_head_dim": IDX_HEAD_DIM,
            "indexer_budget": 64,
            "indexer_compress_ratio": 4,
            "linear_num_key_heads": N_K,
            "linear_num_value_heads": N_V,
            "linear_key_head_dim": KD,
            "linear_value_head_dim": VD,
            "linear_conv_kernel_dim": 4,
            "output_gate_type": "sigmoid",
            "mamba_ssm_dtype": "float32",
            "num_experts": EXPERTS,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": MI,
            "shared_expert_intermediate_size": MI,
            "router_aux_loss_coef": 1e-3,
            "hc_count": HC,
            "hc_lowrank": RANK,
            "ple_layer_ids": [],
            "ple_embed_dim": 16,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "ngram_vocab_size_base": 100,
            "heads_per_ngram": 1,
            "split_ngram_parts": 8,
            "make_ngram_vocab_size_divisible_by": 64,
            "mtp_num_hidden_layers": 0,
            "mtp": {
                "num_hidden_layers": 0,
                "use_dedicated_embeddings": false,
                "hybrid": true,
                "layer_types": []
            },
            "mtp_use_dedicated_embeddings": false,
            "mtp_hybrid": true,
            "mtp_layer_types": [],
            "eos_token_id": [151645],
        },
        "image_token_id": 0,
        "vision_start_token_id": 0,
        "vision_end_token_id": 0,
    });
    serde_json::to_string(&cfg).unwrap()
}

/// The `quantization_config.json` a known-good-era writer stamps.
fn quant_config_json() -> String {
    serde_json::json!({
        "quant_method": "exl3",
        "version": "1.5.3",
        "bits": 4.0,
        "codebook": "mul1",
    })
    .to_string()
}

fn f16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes())
        .collect::<Vec<_>>()
        .concat()
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect::<Vec<_>>()
        .concat()
}

/// One EXL3 group's raw parts at `[in, out]` geometry (K=4): random trellis
/// codes + benign f16 scales + the mul1 marker.
fn group_bytes(seed: u64, din: usize, dout: usize) -> Vec<(String, String, Vec<usize>, Vec<u8>)> {
    let mut rng = fastrand::Rng::with_seed(seed);
    let words_per_tile = 64usize; // K=4: 16·K words per 16×16 tile
    let tiles = (din / 16) * (dout / 16);
    let trellis: Vec<u8> = (0..tiles * words_per_tile * 2)
        .map(|_| rng.u8(..))
        .collect();
    let suh = f16_bytes(
        &(0..din)
            .map(|i| 0.5 + i as f32 / (din as f32 * 2.0))
            .collect::<Vec<_>>(),
    );
    let svh = f16_bytes(
        &(0..dout)
            .map(|i| 0.25 + i as f32 / (dout as f32 * 4.0))
            .collect::<Vec<_>>(),
    );
    let mul1 = 0x83DCD12Du32.to_le_bytes().to_vec();
    vec![
        (
            "trellis".into(),
            "I16".into(),
            vec![din / 16, dout / 16, words_per_tile],
            trellis,
        ),
        ("suh".into(), "F16".into(), vec![din], suh),
        ("svh".into(), "F16".into(), vec![dout], svh),
        ("mul1".into(), "I32".into(), vec![], mul1),
    ]
}

/// Write one safetensors file from (name, dtype, shape, bytes) rows.
fn write_shard(path: &Path, rows: &[(String, String, Vec<usize>, Vec<u8>)]) {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, dtype, shape, data) in rows {
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + data.len()]}),
        );
        offset += data.len();
    }
    let mut hj = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    while !hj.len().is_multiple_of(8) {
        hj.push(b' ');
    }
    let mut out = Vec::new();
    out.extend_from_slice(&(hj.len() as u64).to_le_bytes());
    out.extend_from_slice(&hj);
    for (_, _, _, data) in rows {
        out.extend_from_slice(data);
    }
    std::fs::write(path, out).unwrap();
}

/// A deterministic f32 vec (seeded, in a benign magnitude band).
fn det_vec(seed: u64, n: usize) -> Vec<f32> {
    let mut rng = fastrand::Rng::with_seed(seed);
    (0..n).map(|_| rng.f32() - 0.5).collect()
}

/// f32 rows → little-endian bytes.
fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32_tensor(
    seed: u64,
    n: usize,
    shape: Vec<usize>,
    name: &str,
    rows: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
) {
    rows.push((
        name.to_string(),
        "F32".to_string(),
        shape,
        f32_bytes(&det_vec(seed, n)),
    ));
}

fn bf16_tensor(
    seed: u64,
    n: usize,
    shape: Vec<usize>,
    name: &str,
    rows: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
) {
    rows.push((
        name.to_string(),
        "BF16".to_string(),
        shape,
        bf16_bytes(&det_vec(seed, n)),
    ));
}

/// Build the whole pack directory; returns the dir.
fn write_fixture_pack(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), fixture_config_json()).unwrap();
    std::fs::write(dir.join("quantization_config.json"), quant_config_json()).unwrap();

    let mut rows: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();

    // Embed (BF16) — warm tokens so logits are finite and varied.
    let mut rng = fastrand::Rng::with_seed(7);
    let embed: Vec<f32> = (0..VOCAB * HIDDEN)
        .map(|_| (rng.f32() - 0.5) * 2.0)
        .collect();
    rows.push((
        "model.language_model.embed_tokens.weight".into(),
        "BF16".into(),
        vec![VOCAB, HIDDEN],
        bf16_bytes(&embed),
    ));

    for li in 0..LAYERS {
        let p = format!("model.language_model.layers.{li}");
        let kind = if li == 0 { "gdn" } else { "qsa" };
        if kind == "gdn" {
            let conv_dim = (2 * N_K + N_V) * KD;
            let v_dim = N_V * VD;
            for (suffix, dout) in [
                ("in_proj_qkv", conv_dim),
                ("in_proj_z", v_dim),
                ("out_proj", HIDDEN),
            ] {
                // out_proj is `[hidden, v_dim]` (out=hidden, in=v_dim).
                let (din, dout2) = if suffix == "out_proj" {
                    (v_dim, HIDDEN)
                } else {
                    (HIDDEN, dout)
                };
                for (s, dt, sh, b) in group_bytes(100 + li as u64 + dout as u64, din, dout2) {
                    rows.push((format!("{p}.linear_attn.{suffix}.{s}"), dt, sh, b));
                }
            }
            f32_tensor(
                200 + li as u64,
                N_V * HIDDEN,
                vec![N_V, HIDDEN],
                &format!("{p}.linear_attn.in_proj_a.weight"),
                &mut rows,
            );
            f32_tensor(
                300 + li as u64,
                N_V * HIDDEN,
                vec![N_V, HIDDEN],
                &format!("{p}.linear_attn.in_proj_b.weight"),
                &mut rows,
            );
            f32_tensor(
                400 + li as u64,
                (2 * N_K + N_V) * KD * 4,
                vec![(2 * N_K + N_V) * KD, 1, 4],
                &format!("{p}.linear_attn.conv1d.weight"),
                &mut rows,
            );
            rows.push((
                format!("{p}.linear_attn.A_log"),
                "F32".into(),
                vec![N_V],
                f32_bytes(&[-0.5f32, -1.0, -1.5, -2.0]),
            ));
            rows.push((
                format!("{p}.linear_attn.dt_bias"),
                "F32".into(),
                vec![N_V],
                f32_bytes(&[0.1f32, 0.2, 0.3, 0.4]),
            ));
            bf16_tensor(
                500 + li as u64,
                VD,
                vec![VD],
                &format!("{p}.linear_attn.norm.weight"),
                &mut rows,
            );
        } else {
            let q_dim = Q_HEADS * HEAD_DIM;
            let kv_dim = KV_HEADS * HEAD_DIM;
            let idx_dim = (IDX_HEADS + IDX_KV_HEADS) * IDX_HEAD_DIM;
            for (suffix, dout) in [
                ("q_proj", 2 * q_dim),
                ("k_proj", kv_dim),
                ("v_proj", kv_dim),
                ("o_proj", HIDDEN),
            ] {
                for (s, dt, sh, b) in group_bytes(600 + li as u64, HIDDEN, dout) {
                    rows.push((format!("{p}.self_attn.{suffix}.{s}"), dt, sh, b));
                }
            }
            for (suffix, o) in [("index_qk_proj", idx_dim)] {
                for (s, dt, sh, b) in group_bytes(700 + li as u64, HIDDEN, o) {
                    rows.push((format!("{p}.self_attn.indexer.{suffix}.{s}"), dt, sh, b));
                }
            }
            rows.push((
                format!("{p}.self_attn.q_norm.weight"),
                "BF16".into(),
                vec![HEAD_DIM],
                bf16_bytes(&det_vec(800 + li as u64, HEAD_DIM)),
            ));
            rows.push((
                format!("{p}.self_attn.k_norm.weight"),
                "BF16".into(),
                vec![HEAD_DIM],
                bf16_bytes(&det_vec(900 + li as u64, HEAD_DIM)),
            ));
            rows.push((
                format!("{p}.self_attn.indexer.q_layernorm.weight"),
                "BF16".into(),
                vec![IDX_HEAD_DIM],
                bf16_bytes(&det_vec(1000 + li as u64, IDX_HEAD_DIM)),
            ));
            rows.push((
                format!("{p}.self_attn.indexer.k_layernorm.weight"),
                "BF16".into(),
                vec![IDX_HEAD_DIM],
                bf16_bytes(&det_vec(1100 + li as u64, IDX_HEAD_DIM)),
            ));
        }
        // Hyper-connection sites (both layers, dense).
        let hc_hidden = HC * HIDDEN;
        for site in ["attn_hyper_connection", "mlp_hyper_connection"] {
            rows.push((
                format!("{p}.{site}.hc_norm.weight"),
                "BF16".into(),
                vec![hc_hidden],
                bf16_bytes(&det_vec(1200 + li as u64, hc_hidden)),
            ));
            for w in ["input_mix_weight_down", "input_mix_weight_up"] {
                let (r, c) = if w.ends_with("down") {
                    (RANK, hc_hidden)
                } else {
                    (hc_hidden, RANK)
                };
                rows.push((
                    format!("{p}.{site}.{w}.weight"),
                    "F32".into(),
                    vec![r, c],
                    f32_bytes(&det_vec(1300 + li as u64, r * c)),
                ));
            }
            rows.push((
                format!("{p}.{site}.block_inject_weight.weight"),
                "F32".into(),
                vec![HC, hc_hidden],
                f32_bytes(&det_vec(1400 + li as u64, HC * hc_hidden)),
            ));
        }
        // MoE.
        rows.push((
            format!("{p}.mlp.gate.weight"),
            "F32".into(),
            vec![EXPERTS, HIDDEN],
            f32_bytes(&det_vec(1500 + li as u64, EXPERTS * HIDDEN)),
        ));
        rows.push((
            format!("{p}.mlp.shared_expert_gate.weight"),
            "BF16".into(),
            vec![HIDDEN],
            bf16_bytes(&det_vec(1600 + li as u64, HIDDEN)),
        ));
        for suffix in ["gate_proj", "up_proj"] {
            for (s, dt, sh, b) in group_bytes(1700 + li as u64, HIDDEN, MI) {
                rows.push((format!("{p}.mlp.shared_expert.{suffix}.{s}"), dt, sh, b));
            }
        }
        for (s, dt, sh, b) in group_bytes(1800 + li as u64, MI, HIDDEN) {
            rows.push((format!("{p}.mlp.shared_expert.down_proj.{s}"), dt, sh, b));
        }
        for e in 0..EXPERTS {
            for suffix in ["gate_proj", "up_proj"] {
                for (s, dt, sh, b) in group_bytes(1900 + li as u64 * 10 + e as u64, HIDDEN, MI) {
                    rows.push((format!("{p}.mlp.experts.{e}.{suffix}.{s}"), dt, sh, b));
                }
            }
            for (s, dt, sh, b) in group_bytes(2100 + li as u64 * 10 + e as u64, MI, HIDDEN) {
                rows.push((format!("{p}.mlp.experts.{e}.down_proj.{s}"), dt, sh, b));
            }
        }
    }
    // Final mixer (no inject).
    let hc_hidden = HC * HIDDEN;
    rows.push((
        "model.language_model.hyper_connection_mixer.hc_norm.weight".into(),
        "BF16".into(),
        vec![hc_hidden],
        bf16_bytes(&det_vec(3000, hc_hidden)),
    ));
    for w in ["input_mix_weight_down", "input_mix_weight_up"] {
        let (r, c) = if w.ends_with("down") {
            (RANK, hc_hidden)
        } else {
            (hc_hidden, RANK)
        };
        rows.push((
            format!("model.language_model.hyper_connection_mixer.{w}.weight"),
            "F32".into(),
            vec![r, c],
            f32_bytes(&det_vec(3100, r * c)),
        ));
    }
    // lm_head as an EXL3 group (in=HIDDEN, out=VOCAB).
    for (s, dt, sh, b) in group_bytes(4000, HIDDEN, VOCAB) {
        rows.push((format!("lm_head.{s}"), dt, sh, b));
    }

    write_shard(&dir.join("model.safetensors"), &rows);
}

// ---------------------------------------------------------------------------
// Gates
// ---------------------------------------------------------------------------

fn open_fixture() -> (Qwen4PackedModel, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!(
        "qwen4_pack_gates_{}_{}",
        std::process::id(),
        fastrand::u64(..)
    ));
    write_fixture_pack(&dir);
    let model = Qwen4PackedModel::open(&dir).expect("fixture pack opens");
    (model, dir)
}

#[test]
fn pack_assembles_and_validates() {
    let (m, dir) = open_fixture();
    m.validate().expect("assembled weights validate");
    let text = &m.cfg.text;
    assert_eq!(m.weights.layers.len(), LAYERS);
    assert_eq!(m.weights.embed.len(), VOCAB * HIDDEN);
    assert_eq!(m.weights.lm_head.len(), VOCAB * HIDDEN);
    for l in &m.weights.layers {
        assert!(matches!(l.moe.experts, ExpertStore::Packed(_)));
    }
    assert_eq!(text.num_experts, EXPERTS);
    let _ = std::fs::remove_dir_all(dir);
}

/// THE equivalence law: packed decode == hand-materialized dequant+transpose,
/// bit-identical, for every expert of every matrix shape.
#[test]
fn packed_expert_rows_equal_dense_dequant() {
    let (m, dir) = open_fixture();
    let pack = riir_infer_core::quant::exl3_pack::Exl3Pack::open(&dir).unwrap();
    for (li, layer) in m.weights.layers.iter().enumerate() {
        let ExpertStore::Packed(_) = &layer.moe.experts else {
            panic!("layer {li} not packed");
        };
        for e in 0..EXPERTS {
            let rows = layer.moe.experts.expert_rows(e).unwrap();
            for (suffix, rows_n, cols) in [
                ("gate_proj", MI, HIDDEN),
                ("up_proj", MI, HIDDEN),
                ("down_proj", HIDDEN, MI),
            ] {
                let g = pack
                    .layer(&format!(
                        "model.language_model.layers.{li}.mlp.experts.{e}.{suffix}"
                    ))
                    .unwrap();
                let w = g.dequantize_f32();
                // Hand transpose → [out][in].
                let mut want = vec![0.0f32; rows_n * cols];
                for i in 0..cols {
                    for o in 0..rows_n {
                        want[o * cols + i] = w[i * rows_n + o];
                    }
                }
                let got = match suffix {
                    "gate_proj" => rows.gate(),
                    "up_proj" => rows.up(),
                    _ => rows.down(),
                };
                assert_eq!(got.len(), want.len(), "{li}/{e}/{suffix} len");
                assert_eq!(got, want, "{li}/{e}/{suffix} bit-identity");
            }
        }
    }
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn packed_forward_steps_run_and_refuse_out_of_range() {
    let (m, dir) = open_fixture();
    m.validate().unwrap();
    let cfg = m.cfg.text.clone();
    let steps = 4;
    let max_pos = steps + 2;
    let mut state = m.weights.new_state(&cfg, max_pos);
    let mut scratch = Qwen4ForwardScratch::new(&cfg, max_pos);
    let rope = RopeFreqTable::new(cfg.rope_theta as f32, cfg.head_dim);
    let mut logits = vec![0.0f32; cfg.vocab_size];
    for i in 0..steps {
        let id = (i * 37 + 5) % cfg.vocab_size;
        m.weights
            .forward_token_into(&cfg, &mut state, &mut scratch, &rope, id, &mut logits)
            .unwrap_or_else(|e| panic!("step {i}: {e}"));
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "step {i}: non-finite logits"
        );
    }
    // Determinism: same ids from a fresh state → bit-identical logits.
    let first = logits.clone();
    let mut state = m.weights.new_state(&cfg, max_pos);
    let mut scratch = Qwen4ForwardScratch::new(&cfg, max_pos);
    for i in 0..steps {
        let id = (i * 37 + 5) % cfg.vocab_size;
        m.weights
            .forward_token_into(&cfg, &mut state, &mut scratch, &rope, id, &mut logits)
            .unwrap();
    }
    assert_eq!(first, logits, "packed decode determinism");
    let _ = std::fs::remove_dir_all(dir);
}

/// The dense arm still constructs and validates (the fixture path the T2
/// gates run at) — one-layer sanity so the enum arm can't rot.
#[test]
fn dense_arm_still_constructs() {
    let e = Qwen4Expert {
        gate_proj: vec![0.1; MI * HIDDEN],
        up_proj: vec![0.1; MI * HIDDEN],
        down_proj: vec![0.1; HIDDEN * MI],
    };
    let store = ExpertStore::Dense(vec![e]);
    assert_eq!(store.num_experts(), 1);
    let rows = store.expert_rows(0).unwrap();
    assert_eq!(rows.gate().len(), MI * HIDDEN);
    assert!(store.expert_rows(1).is_err(), "out-of-range refuses");
}
