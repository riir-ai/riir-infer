//! Plan 643 B1 stage-2 — the T5 WIRING gates (the stage-2 record's remaining
//! leg): the vendor-expert seat on the packed store + the armed `moe_forward`
//! dispatch + the shared-merge inputs.
//!
//! Hermetic (the synthetic pack — legal EXL3 geometry, K=4 mul1, 128-aligned;
//! no network, no real checkpoint):
//!
//! 1. `vendor_expert_seat_builds_and_refuses_out_of_range` — the seat
//!    accessor ring-decodes expert `e`'s three linears at the packed
//!    store's group keys; shapes assert; out-of-range refuses typed.
//! 2. `armed_t5_dispatch_engaged_and_deterministic` — `open_armed(dir,
//!    true)` decodes 3 steps twice → bit-identical logits (the armed
//!    posture is deterministic end-to-end), and the armed logits DIFFER
//!    from the unarmed reference's (the dispatch is ENGAGED — there is no
//!    silent fallback path, so any silent non-engagement is impossible by
//!    construction; this gate proves the converse direction: the vendor
//!    path actually moved the numbers).
//! 3. `armed_t5_consumes_each_slot_own_down_svh` — THE wiring law at the
//!    model level: the b-kernel's per-slot output scale is THAT SLOT'S
//!    expert's down-svh (`p.d_svh[sj.local]`). Two experts, top-k 2 (both
//!    always selected): tampering expert 0's down-svh moves the armed
//!    logits, and tampering expert 1's does too — a single-table form
//!    (the pre-wiring fixture-shaped reading) is caught by exactly one of
//!    the two tampers, so BOTH must move. The down-svh touches nothing but
//!    the reduction (the b-kernel stages act_out raw — no suh; the gemv
//!    never reads svh), so the tamper isolates the law.
//!
//! The real-pack armed boot cell stays in `i1305_vendor_t2_gates.rs`
//! (`I1305_T2_PACK`) — it now exercises this dispatch at the 35B shapes
//! (the T5 branch has no fallback: determinism there is engagement).
//!
//! Numerics truth lives in `i1305_vendor_t5_gates.rs` (the numpy-oracle
//! fixtures byte-exact + the premise pins incl. the per-slot-table law);
//! this file pins the DISPATCH, never the numbers.
#![cfg(feature = "qwen4_moe")]
#![recursion_limit = "256"]
// The hand-mirror expected-side loops keep the kernel's lane/code indices
// (the transcription-loop divergence class — the indices ARE the law).
#![allow(clippy::needless_range_loop)]

use std::path::Path;

use riir_infer_core::qwen4_moe::forward::{ExpertStore, Qwen4ForwardScratch};
use riir_infer_core::qwen4_moe::pack::Qwen4PackedModel;
use riir_infer_core::rope::RopeFreqTable;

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
const TOPK: usize = 2; // both experts always selected — the tamper law needs it
const MI: usize = 128;
const HC: usize = 2;
const RANK: usize = 8;
const VOCAB: usize = 256;

fn fixture_config_json() -> String {
    let cfg = serde_json::json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": HIDDEN,
            "num_hidden_layers": LAYERS,
            "full_attention_interval": 2,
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
            "num_experts_per_tok": TOPK,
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
/// codes + benign f16 scales + the mul1 marker. `svh_mul` scales the output
/// scales (the tamper knob — `Some((expert, mul))` applies it to THAT
/// expert's `down_proj` group only).
fn group_bytes(
    seed: u64,
    din: usize,
    dout: usize,
    tamper: Option<(usize, f32)>,
) -> Vec<(String, String, Vec<usize>, Vec<u8>)> {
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
    let mut svh_vals: Vec<f32> = (0..dout)
        .map(|i| 0.25 + i as f32 / (dout as f32 * 4.0))
        .collect();
    if let Some((expert, mul)) = tamper {
        // The tamper MUST survive the f16 store (a perturbed value that
        // rounds back would make the gate vacuous) — assert it moved.
        let before = half::f16::from_f32(svh_vals[0]).to_f32();
        svh_vals[0] *= mul;
        let after = half::f16::from_f32(svh_vals[0]).to_f32();
        assert!(
            after != before,
            "tamper (expert {expert}, ×{mul}) vanished in f16 — pick a bigger mul"
        );
    }
    let svh = f16_bytes(&svh_vals);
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

fn det_vec(seed: u64, n: usize) -> Vec<f32> {
    let mut rng = fastrand::Rng::with_seed(seed);
    (0..n).map(|_| rng.f32() - 0.5).collect()
}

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

/// Build the whole pack directory; `tamper` = `(expert, svh multiplier)`
/// applied to that expert's `down_proj.svh` (the per-slot-law tamper).
fn write_fixture_pack(dir: &Path, tamper: Option<(usize, f32)>) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), fixture_config_json()).unwrap();
    std::fs::write(dir.join("quantization_config.json"), quant_config_json()).unwrap();

    let mut rows: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();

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
                let (din, dout2) = if suffix == "out_proj" {
                    (v_dim, HIDDEN)
                } else {
                    (HIDDEN, dout)
                };
                for (s, dt, sh, b) in group_bytes(100 + li as u64 + dout as u64, din, dout2, None) {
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
                for (s, dt, sh, b) in group_bytes(600 + li as u64, HIDDEN, dout, None) {
                    rows.push((format!("{p}.self_attn.{suffix}.{s}"), dt, sh, b));
                }
            }
            for (suffix, o) in [("index_qk_proj", idx_dim)] {
                for (s, dt, sh, b) in group_bytes(700 + li as u64, HIDDEN, o, None) {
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
            for (s, dt, sh, b) in group_bytes(1700 + li as u64, HIDDEN, MI, None) {
                rows.push((format!("{p}.mlp.shared_expert.{suffix}.{s}"), dt, sh, b));
            }
        }
        for (s, dt, sh, b) in group_bytes(1800 + li as u64, MI, HIDDEN, None) {
            rows.push((format!("{p}.mlp.shared_expert.down_proj.{s}"), dt, sh, b));
        }
        for e in 0..EXPERTS {
            for suffix in ["gate_proj", "up_proj"] {
                for (s, dt, sh, b) in
                    group_bytes(1900 + li as u64 * 10 + e as u64, HIDDEN, MI, None)
                {
                    rows.push((format!("{p}.mlp.experts.{e}.{suffix}.{s}"), dt, sh, b));
                }
            }
            // The down group carries the tamper knob.
            let tamper = tamper.filter(|(te, _)| *te == e);
            for (s, dt, sh, b) in group_bytes(2100 + li as u64 * 10 + e as u64, MI, HIDDEN, tamper)
            {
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
    for (s, dt, sh, b) in group_bytes(4000, HIDDEN, VOCAB, None) {
        rows.push((format!("lm_head.{s}"), dt, sh, b));
    }

    write_shard(&dir.join("model.safetensors"), &rows);
}

fn open_fixture(tamper: Option<(usize, f32)>) -> (Qwen4PackedModel, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!(
        "qwen4_t5_wiring_gates_{}_{}_{}",
        std::process::id(),
        fastrand::u64(..),
        tamper.map(|(e, _)| e).unwrap_or(usize::MAX),
    ));
    write_fixture_pack(&dir, tamper);
    (
        Qwen4PackedModel::open(&dir).expect("fixture pack opens"),
        dir,
    )
}

/// The arming seam. The forward's vendor dispatches read the env ONCE
/// (`vendor_numerics_armed`'s OnceLock) — every forward-running gate in this
/// binary arms through this helper BEFORE its first forward, so whichever
/// test initializes the lock does so under the set variable and the whole
/// binary runs armed. The lock serializes the set against parallel tests
/// (the implants-gates ENV_LOCK precedent; edition 2024 makes `set_var`
/// unsafe).
static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
static ARM_ONCE: std::sync::Once = std::sync::Once::new();

fn arm_vendor_env() -> std::sync::MutexGuard<'static, ()> {
    let guard = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    ARM_ONCE.call_once(|| {
        // SAFETY: ENV_LOCK is held and no other thread reads the env
        // concurrently (the parallel forward-running tests all take the
        // same lock before their first forward).
        unsafe { std::env::set_var("RIIR_QWEN4_VENDOR_NUMERICS", "1") };
    });
    guard
}

/// 3 deterministic decode steps from a fresh state; returns the last step's
/// logits.
fn run_steps(model: &Qwen4PackedModel) -> Result<Vec<f32>, String> {
    let cfg = &model.cfg.text;
    let mut state = model.weights.new_state(cfg, 64);
    let mut scratch = Qwen4ForwardScratch::new(cfg, 64);
    let rope = RopeFreqTable::new(
        cfg.rope_theta as f32,
        (cfg.head_dim as f64 * cfg.partial_rotary_factor) as usize,
    );
    let mut logits = vec![0.0f32; cfg.vocab_size];
    for t in 1..=3usize {
        model
            .weights
            .forward_token_into(cfg, &mut state, &mut scratch, &rope, t, &mut logits)
            .map_err(|e| format!("step {t}: {e}"))?;
    }
    Ok(logits)
}

/// Gate 1: the seat accessor ring-decodes the three linears; shapes assert;
/// out-of-range refuses typed. (No forward — but `open` reads the arming
/// env, so it arms through the shared helper too: whichever test in this
/// binary touches the env first must see it set.)
#[test]
fn vendor_expert_seat_builds_and_refuses_out_of_range() {
    let _env = arm_vendor_env();
    let (m, dir) = open_fixture(None);
    let ExpertStore::Packed(pe) = &m.weights.layers[0].moe.experts else {
        panic!("layer 0 not packed");
    };
    for e in 0..EXPERTS {
        let vh = pe.vendor_expert(e).expect("seat builds");
        assert_eq!(vh.gate().in_features, HIDDEN, "expert {e} gate in");
        assert_eq!(vh.gate().out_features, MI, "expert {e} gate out");
        assert_eq!(vh.up().in_features, HIDDEN, "expert {e} up in");
        assert_eq!(vh.down().in_features, MI, "expert {e} down in");
        assert_eq!(vh.down().out_features, HIDDEN, "expert {e} down out");
        assert_eq!(vh.gate_svh().len(), MI, "expert {e} gate svh len");
    }
    let err = match pe.vendor_expert(EXPERTS) {
        Err(e) => e,
        Ok(_) => panic!("out-of-range expert accepted"),
    };
    assert!(
        err.contains("out of range"),
        "the refusal must name the range: {err}"
    );
    let _ = std::fs::remove_dir_all(dir);
}

/// Gate 2: the armed dispatch is deterministic (3 steps ×2 bit-identical
/// through the T5 branch — the branch has no fallback, so determinism here
/// IS engagement at the dispatch level), and the misconfigured posture
/// FAILS CLOSED: env armed + an unarmed-opened model (no shared vendor
/// arms) refuses on the first MoE block, never a silent mixed run.
#[test]
fn armed_t5_dispatch_deterministic_and_fails_closed() {
    let _env = arm_vendor_env();
    let (_, dir) = open_fixture(None);
    let armed = Qwen4PackedModel::open_armed(&dir, true).expect("armed open");
    armed.validate().expect("armed validates");
    let a1 = run_steps(&armed).expect("armed steps");
    let a2 = run_steps(&armed).expect("armed steps (replay)");
    assert_eq!(a1, a2, "the armed T5 decode is not deterministic");

    // The EXPLICITLY-unarmed open under the armed env: the T5 branch
    // refuses (the shared vendor arms are absent — never a silent mixed
    // run). `open()` would read the now-armed env, so the seam decides.
    let unarmed = Qwen4PackedModel::open_armed(&dir, false).expect("unarmed open");
    let err = run_steps(&unarmed).expect_err("armed env + unarmed load must refuse");
    assert!(
        err.contains("shared-expert vendor arms are missing"),
        "the fail-closed refusal must name its cause: {err}"
    );
    let _ = std::fs::remove_dir_all(dir);
}

/// Gate 3: the seat is ENGAGED at the numerics level (the t2 wiring gates'
/// pattern): `forward_slot`'s down output differs bitwise from the dense
/// reference chain over the SAME weights (dequant rows + the reference
/// silu·up matvecs), and tracks it (cos > 0.999).
#[test]
fn seat_forward_slot_engaged_against_dense_reference() {
    let _env = arm_vendor_env();
    let (m, dir) = open_fixture(None);
    use riir_infer_core::qwen4_moe::vendor::had128_reg;
    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }
    for e in 0..EXPERTS {
        let rows = m.weights.layers[0].moe.experts.expert_rows(e).unwrap();
        let ExpertStore::Packed(pe) = &m.weights.layers[0].moe.experts else {
            panic!("not packed");
        };
        let vh = pe.vendor_expert(e).expect("seat builds");
        let mut rng = fastrand::Rng::with_seed(0x1305 + e as u64);
        let x: Vec<f32> = (0..HIDDEN).map(|_| (rng.f32() - 0.5) * 0.9).collect();
        let x16: Vec<half::f16> = x.iter().map(|&v| half::f16::from_f32(v)).collect();
        let (_gg, _uu, _act, dd_raw) = vh.forward_slot(&x16, vh.down_suh(), TOPK);
        // forward_slot returns the b-kernel's RAW sums (pre-had128, pre-svh
        // — the reduction applies them per slot). The natural-basis row is
        // had128(dd_raw) · down_svh per 128-chunk — the same law the reduce
        // runs, spelled here for the dense comparison.
        let svh = vh.down_svh();
        let mut dd = dd_raw.clone();
        for c0 in (0..HIDDEN).step_by(128) {
            let mut v = [[0.0f32; 4]; 32];
            for lane in 0..32usize {
                for i in 0..4usize {
                    v[lane][i] = dd_raw[c0 + lane * 4 + i];
                }
            }
            had128_reg(&mut v);
            for lane in 0..32usize {
                for i in 0..4usize {
                    let col = c0 + lane * 4 + i;
                    dd[col] = v[lane][i] * svh[col];
                }
            }
        }
        // The dense reference chain (f32 rows, sequential dots).
        let dot = |w: &[f32], v: &[f32], rows_n: usize, cols: usize| -> Vec<f32> {
            (0..rows_n)
                .map(|r| {
                    let row = &w[r * cols..(r + 1) * cols];
                    row.iter().zip(v).map(|(a, &b)| a * b).sum::<f32>()
                })
                .collect()
        };
        let g = dot(rows.gate(), &x, MI, HIDDEN);
        let u = dot(rows.up(), &x, MI, HIDDEN);
        let hidden: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| silu(a) * b).collect();
        let d_ref = dot(rows.down(), &hidden, HIDDEN, MI);
        let got_b: Vec<u8> = dd.iter().flat_map(|v| v.to_le_bytes()).collect();
        let ref_b: Vec<u8> = d_ref.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_ne!(
            got_b, ref_b,
            "expert {e}: the seat's down output is byte-equal to the dense \
             reference — the vendor numerics are NOT engaged"
        );
        let nn = |a: &[f32]| a.iter().map(|v| v * v).sum::<f32>().sqrt();
        let cos: f32 =
            dd.iter().zip(&d_ref).map(|(a, b)| a * b).sum::<f32>() / (nn(&dd) * nn(&d_ref));
        assert!(
            cos > 0.999,
            "expert {e}: the seat tracks the dense reference too loosely: cos={cos}"
        );
    }
    let _ = std::fs::remove_dir_all(dir);
}

/// Gate 4: the per-slot down-svh law at the model level. Both experts are
/// always selected (EXPERTS == TOPK == 2); tampering EITHER expert's
/// down-svh must move the armed logits — a single-table form (the
/// pre-wiring fixture-shaped reading) survives exactly one of the two
/// tampers, so BOTH moving is the discriminating pin. The down-svh enters
/// nothing but the reduction (the b-kernel stages act_out raw), so the
/// tamper isolates the wiring law.
#[test]
fn armed_t5_consumes_each_slot_own_down_svh() {
    let _env = arm_vendor_env();
    let (_, dir_base) = open_fixture(None);
    let armed_base = Qwen4PackedModel::open_armed(&dir_base, true).expect("armed open");
    let logits_base = run_steps(&armed_base).expect("armed steps (base)");

    for tampered_expert in 0..EXPERTS {
        let (_, dir_t) = open_fixture(Some((tampered_expert, 2.0)));
        let armed_t = Qwen4PackedModel::open_armed(&dir_t, true).expect("armed open (tampered)");
        let logits_t = run_steps(&armed_t).expect("armed steps (tampered)");
        assert_ne!(
            logits_base, logits_t,
            "tampering expert {tampered_expert}'s down-svh did NOT move the armed \
             logits — that slot's table is not consumed (the single-table bug class)"
        );
        let _ = std::fs::remove_dir_all(dir_t);
    }
    let _ = std::fs::remove_dir_all(dir_base);
}
