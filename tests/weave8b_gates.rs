//! The weave8b lane's P1 gates (plan 645): the scaffold's typed refusals
//! + the digest-law arms + the pin-shape guards.
//!
//! The required-features row rides the same commit (the P30 law); unarmed
//! builds compile this file to nothing.

use riir_infer_core::weave8b::{
    CALIBRATION_SHA256, HEAD_SHA256, HF_COMMIT, SHARD_NAMES, SHARD_SHA256, Weave8b, Weave8bError,
    WeaveBackboneWeights, WeaveBatch, WeaveGeometry, WeaveLayerWeights, forward_backbone,
    verify_sha256,
};

/// The scaffold's typed refusal: `new` refuses honest until P2's loader
/// lands — never a half-built forward.
#[test]
fn the_scaffold_refuses_until_the_loader_lands() {
    let err = Weave8b::new().unwrap_err();
    assert!(matches!(err, Weave8bError::MissingArtifact { .. }));
    assert!(err.to_string().contains("P2 loader"));
}

/// The digest law's refusal shape exercised on a temp file (no model
/// bytes in the repo — the third-party-art law).
#[test]
fn a_digest_mismatch_refuses_loud() {
    let dir = std::env::temp_dir().join(format!("weave8b_gate_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f = dir.join("probe.bin");
    std::fs::write(&f, b"not the pinned bytes").unwrap();
    let err = verify_sha256(&f, HEAD_SHA256).unwrap_err();
    match err {
        Weave8bError::DigestMismatch { file, expected } => {
            assert!(file.ends_with("probe.bin"));
            assert_eq!(expected, HEAD_SHA256);
        }
        other => panic!("wrong variant: {other:?}"),
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A missing file refuses MISSING-ARTIFACT, never a synthetic digest.
#[test]
fn a_missing_file_refuses_missing_artifact() {
    let f = std::env::temp_dir().join(format!("weave8b_absent_{}_none.bin", std::process::id()));
    let err = verify_sha256(&f, HEAD_SHA256).unwrap_err();
    assert!(matches!(err, Weave8bError::MissingArtifact { .. }));
}

/// The ACTUAL pinned small artifact — `signed_calibration.json` fetched
/// fresh from the pinned commit — verifies clean. Skipped loud when the
/// fetch fails (offline box / token roll — a deferral, never a green
/// zero); 227 B, no model bytes enter the repo.
#[test]
fn the_pinned_calibration_digest_verifies_clean() {
    let url = format!(
        "https://huggingface.co/eltokh7/weave-8b-v0.1/resolve/{HF_COMMIT}/signed_calibration.json"
    );
    let dir = std::env::temp_dir().join(format!("weave8b_gate_net_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f = dir.join("signed_calibration.json");
    let status = std::process::Command::new("curl")
        .args(["-sfL", &url, "-o"])
        .arg(&f)
        .status()
        .expect("curl present on the dev box");
    if !status.success() {
        std::fs::remove_dir_all(&dir).ok();
        eprintln!(
            "SKIP LOUD: the HF fetch failed (offline box / token roll) — deferral, never a pass"
        );
        return;
    }
    verify_sha256(&f, CALIBRATION_SHA256).expect("the pinned artifact must verify");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Every pinned digest line is a 64-hex sha256 and every shard name is
/// the pinned spelling (a typo'd pin fails here, not at load time on a
/// 15 GB read).
#[test]
fn the_pins_are_sha256_hex_shapes() {
    for (name, pin) in SHARD_NAMES.iter().zip(SHARD_SHA256.iter()) {
        assert!(name.starts_with("backbone/model-0000"));
        assert!(name.ends_with(".safetensors"));
        assert_eq!(pin.len(), 64);
        assert!(pin.chars().all(|c| c.is_ascii_hexdigit()));
    }
    assert_eq!(HEAD_SHA256.len(), 64);
    assert!(HEAD_SHA256.chars().all(|c| c.is_ascii_hexdigit()));
    assert_eq!(CALIBRATION_SHA256.len(), 64);
    assert!(CALIBRATION_SHA256.chars().all(|c| c.is_ascii_hexdigit()));
    assert_eq!(HF_COMMIT, "9130527e");
}

// ── P2 fixture arms (plan 645) ────────────────────────────────────────

use riir_infer_core::weave8b::{HEAD_FILE, load_backbone, load_calibration, open_verified};
use std::io::Write as _;
use std::path::{Path, PathBuf};

/// The synthetic checkpoint's reduced geometry (the census's SHAPE LAW at
/// tiny sizes — every ratio the loader guards shrinks consistently).
const T_LAYERS: usize = 2;
const T_HIDDEN: usize = 16;
const T_HEADS: usize = 4;
const T_KV_HEADS: usize = 2;
const T_HEAD_DIM: usize = 4;
const T_MLP: usize = 12;
const T_VOCAB: usize = 11;

/// One synthetic tensor row.
#[derive(Clone)]
struct TRow {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl TRow {
    fn f32(name: impl Into<String>, shape: &[usize], seed: u8) -> Self {
        let n: usize = shape.iter().product();
        let mut data = Vec::with_capacity(n * 4);
        for i in 0..n {
            let bits = ((seed as u32) ^ (i as u32).wrapping_mul(0x9E3779B9)) & 0x3F80_0000;
            data.extend_from_slice(&(f32::from_bits(0x3F00_0000 | bits >> 1)).to_le_bytes());
        }
        Self {
            name: name.into(),
            dtype: "F32",
            shape: shape.to_vec(),
            data,
        }
    }
    fn bf16(name: impl Into<String>, shape: &[usize], seed: u8) -> Self {
        let n: usize = shape.iter().product();
        let mut data = Vec::with_capacity(n * 2);
        for i in 0..n {
            let bits = ((seed as u16) ^ (i as u16).wrapping_mul(0x9E37)) & 0x3F80;
            data.extend_from_slice(&bits.to_le_bytes());
        }
        Self {
            name: name.into(),
            dtype: "BF16",
            shape: shape.to_vec(),
            data,
        }
    }
}

/// Write a safetensors file (8-byte LE header length + JSON header +
/// concatenated blobs, aligned to 4 bytes with explicit offsets).
fn write_safetensors(path: &Path, rows: &[TRow]) -> std::io::Result<()> {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    let mut blob = Vec::new();
    for r in rows {
        let start = offset;
        offset += r.data.len();
        header.insert(
            r.name.clone(),
            serde_json::json!({
                "dtype": r.dtype,
                "shape": r.shape,
                "data_offsets": [start, offset],
            }),
        );
        blob.extend_from_slice(&r.data);
    }
    let header_json = serde_json::to_string(&serde_json::Value::Object(header)).unwrap();
    let mut out = std::fs::File::create(path)?;
    out.write_all(&(header_json.len() as u64).to_le_bytes())?;
    out.write_all(header_json.as_bytes())?;
    out.write_all(&blob)?;
    Ok(())
}

/// The synthetic backbone shard set at the tiny geometry — the SAME row
/// families and name spellings as the real census (the P11 map's shape
/// law exercised at every family).
fn synthetic_backbone_rows() -> Vec<TRow> {
    let mut rows = Vec::with_capacity(T_LAYERS);
    rows.push(TRow::bf16(
        "backbone.embed_tokens.weight",
        &[T_VOCAB, T_HIDDEN],
        1,
    ));
    rows.push(TRow::bf16("backbone.norm.weight", &[T_HIDDEN], 2));
    for i in 0..T_LAYERS {
        let q = T_HEADS * T_HEAD_DIM;
        let kv = T_KV_HEADS * T_HEAD_DIM;
        let p = format!("backbone.layers.{i}.");
        rows.push(TRow::bf16(
            format!("{p}self_attn.q_proj.weight"),
            &[q, T_HIDDEN],
            3,
        ));
        rows.push(TRow::bf16(
            format!("{p}self_attn.k_proj.weight"),
            &[kv, T_HIDDEN],
            4,
        ));
        rows.push(TRow::bf16(
            format!("{p}self_attn.v_proj.weight"),
            &[kv, T_HIDDEN],
            5,
        ));
        rows.push(TRow::bf16(
            format!("{p}self_attn.o_proj.weight"),
            &[T_HIDDEN, q],
            6,
        ));
        rows.push(TRow::bf16(
            format!("{p}mlp.gate_proj.weight"),
            &[T_MLP, T_HIDDEN],
            7,
        ));
        rows.push(TRow::bf16(
            format!("{p}mlp.up_proj.weight"),
            &[T_MLP, T_HIDDEN],
            8,
        ));
        rows.push(TRow::bf16(
            format!("{p}mlp.down_proj.weight"),
            &[T_HIDDEN, T_MLP],
            9,
        ));
        rows.push(TRow::bf16(
            format!("{p}input_layernorm.weight"),
            &[T_HIDDEN],
            10,
        ));
        rows.push(TRow::bf16(
            format!("{p}post_attention_layernorm.weight"),
            &[T_HIDDEN],
            11,
        ));
        rows.push(TRow::bf16(
            format!("{p}self_attn.q_norm.weight"),
            &[T_HEAD_DIM],
            12,
        ));
        rows.push(TRow::bf16(
            format!("{p}self_attn.k_norm.weight"),
            &[T_HEAD_DIM],
            13,
        ));
        rows.push(TRow::f32(
            format!("{p}self_attn.weave_ssmax_scale"),
            &[T_HEADS],
            14,
        ));
        rows.push(TRow::f32(
            format!("{p}self_attn.weave_len_bias"),
            &[T_HEADS],
            15,
        ));
        rows.push(TRow::f32(
            format!("{p}self_attn.weave_cross_gate"),
            &[T_HEADS],
            16,
        ));
        rows.push(TRow::f32(format!("{p}self_attn.weave_null_key"), &[q], 17));
        rows.push(TRow::f32(
            format!("{p}self_attn.weave_null_bias"),
            &[T_HEADS],
            18,
        ));
        rows.push(TRow::f32(
            format!("{p}self_attn.weave_null_cnt"),
            &[T_HEADS],
            19,
        ));
    }
    rows
}

/// sha256 hex of a file (the tests verify against the loader's own pins).
fn sha256_hex(path: &Path) -> String {
    use sha2::Digest;
    let bytes = std::fs::read(path).unwrap();
    format!("{:x}", sha2::Sha256::digest(&bytes))
}

/// The synthetic checkpoint dir: 2 shards (the split law: tensors live
/// WHOLLY in one shard), the head file (digest-verified, empty content
/// is fine at P2 — the head mapping lands P4), the calibration JSON
/// with the PINNED bucket shape, and pin files recording the synthetic
/// digests.
struct SyntheticCheckpoint {
    dir: PathBuf,
    shard_names: Vec<String>,
}

impl Drop for SyntheticCheckpoint {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.dir).ok();
    }
}

/// Build the tiny checkpoint. Returns (dir, shard names, shard pins,
/// head pin, calibration pin) — the loader's honest inputs.
fn make_checkpoint(tag: &str, with_unknown_row: bool) -> SyntheticCheckpoint {
    let dir = std::env::temp_dir().join(format!(
        "weave8b_p2_{}_{tag}_{with_unknown_row}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    // Split the backbone rows across 2 shards at a family boundary
    // (shard 0: layers 0; shard 1: layer 1 + the top rows — mirrors the
    // real set's whole-tensor-in-one-shard law).
    let all = synthetic_backbone_rows();
    let split_at = 19; // layer 0's 19 rows end here
    let (s0, s1) = all.split_at(split_at);
    let mut rows1 = s1.to_vec();
    if with_unknown_row {
        rows1.push(TRow::f32(
            "backbone.layers.1.surprise_extra_row",
            &[T_HIDDEN],
            42,
        ));
    }
    write_safetensors(&dir.join("shard0.safetensors"), s0).unwrap();
    write_safetensors(&dir.join("shard1.safetensors"), &rows1).unwrap();

    // The head file: census-irrelevant at P2 (digest-verified, mapping
    // lands P4) — one placeholder row so it parses.
    write_safetensors(&dir.join(HEAD_FILE), &[TRow::f32("placeholder", &[1], 20)]).unwrap();

    // The calibration JSON: the PINNED values from addendum A.1.
    std::fs::write(
        dir.join("signed_calibration.json"),
        r#"{"graph":{"pres_temp":0.412,"pres_bias":1.3167,"sign_temp":0.5912,"sign_bias":0.2},"n2":{"pres_temp":0.7232,"pres_bias":-0.1514,"sign_temp":0.7214,"sign_bias":0.2}}"#,
    )
    .unwrap();

    let shard_names = vec![
        "shard0.safetensors".to_string(),
        "shard1.safetensors".to_string(),
    ];
    let pins: Vec<String> = shard_names
        .iter()
        .map(|n| sha256_hex(&dir.join(n)))
        .collect();
    let head_pin = sha256_hex(&dir.join(HEAD_FILE));

    // Record the pins where the fixture arms can find them (the loader's
    // real pin constants cover the REAL names; the synthetic run passes
    // its own — write them to a sidecar the test reads back).
    std::fs::write(
        dir.join("pins.json"),
        serde_json::to_string(&serde_json::json!({"shards": pins, "head": head_pin})).unwrap(),
    )
    .unwrap();

    SyntheticCheckpoint { dir, shard_names }
}

/// Happy path: the synthetic checkpoint loads to fully-shaped typed
/// weights — every backbone family present, digest-verified, the
/// calibration buckets parsed to the pinned f64 values.
#[test]
fn p2_happy_path_loads_the_synthetic_checkpoint() {
    let cp = make_checkpoint("happy", false);
    let pins: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(cp.dir.join("pins.json")).unwrap()).unwrap();
    let shard_names: Vec<&str> = cp.shard_names.iter().map(|s| s.as_str()).collect();
    let shard_pins: Vec<String> = pins["shards"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let head_pin = pins["head"].as_str().unwrap();

    // The loader's real entrypoint pins the REAL names; the synthetic
    // run exercises the same verified path through the test-visible
    // seam (open_verified + load_backbone + calibration), so re-derive
    // what load_checkpoint does with the synthetic inputs.
    let shard_pin_refs: Vec<&str> = shard_pins.iter().map(|s| s.as_str()).collect();
    let tiny = WeaveGeometry {
        num_layers: T_LAYERS,
        hidden: T_HIDDEN,
        n_heads: T_HEADS,
        n_kv_heads: T_KV_HEADS,
        head_dim: T_HEAD_DIM,
        mlp_hidden: T_MLP,
        vocab: T_VOCAB,
    };
    let (shards, _head) = open_verified(&cp.dir, &shard_names, &shard_pin_refs, head_pin).unwrap();
    let (graph, n2) = load_calibration(&cp.dir).unwrap();
    let bb: WeaveBackboneWeights = load_backbone(&shards, &tiny).unwrap();

    assert_eq!(bb.layers.len(), T_LAYERS);
    assert_eq!(bb.embed_tokens.len(), T_VOCAB * T_HIDDEN);
    let l0 = &bb.layers[0];
    assert_eq!(l0.attn_wq.len(), T_HEADS * T_HEAD_DIM * T_HIDDEN);
    assert_eq!(l0.attn_wk.len(), T_KV_HEADS * T_HEAD_DIM * T_HIDDEN);
    assert_eq!(l0.weave_ssmax_scale.len(), T_HEADS);
    assert_eq!(l0.weave_null_key.len(), T_HEADS * T_HEAD_DIM);
    // bf16 dequant produced finite f32 (the bf16→f32 path ran).
    assert!(bb.embed_tokens.iter().all(|v| v.is_finite()));
    // The pinned calibration values round-trip.
    assert!((graph.pres_temp - 0.412).abs() < 1e-12);
    assert!((n2.pres_bias - (-0.1514)).abs() < 1e-12);
    assert!((n2.sign_bias - 0.2).abs() < 1e-12);
}

/// The C3 law at the checkpoint scale: one flipped shard byte refuses
/// the whole load with a DIGEST-MISMATCH naming the file.
#[test]
fn p2_a_flipped_shard_byte_refuses_the_load() {
    let cp = make_checkpoint("flipped", false);
    let pins: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(cp.dir.join("pins.json")).unwrap()).unwrap();
    let mut shard_pins: Vec<String> = pins["shards"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    // Corrupt the pin for shard 1 (the load's digest pass must catch the
    // mismatch — simulating a stale/wrong download).
    let true_pin = shard_pins[1].clone();
    let flipped = {
        let mut b = true_pin.into_bytes();
        b[0] = if b[0] == b'0' { b'1' } else { b'0' };
        String::from_utf8(b).unwrap()
    };
    shard_pins[1] = flipped;

    let shard_names: Vec<&str> = cp.shard_names.iter().map(|s| s.as_str()).collect();
    let shard_pin_refs: Vec<&str> = shard_pins.iter().map(|s| s.as_str()).collect();
    let err = riir_infer_core::weave8b::open_verified(
        &cp.dir,
        &shard_names,
        &shard_pin_refs,
        pins["head"].as_str().unwrap(),
    )
    .err()
    .expect("the flipped pin must refuse");
    match err {
        riir_infer_core::weave8b::Weave8bError::DigestMismatch { file, .. } => {
            assert!(file.contains("shard1.safetensors"));
        }
        other => panic!("wrong variant: {other:?}"),
    }
}

/// The P11 law: an extra shard row outside the census map refuses with a
/// count + sample — never a silent drop.
#[test]
fn p2_an_unknown_shard_row_refuses_loud() {
    let cp = make_checkpoint("unknown", true);
    let pins: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(cp.dir.join("pins.json")).unwrap()).unwrap();
    let shard_names: Vec<&str> = cp.shard_names.iter().map(|s| s.as_str()).collect();
    let shard_pins: Vec<String> = pins["shards"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let tiny = WeaveGeometry {
        num_layers: T_LAYERS,
        hidden: T_HIDDEN,
        n_heads: T_HEADS,
        n_kv_heads: T_KV_HEADS,
        head_dim: T_HEAD_DIM,
        mlp_hidden: T_MLP,
        vocab: T_VOCAB,
    };
    let (shards, _head) = riir_infer_core::weave8b::open_verified(
        &cp.dir,
        &shard_names,
        &shard_pins.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
        pins["head"].as_str().unwrap(),
    )
    .unwrap();
    let err = load_backbone(&shards, &tiny).unwrap_err();
    match err {
        riir_infer_core::weave8b::Weave8bError::UnknownTensorRows { count, sample } => {
            assert_eq!(count, 1);
            assert!(sample.contains("surprise_extra_row"));
        }
        other => panic!("wrong variant: {other:?}"),
    }
}

// ── P3 gates (plan 645) ───────────────────────────────────────────────

/// A deterministic pseudo-random f32 fill (a fixed LCG — no RNG in the
/// deterministic lane).
fn lcg_fill(row: &mut [f32], seed: u64) {
    let mut st = seed | 1;
    for v in row.iter_mut() {
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        // [0.5, 1.0)-ish magnitudes, sign varied — keeps softmax finite.
        let bits = ((st >> 33) & 0x7FFFFF) as f32 / 0x7FFFFF as f32;
        *v = if bits < 0.5 {
            0.5 + bits
        } else {
            -(bits - 0.5 + 0.1)
        };
    }
}

const G_LAYERS: usize = 2;
const G_HIDDEN: usize = 16;
const G_HEADS: usize = 4;
const G_KV: usize = 2;
const G_HD: usize = 4;
const G_MLP: usize = 12;
const G_VOCAB: usize = 29;

fn tiny_geometry() -> WeaveGeometry {
    WeaveGeometry {
        num_layers: G_LAYERS,
        hidden: G_HIDDEN,
        n_heads: G_HEADS,
        n_kv_heads: G_KV,
        head_dim: G_HD,
        mlp_hidden: G_MLP,
        vocab: G_VOCAB,
    }
}

fn tiny_weights() -> WeaveBackboneWeights {
    let g = tiny_geometry();
    let q_dim = g.n_heads * g.head_dim;
    let kv_dim = g.n_kv_heads * g.head_dim;
    let mut layers = Vec::new();
    let mut seed = 7u64;
    let mut next = |row: &mut [f32]| {
        lcg_fill(row, seed);
        seed = seed.wrapping_add(101);
    };
    for _ in 0..g.num_layers {
        let mut wq = vec![0.0; q_dim * g.hidden];
        next(&mut wq);
        let mut wk = vec![0.0; kv_dim * g.hidden];
        next(&mut wk);
        let mut wv = vec![0.0; kv_dim * g.hidden];
        next(&mut wv);
        let mut wo = vec![0.0; g.hidden * q_dim];
        next(&mut wo);
        let mut gate = vec![0.0; g.mlp_hidden * g.hidden];
        next(&mut gate);
        let mut up = vec![0.0; g.mlp_hidden * g.hidden];
        next(&mut up);
        let mut down = vec![0.0; g.hidden * g.mlp_hidden];
        next(&mut down);
        let mut in_norm = vec![0.0; g.hidden];
        next(&mut in_norm);
        let mut post_norm = vec![0.0; g.hidden];
        next(&mut post_norm);
        let mut q_norm = vec![0.0; g.head_dim];
        next(&mut q_norm);
        let mut k_norm = vec![0.0; g.head_dim];
        next(&mut k_norm);
        let mut ssmax = vec![0.0; g.n_heads];
        next(&mut ssmax);
        let mut len_bias = vec![0.0; g.n_heads];
        next(&mut len_bias);
        let mut cross_gate = vec![0.0; g.n_heads];
        next(&mut cross_gate);
        let mut null_key = vec![0.0; q_dim];
        next(&mut null_key);
        let mut null_bias = vec![0.0; g.n_heads];
        next(&mut null_bias);
        let mut null_cnt = vec![0.0; g.n_heads];
        next(&mut null_cnt);
        layers.push(WeaveLayerWeights {
            attn_wq: wq,
            attn_wk: wk,
            attn_wv: wv,
            attn_wo: wo,
            gate_proj: gate,
            up_proj: up,
            down_proj: down,
            input_norm: in_norm,
            post_attn_norm: post_norm,
            q_norm,
            k_norm,
            weave_ssmax_scale: ssmax,
            weave_len_bias: len_bias,
            weave_cross_gate: cross_gate,
            weave_null_key: null_key,
            weave_null_bias: null_bias,
            weave_null_cnt: null_cnt,
        });
    }
    let mut embed = vec![0.0; g.vocab * g.hidden];
    next(&mut embed);
    let mut final_norm = vec![0.0; g.hidden];
    next(&mut final_norm);
    WeaveBackboneWeights {
        embed_tokens: embed,
        final_norm,
        layers,
    }
}

fn tiny_batch() -> WeaveBatch {
    // header 3 tokens + 2 items x 2 tokens (n=2 <= 4 -> cross from layer 0)
    WeaveBatch::pack(&[1, 2, 3], &[vec![4, 5], vec![6, 7]])
}

/// Determinism x2: the same weights + batch give BIT-IDENTICAL outputs
/// (the lane's determinism law; a forward with any unordered fold would
/// flake here).
#[test]
fn p3_forward_is_bit_identical_across_runs() {
    let w = tiny_weights();
    let b = tiny_batch();
    let g = tiny_geometry();
    let a = forward_backbone(&w, &b, &g);
    let c = forward_backbone(&w, &b, &g);
    assert_eq!(a.len(), b.token_ids.len());
    for (ra, rc) in a.iter().zip(c.iter()) {
        assert_eq!(ra.len(), g.hidden);
        for (x, y) in ra.iter().zip(rc.iter()) {
            assert_eq!(x.to_bits(), y.to_bits(), "outputs diverged bit-wise");
        }
    }
}

/// All outputs are finite (no NaN/Inf through the softmax/sink path).
#[test]
fn p3_outputs_are_finite() {
    let w = tiny_weights();
    let b = tiny_batch();
    let g = tiny_geometry();
    let out = forward_backbone(&w, &b, &g);
    for r in &out {
        assert!(r.iter().all(|v| v.is_finite()));
    }
}

/// The mask law's observable: a HEADER token's output is unchanged when
/// the ITEMS' content changes — header tokens attend only the header
/// segment (own mask), take no cross (immutable_header), so item edits
/// cannot reach them. An ITEM token's output MUST change (its own
/// segment content moved).
#[test]
fn p3_header_output_is_isolated_from_item_content() {
    let w = tiny_weights();
    let g = tiny_geometry();
    let b1 = WeaveBatch::pack(&[1, 2, 3], &[vec![4, 5], vec![6, 7]]);
    let b2 = WeaveBatch::pack(&[1, 2, 3], &[vec![8, 9], vec![10, 11]]);
    let o1 = forward_backbone(&w, &b1, &g);
    let o2 = forward_backbone(&w, &b2, &g);
    // header positions 0..3 identical
    for p in 0..3 {
        for (x, y) in o1[p].iter().zip(o2[p].iter()) {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "header pos {p} moved with item content"
            );
        }
    }
    // item positions changed
    let item_changed = (3..o1.len()).any(|p| {
        o1[p]
            .iter()
            .zip(o2[p].iter())
            .any(|(x, y)| x.to_bits() != y.to_bits())
    });
    assert!(
        item_changed,
        "item outputs did not respond to their content"
    );
}

/// The per-block cross-start rule: a block with > 4 items defers cross
/// to the split layer (layers 0..15 cross-free) — observable as: with 6
/// items, changing ITEM content still moves item outputs at layer >= 16
/// (the forward is not assertable per-layer from outside, so this gate
/// pins the RULE function directly + the > 4-item forward staying
/// finite).
#[test]
fn p3_cross_start_rule_and_large_block_forward() {
    let b_small = tiny_batch();
    assert_eq!(b_small.eff_cross_start(16), 0);
    let items6: Vec<Vec<u32>> = (0..6).map(|i| vec![4 + i as u32, 5 + i as u32]).collect();
    let b_big = WeaveBatch::pack(&[1, 2, 3], &items6);
    assert_eq!(b_big.eff_cross_start(16), 16);
    let w = tiny_weights();
    let g = tiny_geometry();
    let out = forward_backbone(&w, &b_big, &g);
    assert_eq!(out.len(), b_big.token_ids.len());
    assert!(out.iter().all(|r| r.iter().all(|v| v.is_finite())));
}

/// The pool positions land on each item's LAST token and the header is
/// segment 0 (the packing contract).
#[test]
fn p3_pack_positions_and_segments() {
    let b = tiny_batch();
    assert_eq!(b.token_ids, vec![1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(b.segment_ids, vec![0, 0, 0, 1, 1, 2, 2]);
    assert_eq!(
        b.cross_valid,
        vec![false, false, false, true, true, true, true]
    );
    assert_eq!(b.item_pool_positions, vec![4, 6]);
    assert_eq!(b.n_items(), 2);
}

// ── P4a gates (plan 645) ──────────────────────────────────────────────

use riir_infer_core::weave8b::{
    CalibrationRow, apply_signed_calibration, choo_siow_log_matching, pool_states,
};

/// The choo-siow conservation law: every row (p_ij sum + p_i0) sums to 1
/// within the reported residual; same for columns; determinism ×2
/// bit-identical; a 3x3 identity-preference matrix routes all mass to
/// the diagonal (the honest matcher sanity).
#[test]
fn p4_choo_siow_conserves_and_is_deterministic() {
    // A mildly non-trivial 4x3 logw.
    let logw = vec![
        vec![0.3, -0.2, 0.1],
        vec![-0.5, 0.4, -0.1],
        vec![0.2, 0.15, -0.3],
        vec![-0.1, -0.4, 0.25],
    ];
    let (p1, i0_1, j0_1, res1) = choo_siow_log_matching(&logw, 30);
    let (p2, i0_2, j0_2, res2) = choo_siow_log_matching(&logw, 30);
    assert_eq!(p1.len(), 4);
    assert_eq!(p1[0].len(), 3);
    // determinism: bit-identical
    for i in 0..4 {
        for j in 0..3 {
            assert_eq!(p1[i][j].to_bits(), p2[i][j].to_bits());
        }
        assert_eq!(i0_1[i].to_bits(), i0_2[i].to_bits());
    }
    for j in 0..3 {
        assert_eq!(j0_1[j].to_bits(), j0_2[j].to_bits());
    }
    assert_eq!(res1.to_bits(), res2.to_bits());
    // the residual is small AND the actual row/col sums confirm it
    assert!(res1 < 1e-6, "residual {res1}");
    for i in 0..4 {
        let row: f64 = p1[i].iter().map(|x| x.exp()).sum::<f64>() + i0_1[i].exp();
        assert!((row - 1.0).abs() < 1e-6, "row {i} sum {row}");
    }
    for j in 0..3 {
        let col: f64 = (0..4).map(|i| p1[i][j].exp()).sum::<f64>() + j0_1[j].exp();
        assert!((col - 1.0).abs() < 1e-6, "col {j} sum {col}");
    }
    // unmatched masses are positive probabilities
    assert!(i0_1.iter().all(|x| (0.0..=1.0).contains(&x.exp())));
    assert!(j0_1.iter().all(|x| (0.0..=1.0).contains(&x.exp())));
}

/// The diagonal-preference sanity: a strongly diagonal logw routes the
/// mass to the matching pairs (p_ij dominates its row for each i < 3).
#[test]
fn p4_choo_siow_prefers_the_diagonal() {
    let logw = vec![
        vec![5.0, 0.0, 0.0],
        vec![0.0, 5.0, 0.0],
        vec![0.0, 0.0, 5.0],
    ];
    let (p, _i0, _j0, res) = choo_siow_log_matching(&logw, 30);
    assert!(res < 1e-6, "residual {res}");
    for (i, row_p) in p.iter().enumerate().take(3) {
        let diag = row_p[i].exp();
        // The ORDERING property: the matching pair dominates its row
        // (the unmatched-mass absorption makes a share bar brittle).
        for (j, cell) in row_p.iter().enumerate() {
            if j != i {
                assert!(
                    diag > cell.exp(),
                    "row {i}: diag {diag} vs ({i},{j}) {}",
                    cell.exp()
                );
            }
        }
    }
}

/// The calibration application (the engine.py contract): the n==2
/// bucket wins at n=2, the graph bucket otherwise; the temp/bias math
/// is exact on a known answer; the probabilities are the [support,
/// against, none] composition.
#[test]
fn p4_calibration_buckets_and_known_answer() {
    let graph = CalibrationRow {
        pres_temp: 1.0,
        pres_bias: 0.0,
        sign_temp: 1.0,
        sign_bias: 0.0,
    };
    let n2 = CalibrationRow {
        pres_temp: 2.0,
        pres_bias: 1.0,
        sign_temp: 2.0,
        sign_bias: 0.5,
    };
    let pres = vec![vec![1.0, 0.0], vec![-1.0, 3.0]];
    let sign = vec![vec![0.5, -0.5], vec![2.0, 0.0]];
    // n=4 -> graph bucket: pl/sl pass through (temp 1, bias 0).
    let out_g = apply_signed_calibration(&pres, &sign, 4, &graph, &n2);
    assert_eq!(out_g.len(), 4);
    let pl = 1.0f64;
    let p_edge = 1.0 / (1.0 + (-pl).exp());
    let sl = 0.5f64;
    let p_pos = 1.0 / (1.0 + (-sl).exp());
    assert!((out_g[0][0] - p_edge * p_pos).abs() < 1e-12);
    assert!((out_g[0][1] - p_edge * (1.0 - p_pos)).abs() < 1e-12);
    assert!((out_g[0][2] - (1.0 - p_edge)).abs() < 1e-12);
    // n=2 -> the n2 bucket: pl = 1/2 + 1 = 1.5, sl = 0.5/2 + 0.5 = 0.75.
    let out_2 = apply_signed_calibration(&pres, &sign, 2, &graph, &n2);
    let pl2 = 1.0 / 2.0_f64 + 1.0;
    let sl2 = 0.5_f64 / 2.0 + 0.5;
    let pe2 = 1.0 / (1.0 + (-pl2).exp());
    let pp2 = 1.0 / (1.0 + (-sl2).exp());
    assert!((out_2[0][0] - pe2 * pp2).abs() < 1e-12);
    assert!((out_2[0][1] - pe2 * (1.0 - pp2)).abs() < 1e-12);
}

/// The pooling: the header state = the position just before the first
/// item; the item states = each item's pool position.
#[test]
fn p4_pool_positions_match_the_pack_contract() {
    let b = WeaveBatch::pack(&[1, 2, 3], &[vec![4, 5], vec![6, 7]]);
    let hidden: Vec<Vec<f32>> = (0..b.token_ids.len()).map(|i| vec![i as f32; 8]).collect();
    let (hdr, items) = pool_states(&hidden, &b);
    assert_eq!(hdr, vec![2.0; 8]); // position 2 = the header's last token
    assert_eq!(items, vec![vec![4.0; 8], vec![6.0; 8]]); // positions 4, 6
}

// ── P4b gates (plan 645) ──────────────────────────────────────────────

use riir_infer_core::weave8b::{
    HINT_ASYMDIM, HINT_SYMDIM, PAIR_DIM, PairformerInput, WeaveHeadWeights, run_pairformer,
};

/// A tiny typed head weights set (the census shapes at the pinned pair
/// geometry, LCG-filled — the same deterministic fill law as P3's).
struct SeedGen(u64);
impl SeedGen {
    fn fill(&mut self, row: &mut [f32]) {
        lcg_fill(row, self.0);
        self.0 = self.0.wrapping_add(37);
    }
    fn pair(&mut self, len: usize) -> (Vec<f32>, Vec<f32>) {
        let mut w = vec![0.0; len];
        self.fill(&mut w);
        let mut b = vec![0.0; len];
        self.fill(&mut b);
        (w, b)
    }
    fn solo(&mut self, len: usize) -> Vec<f32> {
        let mut v = vec![0.0; len];
        self.fill(&mut v);
        v
    }
    /// Sequential(LayerNorm(d), Linear(d, OUT)): the LN rows + the
    /// Linear [OUT, d] weight + [OUT] bias (the P4c layout reads).
    fn film(&mut self, out_dim: usize, d: usize) -> riir_infer_core::weave8b::WeaveFilmRow {
        riir_infer_core::weave8b::WeaveFilmRow {
            ln_w: self.solo(d),
            ln_b: self.solo(d),
            lin_w: self.solo(out_dim * d),
            lin_b: self.solo(out_dim),
        }
    }
}

fn tiny_head(n_hidden: usize) -> WeaveHeadWeights {
    let c = PAIR_DIM;
    let mut g = SeedGen(991);
    let tri = |g: &mut SeedGen| riir_infer_core::weave8b::WeaveTriPath {
        norm_in: g.pair(c),
        proj_a: g.pair(c * c),
        gate_a: g.pair(c * c),
        proj_b: g.pair(c * c),
        gate_b: g.pair(c * c),
        proj_out: g.pair(c * c),
        gate_out: g.pair(c * c),
        proj_sel_out: g.pair((c + 4) * c),
        witness_score_a: g.pair(4 * c),
        witness_score_b: g.pair(4 * c),
    };
    let axial = |g: &mut SeedGen| (g.pair(c * c), g.pair(c), g.pair(c * c), g.solo(3 * c * c));
    let (row_out, row_norm, row_gate, row_qkv) = axial(&mut g);
    let (col_out, col_norm, col_gate, col_qkv) = axial(&mut g);
    let layer = riir_infer_core::weave8b::WeavePairformerLayer {
        row_attn_qkv: row_qkv,
        row_attn_out: row_out,
        row_attn_norm: row_norm,
        row_attn_gate: row_gate,
        col_attn_qkv: col_qkv,
        col_attn_out: col_out,
        col_attn_norm: col_norm,
        col_attn_gate: col_gate,
        ffn_up: g.pair(2 * c * c),
        ffn_down: g.pair(c * 2 * c),
        ffn_norm: g.pair(c),
        tri_in: tri(&mut g),
        tri_out: tri(&mut g),
        tri_path: tri(&mut g),
    };
    let mut w = WeaveHeadWeights {
        pf_bilin_a: g.solo(c * n_hidden),
        pf_bilin_b: g.solo(c * n_hidden),
        pf_proj_i: g.solo(c * n_hidden),
        pf_proj_j: g.solo(c * n_hidden),
        pf_norm_item: g.pair(n_hidden),
        pf_norm_hdr: g.pair(n_hidden),
        pf_film_scale: g.pair(c * n_hidden),
        pf_film_shift: g.pair(c * n_hidden),
        pf_diag_embed: g.solo(c),
        pf_mode_embed: g.solo(5 * c),
        pf_side_pair_embed: g.solo(4 * c),
        pf_hint_embed: g.solo(4 * c),
        pf_hint_rule_mlp0: g.pair(3 * c),
        pf_hint_rule_mlp1: g.pair(2 * c * 3 * c),
        pf_hint_rule_mlp3: g.pair(2 * c * 2 * c),
        pf_hint_subspace_log_temp: 1.8,
        pf_hint_subspace_proj: g.solo(512 * n_hidden),
        pf_hint_subspace_out: g.solo(c * 64),
        pf_hint_sym_proj: g.solo(HINT_SYMDIM * n_hidden),
        pf_hint_sym_norm: g.pair(HINT_SYMDIM),
        pf_hint_sym_out: g.solo(c * HINT_SYMDIM),
        pf_hint_asym_proj: g.solo(HINT_ASYMDIM * n_hidden),
        pf_hint_asym_norm: g.pair(HINT_ASYMDIM),
        pf_hint_asym_out: g.solo(c * HINT_ASYMDIM),
        pf_norm_final: g.pair(c),
        pf_layers: vec![layer],
        // The zero tail — the heads-branch rows land with the
        // composition slice (an accidental read is loud zeros, and the
        // real checkpoint refuses zero rows at the P2 shape gates).
        evo: Default::default(),
        loop_latent_down: vec![],
        loop_latent_up: vec![],
        loop_latent_gate: 0.0,
        loop_latent_norm_in: (vec![], vec![]),
        loop_latent_norm_out: (vec![], vec![]),
        loop_pair_z_proj: vec![],
        loop_pair_norm: (vec![], vec![]),
        loop_pair_bias_head: (vec![], vec![]),
        int_proj_a: vec![],
        int_proj_b: vec![],
        int_film_scale: (vec![], vec![]),
        int_film_shift: (vec![], vec![]),
        int_norm_hdr: (vec![], vec![]),
        int_norm_item: (vec![], vec![]),
        int_norm_local: (vec![], vec![]),
        int_to_z0: vec![],
        int_local_mlp: Default::default(),
        int_fuse_out: Default::default(),
        int_aux_order: (vec![], vec![]),
        int_aux_pres: (vec![], vec![]),
        int_aux_same: (vec![], vec![]),
        int_aux_sign: (vec![], vec![]),
        int_pres_res_head: (vec![], vec![]),
        int_sign_res_head: (vec![], vec![]),
        ph_topic_proj: vec![],
        ph_val_proj: vec![],
        ph_val_norm: (vec![], vec![]),
        ph_cmp_mlp: Default::default(),
        ph_to_pair: vec![],
        ph_sign_head: (vec![], vec![]),
        ph_pres_head: (vec![], vec![]),
        ph_aux_pres_head: (vec![], vec![]),
        ph_aux_sign_head: (vec![], vec![]),
        ph_norm: (vec![], vec![]),
        ph_pool_log_temp: 0.0,
        ph_align_log_temp: 0.0,
        // The composition-consumed rows: the tiny fixture FILLS them
        // (the composed-scores gate reads every one; an empty row
        // panics the kernel loudly rather than scoring zeros).
        order_norm: g.pair(n_hidden),
        order_hdr_proj: g.solo(256 * n_hidden),
        order_item_proj: g.solo(256 * n_hidden),
        order_hint_to_dir: g.solo(256 * 128),
        order_direct_scale: 0.4,
        order_hint_direct_scale: 0.2,
        stance_norm: g.pair(n_hidden),
        stance_proj: g.solo(512 * n_hidden),
        stance_film: g.film(512, n_hidden),
        stance_scale: 0.6,
        stance_bias: 0.05,
        edge_cos_film: g.film(2, n_hidden),
        edge_pres_cos_film: g.film(2, n_hidden),
        head_same: g.pair(c),
        head_order: g.pair(c),
        head_comparable: g.pair(c),
        head_edge: g.pair(c),
        head_edge_presence: g.pair(c),
        head_edge_sign: g.pair(c),
        head_link: g.pair(c),
        head_unmatched_left: g.film(1, n_hidden),
        head_unmatched_right: g.film(1, n_hidden),
        hint_cos_mod: riir_infer_core::weave8b::WeaveCosMod {
            w1: g.solo(32 * 5),
            b1: g.solo(32),
            w2: g.solo(4 * 32),
            b2: g.solo(4),
        },
        same_cos_scale: 0.8,
        same_cos_bias: 0.02,
        link_cos_scale: 0.5,
        link_cos_bias: 0.03,
        link_nm_bias: 0.0,
        link_nm_log_scale: 0.0,
        hint_subspace_direct_scale: 0.7,
        hint_subspace_direct_lin: g.solo(c),
        hint_subspace_link_scale: 0.3,
        cal_graph: CalibrationRow {
            pres_temp: 1.0,
            pres_bias: 0.0,
            sign_temp: 1.0,
            sign_bias: 0.0,
        },
        cal_n2: CalibrationRow {
            pres_temp: 1.0,
            pres_bias: 0.0,
            sign_temp: 1.0,
            sign_bias: 0.0,
        },
    };
    // The zero-tail rows stay zero; the live rows are LCG-filled above.
    let _ = &mut w;
    w
}

/// The pairformer forward: determinism ×2 BIT-IDENTICAL + finite +
/// the pair-mask law (masked cells are exactly zero after norm_final ×
/// mask... with n=2 all cells are unmasked, so pin the shape + the
/// zero-cell law at n=3 where one cell row is real and the rest too —
/// the honest pin here is shape + determinism + finiteness; the
/// zero-cell law needs an n=1 degenerate, refused by design).
#[test]
fn p4b_pairformer_deterministic_and_finite() {
    let n_hidden = 16usize;
    let w = tiny_head(n_hidden);
    // The item states must match the head's LayerNorm dims.
    let items = vec![vec![0.5f32; n_hidden], vec![-0.3; n_hidden]];
    let header = vec![0.1f32; n_hidden];
    let hints = vec![vec![0, 0], vec![0, 0]];
    let sides = vec![0, 0];
    let inp = PairformerInput {
        w: &w,
        header_state: &header,
        item_states: &items,
        pair_hints: &hints,
        mode_id: 0,
        item_sides: &sides,
        hidden: n_hidden,
        item_mask: None,
    };
    let o1 = run_pairformer(&inp);
    let o2 = run_pairformer(&inp);
    assert_eq!(o1.z.len(), 2);
    assert_eq!(o1.z[0].len(), 2);
    assert_eq!(o1.z[0][0].len(), PAIR_DIM);
    assert_eq!(o1.sub_feat[0][0].len(), 64);
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..PAIR_DIM {
                assert_eq!(o1.z[i][j][k].to_bits(), o2.z[i][j][k].to_bits());
                assert!(o1.z[i][j][k].is_finite());
            }
            for k in 0..64 {
                assert_eq!(
                    o1.sub_feat[i][j][k].to_bits(),
                    o2.sub_feat[i][j][k].to_bits()
                );
            }
        }
    }
}

/// The hint signal law: turning a YES hint between items 0 and 1 CHANGES
/// the z cells (the hint path is live — embeddings + the rule modulation
/// + the sym/asym/subspace branches all key on it).
#[test]
fn p4b_hints_move_the_cells() {
    let n_hidden = 16usize;
    let w = tiny_head(n_hidden);
    let items = vec![vec![0.5f32; n_hidden], vec![-0.3; n_hidden]];
    let header = vec![0.1f32; n_hidden];
    let none = vec![vec![0, 0], vec![0, 0]];
    let yes = vec![vec![0, 1], vec![1, 0]];
    let sides = vec![0, 0];
    let o_none = run_pairformer(&PairformerInput {
        w: &w,
        header_state: &header,
        item_states: &items,
        pair_hints: &none,
        mode_id: 0,
        item_sides: &sides,
        hidden: n_hidden,
        item_mask: None,
    });
    let o_yes = run_pairformer(&PairformerInput {
        w: &w,
        header_state: &header,
        item_states: &items,
        pair_hints: &yes,
        mode_id: 0,
        item_sides: &sides,
        hidden: n_hidden,
        item_mask: None,
    });
    let moved = (0..2).any(|i| {
        (0..2).any(|j| {
            (0..PAIR_DIM).any(|k| o_none.z[i][j][k].to_bits() != o_yes.z[i][j][k].to_bits())
        })
    });
    assert!(moved, "the hint path did not reach z");
}

// ── P4c slice 2 gates (plan 645) ──────────────────────────────────────

use riir_infer_core::weave8b::{PairScores, compose_pair_scores};

/// The composed scores: determinism ×2 BIT-IDENTICAL over the full
/// signed-edge stack + finite everywhere + the calibration composition
/// law (support + against + none == 1 within f64 exactness — the three
/// rows are constructed to sum by algebra, not by normalization).
#[test]
fn p4c_scores_deterministic_and_composed() {
    let n_hidden = 16usize;
    let w = tiny_head(n_hidden);
    let items = vec![vec![0.5f32; n_hidden], vec![-0.3; n_hidden]];
    let header = vec![0.1f32; n_hidden];
    let hints = vec![vec![0, 1], vec![1, 0]];
    let pf = run_pairformer(&PairformerInput {
        w: &w,
        header_state: &header,
        item_states: &items,
        pair_hints: &hints,
        mode_id: 0,
        item_sides: &[0, 0],
        hidden: n_hidden,
        item_mask: None,
    });
    let s1 = compose_pair_scores(&w, &pf, &header, &items, &hints, n_hidden);
    let s2 = compose_pair_scores(&w, &pf, &header, &items, &hints, n_hidden);
    let PairScores {
        signed_edge_probs,
        same_logits,
        curl_ratio,
        link_max_residual,
        ..
    } = &s1;
    let _ = (same_logits, curl_ratio, link_max_residual);
    assert_eq!(signed_edge_probs.len(), 4);
    for (a, b) in signed_edge_probs.iter().zip(&s2.signed_edge_probs) {
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }
    for row in signed_edge_probs {
        let sum = row[0] + row[1] + row[2];
        assert!(
            (sum - 1.0).abs() < 1e-9,
            "the composed rows must sum to 1, got {sum}"
        );
    }
    // The n==2 pair read carries the choo-siow residual (the link path
    // ran through the P4a matcher).
    assert!(s1.link_max_residual.is_some());
    let res = s1.link_max_residual.unwrap();
    assert!(res < 1e-6, "the 1x1 link residual {res}");
}
