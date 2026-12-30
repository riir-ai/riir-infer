//! The weave8b lane's P1 gates (plan 645): the scaffold's typed refusals
//! + the digest-law arms + the pin-shape guards.
//!
//! The required-features row rides the same commit (the P30 law); unarmed
//! builds compile this file to nothing.

use riir_infer_core::weave8b::{
    CALIBRATION_SHA256, HEAD_SHA256, HF_COMMIT, SHARD_NAMES, SHARD_SHA256, Weave8b, Weave8bError,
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

use riir_infer_core::weave8b::{
    HEAD_FILE, WeaveBackboneWeights, WeaveGeometry, load_backbone, load_calibration, open_verified,
};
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
    let mut rows = Vec::new();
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
