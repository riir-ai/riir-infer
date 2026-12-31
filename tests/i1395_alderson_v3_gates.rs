//! Issue 1395 gates — the hermetic Alderson v3 battery (no bundle needed):
//! the ONNX weight reader over hand-built protobuf, release dispatch and its
//! refusals, and the v3 encoder's structural invariants on synthetic weights.
//! Numeric parity with ONNX Runtime is `alderson-cell --parity` over
//! `tests/fixtures/alderson_v3_g1_fixture.bin`.

use std::path::PathBuf;

use riir_infer_core::alderson::encoder_v3::{BlockV3, EncoderV3Scratch, EncoderV3Weights};
use riir_infer_core::alderson::onnx_weights::{OnnxWeights, WeightSource};
use riir_infer_core::alderson::{
    AldersonConfig, AldersonModel, EncoderInput, RELEASES, ROT_FREQ, Release,
};

// --- protobuf builders -----------------------------------------------------

fn varint(mut v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
    out
}

fn num(field: u64, v: u64) -> Vec<u8> {
    [varint(field << 3), varint(v)].concat()
}

fn bytes(field: u64, b: &[u8]) -> Vec<u8> {
    [varint(field << 3 | 2), varint(b.len() as u64), b.to_vec()].concat()
}

fn tensor(name: &str, dtype: u64, dims: &[u64], raw: &[u8]) -> Vec<u8> {
    let mut t: Vec<u8> = dims.iter().flat_map(|&d| num(1, d)).collect();
    t.extend(num(2, dtype));
    t.extend(bytes(8, name.as_bytes()));
    t.extend(bytes(9, raw));
    t
}

fn model(tensors: &[Vec<u8>]) -> Vec<u8> {
    let graph: Vec<u8> = tensors.iter().flat_map(|t| bytes(5, t)).collect();
    // ir_version first, as real files have it
    [num(1, 8), bytes(7, &graph)].concat()
}

fn le(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// The error text of a load that must be refused.
fn refusal<T>(r: anyhow::Result<T>) -> String {
    match r {
        Ok(_) => panic!("must refuse"),
        Err(e) => format!("{e:#}"),
    }
}

#[test]
fn onnx_reader_reads_f32_and_f16_with_either_dims_encoding() {
    let packed = {
        let mut t = bytes(1, &[varint(1), varint(3)].concat());
        t.extend(num(2, 10));
        t.extend(bytes(8, b"half"));
        t.extend(bytes(9, &[0x00, 0x3c, 0x00, 0xc0, 0x00, 0x38])); // 1, -2, 0.5
        t
    };
    let w = OnnxWeights::parse(model(&[
        tensor("full", 1, &[2, 2], &le(&[1.0, 2.0, 3.0, 4.5])),
        packed,
        tensor("axes", 7, &[1], &[0; 8]),
    ]))
    .expect("parse");
    assert_eq!(w.shape("full"), Some(&[2usize, 2][..]));
    assert_eq!(w.tensor_f32("full").unwrap(), [1.0, 2.0, 3.0, 4.5]);
    assert_eq!(w.shape("half"), Some(&[1usize, 3][..]));
    assert_eq!(w.tensor_f32("half").unwrap(), [1.0, -2.0, 0.5]);
    let mut names: Vec<_> = w.float_names().collect();
    names.sort_unstable();
    assert_eq!(names, ["full", "half"], "integer plumbing is not a weight");
    assert!(refusal(w.tensor_f32("axes")).contains("not f32/f16"));
    assert!(refusal(w.tensor_f32("nope")).contains("missing"));
}

#[test]
fn onnx_reader_refuses_malformed_input() {
    let good = tensor("w", 1, &[2], &le(&[1.0, 2.0]));
    let whole = model(std::slice::from_ref(&good));
    // No prefix may panic, and none may be mistaken for the whole file.
    for cut in 0..whole.len() {
        let read = OnnxWeights::parse(whole[..cut].to_vec()).and_then(|w| w.tensor_f32("w"));
        assert!(read.is_err(), "a {cut}-byte prefix was accepted");
    }
    let dup = refusal(OnnxWeights::parse(model(&[good.clone(), good.clone()])));
    assert!(dup.contains("appears twice"), "{dup}");
    let short = OnnxWeights::parse(model(&[tensor("w", 1, &[3], &le(&[1.0, 2.0]))])).unwrap();
    assert!(refusal(short.tensor_f32("w")).contains("8 raw bytes for 3 elements"));
    // -1 as int64
    let neg = refusal(OnnxWeights::parse(model(&[tensor(
        "w",
        1,
        &[u64::MAX],
        &[],
    )])));
    assert!(neg.contains("out of range"), "{neg}");
    let external = [good, num(14, 1)].concat();
    let ext = refusal(OnnxWeights::parse(model(&[external])));
    assert!(ext.contains("externally"), "{ext}");
    // a length prefix far past the end of the file
    let huge = [varint(7 << 3 | 2), varint(u64::MAX)].concat();
    assert!(refusal(OnnxWeights::parse(huge)).contains("overruns"));
}

// --- release dispatch ------------------------------------------------------

struct TempBundle(PathBuf);

impl TempBundle {
    fn new(tag: &str, schema: &str, version: &str, encoder_sha: &str, state_sha: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("i1395_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(dir.join("onnx")).expect("temp bundle");
        let manifest = serde_json::json!({
            "schema_version": schema, "version": version,
            "embed_dim": 256, "ctx_dim": 28, "num_heads": 4, "head_state_dim": 256,
            "state_bytes_fp16": 2048, "max_length": 256,
            "fixed_buckets": [32, 48, 64, 80, 96, 128, 192, 256],
            "default_threshold": 0.0, "inline_threshold": -0.063,
            "sha256": { "encoder.onnx": encoder_sha, "state_step.onnx": state_sha,
                        "tokenizer.json": "00" },
        });
        std::fs::write(dir.join("onnx/manifest.json"), manifest.to_string()).expect("manifest");
        for f in ["encoder.onnx", "state_step.onnx", "tokenizer.json"] {
            std::fs::write(dir.join("onnx").join(f), b"not the pinned bytes").expect("file");
        }
        Self(dir)
    }
}

impl Drop for TempBundle {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn v3() -> (&'static str, &'static str) {
    let pin = RELEASES
        .iter()
        .find(|p| p.release == Release::V3)
        .expect("v3 is listed");
    (pin.encoder_sha, pin.state_sha)
}

#[test]
fn unported_releases_are_refused_by_name() {
    let (enc, st) = v3();
    // 2.0.0 shares v3's schema string and v1's tensor shapes: only the
    // version tells it apart, and nothing here has verified it.
    for (tag, schema, version) in [
        ("v2", "alderson.v2", "2.0.0"),
        ("v301", "alderson.v2", "3.0.1"),
        ("cross", "alderson.v1", "3.0.0"),
        ("v9", "alderson.v9", "9.0.0"),
    ] {
        let b = TempBundle::new(tag, schema, version, enc, st);
        let e = refusal(AldersonConfig::from_bundle(&b.0));
        assert!(e.contains("not a ported release"), "{version}: {e}");
        assert!(e.contains(version), "the refusal names the version: {e}");
    }
}

#[test]
fn a_ported_version_over_another_graph_is_refused() {
    let (enc, st) = v3();
    let b = TempBundle::new("graph", "alderson.v2", "3.0.0", &"ab".repeat(32), st);
    let e = refusal(AldersonConfig::from_bundle(&b.0));
    assert!(e.contains("was ported from"), "{e}");
    // right manifest, wrong bytes on disk
    let b = TempBundle::new("bytes", "alderson.v2", "3.0.0", enc, st);
    let e = refusal(AldersonModel::load_bundle(&b.0));
    assert!(e.contains("drifted"), "{e}");
    let e = refusal(OnnxWeights::open_pinned(
        &b.0.join("onnx/encoder.onnx"),
        enc,
    ));
    assert!(e.contains("drifted"), "{e}");
}

#[test]
fn a_foreign_tensor_set_is_refused() {
    let w = OnnxWeights::parse(model(&[tensor("f1", 1, &[1], &le(&[1.0]))])).unwrap();
    assert!(refusal(EncoderV3Weights::load(&w)).contains("missing"));
}

// --- v3 encoder invariants -------------------------------------------------

/// Deterministic, irregular weights: a xorshift stream, so no two rows match.
fn synthetic() -> EncoderV3Weights {
    let mut state = 0x1395_1395u32;
    let mut v = |n: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state as f32 / u32::MAX as f32 - 0.5) * scale
            })
            .collect()
    };
    let mut block = |normed: bool| BlockV3 {
        attn_norm: normed.then(|| v(256, 2.0)),
        wqkv: v(256 * 768, 0.2),
        wo: v(256 * 256, 0.2),
        mlp_norm: v(256, 2.0),
        wi: v(256 * 768, 0.2),
        mlp_wo: v(384 * 256, 0.2),
    };
    let block0 = block(false);
    let upper = (0..3).map(|_| block(true)).collect();
    let angle = |f: fn(f32) -> f32| -> Vec<f32> {
        (0..2048)
            .flat_map(|p| ROT_FREQ.iter().map(move |w| f(p as f32 * w)))
            .collect()
    };
    EncoderV3Weights {
        tok_emb: v(64 * 256, 2.0),
        vocab: 64,
        rope_cos: angle(f32::cos),
        rope_sin: angle(f32::sin),
        block0,
        span_h: v(256, 0.5),
        span_h_b: 0.01,
        span_a: v(256, 0.5),
        max_mix: v(256, 1.0),
        upper,
        final_norm: v(256, 2.0),
        fuse: [0.2, 0.2, 0.6],
        attn_u: v(256 * 128, 0.2),
        attn_u_b: v(128, 0.1),
        attn_v: v(128, 0.5),
        attn_v_b: 0.02,
        pool_proj: v(768 * 256, 0.2),
        pool_proj_b: v(256, 0.1),
        norm_w: v(256, 2.0),
        norm_b: v(256, 0.1),
        binary_head: v(256, 0.5),
        binary_head_b: 0.03,
        delta0: v(256 * 64, 0.2),
        delta0_b: v(64, 0.1),
        delta2: v(64, 0.5),
        delta2_b: 0.04,
    }
}

fn event(len: usize, salt: usize) -> Vec<i64> {
    (0..len).map(|i| ((i * 7 + salt) % 63 + 1) as i64).collect()
}

fn run(w: &EncoderV3Weights, inputs: &[EncoderInput]) -> (Vec<f32>, Vec<f32>) {
    let out = w
        .forward(inputs, &mut EncoderV3Scratch::default())
        .expect("forward");
    assert!(out.event_emb.iter().all(|v| v.is_finite()));
    assert!(out.taxonomy_logits.is_empty(), "v3 has no taxonomy head");
    (out.event_emb, out.base_logit)
}

#[test]
fn padding_never_changes_an_output_bit() {
    let w = synthetic();
    for len in [1, 3, 4, 5, 30, 32] {
        let ids = event(len, 3);
        let want = run(&w, &[EncoderInput::bucketed(&ids, 32)]);
        for bucket in [48, 128, 256] {
            let mut inp = EncoderInput::bucketed(&ids, bucket);
            inp.ids[len..].fill(9); // masked ids must not leak either
            assert_eq!(run(&w, &[inp]), want, "len {len} bucket {bucket}");
        }
        // an unpadded length that is not a multiple of the span
        assert_eq!(run(&w, &[EncoderInput::bucketed(&ids, len)]), want);
    }
}

#[test]
fn a_batch_equals_its_events_and_scratch_carries_nothing_over() {
    let w = synthetic();
    let events: Vec<_> = [64, 2, 33, 17]
        .iter()
        .enumerate()
        .map(|(i, &n)| EncoderInput::bucketed(&event(n, i), 64))
        .collect();
    let mut sc = EncoderV3Scratch::default();
    let batch = w.forward(&events, &mut sc).expect("batch");
    for (i, ev) in events.iter().enumerate() {
        let (emb, base) = run(&w, std::slice::from_ref(ev));
        assert_eq!(batch.event_emb[i * 256..(i + 1) * 256], emb);
        assert_eq!(batch.base_logit[i], base[0]);
    }
    assert_ne!(batch.base_logit[0], batch.base_logit[2]);
}

#[test]
fn token_order_reaches_the_output() {
    // Order inside a span is visible only through block 0's rotary, and span
    // order only through the upper blocks' positions.
    let w = synthetic();
    let ids = event(16, 5);
    let base = run(&w, &[EncoderInput::bucketed(&ids, 32)]).1[0];
    let mut within = ids.clone();
    within.swap(0, 1);
    let mut across = ids.clone();
    across.rotate_left(4);
    for (what, ids) in [("within a span", within), ("across spans", across)] {
        let got = run(&w, &[EncoderInput::bucketed(&ids, 32)]).1[0];
        assert!((got - base).abs() > 1e-4, "{what}: {got} vs {base}");
    }
}

#[test]
fn an_all_masked_event_is_finite_and_bad_ids_are_refused() {
    let w = synthetic();
    let blank = |bucket| EncoderInput::bucketed(&[], bucket);
    assert_eq!(run(&w, &[blank(32)]), run(&w, &[blank(256)]));
    for bad in [-1, 64] {
        let e = refusal(w.forward(
            &[EncoderInput::bucketed(&[bad], 32)],
            &mut EncoderV3Scratch::default(),
        ));
        assert!(e.contains("out of vocab"), "{e}");
    }
}
