//! i1361 — the mixture-capture core's gates (Issue 1361 T1 Stage A;
//! katgpt-rs Research 722). The capture is the mint's training-fuel
//! writer: these gates pin the payload layout, the branch-0 scalar
//! extraction (target logit + ascending-index f64 logsumexp), the
//! k-pin manifest law, the digest ledger, and the torn-payload
//! refusal — all over deterministic synthetic weights (the forward.rs
//! fixture's geometry at reduced dims; never an unseeded draw).
//!
//! - `target_logit_and_lse`: known-answer + fold-order stability + the
//!   assert-loud out-of-vocab target;
//! - `capture_slice`: payload layout (header + seam + pairs), digest
//!   stability run-to-run, the k-pin carry, the k=1 degenerate;
//! - `capture_stream`: slice geometry, manifest integrity (gguf bind,
//!   stream bind, corpus bind), and the torn-payload refusal.

use riir_infer_core::dory::mixture_capture::{
    capture_slice, capture_stream, target_logit_and_lse, verify_slice_payload,
    CAPTURE_FORMAT_VERSION,
};
use riir_infer_core::dory::{
    DoryBlockKind, DoryBlockWeights, DoryDims, DoryForward, DoryKvCache, DoryLoopMeta, DoryWeights,
};

const VOCAB: usize = 13;
const N_EMBD: usize = 16;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HEAD_DIM: usize = 4;
const MLP: usize = 8;
const N_BLOCKS: usize = 6;
const SEQ: usize = 5;

struct Lcg(u64);
impl Lcg {
    fn next_f32(&mut self, mag: f32) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (self.0 >> 11) as f64 / (1u64 << 53) as f64;
        ((u * 2.0 - 1.0) as f32) * mag
    }
}

fn rand_vec(rng: &mut Lcg, n: usize, mag: f32) -> Vec<f32> {
    (0..n).map(|_| rng.next_f32(mag)).collect()
}

fn synth_block(rng: &mut Lcg, kind: DoryBlockKind, rope_primary: bool) -> DoryBlockWeights {
    DoryBlockWeights {
        kind,
        residual_alpha: (0..N_EMBD)
            .map(|_| 0.05 + 0.30 * rng.next_f32(1.0).abs())
            .collect(),
        attn_q: rand_vec(rng, N_HEAD * HEAD_DIM * N_EMBD, 0.3),
        attn_k: rand_vec(rng, N_KV * HEAD_DIM * N_EMBD, 0.3),
        attn_v: rand_vec(rng, N_KV * HEAD_DIM * N_EMBD, 0.3),
        attn_output: rand_vec(rng, N_EMBD * N_HEAD * HEAD_DIM, 0.3),
        attn_gate: rand_vec(rng, N_HEAD * HEAD_DIM * N_EMBD, 0.3),
        attn_gate_scale: rand_vec(rng, N_HEAD * HEAD_DIM, 0.6),
        attn_qk_scale: rand_vec(rng, N_HEAD * HEAD_DIM, 0.6),
        ffn_gate: rand_vec(rng, MLP * N_EMBD, 0.3),
        ffn_up: rand_vec(rng, MLP * N_EMBD, 0.3),
        ffn_down: rand_vec(rng, N_EMBD * MLP, 0.3),
        ffn_gate_scale: rand_vec(rng, MLP, 0.6),
        ffn_up_scale: rand_vec(rng, MLP, 0.6),
        rope_primary,
        rope_profile: if rope_primary { 2 } else { 1 },
    }
}

fn synth_weights(seed: u64) -> DoryWeights {
    let mut rng = Lcg(seed);
    let blocks = vec![
        synth_block(&mut rng, DoryBlockKind::Attn, true),
        synth_block(&mut rng, DoryBlockKind::Ffn, false),
        synth_block(&mut rng, DoryBlockKind::Attn, false),
        synth_block(&mut rng, DoryBlockKind::Ffn, false),
        synth_block(&mut rng, DoryBlockKind::Attn, false),
        synth_block(&mut rng, DoryBlockKind::Ffn, false),
    ];
    DoryWeights {
        meta: DoryLoopMeta {
            num_loops: 2,
            input_layers: 2,
            recurrent_layers: 2,
            output_layers: 2,
            kv_cache_mode: "per_loop".into(),
        },
        wte: rand_vec(&mut rng, VOCAB * N_EMBD, 0.5),
        lm_head: rand_vec(&mut rng, VOCAB * N_EMBD, 0.5),
        output_scale: (0..VOCAB)
            .map(|_| 0.5 + 0.5 * rng.next_f32(1.0).abs())
            .collect(),
        blocks,
        sliding_window: 8,
        rope_freq_base: 1e4,
        rope_freq_base_2: 1e2,
        dims: DoryDims {
            vocab: VOCAB,
            n_embd: N_EMBD,
            n_head: N_HEAD,
            n_kv_head: N_KV,
            head_dim: HEAD_DIM,
            mlp_hidden: MLP,
            n_blocks: N_BLOCKS,
            sliding_window: 8,
            norm_eps: 1e-6,
        },
    }
}

fn tokens() -> Vec<u32> {
    (0..SEQ as u32).map(|i| (i * 3) % VOCAB as u32).collect()
}

#[test]
fn target_logit_and_lse_known_answer_and_stability() {
    // Hand case: [1.0, 2.0, 3.0], target 1 -> logit 2.0,
    // lse = ln(e^1 + e^2 + e^3) = 3.407605... (hand-checked to 1e-12).
    let (logit, lse) = target_logit_and_lse(&[1.0f32, 2.0, 3.0], 1);
    assert_eq!(logit, 2.0);
    let want = (1f64.exp() + 2f64.exp() + 3f64.exp()).ln();
    assert!((lse - want).abs() < 1e-12, "lse {lse} vs {want}");

    // Fold-order stability: the same row read twice gives identical
    // bits (deterministic, no platform drift in the f64 fold).
    let row: Vec<f32> = (0..1024)
        .map(|i| ((i * 37) % 101) as f32 / 8.0 - 6.0)
        .collect();
    let (l1, s1) = target_logit_and_lse(&row, 777);
    let (l2, s2) = target_logit_and_lse(&row, 777);
    assert_eq!(l1.to_bits(), l2.to_bits());
    assert_eq!(s1.to_bits(), s2.to_bits());

    // Out-of-vocab target refuses loud.
    let result = std::panic::catch_unwind(|| target_logit_and_lse(&row, 5000));
    assert!(result.is_err(), "oov target must refuse");
}

#[test]
fn capture_slice_layout_digest_stability_and_k_pin() {
    let w = synth_weights(11);
    let f = DoryForward::new(&w);
    let toks = tokens();
    let k = 2usize;

    let (row, payload) = capture_slice(&f, &w, k, 0, 0, &toks).expect("capture");
    // Layout: header(8) + seam(t*n_embd*4) + pairs(positions*8).
    let seam_bytes = SEQ * N_EMBD * 4;
    let pair_bytes = (SEQ - 1) * 8;
    assert_eq!(payload.len(), 8 + seam_bytes + pair_bytes, "payload layout");
    assert_eq!(row.positions, SEQ - 1, "last position dropped");
    assert_eq!(row.k_pin, k, "k-pin carried");
    assert_eq!(row.slice, 0);
    assert_eq!(row.token_offset, 0);
    assert!(row.seam_rms_mean > 0.0, "seam RMS is positive");
    assert!(row.seam_rms_max >= row.seam_rms_mean);
    assert!(row.lse_mean.is_finite());

    // Digest stability: the identical call reproduces the identical
    // payload bytes + digest (determinism).
    let (row2, payload2) = capture_slice(&f, &w, k, 0, 0, &toks).expect("recapture");
    assert_eq!(row.payload_blake3, row2.payload_blake3);
    assert_eq!(payload, payload2);

    // Header words: format version + k_pin (LE).
    assert_eq!(&payload[0..4], &CAPTURE_FORMAT_VERSION.to_le_bytes());
    assert_eq!(&payload[4..8], &(k as u32).to_le_bytes());

    // A different k_pin changes the payload (the header word at least;
    // the seam values differ too - seam states are k-dependent).
    let (row_k1, payload_k1) = capture_slice(&f, &w, 1, 0, 0, &toks).expect("capture k1");
    assert_eq!(row_k1.k_pin, 1);
    assert_ne!(payload, payload_k1, "k-dependence must move the payload");
    // The k=1 degenerate: one pass IS the final pass; the seam still
    // exists and the row stands.
    assert_eq!(row_k1.positions, SEQ - 1);
}

#[test]
fn capture_stream_geometry_manifest_and_torn_refusal() {
    let w = synth_weights(23);
    let f = DoryForward::new(&w);
    // 2 full slices of SEQ tokens + a dropped remainder (< slice_len).
    let stream: Vec<u32> = (0..(2 * SEQ + 3) as u32)
        .map(|i| (i * 5) % VOCAB as u32)
        .collect();
    let out = std::env::temp_dir().join(format!("i1361_capture_gates_{}", std::process::id()));
    let manifest = capture_stream(
        &f,
        &w,
        2,
        &stream,
        SEQ,
        Some(4),
        &out,
        12345,
        "gguf_digest".into(),
        VOCAB,
        "corpus_digest".into(),
        |_row| {},
    )
    .expect("capture_stream");

    // Geometry: floor(stream/slice_len) slices, capped at max.
    assert_eq!(manifest.slices.len(), 2, "two full slices");
    assert_eq!(manifest.k_pin, 2, "k-pin law");
    assert_eq!(manifest.gguf_len, 12345);
    assert_eq!(manifest.gguf_blake3, "gguf_digest");
    assert_eq!(manifest.vocab_size, VOCAB);
    assert_eq!(manifest.n_embd, N_EMBD);
    assert_eq!(manifest.stream_len, stream.len());
    assert_eq!(manifest.slice_len, SEQ);
    assert_eq!(manifest.corpus_bytes_blake3, "corpus_digest");
    assert_eq!(manifest.format_version, CAPTURE_FORMAT_VERSION);
    // Token offsets ascending, non-overlapping.
    for (i, s) in manifest.slices.iter().enumerate() {
        assert_eq!(s.slice, i);
        assert_eq!(s.token_offset, i * SEQ);
    }

    // Digest ledger: every slice verifies against its manifest row.
    for s in &manifest.slices {
        let p = out.join(format!("slice_{:06}.bin", s.slice));
        verify_slice_payload(&p, s).expect("verify");
    }

    // Torn-payload refusal: corrupt one byte and the verify refuses.
    let victim = out.join(format!("slice_{:06}.bin", manifest.slices[0].slice));
    let mut bytes = std::fs::read(&victim).expect("read");
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0xFF;
    std::fs::write(&victim, &bytes).expect("write");
    let err = verify_slice_payload(&victim, &manifest.slices[0]).expect_err("must refuse");
    assert!(
        err.contains("digest mismatch"),
        "refusal names the cause: {err}"
    );

    std::fs::remove_dir_all(&out).ok();
}
