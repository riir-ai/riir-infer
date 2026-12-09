//! Issue 1318 — the `rope_freqs.weight` GGUF loader arm.
//!
//! The llama + qwen2 GGUF loaders read the optional `rope_freqs.weight`
//! tensor (llama3 rope-scaling factors) into
//! `LlamaTransformerWeights::rope_freq_weights`; absence stays `None` and is
//! byte-identical to the pre-field behavior. The consumer is
//! `LlamaTransformerWeights::build_rope_freq_table` — the ONE RoPE-table
//! constructor — so the loader arm is what makes a rope-scaled checkpoint
//! (llama-3.2-3B class) run its trained frequencies instead of silently
//! running plain RoPE.
//!
//! Gates:
//! 1. a llama GGUF WITH `rope_freqs.weight` loads `Some(w)` and
//!    `build_rope_freq_table` returns the WEIGHTED table (freq[i] =
//!    theta^(-2i/hd) / w[i] — llama.cpp's ROPE `theta/ff` divisor
//!    semantics, verified against the real llama-3.2-1B tensor:
//!    every stored value is the divisor that reproduces the HF
//!    llama3-scaled `inv_freq`) — the loader arm end to end;
//! 2. a llama GGUF WITHOUT the tensor loads `None` and the table is
//!    bit-identical to `RopeFreqTable::new` (the incumbent never moves);
//! 3. all-ones factors build a table bit-identical to plain (the loader's
//!    `new_weighted` contract, pinned at the wire level);
//! 4. a WRONG-LENGTH tensor is caught loud at first use
//!    (`new_weighted`'s assert names both counts) — the fixture arm never
//!    silently truncates;
//! 5. the qwen2 loader shares the arm (a qwen2 GGUF with the tensor loads
//!    `Some`).
//!
//! Run: `cargo test --test i1318_rope_freqs_loader_arm --release`

#[path = "common/synth_bonsai2.rs"]
mod synth;

use riir_infer_core::gguf_loader::{GgmlType, load_llama_weights_gguf, load_qwen2_weights_gguf};
use synth::{TensorSpec, Val, build_gguf, write_tmp};

/// F16 wire payload from f32 values (truncating conversion — exact for the
/// fixture's dyadic constants; the loader's `half::f16::from_bits` reads
/// these back).
fn f16_payload(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for v in values {
        out.extend_from_slice(&half::f16::from_f32(*v).to_bits().to_le_bytes());
    }
    out
}

/// Tiny llama fixture dims (the config reader's minimums + tied embeddings).
const EMBD: u64 = 64;
const HEADS: u64 = 4;
const HEAD_DIM: u64 = 16;
const FFN: u64 = 64;
const LAYERS: u64 = 1;
const VOCAB: u64 = 32;
const HALF: u64 = HEAD_DIM / 2;

fn llama_metadata() -> Vec<(String, Val)> {
    vec![
        ("general.architecture".into(), Val::Str("llama".into())),
        ("general.name".into(), Val::Str("synth-i1318".into())),
        ("llama.context_length".into(), Val::U64(512)),
        ("llama.embedding_length".into(), Val::U64(EMBD)),
        ("llama.block_count".into(), Val::U64(LAYERS)),
        ("llama.feed_forward_length".into(), Val::U64(FFN)),
        ("llama.attention.head_count".into(), Val::U64(HEADS)),
        ("llama.attention.head_count_kv".into(), Val::U64(HEADS)),
        ("llama.attention.key_length".into(), Val::U64(HEAD_DIM)),
        (
            "llama.attention.layer_norm_rms_epsilon".into(),
            Val::F64(1e-5),
        ),
        ("llama.rope.freq_base".into(), Val::F64(10000.0)),
    ]
}

/// One layer + the globals; every matrix F16 (the loaders dequant F16/F32
/// alike). ne is ggml order — innermost first: [in, out].
fn llama_tensors(rope_factors: Option<&[f32]>) -> Vec<TensorSpec> {
    let mut t: Vec<TensorSpec> = Vec::new();
    let push_f16 = |t: &mut Vec<TensorSpec>, name: &str, rows: u64, cols: u64| {
        let n = (rows * cols) as usize;
        t.push(TensorSpec {
            name: name.into(),
            ne: vec![cols, rows],
            ggml_type: GgmlType::F16.id(),
            data: f16_payload(&vec![0.01f32; n]),
        });
    };
    t.push(TensorSpec {
        name: "token_embd.weight".into(),
        ne: vec![EMBD, VOCAB],
        ggml_type: GgmlType::F16.id(),
        data: f16_payload(&vec![0.01f32; (EMBD * VOCAB) as usize]),
    });
    // tied embeddings: no output.weight — the loader falls back to token_embd
    push_f16(&mut t, "output_norm.weight", EMBD, 1);
    push_f16(&mut t, "blk.0.attn_norm.weight", EMBD, 1);
    push_f16(&mut t, "blk.0.ffn_norm.weight", EMBD, 1);
    push_f16(&mut t, "blk.0.attn_q.weight", EMBD, EMBD);
    push_f16(&mut t, "blk.0.attn_k.weight", EMBD, EMBD);
    push_f16(&mut t, "blk.0.attn_v.weight", EMBD, EMBD);
    push_f16(&mut t, "blk.0.attn_output.weight", EMBD, EMBD);
    push_f16(&mut t, "blk.0.ffn_gate.weight", EMBD, FFN);
    push_f16(&mut t, "blk.0.ffn_up.weight", EMBD, FFN);
    push_f16(&mut t, "blk.0.ffn_down.weight", FFN, EMBD);
    if let Some(w) = rope_factors {
        t.push(TensorSpec {
            name: "rope_freqs.weight".into(),
            ne: vec![HALF, 1],
            ggml_type: GgmlType::F32.id(),
            data: synth::f32_payload(w),
        });
    }
    t
}

fn plain_table_bits(config: &riir_infer_core::types::Config) -> Vec<u32> {
    riir_infer_core::rope::RopeFreqTable::new(config.rope_theta, config.head_dim)
        .as_slice()
        .iter()
        .map(|f| f.to_bits())
        .collect()
}

/// Gate 1 + 3: the tensor loads `Some`, the table routes through the
/// weighted constructor, and all-ones factors are bit-identical to plain.
#[test]
fn arm_loads_some_and_routes_the_weighted_table() {
    // distinct non-unity factors: 0.5, 1.5, ... so the weighted table differs
    let factors: Vec<f32> = (0..HALF as usize).map(|i| 0.5 + 0.1 * i as f32).collect();
    let bytes = build_gguf(&llama_metadata(), &llama_tensors(Some(&factors)));
    let path = write_tmp("i1318_rope_arm_armed", &bytes);
    let (config, weights) = load_llama_weights_gguf(&path).expect("armed fixture loads");
    let w = weights
        .rope_freq_weights
        .as_ref()
        .expect("rope_freqs.weight must load Some");
    assert_eq!(w.len(), HALF as usize);
    for (i, f) in w.iter().enumerate() {
        assert_eq!(f.to_bits(), factors[i].to_bits());
    }

    let table = weights.build_rope_freq_table(&config);
    let plain_bits = plain_table_bits(&config);
    let got = table.as_slice();
    assert_eq!(got.len(), plain_bits.len());
    // The production form is `base / w` where base = 1/theta^(2i/hd)
    // (`new`'s reciprocal form, then the divide — `new_weighted`'s exact
    // op order; the checkpoint's `rope_freqs.weight` is a DIVISOR in
    // llama.cpp's ROPE `theta/ff` semantics — the real llama-3.2-1B
    // tensor's 32 values reproduce the HF llama3-scaled inv_freq under
    // `theta/ff`, Issue 1318). Recompute the base the same way, never via
    // powf(theta, -x) (a differently-rounded libm path breaks bit-equality).
    let theta = config.rope_theta;
    let hd = config.head_dim as f32;
    let mut weighted_differs = 0usize;
    for (pair, f) in got.iter().enumerate() {
        let base = 1.0f32 / theta.powf(2.0 * pair as f32 / hd);
        let expected = (base / factors[pair]).to_bits();
        if f.to_bits() != plain_bits[pair] {
            weighted_differs += 1;
        }
        assert_eq!(
            f.to_bits(),
            expected,
            "table entry {pair}: weighted freq must be base/w"
        );
    }
    // The weighted table must differ from plain SOMEWHERE (factors ≠ 1).
    assert!(
        weighted_differs > 0,
        "non-unity factors must move the table"
    );

    // Gate 3: all-ones → bit-identical to plain.
    let ones = vec![1.0f32; HALF as usize];
    let bytes = build_gguf(&llama_metadata(), &llama_tensors(Some(&ones)));
    let path = write_tmp("i1318_rope_arm_ones", &bytes);
    let (config, weights) = load_llama_weights_gguf(&path).expect("ones fixture loads");
    let table = weights.build_rope_freq_table(&config);
    let got_bits: Vec<u32> = table.as_slice().iter().map(|f| f.to_bits()).collect();
    assert_eq!(got_bits, plain_table_bits(&config), "all-ones == plain");
}

/// Gate 2: without the tensor the loader is `None` and the table is the
/// plain one — the incumbent never moves.
#[test]
fn absent_tensor_stays_none_and_plain() {
    let bytes = build_gguf(&llama_metadata(), &llama_tensors(None));
    let path = write_tmp("i1318_rope_arm_absent", &bytes);
    let (config, weights) = load_llama_weights_gguf(&path).expect("absent fixture loads");
    assert!(weights.rope_freq_weights.is_none());
    let table = weights.build_rope_freq_table(&config);
    let got_bits: Vec<u32> = table.as_slice().iter().map(|f| f.to_bits()).collect();
    assert_eq!(got_bits, plain_table_bits(&config));
}

/// Gate 4: a wrong-length tensor must refuse loud at first table build —
/// never silently truncate. The GGUF reader itself refuses a short F32
/// tensor at LOAD (the slice is out of bounds — the data section carries
/// head_dim/2 f32 words); the `new_weighted` assert is the second wall for
/// a malformed-but-in-bounds file. This fixture arms the load-time wall.
#[test]
#[should_panic(expected = "data out of bounds")]
fn wrong_length_refuses_loud_at_table_build() {
    let short = vec![0.5f32; (HALF / 2) as usize];
    let bytes = build_gguf(&llama_metadata(), &llama_tensors(Some(&short)));
    let path = write_tmp("i1318_rope_arm_short", &bytes);
    let (_config, weights) = load_llama_weights_gguf(&path)
        .expect("short tensor must refuse at LOAD, not silently truncate");
    let _ = weights.rope_freq_weights;
}

/// Gate 5: the qwen2 loader shares the arm.
#[test]
fn qwen2_loader_shares_the_arm() {
    let md: Vec<(String, Val)> = vec![
        ("general.architecture".into(), Val::Str("qwen2".into())),
        ("general.name".into(), Val::Str("synth-i1318-qwen2".into())),
        ("qwen2.context_length".into(), Val::U64(512)),
        ("qwen2.embedding_length".into(), Val::U64(EMBD)),
        ("qwen2.block_count".into(), Val::U64(LAYERS)),
        ("qwen2.feed_forward_length".into(), Val::U64(FFN)),
        ("qwen2.attention.head_count".into(), Val::U64(HEADS)),
        ("qwen2.attention.head_count_kv".into(), Val::U64(HEADS)),
        ("qwen2.attention.key_length".into(), Val::U64(HEAD_DIM)),
        (
            "qwen2.attention.layer_norm_rms_epsilon".into(),
            Val::F64(1e-5),
        ),
        ("qwen2.rope.freq_base".into(), Val::F64(10000.0)),
    ];
    let factors: Vec<f32> = vec![0.75f32; HALF as usize];
    let mut tensors = llama_tensors(Some(&factors));
    // qwen2 reads output.weight directly (no tie fallback) — add it.
    tensors.insert(
        1,
        TensorSpec {
            name: "output.weight".into(),
            ne: vec![EMBD, VOCAB],
            ggml_type: GgmlType::F16.id(),
            data: f16_payload(&vec![0.01f32; (EMBD * VOCAB) as usize]),
        },
    );
    let bytes = build_gguf(&md, &tensors);
    let path = write_tmp("i1318_rope_arm_qwen2", &bytes);
    let (_config, weights) = load_qwen2_weights_gguf(&path).expect("qwen2 fixture loads");
    let w = weights
        .rope_freq_weights
        .as_ref()
        .expect("qwen2 rope_freqs.weight must load Some");
    assert_eq!(w.len(), HALF as usize);
    assert_eq!(w[0].to_bits(), 0.75f32.to_bits());
}
