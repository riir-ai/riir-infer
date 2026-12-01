#![cfg(feature = "qwen38_wgpu")]
//! Issue 1260 T1 leg (1) — the layer-range seam on the qwen38 dense lane.
//!
//! The looped adapter runs the prelude, then the core layer range T times,
//! then the coda; between ranges the hidden rows pass through the entry /
//! mixer. This gate pins the seam before any looping rides it:
//!
//! 1. **Full range ≡ ingest, bit-identical** — `ingest_chunk_range(0..n)`
//!    IS the chunk pass `ingest` runs (one composition of the same three
//!    helpers), so the logits match to the bit.
//! 2. **A cut range agrees** — `0..k` → host hidden round-trip → `k..n`
//!    differs from the uncut pass only by the cross-layer residual+norm
//!    fusion that a cut deliberately does not carry: same argmax, logits
//!    within a relative 1e-3.
//! 3. **Refusals are loud** — wrong token count, empty/out-of-bounds range.
//!
//! Model = the Qwen3.5-0.8B Q8_0 screen fixture (env `QWEN35_08B_GGUF`,
//! else the sibling riir-train data path); missing model skips LOUD.

use riir_infer_gpu::qwen38_dense_cubecl::Qwen38WgpuForward;

const CTX: usize = 1024;
const CHUNK: usize = 256;

fn model_path() -> Option<std::path::PathBuf> {
    let here = env!("CARGO_MANIFEST_DIR");
    let p = std::env::var_os("QWEN35_08B_GGUF")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::PathBuf::from(format!(
                "{here}/../../../riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf"
            ))
        });
    if p.exists() {
        Some(p)
    } else {
        eprintln!(
            "[skip] model not found: {} (set QWEN35_08B_GGUF)",
            p.display()
        );
        None
    }
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

#[test]
fn i1260_layer_range_seam() {
    let Some(model) = model_path() else { return };
    // Tied-embeddings fixture: demote the Q6K lm_head arm (see i1208).
    unsafe { std::env::set_var("RIIR_QWEN38_LMHEAD_Q6K", "0") };
    let mut fwd = Qwen38WgpuForward::new(&model, CTX, CHUNK).expect("load");
    let n = fwd.n_layers();
    assert!(n >= 2, "need at least 2 layers, got {n}");
    let tokens: Vec<u32> = (0..CHUNK as u32)
        .map(|i| (i * 7919 + 13) % 30_000)
        .collect();

    // Reference: the stock ingest chunk pass.
    fwd.zero_state();
    fwd.ingest(&tokens, 0).expect("ingest");
    let reference = fwd.chunk_logits();
    assert!(
        reference.iter().all(|x| x.is_finite()),
        "reference not finite"
    );

    // (1) full range is bit-identical.
    fwd.zero_state();
    fwd.ingest_chunk_range(&tokens, 0, 0..n)
        .expect("full range");
    let full = fwd.chunk_logits();
    let mismatched = reference
        .iter()
        .zip(&full)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(mismatched, 0, "full range diverged from ingest");
    assert_eq!(fwd.pos(), CHUNK);

    // (2) a cut range with a host hidden round-trip agrees.
    let k = n / 2;
    fwd.zero_state();
    fwd.ingest_chunk_range(&tokens, 0, 0..k)
        .expect("prelude range");
    let hidden = fwd.chunk_hidden().expect("read hidden");
    assert!(hidden.iter().all(|x| x.is_finite()));
    fwd.set_chunk_hidden(&hidden).expect("write hidden");
    fwd.ingest_chunk_range(&tokens, 0, k..n)
        .expect("tail range");
    let cut = fwd.chunk_logits();
    let scale = reference.iter().fold(0f32, |m, x| m.max(x.abs())).max(1.0);
    let max_err = reference
        .iter()
        .zip(&cut)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    eprintln!("[i1260-range] n_layers={n} cut@{k} max|Δlogit|={max_err:.3e} scale={scale:.3}");
    assert!(
        max_err <= 1e-3 * scale,
        "cut range drift {max_err} > 1e-3·{scale}"
    );
    assert_eq!(
        argmax(&cut),
        argmax(&reference),
        "cut range moved the argmax"
    );

    // (3) refusals.
    assert!(
        fwd.ingest_chunk_range(&tokens[..CHUNK - 1], 0, 0..n)
            .is_err()
    );
    assert!(fwd.ingest_chunk_range(&tokens, 0, k..k).is_err());
    assert!(fwd.ingest_chunk_range(&tokens, 0, 0..n + 1).is_err());
    assert!(fwd.ingest_chunk_range(&tokens, CTX, 0..n).is_err());
    assert!(fwd.set_chunk_hidden(&hidden[1..]).is_err());
}
