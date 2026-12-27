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
//! Leg (2) — per-pass state sets (`alloc_pass_states` / `select_pass`):
//!
//! 4. **Isolation** — two token streams interleaved chunk by chunk on two
//!    pass sets each reproduce their own single-stream `ingest` logits
//!    **bit-identically** (a pass switch is a handle swap, never a copy).
//! 5. **zero_state zeroes parked sets** — a parked pass reads fresh after it.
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
    let reference = fwd.chunk_logits().expect("chunk logits");
    assert!(
        reference.iter().all(|x| x.is_finite()),
        "reference not finite"
    );

    // (1) full range is bit-identical.
    fwd.zero_state();
    fwd.ingest_chunk_range(&tokens, 0, 0..n)
        .expect("full range");
    let full = fwd.chunk_logits().expect("chunk logits");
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
    let cut = fwd.chunk_logits().expect("chunk logits");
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

fn stream_logits(fwd: &mut Qwen38WgpuForward, chunks: &[&[u32]]) -> Vec<Vec<f32>> {
    fwd.zero_state();
    chunks
        .iter()
        .enumerate()
        .map(|(i, c)| {
            fwd.ingest(c, i * CHUNK).expect("ingest");
            fwd.chunk_logits().expect("chunk logits")
        })
        .collect()
}

fn bit_eq(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn i1260_pass_states_isolate() {
    let Some(model) = model_path() else { return };
    unsafe { std::env::set_var("RIIR_QWEN38_LMHEAD_Q6K", "0") };
    let mut fwd = Qwen38WgpuForward::new(&model, CTX, CHUNK).expect("load");
    let n = fwd.n_layers();
    let mk = |seed: u32| -> Vec<u32> {
        (0..CHUNK as u32)
            .map(|i| (i * 7919 + seed) % 30_000)
            .collect()
    };
    let (a0, a1, b0, b1) = (mk(13), mk(101), mk(577), mk(9001));
    let ref_a = stream_logits(&mut fwd, &[&a0, &a1]);
    let ref_b = stream_logits(&mut fwd, &[&b0, &b1]);
    assert!(!bit_eq(&ref_a[1], &ref_b[1]), "streams must differ");

    // Two pass sets over EVERY layer (the strongest isolation read — the
    // looped lane uses the core range only).
    fwd.alloc_pass_states(2, 0..n).expect("alloc");
    assert_eq!(fwd.pass_count(), 2);
    fwd.zero_state();
    let mut got_a = Vec::new();
    let mut got_b = Vec::new();
    for (i, (a, b)) in [(&a0, &b0), (&a1, &b1)].into_iter().enumerate() {
        fwd.select_pass(0).expect("pass 0");
        fwd.ingest_chunk_range(a, i * CHUNK, 0..n).expect("a");
        got_a.push(fwd.chunk_logits().expect("chunk logits"));
        fwd.select_pass(1).expect("pass 1");
        fwd.ingest_chunk_range(b, i * CHUNK, 0..n).expect("b");
        got_b.push(fwd.chunk_logits().expect("chunk logits"));
    }
    for i in 0..2 {
        assert!(bit_eq(&got_a[i], &ref_a[i]), "stream A chunk {i} leaked");
        assert!(bit_eq(&got_b[i], &ref_b[i]), "stream B chunk {i} leaked");
    }

    // (5) zero_state re-zeroes the parked pass (pass 0 is parked here).
    fwd.zero_state();
    fwd.select_pass(0).expect("pass 0");
    fwd.ingest_chunk_range(&a0, 0, 0..n).expect("fresh a0");
    assert!(
        bit_eq(&fwd.chunk_logits().expect("chunk logits"), &ref_a[0]),
        "parked set survived zero_state"
    );

    // Refusals + drop back to the stock single set.
    assert!(fwd.select_pass(2).is_err());
    assert!(fwd.alloc_pass_states(0, 0..n).is_err());
    assert!(fwd.alloc_pass_states(2, 3..3).is_err());
    fwd.alloc_pass_states(1, 0..n).expect("drop");
    assert_eq!(fwd.pass_count(), 1);
}
