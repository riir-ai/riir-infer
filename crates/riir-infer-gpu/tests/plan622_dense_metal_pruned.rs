#![cfg(feature = "tokengate_dense_metal")]
//! Plan 622 T5.2 / T5.3 / T5.5 (dense-Metal half) — the pruned prefill +
//! decode fold on the qwen38 dense Metal lane, gated against the stock
//! forward and the CPU reference (`prefill_qwen_deltanet_pruned_into` +
//! `forward_qwen_deltanet_pruned`).
//!
//! 1. **K = full identity** — every token kept ⇒ prefill logits AND the
//!    decode-fold logits are BIT-identical to the stock forward cut at `L`
//!    (the same range composition; the decode body carries no cross-layer
//!    fusion, so the fold is bit-identical to stock `forward_token` too).
//!    Against the UNCUT `ingest` the documented fusion residual is reported
//!    and bounded (same argmax, ≤ 1e-3 relative — the Issue 1260 law).
//! 2. **Run-twice determinism** — a K < full prefill + fold reproduces to
//!    the bit.
//! 3. **CPU parity, calibrated** — at K < full the Metal-vs-CPU logit error
//!    stays within the SAME pair's K = full error (the device's own
//!    f16/fusion budget, measured, not guessed) × 2 + 1e-3·scale, at the
//!    prefill and every fold step; kept sets identical; argmax agrees.
//!    Movement: the pruned logits differ from the K = full logits.
//!
//! Two prune placements: `L` = a GDN mixer and `L` = an attention mixer
//! (the placement rule — the gate may sit at either). The prompt is two
//! chunks + a ragged tail, so both the chunk pass and the decode-body rows
//! ride each phase.
//!
//! Model = the Qwen3.5-0.8B Q8_0 screen fixture (env `QWEN35_08B_GGUF`, else
//! the sibling riir-train data path); a missing model skips LOUD.

use riir_infer_core::deltanet::effective_rotary_dim;
use riir_infer_core::deltanet::forward::{
    HybridCache, HybridForwardScratch, PrefillContext, PrunedPrefillPlan,
    forward_qwen_deltanet_pruned, prefill_qwen_deltanet_pruned_into,
};
use riir_infer_core::gguf_loader::load_qwen_deltanet_weights_gguf;
use riir_infer_core::rope::RopeFreqTable;
use riir_infer_core::tokengate::PrunedDecodeLayout;
use riir_infer_core::types::DeltaNetLayerType;
use riir_infer_gpu::qwen38_dense_cubecl::Qwen38WgpuForward;
use riir_infer_gpu::qwen38_dense_pruned::{decode_pruned_step, prefill_pruned};

const CTX: usize = 1024;
const CHUNK: usize = 256;
const T: usize = 2 * CHUNK + 37;
const N_SINK: usize = 4;
const STEPS: usize = 4;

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

fn prompt(t: usize) -> Vec<u32> {
    (0..t as u32).map(|i| (i * 7919 + 13) % 30_000).collect()
}

/// Hidden-independent deterministic scores — both devices select the SAME
/// kept set, so parity isolates the compute (never a selection flip).
fn fixed_scores(scores: &mut [f32]) {
    for (i, s) in scores.iter_mut().enumerate() {
        *s = ((i as u64).wrapping_mul(2_654_435_761) % 1000) as f32;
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

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()))
}

fn scale(v: &[f32]) -> f32 {
    v.iter().fold(0f32, |m, x| m.max(x.abs())).max(1.0)
}

fn bits_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Metal pruned prefill + `STEPS` fold steps on fixed decode tokens.
fn metal_run(
    fwd: &mut Qwen38WgpuForward,
    tokens: &[u32],
    l: usize,
    keep_prunable: usize,
    decode_tokens: &[u32],
) -> (Vec<usize>, Vec<Vec<f32>>) {
    fwd.zero_state();
    let mut plan = PrunedPrefillPlan::new(l, N_SINK, keep_prunable);
    let mut scorer = |_h: &[f32], s: &mut [f32]| fixed_scores(s);
    let (logits, mut clock) = prefill_pruned(fwd, tokens, &mut plan, &mut scorer).expect("prefill");
    let mut out = vec![logits];
    for &tok in decode_tokens {
        out.push(decode_pruned_step(fwd, &mut clock, tok).expect("decode step"));
    }
    (plan.kept, out)
}

/// The stock forward CUT at `l` (per chunk: 0..=l, hidden round-trip,
/// l+1..n; ragged rows and decode through the decode body).
fn stock_cut_run(
    fwd: &mut Qwen38WgpuForward,
    tokens: &[u32],
    l: usize,
    decode_tokens: &[u32],
) -> Vec<Vec<f32>> {
    let n = fwd.n_layers();
    let chunk = fwd.chunk_tokens();
    fwd.zero_state();
    let mut p = 0usize;
    let mut last = Vec::new();
    while tokens.len() - p >= chunk {
        fwd.ingest_chunk_range(&tokens[p..p + chunk], p, 0..l + 1)
            .unwrap();
        let h = fwd.chunk_hidden().unwrap();
        fwd.set_chunk_hidden(&h).unwrap();
        fwd.ingest_chunk_range(&tokens[p..p + chunk], p, l + 1..n)
            .unwrap();
        last = fwd.chunk_logits().expect("chunk logits");
        p += chunk;
    }
    for (i, &tok) in tokens[p..].iter().enumerate() {
        fwd.forward_token_range(tok, p + i, 0..n).unwrap();
        last = fwd.token_logits().expect("token logits");
    }
    let mut out = vec![last];
    for (s, &tok) in decode_tokens.iter().enumerate() {
        fwd.forward_token_range(tok, tokens.len() + s, 0..n)
            .unwrap();
        out.push(fwd.token_logits().expect("token logits"));
    }
    out
}

struct CpuRig {
    cfg: riir_infer_core::types::Config,
    weights: riir_infer_core::deltanet::weights::QwenDeltaNetWeights,
    rope: RopeFreqTable,
}

fn cpu_run(
    rig: &CpuRig,
    tokens: &[u32],
    l: usize,
    keep_prunable: usize,
    decode_tokens: &[u32],
) -> (Vec<usize>, Vec<Vec<f32>>) {
    let cfg = &rig.cfg;
    let mut cache = HybridCache::with_layer_types(cfg, &rig.weights.layer_types);
    let mut scratch = HybridForwardScratch::new(cfg);
    let mut ctx = PrefillContext::new(cfg, tokens.len());
    let mut logits = vec![0.0f32; cfg.vocab_size];
    let mut plan = PrunedPrefillPlan::new(l, N_SINK, keep_prunable);
    let toks: Vec<usize> = tokens.iter().map(|&t| t as usize).collect();
    let mut scorer = |_h: &[f32], _m: Option<&[f32]>, s: &mut [f32]| fixed_scores(s);
    prefill_qwen_deltanet_pruned_into(
        &rig.weights,
        cfg,
        &mut cache,
        &toks,
        &mut scratch,
        &rig.rope,
        &mut ctx,
        &mut logits,
        None,
        &mut plan,
        None,
        None,
        &mut scorer,
    );
    let layout = PrunedDecodeLayout::from_plan(tokens.len(), &plan);
    let mut out = vec![logits];
    let mut x = vec![0.0f32; cfg.n_embd.max(cfg.vocab_size)];
    for (s, &tok) in decode_tokens.iter().enumerate() {
        let lg = forward_qwen_deltanet_pruned(
            &mut x,
            &rig.weights,
            &mut cache,
            tok as usize,
            &layout,
            s,
            None,
            cfg,
            &mut scratch,
            &rig.rope,
        );
        out.push(lg[..cfg.vocab_size].to_vec());
    }
    (plan.kept, out)
}

#[test]
fn plan622_dense_metal_pruned_gates() {
    let Some(model) = model_path() else { return };
    // Tied-embeddings fixture: demote the Q6K lm_head arm (see i1208).
    unsafe { std::env::set_var("RIIR_QWEN38_LMHEAD_Q6K", "0") };
    let mut fwd = Qwen38WgpuForward::new(&model, CTX, CHUNK).expect("load metal");
    let (cfg, weights) = load_qwen_deltanet_weights_gguf(&model).expect("load cpu");
    let rope = RopeFreqTable::new(cfg.rope_theta, effective_rotary_dim(&cfg));
    let rig = CpuRig { cfg, weights, rope };
    let n = fwd.n_layers();
    assert_eq!(
        n,
        rig.weights.layers.len(),
        "metal/cpu layer counts disagree"
    );

    let tokens = prompt(T);
    let decode_tokens: Vec<u32> = (0..STEPS as u32).map(|i| 1000 + 37 * i).collect();
    let gdn_l = rig
        .weights
        .layer_types
        .iter()
        .position(|t| *t == DeltaNetLayerType::DeltaNet)
        .expect("a GDN layer");
    let attn_l = rig
        .weights
        .layer_types
        .iter()
        .position(|t| *t != DeltaNetLayerType::DeltaNet)
        .expect("an attention layer");
    let prunable = T - N_SINK - 1;
    let keep = prunable / 2;

    for (name, l) in [("gdn", gdn_l), ("attn", attn_l)] {
        // (1) K = full ≡ the stock forward cut at L, bit for bit.
        let (kept_full, metal_full) = metal_run(&mut fwd, &tokens, l, T, &decode_tokens);
        assert_eq!(
            kept_full,
            (0..T).collect::<Vec<_>>(),
            "[{name}] K=full kept set"
        );
        let stock = stock_cut_run(&mut fwd, &tokens, l, &decode_tokens);
        for (i, (a, b)) in metal_full.iter().zip(&stock).enumerate() {
            assert!(
                bits_equal(a, b),
                "[{name}] K=full row {i} not bit-identical to the stock cut"
            );
        }
        // ... and within the documented fusion residual of uncut ingest.
        fwd.zero_state();
        fwd.ingest(&tokens, 0).expect("ingest");
        let uncut = if T.is_multiple_of(CHUNK) {
            fwd.chunk_logits().expect("chunk logits")
        } else {
            fwd.token_logits().expect("token logits")
        };
        let fus = max_abs_diff(&metal_full[0], &uncut);
        eprintln!("[p622-t52 {name} L={l}] K=full vs uncut ingest max|Δ|={fus:.3e}");
        assert!(
            fus <= 1e-3 * scale(&uncut),
            "[{name}] fusion residual {fus}"
        );
        assert_eq!(
            argmax(&metal_full[0]),
            argmax(&uncut),
            "[{name}] uncut argmax"
        );

        // (2) K < full, run twice ⇒ bit-identical.
        let (kept_a, metal_a) = metal_run(&mut fwd, &tokens, l, keep, &decode_tokens);
        let (kept_b, metal_b) = metal_run(&mut fwd, &tokens, l, keep, &decode_tokens);
        assert_eq!(kept_a, kept_b);
        for (i, (a, b)) in metal_a.iter().zip(&metal_b).enumerate() {
            assert!(bits_equal(a, b), "[{name}] run-twice row {i} drifted");
        }
        assert_eq!(kept_a.len(), N_SINK + 1 + keep, "[{name}] kept count");
        assert!(
            max_abs_diff(&metal_a[0], &metal_full[0]) > 0.0,
            "[{name}] pruning did not move the logits (silent no-op)"
        );

        // (3) CPU parity, calibrated on the same pair's K = full error.
        let (cpu_kept_full, cpu_full) = cpu_run(&rig, &tokens, l, T, &decode_tokens);
        let (cpu_kept, cpu_pruned) = cpu_run(&rig, &tokens, l, keep, &decode_tokens);
        assert_eq!(cpu_kept_full, kept_full, "[{name}] cpu K=full kept set");
        assert_eq!(cpu_kept, kept_a, "[{name}] cpu/metal kept sets differ");
        for i in 0..=STEPS {
            let sc = scale(&cpu_pruned[i]);
            let base = max_abs_diff(&metal_full[i], &cpu_full[i]);
            let err = max_abs_diff(&metal_a[i], &cpu_pruned[i]);
            let bar = 2.0 * base + 1e-3 * sc;
            eprintln!(
                "[p622-t52 {name} L={l} row {i}] metal-vs-cpu K=full {base:.3e} | K={keep} {err:.3e} (bar {bar:.3e}, scale {sc:.2}) argmax m={} c={}",
                argmax(&metal_a[i]),
                argmax(&cpu_pruned[i])
            );
            assert!(err <= bar, "[{name}] row {i} parity {err} > bar {bar}");
            assert_eq!(
                argmax(&metal_a[i]),
                argmax(&cpu_pruned[i]),
                "[{name}] row {i} argmax"
            );
        }
    }
}

/// Plan 622 booking preflight gates (3) + (5) at the 27B scale — METAL ONLY
/// (the CPU reference cannot hold the 27B; parity is the fixture gate
/// above). Runs only when `P622_27B_GGUF` names the pinned dense Q8_0; a
/// census-class shape (ctx 2048, chunk 512, T = 2 chunks + 37 ragged).
/// Pins: K = full prefill + fold bit-identical to the stock cut at L (both
/// placements), K < full run-twice bit-identical, pruning moves the logits.
#[test]
fn plan622_dense_metal_pruned_27b_preflight() {
    let Some(model) = std::env::var_os("P622_27B_GGUF").map(std::path::PathBuf::from) else {
        eprintln!("[skip] P622_27B_GGUF unset — the 27B preflight reread is opt-in");
        return;
    };
    const CTX27: usize = 2048;
    const CHUNK27: usize = 512;
    let t = 2 * CHUNK27 + 37;
    let mut fwd = Qwen38WgpuForward::new(&model, CTX27, CHUNK27).expect("load 27b");
    let n = fwd.n_layers();
    let tokens = prompt(t);
    let decode_tokens: Vec<u32> = (0..STEPS as u32).map(|i| 1000 + 37 * i).collect();
    let keep = (t - N_SINK - 1) / 2;
    // Placements: the qwen3.5/3.8 full-attention interval is 4 — layer 0
    // is GDN, layer 3 attention (the fixture gate asserts it via the loader).
    for (name, l) in [("gdn", 0usize), ("attn", 3usize)] {
        assert!(l + 1 < n);
        let t0 = std::time::Instant::now();
        let (kept_full, metal_full) = metal_run(&mut fwd, &tokens, l, t, &decode_tokens);
        assert_eq!(kept_full.len(), t);
        let stock = stock_cut_run(&mut fwd, &tokens, l, &decode_tokens);
        for (i, (a, b)) in metal_full.iter().zip(&stock).enumerate() {
            assert!(
                bits_equal(a, b),
                "[27b {name}] K=full row {i} not bit-identical"
            );
        }
        let (kept_a, a) = metal_run(&mut fwd, &tokens, l, keep, &decode_tokens);
        let (kept_b, b) = metal_run(&mut fwd, &tokens, l, keep, &decode_tokens);
        assert_eq!(kept_a, kept_b);
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert!(bits_equal(x, y), "[27b {name}] run-twice row {i} drifted");
        }
        let moved = max_abs_diff(&a[0], &metal_full[0]);
        assert!(moved > 0.0, "[27b {name}] pruning did not move the logits");
        eprintln!(
            "[p622-27b {name} L={l}] K=full == stock cut (5 rows) | run-twice == | K'={} moved max|d|={moved:.3e} argmax full={} pruned={} | wall {:.1}s",
            kept_a.len(),
            argmax(&metal_full[0]),
            argmax(&a[0]),
            t0.elapsed().as_secs_f64()
        );
    }
}
