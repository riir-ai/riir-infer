#![cfg(all(
    feature = "tokengate_ternary_cuda",
    feature = "ternary_deltanet_chunked_prefill",
    feature = "ternary_attention_batched_prefill",
    not(target_os = "macos")
))]

//! Plan 622 T5.4 / issue 1353 T-A — the pruned prefill on the ternary
//! staged lane, gated against the stock staged cut and the CPU reference
//! (`prefill_qwen_deltanet_pruned_into`).
//!
//! Fixture: the synthetic Bonsai-2 GGUF (`tests/common/synth_bonsai2.rs`,
//! 4 layers `[DeltaNet ×3, Attention ×1]`, ahd 128, vocab 256) — the same
//! G1 vehicle the issue names. The only attention layer sits at index 3,
//! so every `L` placement here is a GDN layer with the attention ABOVE it
//! — the pruned Phase-B attention over packed slots is exactly the
//! exercised path. An attention-layer-L placement needs a different
//! fixture layout (named follow-up with the 27B preflight).
//!
//! Gates (prefill-only v1 — the decode fold is issue 1353 T-B):
//! 1. **K = full identity** — every token kept ⇒ the pruned prefill is
//!    BIT-identical to the stock staged cut at `L` (the same range
//!    composition), and within the documented residual of the staged
//!    uncut single pass (argmax-stable, ≤ 1e-3·scale — the Issue-1260
//!    law; the staged body carries no known cross-layer norm fusion, so
//!    this is expected to read 0).
//! 2. **Run-twice determinism** — a K < full prefill reproduces to the bit.
//! 3. **CPU parity, calibrated** — at K < full the staged-vs-CPU logit
//!    error stays within the SAME pair's K = full error (the device's own
//!    budget, measured, not guessed) × 2 + 1e-3·scale; kept sets identical
//!    (the shared selector over fixed scores — by construction, the signal
//!    is the compute); argmax agrees. Movement: the pruned logits differ
//!    from the K = full logits.

#[path = "../../../tests/common/synth_bonsai2.rs"]
mod synth;

use riir_infer_core::deltanet::effective_rotary_dim;
use riir_infer_core::deltanet::forward::{
    HybridCache, HybridForwardScratch, PrefillContext, PrunedPrefillPlan,
    prefill_qwen_deltanet_pruned_into,
};
use riir_infer_core::rope::RopeFreqTable;
use riir_infer_core::types::DeltaNetLayerType;
use riir_infer_gpu::ternary_deltanet_gpu_forward::TernaryDeltanetGpuForward;
use riir_infer_gpu::ternary_pruned::prefill_pruned;

const T: usize = 137;
const N_SINK: usize = 4;
/// The staged-path chunk width the test drives (below the 4096 default cap,
/// above half the prompt so both the full-chunk and ragged-tail arms run).
const CAP: usize = 96;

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

/// Hidden-independent deterministic scores — both devices select the SAME
/// kept set, so parity isolates the compute (never a selection flip).
fn fixed_scores(scores: &mut [f32]) {
    for (i, s) in scores.iter_mut().enumerate() {
        *s = ((i as u64).wrapping_mul(2_654_435_761) % 1000) as f32;
    }
}

/// The staged pruned prefill + logits on a zeroed forward.
fn gpu_run(
    fwd: &mut TernaryDeltanetGpuForward,
    tokens: &[usize],
    l: usize,
    keep_prunable: usize,
) -> (Vec<usize>, Vec<f32>) {
    fwd.reset_state();
    let mut plan = PrunedPrefillPlan::new(l, N_SINK, keep_prunable);
    let mut scorer = |_h: &[f32], s: &mut [f32]| fixed_scores(s);
    let (logits, _clock) = prefill_pruned(fwd, tokens, &mut plan, &mut scorer).expect("prefill");
    (plan.kept, logits)
}

/// The stock staged CUT at `l`: layers 0..=l over the full prompt (the
/// stage seam), hidden round-trip through the host, layers l+1..n over the
/// IDENTICAL rows with contiguous rope rows (the K = full identity shape).
fn stock_cut_run(
    fwd: &mut TernaryDeltanetGpuForward,
    tokens: &[usize],
    l: usize,
    n_layers: usize,
    n_embd: usize,
) -> Vec<f32> {
    use riir_infer_core::multi_host::LayerRange;
    fwd.reset_state();
    let t = tokens.len();
    let e = n_embd;
    let mut hidden = Vec::with_capacity(t * e);
    let mut p = 0usize;
    while t - p >= CAP {
        let rows = fwd.prefill_range_chunk(
            &tokens[p..p + CAP],
            None,
            p,
            t,
            LayerRange::new(0, (l + 1) as u32),
            false,
        );
        hidden.extend_from_slice(&rows);
        p += CAP;
    }
    if p < t {
        let rows = fwd.prefill_range_chunk(
            &tokens[p..],
            None,
            p,
            t,
            LayerRange::new(0, (l + 1) as u32),
            false,
        );
        hidden.extend_from_slice(&rows);
    }
    debug_assert_eq!(hidden.len(), t * e);
    let identity_rows: Vec<usize> = (0..t).collect();
    fwd.prefill_range_chunk_at(
        &hidden,
        0,
        t,
        LayerRange::new((l + 1) as u32, n_layers as u32),
        true,
        &identity_rows,
    )
}

/// The staged UNCUT single pass (one stage call over every layer).
fn stock_uncut_run(
    fwd: &mut TernaryDeltanetGpuForward,
    tokens: &[usize],
    n_layers: usize,
) -> Vec<f32> {
    use riir_infer_core::multi_host::LayerRange;
    fwd.reset_state();
    fwd.prefill_range_chunk(
        tokens,
        None,
        0,
        tokens.len(),
        LayerRange::new(0, n_layers as u32),
        true,
    )
}

struct CpuRig {
    cfg: riir_infer_core::types::Config,
    weights: riir_infer_core::deltanet::weights::QwenDeltaNetWeights,
    rope: RopeFreqTable,
}

fn cpu_run(
    rig: &CpuRig,
    tokens: &[usize],
    l: usize,
    keep_prunable: usize,
) -> (Vec<usize>, Vec<f32>) {
    let cfg = &rig.cfg;
    let mut cache = HybridCache::with_layer_types(cfg, &rig.weights.layer_types);
    let mut scratch = HybridForwardScratch::new(cfg);
    let mut ctx = PrefillContext::new(cfg, tokens.len());
    let mut logits = vec![0.0f32; cfg.vocab_size];
    let mut plan = PrunedPrefillPlan::new(l, N_SINK, keep_prunable);
    let mut scorer = |_h: &[f32], _m: Option<&[f32]>, s: &mut [f32]| fixed_scores(s);
    prefill_qwen_deltanet_pruned_into(
        &rig.weights,
        cfg,
        &mut cache,
        tokens,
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
    (plan.kept, logits)
}

#[test]
fn plan622_ternary_cuda_pruned_prefill_gates() {
    let Ok(_cl_ctx) = riir_infer_gpu::CubeCLContext::new() else {
        eprintln!("[skip] no GPU (CubeCLContext::new failed) — the gate is a CUDA-lane test");
        return;
    };

    // The synth GGUF → temp file (pid-suffixed — the shared-temp law) → the
    // GPU forward (ternary repack) + the CPU rig (dequant f32).
    let bytes = synth::build_gguf(
        &synth::synth_metadata(false),
        &synth::synth_tensors_bonsai2(),
    );
    let path = synth::write_tmp("plan622_ternary_pruned", &bytes);
    let (config, tern_weights) =
        riir_infer_core::gguf_loader::load_qwen_deltanet_ternary_weights_gguf(&path)
            .expect("load synth gguf (ternary)");
    let mut fwd = TernaryDeltanetGpuForward::new(&_cl_ctx, &config, &tern_weights);
    let (cfg_cpu, cpu_weights) =
        riir_infer_core::gguf_loader::load_qwen_deltanet_weights_gguf(&path)
            .expect("load synth gguf (f32 dequant)");
    assert_eq!(
        config.n_layer, cfg_cpu.n_layer,
        "ternary/f32 layer counts disagree"
    );
    let rope = RopeFreqTable::new(cfg_cpu.rope_theta, effective_rotary_dim(&cfg_cpu));
    let rig = CpuRig {
        cfg: cfg_cpu,
        weights: cpu_weights,
        rope,
    };

    let tokens: Vec<usize> = (0..T).map(|i| (i * 37 + 11) % config.vocab_size).collect();
    let gdn_layers: Vec<usize> = tern_weights
        .layer_types
        .iter()
        .enumerate()
        .filter(|(_, t)| **t == DeltaNetLayerType::DeltaNet)
        .map(|(i, _)| i)
        .collect();
    // L must leave at least one layer above (the reference's assert) and the
    // synth attention layer (3) must be ABOVE L so Phase B exercises the
    // packed-slot attention.
    let n_layers_total = config.n_layer;
    let placements: Vec<usize> = gdn_layers
        .iter()
        .copied()
        .filter(|&l| l + 1 < n_layers_total)
        .collect();
    assert!(
        !placements.is_empty(),
        "synth model has no usable prune placement"
    );

    let prunable = T - N_SINK - 1;
    let keep = prunable / 2;

    for &l in &placements {
        // (1) K = full ≡ the stock staged cut at L, bit for bit.
        let (kept_full, gpu_full) = gpu_run(&mut fwd, &tokens, l, T);
        assert_eq!(
            kept_full,
            (0..T).collect::<Vec<_>>(),
            "[l={l}] K=full kept set"
        );
        let stock = stock_cut_run(&mut fwd, &tokens, l, config.n_layer, config.n_embd);
        assert!(
            bits_equal(&gpu_full, &stock),
            "[l={l}] K=full not bit-identical to the stock staged cut (max|Δ|={})",
            max_abs_diff(&gpu_full, &stock)
        );
        // ... and within the documented residual of the staged uncut pass.
        let uncut = stock_uncut_run(&mut fwd, &tokens, config.n_layer);
        let fus = max_abs_diff(&gpu_full, &uncut);
        eprintln!("[p622-t54 l={l}] K=full vs staged-uncut max|Δ|={fus:.3e}");
        assert!(fus <= 1e-3 * scale(&uncut), "[l={l}] uncut residual {fus}");
        assert_eq!(argmax(&gpu_full), argmax(&uncut), "[l={l}] uncut argmax");

        // (2) K < full, run twice ⇒ bit-identical; movement > 0.
        let (kept_a, gpu_a) = gpu_run(&mut fwd, &tokens, l, keep);
        let (kept_b, gpu_b) = gpu_run(&mut fwd, &tokens, l, keep);
        assert_eq!(kept_a, kept_b, "[l={l}] run-twice kept sets");
        assert!(
            bits_equal(&gpu_a, &gpu_b),
            "[l={l}] run-twice drifted (max|Δ|={})",
            max_abs_diff(&gpu_a, &gpu_b)
        );
        assert_eq!(kept_a.len(), N_SINK + 1 + keep, "[l={l}] kept count");
        let moved = max_abs_diff(&gpu_a, &gpu_full);
        assert!(moved > 0.0, "[l={l}] pruning did not move the logits");
        assert!(
            gpu_a.iter().all(|v| v.is_finite()),
            "[l={l}] pruned logits non-finite"
        );

        // (3) CPU parity, calibrated on the same pair's K = full error.
        let (cpu_kept_full, cpu_full) = cpu_run(&rig, &tokens, l, T);
        let (cpu_kept, cpu_pruned) = cpu_run(&rig, &tokens, l, keep);
        assert_eq!(cpu_kept_full, kept_full, "[l={l}] cpu K=full kept set");
        assert_eq!(cpu_kept, kept_a, "[l={l}] cpu/gpu kept sets differ");
        let sc = scale(&cpu_pruned);
        let base = max_abs_diff(&gpu_full, &cpu_full);
        let err = max_abs_diff(&gpu_a, &cpu_pruned);
        let bar = 2.0 * base + 1e-3 * sc;
        eprintln!(
            "[p622-t54 l={l}] staged-vs-cpu K=full {base:.3e} | K={keep} {err:.3e} (bar {bar:.3e}, scale {sc:.2}) argmax g={} c={} moved={moved:.3e}",
            argmax(&gpu_a),
            argmax(&cpu_pruned)
        );
        assert!(err <= bar, "[l={l}] parity {err} > bar {bar}");
        assert_eq!(argmax(&gpu_a), argmax(&cpu_pruned), "[l={l}] argmax vs cpu");
    }
}
