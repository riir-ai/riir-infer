#![cfg(all(
    feature = "tokengate_ternary_cuda",
    feature = "ternary_deltanet_chunked_prefill",
    feature = "ternary_attention_batched_prefill",
    not(target_os = "macos")
))]

//! Plan 622 T5.4 / issue 1353 T-A + T-B — the pruned prefill + decode fold
//! on the ternary staged lane, gated against the stock staged cut and the
//! CPU reference (`prefill_qwen_deltanet_pruned_into` +
//! `forward_qwen_deltanet_pruned`).
//!
//! Fixture: the synthetic Bonsai-2 GGUF in the PRE-ROTATION class
//! (`synth_tensors_old` — ternary a/b escape set, no prism keys — with
//! `synth_metadata(false)`), 4 layers `[DeltaNet ×3, Attention ×1]`, ahd
//! 128, vocab 256. The dense-BF16-escape-set synth build is a FOLDED-file
//! feature the staged body's unfolded GDN arm refuses typed (issue 1264);
//! the pre-rotation class is the legal unfolded file. The only attention
//! layer sits at index 3, so every `L` placement here is a GDN layer with
//! the attention ABOVE it — the pruned Phase-B attention over packed slots
//! is exactly the exercised path. An attention-layer-L placement needs a
//! different fixture layout (named follow-up with the 27B preflight).
//!
//! Gates:
//! 1. **K = full identity** — every token kept ⇒ prefill AND fold logits
//!    are BIT-identical to the stock staged cut at `L` (the same range
//!    composition). The uncut single-pass residual is reported and bounded
//!    (argmax-stable, ≤ 1e-3·scale — the Issue-1260 law; expected 0: the
//!    staged body carries no cross-layer norm fusion).
//! 2. **Run-twice determinism** — a K < full prefill + fold reproduces to
//!    the bit.
//! 3. **CPU parity, calibrated** — at K < full the staged-vs-CPU logit
//!    error stays within the SAME pair's K = full error (the device's own
//!    budget, measured, not guessed) × 2 + 1e-3·scale, at the prefill and
//!    every fold step; kept sets identical (the shared selector over fixed
//!    scores — by construction, the signal is the compute); argmax agrees.
//!    Movement: the pruned logits differ from the K = full logits.

#[path = "../../../tests/common/synth_bonsai2.rs"]
mod synth;

use riir_infer_core::deltanet::effective_rotary_dim;
use riir_infer_core::deltanet::forward::{
    HybridCache, HybridForwardScratch, PrefillContext, PrunedPrefillPlan,
    forward_qwen_deltanet_pruned, prefill_qwen_deltanet_pruned_into,
};
use riir_infer_core::rope::RopeFreqTable;
use riir_infer_core::tokengate::PrunedDecodeLayout;
use riir_infer_core::types::DeltaNetLayerType;
use riir_infer_gpu::ternary_deltanet_gpu_forward::TernaryDeltanetGpuForward;
use riir_infer_gpu::ternary_pruned::{decode_pruned_step, prefill_pruned};

const T: usize = 137;
const N_SINK: usize = 4;
/// The staged-path chunk width the test drives (below the 4096 default cap,
/// above half the prompt so both the full-chunk and ragged-tail arms run).
const CAP: usize = 96;
/// Decode fold steps per gate.
const STEPS: usize = 4;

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

/// Fixed decode tokens (in-vocab for the 256-token synth).
fn fold_tokens() -> Vec<usize> {
    (0..STEPS).map(|i| (1000 + 37 * i) % 256).collect()
}

/// The staged pruned prefill + `STEPS` fold steps on a zeroed forward.
fn gpu_run(
    fwd: &mut TernaryDeltanetGpuForward,
    tern_weights: &riir_infer_core::deltanet::ternary_weights::QwenDeltaNetTernaryWeights,
    tokens: &[usize],
    l: usize,
    keep_prunable: usize,
) -> (Vec<usize>, Vec<Vec<f32>>) {
    fwd.reset_state();
    let mut plan = PrunedPrefillPlan::new(l, N_SINK, keep_prunable);
    let mut scorer = |_h: &[f32], s: &mut [f32]| fixed_scores(s);
    let (logits, mut clock) = prefill_pruned(fwd, tokens, &mut plan, &mut scorer).expect("prefill");
    let mut out = vec![logits];
    for &tok in &fold_tokens() {
        out.push(decode_pruned_step(fwd, &mut clock, tern_weights, tok).expect("fold step"));
    }
    (plan.kept, out)
}

/// The stock staged CUT at `l`: layers 0..=l over the full prompt (the
/// stage seam), hidden round-trip through the host, layers l+1..n over the
/// IDENTICAL rows with contiguous rope rows (the K = full identity shape),
/// then `STEPS` stock decode steps.
fn stock_cut_run(
    fwd: &mut TernaryDeltanetGpuForward,
    tern_weights: &riir_infer_core::deltanet::ternary_weights::QwenDeltaNetTernaryWeights,
    tokens: &[usize],
    l: usize,
    n_layers: usize,
    n_embd: usize,
) -> Vec<Vec<f32>> {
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
    let logits = fwd.prefill_range_chunk_at(
        &hidden,
        0,
        t,
        LayerRange::new((l + 1) as u32, n_layers as u32),
        true,
        &identity_rows,
    );
    let mut out = vec![logits];
    for (s, &tok) in fold_tokens().iter().enumerate() {
        fwd.set_input_token(tern_weights, tok);
        fwd.set_pos(t + s);
        fwd.forward_range_dispatch(LayerRange::new(0, n_layers as u32));
        out.push(fwd.read_logits());
    }
    out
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

/// CPU pruned prefill + `STEPS` fold steps.
fn cpu_run(
    rig: &CpuRig,
    tokens: &[usize],
    l: usize,
    keep_prunable: usize,
) -> (Vec<usize>, Vec<Vec<f32>>) {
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
    let layout = PrunedDecodeLayout::from_plan(tokens.len(), &plan);
    let mut out = vec![logits];
    let mut x = vec![0.0f32; cfg.n_embd.max(cfg.vocab_size)];
    for (s, &tok) in fold_tokens().iter().enumerate() {
        let lg = forward_qwen_deltanet_pruned(
            &mut x,
            &rig.weights,
            &mut cache,
            tok,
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
fn plan622_ternary_cuda_pruned_gates() {
    let Ok(_cl_ctx) = riir_infer_gpu::CubeCLContext::new() else {
        eprintln!("[skip] no GPU (CubeCLContext::new failed) — the gate is a CUDA-lane test");
        return;
    };

    // The synth GGUF → temp file (pid-suffixed — the shared-temp law) → the
    // GPU forward (ternary repack) + the CPU rig (dequant f32).
    let bytes = synth::build_gguf(&synth::synth_metadata(false), &synth::synth_tensors_old());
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
    let n_layers_total = config.n_layer;
    let gdn_layers: Vec<usize> = tern_weights
        .layer_types
        .iter()
        .enumerate()
        .filter(|(_, t)| **t == DeltaNetLayerType::DeltaNet)
        .map(|(i, _)| i)
        .collect();
    // L must leave at least one layer above (the reference's assert) and the
    // synth attention layer (3) must be ABOVE L so Phase B exercises the
    // packed-slot attention + the folded decode step.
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
        // (1) K = full ≡ the stock staged cut at L, bit for bit (prefill AND
        // every fold step).
        let (kept_full, gpu_full) = gpu_run(&mut fwd, &tern_weights, &tokens, l, T);
        assert_eq!(
            kept_full,
            (0..T).collect::<Vec<_>>(),
            "[l={l}] K=full kept set"
        );
        let stock = stock_cut_run(
            &mut fwd,
            &tern_weights,
            &tokens,
            l,
            n_layers_total,
            config.n_embd,
        );
        for (i, (a, b)) in gpu_full.iter().zip(&stock).enumerate() {
            assert!(
                bits_equal(a, b),
                "[l={l}] K=full row {i} not bit-identical to the stock staged cut (max|Δ|={})",
                max_abs_diff(a, b)
            );
        }
        // ... and within the documented residual of the staged uncut pass
        // (prefill row only — the fold's uncut twin is the stock decode,
        // covered by the bit-identity above).
        let uncut = stock_uncut_run(&mut fwd, &tokens, n_layers_total);
        let fus = max_abs_diff(&gpu_full[0], &uncut);
        eprintln!("[p622-t54 l={l}] K=full vs staged-uncut max|Δ|={fus:.3e}");
        assert!(fus <= 1e-3 * scale(&uncut), "[l={l}] uncut residual {fus}");
        assert_eq!(argmax(&gpu_full[0]), argmax(&uncut), "[l={l}] uncut argmax");

        // (2) K < full, run twice ⇒ bit-identical; movement > 0.
        let (kept_a, gpu_a) = gpu_run(&mut fwd, &tern_weights, &tokens, l, keep);
        let (kept_b, gpu_b) = gpu_run(&mut fwd, &tern_weights, &tokens, l, keep);
        assert_eq!(kept_a, kept_b, "[l={l}] run-twice kept sets");
        for (i, (a, b)) in gpu_a.iter().zip(&gpu_b).enumerate() {
            assert!(
                bits_equal(a, b),
                "[l={l}] run-twice row {i} drifted (max|Δ|={})",
                max_abs_diff(a, b)
            );
        }
        assert_eq!(kept_a.len(), N_SINK + 1 + keep, "[l={l}] kept count");
        let moved = max_abs_diff(&gpu_a[0], &gpu_full[0]);
        assert!(moved > 0.0, "[l={l}] pruning did not move the logits");
        assert!(
            gpu_a.iter().all(|v| v.iter().all(|x| x.is_finite())),
            "[l={l}] pruned logits non-finite"
        );

        // (3) CPU parity, calibrated on the same pair's K = full error.
        let (cpu_kept_full, cpu_full) = cpu_run(&rig, &tokens, l, T);
        let (cpu_kept, cpu_pruned) = cpu_run(&rig, &tokens, l, keep);
        assert_eq!(cpu_kept_full, kept_full, "[l={l}] cpu K=full kept set");
        assert_eq!(cpu_kept, kept_a, "[l={l}] cpu/gpu kept sets differ");
        for i in 0..=STEPS {
            let sc = scale(&cpu_pruned[i]);
            let base = max_abs_diff(&gpu_full[i], &cpu_full[i]);
            let err = max_abs_diff(&gpu_a[i], &cpu_pruned[i]);
            let bar = 2.0 * base + 1e-3 * sc;
            eprintln!(
                "[p622-t54 l={l} row {i}] staged-vs-cpu K=full {base:.3e} | K={keep} {err:.3e} (bar {bar:.3e}, scale {sc:.2}) argmax g={} c={}",
                argmax(&gpu_a[i]),
                argmax(&cpu_pruned[i])
            );
            assert!(err <= bar, "[l={l}] row {i} parity {err} > bar {bar}");
            assert_eq!(
                argmax(&gpu_a[i]),
                argmax(&cpu_pruned[i]),
                "[l={l}] row {i} argmax vs cpu"
            );
        }
    }
}
