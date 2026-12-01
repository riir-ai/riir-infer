#![cfg(feature = "loop_adapter")]
//! Issue 1260 T1 legs (3)/(4) — the looped stack on the GPU dense lane vs
//! the CPU `LoopedSession` oracle, on the Qwen3.5-0.8B Q8_0 fixture with a
//! seeded LIVE adapter (live entry/mixer gates, live core + coda LoRA).
//!
//! The lane runs dense-f16 GEMMs, so CPU f32 and GPU never agree to the
//! bit. The gate reads two things instead (the lane's standing posture):
//!
//! - **argmax identity** at every T and every step;
//! - **the adapter's EFFECT agrees**: `Δ_T = logits_T − logits_1` on each
//!   side, `cos(Δ_gpu, Δ_cpu) ≥ 0.98` with `|Δ_cpu|` non-trivial — a base
//!   drift shared by both T arms cancels, so this isolates the
//!   entry/mixer/LoRA/per-pass-state mount itself (a mis-sited LoRA, a
//!   wrong V-head order, a leaked pass state all move Δ, not the base).
//!
//! - **absolute drift bound**: max |logit_gpu − logit_cpu| ≤ 0.05 (measured
//!   ≤ 1.4e-2 on M5 Ultra / Metal, 2026-12-01; the f16-GEMM base alone
//!   reads ≤ 5.4e-3 at T = 1).
//!
//! Two chunk steps per T, so the per-pass state sets carry across steps.
//! Both row arms ([`RowsArm::Host`] — the oracle's `apply_row` — and
//! [`RowsArm::Device`] — the leg-6 kernels) are held to every bound.

use riir_infer_core::deltanet::HybridForwardScratch;
use riir_infer_core::deltanet::forward::effective_rotary_dim;
use riir_infer_core::deltanet::loop_adapter::{HybridDims, LoopAdapter, LoopConfig, LoopedSession};
use riir_infer_core::gguf_loader::load_qwen_deltanet_weights_gguf;
use riir_infer_core::rope::RopeFreqTable;
use riir_infer_gpu::qwen38_dense_cubecl::Qwen38WgpuForward;
use riir_infer_gpu::qwen38_loop_lora::{Qwen38LoopedSession, RowsArm, lane_hybrid_dims};

const CHUNK: usize = 64;
const STEPS: usize = 2;
const CORE: std::ops::Range<usize> = 8..16;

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

fn lcg(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed | 1;
    move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.2
    }
}

/// Live gates (±0.5), live LoRA, projections small enough that the looped
/// logits stay in the base model's regime (the effect must be readable,
/// not chaotic).
fn seeded_adapter(
    config: &riir_infer_core::types::Config,
    types: &[riir_infer_core::types::DeltaNetLayerType],
) -> LoopAdapter {
    let cfg = LoopConfig {
        core_start: CORE.start,
        core_end: CORE.end,
        max_passes: 4,
        t_max: Some(3),
        mixer_rank: 32,
        entry_rank: 32,
        lora_rank: 16,
        lora_alpha: 16.0,
        coda_lora_rank: 16,
        coda_lora_layers: 2,
        per_pass_conditioning: true,
    };
    let gate_keys = [
        "g_state",
        "g_mix",
        "gamma",
        "delta_kappa",
        "dkappa_",
        "_pass",
        "_rem",
    ];
    let mut g = lcg(1260);
    LoopAdapter::from_source(cfg, types, &HybridDims::from_config(config), |k, shape| {
        let n: usize = shape.iter().product();
        let is_gate = gate_keys.iter().any(|p| k.contains(p)) && !k.contains("lora");
        let is_norm = k.ends_with("norm.weight")
            || k.ends_with("norm_s.weight")
            || k.ends_with("norm_a.weight");
        (0..n)
            .map(|_| {
                let v = g();
                if is_norm {
                    1.0 + v
                } else if is_gate {
                    v * 5.0
                } else {
                    v * 0.25
                }
            })
            .collect()
    })
    .expect("adapter")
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

fn delta(a: &[f32], b: &[f32]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| (*x - *y) as f64).collect()
}

fn cos(a: &[f64], b: &[f64]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    ab / (aa.sqrt() * bb.sqrt()).max(1e-30)
}

fn norm(a: &[f64]) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

#[test]
fn i1260_looped_gpu_matches_the_cpu_oracle() {
    let Some(model) = model_path() else { return };
    unsafe { std::env::set_var("RIIR_QWEN38_LMHEAD_Q6K", "0") };
    let (config, weights) = load_qwen_deltanet_weights_gguf(&model).expect("cpu load");
    let adapter = seeded_adapter(&config, &weights.layer_types);
    let rope = RopeFreqTable::new(config.rope_theta, effective_rotary_dim(&config));
    let mut scratch = HybridForwardScratch::new(&config);
    let mut fwd = Qwen38WgpuForward::new(&model, STEPS * CHUNK, CHUNK).expect("gpu load");
    // The lane-config geometry bridge (the 27B leg's only geometry source)
    // must equal the CPU config's, term for term.
    assert_eq!(
        lane_hybrid_dims(&fwd.config),
        HybridDims::from_config(&config)
    );

    let tokens: Vec<u32> = (0..(STEPS * CHUNK) as u32)
        .map(|i| (i * 7919 + 13) % 30_000)
        .collect();
    let mut cpu_t: Vec<Vec<Vec<f32>>> = Vec::new();
    let mut gpu_arms: Vec<Vec<Vec<Vec<f32>>>> = vec![Vec::new(), Vec::new()];
    for t in 1..=3 {
        let mut cpu = LoopedSession::new(
            &weights,
            &config,
            Some(&adapter),
            CORE,
            t,
            CHUNK,
            STEPS * CHUNK,
        )
        .expect("cpu session");
        let mut cpu_steps = Vec::new();
        for c in tokens.as_chunks::<CHUNK>().0 {
            let toks: Vec<usize> = c.iter().map(|&x| x as usize).collect();
            cpu_steps.push(
                cpu.step(&toks, &mut scratch, &rope)
                    .expect("cpu step")
                    .to_vec(),
            );
        }
        for (ai, arm) in [RowsArm::Host, RowsArm::Device].into_iter().enumerate() {
            let mut gpu =
                Qwen38LoopedSession::new_with_rows(&mut fwd, Some(&adapter), CORE, t, arm)
                    .expect("gpu session");
            let gpu_steps: Vec<Vec<f32>> = tokens
                .as_chunks::<CHUNK>()
                .0
                .iter()
                .map(|c| gpu.step(c).expect("gpu step"))
                .collect();
            gpu_arms[ai].push(gpu_steps);
        }
        cpu_t.push(cpu_steps);
    }

    let mut failures = Vec::new();
    for (arm, gpu_t) in ["host", "device"].iter().zip(&gpu_arms) {
        for s in 0..STEPS {
            for t in 0..3 {
                let (c, g) = (&cpu_t[t][s], &gpu_t[t][s]);
                let max_err = c.iter().zip(g).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                let (ac, ag) = (argmax(c), argmax(g));
                eprintln!(
                    "[i1260-gpu] {arm} step {s} T={} argmax cpu {ac} gpu {ag} max|Δ| {max_err:.3e}",
                    t + 1
                );
                if max_err > 0.05 {
                    failures.push(format!(
                        "{arm} step {s} T={}: max |Δ| {max_err} > 0.05",
                        t + 1
                    ));
                }
                if ac != ag {
                    failures.push(format!("{arm} step {s} T={}: argmax {ac} vs {ag}", t + 1));
                }
                if t > 0 {
                    let dc = delta(c, &cpu_t[0][s]);
                    let dg = delta(g, &gpu_t[0][s]);
                    let (cs, nc, ng) = (cos(&dc, &dg), norm(&dc), norm(&dg));
                    eprintln!(
                        "[i1260-gpu] {arm} step {s} T={} effect cos {cs:.5} |Δcpu| {nc:.3} |Δgpu| {ng:.3}",
                        t + 1
                    );
                    if nc < 1.0 {
                        failures.push(format!(
                            "step {s} T={}: adapter effect too small ({nc})",
                            t + 1
                        ));
                    }
                    if cs < 0.98 {
                        failures.push(format!(
                            "{arm} step {s} T={}: effect cos {cs} < 0.98",
                            t + 1
                        ));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");

    // Refusals mirror the CPU session.
    assert!(
        Qwen38LoopedSession::new(&mut fwd, None, CORE, 2).is_err(),
        "SMELT"
    );
    assert!(Qwen38LoopedSession::new(&mut fwd, Some(&adapter), CORE, 0).is_err());
    assert!(Qwen38LoopedSession::new(&mut fwd, Some(&adapter), 9..16, 2).is_err());
    assert!(Qwen38LoopedSession::new(&mut fwd, Some(&adapter), CORE, 5).is_err());
}
