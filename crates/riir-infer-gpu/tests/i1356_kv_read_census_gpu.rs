//! Issue 1356: the GPU census engine against the CPU one, on the 4-layer
//! ternary fixture (full attention at 1 and 3), plain and Hadamard-folded.
//! Both run the shipped sweeps, so every control applies to each.

use riir_infer_core::deltanet::rotation::TernaryRotationConfig;
use riir_infer_core::deltanet::shift_census_fixture::{
    fill_ternary_weights, fixture_config_ternary,
};
use riir_infer_core::deltanet::ternary_weights::{GateProjWeights, QwenDeltaNetTernaryWeights};
use riir_infer_core::kv_read_census::{
    ReadCensusBody, run_depth_sweep, run_lesion_sweep, run_reach_sweep,
};
use riir_infer_core::kv_read_engine::{CensusEngine, CpuCensusEngine, PassPlan};
use riir_infer_core::rope::RopeFreqTable;
use riir_infer_core::types::Config;
use riir_infer_gpu::cubecl_runtime::CubeCLContext;
use riir_infer_gpu::kv_read_census_gpu::GpuCensusEngine;

const N: usize = 24;
const CAL: usize = 16;
/// Nats per token between the two decoders' own arithmetic.
const TOL: f64 = 1e-3;

fn fixture(folded: bool) -> (Config, QwenDeltaNetTernaryWeights, Vec<usize>) {
    let config = fixture_config_ternary();
    let mut weights = QwenDeltaNetTernaryWeights::zeros(&config);
    fill_ternary_weights(&mut weights, 0x1356);
    if folded {
        // Folded checkpoints keep the a/b gates dense, and the GPU requires it.
        for layer in &mut weights.layers {
            for (gate, step) in [(&mut layer.in_proj_a, 7), (&mut layer.in_proj_b, 11)] {
                let (rows, cols) = (gate.rows(), gate.cols());
                if rows * cols > 0 {
                    let data = (0..rows * cols)
                        .map(|i| ((i * step) % 13) as f32 * 0.01 - 0.06)
                        .collect();
                    *gate = GateProjWeights::Dense(data, rows, cols);
                }
            }
        }
        let signs = |w: usize| {
            (0..w)
                .map(|i| if (i * 7 + i / 5) % 3 == 0 { -1i8 } else { 1 })
                .collect::<Vec<_>>()
        };
        weights.rotation = Some(TernaryRotationConfig {
            block_size: 128,
            signs: vec![(128, signs(128)), (256, signs(256))],
            gdn_v_grouped: false,
            gdn_v_heads: 2,
            gdn_k_groups: 2,
            inverse_embedding: true,
        });
    }
    let tokens = (0..N + 1 + CAL)
        .map(|i| (i * 37 + 11) % config.vocab_size)
        .collect();
    (config, weights, tokens)
}

/// Runs `check(cpu, gpu, tokens)` on both fixtures.
fn on_both(check: impl Fn(&mut dyn CensusEngine, &mut dyn CensusEngine, &[usize])) {
    let ctx = CubeCLContext::new().expect("GPU");
    for folded in [false, true] {
        let (config, weights, tokens) = fixture(folded);
        let rope = RopeFreqTable::new(
            config.rope_theta,
            riir_infer_core::deltanet::forward::effective_rotary_dim(&config),
        );
        let mut cpu = CpuCensusEngine {
            body: ReadCensusBody::Ternary(&weights),
            config: &config,
            rope_freq: &rope,
        };
        let mut gpu = GpuCensusEngine::new(&ctx, &config, &weights, N);
        check(&mut cpu, &mut gpu, &tokens);
    }
}

fn close(what: &str, cpu: f64, gpu: f64) {
    assert!((cpu - gpu).abs() <= TOL, "{what}: cpu {cpu} gpu {gpu}");
}

#[test]
fn depth_matches_the_cpu() {
    on_both(|cpu, gpu, tokens| {
        let c = run_depth_sweep(cpu, tokens, N, &[1]).unwrap();
        let g = run_depth_sweep(gpu, tokens, N, &[1]).unwrap();
        assert!(g.selfmap_exact && g.null_exact && g.engagement_ok);
        assert!(g.determinism_ok);
        // Liveness asks for a positive cost, which random weights need not give.
        assert_eq!(c.liveness_ok, g.liveness_ok);
        close("plain", c.plain_mean_nll, g.plain_mean_nll);
        for (c, g) in c.pairs.iter().zip(&g.pairs) {
            for (what, c, g) in [("first", &c.first, &g.first), ("last", &c.last, &g.last)] {
                assert_eq!(c.events, g.events);
                assert_ne!(g.overall_mean_dnll, 0.0);
                close(what, c.overall_mean_dnll, g.overall_mean_dnll);
            }
        }
    });
}

#[test]
fn lesion_matches_the_cpu() {
    on_both(|cpu, gpu, tokens| {
        let c = run_lesion_sweep(cpu, tokens, N, N + 1, CAL).unwrap();
        let g = run_lesion_sweep(gpu, tokens, N, N + 1, CAL).unwrap();
        assert!(g.null_exact && g.engagement_ok && g.readback_ok);
        assert!(g.determinism_ok);
        // Liveness asks for a positive cost, which random weights need not give.
        assert_eq!(c.liveness_ok, g.liveness_ok);
        assert_eq!(c.arms.len(), g.arms.len());
        for (c, g) in c.arms.iter().zip(&g.arms) {
            assert_eq!(c.events, g.events);
            close("lesion", c.overall_mean_dnll, g.overall_mean_dnll);
        }
    });
}

#[test]
fn reach_matches_the_cpu() {
    on_both(|cpu, gpu, tokens| {
        let c = run_reach_sweep(cpu, tokens, N, &[2, 4, 8, 64], N + 1, CAL).unwrap();
        let g = run_reach_sweep(gpu, tokens, N, &[2, 4, 8, 64], N + 1, CAL).unwrap();
        assert!(g.null_control_checked && g.null_control_exact);
        assert!(g.readback_ok && g.determinism_ok);
        assert_eq!(c.liveness_ok, g.liveness_ok);
        close("plain", c.plain_mean_nll, g.plain_mean_nll);
        assert_eq!(c.arms.len(), g.arms.len());
        for (c, g) in c.arms.iter().zip(&g.arms) {
            close("reach", c.overall_mean_dnll, g.overall_mean_dnll);
        }
    });
}

/// A read of a later level sees that level's row for this position before it
/// is written. It must be zero, not the previous pass's.
#[test]
fn a_pass_does_not_see_the_previous_one() {
    let ctx = CubeCLContext::new().expect("GPU");
    let (config, weights, tokens) = fixture(false);
    let late_read = || PassPlan::Depth(vec![None, Some(3), None, None]);
    let bits = |e: &mut GpuCensusEngine| {
        let out = e.pass(&tokens, N, late_read()).unwrap();
        out.nlls.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    };
    let mut used = GpuCensusEngine::new(&ctx, &config, &weights, N);
    used.pass(&tokens[CAL..], N, PassPlan::Plain).unwrap();
    let after_other = bits(&mut used);
    let mut fresh = GpuCensusEngine::new(&ctx, &config, &weights, N);
    assert_eq!(after_other, bits(&mut fresh));
}
