//! Issue 1356: GPU census engine against the CPU one on a real checkpoint.
//!
//! `<model.gguf> <corpus> [q8]`: runs the shipped sweeps on both engines in one
//! process and compares every mean cost. The CPU uses `f32` activations, as
//! the GPU does. `q8` is the negative control: the depth sweep with the CPU's
//! 8-bit default, which must fail the bar.
//! Exits 1 when a value misses the bar or a control fails.

use std::time::Instant;

use riir_infer_core::corpus_text::load_corpus_text;
use riir_infer_core::deltanet::ternary_weights::set_ternary_q8_act;
use riir_infer_core::gguf_loader::{GgufFile, load_qwen_deltanet_ternary_weights_gguf};
use riir_infer_core::kv_read_census::{
    ReadCensusBody, run_depth_sweep, run_lesion_sweep, run_reach_sweep,
};
use riir_infer_core::kv_read_engine::{CensusEngine, CpuCensusEngine};
use riir_infer_core::rope::RopeFreqTable;
use riir_infer_core::tokenizer::BpeTokenizer;
use riir_infer_gpu::cubecl_runtime::CubeCLContext;
use riir_infer_gpu::kv_read_census_gpu::GpuCensusEngine;

/// Nats per token.
const BAR: f64 = 0.001;
const N: usize = 512;
/// The lesion sweep has 35 passes, so it runs on a shorter window.
const N_LESION: usize = 128;
const CAL_ROWS: usize = 256;

/// Named values and whether every control passed.
type Rows = (Vec<(String, f64)>, bool);
type Sweep = fn(&mut dyn CensusEngine, &[usize]) -> Rows;

fn reach(e: &mut dyn CensusEngine, tokens: &[usize]) -> Rows {
    let r = run_reach_sweep(e, tokens, N, &[16, 64, 256, 1024], N + 1, CAL_ROWS).expect("reach");
    let mut rows = vec![("reach plain".to_string(), r.plain_mean_nll)];
    rows.extend(r.arms.iter().map(|a| {
        (
            format!("reach {} {:?}", a.reach, a.arm),
            a.overall_mean_dnll,
        )
    }));
    let ok = r.null_control_checked
        && r.null_control_exact
        && r.liveness_ok
        && r.readback_ok
        && r.determinism_ok;
    (rows, ok)
}

fn depth(e: &mut dyn CensusEngine, tokens: &[usize]) -> Rows {
    let r = run_depth_sweep(e, tokens, N, &[1, 2]).expect("depth");
    let mut rows = vec![("depth plain".to_string(), r.plain_mean_nll)];
    for p in &r.pairs {
        for a in [&p.last, &p.first] {
            rows.push((format!("depth {:?} {}", a.arm, a.kept), a.overall_mean_dnll));
        }
    }
    let ok =
        r.selfmap_exact && r.null_exact && r.engagement_ok && r.liveness_ok && r.determinism_ok;
    (rows, ok)
}

fn lesion(e: &mut dyn CensusEngine, tokens: &[usize]) -> Rows {
    let r = run_lesion_sweep(e, tokens, N_LESION, N_LESION + 1, CAL_ROWS).expect("lesion");
    let mut rows = vec![("lesion plain".to_string(), r.plain_mean_nll)];
    rows.extend(r.arms.iter().map(|a| {
        let kind = if a.zero { "zero" } else { "mean" };
        (format!("lesion {} {kind}", a.layer), a.overall_mean_dnll)
    }));
    let ok = r.null_exact && r.engagement_ok && r.readback_ok && r.liveness_ok && r.determinism_ok;
    (rows, ok)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let q8 = args.get(2).is_some_and(|a| a == "q8");
    set_ternary_q8_act(q8);
    let gguf = GgufFile::open(args[0].as_ref()).expect("open model");
    let tokens = BpeTokenizer::from_gguf(&gguf)
        .expect("tokenizer")
        .encode(&load_corpus_text(args[1].as_ref()).expect("corpus"));
    drop(gguf);
    let (mut config, weights) =
        load_qwen_deltanet_ternary_weights_gguf(args[0].as_ref()).expect("load model");
    config.block_size = N;
    let rope = RopeFreqTable::new(
        config.rope_theta,
        riir_infer_core::deltanet::forward::effective_rotary_dim(&config),
    );
    let ctx = CubeCLContext::new().expect("GPU");
    let mut gpu = GpuCensusEngine::new(&ctx, &config, &weights, N);
    let mut cpu = CpuCensusEngine {
        body: ReadCensusBody::Ternary(&weights),
        config: &config,
        rope_freq: &rope,
    };
    println!(
        "CPU activations: {}, bar {BAR}",
        if q8 { "8-bit" } else { "f32" }
    );

    let (mut total, mut over, mut worst, mut controls) = (0, 0, 0.0f64, true);
    let sweeps: &[Sweep] = if q8 {
        &[depth]
    } else {
        &[depth, reach, lesion]
    };
    for sweep in sweeps {
        let t = Instant::now();
        let (g, g_ok) = sweep(&mut gpu, &tokens);
        let t_gpu = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let (c, c_ok) = sweep(&mut cpu, &tokens);
        println!(
            "gpu {t_gpu:.0}s controls={g_ok} | cpu {:.0}s controls={c_ok}",
            t.elapsed().as_secs_f64()
        );
        controls &= g_ok && c_ok;
        assert_eq!(c.len(), g.len());
        for ((name, c), (_, g)) in c.iter().zip(&g) {
            let gap = (g - c).abs();
            let miss = gap.is_nan() || gap > BAR;
            total += 1;
            over += usize::from(miss);
            worst = worst.max(gap);
            println!(
                "{name}: cpu {c:.6} gpu {g:.6} gap {gap:.6}{}",
                if miss { " OVER" } else { "" }
            );
        }
    }
    let pass = over == 0 && controls;
    println!(
        "{}: {total} values, {over} over, worst {worst:.6}, controls {controls}",
        if pass { "PASS" } else { "FAIL" }
    );
    std::process::exit(i32::from(!pass));
}
