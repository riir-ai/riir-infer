//! Issue 1327 — stages built by one `GpuPlant` share a single device copy of
//! the weights. Two properties: sibling streams never see each other's state,
//! and a further stage allocates no weights.
//!
//! One test on purpose: the allocation count is process-global, so a second
//! test in this binary would make it race.

#![cfg(feature = "gpu")]

#[path = "../../../tests/common/synth_bonsai2.rs"]
mod synth;

use riir_infer_core::deltanet::WeightScope;
use riir_infer_core::multi_host::LayerRange;
use riir_infer_dist::pd_driver::{CpuPlant, GpuPlant, StagePlant};
use riir_infer_dist::stage::StageCompute;
use riir_infer_dist::stage_gpu::TernaryGpuStage;
use riir_infer_gpu::cubecl_runtime::CubeCLContext;

fn allocs() -> u64 {
    let ctx = CubeCLContext::new().expect("gpu");
    ctx.client()
        .memory_usage()
        .expect("memory usage")
        .number_allocs
}

/// Feed `prompt` one token at a time to every stage in turn; return the last
/// logits of each, as bits.
fn interleaved(stages: &mut [TernaryGpuStage], prompts: &[&[u32]]) -> Vec<Vec<u32>> {
    let mut last = vec![Vec::new(); stages.len()];
    for pos in 0..prompts[0].len() {
        for ((s, p), out) in stages.iter_mut().zip(prompts).zip(&mut last) {
            *out = s
                .step(p[pos], pos, &[])
                .iter()
                .map(|v| v.to_bits())
                .collect();
        }
    }
    last
}

#[test]
fn plant_stages_share_weights_but_not_state() {
    let bytes = synth::build_gguf(
        &synth::synth_metadata(false),
        &synth::synth_tensors_bonsai2(),
    );
    let path = synth::write_tmp("pd-gpu-shared.gguf", &bytes);
    let cpu = CpuPlant::load_scoped(&path, 64, |c| WeightScope::full(c.n_layer)).expect("load");
    let _ = std::fs::remove_file(&path);
    let range = LayerRange::full(cpu.n_layer());
    let a: &[u32] = &[7, 13, 42, 100, 5, 11];
    let b: &[u32] = &[9, 2, 11, 5, 100, 42];

    // One plant per stage: private weights, the reference.
    let mut want = Vec::new();
    for p in [a, b] {
        let mut own = [GpuPlant::new(cpu.clone()).build_range(range).expect("own")];
        want.extend(interleaved(&mut own, &[p]));
    }

    let plant = GpuPlant::new(cpu);
    let n0 = allocs();
    let first = plant.build_range(range).expect("first");
    let n1 = allocs();
    let second = plant.build_range(range).expect("second");
    let n2 = allocs();

    let got = interleaved(&mut [first, second], &[a, b]);
    assert_ne!(got[0], got[1], "the prompts must separate the streams");
    assert_eq!(
        got, want,
        "a shared-weight stage diverged from a private one"
    );
    assert!(
        n2 - n1 < n1 - n0,
        "the second stage allocated {} buffers, the first {}: the weights were uploaded again",
        n2 - n1,
        n1 - n0
    );
}
