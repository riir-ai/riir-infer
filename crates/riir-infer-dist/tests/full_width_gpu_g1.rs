//! Plan 641 (riir-infer issue 1263 T1) — the kernel seam's width-identity
//! pins on the synthetic Bonsai-2 fixture (REAL GPU, no real model): the
//! block-width range body at W_c = the whole prompt vs the same rows
//! through narrower block calls. This is the design premise the T0 curve,
//! the T3 parity cell and the T4 A/B all stand on; if a gate here ever
//! reds, the premise is dead and the lane stops (record, never retune).
//!
//! Widths stay ≤ the Bench-709 cap on purpose: the pin decides
//! WIDTH-IDENTITY, not the cap lift (the >4096 arm is exercised by the T3
//! cell on the real model, gated on the re-bout baseline). The synth
//! context is 2048, so a 512-token prompt supports widths 512/256/128.
//!
//! Observables (the range protocol's contract): a NON-last stage returns
//! every row's post-window hidden state — the rows pin rides layers
//! [0, 2) of the 4-layer synth model, the same path the wire's prefill
//! frames carry. The LAST (full) stage returns only the final row's
//! logits (`want_logits=true` on the final block) — the logits pin rides
//! the full range.
//!
//! ⚠ POSTURE: this pin arms the DEMOTED serving posture IN-TEST (the four
//! demote envs) and REFUSES to run at the promoted one. Founding-run
//! findings (amo Metal, synth fixture, pre-existing stack behavior this
//! pin uncovered — NOT the plan-641 seam, which only moves the width
//! admission):
//! 1. the PROMOTED tensor-arm stack SEGFAULTS on the synth fixture's
//!    `prefill_range_chunk` shapes (any env combination that leaves
//!    `RIIR_DIST_METAL_TENSOR` armed — `.issues/1264` owns the repro);
//! 2. the DEMOTED posture is stable but its FULL-range logits are
//!    nondeterministic run-to-run (~1 ULP on fresh stages) — the same-ladder
//!    bit-determinism assertion was REFUTED and is NOT gated here;
//! 3. cross-width logits drift ~1.9e-5 through the attention layer, with
//!    greedy top-1 agreeing — the block posture is a LOSSY-vs-vehicle
//!    surface at this scale, exactly the class plan 641 §5's KL check +
//!    the T4 retention treatment exist for.
//! What the pin DOES gate (the measured-true law): (a) the DeltaNet-layer
//! rows are BIT-IDENTICAL across block widths — the wire payload is
//! width-invariant, the load-bearing premise; (b) greedy top-1 agreement
//! across widths (a forked greedy stream is the failure that matters);
//! with the max logit drift DISCLOSED on every run, never folded into a
//! pass.
//!
//! ```sh
//! CARGO_TARGET_DIR=/tmp/i1263 cargo test -p riir-infer-dist --release \
//!   --features gpu,dist_full_width --test full_width_gpu_g1
//! ```

#![cfg(all(feature = "gpu", feature = "dist_full_width"))]

#[path = "../../../tests/common/synth_bonsai2.rs"]
mod synth;

use std::sync::Arc;

use riir_infer_core::deltanet::{QwenDeltaNetTernaryWeights, WeightScope};
use riir_infer_core::multi_host::LayerRange;
use riir_infer_core::types::Config;
use riir_infer_dist::argmax_first;
use riir_infer_dist::stage::{ArtifactIdentity, StageCompute};
use riir_infer_dist::stage_gpu::TernaryGpuStage;

const PROMPT_LEN: usize = 512;
const VOCAB: u32 = 256;

/// `name` must be unique per call site: `write_tmp` keys on pid only, and
/// the tests in this binary run concurrently (the shared-temp-path class).
fn load(name: &str) -> (Config, Arc<QwenDeltaNetTernaryWeights>, ArtifactIdentity) {
    let bytes = synth::build_gguf(
        &synth::synth_metadata(false),
        &synth::synth_tensors_bonsai2(),
    );
    let path = synth::write_tmp(name, &bytes);
    let (mut c, w) =
        riir_infer_core::gguf_loader::load_qwen_deltanet_ternary_weights_gguf_scoped(&path, |c| {
            WeightScope::full(c.n_layer)
        })
        .expect("load synth");
    // The loader's context-sized default exceeds what this pin needs; clamp
    // to the pin's span (the Issue-994 VRAM-gate precedent).
    c.block_size = PROMPT_LEN;
    let id = ArtifactIdentity::of_gguf(&path).expect("identity");
    let _ = std::fs::remove_file(&path);
    (c, Arc::new(w), id)
}

fn prompt() -> Vec<u32> {
    (0..PROMPT_LEN)
        .map(|i| ((i * 13 + 7) % VOCAB as usize) as u32)
        .collect()
}

/// One ladder of block calls on a fresh NON-last stage (range [0, 2)),
/// capturing every call's rows (the stage overwrites its out scratch per
/// call — `*out =` the readback). Returns the prompt's whole row matrix.
fn run_rows(
    config: &Config,
    w: &Arc<QwenDeltaNetTernaryWeights>,
    id: ArtifactIdentity,
    p: &[u32],
    blocks: &[usize],
) -> Vec<f32> {
    let mut s = TernaryGpuStage::new(config, w.clone(), LayerRange::new(0, 2), id).unwrap();
    let empty: [f32; 0] = [];
    let mut scratch = Vec::new();
    let mut total = Vec::new();
    let mut pos = 0usize;
    for &b in blocks {
        let b = b.min(p.len() - pos);
        s.prefill_chunk(&p[pos..pos + b], &empty, pos, p.len(), false, &mut scratch);
        total.extend_from_slice(&scratch);
        pos += b;
    }
    total
}

/// One ladder of block calls on a fresh FULL-range stage; only the FINAL
/// block runs at `want_logits=true` (the tail contract) — its logits are
/// the return value.
fn run_logits(
    config: &Config,
    w: &Arc<QwenDeltaNetTernaryWeights>,
    id: ArtifactIdentity,
    p: &[u32],
    blocks: &[usize],
) -> Vec<f32> {
    let n = config.n_layer as u32;
    let mut s = TernaryGpuStage::new(config, w.clone(), LayerRange::full(n), id).unwrap();
    let empty: [f32; 0] = [];
    let mut scratch = Vec::new();
    let mut logits = Vec::new();
    let mut pos = 0usize;
    for (i, &b) in blocks.iter().enumerate() {
        let b = b.min(p.len() - pos);
        let last = i == blocks.len() - 1;
        s.prefill_chunk(&p[pos..pos + b], &empty, pos, p.len(), last, &mut scratch);
        if last {
            logits = scratch.clone();
        }
        pos += b;
    }
    logits
}

#[test]
fn full_width_rows_are_bit_identical_across_block_widths() {
    // ⚠ The DEMOTED serving posture, armed BEFORE any stage construction
    // (the setters read env at construction and the f16b route compiles
    // before the pipelines — the stage_gpu construction order). Edition
    // 2024: set_var is unsafe; this binary carries exactly one test, so
    // no sibling test can race the process env. See the module doc for
    // WHY the promoted posture is refused here (issue 1264's segfault).
    // SAFETY: single-test binary; no other thread reads these before the
    // stage constructors do below.
    unsafe {
        std::env::set_var("RIIR_DIST_METAL_TENSOR", "0");
        std::env::set_var("RIIR_DIST_METAL_TENSOR_RELAXED", "0");
        std::env::set_var("RIIR_DIST_PREFILL_ATTN_TENSOR", "0");
        std::env::set_var("RIIR_PREFILL_F16B", "0");
    }

    let (config, w, id) = load("riir_gpu_fw_width");
    let p = prompt();
    assert_eq!(p.len(), PROMPT_LEN);

    // Reference: one block = the whole prompt (arm A width).
    let ref_rows = run_rows(&config, &w, id, &p, &[PROMPT_LEN]);
    let ref_logits = run_logits(&config, &w, id, &p, &[PROMPT_LEN]);
    assert_eq!(ref_rows.len(), PROMPT_LEN * config.n_embd);
    assert_eq!(
        ref_logits.len(),
        VOCAB as usize,
        "the final block's want_logits call returns the last row's logits"
    );
    let ref_top1 = argmax_first(&ref_logits);

    // Narrower ladders: the SAME rows through 2 and 4 calls, and the same
    // final block at want_logits=true after narrower block state carries.
    for blocks in [&[256usize, 256][..], &[128, 128, 128, 128][..]] {
        let tag = format!("blocks {blocks:?}");
        let rows = run_rows(&config, &w, id, &p, blocks);
        assert_eq!(rows.len(), ref_rows.len(), "{tag}: row count");
        for (i, (a, b)) in rows.iter().zip(&ref_rows).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{tag}: row word #{i} not bit-identical to the full-width call"
            );
        }
        let logits = run_logits(&config, &w, id, &p, blocks);
        assert_eq!(logits.len(), VOCAB as usize, "{tag}: logits shape");
        let top1 = argmax_first(&logits);
        assert_eq!(top1, ref_top1, "{tag}: greedy argmax forked across widths");
        // Drift disclosure: never folded into a pass.
        let drift = logits
            .iter()
            .zip(&ref_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[{tag}] max |logit drift| vs full-width = {drift:.3e} (top-1 {top1} agreed)");
    }
}
