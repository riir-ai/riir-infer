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
//! ⚠ POSTURE: this binary carries ONE test with THREE sequential legs, each
//! pinning the law at its own posture (the env setters read at stage
//! construction; stages are built AFTER each leg's env block — Edition 2024
//! set_var is unsafe, safe here because the legs are sequential in one fn).
//! The i1335 census/release env is read FRESH per reset (no OnceLock), so
//! leg 3 arms and disarms it inside its own span.
//!
//! Leg 1 — the DEMOTED posture (all four demote envs). Founding-run findings
//! (amo Metal, synth fixture, pre-existing stack behavior this pin uncovered
//! — NOT the plan-641 seam, which only moves the width admission): the
//! DEMOTED posture is stable but its FULL-range logits are nondeterministic
//! run-to-run (~1 ULP on fresh stages) — the same-ladder bit-determinism
//! assertion was REFUTED and is NOT gated; and the cross-width logits drift
//! through the attention layer, with greedy top-1 agreeing — the block
//! posture is a LOSSY-vs-vehicle surface at this scale, exactly the class
//! plan 641 §5's KL check + the T4 retention treatment exist for. (The
//! founding ~1.9e-5 drift figure was measured on the ILLEGAL mixed fixture
//! the segfault investigation exposed — the folded fixture below reads
//! drift 0.0 across widths; the disclosure line still prints on every run.)
//!
//! Leg 2 — the PROMOTED stack (all four envs cleared). The founding SEGFAULT
//! (any env combination leaving `RIIR_DIST_METAL_TENSOR` armed) was
//! ROOT-CAUSED + FIXED under `.issues/1264` T2 (the fixture mixed halves:
//! unfolded metadata over the folded escape-set tensors → the loader's zero
//! dummy ternary a/b reached the zero-copy arm → a zero-byte Metal buffer →
//! NIL wrapped unchecked → UB; the sink now refuses degenerate matrices and
//! nil allocations typed, and the fixture is the folded pair). Leg 2 pins
//! the SAME law at the promoted posture — the crash posture is now a green
//! run, and a regression back to a crash reds here first.
//!
//! What each leg gates (the measured-true law): (a) the DeltaNet-layer rows
//! are BIT-IDENTICAL across block widths — the wire payload is
//! width-invariant, the load-bearing premise; (b) greedy top-1 agreement
//! across widths (a forked greedy stream is the failure that matters);
//! with the max logit drift DISCLOSED on every run, never folded into a
//! pass. Cross-POSTURE numerics are a different surface — no leg asserts
//! against the other.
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
/// the legs in this test run sequentially (still keyed apart for clarity).
/// The FOLDED pair (issue 1264 T2): `synth_metadata(true)` +
/// `synth_tensors_bonsai2()` — the folded Bonsai-2 tensor set (dense BF16
/// a/b escape set) is a FOLDED-file feature, and the folded metadata is
/// what makes the loader accept it as one legal file. The founding run
/// mixed halves (`synth_metadata(false)` over the folded tensors), which
/// parked the loader's zero dummy ternary a/b on the UNFOLDED path — the
/// crash root cause. The wire serves folded models, so folded is also the
/// posture the width-identity premise is for.
fn load(name: &str) -> (Config, Arc<QwenDeltaNetTernaryWeights>, ArtifactIdentity) {
    let bytes = synth::build_gguf(
        &synth::synth_metadata(true),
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

/// One leg of the pin: the width-identity law at the CURRENT process
/// posture. The caller sets the posture envs BEFORE calling (the setters
/// read at stage construction — every stage below is constructed fresh).
fn width_identity_leg(config: &Config, w: &Arc<QwenDeltaNetTernaryWeights>, id: ArtifactIdentity) {
    let p = prompt();
    assert_eq!(p.len(), PROMPT_LEN);

    // Reference: one block = the whole prompt (arm A width).
    let ref_rows = run_rows(config, w, id, &p, &[PROMPT_LEN]);
    let ref_logits = run_logits(config, w, id, &p, &[PROMPT_LEN]);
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
        let rows = run_rows(config, w, id, &p, blocks);
        assert_eq!(rows.len(), ref_rows.len(), "{tag}: row count");
        for (i, (a, b)) in rows.iter().zip(&ref_rows).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{tag}: row word #{i} not bit-identical to the full-width call"
            );
        }
        let logits = run_logits(config, w, id, &p, blocks);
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

/// T4 leg (issue 1264): the ACROSS-STAGES read founding finding 2 named —
/// the IDENTICAL ladder through TWO fresh stage constructions, full-range
/// logits compared BIT-identical (never a drift band; the Issue-940 law).
/// `run_logits` builds a fresh stage per call, so calling it twice with the
/// same blocks IS the fresh-stage pair. Two ladders so both the block state
/// carry and the single-call shape are covered.
fn fresh_stage_determinism_leg(
    config: &Config,
    w: &Arc<QwenDeltaNetTernaryWeights>,
    id: ArtifactIdentity,
) {
    let p = prompt();
    for blocks in [&[PROMPT_LEN][..], &[256usize, 256][..]] {
        let a = run_logits(config, w, id, &p, blocks);
        let b = run_logits(config, w, id, &p, blocks);
        assert_eq!(a.len(), b.len(), "fresh-stage pair: logits shape");
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "fresh-stage logit #{i} not bit-identical across two fresh stages (blocks {blocks:?})"
            );
        }
        eprintln!("[fresh-stage] blocks {blocks:?}: logits bit-identical across two fresh stages");
    }
}

/// i1335 T2 leg — the session-boundary release (armed) changes no bytes:
/// session 0 on a LONG-LIVED stage, then the STAGE SEAM's `reset_state`
/// (with `RIIR_DIST_SESSION_RELEASE=1` — the census + flush + explicit
/// `memory_cleanup` run inside it), then the SAME ladder again. Both
/// sessions' rows must be bit-identical to each other AND to a fresh
/// stage's rows (the released scratch pages return to the driver; the
/// re-allocated session-1 class computes the same bytes — "the release
/// makes the second session behave like the first", pinned). The census
/// line prints on stderr (grep it in the cell receipts; here it is the
/// engagement proof the arm ran).
fn session_release_leg(config: &Config, w: &Arc<QwenDeltaNetTernaryWeights>, id: ArtifactIdentity) {
    let p = prompt();
    let empty: [f32; 0] = [];

    // The fresh-stage reference (the session-0 class).
    let ref_rows = run_rows(config, w, id, &p, &[PROMPT_LEN]);

    let mut s = TernaryGpuStage::new(config, w.clone(), LayerRange::new(0, 2), id).unwrap();
    let mut scratch = Vec::new();
    s.prefill_chunk(&p, &empty, 0, p.len(), false, &mut scratch);
    let session0 = scratch.clone();
    // The armed seam: census + pool release inside reset_state.
    unsafe {
        std::env::set_var("RIIR_DIST_SESSION_RELEASE", "1");
    }
    s.reset_state();
    unsafe {
        std::env::remove_var("RIIR_DIST_SESSION_RELEASE");
    }
    s.prefill_chunk(&p, &empty, 0, p.len(), false, &mut scratch);
    let session1 = scratch.clone();

    assert_eq!(session0.len(), ref_rows.len(), "session 0: row count");
    assert_eq!(session1.len(), ref_rows.len(), "session 1: row count");
    for (i, (a, b)) in session0.iter().zip(&ref_rows).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "session 0 row #{i} not bit-identical to the fresh-stage reference"
        );
    }
    for (i, (a, b)) in session1.iter().zip(&ref_rows).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "session 1 (post-release) row #{i} not bit-identical to the fresh-stage reference"
        );
    }
    eprintln!(
        "[session-release] armed reset: session 0 and session 1 rows bit-identical to the fresh stage ({} rows)",
        ref_rows.len()
    );
}

#[test]
fn full_width_rows_are_bit_identical_across_block_widths() {
    // Edition 2024: set_var/remove_var are unsafe; the legs are sequential
    // in ONE test fn, and every stage constructor below each block reads the
    // env exactly once at construction — no sibling thread races the
    // process env (the binary carries exactly one test).
    //
    // Leg 1 — the DEMOTED posture: the stable control the founding
    // findings 2/3 were measured at.
    unsafe {
        std::env::set_var("RIIR_DIST_METAL_TENSOR", "0");
        std::env::set_var("RIIR_DIST_METAL_TENSOR_RELAXED", "0");
        std::env::set_var("RIIR_DIST_PREFILL_ATTN_TENSOR", "0");
        std::env::set_var("RIIR_PREFILL_F16B", "0");
    }
    {
        let (config, w, id) = load("riir_gpu_fw_width_demoted");
        eprintln!("[leg 1] demoted posture: width-identity law");
        width_identity_leg(&config, &w, id);
        eprintln!(
            "[leg 1] demoted posture: fresh-stage determinism (the founding finding-2 posture)"
        );
        fresh_stage_determinism_leg(&config, &w, id);
    }

    // Leg 2 — the PROMOTED stack (envs cleared = the serving defaults):
    // the founding SEGFAULT posture, green since the issue-1264 T2 fix. The
    // same law holds here; a crash regression reds this leg first.
    unsafe {
        std::env::remove_var("RIIR_DIST_METAL_TENSOR");
        std::env::remove_var("RIIR_DIST_METAL_TENSOR_RELAXED");
        std::env::remove_var("RIIR_DIST_PREFILL_ATTN_TENSOR");
        std::env::remove_var("RIIR_PREFILL_F16B");
    }
    {
        let (config, w, id) = load("riir_gpu_fw_width_promoted");
        eprintln!("[leg 2] promoted stack: width-identity law (the i1264 crash posture)");
        width_identity_leg(&config, &w, id);
        eprintln!("[leg 2] promoted stack: fresh-stage determinism");
        fresh_stage_determinism_leg(&config, &w, id);
    }

    // Leg 3 — i1335 T2: the ARMED session-release seam (the env is read
    // fresh per reset, so this leg arms and disarms inside its own span;
    // legs 1–2 never read it). The byte-identity gate for the release: an
    // armed reset between sessions must not move a single row word.
    {
        let (config, w, id) = load("riir_gpu_fw_session_release");
        eprintln!("[leg 3] armed session-release seam: byte identity across the released boundary");
        session_release_leg(&config, &w, id);
    }
}
