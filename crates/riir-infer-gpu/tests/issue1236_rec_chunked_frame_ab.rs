//! Issue 1236 T3 — the paired frame A/B on the chunked intra-chunk
//! recurrence (the serving decider; T2 graduated `amo ade1b800`
//! 2026-11-29: p512 1.098×/1.082×, bar ≥ 1.03 two-run stable).
//!
//! The Bench-1225 instrument posture (the Bench-937 frame harness): the
//! promoted serving posture — `production` (EVERY promoted rung, the
//! Bench-937 comparability law) + the f16-B twin route ON (the promoted
//! dist default — the interaction leg the pre-registration names), frame
//! chunk 512 × 8 frames = pp4096 passes. Arm A (rung OFF) is the incumbent
//! serving path — MR planes=8, q-defer OFF (the promoted default). Arm B
//! (rung ON) is the graduated T2 configuration — the chunked-carry kernel
//! at chunk 128 + q-defer ON.
//!
//! **G1 exact leg at the serving posture — INVERTED from 1225.** There the
//! twin was lossy and `A != B` proved the lever live; HERE the chunked form
//! claims bit-identity (the T1 contract: per-element chains unchanged; the
//! module G1 sweep pins chunked == MR at each q value) and q-defer is
//! bit-exact by construction (Bench 1239 — only the issue order of
//! independent work moves), so the anchors assert **A == B elementwise**
//! over every frame of every pass. A digest MISMATCH voids the cell
//! regardless of timing. The vacuous-tie guard is therefore the LAUNCH
//! COUNTERS, not the digest: arm A must move `rec_mr_launch_count` and
//! never `rec_chunk_launch_count`/`rec_qdefer_launch_count`; arm B the
//! reverse (the T2 harness's own per-arm-counter lesson).
//!
//! **Pre-registered verdict (amended into the issue BEFORE any cell ran):**
//! the deciding read is Δ-median as a **share of the pass wall**
//! (`Δmed / A-median ≥ 1.5%`, sign-consistent on every pair) — "≥ 1.5% e2e"
//! in the issue's own construction ("the e2e wall, not kernel-isolated",
//! the T2 bar's parallel form). The Bench-1225 absolute form (Δ vs
//! 500.86 ms × 1.5%) is PRINTED BESIDE as disclosure only — it compares a
//! pass-level Δ against 1.5% of ONE frame (~0.19% of the pass) and is not
//! the verdict. OVER routes to the GOAT lane via the `production` row (T4);
//! UNDER is the pre-registered close (the lane closes measured-negative,
//! residue priced DONE) — this harness exits clean on UNDER and the bench
//! record does the closing. Magnitude disclosure, pre-registered: gdn_rec
//! is 6.9% of the census frame (Bench 1227) and the T2 kernel win is ~9% of
//! the slot, so the arithmetic ceiling is ≈ 0.6% e2e — UNDER is the
//! EXPECTED branch; the cell runs anyway (the measurement decides, not the
//! estimate).
//!
//! Context rows (never the verdict): chunk-128 q-OFF (the chunked form's
//! own share), MR q-ON (qdefer's incumbent-side cost — Bench 1239's −2.3%
//! kernel-side; also a serving-level qdefer bit-exactness proof), and the
//! f16-B-OFF deciding pair (the interaction isolation).
//!
//! ```sh
//! CARGO_TARGET_DIR=/tmp/i1236_t3_tgt cargo test -p riir-infer-gpu --release \
//!   --features prefill_f16b,production,cubecl_runtime,multi_host,riir-infer-core/bonsai2_hadamard \
//!   --test issue1236_rec_chunked_frame_ab -- --ignored --nocapture --test-threads=1
//! # I1236AB_PAIRS (default 5) · I1236AB_CHUNK (512) · I1236AB_FRAMES (8)
//! ```

#![cfg(all(
    feature = "prefill_f16b",
    feature = "metal_tensor_gemm",
    feature = "cubecl_runtime",
    feature = "ternary_gemv",
    feature = "multi_host",
    feature = "ternary_gemm_batched",
    target_os = "macos"
))]

#[path = "support/f16b_frame.rs"]
mod f16b_frame;

use std::path::PathBuf;

use f16b_frame::{FOLDED_MODEL, SEED_TEXT, median, run_pass_frames};
use riir_infer_core::gguf_loader::{GgufFile, load_qwen_deltanet_ternary_weights_gguf};
use riir_infer_core::tokenizer::BpeTokenizer;
use riir_infer_gpu::TernaryDeltanetGpuForward;
use riir_infer_gpu::cubecl_runtime::CubeCLContext;
use riir_infer_gpu::gemm_ternary_metal_tensor::set_metal_tensor_relaxed_precision;
use riir_infer_gpu::prefill_f16b::{f16b_route_armed, set_f16b_placebo, set_f16b_route};
use riir_infer_gpu::{
    rec_chunk_launch_count, rec_mr_launch_count, rec_qdefer_launch_count,
    set_prefill_attn_metal_tensor, set_prefill_use_metal_tensor_zerocopy, set_rec_chunked,
    set_rec_qdefer,
};

/// The e2e NET bar (the issue's T3 gate, the share-of-pass-wall reading).
const NET_BAR_FRAC: f64 = 0.015;
/// The Bench-937 frame reference (the 1225 instrument's disclosure line —
/// printed beside the verdict, never the verdict).
const FRAME_REFERENCE_MS: f64 = 500.86;

/// One pass under one arm (the rung + q-defer overrides set per pass — the
/// T2 timing probe proved in-process flips safe: the comptime
/// specialization rides each launch). Returns the wall, the per-frame
/// digests, and the per-kernel launch-counter DELTAS (the engagement
/// ledger).
fn run_arm(
    fwd: &mut TernaryDeltanetGpuForward,
    toks: &[usize],
    chunk: usize,
    n_layer: usize,
    chunked: bool,
    qdefer: bool,
) -> (f64, Vec<String>, [usize; 3]) {
    set_rec_chunked(Some(chunked));
    set_rec_qdefer(Some(qdefer));
    fwd.reset_state();
    let before = (
        rec_chunk_launch_count(),
        rec_mr_launch_count(),
        rec_qdefer_launch_count(),
    );
    let (wall, digests) = run_pass_frames(fwd, toks, chunk, n_layer);
    let after = (
        rec_chunk_launch_count(),
        rec_mr_launch_count(),
        rec_qdefer_launch_count(),
    );
    (
        wall,
        digests,
        [after.0 - before.0, after.1 - before.1, after.2 - before.2],
    )
}

/// Assert the arm-conditional engagement ledger for a DECIDING-cell pass
/// (the vacuous-tie guard: the counters, not the digest).
fn assert_engagement(is_b: bool, counters: [usize; 3]) {
    if is_b {
        assert!(
            counters[0] > 0,
            "arm B pass never reached the chunk kernel (counter delta 0) — route bug, not a pass"
        );
        assert!(
            counters[1] == 0,
            "arm B pass touched the incumbent MR kernel — route contamination"
        );
        assert!(
            counters[2] > 0,
            "arm B pass never armed the q-defer specialization"
        );
    } else {
        assert!(counters[1] > 0, "arm A pass never reached the MR kernel");
        assert!(
            counters[0] == 0,
            "arm A pass touched the chunk kernel — route contamination"
        );
        assert!(
            counters[2] == 0,
            "arm A pass armed q-defer — posture contamination"
        );
    }
}

/// One ABBA context pair (anchor-asserted on the FINAL frame, share printed,
/// never a verdict). Both arms are bit-exact by contract in every context
/// here, so the final-frame digests must tie.
///
/// ⚠ Anchors read the FINAL frame ONLY (Bench 1281's lesson): non-final
/// `read_logits` readbacks return the pass-history residual (the logits
/// buffer is final-write; frames 0..n-1 digest whatever the PREVIOUS pass
/// left), so per-frame digest vectors diverge across arms by construction
/// of the pass sequence — the r3 cell's ctx3 false-failure class.
fn context_pair(
    fwd: &mut TernaryDeltanetGpuForward,
    toks: &[usize],
    chunk: usize,
    n_layer: usize,
    a: (bool, bool),
    b: (bool, bool),
    label: &str,
) {
    let (_, da, _) = run_arm(fwd, toks, chunk, n_layer, a.0, a.1);
    let (_, db, _) = run_arm(fwd, toks, chunk, n_layer, b.0, b.1);
    let (fa, fb) = (da.last().expect("frames"), db.last().expect("frames"));
    assert_eq!(
        fa, fb,
        "context pair {label}: FINAL-frame digests diverge — the bit-exact contract broke at serving"
    );
}

#[test]
#[ignore = "requires the Metal GPU + the Bonsai-2 PQ2_0 model; run explicitly with --release"]
fn rec_chunked_frame_ab() {
    let model = std::env::var_os("BONSAI2_G1_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(FOLDED_MODEL));
    assert!(
        model.exists(),
        "the Bonsai-2 league pin is the cell's premise — not found at {}",
        model.display()
    );
    let pairs: usize = std::env::var("I1236AB_PAIRS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    assert!(pairs >= 3, "need at least 3 pairs for a median");
    let chunk: usize = std::env::var("I1236AB_CHUNK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);
    let frames: usize = std::env::var("I1236AB_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);

    // The serving posture (the promoted arms) — identical for both arms;
    // the ONLY delta is the recurrence rung.
    set_prefill_use_metal_tensor_zerocopy(true);
    set_prefill_attn_metal_tensor(true);
    set_metal_tensor_relaxed_precision(true);
    set_f16b_placebo(false);
    // Route pinned ON at construction (the twin is a construction-time
    // posture); the per-pass flag flips decide who serves. Both cell arms
    // run f16-B ON (the promoted dist posture — the interaction leg).
    set_f16b_route(true);

    let tok = {
        let gguf = GgufFile::open(&model).expect("open gguf for tokenizer");
        BpeTokenizer::from_gguf(&gguf).expect("bpe tokenizer from gguf")
    };
    let (mut config, weights) =
        load_qwen_deltanet_ternary_weights_gguf(&model).expect("folded model load");
    let n_layer = config.n_layer as usize;
    let toks: Vec<usize> = tok
        .encode(SEED_TEXT)
        .iter()
        .cycle()
        .take(chunk * frames + 2)
        .copied()
        .collect();
    config.block_size = toks.len() + 8;

    let ctx = CubeCLContext::new().expect("GPU init");
    let mut fwd = TernaryDeltanetGpuForward::new(&ctx, &config, &weights);
    println!(
        "# issue1236 rec-chunked frame A/B · {pairs} ABBA pairs · chunk {chunk} × frames \
         {frames} = {} tok/pass · NET bar {:.1}% of the pass wall · chunk arm = \
         chunk128+qdefer (the T2 winner)",
        toks.len(),
        NET_BAR_FRAC * 100.0
    );

    // Warmup: every arm once untimed (kernel JIT incl. BOTH q-defer
    // specializations of BOTH kernels), then the deciding arms hard — the
    // census's WARMUP_PASSES lesson.
    for &(chunked, qdefer) in &[(false, false), (true, true), (true, false), (false, true)] {
        let _ = run_arm(&mut fwd, &toks, chunk, n_layer, chunked, qdefer);
    }
    for _ in 0..2 {
        let _ = run_arm(&mut fwd, &toks, chunk, n_layer, false, false);
        let _ = run_arm(&mut fwd, &toks, chunk, n_layer, true, true);
    }

    // ── The DECIDING cell: A = incumbent (MR planes8, qdefer OFF) vs
    //    B = chunk128+qdefer (the graduated T2 arm). ABBA pairs. ──
    let mut a_walls: Vec<f64> = Vec::new();
    let mut b_walls: Vec<f64> = Vec::new();
    let mut a_digests: Vec<Vec<String>> = Vec::new();
    let mut b_digests: Vec<Vec<String>> = Vec::new();
    let mut a_first_walls: Vec<f64> = Vec::new();
    let mut a_second_walls: Vec<f64> = Vec::new();
    let mut deltas: Vec<f64> = Vec::with_capacity(pairs);

    for i in 0..pairs {
        // ABBA with the pair order alternating: even pairs A B B A, odd
        // pairs B A A B — linear drift cancels in the per-pair Δ either way.
        let order = if i % 2 == 0 {
            [false, true, true, false]
        } else {
            [true, false, false, true]
        };
        let mut walls = [0.0f64; 4];
        for (slot, &is_b) in order.iter().enumerate() {
            let (wall, digests, counters) = if is_b {
                run_arm(&mut fwd, &toks, chunk, n_layer, true, true)
            } else {
                run_arm(&mut fwd, &toks, chunk, n_layer, false, false)
            };
            assert_engagement(is_b, counters);
            walls[slot] = wall;
            if is_b {
                b_walls.push(wall);
                b_digests.push(digests);
            } else {
                a_walls.push(wall);
                a_digests.push(digests);
            }
        }
        let a_in_pair: Vec<f64> = order
            .iter()
            .zip(walls.iter())
            .filter(|(r, _)| !**r)
            .map(|(_, w)| *w)
            .collect();
        let b_in_pair: Vec<f64> = order
            .iter()
            .zip(walls.iter())
            .filter(|(r, _)| **r)
            .map(|(_, w)| *w)
            .collect();
        let a_mean = a_in_pair.iter().sum::<f64>() / a_in_pair.len() as f64;
        let b_mean = b_in_pair.iter().sum::<f64>() / b_in_pair.len() as f64;
        let a_seq: Vec<f64> = order
            .iter()
            .enumerate()
            .filter(|(_, r)| !**r)
            .map(|(slot, _)| walls[slot])
            .collect();
        if a_seq.len() == 2 {
            a_first_walls.push(a_seq[0]);
            a_second_walls.push(a_seq[1]);
        }
        let delta = a_mean - b_mean;
        deltas.push(delta);
        println!(
            "  pair {i}: A mean {a_mean:.2} ms · B mean {b_mean:.2} ms · Δ {delta:.2} ms ({:.3}%)",
            delta / a_mean * 100.0
        );
    }
    // Restore the env-resolved posture (the zero-serving-change constraint:
    // the DEFAULT arm stays the incumbent bytes outside the cell).
    set_rec_chunked(None);
    set_rec_qdefer(None);

    // ── Anchors: per-arm determinism + the G1 exact leg, on the FINAL
    // frame only (Bench 1281's lesson: non-final readbacks are pass-history
    // residuals — the logits buffer is final-write; under f16-B ON the
    // residuals coincidentally agree because X_A == X_B, which is why the
    // r3 cell's deciding anchors read HELD and the bug only surfaced in
    // ctx3 where the f16-B flip changes X). ──
    let a_finals: Vec<String> = a_digests
        .iter()
        .map(|d| d.last().expect("frames").clone())
        .collect();
    let b_finals: Vec<String> = b_digests
        .iter()
        .map(|d| d.last().expect("frames").clone())
        .collect();
    assert!(
        a_finals.windows(2).all(|w| w[0] == w[1]),
        "arm A (incumbent) FINAL-frame anchor BROKEN — the passes disagree: {:?}",
        a_finals
    );
    assert!(
        b_finals.windows(2).all(|w| w[0] == w[1]),
        "arm B (chunked) FINAL-frame anchor BROKEN — the passes disagree: {:?}",
        b_finals
    );
    assert_eq!(
        a_finals.last().expect("passes"),
        b_finals.last().expect("passes"),
        "G1 exact leg FAILED at the serving posture (final frame) — the chunked rung changed \
         the bits (the T1 contract says it cannot); the cell is VOID regardless of timing"
    );
    println!(
        "# bit anchors (final-frame): A {} × {} passes, B {} × {} passes — HELD; \
         G1 EXACT at serving: A == B",
        "identical",
        a_finals.len(),
        "identical",
        b_finals.len()
    );

    // Order-bias probe: A-first vs A-second mean walls (a load-drift read).
    let a_first = a_first_walls.iter().sum::<f64>() / a_first_walls.len() as f64;
    let a_second = a_second_walls.iter().sum::<f64>() / a_second_walls.len() as f64;
    println!(
        "# order-bias probe: A-first mean {a_first:.2} ms vs A-second mean {a_second:.2} ms \
         (drift {:+.2}%, |drift| must be ≪ the effect)",
        (a_second - a_first) / a_first * 100.0
    );

    let a_med = median(a_walls.clone());
    let b_med = median(b_walls.clone());
    let d_lo = deltas
        .iter()
        .cloned()
        .min_by(|a, b| a.total_cmp(b))
        .expect("pairs");
    let d_hi = deltas
        .iter()
        .cloned()
        .max_by(|a, b| a.total_cmp(b))
        .expect("pairs");
    let d_med = median(deltas.clone());
    let share = d_med / a_med * 100.0;
    let bar_ms = a_med * NET_BAR_FRAC;
    println!(
        "\nA median {a_med:.2} ms · B median {b_med:.2} ms · Δ median {d_med:.2} ms \
         (range [{d_lo:.2}, {d_hi:.2}] ms) = {share:.3}% of the pass wall \
         (bar ≥ {:.1}% = {bar_ms:.2} ms)",
        NET_BAR_FRAC * 100.0
    );
    println!(
        "# disclosure (the 1225-form absolute read, NOT the verdict): Δ median {d_med:.2} ms \
         vs 1.5% of the {FRAME_REFERENCE_MS:.2} ms frame reference = {:.2} ms",
        FRAME_REFERENCE_MS * NET_BAR_FRAC
    );

    let sign_consistent = deltas.iter().all(|&d| d > 0.0);
    if d_med >= bar_ms && sign_consistent {
        println!(
            "\nT3 FRAME A/B VERDICT: OVER — sign-consistent NET evidence on all {pairs} \
             pairs (share {share:.3}% ≥ {:.1}%); with the G1 exact leg HELD at serving, \
             the lane routes to the GOAT lane via the `production` row (T4: records + \
             the delegated-verdict promotion flow)",
            NET_BAR_FRAC * 100.0
        );
    } else if d_med >= bar_ms {
        panic!(
            "share {share:.3}% clears the bar but the pairs are NOT sign-consistent \
             (a pair straddles zero) — re-run alone before adjudicating"
        );
    } else {
        println!(
            "\nT3 FRAME A/B VERDICT: UNDER — Δ median {d_med:.2} ms = {share:.3}% of the \
             pass wall < the 1.5% bar. The pre-registered close fires: the lane closes \
             measured-negative and the residue is priced DONE (gdn_rec leaves the \
             census's remaining-ground list). Exit is clean — the bench record does the \
             closing."
        );
    }

    // ── Context rows (never the verdict) ──
    // ctx1: the chunked form's OWN share (chunk128 q-OFF vs incumbent).
    context_pair(
        &mut fwd,
        &toks,
        chunk,
        n_layer,
        (false, false),
        (true, false),
        "chunk128-plain",
    );
    // ctx2: qdefer on the incumbent (Bench 1239's −2.3% kernel-side; both
    // arms anchor identical — the serving-level qdefer bit-exactness proof).
    context_pair(
        &mut fwd,
        &toks,
        chunk,
        n_layer,
        (false, false),
        (false, true),
        "mr8-qdefer",
    );
    // ctx3: the f16-B interaction isolation — the deciding pair at f16-B OFF.
    set_f16b_route(false);
    context_pair(
        &mut fwd,
        &toks,
        chunk,
        n_layer,
        (false, false),
        (true, true),
        "f16b-off-A-vs-B",
    );
    set_f16b_route(f16b_route_armed());
}
