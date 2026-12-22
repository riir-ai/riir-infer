//! Issue 1262 T1d Stage 0 — the ATTN_DECODE pair census: split+combine vs
//! single-workgroup, per-launch marginals at the scored resident posture.
//!
//! Pre-registered as the T1d-flash-decode arm pre-registration row in
//! `.issues/1262_m5ultra_decode_focus_ctx2048_tg128.md` (claim
//! zed-1b6d369a@amo, 2026-12-10). The load-bearing fact the row recorded and
//! this cell measures around: **the Issue-831 split-K arm is DEFAULT-ON**
//! (`RIIR_ATTN_SPLIT_DECODE` unset = enabled, min_pos 512, max_splits 64), so
//! at the scored ctx≈2048 posture the decode path runs the split+combine
//! PAIR (split grid (n_head, n_splits, 1) × head_dim threads + combine grid
//! (n_head, 1, 1)) — 2 launches/layer, 32/tok over 16 attention layers — and
//! NEVER the single-workgroup kernel the T1d verdict's prose named. The T1d
//! R5 strip (Bench 1313, 36.9 µs/launch marginal) priced the PAIR undecomposed.
//!
//! Legs (both at matched depth ≈ ctx, the T1d rewarm method verbatim; the
//! strip = ATTN_SUBSTAGE bit 3, the same R5 the T1d cell ran):
//!   leg A — split arm AT its incumbent default ON  (the shipping posture)
//!   leg B — `set_attn_split_decode(false)`         (the length-gate's own
//!           instrument seam, NOT a demote: the single-workgroup kernel,
//!           half the launches, 6× the per-workgroup KV read)
//!
//! Reads (pre-registered decision content):
//!   1. per-launch marginal floor of each form separately
//!      (Δwall ÷ Δlaunches vs the R0 bookends of the same leg);
//!   2. the pair-overhead arithmetic: the leg-B single kernel's marginal is
//!      the ONE-launch read; leg-A's pair marginal minus it names the
//!      combine+split-partition mass;
//!   3. **ACTUAL vs DISTINCT KV bytes** — the GQA redundancy question. Each
//!      (head, split) workgroup re-reads its KV lane's slice, so ACTUAL
//!      traffic = (n_head/n_kv)× DISTINCT. The leg-B single kernel has the
//!      same ACTUAL traffic (one workgroup per head) but the split kernel's
//!      tile loop is the same scan partitioned — the decisive number is each
//!      form's achieved GB/s against the ~1.7 TB/s in-posture class ON ITS
//!      OWN byte accounting, plus the T1d cross-check: the whole-family
//!      strip marginal here must reproduce Bench 1313's 36.9 µs/launch
//!      (leg A) within the bookend spread, or the window drifted and the
//!      deltas discount.
//!
//! Decision rule (Bench-1312 third form, inherited verbatim): a leg whose
//! marginal read is KERNEL-BOUND (achieved GB/s materially below the box's
//! in-posture streaming class) OPENS the per-head-geometry arm campaign; an
//! OVERLAP-BOUND read CLOSES it. The named arm class (per-head geometry over
//! the n_kv KV lanes) is occupancy-class ⇒ it owes the in-posture
//! toggle-priced screen BEFORE any exclusive GOAT window is spent, whatever
//! this cell reads.
//!
//! MEASUREMENT-ONLY: no arm code, no dispatch changes; the toggle is the
//! incumbent's own A/B setter (`set_attn_split_decode`, the same seam the
//! league harnesses use), restored to the shipping default before every
//! warm and after every row.
//!
//! ## Usage (GPU-exclusive window per the Bench-649 rule; ~8-9 min on Metal)
//!
//! ```bash
//! BONSAI_GGUF=../../../riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf \
//! CARGO_TARGET_DIR=/tmp/i1262s0 cargo test -p riir-infer-gpu \
//!   --release \
//!   --features "cubecl_runtime,ternary_gemv,ternary_gemm_batched,ternary_deltanet_chunked_prefill,ternary_attention_batched_prefill,deltanet_recurrence_rowpar,params_handle_cache,counter_probe,riir-infer-core/bonsai2_hadamard" \
//!   --test i1262_t1d_split_pair_census -- --nocapture --ignored --test-threads=1
//! ```

#![cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_gemv",
    feature = "ternary_gemm_batched",
    target_os = "macos",
    not(debug_assertions)
))]

use std::path::Path;
use std::time::Instant;

use cubecl_wgpu::{LAUNCH_COUNT, reset_dispatch_profile};
use riir_infer_core::gguf_loader::load_qwen_deltanet_ternary_weights_gguf;
use riir_infer_gpu::cubecl_runtime::CubeCLContext;
use riir_infer_gpu::ternary_deltanet_gpu_forward::{
    ATTN_SUBSTAGE_ALL, ATTN_SUBSTAGE_NAMES, DECODE_STAGE_ALL, DECODE_STAGE_NAMES,
    TernaryDeltanetGpuForward, set_attn_split_decode, set_attn_substage_mask,
    set_decode_stage_mask,
};

/// DECODE_STAGE_NAMES index of the attention region (the T1d cell's bit 2).
const BIT_ATTENTION_REGION: u32 = 2;
/// ATTN_SUBSTAGE_NAMES index of the attn_decode cluster (the T1d cell's R5).
const BIT_ATTN_DECODE: u32 = 3;

const GPU_CTX_CLAMP: usize = 4096;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a: &f64, b: &f64| a.partial_cmp(b).expect("no NaN"));
    v[v.len() / 2]
}

fn fnv64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h = (h ^ (*b as u64)) * 0x100000001b3;
    }
    h
}

struct RowResult {
    wall_ms_per_token: f64,
    launches_per_token: f64,
    fingerprint: u64,
}

/// One matched-depth row at a given split-arm posture.
#[allow(clippy::too_many_arguments, reason = "the census row handle set")]
fn run_row(
    name: &str,
    split_on: bool,
    strip_decode: bool,
    ctx_warm: usize,
    bursts: usize,
    laps: usize,
    fwd: &mut TernaryDeltanetGpuForward,
    weights: &riir_infer_core::deltanet::ternary_weights::QwenDeltaNetTernaryWeights,
    vocab: usize,
) -> RowResult {
    // The shipping posture BEFORE the warm (the warm must be real for every
    // row alike); the row's posture is armed only for the laps.
    set_decode_stage_mask(DECODE_STAGE_ALL);
    set_attn_substage_mask(ATTN_SUBSTAGE_ALL);
    set_attn_split_decode(true);

    fwd.reset_state();
    fwd.set_input_token(weights, 1 /* bos */);
    let _ = fwd.forward_token();
    for pos in 1..=ctx_warm {
        let token = (1 + pos * 7) % vocab;
        fwd.set_input_token(weights, token);
        fwd.forward_dispatch_only();
    }
    let logits = fwd.read_logits();
    let seed = logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .expect("logits non-empty");
    fwd.resident_begin(seed, 8);

    // The row's posture + strip.
    set_decode_stage_mask(DECODE_STAGE_ALL);
    set_attn_substage_mask(ATTN_SUBSTAGE_ALL);
    set_attn_split_decode(split_on);
    if strip_decode {
        set_attn_substage_mask(ATTN_SUBSTAGE_ALL & !(1u32 << BIT_ATTN_DECODE));
    }

    let mut walls = Vec::with_capacity(laps);
    let mut launches = Vec::with_capacity(laps);
    for _lap in 0..laps {
        reset_dispatch_profile();
        let launch0 = LAUNCH_COUNT.load(std::sync::atomic::Ordering::Relaxed);
        let t = Instant::now();
        for _ in 0..bursts {
            fwd.resident_enqueue();
        }
        let wall = t.elapsed().as_secs_f64();
        let launch1 = LAUNCH_COUNT.load(std::sync::atomic::Ordering::Relaxed);
        walls.push(wall / bursts as f64);
        launches.push((launch1 - launch0) as f64 / bursts as f64);
    }
    let picks = fwd.resident_harvest(8);
    let fingerprint = fnv64(
        &picks
            .iter()
            .flat_map(|p: &u32| p.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    let r = RowResult {
        wall_ms_per_token: median(&mut walls) * 1000.0,
        launches_per_token: median(&mut launches),
        fingerprint,
    };
    eprintln!(
        "  {:<22} {:>8.3} ms/tok {:>7.0} launch/t fp {:>016x}",
        name, r.wall_ms_per_token, r.launches_per_token, r.fingerprint
    );
    // Restore the shipping posture.
    set_decode_stage_mask(DECODE_STAGE_ALL);
    set_attn_substage_mask(ATTN_SUBSTAGE_ALL);
    set_attn_split_decode(true);
    r
}

#[test]
#[ignore = "GPU census cell; ~8-9 min on a Metal box (2 legs x matched-depth rewarm/lap rows)"]
fn i1262_t1d_split_pair_census() {
    let ctx_warm = env_usize("T1D_CTX_WARM", 2048);
    let bursts = env_usize("T1D_BURSTS", 24);
    let laps = env_usize("T1D_LAPS", 3);

    let model_path = std::env::var("BONSAI_GGUF").unwrap_or_else(|_| {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf")
            .to_string_lossy()
            .into_owned()
    });
    if !Path::new(&model_path).exists() {
        eprintln!("SKIPPED: {model_path} not found");
        return;
    }

    eprintln!("===============================================================");
    eprintln!("  i1262 T1d Stage 0 — attn_decode PAIR census (split ON vs OFF)");
    eprintln!("  model: {model_path}");
    eprintln!("  ctx-warm={ctx_warm} bursts/lap={bursts} laps/row={laps}");
    eprintln!("===============================================================");

    eprintln!("Loading the league 2.5 model (~1-2 min)...");
    let t0 = Instant::now();
    let (mut config, weights) =
        load_qwen_deltanet_ternary_weights_gguf(Path::new(&model_path)).expect("load must succeed");
    config.block_size = config.block_size.min(GPU_CTX_CLAMP);
    eprintln!("Loaded in {:.1}s", t0.elapsed().as_secs_f64());

    let n_head = config.n_head as u64;
    let n_kv = config.n_kv_head as u64;
    let hd = config.head_dim as u64;
    let kvd = n_kv * hd;
    let attn_layers = weights
        .layer_types
        .iter()
        .filter(|lt| **lt != riir_infer_core::types::DeltaNetLayerType::DeltaNet)
        .count();
    let gqa_factor = n_head / n_kv;
    eprintln!(
        "geometry: n_head={n_head} n_kv={n_kv} hd={hd} kvd={kvd} gqa={gqa_factor}x attn_layers={attn_layers}/{}",
        weights.layer_types.len(),
    );
    // DISTINCT f16 KV bytes per layer-token at depth (K+V); ACTUAL = xN
    // gqa_factor (every q head's workgroup reads its lane's slice).
    let distinct_kv_bytes = 2u64 * ctx_warm as u64 * kvd * 2;
    let actual_kv_bytes = distinct_kv_bytes * gqa_factor;

    assert_eq!(
        DECODE_STAGE_NAMES[BIT_ATTENTION_REGION as usize], "attention",
        "DECODE_STAGE_NAMES bit {BIT_ATTENTION_REGION} is not 'attention' — the instrument's region bit moved; fix this cell"
    );
    assert_eq!(
        ATTN_SUBSTAGE_NAMES[BIT_ATTN_DECODE as usize], "attn_decode",
        "ATTN_SUBSTAGE_NAMES bit {BIT_ATTN_DECODE} is not 'attn_decode' — the cluster bits moved; fix this cell"
    );

    let ctx = CubeCLContext::new().expect("Metal ctx");
    assert!(ctx.is_metal_adapter(), "the gate REQUIRES Metal");
    let mut fwd = TernaryDeltanetGpuForward::new(&ctx, &config, &weights);
    eprintln!("GPU ready");
    let vocab = config.vocab_size;

    // ── Leg A: the incumbent split+combine pair (32 launches/tok expected). ──
    eprintln!("─── leg A: split arm ON (the shipping posture) ───");
    let a_r0l = run_row(
        "A R0 ALL (lead)",
        true,
        false,
        ctx_warm,
        bursts,
        laps,
        &mut fwd,
        &weights,
        vocab,
    );
    let a_dec = run_row(
        "A -attn_decode",
        true,
        true,
        ctx_warm,
        bursts,
        laps,
        &mut fwd,
        &weights,
        vocab,
    );
    let a_r0z = run_row(
        "A R0 ALL (trail)",
        true,
        false,
        ctx_warm,
        bursts,
        laps,
        &mut fwd,
        &weights,
        vocab,
    );

    // ── Leg B: the single-workgroup kernel via the incumbent's own seam. ──
    eprintln!("─── leg B: split arm OFF (single-workgroup kernel) ───");
    let b_r0l = run_row(
        "B R0 ALL (lead)",
        false,
        false,
        ctx_warm,
        bursts,
        laps,
        &mut fwd,
        &weights,
        vocab,
    );
    let b_dec = run_row(
        "B -attn_decode",
        false,
        true,
        ctx_warm,
        bursts,
        laps,
        &mut fwd,
        &weights,
        vocab,
    );
    let b_r0z = run_row(
        "B R0 ALL (trail)",
        false,
        false,
        ctx_warm,
        bursts,
        laps,
        &mut fwd,
        &weights,
        vocab,
    );

    // Restore once more (belt over suspenders).
    set_decode_stage_mask(DECODE_STAGE_ALL);
    set_attn_substage_mask(ATTN_SUBSTAGE_ALL);
    set_attn_split_decode(true);

    // ── Guards. ──
    // Fingerprint engagement: a stripped row must diverge from its leg's ALL
    // posture (the strip feeds garbage downstream); the two legs' ALL rows
    // should AGREE with each other (same model, same posture — the split arm
    // is a numerics-changing kernel class, so a divergence here is EXPECTED
    // and reported, never asserted; the Issue-831 header's numerics law).
    for (name, r, base) in [
        ("A -attn_decode", &a_dec, &a_r0l),
        ("B -attn_decode", &b_dec, &b_r0l),
    ] {
        assert_ne!(
            r.fingerprint, base.fingerprint,
            "{name}: fingerprint identical to its leg's ALL posture — the strip did not engage"
        );
    }
    // Launch arithmetic: leg A strips 2/layer, leg B strips 1/layer.
    let a_dl = a_r0l.launches_per_token - a_dec.launches_per_token;
    let b_dl = b_r0l.launches_per_token - b_dec.launches_per_token;
    assert!(
        (a_dl - 2.0 * attn_layers as f64).abs() < 0.5,
        "leg A stripped {a_dl:.1} launches/tok, expected 2 x {attn_layers} (the split+combine pair) — the strip or the default split posture is off"
    );
    assert!(
        (b_dl - attn_layers as f64).abs() < 0.5,
        "leg B stripped {b_dl:.1} launches/tok, expected {attn_layers} (the single-workgroup kernel) — the split OFF seam did not engage"
    );
    // Bookend spreads.
    let spread = |lead: &RowResult, trail: &RowResult| -> f64 {
        let s = [lead.wall_ms_per_token, trail.wall_ms_per_token];
        let m = median(&mut s.clone());
        ((s.iter().cloned().fold(f64::MAX, f64::min) - s.iter().cloned().fold(f64::MIN, f64::max))
            / m
            * 100.0)
            .abs()
    };
    let a_spread = spread(&a_r0l, &a_r0z);
    let b_spread = spread(&b_r0l, &b_r0z);
    eprintln!(
        "  bookend spreads: leg A {a_spread:.1}% / leg B {b_spread:.1}% (>15% = the window drifted; the deltas discount)"
    );

    // ── The read. ──
    let per_launch_us = |d_ms: f64, dl: f64| -> f64 {
        if dl > 0.0 {
            d_ms * 1000.0 / dl
        } else {
            f64::NAN
        }
    };
    let a_base = median(&mut [a_r0l.wall_ms_per_token, a_r0z.wall_ms_per_token]);
    let b_base = median(&mut [b_r0l.wall_ms_per_token, b_r0z.wall_ms_per_token]);
    let a_d = a_base - a_dec.wall_ms_per_token;
    let b_d = b_base - b_dec.wall_ms_per_token;
    let a_pl = per_launch_us(a_d, a_dl);
    let b_pl = per_launch_us(b_d, b_dl);
    let attn_layers_f = attn_layers as f64;
    // Achieved GB/s on BOTH accountings (the pre-registered ACTUAL-vs-DISTINCT
    // answer): marginal wall moved the bytes attn_layers times per token.
    let gbps = |bytes: u64, d_ms: f64| -> f64 {
        let mb_tok = bytes as f64 * attn_layers_f / 1e6;
        mb_tok / 1e3 / (d_ms / 1e3)
    };
    eprintln!();
    eprintln!("─── the PAIR read ───");
    eprintln!(
        "  leg A (split+combine) Δ {a_d:.3} ms/tok over {a_dl:.0} la/tok = {a_pl:.1} µs/launch"
    );
    eprintln!(
        "      distinct KV {:>5.1} MB/tok @ {:>5.0} GB/s | actual KV {:>6.1} MB/tok @ {:>5.0} GB/s",
        distinct_kv_bytes as f64 * attn_layers_f / 1e6,
        gbps(distinct_kv_bytes, a_d),
        actual_kv_bytes as f64 * attn_layers_f / 1e6,
        gbps(actual_kv_bytes, a_d)
    );
    eprintln!(
        "  leg B (single wg)     Δ {b_d:.3} ms/tok over {b_dl:.0} la/tok = {b_pl:.1} µs/launch"
    );
    eprintln!(
        "      distinct KV {:>5.1} MB/tok @ {:>5.0} GB/s | actual KV {:>6.1} MB/tok @ {:>5.0} GB/s",
        distinct_kv_bytes as f64 * attn_layers_f / 1e6,
        gbps(distinct_kv_bytes, b_d),
        actual_kv_bytes as f64 * attn_layers_f / 1e6,
        gbps(actual_kv_bytes, b_d)
    );
    eprintln!(
        "  T1d cross-check: Bench 1313's family marginal was 36.9 µs/launch; leg A reads {a_pl:.1} (the whole-family strip, same instrument, same posture)"
    );
    eprintln!();
    eprintln!("  DECISION RULE (pre-registered, Bench-1312 third form): a leg whose marginal");
    eprintln!("  is KERNEL-BOUND (achieved GB/s materially below the ~1.7 TB/s in-posture");
    eprintln!("  class) OPENS the per-head-geometry arm campaign; OVERLAP-BOUND CLOSES it.");
    eprintln!("  The named arm class is occupancy-class ⇒ the toggle-priced in-posture screen");
    eprintln!("  is owed BEFORE any exclusive GOAT window, whatever this cell reads.");
    eprintln!("  The ACTUAL-vs-DISTINCT gap decides the lever class: ACTUAL near class but");
    eprintln!("  DISTINCT far below ⇒ the GQA redundancy is the lever (traffic cut, latency");
    eprintln!("  held); both far below ⇒ the per-launch latency reshape is the lever.");

    eprintln!();
    eprintln!("i1262 T1d Stage 0 split-pair census COMPLETE");
}
