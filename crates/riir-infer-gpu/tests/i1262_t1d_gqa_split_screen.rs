//! Issue 1262 T1d Stage 2 — the in-posture toggle-priced screen for the
//! GQA-grouped split arm (`RIIR_ATTN_GQA_SPLIT`, landed with the Stage-1
//! commit).
//!
//! The Bench-1312 third-form law: an OCCUPANCY-CLASS arm (this one — 6×
//! fewer workgroups, ~6× deeper per-thread state) owes an IN-POSTURE
//! toggle-priced screen BEFORE any exclusive GOAT window is spent. The
//! Bench-1305/1312 lessons bind the design: isolated bandwidth arguments are
//! inadmissible on this posture (the scored lane's queue overlaps launches —
//! the marginal wall is what prices), so this cell toggles the arm INSIDE
//! the full scored posture (resident lane, ctx≈2048, continuous stream) and
//! reads the wall directly, ABBA.
//!
//! Rows: one warm (ctx≈2048, the shipping posture) then — NO per-row rewarm
//! (nothing is stripped, and the outputs are bit-identical across postures,
//! so the stream continues at growing depth with every ABBA pair
//! depth-matched by construction): a bookend, 4 × (incumbent OFF leg, arm ON
//! leg), a closing bookend. Per leg: wall ms/tok over bursts (median of
//! laps), launches/tok (EQUAL both legs — the arm replaces the split launch
//! 1:1; only the workgroup count inside the launch changes), the arm
//! counter delta (+attn_layers × bursts × laps exact on ON legs, 0 on OFF
//! legs — the vacuous-guard seam), and the harvest fingerprint.
//!
//! THE STRONG GUARD: bit-identity end-to-end ⇒ every leg's harvest
//! fingerprint must be IDENTICAL (the picks are the same bits). A differing
//! fingerprint is a broken bit-identity claim — the screen REDS and the arm
//! does not proceed to GOAT.
//!
//! What the screen DECIDES: the realized in-posture win (ms/tok and % of the
//! token) — the truth the Stage-0 byte-formula disclosure flagged (the DRAM
//! share of the 6× redundancy was unknown; L2 may have been serving part of
//! it). It does NOT promote: the GOAT A/B (the armed-leg-wins bar) stays the
//! promotion authority per the env-switch law; this cell only prices and
//! gates the GOAT booking.
//!
//! MEASUREMENT-ONLY: no dispatch changes; the toggle is the arm's own A/B
//! setter (`set_attn_gqa_split`, the Issue-619 one-process law), restored
//! OFF after every row and at close.
//!
//! ## Usage (amo EXCLUSIVE window; quiet-box law + bench_preflight beside the
//! printed walls; ~10-12 min on Metal incl. the model load)
//!
//! ```bash
//! BONSAI_GGUF=../../../riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf \
//! CARGO_TARGET_DIR=/tmp/i1262s0 cargo test -p riir-infer-gpu \
//!   --release \
//!   --features "cubecl_runtime,ternary_gemv,ternary_gemm_batched,ternary_deltanet_chunked_prefill,ternary_attention_batched_prefill,deltanet_recurrence_rowpar,params_handle_cache,counter_probe,riir-infer-core/bonsai2_hadamard" \
//!   --test i1262_t1d_gqa_split_screen -- --nocapture --ignored --test-threads=1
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
use riir_infer_gpu::qwen_attention_decode_gqa_split_cubecl::{
    attn_gqa_split_launch_count, set_attn_gqa_split,
};
use riir_infer_gpu::ternary_deltanet_gpu_forward::{
    ATTN_SUBSTAGE_ALL, DECODE_STAGE_ALL, TernaryDeltanetGpuForward, set_attn_split_decode,
    set_attn_substage_mask, set_decode_stage_mask,
};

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
    /// The arm counter delta over the row's laps (0 on OFF legs).
    arm_launches: usize,
}

/// One ABBA leg at the FULL scored posture — nothing stripped, only the arm
/// toggled. The stream continues from wherever the previous row left it
/// (bit-identical across postures, so adjacent pairs are depth-matched).
#[allow(clippy::too_many_arguments, reason = "the screen row handle set")]
fn run_row(
    name: &str,
    gqa_on: bool,
    bursts: usize,
    laps: usize,
    fwd: &mut TernaryDeltanetGpuForward,
) -> RowResult {
    // The full shipping posture; the arm is the only toggled bit.
    set_decode_stage_mask(DECODE_STAGE_ALL);
    set_attn_substage_mask(ATTN_SUBSTAGE_ALL);
    set_attn_split_decode(true);
    set_attn_gqa_split(gqa_on);

    let counter0 = attn_gqa_split_launch_count();
    let mut walls = Vec::new();
    let mut launches = Vec::new();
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
    let counter1 = attn_gqa_split_launch_count();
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
        arm_launches: counter1 - counter0,
    };
    eprintln!(
        "  {:<26} {:>8.3} ms/tok {:>7.0} launch/t arm+{:<5} fp {:>016x}",
        name, r.wall_ms_per_token, r.launches_per_token, r.arm_launches, r.fingerprint
    );
    // Restore the shipping posture (the arm OFF) after every row.
    set_attn_gqa_split(false);
    set_decode_stage_mask(DECODE_STAGE_ALL);
    set_attn_substage_mask(ATTN_SUBSTAGE_ALL);
    set_attn_split_decode(true);
    r
}

#[test]
#[ignore = "GPU screen cell; ~10-12 min on a Metal box (model load + 10 ABBA rows)"]
fn i1262_t1d_gqa_split_screen() {
    let ctx_warm = env_usize("T1D_CTX_WARM", 2048);
    let bursts = env_usize("T1D_BURSTS", 16);
    let laps = env_usize("T1D_LAPS", 3);
    let pairs = env_usize("T1D_PAIRS", 4);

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
    eprintln!("  i1262 T1d Stage 2 — the GQA-split arm in-posture ABBA screen");
    eprintln!("  model: {model_path}");
    eprintln!("  ctx-warm={ctx_warm} bursts={bursts} laps={laps} pairs={pairs}");
    eprintln!("===============================================================");

    eprintln!("Loading the league 2.5 model (~1-2 min)...");
    let t0 = Instant::now();
    let (mut config, weights) =
        load_qwen_deltanet_ternary_weights_gguf(Path::new(&model_path)).expect("load must succeed");
    config.block_size = config.block_size.min(GPU_CTX_CLAMP);
    eprintln!("Loaded in {:.1}s", t0.elapsed().as_secs_f64());

    let attn_layers = weights
        .layer_types
        .iter()
        .filter(|lt| **lt != riir_infer_core::types::DeltaNetLayerType::DeltaNet)
        .count();
    let gqa_factor = config.n_head / config.n_kv_head;
    eprintln!(
        "geometry: n_head={} n_kv={} hd={} gqa={gqa_factor}x attn_layers={attn_layers}",
        config.n_head, config.n_kv_head, config.head_dim
    );
    assert_eq!(
        gqa_factor, 6,
        "the arm's engagement gate is the league geometry class (6:1); this model is not it"
    );

    let ctx = CubeCLContext::new().expect("Metal ctx");
    assert!(ctx.is_metal_adapter(), "the gate REQUIRES Metal");
    let mut fwd = TernaryDeltanetGpuForward::new(&ctx, &config, &weights);
    eprintln!("GPU ready");
    let vocab = config.vocab_size;

    // ONE warm — the shipping posture (split ON, arm OFF = the default).
    set_decode_stage_mask(DECODE_STAGE_ALL);
    set_attn_substage_mask(ATTN_SUBSTAGE_ALL);
    set_attn_split_decode(true);
    set_attn_gqa_split(false);
    fwd.reset_state();
    fwd.set_input_token(&weights, 1 /* bos */);
    let _ = fwd.forward_token();
    for pos in 1..=ctx_warm {
        let token = (1 + pos * 7) % vocab;
        fwd.set_input_token(&weights, token);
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
    eprintln!("warm complete (ctx≈{ctx_warm}), resident lane armed");

    // Bookend → 4 × (OFF, ON) → bookend.
    let expect_arm = attn_layers * bursts * laps;
    let book0 = run_row("bookend-0 (OFF)", false, bursts, laps, &mut fwd);
    let mut off_walls = Vec::new();
    let mut on_walls = Vec::new();
    let mut off_fp = Vec::new();
    let mut on_fp = Vec::new();
    for pair in 0..pairs {
        let off = run_row(&format!("pair-{pair} OFF"), false, bursts, laps, &mut fwd);
        let on = run_row(&format!("pair-{pair} ON"), true, bursts, laps, &mut fwd);
        assert_eq!(
            on.arm_launches, expect_arm,
            "pair-{pair} ON: the arm counter must move by attn_layers×bursts×laps = {expect_arm} (the vacuous-guard seam)"
        );
        assert_eq!(
            off.arm_launches, 0,
            "pair-{pair} OFF: the arm counter must NOT move"
        );
        assert_eq!(
            off.fingerprint, on.fingerprint,
            "pair-{pair}: harvest fingerprints DIVERGE — the bit-identity claim is broken end-to-end; the arm does not proceed"
        );
        off_walls.push(off.wall_ms_per_token);
        on_walls.push(on.wall_ms_per_token);
        off_fp.push(off.fingerprint);
        on_fp.push(on.fingerprint);
    }
    let book1 = run_row("bookend-1 (OFF)", false, bursts, laps, &mut fwd);

    // The bit-identity guard, whole-screen: every fingerprint identical.
    let all_fps: Vec<u64> = std::iter::once(book0.fingerprint)
        .chain(off_fp.iter().copied())
        .chain(on_fp.iter().copied())
        .chain(std::iter::once(book1.fingerprint))
        .collect();
    let fp0 = all_fps[0];
    for (i, fp) in all_fps.iter().enumerate() {
        assert_eq!(*fp, fp0, "row {i}: fingerprint diverges from the bookend");
    }

    // The pricing read: per-pair deltas, the median delta, launches/tok.
    let mut deltas = Vec::new();
    for i in 0..pairs {
        let d = on_walls[i] - off_walls[i];
        deltas.push(d);
        eprintln!(
            "  pair-{i}: OFF {:.3} ms/tok · ON {:.3} ms/tok · Δ {:+.3} ({:+.1}%)",
            off_walls[i],
            on_walls[i],
            d,
            100.0 * d / off_walls[i]
        );
    }
    deltas.sort_by(|a, b| a.partial_cmp(b).expect("no NaN"));
    let med_delta = deltas[deltas.len() / 2];
    let med_off = median(&mut off_walls.clone());
    let med_on = median(&mut on_walls.clone());
    eprintln!("===============================================================");
    eprintln!(
        "  MEDIAN: OFF {:.3} ms/tok · ON {:.3} ms/tok · Δ {:+.3} ms/tok ({:+.2}%)",
        med_off,
        med_on,
        med_delta,
        100.0 * med_delta / med_off
    );
    eprintln!(
        "  launches/tok ≈ {:.0} (EQUAL both legs — the arm swaps workgroups, not launches)",
        book0.launches_per_token
    );
    eprintln!("  fingerprint pin (bit-identity end-to-end): {:>016x}", fp0);
    eprintln!("===============================================================");
    eprintln!("i1262 T1d Stage-2 screen: COMPLETE");
}
