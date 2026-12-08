//! Issue 1262 T1c — the ffn_down family's IN-POSTURE marginal-wall census
//! (pre-registered in .issues/1262 after Bench 1305's family closure: the
//! C1 lesson's second form — isolated-bandwidth arguments are inadmissible;
//! the R-subtraction at the resident scored posture is the admissible gate).
//!
//! Method = the T1b resident census verbatim (the same driver, stage-bit
//! swap): continuous resident stream at the scored posture (ctx≈2048 KV
//! depth, no mid-row resets), rows
//!   R0  ALL (lead/mid/trail bookends — the drift read)
//!   R5  −ffn_down   (stage bit 14 off — the down-projection GEMV + its
//!        deferred residual strip; 64 launches/tok on the 64-layer 2.5)
//! and the Δwall ÷ Δlaunches per-launch marginal floor + the mask-engagement
//! fingerprint proof + the ffn_down stream's achieved GB/s (the extracted
//! f16-scale bytes formula at the live geometry).
//!
//! MEASUREMENT-ONLY (the pre-registration law): no arm code, no dispatch
//! changes — the arm-design row (if any) is written FROM this cell's log.
//!
//! ## Usage
//!
//! ```bash
//! CARGO_TARGET_DIR=/tmp/i1262t1c cargo test -p riir-infer-gpu \
//!   --release \
//!   --features "cubecl_runtime,ternary_gemv,ternary_gemm_batched,ternary_deltanet_chunked_prefill,ternary_attention_batched_prefill,deltanet_recurrence_rowpar,params_handle_cache,counter_probe,riir-infer-core/bonsai2_hadamard" \
//!   --test i1262_t1c_ffn_down_resident_census -- --nocapture --ignored --test-threads=1
//! ```

#![cfg(all(feature = "cubecl_runtime", feature = "ternary_gemv", target_os = "macos", not(debug_assertions)))]

use std::path::Path;
use std::time::Instant;

use cubecl_wgpu::{LAUNCH_COUNT, reset_dispatch_profile};
use riir_infer_core::gguf_loader::load_qwen_deltanet_ternary_weights_gguf;
use riir_infer_gpu::cubecl_runtime::CubeCLContext;
use riir_infer_gpu::ternary_deltanet_gpu_forward::{
    DECODE_STAGE_ALL, TernaryDeltanetGpuForward, set_decode_stage_mask,
};

const BIT_FFN_DOWN: u32 = 14;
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

#[derive(Clone)]
struct RowResult {
    wall_ms_per_token: f64,
    launches_per_token: f64,
    fingerprint: u64,
    picks: Vec<u32>,
}

#[test]
#[ignore = "GPU census cell; ~10 min on a Metal box (model load + warm + laps)"]
fn i1262_t1c_ffn_down_resident_census() {
    let ctx_warm = env_usize("T1B_CTX_WARM", 2048);
    let bursts = env_usize("T1B_BURSTS", 24);
    let laps = env_usize("T1B_LAPS", 3);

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
    eprintln!("  i1262 T1c — ffn_down family census, RESIDENT PRIMARY axis");
    eprintln!("  model: {model_path}");
    eprintln!("  ctx-warm={ctx_warm} bursts/lap={bursts} laps/row={laps}");
    eprintln!("===============================================================");

    eprintln!("Loading the league 2.5 model (~1-2 min)...");
    let t0 = Instant::now();
    let (mut config, weights) =
        load_qwen_deltanet_ternary_weights_gguf(Path::new(&model_path)).expect("load must succeed");
    config.block_size = config.block_size.min(GPU_CTX_CLAMP);
    eprintln!("Loaded in {:.1}s", t0.elapsed().as_secs_f64());
    let vocab = config.vocab_size;
    let n_embd = config.n_embd as u64;

    let ctx = CubeCLContext::new().expect("Metal ctx");
    assert!(ctx.is_metal_adapter(), "the gate REQUIRES Metal");
    let mut fwd = TernaryDeltanetGpuForward::new(&ctx, &config, &weights);
    eprintln!("GPU ready");

    // ── The continuous stream: ONE reset, then ride the depth out. ──
    fwd.reset_state();
    fwd.set_input_token(&weights, 1 /* bos */);
    let _ = fwd.forward_token();
    eprintln!("Warming to ctx≈{ctx_warm} (dispatch-only; the wall is the enqueue floor)...");
    for pos in 1..=ctx_warm {
        let token = (1 + pos * 7) % vocab;
        fwd.set_input_token(&weights, token);
        fwd.forward_dispatch_only();
    }
    let _ = fwd.read_logits(); // the warm drain
    eprintln!("warm done");

    // Seed the resident ring from the warm stream's tail argmax.
    let logits = fwd.read_logits();
    let seed = logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .expect("logits non-empty");
    eprintln!("resident seed = argmax(warm tail) = token {seed}");
    fwd.resident_begin(seed, 8);

    // Bytes/launch — the ffn_down staging GEMV at the live geometry
    // (m = n_embd out rows, n = mlp hidden cols): the same f16-scale
    // formula family as the T1b concat leg. The live geometry prints from
    // the measured LAUNCH deltas; the formula assumes 1 GEMV/layer.
    // The GOAT posture (the league feature set) rides the STAGING variant
    // (no ternary_gemv_residual): down GEMV → ffn_out, residual deferred.
    let gate_up_rows = 32960u64; // gate|up concat (the C1 A/B shape; mlp=16480)
    let mlp_hidden = gate_up_rows / 2;
    let ffn_down_bytes_per_launch =
        16 * (mlp_hidden / 64) * n_embd + 2 * n_embd * (mlp_hidden / 128) + 4 * mlp_hidden + 4 * n_embd;

    struct RowDef {
        mask: u32,
    }
    let rows = [
        RowDef { mask: DECODE_STAGE_ALL },
        RowDef { mask: DECODE_STAGE_ALL & !(1u32 << BIT_FFN_DOWN) },
        RowDef { mask: DECODE_STAGE_ALL },
    ];

    // ── The measurement: continuous-stream resident bursts, no resets. ──
    let mut results: Vec<(String, RowResult)> = Vec::new();
    let mut run_row = |name: &str, def: &RowDef| -> RowResult {
        set_decode_stage_mask(def.mask);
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
        // Mask-engagement proof: the ring picks AFTER this row's laps.
        let picks = fwd.resident_harvest(8);
        let fingerprint =
            fnv64(&picks.iter().flat_map(|p: &u32| p.to_le_bytes()).collect::<Vec<u8>>());
        let r = RowResult {
            wall_ms_per_token: median(&mut walls) * 1000.0,
            launches_per_token: median(&mut launches),
            fingerprint,
            picks,
        };
        eprintln!(
            "  {name:<16} {:>8.3} ms/tok {:>7.0} launch/t fp {:>016x} picks {:?}",
            r.wall_ms_per_token, r.launches_per_token, r.fingerprint, r.picks
        );
        results.push((name.to_string(), r.clone()));
        r
    };

    eprintln!("─── resident laps (continuous stream; R0 bookends) ───");
    let r0a = run_row("R0 ALL (lead)", &rows[0]);
    let r5 = run_row("R5 -ffn_down", &rows[1]);
    let r0z = run_row("R0 ALL (trail)", &rows[2]);

    let r0s = [r0a.wall_ms_per_token, r0z.wall_ms_per_token];
    let r0_med = median(&mut r0s.clone());
    let spread_pct = ((r0s.iter().cloned().fold(f64::MAX, f64::min)
        - r0s.iter().cloned().fold(f64::MIN, f64::max))
        / r0_med
        * 100.0)
        .abs();
    eprintln!(
        "  R0 bookends: median {r0_med:.3} ms/tok, spread {spread_pct:.1}% (>15% = the window drifted; the deltas discount)"
    );

    // Mask-engagement: the masked row's fingerprint MUST differ from ALL's.
    assert_ne!(
        r5.fingerprint, r0a.fingerprint,
        "R5: fingerprint identical to the ALL posture — the ffn_down mask did not engage"
    );

    // The family read: Δwall ÷ Δlaunches = the per-launch marginal floor;
    // the removed stream's achieved GB/s from the extracted formula.
    let d5 = r0_med - r5.wall_ms_per_token;
    let dlaunch = r0a.launches_per_token - r5.launches_per_token;
    let per_launch_us = if dlaunch > 0.0 { d5 * 1000.0 / dlaunch } else { f64::NAN };
    let launches_removed = r0a.launches_per_token - r5.launches_per_token;
    let mb_tok = launches_removed * ffn_down_bytes_per_launch as f64 / 1e6;
    let gbps = mb_tok / 1e3 / (d5 / 1e3);
    eprintln!();
    eprintln!("─── the ffn_down family read ───");
    eprintln!("  R5Δ (−ffn_down): {d5:.3} ms/tok ({:.1}% of ALL) over {dlaunch:.0} launches/tok removed", d5 / r0_med * 100.0);
    eprintln!("  per-launch marginal floor: {per_launch_us:.1} µs (T1b's concat leg read 19.3-23.7 µs class)");
    eprintln!("  removed stream: {mb_tok:.0} MB/tok at {gbps:.0} GB/s marginal (the leg's in-posture achieved rate — the kernel-bound-vs-overlap-bound discriminator: ~1.7 TB/s class = overlap-bound like the concat family; well below it = kernel-bound, an arm could pay)");
    eprintln!();
    eprintln!("  DECISION RULE (pre-registered with the claim): the ffn_down family");
    eprintln!("  opens an arm campaign ONLY if the marginal read is kernel-bound");
    eprintln!("  (achieved GB/s materially below the box's demonstrated in-posture");
    eprintln!("  streaming class); an overlap-bound read CLOSES the family with no");
    eprintln!("  arm — the C1 lesson's second form applied.");

    set_decode_stage_mask(DECODE_STAGE_ALL);
    eprintln!();
    eprintln!("i1262 T1c ffn_down resident census COMPLETE");
}
