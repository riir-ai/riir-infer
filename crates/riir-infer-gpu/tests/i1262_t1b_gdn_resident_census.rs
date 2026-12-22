//! Issue 1262 T1b — the gdn_proj family census, the RESIDENT PRIMARY axis
//! (the scored league decode posture: ctx≈2048 KV depth, continuous stream
//! — never reset mid-walk; a reset collapses KV depth and un-scores the
//! posture). The contract is the census lane's (zed-0140754c@amo, mails
//! 01a252ec-a28b + 01a252ed-345d); this file instantiates it. The
//! T0-comparable depth-0 twin lives in riir-ai (`i1262_t1b_gdn_geometry_census`,
//! 8dcdfd495) and covers the fresh per-stage shares.
//!
//! Rows (R0 bookends carry the drift read):
//!   R0  ALL (the shipping posture)
//!   R1  −concat leg   (stage bit 9 off; the dense leg alone)
//!   R2  −dense leg    (stage bit 10 off; the concat leg alone)
//!   R3  −both legs    (bits 9+10 off — the additivity counterpart)
//!   R4  +fused-split  (set_concat_split_fused(true), ALL else)
//!
//! Per row: resident wall ms/tok (median of bursts), measured launches/tok
//! (the fork dispatch stations), bytes/launch + bytes/tok (the extracted
//! f16-scale formulas), achieved GB/s; the harvest-picks fingerprint per
//! config (the Issue-1124 T1.5 mask-engagement proof applied to the
//! census); additivity (R3Δ vs R1Δ+R2Δ); a P2-class depth-0 sync twin last.
//!
//! ## Usage (booked exclusive, quiet box)
//!
//! ```bash
//! CARGO_TARGET_DIR=/tmp/i1262-t1b cargo test -p riir-infer-gpu \
//!   --release \
//!   --features "cubecl_runtime,ternary_gemv,ternary_gemm_batched,ternary_deltanet_chunked_prefill,ternary_attention_batched_prefill,deltanet_recurrence_rowpar,params_handle_cache,counter_probe" \
//!   --test i1262_t1b_gdn_resident_census -- --ignored --nocapture --test-threads=1
//! ```

#![cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_gemv",
    target_os = "macos",
    not(debug_assertions)
))]

use std::path::Path;
use std::time::Instant;

use cubecl_wgpu::{LAUNCH_COUNT, reset_dispatch_profile};
use riir_infer_core::gguf_loader::load_qwen_deltanet_ternary_weights_gguf;
use riir_infer_gpu::cubecl_runtime::CubeCLContext;
use riir_infer_gpu::gemv_ternary_cubecl::set_concat_split_fused;
use riir_infer_gpu::ternary_deltanet_gpu_forward::{
    DECODE_STAGE_ALL, TernaryDeltanetGpuForward, set_decode_stage_mask,
};

const BIT_CONCAT: u32 = 9;
const BIT_DENSE: u32 = 10;
const GPU_CTX_CLAMP: usize = 4096;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a: &f64, b: &f64| a.partial_cmp(b).expect("no NaN"));
    v[v.len() / 2]
}

fn fnv64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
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
#[ignore = "requires the 2.5 league model + GPU + a QUIET box (latency-sensitive)"]
fn i1262_t1b_gdn_resident_census() {
    let ctx_warm = env_usize("T1B_CTX_WARM", 2048);
    let bursts = env_usize("T1B_BURSTS", 24);
    let laps = env_usize("T1B_LAPS", 3);

    let model_path = std::env::var("BONSAI_GGUF").unwrap_or_else(|_| {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf")
            .to_string_lossy()
            .into_owned()
    });
    if !Path::new(&model_path).exists() {
        eprintln!("SKIPPED: {model_path} not found");
        return;
    }
    // The contract's caveat (1): the fused-split row needs the f16 scale
    // handle — uploaded at CONSTRUCTION only while RIIR_GEMV_F16_SCALE is on.
    if matches!(
        std::env::var("RIIR_GEMV_F16_SCALE").as_deref(),
        Ok("0") | Ok("off") | Ok("false")
    ) {
        panic!("RIIR_GEMV_F16_SCALE is off — the fused-split row cannot run (its f16 scale handle never uploads at construction); unset it");
    }

    eprintln!("===============================================================");
    eprintln!("  i1262 T1b — gdn_proj family census, RESIDENT PRIMARY axis");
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
    let warm_start = Instant::now();
    for pos in 1..=ctx_warm {
        let token = (1 + pos * 7) % vocab;
        fwd.set_input_token(&weights, token);
        fwd.forward_dispatch_only();
    }
    let _ = fwd.read_logits(); // the warm drain
    eprintln!("warm done in {:.1}s", warm_start.elapsed().as_secs_f64());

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

    // Bytes/launch — the extracted f16-scale formulas (contract mail):
    //   concat: 16·⌈n/64⌉·m + 2·m·⌈n/128⌉ + 4n + 4m   (m=16384)
    //   dense pair (fused): 8·48·n + 4n + 8·48
    //   split2: 8·16384
    let concat_m = 16384u64;
    let concat_bytes_per_launch =
        16 * (n_embd / 64) * concat_m + 2 * concat_m * (n_embd / 128) + 4 * n_embd + 4 * concat_m;
    let dense_bytes_per_launch_fused = 8 * 48 * n_embd + 4 * n_embd + 8 * 48;
    let split2_bytes_per_launch = 8 * 16384u64;

    struct RowDef {
        mask: u32,
        fused: bool,
        bytes_per_launch: u64,
    }
    let rows = [
        RowDef { mask: DECODE_STAGE_ALL, fused: false, bytes_per_launch: concat_bytes_per_launch + dense_bytes_per_launch_fused + split2_bytes_per_launch },
        RowDef { mask: DECODE_STAGE_ALL & !(1u32 << BIT_CONCAT), fused: false, bytes_per_launch: dense_bytes_per_launch_fused + split2_bytes_per_launch },
        RowDef { mask: DECODE_STAGE_ALL & !(1u32 << BIT_DENSE), fused: false, bytes_per_launch: concat_bytes_per_launch + split2_bytes_per_launch },
        RowDef { mask: DECODE_STAGE_ALL & !(1u32 << BIT_CONCAT) & !(1u32 << BIT_DENSE), fused: false, bytes_per_launch: split2_bytes_per_launch },
        RowDef { mask: DECODE_STAGE_ALL, fused: true, bytes_per_launch: concat_bytes_per_launch + dense_bytes_per_launch_fused },
    ];

    // ── The measurement: continuous-stream resident bursts, no resets. ──
    let mut results: Vec<(String, RowResult)> = Vec::new();
    let mut run_row = |name: &str, def: &RowDef| -> RowResult {
        set_decode_stage_mask(def.mask);
        set_concat_split_fused(def.fused);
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
        // Mask-engagement proof: the ring picks AFTER this row's laps — the
        // GPU state reflects the row's mask; a non-biting mask reproduces
        // the ALL posture's picks bit-for-bit.
        let picks = fwd.resident_harvest(8);
        let fingerprint = fnv64(&picks.iter().flat_map(|p: &u32| p.to_le_bytes()).collect::<Vec<u8>>());
        let r = RowResult {
            wall_ms_per_token: median(&mut walls) * 1000.0,
            launches_per_token: median(&mut launches),
            fingerprint,
            picks,
        };
        let mb_tok = r.launches_per_token * def.bytes_per_launch as f64 / 1e6;
        let gbps = mb_tok / 1e3 / (r.wall_ms_per_token / 1e3);
        eprintln!(
            "  {name:<16} {:>8.3} ms/tok {:>7.0} launch/t {:>8.2} MB/launch {:>9.1} MB/tok {:>7.1} GB/s fp {:>016x} picks {:?}",
            r.wall_ms_per_token,
            r.launches_per_token,
            def.bytes_per_launch as f64 / 1e6,
            mb_tok,
            gbps,
            r.fingerprint,
            r.picks
        );
        results.push((name.to_string(), r.clone()));
        r
    };

    eprintln!("─── resident laps (continuous stream; R0 bookends) ───");
    let r0a = run_row("R0 ALL (lead)", &rows[0]);
    let r1 = run_row("R1 -concat", &rows[1]);
    let r0m = run_row("R0 ALL (mid)", &rows[0]);
    let r2 = run_row("R2 -dense", &rows[2]);
    let r0b = run_row("R0 ALL (mid2)", &rows[0]);
    let r3 = run_row("R3 -both", &rows[3]);
    let r4 = run_row("R4 +fused-split", &rows[4]);
    let r0z = run_row("R0 ALL (trail)", &rows[0]);

    let r0s = [r0a.wall_ms_per_token, r0m.wall_ms_per_token, r0b.wall_ms_per_token, r0z.wall_ms_per_token];
    let r0_med = median(&mut r0s.clone());
    let spread_pct = ((r0s.iter().cloned().fold(f64::MAX, f64::min)
        - r0s.iter().cloned().fold(f64::MIN, f64::max))
        / r0_med
        * 100.0)
        .abs();
    eprintln!(
        "  R0 bookends: median {r0_med:.3} ms/tok, spread {spread_pct:.1}% (>15% = the window drifted; the deltas discount)"
    );

    // Mask-engagement: every masked row's fingerprint MUST differ from the
    // ALL posture's (R0 lead). A non-biting mask reproduces it bit-for-bit.
    for (name, r) in &results {
        if name.starts_with("R1") || name.starts_with("R2") || name.starts_with("R3") {
            assert_ne!(
                r.fingerprint, r0a.fingerprint,
                "{name}: fingerprint identical to the ALL posture — the mask did not engage"
            );
        }
    }
    // R4 (fused) keeps the SAME stream semantics — its picks may match R0's
    // (outputs are bit-identical by construction per the fused arm's doc),
    // so NO equality assert there; its wall delta is the saving.

    // Additivity: R3Δ vs R1Δ + R2Δ (the subtraction's overlap bound).
    let d1 = r0_med - r1.wall_ms_per_token;
    let d2 = r0_med - r2.wall_ms_per_token;
    let d3 = r0_med - r3.wall_ms_per_token;
    let d4 = r0_med - r4.wall_ms_per_token;
    eprintln!(
        "  additivity: R1Δ {:.3} + R2Δ {:.3} = {:.3} vs R3Δ {:.3} ms/tok (overlap {:.1}%)",
        d1,
        d2,
        d1 + d2,
        d3,
        if d1 + d2 > 0.0 { (d1 + d2 - d3) / (d1 + d2) * 100.0 } else { f64::NAN }
    );
    eprintln!(
        "  fused-split saving (R4 vs R0 median): {d4:.3} ms/tok ({:.1}% of ALL) — the free lever (set_concat_split_fused)",
        d4 / r0_med * 100.0
    );

    // ── The P2-class depth-0 sync twin (the T0-comparable secondary). ──
    set_decode_stage_mask(DECODE_STAGE_ALL);
    set_concat_split_fused(false);
    eprintln!("─── sync twin (P2 depth-0; reset per lap) ───");
    {
        let mut walls = Vec::with_capacity(2);
        let mut launches = Vec::with_capacity(2);
        for lap in 0..2 {
            fwd.reset_state();
            fwd.set_input_token(&weights, 1);
            let _ = fwd.forward_token();
            reset_dispatch_profile();
            let launch0 = LAUNCH_COUNT.load(std::sync::atomic::Ordering::Relaxed);
            let t = Instant::now();
            for pos in 1..=bursts {
                let token = (1 + lap * 31 + pos * 13) % vocab;
                fwd.set_input_token(&weights, token);
                fwd.forward_dispatch_only();
            }
            walls.push(t.elapsed().as_secs_f64() / bursts as f64 * 1000.0);
            let launch1 = LAUNCH_COUNT.load(std::sync::atomic::Ordering::Relaxed);
            launches.push((launch1 - launch0) as f64 / bursts as f64);
        }
        eprintln!(
            "  P2 floor: {:.3} ms/tok, {:.0} launches/tok (dispatch-only wall, no KV depth; T0-comparable)",
            median(&mut walls),
            median(&mut launches)
        );
    }

    // The static dims block (for the design pass).
    eprintln!();
    eprintln!("  static dims (extracted formulas × the live config):");
    eprintln!(
        "    concat GEMV: m=16384 n={n_embd} wg=128 threads, 32 rows/wg → {} wgs, ~{:.2} MB/launch",
        concat_m / 32,
        concat_bytes_per_launch as f64 / 1e6
    );
    eprintln!(
        "    dense pair:  m=96(48×2) n={n_embd} wg=256 threads → 12 wgs, ~{:.3} MB/launch",
        dense_bytes_per_launch_fused as f64 / 1e6
    );
    eprintln!("    Split2: total=16384, 64 wgs, ~{:.3} MB/launch", split2_bytes_per_launch as f64 / 1e6);
    eprintln!("    (free levers: RIIR_GDN_CONCAT_WG pin, set_dense_pair_wg, RIIR_GDN_DENSE_PAIR_FUSED=0, set_concat_split_fused)");

    set_decode_stage_mask(DECODE_STAGE_ALL);
    set_concat_split_fused(false);
    eprintln!();
    eprintln!("i1262 T1b resident census COMPLETE");
}
