//! Issue 1262 T1d — the ATTENTION family's IN-POSTURE marginal-wall census
//! (the lane's last untried family, 11.7% of ALL — proj 3.9, attn_decode 3.7,
//! out_proj 2.1, kv_append 0.4; pre-registered as the T1d routing row in
//! the i1262 issue after Bench 1312 closed ffn_down).
//!
//! Method = the T1c resident census (the R-subtraction at the resident scored
//! posture) with ONE deliberate divergence: **per-row matched-depth rewarm**.
//! The T1c/T1b rows rode one continuous stream because the ffn/GDN families
//! are depth-invariant per token; the attention decode cluster's KV read is
//! DEPTH-LINEAR, so a continuous-stream T1d would price mid rows against
//! bookends at a different KV depth (a ~13% skew on the decode row measured
//! at the T1c lap arithmetic). Every row here re-warms to the same ctx≈2048
//! before its laps, so every row reads at matched depth. The warm cost
//! (~33 s/row at the enqueue floor) is accepted for the clean read.
//!
//! Rows (matched depth each):
//!   R0  ALL (lead/trail bookends — the drift read)
//!   R1  −attn-region   (DECODE stage bit 2 off — the whole attention region,
//!        `forward_attention_layer_gpu` skipped)
//!   R2..R7  per-cluster strips (ATTN_SUBSTAGE bits 0-5 off one at a time,
//!        decode mask ALL): proj (wq + wkv-merged GEMVs) · elementwise
//!        (split + QK-norm + RoPE) · kv_append · attn_decode (the
//!        single-workgroup flash) · out_proj · outer_norm (RMSNorm +
//!        ResidualAdd)
//!
//! Reads: Δwall % of ALL per row, measured launches/tok delta, per-launch
//! marginal µs floor, and the config-derived stream bytes → achieved GB/s
//! (the kernel-bound-vs-overlap-bound discriminator; the f16-scale GEMV byte
//! formula family from Bench 1306, f16 KV assumption for the decode row).
//! Structural cross-check: the region Δlaunches must equal the SUM of the six
//! cluster Δlaunches (every substage launch sits inside the region — a
//! mismatch names a launch outside both instruments).
//!
//! MEASUREMENT-ONLY (the pre-registration law): no arm code, no dispatch
//! changes — the sharpened rule binds (Bench 1312, third form): a kernel-bound
//! census read opens a cluster; an overlap-bound read closes it; an
//! occupancy-class arm additionally owes an in-posture A/B-priced screen
//! before any exclusive GOAT window is spent.
//!
//! ## Usage (GPU-exclusive window per the Bench-649 rule; ~7 min on Metal)
//!
//! ```bash
//! BONSAI_GGUF=../../../riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf \
//! CARGO_TARGET_DIR=/tmp/i1262t1d cargo test -p riir-infer-gpu \
//!   --release \
//!   --features "cubecl_runtime,ternary_gemv,ternary_gemm_batched,ternary_deltanet_chunked_prefill,ternary_attention_batched_prefill,deltanet_recurrence_rowpar,params_handle_cache,counter_probe,riir-infer-core/bonsai2_hadamard" \
//!   --test i1262_t1d_attention_resident_census -- --nocapture --ignored --test-threads=1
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
    ATTN_SUBSTAGE_ALL, DECODE_STAGE_ALL, DECODE_STAGE_NAMES, TernaryDeltanetGpuForward,
    set_attn_substage_mask, set_decode_stage_mask,
};

/// DECODE_STAGE_NAMES index of the attention region (the routing row's
/// "parent bit 2"). Pinned at runtime — a future reorder must move this cell.
const BIT_ATTENTION_REGION: u32 = 2;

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

/// The f16-scale ternary GEMV byte formula family (Bench 1306, parameterized
/// by the live geometry: m = out rows, n = in cols).
fn gemv_bytes(m: u64, n: u64) -> u64 {
    16 * (n / 64) * m + 2 * m * (n / 128) + 4 * n + 4 * m
}

#[derive(Clone)]
struct RowResult {
    wall_ms_per_token: f64,
    launches_per_token: f64,
    fingerprint: u64,
    picks: Vec<u32>,
}

struct RowDef {
    name: &'static str,
    /// None = the DECODE-stage strip; Some(bit) = the ATTN-substage strip.
    attn_strip: Option<u32>,
}

#[test]
#[ignore = "GPU census cell; ~7 min on a Metal box (load + 9 matched-depth warm/lap rows)"]
fn i1262_t1d_attention_resident_census() {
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
    eprintln!("  i1262 T1d — ATTENTION family census, RESIDENT matched-depth rows");
    eprintln!("  model: {model_path}");
    eprintln!("  ctx-warm={ctx_warm} bursts/lap={bursts} laps/row={laps}");
    eprintln!("===============================================================");

    eprintln!("Loading the league 2.5 model (~1-2 min)...");
    let t0 = Instant::now();
    let (mut config, weights) =
        load_qwen_deltanet_ternary_weights_gguf(Path::new(&model_path)).expect("load must succeed");
    config.block_size = config.block_size.min(GPU_CTX_CLAMP);
    eprintln!("Loaded in {:.1}s", t0.elapsed().as_secs_f64());

    // The family geometry (forward_attention_layer_gpu's own reading).
    let n_head = config.n_head as u64;
    let n_kv = config.n_kv_head as u64;
    let hd = config.head_dim as u64;
    let n_embd = config.n_embd as u64;
    let q_dim = n_head * hd;
    let kvd = n_kv * hd;
    let attn_layers = weights
        .layer_types
        .iter()
        .filter(|lt| **lt != riir_infer_core::types::DeltaNetLayerType::DeltaNet)
        .count();
    eprintln!(
        "geometry: n_embd={n_embd} n_head={n_head} n_kv={n_kv} hd={hd} q_dim={q_dim} kvd={kvd} attn_layers={attn_layers}/{}, decode bytes @ctx{ctx_warm} ≈ {} MB/layer-tok (f16 KV)",
        weights.layer_types.len(),
        2u64 * ctx_warm as u64 * kvd * 2 / (1 << 20),
    );

    assert_eq!(
        DECODE_STAGE_NAMES[BIT_ATTENTION_REGION as usize], "attention",
        "DECODE_STAGE_NAMES bit {BIT_ATTENTION_REGION} is not 'attention' — the instrument's region bit moved; fix this cell"
    );

    let ctx = CubeCLContext::new().expect("Metal ctx");
    assert!(ctx.is_metal_adapter(), "the gate REQUIRES Metal");
    let mut fwd = TernaryDeltanetGpuForward::new(&ctx, &config, &weights);
    eprintln!("GPU ready");

    // Byte formulas per cluster (per launch), derived at runtime.
    let wq_bytes = gemv_bytes(2 * q_dim, n_embd); // Q + gate interleaved
    let wkv_bytes = gemv_bytes(2 * kvd, n_embd); // K + V
    let outproj_bytes = gemv_bytes(n_embd, q_dim);
    let decode_bytes = 2 * ctx_warm as u64 * kvd * 2; // f16 K+V rows at depth

    let rows = [
        RowDef {
            name: "R0 ALL (lead)",
            attn_strip: None,
        },
        RowDef {
            name: "R1 -region",
            attn_strip: None,
        }, // marker; special-cased below
        RowDef {
            name: "R2 -proj",
            attn_strip: Some(0),
        },
        RowDef {
            name: "R3 -elementwise",
            attn_strip: Some(1),
        },
        RowDef {
            name: "R4 -kv_append",
            attn_strip: Some(2),
        },
        RowDef {
            name: "R5 -attn_decode",
            attn_strip: Some(3),
        },
        RowDef {
            name: "R6 -out_proj",
            attn_strip: Some(4),
        },
        RowDef {
            name: "R7 -outer_norm",
            attn_strip: Some(5),
        },
        RowDef {
            name: "R0 ALL (trail)",
            attn_strip: None,
        },
    ];
    let region_row = 1usize; // index into rows

    // ── The measurement: per-row matched-depth rewarm, then laps. ──
    let mut results: Vec<(String, RowResult)> = Vec::new();
    let vocab = config.vocab_size;
    let mut run_row =
        |idx: usize, def: &RowDef, fwd: &mut TernaryDeltanetGpuForward| -> RowResult {
            // Restore the shipping masks BEFORE the warm: the batched prefill
            // numerics gate refuses a non-ALL ATTN substage mask, and the warm
            // must be the real posture for every row alike.
            set_decode_stage_mask(DECODE_STAGE_ALL);
            set_attn_substage_mask(ATTN_SUBSTAGE_ALL);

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

            // The row's strip.
            if idx == region_row {
                set_decode_stage_mask(DECODE_STAGE_ALL & !(1u32 << BIT_ATTENTION_REGION));
            } else if let Some(bit) = def.attn_strip {
                set_decode_stage_mask(DECODE_STAGE_ALL);
                set_attn_substage_mask(ATTN_SUBSTAGE_ALL & !(1u32 << bit));
            }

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
                picks,
            };
            eprintln!(
                "  {:<15} {:>8.3} ms/tok {:>7.0} launch/t fp {:>016x} picks {:?}",
                def.name, r.wall_ms_per_token, r.launches_per_token, r.fingerprint, r.picks
            );
            results.push((def.name.to_string(), r.clone()));
            set_decode_stage_mask(DECODE_STAGE_ALL);
            set_attn_substage_mask(ATTN_SUBSTAGE_ALL);
            r
        };

    eprintln!("─── matched-depth rows (rewarm to ctx≈{ctx_warm} each) ───");
    let r0a = run_row(0, &rows[0], &mut fwd);
    let r_region = run_row(region_row, &rows[region_row], &mut fwd);
    let r_proj = run_row(2, &rows[2], &mut fwd);
    let r_elem = run_row(3, &rows[3], &mut fwd);
    let r_kv = run_row(4, &rows[4], &mut fwd);
    let r_dec = run_row(5, &rows[5], &mut fwd);
    let r_outp = run_row(6, &rows[6], &mut fwd);
    let r_norm = run_row(7, &rows[7], &mut fwd);
    let r0z = run_row(8, &rows[8], &mut fwd);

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

    // Mask-engagement proofs: every strip must move the picks AND the
    // launches. The launch deltas are the arithmetic proof (below); the
    // fingerprint is the numerics proof (strips feed garbage downstream).
    for (name, r) in &results {
        if name != "R0 ALL (lead)" && name != "R0 ALL (trail)" && name != "R1 -region" {
            assert_ne!(
                r.fingerprint, r0a.fingerprint,
                "{name}: fingerprint identical to the ALL posture — the strip did not engage"
            );
        }
    }
    assert_ne!(
        r_region.fingerprint, r0a.fingerprint,
        "R1 -region: fingerprint identical to the ALL posture — the region strip did not engage"
    );

    // ── The family read. ──
    let delta = |stripped: &RowResult| -> (f64, f64) {
        (
            r0_med - stripped.wall_ms_per_token,
            r0a.launches_per_token - stripped.launches_per_token,
        )
    };
    let (d_region, dl_region) = delta(&r_region);
    let (d_proj, dl_proj) = delta(&r_proj);
    let (d_elem, dl_elem) = delta(&r_elem);
    let (d_kv, dl_kv) = delta(&r_kv);
    let (d_dec, dl_dec) = delta(&r_dec);
    let (d_outp, dl_outp) = delta(&r_outp);
    let (d_norm, dl_norm) = delta(&r_norm);

    // Structural cross-check: the region removes EXACTLY what the clusters
    // remove summed (every substage launch sits inside the region).
    let dl_cluster_sum = dl_proj + dl_elem + dl_kv + dl_dec + dl_outp + dl_norm;
    assert!(
        (dl_region - dl_cluster_sum).abs() < 0.5,
        "region Δlaunches {dl_region:.0} != the cluster sum {dl_cluster_sum:.0} — a launch sits outside both instruments; the census is not self-consistent"
    );

    let per_launch_us = |d_ms: f64, dl: f64| -> f64 {
        if dl > 0.0 {
            d_ms * 1000.0 / dl
        } else {
            f64::NAN
        }
    };
    let attn_layers_f = attn_layers as f64;
    let gbps = |bytes_per_layer_tok: u64, d_ms: f64| -> f64 {
        let mb_tok = bytes_per_layer_tok as f64 * attn_layers_f / 1e6;
        mb_tok / 1e3 / (d_ms / 1e3)
    };

    eprintln!();
    eprintln!("─── the ATTENTION family read (whole region first) ───");
    eprintln!(
        "  R1 −region: Δ {d_region:.3} ms/tok ({:.1}% of ALL) over {dl_region:.0} launches/tok",
        d_region / r0_med * 100.0
    );
    eprintln!();
    eprintln!(
        "  proj          Δ {d_proj:.3} ms/tok ({:.1}% of ALL) {dl_proj:>5.0} la/tok  {:>5.1} µs/launch  stream {:>4.0} MB/tok @ {:>5.0} GB/s",
        d_proj / r0_med * 100.0,
        per_launch_us(d_proj, dl_proj),
        (wq_bytes + wkv_bytes) as f64 * attn_layers_f / 1e6,
        gbps(wq_bytes + wkv_bytes, d_proj)
    );
    eprintln!(
        "  elementwise   Δ {d_elem:.3} ms/tok ({:.1}% of ALL) {dl_elem:>5.0} la/tok  {:>5.1} µs/launch",
        d_elem / r0_med * 100.0,
        per_launch_us(d_elem, dl_elem)
    );
    eprintln!(
        "  kv_append     Δ {d_kv:.3} ms/tok ({:.1}% of ALL) {dl_kv:>5.0} la/tok  {:>5.1} µs/launch",
        d_kv / r0_med * 100.0,
        per_launch_us(d_kv, dl_kv)
    );
    eprintln!(
        "  attn_decode   Δ {d_dec:.3} ms/tok ({:.1}% of ALL) {dl_dec:>5.0} la/tok  {:>5.1} µs/launch  stream {:>4.0} MB/tok @ {:>5.0} GB/s (f16 KV assumption)",
        d_dec / r0_med * 100.0,
        per_launch_us(d_dec, dl_dec),
        decode_bytes as f64 * attn_layers_f / 1e6,
        gbps(decode_bytes, d_dec)
    );
    eprintln!(
        "  out_proj      Δ {d_outp:.3} ms/tok ({:.1}% of ALL) {dl_outp:>5.0} la/tok  {:>5.1} µs/launch  stream {:>4.0} MB/tok @ {:>5.0} GB/s",
        d_outp / r0_med * 100.0,
        per_launch_us(d_outp, dl_outp),
        outproj_bytes as f64 * attn_layers_f / 1e6,
        gbps(outproj_bytes, d_outp)
    );
    eprintln!(
        "  outer_norm    Δ {d_norm:.3} ms/tok ({:.1}% of ALL) {dl_norm:>5.0} la/tok  {:>5.1} µs/launch",
        d_norm / r0_med * 100.0,
        per_launch_us(d_norm, dl_norm)
    );
    eprintln!();
    eprintln!(
        "  DECISION RULE (pre-registered with the claim, Bench-1312 third form): a cluster whose"
    );
    eprintln!(
        "  marginal read is KERNEL-BOUND (achieved GB/s materially below the box's in-posture"
    );
    eprintln!(
        "  streaming class, ~1.7 TB/s) OPENS an arm campaign; an OVERLAP-BOUND read CLOSES it."
    );
    eprintln!(
        "  An occupancy-class arm additionally owes an in-posture A/B-priced screen before any"
    );
    eprintln!("  exclusive GOAT window is spent. The decode cluster's per-head geometry is the");
    eprintln!("  named bigger lever — a real kernel campaign, claim only with a fresh window.");

    set_decode_stage_mask(DECODE_STAGE_ALL);
    set_attn_substage_mask(ATTN_SUBSTAGE_ALL);
    eprintln!();
    eprintln!("i1262 T1d attention resident census COMPLETE");
}
