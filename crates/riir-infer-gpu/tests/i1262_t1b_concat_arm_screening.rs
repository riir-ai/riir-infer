//! Issue 1262 T1b — the arm's FREE FIRST RUNGS, on the screening instrument
//! (the microbench pattern, verdict round 3's run order): the
//! `RIIR_GDN_CONCAT_WG` sweep {64,128,256} on the incumbent rowtiled8
//! kernel, then the in-tree interleaved-2-bit layout twin
//! (`launch_interleaved` — one coalesced stream instead of two bit-planes;
//! credited to the existing in-tree work). Screening ONLY: a win here is a
//! screen, not evidence of an in-posture win — the gate stays the league
//! A/B at the scored posture (ctx2048 ≥ 1.00×, tg128 ≥ 1.00×, walk pins
//! EXACT). Baseline to beat: 34.8 µs/launch at wg=128 (the v2 read).
//!
//! ## Usage
//!
//! ```bash
//! CARGO_TARGET_DIR=/tmp/i1262-t1b cargo test -p riir-infer-gpu \
//!   --release \
//!   --features "cubecl_runtime,ternary_gemv,ternary_gemm_batched,ternary_deltanet_chunked_prefill,ternary_attention_batched_prefill,deltanet_recurrence_rowpar,params_handle_cache,counter_probe,riir-infer-core/bonsai2_hadamard" \
//!   --test i1262_t1b_concat_arm_screening -- --nocapture --ignored --test-threads=1
//! ```

#![cfg(all(feature = "cubecl_runtime", feature = "ternary_gemv", target_os = "macos", not(debug_assertions)))]

use std::time::Instant;

use katgpt_core::TernaryGroupWeights;
use riir_infer_gpu::cubecl_runtime::{ActiveComputeClient, ActiveRuntime, CubeCLContext};
use riir_infer_gpu::gemv_ternary_cubecl::{
    GemvTernaryCubeCL, InterleavedTernaryHandle, TernaryHandle,
};

const M: usize = 16384;
const N: usize = 5120;
const WARM: usize = 20;
const BURST: usize = 64;
const LAPS: usize = 100;
const BASELINE_US: f64 = 34.8; // the v2 screening read at wg=128

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a: &f64, b: &f64| a.partial_cmp(b).expect("no NaN"));
    v[v.len() / 2]
}

fn synth_weights() -> TernaryGroupWeights {
    let mut w = TernaryGroupWeights::new(M, N);
    let blocks64 = N.div_ceil(64);
    for i in 0..(M * blocks64) {
        let v = (i as u64).wrapping_mul(0x9E3779B97F4A7C15);
        let mut pos = 0u64;
        let mut neg = 0u64;
        for b in 0..32u64 {
            if (v >> b) & 1 == 1 {
                pos |= 1u64 << (b * 2);
            } else {
                neg |= 1u64 << (b * 2 + 1);
            }
        }
        w.pos_bits[i] = pos;
        w.neg_bits[i] = neg;
    }
    let groups_per_row = N.div_ceil(128);
    for g in 0..(M * groups_per_row) {
        w.group_scale[g] = half::f16::from_f32(1.0 + ((g % 8) as f32) * 0.03125);
    }
    w
}

fn screen(
    name: &str,
    client: &ActiveComputeClient,
    x_h: riir_infer_gpu::cubecl_runtime::Handle,
    out_h: riir_infer_gpu::cubecl_runtime::Handle,
    warm: impl Fn(&ActiveComputeClient, riir_infer_gpu::cubecl_runtime::Handle, riir_infer_gpu::cubecl_runtime::Handle),
    launch: impl Fn(&ActiveComputeClient, riir_infer_gpu::cubecl_runtime::Handle, riir_infer_gpu::cubecl_runtime::Handle),
    bytes_per_launch: u64,
) -> f64 {
    for _ in 0..WARM {
        warm(client, x_h.clone(), out_h.clone());
        let _ = client.read_one(out_h.clone());
    }
    let mut us = Vec::with_capacity(LAPS);
    for _ in 0..LAPS {
        let t = Instant::now();
        for _ in 0..BURST {
            launch(client, x_h.clone(), out_h.clone());
        }
        let _ = client.read_one(out_h.clone());
        us.push(t.elapsed().as_secs_f64() * 1e6 / BURST as f64);
    }
    let med = median(&mut us);
    let gbps = bytes_per_launch as f64 / 1e3 / med;
    let vs_base = med / BASELINE_US;
    eprintln!(
        "  {name:<28} {:>8.1} µs/launch {:>7.0} GB/s  vs baseline {:.2}×",
        med, gbps, vs_base
    );
    med
}

#[test]
#[ignore = "GPU screening cell; ~1 min on a Metal box"]
fn i1262_t1b_concat_arm_screening() {
    let ctx = CubeCLContext::new().expect("Metal ctx");
    assert!(ctx.is_metal_adapter(), "the gate REQUIRES Metal");
    let client: ActiveComputeClient = ctx.client();

    let w = synth_weights();
    let handle = TernaryHandle::from_weights(&client, &w);
    let inter_handle = InterleavedTernaryHandle::from_weights(&client, &w);

    let n64 = N.div_ceil(64) as u64;
    let n128 = N.div_ceil(128) as u64;
    let plane_bytes = (M as u64) * n64 * 8;
    let scale_bytes = (M as u64) * n128 * 2;
    let rowtiled_bytes = plane_bytes * 2 + scale_bytes + 4 * N as u64 + 4 * M as u64;
    // The interleaved layout: ONE 2-bit code stream (n/4 bytes per row...
    // 2 bits × n / 8 = n/4 bytes) + the same scales + x + out.
    let inter_code_bytes = (M as u64) * (N as u64 / 4);
    let inter_bytes = inter_code_bytes + scale_bytes + 4 * N as u64 + 4 * M as u64;
    eprintln!(
        "bytes/launch: rowtiled8 ≈ {:.2} MB (planes + scales + x + out) · interleaved ≈ {:.2} MB (code stream + scales + x + out)",
        rowtiled_bytes as f64 / 1e6,
        inter_bytes as f64 / 1e6
    );

    let x: Vec<f32> = (0..N).map(|i| ((i % 251) as f32 * 0.03125) - 4.0).collect();
    let x_h = client.create_from_slice(bytemuck::cast_slice(&x));
    let out_h = client.empty(M);

    eprintln!("─── the wg sweep (rowtiled8, incumbent kernel) — baseline {BASELINE_US} µs @ wg=128 ───");
    let mut best: Option<(&'static str, f64)> = None;
    for wg in [64u32, 128u32, 256u32] {
        let name: &'static str = match wg {
            64 => "rowtiled8 wg=64",
            128 => "rowtiled8 wg=128 (incumbent)",
            _ => "rowtiled8 wg=256",
        };
        let warm = |c: &ActiveComputeClient, xi: riir_infer_gpu::cubecl_runtime::Handle, oi: riir_infer_gpu::cubecl_runtime::Handle| unsafe {
            GemvTernaryCubeCL::launch_rowtiled8_wg::<ActiveRuntime>(c, &handle, xi, oi, wg);
        };
        let launch = |c: &ActiveComputeClient, xi: riir_infer_gpu::cubecl_runtime::Handle, oi: riir_infer_gpu::cubecl_runtime::Handle| unsafe {
            GemvTernaryCubeCL::launch_rowtiled8_wg::<ActiveRuntime>(c, &handle, xi, oi, wg);
        };
        let med = screen(name, &client, x_h.clone(), out_h.clone(), warm, launch, rowtiled_bytes);
        if best.map(|(_, m)| med < m).unwrap_or(true) {
            best = Some((name, med));
        }
    }

    eprintln!("─── the interleaved twin (one coalesced 2-bit stream, wg=256 fixed in-tree) ───");
    let warm_i = |c: &ActiveComputeClient, xi: riir_infer_gpu::cubecl_runtime::Handle, oi: riir_infer_gpu::cubecl_runtime::Handle| unsafe {
        GemvTernaryCubeCL::launch_interleaved::<ActiveRuntime>(c, &inter_handle, xi, oi);
    };
    let launch_i = |c: &ActiveComputeClient, xi: riir_infer_gpu::cubecl_runtime::Handle, oi: riir_infer_gpu::cubecl_runtime::Handle| unsafe {
        GemvTernaryCubeCL::launch_interleaved::<ActiveRuntime>(c, &inter_handle, xi, oi);
    };
    let inter_med = screen(
        "interleaved wg=256",
        &client,
        x_h.clone(),
        out_h.clone(),
        warm_i,
        launch_i,
        inter_bytes,
    );

    eprintln!();
    match best {
        Some((name, med)) if med < BASELINE_US * 0.9 => {
            eprintln!(
                "SCREEN WINNER: {name} at {:.1} µs/launch ({:.0}% of the {BASELINE_US} µs baseline) — a real screen win; the league A/B at the scored posture is the gate before ANY arm code lands.",
                med,
                med / BASELINE_US * 100.0
            );
        }
        Some((name, med)) => {
            eprintln!(
                "NO SCREEN WIN: best {name} {:.1} µs vs baseline {BASELINE_US} µs (within noise) — the wg lever is closed; the interleaved twin read {:.1} µs.",
                med, inter_med
            );
        }
        None => eprintln!("no rows ran"),
    }
    eprintln!("  (screening only — the gate is the league A/B at the scored posture)");
}

// ── v2: the i1262 T1b arm rungs (claim 57f9c5ef) ────────────────────

use cubecl::prelude::ComputeClient;
use cubecl::server::Handle as CubeHandle;
use riir_infer_gpu::gemv_ternary_scale_ab_cubecl::GemvTernaryScaleAbCubeCL;

type LaunchFn = unsafe fn(
    &ComputeClient<ActiveRuntime>,
    &TernaryHandle,
    &CubeHandle,
    CubeHandle,
    CubeHandle,
    u32,
);

/// The arm-run screening: the SHIPPING f16scale incumbent re-based as its
/// own baseline row, then the rung twins — wordpair ILP, tile-4, tile-2 —
/// each with an in-screen G1 exact-compare (bitwise f32, NaN-sentinel
/// coverage) BEFORE its timing leg. A row whose G1 fails prints loud and
/// is excluded from the winner pick: only a bit-identical twin can carry
/// a promote-only landing (the league walk pins are EXACT).
///
/// Rows (wg=128 per the occupancy rule for m≥8192, plus wg=64 for the
/// tile twins' extra workgroup distribution):
///   f16 rowtiled8 wg=128   — the shipping incumbent (the re-based baseline)
///   f16 wordpair  wg=128   — load-width ILP at shipping bytes
///   f16 tile4    wg=128/64 — 131K threads/launch
///   f16 tile2    wg=128/64 — 262K threads/launch
///
/// The occupancy hypothesis under test: the v1 wg sweep held TOTAL threads
/// constant (65K) while the same-harness copy ceiling runs ~2.8M threads at
/// 1124 GB/s — thread count is the axis that sweep could not see.
#[test]
#[ignore = "GPU screening cell v2; ~2 min on a Metal box"]
fn i1262_t1b_concat_arm_screening_v2() {
    let ctx = CubeCLContext::new().expect("Metal ctx");
    assert!(ctx.is_metal_adapter(), "the gate REQUIRES Metal");
    let client: ActiveComputeClient = ctx.client();

    let w = synth_weights();
    let handle = TernaryHandle::from_weights(&client, &w);
    let scale_f16 = handle
        .group_scale_f16
        .clone()
        .expect("the f16 scale buffer must be uploaded (unset RIIR_GEMV_F16_SCALE or set it to 1)");

    let n64 = N.div_ceil(64) as u64;
    let n128 = N.div_ceil(128) as u64;
    let bytes_per_launch =
        (M as u64) * n64 * 8 * 2 + (M as u64) * n128 * 2 + 4 * N as u64 + 4 * M as u64;
    eprintln!(
        "bytes/launch ≈ {:.2} MB (planes ×2 + f16 scales + x + out) · threads/launch: tile8 65_536 · tile4 131_072 · tile2 262_144",
        bytes_per_launch as f64 / 1e6
    );

    let x: Vec<f32> = (0..N).map(|i| ((i % 251) as f32 * 0.03125) - 4.0).collect();
    let x_h = client.create_from_slice(bytemuck::cast_slice(&x));

    // Fresh NaN-prefilled output per leg: the sentinel proves full row
    // coverage BEFORE the exact-compare (cubecl pools buffers — a stale
    // correct result from a previous kernel would otherwise pass).
    let fresh_out = || client.create_from_slice(bytemuck::cast_slice(&vec![f32::NAN; M]));

    let launch_one = |launch: LaunchFn,
                      wg: u32,
                      out_h: CubeHandle| unsafe {
        launch(&client, &handle, &scale_f16, x_h.clone(), out_h, wg)
    };

    // The reference: the shipping kernel at the occupancy-rule wg (the
    // exact dispatch geometry the forward's concat leg rides).
    let ref_out = fresh_out();
    launch_one(
        GemvTernaryScaleAbCubeCL::launch_f16scale_wg::<ActiveRuntime>,
        128,
        ref_out.clone(),
    );
    let ref_bytes = client.read_one(ref_out).expect("read reference");
    let reference = bytemuck::cast_slice::<u8, f32>(&ref_bytes);
    assert!(
        !reference.is_empty() && reference.iter().all(|v| !v.is_nan()),
        "the REFERENCE left NaN rows — the instrument is invalid (sentinel coverage failed on the incumbent itself)"
    );
    let ref_bits: Vec<u32> = reference.iter().map(|v| v.to_bits()).collect();

    let rows: Vec<(&str, LaunchFn, u32)> = vec![
        (
            "f16 rowtiled8 wg=128 (shipping)",
            GemvTernaryScaleAbCubeCL::launch_f16scale_wg::<ActiveRuntime>,
            128,
        ),
        (
            "f16 wordpair wg=128",
            GemvTernaryScaleAbCubeCL::launch_f16scale_wordpair_wg::<ActiveRuntime>,
            128,
        ),
        (
            "f16 tile4 wg=128",
            GemvTernaryScaleAbCubeCL::launch_f16scale_tile4_wg::<ActiveRuntime>,
            128,
        ),
        (
            "f16 tile4 wg=64",
            GemvTernaryScaleAbCubeCL::launch_f16scale_tile4_wg::<ActiveRuntime>,
            64,
        ),
        (
            "f16 tile2 wg=128",
            GemvTernaryScaleAbCubeCL::launch_f16scale_tile2_wg::<ActiveRuntime>,
            128,
        ),
        (
            "f16 tile2 wg=64",
            GemvTernaryScaleAbCubeCL::launch_f16scale_tile2_wg::<ActiveRuntime>,
            64,
        ),
    ];

    let mut best: Option<(&str, f64)> = None;
    let mut baseline_med = 0.0f64;
    for (name, launch, wg) in rows {
        // G1 first: one fresh launch, NaN-sentinel coverage + bitwise exact.
        let g1_out = fresh_out();
        launch_one(launch, wg, g1_out.clone());
        let g1_bytes = client.read_one(g1_out).expect("read g1 output");
        let g1_vals = bytemuck::cast_slice::<u8, f32>(&g1_bytes);
        let nan_rows = g1_vals.iter().filter(|v| v.is_nan()).count();
        let mismatches = ref_bits
            .iter()
            .zip(g1_vals.iter().map(|v| v.to_bits()))
            .filter(|(a, b)| *a != b)
            .count();
        let g1_ok = nan_rows == 0 && mismatches == 0;
        eprintln!(
            "  G1 {name}: {} (nan_rows={nan_rows}, bit_mismatches={mismatches}/{})",
            if g1_ok {
                "EXACT PASS"
            } else {
                "FAIL — VOID as a screen"
            },
            ref_bits.len()
        );
        if !g1_ok {
            continue;
        }

        // Timing leg (the v1 pattern: warm with drains, burst-64 amortized,
        // 100-lap median).
        let warm = |c: &ActiveComputeClient,
                    xi: CubeHandle,
                    oi: CubeHandle| unsafe {
            launch(c, &handle, &scale_f16, xi, oi, wg);
        };
        let launchc = |c: &ActiveComputeClient,
                       xi: CubeHandle,
                       oi: CubeHandle| unsafe {
            launch(c, &handle, &scale_f16, xi, oi, wg);
        };
        let med = screen(
            name,
            &client,
            x_h.clone(),
            fresh_out(),
            warm,
            launchc,
            bytes_per_launch,
        );
        if name.contains("shipping") {
            baseline_med = med;
        }
        if best.map(|(_, m)| med < m).unwrap_or(true) {
            best = Some((name, med));
        }
    }

    eprintln!();
    if baseline_med > 0.0 {
        eprintln!(
            "BASELINE (shipping f16scale rowtiled8 wg=128): {baseline_med:.1} µs/launch ⇒ {:.0} GB/s — the re-based screen baseline",
            bytes_per_launch as f64 / 1e3 / baseline_med
        );
    }
    match best {
        Some((name, med)) if med < baseline_med * 0.9 && baseline_med > 0.0 => {
            eprintln!(
                "SCREEN WINNER: {name} at {med:.1} µs/launch ({:.0}% of the shipping baseline) — a real G1-clean screen win; the league A/B at the scored posture is the gate before ANY dispatch wiring.",
                med / baseline_med * 100.0
            );
        }
        Some((name, med)) => {
            eprintln!(
                "NO SCREEN WIN: best G1-clean row {name} at {med:.1} µs vs shipping baseline {baseline_med:.1} µs (within the 10% noise margin) — the rung class is closed on this instrument.",
            );
        }
        None => eprintln!("NO G1-CLEAN ROW — every twin failed the exact-compare; the screen is VOID"),
    }
    eprintln!("  (screening only — the gate is the league A/B at the scored posture)");
}
