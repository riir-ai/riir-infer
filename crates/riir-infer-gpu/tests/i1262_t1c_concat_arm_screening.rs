//! Issue 1262 T1c — the ffn_down family's arm screening, on the down-GEMV
//! geometry (m=5120 out rows, n=16480 = mlp hidden; 22.5 MB f16-scale
//! weights per launch). Bench 1306's census: the leg is KERNEL-BOUND at
//! the scored posture (494 GB/s marginal = 29% of the in-posture class),
//! so isolated screen wins are expected to transfer — the GOAT A/B at the
//! scored posture stays the promotion gate.
//!
//! The lever (pre-registered FROM the census): the TILE-WIDTH axis, the
//! OPPOSITE direction from T1b — tile-16/tile-32 halve/quarter the plane
//! count (640→320/160) and the ~42 MB/launch of L2 input re-read traffic
//! that dominates this shape. tile-4/tile-2 screen the opposing pressure
//! (parallelism vs input traffic).
//!
//! Baseline to beat: the shipping tile-8 f16scale at wg=64 — the
//! Issue-1114 occupancy rule's dispatch for m=5120 (the geometry the
//! forward rides; the census's 45.4 µs/launch marginal floor is the
//! in-posture anchor, the isolated number prices its own).
//!
//! Every row carries the in-screen G1 bitwise exact-compare vs the
//! shipping incumbent (NaN-sentinel coverage first) — only a bit-identical
//! twin can carry a promote-only landing.
//!
//! ## Usage
//!
//! ```bash
//! CARGO_TARGET_DIR=/tmp/i1262-arm cargo test -p riir-infer-gpu \
//!   --release \
//!   --features "cubecl_runtime,ternary_gemv,ternary_gemm_batched,ternary_deltanet_chunked_prefill,ternary_attention_batched_prefill,deltanet_recurrence_rowpar,params_handle_cache,counter_probe,riir-infer-core/bonsai2_hadamard" \
//!   --test i1262_t1c_concat_arm_screening -- --nocapture --ignored --test-threads=1
//! ```

#![cfg(all(feature = "cubecl_runtime", feature = "ternary_gemv", target_os = "macos", not(debug_assertions)))]

use std::time::Instant;

use cubecl::prelude::ComputeClient;
use cubecl::server::Handle as CubeHandle;
use katgpt_core::TernaryGroupWeights;
use riir_infer_gpu::cubecl_runtime::{ActiveComputeClient, ActiveRuntime, CubeCLContext};
use riir_infer_gpu::gemv_ternary_scale_ab_cubecl::GemvTernaryScaleAbCubeCL;
use riir_infer_gpu::gemv_ternary_cubecl::TernaryHandle;

const M: usize = 5120; // the down GEMV's out rows (n_embd)
const N: usize = 16480; // mlp hidden
const WARM: usize = 20;
const BURST: usize = 64;
const LAPS: usize = 100;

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
    x_h: CubeHandle,
    out_h: CubeHandle,
    warm: impl Fn(&ActiveComputeClient, CubeHandle, CubeHandle),
    launch: impl Fn(&ActiveComputeClient, CubeHandle, CubeHandle),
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
    eprintln!(
        "  {name:<26} {:>8.1} µs/launch {:>7.0} GB/s",
        med, gbps
    );
    med
}

#[test]
#[ignore = "GPU screening cell; ~2 min on a Metal box"]
fn i1262_t1c_ffn_down_arm_screening() {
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
        "bytes/launch ≈ {:.2} MB · planes/threads: tile8 640/20_480 · tile16 320/10_240 · tile32 160/5_120 · tile4 1280/40_960 · tile2 2560/81_920 (at wg=64)",
        bytes_per_launch as f64 / 1e6
    );

    let x: Vec<f32> = (0..N).map(|i| ((i % 251) as f32 * 0.03125) - 4.0).collect();
    let x_h = client.create_from_slice(bytemuck::cast_slice(&x));

    let fresh_out = || client.create_from_slice(bytemuck::cast_slice(&vec![f32::NAN; M]));

    type LaunchFn = unsafe fn(
        &ComputeClient<ActiveRuntime>,
        &TernaryHandle,
        &CubeHandle,
        CubeHandle,
        CubeHandle,
        u32,
    );

    let launch_one = |launch: LaunchFn, wg: u32, out_h: CubeHandle| unsafe {
        launch(&client, &handle, &scale_f16, x_h.clone(), out_h, wg)
    };

    // The reference: the shipping kernel at the occupancy-rule wg (the
    // exact dispatch geometry the forward's down GEMV rides).
    let ref_out = fresh_out();
    launch_one(
        GemvTernaryScaleAbCubeCL::launch_f16scale_wg::<ActiveRuntime>,
        64,
        ref_out.clone(),
    );
    let ref_bytes = client.read_one(ref_out).expect("read reference");
    let reference = bytemuck::cast_slice::<u8, f32>(&ref_bytes);
    assert!(
        !reference.is_empty() && reference.iter().all(|v| !v.is_nan()),
        "the REFERENCE left NaN rows — the instrument is invalid"
    );
    let ref_bits: Vec<u32> = reference.iter().map(|v| v.to_bits()).collect();

    let rows: Vec<(&str, LaunchFn, u32)> = vec![
        (
            "f16 tile8 wg=64 (shipping)",
            GemvTernaryScaleAbCubeCL::launch_f16scale_wg::<ActiveRuntime>,
            64,
        ),
        (
            "f16 tile8 wg=128",
            GemvTernaryScaleAbCubeCL::launch_f16scale_wg::<ActiveRuntime>,
            128,
        ),
        (
            "f16 tile16 wg=64",
            GemvTernaryScaleAbCubeCL::launch_f16scale_tile16_wg::<ActiveRuntime>,
            64,
        ),
        (
            "f16 tile16 wg=128",
            GemvTernaryScaleAbCubeCL::launch_f16scale_tile16_wg::<ActiveRuntime>,
            128,
        ),
        (
            "f16 tile32 wg=32",
            GemvTernaryScaleAbCubeCL::launch_f16scale_tile32_wg::<ActiveRuntime>,
            32,
        ),
        (
            "f16 tile32 wg=64",
            GemvTernaryScaleAbCubeCL::launch_f16scale_tile32_wg::<ActiveRuntime>,
            64,
        ),
        (
            "f16 tile4 wg=64 (control)",
            GemvTernaryScaleAbCubeCL::launch_f16scale_tile4_wg::<ActiveRuntime>,
            64,
        ),
        (
            "f16 tile2 wg=64 (control)",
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

        let warm = |c: &ActiveComputeClient, xi: CubeHandle, oi: CubeHandle| unsafe {
            launch(c, &handle, &scale_f16, xi, oi, wg);
        };
        let launchc = |c: &ActiveComputeClient, xi: CubeHandle, oi: CubeHandle| unsafe {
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
            "BASELINE (shipping f16scale tile8 wg=64): {baseline_med:.1} µs/launch ⇒ {:.0} GB/s — the census's in-posture anchor is 45.4 µs marginal",
            bytes_per_launch as f64 / 1e3 / baseline_med
        );
    }
    match best {
        Some((name, med)) if med < baseline_med * 0.9 && baseline_med > 0.0 => {
            eprintln!(
                "SCREEN WINNER: {name} at {med:.1} µs/launch ({:.0}% of the shipping baseline) — kernel-bound family: isolated wins are expected to transfer; the GOAT A/B at the scored posture is the gate.",
                med / baseline_med * 100.0
            );
        }
        Some((name, med)) => {
            eprintln!(
                "NO SCREEN WIN: best G1-clean row {name} at {med:.1} µs vs shipping baseline {baseline_med:.1} µs (within the 10% noise margin) — the tile-width class closes on this instrument."
            );
        }
        None => eprintln!("NO G1-CLEAN ROW — every twin failed the exact-compare; the screen is VOID"),
    }
    eprintln!("  (screening only — the gate is the GOAT A/B at the scored posture)");
}
