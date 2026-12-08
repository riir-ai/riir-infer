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
    let mut us = Vec::new();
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
