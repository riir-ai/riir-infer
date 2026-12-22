//! Issue 1262 T1b — the DECIDING MICROBENCH (pre-registered in the issue's
//! corrected arm-design row, verdict round `1b9341f3`): the concat GEMV
//! launched ISOLATED at the exact family shape (m=16384, n=5120, rowtiled8
//! at the wg=128 occupancy rule) versus the read-drain floor, to decide:
//! is the concat leg at its achievable ceiling (close it bytes-structural
//! with the corrected label) or is there a kernel-efficiency residue
//! (~0.3-1.1 ms/tok, 2-7% of ALL — open the tiling/packing/occupancy arm)?
//!
//! Isolation: NO model load — a synthetic `TernaryGroupWeights` at the
//! family shape (bulk-filled fields), one `TernaryHandle`, the incumbent
//! launch the forward rides (`launch_rowtiled8_wg`, wg=128), per-lap
//! `read_one` drains (the launch floor + bytes is the priced unit — the
//! same shape the census legs measured).
//!
//! The ceiling: the same byte volume read device→host per lap
//! (`read_one` of a 23.6 MB buffer) — the box's demonstrated byte-moving
//! rate for this volume on the drain path, measured in the SAME run so
//! box-state cancels (the sequential-AB law). An additional whole-model
//! reference rides in the printout: the R0 resident stream achieved
//! ~1.7 TB/s (Bench 1304 addendum).
//!
//! ## Usage
//!
//! ```bash
//! CARGO_TARGET_DIR=/tmp/i1262-t1b cargo test -p riir-infer-gpu \
//!   --release \
//!   --features "cubecl_runtime,ternary_gemv,ternary_gemm_batched,ternary_deltanet_chunked_prefill,ternary_attention_batched_prefill,deltanet_recurrence_rowpar,params_handle_cache,counter_probe,riir-infer-core/bonsai2_hadamard" \
//!   --test i1262_t1b_concat_gemv_bandwidth -- --nocapture --ignored --test-threads=1
//! ```

#![cfg(all(feature = "cubecl_runtime", feature = "ternary_gemv", target_os = "macos", not(debug_assertions)))]

use std::time::Instant;

use katgpt_core::TernaryGroupWeights;
use riir_infer_gpu::cubecl_runtime::{ActiveComputeClient, ActiveRuntime, CubeCLContext};
use riir_infer_gpu::gemv_ternary_cubecl::{GemvTernaryCubeCL, TernaryHandle};

const M: usize = 16384;
const N: usize = 5120;
const WG: u32 = 128; // the m>=8192 occupancy rule (32 rows/wg → 512 wgs)
const WARM: usize = 20;
const LAPS: usize = 200;

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a: &f64, b: &f64| a.partial_cmp(b).expect("no NaN"));
    v[v.len() / 2]
}

fn synth_weights() -> TernaryGroupWeights {
    let mut w = TernaryGroupWeights::new(M, N);
    // Bulk-fill the u64 plane words directly (the fields are pub). The
    // representation invariant pos&neg==0 holds by construction: each u64
    // word's EVEN bits carry pos, ODD bits carry neg.
    let blocks64 = N.div_ceil(64);
    let groups_per_row = N.div_ceil(128);
    for i in 0..(M * blocks64) {
        let v = (i as u64).wrapping_mul(0x9E3779B97F4A7C15);
        let mut pos = 0u64;
        let mut neg = 0u64;
        for b in 0..32u64 {
            let bit = (v >> b) & 1;
            if bit == 1 {
                pos |= 1u64 << (b * 2);
            } else {
                neg |= 1u64 << (b * 2 + 1);
            }
        }
        w.pos_bits[i] = pos;
        w.neg_bits[i] = neg;
    }
    for g in 0..(M * groups_per_row) {
        w.group_scale[g] = half::f16::from_f32(1.0 + ((g % 8) as f32) * 0.03125);
    }
    w
}

#[test]
#[ignore = "GPU microbench; ~1 min on a Metal box"]
fn i1262_t1b_concat_gemv_bandwidth() {
    let laps = std::env::var("T1B_MB_LAPS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(LAPS);

    let ctx = CubeCLContext::new().expect("Metal ctx");
    assert!(ctx.is_metal_adapter(), "the gate REQUIRES Metal");
    let client: ActiveComputeClient = ctx.client();

    let w = synth_weights();
    let handle = TernaryHandle::from_weights(&client, &w);
    eprintln!(
        "handle: m={} n={} blocks64={} groups_per_row={}",
        handle.m, handle.n, handle.blocks64, handle.groups_per_row
    );

    // Bytes the kernel touches per launch (the census formula): pos+neg
    // planes (u32, 2 words per 64-block per row), f16 scales (1 per
    // 128-group per row), the input (n f32), the output (m f32).
    // pos+neg planes: u64 words (8 B) per 64-block per row, 2 planes —
    // 16·⌈n/64⌉·m bytes (the census-lane formula); scales f16: 2·m·⌈n/128⌉.
    let plane_bytes = (M * blocks64_of(N) * 8) as u64;
    let scale_bytes = (M * groups_per_row_of(N) * 2) as u64;
    let bytes_per_launch = plane_bytes * 2 + scale_bytes + 4 * N as u64 + 4 * M as u64;
    eprintln!(
        "bytes/launch ≈ {:.2} MB (planes {:.2} MB ×2, scales {:.2} MB, x {:.3} MB, out {:.3} MB)",
        bytes_per_launch as f64 / 1e6,
        plane_bytes as f64 / 1e6,
        scale_bytes as f64 / 1e6,
        (4 * N) as f64 / 1e6,
        (4 * M) as f64 / 1e6
    );

    let x: Vec<f32> = (0..N).map(|i| ((i % 251) as f32 * 0.03125) - 4.0).collect();
    let x_h = client.create_from_slice(bytemuck::cast_slice(&x));
    let out_h = client.empty(M);

    // ── Leg A: the isolated GEMV, the AMORTIZED-DRAIN variant (i1168
    // phase-(d) pattern): WARM with per-launch drains (the sync floor is
    // not priced), then bursts of `burst` back-to-back launches with ONE
    // read at the end — the per-launch sync floor (~165 µs measured in the
    // first, void run) would otherwise dominate and hide the kernel's
    // streaming rate entirely (the first run read 94 GB/s = the sync
    // floor, VOID as a ceiling read). ──
    for _ in 0..WARM {
        unsafe {
            GemvTernaryCubeCL::launch_rowtiled8_wg::<ActiveRuntime>(
                &client, &handle, x_h.clone(), out_h.clone(), WG,
            );
        }
        let _ = client.read_one(out_h.clone());
    }
    let burst = std::env::var("T1B_MB_BURST")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(64);
    let mut gemv_us = Vec::with_capacity(laps);
    for _ in 0..laps {
        let t = Instant::now();
        for _ in 0..burst {
            unsafe {
                GemvTernaryCubeCL::launch_rowtiled8_wg::<ActiveRuntime>(
                    &client, &handle, x_h.clone(), out_h.clone(), WG,
                );
            }
        }
        let _ = client.read_one(out_h.clone());
        gemv_us.push(t.elapsed().as_secs_f64() * 1e6 / burst as f64);
    }
    let gemv_med = median(&mut gemv_us);
    let gemv_gbps = bytes_per_launch as f64 / 1e3 / gemv_med;
    eprintln!(
        "GEMV isolated (rowtiled8 wg={}, burst={} amortized): {:.1} µs/launch median ({} laps) ⇒ {:.0} GB/s achieved",
        WG, burst, gemv_med, laps, gemv_gbps
    );

    // ── Leg B2: the STREAMING CEILING — CopyCubeCL over the same total
    // traffic (the verdict round 2's named cheap fix: a same-harness ceiling
    // row). n = bytes/8 f32 elems: 4·n read + 4·n write = bytes_per_launch
    // total traffic, the SAME accounting as the GEMV leg (read-mostly).
    // `CopyCubeCL` is the in-tree elementwise copy (split2's sibling). ──
    let copy_elems = bytes_per_launch / 8;
    let copy_in = client.create_from_slice(&vec![0xA5u8; (copy_elems * 4) as usize]);
    let copy_out = client.empty((copy_elems * 4) as usize);
    let mut copy_us = Vec::with_capacity(laps);
    for _ in 0..laps {
        let t = Instant::now();
        for _ in 0..burst {
            unsafe {
                riir_infer_gpu::elementwise_cubecl::CopyCubeCL::launch::<ActiveRuntime>(
                    &client,
                    copy_in.clone(),
                    copy_out.clone(),
                    copy_elems as usize,
                );
            }
        }
        let _ = client.read_one(copy_out.clone());
        copy_us.push(t.elapsed().as_secs_f64() * 1e6 / burst as f64);
    }
    let copy_med = median(&mut copy_us);
    let copy_gbps = bytes_per_launch as f64 / 1e3 / copy_med;
    eprintln!(
        "copy ceiling ({} MB total traffic, in-tree CopyCubeCL): {:.1} µs/launch amortized ⇒ {:.0} GB/s — the same-harness elementwise streaming ceiling",
        bytes_per_launch as f64 / 1e6,
        copy_med,
        copy_gbps
    );

    // ── Leg B: the same byte volume through the drain path (read_one of a
    // 23.6 MB buffer per lap) — the box's demonstrated byte rate for this
    // volume in the SAME run (box-state cancels; the sequential-AB law). ──
    let big_src = client.create_from_slice(&vec![0xA5u8; bytes_per_launch as usize]);
    let mut read_us = Vec::with_capacity(laps);
    for _ in 0..laps {
        let t = Instant::now();
        let _ = client.read_one(big_src.clone());
        read_us.push(t.elapsed().as_secs_f64() * 1e6);
    }
    let read_med = median(&mut read_us);
    let read_gbps = bytes_per_launch as f64 / 1e3 / read_med;
    eprintln!(
        "read_one drain ({} MB): {:.1} µs median ⇒ {:.0} GB/s (the D2H sync floor — reference only, NOT a streaming ceiling; the first run's 94 GB/s read was THIS floor dominating the measurement)",
        bytes_per_launch as f64 / 1e6,
        read_med,
        read_gbps
    );

    // ── The decision printout (the pre-registered rule + the references). ──
    eprintln!();
    eprintln!("DECISION INPUTS:");
    eprintln!("  GEMV isolated:        {:.0} GB/s ({:.1} µs/launch)", gemv_gbps, gemv_med);
    eprintln!("  read_one same-volume: {:.0} GB/s (the D2H drain path — a floor, not a ceiling)", read_gbps);
    eprintln!("  whole-model R0 stream (Bench 1304 addendum): ~1700 GB/s — the box's demonstrated kernel-streaming class");
    eprintln!("  depth census leg read: ~910-1150 GB/s (2.15 GB/tok over 2.352 ms/tok)");
    eprintln!();
    // The honest reference for an ISOLATED amortized launch: the in-situ
    // depth read (~910-1150 GB/s) is itself contaminated by inter-layer
    // overlap; the cleanest comparable is GEMV-isolated vs GEMV-in-situ —
    // the DELTA isolates the forward's pipelining benefit from the kernel.
    let vs_insitu = gemv_gbps / 1030.0; // the midpoint of the census's 910-1150
    if vs_insitu >= 0.9 {
        eprintln!("  ⇒ GEMV isolated ≥ ~90% of the in-situ leg rate: no kernel-efficiency residue — the leg is at its achievable class (the depth census's gap to 1.7 TB/s is inter-launch/depth structure, not the kernel). CLOSE bytes-structural (corrected label).");
    } else if vs_insitu >= 0.6 {
        eprintln!("  ⇒ GEMV isolated at {:.0}% of the in-situ leg rate: unexpected (isolation should not be slower per launch once amortized) — investigate before any verdict.", vs_insitu * 100.0);
    } else {
        eprintln!("  ⇒ GEMV isolated at {:.0}% of the in-situ leg rate: the KERNEL carries the residue — the tiling/packing/occupancy arm opens at (1 - ratio) × the leg's ~2.35 ms/tok depth share.", vs_insitu * 100.0);
    }
    eprintln!("  (decision rule v2 — the per-launch-drain rule was VOID: the sync floor dominated, first run 94 GB/s)");
}

fn blocks64_of(n: usize) -> usize {
    n.div_ceil(64)
}

fn groups_per_row_of(n: usize) -> usize {
    n.div_ceil(128)
}
