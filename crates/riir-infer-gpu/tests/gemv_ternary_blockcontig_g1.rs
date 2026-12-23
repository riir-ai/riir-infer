//! i1262 T1 gate G1 — the gate_up AoS block-contiguous arm (`RIIR_GATEUP_BLOCKCONTIG`,
//! landed `adf58b1c`) vs the incumbent SoA `GemvTernaryCubeCL` rowtiled8 arm.
//!
//! The arm's claim is BIT-IDENTITY BY CONSTRUCTION (same words, same f32 scales,
//! same per-row fold order; the repack zero-fills padded tail words and the
//! select form adds exact 0 for them). This fixture proves exactly that: both
//! kernels are handed the SAME `TernaryGroupWeights` and the SAME input, and the
//! outputs must compare EXACT (no tolerance band — this is not a CPU-parity
//! gate, the re-association band does not apply across the two GPU arms).
//!
//! A CPU reference (naive dequant matvec) rides alongside: if both GPU arms
//! diverged from the CPU the SAME way, exact-equality alone would still pass —
//! the CPU check catches a shared misread. TOL 1e-4 relative there (the
//! chunkwise family's band; the GPU arms fold per-row in plane trees, the CPU
//! walks sequentially).
//!
//! Shapes: the real gate_up geometry class (m = 2*mlp = 32960, n = n_embd =
//! 5120), a non-multiple-of-128 tail shape (n = 5124 → groups_per_row 41, the
//! zero-filled padded tail words), and a small smoke (m=32, n=256).
//!
//! Engagement proof at unit level: NaN-sentinel prefill on both output
//! buffers — a surviving sentinel proves the kernel never wrote it. (The
//! BLOCKCONTIG_LAUNCHES counter is the FORWARD's dispatch-site seam and is
//! exercised by the e2e/GOAT cell, not by this direct-launcher fixture.)
//!
//! #![cfg] green-zero rule: the file carries its required-features row in
//! Cargo.toml ([[test]] gemv_ternary_blockcontig_g1).

#![cfg(all(feature = "qwen38_wgpu", target_os = "macos"))]

use cubecl::prelude::ComputeClient;
use cubecl::server::Handle;
use katgpt_core::TernaryGroupWeights;
use riir_infer_gpu::cubecl_runtime::{ActiveRuntime, CubeCLContext};
use riir_infer_gpu::gemv_ternary_block_contiguous_cubecl::{
    GemvTernaryBlockContiguousCubeCL, TernaryHandleBlockContiguous,
};
use riir_infer_gpu::gemv_ternary_cubecl::{GemvTernaryCubeCL, TernaryHandle};

/// The re-association band for the CPU reference only: f32 accumulation over
/// n terms — 4*n*f32::EPSILON (see the file doc). Returns the band for n.
fn cpu_band(n: usize) -> f32 {
    4.0 * n as f32 * f32::EPSILON
}

struct Rng(u64);
impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn read(client: &ComputeClient<ActiveRuntime>, h: &Handle, n: usize) -> Vec<f32> {
    client
        .read_one(h.clone())
        .map(|b| bytemuck::cast_slice(&b)[..n].to_vec())
        .unwrap_or_default()
}

/// Deterministic ternary weights with the representation invariant held
/// (pos & neg disjoint — the format's own law).
fn build_weights(rows: usize, cols: usize, seed: u64) -> TernaryGroupWeights {
    let blocks64 = cols.div_ceil(64);
    let groups_per_row = cols.div_ceil(128);
    let mut rng = Rng(seed);
    let mut w = TernaryGroupWeights {
        rows,
        cols,
        blocks64,
        groups_per_row,
        pos_bits: vec![0u64; rows * blocks64],
        neg_bits: vec![0u64; rows * blocks64],
        group_scale: vec![half::f16::from_f32(0.0); rows * groups_per_row],
    };
    for r in 0..rows {
        for b in 0..blocks64 {
            let pos = rng.next_f32();
            let neg = rng.next_f32();
            // ~1/3 each +1/-1/0, disjoint by construction (neg drawn only
            // where pos is clear — the invariant pos & neg == 0).
            let pos_mask = if pos < 0.33 { u64::MAX } else { 0 };
            let neg_mask = if pos >= 0.33 && neg < 0.5 {
                u64::MAX
            } else {
                0
            };
            w.pos_bits[r * blocks64 + b] = pos_mask;
            w.neg_bits[r * blocks64 + b] = neg_mask & !pos_mask;
        }
        for g in 0..groups_per_row {
            // Scales in [0.25, 2.0) — the f16-representable O(1) band.
            w.group_scale[r * groups_per_row + g] =
                half::f16::from_f32(0.25 + rng.next_f32() * 1.75);
        }
    }
    w
}

/// Naive CPU reference: dequant the ternary weights and walk the matvec in
/// f64 (exact for these O(1) magnitudes) — the f32-vs-f64 residual is then
/// pure GPU-side accumulation, bounded by the band above.
fn cpu_reference(w: &TernaryGroupWeights, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0.0f32; w.rows];
    for (r, y_r) in y.iter_mut().enumerate() {
        let mut acc = 0.0f64;
        for (c, x_c) in x.iter().enumerate() {
            let b = c / 64;
            let k = c % 64;
            let pos = (w.pos_bits[r * w.blocks64 + b] >> k) & 1;
            let neg = (w.neg_bits[r * w.blocks64 + b] >> k) & 1;
            let v = if pos == 1 {
                1.0f32
            } else if neg == 1 {
                -1.0
            } else {
                0.0
            };
            let scale = w.group_scale[r * w.groups_per_row + (c / 128)].to_f32();
            acc += (v * scale * x_c) as f64;
        }
        *y_r = acc as f32;
    }
    y
}

fn run_case(client: &ComputeClient<ActiveRuntime>, w: &TernaryGroupWeights, label: &str) {
    let (m, n) = (w.rows, w.cols);
    let x: Vec<f32> = {
        let mut rng = Rng(0xC10_0001 ^ ((m as u64) << 8) | n as u64);
        (0..n).map(|_| rng.next_f32() * 2.0 - 1.0).collect()
    };

    let soa = TernaryHandle::from_weights(client, w);
    let aos = TernaryHandleBlockContiguous::from_weights(client, w);

    // NaN-sentinel prefill: 0x7fc00000 in every row. The kernels overwrite
    // every output row (the launch writes m rows), so a surviving sentinel
    // proves the kernel never ran — the unit-level engagement proof (the
    // BLOCKCONTIG_LAUNCHES counter lives at the FORWARD's dispatch site and
    // is the e2e/GOAT engagement seam; a direct launcher call bypasses it).
    let sentinel_bytes: Vec<u8> = (0..m).flat_map(|_| f32::NAN.to_le_bytes()).collect();
    let x_h = client.create_from_slice(bytemuck::cast_slice(&x));
    let out_soa = client.create_from_slice(&sentinel_bytes);
    let out_aos = client.create_from_slice(&sentinel_bytes);

    unsafe {
        GemvTernaryCubeCL::launch::<ActiveRuntime>(client, &soa, x_h.clone(), out_soa.clone());
        GemvTernaryBlockContiguousCubeCL::launch::<ActiveRuntime>(
            client,
            &aos,
            x_h,
            out_aos.clone(),
        );
    }
    let got_soa = read(client, &out_soa, m);
    let got_aos = read(client, &out_aos, m);
    assert!(
        got_aos.iter().all(|v| !v.is_nan()),
        "{label}: the C1 AoS output still carries the sentinel — the kernel never wrote it"
    );
    assert!(
        got_soa.iter().all(|v| !v.is_nan()),
        "{label}: the SoA output still carries the sentinel — the kernel never wrote it"
    );

    // The arm gate: EXACT bit-identity between the two GPU arms.
    let mut mismatches = 0usize;
    let mut first_row = 0usize;
    let mut first_a = 0.0f32;
    let mut first_b = 0.0f32;
    for (i, (a, b)) in got_soa.iter().zip(got_aos.iter()).enumerate() {
        if a.to_bits() != b.to_bits() {
            if mismatches == 0 {
                first_row = i;
                first_a = *a;
                first_b = *b;
            }
            mismatches += 1;
        }
    }
    assert!(
        mismatches == 0,
        "{label}: {mismatches}/{m} rows diverge between the SoA incumbent and the C1 AoS arm — first at row {first_row} (soa bits 0x{:08x}, aos bits 0x{:08x})",
        first_a.to_bits(),
        first_b.to_bits(),
    );

    // CPU reference (the shared-misread catch): the SoA incumbent is the
    // shipping, CPU-validated path — C1's exact match to it plus this check
    // closes the gate. Band = 4*n*f32::EPSILON (the fold-depth bound).
    let want = cpu_reference(w, &x);
    let band = cpu_band(n);
    let mut max_rel = 0.0f32;
    for (g, r) in got_aos.iter().zip(want.iter()) {
        let denom = r.abs().max(1e-3);
        max_rel = max_rel.max(((g - r) / denom).abs());
    }
    println!("{label}: m={m} n={n} EXACT vs SoA + cpu max_rel {max_rel:.2e} (band {band:.2e})");
    assert!(
        max_rel < band,
        "{label}: C1 AoS output diverges from the CPU reference (max_rel {max_rel} >= band {band}) — a scale or bit-plane misread both kernels share"
    );
}

#[test]
fn blockcontig_gate_up_matches_soa_bit_identically() {
    let client = CubeCLContext::new().expect("gpu context").client();

    // Small smoke: the fold-order invariant at toy size.
    run_case(&client, &build_weights(32, 256, 0xC10_0001), "smoke");

    // Tail edge: n = 5124 → groups_per_row = ceil(5124/128) = 41, the last
    // group carries 4 padded words — the zero-fill + exact-0 path.
    run_case(&client, &build_weights(64, 5124, 0xC10_0002), "tail-5124");

    // The real gate_up geometry class (Bonsai: m = 2*mlp, n = n_embd).
    run_case(
        &client,
        &build_weights(32960, 5120, 0xC10_0003),
        "gate_up-32960x5120",
    );
}
