//! Issue 1243 — the packed affine32 GEMV kernel against an f64 sum over the
//! block dequantizer's weights, for each format it serves.

#![cfg(all(feature = "qwen38_wgpu", target_os = "macos"))]

use bytemuck::Pod;
use riir_infer_core::quant::affine32::{Affine32, Affine32Block, GROUP};
use riir_infer_core::quant::{iq4xs, q5k, q8kv};
use riir_infer_gpu::cubecl_runtime::CubeCLContext;
use riir_infer_gpu::gemv_affine32_cubecl::Affine32Handle;

/// Error relative to `sum |w x|`, the scale rounding grows with.
const TOL: f64 = 1e-6;

fn check<B: Affine32Block + Pod>(
    f16_at: &[usize],
    m: usize,
    n: usize,
    dequant: impl Fn(&[B], &mut [f32]),
) {
    let mut rng = fastrand::Rng::with_seed((m * n) as u64);
    let mut blocks = vec![B::zeroed(); m * n / (B::GROUPS * GROUP)];
    for block in bytemuck::cast_slice_mut::<B, u8>(&mut blocks).chunks_mut(size_of::<B>()) {
        rng.fill(block);
        for &at in f16_at {
            let v = half::f16::from_f32(rng.f32() * 0.02 - 0.01).to_bits();
            block[at * 2..at * 2 + 2].copy_from_slice(&v.to_ne_bytes());
        }
    }
    let x: Vec<f32> = (0..n).map(|_| rng.f32() * 2.0 - 1.0).collect();
    let mut w = vec![0.0f32; m * n];
    dequant(&blocks, &mut w);

    let client = CubeCLContext::new().expect("gpu context").client();
    let handle = Affine32Handle::upload(&client, &Affine32::from_blocks(&blocks), m, n).unwrap();
    let x_h = client.create_from_slice(bytemuck::cast_slice(&x));
    // NaN, so a row the kernel skips cannot pass as a small error.
    let out = client.create_from_slice(bytemuck::cast_slice(&vec![f32::NAN; m]));
    // SAFETY: x holds n f32, out holds m, and they are separate buffers.
    unsafe { handle.launch(&client, x_h, out.clone()) };
    let bytes = client.read_one(out).expect("read");
    let got: &[f32] = &bytemuck::cast_slice(&bytes)[..m];

    for (r, (got, row)) in got.iter().zip(w.chunks(n)).enumerate() {
        let terms = || {
            row.iter()
                .zip(&x)
                .map(|(w, x)| f64::from(*w) * f64::from(*x))
        };
        let (want, scale) = (terms().sum::<f64>(), terms().map(f64::abs).sum::<f64>());
        let err = (f64::from(*got) - want).abs() / scale;
        assert!(
            err < TOL,
            "{m}x{n} row {r}: got {got}, want {want}, err {err:e}"
        );
    }
}

#[test]
fn matches_the_dequantized_weights() {
    // 13 rows leaves the last workgroup part-filled; 5120 is the 27B width.
    for (m, n) in [(1, 256), (13, 1024), (64, 5120)] {
        check(&[0, 1], m, n, q5k::dequantize_row_q5_k);
        check(&[0], m, n, iq4xs::dequantize_row_iq4_xs);
        check(&[0], m, n, q8kv::dequantize_row_q8_0);
    }
}

#[test]
fn refuses_shapes_it_cannot_cover() {
    let client = CubeCLContext::new().expect("gpu context").client();
    let w = Affine32::from_blocks(&[q8kv::BlockQ8_0 { d: 0, qs: [0; 32] }; 6]);
    assert!(Affine32Handle::upload(&client, &w, 2, 96).is_err());
    assert!(Affine32Handle::upload(&client, &w, 1, 128).is_err());
}
