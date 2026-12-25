//! Issue 1364 T3 — the served-path correction epilogue's GPU gate.
//!
//! Two layers on the REAL Metal device (synthetic data, no model GGUF):
//!
//! 1. KERNEL unit: `ScaleShiftCubeCL` in-place `x[i] = λ·x[i] + μ` —
//!    identity `(1, 0)` bit-exact, pure scale `(s, 0)` exact, affine
//!    `(1, b)` within the FMA-contraction tolerance (the GPU may fuse
//!    the mul-add into one rounding; the adjudication never couples to
//!    it — `corrected_divergence` is f64 over the RAW pairs), and the
//!    explicit-`n` bounds arm (len below the handle's declared size
//!    processes exactly len elements — the len-derived-binding law).
//! 2. SERVED-PATH machinery e2e through the REAL `dispatch_prefill_with`
//!    seam with the correction env armed: over `SAMPLE_STRIDE + 2`
//!    dispatches the clean synthetic family must NEVER latch, the fit
//!    must arm, every scored corrected divergence must sit under the
//!    center, and the LAST (unsampled) dispatch's served output must
//!    equal `λ·raw + μ` against the SAME production kernel's raw output
//!    — the epilogue-on-device proof.
//!
//! The served-path arm is ENV-GATED (the promote-only law: the lane
//! cannot arm itself at runtime): run with
//! `RIIR_DRIFT_GUARD_CORRECT=1 cargo test … --test i1364_drift_correct_t3_gpu`.
//! Without the env the arm SKIPs LOUD (a deferral, never a green); with
//! the guard demoted or the INJECT tripwire on it refuses — a misread
//! posture is worse than a skip.
//!
//! Runs under `--features drift_correct` on macOS + a Metal device. Box
//! state is quoted in the output (the harness law) — this cell measures
//! CORRECTNESS, never a timing claim (T5 is the rig cell).
#![cfg(all(feature = "drift_correct", target_os = "macos"))]

use std::sync::Arc;

use cubecl::client::ComputeClient;
use riir_infer_gpu::cubecl_runtime::{ActiveRuntime, CubeCLContext};
use riir_infer_gpu::drift_correct::{correct_armed, corrector};
use riir_infer_gpu::drift_correct_gpu::ScaleShiftCubeCL;
use riir_infer_gpu::drift_guard;
use riir_infer_gpu::gemm_dense_f16_metal_zero_copy::MetalDenseF16ZeroCopyGemm;

/// Deterministic pseudo-random f32 in [-1, 1] (the cells' LCG — no RNG
/// dependency, replayable).
fn lcg_f32(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let bits = (*state >> 33) as u32;
    (bits as f32 / u32::MAX as f32) * 2.0 - 1.0
}

fn f16_bytes(v: &[f32]) -> Vec<u8> {
    let hs: Vec<half::f16> = v.iter().map(|x| half::f16::from_f32(*x)).collect();
    bytemuck::cast_slice(&hs).to_vec()
}

type GpuParts = (
    ComputeClient<ActiveRuntime>,
    Arc<MetalDenseF16ZeroCopyGemm>,
    Arc<MetalDenseF16ZeroCopyGemm>,
    Arc<wgpu::Device>,
    Arc<wgpu::Queue>,
);

fn gpu_parts() -> Result<GpuParts, String> {
    let ctx = CubeCLContext::new().map_err(|e| format!("gpu context: {e}"))?;
    let (dev, queue) = match (ctx.wgpu_device(), ctx.wgpu_queue()) {
        (Some(d), Some(q)) => (d.clone(), q.clone()),
        _ => return Err("no Metal wgpu CubeCL backend".into()),
    };
    let msl: &'static str = include_str!("../src/gemm_dense_f16h_metal_tensor.metal");
    let prod =
        MetalDenseF16ZeroCopyGemm::new_with_gemm_source(dev.clone(), queue.clone(), true, msl)?;
    let exact =
        MetalDenseF16ZeroCopyGemm::new_with_gemm_source(dev.clone(), queue.clone(), false, msl)?;
    let client = ctx.client();
    Ok((client, Arc::new(prod), Arc::new(exact), dev, queue))
}

#[test]
fn t3_scale_shift_kernel_arms() {
    let ctx = match CubeCLContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[t3] SKIP loud — no GPU context: {e}");
            return;
        }
    };
    let client = ctx.client();

    let n = 1024usize;
    let mut state = 0x1364u64;
    let host: Vec<f32> = (0..n).map(|_| lcg_f32(&mut state)).collect();

    // Identity (1, 0): bit-exact passthrough (fma(1, x, 0) = x).
    let x = client.create_from_slice(bytemuck::cast_slice(&host));
    unsafe { ScaleShiftCubeCL::launch::<ActiveRuntime>(&client, x.clone(), n, n, 1.0, 0.0) };
    let read = client.read_one(x).expect("readback");
    let out: &[f32] = bytemuck::cast_slice(&read);
    for (i, (h, o)) in host.iter().zip(out.iter()).enumerate() {
        assert_eq!(h.to_bits(), o.to_bits(), "identity arm moved element {i}");
    }

    // Pure scale (2, 0): exact doubling (fma(s, x, 0) rounds the product
    // once — the same rounding as s·x).
    let x = client.create_from_slice(bytemuck::cast_slice(&host));
    unsafe { ScaleShiftCubeCL::launch::<ActiveRuntime>(&client, x.clone(), n, n, 2.0, 0.0) };
    let read = client.read_one(x).expect("readback");
    let out: &[f32] = bytemuck::cast_slice(&read);
    for (i, (h, o)) in host.iter().zip(out.iter()).enumerate() {
        let expected = 2.0f32 * h;
        assert_eq!(
            expected.to_bits(),
            o.to_bits(),
            "scale arm element {i}: {o} vs 2·{h}"
        );
    }

    // Affine (1, 0.5): within the FMA-contraction tolerance (1 ulp).
    let x = client.create_from_slice(bytemuck::cast_slice(&host));
    unsafe { ScaleShiftCubeCL::launch::<ActiveRuntime>(&client, x.clone(), n, n, 1.0, 0.5) };
    let read = client.read_one(x).expect("readback");
    let out: &[f32] = bytemuck::cast_slice(&read);
    let mut max_ulp = 0u32;
    for (h, o) in host.iter().zip(out.iter()) {
        let expected = *h + 0.5f32;
        let ulp = expected.to_bits().abs_diff(o.to_bits());
        max_ulp = max_ulp.max(ulp);
    }
    assert!(
        max_ulp <= 1,
        "affine arm drifted {max_ulp} ulp (FMA contraction tolerance is 1)"
    );

    // The bounds arm: len BELOW the handle's declared size processes
    // exactly len elements (the explicit-n law).
    let big = vec![1.5f32; 4096];
    let x = client.create_from_slice(bytemuck::cast_slice(&big));
    unsafe {
        ScaleShiftCubeCL::launch::<ActiveRuntime>(&client, x.clone(), big.len(), 100, 3.0, 0.0)
    };
    let read = client.read_one(x).expect("readback");
    let out: &[f32] = bytemuck::cast_slice(&read);
    for (i, o) in out.iter().enumerate() {
        let expected = if i < 100 { 4.5f32 } else { 1.5f32 };
        assert_eq!(
            expected.to_bits(),
            o.to_bits(),
            "bounds arm element {i}: {o} vs {expected}"
        );
    }
    eprintln!("[t3] kernel arms green (identity/scale/affine/bounds)");
}

#[test]
fn t3_served_path_machinery_e2e() {
    // Posture gates (loud, never silent): the tripwire off, the guard
    // armed, the correction env armed.
    if std::env::var("RIIR_DRIFT_GUARD_INJECT").as_deref() == Ok("1") {
        panic!(
            "RIIR_DRIFT_GUARD_INJECT=1 — the T3 served-path e2e needs the tripwire off \
             (the INJECT scalar is never a fit corpus)"
        );
    }
    if !drift_guard::drift_guard_armed() {
        panic!(
            "RIIR_DRIFT_GUARD is demoted — unset it for the T3 served-path e2e \
             (the guard must be armed)"
        );
    }
    if !correct_armed() {
        eprintln!(
            "[t3] SKIP loud — RIIR_DRIFT_GUARD_CORRECT is not armed: run with \
             RIIR_DRIFT_GUARD_CORRECT=1 (the promote-only law: the cell cannot arm \
             the lane itself)"
        );
        return;
    }

    let (client, prod, _exact, dev, queue) = match gpu_parts() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("[t3] SKIP loud — no GPU context: {e}");
            return;
        }
    };
    drift_guard::metal::install_exact_mm(
        dev,
        queue,
        include_str!("../src/gemm_dense_f16h_metal_tensor.metal"),
    )
    .expect("exact twin install");

    let (m, n, p) = (256usize, 256usize, 64usize);
    let family = drift_guard::family_key(m, n);
    assert!(
        !drift_guard::guard().is_latched(family),
        "the e2e family must start clean (the process-global guard is fresh in this binary)"
    );

    // Synthetic weights + f16 activations (the serving posture's
    // contract — the forward casts before dispatch).
    let mut state = 0x99u64;
    let w_host: Vec<f32> = (0..m * n).map(|_| lcg_f32(&mut state) * 0.1).collect();
    let x_host: Vec<f32> = (0..p * n).map(|_| lcg_f32(&mut state)).collect();
    let w = client.create_from_slice(&f16_bytes(&w_host));
    let x = client.create_from_slice(&f16_bytes(&x_host));
    let out = client.create_from_slice(&vec![0u8; p * m * 4]);

    // Drive SAMPLE_STRIDE + 2 dispatches through the REAL seam (samples
    // at 0 and SAMPLE_STRIDE arm + refresh the fit; every other dispatch
    // is the unsampled epilogue path). The clean family must never latch.
    for k in 0..(drift_guard::SAMPLE_STRIDE + 2) {
        let handled =
            drift_guard::metal::dispatch_prefill_with(&client, &prod, &w, m, n, &x, &out, p);
        assert!(
            handled,
            "dispatch {k}: the guard seam must handle the dispatch"
        );
        assert!(
            !drift_guard::guard().is_latched(family),
            "dispatch {k}: the clean family latched — the corrected posture must keep it \
             serving"
        );
    }

    // The corrector engaged: pairs admitted, fit armed, λ ≈ 1 on a clean
    // family, every scored corrected divergence under the center.
    let fit = corrector()
        .fit_of(family)
        .expect("the fit must be armed after two sampled dispatches");
    assert!(
        (fit.lambda - 1.0).abs() < 5.0e-3,
        "clean-family fit λ {} drifted from 1",
        fit.lambda
    );
    assert!(
        fit.mu.abs() < 5.0e-3,
        "clean-family fit μ {} drifted from 0",
        fit.mu
    );
    let max_corr = corrector()
        .max_corrected_div_of(family)
        .expect("scored samples exist");
    assert!(
        max_corr < drift_guard::DIV_CENTER,
        "corrected divergence {max_corr:.3e} breached the center {:.1e}",
        drift_guard::DIV_CENTER
    );

    // The epilogue-on-device proof: the LAST seam dispatch was unsampled
    // and applied `λ·raw + μ` with the final fit. Run the SAME production
    // kernel raw into a scratch handle and compare elementwise.
    let raw = client.create_from_slice(&vec![0u8; p * m * 4]);
    prod.dispatch(&client, &w, m, n, &x, &raw, p)
        .expect("raw dispatch");
    prod.wait_last();
    let served = client.read_one(out.clone()).expect("served readback");
    let raw_r = client.read_one(raw).expect("raw readback");
    let served_f: &[f32] = bytemuck::cast_slice(&served);
    let raw_f: &[f32] = bytemuck::cast_slice(&raw_r);
    let (lambda, mu) = (fit.lambda as f32, fit.mu as f32);
    let mut max_ulp = 0u32;
    for (i, (s, r)) in served_f.iter().zip(raw_f.iter()).enumerate() {
        let expected = lambda * r + mu;
        let ulp = expected.to_bits().abs_diff(s.to_bits());
        max_ulp = max_ulp.max(ulp);
        if i >= 4096 {
            break; // the bounded spot-check (the readback law's spirit)
        }
    }
    assert!(
        max_ulp <= 2,
        "the served output is not λ·raw + μ: max drift {max_ulp} ulp (λ={lambda}, μ={mu}; \
         2-ulp budget covers the fma contraction + the fit's f64→f32 cast)"
    );

    eprintln!(
        "[t3] served-path green: {} dispatches, no latch, fit (λ={:.6}, μ={:.3e}), \
         max corrected div {max_corr:.3e} < center {:.1e}, epilogue drift {max_ulp} ulp",
        drift_guard::SAMPLE_STRIDE + 2,
        fit.lambda,
        fit.mu,
        drift_guard::DIV_CENTER,
    );
}
