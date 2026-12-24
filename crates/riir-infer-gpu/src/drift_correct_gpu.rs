//! The drift-correct served-path epilogue (issue 1364 T3): the in-place
//! `output[i] = λ·output[i] + μ` elementwise kernel the corrected
//! posture applies to EVERY served dispatch of an armed family — the
//! replacement protection for the demote-on-corrected-divergence law
//! (without it, a drift a scalar pair absorbs would stop triggering
//! demotion while users keep receiving the drifted output).
//!
//! Kernel shape follows the `elementwise_cubecl` family (256-thread
//! workgroups, the explicit-`n` bound — the len-derived-binding law:
//! the processed range is the caller's `len` param, never the bound
//! buffer's declared size; the bounds guard absorbs an oversized
//! handle). λ/μ ride the params-handle cache (`params_handle_cache`,
//! implied by `drift_correct`): the fit only changes at refits (one per
//! SAMPLE_STRIDE dispatches per family), so the per-dispatch cost is a
//! blake3 hit — the create_from_slice flush storm class (Issue 761)
//! must never ride the serving hot path.
//!
//! Numerics: `λ·x + μ` in f32 — the GPU may contract the mul-add into
//! an FMA (one rounding), so the corrected output can differ from a
//! CPU mul-then-add by ≤1 ulp; the decision divergence
//! (`corrected_divergence`) is computed in f64 from the RAW pairs, so
//! the adjudication is never fma-coupled. `λ = 1, μ = 0` is bit-exact
//! identity (`fma(1, x, 0) = x`; `fma(x, 1, μ) = x + μ`), and `μ = 0`
//! preserves the product's rounding — the demote-of-nothing postures
//! are bit-identical.

#[cfg(feature = "drift_correct")]
use cubecl::prelude::*;
#[cfg(feature = "drift_correct")]
use cubecl::server::Handle;

#[cfg(feature = "drift_correct")]
use crate::cubecl_runtime::{ActiveRuntime, debug_assert_binding_at_least};
#[cfg(feature = "drift_correct")]
use crate::drift_correct::Fit;

/// The served-path correction epilogue kernel: in-place
/// `x[i] = λ·x[i] + μ` over the explicit `n` bound.
///
/// ## Dispatch
///
/// `capped_cube_count(ceil(n/256))`, `CubeDim::new_1d(256)` — the
/// elementwise family's shape (the 2D fold past the workgroup cap, the
/// bounds guard absorbing the tail).
#[cfg(feature = "drift_correct")]
#[cube(launch_unchecked)]
fn scale_shift_f32(x: &mut [f32], fparams: &[f32], uparams: &[u32]) {
    let n = uparams[0usize] as usize;
    let lambda = fparams[0usize];
    let mu = fparams[1usize];
    let tid = ABSOLUTE_POS;

    if tid < n {
        x[tid] = lambda * x[tid] + mu;
    }
}

/// The launcher ([`scale_shift_f32`]): in-place `x[i] = λ·x[i] + μ`
/// over `len` elements of a handle backing `x_len` f32.
#[cfg(feature = "drift_correct")]
pub struct ScaleShiftCubeCL;

#[cfg(feature = "drift_correct")]
impl ScaleShiftCubeCL {
    /// In-place `x[i] = λ·x[i] + μ` over `len` elements.
    ///
    /// # Safety
    ///
    /// `x_handle` must back `x_len` f32 with `len <= x_len` (the guard's
    /// output handle backs exactly the `p·m` f32 the GEMM wrote — the
    /// dispatch contract); `len` is the logical extent the kernel
    /// bounds-checks.
    pub unsafe fn launch<R: Runtime>(
        client: &ComputeClient<R>,
        x_handle: Handle,
        x_len: usize,
        len: usize,
        lambda: f32,
        mu: f32,
    ) {
        debug_assert_binding_at_least(&x_handle, x_len, "ScaleShift::x");
        assert!(len <= x_len, "scale-shift: extent {len} > {x_len}");
        let fparams: &[f32] = &[lambda, mu];
        let fparams_handle = crate::params_cache::params_handle(client, f32::as_bytes(fparams));
        let uparams: &[u32] = &[len as u32];
        let uparams_handle = crate::params_cache::params_handle(client, u32::as_bytes(uparams));
        let n_wg = elementwise_wg_count(len);
        // SAFETY: extents asserted above; the kernel bounds-checks
        // tid < n.
        unsafe {
            scale_shift_f32::launch_unchecked::<R>(
                client,
                capped_cube_count(n_wg),
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(x_handle, x_len),
                BufferArg::from_raw_parts(fparams_handle, 2),
                BufferArg::from_raw_parts(uparams_handle, 1),
            );
        }
    }
}

#[cfg(feature = "drift_correct")]
fn elementwise_wg_count(n: usize) -> u32 {
    n.div_ceil(256).max(1) as u32
}

/// The per-dimension dispatch cap (wgpu: 65535 workgroups per grid
/// dimension) with the 2D fold past it — the elementwise family's
/// `capped_cube_count` shape (the ABSOLUTE_POS grid-linearized id makes
/// every flat kernel here 2D-transparent; the excess tail workgroups
/// hit the kernel's own bounds guard).
#[cfg(feature = "drift_correct")]
fn capped_cube_count(n_wg: u32) -> CubeCount {
    const MAX_WG_PER_DIM: u64 = 65_535;
    let n_wg = (n_wg as u64).max(1);
    if n_wg <= MAX_WG_PER_DIM {
        CubeCount::Static(n_wg as u32, 1, 1)
    } else {
        let y = n_wg.div_ceil(MAX_WG_PER_DIM) as u32;
        CubeCount::Static(MAX_WG_PER_DIM as u32, y, 1)
    }
}

/// Apply the served-path correction to the guard's output handle: the
/// one call site is `drift_guard::metal::dispatch_prefill_with` — on
/// every dispatch of an armed, non-latched family, AFTER the sampled
/// readback (the fit pairs must stay RAW) and BEFORE the output reaches
/// the consumer.
#[cfg(feature = "drift_correct")]
pub fn apply_served_correction(
    client: &ComputeClient<ActiveRuntime>,
    output: &Handle,
    len: usize,
    fit: Fit,
) {
    let lambda = fit.lambda as f32;
    let mu = fit.mu as f32;
    // SAFETY: the output handle backs exactly the p·m f32 the GEMM
    // wrote (the dispatch contract); len is that logical extent and the
    // kernel bounds-checks tid < len.
    unsafe {
        ScaleShiftCubeCL::launch::<ActiveRuntime>(client, output.clone(), len, len, lambda, mu)
    }
}
