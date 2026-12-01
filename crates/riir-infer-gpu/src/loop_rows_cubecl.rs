//! Issue 1260 T1 leg (6) — the looped adapter's entry/mixer ROW kernels
//! (device arm; the host arm is the oracle's own `apply_row`).
//!
//! The thin GEMMs and RMSNorms ride existing launchers
//! (`GemmF32TileCubeCL`, `RmsNormBatchedCubeCL`); these three kernels are
//! the elementwise / row-reduction remainder:
//!
//! - [`LoopEntryCombineCubeCL`] — `out = anchor + tg1·(ŝ·ratio − anchor) +
//!   g2·Δ` with the per-row RMS match `ratio = rms(anchor) / rms(ŝ)`
//!   (`rms(v) = sqrt(mean(v²) + 1e-6)`, the oracle's `RMS_MATCH_EPS`);
//!   `tg1 = tanh(g_state)` is precomputed per pass on the host (it is
//!   rank-free, one `[d]` vector per pass).
//! - [`LoopMixerCombineCubeCL`] — `x = x + dk·x + g·Δ` (the oracle's
//!   operation order, not `(1 + dk)·x`).
//! - [`LoopCopyCubeCL`] — a device row copy (the anchor / message snapshots).

use cubecl::prelude::*;
use cubecl::server::Handle;

/// Metal's grid x-cap (Issue 730).
const MAX_WG_X: usize = 65535;
const WG: u32 = 256;

// Every length rides `params` — a kernel-visible `slice.len()` is the
// BINDING's backing size, never the `from_raw_parts` length (Issue 1245),
// and the decode arm binds one row of chunk-sized scratch.

/// `params = [n]`.
#[cube(launch_unchecked)]
fn loop_copy_f32(src: &[f32], dst: &mut [f32], params: &[f32]) {
    let tid = ABSOLUTE_POS;
    if tid < params[0usize] as usize {
        dst[tid] = src[tid];
    }
}

/// `params = [dim, n]` — column of element `i` is `i % dim`.
#[cube(launch_unchecked)]
fn loop_mixer_combine_f32(x: &mut [f32], delta: &[f32], dk: &[f32], g: &[f32], params: &[f32]) {
    let tid = ABSOLUTE_POS;
    if tid < params[1usize] as usize {
        let dim = params[0usize] as u32;
        let col = (tid as u32 % dim) as usize;
        let xv = x[tid];
        x[tid] = xv + dk[col] * xv + g[col] * delta[tid];
    }
}

/// One cube per row. `params = [inv_dim, eps, dim]`.
#[cube(launch_unchecked)]
fn loop_entry_combine_f32(
    anchor: &[f32],
    s_hat: &[f32],
    delta: &[f32],
    tg1: &[f32],
    g2: &[f32],
    params: &[f32],
    out: &mut [f32],
) {
    let inv_dim = params[0usize];
    let eps = params[1usize];
    let dim = params[2usize] as u32;
    let tid = UNIT_POS;
    let row_offset = CUBE_POS_X * dim;

    let mut pa = f32::new(0.0f32);
    let mut ps = f32::new(0.0f32);
    let mut i = tid;
    while i < dim {
        let a = anchor[(row_offset + i) as usize];
        let s = s_hat[(row_offset + i) as usize];
        pa += a * a;
        ps += s * s;
        i += 256u32;
    }
    let mut sa = Shared::<[f32]>::new_slice(256usize);
    let mut ss = Shared::<[f32]>::new_slice(256usize);
    sa[tid as usize] = pa;
    ss[tid as usize] = ps;
    sync_cube();
    let mut stride = 128u32;
    while stride > 0u32 {
        if tid < stride {
            sa[tid as usize] = sa[tid as usize] + sa[(tid + stride) as usize];
            ss[tid as usize] = ss[tid as usize] + ss[(tid + stride) as usize];
        }
        sync_cube();
        stride /= 2u32;
    }
    let ratio = (sa[0usize] * inv_dim + eps).sqrt() / (ss[0usize] * inv_dim + eps).sqrt();

    let mut j = tid;
    while j < dim {
        let idx = (row_offset + j) as usize;
        let a = anchor[idx];
        out[idx] = a + tg1[j as usize] * (s_hat[idx] * ratio - a) + g2[j as usize] * delta[idx];
        j += 256u32;
    }
}

/// `dst[..n] = src[..n]`.
pub struct LoopCopyCubeCL;

impl LoopCopyCubeCL {
    /// # Safety
    /// Both handles hold at least `n` f32.
    pub unsafe fn launch<R: Runtime>(
        client: &ComputeClient<R>,
        src: Handle,
        dst: Handle,
        n: usize,
    ) {
        let per = MAX_WG_X * WG as usize;
        let mut e0 = 0;
        while e0 < n {
            let ec = per.min(n - e0);
            let off = (e0 * 4) as u64;
            let params = crate::params_cache::params_handle(client, f32::as_bytes(&[ec as f32]));
            unsafe {
                loop_copy_f32::launch_unchecked::<R>(
                    client,
                    CubeCount::Static((ec as u32).div_ceil(WG), 1, 1),
                    CubeDim::new_1d(WG),
                    BufferArg::from_raw_parts(src.clone().offset_start(off), ec),
                    BufferArg::from_raw_parts(dst.clone().offset_start(off), ec),
                    BufferArg::from_raw_parts(params, 1),
                );
            }
            e0 += ec;
        }
    }
}

/// `x[r, c] = x + dk[c]·x + g[c]·Δ[r, c]` over `rows × dim`.
pub struct LoopMixerCombineCubeCL;

impl LoopMixerCombineCubeCL {
    /// # Safety
    /// `x`, `delta`: `rows × dim` f32; `dk`, `g`: `dim` f32.
    pub unsafe fn launch<R: Runtime>(
        client: &ComputeClient<R>,
        x: Handle,
        delta: Handle,
        dk: Handle,
        g: Handle,
        rows: usize,
        dim: usize,
    ) {
        let n = rows * dim;
        assert!(
            n.div_ceil(WG as usize) <= MAX_WG_X,
            "mixer combine grid > Metal x-cap"
        );
        let params =
            crate::params_cache::params_handle(client, f32::as_bytes(&[dim as f32, n as f32]));
        unsafe {
            loop_mixer_combine_f32::launch_unchecked::<R>(
                client,
                CubeCount::Static((n as u32).div_ceil(WG), 1, 1),
                CubeDim::new_1d(WG),
                BufferArg::from_raw_parts(x, n),
                BufferArg::from_raw_parts(delta, n),
                BufferArg::from_raw_parts(dk, dim),
                BufferArg::from_raw_parts(g, dim),
                BufferArg::from_raw_parts(params, 2),
            );
        }
    }
}

/// The entry combine with the per-row RMS match (one cube per row).
pub struct LoopEntryCombineCubeCL;

impl LoopEntryCombineCubeCL {
    /// # Safety
    /// `anchor`, `s_hat`, `delta`, `out`: `rows × dim` f32; `tg1`, `g2`:
    /// `dim` f32. `rows ≤ 65535`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch<R: Runtime>(
        client: &ComputeClient<R>,
        anchor: Handle,
        s_hat: Handle,
        delta: Handle,
        tg1: Handle,
        g2: Handle,
        out: Handle,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        assert!(rows <= MAX_WG_X, "entry combine rows > Metal x-cap");
        let n = rows * dim;
        let params = crate::params_cache::params_handle(
            client,
            f32::as_bytes(&[1.0 / dim as f32, eps, dim as f32]),
        );
        unsafe {
            loop_entry_combine_f32::launch_unchecked::<R>(
                client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(WG),
                BufferArg::from_raw_parts(anchor, n),
                BufferArg::from_raw_parts(s_hat, n),
                BufferArg::from_raw_parts(delta, n),
                BufferArg::from_raw_parts(tg1, dim),
                BufferArg::from_raw_parts(g2, dim),
                BufferArg::from_raw_parts(params, 3),
                BufferArg::from_raw_parts(out, n),
            );
        }
    }
}
