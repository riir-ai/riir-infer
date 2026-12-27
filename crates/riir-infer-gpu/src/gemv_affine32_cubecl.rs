//! GEMV over [`Affine32`] weights: `Q5_K`, `IQ4_XS` and `Q8_0` tensors kept
//! packed on the device (Issue 1243).
//!
//! The f32 copies of those three formats are what took the 27B QDA-Q4 session
//! past 80 GB and crashed a 96 GB box. Packed they are 1.25 bytes per weight.
//! The weight values are exact; only the summation order differs from the f32
//! kernel's.
//!
//! One plane (32 lanes) per output row, 8 rows per workgroup. A lane takes one
//! u32 (four neighbouring weights, one group) out of every 128, so a row's
//! blocks are covered once and reduced with a single `plane_sum`.
//!
//! [`Affine32`]: riir_infer_core::quant::affine32::Affine32

use cubecl::prelude::*;
use cubecl::server::Handle;
use riir_infer_core::quant::affine32::{Affine32, GROUP};

/// Weights per lane sweep; a row must be a whole number of these.
pub const STRIDE: usize = 128;
const STRIDE_WORDS: usize = STRIDE / 4;
const STRIDE_GROUPS: usize = STRIDE / GROUP;
const ROWS_PER_CUBE: usize = 8;

#[cube(launch_unchecked)]
fn affine32_gemv_f32(
    q: &[u32],
    scale_offset: &[f32],
    x: &[f32],
    out: &mut [f32],
    params: &[f32], // [m, n]
) {
    let m = params[0usize] as usize;
    let strides = params[1usize] as usize / STRIDE;
    let row = (CUBE_POS_X as usize * ROWS_PER_CUBE) + ((UNIT_POS / 32u32) as usize);
    let lane = (UNIT_POS % 32u32) as usize;
    if row >= m {
        terminate!();
    }
    let row_word = row * strides * STRIDE_WORDS + lane;
    let row_group = row * strides * STRIDE_GROUPS + lane / 8usize;

    let mut acc = f32::new(0.0f32);
    let mut s = 0usize;
    while s < strides {
        let word = q[row_word + s * STRIDE_WORDS];
        let so = (row_group + s * STRIDE_GROUPS) * 2usize;
        let scale = scale_offset[so];
        let offset = scale_offset[so + 1usize];
        let at = s * STRIDE + lane * 4usize;

        let q0 = (word & 0xFFu32) as i32 - 128i32;
        let q1 = ((word >> 8u32) & 0xFFu32) as i32 - 128i32;
        let q2 = ((word >> 16u32) & 0xFFu32) as i32 - 128i32;
        let q3 = (word >> 24u32) as i32 - 128i32;

        acc += (scale * (q0 as f32) - offset) * x[at];
        acc += (scale * (q1 as f32) - offset) * x[at + 1usize];
        acc += (scale * (q2 as f32) - offset) * x[at + 2usize];
        acc += (scale * (q3 as f32) - offset) * x[at + 3usize];
        s += 1usize;
    }
    let dot = plane_sum(acc);
    if lane == 0usize {
        out[row] = dot;
    }
}

/// An `m x n` weight matrix resident in packed form.
#[derive(Clone)]
pub struct Affine32Handle {
    q: Handle,
    scale_offset: Handle,
    m: usize,
    n: usize,
}

impl Affine32Handle {
    /// Upload packed weights; refuses a shape the kernel cannot cover.
    pub fn upload<R: Runtime>(
        client: &ComputeClient<R>,
        w: &Affine32,
        m: usize,
        n: usize,
    ) -> Result<Self, String> {
        if m == 0 || n == 0 || !n.is_multiple_of(STRIDE) || w.q.len() != m * n {
            return Err(format!(
                "affine32: {} weights for {m}x{n} (n must be a multiple of {STRIDE})",
                w.q.len()
            ));
        }
        Ok(Self {
            q: client.create_from_slice(&w.q),
            scale_offset: client.create_from_slice(bytemuck::cast_slice(&w.scale_offset)),
            m,
            n,
        })
    }

    /// `out = W x`.
    ///
    /// # Safety
    /// `x` holds at least `n` f32 and `out` at least `m`, without overlap.
    pub unsafe fn launch<R: Runtime>(&self, client: &ComputeClient<R>, x: Handle, out: Handle) {
        let (m, n) = (self.m, self.n);
        let params = [m as f32, n as f32];
        let params = crate::params_cache::params_handle(client, f32::as_bytes(&params));
        unsafe {
            affine32_gemv_f32::launch_unchecked::<R>(
                client,
                CubeCount::Static(m.div_ceil(ROWS_PER_CUBE) as u32, 1, 1),
                CubeDim::new_1d(256u32),
                BufferArg::from_raw_parts(self.q.clone(), m * n / 4),
                BufferArg::from_raw_parts(self.scale_offset.clone(), m * n / GROUP * 2),
                BufferArg::from_raw_parts(x, n),
                BufferArg::from_raw_parts(out, m),
                BufferArg::from_raw_parts(params, 2),
            );
        }
    }
}
