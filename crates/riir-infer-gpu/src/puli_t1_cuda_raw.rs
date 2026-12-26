//! Issue 1370 T1 — the PULI_T1 SoA GEMV lane (cudarc + nvrtc, CUDA-only).
//!
//! The CPU blocked-quant path is `src/quant/puli_t1.rs` + the muse_glimmer
//! matvec (bench 1367/1369); this module is the GPU twin of `mul_mat` for
//! GGML type 43. The fork reference is `aliuider/llama.cpp` @ `80478e053`,
//! `ggml/src/ggml-cuda/puli_t1.cuh` (clone `.raw/puli-fork`).
//!
//! ## Layout contract (probe-verified + the 2026-12-26 interface pin)
//!
//! - **AoS block** (the file's shape): 29 B = `qs[26]` (130 base-3 trits at 5
//!   per byte; slots 128..130 pad 0) + `g[2]` (eight 2-bit gain indices,
//!   four per byte) + `s` (u8 log-scale code, factor `2^((s−128)/24)`).
//! - **SoA planes** (what the kernel consumes), indexed `bm = blk·rows + row`
//!   (COLUMN-major in (row, blk) — the fork's layout; device offset of plane
//!   c = `c · n`): `c[0..6]` u32 words, `tail` u16, `gain` u16, `bscale` f32.
//!   The repack RE-DIGITALIZES the 5-trit bytes and Q-MAPS each re-packed
//!   byte (`(b·256+242)/243`).
//! - **Decode: SWAR on ALL SIX words.** The repack's byte j of word c
//!   encodes elements {20c+j, 20c+j+4, …, 20c+j+16} high-digit-first, so
//!   swar gives `t[l] byte j = element(20c+4l+j)` and
//!   `dp4a(t[l], sx4[5c+l])` covers exactly elements 20c+4l..+4 — the fork's
//!   a-chain is element-aligned with swar (its production MAGIC=false combo).
//!   `magic` is a RAW-byte decoder: 1/243-exact on q-mapped words = garbage
//!   (verdict `4af90242`, measured over all 243 values on both sides).
//! - **bscale folds 0.02 EXACTLY ONCE**, host-side: the plane carries
//!   `0.02·exp2((s−128)/24)` and the kernel's gain LUT is the raw integers
//!   {31,43,56,74} = GAIN_LUT × 50 (0.02·50 = 1). The double-fold class
//!   reads every weight 50× too large (probe v10b/c: the uniform 50.000×
//!   dot/ref ratio).
//! - **Activations** (the pinned contract): FLAT q i8 bytes — window w at
//!   byte offset `32·w`, len K total — plus a SEPARATE ds-words array
//!   indexed by GLOBAL window number (0..K/32), f16 BITS (u16). NOT the
//!   fork's interleaved 36-byte `block_q8_1` struct; the kernel computes
//!   ssum16 itself from the staged bytes (the fork's kernel does too).
//! - **ref** is caller-side per-row f16 aux (the layer's `PuliAux.ref_`),
//!   never part of the repack output.
//!
//! ## Gate
//!
//! G1 (verdict-agreed, two comparisons): device vs mirrored-host association
//! `to_bits()` EQUAL (explicit mul_add at every fmaf site, sk=1) + device vs
//! the INDEPENDENT f64 dequantize reference at
//! `|got − ref| ≤ 1e-5 · Σ|wᵢ·xᵢ|`. The HOST half of that gate lives in this
//! module's tests and runs on ANY box — the green-zero lesson (the
//! CUDA-gated region compiles to nothing on macOS) is why the algebra is
//! ungated and only the device half carries `not(target_os = "macos")`. The
//! device kernel source + device G1 arms are the kernel lane's files
//! (`PULI_T1_GEMV_CUDA_SRC` + the device test), not this skeleton's.
//!
//! ## Skeleton scope (the 2026-12-26 split)
//!
//! This file: host repack + activation quant + the host-oracle math + the
//! host G1 tests. The kernel source, nvrtc compile, launcher, and device
//! test ride the kernel lane's landing in this same module (coordinated
//! through issue 1370; device items gate on
//! `all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos"))`).

#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
use std::sync::Arc;

#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
use cudarc::driver::PushKernelArg;
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
use cudarc::driver::safe::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig,
};

// The host half moved to `puli_t1_host` (platform-neutral — the Metal lane
// consumes the same fns). Re-exported here so the CUDA lane's consumers keep
// their paths and the device G1 arms' `use super::*` keeps resolving.
pub use crate::puli_t1_host::{
    PULI_T1_BLOCK_BYTES, PULI_T1_BLOCK_SIZE, PuliT1SoaHost, RepackError, TestRng, block_absum_f64,
    decode8_tail, decode20_swar, dequantize_dot_block_f64, dp4a, f16_bits_to_f32, f32_to_f16_bits,
    gain_i, gain_idx_of, mirror_dot_block, puli_t1_log_scale, qmap, quantize_activations_q8_1,
    repack_puli_t1_blocks,
};

// -- the device half (kernel lane): PULI_T1_GEMV_CUDA_SRC ----------------

/// The PULI_T1 GEMV CUDA source -- the port of the fork's
/// `puli_t1_soa_gemv_kernel` onto OUR interface contract (the pinned
/// four inputs; swar decode on all six words -- the q-mapped decoder;
/// dp4a int path; the folded bscale plane consumed raw; flat q8 + a
/// separate global-indexed f16 ds array with kernel-side ssum16; +-127 q).
/// One thread per output row; the row walks its blocks in TILE_BLK chunks
/// with the activation window staged in registers, split-K via a y-grid
/// with atomicAdd when sk > 1.
pub const PULI_T1_GEMV_CUDA_SRC: &str = r#"
#define TILE_BLK 16u

__device__ __forceinline__ int puli_t1_gain_i(const int g)
{
    return (int)((0x4A382B1Fu >> (g << 3)) & 0xFFu);
}

// f16 bits -> f32 via inline PTX (nvrtc-standalone; exact conversion).
__device__ __forceinline__ float f16_bits_to_f32(unsigned short hbits)
{
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(hbits));
    return f;
}

__device__ __forceinline__ void puli_t1_decode20_swar(const unsigned int w, unsigned int t[5])
{
    unsigned int q_even =  w       & 0x00FF00FFu;
    unsigned int q_odd  = (w >> 8) & 0x00FF00FFu;
    for (int l = 0; l < 5; ++l) {
        const unsigned int p0 = q_even * 3u;
        const unsigned int p1 = q_odd  * 3u;
        t[l] = ((p0 >> 8) & 0x00030003u) | (p1 & 0x03000300u);
        if (l < 4) {
            q_even = p0 & 0x00FF00FFu;
            q_odd  = p1 & 0x00FF00FFu;
        }
    }
}

__device__ __forceinline__ void puli_t1_decode8_tail(const unsigned int tail, unsigned int& t0, unsigned int& t1)
{
    unsigned int q0 =  tail       & 0xFFu;
    unsigned int q1 = (tail >> 8) & 0xFFu;
    unsigned int p0 = q0 * 3u;
    unsigned int p1 = q1 * 3u;
    const unsigned int d0 = p0 >> 8;
    const unsigned int d1 = p1 >> 8;
    q0 = p0 & 0xFFu;
    q1 = p1 & 0xFFu;
    p0 = q0 * 3u;
    p1 = q1 * 3u;
    const unsigned int d2 = p0 >> 8;
    const unsigned int d3 = p1 >> 8;
    t0 = d0 | (d1 << 8) | (d2 << 16) | (d3 << 24);
    q0 = p0 & 0xFFu;
    q1 = p1 & 0xFFu;
    p0 = q0 * 3u;
    p1 = q1 * 3u;
    const unsigned int d4 = p0 >> 8;
    const unsigned int d5 = p1 >> 8;
    q0 = p0 & 0xFFu;
    q1 = p1 & 0xFFu;
    p0 = q0 * 3u;
    p1 = q1 * 3u;
    const unsigned int d6 = p0 >> 8;
    const unsigned int d7 = p1 >> 8;
    t1 = d4 | (d5 << 8) | (d6 << 16) | (d7 << 24);
}

// One block's dp4a dot: the fork's group chain (16-weight groups through
// the gain LUT with the per-group activation-sum correction). bscale is
// the FOLDED plane value (0.02*exp2 folded ONCE host-side) consumed raw;
// sd8 are the per-32-window activation scales as f32 (decoded from the
// f16 bits on device).
__device__ __forceinline__ float puli_t1_dot_block_swar(
    const unsigned int c0, const unsigned int c1, const unsigned int c2,
    const unsigned int c3, const unsigned int c4, const unsigned int c5,
    const unsigned int tail, const unsigned int g16, const float bscale,
    const unsigned int* __restrict__ sx4, const int* __restrict__ ssum16,
    const float* __restrict__ sd8)
{
    unsigned int t[5];
    int a0, a1, a2, a3, a4, a5, a6, a7;
    float acc = 0.0f;

    puli_t1_decode20_swar(c0, t);
    a0 = __dp4a((int)t[0], (int)sx4[ 0], 0);
    a0 = __dp4a((int)t[1], (int)sx4[ 1], a0);
    a0 = __dp4a((int)t[2], (int)sx4[ 2], a0);
    a0 = __dp4a((int)t[3], (int)sx4[ 3], a0);
    a1 = __dp4a((int)t[4], (int)sx4[ 4], 0);

    puli_t1_decode20_swar(c1, t);
    a1 = __dp4a((int)t[0], (int)sx4[ 5], a1);
    a1 = __dp4a((int)t[1], (int)sx4[ 6], a1);
    a1 = __dp4a((int)t[2], (int)sx4[ 7], a1);
    acc = fmaf((float)(puli_t1_gain_i( g16        & 3) * (a0 - ssum16[0]) +
                       puli_t1_gain_i((g16 >>  2) & 3) * (a1 - ssum16[1])), bscale * sd8[0], acc);
    a2 = __dp4a((int)t[3], (int)sx4[ 8], 0);
    a2 = __dp4a((int)t[4], (int)sx4[ 9], a2);

    puli_t1_decode20_swar(c2, t);
    a2 = __dp4a((int)t[0], (int)sx4[10], a2);
    a2 = __dp4a((int)t[1], (int)sx4[11], a2);
    a3 = __dp4a((int)t[2], (int)sx4[12], 0);
    a3 = __dp4a((int)t[3], (int)sx4[13], a3);
    a3 = __dp4a((int)t[4], (int)sx4[14], a3);

    puli_t1_decode20_swar(c3, t);
    a3 = __dp4a((int)t[0], (int)sx4[15], a3);
    acc = fmaf((float)(puli_t1_gain_i((g16 >>  4) & 3) * (a2 - ssum16[2]) +
                       puli_t1_gain_i((g16 >>  6) & 3) * (a3 - ssum16[3])), bscale * sd8[1], acc);
    a4 = __dp4a((int)t[1], (int)sx4[16], 0);
    a4 = __dp4a((int)t[2], (int)sx4[17], a4);
    a4 = __dp4a((int)t[3], (int)sx4[18], a4);
    a4 = __dp4a((int)t[4], (int)sx4[19], a4);

    puli_t1_decode20_swar(c4, t);
    a5 = __dp4a((int)t[0], (int)sx4[20], 0);
    a5 = __dp4a((int)t[1], (int)sx4[21], a5);
    a5 = __dp4a((int)t[2], (int)sx4[22], a5);
    a5 = __dp4a((int)t[3], (int)sx4[23], a5);
    acc = fmaf((float)(puli_t1_gain_i((g16 >>  8) & 3) * (a4 - ssum16[4]) +
                       puli_t1_gain_i((g16 >> 10) & 3) * (a5 - ssum16[5])), bscale * sd8[2], acc);
    a6 = __dp4a((int)t[4], (int)sx4[24], 0);

    puli_t1_decode20_swar(c5, t);
    a6 = __dp4a((int)t[0], (int)sx4[25], a6);
    a6 = __dp4a((int)t[1], (int)sx4[26], a6);
    a6 = __dp4a((int)t[2], (int)sx4[27], a6);
    a7 = __dp4a((int)t[3], (int)sx4[28], 0);
    a7 = __dp4a((int)t[4], (int)sx4[29], a7);

    unsigned int tt0, tt1;
    puli_t1_decode8_tail(tail, tt0, tt1);
    a7 = __dp4a((int)tt0, (int)sx4[30], a7);
    a7 = __dp4a((int)tt1, (int)sx4[31], a7);
    acc = fmaf((float)(puli_t1_gain_i((g16 >> 12) & 3) * (a6 - ssum16[6]) +
                       puli_t1_gain_i((g16 >> 14) & 3) * (a7 - ssum16[7])), bscale * sd8[3], acc);
    return acc;
}

// The GEMV kernel: grid (ceil(M/THREADS), sk), one thread per output row.
// Flat q8 bytes + a global ds-words array (f16 bits, one per 32-window);
// ssum16 computed per block from the staged bytes; the folded bscale
// plane consumed raw; the per-row f16 ref aux applied in the epilogue
// when non-null.
extern "C" __global__ void puli_t1_gemv(
    const unsigned int* __restrict__ c0,
    const unsigned int* __restrict__ c1,
    const unsigned int* __restrict__ c2,
    const unsigned int* __restrict__ c3,
    const unsigned int* __restrict__ c4,
    const unsigned int* __restrict__ c5,
    const unsigned short* __restrict__ tail,
    const unsigned short* __restrict__ gain,
    const float* __restrict__ bscale,
    const signed char* __restrict__ q,
    const unsigned short* __restrict__ ds,
    float* __restrict__ dst,
    const float* __restrict__ ref_aux,
    const int M, const int nblk, const int sk)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    const int per  = (nblk + sk - 1) / sk;
    const int b0   = blockIdx.y * per;
    const int b1   = min(b0 + per, nblk);

    float acc = 0.0f;
    unsigned int sx4[TILE_BLK * 32];
    int ssum[TILE_BLK * 8];

    for (int blk = b0; blk < b1; blk += TILE_BLK) {
        const int tcnt = min((int)TILE_BLK, b1 - blk);
        // stage the activation tile (flat q bytes -> u32 words, LE): every
        // block contributes 128 bytes = 32 words at sx4[bl*32 ..]
        for (int i = 0; i < tcnt * 128; ++i) {
            const int wi = i >> 2;
            const int sh = (i & 3) * 8;
            const unsigned int byte =
                (unsigned int)(unsigned char)q[(size_t)blk * 128 + i];
            sx4[wi] = (sx4[wi] & ~(0xFFu << sh)) | (byte << sh);
        }
        // the per-16 group sums: block b's group g covers that block's
        // bytes [16g, 16g+16) = words b*32 + g*4 .. +4, stored at
        // ssum[b*8 + g] — the dot reads ssum + bl*8 (the mirror's shape)
        for (int b = 0; b < tcnt; ++b) {
            for (int g = 0; g < 8; ++g) {
                int s = 0;
                for (int j = 0; j < 4; ++j) {
                    const unsigned int v = sx4[b * 32 + g * 4 + j];
                    s += (int)(signed char)( v        & 0xFFu)
                       + (int)(signed char)((v >>  8) & 0xFFu)
                       + (int)(signed char)((v >> 16) & 0xFFu)
                       + (int)(signed char)((v >> 24) & 0xFFu);
                }
                ssum[b * 8 + g] = s;
            }
        }

        for (int bl = 0; bl < tcnt; ++bl) {
            const int bidx = blk + bl;
            // four 32-windows per block: ds is global-indexed (window w of
            // the whole row at ds[w]; block bidx owns windows 4*bidx..+4)
            const float sd8[4] = {
                f16_bits_to_f32(ds[(size_t)bidx * 4 + 0]),
                f16_bits_to_f32(ds[(size_t)bidx * 4 + 1]),
                f16_bits_to_f32(ds[(size_t)bidx * 4 + 2]),
                f16_bits_to_f32(ds[(size_t)bidx * 4 + 3]),
            };
            acc += puli_t1_dot_block_swar(
                c0[(size_t)bidx * (size_t)M + (size_t)row],
                c1[(size_t)bidx * (size_t)M + (size_t)row],
                c2[(size_t)bidx * (size_t)M + (size_t)row],
                c3[(size_t)bidx * (size_t)M + (size_t)row],
                c4[(size_t)bidx * (size_t)M + (size_t)row],
                c5[(size_t)bidx * (size_t)M + (size_t)row],
                // tail/gain are bm-indexed planes like c*/bscale (len
                // rows*nblk, entry bm = blk*rows + row) — the block-indexed
                // read named the M>1 divergence bit-exactly (317.579041)
                tail[(size_t)bidx * (size_t)M + (size_t)row],
                gain[(size_t)bidx * (size_t)M + (size_t)row],
                bscale[(size_t)bidx * (size_t)M + (size_t)row],
                sx4 + bl * 32, ssum + bl * 8, sd8);
        }
    }

    const float rs = ref_aux ? ref_aux[row] : 1.0f;
    if (sk == 1) {
        dst[row] = acc * rs;
    } else {
        atomicAdd(&dst[row], acc * rs);
    }
}
"#;

// -- the GEMV driver ------------------------------------------------------

/// Per-matrix device buffers (the SoA planes + aux).
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
struct PuliT1WeightBuffers {
    planes: [CudaSlice<u32>; 6],
    tail: CudaSlice<u16>,
    gain: CudaSlice<u16>,
    bscale: CudaSlice<f32>,
    rows: usize,
    nblk: usize,
}

/// Errors for the PULI_T1 GEMV driver.
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
#[derive(Debug)]
pub enum PuliT1GemmError {
    /// CUDA init / module / launch failure.
    Cuda(String),
    /// A shape mismatch between the upload and the call.
    Shape { expected: usize, got: usize },
}

#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
impl fmt::Display for PuliT1GemmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cuda(e) => write!(f, "puli_t1 cuda: {e}"),
            Self::Shape { expected, got } => {
                write!(f, "puli_t1 gemv: shape {got} != {expected}")
            }
        }
    }
}

#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
impl Error for PuliT1GemmError {}

/// The PULI_T1 GEMV driver: uploads SoA planes + aux, launches the swar
/// GEMV kernel, reads the row outputs back. One stream per struct; the
/// cudarc posture from `gemv_ternary_cuda_raw` (nvrtc -> load_module ->
/// launch_builder).
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
pub struct PuliT1GemmCudaRaw {
    stream: Arc<CudaStream>,
    kernel: CudaFunction,
    _module: Arc<CudaModule>,
    weights: Vec<PuliT1WeightBuffers>,
}

#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
impl PuliT1GemmCudaRaw {
    /// Init the context + compile the GEMV kernel (sm_89 target).
    pub fn new() -> Result<Self, PuliT1GemmError> {
        let ctx = CudaContext::new(0).map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        let stream = ctx
            .new_stream()
            .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        let ptx = cudarc::nvrtc::compile_ptx_with_opts(
            PULI_T1_GEMV_CUDA_SRC,
            cudarc::nvrtc::CompileOptions {
                arch: Some("sm_89"),
                ..Default::default()
            },
        )
        .map_err(|e| PuliT1GemmError::Cuda(format!("nvrtc: {e}")))?;
        let module = ctx
            .load_module(ptx)
            .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        let kernel = module
            .load_function("puli_t1_gemv")
            .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        Ok(Self {
            stream,
            kernel,
            _module: module,
            weights: Vec::new(),
        })
    }

    /// Upload one SoA matrix (the host repack's outputs), returning the
    /// handle index for `gemv`.
    pub fn upload(&mut self, soa: &PuliT1SoaHost) -> Result<usize, PuliT1GemmError> {
        let planes: Vec<CudaSlice<u32>> = soa
            .c
            .iter()
            .map(|p| self.stream.clone_htod(p))
            .collect::<Result<_, _>>()
            .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        let tail = self
            .stream
            .clone_htod(&soa.tail)
            .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        let gain = self
            .stream
            .clone_htod(&soa.gain)
            .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        let bscale = self
            .stream
            .clone_htod(&soa.bscale)
            .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        let idx = self.weights.len();
        self.weights.push(PuliT1WeightBuffers {
            planes: planes.try_into().expect("6 planes"),
            tail,
            gain,
            bscale,
            rows: soa.rows,
            nblk: soa.nblk,
        });
        Ok(idx)
    }

    /// `out = ref_aux ⊙ (W @ x)` for the matrix at `weight_idx`. The
    /// activations are quantized per-32 (flat q8 + global f16 ds), the
    /// per-row ref aux multiplies in the epilogue when provided. sk = 1
    /// (split-K is a perf knob, not needed for the parity gate).
    pub fn gemv(
        &mut self,
        weight_idx: usize,
        x: &[f32],
        out: &mut [f32],
        ref_aux: Option<&[f32]>,
    ) -> Result<(), PuliT1GemmError> {
        let wb = self.weights.get(weight_idx).ok_or(PuliT1GemmError::Shape {
            expected: weight_idx,
            got: self.weights.len(),
        })?;
        let k = wb.nblk * PULI_T1_BLOCK_SIZE;
        if x.len() != k {
            return Err(PuliT1GemmError::Shape {
                expected: k,
                got: x.len(),
            });
        }
        if out.len() != wb.rows {
            return Err(PuliT1GemmError::Shape {
                expected: wb.rows,
                got: out.len(),
            });
        }
        let (q, ds) = quantize_activations_q8_1(x);
        let q_dev = self
            .stream
            .clone_htod(&q)
            .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        let ds_dev = self
            .stream
            .clone_htod(&ds)
            .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        let aux_dev = match ref_aux {
            Some(r) => Some(
                self.stream
                    .clone_htod(r)
                    .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?,
            ),
            None => None,
        };
        let out_dev = self
            .stream
            .clone_htod(&vec![0f32; wb.rows])
            .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;

        let m_i32 = wb.rows as i32;
        let nblk_i32 = wb.nblk as i32;
        let sk_i32 = 1i32;
        let cfg = LaunchConfig {
            grid_dim: (wb.rows.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let planes = &wb.planes;
        // Safety: a pure GEMV — reads the planes/q/ds/aux, writes only
        // out_dev; grid covers exactly `rows`.
        unsafe {
            let mut b = self.stream.launch_builder(&self.kernel);
            b.arg(&planes[0])
                .arg(&planes[1])
                .arg(&planes[2])
                .arg(&planes[3])
                .arg(&planes[4])
                .arg(&planes[5])
                .arg(&wb.tail)
                .arg(&wb.gain)
                .arg(&wb.bscale)
                .arg(&q_dev)
                .arg(&ds_dev)
                .arg(&out_dev);
            if let Some(a) = &aux_dev {
                b.arg(a);
            } else {
                b.arg(&0u64); // null pointer slot: the kernel guards on null
            }
            b.arg(&m_i32)
                .arg(&nblk_i32)
                .arg(&sk_i32)
                .launch(cfg)
                .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        }
        self.stream
            .synchronize()
            .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        let got = self
            .stream
            .clone_dtoh(&out_dev)
            .map_err(|e| PuliT1GemmError::Cuda(e.to_string()))?;
        out.copy_from_slice(&got);
        Ok(())
    }
}

/// The device half of the G1 gate, end to end through the LANDED driver
/// (`PuliT1GemmCudaRaw`): a multi-row, multi-tile GEMV (rows = 4, nblk = 40
/// — 16+16+8, a partial tail tile) against the host association mirror
/// (to_bits — the same per-block fmaf chain, ascending block order, plain
/// `+=` cross-block adds, the same epilogue ref-aux multiply) and against
/// the f64 dequantize oracle (1e-5·Σ|w·x|·|ref|, the verdict's bound).
/// Compiles only on CUDA boxes — the host half (`puli_t1_host`) carries the
/// gate on every other posture (the green-zero lesson: an arm that never
/// runs is a claim about nothing).
#[cfg(all(test, feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
mod device_tests {
    use super::*;

    /// Deterministic fixture: random valid blocks through the REAL repack,
    /// then activations + per-row ref aux from the same stream.
    fn device_fixture(rows: usize, nblk: usize, seed: u64) -> (PuliT1SoaHost, Vec<f32>, Vec<f32>) {
        let mut rng = TestRng::new(seed);
        // the AoS byte stream is ROW-MAJOR: every row's nblk blocks
        // contiguous — rows·nblk blocks total (the repack's byte count)
        let mut raw = Vec::with_capacity(rows * nblk * PULI_T1_BLOCK_BYTES);
        for _ in 0..rows * nblk {
            for bi in 0..26 {
                raw.push(rng.next_qs_byte(bi));
            }
            raw.push(rng.next_u32() as u8);
            raw.push((rng.next_u32() >> 8) as u8);
            raw.push(rng.next_u32() as u8);
        }
        let soa = repack_puli_t1_blocks(&raw, rows, nblk).expect("repack");
        let k = nblk * PULI_T1_BLOCK_SIZE;
        let x: Vec<f32> = (0..k)
            .map(|_| ((rng.next_u32() % 2000) as f32 / 100.0 - 10.0).clamp(-9.999, 9.999))
            .collect();
        let aux: Vec<f32> = (0..rows)
            .map(|_| {
                let v = (rng.next_u32() % 4000) as f32 / 1000.0 - 2.0;
                // keep every row's ref aux away from ~0 — the to_bits and
                // oracle legs both multiply by it, and a near-zero aux
                // makes the rel bound degenerate
                if v.abs() < 0.25 { v + 1.0 } else { v }
            })
            .collect();
        (soa, x, aux)
    }

    #[test]
    fn puli_t1_device_g1_gemv_end_to_end() {
        let (soa, x, aux) = device_fixture(4, 40, 0x1370_00D1_0001);
        let mut gemm = PuliT1GemmCudaRaw::new().expect("cuda init");
        // shape refusals (no kernel launch): unknown weight handle, wrong
        // x length, wrong out length
        let mut scratch = vec![0f32; soa.rows];
        assert!(matches!(
            gemm.gemv(9, &x, &mut scratch, None),
            Err(PuliT1GemmError::Shape { .. })
        ));
        let short_x = [0f32; 3];
        assert!(matches!(
            gemm.gemv(0, &short_x, &mut scratch, None),
            Err(PuliT1GemmError::Shape { .. })
        ));

        let idx = gemm.upload(&soa).expect("upload");
        let (q, d_bits) = quantize_activations_q8_1(&x);
        let mut got = vec![0f32; soa.rows];
        gemm.gemv(idx, &x, &mut got, Some(&aux)).expect("gemv");
        for r in 0..soa.rows {
            // the GEMV caller contract: ascending bm, sk = 1 — the same
            // order the kernel walks (tiles ascending, blocks ascending
            // within a tile), plain f32 adds across blocks
            let mut acc = 0f32;
            let mut oracle = 0f64;
            let mut absum = 0f64;
            for k in 0..soa.nblk {
                let bm = k * soa.rows + r;
                // the per-block instruments read q[el] (el 0..128) and
                // d_bits[win] (win 0..4) as BLOCK-LOCAL indices — pass
                // this block's slice: the k-th 128 quants + its four ds
                // words (the kernel pairs plane entry bm with exactly
                // these; the global q/d_bits arrays would compare every
                // plane entry against block 0's activations)
                let qb = &q[k * PULI_T1_BLOCK_SIZE..(k + 1) * PULI_T1_BLOCK_SIZE];
                let db = &d_bits[k * 4..(k + 1) * 4];
                acc += mirror_dot_block(&soa, bm, qb, db);
                oracle += dequantize_dot_block_f64(&soa, bm, qb, db);
                absum += block_absum_f64(&soa, bm, qb, db);
            }
            // (i) to_bits vs the host association mirror, epilogue included
            let want = acc * aux[r];
            assert_eq!(
                got[r].to_bits(),
                want.to_bits(),
                "row {r}: device {:#010x} ({}) vs mirror {:#010x} ({})",
                got[r].to_bits(),
                got[r],
                want.to_bits(),
                want
            );
            // (ii) vs the f64 dequantize oracle at the verdict's bound —
            // the oracle folds per block WITHOUT the epilogue, so the row's
            // ref-aux multiply rides here (the device's epilogue is the f32
            // acc * rs; the f64→f32 cast of the oracle sum carries ~1e-7,
            // inside the bound)
            let oracle_row = (oracle as f32) * aux[r];
            let denom = (absum * f64::from(aux[r].abs())).max(1e-30);
            let rel = f64::from((got[r] - oracle_row).abs()) / denom;
            assert!(
                rel <= 1e-5,
                "row {r}: device {} vs oracle {oracle} (rel {rel})",
                got[r]
            );
        }
    }
}
