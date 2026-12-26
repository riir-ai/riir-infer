//! Issue 1370 — the PULI_T1 SoA GEMV Metal lane (the CUDA arm's twin): raw
//! MSL (`puli_t1_metal.metal`) compiled via metal-rs and dispatched through
//! the system-default device — the `gemv_ternary_msl_field` pattern
//! (Issue-656/663), without the CubeCL pool (standalone managed buffers; the
//! gate path never shares a pool). The host half — the SoA repack, the
//! activation quant, the association mirror, the f64 dequantize oracle — is
//! [`crate::puli_t1_host`], SHARED with the CUDA lane; the G1 gate shape is
//! the verdict-`4af90242` two-comparison form: device vs mirror `to_bits()`
//! EQUAL (explicit `fma()` in MSL vs `f32::mul_add` in the mirror — the same
//! fused sites) + device vs the oracle at `1e-5·Σ|wᵢ·xᵢ|`.
//!
//! THE ADVANTAGE over the CUDA arm: this module compiles AND its device G1
//! gate runs ON THE MAC (m5ultra) natively — no rig dependency.
//!
//! Geometry: one thread per output row (the correctness-first shape shared
//! with the CUDA arm; the occupancy/staging optimization phase applies to
//! both arms alike). Split-K via a y-grid with atomicAdd when sk > 1 (the
//! gate path pins sk = 1).

#![cfg(all(feature = "ternary_gemv_metal", target_os = "macos"))]

use std::error::Error;
use std::fmt;

use metal::{
    Buffer, CommandQueue, CompileOptions, ComputePipelineState, Device, Library,
    MTLResourceOptions, MTLSize,
};

/// The raw MSL kernel (single source of truth for the algebra + layout docs).
const MSL_SOURCE: &str = include_str!("puli_t1_metal.metal");

use crate::puli_t1_host::{PULI_T1_BLOCK_SIZE, PuliT1SoaHost, quantize_activations_q8_1};

/// Per-matrix weight buffers (the SoA planes + aux), managed storage —
/// host-initialized once at upload, read-only on the GPU.
struct PuliT1MetalWeights {
    planes: [Buffer; 6],
    tail: Buffer,
    gain: Buffer,
    bscale: Buffer,
    rows: usize,
    nblk: usize,
}

/// Errors for the PULI_T1 Metal GEMV driver.
#[derive(Debug)]
pub enum PuliT1GemmMetalError {
    /// Metal device / library / pipeline / dispatch failure.
    Metal(String),
    /// A shape mismatch between the upload and the call.
    Shape { expected: usize, got: usize },
}

impl fmt::Display for PuliT1GemmMetalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Metal(e) => write!(f, "puli_t1 metal: {e}"),
            Self::Shape { expected, got } => {
                write!(f, "puli_t1 gemv metal: shape {got} != {expected}")
            }
        }
    }
}

impl Error for PuliT1GemmMetalError {}

/// The PULI_T1 GEMV Metal driver: uploads SoA planes + aux, launches the
/// swar GEMV kernel, reads the row outputs back. One device + private queue
/// per struct; the managed-buffer posture (host-initialized weights, fresh
/// per-call activation buffers).
pub struct PuliT1GemmMetal {
    device: Device,
    queue: CommandQueue,
    pipeline: ComputePipelineState,
    _library: Library,
    weights: Vec<PuliT1MetalWeights>,
}

// SAFETY: the metal-rs handle types are Send + Sync (the
// gemv_ternary_msl_field precedent stores the same set behind the same
// unsafe impls — Metal command-queue submission is thread-safe).
unsafe impl Send for PuliT1GemmMetal {}
unsafe impl Sync for PuliT1GemmMetal {}

impl PuliT1GemmMetal {
    /// The system default device + a private queue + the compiled pipeline.
    pub fn new() -> Result<Self, PuliT1GemmMetalError> {
        let device = Device::system_default()
            .ok_or_else(|| PuliT1GemmMetalError::Metal("no Metal device".to_string()))?;
        let queue = device.new_command_queue();
        let library = device
            .new_library_with_source(MSL_SOURCE, &CompileOptions::new())
            .map_err(|e| PuliT1GemmMetalError::Metal(format!("MSL compile: {e}")))?;
        let function = library
            .get_function("puli_t1_gemv_metal", None)
            .map_err(|e| PuliT1GemmMetalError::Metal(format!("function not found: {e}")))?;
        let pipeline = device
            .new_compute_pipeline_state_with_function(&function)
            .map_err(|e| PuliT1GemmMetalError::Metal(format!("pipeline: {e}")))?;
        Ok(Self {
            device,
            queue,
            pipeline,
            _library: library,
            weights: Vec::new(),
        })
    }

    fn upload_bytes(&self, bytes: &[u8]) -> Result<Buffer, PuliT1GemmMetalError> {
        Ok(self.device.new_buffer_with_data(
            bytes.as_ptr() as *const core::ffi::c_void,
            bytes.len() as u64,
            MTLResourceOptions::StorageModeManaged,
        ))
    }

    /// Upload one SoA matrix (the host repack's outputs), returning the
    /// handle index for [`Self::gemv`].
    pub fn upload(&mut self, soa: &PuliT1SoaHost) -> Result<usize, PuliT1GemmMetalError> {
        let mut planes = Vec::with_capacity(6);
        for p in &soa.c {
            let bytes: &[u8] = bytemuck_bytes_u32(p);
            planes.push(self.upload_bytes(bytes)?);
        }
        let tail = self.upload_bytes(u16_bytes(&soa.tail))?;
        let gain = self.upload_bytes(u16_bytes(&soa.gain))?;
        let bscale = self.upload_bytes(f32_bytes(&soa.bscale))?;
        let idx = self.weights.len();
        self.weights.push(PuliT1MetalWeights {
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
    /// activations are quantized per-32 (flat q8 + global f16 ds — the host
    /// half's [`crate::puli_t1_host::quantize_activations_q8_1`]), the
    /// per-row ref aux multiplies in the epilogue when provided. sk = 1
    /// (split-K is a perf knob, not needed for the parity gate).
    pub fn gemv(
        &mut self,
        weight_idx: usize,
        x: &[f32],
        out: &mut [f32],
        ref_aux: Option<&[f32]>,
    ) -> Result<(), PuliT1GemmMetalError> {
        let wb = self
            .weights
            .get(weight_idx)
            .ok_or(PuliT1GemmMetalError::Shape {
                expected: weight_idx,
                got: self.weights.len(),
            })?;
        let k = wb.nblk * PULI_T1_BLOCK_SIZE;
        if x.len() != k {
            return Err(PuliT1GemmMetalError::Shape {
                expected: k,
                got: x.len(),
            });
        }
        if out.len() != wb.rows {
            return Err(PuliT1GemmMetalError::Shape {
                expected: wb.rows,
                got: out.len(),
            });
        }
        let (q, ds) = quantize_activations_q8_1(x);
        let q_buf = self.upload_bytes(bytemuck_bytes_i8(&q))?;
        let ds_buf = self.upload_bytes(u16_bytes(&ds))?;
        let out_buf = self
            .device
            .new_buffer((wb.rows * 4) as u64, MTLResourceOptions::StorageModeShared);
        let aux_buf = match ref_aux {
            Some(r) => Some(self.upload_bytes(f32_bytes(r))?),
            None => None,
        };

        let m_i32 = wb.rows as i32;
        let nblk_i32 = wb.nblk as i32;
        let sk_i32 = 1i32;

        let cmd = self.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.pipeline);
        for (slot, plane) in wb.planes.iter().enumerate() {
            enc.set_buffer(slot as u64, Some(plane), 0);
        }
        enc.set_buffer(6, Some(&wb.tail), 0);
        enc.set_buffer(7, Some(&wb.gain), 0);
        enc.set_buffer(8, Some(&wb.bscale), 0);
        enc.set_buffer(9, Some(&q_buf), 0);
        enc.set_buffer(10, Some(&ds_buf), 0);
        enc.set_buffer(11, Some(&out_buf), 0);
        match &aux_buf {
            Some(a) => enc.set_buffer(12, Some(a), 0),
            None => enc.set_buffer(12, None, 0),
        }
        enc.set_bytes(13, 4, m_i32.to_ne_bytes().as_ptr() as *const _);
        enc.set_bytes(14, 4, nblk_i32.to_ne_bytes().as_ptr() as *const _);
        enc.set_bytes(15, 4, sk_i32.to_ne_bytes().as_ptr() as *const _);
        // grid = ceil(M/256) threadgroups x 256 threads x sk in y — the CUDA
        // launch shape mirrored.
        let grid = MTLSize {
            width: (wb.rows.div_ceil(256)) as u64,
            height: 1,
            depth: 1,
        };
        let threadgroup = MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        };
        enc.dispatch_thread_groups(grid, threadgroup);
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        // Read the rows back (Shared storage — the GPU writes are visible
        // after completion).
        let ptr = out_buf.contents() as *const f32;
        for (i, o) in out.iter_mut().enumerate() {
            // SAFETY: out_buf is rows*4 bytes; the kernel wrote every valid
            // row (the gate path is sk=1, plain stores).
            *o = unsafe { *ptr.add(i) };
        }
        Ok(())
    }
}

/// A u32 slice as bytes (no bytemuck dep in this crate's gate path — the
/// slice's allocation is the bytes).
fn bytemuck_bytes_u32(v: &[u32]) -> &[u8] {
    // SAFETY: &[u32] to &[u8] over the same allocation; u32 alignment
    // covers u8, len scales by 4.
    unsafe { core::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

fn bytemuck_bytes_i8(v: &[i8]) -> &[u8] {
    // SAFETY: i8 and u8 have identical layout.
    unsafe { core::slice::from_raw_parts(v.as_ptr() as *const u8, v.len()) }
}

fn u16_bytes(v: &[u16]) -> &[u8] {
    // SAFETY: same-allocation byte view; len scales by 2.
    unsafe { core::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) }
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    // SAFETY: same-allocation byte view; len scales by 4.
    unsafe { core::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

/// The device half of the G1 gate, end to end through the LANDED Metal
/// driver: the CUDA arm's end-to-end test translated 1:1 (rows = 4, nblk =
/// 40 — 16+16+8, a partial tail tile) against the host association mirror
/// (to_bits — the same per-block fmaf chain, ascending block order, plain
/// `+=` cross-block adds, the same epilogue ref-aux multiply) and against
/// the f64 dequantize oracle (1e-5·Σ|w·x|·|ref|, the verdict's bound).
/// RUNS ON THE MAC — the host gate's complement (the green-zero lesson: an
/// arm that never runs is a claim about nothing).
#[cfg(test)]
mod device_tests_metal {
    use super::*;
    use crate::puli_t1_host::{
        PULI_T1_BLOCK_BYTES, TestRng, block_absum_f64, dequantize_dot_block_f64, mirror_dot_block,
        repack_puli_t1_blocks,
    };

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
    fn puli_t1_metal_device_g1_gemv_end_to_end() {
        let (soa, x, aux) = device_fixture(4, 40, 0x1370_00D1_0001);
        let mut gemm = PuliT1GemmMetal::new().expect("metal init");
        // shape refusals (no kernel launch): unknown weight handle, wrong
        // x length
        let mut scratch = vec![0f32; soa.rows];
        assert!(matches!(
            gemm.gemv(9, &x, &mut scratch, None),
            Err(PuliT1GemmMetalError::Shape { .. })
        ));
        let short_x = [0f32; 3];
        assert!(matches!(
            gemm.gemv(0, &short_x, &mut scratch, None),
            Err(PuliT1GemmMetalError::Shape { .. })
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
                // d_bits[win] (win 0..4) as BLOCK-LOCAL indices — pass this
                // block's slice (the CUDA arm's per-block-slice lesson)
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
            // (ii) vs the f64 dequantize oracle at the verdict's bound — the
            // oracle folds per block WITHOUT the epilogue, so the row's
            // ref-aux multiply rides here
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
