//! Issue 1370 — the PULI_T1 GEMV Metal lane (the CUDA arm's twin): raw MSL
//! (`puli_t1_metal.metal`) compiled via metal-rs and dispatched through the
//! system-default device. The host half (SoA repack, activation quant,
//! association mirror, f64 dequantize oracle) is [`crate::puli_t1_host`],
//! shared with the CUDA lane.
//!
//! G1 is the verdict-`4af90242` two-comparison form: device vs mirror
//! `to_bits()` EQUAL, and device vs the oracle at `1e-5·Σ|wᵢ·xᵢ|`. It runs
//! natively on the Mac.
//!
//! Geometry: one thread per (row, chunk of [`CHUNK_BLOCKS`] blocks); an
//! ordered second pass folds the chunk partials. The chunk size is part of
//! the f32 association, so the mirror takes it as a parameter
//! ([`crate::puli_t1_host::mirror_gemv_row`]).

#![cfg(all(feature = "ternary_gemv_metal", target_os = "macos"))]

use std::error::Error;
use std::fmt;
use std::time::{Duration, Instant};

use metal::{
    Buffer, CommandQueue, CompileOptions, ComputePipelineState, Device, MTLResourceOptions, MTLSize,
};

pub use crate::puli_t1_host::GemvCall;
use crate::puli_t1_host::{PULI_T1_BLOCK_SIZE, PuliT1ActBlock, PuliT1Record, PuliT1SoaHost};

/// The raw MSL kernels (single source of truth for the device algebra).
const MSL_SOURCE: &str = include_str!("puli_t1_metal.metal");

/// Blocks per split-K chunk (bench 1374: the m5ultra optimum, flat 4..=8).
/// Changing it changes the f32 fold association, never the G1 bound.
pub const CHUNK_BLOCKS: usize = 8;

/// Threads per threadgroup: scheduling only, never a bit of the result.
const GROUP_WIDTH: u64 = 64;

/// The kernels' `Shape` constant.
#[repr(C)]
#[derive(Clone, Copy)]
struct Shape {
    rows: u32,
    nblk: u32,
    has_ref: u32,
}

/// One uploaded matrix: the packed records, read-only on the GPU.
struct Weights {
    records: Buffer,
    rows: usize,
    nblk: usize,
}

/// Reused per-call-slot buffers, grown on demand, never shrunk.
struct Slot {
    x: Buffer,
    act: Buffer,
    partial: Buffer,
    ref_aux: Buffer,
    out: Buffer,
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

/// The PULI_T1 GEMV Metal driver: one device + private queue, shared-storage
/// buffers (unified memory, no staging copies).
pub struct PuliT1GemmMetal {
    device: Device,
    queue: CommandQueue,
    quantize: ComputePipelineState,
    partial: ComputePipelineState,
    fold: ComputePipelineState,
    chunk_blocks: usize,
    weights: Vec<Weights>,
    slots: Vec<Slot>,
}

// SAFETY: the metal-rs handle types are Send + Sync (the
// gemv_ternary_msl_field precedent stores the same set behind the same
// unsafe impls — Metal command-queue submission is thread-safe).
unsafe impl Send for PuliT1GemmMetal {}
unsafe impl Sync for PuliT1GemmMetal {}

impl PuliT1GemmMetal {
    /// The pinned [`CHUNK_BLOCKS`] association on the system default device.
    pub fn new() -> Result<Self, PuliT1GemmMetalError> {
        Self::with_chunk_blocks(CHUNK_BLOCKS)
    }

    /// Compile the kernels at an explicit chunk size (`>= nblk` is the plain
    /// sk = 1 walk).
    pub fn with_chunk_blocks(chunk_blocks: usize) -> Result<Self, PuliT1GemmMetalError> {
        if chunk_blocks == 0 {
            return Err(PuliT1GemmMetalError::Metal("zero chunk_blocks".to_string()));
        }
        let device = Device::system_default()
            .ok_or_else(|| PuliT1GemmMetalError::Metal("no Metal device".to_string()))?;
        let queue = device.new_command_queue();
        let options = CompileOptions::new();
        // The fold order IS the parity contract: no reassociation.
        options.set_fast_math_enabled(false);
        let source = format!("#define CHUNK_BLOCKS {chunk_blocks}u\n{MSL_SOURCE}");
        let library = device
            .new_library_with_source(&source, &options)
            .map_err(|e| PuliT1GemmMetalError::Metal(format!("MSL compile: {e}")))?;
        let pipeline = |name: &str| {
            let function = library
                .get_function(name, None)
                .map_err(|e| PuliT1GemmMetalError::Metal(format!("function {name}: {e}")))?;
            device
                .new_compute_pipeline_state_with_function(&function)
                .map_err(|e| PuliT1GemmMetalError::Metal(format!("pipeline {name}: {e}")))
        };
        let quantize = pipeline("puli_t1_quantize")?;
        let partial = pipeline("puli_t1_gemv_partial")?;
        let fold = pipeline("puli_t1_gemv_fold")?;
        Ok(Self {
            device,
            queue,
            quantize,
            partial,
            fold,
            chunk_blocks,
            weights: Vec::new(),
            slots: Vec::new(),
        })
    }

    /// The chunk size this driver folds with (the mirror's parameter).
    pub fn chunk_blocks(&self) -> usize {
        self.chunk_blocks
    }

    fn shared(&self, bytes: usize) -> Buffer {
        self.device
            .new_buffer(bytes.max(4) as u64, MTLResourceOptions::StorageModeShared)
    }

    /// Upload one SoA matrix (the host repack's output), returning the handle
    /// index for the GEMV calls.
    pub fn upload(&mut self, soa: &PuliT1SoaHost) -> Result<usize, PuliT1GemmMetalError> {
        let n = soa.rows * soa.nblk;
        let records = self.shared(n * size_of::<PuliT1Record>());
        let dst = records.contents().cast::<PuliT1Record>();
        for bm in 0..n {
            // SAFETY: the buffer holds n records and no GPU work reads it yet.
            unsafe { dst.add(bm).write(soa.record(bm)) };
        }
        self.weights.push(Weights {
            records,
            rows: soa.rows,
            nblk: soa.nblk,
        });
        Ok(self.weights.len() - 1)
    }

    /// `out = ref_aux ⊙ (W @ x)` for the matrix at `weight_idx`: a batch of
    /// one.
    pub fn gemv(
        &mut self,
        weight_idx: usize,
        x: &[f32],
        out: &mut [f32],
        ref_aux: Option<&[f32]>,
    ) -> Result<(), PuliT1GemmMetalError> {
        self.gemv_batch(&mut [GemvCall {
            weight: weight_idx,
            x,
            out,
            ref_aux,
        }])
        .map(|_| ())
    }

    /// Run the calls in order inside ONE command buffer and return the
    /// device-side wall time (commit → completed, activation quantization
    /// included; the host copies in and out are outside it). Every shape is checked before any
    /// work is encoded, so a refusal leaves all outputs untouched.
    pub fn gemv_batch(
        &mut self,
        calls: &mut [GemvCall<'_>],
    ) -> Result<Duration, PuliT1GemmMetalError> {
        for call in calls.iter() {
            self.check(call)?;
        }
        for (i, call) in calls.iter().enumerate() {
            self.fill_slot(i, call);
        }

        let cmd = self.queue.new_command_buffer();
        // One serial encoder: Metal orders the dispatches and makes each
        // pass's writes visible to the next (partial → fold).
        let enc = cmd.new_compute_command_encoder();
        for (call, slot) in calls.iter().zip(&self.slots) {
            let w = &self.weights[call.weight];
            let shape = Shape {
                rows: w.rows as u32,
                nblk: w.nblk as u32,
                has_ref: u32::from(call.ref_aux.is_some()),
            };
            let shape_ptr = (&raw const shape).cast();
            let shape_len = size_of::<Shape>() as u64;

            enc.set_compute_pipeline_state(&self.quantize);
            enc.set_buffer(0, Some(&slot.x), 0);
            enc.set_buffer(1, Some(&slot.act), 0);
            enc.dispatch_threads(
                MTLSize::new(4 * w.nblk as u64, 1, 1),
                MTLSize::new(group_width(&self.quantize), 1, 1),
            );

            enc.set_compute_pipeline_state(&self.partial);
            enc.set_buffer(0, Some(&w.records), 0);
            enc.set_buffer(1, Some(&slot.act), 0);
            enc.set_buffer(2, Some(&slot.partial), 0);
            enc.set_bytes(3, shape_len, shape_ptr);
            enc.dispatch_threads(
                MTLSize::new(w.rows as u64, w.nblk.div_ceil(self.chunk_blocks) as u64, 1),
                MTLSize::new(group_width(&self.partial), 1, 1),
            );

            enc.set_compute_pipeline_state(&self.fold);
            enc.set_buffer(0, Some(&slot.partial), 0);
            enc.set_buffer(1, Some(&slot.ref_aux), 0);
            enc.set_buffer(2, Some(&slot.out), 0);
            enc.set_bytes(3, shape_len, shape_ptr);
            enc.dispatch_threads(
                MTLSize::new(w.rows as u64, 1, 1),
                MTLSize::new(group_width(&self.fold), 1, 1),
            );
        }
        enc.end_encoding();
        let start = Instant::now();
        cmd.commit();
        cmd.wait_until_completed();
        let device_wall = start.elapsed();
        if cmd.status() != metal::MTLCommandBufferStatus::Completed {
            return Err(PuliT1GemmMetalError::Metal(format!(
                "command buffer ended {:?}",
                cmd.status()
            )));
        }

        for (call, slot) in calls.iter_mut().zip(&self.slots) {
            // SAFETY: the slot holds at least out.len() f32 (fill_slot), and
            // the GPU work that wrote them has completed.
            let src = unsafe {
                core::slice::from_raw_parts(slot.out.contents().cast::<f32>(), call.out.len())
            };
            call.out.copy_from_slice(src);
        }
        Ok(device_wall)
    }

    fn check(&self, call: &GemvCall<'_>) -> Result<(), PuliT1GemmMetalError> {
        let w = self
            .weights
            .get(call.weight)
            .ok_or(PuliT1GemmMetalError::Shape {
                expected: self.weights.len(),
                got: call.weight,
            })?;
        let same = |expected: usize, got: usize| match expected == got {
            true => Ok(()),
            false => Err(PuliT1GemmMetalError::Shape { expected, got }),
        };
        same(w.nblk * PULI_T1_BLOCK_SIZE, call.x.len())?;
        same(w.rows, call.out.len())?;
        same(w.rows, call.ref_aux.map_or(w.rows, <[f32]>::len))
    }

    /// Size slot `i` for `call`, then write its inputs.
    fn fill_slot(&mut self, i: usize, call: &GemvCall<'_>) {
        let (rows, nblk) = {
            let w = &self.weights[call.weight];
            (w.rows, w.nblk)
        };
        let x_len = size_of_val(call.x);
        let act_len = nblk * size_of::<PuliT1ActBlock>();
        let partial_len = rows * nblk.div_ceil(self.chunk_blocks) * size_of::<f32>();
        let row_len = rows * size_of::<f32>();
        if i == self.slots.len() {
            self.slots.push(Slot {
                x: self.shared(x_len),
                act: self.shared(act_len),
                partial: self.shared(partial_len),
                ref_aux: self.shared(row_len),
                out: self.shared(row_len),
            });
        } else {
            let grow = |buffer: &Buffer, want: usize| {
                (buffer.length() < want as u64).then(|| self.shared(want))
            };
            let slot = &self.slots[i];
            let grown = [
                grow(&slot.x, x_len),
                grow(&slot.act, act_len),
                grow(&slot.partial, partial_len),
                grow(&slot.ref_aux, row_len),
                grow(&slot.out, row_len),
            ];
            let slot = &mut self.slots[i];
            let fields = [
                &mut slot.x,
                &mut slot.act,
                &mut slot.partial,
                &mut slot.ref_aux,
                &mut slot.out,
            ];
            for (field, new) in fields.into_iter().zip(grown) {
                if let Some(buffer) = new {
                    *field = buffer;
                }
            }
        }

        let slot = &self.slots[i];
        // SAFETY: the slot holds at least x.len() f32 and `&mut self` means no
        // command buffer is in flight.
        unsafe {
            core::ptr::copy_nonoverlapping(
                call.x.as_ptr(),
                slot.x.contents().cast::<f32>(),
                call.x.len(),
            );
        }
        if let Some(aux) = call.ref_aux {
            // SAFETY: the slot holds at least `rows` f32; `check` pinned
            // aux.len() == rows.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    aux.as_ptr(),
                    slot.ref_aux.contents().cast::<f32>(),
                    rows,
                );
            }
        }
    }
}

fn group_width(pipeline: &ComputePipelineState) -> u64 {
    GROUP_WIDTH.min(pipeline.max_total_threads_per_threadgroup())
}

/// The device half of the G1 gate, through the shipped driver. Runs on the
/// Mac: an arm that never runs is a claim about nothing.
#[cfg(test)]
mod device_tests_metal {
    use super::*;
    use crate::puli_t1_host::{
        PULI_T1_BLOCK_BYTES, TestRng, block_absum_f64, dequantize_dot_block_f64, mirror_gemv_row,
        quantize_activations_q8_1, repack_puli_t1_blocks,
    };

    fn device_fixture(rows: usize, nblk: usize, seed: u64) -> (PuliT1SoaHost, Vec<f32>, Vec<f32>) {
        let mut rng = TestRng::new(seed);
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
        // every fifth 32-window is tiny: its scale is an f16 subnormal
        let x: Vec<f32> = (0..nblk * PULI_T1_BLOCK_SIZE)
            .map(|i| {
                let v = (rng.next_u32() % 2000) as f32 / 100.0 - 10.0;
                if (i / 32) % 5 == 4 { v * 1e-4 } else { v }
            })
            .collect();
        let aux: Vec<f32> = (0..rows)
            .map(|_| {
                let v = (rng.next_u32() % 4000) as f32 / 1000.0 - 2.0;
                // a near-zero aux makes the relative bound degenerate
                if v.abs() < 0.25 { v + 1.0 } else { v }
            })
            .collect();
        (soa, x, aux)
    }

    fn assert_g1(soa: &PuliT1SoaHost, x: &[f32], aux: Option<&[f32]>, chunk: usize, got: &[f32]) {
        let (q, d_bits) = quantize_activations_q8_1(x);
        for (r, &out) in got.iter().enumerate() {
            let scale = aux.map_or(1.0, |a| a[r]);
            let acc = mirror_gemv_row(soa, r, &q, &d_bits, chunk);
            let want = if aux.is_some() { acc * scale } else { acc };
            assert_eq!(
                out.to_bits(),
                want.to_bits(),
                "{}x{} chunk {chunk} row {r}: device {out} vs mirror {want}",
                soa.rows,
                soa.nblk
            );
            let (mut oracle, mut absum) = (0f64, 0f64);
            for blk in 0..soa.nblk {
                let bm = blk * soa.rows + r;
                let qb = &q[blk * PULI_T1_BLOCK_SIZE..(blk + 1) * PULI_T1_BLOCK_SIZE];
                let db = &d_bits[blk * 4..(blk + 1) * 4];
                oracle += dequantize_dot_block_f64(soa, bm, qb, db);
                absum += block_absum_f64(soa, bm, qb, db);
            }
            let scale = f64::from(scale);
            let rel = (f64::from(out) - oracle * scale).abs() / (absum * scale.abs()).max(1e-30);
            assert!(
                rel <= 1e-5,
                "row {r}: device {out} vs oracle {oracle} (rel {rel})"
            );
        }
    }

    /// Shapes cover: a single row, partial threadgroups, more rows than a
    /// threadgroup, a single block, exact and partial last chunks.
    const SHAPES: [(usize, usize); 6] = [(4, 40), (1, 1), (3, 8), (257, 9), (130, 33), (66, 52)];

    #[test]
    fn puli_t1_metal_device_g1_gemv_end_to_end() {
        let mut gemm = PuliT1GemmMetal::new().expect("metal init");
        let chunk = gemm.chunk_blocks();
        for (i, (rows, nblk)) in SHAPES.into_iter().enumerate() {
            let (soa, x, aux) = device_fixture(rows, nblk, 0x1370_00D1_0001 + i as u64);
            let idx = gemm.upload(&soa).expect("upload");
            for aux in [Some(aux.as_slice()), None] {
                let mut got = vec![f32::NAN; rows];
                gemm.gemv(idx, &x, &mut got, aux).expect("gemv");
                assert_g1(&soa, &x, aux, chunk, &got);
            }
        }
    }

    /// Every chunk size reproduces the mirror at that chunk size;
    /// `chunk_blocks >= nblk` is the plain sk = 1 association.
    #[test]
    fn puli_t1_metal_every_chunk_size_matches_its_mirror() {
        let (soa, x, aux) = device_fixture(133, 21, 0x1370_00D1_0100);
        for chunk_blocks in [1, 4, 5, 8, 21, 64] {
            let mut gemm = PuliT1GemmMetal::with_chunk_blocks(chunk_blocks).expect("metal init");
            let idx = gemm.upload(&soa).expect("upload");
            let mut got = vec![f32::NAN; soa.rows];
            gemm.gemv(idx, &x, &mut got, Some(&aux)).expect("gemv");
            assert_g1(&soa, &x, Some(&aux), chunk_blocks, &got);
        }
        assert!(PuliT1GemmMetal::with_chunk_blocks(0).is_err());
    }

    /// A batch equals its calls run alone, including after a slot shrinks and
    /// regrows, and a call without a ref after one with a ref.
    #[test]
    fn puli_t1_metal_batch_equals_single_calls() {
        let mut gemm = PuliT1GemmMetal::new().expect("metal init");
        let fixtures: Vec<_> = [(5, 3), (70, 12), (9, 30)]
            .into_iter()
            .map(|(r, n)| device_fixture(r, n, 0x1370_00D1_0200 + r as u64))
            .collect();
        let ids: Vec<usize> = fixtures
            .iter()
            .map(|(soa, ..)| gemm.upload(soa).expect("upload"))
            .collect();
        for order in [[0usize, 1, 2], [2, 0, 1], [1, 2, 0]] {
            let mut outs: Vec<Vec<f32>> = order
                .iter()
                .map(|&f| vec![f32::NAN; fixtures[f].0.rows])
                .collect();
            let mut calls: Vec<GemvCall<'_>> = order
                .iter()
                .zip(outs.iter_mut())
                .map(|(&f, out)| GemvCall {
                    weight: ids[f],
                    x: &fixtures[f].1,
                    out,
                    ref_aux: (f != 1).then_some(fixtures[f].2.as_slice()),
                })
                .collect();
            gemm.gemv_batch(&mut calls).expect("batch");
            let chunk = gemm.chunk_blocks();
            for (&f, out) in order.iter().zip(&outs) {
                let (soa, x, aux) = &fixtures[f];
                assert_g1(soa, x, (f != 1).then_some(aux.as_slice()), chunk, out);
            }
        }
    }

    /// The device quantizer writes the host's activation blocks bit for bit:
    /// scales from below the f16 floor to 1e4, exact rounding ties, zero
    /// windows, a lone spike.
    #[test]
    fn puli_t1_metal_quantizer_equals_host() {
        let nblk = 512;
        let (soa, _, _) = device_fixture(1, nblk, 0x1370_00D1_0400);
        let mut rng = TestRng::new(0x1370_00D1_0401);
        let x: Vec<f32> = (0..nblk * PULI_T1_BLOCK_SIZE)
            .map(|i| {
                let (window, el) = (i / 32, i % 32);
                let unit = rng.next_u32() as f32 / u32::MAX as f32 * 2.0 - 1.0;
                match window % 8 {
                    0 => 0.0,
                    // d = 1 exactly: every k + 0.5 is a tie
                    1 if el == 0 => 127.0,
                    1 => (rng.next_u32() % 253) as f32 - 126.5,
                    2 if el == 7 => -3.0e3,
                    2 => unit * 1e-3,
                    _ => unit * 10f32.powi((window / 8 % 14) as i32 - 9),
                }
            })
            .collect();
        let mut gemm = PuliT1GemmMetal::new().expect("metal init");
        let idx = gemm.upload(&soa).expect("upload");
        gemm.gemv(idx, &x, &mut [0f32], None).expect("gemv");
        let (q, d_bits) = quantize_activations_q8_1(&x);
        let got = gemm.slots[0].act.contents().cast::<PuliT1ActBlock>();
        for blk in 0..nblk {
            // SAFETY: slot 0 holds nblk blocks and the GEMV has completed.
            let got = unsafe { got.add(blk).read() };
            assert_eq!(
                got,
                PuliT1ActBlock::from_flat(&q, &d_bits, blk),
                "block {blk}"
            );
        }
    }

    #[test]
    fn puli_t1_metal_shape_refusals_leave_outputs_untouched() {
        let (soa, x, aux) = device_fixture(4, 2, 0x1370_00D1_0300);
        let mut gemm = PuliT1GemmMetal::new().expect("metal init");
        let idx = gemm.upload(&soa).expect("upload");
        let mut out = [7f32; 4];
        let refused = |r: Result<(), PuliT1GemmMetalError>| {
            assert!(matches!(r, Err(PuliT1GemmMetalError::Shape { .. })));
        };
        refused(gemm.gemv(idx + 1, &x, &mut out, None));
        refused(gemm.gemv(idx, &x[..3], &mut out, None));
        refused(gemm.gemv(idx, &x, &mut out[..3], None));
        refused(gemm.gemv(idx, &x, &mut out, Some(&aux[..3])));
        assert_eq!(out, [7f32; 4]);
    }
}
