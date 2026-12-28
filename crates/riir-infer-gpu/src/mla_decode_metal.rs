//! Plan 627 — weight-absorbed MLA single-token decode attention on Metal.
//!
//! The GPU leg of the GLM-5.3 DSA layer's attention step (katgpt-attn
//! `mla_forward_token_absorbed`, step 6): per head, the absorbed query
//! `W_UKᵀ·q_c`, scores against the latent cache (plus the rope dot), a
//! max-subtracted softmax, the latent accumulator, and the `W_UV`
//! up-projection. The projections before it and the output projection after
//! it stay with their own GEMM arms.
//!
//! Three passes in one compute encoder, sized by Bench 1391 (a per-head
//! layout re-read the shared latent cache 2 × n_heads times per step):
//! 1. the absorbed query for every head, once per step;
//! 2. partials over (head group, key range): [`MLA_DECODE_HEAD_GROUP`] heads
//!    share each latent read; each (head, split) writes its range max,
//!    exp-sum and unnormalized latent sum;
//! 3. a combine that rescales the partials to the global max, normalizes,
//!    and applies `W_UV`.
//!
//! [`MlaDecodeShape::split_count`] sizes the key ranges. The score scratch
//! lives in device memory, so the cache length is bounded only by buffer size.
//!
//! [`MetalMlaDecodeAbsorbed::encode`] records the passes into a caller's
//! compute encoder over caller-owned buffers (the lane integration surface);
//! [`MetalMlaDecodeAbsorbed::run`] is the self-contained host path (allocate,
//! dispatch, wait, read back).

#![cfg(all(feature = "mla_metal_decode", target_os = "macos"))]

use metal::foreign_types::ForeignTypeRef;
use metal::{
    Buffer, BufferRef, CommandQueue, CompileOptions, ComputeCommandEncoderRef,
    ComputePipelineState, Device, DeviceRef, Library, MTLResourceOptions, MTLSize,
};

const MSL_SOURCE: &str = include_str!("mla_decode_metal.metal");
const ABSORB_KERNEL: &str = "mla_absorb_query";
const PARTIALS_KERNEL: &str = "mla_decode_partials";
const COMBINE_KERNEL: &str = "mla_decode_combine";
const MATRIX_SCORES_KERNEL: &str = "mla_decode_matrix_scores";
const MATRIX_ACCUMULATE_KERNEL: &str = "mla_decode_matrix_accumulate";
const THREADS: u64 = 512;

/// Largest latent (`kv_lora_rank`) dimension: a head group's absorbed
/// queries are staged in threadgroup memory.
pub const MLA_DECODE_MAX_LATENT_DIM: usize = 512;
/// Largest per-head rope dimension (staged per head group likewise).
pub const MLA_DECODE_MAX_ROPE_DIM: usize = 64;
/// Heads sharing each latent read; `n_heads` must be a multiple of it.
pub const MLA_DECODE_HEAD_GROUP: usize = 8;
/// Target keys per split.
pub const MLA_DECODE_SPLIT_KEYS: usize = 256;
/// Split-count cap: bounds the partial buffers
/// (`n_heads · n_splits · latent_dim` floats) and the combine loop.
pub const MLA_DECODE_MAX_SPLITS: usize = 256;

/// Heads one matrix-route threadgroup serves per latent read.
pub const MLA_DECODE_MATRIX_HEADS: usize = 64;
/// Register-resident 8×8 blocks per simdgroup in the matrix route.
const MATRIX_MAX_PART_BLOCKS: usize = 32;
const SIMDGROUPS: usize = 16;

/// Which pass-2 kernel the decode step runs (Issue 1382 GOAT gate).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MlaDecodeKernel {
    /// [`MLA_DECODE_HEAD_GROUP`] heads per threadgroup, scalar FMA (Bench 1392).
    #[default]
    HeadBatched,
    /// Up to [`MLA_DECODE_MATRIX_HEADS`] heads per threadgroup, 8×8 simdgroup
    /// matrices, separate scores and accumulate passes.
    Matrix,
}

/// Mirrors `matrix_layout` in the MSL source: (heads per threadgroup,
/// latent parts, blocks per part).
fn matrix_layout(n_heads: usize, latent_dim: usize) -> (usize, usize, usize) {
    let heads = n_heads.min(MLA_DECODE_MATRIX_HEADS);
    let head_blocks = heads / 8;
    let latent_blocks = latent_dim / 8;
    let mut parts = SIMDGROUPS / head_blocks.max(1);
    while parts > 1 && !latent_blocks.is_multiple_of(parts) {
        parts /= 2;
    }
    (heads, parts, latent_blocks / parts.max(1))
}

/// Mirrors `MlaDecodeParams` in the MSL source.
#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    n_heads: u32,
    head_dim: u32,
    latent_dim: u32,
    rope_dim: u32,
    value_dim: u32,
    seq_len: u32,
    scale: f32,
    split_len: u32,
    n_splits: u32,
}

/// One decode step's attention geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlaDecodeShape {
    pub n_heads: usize,
    /// Per-head content dimension `d_h` (`qk_nope_head_dim`).
    pub head_dim: usize,
    /// Latent dimension `d_c` (`kv_lora_rank`).
    pub latent_dim: usize,
    /// Per-head rope dimension `d_r` (0 for GLM-5.3).
    pub rope_dim: usize,
    /// Per-head value dimension `v_h`.
    pub value_dim: usize,
    /// Cached positions attended over, including the current token.
    pub seq_len: usize,
}

impl MlaDecodeShape {
    /// `1 / sqrt(d_h + d_r)`, the reference's `MlaConfig::attn_scale`.
    pub fn scale(&self) -> f32 {
        1.0 / ((self.head_dim + self.rope_dim) as f32).sqrt()
    }

    /// Key ranges [`MetalMlaDecodeAbsorbed::run`] uses for this cache length.
    pub fn split_count(&self) -> usize {
        self.seq_len
            .div_ceil(MLA_DECODE_SPLIT_KEYS)
            .clamp(1, MLA_DECODE_MAX_SPLITS)
    }

    /// [`Self::validate`] plus the matrix route's tiling limits.
    pub fn validate_for(&self, kernel: MlaDecodeKernel) -> Result<(), String> {
        self.validate()?;
        if kernel == MlaDecodeKernel::HeadBatched {
            return Ok(());
        }
        let heads = self.n_heads.min(MLA_DECODE_MATRIX_HEADS);
        if !heads.is_power_of_two() || !self.n_heads.is_multiple_of(heads) {
            return Err(format!(
                "matrix route needs n_heads in {{8, 16, 32}} or a multiple of \
                 {MLA_DECODE_MATRIX_HEADS}, got {}",
                self.n_heads
            ));
        }
        if !self.latent_dim.is_multiple_of(8) {
            return Err(format!(
                "matrix route needs latent_dim a multiple of 8, got {}",
                self.latent_dim
            ));
        }
        let (_, _, part_blocks) = matrix_layout(self.n_heads, self.latent_dim);
        if part_blocks > MATRIX_MAX_PART_BLOCKS {
            return Err(format!(
                "matrix route cannot tile latent_dim {} over {} heads",
                self.latent_dim, self.n_heads
            ));
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n_heads == 0 || self.head_dim == 0 || self.latent_dim == 0 {
            return Err(format!("degenerate MLA decode shape {self:?}"));
        }
        if self.value_dim == 0 || self.seq_len == 0 {
            return Err(format!("degenerate MLA decode shape {self:?}"));
        }
        if self.latent_dim > MLA_DECODE_MAX_LATENT_DIM {
            return Err(format!(
                "latent_dim {} exceeds {MLA_DECODE_MAX_LATENT_DIM}",
                self.latent_dim
            ));
        }
        if !self.n_heads.is_multiple_of(MLA_DECODE_HEAD_GROUP) {
            return Err(format!(
                "n_heads {} is not a multiple of {MLA_DECODE_HEAD_GROUP}",
                self.n_heads
            ));
        }
        if self.rope_dim > MLA_DECODE_MAX_ROPE_DIM {
            return Err(format!(
                "rope_dim {} exceeds {MLA_DECODE_MAX_ROPE_DIM}",
                self.rope_dim
            ));
        }
        let fits_u32 = [
            self.n_heads,
            self.head_dim,
            self.latent_dim,
            self.rope_dim,
            self.value_dim,
            self.seq_len,
        ]
        .iter()
        .all(|&dim| u32::try_from(dim).is_ok());
        if !fits_u32 {
            return Err(format!("MLA decode shape {self:?} overflows u32"));
        }
        Ok(())
    }

    /// Keys per split for `n_splits` splits. Refuses a split count that would
    /// leave a split empty or exceed [`MLA_DECODE_MAX_SPLITS`].
    fn split_len(&self, n_splits: usize) -> Result<usize, String> {
        if n_splits == 0 || n_splits > MLA_DECODE_MAX_SPLITS {
            return Err(format!(
                "n_splits {n_splits} outside 1..={MLA_DECODE_MAX_SPLITS}"
            ));
        }
        let split_len = self.seq_len.div_ceil(n_splits);
        // Every split must own at least one key: the last split starts at
        // (n_splits − 1) · split_len.
        if (n_splits - 1) * split_len >= self.seq_len {
            return Err(format!(
                "n_splits {n_splits} leaves an empty split over seq_len {}",
                self.seq_len
            ));
        }
        Ok(split_len)
    }

    fn element_counts(&self) -> [usize; 9] {
        [
            self.n_heads * self.head_dim,
            self.n_heads * self.rope_dim,
            self.n_heads * self.head_dim * self.latent_dim,
            self.n_heads * self.value_dim * self.latent_dim,
            self.seq_len * self.latent_dim,
            self.seq_len * self.rope_dim,
            self.n_heads * self.seq_len,
            self.n_heads * self.value_dim,
            self.n_heads * self.latent_dim,
        ]
    }

    fn partial_counts(&self, n_splits: usize) -> [usize; 3] {
        let slots = self.n_heads * n_splits;
        [slots, slots, slots * self.latent_dim]
    }

    fn params(&self, split_len: usize, n_splits: usize) -> Params {
        // `validate` has established every dimension fits u32, and the split
        // values are bounded by seq_len and MLA_DECODE_MAX_SPLITS.
        Params {
            n_heads: self.n_heads as u32,
            head_dim: self.head_dim as u32,
            latent_dim: self.latent_dim as u32,
            rope_dim: self.rope_dim as u32,
            value_dim: self.value_dim as u32,
            seq_len: self.seq_len as u32,
            scale: self.scale(),
            split_len: split_len as u32,
            n_splits: n_splits as u32,
        }
    }
}

/// Host-side inputs, row-major f32, in the layouts of the MSL source.
#[derive(Debug, Clone, Copy)]
pub struct MlaDecodeInputs<'a> {
    /// `[n_heads][head_dim]`.
    pub q_content: &'a [f32],
    /// `[n_heads][rope_dim]` (empty when `rope_dim == 0`).
    pub q_rope: &'a [f32],
    /// `[n_heads][head_dim][latent_dim]`.
    pub w_uk: &'a [f32],
    /// `[n_heads][value_dim][latent_dim]`.
    pub w_uv: &'a [f32],
    /// `[seq_len][latent_dim]`.
    pub latent_cache: &'a [f32],
    /// `[seq_len][rope_dim]` (empty when `rope_dim == 0`).
    pub rope_cache: &'a [f32],
}

/// Device buffers for [`MetalMlaDecodeAbsorbed::encode`], same layouts as
/// [`MlaDecodeInputs`] plus the `[seq_len][n_heads]` score scratch, the
/// `[n_heads][value_dim]` output and the `[n_heads][latent_dim]` absorbed
/// query scratch.
pub struct MlaDecodeBuffers<'a> {
    pub q_content: &'a BufferRef,
    pub q_rope: &'a BufferRef,
    pub w_uk: &'a BufferRef,
    pub w_uv: &'a BufferRef,
    pub latent_cache: &'a BufferRef,
    pub rope_cache: &'a BufferRef,
    pub scores: &'a BufferRef,
    pub out: &'a BufferRef,
    pub q_absorbed: &'a BufferRef,
}

/// Per-split scratch: `[n_heads][n_splits]` maxima and exp-sums and the
/// `[n_heads][n_splits][latent_dim]` unnormalized latent sums.
pub struct MlaDecodePartials<'a> {
    pub max: &'a BufferRef,
    pub sum: &'a BufferRef,
    pub latent: &'a BufferRef,
}

pub struct MetalMlaDecodeAbsorbed {
    device: Device,
    queue: CommandQueue,
    absorb: ComputePipelineState,
    partials: ComputePipelineState,
    combine: ComputePipelineState,
    matrix_scores: ComputePipelineState,
    matrix_accumulate: ComputePipelineState,
    kernel: MlaDecodeKernel,
}

// SAFETY: Metal device, queue and pipeline-state objects are thread-safe;
// this type holds no interior mutability of its own.
unsafe impl Send for MetalMlaDecodeAbsorbed {}
unsafe impl Sync for MetalMlaDecodeAbsorbed {}

impl MetalMlaDecodeAbsorbed {
    /// Compile on the system default Metal device.
    pub fn new() -> Result<Self, String> {
        let device = Device::system_default().ok_or("no Metal device")?;
        Self::with_device(device)
    }

    /// Compile on an explicit raw Metal device (a lane sharing its device).
    pub fn new_with_device(device_ptr: usize) -> Result<Self, String> {
        if device_ptr == 0 {
            return Err("null Metal device pointer".into());
        }
        let device_ref: &DeviceRef =
            unsafe { DeviceRef::from_ptr(device_ptr as *mut metal::MTLDevice) };
        Self::with_device(device_ref.to_owned())
    }

    fn with_device(device: Device) -> Result<Self, String> {
        let options = CompileOptions::new();
        // Parity-grade f32: the fast-math `exp` approximation is not needed
        // for a decode step whose cost is the cache reads.
        options.set_fast_math_enabled(false);
        let library = device
            .new_library_with_source(MSL_SOURCE, &options)
            .map_err(|error| format!("MLA decode MSL compilation failed: {error}"))?;
        let absorb = pipeline(&device, &library, ABSORB_KERNEL)?;
        let partials = pipeline(&device, &library, PARTIALS_KERNEL)?;
        let combine = pipeline(&device, &library, COMBINE_KERNEL)?;
        let matrix_scores = pipeline(&device, &library, MATRIX_SCORES_KERNEL)?;
        let matrix_accumulate = pipeline(&device, &library, MATRIX_ACCUMULATE_KERNEL)?;
        let queue = device.new_command_queue();
        Ok(Self {
            device,
            queue,
            absorb,
            partials,
            combine,
            matrix_scores,
            matrix_accumulate,
            kernel: MlaDecodeKernel::default(),
        })
    }

    /// Select the pass-2 kernel for later `encode`/`run` calls.
    pub fn with_kernel(mut self, kernel: MlaDecodeKernel) -> Self {
        self.kernel = kernel;
        self
    }

    pub fn kernel(&self) -> MlaDecodeKernel {
        self.kernel
    }

    /// Record the passes (three, or four on the matrix route) into `encoder` over `n_splits` key ranges.
    /// Every buffer must hold at least its layout's element count. The encoder
    /// must use the default serial dispatch type, which orders the passes;
    /// the caller orders producers before and consumers after its command
    /// buffer.
    pub fn encode(
        &self,
        encoder: &ComputeCommandEncoderRef,
        buffers: &MlaDecodeBuffers<'_>,
        partials: &MlaDecodePartials<'_>,
        shape: &MlaDecodeShape,
        n_splits: usize,
    ) -> Result<(), String> {
        shape.validate_for(self.kernel)?;
        check_buffers(buffers, shape)?;
        let split_len = shape.split_len(n_splits)?;
        let named = [
            ("partial max", partials.max),
            ("partial sum", partials.sum),
            ("partial latent", partials.latent),
        ];
        for ((name, buffer), elements) in named.iter().zip(shape.partial_counts(n_splits)) {
            check_length(name, buffer, elements, shape)?;
        }
        let params = shape.params(split_len, n_splits);
        let absorb = (&self.absorb, grid(shape.n_heads, 1));
        let combine = (&self.combine, grid(shape.n_heads, 1));
        let passes = match self.kernel {
            MlaDecodeKernel::HeadBatched => vec![
                absorb,
                (
                    &self.partials,
                    grid(shape.n_heads / MLA_DECODE_HEAD_GROUP, n_splits),
                ),
                combine,
            ],
            MlaDecodeKernel::Matrix => {
                let (heads, _, _) = matrix_layout(shape.n_heads, shape.latent_dim);
                let groups = grid(shape.n_heads / heads, n_splits);
                vec![
                    absorb,
                    (&self.matrix_scores, groups),
                    (&self.matrix_accumulate, groups),
                    combine,
                ]
            }
        };
        for (pipeline, grid_size) in passes {
            encoder.set_compute_pipeline_state(pipeline);
            bind_all(encoder, buffers, partials, &params);
            encoder.dispatch_thread_groups(grid_size, group());
        }
        Ok(())
    }

    /// Allocate, dispatch over [`MlaDecodeShape::split_count`] key ranges,
    /// wait, and return the `[n_heads][value_dim]` attention output.
    pub fn run(
        &self,
        shape: &MlaDecodeShape,
        inputs: &MlaDecodeInputs<'_>,
    ) -> Result<Vec<f32>, String> {
        self.run_splits(shape, inputs, shape.split_count())
    }

    /// [`Self::run`] over an explicit split count.
    pub fn run_splits(
        &self,
        shape: &MlaDecodeShape,
        inputs: &MlaDecodeInputs<'_>,
        n_splits: usize,
    ) -> Result<Vec<f32>, String> {
        shape.validate_for(self.kernel)?;
        let counts = shape.element_counts();
        let slices = [
            ("q_content", inputs.q_content),
            ("q_rope", inputs.q_rope),
            ("w_uk", inputs.w_uk),
            ("w_uv", inputs.w_uv),
            ("latent_cache", inputs.latent_cache),
            ("rope_cache", inputs.rope_cache),
        ];
        for ((name, slice), &expected) in slices.iter().zip(&counts) {
            if slice.len() != expected {
                return Err(format!(
                    "{name} has {} elements, shape {shape:?} needs {expected}",
                    slice.len()
                ));
            }
        }
        let uploaded: Vec<Buffer> = slices
            .iter()
            .map(|(_, slice)| self.upload(slice))
            .collect();
        let scores = self.scratch(counts[6]);
        let out = self.scratch(counts[7]);
        let q_absorbed = self.scratch(counts[8]);
        let buffers = MlaDecodeBuffers {
            q_content: &uploaded[0],
            q_rope: &uploaded[1],
            w_uk: &uploaded[2],
            w_uv: &uploaded[3],
            latent_cache: &uploaded[4],
            rope_cache: &uploaded[5],
            scores: &scores,
            out: &out,
            q_absorbed: &q_absorbed,
        };
        let [max_count, sum_count, latent_count] = shape.partial_counts(n_splits);
        let max = self.scratch(max_count);
        let sum = self.scratch(sum_count);
        let latent = self.scratch(latent_count);
        let partials = MlaDecodePartials {
            max: &max,
            sum: &sum,
            latent: &latent,
        };
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoded = self.encode(encoder, &buffers, &partials, shape, n_splits);
        encoder.end_encoding();
        encoded?;
        command_buffer.commit();
        command_buffer.wait_until_completed();
        match command_buffer.status() {
            metal::MTLCommandBufferStatus::Completed => {}
            status => return Err(format!("MLA decode command buffer ended {status:?}")),
        }
        let output = unsafe {
            std::slice::from_raw_parts(out.contents() as *const f32, counts[7])
        };
        Ok(output.to_vec())
    }

    fn upload(&self, data: &[f32]) -> Buffer {
        if data.is_empty() {
            // Metal rejects zero-length buffers; the kernel never reads an
            // empty operand (its loop bound is the matching zero dimension).
            return self.scratch(1);
        }
        self.device.new_buffer_with_data(
            data.as_ptr() as *const _,
            std::mem::size_of_val(data) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    fn scratch(&self, elements: usize) -> Buffer {
        self.device.new_buffer(
            (elements.max(1) * std::mem::size_of::<f32>()) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }
}

fn pipeline(device: &Device, library: &Library, name: &str) -> Result<ComputePipelineState, String> {
    let function = library
        .get_function(name, None)
        .map_err(|error| format!("function '{name}' not found: {error}"))?;
    let pipeline = device
        .new_compute_pipeline_state_with_function(&function)
        .map_err(|error| format!("{name} pipeline creation failed: {error}"))?;
    if pipeline.max_total_threads_per_threadgroup() < THREADS {
        return Err(format!(
            "{name} admits {} threads/threadgroup, kernel needs {THREADS}",
            pipeline.max_total_threads_per_threadgroup()
        ));
    }
    Ok(pipeline)
}

fn check_length(
    name: &str,
    buffer: &BufferRef,
    elements: usize,
    shape: &MlaDecodeShape,
) -> Result<(), String> {
    let needed = (elements * std::mem::size_of::<f32>()) as u64;
    if buffer.length() < needed {
        return Err(format!(
            "{name} buffer holds {} bytes, shape {shape:?} needs {needed}",
            buffer.length()
        ));
    }
    Ok(())
}

fn named_buffers<'a>(buffers: &MlaDecodeBuffers<'a>) -> [(&'static str, &'a BufferRef); 9] {
    [
        ("q_content", buffers.q_content),
        ("q_rope", buffers.q_rope),
        ("w_uk", buffers.w_uk),
        ("w_uv", buffers.w_uv),
        ("latent_cache", buffers.latent_cache),
        ("rope_cache", buffers.rope_cache),
        ("scores", buffers.scores),
        ("out", buffers.out),
        ("q_absorbed", buffers.q_absorbed),
    ]
}

fn check_buffers(buffers: &MlaDecodeBuffers<'_>, shape: &MlaDecodeShape) -> Result<(), String> {
    for ((name, buffer), elements) in named_buffers(buffers).iter().zip(shape.element_counts()) {
        check_length(name, buffer, elements, shape)?;
    }
    Ok(())
}

/// Binds every buffer at the indices the MSL kernels share: inputs and
/// scratch at 0–7, the params at 8, the partials at 9–11, and the absorbed
/// queries at 12.
fn bind_all(
    encoder: &ComputeCommandEncoderRef,
    buffers: &MlaDecodeBuffers<'_>,
    partials: &MlaDecodePartials<'_>,
    params: &Params,
) {
    let named = named_buffers(buffers);
    for (index, (_, buffer)) in named[..8].iter().enumerate() {
        encoder.set_buffer(index as u64, Some(buffer), 0);
    }
    encoder.set_bytes(
        8,
        std::mem::size_of::<Params>() as u64,
        params as *const Params as *const _,
    );
    encoder.set_buffer(9, Some(partials.max), 0);
    encoder.set_buffer(10, Some(partials.sum), 0);
    encoder.set_buffer(11, Some(partials.latent), 0);
    encoder.set_buffer(12, Some(buffers.q_absorbed), 0);
}

fn grid(width: usize, height: usize) -> MTLSize {
    MTLSize {
        width: width as u64,
        height: height as u64,
        depth: 1,
    }
}

fn group() -> MTLSize {
    MTLSize {
        width: THREADS,
        height: 1,
        depth: 1,
    }
}
