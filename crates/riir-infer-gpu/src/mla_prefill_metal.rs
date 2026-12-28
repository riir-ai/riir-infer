//! Plan 627 — weight-absorbed MLA causal chunk-prefill attention on Metal.
//!
//! The GPU leg of `katgpt-attn::mla_forward_chunk_absorbed` stage 2 (the
//! dense prefill arm the LSA gate measures against): a chunk of
//! `n_queries` tokens at positions `prefix_len ..` attends causally over a
//! latent cache that already holds the chunk's own rows. Per (query, head):
//! the absorbed query `W_UKᵀ·q_c`, latent + rope scores, a softmax, the
//! latent accumulator and the `W_UV` up-projection. The projections before
//! it (which write the chunk's latent rows) and the output projection after
//! it stay with their own GEMM arms.
//!
//! Two passes in one compute encoder: the absorbed query for every
//! (query, head) row, then one threadgroup per (query, group of
//! [`MLA_PREFILL_HEAD_GROUP`] heads) walking its causal key range with an
//! online softmax. Scratch is the `[n_queries][n_heads][latent_dim]`
//! absorbed queries only, independent of the cache length.

#![cfg(all(feature = "mla_metal_prefill", target_os = "macos"))]

use metal::foreign_types::ForeignTypeRef;

use crate::mla_metal_cache::MlaCacheElement;
use metal::{
    Buffer, BufferRef, CommandQueue, CompileOptions, ComputeCommandEncoderRef,
    ComputePipelineState, Device, DeviceRef, MTLResourceOptions, MTLSize,
};

const MSL_SOURCE: &str = include_str!("mla_prefill_metal.metal");
const ABSORB_KERNEL: &str = "mla_prefill_absorb";
const ATTEND_KERNEL: &str = "mla_prefill_attend";
const THREADS: u64 = 512;

/// Largest latent dimension: one thread owns each latent element.
pub const MLA_PREFILL_MAX_LATENT_DIM: usize = 512;
/// Largest per-head rope dimension (staged per head group).
pub const MLA_PREFILL_MAX_ROPE_DIM: usize = 64;
/// Heads sharing each latent read; `n_heads` must be a multiple of it.
pub const MLA_PREFILL_HEAD_GROUP: usize = 8;

/// Mirrors `MlaPrefillParams` in the MSL source.
#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    n_heads: u32,
    head_dim: u32,
    latent_dim: u32,
    rope_dim: u32,
    value_dim: u32,
    n_queries: u32,
    prefix_len: u32,
    scale: f32,
}

/// One prefill chunk's attention geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlaPrefillShape {
    pub n_heads: usize,
    /// Per-head content dimension `d_h`.
    pub head_dim: usize,
    /// Latent dimension `d_c` (`kv_lora_rank`).
    pub latent_dim: usize,
    /// Per-head rope dimension `d_r` (0 for GLM-5.3).
    pub rope_dim: usize,
    /// Per-head value dimension `v_h`.
    pub value_dim: usize,
    /// Tokens in the chunk.
    pub n_queries: usize,
    /// Cached positions before the chunk.
    pub prefix_len: usize,
}

impl MlaPrefillShape {
    /// `1 / sqrt(d_h + d_r)`, the reference's `MlaConfig::attn_scale`.
    pub fn scale(&self) -> f32 {
        1.0 / ((self.head_dim + self.rope_dim) as f32).sqrt()
    }

    /// Cache rows the chunk reads: the prefix plus the chunk itself.
    pub fn cache_len(&self) -> usize {
        self.prefix_len + self.n_queries
    }

    pub fn validate(&self) -> Result<(), String> {
        let degenerate = [
            self.n_heads,
            self.head_dim,
            self.latent_dim,
            self.value_dim,
            self.n_queries,
        ]
        .contains(&0);
        if degenerate {
            return Err(format!("degenerate MLA prefill shape {self:?}"));
        }
        if self.latent_dim > MLA_PREFILL_MAX_LATENT_DIM {
            return Err(format!(
                "latent_dim {} exceeds {MLA_PREFILL_MAX_LATENT_DIM}",
                self.latent_dim
            ));
        }
        if self.rope_dim > MLA_PREFILL_MAX_ROPE_DIM {
            return Err(format!(
                "rope_dim {} exceeds {MLA_PREFILL_MAX_ROPE_DIM}",
                self.rope_dim
            ));
        }
        if !self.n_heads.is_multiple_of(MLA_PREFILL_HEAD_GROUP) {
            return Err(format!(
                "n_heads {} is not a multiple of {MLA_PREFILL_HEAD_GROUP}",
                self.n_heads
            ));
        }
        let rows = self.n_queries.checked_mul(self.n_heads);
        let fits_u32 = [
            Some(self.head_dim),
            Some(self.value_dim),
            Some(self.cache_len()),
            rows,
        ]
        .iter()
        .all(|dim| dim.is_some_and(|dim| u32::try_from(dim).is_ok()));
        if !fits_u32 {
            return Err(format!("MLA prefill shape {self:?} overflows u32"));
        }
        Ok(())
    }

    fn element_counts(&self) -> [usize; 8] {
        let rows = self.n_queries * self.n_heads;
        [
            rows * self.head_dim,
            rows * self.rope_dim,
            self.n_heads * self.head_dim * self.latent_dim,
            self.n_heads * self.value_dim * self.latent_dim,
            self.cache_len() * self.latent_dim,
            self.cache_len() * self.rope_dim,
            rows * self.value_dim,
            rows * self.latent_dim,
        ]
    }

    fn params(&self) -> Params {
        // `validate` has established every dimension fits u32.
        Params {
            n_heads: self.n_heads as u32,
            head_dim: self.head_dim as u32,
            latent_dim: self.latent_dim as u32,
            rope_dim: self.rope_dim as u32,
            value_dim: self.value_dim as u32,
            n_queries: self.n_queries as u32,
            prefix_len: self.prefix_len as u32,
            scale: self.scale(),
        }
    }
}

/// Host-side inputs, row-major f32, in the layouts of the MSL source.
#[derive(Debug, Clone, Copy)]
pub struct MlaPrefillInputs<'a> {
    /// `[n_queries][n_heads][head_dim]`.
    pub q_content: &'a [f32],
    /// `[n_queries][n_heads][rope_dim]` (empty when `rope_dim == 0`).
    pub q_rope: &'a [f32],
    /// `[n_heads][head_dim][latent_dim]`.
    pub w_uk: &'a [f32],
    /// `[n_heads][value_dim][latent_dim]`.
    pub w_uv: &'a [f32],
    /// `[prefix_len + n_queries][latent_dim]`, the chunk's rows included.
    pub latent_cache: &'a [f32],
    /// `[prefix_len + n_queries][rope_dim]` (empty when `rope_dim == 0`).
    pub rope_cache: &'a [f32],
}

/// Device buffers for [`MetalMlaPrefillAbsorbed::encode`]: the layouts of
/// [`MlaPrefillInputs`], the `[n_queries][n_heads][value_dim]` output and
/// the `[n_queries][n_heads][latent_dim]` absorbed-query scratch.
pub struct MlaPrefillBuffers<'a> {
    pub q_content: &'a BufferRef,
    pub q_rope: &'a BufferRef,
    pub w_uk: &'a BufferRef,
    pub w_uv: &'a BufferRef,
    pub latent_cache: &'a BufferRef,
    pub rope_cache: &'a BufferRef,
    pub out: &'a BufferRef,
    pub q_absorbed: &'a BufferRef,
}

impl<'a> MlaPrefillBuffers<'a> {
    fn named(&self) -> [(&'static str, &'a BufferRef); 8] {
        [
            ("q_content", self.q_content),
            ("q_rope", self.q_rope),
            ("w_uk", self.w_uk),
            ("w_uv", self.w_uv),
            ("latent_cache", self.latent_cache),
            ("rope_cache", self.rope_cache),
            ("out", self.out),
            ("q_absorbed", self.q_absorbed),
        ]
    }
}

pub struct MetalMlaPrefillAbsorbed {
    device: Device,
    queue: CommandQueue,
    absorb: ComputePipelineState,
    attend: ComputePipelineState,
    cache: MlaCacheElement,
}

// SAFETY: Metal device, queue and pipeline-state objects are thread-safe;
// this type holds no interior mutability of its own.
unsafe impl Send for MetalMlaPrefillAbsorbed {}
unsafe impl Sync for MetalMlaPrefillAbsorbed {}

impl MetalMlaPrefillAbsorbed {
    /// Compile on the system default Metal device.
    pub fn new() -> Result<Self, String> {
        Self::new_with_cache(MlaCacheElement::F32)
    }

    /// Compile on the system default Metal device for a `cache`-typed cache.
    pub fn new_with_cache(cache: MlaCacheElement) -> Result<Self, String> {
        let device = Device::system_default().ok_or("no Metal device")?;
        Self::with_device(device, cache)
    }

    /// Compile on an explicit raw Metal device (a lane sharing its device).
    pub fn new_with_device(device_ptr: usize) -> Result<Self, String> {
        Self::new_with_device_and_cache(device_ptr, MlaCacheElement::F32)
    }

    /// [`Self::new_with_device`] for a `cache`-typed cache.
    pub fn new_with_device_and_cache(
        device_ptr: usize,
        cache: MlaCacheElement,
    ) -> Result<Self, String> {
        if device_ptr == 0 {
            return Err("null Metal device pointer".into());
        }
        let device_ref: &DeviceRef =
            unsafe { DeviceRef::from_ptr(device_ptr as *mut metal::MTLDevice) };
        Self::with_device(device_ref.to_owned(), cache)
    }

    /// The cache element the kernels were compiled for.
    pub fn cache(&self) -> MlaCacheElement {
        self.cache
    }

    fn with_device(device: Device, cache: MlaCacheElement) -> Result<Self, String> {
        let options = CompileOptions::new();
        // Parity-grade f32, as in the decode kernel.
        options.set_fast_math_enabled(false);
        let library = device
            .new_library_with_source(&cache.msl_source(MSL_SOURCE), &options)
            .map_err(|error| format!("MLA prefill MSL compilation failed: {error}"))?;
        let pipeline = |name: &str| -> Result<ComputePipelineState, String> {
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
        };
        let absorb = pipeline(ABSORB_KERNEL)?;
        let attend = pipeline(ATTEND_KERNEL)?;
        let queue = device.new_command_queue();
        Ok(Self {
            device,
            queue,
            absorb,
            attend,
            cache,
        })
    }

    /// Record both passes into `encoder`. Every buffer must hold at least its
    /// layout's element count, and the chunk's latent and rope rows must be
    /// written before this command buffer runs. The encoder must use the
    /// default serial dispatch type, which orders the passes.
    pub fn encode(
        &self,
        encoder: &ComputeCommandEncoderRef,
        buffers: &MlaPrefillBuffers<'_>,
        shape: &MlaPrefillShape,
    ) -> Result<(), String> {
        shape.validate()?;
        let named = buffers.named();
        for (index, ((name, buffer), elements)) in named.iter().zip(shape.element_counts()).enumerate() {
            // The latent and rope caches (slots 4 and 5) take the cache element.
            let element_size = match index {
                4 | 5 => self.cache.size(),
                _ => std::mem::size_of::<f32>(),
            };
            let needed = (elements * element_size) as u64;
            if buffer.length() < needed {
                return Err(format!(
                    "{name} buffer holds {} bytes, shape {shape:?} needs {needed}",
                    buffer.length()
                ));
            }
        }
        let params = shape.params();
        let rows = shape.n_queries * shape.n_heads;
        let head_groups = shape.n_heads / MLA_PREFILL_HEAD_GROUP;
        for (pipeline, grid_size) in [
            (&self.absorb, grid(rows, 1)),
            (&self.attend, grid(head_groups, shape.n_queries)),
        ] {
            encoder.set_compute_pipeline_state(pipeline);
            // Buffer indices shared by both kernels: inputs 0–5, output 7,
            // params 8, absorbed queries 9.
            let named = buffers.named();
            for (index, (_, buffer)) in named[..6].iter().enumerate() {
                encoder.set_buffer(index as u64, Some(buffer), 0);
            }
            encoder.set_buffer(7, Some(buffers.out), 0);
            encoder.set_bytes(
                8,
                std::mem::size_of::<Params>() as u64,
                &params as *const Params as *const _,
            );
            encoder.set_buffer(9, Some(buffers.q_absorbed), 0);
            encoder.dispatch_thread_groups(grid_size, grid(THREADS as usize, 1));
        }
        Ok(())
    }

    /// Allocate, dispatch, wait, and return the
    /// `[n_queries][n_heads][value_dim]` attention output.
    pub fn run(
        &self,
        shape: &MlaPrefillShape,
        inputs: &MlaPrefillInputs<'_>,
    ) -> Result<Vec<f32>, String> {
        shape.validate()?;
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
            .enumerate()
            .map(|(index, (_, slice))| match index {
                4 | 5 => self.cache.upload(&self.device, slice),
                _ => self.upload(slice),
            })
            .collect();
        let out = self.scratch(counts[6]);
        let q_absorbed = self.scratch(counts[7]);
        let buffers = MlaPrefillBuffers {
            q_content: &uploaded[0],
            q_rope: &uploaded[1],
            w_uk: &uploaded[2],
            w_uv: &uploaded[3],
            latent_cache: &uploaded[4],
            rope_cache: &uploaded[5],
            out: &out,
            q_absorbed: &q_absorbed,
        };
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoded = self.encode(encoder, &buffers, shape);
        encoder.end_encoding();
        encoded?;
        command_buffer.commit();
        command_buffer.wait_until_completed();
        match command_buffer.status() {
            metal::MTLCommandBufferStatus::Completed => {}
            status => return Err(format!("MLA prefill command buffer ended {status:?}")),
        }
        let output =
            unsafe { std::slice::from_raw_parts(out.contents() as *const f32, counts[6]) };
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

fn grid(width: usize, height: usize) -> MTLSize {
    MTLSize {
        width: width as u64,
        height: height as u64,
        depth: 1,
    }
}
