//! Plan 627 — weight-absorbed MLA single-token decode attention on Metal.
//!
//! The GPU leg of the GLM-5.3 DSA layer's attention step (katgpt-attn
//! `mla_forward_token_absorbed`, step 6): per head, the absorbed query
//! `W_UKᵀ·q_c`, scores against the latent cache (plus the rope dot), a
//! max-subtracted softmax, the latent accumulator, and the `W_UV`
//! up-projection. The projections before it and the output projection after
//! it stay with their own GEMM arms.
//!
//! One threadgroup per head; the score scratch lives in device memory, so the
//! cache length is bounded only by buffer size. A split-K variant for very
//! long caches is a later slice.
//!
//! [`MetalMlaDecodeAbsorbed::encode`] records the dispatch into a caller's
//! compute encoder over caller-owned buffers (the lane integration surface);
//! [`MetalMlaDecodeAbsorbed::run`] is the self-contained host-slice path
//! (allocate, dispatch, wait, read back).

#![cfg(all(feature = "mla_metal_decode", target_os = "macos"))]

use metal::foreign_types::ForeignTypeRef;
use metal::{
    Buffer, BufferRef, CommandQueue, CompileOptions, ComputeCommandEncoderRef,
    ComputePipelineState, Device, DeviceRef, MTLResourceOptions, MTLSize,
};

const MSL_SOURCE: &str = include_str!("mla_decode_metal.metal");
const KERNEL_NAME: &str = "mla_decode_absorbed";
const THREADS: u64 = 512;

/// Largest latent (`kv_lora_rank`) dimension the kernel's threadgroup
/// staging admits.
pub const MLA_DECODE_MAX_LATENT_DIM: usize = 1024;
/// Largest per-head rope dimension the kernel's threadgroup staging admits.
pub const MLA_DECODE_MAX_ROPE_DIM: usize = 128;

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

    fn element_counts(&self) -> [usize; 8] {
        [
            self.n_heads * self.head_dim,
            self.n_heads * self.rope_dim,
            self.n_heads * self.head_dim * self.latent_dim,
            self.n_heads * self.value_dim * self.latent_dim,
            self.seq_len * self.latent_dim,
            self.seq_len * self.rope_dim,
            self.n_heads * self.seq_len,
            self.n_heads * self.value_dim,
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
            seq_len: self.seq_len as u32,
            scale: self.scale(),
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
/// [`MlaDecodeInputs`] plus the `[n_heads][seq_len]` score scratch and the
/// `[n_heads][value_dim]` output.
pub struct MlaDecodeBuffers<'a> {
    pub q_content: &'a BufferRef,
    pub q_rope: &'a BufferRef,
    pub w_uk: &'a BufferRef,
    pub w_uv: &'a BufferRef,
    pub latent_cache: &'a BufferRef,
    pub rope_cache: &'a BufferRef,
    pub scores: &'a BufferRef,
    pub out: &'a BufferRef,
}

pub struct MetalMlaDecodeAbsorbed {
    device: Device,
    queue: CommandQueue,
    pipeline: ComputePipelineState,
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
        let function = library
            .get_function(KERNEL_NAME, None)
            .map_err(|error| format!("function '{KERNEL_NAME}' not found: {error}"))?;
        let pipeline = device
            .new_compute_pipeline_state_with_function(&function)
            .map_err(|error| format!("MLA decode pipeline creation failed: {error}"))?;
        if pipeline.max_total_threads_per_threadgroup() < THREADS {
            return Err(format!(
                "MLA decode pipeline admits {} threads/threadgroup, kernel needs {THREADS}",
                pipeline.max_total_threads_per_threadgroup()
            ));
        }
        let queue = device.new_command_queue();
        Ok(Self {
            device,
            queue,
            pipeline,
        })
    }

    /// Record the dispatch into `encoder`. Every buffer must hold at least its
    /// layout's element count; the caller orders producers before and
    /// consumers after the encoder's command buffer.
    pub fn encode(
        &self,
        encoder: &ComputeCommandEncoderRef,
        buffers: &MlaDecodeBuffers<'_>,
        shape: &MlaDecodeShape,
    ) -> Result<(), String> {
        shape.validate()?;
        let named = [
            ("q_content", buffers.q_content),
            ("q_rope", buffers.q_rope),
            ("w_uk", buffers.w_uk),
            ("w_uv", buffers.w_uv),
            ("latent_cache", buffers.latent_cache),
            ("rope_cache", buffers.rope_cache),
            ("scores", buffers.scores),
            ("out", buffers.out),
        ];
        for ((name, buffer), elements) in named.iter().zip(shape.element_counts()) {
            let needed = (elements * std::mem::size_of::<f32>()) as u64;
            if buffer.length() < needed {
                return Err(format!(
                    "{name} buffer holds {} bytes, shape {shape:?} needs {needed}",
                    buffer.length()
                ));
            }
        }
        let params = shape.params();
        encoder.set_compute_pipeline_state(&self.pipeline);
        for (index, (_, buffer)) in named.iter().enumerate() {
            encoder.set_buffer(index as u64, Some(buffer), 0);
        }
        encoder.set_bytes(
            named.len() as u64,
            std::mem::size_of::<Params>() as u64,
            &params as *const Params as *const _,
        );
        encoder.dispatch_thread_groups(
            MTLSize {
                width: shape.n_heads as u64,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: THREADS,
                height: 1,
                depth: 1,
            },
        );
        Ok(())
    }

    /// Allocate, dispatch on this instance's queue, wait, and return the
    /// `[n_heads][value_dim]` attention output.
    pub fn run(
        &self,
        shape: &MlaDecodeShape,
        inputs: &MlaDecodeInputs<'_>,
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
            .map(|(_, slice)| self.upload(slice))
            .collect();
        let scores = self.scratch(counts[6]);
        let out = self.scratch(counts[7]);
        let buffers = MlaDecodeBuffers {
            q_content: &uploaded[0],
            q_rope: &uploaded[1],
            w_uk: &uploaded[2],
            w_uv: &uploaded[3],
            latent_cache: &uploaded[4],
            rope_cache: &uploaded[5],
            scores: &scores,
            out: &out,
        };
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoded = self.encode(encoder, &buffers, shape);
        encoder.end_encoding();
        encoded?;
        command_buffer.commit();
        command_buffer.wait_until_completed();
        if let Some(error) = command_buffer_error(command_buffer) {
            return Err(error);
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

fn command_buffer_error(command_buffer: &metal::CommandBufferRef) -> Option<String> {
    match command_buffer.status() {
        metal::MTLCommandBufferStatus::Completed => None,
        status => Some(format!("MLA decode command buffer ended {status:?}")),
    }
}
