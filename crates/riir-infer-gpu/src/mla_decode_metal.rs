//! Plan 627 — weight-absorbed MLA single-token decode attention on Metal.
//!
//! The GPU leg of the GLM-5.3 DSA layer's attention step (katgpt-attn
//! `mla_forward_token_absorbed`, step 6): per head, the absorbed query
//! `W_UKᵀ·q_c`, scores against the latent cache (plus the rope dot), a
//! max-subtracted softmax, the latent accumulator, and the `W_UV`
//! up-projection. The projections before it and the output projection after
//! it stay with their own GEMM arms.
//!
//! Two routes ([`MlaDecodeRoute`]):
//! - `Single`: one threadgroup per head over the whole cache.
//! - `Split`: split-K (flash-decoding). One threadgroup per (head, key range)
//!   writes that range's max, exp-sum and unnormalized latent sum; a combine
//!   pass rescales the partials to the global max. With only `n_heads`
//!   threadgroups the single route underfills the GPU on long caches.
//!
//! [`MlaDecodeShape::route`] picks between them by cache length. The score
//! scratch lives in device memory, so the cache length is bounded only by
//! buffer size.
//!
//! [`MetalMlaDecodeAbsorbed::encode`] / [`MetalMlaDecodeAbsorbed::encode_split`]
//! record the dispatches into a caller's compute encoder over caller-owned
//! buffers (the lane integration surface); [`MetalMlaDecodeAbsorbed::run`] is
//! the self-contained host path (allocate, dispatch, wait, read back).

#![cfg(all(feature = "mla_metal_decode", target_os = "macos"))]

use metal::foreign_types::ForeignTypeRef;
use metal::{
    Buffer, BufferRef, CommandQueue, CompileOptions, ComputeCommandEncoderRef,
    ComputePipelineState, Device, DeviceRef, Library, MTLResourceOptions, MTLSize,
};

const MSL_SOURCE: &str = include_str!("mla_decode_metal.metal");
const SINGLE_KERNEL: &str = "mla_decode_absorbed";
const SPLIT_KERNEL: &str = "mla_decode_absorbed_split";
const COMBINE_KERNEL: &str = "mla_decode_combine";
const THREADS: u64 = 512;

/// Largest latent (`kv_lora_rank`) dimension the kernel's threadgroup
/// staging admits.
pub const MLA_DECODE_MAX_LATENT_DIM: usize = 1024;
/// Largest per-head rope dimension the kernel's threadgroup staging admits.
pub const MLA_DECODE_MAX_ROPE_DIM: usize = 128;
/// Caches up to this length take the single route.
pub const MLA_DECODE_SINGLE_MAX_SEQ: usize = 2048;
/// Target keys per split on the split route.
pub const MLA_DECODE_SPLIT_KEYS: usize = 1024;
/// Split-count cap: bounds the partial buffers
/// (`n_heads · n_splits · latent_dim` floats) and the combine loop.
pub const MLA_DECODE_MAX_SPLITS: usize = 256;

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

/// How one decode step is dispatched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MlaDecodeRoute {
    Single,
    Split { n_splits: usize },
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

    /// The route [`MetalMlaDecodeAbsorbed::run`] takes for this cache length.
    pub fn route(&self) -> MlaDecodeRoute {
        if self.seq_len <= MLA_DECODE_SINGLE_MAX_SEQ {
            return MlaDecodeRoute::Single;
        }
        MlaDecodeRoute::Split {
            n_splits: self
                .seq_len
                .div_ceil(MLA_DECODE_SPLIT_KEYS)
                .min(MLA_DECODE_MAX_SPLITS),
        }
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

/// Split-route scratch: `[n_heads][n_splits]` maxima and exp-sums and the
/// `[n_heads][n_splits][latent_dim]` unnormalized latent sums.
pub struct MlaDecodePartials<'a> {
    pub max: &'a BufferRef,
    pub sum: &'a BufferRef,
    pub latent: &'a BufferRef,
}

pub struct MetalMlaDecodeAbsorbed {
    device: Device,
    queue: CommandQueue,
    single: ComputePipelineState,
    split: ComputePipelineState,
    combine: ComputePipelineState,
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
        let single = pipeline(&device, &library, SINGLE_KERNEL)?;
        let split = pipeline(&device, &library, SPLIT_KERNEL)?;
        let combine = pipeline(&device, &library, COMBINE_KERNEL)?;
        let queue = device.new_command_queue();
        Ok(Self {
            device,
            queue,
            single,
            split,
            combine,
        })
    }

    /// Record the single-route dispatch into `encoder`. Every buffer must hold
    /// at least its layout's element count; the caller orders producers before
    /// and consumers after the encoder's command buffer.
    pub fn encode(
        &self,
        encoder: &ComputeCommandEncoderRef,
        buffers: &MlaDecodeBuffers<'_>,
        shape: &MlaDecodeShape,
    ) -> Result<(), String> {
        shape.validate()?;
        check_buffers(buffers, shape)?;
        let params = shape.params(shape.seq_len, 1);
        encoder.set_compute_pipeline_state(&self.single);
        bind_inputs(encoder, buffers, &params);
        encoder.dispatch_thread_groups(grid(shape.n_heads, 1), group());
        Ok(())
    }

    /// Record the split route (partials pass, then combine) into `encoder`.
    /// The encoder must use the default serial dispatch type, which orders
    /// the combine after the partials pass.
    pub fn encode_split(
        &self,
        encoder: &ComputeCommandEncoderRef,
        buffers: &MlaDecodeBuffers<'_>,
        partials: &MlaDecodePartials<'_>,
        shape: &MlaDecodeShape,
        n_splits: usize,
    ) -> Result<(), String> {
        shape.validate()?;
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
        encoder.set_compute_pipeline_state(&self.split);
        bind_inputs(encoder, buffers, &params);
        bind_partials(encoder, partials);
        encoder.dispatch_thread_groups(grid(shape.n_heads, n_splits), group());
        encoder.set_compute_pipeline_state(&self.combine);
        bind_inputs(encoder, buffers, &params);
        bind_partials(encoder, partials);
        encoder.dispatch_thread_groups(grid(shape.n_heads, 1), group());
        Ok(())
    }

    /// Allocate, dispatch on [`MlaDecodeShape::route`], wait, and return the
    /// `[n_heads][value_dim]` attention output.
    pub fn run(
        &self,
        shape: &MlaDecodeShape,
        inputs: &MlaDecodeInputs<'_>,
    ) -> Result<Vec<f32>, String> {
        self.run_route(shape, inputs, shape.route())
    }

    /// [`Self::run`] on an explicit route.
    pub fn run_route(
        &self,
        shape: &MlaDecodeShape,
        inputs: &MlaDecodeInputs<'_>,
        route: MlaDecodeRoute,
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
        let encoded = match route {
            MlaDecodeRoute::Single => self.encode(encoder, &buffers, shape),
            MlaDecodeRoute::Split { n_splits } => {
                let [max_count, sum_count, latent_count] = shape.partial_counts(n_splits);
                let max = self.scratch(max_count);
                let sum = self.scratch(sum_count);
                let latent = self.scratch(latent_count);
                let partials = MlaDecodePartials {
                    max: &max,
                    sum: &sum,
                    latent: &latent,
                };
                self.encode_split(encoder, &buffers, &partials, shape, n_splits)
            }
        };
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

fn named_buffers<'a>(buffers: &MlaDecodeBuffers<'a>) -> [(&'static str, &'a BufferRef); 8] {
    [
        ("q_content", buffers.q_content),
        ("q_rope", buffers.q_rope),
        ("w_uk", buffers.w_uk),
        ("w_uv", buffers.w_uv),
        ("latent_cache", buffers.latent_cache),
        ("rope_cache", buffers.rope_cache),
        ("scores", buffers.scores),
        ("out", buffers.out),
    ]
}

fn check_buffers(buffers: &MlaDecodeBuffers<'_>, shape: &MlaDecodeShape) -> Result<(), String> {
    for ((name, buffer), elements) in named_buffers(buffers).iter().zip(shape.element_counts()) {
        check_length(name, buffer, elements, shape)?;
    }
    Ok(())
}

/// Binds buffers 0–7 and the params at 8, the indices every kernel shares.
fn bind_inputs(encoder: &ComputeCommandEncoderRef, buffers: &MlaDecodeBuffers<'_>, params: &Params) {
    for (index, (_, buffer)) in named_buffers(buffers).iter().enumerate() {
        encoder.set_buffer(index as u64, Some(buffer), 0);
    }
    encoder.set_bytes(
        8,
        std::mem::size_of::<Params>() as u64,
        params as *const Params as *const _,
    );
}

fn bind_partials(encoder: &ComputeCommandEncoderRef, partials: &MlaDecodePartials<'_>) {
    encoder.set_buffer(9, Some(partials.max), 0);
    encoder.set_buffer(10, Some(partials.sum), 0);
    encoder.set_buffer(11, Some(partials.latent), 0);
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
