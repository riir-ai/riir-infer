//! Plan 627 / Issue 1390 — the glm5 mHC (hyper-connection) sites on Metal.
//!
//! The GPU leg of katgpt-attn `mhc_project` / `mhc_combine` as seated by
//! riir-infer `Glm5Mhc`, for T tokens per call (decode is T = 1, a prefill
//! chunk is T > 1), so the N-wide residual stream stays on the device
//! between the Metal attention and MoE blocks:
//!
//! - [`MetalMhc::encode_project`]: streams `[T][N·D]` → post `[T][N]`, the
//!   sinkhorn-normalized comb `[T][N·N]` and the collapsed block input
//!   `[T][D]` (all in [`MhcBuffers`]).
//! - [`MetalMhc::encode_combine`]: `post ⊗ block_out + combᵀ · residual`.
//! - [`MetalMhc::encode_expand`] / [`MetalMhc::encode_head_mean`]: model
//!   entry (N identical streams) and GLM's unweighted-mean stream head.

#![cfg(all(feature = "mhc_metal", target_os = "macos"))]

use metal::foreign_types::ForeignTypeRef;
use metal::{
    Buffer, BufferRef, CommandQueue, CompileOptions, ComputeCommandEncoderRef,
    ComputePipelineState, Device, DeviceRef, MTLResourceOptions, MTLSize,
};

const MSL_SOURCE: &str = include_str!("mhc_metal.metal");
const LOGIT_THREADS: usize = 256;
/// Columns of the flattened streams one logits threadgroup covers.
const K_SLICE: usize = 128;
const MIX_THREADS: usize = 1024;
const EW_THREADS: usize = 256;

/// Largest stream count (`hc_mult`): the N·N comb runs in one simdgroup.
/// glm5 and DeepSeek-V4 use 4.
pub const MHC_METAL_MAX_STREAMS: usize = 5;

/// Mirrors `MhcParams` in the MSL source.
#[repr(C)]
#[derive(Clone, Copy)]
struct MhcParams {
    n_streams: u32,
    hidden: u32,
    rows: u32,
    slices: u32,
    iters: u32,
    eps: f32,
    rms_eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FuseParams {
    combine: u32,
}

/// One mHC plane's geometry (the substrate `MhcConfig` fields).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MhcShape {
    pub n_streams: usize,
    pub hidden: usize,
    pub sinkhorn_iters: usize,
    pub eps: f32,
    pub rms_eps: f32,
}

impl MhcShape {
    pub fn validate(&self) -> Result<(), String> {
        if self.n_streams == 0 || self.hidden == 0 {
            return Err(format!("degenerate mHC shape {self:?}"));
        }
        if self.n_streams > MHC_METAL_MAX_STREAMS {
            return Err(format!(
                "n_streams {} exceeds {MHC_METAL_MAX_STREAMS}",
                self.n_streams
            ));
        }
        if !self.eps.is_finite() || !self.rms_eps.is_finite() || self.eps < 0.0 || self.rms_eps < 0.0 {
            return Err(format!("non-finite or negative epsilons in {self:?}"));
        }
        let fits = self
            .fn_rows()
            .checked_mul(self.width())
            .is_some_and(|elements| u32::try_from(elements).is_ok())
            && u32::try_from(self.sinkhorn_iters).is_ok();
        if !fits {
            return Err(format!("mHC shape {self:?} overflows u32 element offsets"));
        }
        Ok(())
    }

    /// Projection rows `(2 + N) · N`.
    pub fn fn_rows(&self) -> usize {
        (2 + self.n_streams) * self.n_streams
    }

    /// The flattened stream width `N · D`.
    pub fn width(&self) -> usize {
        self.n_streams * self.hidden
    }

    fn slices(&self) -> usize {
        self.width().div_ceil(K_SLICE)
    }

    fn params(&self) -> MhcParams {
        MhcParams {
            n_streams: self.n_streams as u32,
            hidden: self.hidden as u32,
            rows: self.fn_rows() as u32,
            slices: self.slices() as u32,
            iters: self.sinkhorn_iters as u32,
            eps: self.eps,
            rms_eps: self.rms_eps,
        }
    }
}

/// One hyper-connection site (`hc_attn_*` or `hc_ffn_*`) on the device.
pub struct MetalMhcSite {
    shape: MhcShape,
    fn_w: Buffer,
    base: Buffer,
    scale: Buffer,
}

impl MetalMhcSite {
    pub fn shape(&self) -> &MhcShape {
        &self.shape
    }
}

impl std::fmt::Debug for MetalMhcSite {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MetalMhcSite")
            .field("shape", &self.shape)
            .finish_non_exhaustive()
    }
}

/// Per-call scratch and outputs for up to `max_tokens` tokens.
pub struct MhcBuffers {
    shape: MhcShape,
    max_tokens: usize,
    partials: Buffer,
    post: Buffer,
    comb: Buffer,
    collapsed: Buffer,
}

impl MhcBuffers {
    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// `[T][N]` post gates of the last project.
    pub fn post(&self) -> &BufferRef {
        &self.post
    }

    /// `[T][N·N]` sinkhorn-normalized comb of the last project.
    pub fn comb(&self) -> &BufferRef {
        &self.comb
    }

    /// `[T][D]` collapsed block input of the last project.
    pub fn collapsed(&self) -> &BufferRef {
        &self.collapsed
    }
}

impl std::fmt::Debug for MhcBuffers {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MhcBuffers")
            .field("shape", &self.shape)
            .field("max_tokens", &self.max_tokens)
            .finish_non_exhaustive()
    }
}

/// Host-side results of [`MetalMhc::project`].
#[derive(Debug, Clone, PartialEq)]
pub struct MhcProjection {
    pub post: Vec<f32>,
    pub comb: Vec<f32>,
    pub collapsed: Vec<f32>,
}

pub struct MetalMhc {
    device: Device,
    queue: CommandQueue,
    logits: ComputePipelineState,
    mix: ComputePipelineState,
    combine: ComputePipelineState,
    expand: ComputePipelineState,
    head_mean: ComputePipelineState,
}

// SAFETY: Metal device, queue and pipeline-state objects are thread-safe;
// this type holds no interior mutability of its own.
unsafe impl Send for MetalMhc {}
unsafe impl Sync for MetalMhc {}

impl MetalMhc {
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
        options.set_fast_math_enabled(false);
        let library = device
            .new_library_with_source(MSL_SOURCE, &options)
            .map_err(|error| format!("mHC MSL compilation failed: {error}"))?;
        let pipeline = |name: &str, threads: usize| -> Result<ComputePipelineState, String> {
            let function = library
                .get_function(name, None)
                .map_err(|error| format!("function '{name}' not found: {error}"))?;
            let pipeline = device
                .new_compute_pipeline_state_with_function(&function)
                .map_err(|error| format!("{name} pipeline creation failed: {error}"))?;
            if pipeline.max_total_threads_per_threadgroup() < threads as u64 {
                return Err(format!(
                    "{name} admits {} threads/threadgroup, kernel needs {threads}",
                    pipeline.max_total_threads_per_threadgroup()
                ));
            }
            Ok(pipeline)
        };
        Ok(Self {
            logits: pipeline("mhc_logits", LOGIT_THREADS)?,
            mix: pipeline("mhc_mix", MIX_THREADS)?,
            combine: pipeline("mhc_combine", EW_THREADS)?,
            expand: pipeline("mhc_expand", EW_THREADS)?,
            head_mean: pipeline("mhc_head_mean", EW_THREADS)?,
            queue: device.new_command_queue(),
            device,
        })
    }

    /// Validate and upload one site: `fn_w` `[(2+N)·N][N·D]`, `base`
    /// `[(2+N)·N]`, `scale` `[pre, post, comb]`.
    pub fn upload_site(
        &self,
        shape: &MhcShape,
        fn_w: &[f32],
        base: &[f32],
        scale: [f32; 3],
    ) -> Result<MetalMhcSite, String> {
        shape.validate()?;
        let rows = shape.fn_rows();
        if fn_w.len() != rows * shape.width() {
            return Err(format!(
                "fn_w has {} elements, shape {shape:?} needs {}",
                fn_w.len(),
                rows * shape.width()
            ));
        }
        if base.len() != rows {
            return Err(format!("base has {} elements, shape {shape:?} needs {rows}", base.len()));
        }
        let finite = |values: &[f32]| values.iter().all(|value| value.is_finite());
        if !finite(fn_w) || !finite(base) || !finite(&scale) {
            return Err("non-finite mHC site weights".into());
        }
        Ok(MetalMhcSite {
            shape: *shape,
            fn_w: self.upload(fn_w),
            base: self.upload(base),
            scale: self.upload(&scale),
        })
    }

    /// Scratch and outputs for calls of up to `max_tokens` tokens.
    pub fn buffers(&self, shape: &MhcShape, max_tokens: usize) -> Result<MhcBuffers, String> {
        shape.validate()?;
        if max_tokens == 0 {
            return Err("mHC buffers need at least one token".into());
        }
        let fits = max_tokens
            .checked_mul(shape.width().max(shape.slices() * (shape.fn_rows() + 1)))
            .is_some_and(|elements| u32::try_from(elements).is_ok());
        if !fits {
            return Err(format!("{max_tokens} tokens of {shape:?} overflow u32 element offsets"));
        }
        let float = std::mem::size_of::<f32>();
        let n = shape.n_streams;
        Ok(MhcBuffers {
            shape: *shape,
            max_tokens,
            partials: self.scratch(max_tokens * shape.slices() * (shape.fn_rows() + 1) * float),
            post: self.scratch(max_tokens * n * float),
            comb: self.scratch(max_tokens * n * n * float),
            collapsed: self.scratch(max_tokens * shape.hidden * float),
        })
    }

    /// Record the project of `tokens` tokens of `streams` (`[T][N·D]`) into
    /// `buffers` (post, comb, collapsed): [`Self::encode_project_logits`]
    /// then [`Self::encode_project_mix`].
    pub fn encode_project(
        &self,
        encoder: &ComputeCommandEncoderRef,
        site: &MetalMhcSite,
        buffers: &MhcBuffers,
        streams: &BufferRef,
        tokens: usize,
    ) -> Result<(), String> {
        self.encode_project_logits(encoder, site, buffers, streams, tokens)?;
        self.encode_project_mix(encoder, site, buffers, streams, tokens)
    }

    /// The project's first half: the split-K logits and sum of squares into
    /// the buffers' partials.
    pub fn encode_project_logits(
        &self,
        encoder: &ComputeCommandEncoderRef,
        site: &MetalMhcSite,
        buffers: &MhcBuffers,
        streams: &BufferRef,
        tokens: usize,
    ) -> Result<(), String> {
        let shape = site.shape;
        Self::check_call(&shape, buffers, tokens)?;
        Self::check_len("streams", streams, tokens * shape.width())?;
        encoder.set_compute_pipeline_state(&self.logits);
        encoder.set_buffer(0, Some(streams), 0);
        encoder.set_buffer(1, Some(&site.fn_w), 0);
        encoder.set_buffer(2, Some(&buffers.partials), 0);
        Self::set_params(encoder, &shape.params());
        Self::set_fuse(encoder, 0);
        encoder.dispatch_thread_groups(grid(shape.slices(), tokens), size(LOGIT_THREADS));
        Ok(())
    }

    /// The previous site's combine fused into the next site's logits: writes
    /// `out` = `prev.post ⊗ block_out + prev.combᵀ · residual` and records
    /// the logits of `next_site` over it into `next`, in one dispatch.
    /// Follow with [`Self::encode_project_mix`] on `out`. `prev` and `next`
    /// may be the same buffers (the mix that overwrites post and comb runs
    /// after); `out` must not alias `residual`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_combine_project_logits(
        &self,
        encoder: &ComputeCommandEncoderRef,
        prev: &MhcBuffers,
        block_out: &BufferRef,
        residual: &BufferRef,
        out: &BufferRef,
        next_site: &MetalMhcSite,
        next: &MhcBuffers,
        tokens: usize,
    ) -> Result<(), String> {
        let shape = next_site.shape;
        Self::check_call(&shape, prev, tokens)?;
        Self::check_call(&shape, next, tokens)?;
        Self::check_len("block_out", block_out, tokens * shape.hidden)?;
        Self::check_len("residual", residual, tokens * shape.width())?;
        Self::check_len("out", out, tokens * shape.width())?;
        if std::ptr::eq(residual.as_ptr(), out.as_ptr()) {
            return Err("combine output must not alias the residual".into());
        }
        encoder.set_compute_pipeline_state(&self.logits);
        encoder.set_buffer(0, Some(residual), 0);
        encoder.set_buffer(1, Some(&next_site.fn_w), 0);
        encoder.set_buffer(2, Some(&next.partials), 0);
        Self::set_params(encoder, &shape.params());
        encoder.set_buffer(6, Some(&prev.post), 0);
        encoder.set_buffer(7, Some(&prev.comb), 0);
        encoder.set_buffer(9, Some(block_out), 0);
        encoder.set_buffer(10, Some(residual), 0);
        encoder.set_buffer(11, Some(out), 0);
        Self::set_fuse(encoder, 1);
        encoder.dispatch_thread_groups(grid(shape.slices(), tokens), size(LOGIT_THREADS));
        Ok(())
    }

    /// The project's second half: reduce the partials, the gate forms, the
    /// sinkhorn and the collapse. Must follow
    /// [`Self::encode_project_logits`] for the same streams and buffers.
    pub fn encode_project_mix(
        &self,
        encoder: &ComputeCommandEncoderRef,
        site: &MetalMhcSite,
        buffers: &MhcBuffers,
        streams: &BufferRef,
        tokens: usize,
    ) -> Result<(), String> {
        let shape = site.shape;
        Self::check_call(&shape, buffers, tokens)?;
        Self::check_len("streams", streams, tokens * shape.width())?;
        encoder.set_compute_pipeline_state(&self.mix);
        encoder.set_buffer(0, Some(streams), 0);
        encoder.set_buffer(2, Some(&buffers.partials), 0);
        Self::set_params(encoder, &shape.params());
        encoder.set_buffer(4, Some(&site.base), 0);
        encoder.set_buffer(5, Some(&site.scale), 0);
        encoder.set_buffer(6, Some(&buffers.post), 0);
        encoder.set_buffer(7, Some(&buffers.comb), 0);
        encoder.set_buffer(8, Some(&buffers.collapsed), 0);
        encoder.dispatch_thread_groups(grid(tokens, 1), size(MIX_THREADS));
        Ok(())
    }

    /// Record the combine of the last project in `buffers`: `out[t][k][d] =
    /// post[t][k] · block_out[t][d] + Σ_j comb[t][j][k] · residual[t][j][d]`.
    /// `out` must not alias `residual`.
    pub fn encode_combine(
        &self,
        encoder: &ComputeCommandEncoderRef,
        buffers: &MhcBuffers,
        block_out: &BufferRef,
        residual: &BufferRef,
        out: &BufferRef,
        tokens: usize,
    ) -> Result<(), String> {
        let shape = buffers.shape;
        Self::check_call(&shape, buffers, tokens)?;
        Self::check_len("block_out", block_out, tokens * shape.hidden)?;
        Self::check_len("residual", residual, tokens * shape.width())?;
        Self::check_len("out", out, tokens * shape.width())?;
        if std::ptr::eq(residual.as_ptr(), out.as_ptr()) {
            return Err("combine output must not alias the residual".into());
        }
        encoder.set_compute_pipeline_state(&self.combine);
        Self::set_params(encoder, &shape.params());
        encoder.set_buffer(6, Some(&buffers.post), 0);
        encoder.set_buffer(7, Some(&buffers.comb), 0);
        encoder.set_buffer(9, Some(block_out), 0);
        encoder.set_buffer(10, Some(residual), 0);
        encoder.set_buffer(11, Some(out), 0);
        self.dispatch_elementwise(encoder, shape.width(), tokens);
        Ok(())
    }

    /// Record the model-entry expand: `out[t][k] = embed[t]` for every stream.
    pub fn encode_expand(
        &self,
        encoder: &ComputeCommandEncoderRef,
        shape: &MhcShape,
        embed: &BufferRef,
        out: &BufferRef,
        tokens: usize,
    ) -> Result<(), String> {
        shape.validate()?;
        Self::check_len("embed", embed, tokens * shape.hidden)?;
        Self::check_len("out", out, tokens * shape.width())?;
        encoder.set_compute_pipeline_state(&self.expand);
        Self::set_params(encoder, &shape.params());
        encoder.set_buffer(9, Some(embed), 0);
        encoder.set_buffer(11, Some(out), 0);
        self.dispatch_elementwise(encoder, shape.width(), tokens);
        Ok(())
    }

    /// Record GLM's stream head: `out[t][d] = mean_k streams[t][k][d]`.
    pub fn encode_head_mean(
        &self,
        encoder: &ComputeCommandEncoderRef,
        shape: &MhcShape,
        streams: &BufferRef,
        out: &BufferRef,
        tokens: usize,
    ) -> Result<(), String> {
        shape.validate()?;
        Self::check_len("streams", streams, tokens * shape.width())?;
        Self::check_len("out", out, tokens * shape.hidden)?;
        encoder.set_compute_pipeline_state(&self.head_mean);
        Self::set_params(encoder, &shape.params());
        encoder.set_buffer(10, Some(streams), 0);
        encoder.set_buffer(11, Some(out), 0);
        self.dispatch_elementwise(encoder, shape.hidden, tokens);
        Ok(())
    }

    /// Run a project and wait.
    pub fn project(&self, site: &MetalMhcSite, streams: &[f32]) -> Result<MhcProjection, String> {
        let shape = site.shape;
        let tokens = Self::token_count(streams, shape.width())?;
        let buffers = self.buffers(&shape, tokens)?;
        let input = self.upload(streams);
        self.run(|encoder| self.encode_project(encoder, site, &buffers, &input, tokens))?;
        let n = shape.n_streams;
        Ok(MhcProjection {
            post: read(&buffers.post, tokens * n),
            comb: read(&buffers.comb, tokens * n * n),
            collapsed: read(&buffers.collapsed, tokens * shape.hidden),
        })
    }

    /// Run a project then a combine with `block_out` and wait; returns the
    /// new streams.
    pub fn project_combine(
        &self,
        site: &MetalMhcSite,
        streams: &[f32],
        block_out: &[f32],
    ) -> Result<Vec<f32>, String> {
        let shape = site.shape;
        let tokens = Self::token_count(streams, shape.width())?;
        if block_out.len() != tokens * shape.hidden {
            return Err(format!(
                "block_out has {} elements, {tokens} tokens need {}",
                block_out.len(),
                tokens * shape.hidden
            ));
        }
        let buffers = self.buffers(&shape, tokens)?;
        let input = self.upload(streams);
        let block = self.upload(block_out);
        let out = self.scratch(std::mem::size_of_val(streams));
        self.run(|encoder| {
            self.encode_project(encoder, site, &buffers, &input, tokens)?;
            self.encode_combine(encoder, &buffers, &block, &input, &out, tokens)
        })?;
        Ok(read(&out, streams.len()))
    }

    /// Run the stream head and wait.
    pub fn head_mean(&self, shape: &MhcShape, streams: &[f32]) -> Result<Vec<f32>, String> {
        shape.validate()?;
        let tokens = Self::token_count(streams, shape.width())?;
        let input = self.upload(streams);
        let out = self.scratch(tokens * shape.hidden * std::mem::size_of::<f32>());
        self.run(|encoder| self.encode_head_mean(encoder, shape, &input, &out, tokens))?;
        Ok(read(&out, tokens * shape.hidden))
    }

    fn token_count(streams: &[f32], width: usize) -> Result<usize, String> {
        if streams.is_empty() || !streams.len().is_multiple_of(width) {
            return Err(format!(
                "streams have {} elements, not a positive multiple of N·D {width}",
                streams.len()
            ));
        }
        if streams.iter().any(|value| !value.is_finite()) {
            return Err("non-finite streams".into());
        }
        Ok(streams.len() / width)
    }

    fn check_call(shape: &MhcShape, buffers: &MhcBuffers, tokens: usize) -> Result<(), String> {
        if buffers.shape != *shape {
            return Err(format!(
                "mHC buffers are for {:?}, the call is {shape:?}",
                buffers.shape
            ));
        }
        if tokens == 0 || tokens > buffers.max_tokens {
            return Err(format!("{tokens} tokens outside 1..={}", buffers.max_tokens));
        }
        Ok(())
    }

    fn check_len(name: &str, buffer: &BufferRef, floats: usize) -> Result<(), String> {
        let needed = (floats * std::mem::size_of::<f32>()) as u64;
        if buffer.length() < needed {
            return Err(format!("{name} buffer holds {} bytes, needs {needed}", buffer.length()));
        }
        Ok(())
    }

    fn set_fuse(encoder: &ComputeCommandEncoderRef, combine: u32) {
        let fuse = FuseParams { combine };
        encoder.set_bytes(
            12,
            std::mem::size_of::<FuseParams>() as u64,
            &fuse as *const FuseParams as *const _,
        );
    }

    fn set_params(encoder: &ComputeCommandEncoderRef, params: &MhcParams) {
        encoder.set_bytes(
            3,
            std::mem::size_of::<MhcParams>() as u64,
            params as *const MhcParams as *const _,
        );
    }

    fn dispatch_elementwise(&self, encoder: &ComputeCommandEncoderRef, width: usize, tokens: usize) {
        encoder.dispatch_threads(
            MTLSize {
                width: width as u64,
                height: tokens as u64,
                depth: 1,
            },
            size(EW_THREADS),
        );
    }

    fn run(
        &self,
        record: impl FnOnce(&ComputeCommandEncoderRef) -> Result<(), String>,
    ) -> Result<(), String> {
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoded = record(encoder);
        encoder.end_encoding();
        encoded?;
        command_buffer.commit();
        command_buffer.wait_until_completed();
        match command_buffer.status() {
            metal::MTLCommandBufferStatus::Completed => Ok(()),
            status => Err(format!("mHC command buffer ended {status:?}")),
        }
    }

    fn upload(&self, data: &[f32]) -> Buffer {
        if data.is_empty() {
            return self.scratch(std::mem::size_of::<f32>());
        }
        self.device.new_buffer_with_data(
            data.as_ptr() as *const _,
            std::mem::size_of_val(data) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    fn scratch(&self, bytes: usize) -> Buffer {
        self.device
            .new_buffer(bytes.max(4) as u64, MTLResourceOptions::StorageModeShared)
    }
}

/// Copy `floats` f32 out of a shared buffer the completed command buffer
/// wrote.
fn read(buffer: &BufferRef, floats: usize) -> Vec<f32> {
    // SAFETY: shared-storage buffer holding at least `floats` f32, read after
    // the command buffer that wrote it completed.
    unsafe { std::slice::from_raw_parts(buffer.contents() as *const f32, floats) }.to_vec()
}

fn size(width: usize) -> MTLSize {
    MTLSize {
        width: width as u64,
        height: 1,
        depth: 1,
    }
}

fn grid(width: usize, height: usize) -> MTLSize {
    MTLSize {
        width: width as u64,
        height: height as u64,
        depth: 1,
    }
}
