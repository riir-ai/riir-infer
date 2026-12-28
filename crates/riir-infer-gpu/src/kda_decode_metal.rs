//! Plan 627 / Issue 1388 — one glm5 KDA (linear_attention) layer's decode
//! step on Metal.
//!
//! The GPU leg of katgpt-attn `kda_forward_token_lower_bound_gate` as seated
//! by riir-infer `Glm5KdaLayer::forward_token`: separate q/k/v projections
//! through depthwise causal convs + SiLU, the sigmoid lower-bound forget
//! gate, the per-head delta-rule state, the gated RMSNorm and o_proj. The
//! weights are the seat's `to_kda_weights` layout (the low-rank output gate
//! already composed into `g_proj`).
//!
//! [`MetalKdaLayer`] owns one sequence's device state (per-head state
//! matrices, conv histories) plus the layer weights; each token records four
//! passes into one compute encoder. [`MetalKdaDecode::reset`] starts a new
//! sequence.
//!
//! Issue 1389 adds the chunked prefill ([`MetalKdaDecode::encode_prefill`]):
//! the three projections become tiled GEMMs over the chunk and one
//! threadgroup per head walks the chunk in token order over the same device
//! state, so a prefill followed by decode tokens is one sequence.

#![cfg(all(feature = "kda_metal_decode", target_os = "macos"))]

use metal::foreign_types::ForeignTypeRef;
use metal::{
    Buffer, BufferRef, CommandQueue, CompileOptions, ComputeCommandEncoderRef,
    ComputePipelineState, Device, DeviceRef, MTLResourceOptions, MTLSize,
};

const MSL_SOURCE: &str = include_str!("kda_decode_metal.metal");
const GEMV_KERNEL: &str = "kda_gemv";
const HEAD_KERNEL: &str = "kda_head";
const SEQ_KERNEL: &str = "kda_head_seq";
const GEMM_KERNEL: &str = "kda_gemm";
const GEMV_THREADS: usize = 512;
const GEMM_TILE: usize = 32;
const GEMM_THREADS: usize = 128;
/// Rows one GEMV threadgroup covers (16 simdgroups × 2 rows).
const GEMV_ROWS_PER_GROUP: usize = 32;

/// Largest head dimension (one thread per channel, ≤ 256 threads).
pub const KDA_DECODE_MAX_HEAD_DIM: usize = 256;
/// Largest short-conv kernel.
pub const KDA_DECODE_MAX_CONV: usize = 8;

#[repr(C)]
#[derive(Clone, Copy)]
struct GemvParams {
    rows: u32,
    cols: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmParams {
    m: u32,
    n: u32,
    k: u32,
    lda: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SeqParams {
    tokens: u32,
    z_stride: u32,
}

/// Mirrors `KdaParams` in the MSL source.
#[repr(C)]
#[derive(Clone, Copy)]
struct HeadParams {
    n_heads: u32,
    head_dim: u32,
    proj: u32,
    conv_kernel: u32,
    gate_bound: f32,
    alpha_eps: f32,
    rms_eps: f32,
    q_scale: f32,
}

/// One KDA layer's geometry and constants (the substrate `KdaConfig` plus
/// the seat's `linear_lower_bound`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KdaDecodeShape {
    pub hidden: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    /// The forget gate's lower bound (glm5: −5.0).
    pub gate_bound: f32,
    pub alpha_eps: f32,
    pub rms_eps: f32,
}

impl KdaDecodeShape {
    pub fn validate(&self) -> Result<(), String> {
        if [self.hidden, self.n_heads, self.head_dim, self.conv_kernel].contains(&0) {
            return Err(format!("degenerate KDA shape {self:?}"));
        }
        if self.head_dim > KDA_DECODE_MAX_HEAD_DIM {
            return Err(format!("head_dim {} exceeds {KDA_DECODE_MAX_HEAD_DIM}", self.head_dim));
        }
        if self.conv_kernel > KDA_DECODE_MAX_CONV {
            return Err(format!("conv_kernel {} exceeds {KDA_DECODE_MAX_CONV}", self.conv_kernel));
        }
        let finite = [self.gate_bound, self.alpha_eps, self.rms_eps]
            .iter()
            .all(|value| value.is_finite());
        if !finite || self.rms_eps < 0.0 || self.alpha_eps < 0.0 {
            return Err(format!("non-finite or negative constants in {self:?}"));
        }
        let fits = self
            .input_rows()
            .checked_mul(self.hidden)
            .is_some_and(|elements| u32::try_from(elements).is_ok())
            && self
                .n_heads
                .checked_mul(self.head_dim * self.head_dim)
                .is_some_and(|elements| u32::try_from(elements).is_ok());
        if !fits {
            return Err(format!("KDA shape {self:?} overflows u32 element offsets"));
        }
        Ok(())
    }

    fn proj(&self) -> usize {
        self.n_heads * self.head_dim
    }

    /// Rows of the concatenated input projection [q; k; v; g_out; β; f_a].
    fn input_rows(&self) -> usize {
        4 * self.proj() + self.n_heads + self.head_dim
    }

    fn head_threads(&self) -> usize {
        self.head_dim.div_ceil(32) * 32
    }

    /// Bytes streamed per token: every weight once, the state read twice and
    /// written once (the bar counts weights + 2 × state).
    pub fn weight_bytes(&self) -> usize {
        let (d, p, dk) = (self.hidden, self.proj(), self.head_dim);
        4 * (self.input_rows() * d + p * dk + d * p + 3 * p * self.conv_kernel + p + self.n_heads + dk)
    }

    pub fn state_bytes(&self) -> usize {
        4 * self.n_heads * self.head_dim * self.head_dim
    }
}

/// Host weights, row-major f32, in the substrate `KdaWeights` layout.
#[derive(Debug, Clone, Copy)]
pub struct KdaDecodeWeights<'a> {
    /// `[proj][hidden]` each.
    pub q_proj: &'a [f32],
    pub k_proj: &'a [f32],
    pub v_proj: &'a [f32],
    /// `[proj][conv_kernel]` each (tap k weights the sample k steps ago).
    pub q_conv: &'a [f32],
    pub k_conv: &'a [f32],
    pub v_conv: &'a [f32],
    /// `[n_heads]`.
    pub a_log: &'a [f32],
    /// `[head_dim][hidden]`.
    pub f_a_proj: &'a [f32],
    /// `[proj][head_dim]`.
    pub f_b_proj: &'a [f32],
    /// `[proj]`.
    pub dt_bias: &'a [f32],
    /// `[n_heads][hidden]` (β pre-sigmoid).
    pub beta_proj: &'a [f32],
    /// `[proj][hidden]` (the composed output gate).
    pub g_proj: &'a [f32],
    /// `[head_dim]`.
    pub o_norm: &'a [f32],
    /// `[hidden][proj]`.
    pub o_proj: &'a [f32],
}

/// One KDA layer on the device: weights, one sequence's state, and the
/// per-token scratch.
pub struct MetalKdaLayer {
    shape: KdaDecodeShape,
    input_proj: Buffer,
    f_b: Buffer,
    o_proj: Buffer,
    conv_w: Buffer,
    a_log: Buffer,
    dt_bias: Buffer,
    o_norm: Buffer,
    state: Buffer,
    conv_hist: Buffer,
    z_in: Buffer,
    g_raw: Buffer,
    o_concat: Buffer,
}

impl MetalKdaLayer {
    pub fn shape(&self) -> &KdaDecodeShape {
        &self.shape
    }
}

/// Per-chunk scratch for [`MetalKdaDecode::encode_prefill`], sized for up to
/// `max_tokens` tokens; reusable across layers of the same shape.
pub struct KdaPrefillBuffers {
    shape: KdaDecodeShape,
    max_tokens: usize,
    z_in: Buffer,
    g_raw: Buffer,
    o_concat: Buffer,
}

impl KdaPrefillBuffers {
    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }
}

impl std::fmt::Debug for KdaPrefillBuffers {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("KdaPrefillBuffers")
            .field("shape", &self.shape)
            .field("max_tokens", &self.max_tokens)
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for MetalKdaLayer {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MetalKdaLayer")
            .field("shape", &self.shape)
            .finish_non_exhaustive()
    }
}

pub struct MetalKdaDecode {
    device: Device,
    queue: CommandQueue,
    gemv: ComputePipelineState,
    head: ComputePipelineState,
    head_seq: ComputePipelineState,
    gemm: ComputePipelineState,
}

// SAFETY: Metal device, queue and pipeline-state objects are thread-safe;
// this type holds no interior mutability of its own.
unsafe impl Send for MetalKdaDecode {}
unsafe impl Sync for MetalKdaDecode {}

impl MetalKdaDecode {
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
            .map_err(|error| format!("KDA decode MSL compilation failed: {error}"))?;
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
        let gemv = pipeline(GEMV_KERNEL, GEMV_THREADS)?;
        let head = pipeline(HEAD_KERNEL, KDA_DECODE_MAX_HEAD_DIM)?;
        let head_seq = pipeline(SEQ_KERNEL, KDA_DECODE_MAX_HEAD_DIM)?;
        let gemm = pipeline(GEMM_KERNEL, GEMM_THREADS)?;
        let queue = device.new_command_queue();
        Ok(Self {
            device,
            queue,
            gemv,
            head,
            head_seq,
            gemm,
        })
    }

    /// Validate and upload one layer's weights; the state starts zeroed.
    pub fn upload_layer(
        &self,
        shape: &KdaDecodeShape,
        weights: &KdaDecodeWeights<'_>,
    ) -> Result<MetalKdaLayer, String> {
        shape.validate()?;
        let (d, p, dk, ks, h) = (
            shape.hidden,
            shape.proj(),
            shape.head_dim,
            shape.conv_kernel,
            shape.n_heads,
        );
        let expected = [
            ("q_proj", weights.q_proj.len(), p * d),
            ("k_proj", weights.k_proj.len(), p * d),
            ("v_proj", weights.v_proj.len(), p * d),
            ("q_conv", weights.q_conv.len(), p * ks),
            ("k_conv", weights.k_conv.len(), p * ks),
            ("v_conv", weights.v_conv.len(), p * ks),
            ("a_log", weights.a_log.len(), h),
            ("f_a_proj", weights.f_a_proj.len(), dk * d),
            ("f_b_proj", weights.f_b_proj.len(), p * dk),
            ("dt_bias", weights.dt_bias.len(), p),
            ("beta_proj", weights.beta_proj.len(), h * d),
            ("g_proj", weights.g_proj.len(), p * d),
            ("o_norm", weights.o_norm.len(), dk),
            ("o_proj", weights.o_proj.len(), d * p),
        ];
        for (name, actual, needed) in expected {
            if actual != needed {
                return Err(format!("{name} has {actual} elements, shape {shape:?} needs {needed}"));
            }
        }
        let input_proj = self.concat(&[
            weights.q_proj,
            weights.k_proj,
            weights.v_proj,
            weights.g_proj,
            weights.beta_proj,
            weights.f_a_proj,
        ]);
        let conv_w = self.concat(&[weights.q_conv, weights.k_conv, weights.v_conv]);
        let float = std::mem::size_of::<f32>();
        let layer = MetalKdaLayer {
            shape: *shape,
            input_proj,
            f_b: self.upload(weights.f_b_proj),
            o_proj: self.upload(weights.o_proj),
            conv_w,
            a_log: self.upload(weights.a_log),
            dt_bias: self.upload(weights.dt_bias),
            o_norm: self.upload(weights.o_norm),
            state: self.scratch(shape.state_bytes()),
            conv_hist: self.scratch(3 * p * (ks - 1) * float),
            z_in: self.scratch(shape.input_rows() * float),
            g_raw: self.scratch(p * float),
            o_concat: self.scratch(p * float),
        };
        Self::reset(&layer);
        Ok(layer)
    }

    /// Zero the layer's state and conv histories (a new sequence). Call only
    /// while no command buffer using the layer is in flight.
    pub fn reset(layer: &MetalKdaLayer) {
        for buffer in [&layer.state, &layer.conv_hist] {
            // SAFETY: shared-storage buffer of `length` bytes, not in use by
            // the GPU per this method's contract.
            unsafe {
                std::ptr::write_bytes(buffer.contents() as *mut u8, 0, buffer.length() as usize);
            }
        }
    }

    /// Record one token's four passes: `h` (`[hidden]` f32) → `out`
    /// (`[hidden]` f32). Advances the layer's state; tokens of one sequence
    /// must be encoded in order on a serial encoder or queue.
    pub fn encode(
        &self,
        encoder: &ComputeCommandEncoderRef,
        layer: &MetalKdaLayer,
        h: &BufferRef,
        out: &BufferRef,
    ) -> Result<(), String> {
        let shape = layer.shape;
        let (d, p, dk) = (shape.hidden, shape.proj(), shape.head_dim);
        let hidden_bytes = (d * std::mem::size_of::<f32>()) as u64;
        for (name, buffer) in [("h", h), ("out", out)] {
            if buffer.length() < hidden_bytes {
                return Err(format!(
                    "{name} buffer holds {} bytes, hidden {d} needs {hidden_bytes}",
                    buffer.length()
                ));
            }
        }
        let f_a_offset = ((4 * p + shape.n_heads) * std::mem::size_of::<f32>()) as u64;
        self.encode_gemv(encoder, (h, 0), &layer.input_proj, &layer.z_in, shape.input_rows(), d);
        self.encode_gemv(encoder, (&layer.z_in, f_a_offset), &layer.f_b, &layer.g_raw, p, dk);

        encoder.set_compute_pipeline_state(&self.head);
        Self::bind_head(encoder, layer, &layer.z_in, &layer.g_raw, &layer.o_concat);
        encoder.dispatch_thread_groups(size(shape.n_heads), size(shape.head_threads()));

        self.encode_gemv(encoder, (&layer.o_concat, 0), &layer.o_proj, out, d, p);
        Ok(())
    }

    /// Scratch for chunks of up to `max_tokens` tokens of `shape`.
    pub fn prefill_buffers(
        &self,
        shape: &KdaDecodeShape,
        max_tokens: usize,
    ) -> Result<KdaPrefillBuffers, String> {
        shape.validate()?;
        if max_tokens == 0 {
            return Err("a prefill chunk needs at least one token".into());
        }
        let widest = shape.input_rows().max(shape.hidden);
        let fits = max_tokens
            .checked_mul(widest)
            .is_some_and(|elements| u32::try_from(elements).is_ok());
        if !fits {
            return Err(format!("{max_tokens} tokens of {shape:?} overflow u32 element offsets"));
        }
        let float = std::mem::size_of::<f32>();
        Ok(KdaPrefillBuffers {
            shape: *shape,
            max_tokens,
            z_in: self.scratch(max_tokens * shape.input_rows() * float),
            g_raw: self.scratch(max_tokens * shape.proj() * float),
            o_concat: self.scratch(max_tokens * shape.proj() * float),
        })
    }

    /// Record a `tokens`-token chunk: `h` (`[tokens][hidden]` f32) → `out`
    /// (`[tokens][hidden]` f32). Advances the layer's state exactly as
    /// `tokens` decode steps would; chunks and decode tokens of one sequence
    /// must be encoded in order.
    pub fn encode_prefill(
        &self,
        encoder: &ComputeCommandEncoderRef,
        layer: &MetalKdaLayer,
        buffers: &KdaPrefillBuffers,
        h: &BufferRef,
        out: &BufferRef,
        tokens: usize,
    ) -> Result<(), String> {
        let shape = layer.shape;
        if buffers.shape != shape {
            return Err(format!(
                "prefill buffers are for {:?}, the layer is {shape:?}",
                buffers.shape
            ));
        }
        if tokens == 0 || tokens > buffers.max_tokens {
            return Err(format!(
                "chunk of {tokens} tokens outside 1..={}",
                buffers.max_tokens
            ));
        }
        let (d, p, dk, rows) = (shape.hidden, shape.proj(), shape.head_dim, shape.input_rows());
        let chunk_bytes = (tokens * d * std::mem::size_of::<f32>()) as u64;
        for (name, buffer) in [("h", h), ("out", out)] {
            if buffer.length() < chunk_bytes {
                return Err(format!(
                    "{name} buffer holds {} bytes, {tokens} × {d} needs {chunk_bytes}",
                    buffer.length()
                ));
            }
        }
        let f_a_offset = ((4 * p + shape.n_heads) * std::mem::size_of::<f32>()) as u64;
        self.encode_gemm(encoder, (h, 0), d, &layer.input_proj, &buffers.z_in, (tokens, rows, d));
        self.encode_gemm(encoder, (&buffers.z_in, f_a_offset), rows, &layer.f_b, &buffers.g_raw, (tokens, p, dk));

        encoder.set_compute_pipeline_state(&self.head_seq);
        Self::bind_head(encoder, layer, &buffers.z_in, &buffers.g_raw, &buffers.o_concat);
        let seq = SeqParams {
            tokens: tokens as u32,
            z_stride: rows as u32,
        };
        encoder.set_bytes(
            10,
            std::mem::size_of::<SeqParams>() as u64,
            &seq as *const SeqParams as *const _,
        );
        encoder.dispatch_thread_groups(size(shape.n_heads), size(shape.head_threads()));

        self.encode_gemm(encoder, (&buffers.o_concat, 0), p, &layer.o_proj, out, (tokens, d, p));
        Ok(())
    }

    /// Run one chunk and wait: `h` (`[tokens][hidden]`) → the layer outputs.
    pub fn forward_chunk(&self, layer: &MetalKdaLayer, h: &[f32]) -> Result<Vec<f32>, String> {
        let d = layer.shape.hidden;
        if h.is_empty() || !h.len().is_multiple_of(d) {
            return Err(format!("chunk has {} elements, not a positive multiple of hidden {d}", h.len()));
        }
        if h.iter().any(|value| !value.is_finite()) {
            return Err("non-finite hidden state".into());
        }
        let tokens = h.len() / d;
        let buffers = self.prefill_buffers(&layer.shape, tokens)?;
        let h_buffer = self.upload(h);
        let out = self.scratch(std::mem::size_of_val(h));
        self.run(|encoder| self.encode_prefill(encoder, layer, &buffers, &h_buffer, &out, tokens))?;
        // SAFETY: shared-storage buffer of `h.len()` f32, written by the
        // completed command buffer.
        Ok(unsafe { std::slice::from_raw_parts(out.contents() as *const f32, h.len()) }.to_vec())
    }

    /// Run one token and wait: `h` (`[hidden]`) → the layer output.
    pub fn forward_token(&self, layer: &MetalKdaLayer, h: &[f32]) -> Result<Vec<f32>, String> {
        let d = layer.shape.hidden;
        if h.len() != d {
            return Err(format!("hidden state has {} elements, the layer needs {d}", h.len()));
        }
        if h.iter().any(|value| !value.is_finite()) {
            return Err("non-finite hidden state".into());
        }
        let h_buffer = self.upload(h);
        let out = self.scratch(d * std::mem::size_of::<f32>());
        self.run(|encoder| self.encode(encoder, layer, &h_buffer, &out))?;
        // SAFETY: shared-storage buffer of `d` f32, written by the completed
        // command buffer.
        Ok(unsafe { std::slice::from_raw_parts(out.contents() as *const f32, d) }.to_vec())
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
            status => Err(format!("KDA command buffer ended {status:?}")),
        }
    }

    /// Bind everything the head kernels read except the per-call rows.
    fn bind_head(
        encoder: &ComputeCommandEncoderRef,
        layer: &MetalKdaLayer,
        z_in: &BufferRef,
        g_raw: &BufferRef,
        o_concat: &BufferRef,
    ) {
        let shape = layer.shape;
        let params = HeadParams {
            n_heads: shape.n_heads as u32,
            head_dim: shape.head_dim as u32,
            proj: shape.proj() as u32,
            conv_kernel: shape.conv_kernel as u32,
            gate_bound: shape.gate_bound,
            alpha_eps: shape.alpha_eps,
            rms_eps: shape.rms_eps,
            q_scale: 1.0 / (shape.head_dim as f32).sqrt(),
        };
        for (slot, buffer) in [
            (0u64, z_in),
            (1, g_raw),
            (2, &layer.conv_w),
            (3, &layer.conv_hist),
            (4, &layer.a_log),
            (5, &layer.dt_bias),
            (6, &layer.o_norm),
            (7, &layer.state),
            (9, o_concat),
        ] {
            encoder.set_buffer(slot, Some(buffer), 0);
        }
        encoder.set_bytes(
            8,
            std::mem::size_of::<HeadParams>() as u64,
            &params as *const HeadParams as *const _,
        );
    }

    /// `c[m][n] = a[m][k] · w[n][k]ᵀ` with `a` rows `lda` floats apart.
    fn encode_gemm(
        &self,
        encoder: &ComputeCommandEncoderRef,
        a: (&BufferRef, u64),
        lda: usize,
        w: &BufferRef,
        c: &BufferRef,
        (m, n, k): (usize, usize, usize),
    ) {
        // `prefill_buffers` and `validate` bound every extent below u32.
        let params = GemmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            lda: lda as u32,
        };
        encoder.set_compute_pipeline_state(&self.gemm);
        encoder.set_buffer(0, Some(a.0), a.1);
        encoder.set_buffer(1, Some(w), 0);
        encoder.set_buffer(2, Some(c), 0);
        encoder.set_bytes(
            3,
            std::mem::size_of::<GemmParams>() as u64,
            &params as *const GemmParams as *const _,
        );
        encoder.dispatch_thread_groups(
            MTLSize {
                width: n.div_ceil(GEMM_TILE) as u64,
                height: m.div_ceil(GEMM_TILE) as u64,
                depth: 1,
            },
            size(GEMM_THREADS),
        );
    }

    fn encode_gemv(
        &self,
        encoder: &ComputeCommandEncoderRef,
        x: (&BufferRef, u64),
        w: &BufferRef,
        out: &BufferRef,
        rows: usize,
        cols: usize,
    ) {
        // `validate` bounds every row and column count below u32.
        let params = GemvParams {
            rows: rows as u32,
            cols: cols as u32,
        };
        encoder.set_compute_pipeline_state(&self.gemv);
        encoder.set_buffer(0, Some(x.0), x.1);
        encoder.set_buffer(1, Some(w), 0);
        encoder.set_buffer(2, Some(out), 0);
        encoder.set_bytes(
            3,
            std::mem::size_of::<GemvParams>() as u64,
            &params as *const GemvParams as *const _,
        );
        encoder.dispatch_thread_groups(size(rows.div_ceil(GEMV_ROWS_PER_GROUP)), size(GEMV_THREADS));
    }

    fn concat(&self, parts: &[&[f32]]) -> Buffer {
        let total: usize = parts.iter().map(|part| part.len()).sum();
        let buffer = self.scratch(total * std::mem::size_of::<f32>());
        let mut cursor = buffer.contents() as *mut f32;
        for part in parts {
            // SAFETY: the buffer holds `total` f32 and the parts sum to it.
            unsafe {
                std::ptr::copy_nonoverlapping(part.as_ptr(), cursor, part.len());
                cursor = cursor.add(part.len());
            }
        }
        buffer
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

fn size(width: usize) -> MTLSize {
    MTLSize {
        width: width as u64,
        height: 1,
        depth: 1,
    }
}
