//! Issue 1375 T3 — the muse_glimmer (Loyal Puli) decode forward on Metal: the
//! twin of [`puli_forward_cuda`](crate) pass for pass (the kernels say what
//! each pass does).
//!
//! One token is one command buffer. The passes are data-independent, so the
//! next token's buffer is encoded while the GPU still works on this one: a
//! step only writes its inputs and commits. Matrices that share a pass are
//! separate dispatches on a concurrent encoder, with a barrier per pass.

use std::ops::Range;

use metal::{
    Buffer, CommandBuffer, CommandQueue, ComputeCommandEncoderRef, ComputePipelineState, Device,
    Library, MTLCommandBufferStatus, MTLDispatchType, MTLResourceOptions, MTLSize, ResourceRef,
};
use riir_infer_core::transformer::muse_glimmer::{
    MuseGlimmerParams, MuseGlimmerTransformerWeights, PULI_HADAMARD_N, PuliAux, QuantMat,
};

use crate::puli_forward_host::{
    Embedding, FFN_DOWN, FFN_GATE, LAYER_SLOTS, Model, POST_NORM_EPS, PuliForward, WIDTH, WO,
    layer_matrices,
};
use crate::puli_q4_1_host::repack_q4_1_blocks;
use crate::puli_t1_host::{
    PULI_T1_BLOCK_SIZE, PuliT1ActBlock, PuliT1Record, repack_puli_t1_blocks,
};
use crate::puli_t1_metal::{
    CHUNK_BLOCKS, MSL_SOURCE, PuliT1GemmMetalError, Shape, compile, group_width, pipeline,
};

/// The forward MSL with `@B@` unbaked: the decode library compiles the B=1
/// spelling (its pipelines never dispatch the batched kernels), and the
/// prefill's weight-read pipelines compile per chunk size (8/32/128) on
/// first use — the register accumulators' count is the occupancy story the
/// probe priced (bench 1395).
const FORWARD_MSL: &str = include_str!("puli_forward_metal.metal");

/// The chunk sizes the batched prefill decomposes a prompt into; anything
/// smaller than the last one — and any chunk past a cache capacity — runs
/// as decode steps.
const CHUNK_BS: [usize; 3] = [128, 32, 8];
/// The batched buffers' position dimension (the largest chunk).
const B_MAX: usize = CHUNK_BS[0];

type Result<T> = std::result::Result<T, PuliT1GemmMetalError>;

/// The kernels' `Q41Record`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Q41Record {
    scale_offset: u32,
    nibbles: [u32; 4],
}

/// The kernels' `Enter`.
#[repr(C)]
struct Enter {
    post_eps: f32,
    eps: f32,
    h0: f32,
    n: u32,
    store: u32,
}

/// The kernels' `Attention`.
#[repr(C)]
struct Attention {
    heads: u32,
    kv_heads: u32,
    capacity: u32,
    rope: u32,
    eps: f32,
    h0: f32,
}

/// The kernels' `Logits`.
#[repr(C)]
struct Logits {
    scale: f32,
    cap: f32,
}

// ---- the batched prefill (i1379 T1): the batched kernels' argument blocks ----

/// The kernels' `ShapeB` — a matrix shape plus the chunk's position count.
#[repr(C)]
#[derive(Clone, Copy)]
struct ShapeB {
    rows: u32,
    nblk: u32,
    b_count: u32,
}

/// The kernels' `EnterB`.
#[repr(C)]
struct EnterB {
    post_eps: f32,
    eps: f32,
    h0: f32,
    n: u32,
    store: u32,
}

/// The kernels' `KVArgs`.
#[repr(C)]
struct KVArgs {
    capacity: u32,
    stride: u32,
    eps: f32,
    rope: u32,
}

/// The kernels' `AttentionB`. `heads_cap_stride` is the per-position scores
/// stride (one region per position of heads × capacity floats).
#[repr(C)]
struct AttentionB {
    heads: u32,
    kv_heads: u32,
    capacity: u32,
    rope: u32,
    eps: f32,
    h0: f32,
    heads_cap_stride: u32,
}

/// One matrix with its aux vectors.
struct Matrix {
    records: Buffer,
    ternary: bool,
    sign: Buffer,
    /// All ones where the file has none.
    ref_aux: Buffer,
}

struct Layer {
    matrices: Vec<Matrix>,
    attn_norm: Buffer,
    attn_post_norm: Buffer,
    ffn_norm: Buffer,
    ffn_post_norm: Buffer,
    q_norm: Buffer,
    k_norm: Buffer,
    cache_k: Buffer,
    cache_v: Buffer,
    /// Cache slots: the sliding window, or every position.
    capacity: usize,
    rope: bool,
}

/// The buffers one matrix slot works in, shared by all layers.
struct Work {
    shape: Shape,
    act: Buffer,
    partial: Buffer,
}

struct Pipelines {
    ternary: ComputePipelineState,
    q4_1: ComputePipelineState,
    enter: ComputePipelineState,
    attention: ComputePipelineState,
    glu: ComputePipelineState,
    exit_sums: ComputePipelineState,
    logits: ComputePipelineState,
    argmax: ComputePipelineState,
}

/// A loaded model with its K/V cache.
pub struct PuliForwardMetal {
    queue: CommandQueue,
    device: Device,
    pipelines: Pipelines,
    params: MuseGlimmerParams,
    max_positions: usize,
    layers: Vec<Layer>,
    head: Matrix,
    output_norm: Buffer,
    work: Vec<Work>,
    /// The residual stream; every enter pass reads one and writes the other.
    x: [Buffer; 2],
    /// Stands in for the first block's missing predecessor output.
    no_y: Buffer,
    y: Buffer,
    sums: Buffer,
    scores: Buffer,
    rope: Buffer,
    pos: Buffer,
    best: Buffer,
    logits: Buffer,
    token: Buffer,
    embedding: Embedding,
    h0: f32,
    /// The next token's command buffer, encoded ahead.
    ready: Option<CommandBuffer>,
    /// The batched-prefill half (i1379 T1), armed at the first `prefill`.
    /// The decode path never touches it.
    pre: Option<PrefillState>,
    next_pos: usize,
}

/// The batched-prefill buffers and pipelines, armed lazily so the decode-only
/// construction cost is unchanged. The partial/q4_1 pipelines compile per
/// chunk size on first use.
struct PrefillState {
    /// Per slot: the b-major act blocks (B_MAX × nblk) and the chunk partials
    /// ((c·rows + row)·B + b).
    act: Vec<Buffer>,
    partial: Vec<Buffer>,
    /// The residual stream, b-major; ping-pong across blocks like decode.
    x: [Buffer; 2],
    /// The last block's output, b-major.
    y: Buffer,
    /// Zeros stand in for layer 0's missing predecessor output.
    no_y: Buffer,
    /// The exit sums, b-major (4n/WIDTH floats per position).
    sums: Buffer,
    /// Per-position scores (B_MAX × heads × max_positions floats).
    scores: Buffer,
    /// Per-position RoPE rows (B_MAX × WIDTH) and positions (B_MAX).
    rope: Buffer,
    pos: Buffer,
    enter: ComputePipelineState,
    kv: ComputePipelineState,
    attention: ComputePipelineState,
    glu: ComputePipelineState,
    exit_sums: ComputePipelineState,
    /// Per chunk size (CHUNK_BS order): the weight-read pipelines whose
    /// register accumulators bake B.
    partial_pipes: [Option<ComputePipelineState>; CHUNK_BS.len()],
    q4_1_pipes: [Option<ComputePipelineState>; CHUNK_BS.len()],
    /// Keeps the compiled variant libraries alive.
    libraries: Vec<Library>,
    /// The smallest cache capacity (an SWA window); no chunk may exceed it,
    /// or two chunk positions would race on one cache slot.
    min_capacity: usize,
}

fn metal(what: impl std::fmt::Display) -> PuliT1GemmMetalError {
    PuliT1GemmMetalError::Metal(format!("puli forward: {what}"))
}

/// A shared-storage buffer holding `data`.
fn upload<T: Copy>(device: &Device, data: &[T]) -> Buffer {
    device.new_buffer_with_data(
        data.as_ptr().cast(),
        size_of_val(data).max(4) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

/// A zeroed shared-storage buffer.
fn zeros(device: &Device, bytes: usize) -> Buffer {
    let buffer = device.new_buffer(bytes as u64, MTLResourceOptions::StorageModeShared);
    // SAFETY: the buffer is `bytes` long and nothing else uses it yet.
    unsafe { std::ptr::write_bytes(buffer.contents().cast::<u8>(), 0, bytes) };
    buffer
}

fn upload_matrix(
    device: &Device,
    (mat, aux): (&QuantMat, &PuliAux),
    (rows, k): (usize, usize),
) -> Result<Matrix> {
    let nblk = k / PULI_T1_BLOCK_SIZE;
    let records = match mat {
        QuantMat::PuliT1 { blocks, .. } => {
            let soa = repack_puli_t1_blocks(bytemuck::cast_slice(blocks), rows, nblk)
                .map_err(|e| metal(format!("{e:?}")))?;
            let records: Vec<PuliT1Record> = (0..rows * nblk).map(|bm| soa.record(bm)).collect();
            upload(device, &records)
        }
        QuantMat::Q41 { blocks, .. } => {
            let soa = repack_q4_1_blocks(bytemuck::cast_slice(blocks), rows, nblk)
                .ok_or_else(|| metal("q4_1 block count"))?;
            let records: Vec<Q41Record> = soa
                .scale_offset
                .iter()
                .zip(&soa.nibbles)
                .map(|(&scale_offset, &nibbles)| Q41Record {
                    scale_offset,
                    nibbles,
                })
                .collect();
            upload(device, &records)
        }
        _ => return Err(metal("weight type")),
    };
    Ok(Matrix {
        records,
        ternary: matches!(mat, QuantMat::PuliT1 { .. }),
        sign: upload(device, &aux.d),
        ref_aux: match aux.ref_.is_empty() {
            true => upload(device, &vec![1f32; rows]),
            false => upload(device, &aux.ref_),
        },
    })
}

/// Bind `buffers` from index 0.
fn bind(enc: &ComputeCommandEncoderRef, buffers: &[&Buffer]) {
    for (i, buffer) in buffers.iter().enumerate() {
        enc.set_buffer(i as u64, Some(buffer), 0);
    }
}

fn bind_bytes<T>(enc: &ComputeCommandEncoderRef, index: u64, value: &T) {
    enc.set_bytes(index, size_of::<T>() as u64, (&raw const *value).cast());
}

/// Dispatch `groups` threadgroups of `width`, with this much threadgroup
/// memory (floats per index).
fn dispatch(enc: &ComputeCommandEncoderRef, groups: usize, width: usize, memory: &[usize]) {
    for (i, floats) in memory.iter().enumerate() {
        enc.set_threadgroup_memory_length(i as u64, (floats * 4) as u64);
    }
    enc.dispatch_thread_groups(
        MTLSize::new(groups as u64, 1, 1),
        MTLSize::new(width as u64, 1, 1),
    );
}

/// The batched kernels' launcher: `groups_x × b` threadgroups of `width`.
fn dispatch_b(
    enc: &ComputeCommandEncoderRef,
    groups_x: usize,
    b: usize,
    width: usize,
    memory: &[usize],
) {
    for (i, floats) in memory.iter().enumerate() {
        enc.set_threadgroup_memory_length(i as u64, (floats * 4) as u64);
    }
    enc.dispatch_thread_groups(
        MTLSize::new(groups_x as u64, b as u64, 1),
        MTLSize::new(width as u64, 1, 1),
    );
}

/// Later dispatches see what earlier ones wrote to `written`.
fn barrier(enc: &ComputeCommandEncoderRef, written: &[&Buffer]) {
    let resources: Vec<&ResourceRef> = written.iter().map(|b| &****b).collect();
    enc.memory_barrier_with_resources(&resources);
}

/// Copy `data` into the front of `buffer`.
fn write<T: Copy>(buffer: &Buffer, data: &[T]) {
    assert!(size_of_val(data) as u64 <= buffer.length());
    // SAFETY: it fits, and callers hold `&mut self` with no GPU work in
    // flight (a step waits for its own command buffer).
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), buffer.contents().cast::<T>(), data.len());
    }
}

fn read<T: Copy>(buffer: &Buffer, len: usize) -> Vec<T> {
    assert!((len * size_of::<T>()) as u64 <= buffer.length());
    // SAFETY: in bounds, plain data, and no GPU work is in flight.
    unsafe { std::slice::from_raw_parts(buffer.contents().cast::<T>(), len).to_vec() }
}

/// Copy `data` into `buffer` at element offset `at`.
fn write_at<T: Copy>(buffer: &Buffer, at: usize, data: &[T]) {
    assert!(((at + data.len()) * size_of::<T>()) as u64 <= buffer.length());
    // SAFETY: in bounds, plain data, and no GPU work is in flight.
    unsafe {
        std::ptr::copy_nonoverlapping(
            data.as_ptr(),
            buffer.contents().cast::<T>().add(at),
            data.len(),
        );
    }
}

impl PuliForwardMetal {
    /// Upload `weights`. `max_positions` bounds the full-attention layers'
    /// caches (and so the sequence length).
    pub fn new(
        params: &MuseGlimmerParams,
        weights: &MuseGlimmerTransformerWeights,
        max_positions: usize,
    ) -> Result<Self> {
        let Model {
            shapes,
            h0,
            head,
            embedding,
        } = Model::check(params, weights, max_positions).map_err(metal)?;
        let (n, kv_dim) = (params.n_embd, params.kv_dim());

        let device = Device::system_default().ok_or_else(|| metal("no Metal device"))?;
        // The decode library compiles the B=1 spelling of the batched kernels
        // (it never dispatches them); the prefill variants compile lazily.
        let source = format!("{MSL_SOURCE}{}", FORWARD_MSL.replace("@B@", "1"));
        let library = compile(&device, &source, CHUNK_BLOCKS)?;
        let load = |name: &str| pipeline(&device, &library, name);
        let pipelines = Pipelines {
            ternary: load("puli_t1_gemv_partial")?,
            q4_1: load("puli_q4_1_partial")?,
            enter: load("puli_enter")?,
            attention: load("puli_attention")?,
            glu: load("puli_glu")?,
            exit_sums: load("puli_exit_sums")?,
            logits: load("puli_logits")?,
            argmax: load("puli_argmax")?,
        };
        for (p, width) in [
            (&pipelines.enter, WIDTH),
            (&pipelines.attention, PULI_HADAMARD_N),
            (&pipelines.glu, WIDTH),
            (&pipelines.exit_sums, WIDTH),
            (&pipelines.logits, WIDTH),
        ] {
            // The group reductions are written for 32-wide simdgroups.
            if p.thread_execution_width() != 32
                || p.max_total_threads_per_threadgroup() < width as u64
            {
                return Err(metal("this GPU's threadgroups do not fit the kernels"));
            }
        }

        let float = size_of::<f32>();
        let work = shapes
            .iter()
            .map(|&(rows, k)| {
                let nblk = k / PULI_T1_BLOCK_SIZE;
                Work {
                    shape: Shape {
                        rows: rows as u32,
                        nblk: nblk as u32,
                        has_ref: 1,
                    },
                    act: zeros(&device, nblk * size_of::<PuliT1ActBlock>()),
                    partial: zeros(&device, rows * nblk.div_ceil(CHUNK_BLOCKS) * float),
                }
            })
            .collect();
        let layers = weights
            .layers
            .iter()
            .map(|layer| {
                let capacity = match layer.is_swa {
                    true => params.sliding_window.min(max_positions),
                    false => max_positions,
                };
                let up = |v: &Vec<f32>| upload(&device, v);
                Ok(Layer {
                    matrices: layer_matrices(layer)
                        .into_iter()
                        .zip(shapes)
                        .map(|(matrix, shape)| upload_matrix(&device, matrix, shape))
                        .collect::<Result<_>>()?,
                    attn_norm: up(&layer.attn_norm),
                    attn_post_norm: up(&layer.attn_post_norm),
                    ffn_norm: up(&layer.ffn_norm),
                    ffn_post_norm: up(&layer.ffn_post_norm),
                    q_norm: up(&layer.attn_q_norm),
                    k_norm: up(&layer.attn_k_norm),
                    cache_k: zeros(&device, capacity * kv_dim * size_of::<u16>()),
                    cache_v: zeros(&device, capacity * kv_dim * size_of::<u16>()),
                    capacity,
                    rope: layer.is_swa,
                })
            })
            .collect::<Result<_>>()?;

        let floats = |len: usize| zeros(&device, len * float);
        let mut this = Self {
            device: device.clone(),
            queue: device.new_command_queue(),
            pipelines,
            params: params.clone(),
            max_positions,
            layers,
            head: upload_matrix(&device, head, shapes[LAYER_SLOTS])?,
            output_norm: upload(&device, &weights.output_norm),
            work,
            x: [floats(n), floats(n)],
            no_y: floats(n),
            y: floats(n),
            sums: floats(4 * n / WIDTH),
            scores: floats(params.n_head * max_positions),
            rope: floats(WIDTH),
            pos: floats(1),
            best: floats(2 * params.vocab_size.div_ceil(WIDTH)),
            logits: floats(params.vocab_size),
            token: floats(1),
            embedding,
            h0,
            ready: None,
            pre: None,
            next_pos: 0,
        };
        this.ready = Some(this.encode_token());
        Ok(this)
    }

    /// Encode every pass of one token.
    fn encode_token(&self) -> CommandBuffer {
        metal::objc::rc::autoreleasepool(|| {
            let cmd = self.queue.new_command_buffer().to_owned();
            let enc = cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent);
            // The block the next enter pass closes: its output and post norm.
            let mut last = [&self.no_y, &self.layers[0].attn_post_norm];
            let [now, mid] = &self.x;
            for layer in &self.layers {
                self.enter(enc, layer, 0..WO, last, [now, mid], &layer.attn_norm);
                self.reads(enc, layer, 0..WO);
                self.attention(enc, layer);
                last = [&self.y, &layer.attn_post_norm];
                self.exit(enc, layer, WO, mid, last[1]);

                let ffn = FFN_GATE..FFN_DOWN;
                self.enter(enc, layer, ffn.clone(), last, [mid, now], &layer.ffn_norm);
                self.reads(enc, layer, ffn);
                self.glu(enc, layer);
                last = [&self.y, &layer.ffn_post_norm];
                self.exit(enc, layer, FFN_DOWN, now, last[1]);
            }
            let norm = &self.output_norm;
            self.enter_one(enc, &self.head, LAYER_SLOTS, last, [now, mid], norm, true);
            barrier(enc, &[&self.work[LAYER_SLOTS].act]);
            self.read(enc, &self.head, LAYER_SLOTS);
            barrier(enc, &[&self.work[LAYER_SLOTS].partial]);
            self.sample(enc);
            enc.end_encoding();
            cmd
        })
    }

    /// Close the block that produced `last` (output, post-norm gamma) onto the
    /// residual stream `x[0]`, giving `x[1]`, and prepare the inputs of the
    /// matrices in `span` from it under the norm `gamma`.
    fn enter(
        &self,
        enc: &ComputeCommandEncoderRef,
        layer: &Layer,
        span: Range<usize>,
        last: [&Buffer; 2],
        x: [&Buffer; 2],
        gamma: &Buffer,
    ) {
        for slot in span.clone() {
            let store = slot == span.start;
            self.enter_one(enc, &layer.matrices[slot], slot, last, x, gamma, store);
        }
        let mut written: Vec<&Buffer> = span.map(|slot| &self.work[slot].act).collect();
        written.push(x[1]);
        barrier(enc, &written);
    }

    #[allow(clippy::too_many_arguments)] // one kernel's bindings
    fn enter_one(
        &self,
        enc: &ComputeCommandEncoderRef,
        matrix: &Matrix,
        slot: usize,
        last: [&Buffer; 2],
        x: [&Buffer; 2],
        gamma: &Buffer,
        store: bool,
    ) {
        let n = self.params.n_embd;
        let act = &self.work[slot].act;
        enc.set_compute_pipeline_state(&self.pipelines.enter);
        bind(
            enc,
            &[
                x[0],
                last[0],
                last[1],
                &self.sums,
                gamma,
                &matrix.sign,
                act,
                x[1],
            ],
        );
        let args = Enter {
            post_eps: POST_NORM_EPS,
            eps: self.params.rms_eps,
            h0: self.h0,
            n: n as u32,
            store: u32::from(store),
        };
        bind_bytes(enc, 8, &args);
        dispatch(enc, n / PULI_HADAMARD_N, WIDTH, &[512, 128, 128]);
    }

    fn reads(&self, enc: &ComputeCommandEncoderRef, layer: &Layer, span: Range<usize>) {
        for slot in span.clone() {
            self.read(enc, &layer.matrices[slot], slot);
        }
        let written: Vec<&Buffer> = span.map(|slot| &self.work[slot].partial).collect();
        barrier(enc, &written);
    }

    /// One weight read: the slot's input to its chunk partials.
    fn read(&self, enc: &ComputeCommandEncoderRef, matrix: &Matrix, slot: usize) {
        let w = &self.work[slot];
        let pipeline = match matrix.ternary {
            true => &self.pipelines.ternary,
            false => &self.pipelines.q4_1,
        };
        enc.set_compute_pipeline_state(pipeline);
        bind(enc, &[&matrix.records, &w.act, &w.partial]);
        bind_bytes(enc, 3, &w.shape);
        let chunks = (w.shape.nblk as usize).div_ceil(CHUNK_BLOCKS) as u64;
        enc.dispatch_threads(
            MTLSize::new(u64::from(w.shape.rows), chunks, 1),
            MTLSize::new(group_width(pipeline), 1, 1),
        );
    }

    fn attention(&self, enc: &ComputeCommandEncoderRef, layer: &Layer) {
        let p = &self.params;
        let [q, k, v, gate, out] =
            [0, 1, 2, 3, WO].map(|slot| (&self.work[slot], &layer.matrices[slot]));
        enc.set_compute_pipeline_state(&self.pipelines.attention);
        for (i, (work, matrix)) in [q, k, v, gate].into_iter().enumerate() {
            enc.set_buffer(2 * i as u64, Some(&work.partial), 0);
            enc.set_buffer(2 * i as u64 + 1, Some(&matrix.ref_aux), 0);
        }
        bind_bytes(enc, 8, &q.0.shape);
        bind_bytes(enc, 9, &k.0.shape);
        let rest = [
            &layer.q_norm,
            &layer.k_norm,
            &self.rope,
            &self.pos,
            &layer.cache_k,
            &layer.cache_v,
            &self.scores,
            &out.1.sign,
            &out.0.act,
        ];
        for (i, buffer) in rest.into_iter().enumerate() {
            enc.set_buffer(10 + i as u64, Some(buffer), 0);
        }
        let args = Attention {
            heads: p.n_head as u32,
            kv_heads: p.n_kv_head as u32,
            capacity: layer.capacity as u32,
            rope: u32::from(layer.rope),
            eps: p.rms_eps,
            h0: self.h0,
        };
        bind_bytes(enc, 19, &args);
        let groups = p.q_dim() / PULI_HADAMARD_N;
        dispatch(enc, groups, PULI_HADAMARD_N, &[512, 128, 128, 16]);
        barrier(enc, &[&out.0.act]);
    }

    /// `ffn_down`'s input from the finished `ffn_gate` and `ffn_up` reads.
    fn glu(&self, enc: &ComputeCommandEncoderRef, layer: &Layer) {
        let (gate, up) = (&self.work[FFN_GATE], &self.work[FFN_GATE + 1]);
        enc.set_compute_pipeline_state(&self.pipelines.glu);
        bind(
            enc,
            &[
                &gate.partial,
                &layer.matrices[FFN_GATE].ref_aux,
                &up.partial,
                &layer.matrices[FFN_GATE + 1].ref_aux,
            ],
        );
        bind_bytes(enc, 4, &gate.shape);
        enc.set_buffer(5, Some(&layer.matrices[FFN_DOWN].sign), 0);
        enc.set_buffer(6, Some(&self.work[FFN_DOWN].act), 0);
        bind_bytes(enc, 7, &self.h0);
        let groups = self.params.n_ff / PULI_HADAMARD_N;
        dispatch(enc, groups, WIDTH, &[512, 128, 128]);
        barrier(enc, &[&self.work[FFN_DOWN].act]);
    }

    /// The last weight read of a block and the sums its closing needs.
    fn exit(
        &self,
        enc: &ComputeCommandEncoderRef,
        layer: &Layer,
        slot: usize,
        x: &Buffer,
        gamma: &Buffer,
    ) {
        self.reads(enc, layer, slot..slot + 1);
        let work = &self.work[slot];
        enc.set_compute_pipeline_state(&self.pipelines.exit_sums);
        bind(enc, &[&work.partial, &layer.matrices[slot].ref_aux]);
        bind_bytes(enc, 2, &work.shape);
        for (i, buffer) in [gamma, x, &self.y, &self.sums].into_iter().enumerate() {
            enc.set_buffer(3 + i as u64, Some(buffer), 0);
        }
        dispatch(enc, self.params.n_embd / WIDTH, WIDTH, &[16]);
        barrier(enc, &[&self.y, &self.sums]);
    }

    /// The head's logits and their first maximum.
    fn sample(&self, enc: &ComputeCommandEncoderRef) {
        let work = &self.work[LAYER_SLOTS];
        enc.set_compute_pipeline_state(&self.pipelines.logits);
        bind(enc, &[&work.partial, &self.head.ref_aux]);
        bind_bytes(enc, 2, &work.shape);
        enc.set_buffer(3, Some(&self.logits), 0);
        enc.set_buffer(4, Some(&self.best), 0);
        let args = Logits {
            scale: self.params.logit_scale,
            cap: self.params.softcap,
        };
        bind_bytes(enc, 5, &args);
        let groups = self.params.vocab_size.div_ceil(WIDTH);
        dispatch(enc, groups, WIDTH, &[4]);
        barrier(enc, &[&self.best]);
        enc.set_compute_pipeline_state(&self.pipelines.argmax);
        enc.set_buffer(0, Some(&self.best), 0);
        bind_bytes(enc, 1, &(groups as u32));
        enc.set_buffer(2, Some(&self.token), 0);
        dispatch(enc, 1, 1, &[]);
    }

    // ---- the batched prefill (i1379 T1). The state contract is the gate's:
    // after `prefill(tokens)` the caches and the position are exactly what
    // stepping those tokens would leave, so every chunk replays the decode
    // arithmetic per position — only the weight reads amortize. The head runs
    // nowhere: the seam is ingest-only, and the caller's later steps run the
    // untouched decode path.

    /// Arm the batched buffers and shared pipelines (first `prefill` only).
    fn ensure_prefill(&mut self) -> Result<()> {
        if self.pre.is_some() {
            return Ok(());
        }
        let n = self.params.n_embd;
        let mut min_capacity = self.max_positions;
        for layer in &self.layers {
            min_capacity = min_capacity.min(layer.capacity);
        }
        let float = size_of::<f32>();
        let act_bytes = size_of::<PuliT1ActBlock>();
        let mut act = Vec::with_capacity(self.work.len());
        let mut partial = Vec::with_capacity(self.work.len());
        for work in &self.work {
            let (rows, nblk) = (work.shape.rows as usize, work.shape.nblk as usize);
            act.push(zeros(&self.device, B_MAX * nblk * act_bytes));
            partial.push(zeros(
                &self.device,
                B_MAX * rows * nblk.div_ceil(CHUNK_BLOCKS) * float,
            ));
        }
        let b_floats = |len: usize| zeros(&self.device, B_MAX * len * float);
        let scores_len = B_MAX * self.params.n_head * self.max_positions * float;
        // The shared batched kernels compile once (they carry no @B@); the
        // library lives in the state beside its pipelines.
        let source = format!("{MSL_SOURCE}{}", FORWARD_MSL.replace("@B@", "1"));
        let lib = compile(&self.device, &source, CHUNK_BLOCKS)?;
        let pipe = |name: &str| pipeline(&self.device, &lib, name);
        let pre = PrefillState {
            act,
            partial,
            x: [b_floats(n), b_floats(n)],
            y: b_floats(n),
            no_y: b_floats(n),
            sums: b_floats(4 * n / WIDTH),
            scores: zeros(&self.device, scores_len),
            rope: b_floats(WIDTH),
            pos: zeros(&self.device, B_MAX * float),
            enter: pipe("puli_enter_b")?,
            kv: pipe("puli_kv_b")?,
            attention: pipe("puli_attention_b")?,
            glu: pipe("puli_glu_b")?,
            exit_sums: pipe("puli_exit_sums_b")?,
            partial_pipes: [None, None, None],
            q4_1_pipes: [None, None, None],
            libraries: vec![lib],
            min_capacity,
        };
        self.pre = Some(pre);
        Ok(())
    }

    /// The per-chunk-size weight-read pipelines, compiling the variant on
    /// first use. The chunk's b must equal the variant's B.
    fn read_pipes(&mut self, bi: usize) -> Result<()> {
        if self.pre.as_ref().unwrap().partial_pipes[bi].is_some() {
            return Ok(());
        }
        let b = CHUNK_BS[bi];
        let source = format!("{MSL_SOURCE}{}", FORWARD_MSL.replace("@B@", &b.to_string()));
        let lib = compile(&self.device, &source, CHUNK_BLOCKS)?;
        let ternary = pipeline(&self.device, &lib, "puli_partial_b")?;
        let q4_1 = pipeline(&self.device, &lib, "puli_q4_1_partial_b")?;
        let pre = self.pre.as_mut().unwrap();
        pre.libraries.push(lib);
        pre.partial_pipes[bi] = Some(ternary);
        pre.q4_1_pipes[bi] = Some(q4_1);
        Ok(())
    }

    /// One chunk of `b` positions through every layer. The state afterwards
    /// is what `b` decode steps would leave: the caches carry every chunk
    /// position's normed, rotated K/V half rows (the kv pass runs first, so
    /// the attention reads its whole window from the cache), and `next_pos`
    /// advances by `b`.
    fn run_chunk(&mut self, tokens: &[usize], b: usize) -> Result<()> {
        let bi = CHUNK_BS
            .iter()
            .position(|&c| c == b)
            .ok_or_else(|| metal("chunk size not staged"))?;
        self.read_pipes(bi)?;
        let n = self.params.n_embd;
        for (i, &token) in tokens.iter().enumerate() {
            self.embedding.load(token, self.h0, self.params.rms_eps);
            self.embedding.load_rope(self.next_pos + i);
            let pre = self.pre.as_ref().unwrap();
            write_at(&pre.x[0], i * n, &self.embedding.x);
            write_at(&pre.sums, i * (4 * n / WIDTH), &self.embedding.sums);
            write_at(&pre.rope, i * WIDTH, &self.embedding.rope);
        }
        let pos: Vec<u32> = (0..b).map(|i| (self.next_pos + i) as u32).collect();
        let pre = self.pre.as_ref().unwrap();
        write(&pre.pos, &pos);
        let cmd = self.encode_chunk(b, bi);
        cmd.commit();
        cmd.wait_until_completed();
        if cmd.status() != MTLCommandBufferStatus::Completed {
            return Err(metal(format!(
                "prefill command buffer ended {:?}",
                cmd.status()
            )));
        }
        self.next_pos += b;
        Ok(())
    }

    /// Every dispatch of one chunk: per layer, the attention block and the
    /// FFN block, all b-major — the decode pass order with a b index on the
    /// per-position buffers and a barrier per pass group.
    fn encode_chunk(&self, b: usize, bi: usize) -> CommandBuffer {
        let pre = self.pre.as_ref().unwrap();
        let ternary_pipe = pre.partial_pipes[bi].as_ref().expect("read pipes armed");
        let q4_1_pipe = pre.q4_1_pipes[bi].as_ref().expect("read pipes armed");
        let shape_b = |slot: usize| ShapeB {
            rows: self.work[slot].shape.rows,
            nblk: self.work[slot].shape.nblk,
            b_count: b as u32,
        };
        metal::objc::rc::autoreleasepool(|| {
            let cmd = self.queue.new_command_buffer().to_owned();
            let enc = cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent);
            let mut last = [&pre.no_y, &self.layers[0].attn_post_norm];
            let [now, mid] = &pre.x;
            for layer in &self.layers {
                // The attention block.
                for slot in 0..WO {
                    self.enter_b(
                        enc,
                        layer,
                        slot,
                        slot == 0,
                        last,
                        [now, mid],
                        &layer.attn_norm,
                        b,
                    );
                }
                let mut written: Vec<&Buffer> = (0..WO).map(|s| &pre.act[s]).collect();
                written.push(mid);
                barrier(enc, &written);
                for slot in 0..WO {
                    self.read_b(enc, layer, slot, shape_b(slot), ternary_pipe, q4_1_pipe);
                }
                let written: Vec<&Buffer> = (0..WO).map(|s| &pre.partial[s]).collect();
                barrier(enc, &written);
                self.kv_b(enc, layer, shape_b(1), b);
                barrier(enc, &[&layer.cache_k, &layer.cache_v]);
                self.attention_b(enc, layer, shape_b(0), b);
                barrier(enc, &[&pre.act[WO]]);
                self.read_b(enc, layer, WO, shape_b(WO), ternary_pipe, q4_1_pipe);
                barrier(enc, &[&pre.partial[WO]]);
                last = [&pre.y, &layer.attn_post_norm];
                self.exit_b(enc, layer, WO, mid, &layer.attn_post_norm, shape_b(WO), b);
                barrier(enc, &[&pre.y, &pre.sums]);

                // The FFN block.
                for slot in FFN_GATE..FFN_DOWN {
                    self.enter_b(
                        enc,
                        layer,
                        slot,
                        slot == FFN_GATE,
                        last,
                        [mid, now],
                        &layer.ffn_norm,
                        b,
                    );
                }
                let mut written: Vec<&Buffer> = (FFN_GATE..FFN_DOWN).map(|s| &pre.act[s]).collect();
                written.push(now);
                barrier(enc, &written);
                for slot in FFN_GATE..FFN_DOWN {
                    self.read_b(enc, layer, slot, shape_b(slot), ternary_pipe, q4_1_pipe);
                }
                let written: Vec<&Buffer> = (FFN_GATE..FFN_DOWN).map(|s| &pre.partial[s]).collect();
                barrier(enc, &written);
                self.glu_b(enc, layer, shape_b(FFN_GATE), shape_b(FFN_DOWN).nblk, b);
                barrier(enc, &[&pre.act[FFN_DOWN]]);
                self.read_b(
                    enc,
                    layer,
                    FFN_DOWN,
                    shape_b(FFN_DOWN),
                    ternary_pipe,
                    q4_1_pipe,
                );
                barrier(enc, &[&pre.partial[FFN_DOWN]]);
                last = [&pre.y, &layer.ffn_post_norm];
                self.exit_b(
                    enc,
                    layer,
                    FFN_DOWN,
                    now,
                    &layer.ffn_post_norm,
                    shape_b(FFN_DOWN),
                    b,
                );
                barrier(enc, &[&pre.y, &pre.sums]);
            }
            enc.end_encoding();
            cmd
        })
    }

    /// One slot's enter pass over the chunk (`puli_enter_b`): closes `last`
    /// onto the residual stream `x[0]`, giving `x[1]`, and quantizes the
    /// slot's input from it, b-major.
    #[allow(clippy::too_many_arguments)] // one kernel's bindings
    fn enter_b(
        &self,
        enc: &ComputeCommandEncoderRef,
        layer: &Layer,
        slot: usize,
        store: bool,
        last: [&Buffer; 2],
        x: [&Buffer; 2],
        gamma: &Buffer,
        b: usize,
    ) {
        let pre = self.pre.as_ref().unwrap();
        let n = self.params.n_embd;
        enc.set_compute_pipeline_state(&pre.enter);
        bind(
            enc,
            &[
                x[0],
                last[0],
                last[1],
                &pre.sums,
                gamma,
                &layer.matrices[slot].sign,
                &pre.act[slot],
                x[1],
            ],
        );
        let args = EnterB {
            post_eps: POST_NORM_EPS,
            eps: self.params.rms_eps,
            h0: self.h0,
            n: n as u32,
            store: u32::from(store),
        };
        bind_bytes(enc, 8, &args);
        bind_bytes(enc, 9, &self.work[slot].shape.nblk);
        dispatch_b(enc, n / PULI_HADAMARD_N, b, WIDTH, &[512, 128, 128]);
    }

    /// One slot's batched weight read (`puli_partial_b`/`puli_q4_1_partial_b`).
    fn read_b(
        &self,
        enc: &ComputeCommandEncoderRef,
        layer: &Layer,
        slot: usize,
        shape: ShapeB,
        ternary_pipe: &ComputePipelineState,
        q4_1_pipe: &ComputePipelineState,
    ) {
        let pre = self.pre.as_ref().unwrap();
        let pipe = if layer.matrices[slot].ternary {
            ternary_pipe
        } else {
            q4_1_pipe
        };
        enc.set_compute_pipeline_state(pipe);
        bind(
            enc,
            &[
                &layer.matrices[slot].records,
                &pre.act[slot],
                &pre.partial[slot],
            ],
        );
        bind_bytes(enc, 3, &shape);
        let chunks = (shape.nblk as usize).div_ceil(CHUNK_BLOCKS) as u64;
        enc.dispatch_threads(
            MTLSize::new(u64::from(shape.rows), chunks, 1),
            MTLSize::new(group_width(pipe), 1, 1),
        );
    }

    /// The chunk's K/V rows into the real cache slots (`puli_kv_b`). Bindings
    /// follow the MSL's slots: partials/refs 0-3, the shape bytes at 4, then
    /// k_norm/rope/pos/caches 5-9 and the args bytes at 10.
    fn kv_b(&self, enc: &ComputeCommandEncoderRef, layer: &Layer, kv_shape: ShapeB, b: usize) {
        let pre = self.pre.as_ref().unwrap();
        enc.set_compute_pipeline_state(&pre.kv);
        bind(
            enc,
            &[
                &pre.partial[1],
                &layer.matrices[1].ref_aux,
                &pre.partial[2],
                &layer.matrices[2].ref_aux,
            ],
        );
        bind_bytes(enc, 4, &kv_shape);
        enc.set_buffer(5, Some(&layer.k_norm), 0);
        enc.set_buffer(6, Some(&pre.rope), 0);
        enc.set_buffer(7, Some(&pre.pos), 0);
        enc.set_buffer(8, Some(&layer.cache_k), 0);
        enc.set_buffer(9, Some(&layer.cache_v), 0);
        let args = KVArgs {
            capacity: layer.capacity as u32,
            stride: (self.params.n_kv_head * WIDTH) as u32,
            eps: self.params.rms_eps,
            rope: u32::from(layer.rope),
        };
        bind_bytes(enc, 10, &args);
        dispatch_b(enc, self.params.kv_dim() / WIDTH, b, WIDTH, &[4]);
    }

    /// The attention pass over the chunk (`puli_attention_b`). Bindings:
    /// q/gate partials+refs 0-3, the shape bytes at 4, then norm/rope/pos/
    /// caches/scores/sign/act 5-12, the args bytes at 13, nblk at 14.
    fn attention_b(
        &self,
        enc: &ComputeCommandEncoderRef,
        layer: &Layer,
        q_shape: ShapeB,
        b: usize,
    ) {
        let pre = self.pre.as_ref().unwrap();
        let p = &self.params;
        enc.set_compute_pipeline_state(&pre.attention);
        bind(
            enc,
            &[
                &pre.partial[0],
                &layer.matrices[0].ref_aux,
                &pre.partial[3],
                &layer.matrices[3].ref_aux,
            ],
        );
        bind_bytes(enc, 4, &q_shape);
        enc.set_buffer(5, Some(&layer.q_norm), 0);
        enc.set_buffer(6, Some(&pre.rope), 0);
        enc.set_buffer(7, Some(&pre.pos), 0);
        enc.set_buffer(8, Some(&layer.cache_k), 0);
        enc.set_buffer(9, Some(&layer.cache_v), 0);
        enc.set_buffer(10, Some(&pre.scores), 0);
        enc.set_buffer(11, Some(&layer.matrices[WO].sign), 0);
        enc.set_buffer(12, Some(&pre.act[WO]), 0);
        let args = AttentionB {
            heads: p.n_head as u32,
            kv_heads: p.n_kv_head as u32,
            capacity: layer.capacity as u32,
            rope: u32::from(layer.rope),
            eps: p.rms_eps,
            h0: self.h0,
            heads_cap_stride: p.n_head as u32,
        };
        bind_bytes(enc, 13, &args);
        bind_bytes(enc, 14, &self.work[WO].shape.nblk);
        dispatch_b(
            enc,
            p.q_dim() / PULI_HADAMARD_N,
            b,
            PULI_HADAMARD_N,
            &[512, 128, 128, 16],
        );
    }

    /// `ffn_down`'s input over the chunk (`puli_glu_b`).
    fn glu_b(
        &self,
        enc: &ComputeCommandEncoderRef,
        layer: &Layer,
        gate_shape: ShapeB,
        down_nblk: u32,
        b: usize,
    ) {
        let pre = self.pre.as_ref().unwrap();
        enc.set_compute_pipeline_state(&pre.glu);
        bind(
            enc,
            &[
                &pre.partial[FFN_GATE],
                &layer.matrices[FFN_GATE].ref_aux,
                &pre.partial[FFN_GATE + 1],
                &layer.matrices[FFN_GATE + 1].ref_aux,
            ],
        );
        bind_bytes(enc, 4, &gate_shape);
        enc.set_buffer(5, Some(&layer.matrices[FFN_DOWN].sign), 0);
        enc.set_buffer(6, Some(&pre.act[FFN_DOWN]), 0);
        bind_bytes(enc, 7, &self.h0);
        bind_bytes(enc, 8, &self.params.n_ff);
        bind_bytes(enc, 9, &down_nblk);
        dispatch_b(
            enc,
            self.params.n_ff / PULI_HADAMARD_N,
            b,
            WIDTH,
            &[512, 128, 128],
        );
    }

    /// The last weight read of a block and the sums its closing needs, over
    /// the chunk (`puli_exit_sums_b`).
    fn exit_b(
        &self,
        enc: &ComputeCommandEncoderRef,
        layer: &Layer,
        slot: usize,
        x: &Buffer,
        gamma: &Buffer,
        shape: ShapeB,
        b: usize,
    ) {
        let pre = self.pre.as_ref().unwrap();
        enc.set_compute_pipeline_state(&pre.exit_sums);
        bind(enc, &[&pre.partial[slot], &layer.matrices[slot].ref_aux]);
        bind_bytes(enc, 2, &shape);
        enc.set_buffer(3, Some(gamma), 0);
        enc.set_buffer(4, Some(x), 0);
        enc.set_buffer(5, Some(&pre.y), 0);
        enc.set_buffer(6, Some(&pre.sums), 0);
        bind_bytes(enc, 7, &self.params.n_embd);
        dispatch_b(enc, self.params.n_embd / WIDTH, b, WIDTH, &[16]);
    }
}

impl PuliForward for PuliForwardMetal {
    type Error = PuliT1GemmMetalError;

    /// Ingest `tokens` in chunks of 128/32/8 positions — the weight reads
    /// amortize B ways and nothing else changes per position — and run any
    /// remainder smaller than 8 (or past a cache capacity) as decode steps.
    /// The state afterwards is what stepping the tokens would leave, which
    /// the shared gate pins bit for bit.
    fn prefill(&mut self, tokens: &[usize]) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        if let Some(&token) = tokens.iter().find(|&&t| t >= self.params.vocab_size) {
            return Err(metal(format!(
                "token {token} at position {} (vocabulary {})",
                self.next_pos, self.params.vocab_size
            )));
        }
        if self.next_pos + tokens.len() > self.max_positions {
            return Err(metal(format!(
                "prefill ends at position {} (max_positions {})",
                self.next_pos + tokens.len(),
                self.max_positions
            )));
        }
        self.ensure_prefill()?;
        let mut rest = tokens;
        while !rest.is_empty() {
            let cap = self.pre.as_ref().unwrap().min_capacity;
            // A chunk must never cross the SWA ring's wrap: its kv pass
            // writes every chunk position's cache slot up front, and a
            // wrapped write would clobber history slots the chunk's own
            // earlier positions still read (the decode reads each slot
            // before the wrap lands on it; a batch cannot). Room = the
            // slots left before the wrap; a smaller remainder than the
            // last chunk size runs as decode steps.
            let room = cap - self.next_pos % cap;
            match CHUNK_BS
                .iter()
                .copied()
                .find(|&b| b <= rest.len() && b <= room)
            {
                Some(b) => {
                    self.run_chunk(&rest[..b], b)?;
                    rest = &rest[b..];
                }
                None => break,
            }
        }
        for &token in rest {
            self.step(token)?;
        }
        Ok(())
    }

    fn step(&mut self, token: usize) -> Result<usize> {
        if token >= self.params.vocab_size || self.next_pos >= self.max_positions {
            return Err(metal(format!(
                "token {token} at position {} (vocabulary {}, max_positions {})",
                self.next_pos, self.params.vocab_size, self.max_positions
            )));
        }
        self.embedding.load(token, self.h0, self.params.rms_eps);
        self.embedding.load_rope(self.next_pos);
        write(&self.x[0], &self.embedding.x);
        write(&self.sums, &self.embedding.sums);
        write(&self.rope, &self.embedding.rope);
        write(&self.pos, &[self.next_pos as u32]);
        let cmd = self.ready.take().unwrap_or_else(|| self.encode_token());
        cmd.commit();
        self.ready = Some(self.encode_token());
        cmd.wait_until_completed();
        if cmd.status() != MTLCommandBufferStatus::Completed {
            return Err(metal(format!("command buffer ended {:?}", cmd.status())));
        }
        self.next_pos += 1;
        Ok(read::<u32>(&self.token, 1)[0] as usize)
    }

    fn logits(&self) -> Result<Vec<f32>> {
        Ok(read(&self.logits, self.params.vocab_size))
    }

    /// Cache slots past the new position are never read.
    fn reset(&mut self) {
        self.next_pos = 0;
    }
}

#[cfg(test)]
mod device_tests {
    use super::*;
    use crate::puli_forward_host::gate;
    use crate::puli_q4_1_host::mirror_q4_1_row;
    use crate::puli_t1_host::f32_to_f16_bits;

    #[test]
    fn puli_forward_metal_follows_the_cpu_forward() {
        gate::follows_the_cpu(PuliForwardMetal::new);
    }
    #[test]
    fn puli_forward_metal_q4_1_reads_equal_the_mirror() {
        let (p, weights) = (gate::params(), gate::model());
        let mut gpu = PuliForwardMetal::new(&p, &weights, 4).expect("load");
        gpu.step(3).expect("step");
        let k = &weights.layers[p.n_layer - 1].attn_wk;
        for (slot, mat) in [(1, k), (LAYER_SLOTS, &weights.output)] {
            let QuantMat::Q41 { blocks, .. } = mat else {
                panic!("fixture");
            };
            let work = &gpu.work[slot];
            let (rows, nblk) = (work.shape.rows as usize, work.shape.nblk as usize);
            let soa = repack_q4_1_blocks(bytemuck::cast_slice(blocks), rows, nblk).expect("repack");
            let acts: Vec<PuliT1ActBlock> = read(&work.act, nblk);
            let words = acts.iter().flat_map(|a| a.q);
            let q: Vec<i8> = words
                .flat_map(|[a, c, b, d]| [a, b, c, d].map(|v| v as i8))
                .collect();
            let d: Vec<u16> = acts.iter().flat_map(|a| a.d).map(f32_to_f16_bits).collect();
            let chunks = nblk.div_ceil(CHUNK_BLOCKS);
            let partial: Vec<f32> = read(&work.partial, rows * chunks);
            for row in 0..rows {
                let got = (0..chunks).fold(0f32, |sum, c| sum + partial[c * rows + row]);
                let want = mirror_q4_1_row(&soa, row, &q, &d, CHUNK_BLOCKS);
                assert_eq!(got.to_bits(), want.to_bits(), "slot {slot} row {row}");
            }
        }
    }
}
