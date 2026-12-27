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
    MTLCommandBufferStatus, MTLDispatchType, MTLResourceOptions, MTLSize, ResourceRef,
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

const FORWARD_MSL: &str = include_str!("puli_forward_metal.metal");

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
    next_pos: usize,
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
        let source = format!("{MSL_SOURCE}{FORWARD_MSL}");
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
}

impl PuliForward for PuliForwardMetal {
    type Error = PuliT1GemmMetalError;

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

    /// The Q4_1 reads (the last layer's k, the head) equal their host mirror
    /// bit for bit on the activations the forward produced.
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
