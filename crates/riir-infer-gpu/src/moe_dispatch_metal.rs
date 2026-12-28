//! Plan 627 / Issue 1385 — glm5 MoE routing + expert dispatch on Metal
//! (decode slice).
//!
//! The GPU leg of katgpt-transformer `moe_forward_token` as seated by
//! riir-infer `Glm5Moe::forward_token`: an fp32 sigmoid router with a
//! selection-only bias and a plain top-k, renormalized and scaled routing
//! weights, clamped-SwiGLU routed experts plus the always-on shared expert.
//! The caller owns the residual add.
//!
//! Weights are uploaded once into [`MetalMoeWeights`]. The decode path
//! ([`MetalMoeDispatch::encode`]) records three passes (route, expert
//! gate/up, expert down) into one compute encoder; the routing table stays
//! on the GPU between them. The prefill path
//! ([`MetalMoeDispatch::encode_grouped`], slice B) groups the chunk's
//! (token, slot) pairs by expert on the GPU and runs one matrix-tiled GEMM
//! per expert over its token block, sized by indirect dispatch.
//!
//! Issue 1386 arms: the expert weights (gate, up, down and the shared
//! triple — never the router or bias, which stay f32 so the routing
//! selection compares exact scores) upload through [`MoeWeightElement`],
//! f32 by default and bfloat16 behind the opt-in `moe_metal_bf16`
//! feature; the kernels upcast on load and all arithmetic stays f32.
//! The grouped prefill tile's row count is [`MoeGroupedTile`]: the
//! Bench-1401 32-row tile or a 64-row wide variant, a compile-time MSL
//! switch the host selects at construction. Both arms pre-registered
//! their bars in Issue 1386.

#![cfg(all(feature = "moe_metal_dispatch", target_os = "macos"))]

use metal::foreign_types::ForeignTypeRef;
use metal::{
    Buffer, BufferRef, CommandQueue, CompileOptions, ComputeCommandEncoderRef,
    ComputePipelineState, Device, DeviceRef, MTLResourceOptions, MTLSize,
};

const MSL_SOURCE: &str = include_str!("moe_dispatch_metal.metal");
const ROUTE_KERNEL: &str = "moe_route";
const UP_KERNEL: &str = "moe_expert_up";
const DOWN_KERNEL: &str = "moe_expert_down";
const GROUP_KERNEL: &str = "moe_group";
const GROUPED_UP_KERNEL: &str = "moe_grouped_up";
const GROUPED_DOWN_KERNEL: &str = "moe_grouped_down";
const COMBINE_KERNEL: &str = "moe_combine";
const THREADS: u64 = 512;
/// Threads of one grouped-GEMM tile (4 simdgroups, a 2 × 2 grid of 16 × 16).
const TILE_THREADS: u64 = 128;
/// Pair rows of one grouped-GEMM tile (`TILE_M` in the MSL source).
const TILE_M: usize = 32;
const COMBINE_THREADS: usize = 256;
/// Bytes of the two indirect dispatch triples (`up`, `down`).
const INDIRECT_BYTES: usize = 6 * std::mem::size_of::<u32>();
/// Bytes of one `Tile` in the MSL source.
const TILE_BYTES: usize = 4 * std::mem::size_of::<u32>();
/// Rows one expert threadgroup covers (16 simdgroups × 2 rows).
const ROWS_PER_GROUP: usize = 32;

/// Largest routed-expert count: the router selects with one thread per expert.
pub const MOE_DISPATCH_MAX_EXPERTS: usize = 512;
/// Largest experts-per-token.
pub const MOE_DISPATCH_MAX_TOP_K: usize = 16;

/// Storage element of the expert weight matrices (`gate`, `up`, `down`
/// and the shared triple). The router and bias upload f32 in every
/// posture: the routing selection compares exact scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MoeWeightElement {
    #[default]
    F32,
    /// bfloat16, behind the opt-in `moe_metal_bf16` feature.
    #[cfg(feature = "moe_metal_bf16")]
    Bf16,
}

impl MoeWeightElement {
    /// Bytes per stored weight.
    pub fn size(self) -> usize {
        match self {
            Self::F32 => 4,
            #[cfg(feature = "moe_metal_bf16")]
            Self::Bf16 => 2,
        }
    }

    /// The MSL preamble selecting the expert kernels' `WEIGHT_T`.
    fn msl_define(self) -> &'static str {
        match self {
            Self::F32 => "#define WEIGHT_T float\n",
            #[cfg(feature = "moe_metal_bf16")]
            Self::Bf16 => "#define WEIGHT_T bfloat\n",
        }
    }

    /// A device buffer holding `values` in this element type. Metal
    /// rejects zero-length buffers, so an empty slice yields a small
    /// scratch buffer the kernels never read.
    fn upload(self, device: &Device, values: &[f32]) -> Buffer {
        if values.is_empty() {
            return device.new_buffer(4, MTLResourceOptions::StorageModeShared);
        }
        match self {
            Self::F32 => device.new_buffer_with_data(
                values.as_ptr() as *const _,
                (values.len() * self.size()) as u64,
                MTLResourceOptions::StorageModeShared,
            ),
            #[cfg(feature = "moe_metal_bf16")]
            Self::Bf16 => {
                let weights: Vec<half::bf16> = values
                    .iter()
                    .map(|&value| half::bf16::from_f32(value))
                    .collect();
                device.new_buffer_with_data(
                    weights.as_ptr() as *const _,
                    (values.len() * self.size()) as u64,
                    MTLResourceOptions::StorageModeShared,
                )
            }
        }
    }

    /// `values` rounded through this element type and back: the weights
    /// the kernels actually see, for references.
    pub fn round_trip(self, values: &[f32]) -> Vec<f32> {
        match self {
            Self::F32 => values.to_vec(),
            #[cfg(feature = "moe_metal_bf16")]
            Self::Bf16 => values
                .iter()
                .map(|&value| half::bf16::from_f32(value).to_f32())
                .collect(),
        }
    }
}

/// Row count of one grouped-GEMM tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MoeGroupedTile {
    /// The Bench-1401 tile.
    #[default]
    M32,
    /// 64-row tiles: fewer, longer-running threadgroups per expert group
    /// (Issue 1386's tile arm).
    M64,
}

impl MoeGroupedTile {
    /// Tile rows.
    pub fn rows(self) -> usize {
        match self {
            Self::M32 => 32,
            Self::M64 => 64,
        }
    }

    /// The MSL preamble selecting this variant's `TILE_M` (the source
    /// defaults to 32 under `#ifndef`).
    fn msl_define(self) -> &'static str {
        match self {
            Self::M32 => "",
            Self::M64 => "#define TILE_M 64\n",
        }
    }
}

/// Mirrors `MoeParams` in the MSL source.
#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    hidden: u32,
    inter: u32,
    shared_inter: u32,
    n_experts: u32,
    top_k: u32,
    n_tokens: u32,
    routed_scaling: f32,
    swiglu_limit: f32,
}

/// One routing-table entry, mirroring `Route` in the MSL source.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeRoute {
    pub expert: u32,
    pub weight: f32,
}

/// One MoE block's geometry and routing constants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeDispatchShape {
    pub hidden: usize,
    /// Routed expert intermediate (`moe_intermediate_size`).
    pub inter: usize,
    /// Shared expert intermediate (`moe_intermediate_size · n_shared_experts`;
    /// 0 = no shared expert).
    pub shared_inter: usize,
    pub n_experts: usize,
    pub top_k: usize,
    /// Multiplies the renormalized routing weights (glm5: 2.5).
    pub routed_scaling: f32,
    /// Clamp of the SwiGLU gate (upper) and up (both sides) (glm5: 10.0).
    pub swiglu_limit: f32,
}

impl MoeDispatchShape {
    pub fn validate(&self) -> Result<(), String> {
        if [self.hidden, self.inter, self.n_experts, self.top_k].contains(&0) {
            return Err(format!("degenerate MoE shape {self:?}"));
        }
        if self.n_experts > MOE_DISPATCH_MAX_EXPERTS {
            return Err(format!(
                "n_experts {} exceeds {MOE_DISPATCH_MAX_EXPERTS}",
                self.n_experts
            ));
        }
        if self.top_k > MOE_DISPATCH_MAX_TOP_K || self.top_k > self.n_experts {
            return Err(format!(
                "top_k {} must be ≤ {MOE_DISPATCH_MAX_TOP_K} and ≤ n_experts {}",
                self.top_k, self.n_experts
            ));
        }
        if !(self.routed_scaling.is_finite() && self.swiglu_limit.is_finite() && self.swiglu_limit > 0.0)
        {
            return Err(format!("non-finite routing constants in {self:?}"));
        }
        let fits_u32 = self
            .n_experts
            .checked_mul(self.inter)
            .and_then(|count| count.checked_mul(self.hidden))
            .is_some_and(|count| u32::try_from(count).is_ok());
        if !fits_u32 {
            return Err(format!("MoE shape {self:?} overflows u32 element offsets"));
        }
        Ok(())
    }

    fn slots(&self) -> usize {
        self.top_k + usize::from(self.shared_inter > 0)
    }

    /// Expert groups of the grouped path: routed experts, then the shared one.
    fn groups(&self) -> usize {
        self.n_experts + usize::from(self.shared_inter > 0)
    }

    /// Upper bound of grouped-GEMM tiles for `n_tokens`: Σ ⌈c_g / TM⌉ ≤
    /// Σ c_g / TM + groups.
    fn max_tiles(&self, n_tokens: usize) -> usize {
        (n_tokens * self.slots()).div_ceil(TILE_M) + self.groups()
    }

    fn act_stride(&self) -> usize {
        self.inter.max(self.shared_inter)
    }

    /// Element counts of router, bias, gate, up, down, shared gate/up/down.
    fn weight_counts(&self) -> [usize; 8] {
        let expert = self.n_experts * self.inter * self.hidden;
        let shared = self.shared_inter * self.hidden;
        [
            self.n_experts * self.hidden,
            self.n_experts,
            expert,
            expert,
            expert,
            shared,
            shared,
            shared,
        ]
    }

    fn params(&self, n_tokens: usize) -> Params {
        // `validate` has established the element offsets fit u32.
        Params {
            hidden: self.hidden as u32,
            inter: self.inter as u32,
            shared_inter: self.shared_inter as u32,
            n_experts: self.n_experts as u32,
            top_k: self.top_k as u32,
            n_tokens: n_tokens as u32,
            routed_scaling: self.routed_scaling,
            swiglu_limit: self.swiglu_limit,
        }
    }
}

/// Host weights, row-major f32.
#[derive(Debug, Clone, Copy)]
pub struct MoeDispatchWeights<'a> {
    /// `[n_experts][hidden]` (`mlp.gate.weight`, fp32).
    pub router: &'a [f32],
    /// `[n_experts]` selection-only bias (`e_score_correction_bias`).
    pub bias: &'a [f32],
    /// `[n_experts][inter][hidden]`.
    pub gate: &'a [f32],
    /// `[n_experts][inter][hidden]`.
    pub up: &'a [f32],
    /// `[n_experts][hidden][inter]`.
    pub down: &'a [f32],
    /// `[shared_inter][hidden]` (empty when `shared_inter == 0`).
    pub shared_gate: &'a [f32],
    /// `[shared_inter][hidden]`.
    pub shared_up: &'a [f32],
    /// `[hidden][shared_inter]`.
    pub shared_down: &'a [f32],
}

/// Weights resident on the device, uploaded once per MoE block.
pub struct MetalMoeWeights {
    shape: MoeDispatchShape,
    element: MoeWeightElement,
    buffers: [Buffer; 8],
}

impl MetalMoeWeights {
    pub fn shape(&self) -> &MoeDispatchShape {
        &self.shape
    }

    /// The element the expert-weight buffers were uploaded as.
    pub fn weight_element(&self) -> MoeWeightElement {
        self.element
    }
}

impl std::fmt::Debug for MetalMoeWeights {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MetalMoeWeights")
            .field("shape", &self.shape)
            .finish_non_exhaustive()
    }
}

/// Per-call device buffers for [`MetalMoeDispatch::encode`].
pub struct MoeDispatchBuffers<'a> {
    /// `[n_tokens][hidden]` input.
    pub x: &'a BufferRef,
    /// `[n_tokens][top_k]` [`MoeRoute`] table (written by the route pass).
    pub routing: &'a BufferRef,
    /// `[n_tokens][slots][max(inter, shared_inter)]` activation scratch.
    pub hidden_act: &'a BufferRef,
    /// `[n_tokens][hidden]` output (routed sum + shared, no residual).
    pub out: &'a BufferRef,
}

/// Per-call device buffers for [`MetalMoeDispatch::encode_grouped`].
pub struct MoeGroupedBuffers<'a> {
    /// `[n_tokens][hidden]` input.
    pub x: &'a BufferRef,
    /// `[n_tokens][top_k]` [`MoeRoute`] table (written by the route pass).
    pub routing: &'a BufferRef,
    /// `[n_tokens][slots][max(inter, shared_inter)]` activation scratch.
    pub hidden_act: &'a BufferRef,
    /// `[n_tokens][slots][hidden]` per-expert output scratch.
    pub expert_out: &'a BufferRef,
    /// `[n_tokens · slots]` u32 pair list, grouped by expert.
    pub pairs: &'a BufferRef,
    /// [`MetalMoeDispatch::grouped_tile_bytes`] of tile descriptors.
    pub tiles: &'a BufferRef,
    /// 24 bytes: the two indirect threadgroup-count triples.
    pub indirect: &'a BufferRef,
    /// `[n_tokens][hidden]` output (routed sum + shared, no residual).
    pub out: &'a BufferRef,
}

pub struct MetalMoeDispatch {
    device: Device,
    queue: CommandQueue,
    route: ComputePipelineState,
    up: ComputePipelineState,
    down: ComputePipelineState,
    group: ComputePipelineState,
    grouped_up: ComputePipelineState,
    grouped_down: ComputePipelineState,
    combine: ComputePipelineState,
    element: MoeWeightElement,
    tile: MoeGroupedTile,
}

// SAFETY: Metal device, queue and pipeline-state objects are thread-safe;
// this type holds no interior mutability of its own.
unsafe impl Send for MetalMoeDispatch {}
unsafe impl Sync for MetalMoeDispatch {}

impl MetalMoeDispatch {
    /// Compile on the system default Metal device: f32 weights, 32-row
    /// grouped tiles.
    pub fn new() -> Result<Self, String> {
        let device = Device::system_default().ok_or("no Metal device")?;
        Self::with_device(device, MoeWeightElement::F32, MoeGroupedTile::M32)
    }

    /// Compile on an explicit raw Metal device (a lane sharing its device).
    pub fn new_with_device(device_ptr: usize) -> Result<Self, String> {
        Self::new_with_device_for(device_ptr, MoeWeightElement::F32, MoeGroupedTile::M32)
    }

    /// Compile on the system default device with bfloat16 (or f32) expert
    /// weights (`moe_metal_bf16` arms `Bf16`).
    pub fn new_with_weight_element(element: MoeWeightElement) -> Result<Self, String> {
        let device = Device::system_default().ok_or("no Metal device")?;
        Self::with_device(device, element, MoeGroupedTile::M32)
    }

    /// Compile on the system default device with 32- or 64-row grouped
    /// tiles.
    pub fn new_with_grouped_tile(tile: MoeGroupedTile) -> Result<Self, String> {
        let device = Device::system_default().ok_or("no Metal device")?;
        Self::with_device(device, MoeWeightElement::F32, tile)
    }

    /// Full-control constructor for lanes sharing a device.
    pub fn new_with_device_for(
        device_ptr: usize,
        element: MoeWeightElement,
        tile: MoeGroupedTile,
    ) -> Result<Self, String> {
        if device_ptr == 0 {
            return Err("null Metal device pointer".into());
        }
        let device_ref: &DeviceRef =
            unsafe { DeviceRef::from_ptr(device_ptr as *mut metal::MTLDevice) };
        Self::with_device(device_ref.to_owned(), element, tile)
    }

    /// The element the expert weights upload as.
    pub fn weight_element(&self) -> MoeWeightElement {
        self.element
    }

    /// The grouped tile this instance's prefill pipelines run.
    pub fn grouped_tile(&self) -> MoeGroupedTile {
        self.tile
    }

    fn with_device(
        device: Device,
        element: MoeWeightElement,
        tile: MoeGroupedTile,
    ) -> Result<Self, String> {
        let options = CompileOptions::new();
        // Parity-grade f32: the routing selection compares exact scores.
        options.set_fast_math_enabled(false);
        let source = format!("{}{}{MSL_SOURCE}", tile.msl_define(), element.msl_define());
        let library = device
            .new_library_with_source(&source, &options)
            .map_err(|error| format!("MoE dispatch MSL compilation failed: {error}"))?;
        let pipeline = |name: &str, threads: u64| -> Result<ComputePipelineState, String> {
            let function = library
                .get_function(name, None)
                .map_err(|error| format!("function '{name}' not found: {error}"))?;
            let pipeline = device
                .new_compute_pipeline_state_with_function(&function)
                .map_err(|error| format!("{name} pipeline creation failed: {error}"))?;
            if pipeline.max_total_threads_per_threadgroup() < threads {
                return Err(format!(
                    "{name} admits {} threads/threadgroup, kernel needs {threads}",
                    pipeline.max_total_threads_per_threadgroup()
                ));
            }
            Ok(pipeline)
        };
        let route = pipeline(ROUTE_KERNEL, THREADS)?;
        let up = pipeline(UP_KERNEL, THREADS)?;
        let down = pipeline(DOWN_KERNEL, THREADS)?;
        let group = pipeline(GROUP_KERNEL, THREADS)?;
        let grouped_up = pipeline(GROUPED_UP_KERNEL, TILE_THREADS)?;
        let grouped_down = pipeline(GROUPED_DOWN_KERNEL, TILE_THREADS)?;
        let combine = pipeline(COMBINE_KERNEL, COMBINE_THREADS as u64)?;
        let queue = device.new_command_queue();
        Ok(Self {
            device,
            queue,
            route,
            up,
            down,
            group,
            grouped_up,
            grouped_down,
            combine,
            element,
            tile,
        })
    }

    /// Validate and upload one MoE block's weights.
    pub fn upload_weights(
        &self,
        shape: &MoeDispatchShape,
        weights: &MoeDispatchWeights<'_>,
    ) -> Result<MetalMoeWeights, String> {
        shape.validate()?;
        let slices = [
            ("router", weights.router),
            ("bias", weights.bias),
            ("gate", weights.gate),
            ("up", weights.up),
            ("down", weights.down),
            ("shared_gate", weights.shared_gate),
            ("shared_up", weights.shared_up),
            ("shared_down", weights.shared_down),
        ];
        for ((name, slice), expected) in slices.iter().zip(shape.weight_counts()) {
            if slice.len() != expected {
                return Err(format!(
                    "{name} has {} elements, shape {shape:?} needs {expected}",
                    slice.len()
                ));
            }
        }
        Ok(MetalMoeWeights {
            shape: *shape,
            element: self.element,
            buffers: std::array::from_fn(|index| {
                let (_, slice) = slices[index];
                if index < 2 {
                    // Router and bias stay f32: the route kernel selects
                    // on exact f32 scores in every posture.
                    self.upload(slice)
                } else {
                    self.element.upload(&self.device, slice)
                }
            }),
        })
    }

    /// Record the three passes for `n_tokens` tokens into `encoder`. The
    /// encoder must use the default serial dispatch type, which orders them.
    pub fn encode(
        &self,
        encoder: &ComputeCommandEncoderRef,
        weights: &MetalMoeWeights,
        buffers: &MoeDispatchBuffers<'_>,
        n_tokens: usize,
    ) -> Result<(), String> {
        let shape = weights.shape;
        if weights.element != self.element {
            return Err(format!(
                "{:?} weights on a {:?} MoE dispatch",
                weights.element, self.element
            ));
        }
        check_tokens(n_tokens)?;
        let f32_size = std::mem::size_of::<f32>();
        let needs = [
            ("x", buffers.x, n_tokens * shape.hidden * f32_size),
            (
                "routing",
                buffers.routing,
                n_tokens * shape.top_k * std::mem::size_of::<MoeRoute>(),
            ),
            (
                "hidden_act",
                buffers.hidden_act,
                n_tokens * shape.slots() * shape.act_stride() * f32_size,
            ),
            ("out", buffers.out, n_tokens * shape.hidden * f32_size),
        ];
        check_lengths(&needs, &shape, n_tokens)?;
        let params = shape.params(n_tokens);
        let up_blocks = shape.act_stride().div_ceil(ROWS_PER_GROUP);
        let down_blocks = shape.hidden.div_ceil(ROWS_PER_GROUP);
        for (pipeline, grid_size) in [
            (&self.route, size(n_tokens, 1, 1)),
            (&self.up, size(up_blocks, shape.slots(), n_tokens)),
            (&self.down, size(down_blocks, n_tokens, 1)),
        ] {
            encoder.set_compute_pipeline_state(pipeline);
            dispatch_buffers(
                encoder,
                weights,
                &params,
                &[
                    (0, buffers.x),
                    (7, buffers.out),
                    (9, buffers.routing),
                    (13, buffers.hidden_act),
                ],
            );
            encoder.dispatch_thread_groups(grid_size, size(THREADS as usize, 1, 1));
        }
        Ok(())
    }

    /// Bytes of the tile-descriptor buffer the grouped path needs for
    /// `n_tokens` tokens. Sized against the 32-row tile — the densest
    /// posture — so the bound covers every [`MoeGroupedTile`] variant.
    pub fn grouped_tile_bytes(shape: &MoeDispatchShape, n_tokens: usize) -> usize {
        shape.max_tiles(n_tokens) * TILE_BYTES
    }

    /// Record the grouped prefill passes for `n_tokens` tokens: route, group
    /// by expert, grouped gate/up GEMM, grouped down GEMM, combine. The
    /// encoder must use the default serial dispatch type, which orders the
    /// passes and the GPU-written indirect arguments.
    pub fn encode_grouped(
        &self,
        encoder: &ComputeCommandEncoderRef,
        weights: &MetalMoeWeights,
        buffers: &MoeGroupedBuffers<'_>,
        n_tokens: usize,
    ) -> Result<(), String> {
        let shape = weights.shape;
        if weights.element != self.element {
            return Err(format!(
                "{:?} weights on a {:?} MoE dispatch",
                weights.element, self.element
            ));
        }
        check_tokens(n_tokens)?;
        let pair_count = n_tokens
            .checked_mul(shape.slots())
            .filter(|count| {
                count
                    .checked_mul(shape.hidden.max(shape.act_stride()))
                    .is_some_and(|elements| u32::try_from(elements).is_ok())
            })
            .ok_or_else(|| format!("{n_tokens} tokens of {shape:?} overflow u32 pair offsets"))?;
        let f32_size = std::mem::size_of::<f32>();
        let needs = [
            ("x", buffers.x, n_tokens * shape.hidden * f32_size),
            (
                "routing",
                buffers.routing,
                n_tokens * shape.top_k * std::mem::size_of::<MoeRoute>(),
            ),
            (
                "hidden_act",
                buffers.hidden_act,
                pair_count * shape.act_stride() * f32_size,
            ),
            (
                "expert_out",
                buffers.expert_out,
                pair_count * shape.hidden * f32_size,
            ),
            ("pairs", buffers.pairs, pair_count * std::mem::size_of::<u32>()),
            (
                "tiles",
                buffers.tiles,
                Self::grouped_tile_bytes(&shape, n_tokens),
            ),
            ("indirect", buffers.indirect, INDIRECT_BYTES),
            ("out", buffers.out, n_tokens * shape.hidden * f32_size),
        ];
        check_lengths(&needs, &shape, n_tokens)?;
        let params = shape.params(n_tokens);
        let bound = [
            (0, buffers.x),
            (7, buffers.out),
            (9, buffers.routing),
            (13, buffers.hidden_act),
            (14, buffers.pairs),
            (15, buffers.tiles),
            (16, buffers.indirect),
            (17, buffers.expert_out),
        ];
        let tile_threads = size(TILE_THREADS as usize, 1, 1);
        let indirect_triple = (3 * std::mem::size_of::<u32>()) as u64;

        encoder.set_compute_pipeline_state(&self.route);
        dispatch_buffers(encoder, weights, &params, &bound);
        encoder.dispatch_thread_groups(size(n_tokens, 1, 1), size(THREADS as usize, 1, 1));

        encoder.set_compute_pipeline_state(&self.group);
        encoder.dispatch_thread_groups(size(1, 1, 1), size(THREADS as usize, 1, 1));

        encoder.set_compute_pipeline_state(&self.grouped_up);
        encoder.dispatch_thread_groups_indirect(buffers.indirect, 0, tile_threads);

        encoder.set_compute_pipeline_state(&self.grouped_down);
        encoder.dispatch_thread_groups_indirect(buffers.indirect, indirect_triple, tile_threads);

        encoder.set_compute_pipeline_state(&self.combine);
        encoder.dispatch_thread_groups(
            size(shape.hidden.div_ceil(COMBINE_THREADS), n_tokens, 1),
            size(COMBINE_THREADS, 1, 1),
        );
        Ok(())
    }

    /// Allocate, run the grouped prefill path, wait, and return the
    /// `[n_tokens][hidden]` output and the `[n_tokens][top_k]` routing table.
    pub fn forward_grouped(
        &self,
        weights: &MetalMoeWeights,
        x: &[f32],
        n_tokens: usize,
    ) -> Result<(Vec<f32>, Vec<MoeRoute>), String> {
        let shape = weights.shape;
        check_input(&shape, x, n_tokens)?;
        let f32_size = std::mem::size_of::<f32>();
        let pair_count = n_tokens * shape.slots();
        let x_buffer = self.upload(x);
        let routing = self.scratch(n_tokens * shape.top_k * std::mem::size_of::<MoeRoute>());
        let hidden_act = self.scratch(pair_count * shape.act_stride() * f32_size);
        let expert_out = self.scratch(pair_count * shape.hidden * f32_size);
        let pairs = self.scratch(pair_count * std::mem::size_of::<u32>());
        let tiles = self.scratch(Self::grouped_tile_bytes(&shape, n_tokens));
        let indirect = self.scratch(INDIRECT_BYTES);
        let out = self.scratch(n_tokens * shape.hidden * f32_size);
        let buffers = MoeGroupedBuffers {
            x: &x_buffer,
            routing: &routing,
            hidden_act: &hidden_act,
            expert_out: &expert_out,
            pairs: &pairs,
            tiles: &tiles,
            indirect: &indirect,
            out: &out,
        };
        self.run(|encoder| self.encode_grouped(encoder, weights, &buffers, n_tokens))?;
        Ok(read_results(&shape, &out, &routing, n_tokens))
    }

    /// Allocate, dispatch, wait, and return the `[n_tokens][hidden]` output
    /// and the `[n_tokens][top_k]` routing table.
    pub fn forward(
        &self,
        weights: &MetalMoeWeights,
        x: &[f32],
        n_tokens: usize,
    ) -> Result<(Vec<f32>, Vec<MoeRoute>), String> {
        let shape = weights.shape;
        check_input(&shape, x, n_tokens)?;
        let x_buffer = self.upload(x);
        let routing = self.scratch(n_tokens * shape.top_k * std::mem::size_of::<MoeRoute>());
        let hidden_act =
            self.scratch(n_tokens * shape.slots() * shape.act_stride() * std::mem::size_of::<f32>());
        let out = self.scratch(n_tokens * shape.hidden * std::mem::size_of::<f32>());
        let buffers = MoeDispatchBuffers {
            x: &x_buffer,
            routing: &routing,
            hidden_act: &hidden_act,
            out: &out,
        };
        self.run(|encoder| self.encode(encoder, weights, &buffers, n_tokens))?;
        Ok(read_results(&shape, &out, &routing, n_tokens))
    }

    /// Record with `record` into one compute encoder, commit, and wait.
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
            status => Err(format!("MoE dispatch command buffer ended {status:?}")),
        }
    }

    fn upload(&self, data: &[f32]) -> Buffer {
        if data.is_empty() {
            // Metal rejects zero-length buffers; the kernels never read an
            // empty operand (shared_inter 0 skips the shared expert).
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

fn check_tokens(n_tokens: usize) -> Result<(), String> {
    if n_tokens == 0 || u32::try_from(n_tokens).is_err() {
        return Err(format!("n_tokens {n_tokens} outside 1..=u32::MAX"));
    }
    Ok(())
}

fn check_input(shape: &MoeDispatchShape, x: &[f32], n_tokens: usize) -> Result<(), String> {
    if x.len() != n_tokens * shape.hidden {
        return Err(format!(
            "x has {} elements, {n_tokens} tokens of hidden {} need {}",
            x.len(),
            shape.hidden,
            n_tokens * shape.hidden
        ));
    }
    Ok(())
}

fn check_lengths(
    needs: &[(&str, &BufferRef, usize)],
    shape: &MoeDispatchShape,
    n_tokens: usize,
) -> Result<(), String> {
    for (name, buffer, bytes) in needs {
        if buffer.length() < *bytes as u64 {
            return Err(format!(
                "{name} buffer holds {} bytes, {n_tokens} tokens of {shape:?} need {bytes}",
                buffer.length()
            ));
        }
    }
    Ok(())
}

/// Bind the weights, params and the per-call buffers. Shared indices: x 0,
/// router 1, bias 2, gate 3, up 4, down 5, out 7, params 8, routing 9,
/// shared gate/up/down 10–12, act 13, pairs 14, tiles 15, indirect 16,
/// expert_out 17. Bindings persist across dispatches of one encoder.
fn dispatch_buffers(
    encoder: &ComputeCommandEncoderRef,
    weights: &MetalMoeWeights,
    params: &Params,
    per_call: &[(u64, &BufferRef)],
) {
    for (index, buffer) in [1u64, 2, 3, 4, 5].iter().zip(&weights.buffers[..5]) {
        encoder.set_buffer(*index, Some(buffer), 0);
    }
    encoder.set_bytes(
        8,
        std::mem::size_of::<Params>() as u64,
        params as *const Params as *const _,
    );
    for (index, buffer) in [10u64, 11, 12].iter().zip(&weights.buffers[5..]) {
        encoder.set_buffer(*index, Some(buffer), 0);
    }
    for (index, buffer) in per_call {
        encoder.set_buffer(*index, Some(buffer), 0);
    }
}

fn read_results(
    shape: &MoeDispatchShape,
    out: &BufferRef,
    routing: &BufferRef,
    n_tokens: usize,
) -> (Vec<f32>, Vec<MoeRoute>) {
    // SAFETY: both buffers are shared-storage, sized for n_tokens by the
    // caller, and the command buffer that wrote them has completed.
    let output = unsafe {
        std::slice::from_raw_parts(out.contents() as *const f32, n_tokens * shape.hidden)
    };
    let table = unsafe {
        std::slice::from_raw_parts(routing.contents() as *const MoeRoute, n_tokens * shape.top_k)
    };
    (output.to_vec(), table.to_vec())
}

fn size(width: usize, height: usize, depth: usize) -> MTLSize {
    MTLSize {
        width: width as u64,
        height: height as u64,
        depth: depth as u64,
    }
}
