//! riir-infer-gpu — the GPU runtime + kernel layer of the LLM inference
//! substrate: device context, buffer upload/download helpers, the
//! pool-poison detector, the GPU transpose kernel, the persistent weight
//! buffer cache, and the CubeCL runtime (Metal/WGSL/SPIR-V via wgpu;
//! native CUDA behind `cuda_backend`).
//!
//! Upstream of every engine by design — zero `riir-*` dependencies
//! (enforced by `scripts/fence_gate.py` in CI; see BOUNDARY.md).
//!
//! Kernel tile arithmetic uses the same `a = a + b` idiom the engine
//! gpu crate ships (`#![allow(clippy::assign_op_pattern)]` there):
//! the smem-tile accumulation form is load-bearing for autovectorization
//! and `cargo clippy --fix` would red the build. Suppressed at crate
//! level because kernels live across these modules.

#![allow(clippy::assign_op_pattern)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::erasing_op)]
#![allow(clippy::identity_op)]

pub mod buffer;
pub mod context;
pub mod pool_poison;
#[cfg(feature = "qwen38_wgpu")]
pub mod readback_fence;

// Issue 1151 — the promoted serving posture as DATA (ungated, zero deps;
// the feature gates nothing here — the cfg! flags report the compilation).
pub mod production_posture;

/// Issue 1243 T3-d — the trace-Hessian arm (feature-gated `i1243_trace_hessian`, OFFLINE).
#[cfg(feature = "i1243_trace_hessian")]
pub mod i1243_trace_hessian;

// GPU-side persistent weight buffer cache + the CubeCL runtime
// (JIT-compiled #[cube] kernels; the type aliases at the crate root keep
// backend-agnostic kernel dispatch readable). The wgpu-side transpose
// (gpu_transpose) was deleted 2026-09-28 — dead since Issue 572 landed the
// CubeCL-native `transpose_cubecl` beside it; see riir-infer Issue 017.
#[cfg(feature = "cubecl_runtime")]
pub mod cubecl_runtime;
#[cfg(feature = "cubecl_runtime")]
pub mod weight_buffer_cache;

// Root item re-exports (the same paths consumers use today through the
// engine gpu crate's re-export layer).
pub use buffer::{
    DownloadStaging, await_map_result, create_buffer, download_f32, download_f32_reuse,
    download_u32, download_u32_reuse, upload_f32,
};
pub use context::{GpuContext, GpuError};
/// i1335 T4 arm-v4: the pool-layout types the dist stage's session-boundary
/// pool rebuild passes to `configure_memory_pools` — re-exported so the dist
/// crate needs no direct cubecl dep edge.
#[cfg(feature = "cubecl_runtime")]
pub use cubecl::config::memory::{MemoryPoolsConfig, MemoryPoolsPreset};
#[cfg(feature = "cubecl_runtime")]
pub use cubecl_runtime::{
    ActiveComputeClient, ActiveDevice, ActiveRuntime, CubeCLContext, Handle, create_f32,
    create_u32, read_f32,
};
pub use production_posture::{
    PRODUCTION_RUNGS, missing_production_rungs, production_posture_complete,
};

// ---------------------------------------------------------------------------
// P3 slice 2 (the elementwise/norm/matmul/attention family) — the CPU
// reference implementations, the GEMV/matmul/attention kernel families, the
// norm/activation/sampling kernels, and the fused epilogue set. Every
// quant-typed kernel consumes the block layouts from riir-infer-core's
// `quant` (Q4_K / Q8_KV) — the SEAM rewrite this slice carried out
// (`riir_engine::quant` -> `riir_infer_core::quant`).
// ---------------------------------------------------------------------------

/// CPU reference implementations for GPU shader validation.
pub mod cpu_reference;

// Issue 1322 — the activation-variant probe (test-only: the odd-part
// identity gate + the even-part classifier for the erf/tanh/SiLU gate
// families). `#[cfg(test)]` — zero production surface, zero runtime cost;
// kernel lanes pin their activation's variant at birth with one call
// (`crate::activation_probe::assert_variant`).
#[cfg(test)]
pub(crate) mod activation_probe;

#[cfg(feature = "cubecl_runtime")]
pub mod attention_causal_fused_cubecl;
#[cfg(feature = "cubecl_runtime")]
pub mod attention_cubecl;
#[cfg(feature = "cubecl_runtime")]
pub mod attention_q8kv_cubecl;
#[cfg(feature = "cubecl_runtime")]
pub mod attention_q8kv_folded;
// The DQ phase-sensitivity fake-quant instrument (Plan 614 / Issue 026) —
// the pure spec/knobs are UNGATED (host-reference unit tests compile at
// default features); the CubeCL kernels are cubecl_runtime-gated like every
// kernel module.
pub mod dq_fakequant;
#[cfg(feature = "cubecl_runtime")]
pub mod dq_fakequant_cubecl;
#[cfg(feature = "cubecl_runtime")]
pub mod elementwise_cubecl;
// Issue 1222 — the batched lens R-sweep lane (kernels + host driver;
// offline diagnostics, never a serving path). `lens_gpu` forwards
// riir-infer-core's `lens` feature so the capture/weight types resolve.
#[cfg(feature = "cubecl_runtime")]
pub mod encoder_lane_cubecl;
#[cfg(feature = "cubecl_runtime")]
pub mod epilogue;
#[cfg(feature = "gemma2_d2f")]
pub mod gemma2_d2f_sc;
#[cfg(feature = "cubecl_runtime")]
pub mod gemv_autotune;
#[cfg(feature = "cubecl_runtime")]
pub mod gemv_batched;
#[cfg(feature = "cubecl_runtime")]
pub mod gemv_cubecl;
#[cfg(feature = "cubecl_runtime")]
pub mod gemv_f16_cubecl;
#[cfg(feature = "cubecl_runtime")]
pub mod gemv_geglu_cubecl;
#[cfg(feature = "cubecl_runtime")]
pub mod gemv_geglu_f16_cubecl;
#[cfg(feature = "cubecl_runtime")]
pub mod gemv_geglu_q4k_cubecl;
#[cfg(feature = "cubecl_runtime")]
pub mod gemv_q4k_batched_cubecl;
#[cfg(feature = "cubecl_runtime")]
pub mod gemv_q4k_batched_rmsnorm_cubecl;
#[cfg(feature = "cubecl_runtime")]
pub mod gemv_q4k_cubecl;
#[cfg(all(feature = "cubecl_runtime", feature = "q4k_lanesliced_decode_gemv"))]
pub mod gemv_q4k_lanesliced_cubecl;
#[cfg(feature = "cubecl_runtime")]
pub mod gemv_qkv_f16_cubecl;
#[cfg(feature = "cubecl_runtime")]
pub mod gemv_qkv_q4k_cubecl;
#[cfg(feature = "lens_gpu")]
pub mod lens_batch;
#[cfg(feature = "lens_gpu")]
pub mod lens_batch_kernels;
#[cfg(feature = "cubecl_runtime")]
pub mod matmul_cubecl;
#[cfg(feature = "swap_ab_gemm")]
pub mod matmul_swap_ab_cubecl;
#[cfg(feature = "cubecl_runtime")]
pub mod norms_cubecl;
#[cfg(feature = "cubecl_runtime")]
pub mod norms_fused_batched_cubecl;
#[cfg(feature = "cubecl_runtime")]
pub mod params_cache;
#[cfg(feature = "cubecl_runtime")]
pub mod sampling_cubecl;
#[cfg(feature = "cubecl_runtime")]
pub mod transpose_cubecl;

// EXL3 (trellis-coded) GPU dequant — Issue 001 T7b. Consumes the core `exl3`
// reference tables (LUT/Hadamard) + zero-copy layer view as its oracle +
// upload source; bit-identical to the CPU scalar reference by construction.
#[cfg(feature = "exl3_gpu")]
pub mod exl3_dequant_cubecl;

#[cfg(feature = "cubecl_runtime")]
pub use attention_causal_fused_cubecl::CausalAttentionFusedCubeCL;
#[cfg(feature = "gemma2_d2f")]
pub use attention_cubecl::AttentionBlockCausalParams;
#[cfg(feature = "cubecl_runtime")]
pub use attention_cubecl::{AttentionCubeCL, AttentionParams};
#[cfg(feature = "cubecl_runtime")]
pub use attention_q8kv_cubecl::{AttentionQ8KVCubeCL, Q8KVBuffers};
#[cfg(feature = "cubecl_runtime")]
pub use attention_q8kv_folded::AttentionQ8KVFolded;
#[cfg(feature = "cubecl_runtime")]
pub use elementwise_cubecl::{
    SigmoidCubeCL, SiluCubeCL, SituCubeCL, SoftmaxCubeCL, Split2CubeCL, Split4CubeCL, TopKCubeCL,
};
#[cfg(feature = "cubecl_runtime")]
pub use epilogue::{
    CodaReparam, DispatchBudget, GemvEpilogue, GemvResidualCubeCL, GemvResidualF16CubeCL,
    NormEpilogue, NormResidualCubeCL,
};
#[cfg(feature = "gemma2_d2f")]
pub use gemma2_d2f_sc::{
    D2fScConfig, D2fScState, ScTrainingForwardResult, compute_x0_estimate,
    init_w_sc_identity_padded, project_sc, project_sc_into,
};
#[cfg(feature = "cubecl_runtime")]
pub use gemv_autotune::GemvAutotune;
#[cfg(feature = "cubecl_runtime")]
pub use gemv_cubecl::GemvCubeCL;
#[cfg(feature = "cubecl_runtime")]
pub use gemv_f16_cubecl::{F16Handle, GemvF16CubeCL};
#[cfg(feature = "cubecl_runtime")]
pub use gemv_geglu_cubecl::GemvGegluCubeCL;
#[cfg(feature = "cubecl_runtime")]
pub use gemv_geglu_f16_cubecl::GemvGegluF16CubeCL;
#[cfg(feature = "cubecl_runtime")]
pub use gemv_geglu_q4k_cubecl::GemvGegluQ4KCubeCL;
#[cfg(feature = "cubecl_runtime")]
pub use gemv_q4k_batched_cubecl::GemvQ4KBatchedCubeCL;
#[cfg(feature = "cubecl_runtime")]
pub use gemv_q4k_batched_rmsnorm_cubecl::GemvQ4KBatchedRmsnormCubeCL;
#[cfg(feature = "cubecl_runtime")]
pub use gemv_q4k_cubecl::{GemvQ4KCubeCL, Q4KHandle};
#[cfg(feature = "cubecl_runtime")]
pub use gemv_qkv_f16_cubecl::GemvQkvF16CubeCL;
#[cfg(feature = "cubecl_runtime")]
pub use gemv_qkv_q4k_cubecl::GemvQkvQ4KCubeCL;
#[cfg(feature = "cubecl_runtime")]
pub use matmul_cubecl::MatmulCubeCL;
#[cfg(feature = "swap_ab_gemm")]
pub use matmul_swap_ab_cubecl::{MatmulSwapAb, SWAP_AB_M_THRESHOLD};
#[cfg(feature = "cubecl_runtime")]
pub use norms_cubecl::{
    LayerNormMeanBatchedCubeCL, ResidualAddCubeCL, RmsNormBatchedCubeCL, RmsNormCubeCL,
    RmsNormQkFusedCubeCL, RmsNormZgateFusedCubeCL,
};
#[cfg(feature = "cubecl_runtime")]
pub use norms_fused_batched_cubecl::{
    ResidualRmsNormTwinBatchedCubeCL, RmsNormTwinBatchedCubeCL, RmsNormZgateBatchedF16CubeCL,
    fuse_norm_cast, fuse_resid_norm, fuse_ssm_zgate,
};
#[cfg(all(feature = "cubecl_runtime", not(feature = "params_handle_cache")))]
pub use params_cache::params_handle;
#[cfg(feature = "cubecl_runtime")]
pub use transpose_cubecl::TransposeCubeCL;

// ---------------------------------------------------------------------------
// P3 slice 3 (the ternary gemv/gemm + metal + CUDA-raw families): the
// ternary decode GEMV family around the `gemv_ternary_cubecl` hub, the
// prefill GEMM family (cubecl cmma / simdgroup / tiled), the macOS
// metal-tensor family, the raw-CUDA prefill family, and the fused FFN /
// DeltaNet input-projection dispatchers. Weight formats are
// katgpt_core::TernaryGroupWeights bit-planes; the CUDA family compiles
// only off macOS (`not(target_os = "macos")`), the metal family only on
// macOS. `canonical_expand_forms` moved here from the engine gpu crate's
// `prefill_cuda_full` with its kernel family (the enum types it names
// live in `prefill_cuda_deltanet`).
// ---------------------------------------------------------------------------

#[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
pub mod attention_prefill_metal_tensor;
/// Plan 627 — weight-absorbed MLA single-token decode attention (GLM-5.3 DSA
/// layers) as a raw MSL kernel; opt-in, macOS-only.
#[cfg(all(feature = "mla_metal_decode", target_os = "macos"))]
pub mod mla_decode_metal;
/// Plan 627 / Issue 1384 — the cache element type the Metal MLA kernels read.
#[cfg(all(
    any(feature = "mla_metal_decode", feature = "mla_metal_prefill"),
    target_os = "macos"
))]
pub mod mla_metal_cache;
#[cfg(all(
    any(feature = "mla_metal_decode", feature = "mla_metal_prefill"),
    target_os = "macos"
))]
pub use mla_metal_cache::MlaCacheElement;
/// Plan 627 — weight-absorbed MLA causal chunk-prefill attention (the dense
/// prefill arm) as a raw MSL kernel; opt-in, macOS-only.
#[cfg(all(feature = "mla_metal_prefill", target_os = "macos"))]
pub mod mla_prefill_metal;
/// Plan 627 / Issue 1385 — glm5 MoE routing + expert dispatch (decode) as
/// a raw MSL kernel; opt-in, macOS-only.
#[cfg(all(feature = "moe_metal_dispatch", target_os = "macos"))]
pub mod moe_dispatch_metal;
#[cfg(all(feature = "moe_metal_dispatch", target_os = "macos"))]
pub use moe_dispatch_metal::{
    MOE_DISPATCH_MAX_EXPERTS, MOE_DISPATCH_MAX_TOP_K, MetalMoeDispatch, MetalMoeWeights,
    MoeDispatchBuffers, MoeDispatchShape, MoeDispatchWeights, MoeGroupedBuffers, MoeRoute,
};
/// Plan 627 / Issue 1387 — the LSA flat threshold top-k search batched
/// over queries as a raw MSL kernel; opt-in, macOS-only.
#[cfg(all(feature = "lsa_metal_search", target_os = "macos"))]
pub mod lsa_search_metal;
#[cfg(all(feature = "lsa_metal_search", target_os = "macos"))]
pub use lsa_search_metal::{
    LSA_SEARCH_MAX_DIM, LSA_SEARCH_MAX_TOP_K, LsaBatchResult, LsaSearchBuffers, LsaSearchMeta,
    MetalLsaIndex, MetalLsaSearch,
};
/// Plan 627 / Issue 1388 — one glm5 KDA layer's decode step as a raw MSL
/// kernel; opt-in, macOS-only.
#[cfg(all(feature = "kda_metal_decode", target_os = "macos"))]
pub mod kda_decode_metal;
#[cfg(all(feature = "kda_metal_decode", target_os = "macos"))]
pub use kda_decode_metal::{
    KDA_DECODE_MAX_CONV, KDA_DECODE_MAX_HEAD_DIM, KdaDecodeShape, KdaDecodeWeights,
    KdaPrefillBuffers, MetalKdaDecode, MetalKdaLayer,
};
/// Plan 627 / Issue 1390 — the glm5 mHC hyper-connection sites as raw MSL
/// kernels; opt-in, macOS-only.
#[cfg(all(feature = "mhc_metal", target_os = "macos"))]
pub mod mhc_metal;
#[cfg(all(feature = "mhc_metal", target_os = "macos"))]
pub use mhc_metal::{
    MHC_METAL_MAX_STREAMS, MetalMhc, MetalMhcSite, MhcBuffers, MhcProjection, MhcShape,
};
#[cfg(feature = "ternary_gemv")]
pub mod deltanet_input_proj_fused;
/// Issue 1364 T2 — the LiteCa anchor-fit correction core over the drift
/// guard's (lossy, exact) pairs: per-family fixed-capacity window,
/// closed-form (λ, μ) fit, score-before-fit adjudication, λ-bound +
/// trend latches. Pure state machine, no GPU types.
#[cfg(feature = "drift_correct")]
pub mod drift_correct;
/// Issue 1364 T1 — the pre-registered pair-level drift fixture corpus
/// (pure CPU; the drift-correct GOAT cell's adjudication set, landed
/// before the fit core). Sits beside the lane it feeds.
#[cfg(feature = "drift_correct")]
pub mod drift_correct_fixture;
/// Issue 1364 T3 — the served-path correction epilogue (the in-place
/// scale-shift kernel the corrected posture applies to every served
/// dispatch of an armed family).
#[cfg(feature = "drift_correct")]
pub mod drift_correct_gpu;
/// The online drift guard + exact-path fallback for the dense-f16 arm
/// (issue 1182). The pure state machine compiles at EVERY posture (its
/// tests ride the default `--lib` run); the Metal seam is feature-gated.
pub mod drift_guard;
#[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
pub mod gemm_dense_f16_metal_zero_copy;
#[cfg(feature = "ternary_gemm_batched")]
pub mod gemm_ternary_batched_cubecl;
#[cfg(feature = "ternary_gemm_simdgroup")]
pub mod gemm_ternary_block_contiguous_cubecl;
#[cfg(feature = "ternary_gemm_batched")]
pub mod gemm_ternary_cmma16_cubecl;
#[cfg(feature = "ternary_gemm_batched")]
pub mod gemm_ternary_cmma_i8_cubecl;
#[cfg(feature = "ternary_gemm_batched")]
pub mod gemm_ternary_cmma_i8_direct_cubecl;
#[cfg(feature = "ternary_gemm_batched")]
pub mod gemm_ternary_cmma_i8_psplit_cubecl;
#[cfg(feature = "ternary_gemm_batched")]
pub mod gemm_ternary_cmma_i8_t64_cubecl;
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
pub mod gemm_ternary_i8_mma_cuda_raw;
#[cfg(all(
    feature = "ternary_gemv_cuda_raw",
    feature = "prefill_mmq_v2",
    not(target_os = "macos")
))]
pub mod gemm_ternary_i8_mma_v6_src;
// Issue 1238 — bucketed frame-size-keyed buffer cache (pure std).
pub mod frame_bucket_cache;
#[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
pub mod gemm_ternary_metal_tensor;
#[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
pub mod gemm_ternary_metal_wgpu;
#[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
pub mod gemm_ternary_metal_zero_copy;
#[cfg(feature = "ternary_gemm_simdgroup")]
pub mod gemm_ternary_simdgroup_cubecl;
#[cfg(feature = "ternary_gemm_batched")]
pub mod gemm_ternary_tiled_cubecl;
#[cfg(all(feature = "cubecl_runtime", feature = "ternary_gemv"))]
pub mod gemv_ternary_block_contiguous_cubecl;
#[cfg(feature = "ternary_gemv")]
pub mod gemv_ternary_cubecl;
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
pub mod gemv_ternary_cuda_raw;
// Issue 1370 T1 — the PULI_T1 SoA GEMV lane: the HOST algebra is feature-gated only
// (it must compile + gate on any box — the green-zero lesson); the device half inside
// carries its own not(target_os = "macos") gate.
#[cfg(feature = "ternary_gemv")]
pub mod gemv_ternary_fma_cubecl;
#[cfg(all(
    feature = "metal_tensor_gemm",
    feature = "ternary_gemv",
    target_os = "macos"
))]
pub mod gemv_ternary_msl_field;
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
pub mod gemv_ternary_multicol_cuda_raw;
#[cfg(all(feature = "cubecl_runtime", feature = "ternary_gemv_residual"))]
pub mod gemv_ternary_residual_cubecl;
#[cfg(feature = "ternary_gemv")]
pub mod gemv_ternary_scale_ab_cubecl;
#[cfg(all(
    feature = "ternary_gemv_cuda_raw",
    feature = "ternary_gemm_batched",
    feature = "cubecl_runtime",
    not(target_os = "macos")
))]
pub mod prefill_cuda_attention;
#[cfg(all(
    feature = "ternary_gemv_cuda_raw",
    feature = "ternary_gemm_batched",
    feature = "cubecl_runtime",
    not(target_os = "macos")
))]
pub mod prefill_cuda_attention_fa;
#[cfg(all(
    feature = "ternary_gemv_cuda_raw",
    feature = "ternary_gemm_batched",
    feature = "cubecl_runtime",
    not(target_os = "macos")
))]
pub mod prefill_cuda_attention_gang;
#[cfg(all(
    feature = "ternary_gemv_cuda_raw",
    feature = "ternary_gemm_batched",
    feature = "cubecl_runtime",
    not(target_os = "macos")
))]
pub mod prefill_cuda_attention_vec;
#[cfg(all(
    feature = "ternary_gemv_cuda_raw",
    feature = "ternary_gemm_batched",
    feature = "cubecl_runtime",
    not(target_os = "macos")
))]
pub mod prefill_cuda_deltanet;
#[cfg(all(
    feature = "ternary_gemv_cuda_raw",
    feature = "ternary_gemm_batched",
    feature = "cubecl_runtime",
    not(target_os = "macos")
))]
pub mod prefill_cuda_deltanet_l8;
#[cfg(all(
    feature = "ternary_gemv_cuda_raw",
    feature = "ternary_gemm_batched",
    feature = "cubecl_runtime",
    not(target_os = "macos")
))]
pub mod prefill_cuda_ffn;
#[cfg(all(
    feature = "ternary_gemv_cuda_raw",
    feature = "ternary_gemm_batched",
    feature = "cubecl_runtime",
    not(target_os = "macos")
))]
pub mod prefill_cuda_gdn_chunked;
#[cfg(all(
    feature = "ternary_gemv_cuda_raw",
    feature = "ternary_gemm_batched",
    feature = "cubecl_runtime",
    not(target_os = "macos")
))]
pub mod prefill_cuda_gdn_mma;
#[cfg(all(
    feature = "ternary_gemv_cuda_raw",
    feature = "ternary_gemm_batched",
    feature = "cubecl_runtime",
    not(target_os = "macos")
))]
pub mod prefill_cuda_mma;
/// Issue 1225 — the f16-B serving twin lane (route latches, per-family
/// admission, the matched-input retention tap census). Opt-in
/// `prefill_f16b` feature; the module doc carries the env-switch posture.
#[cfg(feature = "prefill_f16b")]
pub mod prefill_f16b;
#[cfg(all(feature = "puli_forward_cuda", not(target_os = "macos")))]
pub mod puli_forward_cuda;
#[cfg(feature = "puli_forward_host")]
pub mod puli_forward_host;
#[cfg(all(feature = "puli_forward_metal", target_os = "macos"))]
pub mod puli_forward_metal;
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
pub mod puli_t1_cuda_raw;
#[cfg(feature = "ternary_puli_host")]
pub mod puli_q4_1_host;
#[cfg(feature = "ternary_puli_host")]
pub mod puli_t1_host;
#[cfg(all(feature = "ternary_gemv_metal", target_os = "macos"))]
pub mod puli_t1_metal;
#[cfg(feature = "ternary_gemv")]
pub mod ternary_ffn_fused;

#[cfg(all(feature = "mla_metal_decode", target_os = "macos"))]
pub use mla_decode_metal::{
    MLA_DECODE_HEAD_GROUP, MLA_DECODE_MAX_LATENT_DIM, MLA_DECODE_MAX_ROPE_DIM,
    MLA_DECODE_MAX_SPLITS, MLA_DECODE_SPLIT_KEYS, MetalMlaDecodeAbsorbed, MlaDecodeBuffers,
    MlaDecodeInputs, MlaDecodePartials, MlaDecodeShape,
};
#[cfg(all(feature = "mla_metal_prefill", target_os = "macos"))]
pub use mla_prefill_metal::{
    MLA_PREFILL_HEAD_GROUP, MLA_PREFILL_MAX_LATENT_DIM, MLA_PREFILL_MAX_ROPE_DIM,
    MetalMlaPrefillAbsorbed, MlaPrefillBuffers, MlaPrefillInputs, MlaPrefillShape,
};
#[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
pub use attention_prefill_metal_tensor::{
    MetalTensorAttentionPrefill, prefill_attn_metal_tensor_enabled,
    prefill_attn_metal_tensor_launch_count, set_prefill_attn_metal_tensor,
};
#[cfg(feature = "ternary_gemv")]
pub use deltanet_input_proj_fused::{
    GpuTernaryInputProj, InputProjOutputs, LayerInputProjWeightsRef, TernaryInputProjFused,
    TernaryInputProjHandles,
};
#[cfg(feature = "ternary_gemm_batched")]
pub use gemm_ternary_batched_cubecl::GemmTernaryBatchedCubeCL;
#[cfg(feature = "ternary_gemm_simdgroup")]
pub use gemm_ternary_block_contiguous_cubecl::GemmTernaryBlockContiguousCubeCL;
#[cfg(feature = "ternary_gemm_batched")]
pub use gemm_ternary_cmma_i8_cubecl::GemmTernaryCmmaI8CubeCL;
#[cfg(feature = "ternary_gemm_batched")]
pub use gemm_ternary_cmma16_cubecl::GemmTernaryCmma16CubeCL;
#[cfg(all(
    feature = "ternary_gemv_cuda_raw",
    feature = "prefill_q8_act",
    not(target_os = "macos")
))]
pub use gemm_ternary_i8_mma_cuda_raw::q8_act_enabled;
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
pub use gemm_ternary_i8_mma_cuda_raw::{
    FoldMode, GemmI8MmaError, GemmI8MmaScratch, GemmTernaryI8MmaCuda, MmaGen, MmaTile, QuantDiv,
    mma_v2_enabled, mma_v5_enabled,
};
#[cfg(all(
    feature = "ternary_gemv_cuda_raw",
    feature = "prefill_mmq_v2",
    not(target_os = "macos")
))]
pub use gemm_ternary_i8_mma_cuda_raw::{mmq_fmt_mode, mmq_v2_enabled};
#[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
pub use gemm_ternary_metal_tensor::MetalTensorGemm;
#[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
pub use gemm_ternary_metal_wgpu::MetalTensorWgpuGemm;
#[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
pub use gemm_ternary_metal_zero_copy::{MetalTensorZeroCopyGemm, ZeroCopyWeightCache};
#[cfg(feature = "ternary_gemm_simdgroup")]
pub use gemm_ternary_simdgroup_cubecl::GemmTernarySimdgroupCubeCL;
#[cfg(feature = "ternary_gemm_batched")]
pub use gemm_ternary_tiled_cubecl::{
    GemmTernaryTiled8x8CubeCL, GemmTernaryTiledCubeCL, GemmTernaryTiledXfixCubeCL,
};
#[cfg(all(feature = "cubecl_runtime", feature = "ternary_gemv"))]
pub use gemv_ternary_block_contiguous_cubecl::{
    GemvTernaryBlockContiguousCubeCL, TernaryHandleBlockContiguous,
};
#[cfg(feature = "ternary_gemv")]
pub use gemv_ternary_cubecl::{
    GemvTernaryCubeCL, GpuTernaryMatvec, InterleavedTernaryHandle, TernaryHandle,
    TernaryTritHandle, gemv_f16_scale_launch_count, gemv_wg_occupancy_launch_count,
    prepare_block_contiguous_u32, set_gemv_use_f16_scale, set_gemv_wg_occupancy,
};
// Issue 1130: the concat-split rung's toggle + vacuous-guard counter (the
// e2e A/B arms; opt-in `RIIR_GDN_CONCAT_SPLIT_FUSED` until the Bench-1130
// GOAT promotes it).
#[cfg(feature = "ternary_gemv")]
pub use gemv_ternary_cubecl::{concat_split_launch_count, set_concat_split_fused};
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
pub use gemv_ternary_cuda_raw::{
    GpuTernaryMatvecDp4a, TernaryGemmCudaRaw, TernaryGemmCudaRawError, WG_THREADS,
};
#[cfg(feature = "ternary_gemv")]
pub use gemv_ternary_fma_cubecl::{
    GemvTernaryFmaCubeCL, TernaryHandleFma, fma_enabled, fma_launch_count, pack_u32_digit_bytes,
    set_gemv_use_fma,
};
#[cfg(all(
    feature = "metal_tensor_gemm",
    feature = "ternary_gemv",
    target_os = "macos"
))]
pub use gemv_ternary_msl_field::{
    GemvTernaryFieldMsl, TernaryFieldWeights, field_launch_count, gemv_use_field,
    set_gemv_use_field,
};
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
pub use gemv_ternary_multicol_cuda_raw::{
    MC_TOKENS_MAX, MC_TOKENS_MIN, TernaryGemmMultiColCudaRaw,
};
#[cfg(all(feature = "cubecl_runtime", feature = "ternary_gemv_residual"))]
pub use gemv_ternary_residual_cubecl::GemvTernaryResidualCubeCL;
#[cfg(feature = "ternary_gemv")]
pub use gemv_ternary_scale_ab_cubecl::GemvTernaryScaleAbCubeCL;
#[cfg(all(
    feature = "ternary_gemv_cuda_raw",
    feature = "ternary_gemm_batched",
    feature = "cubecl_runtime",
    not(target_os = "macos")
))]
pub use prefill_cuda_attention::{
    AttnAcc, AttnDot, AttnInv, AttnPh3, AttnRes, CudaAttnKernels, RopeRot, SinCosForm,
};
#[cfg(all(
    feature = "ternary_gemv_cuda_raw",
    feature = "ternary_gemm_batched",
    feature = "cubecl_runtime",
    not(target_os = "macos")
))]
pub use prefill_cuda_attention_fa::fa_scratch_rows;
#[cfg(all(
    feature = "ternary_gemv_cuda_raw",
    feature = "ternary_gemm_batched",
    feature = "cubecl_runtime",
    not(target_os = "macos")
))]
pub use prefill_cuda_deltanet::{
    ConvFma, CudaDeltanetKernels, L2Accum, L2Inv, LogForm, PlaneSum, RecDot, RecScale, RecUpd,
    SigDiv, SigExp, canonical_expand_forms,
};
#[cfg(all(
    feature = "ternary_gemv_cuda_raw",
    feature = "ternary_gemm_batched",
    feature = "cubecl_runtime",
    not(target_os = "macos")
))]
pub use prefill_cuda_ffn::{
    CudaFfnKernels, FfnAccum, FfnExp, FfnInvSqrt, FfnMean, FfnRecip, canonical_rmsnorm_forms,
    canonical_swiglu_forms, set_prefill_use_cuda_ffn,
};
#[cfg(all(
    feature = "ternary_gemv_cuda_raw",
    feature = "ternary_gemm_batched",
    feature = "cubecl_runtime",
    not(target_os = "macos")
))]
pub use prefill_cuda_gdn_chunked::{CudaGdnChunkedKernels, GDN_CHUNK};
#[cfg(all(
    feature = "ternary_gemv_cuda_raw",
    feature = "ternary_gemm_batched",
    feature = "cubecl_runtime",
    not(target_os = "macos")
))]
pub use prefill_cuda_mma::set_prefill_use_cuda_mma;
#[cfg(feature = "ternary_gemv")]
pub use ternary_ffn_fused::{
    GpuTernaryFfn, LayerFfnWeightsRef, TernaryFfnFused, TernaryFfnHandles,
};

// ---------------------------------------------------------------------------
// P3 slice 4a (riir-ai Plan 610): the Qwen full-attention family and the
// DeltaNet CLEAN kernels. The qwen family (decode/prefill gated kernels +
// the m16/m32/m64/m32-pipe/m32-kvf16/cmma/cmma-pv tiled-flash arms of
// Issues 771/844 + the q8-KV prefill arm of Plan 562) depends only on the
// CubeCL runtime and the params-handle cache; the deltanet kernels
// (chunked conv1d, the delta-rule chunked prefill of Issue 734 T4, the
// tree-masked batched verify of Issue 721) are self-contained around
// cubecl. Consumers reach them through the engine gpu crate's re-export
// layer (paths unchanged there).
// ---------------------------------------------------------------------------

/// Qwen3.5 full-attention layer GPU kernels (Issue 599 GPU-resident forward).
#[cfg(feature = "cubecl_runtime")]
pub mod qwen_attention_cubecl;
// Issue 1324 T2a — the dense-async pair-kernel module (own feature gate;
// the module's own `#![cfg(feature = "dense_async")]` makes it compile to
// nothing without the feature — the green-zero rule, P30's
// required-features row rides the test target).
#[cfg(feature = "dense_async")]
pub mod dense_async;
// Issue 1262 T1d Stage 1: the GQA-grouped split-K flash decode arm
// (promote-only `RIIR_ATTN_GQA_SPLIT`; bit-identical by construction —
// per-head op sequence unchanged, partials layout unchanged, combine
// untouched).
#[cfg(feature = "cubecl_runtime")]
pub mod qwen_attention_decode_gqa_split_cubecl;
// Issue 771 / Bench 808: the M=16 two-rows-per-plane tiled flash arm.
#[cfg(feature = "cubecl_runtime")]
pub mod qwen_attention_prefill_m16_cubecl;
// Issue 844 T2: the M=32 four-rows-per-plane tiled flash arm.
#[cfg(feature = "cubecl_runtime")]
pub mod qwen_attention_prefill_m32_cubecl;
// Issue 1156 T2 / Plan 624: the block-sparse prefill attention arm (opt-in).
#[cfg(feature = "cubecl_runtime")]
pub mod qwen_attention_prefill_sparse_cubecl;
// Issue 1191 T1: the Metal FlashMemory budget decode arm (opt-in,
// PROMOTE-ONLY env) — the three kernels: block-centroid scoring GEMV,
// top-rho select (first-index strict ties), block gather.
#[cfg(feature = "flashmemory_budget_metal")]
pub mod flashmemory_budget_metal;
// Issue 1156 T3 / Plan 625: the per-family ΩMSR manifest + knee calculator
// (the arm's binding quality floors; knee calc ungated, blake3/manifest I/O
// ride `cubecl_runtime` — the arm's posture).
pub mod sparse_omega_msr;
// Issue 1156 T4 / Plan 625: the modelless regime gate — boundary-pooled
// hidden states → two frozen centroids → the per-chunk sparse/dense τ
// routing that consumes the T3 floors. CPU-pure substrate; the sidecar
// loader rides `cubecl_runtime` for blake3 (the manifest-pair posture).
pub mod regime_gate;
// Issue 844 T5: the M=64 eight-rows-per-plane arm (opt-in).
#[cfg(feature = "cubecl_runtime")]
pub mod qwen_attention_prefill_m64_cubecl;
// Issue 844 T5 residue: the K/V register-prefetch PIPELINED m32 arm.
#[cfg(feature = "cubecl_runtime")]
pub mod qwen_attention_prefill_m32_pipe_cubecl;
// Issue 844 T5-width: the f16-KV traffic-WIDTH probe arm.
#[cfg(feature = "cubecl_runtime")]
pub mod qwen_attention_prefill_m32_kvf16_cubecl;
// Issue 771 / Bench 809: the cmma score-matrix arm.
#[cfg(feature = "cubecl_runtime")]
pub mod qwen_attention_prefill_cmma_cubecl;
// Issue 771 / Bench 810: the PV-cmma successor arm.
#[cfg(feature = "cubecl_runtime")]
pub mod qwen_attention_prefill_cmma_pv_cubecl;
// Issue 771 T2c-a / Plan 562: the Q8-KV prefill flash arm.
#[cfg(feature = "cubecl_runtime")]
pub mod qwen_prefill_q8kv_cubecl;
// DeltaNet chunkwise parallel prefill (Issue 652 / Plan 533).
#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
pub mod deltanet_chunked_cubecl;
// Correct Delta-rule chunkwise parallel prefill (Issue 734 T4 — the Bench 662
// recorded algorithm).
#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
pub mod deltanet_delta_rule_chunked;
// Tree-masked batched verify for DeltaNet layers (Issue 721 T2+T3).
#[cfg(all(feature = "cubecl_runtime", feature = "speculative_tree_verify"))]
pub mod deltanet_tree_verify_cubecl;

// ─────────────────────────────────────────────────────────────────────────────
// Plan 610 S4b (2026-09-23): the qwen38/cudarc SEAM cluster + the deltanet
// forward family + the ane_prefill rider. Moved from
// riir-ai/crates/riir-gpu; the SEAM rewrites are `riir_engine::` ->
// `riir_infer_core::` (all resolve through the carve's re-export surface).
// Held OUT: cudarc_kernels/backward.rs (gradient kernels = training surface,
// stays riir-gpu-side as `cudarc_backward_kernels`) and the
// gpu_training_resident-gated collector pair (stripped; the collector module
// stays riir-gpu-side as residue).
// ─────────────────────────────────────────────────────────────────────────────

// DeltaNet recurrence/state kernels shared by the CubeCL forward family.
// Gate WIDENED-in-truth from the home crate's bare `cubecl_runtime`:
// DeltaNetStateBuffers::new takes `&[DeltaNetLayerType]`, and that type
// exists only when the katgpt deltanet chain is on — which every real
// consumer reaches through ternary_gemv (the forward family) or the
// deltanet_inference mirror (hybrid_dispatch). Both legs flow through
// infer-core's own features, keeping variant+match-arm in sync there
// (a DIRECT katgpt-core leg here would compile the variant without
// infer-core's match arms — E0004, the S4b measured trap).
#[cfg(all(
    feature = "cubecl_runtime",
    any(feature = "ternary_gemv", feature = "deltanet_inference")
))]
pub mod deltanet_cubecl;
#[cfg(all(
    feature = "cubecl_runtime",
    any(feature = "ternary_gemv", feature = "deltanet_inference")
))]
pub use deltanet_cubecl::DeltaNetStateBuffers;
// riir-ai Issue 1004 R1: the multi-token recurrence with threadgroup-staged
// k/q/v (bit-identical to `DeltanetRecurrenceMultiTokenCubeCL`, opt-in).
#[cfg(feature = "deltanet_recurrence_smem_staged")]
pub mod deltanet_recurrence_staged_cubecl;
// riir-ai Plan 607 C1 (T2): the multi-plane DeltaNet recurrence — the 4090
// r4w4-class rung's CubeCL twin (rows-per-cube launch-geometry ladder,
// bit-identical by construction, env `RIIR_GDN_REC_MR` default-OFF).
#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
pub mod deltanet_recurrence_mr_cubecl;
#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
pub use deltanet_recurrence_mr_cubecl::{
    DeltanetRecurrenceMultiTokenMRCubeCL, REC_CHUNK_LEN, rec_chunk_armed, rec_chunk_launch_count,
    rec_mr_launch_count, rec_qdefer_launch_count, set_rec_chunked, set_rec_mr, set_rec_qdefer,
};
// riir-ai Issue 1004 R2: the fused GDN prework — conv1d + SiLU + q/k L2-norm
// + head expansion in ONE dispatch (bit-identical to the chunked-conv +
// batched-expand chain by construction, opt-in).
#[cfg(feature = "deltanet_prework_fused")]
pub mod deltanet_prework_fused_cubecl;

// Bonsai-2 ternary weight rotation tables (CubeCL arm).
#[cfg(all(feature = "cubecl_runtime", feature = "ternary_gemv"))]
pub mod deltanet_rotation_cubecl;
#[cfg(all(feature = "cubecl_runtime", feature = "ternary_gemv"))]
pub use deltanet_rotation_cubecl::{
    RotationCubeCL, RotationTablesCubeCL, gdn_permute_rotate_fused_launch_count,
    gdn_permute_rotate_ok, set_gdn_permute_rotate_fused, set_swiglu_rotate_fused,
    swiglu_rotate_fused_launch_count, swiglu_rotate_fused_ok,
};

// Bonsai-2 ternary weight rotation tables (cudarc arm, CUDA-only).
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
pub mod deltanet_rotation_cudarc;

// Fused pre-recurrence CubeCL kernel (GDN dispatch-fusion lane, opt-in).
// The any(test, ..) arm also admits `deltanet_inference`: the fused-parity
// tests consume crate::deltanet_cubecl, whose own gate carries that feature
// at the new home (the engine gpu crate gated it ternary_gemv-only — the
// latent coupling the S4b gate-tightening pass separated).
#[cfg(all(
    feature = "cubecl_runtime",
    any(test, feature = "ternary_gemv", feature = "deltanet_inference")
))]
pub mod deltanet_pre_rec_fused_cubecl;
#[cfg(all(
    feature = "cubecl_runtime",
    any(test, feature = "ternary_gemv", feature = "deltanet_inference")
))]
pub use deltanet_pre_rec_fused_cubecl::{
    DeltanetPreRecFusedCubeCL, deltanet_fused_pre_rec_launch_count, set_deltanet_fused_pre_rec,
};

// ---------------------------------------------------------------------------
// P3 slice 5 (the gemma kernel cluster — riir-ai Plan 610 S5). The gemma2
// CubeCL decode stack + its cluster dependents (llama, d2f, q4k weights,
// gemma4) + the RoPE/GeGLU + Wall kernel riders. The wall_config hinge:
// `WallConfig` re-homes to riir-infer-core (this crate consumes it as
// `riir_infer_core::wall_config::WallConfig` — the one engine-local import
// that forced gemma2_cubecl STAYS in the T2 audit). gemma2_forward +
// forward_prefill stay engine-side: their WGSL zoo (`kernels::GpuPipelines`)
// is shared with training/game consumers and cannot move to this
// inference-only repo (the audit's "share or split at P3" adjudication —
// its own slice).
// ---------------------------------------------------------------------------

// Gemma 2 CubeCL decode stack: GEMV/flash-attention dispatch, KV cache,
// weight buffers (Plan 106 T2.6 + 087 Phase 4.4-4.7).
#[cfg(feature = "cubecl_runtime")]
pub mod gemma2_cubecl;
// Gemma 2 Q4_K quantized weight upload (Plan 087 Phase 4.8) — wgpu-only,
// ungated like its engine home.
pub mod gemma2_q4k_weights;
// Llama CubeCL decode stack (consumes the gemma2 dispatch machinery).
#[cfg(feature = "cubecl_runtime")]
pub mod llama_cubecl;
// Gemma2 D2F block-causal decode (dllm lane; the feature also turns on
// fastrand + infer-core's dllm Config fields).
#[cfg(feature = "gemma2_d2f")]
pub mod gemma2_d2f;
// Issue 1005 T8 — the GPU eDLM lane: f16-resident weights + multi-query GQA
// attention with per-row visibility bounds, parity vs the CPU T7 cached path.
#[cfg(feature = "edlm_gpu")]
pub mod edlm_cubecl;
#[cfg(feature = "edlm_gpu")]
pub use edlm_cubecl::{
    EdlmAttnMultiCubeCL, EdlmAttnMultiParams, EdlmGpuModel, EdlmRmsNormRowsCubeCL,
};
// The f16-weight-B tiled GEMM (the lane's projection kernel, generic beyond it).
#[cfg(feature = "edlm_gpu")]
pub mod matmul_f16b_cubecl;
#[cfg(feature = "edlm_gpu")]
pub use matmul_f16b_cubecl::MatmulF16bCubeCL;
// The cooperative-matrix (tensor-core) f16-B GEMM — the scalar kernel's
// drop-in (Issue 1005 T8 follow-up; `EDLM_GPU_CMMA=0` restores scalar at
// the eDLM dispatch sites).
#[cfg(feature = "edlm_gpu")]
pub mod matmul_f16b_cmma_cubecl;
#[cfg(feature = "edlm_gpu")]
pub use matmul_f16b_cmma_cubecl::MatmulF16bCmmaCubeCL;
// Gemma4 CubeCL stack (partial RoPE / QK-Norm / GeGLU / layer output scale).
#[cfg(feature = "gemma4_gpu")]
pub mod gemma4_cubecl;
// GPU-side RoPE + GeGLU kernels (Plan 106 T2.13) — the gemma decode
// cluster's positional/activation path.
#[cfg(feature = "cubecl_runtime")]
pub mod rope_geglu_cubecl;
// Wall Attention CubeCL kernels (Plan 173; gated like its engine home).
#[cfg(all(feature = "wall_attention", feature = "cubecl_runtime"))]
pub mod wall_cubecl;
// Shared GPU test helpers (Issue 712 heavy-model gate + page release).
// COPIED, not moved — the engine gpu crate keeps its own for the staying
// gemma2_forward tests (test-only infra, the cross-repo duplication class).
#[cfg(test)]
mod test_gpu_support;

/// Issue 1356: the KV layer-reading census on the resident GPU decoder.
#[cfg(feature = "kv_read_census_gpu")]
pub mod kv_read_census_gpu;

// The CubeCL whole-forward: decode + prefill over the ternary Bonsai family.
#[cfg(all(feature = "cubecl_runtime", feature = "ternary_gemv"))]
pub mod ternary_deltanet_gpu_forward;
// Root item surface (mirrors the engine gpu crate's root re-exports, so a
// retargeted consumer swaps `riir_gpu::` for `riir_infer_gpu::` with no
// other path changes).
#[cfg(feature = "prefill_embed_batched")]
pub use ternary_deltanet_gpu_forward::DequantWteRowsCubeCL;
#[cfg(all(
    feature = "ternary_gemm_batched",
    feature = "metal_tensor_gemm",
    target_os = "macos"
))]
pub use ternary_deltanet_gpu_forward::set_prefill_use_metal_tensor_zerocopy;

/// i1374 (verdict-scoped, `cubecl_runtime` — the vendored cubecl-wgpu fork is
/// reachable through `cubecl::wgpu` in every posture that compiles the wgpu
/// backend): arm the bind-group clear for the CALLER'S release window. The
/// dist `session_release` sets this before its cleanups and restores false
/// after; an ordinary `memory_cleanup` never clears (the static defaults
/// false and no other call site exists). Not gated on a cargo feature beyond
/// `cubecl_runtime` — the symbol is a plain atomic setter.
#[cfg(feature = "cubecl_runtime")]
pub fn set_bind_group_cache_clear_on_cleanup(enabled: bool) {
    cubecl::wgpu::set_bind_group_cache_clear_on_cleanup(enabled);
}
// Issue 1225 — the f16-B twin's walk-facing API (the walk pins these
// setters; stage_gpu arms them from the envs).
#[cfg(feature = "prefill_f16b")]
pub use prefill_f16b::{
    F16B_SITE_MASK_ALL, f16b_flip_samples, f16b_route_armed, f16b_site_admits, f16b_tap_armed,
    f16b_tap_reset, f16b_tap_snapshot, set_f16b_placebo, set_f16b_producer, set_f16b_route,
    set_f16b_site_mask, set_f16b_tap,
};
#[cfg(all(feature = "ternary_gemm_batched", feature = "ternary_gemm_simdgroup"))]
pub use ternary_deltanet_gpu_forward::set_prefill_use_simdgroup;
#[cfg(all(feature = "cubecl_runtime", feature = "ternary_gemv"))]
pub use ternary_deltanet_gpu_forward::{DequantWteRowCubeCL, TernaryDeltanetGpuForward};
// Issue 1218 T2 — the fence-cadence knob (the serving posture's promote-only
// harvest-cadence read; the wall cell + ResidentStream consumers call this —
// one definition, one env name).
#[cfg(all(feature = "cubecl_runtime", feature = "ternary_gemv"))]
pub use ternary_deltanet_gpu_forward::resident_harvest_cadence;
// Issue 1231 T1 — the pipelined harvest surface: the snapshot-future method
// lives on `TernaryDeltanetGpuForward` (same impl as the resident lane); the
// blocking half rides the alias below (the multi_host `block_on` re-export
// above must not shadow it — distinct names, both cfgs may coexist).
#[cfg(all(feature = "cubecl_runtime", feature = "ternary_gemv"))]
pub use ternary_deltanet_gpu_forward::resident_block_on;
// T3.4's async readback pair only EXISTS under multi_host (the module's own
// pub use is gated identically); the wider ternary_gemv cfg alone would
// green-zero the names and break every non-multi_host posture at link time.
#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_gemv",
    feature = "multi_host"
))]
pub use ternary_deltanet_gpu_forward::{DynFut, block_on};
// Plan 641 (issue 1263 T1) — the full-width dist prefill body's root
// surface (the dist runner's admission seam reads these; the kernel's own
// assert site uses the same helpers internally).
#[cfg(feature = "dist_full_width")]
pub use ternary_deltanet_gpu_forward::{
    dist_full_width_armed, dist_full_width_block_width, dist_full_width_budget_bytes,
    dist_full_width_budget_refusal,
};

// The speculative-decode drafting family (Issue 665) — modelless CPU-side
// draft models + the routing half, moved from the engine gpu crate (its
// gguf_loader edge resolves through riir-infer-core here). The verify/checkpoint
// dispatch methods remain on TernaryDeltanetGpuForward below.
#[cfg(feature = "speculative_decode")]
pub mod speculative_decode;

// The cudarc whole-forward (dp4a GEMV path, CUDA-only).
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
pub mod ternary_deltanet_gpu_forward_cudarc;

// Plan 620 (Plan 622 Phase 7) — the GPU-side scale-invariant session (the
// decode-hook state that rides the cudarc attention kernels). Same posture
// as the forward it arms.
#[cfg(all(
    feature = "scale_invariant_attn",
    feature = "ternary_gemv_cuda_raw",
    not(target_os = "macos")
))]
pub mod si_gpu;

// Plan 622 — the TokenGate per-key-bias session (the si session's twin for
// the attention-logit-bias lane: the full-table buffer + the arming flag,
// content-flipped under captured graphs). Same posture as the forward it
// arms, gated by the lane's feature.
#[cfg(all(
    feature = "tokengate",
    feature = "ternary_gemv_cuda_raw",
    not(target_os = "macos")
))]
pub mod tokengate_gpu;
#[cfg(all(
    feature = "scale_invariant_attn",
    feature = "ternary_gemv_cuda_raw",
    not(target_os = "macos")
))]
pub use si_gpu::SiGpuSession;

// Plan 618 item 5 (Issue 028 T4) — the cudarc Q4_K GEMV: the disaggregated
// container's prefill-copy format on the GPU. Same lane as the whole-forward
// (consumes its shared int8 activation buffers + WG_THREADS grid shape).
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
pub mod gemv_q4k_cuda_raw;
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
pub use gemv_q4k_cuda_raw::{
    Q4KGemvKernels, launch_gemv_q4k, launch_gemv_q4k_multi, q4k_blocks_as_bytes,
};

// Plan 618 S3 (Issue 028 T4) — the cudarc Q6_K GEMV: the matched-storage
// single-checkpoint control arm, the q4 module's twin (same int8 activation
// buffers, same grid shape, no min offset).
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
pub mod gemv_q6k_cuda_raw;
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
pub use gemv_q6k_cuda_raw::{
    Q6KGemvKernels, launch_gemv_q6k, launch_gemv_q6k_multi, q6k_blocks_as_bytes,
};

// The whole-prefill cudarc composition (mma/ffn/deltanet/attention kernels).
// Gate TIGHTENED from the home crate's `all(cubecl_runtime, not(macos))` to
// the cuda_raw posture its consumers' item re-exports already carry: the
// module launches cudarc kernels directly and reads
// `crate::deltanet_rotation_cudarc` ungated, so the loose decl only compiled
// because no real build ever separated cubecl_runtime from
// ternary_gemv_cuda_raw (Plan 610 S4b rider).
#[cfg(all(
    feature = "ternary_gemv_cuda_raw",
    feature = "ternary_gemm_batched",
    feature = "cubecl_runtime",
    not(target_os = "macos")
))]
pub mod prefill_cuda_full;

// Tree-verify driver over the S4a tree-mask kernels.
#[cfg(all(feature = "speculative_tree_verify", feature = "ternary_gemm_batched"))]
pub mod ternary_tree_verify_driver;

// Hybrid layer dispatcher (deltanet_inference-gated internals).
pub mod hybrid_dispatch;

// VRAM pre-flight budget checks (the forward's construction gate). Gate
// TIGHTENED from the home crate's bare `cubecl_runtime` to include
// ternary_gemv: the budget reads ternary_weights + the forward's SPEC_MAX_K
// (both ternary-gated) and its consumer is the ternary forward itself
// (Plan 610 S4b rider — the home posture always carried the ternary chain
// through default-feature unification).
#[cfg(all(feature = "cubecl_runtime", feature = "ternary_gemv"))]
pub mod vram_budget;

// Weight readback + manifest (the forward's freeze/thaw diagnostics).
#[cfg(all(feature = "cubecl_runtime", feature = "ternary_gemv"))]
pub mod weight_readback;

// Semantic-state readback (the Issue 994 probe family's manifest).
#[cfg(all(feature = "cubecl_runtime", feature = "ternary_gemv"))]
pub mod state_readback;

// Dual ANE/GPU hybrid prefill (Issue 726; moved with the family — the
// forward's 125 ane_prefill cfg sites reach it as `crate::ane_prefill`).
#[cfg(feature = "ane_prefill")]
pub mod ane_prefill;

// Raw cudarc kernel wrappers (nvrtc-compiled CUDA sources). The backward
// (gradient) half stays engine-side: riir-gpu's `cudarc_backward_kernels`.
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
pub mod cudarc_kernels;
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
pub use cudarc_kernels::{
    AttentionKernels, AttentionScoreMmaKernels, BmthHeadCuda, CudarcKernelError, DeltanetKernels,
    ElementwiseKernels, EmbeddingDequantKernels, LoraDecodeKernels, QvLoraGpuCudarc,
    SPLITGQA_QG_ROWS_MAX_P,
};

// The qwen38 dense cudarc forward family (Issue 742; CUDA-only).
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
pub mod qwen38_dense_cudarc;
// Issue 1150 — the dense-qwen3.8 wgpu/Metal twin (the uzu/MLX same-model
// comparison unblock). Composes runtime-generic kernels + the Q4_K tiled GEMM.
#[cfg(feature = "qwen38_wgpu")]
pub mod gemm_q4k_tile_cubecl;
#[cfg(feature = "qwen38_wgpu")]
pub mod qwen38_dense_cubecl;
// Plan 622 T5.2/T5.3 — TokenGate pruned prefill + decode fold on the dense
// Metal lane (host composition over the forward's layer-range seams).
#[cfg(feature = "tokengate_dense_metal")]
pub mod qwen38_dense_pruned;
// Plan 622 T5.4 — TokenGate pruned prefill on the ternary staged lane (the
// census's league side; host composition over the Plan-623 stage seams +
// the stage rope-rows split). OPT-IN (lossy-surface law - never default).
#[cfg(feature = "tokengate_ternary_cuda")]
pub mod ternary_pruned;
// Issue 1260 T1 legs (3)/(4) — the looped-adapter mount (LoRA banks are
// unconditional lane vocabulary; the adapter upload + session ride
// `loop_adapter`).
#[cfg(feature = "qwen38_wgpu")]
pub mod loop_rows_cubecl;
#[cfg(feature = "qwen38_wgpu")]
pub mod qwen38_loop_lora;
// Plan 630 / Issue 1201 T2 — the FlashStates lane's device range-copy
// (KV capture staging + GDN boundary-capture arena slots; restore rides
// the existing KV fill kernel). Issue 1324 T2a: `dense_async` implies
// `cubecl_runtime`; widen the gate to cover the async staging copies.
#[cfg(any(feature = "qwen38_wgpu", feature = "dense_async"))]
pub mod copy_range_cubecl;
// Issue 1201 T2 — the Metal twin of the 742 T4 single-stream prefix
// cache (same contract over the wgpu forward's checkpoint/restore; the
// full-state divergence disclosed in the module doc). The A0+ arm's
// substrate.
#[cfg(feature = "qwen38_wgpu")]
pub mod qwen38_prefix_cache_cubecl;
// Issue 1150 follow-up 2 — the dense Metal GDN chunked-scan route (the
// Issue-734-T4 chunkwise family's first wiring; opt-in, lossy-class —
// see the module's numerics disclosure).
#[cfg(feature = "qwen38_wgpu")]
pub mod qwen38_gdn_chunked_route;
// Issue 1174 — the free-running ablation instrument (bench 944's named
// next step): per-class kernel-skip cells over the prefill pass, no
// serialization anywhere. Measurement-only; pure class taxonomy + env
// parse — no GPU dep.
#[cfg(feature = "qwen38_wgpu")]
pub mod qwen38_ablate;
// Issue 1172 — the GDN-bucket GPU-timestamp census (the bench-942 record's
// named instrument; diagnostic-only, zero in-pass syncs). macOS +
// metal_tensor_gemm.
#[cfg(all(
    feature = "qwen38_wgpu",
    feature = "metal_tensor_gemm",
    target_os = "macos"
))]
pub mod qwen38_gdn_census;
// Issue 1150 follow-up 3 — the Q6_K in-kernel-dequant tail GEMV (the
// tail_logits lane; opt-in behind RIIR_QWEN38_LMHEAD_Q6K, promote-only).
#[cfg(feature = "qwen38_wgpu")]
pub mod gemv_q6k_cubecl;
// Issue 1243 — Q5_K/IQ4_XS/Q8_0 weights kept packed for decode; opt-in behind
// RIIR_QWEN38_AFFINE32=1.
#[cfg(feature = "qwen38_wgpu")]
pub mod gemv_affine32_cubecl;
pub mod qwen38_dflash2;
// Issue 1186 T1 — the CQ3 never-unpack GEMV prototype (Cactus whole-model
// quant, Research 657 §A3 / katgpt-rs issue 987 lead A3): the CPU fixture
// lane for the qwen3.8 dense league cell — deterministic structured
// rotation (FWHT rides katgpt-core::meld's normalized Walsh–Hadamard,
// substrate-first) + per-(g,b) Lloyd–Max codebook trained on synthetic
// unit vectors + fused-LUT GEMV arms. `gemv_f32_lut` is BIT-EXACT vs
// reference dequant + plain matmul (the G1 fixture pins to_bits equality);
// `gemv_i8_sdot` is the phone-kernel shape under a pinned measured
// tolerance. GPTQ Hessian residual is DEFERRED to T2 (consumes the same
// calibration samples the matched-calibration arm fits). Opt-in until the
// T3 league cell's GOAT gate; never in `production` before that.
#[cfg(feature = "cq3")]
pub mod qwen38_cq3;
// Issue 1186 T2b serving half — the b-bit packed (device-shaped)
// representation + the CQ3ART1 container reader/writer (the format's
// single authority; the cq3_quantize bin writes through it) + the
// blake3 sidecar verify. Gated with the recipe module.
#[cfg(feature = "cq3")]
pub mod qwen38_cq3_serving;
// Issue 1186 T3 serving src/ arm — the CubeCL kernels (act-prep + GEMV
// plane/tiled + batched prefill shape) and the Cq3Handle device lane.
// Opt-in `cq3` + `cubecl_runtime`; never in `production` before the T3 GOAT.
#[cfg(all(feature = "cq3", feature = "cubecl_runtime"))]
pub mod qwen38_cq3_gpu;
// Issue 1186 item (d) — the CQ3 cudarc twin (the raw-CUDA kernel mirror;
// the 4090 lane's decode GEMV). Non-macOS only, like the dense cudarc
// forward it rides beside; opt-in `cq3_cuda` implies `cq3` + the cudarc
// family. The CubeCL arm stays the Metal/bit-exactness reference — this
// module's battery pins tiled parity vs the HOST form.
#[cfg(all(feature = "cq3_cuda", not(target_os = "macos")))]
pub mod qwen38_cq3_cudarc;
// Issue 1186 T2b — the capture sinks + ledger (plan 629). Gated with its
// sole consumer (`cq3_calibrate` implies `cq3`): the serving build
// compiles none of it (the zero-cost posture).
#[cfg(feature = "cq3_calibrate")]
pub mod qwen38_cq3_capture;
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
pub mod qwen38_dflash2_gpu;
// Plan 614 Phase 2 — the keyed spec-decode lane: the pure decision layer is
// always-on (M3-testable); the cudarc loop composition rides `qwen38_spec`
// (implies ternary_gemv_cuda_raw; CUDA-only like its target).
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
pub mod qwen38_prefix_cache;
// Plan 630 / Issue 1201 T1 — the FlashStates cell's deterministic trace
// generator (device-free; the digest half rides blake3). Feature-gated
// so the default serving tree carries zero extra deps.
#[cfg(feature = "flashstates_tracegen")]
pub mod flashstates_tracegen;
// Plan 630 / Issue 1201 T2 — the FlashStates multi-session manager (the
// radix-indexed shared state pool over the named substrate). Same
// feature-family posture as the tracegen lane.
#[cfg(feature = "flashstates_multi")]
pub mod flashstates_multisession;
pub mod qwen38_spec;
#[cfg(all(feature = "qwen38_spec", not(target_os = "macos")))]
pub mod qwen38_spec_cudarc;
#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
pub mod qwen38_verify_mma;
// Issue 1179 — the qwen3.8 specdec lane's shared half: the uzu DFlash
// speculator consumed as a frozen vendor artifact (loader + CPU f32 draft;
// the T1 harness bin composes it with the dense wgpu target + the keyed
// accept above). Opt-in `qwen38_specdec`.
#[cfg(feature = "qwen38_specdec")]
pub mod qwen38_specdec;
// Issue 1183 — the DSpine b16 draft model (tencent/Qwen3.8-27B-DSpine-b16,
// blake3 53d18516… at load): the CPU oracle — loader + block forward + code
// bridge + serial refinement tail, op-for-op the vendor MLX reference
// (.raw/dspine pin 6450af7) with the bf16 rounding points explicit. Opt-in
// `qwen38_dspine` (implies qwen38_specdec); feature-off compiles to nothing.
// Weights never committed (A1/A8); ReplaySSM is the 1179 verify loop's half.
#[cfg(feature = "qwen38_dspine")]
pub mod qwen38_dspine;
