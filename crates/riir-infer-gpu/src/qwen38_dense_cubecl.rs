//! Dense qwen3.8 (qwen35 arch, GDN hybrid) forward on the CubeCL/wgpu runtime —
//! the Metal twin of `qwen38_dense_cudarc` (Issue 1150).
//!
//! Why: uzu and MLX are Apple-silicon-only; the only same-model comparisons our
//! engine can ever run against them require a Metal qwen3.8 path. The CUDA
//! forward (cfg not(macos)) is the bit-parity REFERENCE, not the port target —
//! this module composes the existing runtime-generic kernels (GDN, attention,
//! norms) with a new Q4_K tiled GEMM (`gemm_q4k_tile_cubecl`), accepting an
//! f32-activation GEMM class (no int8 activation quant) documented as a
//! numerics divergence from the cudarc W4A8 path.
//!
//! Config parse is deliberately self-contained (mirrors
//! `Qwen38DenseConfig::from_gguf`, same `qwen35.*` keys) so the 9k-line CUDA
//! lane is untouched — the DRY fold (shared common module) is Issue 1150's
//! follow-up once both paths are verified.
//!
//! Weight residency: layer matrices stay packed Q4_K (`Q4KHandle`, dequant
//! in-kernel); `token_embd` (Q4_K) and `output` lm_head (Q6_K) dequant to f32
//! on the host at load (5 GB each — the ternary lane's lm_head precedent) and
//! serve through the f32 `GemvCubeCL` / gather kernels.
//!
//! # Numerics class
//!
//! All activations f32; attention scale 1/√256 applied after the dot; GDN read
//! scale 1/√128; argmax first-index. GEMV/GEMM = f32 × dequant (MORE precise
//! than the cudarc int8-activation path, never bit-equal to it). End-to-end
//! acceptance = greedy-argmax parity vs llama.cpp on the same GGUF + the GEMM
//! unit G1, not bit-parity with the CUDA lane.
//!
//! # Prefill state contract
//!
//! `ingest` walks `self.chunk`-token passes (multiple of 64): the chunked
//! conv1d (sliced 64-token sub-chunks — the public launcher is conv + ordered
//! carry-update, Issue 673), the multi-token recurrence and the KV fill advance
//! every state buffer exactly as sequential decode would; the ragged tail
//! (< chunk) runs through the decode path. Chunked-conv input and output are
//! SEPARATE buffers — an in-place launch races the conv window reads against
//! the output writes (the ternary lane's swap pattern).

use std::path::Path;

use cubecl::prelude::ComputeClient;
use cubecl::server::Handle;

use riir_infer_core::gguf_loader::{GgmlType, GgufFile};
use riir_infer_core::quant::affine32::Affine32;

use crate::cubecl_runtime::ActiveRuntime;
use crate::gemv_affine32_cubecl::{self, Affine32Handle};
use crate::gemv_q4k_cubecl::Q4KHandle;
use crate::readback_fence::{check_logits, checked_bytes, checked_f32};

/// Layer kinds: GDN (deltanet) vs full attention — pattern from
/// `qwen35.full_attention_interval`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen38WgpuLayerType {
    Deltanet,
    Attention,
}

/// Mirrors `Qwen38DenseConfig` (qwen38_dense_cudarc.rs:2201) — same `qwen35.*`
/// metadata keys, self-contained by design (module doc).
#[derive(Clone, Debug)]
pub struct Qwen38WgpuConfig {
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub mlp_hidden: usize,
    pub n_k_heads: usize,
    pub n_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub d_inner: usize,
    pub conv_kernel: usize,
    pub rotary_dim: usize,
    pub rope_theta: f32,
    pub interval: usize,
    pub vocab_size: usize,
    pub layer_types: Vec<Qwen38WgpuLayerType>,
}

impl Qwen38WgpuConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let arch = gguf
            .architecture()
            .ok_or("config: missing GGUF architecture")?
            .to_string();
        if arch != "qwen35" {
            return Err(format!("config: expected qwen35 arch, got {arch}"));
        }
        let need = |key: &str| -> Result<u64, String> {
            gguf.metadata_u64(key)
                .ok_or_else(|| format!("config: missing metadata {key}"))
        };
        let n_embd = need("qwen35.embedding_length")? as usize;
        let block_count = need("qwen35.block_count")? as usize;
        let nextn = need("qwen35.nextn_predict_layers").unwrap_or(0) as usize;
        let n_layer = block_count - nextn;
        let n_head = need("qwen35.attention.head_count")? as usize;
        let n_kv_head = need("qwen35.attention.head_count_kv")? as usize;
        let head_dim = need("qwen35.attention.key_length")? as usize;
        let rms_norm_eps = gguf
            .metadata_f64("qwen35.attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-6) as f32;
        let mlp_hidden = need("qwen35.feed_forward_length")? as usize;
        let n_v_heads = need("qwen35.ssm.time_step_rank")? as usize;
        let n_k_heads = need("qwen35.ssm.group_count")? as usize;
        let head_k_dim = need("qwen35.ssm.state_size")? as usize;
        let d_inner = need("qwen35.ssm.inner_size")? as usize;
        let conv_kernel = need("qwen35.ssm.conv_kernel").unwrap_or(4) as usize;
        let rotary = need("qwen35.rope.dimension_count").unwrap_or(0) as usize;
        let rotary_dim = if rotary == 0 { head_dim } else { rotary };
        let rope_theta = gguf
            .metadata_f64("qwen35.rope.freq_base")
            .unwrap_or(10_000.0) as f32;
        let interval = need("qwen35.full_attention_interval").unwrap_or(4) as usize;
        let head_v_dim = d_inner / n_v_heads;

        let mut layer_types = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            layer_types.push(if (i + 1) % interval == 0 {
                Qwen38WgpuLayerType::Attention
            } else {
                Qwen38WgpuLayerType::Deltanet
            });
        }

        // GGUF dims are ne-order (fastest first): token_embd is [n_embd, vocab].
        // The first element is n_embd — the vocab is the PRODUCT over the rest.
        let info = gguf
            .tensor_info("token_embd.weight")
            .ok_or("config: missing token_embd.weight")?;
        if info.shape.first() != Some(&n_embd) {
            return Err(format!(
                "config: token_embd.weight first dim {} != n_embd {n_embd}",
                info.shape.first().unwrap_or(&0)
            ));
        }
        let vocab_size: usize = info.shape.iter().product::<usize>() / n_embd;

        Ok(Self {
            n_embd,
            n_layer,
            n_head,
            n_kv_head,
            head_dim,
            rms_norm_eps,
            mlp_hidden,
            n_k_heads,
            n_v_heads,
            head_k_dim,
            head_v_dim,
            d_inner,
            conv_kernel,
            rotary_dim,
            rope_theta,
            interval,
            vocab_size,
            layer_types,
        })
    }

    /// GDN input-projection width: `[Q(n_k·head_k) | K(n_k·head_k) | V(n_v·head_v)]`.
    pub fn l_qkv_out(&self) -> usize {
        2 * self.n_k_heads * self.head_k_dim + self.n_v_heads * self.head_v_dim
    }
    /// Attention KV width per side (K or V): `n_kv_head · head_dim`.
    pub fn kvd(&self) -> usize {
        self.n_kv_head * self.head_dim
    }
}

/// Per-layer weights: Q4_K handles for the big matrices, f32 handles for the
/// small vectors. `Clone` so forward loops can take an owned copy by index
/// (avoids holding `&self.layers` across `&mut self` layer calls).
#[derive(Clone)]
pub struct Qwen38WgpuLayerWeights {
    pub kind: Qwen38WgpuLayerType,
    pub attn_norm: Handle,
    pub post_attention_norm: Handle,
    pub ffn_gate: QuantWeight,
    pub ffn_up: QuantWeight,
    pub ffn_down: QuantWeight,
    // GDN-only
    pub qkv: Option<QuantWeight>,
    pub z: Option<QuantWeight>,
    pub ssm_alpha: Option<QuantWeight>,
    pub ssm_beta: Option<QuantWeight>,
    pub ssm_conv1d: Option<Handle>,
    pub ssm_a: Option<Handle>,
    pub ssm_dt_bias: Option<Handle>,
    pub ssm_norm: Option<Handle>,
    pub ssm_out: Option<QuantWeight>,
    // Attention-only
    pub attn_q: Option<QuantWeight>,
    pub attn_k: Option<QuantWeight>,
    pub attn_v: Option<QuantWeight>,
    pub attn_output: Option<QuantWeight>,
    pub attn_q_norm: Option<Handle>,
    pub attn_k_norm: Option<Handle>,
}

/// Size (f32 elements) of every state buffer, per layer kind.
struct StateDims {
    gdn: usize,
    conv: usize,
    kv: usize,
}

impl Qwen38WgpuLayerWeights {
    fn has_gemm(&self) -> bool {
        let optional = [
            &self.qkv,
            &self.z,
            &self.ssm_alpha,
            &self.ssm_beta,
            &self.ssm_out,
            &self.attn_q,
            &self.attn_k,
            &self.attn_v,
            &self.attn_output,
        ];
        [&self.ffn_gate, &self.ffn_up, &self.ffn_down]
            .into_iter()
            .chain(optional.into_iter().flatten())
            .all(QuantWeight::has_gemm)
    }
}

/// Issue 1179 T1: which state slot a checkpoint row restores.
#[derive(Clone, Copy, Debug)]
pub enum StateKind {
    Gdn,
    Conv,
    KvKey,
    KvValue,
}

/// Issue 1179 T1: a full recurrent-state snapshot (see
/// [`Qwen38WgpuForward::checkpoint_state`]).
pub struct StateCheckpoint {
    rows: Vec<(usize, StateKind, Vec<u8>)>,
}

/// The forward. Construct with [`Qwen38WgpuForward::new`]; ingest prompts with
/// [`ingest`](Self::ingest); decode with [`forward_token`](Self::forward_token).
pub struct Qwen38WgpuForward {
    client: ComputeClient<ActiveRuntime>,
    pub config: Qwen38WgpuConfig,
    layers: Vec<Qwen38WgpuLayerWeights>,
    /// Some layer weight has no batched prefill kernel: ingest walks the
    /// decode path instead of the chunk path.
    decode_only: bool,
    /// Host-resident embedding table (Metal per-buffer limits forbid a 5 GB
    /// f32 wte buffer; embedding rows upload directly — 20 KB per decode
    /// token, ~10 MB per ingest chunk, both noise vs the weight stream).
    wte_host: Vec<f32>,
    /// lm_head in per-chunk f32 buffers (lm_chunk_rows rows each — under the
    /// Metal buffer limit); the tail GEMV runs per chunk into offset logits.
    lm_head_chunks: Vec<Handle>,
    lm_chunk_rows: usize,
    // Packed Q6_K tail (issue 1150 follow-up 3; non-empty iff
    // RIIR_QWEN38_LMHEAD_Q6K=1): per-chunk payload-word handles (52 u32
    // words per 256-value block — ql/qh/scales, no dead d bytes) + the f32
    // d sidecar. The f32 `lm_head_chunks` above stays EMPTY in this
    // posture (the 10.7 GB host dequant never runs).
    lm_head_q6k_chunks: Vec<Handle>,
    lm_head_q6k_d: Vec<Handle>,
    output_norm: Handle,
    /// Prompt-ingest chunk (tokens per batched pass); multiple of 64.
    chunk: usize,
    max_ctx: usize,
    // Scratch — batched (chunk) set.
    x_b: Handle,
    norm_x_b: Handle,
    tmp_b: Handle,
    qkv_b: Handle,
    conv_out_b: Handle,
    qkvx_exp_b: Handle,
    rec_b: Handle,
    rec_n_b: Handle,
    z_b: Handle,
    beta_b: Handle,
    decay_b: Handle,
    a_b: Handle,
    b_b: Handle,
    qg_b: Handle,
    q_b: Handle,
    gate_b: Handle,
    attn_out_b: Handle,
    k_b: Handle,
    v_b: Handle,
    gateup_b: Handle,
    up_b: Handle,
    hidden_b: Handle,
    logits_b: Handle,
    /// Issue 1170 half-B twins: f16 staging mirrors of the f32 activation
    /// buffers the prefill GEMMs read (norm_x_b / hidden_b / rec_n_b /
    /// attn_out_b). None unless `RIIR_QWEN38_DENSE_MM2D_F16ACT=1` armed the
    /// half-B posture at load; every GEMM call site stages through
    /// [`Self::gemm_input`], so twin-less postures pass f32 unchanged.
    norm_x_b_h: Option<Handle>,
    hidden_b_h: Option<Handle>,
    rec_n_b_h: Option<Handle>,
    attn_out_b_h: Option<Handle>,
    /// Issue 1171: the tensor-flash attention prefill, when the
    /// `RIIR_QWEN38_ATTN_TENSOR=1` env armed it (macOS + metal_tensor_gemm
    /// only). The prefill attention routes through it when the shape is
    /// [`MetalTensorAttentionPrefill::routable`], else the tiled CubeCL arm
    /// — the fallback guard stays even though p=512 chunks never miss it.
    /// Under the complement posture the field is always `None` (the
    /// constructor's cfg twin) — qwen38_wgpu-only must still construct.
    #[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
    attn_tensor: Option<crate::attention_prefill_metal_tensor::MetalTensorAttentionPrefill>,
    #[cfg(not(all(feature = "metal_tensor_gemm", target_os = "macos")))]
    attn_tensor: Option<()>,
    /// Issue 1172: the GDN-bucket GPU-timestamp census, when
    /// `RIIR_QWEN38_GDN_CENSUS=1` armed it (macOS + metal_tensor_gemm
    /// only). Marker passes on the shared in-order queue; reads at ingest
    /// end, one wait. Diagnostic-only — env-off = byte-identical (no
    /// census built, no samples taken).
    #[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
    census: Option<crate::qwen38_gdn_census::GdnCensus>,
    /// Issue 1174: the free-running ablation instrument, when
    /// `RIIR_QWEN38_ABLATE` armed it (or the bench bin's `--ablate-matrix`
    /// set it per cell via [`Self::set_ablate`]). Skipped classes launch
    /// NOTHING — the pass-wall delta per class is its free-running cost;
    /// outputs are bit-trashed by design (measurement-only). None = the
    /// production byte-path (one branch per launch site).
    ablate: Option<crate::qwen38_ablate::Ablate>,
    /// Issue 1186 T2b (plan 629): the CQ3 calibration capture session,
    /// `Some` only in the feature-gated driver (`cq3_calibrate`); every
    /// serving boot leaves it `None` and the tap sites cost one bool
    /// check (the census/ablate posture).
    #[cfg(feature = "cq3_calibrate")]
    cq3_capture: Option<crate::qwen38_cq3_capture::CaptureSession>,
    // Decode scratch.
    x: Handle,
    /// i1243 T3-d Design A: the capture staging buffer (`capture_count ×
    /// n_embd` f32), `Some` once a capture pass first runs. The captured
    /// post-layer residual rows are COPIED here device-side at each
    /// captured layer (`copy_range_f32_launch` — no host readback
    /// mid-stream; the 2026-12-25 bookings #9–#12 proved the mid-forward
    /// `read_one(self.x)` fails deterministically on this box while
    /// post-step reads (the logits probe) succeed), and the caller reads
    /// the whole staging ONCE after the step. Zero effect on every
    /// non-capture path (the harvest, serving, the deferred body).
    capture_staging: Option<Handle>,
    norm_x: Handle,
    tmp: Handle,
    qkv: Handle,
    qkv_exp: Handle,
    rec: Handle,
    z: Handle,
    beta: Handle,
    decay: Handle,
    a_raw: Handle,
    b_raw: Handle,
    qg: Handle,
    q: Handle,
    gate: Handle,
    attn_out: Handle,
    k: Handle,
    v: Handle,
    mlp_gate: Handle,
    mlp_up: Handle,
    mlp_hidden: Handle,
    logits: Handle,
    // State.
    gdn_states: Vec<Option<Handle>>,
    conv_states: Vec<Option<Handle>>,
    kv_key_caches: Vec<Option<Handle>>,
    kv_value_caches: Vec<Option<Handle>>,
    // Chunked-GDN route scratch (issue 1150 follow-up 2; Some iff
    // RIIR_QWEN38_GDN_CHUNKED=1 at build).
    gdn_chunk: Option<crate::qwen38_gdn_chunked_route::GdnChunkedScratch>,
    // Issue 1260 T1 leg (2): parked per-pass state sets (None = stock
    // single-set lane).
    pass_states: Option<PassStates>,
    // Issue 1260 T1 leg (4): the armed looped-adapter LoRA bank + its
    // (rank, delta) scratch, sized on first arm. None = stock lane.
    loop_lora: Option<std::sync::Arc<crate::qwen38_loop_lora::GpuLoraSet>>,
    loop_lora_scratch: Option<(Handle, Handle, usize, usize)>,
    // Plan 622 T5.2/T5.3 — the RoPE-position override (None = the stock
    // lane: rotation position == KV slot). Set only for the duration of one
    // `*_at` seam call; the pruned lane stores PACKED KV slots while every
    // row keeps its ORIGINAL rotation position.
    rope_rows: Option<Vec<usize>>,
    rope_decode_pos: Option<usize>,
    pos: usize,
}

/// One layer range's state handles, parked off the live vectors
/// (index = layer − range.start; the Some/None pattern mirrors the live set).
struct ParkedStates {
    gdn: Vec<Option<Handle>>,
    conv: Vec<Option<Handle>>,
    key: Vec<Option<Handle>>,
    value: Vec<Option<Handle>>,
}

/// Issue 1260 T1 leg (2) — per-pass state for a layer range. The ACTIVE
/// pass's handles live in the forward's own state vectors (so every kernel
/// site reads them unchanged); the other passes' sets are parked here.
/// Switching passes swaps handles — never a copy, never a host round-trip.
struct PassStates {
    range: std::ops::Range<usize>,
    active: usize,
    /// `parked[p]` = pass p's set while p is NOT active (`None` while active).
    parked: Vec<Option<ParkedStates>>,
}

fn f32_from_gguf(gguf: &GgufFile, name: &str) -> Result<Vec<f32>, String> {
    let info = gguf
        .tensor_info(name)
        .ok_or_else(|| format!("weights: missing {name}"))?;
    let bytes = gguf
        .tensor_slice(name)
        .ok_or_else(|| format!("weights: no data for {name}"))?;
    let n = info.n_elements();
    match info.ggml_type {
        GgmlType::F32 => Ok(bytemuck::cast_slice(bytes)[..n].to_vec()),
        GgmlType::F16 => {
            let pairs: &[u16] = bytemuck::cast_slice(bytes);
            Ok(pairs[..n]
                .iter()
                .map(|&b| f32::from(half::f16::from_bits(b)))
                .collect())
        }
        GgmlType::BF16 => {
            let pairs: &[u16] = bytemuck::cast_slice(bytes);
            Ok(pairs[..n]
                .iter()
                .map(|&b| f32::from(half::bf16::from_bits(b)))
                .collect())
        }
        other => Err(format!(
            "weights: {name} is {other:?}, expected F32/F16/BF16"
        )),
    }
}

fn upload_f32(client: &ComputeClient<ActiveRuntime>, v: &[f32]) -> Handle {
    client.create_from_slice(bytemuck::cast_slice(v))
}

/// A layer weight matrix: packed Q4_K (dequant in-kernel), f32 (Q6_K
/// tensors host-dequanted for v1 — the cudarc `QuantW { q4 }` pattern; the
/// Q6K-native GPU kernel is the Issue-1150 follow-up), or dense f16 (the
/// `RIIR_QWEN38_DENSE_MM2D=1` arm: host-dequanted once at load, uploaded as
/// f16 bit patterns, dispatched through the raw-Metal matmul2d path — 16 bpw
/// vs Q4_K's ~4.5, the posture's disclosed memory/bandwidth trade).
#[derive(Clone)]
pub enum QuantWeight {
    Q4(Q4KHandle),
    /// Issue 1178 T2b price cell: the plain handle stays for `gemm()`
    /// (prefill), the lane-sliced twin serves decode `gemv()`. Behind
    /// `q4k_lanesliced_decode_gemv`; memory ≈ 1.44× quant weights.
    #[cfg(feature = "q4k_lanesliced_decode_gemv")]
    Q4LS {
        q4: Q4KHandle,
        ls: crate::gemv_q4k_lanesliced_cubecl::LaneSlicedQ4KHandle,
    },
    F32(Handle, usize, usize), // handle, m, n
    F16(Handle, usize, usize), // handle (u16 f16 bit patterns), m, n
    /// Issue 1300/1150: the packed Q6_K layer route — the tail GEMV's
    /// proven payload/dsc repack, shape-generic `GemvQ6KCubeCL` at the
    /// decode `gemv()`. The v1 F32 trade materialized EVERY Q6_K layer
    /// tensor host-side (~107 GB f32 at the 27B Q6 checkpoint — the
    /// low-swap kills on amo and the bmo crawl were this, not the
    /// readback); packed stays at ~8.1 B/elem and dequants in-kernel.
    /// `gemm()` (multi-token prefill) refuses loud: no packed-Q6 gemm
    /// kernel exists (the 1150 gemm follow-up). Demote to the incumbent
    /// f32 arm with `RIIR_QWEN38_LAYER_Q6K=0`.
    Q6 {
        w: Handle,
        d_sc: Handle,
        m: usize,
        n: usize,
    },
    /// Issue 1243: `Q5_K`, `IQ4_XS` and `Q8_0` kept packed (opt-in,
    /// `RIIR_QWEN38_AFFINE32=1`). Decode only, like `Q6`.
    Affine32(Affine32Handle),
    /// Issue 1186 T3 — the CQ3 never-unpack arm (opt-in `cq3`; never in
    /// `production` before the league cell's GOAT). One handle per tensor;
    /// decode routes the plane kernel, prefill the batched GEMV-shape
    /// (option (i), disclosed), `RIIR_QWEN38_CQ3_TILED=1` the to_bits
    /// parity arm.
    #[cfg(feature = "cq3")]
    Cq3(crate::qwen38_cq3_gpu::Cq3Handle),
}

/// The decoded deletion mask handed to the load route (Issue 1208 T2/T4
/// Metal arm). A zero-sized placeholder without the feature so the load
/// body stays ONE body — the constructor refuses an artifact loudly in
/// that posture (the issue-192 refusal shape, rebuild command named).
#[cfg(feature = "deletion_mask")]
type LoadedMask = riir_infer_core::adapter::mask_codec::DecodedMask;
#[cfg(not(feature = "deletion_mask"))]
#[derive(Clone, Copy)]
struct LoadedMask;

/// BLAKE3 over the raw GGUF bytes — the deletion-mask base binding for
/// the qwen38 load route (Issue 1208 T2/T4). Streaming, 64 KiB chunks;
/// runs ONCE per masked load, never per tensor.
#[cfg(feature = "deletion_mask")]
pub fn gguf_file_blake3(path: &std::path::Path) -> Result<[u8; 32], String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).map_err(|e| format!("open: {e}"))?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|e| format!("read: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(*hasher.finalize().as_bytes())
}

/// Host-dequant one Q4_K / Q6_K / Q8_0 tensor to a plain f32 row-major
/// matrix — the shared body of both load postures (the packed variants
/// keep the blocks; the f16 posture rounds this to f16 next). When a
/// deletion mask is mounted, its section for `name` is applied to the
/// host slice BEFORE the caller uploads (Issue 1208 T2/T4 Metal arm) —
/// one upload route, so masked-forward ≡ elementwise-zeroed-forward is
/// byte-constructive.
fn dequant_host_f32(
    gguf: &GgufFile,
    name: &str,
    m: usize,
    n: usize,
    mask: Option<&LoadedMask>,
) -> Result<Vec<f32>, String> {
    let host = dequant_host_f32_raw(gguf, name, m, n)?;
    #[cfg(feature = "deletion_mask")]
    let host = {
        let mut host = host;
        if let Some(mask) = mask {
            let zeroed =
                riir_infer_core::adapter::f32_apply::apply_mask_section_f32(mask, name, &mut host)
                    .map_err(|e| format!("mask: {name}: {e}"))?;
            if zeroed > 0 {
                eprintln!("[i1208] {name}: {zeroed} weights zeroed at load");
            }
        }
        host
    };
    #[cfg(not(feature = "deletion_mask"))]
    {
        let _ = (mask, name);
    }
    Ok(host)
}

fn dequant_host_f32_raw(
    gguf: &GgufFile,
    name: &str,
    m: usize,
    n: usize,
) -> Result<Vec<f32>, String> {
    let info = gguf
        .tensor_info(name)
        .ok_or_else(|| format!("weights: missing {name}"))?;
    let bpr = n / 256;
    match info.ggml_type {
        GgmlType::Q4_K => {
            let blocks = gguf
                .q4k_tensor_blocks(name)
                .map_err(|e| format!("weights: {name}: {e}"))?;
            let expect = m * bpr;
            if blocks.len() != expect {
                return Err(format!(
                    "weights: {name} has {} blocks, expected {expect} ({m}x{n})",
                    blocks.len()
                ));
            }
            let mut host = vec![0.0f32; m * n];
            let mut row = vec![0.0f32; n];
            for r in 0..m {
                riir_infer_core::quant::q4k::dequantize_row_q4_k(
                    &blocks[r * bpr..(r + 1) * bpr],
                    &mut row,
                );
                host[r * n..(r + 1) * n].copy_from_slice(&row);
            }
            Ok(host)
        }
        GgmlType::Q6_K => {
            let blocks = gguf
                .q6k_tensor_blocks(name)
                .map_err(|e| format!("weights: {name}: {e}"))?;
            if blocks.len() != m * bpr {
                return Err(format!(
                    "weights: {name} has {} blocks, expected {} ({m}x{n})",
                    blocks.len(),
                    m * bpr
                ));
            }
            let mut host = vec![0.0f32; m * n];
            let mut row = vec![0.0f32; n];
            for r in 0..m {
                riir_infer_core::quant::q6k::dequantize_row_q6_k(
                    &blocks[r * bpr..(r + 1) * bpr],
                    &mut row,
                );
                host[r * n..(r + 1) * n].copy_from_slice(&row);
            }
            Ok(host)
        }
        GgmlType::Q8_0 => {
            // The i701 lane: the 0.8B Q8_0 screen model — host-dequant to
            // f32 (the dense route; the F16ACT arm's cast applies the same
            // way). Read-only dequant, no new kernel, no posture change.
            let host = gguf
                .dequant_f16_to_f32(name)
                .map_err(|e| format!("weights: {name}: {e}"))?;
            if host.len() != m * n {
                return Err(format!(
                    "weights: {name}: {} floats, expected {} ({m}x{n})",
                    host.len(),
                    m * n
                ));
            }
            Ok(host)
        }
        GgmlType::Q5_K => {
            // The QDA mixed-storage attn subsets (blk.3.attn_q is Q5_K in the
            // Q4 file): host-dequant to f32 — the same disclosed trade
            // (Issue 1243 re-fire #3, 2026-12-03).
            let blocks = gguf
                .q5k_tensor_blocks(name)
                .map_err(|e| format!("weights: {name}: {e}"))?;
            if blocks.len() != m * bpr {
                return Err(format!(
                    "weights: {name} has {} blocks, expected {} ({m}x{n})",
                    blocks.len(),
                    m * bpr
                ));
            }
            let mut host = vec![0.0f32; m * n];
            let mut row = vec![0.0f32; n];
            for r in 0..m {
                riir_infer_core::quant::q5k::dequantize_row_q5_k(
                    &blocks[r * bpr..(r + 1) * bpr],
                    &mut row,
                );
                host[r * n..(r + 1) * n].copy_from_slice(&row);
            }
            Ok(host)
        }
        GgmlType::Q3_K => {
            // The unsloth UD recipe's two main-stream Q3_K tensors: the same
            // host-dequant trade as the Q5_K arm above (Issue 1272 UD-pair
            // re-fire, 2026-12-09 — the census main shows Q3_K=2, everything
            // else already covered).
            let blocks = gguf
                .q3k_tensor_blocks(name)
                .map_err(|e| format!("weights: {name}: {e}"))?;
            if blocks.len() != m * bpr {
                return Err(format!(
                    "weights: {name} has {} blocks, expected {} ({m}x{n})",
                    blocks.len(),
                    m * bpr
                ));
            }
            let mut host = vec![0.0f32; m * n];
            let mut row = vec![0.0f32; n];
            for r in 0..m {
                riir_infer_core::quant::q3k::dequantize_row_q3_k(
                    &blocks[r * bpr..(r + 1) * bpr],
                    &mut row,
                );
                host[r * n..(r + 1) * n].copy_from_slice(&row);
            }
            Ok(host)
        }
        GgmlType::IQ4_XS => {
            // The QDA checkpoints' mixed-storage subsets (82 of 866 tensors
            // in the Q4 file): host-dequant to f32 — the Q8_0 i701 lane's
            // trade (read-only dequant, no new kernel, no posture change;
            // Issue 1243 re-fire #3 unblock, 2026-12-03).
            let blocks = gguf
                .iq4xs_tensor_blocks(name)
                .map_err(|e| format!("weights: {name}: {e}"))?;
            if blocks.len() != m * bpr {
                return Err(format!(
                    "weights: {name} has {} blocks, expected {} ({m}x{n})",
                    blocks.len(),
                    m * bpr
                ));
            }
            let mut host = vec![0.0f32; m * n];
            let mut row = vec![0.0f32; n];
            for r in 0..m {
                riir_infer_core::quant::iq4xs::dequantize_row_iq4_xs(
                    &blocks[r * bpr..(r + 1) * bpr],
                    &mut row,
                );
                host[r * n..(r + 1) * n].copy_from_slice(&row);
            }
            Ok(host)
        }
        GgmlType::IQ4_NL => {
            // The unsloth UD recipe's minorities (9 of the main stream):
            // host-dequant to f32, the same trade as the IQ4_XS arm above
            // (Issue 1272 standing IQ lane, 2026-12-09).
            let bpr_nl = n / riir_infer_core::quant::iq4nl::QK4_NL;
            let blocks = gguf
                .iq4nl_tensor_blocks(name)
                .map_err(|e| format!("weights: {name}: {e}"))?;
            if blocks.len() != m * bpr_nl {
                return Err(format!(
                    "weights: {name} has {} blocks, expected {} ({m}x{n})",
                    blocks.len(),
                    m * bpr_nl
                ));
            }
            let mut host = vec![0.0f32; m * n];
            let mut row = vec![0.0f32; n];
            for r in 0..m {
                riir_infer_core::quant::iq4nl::dequantize_row_iq4_nl(
                    &blocks[r * bpr_nl..(r + 1) * bpr_nl],
                    &mut row,
                );
                host[r * n..(r + 1) * n].copy_from_slice(&row);
            }
            Ok(host)
        }
        GgmlType::IQ3_S => {
            // The unsloth UD recipe's minorities (2 of the main stream):
            // host-dequant to f32, the same trade as the IQ4_XS arm above
            // (Issue 1272 standing IQ lane, 2026-12-09).
            let blocks = gguf
                .iq3s_tensor_blocks(name)
                .map_err(|e| format!("weights: {name}: {e}"))?;
            if blocks.len() != m * bpr {
                return Err(format!(
                    "weights: {name} has {} blocks, expected {} ({m}x{n})",
                    blocks.len(),
                    m * bpr
                ));
            }
            let mut host = vec![0.0f32; m * n];
            let mut row = vec![0.0f32; n];
            for r in 0..m {
                riir_infer_core::quant::iq3s::dequantize_row_iq3_s(
                    &blocks[r * bpr..(r + 1) * bpr],
                    &mut row,
                );
                host[r * n..(r + 1) * n].copy_from_slice(&row);
            }
            Ok(host)
        }
        other => Err(format!(
            "weights: {name} is {other:?} - expected Q4_K or Q6_K (the Q4_K_M \
             recipe mixes both; Q6K-native GPU kernels are the Issue-1150 \
             follow-up)"
        )),
    }
}

/// Issue 1243 T5-p1 — row-wise host dequant of an OWNED Q6_K blocks
/// buffer (the scale-clip route's patched blocks — they came from the
/// clip-requant, not from the mmap, so they are uploaded from this f32
/// form). Same per-row decode as `dequant_host_f32_raw`'s Q6_K arm.
#[cfg(feature = "scale_clip")]
fn dequant_q6k_blocks_f32(
    blocks: &[riir_infer_core::quant::q6k::BlockQ6K],
    m: usize,
    n: usize,
) -> Vec<f32> {
    let bpr = n / 256;
    assert!(
        blocks.len() == m * bpr,
        "dequant_q6k_blocks_f32: {} blocks, expected {} ({m}x{n})",
        blocks.len(),
        m * bpr
    );
    let mut host = vec![0.0f32; m * n];
    let mut row = vec![0.0f32; n];
    for r in 0..m {
        riir_infer_core::quant::q6k::dequantize_row_q6_k(&blocks[r * bpr..(r + 1) * bpr], &mut row);
        host[r * n..(r + 1) * n].copy_from_slice(&row);
    }
    host
}

/// Only the dense-f16 posture (`from_gguf_f16`) uploads f16 bit patterns;
/// gated with its sole caller so non-macOS builds carry no dead item.
#[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
fn upload_f16_bits(client: &ComputeClient<ActiveRuntime>, host: &[f32]) -> Handle {
    let bits: Vec<u16> = host
        .iter()
        .map(|&x| half::f16::from_f32(x).to_bits())
        .collect();
    client.create_from_slice(bytemuck::cast_slice(&bits))
}

/// Issue 1300: the packed Q6_K layer arm is default-on (the v1 F32 trade
/// materializes every Q6_K layer tensor host-side and OOM-kills at 27B
/// scale); `RIIR_QWEN38_LAYER_Q6K=0` demotes to the incumbent f32 arm
/// (exact-literal demote law).
fn layer_q6k_packed() -> bool {
    std::env::var("RIIR_QWEN38_LAYER_Q6K").as_deref() != Ok("0")
}

/// Issue 1243: keep `Q5_K`/`IQ4_XS`/`Q8_0` layer weights packed instead of
/// expanding them to f32 (exact literal `1`; off = the f32 arm).
fn affine32_packed() -> bool {
    std::env::var("RIIR_QWEN38_AFFINE32").as_deref() == Ok("1")
}

impl QuantWeight {
    /// Whether [`Self::gemm`] has a kernel for this form.
    fn has_gemm(&self) -> bool {
        !matches!(self, QuantWeight::Q6 { .. } | QuantWeight::Affine32(_))
    }

    /// The packed form of `name`, or `None` when its type or width has none.
    fn affine32(
        client: &ComputeClient<ActiveRuntime>,
        gguf: &GgufFile,
        name: &str,
        ggml_type: GgmlType,
        m: usize,
        n: usize,
    ) -> Result<Option<Self>, String> {
        if !n.is_multiple_of(gemv_affine32_cubecl::STRIDE) {
            return Ok(None);
        }
        let packed = match ggml_type {
            GgmlType::Q5_K => gguf.q5k_tensor_blocks(name).map(Affine32::from_blocks),
            GgmlType::IQ4_XS => gguf.iq4xs_tensor_blocks(name).map(Affine32::from_blocks),
            GgmlType::Q8_0 => gguf.q8_0_tensor_blocks(name).map(Affine32::from_blocks),
            _ => return Ok(None),
        }
        .map_err(|e| format!("weights: {name}: {e}"))?;
        Affine32Handle::upload(client, &packed, m, n)
            .map(|h| Some(QuantWeight::Affine32(h)))
            .map_err(|e| format!("weights: {name}: {e}"))
    }

    fn from_gguf(
        client: &ComputeClient<ActiveRuntime>,
        gguf: &GgufFile,
        name: &str,
        m: usize,
        n: usize,
        mask: Option<&LoadedMask>,
    ) -> Result<Self, String> {
        let info = gguf
            .tensor_info(name)
            .ok_or_else(|| format!("weights: missing {name}"))?;
        // A mask zeroes host-side f32 values, so masked loads stay f32.
        if mask.is_none()
            && affine32_packed()
            && let Some(w) = Self::affine32(client, gguf, name, info.ggml_type, m, n)?
        {
            return Ok(w);
        }
        match info.ggml_type {
            GgmlType::Q4_K => {
                let blocks = gguf
                    .q4k_tensor_blocks(name)
                    .map_err(|e| format!("weights: {name}: {e}"))?;
                let expect = m * (n / 256);
                if blocks.len() != expect {
                    return Err(format!(
                        "weights: {name} has {} blocks, expected {expect} ({m}x{n})",
                        blocks.len()
                    ));
                }
                let q4 = Q4KHandle::from_blocks(client, blocks, m, n);
                #[cfg(feature = "q4k_lanesliced_decode_gemv")]
                {
                    // The repack consumes the blocks again (a second pass over
                    // the same bytes — the borrow above moved them into the
                    // handle; re-fetch for the sliced twin).
                    let blocks2 = gguf
                        .q4k_tensor_blocks(name)
                        .map_err(|e| format!("weights: {name}: {e}"))?;
                    let ls = crate::gemv_q4k_lanesliced_cubecl::LaneSlicedQ4KHandle::from_blocks(
                        client, blocks2, m, n,
                    );
                    // Engagement proof (the Issue-1124 T1.5 lesson): the price
                    // cell's log must show the twin was constructed — the
                    // decode gemv() match is exhaustive on Q4LS, so
                    // construction ⇒ routing. Load-time-only cost.
                    eprintln!("[1178 T2b] lane-sliced Q4 decode twin armed (m={m}, n={n})");
                    return Ok(QuantWeight::Q4LS { q4, ls });
                }
                #[allow(unreachable_code)]
                Ok(QuantWeight::Q4(q4))
            }
            GgmlType::Q6_K if mask.is_none() && layer_q6k_packed() => {
                // Issue 1300/1150: the packed layer route. The v1 F32 trade
                // materialized EVERY Q6_K layer tensor host-side (~107 GB f32
                // at the 27B Q6 checkpoint — the low-swap kills on amo and
                // the bmo crawl were this, not the readback); packed stays at
                // ~8.1 B/elem and dequants in-kernel.
                let blocks = gguf
                    .q6k_tensor_blocks(name)
                    .map_err(|e| format!("weights: {name}: {e}"))?;
                let bpr = n / 256;
                if blocks.len() != m * bpr {
                    return Err(format!(
                        "weights: {name} has {} blocks, expected {} ({m}x{n})",
                        blocks.len(),
                        m * bpr
                    ));
                }
                let (payload, d_sc) = crate::gemv_q6k_cubecl::repack_q6k_payload(blocks, m);
                eprintln!(
                    "[i1300] Q6_K layer packed (m={m}, n={n}): in-kernel dequant; \
                     RIIR_QWEN38_LAYER_Q6K=0 restores the f32 arm"
                );
                Ok(QuantWeight::Q6 {
                    w: client.create_from_slice(bytemuck::cast_slice(&payload)),
                    d_sc: client.create_from_slice(bytemuck::cast_slice(&d_sc)),
                    m,
                    n,
                })
            }
            // The incumbent v1 arm: host-dequant to f32 (the deletion-mask
            // lanes' only route — the mask applies to the host slice before
            // upload; RIIR_QWEN38_LAYER_Q6K=0 demotes here explicitly).
            GgmlType::Q6_K => Ok(QuantWeight::F32(
                upload_f32(client, &dequant_host_f32(gguf, name, m, n, mask)?),
                m,
                n,
            )),
            GgmlType::Q8_0 => Ok(QuantWeight::F32(
                upload_f32(client, &dequant_host_f32(gguf, name, m, n, mask)?),
                m,
                n,
            )),
            // The QDA mixed-storage subsets + the unsloth UD minorities:
            // host-dequant to f32 (the Q8_0 arm's trade; Issue 1243 re-fire
            // #3 unblock + the i1272 standing IQ lane). Q5_K + IQ4_XS +
            // IQ4_NL + IQ3_S all land here.
            GgmlType::Q5_K
            | GgmlType::Q3_K
            | GgmlType::IQ4_XS
            | GgmlType::IQ4_NL
            | GgmlType::IQ3_S => Ok(QuantWeight::F32(
                upload_f32(client, &dequant_host_f32(gguf, name, m, n, mask)?),
                m,
                n,
            )),
            // The bartowski Q4_K_M recipe keeps the small GDN matrices
            // (ssm_alpha/ssm_beta) F32 — a lossless identity at this site:
            // the raw rows upload exactly as stored (no quantize step to
            // undo). Same QuantWeight::F32 route the Q6_K/Q8_0 arms take;
            // the deletion-mask section applies through dequant_host_f32's
            // own mask arm only for quant types, so the F32 arm routes the
            // mask the same way (apply-then-upload, byte-constructive).
            GgmlType::F32 => {
                // The mask arm (deletion_mask) is the only mutator; without
                // the feature the binding never needs its `mut` — silence the
                // posture warning on the exact line, never the fn.
                #[cfg_attr(not(feature = "deletion_mask"), allow(unused_mut))]
                let mut host = f32_from_gguf(gguf, name)?;
                if host.len() != m * n {
                    return Err(format!(
                        "weights: {name} has {} elements, expected {} ({m}x{n})",
                        host.len(),
                        m * n
                    ));
                }
                #[cfg(feature = "deletion_mask")]
                if let Some(mask) = mask {
                    let zeroed = riir_infer_core::adapter::f32_apply::apply_mask_section_f32(
                        mask, name, &mut host,
                    )
                    .map_err(|e| format!("mask: {name}: {e}"))?;
                    if zeroed > 0 {
                        eprintln!("[i1208] {name}: {zeroed} weights zeroed at load");
                    }
                }
                #[cfg(not(feature = "deletion_mask"))]
                let _ = mask;
                Ok(QuantWeight::F32(upload_f32(client, &host), m, n))
            }
            other => Err(format!(
                "weights: {name} is {other:?} - expected Q4_K or Q6_K (the Q4_K_M \
                 recipe mixes both; Q6K-native GPU kernels are the Issue-1150 \
                 follow-up)"
            )),
        }
    }

    /// Issue 1243 T5-p1 — the scale-clip load route (feature `scale_clip`):
    /// read the tensor's Q6_K blocks, per-super-block value-clip at `c ×`
    /// block-max, requantize same-format, then upload through the SAME arms
    /// [`QuantWeight::from_gguf`] uses (the packed in-kernel route, or the
    /// host f16/f32 routes). Q6_K-only (round 1): a non-Q6_K tensor refuses
    /// loud — the caller's expected-count census already scoped the spec to
    /// Q6_K tensors, so this refusal is a spec-vs-file drift signal, never
    /// a silent skip.
    #[cfg(feature = "scale_clip")]
    fn from_gguf_clip(
        client: &ComputeClient<ActiveRuntime>,
        gguf: &GgufFile,
        name: &str,
        m: usize,
        n: usize,
        c: f32,
        f16: bool,
    ) -> Result<Self, String> {
        let blocks = gguf
            .q6k_tensor_blocks(name)
            .map_err(|e| format!("scale_clip: {name}: not Q6_K storage ({e})"))?;
        let bpr = n / 256;
        if blocks.len() != m * bpr {
            return Err(format!(
                "scale_clip: {name} has {} blocks, expected {} ({m}x{n})",
                blocks.len(),
                m * bpr
            ));
        }
        let patched = riir_infer_core::quant::scale_clip::clip_requant_q6_k_vec(blocks, c);
        eprintln!(
            "[i1243-scale-clip] {name}: clipped c={c} ({m}x{n}, {} blocks)",
            patched.len()
        );
        if f16 {
            #[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
            {
                let host = dequant_q6k_blocks_f32(&patched, m, n);
                Ok(QuantWeight::F16(upload_f16_bits(client, &host), m, n))
            }
            #[cfg(not(all(feature = "metal_tensor_gemm", target_os = "macos")))]
            {
                let _ = (client, m, n);
                Err("scale_clip: the f16 dense posture requires macOS + metal_tensor_gemm".into())
            }
        } else if layer_q6k_packed() {
            let (payload, d_sc) = crate::gemv_q6k_cubecl::repack_q6k_payload(&patched, m);
            Ok(QuantWeight::Q6 {
                w: client.create_from_slice(bytemuck::cast_slice(&payload)),
                d_sc: client.create_from_slice(bytemuck::cast_slice(&d_sc)),
                m,
                n,
            })
        } else {
            let host = dequant_q6k_blocks_f32(&patched, m, n);
            Ok(QuantWeight::F32(upload_f32(client, &host), m, n))
        }
    }

    /// The dense-f16 load posture (`RIIR_QWEN38_DENSE_MM2D=1`): host-dequant
    /// once, round to f16, upload the bit patterns. Only called on the
    /// matmul2d-capable posture (the forward refuses the arm elsewhere).
    #[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
    fn from_gguf_f16(
        client: &ComputeClient<ActiveRuntime>,
        gguf: &GgufFile,
        name: &str,
        m: usize,
        n: usize,
        mask: Option<&LoadedMask>,
    ) -> Result<Self, String> {
        Ok(QuantWeight::F16(
            upload_f16_bits(client, &dequant_host_f32(gguf, name, m, n, mask)?),
            m,
            n,
        ))
    }

    /// Issue 1186 T3 — the CQ3 load route (verify-then-use): read the named
    /// tensor out of the parsed artifact, assert the dims match the GGUF's
    /// plan, upload the device form. The artifact's blake3 sidecar is
    /// verified ONCE at load (the forward's boot), never per tensor.
    #[cfg(feature = "cq3")]
    fn from_cq3(
        client: &ComputeClient<ActiveRuntime>,
        artifact: &crate::qwen38_cq3_serving::Cq3Artifact,
        name: &str,
        m: usize,
        n: usize,
    ) -> Result<Self, String> {
        let t = artifact.tensor(name).map_err(|e| format!("cq3: {e}"))?;
        if t.d_out != m || t.d_in != n {
            return Err(format!(
                "cq3: {name} is {}x{} in the artifact, the plan says {m}x{n}",
                t.d_out, t.d_in
            ));
        }
        Ok(QuantWeight::Cq3(
            crate::qwen38_cq3_gpu::Cq3Handle::from_packed(client, t),
        ))
    }

    /// Decode GEMV dispatch (batch is always 1 on the decode path).
    ///
    /// Under the f16 posture decode rides the plain f16 GEMV kernel — the
    /// matmul2d path cannot serve a (K × 1) activation view (measured: the
    /// cooperative load/store silently produce nothing at tiny p).
    fn gemv(&self, client: &ComputeClient<ActiveRuntime>, input: Handle, output: Handle) {
        unsafe {
            match self {
                QuantWeight::Q4(h) => {
                    // Issue 1178 T2a: at batch 1 (the decode shape — this
                    // dispatch site is decode-only) the batched wrapper's
                    // params indirection buys nothing and its plane kernel
                    // predates the Issue-609 factored kernel (measured
                    // 3.27-3.37x over plane on M3 Metal, Issue 609 T2). Route
                    // the decode shape through the auto-selecting launcher so
                    // the factored variant is reachable.
                    #[cfg(feature = "q4k_factored_decode_gemv")]
                    crate::gemv_q4k_cubecl::GemvQ4KCubeCL::launch::<ActiveRuntime>(
                        client, h, input, output,
                    );
                    #[cfg(not(feature = "q4k_factored_decode_gemv"))]
                    crate::gemv_q4k_batched_cubecl::GemvQ4KBatchedCubeCL::launch::<ActiveRuntime>(
                        client, h, input, output, 1,
                    );
                }
                #[cfg(feature = "q4k_lanesliced_decode_gemv")]
                QuantWeight::Q4LS { ls, .. } => {
                    // T2b: the lane-sliced kernel (private per-lane streams +
                    // pre-decoded factors). Decode-only arm; prefill gemm()
                    // keeps the plain handle.
                    ls.launch(client, input, output);
                }
                QuantWeight::F32(w, m, n) => {
                    crate::gemv_cubecl::GemvCubeCL::launch::<ActiveRuntime>(
                        client,
                        w.clone(),
                        input,
                        output,
                        *m,
                        *n,
                    );
                }
                QuantWeight::Q6 { w, d_sc, m, n } => {
                    // Issue 1300/1150: the shape-generic tail GEMV kernel
                    // (n % 256 == 0; every layer dim satisfies it) —
                    // in-kernel Q6_K dequant. G1:
                    // tests/gemv_q6k_cubecl_g1 pins kernel == CPU canonical.
                    crate::gemv_q6k_cubecl::GemvQ6KCubeCL::launch::<ActiveRuntime>(
                        client,
                        w.clone(),
                        d_sc.clone(),
                        input,
                        output,
                        *m,
                        *n,
                    );
                }
                QuantWeight::Affine32(h) => h.launch(client, input, output),
                QuantWeight::F16(w, m, n) => {
                    #[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
                    if let Some(mm) = crate::gemm_dense_f16_metal_zero_copy::dense_mm() {
                        mm.dispatch_gemv(client, w, *m, *n, &input, &output)
                            .expect("dense-f16 gemv dispatch");
                    } else {
                        panic!(
                            "F16 weight reached gemv() without the dense mm2d context — \
                             the RIIR_QWEN38_DENSE_MM2D load/install invariant broke"
                        );
                    }
                    #[cfg(not(all(feature = "metal_tensor_gemm", target_os = "macos")))]
                    {
                        let _ = (w, m, n);
                        panic!(
                            "F16 weights require macOS + the metal_tensor_gemm feature \
                             (the load gate refuses this posture earlier)"
                        );
                    }
                }
                #[cfg(feature = "cq3")]
                QuantWeight::Cq3(h) => {
                    // Decode shape (batch 1). The engagement proof rides the
                    // handle's launch counters + the construction line.
                    crate::qwen38_cq3_gpu::Cq3GemvCubeCL::launch::<ActiveRuntime>(
                        client, h, input, output, 1,
                    );
                }
            }
        }
    }

    /// Prefill GEMM dispatch (p must be a multiple of the 32-token tile).
    fn gemm(&self, client: &ComputeClient<ActiveRuntime>, x: Handle, out: Handle, p: usize) {
        unsafe {
            match self {
                QuantWeight::Q4(h) => {
                    crate::gemm_q4k_tile_cubecl::GemmQ4KTileCubeCL::launch::<ActiveRuntime>(
                        client, h, x, out, p,
                    );
                }
                #[cfg(feature = "q4k_lanesliced_decode_gemv")]
                QuantWeight::Q4LS { q4, .. } => {
                    // Prefill rides the plain tiled GEMM; the sliced twin is
                    // decode-only.
                    crate::gemm_q4k_tile_cubecl::GemmQ4KTileCubeCL::launch::<ActiveRuntime>(
                        client, q4, x, out, p,
                    );
                }
                QuantWeight::F32(w, m, n) => {
                    crate::gemm_q4k_tile_cubecl::GemmF32TileCubeCL::launch::<ActiveRuntime>(
                        client,
                        w.clone(),
                        x,
                        out,
                        *m,
                        *n,
                        p,
                    );
                }
                // No batched kernel exists for the packed forms. `ingest`
                // walks such a session token by token, so only a direct
                // chunk pass gets here.
                QuantWeight::Q6 { .. } | QuantWeight::Affine32(_) => panic!(
                    "packed layer weights reached gemm(): no batched prefill kernel — \
                     use ingest(), or load them as f32 (RIIR_QWEN38_LAYER_Q6K=0, \
                     RIIR_QWEN38_AFFINE32 unset)"
                ),
                QuantWeight::F16(w, m, n) => {
                    #[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
                    {
                        // Issue 1182: the drift-guard seam declines fast
                        // when unarmed (byte-identical incumbent path);
                        // armed it samples/latches per the module's law
                        // and returns true only when IT dispatched.
                        if crate::drift_guard::metal::dispatch_prefill(
                            client, w, *m, *n, &x, &out, p,
                        ) {
                            return;
                        }
                        if let Some(mm) =
                            crate::gemm_dense_f16_metal_zero_copy::gemm_mm_for_posture()
                        {
                            mm.dispatch(client, w, *m, *n, &x, &out, p)
                                .expect("dense-f16 gemm dispatch");
                        } else {
                            panic!(
                                "F16 weight reached gemm() without the dense mm2d context — \
                                 the RIIR_QWEN38_DENSE_MM2D load/install invariant broke"
                            );
                        }
                    }
                    #[cfg(not(all(feature = "metal_tensor_gemm", target_os = "macos")))]
                    {
                        let _ = (w, m, n);
                        panic!(
                            "F16 weights require macOS + the metal_tensor_gemm feature \
                             (the load gate refuses this posture earlier)"
                        );
                    }
                }
                #[cfg(feature = "cq3")]
                QuantWeight::Cq3(h) => {
                    // Prefill = option (i): the never-unpack GEMV shape run
                    // p-times in ONE batched launch (the paper has no CQ
                    // prefill path — disclosed; the novel tile GEMM is the
                    // named follow-up if the pp rows demand it).
                    crate::qwen38_cq3_gpu::Cq3GemvCubeCL::launch::<ActiveRuntime>(
                        client, h, x, out, p,
                    );
                }
            }
        }
    }
}

/// Synchronized per-stage wall-clock breakdown for one `ingest` call
/// (issue 1150 follow-up 1). Armed by `RIIR_QWEN38_STAGE_TIMERS` = exact
/// `"1"`. Diagnostic-only: every timed stage ends in a blocking
/// `client.sync()`, so the stage sum EXCEEDS the free-running pass time —
/// read the SHARES, never the total. Env-off = no timers, byte-path
/// unchanged.
#[derive(Default)]
struct StageTimers {
    chunks: usize,
    wte_upload_ms: f64,
    /// Follow-up 4 diagnostic split of wte_upload (gather vs write vs sync) —
    /// the stage read 100–450 ms for an ~8 MB upload once it became the #2
    /// share; the split says where the wall lives before any fix is chosen.
    wte_gather_ms: f64,
    wte_write_ms: f64,
    wte_sync_ms: f64,
    gdn_ms: f64,
    attn_ms: f64,
    tail_logits_ms: f64,
    read_argmax_ms: f64,
    ragged_tail_ms: f64,
    /// Issue 1171 census: per-chunk (wte, gdn, attn, tail) ms snapshots —
    /// the attn bucket's O(p²) growth across chunk positions is the lead
    /// the bench-941 record named; the aggregate hides the curve.
    chunk_rows: Vec<(f64, f64, f64, f64)>,
}

impl StageTimers {
    fn enabled() -> bool {
        std::env::var("RIIR_QWEN38_STAGE_TIMERS").as_deref() == Ok("1")
    }

    fn print(&self, tokens: usize) {
        let total = self.wte_upload_ms
            + self.gdn_ms
            + self.attn_ms
            + self.tail_logits_ms
            + self.read_argmax_ms
            + self.ragged_tail_ms;
        let pct = |ms: f64| {
            if total > 0.0 { 100.0 * ms / total } else { 0.0 }
        };
        println!(
            "[stage-timers] {} chunks + ragged tail, {} tokens — SYNCHRONIZED stages \
             (sum > free-running pass; compare shares): \
             wte_upload {:.0} ms ({:.1}%) [gather {:.0} | write {:.0} | sync {:.0}] | gdn {:.0} ms ({:.1}%) | attn {:.0} ms ({:.1}%) | \
             tail_logits {:.0} ms ({:.1}%) | read_argmax {:.0} ms ({:.1}%) | \
             ragged_tail {:.0} ms ({:.1}%) | stage total {:.0} ms",
            self.chunks,
            tokens,
            self.wte_upload_ms,
            pct(self.wte_upload_ms),
            self.wte_gather_ms,
            self.wte_write_ms,
            self.wte_sync_ms,
            self.gdn_ms,
            pct(self.gdn_ms),
            self.attn_ms,
            pct(self.attn_ms),
            self.tail_logits_ms,
            pct(self.tail_logits_ms),
            self.read_argmax_ms,
            pct(self.read_argmax_ms),
            self.ragged_tail_ms,
            pct(self.ragged_tail_ms),
            total
        );
    }
}

/// The `forward_token_capture` return row: the sampled token, its logits,
/// and the per-layer hidden captures (Bench-1167's specdec verify feed).
type TokenCapture = (u32, Vec<f32>, Vec<Vec<f32>>);

impl Qwen38WgpuForward {
    /// Open the GGUF, build the config, upload all weights (host-dequants the
    /// embedding + lm_head to f32 — ~10 GB of host work + buffers), allocate
    /// zeroed state and scratch for `chunk`-token ingests. The unmasked
    /// posture — byte-identical to every pre-i1208 boot.
    pub fn new(gguf_path: &Path, ctx_len: usize, chunk: usize) -> Result<Self, String> {
        Self::new_impl(gguf_path, ctx_len, chunk, None)
    }

    /// Issue 1208 T2/T4 — construct with a deletion mask applied at load
    /// (the Metal-arm parity route): the RIMSK artifact decodes against the
    /// file's BLAKE3 (wrong-base refuses before any weight math), then every
    /// mask-listed tensor's deleted weights are zeroed in the host f32 slice
    /// BEFORE upload. Requires the dense-f16 posture (the packed Q4_K route
    /// dequants in-kernel and cannot host-zero — the mask refuses there,
    /// fail-closed). Unarmed builds refuse the artifact loudly with the
    /// rebuild command.
    pub fn new_with_mask_artifact(
        gguf_path: &Path,
        ctx_len: usize,
        chunk: usize,
        mask_artifact: &[u8],
    ) -> Result<Self, String> {
        Self::new_impl(gguf_path, ctx_len, chunk, Some(mask_artifact))
    }

    fn new_impl(
        gguf_path: &Path,
        ctx_len: usize,
        chunk: usize,
        mask_artifact: Option<&[u8]>,
    ) -> Result<Self, String> {
        assert!(chunk.is_multiple_of(64), "chunk must be a multiple of 64");
        // Issue 1243 T5-p1 — the scale-clip env is a feature-armed lane:
        // set without the feature it can never take effect, so it refuses
        // loud here (the cq3 refusal pattern; the ineffective-arm
        // false-green class).
        #[cfg(not(feature = "scale_clip"))]
        if std::env::var("RIIR_QWEN38_SCALE_CLIP")
            .as_deref()
            .is_ok_and(|v| !v.is_empty())
        {
            return Err(
                "RIIR_QWEN38_SCALE_CLIP set but this build lacks the `scale_clip` \
                 feature — rebuild with --features scale_clip"
                    .into(),
            );
        }
        let gguf = GgufFile::open(gguf_path).map_err(|e| format!("open: {e}"))?;
        let config = Qwen38WgpuConfig::from_gguf(&gguf)?;
        // Issue 1208 T2/T4 — decode the deletion-mask artifact (if any)
        // against the file's BLAKE3 BEFORE any weight math (the wrong-base
        // law). Without the feature the artifact is a loud refusal naming
        // the rebuild.
        #[cfg(feature = "deletion_mask")]
        let loaded_mask: Option<LoadedMask> = match mask_artifact {
            None => None,
            Some(bytes) => {
                let base = gguf_file_blake3(gguf_path)?;
                Some(
                    riir_infer_core::adapter::mask_codec::decode(bytes, Some(&base), None)
                        .map_err(|e| format!("mask: {e}"))?,
                )
            }
        };
        #[cfg(not(feature = "deletion_mask"))]
        {
            if mask_artifact.is_some() {
                return Err(
                    "a deletion-mask artifact was supplied but this build lacks the \
                     `deletion_mask` feature — rebuild with --features deletion_mask"
                        .into(),
                );
            }
        }
        #[cfg(not(feature = "deletion_mask"))]
        let loaded_mask: Option<LoadedMask> = None;
        let client = crate::cubecl_runtime::CubeCLContext::new()
            .map_err(|e| format!("gpu context: {e}"))?
            .client();

        // The dense-f16 matmul2d arm (Issue 1150 follow-up; Issue 1176 the
        // DIAL): **the league posture is the METAL DEFAULT** — bench 944
        // measured the bare incumbent route at ~7 tok/s vs ~973 with this
        // arm (pp5120, same build + box; reproduced 942/943/944/945), a
        // trap every future bare run would re-spring. Env-switch law:
        // DEMOTE-ONLY on macOS + metal_tensor_gemm — the exact literal "0"
        // restores the incumbent packed-load route byte-identically (the
        // parity lanes' posture); unset/anything-else = armed. Everywhere
        // else the env stays PROMOTE-ONLY (the forward must still construct
        // off-Metal; the CUDA twin is the separate qwen38_dense_cudarc
        // crate). The arms' own GOAT records (i1150/914-925/940/941/942/
        // 934) carry the per-arm evidence; bench 946 carries the dial's.
        #[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
        let dense_armed = std::env::var("RIIR_QWEN38_DENSE_MM2D").as_deref() != Ok("0");
        #[cfg(not(all(feature = "metal_tensor_gemm", target_os = "macos")))]
        let dense_armed = std::env::var("RIIR_QWEN38_DENSE_MM2D").as_deref() == Ok("1");
        #[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
        if dense_armed {
            let ctx = crate::cubecl_runtime::CubeCLContext::new()
                .map_err(|e| format!("gpu context: {e}"))?;
            let (dev, queue) = match (ctx.wgpu_device(), ctx.wgpu_queue()) {
                (Some(d), Some(q)) => (d.clone(), q.clone()),
                _ => {
                    return Err(
                        "RIIR_QWEN38_DENSE_MM2D=1 requires the Metal wgpu CubeCL backend".into(),
                    );
                }
            };
            let mm =
                crate::gemm_dense_f16_metal_zero_copy::MetalDenseF16ZeroCopyGemm::new(dev, queue)?;
            eprintln!(
                "[Issue 1150] dense-f16 matmul2d arm armed — league DEFAULT (issue 1176; \
                 demote: RIIR_QWEN38_DENSE_MM2D=0) (device={:#x}, queue={:#x}, \
                 relaxed_precision={})",
                mm.device_ptr(),
                mm.queue_ptr(),
                mm.relaxed_precision()
            );
            crate::gemm_dense_f16_metal_zero_copy::install_dense_mm(mm);
        } else {
            eprintln!(
                "[Issue 1176] dense-f16 matmul2d arm DEMOTED by RIIR_QWEN38_DENSE_MM2D=0 — \
                 the incumbent packed-load route (the pre-1176 bare default)"
            );
        }
        #[cfg(not(all(feature = "metal_tensor_gemm", target_os = "macos")))]
        if dense_armed {
            return Err(
                "RIIR_QWEN38_DENSE_MM2D=1 requires macOS + the metal_tensor_gemm feature".into(),
            );
        }

        // Issue 1171: the tensor-flash attention prefill (the Issue-1146
        // matmul2d attention — the exact handle contract of the tiled
        // CubeCL arm, HEAD_DIM 256). Requires the dense posture (it hosts
        // on the dense context's tracker + device). Issue 1176: DEMOTE-ONLY
        // on Metal (league default; the exact literal "0" demotes),
        // promote-only elsewhere. Off = the tiled CubeCL arm byte-identical.
        #[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
        let attn_tensor_armed = std::env::var("RIIR_QWEN38_ATTN_TENSOR").as_deref() != Ok("0");
        #[cfg(not(all(feature = "metal_tensor_gemm", target_os = "macos")))]
        let attn_tensor_armed = std::env::var("RIIR_QWEN38_ATTN_TENSOR").as_deref() == Ok("1");
        if attn_tensor_armed && !dense_armed {
            return Err(
                "RIIR_QWEN38_ATTN_TENSOR is armed (the league default) but the dense \
                 posture is demoted: demote it too (RIIR_QWEN38_ATTN_TENSOR=0) or \
                 remove RIIR_QWEN38_DENSE_MM2D=0 — the tensor-flash arm hosts on \
                 the dense context"
                    .into(),
            );
        }
        #[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
        let attn_tensor = if attn_tensor_armed && dense_armed {
            let device_ptr = crate::gemm_dense_f16_metal_zero_copy::dense_mm()
                .expect("dense mm2d context installed")
                .device_ptr();
            let attn = crate::attention_prefill_metal_tensor::MetalTensorAttentionPrefill::
                new_with_device(device_ptr)?;
            eprintln!(
                "[Issue 1171] tensor-flash prefill attention armed (device={:#x})",
                device_ptr
            );
            Some(attn)
        } else {
            None
        };
        #[cfg(not(all(feature = "metal_tensor_gemm", target_os = "macos")))]
        if attn_tensor_armed && dense_armed {
            return Err(
                "RIIR_QWEN38_ATTN_TENSOR=1 requires macOS + the metal_tensor_gemm feature".into(),
            );
        }
        #[cfg(not(all(feature = "metal_tensor_gemm", target_os = "macos")))]
        let attn_tensor = None;

        // The half-B matmul2d posture (issue 1170): the prefill GEMMs ride
        // the half×half variant over f16 activation twins. Requires the
        // dense arm (it is a GEMM-CONTEXT variant of it, not a standalone
        // posture). Issue 1176: DEMOTE-ONLY on Metal (the exact literal "0"
        // demotes), promote-only elsewhere. Off = byte-identical (the
        // context is never constructed, no twins are allocated, the gemm
        // selection falls to the mixed path).
        #[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
        let half_b_armed = std::env::var("RIIR_QWEN38_DENSE_MM2D_F16ACT").as_deref() != Ok("0");
        #[cfg(not(all(feature = "metal_tensor_gemm", target_os = "macos")))]
        let half_b_armed = std::env::var("RIIR_QWEN38_DENSE_MM2D_F16ACT").as_deref() == Ok("1");
        if half_b_armed && !dense_armed {
            return Err(
                "RIIR_QWEN38_DENSE_MM2D_F16ACT is armed (the league default) but the dense \
                 posture is demoted: demote it too (RIIR_QWEN38_DENSE_MM2D_F16ACT=0) or \
                 remove RIIR_QWEN38_DENSE_MM2D=0 — half-B is a dense-context variant"
                    .into(),
            );
        }
        #[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
        if half_b_armed && dense_armed {
            let ctx = crate::cubecl_runtime::CubeCLContext::new()
                .map_err(|e| format!("gpu context: {e}"))?;
            let (dev, queue) = match (ctx.wgpu_device(), ctx.wgpu_queue()) {
                (Some(d), Some(q)) => (d.clone(), q.clone()),
                _ => {
                    return Err(
                        "RIIR_QWEN38_DENSE_MM2D_F16ACT=1 requires the Metal wgpu CubeCL backend"
                            .into(),
                    );
                }
            };
            let mm = crate::gemm_dense_f16_metal_zero_copy::MetalDenseF16ZeroCopyGemm::
                new_with_gemm_source(
                    dev.clone(),
                    queue.clone(),
                    crate::gemm_dense_f16_metal_zero_copy::production_dense_relaxed_precision(
                    ),
                    include_str!("gemm_dense_f16h_metal_tensor.metal"),
                )?;
            eprintln!(
                "[Issue 1170] dense-f16 half-B matmul2d arm armed (device={:#x}, queue={:#x}, \
                 relaxed_precision={})",
                mm.device_ptr(),
                mm.queue_ptr(),
                mm.relaxed_precision()
            );
            crate::gemm_dense_f16_metal_zero_copy::install_half_b_mm(mm);
            // Issue 1182: when the drift guard is armed, install the
            // exact twin (the SAME MSL compiled relaxed=false) beside the
            // serving context — the sampler's reference and the latched
            // families' fallback path. Default-on since the flip (issue
            // 1182 step 3, delegated-owner AGREE 2026-11-23); the exact
            // literal "0" demotes byte-identically. The boot line names
            // the posture either way (engagement-at-boot disclosure).
            #[cfg(feature = "drift_guard")]
            if crate::drift_guard::drift_guard_armed() {
                crate::drift_guard::metal::install_exact_mm(
                    dev.clone(),
                    queue.clone(),
                    include_str!("gemm_dense_f16h_metal_tensor.metal"),
                )?;
                eprintln!(
                    "[drift-guard] armed — exact twin installed, SAMPLE_STRIDE={} (demote: \
                     RIIR_DRIFT_GUARD=0)",
                    crate::drift_guard::SAMPLE_STRIDE,
                );
                // Issue 1364 T3 — the correction lane's boot disclosure
                // (the corrected posture with the served-path epilogue;
                // PROMOTE-ONLY env per the env-switch law).
                #[cfg(feature = "drift_correct")]
                if crate::drift_correct::correct_armed() {
                    eprintln!(
                        "[drift-correct] armed — corrected posture with the served-path \
                         epilogue; window cap {} pairs, min {} pairs, λ-bound {} trend \
                         {}/{} (demote: RIIR_DRIFT_GUARD_CORRECT unset)",
                        crate::drift_correct::WINDOW_PAIRS_CAP,
                        crate::drift_correct::MIN_WINDOW_PAIRS,
                        crate::drift_correct::LAMBDA_BOUND,
                        crate::drift_correct::TREND_FLOOR,
                        crate::drift_correct::TREND_N,
                    );
                }
            } else {
                eprintln!("[drift-guard] demoted by RIIR_DRIFT_GUARD=0 — exact twin not installed");
            }
        }
        #[cfg(not(all(feature = "metal_tensor_gemm", target_os = "macos")))]
        if half_b_armed && dense_armed {
            return Err("RIIR_QWEN38_DENSE_MM2D_F16ACT=1 requires macOS + \
                        the metal_tensor_gemm feature"
                .into());
        }

        // Issue 1172: the GDN-bucket GPU-timestamp census. Queue-level
        // marker passes on the SHARED in-order queue (cubecl flushes onto
        // the wgpu queue's own MTLCommandQueue and the raw zero-copy GEMMs
        // commit onto that same queue) — zero in-pass syncs, all reads
        // deferred to ingest end. Diagnostic env, exact literal;
        // unsupported postures refuse loud.
        let census_armed = std::env::var("RIIR_QWEN38_GDN_CENSUS").as_deref() == Ok("1");
        #[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
        let census = if census_armed {
            let ctx = crate::cubecl_runtime::CubeCLContext::new()
                .map_err(|e| format!("gpu context: {e}"))?;
            let (dev, queue) = match (ctx.wgpu_device(), ctx.wgpu_queue()) {
                (Some(d), Some(q)) => (d.clone(), q.clone()),
                _ => {
                    return Err(
                        "RIIR_QWEN38_GDN_CENSUS=1 requires the Metal wgpu CubeCL backend".into(),
                    );
                }
            };
            let layer = config
                .layer_types
                .iter()
                .position(|k| *k == Qwen38WgpuLayerType::Deltanet)
                .ok_or("RIIR_QWEN38_GDN_CENSUS=1: no Deltanet layer in layer_types")?;
            let c = crate::qwen38_gdn_census::GdnCensus::new(dev, queue, layer)?;
            eprintln!(
                "[Issue 1172] gdn census armed on gdn layer {layer} (GPU-timestamp \
                 markers on the shared queue; zero in-pass syncs, reads at ingest end)"
            );
            Some(c)
        } else {
            None
        };
        #[cfg(not(all(feature = "metal_tensor_gemm", target_os = "macos")))]
        if census_armed {
            return Err(
                "RIIR_QWEN38_GDN_CENSUS=1 requires macOS + the metal_tensor_gemm feature".into(),
            );
        }

        // Issue 1174: the free-running ablation instrument (prefill; the
        // 1178 T1 decode twin arms via RIIR_QWEN38_DECODE_ABLATE). The
        // premise is the INCUMBENT launch set (the 942/943 baseline
        // schedule), so any posture that changes it or serializes the queue
        // refuses loud here — before the heavy load, never silently.
        let ablate_p = crate::qwen38_ablate::Ablate::from_env()?;
        let ablate_d = crate::qwen38_ablate::Ablate::from_env_decode()?;
        if ablate_p.is_some() && ablate_d.is_some() {
            return Err("RIIR_QWEN38_ABLATE refuses RIIR_QWEN38_DECODE_ABLATE: \
                 one scope per run — the pass census and the decode census \
                 are separate runs"
                .into());
        }
        let ablate = ablate_p.or(ablate_d);
        if let Some(a) = &ablate {
            if census_armed {
                return Err("RIIR_QWEN38_ABLATE refuses RIIR_QWEN38_GDN_CENSUS=1: \
                            the census's hazard-pinned markers serialize boundaries — \
                            the ablation premise is the free-running queue"
                    .into());
            }
            if StageTimers::enabled() {
                return Err("RIIR_QWEN38_ABLATE refuses RIIR_QWEN38_STAGE_TIMERS=1: \
                            the per-stage syncs serialize the queue"
                    .into());
            }
            if crate::norms_fused_batched_cubecl::fuse_ssm_zgate()
                || crate::norms_fused_batched_cubecl::fuse_norm_cast()
                || crate::norms_fused_batched_cubecl::fuse_resid_norm()
            {
                return Err("RIIR_QWEN38_ABLATE refuses the RIIR_QWEN38_FUSE_* arms: \
                            the fused kernels change the launch set the classes name"
                    .into());
            }
            if crate::qwen38_gdn_chunked_route::armed() {
                return Err("RIIR_QWEN38_ABLATE refuses RIIR_QWEN38_GDN_CHUNKED=1: \
                            the chunked-scan route is a different scan launch set"
                    .into());
            }
            eprintln!(
                "[Issue 1174/1178] ablation armed ({:?}): {} — measurement-only, outputs are \
                 bit-trashed; the wall delta per class is its free-running cost",
                a.scope(),
                a.describe()
            );
        }

        let e = config.n_embd;
        let vocab = config.vocab_size;
        let l_qkv = config.l_qkv_out();
        let kvd = config.kvd();
        let n_v = config.n_v_heads;
        let hd_v = config.head_v_dim;
        let hd = config.head_dim;

        // Issue 1243 T5-p1 — the Q6_K scale-clip arming (feature
        // `scale_clip`): RIIR_QWEN38_SCALE_CLIP names a family=c csv over
        // the family_census slugs; the clip rides the per-tensor load seam
        // below (in-memory per-super-block value-clip at c × block-max +
        // same-format requant at upload — no GGUF writer). The
        // expected-count census runs HERE, before any weight math, so an
        // arm that cannot take effect refuses loud (the false-green
        // class); the load loop's patched counter must land exactly on it.
        #[cfg(feature = "scale_clip")]
        let (clip_spec, clip_expected_q6k) = {
            let raw = std::env::var("RIIR_QWEN38_SCALE_CLIP").unwrap_or_default();
            if raw.is_empty() {
                (None, 0usize)
            } else {
                let spec = riir_infer_core::quant::scale_clip::ClipSpec::parse(&raw)?;
                if loaded_mask.is_some() {
                    return Err("RIIR_QWEN38_SCALE_CLIP refuses a deletion-mask artifact: \
                         combined postures are out of round-1 scope"
                        .into());
                }
                let mut expected = 0usize;
                for info in &gguf.tensor_infos {
                    // The expected census counts only tensors the load
                    // closure reaches: per-layer weights are loaded for
                    // main-line blocks `0..n_layer` (the nextn draft
                    // twins — e.g. the QDA-Q6 checkpoint's
                    // `blk.64.attn_v.weight` — never materialize in this
                    // session), and the globals (`token_embd.weight`,
                    // `output.weight`) dequant host-side outside the
                    // `g()` seam. Counting the header instead read
                    // 17-vs-16 on the QDA-Q6 checkpoint and the false-
                    // green refusal fired on a correctly-complete arm
                    // (the T5-p2 r2 death).
                    let reachable = info.name.starts_with("blk.")
                        && info
                            .name
                            .strip_prefix("blk.")
                            .and_then(|rest| rest.split_once('.'))
                            .and_then(|(idx, _)| idx.parse::<usize>().ok())
                            .is_some_and(|i| i < config.n_layer);
                    if reachable
                        && let Some(cl) = riir_infer_core::family_census::classify(&info.name)
                        && spec.targets(cl.family)
                        && info.ggml_type == GgmlType::Q6_K
                    {
                        expected += 1;
                    }
                }
                if expected == 0 {
                    return Err(format!(
                        "RIIR_QWEN38_SCALE_CLIP: no Q6_K tensors in the armed \
                         families ({raw}) — round 1 clips Q6_K storage only"
                    ));
                }
                eprintln!(
                    "[i1243-scale-clip] armed: {raw} — {expected} Q6_K tensors to clip \
                     (per-super-block value-clip at c × block-max + same-format requant; \
                     offline census lane, never a serving posture)"
                );
                (Some(spec), expected)
            }
        };

        // Global tensors — embedding + lm_head host-dequant to f32.
        // The i701 lane: the 0.8B screen model stores BOTH globals as Q8_0
        // (the census proves it); the Q4_K path is the 27B Q4_K_M recipe.
        // Both dequant host-side here — read-only, no kernel change.
        let wte_host = {
            let info = gguf
                .tensor_info("token_embd.weight")
                .ok_or("token_embd: missing tensor")?;
            let mut wte = vec![0.0f32; vocab * e];
            match info.ggml_type {
                riir_infer_core::gguf_loader::GgmlType::Q4_K => {
                    let wte_blocks = gguf
                        .q4k_tensor_blocks("token_embd.weight")
                        .map_err(|err| format!("token_embd: {err}"))?;
                    let bpr = e / 256;
                    let mut row = vec![0.0f32; e];
                    for r in 0..vocab {
                        riir_infer_core::quant::q4k::dequantize_row_q4_k(
                            &wte_blocks[r * bpr..(r + 1) * bpr],
                            &mut row,
                        );
                        wte[r * e..(r + 1) * e].copy_from_slice(&row);
                    }
                }
                _ => {
                    let host = gguf
                        .dequant_f16_to_f32("token_embd.weight")
                        .map_err(|err| format!("token_embd: {err}"))?;
                    if host.len() != vocab * e {
                        return Err(format!(
                            "token_embd: {} floats, expected {}",
                            host.len(),
                            vocab * e
                        ));
                    }
                    wte = host;
                }
            }
            wte
        };

        let big_gb = (vocab * e * 2) as f64 * 4.0 / 1e9; // wte + lm_head rows
        // The Q6_K packed tail (issue 1150 follow-up 3). Issue 1176:
        // DEMOTE-ONLY on Metal (the league default — 5× less tail traffic,
        // the 10.7 GB f32 host dequant NEVER runs), promote-only elsewhere.
        // Armed = the lm_head uploads as 208-byte payload words + an f32 d
        // sidecar per block (~2.1 GB). Off = the incumbent f32 path
        // byte-identical.
        #[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
        let lm_q6k_armed = std::env::var("RIIR_QWEN38_LMHEAD_Q6K").as_deref() != Ok("0");
        #[cfg(not(all(feature = "metal_tensor_gemm", target_os = "macos")))]
        let lm_q6k_armed = std::env::var("RIIR_QWEN38_LMHEAD_Q6K").as_deref() == Ok("1");
        let lm_chunk_rows = 32768usize;
        let mut lm_head_chunks = Vec::new();
        let mut lm_head_q6k_chunks = Vec::new();
        let mut lm_head_q6k_d = Vec::new();
        // The i701 screen model ties the lm head to wte (no output.weight
        // tensor); the Q6_K packed-tail arm needs output.weight blocks and
        // is refused LOUD on a tied file (demote it for this lane).
        if lm_q6k_armed && gguf.tensor_info("output.weight").is_none() {
            return Err(
                "lm head: RIIR_QWEN38_LMHEAD_Q6K armed but the file has no output.weight                  (tied embeddings) — demote the env for this model"
                    .into(),
            );
        }
        if lm_q6k_armed {
            let lm_blocks = gguf
                .q6k_tensor_blocks("output.weight")
                .map_err(|err| format!("output.weight: {err}"))?;
            let bpr = e / 256;
            let mut c0 = 0usize;
            while c0 < vocab {
                let rows = lm_chunk_rows.min(vocab - c0);
                let (payload, dsc) = crate::gemv_q6k_cubecl::repack_q6k_payload(
                    &lm_blocks[c0 * bpr..(c0 + rows) * bpr],
                    rows,
                );
                lm_head_q6k_chunks.push(client.create_from_slice(bytemuck::cast_slice(&payload)));
                lm_head_q6k_d.push(client.create_from_slice(bytemuck::cast_slice(&dsc)));
                c0 += rows;
            }
        } else {
            // Tied embeddings: reuse wte_host as the lm head; otherwise
            // dequant the Q6_K output.weight rows.
            let lm_owned;
            let lm: &[f32] = if gguf.tensor_info("output.weight").is_none() {
                &wte_host
            } else {
                // The lm_head storage follows the checkpoint recipe: the Q4_K_M
                // incumbent stores Q6_K; the QDA-Q6 checkpoint stores Q8_0
                // (type census {Q8_0 97} - Issue 1243 T1). Dispatch on the
                // ACTUAL type; both arms host-dequant to f32.
                let info = gguf
                    .tensor_info("output.weight")
                    .ok_or_else(|| "output.weight: missing".to_string())?;
                let mut buf = vec![0.0f32; vocab * e];
                match info.ggml_type {
                    riir_infer_core::gguf_loader::GgmlType::Q6_K => {
                        let lm_blocks = gguf
                            .q6k_tensor_blocks("output.weight")
                            .map_err(|err| format!("output.weight: {err}"))?;
                        let bpr = e / 256;
                        let mut row = vec![0.0f32; e];
                        for r in 0..vocab {
                            riir_infer_core::quant::q6k::dequantize_row_q6_k(
                                &lm_blocks[r * bpr..(r + 1) * bpr],
                                &mut row,
                            );
                            buf[r * e..(r + 1) * e].copy_from_slice(&row);
                        }
                    }
                    riir_infer_core::gguf_loader::GgmlType::Q8_0 => {
                        // Host-dequant via the loader's Q8_0 path (the same
                        // decode the Q8_0 layer arm uses; Issue 1243 T1).
                        let host = gguf
                            .dequant_f16_to_f32("output.weight")
                            .map_err(|err| format!("output.weight: {err}"))?;
                        if host.len() != buf.len() {
                            return Err(format!(
                                "output.weight: {} floats, expected {} ({}x{})",
                                host.len(),
                                buf.len(),
                                vocab,
                                e
                            ));
                        }
                        buf = host;
                    }
                    other => {
                        return Err(format!(
                            "output.weight: {:?} - the lm_head path handles Q6_K/Q8_0 (tied embeddings take the wte arm above)",
                            other
                        ));
                    }
                }
                lm_owned = buf;
                &lm_owned
            };
            let mut c0 = 0usize;
            while c0 < vocab {
                let rows = lm_chunk_rows.min(vocab - c0);
                lm_head_chunks.push(upload_f32(&client, &lm[c0 * e..(c0 + rows) * e]));
                c0 += rows;
            }
        }
        let lm_chunks = if lm_q6k_armed {
            lm_head_q6k_chunks.len()
        } else {
            lm_head_chunks.len()
        };

        let output_norm = upload_f32(&client, &f32_from_gguf(&gguf, "output_norm.weight")?);

        // Per-layer weights.
        let mut layers = Vec::with_capacity(config.n_layer);
        // Issue 1186 T3 — the CQ3 serving arm (opt-in `cq3`): the env names
        // the artifact PATH (presence arms it; the path IS the arm). The
        // sidecar is verified ONCE here (verify-then-use), the tensors
        // route per-name at load, and the construction line names the
        // armed count (the engagement-proof class).
        #[cfg(feature = "cq3")]
        let cq3_artifact = match std::env::var("RIIR_QWEN38_CQ3") {
            Ok(path) if !path.is_empty() => {
                let artifact = crate::qwen38_cq3_serving::Cq3Artifact::read(Path::new(&path))
                    .map_err(|e| format!("cq3 artifact: {e}"))?;
                let digest = crate::qwen38_cq3_serving::verify_blake3_sidecar(Path::new(&path))
                    .map_err(|e| format!("cq3 sidecar: {e}"))?;
                let count = artifact.tensors.len();
                eprintln!(
                    "[cq3-serving] RIIR_QWEN38_CQ3 armed: {count} tensors from {path}, \
                     blake3 {digest} — mixed posture: artifact tensors serve CQ3, \
                     the rest keep the incumbent route"
                );
                Some(artifact)
            }
            _ => {
                eprintln!(
                    "[cq3-serving] RIIR_QWEN38_CQ3 unset — the incumbent weight route (byte-identical)"
                );
                None
            }
        };
        // Issue 1186 T3-prep (c) — the retention instrument's family mask:
        // a csv of family_census slugs; presence arms it, unset/empty = every
        // artifact tensor routes (the incumbent posture, byte-identical).
        // Under a mask, a name the census grammar does not classify is
        // DEFAULT-DENY (incumbent route) — a mask meant to isolate one
        // family must never let an unclassifiable name through silently.
        // Set without an artifact can never take effect and is refused loud
        // (the ineffective-arm config is a false-green class).
        #[cfg(feature = "cq3")]
        let cq3_family_mask: Option<std::collections::HashSet<String>> = {
            let raw = std::env::var("RIIR_QWEN38_CQ3_FAMILIES").unwrap_or_default();
            if raw.is_empty() {
                None
            } else {
                if cq3_artifact.is_none() {
                    return Err(
                        "RIIR_QWEN38_CQ3_FAMILIES set but RIIR_QWEN38_CQ3 is unset — \
                                the mask can never take effect"
                            .into(),
                    );
                }
                let mut set = std::collections::HashSet::new();
                for slug in raw.split(',') {
                    let slug = slug.trim();
                    if riir_infer_core::family_census::Family::parse(slug).is_none() {
                        return Err(format!(
                            "RIIR_QWEN38_CQ3_FAMILIES: unknown family slug '{slug}' \
                             (see family_census::Family::ALL)"
                        ));
                    }
                    set.insert(slug.to_string());
                }
                let (admitted, unclassified) = match &cq3_artifact {
                    Some(a) => {
                        let mut admitted = 0usize;
                        let mut unclassified = 0usize;
                        for t in &a.tensors {
                            match riir_infer_core::family_census::classify(&t.name) {
                                Some(c) => {
                                    if set.contains(c.family.slug()) {
                                        admitted += 1;
                                    }
                                }
                                None => unclassified += 1,
                            }
                        }
                        (admitted, unclassified)
                    }
                    None => (0, 0),
                };
                eprintln!(
                    "[cq3-serving] RIIR_QWEN38_CQ3_FAMILIES armed: {raw} — routed {admitted} \
                     of the artifact tensors, {unclassified} unclassified names default-denied"
                );
                Some(set)
            }
        };
        // The routing predicate: no mask = every artifact tensor routes;
        // under a mask, only names the census classifies INTO the mask's
        // families route — everything else falls through to the incumbent
        // weight route.
        #[cfg(feature = "cq3")]
        let cq3_routes = |name: &str| -> bool {
            match &cq3_family_mask {
                None => true,
                Some(set) => riir_infer_core::family_census::classify(name)
                    .is_some_and(|c| set.contains(c.family.slug())),
            }
        };
        #[cfg(not(feature = "cq3"))]
        {
            if std::env::var("RIIR_QWEN38_CQ3_FAMILIES").is_ok() {
                return Err(
                    "RIIR_QWEN38_CQ3_FAMILIES set but this build lacks the `cq3` feature — \
                     rebuild with --features cq3"
                        .into(),
                );
            }
        }
        #[cfg(not(feature = "cq3"))]
        {
            if std::env::var("RIIR_QWEN38_CQ3").is_ok() {
                return Err(
                    "RIIR_QWEN38_CQ3 set but this build lacks the `cq3` feature — \
                     rebuild with --features cq3"
                        .into(),
                );
            }
        }
        // Issue 1243 T5-p1 — the engagement counter: every Q6_K tensor the
        // armed spec targets must flow through the clip seam exactly once
        // (checked after the loop — a shortfall is a loud refusal, never a
        // partially-clipped session).
        #[cfg(feature = "scale_clip")]
        let clip_patched = std::cell::Cell::new(0usize);
        for i in 0..config.n_layer {
            let kind = config.layer_types[i];
            let gdn = kind == Qwen38WgpuLayerType::Deltanet;
            let attn = !gdn;
            // Issue 1208 T2/T4 — the packed Q4_K route dequants in-kernel and
            // cannot host-zero: a mounted mask is refused there fail-closed
            // (the f16 posture — the Metal league default — is the honored
            // route; the f32 route applies the mask equally).
            #[cfg(feature = "deletion_mask")]
            if loaded_mask.is_some() && !dense_armed {
                return Err(
                    "deletion mask requires the dense-f16 load posture — the packed \
                     Q4_K route dequants in-kernel and cannot host-zero"
                        .into(),
                );
            }
            let mask_ref = loaded_mask.as_ref();
            #[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
            let g = |name: String, m: usize, n: usize| -> Result<QuantWeight, String> {
                #[cfg(feature = "cq3")]
                if let Some(a) = &cq3_artifact
                    && a.tensor(&name).is_ok()
                    && cq3_routes(&name)
                {
                    return QuantWeight::from_cq3(&client, a, &name, m, n);
                }
                #[cfg(feature = "scale_clip")]
                if let Some(c) = clip_spec.as_ref().and_then(|s| s.c_for_name(&name)) {
                    let w =
                        QuantWeight::from_gguf_clip(&client, &gguf, &name, m, n, c, dense_armed)?;
                    clip_patched.set(clip_patched.get() + 1);
                    return Ok(w);
                }
                if dense_armed {
                    QuantWeight::from_gguf_f16(&client, &gguf, &name, m, n, mask_ref)
                } else {
                    QuantWeight::from_gguf(&client, &gguf, &name, m, n, mask_ref)
                }
            };
            #[cfg(not(all(feature = "metal_tensor_gemm", target_os = "macos")))]
            let g = |name: String, m: usize, n: usize| -> Result<QuantWeight, String> {
                #[cfg(feature = "cq3")]
                if let Some(a) = &cq3_artifact
                    && a.tensor(&name).is_ok()
                    && cq3_routes(&name)
                {
                    return QuantWeight::from_cq3(&client, a, &name, m, n);
                }
                #[cfg(feature = "scale_clip")]
                if let Some(c) = clip_spec.as_ref().and_then(|s| s.c_for_name(&name)) {
                    let w =
                        QuantWeight::from_gguf_clip(&client, &gguf, &name, m, n, c, dense_armed)?;
                    clip_patched.set(clip_patched.get() + 1);
                    return Ok(w);
                }
                QuantWeight::from_gguf(&client, &gguf, &name, m, n, mask_ref)
            };
            let f = |name: &str| -> Result<Handle, String> {
                Ok(upload_f32(&client, &f32_from_gguf(&gguf, name)?))
            };
            layers.push(Qwen38WgpuLayerWeights {
                kind,
                attn_norm: f(&format!("blk.{i}.attn_norm.weight"))?,
                post_attention_norm: f(&format!("blk.{i}.post_attention_norm.weight"))?,
                ffn_gate: g(format!("blk.{i}.ffn_gate.weight"), config.mlp_hidden, e)?,
                ffn_up: g(format!("blk.{i}.ffn_up.weight"), config.mlp_hidden, e)?,
                ffn_down: g(format!("blk.{i}.ffn_down.weight"), e, config.mlp_hidden)?,
                qkv: gdn
                    .then(|| g(format!("blk.{i}.attn_qkv.weight"), l_qkv, e))
                    .transpose()?,
                z: gdn
                    .then(|| g(format!("blk.{i}.attn_gate.weight"), n_v * hd_v, e))
                    .transpose()?,
                ssm_alpha: gdn
                    .then(|| g(format!("blk.{i}.ssm_alpha.weight"), n_v, e))
                    .transpose()?,
                ssm_beta: gdn
                    .then(|| g(format!("blk.{i}.ssm_beta.weight"), n_v, e))
                    .transpose()?,
                ssm_conv1d: gdn
                    .then(|| f(&format!("blk.{i}.ssm_conv1d.weight")))
                    .transpose()?,
                ssm_a: gdn.then(|| f(&format!("blk.{i}.ssm_a"))).transpose()?,
                ssm_dt_bias: gdn
                    .then(|| f(&format!("blk.{i}.ssm_dt.bias")))
                    .transpose()?,
                ssm_norm: gdn
                    .then(|| f(&format!("blk.{i}.ssm_norm.weight")))
                    .transpose()?,
                ssm_out: gdn
                    .then(|| g(format!("blk.{i}.ssm_out.weight"), e, n_v * hd_v))
                    .transpose()?,
                attn_q: attn
                    .then(|| g(format!("blk.{i}.attn_q.weight"), 2 * config.n_head * hd, e))
                    .transpose()?,
                attn_k: attn
                    .then(|| g(format!("blk.{i}.attn_k.weight"), kvd, e))
                    .transpose()?,
                attn_v: attn
                    .then(|| g(format!("blk.{i}.attn_v.weight"), kvd, e))
                    .transpose()?,
                attn_output: attn
                    .then(|| g(format!("blk.{i}.attn_output.weight"), e, config.n_head * hd))
                    .transpose()?,
                attn_q_norm: attn
                    .then(|| f(&format!("blk.{i}.attn_q_norm.weight")))
                    .transpose()?,
                attn_k_norm: attn
                    .then(|| f(&format!("blk.{i}.attn_k_norm.weight")))
                    .transpose()?,
            });
        }
        // Issue 1243 T5-p1 — the engagement check: the arm is either
        // complete or the boot refuses (a partial clip is a silent
        // half-arm — the false-green class).
        #[cfg(feature = "scale_clip")]
        if clip_spec.is_some() {
            let got = clip_patched.get();
            if got != clip_expected_q6k {
                return Err(format!(
                    "scale_clip: patched {got} tensors, expected {clip_expected_q6k} — \
                     the arm did not reach every armed Q6_K tensor (false-green refusal)"
                ));
            }
            eprintln!(
                "[i1243-scale-clip] engagement: {got}/{clip_expected_q6k} Q6_K tensors clipped"
            );
        }
        drop(gguf);

        // Scratch — batched (chunk) set.
        let batch = |n_f32: usize| client.create_from_slice(&vec![0u8; n_f32 * 4]);

        // i1243 T3-d Design A v3: the capture staging + the decode residual
        // row are created at the EARLIEST load moment (the pool is
        // near-empty here) and VERIFIED by a readback-with-retry. The
        // measured class (bookings #13/#14): the reservation cascade
        // leaves late-created handles "Memory location was never
        // initialized" (the vendor patch's own get_resource error), while
        // handles whose slice won an early reservation read fine —
        // allocation ORDER decides, so the capture surfaces claim their
        // memory FIRST and prove they can read back before any weight
        // allocation competes for the pool.
        let create_verified = |client: &ComputeClient<ActiveRuntime>,
                               n_f32: usize,
                               tag: &str|
         -> Option<Handle> {
            const VERIFY_RETRIES: usize = 20;
            const VERIFY_RETRY_DELAY_MS: u64 = 200;
            for attempt in 0..=VERIFY_RETRIES {
                let handle = client.create_from_slice(&vec![0u8; n_f32 * 4]);
                match client.read_one(handle.clone()) {
                    Ok(bytes) if bytes.len() == n_f32 * 4 => return Some(handle),
                    verdict => {
                        if attempt < VERIFY_RETRIES {
                            std::thread::sleep(std::time::Duration::from_millis(
                                VERIFY_RETRY_DELAY_MS,
                            ));
                        } else {
                            eprintln!(
                                "[i1243-capture] {tag}: verify FAILED after {VERIFY_RETRIES} retries (last verdict {verdict:?}) — capture passes will refuse loud"
                            );
                        }
                    }
                }
            }
            None
        };
        let capture_staging_elems = config.n_layer * e;
        let capture_staging = create_verified(
            &client,
            capture_staging_elems,
            "capture staging (load-time)",
        );
        // The half-B twins (issue 1170): same element count, f16 bytes. The
        // cast kernel writes every element before any GEMM reads them.
        let batch_h = |n_f32: usize| client.create_from_slice(&vec![0u8; n_f32 * 2]);
        let (norm_x_b_h, hidden_b_h, rec_n_b_h, attn_out_b_h) = if half_b_armed {
            (
                Some(batch_h(chunk * e)),
                Some(batch_h(chunk * config.mlp_hidden)),
                Some(batch_h(chunk * n_v * hd_v)),
                Some(batch_h(chunk * config.n_head * hd)),
            )
        } else {
            (None, None, None, None)
        };
        let x_b = batch(chunk * e);
        let norm_x_b = batch(chunk * e);
        let tmp_b = batch(chunk * e);
        let qkv_b = batch(chunk * l_qkv);
        let conv_out_b = batch(chunk * l_qkv);
        let qkvx_exp_b = batch(chunk * 3 * n_v * hd_v);
        let rec_b = batch(chunk * n_v * hd_v);
        let rec_n_b = batch(chunk * n_v * hd_v);
        let z_b = batch(chunk * n_v * hd_v);
        let beta_b = batch(chunk * n_v);
        let decay_b = batch(chunk * n_v);
        let a_b = batch(chunk * n_v);
        let b_b = batch(chunk * n_v);
        let qg_b = batch(chunk * 2 * config.n_head * hd);
        let q_b = batch(chunk * config.n_head * hd);
        let gate_b = batch(chunk * config.n_head * hd);
        let attn_out_b = batch(chunk * config.n_head * hd);
        let k_b = batch(chunk * kvd);
        let v_b = batch(chunk * kvd);
        let gateup_b = batch(chunk * config.mlp_hidden);
        let up_b = batch(chunk * config.mlp_hidden);
        let hidden_b = batch(chunk * config.mlp_hidden);
        let logits_b = batch(vocab);

        // Decode set.
        let x = batch(e);
        let norm_x = batch(e);
        let tmp = batch(e);
        let qkv = batch(l_qkv);
        let qkv_exp = batch(3 * n_v * hd_v);
        let rec = batch(n_v * hd_v);
        let z = batch(n_v * hd_v);
        let beta = batch(n_v);
        let decay = batch(n_v);
        let a_raw = batch(n_v);
        let b_raw = batch(n_v);
        let qg = batch(2 * config.n_head * hd);
        let q = batch(config.n_head * hd);
        let gate = batch(config.n_head * hd);
        let attn_out = batch(config.n_head * hd);
        let k = batch(kvd);
        let v = batch(kvd);
        let mlp_gate = batch(config.mlp_hidden);
        let mlp_up = batch(config.mlp_hidden);
        let mlp_hidden_h = batch(config.mlp_hidden);
        let logits = batch(vocab);

        // i1243 T3-d: the decode residual row is the capture COPY SOURCE —
        // verify it reads back (the same reservation-casualty class; an
        // unbound x makes every capture dead regardless of the staging).
        let x_verify = create_verified(&client, e, "decode residual x (load-time)");
        if x_verify.is_none() {
            eprintln!(
                "[i1243-capture] x failed load-time verify — capture passes will refuse loud"
            );
        }

        // State — wgpu buffers are zero-initialized (WebGPU spec); these
        // allocations are the zero_state of record at boot.
        let dims = StateDims {
            gdn: n_v * config.head_k_dim * hd_v,
            conv: l_qkv * config.conv_kernel,
            kv: ctx_len * kvd,
        };
        let mut gdn_states = Vec::with_capacity(config.n_layer);
        let mut conv_states = Vec::with_capacity(config.n_layer);
        let mut kv_key_caches = Vec::with_capacity(config.n_layer);
        let mut kv_value_caches = Vec::with_capacity(config.n_layer);
        for kind in &config.layer_types {
            match kind {
                Qwen38WgpuLayerType::Deltanet => {
                    gdn_states.push(Some(batch(dims.gdn)));
                    conv_states.push(Some(batch(dims.conv)));
                    kv_key_caches.push(None);
                    kv_value_caches.push(None);
                }
                Qwen38WgpuLayerType::Attention => {
                    gdn_states.push(None);
                    conv_states.push(None);
                    kv_key_caches.push(Some(batch(dims.kv)));
                    kv_value_caches.push(Some(batch(dims.kv)));
                }
            }
        }

        let gdn_count = config
            .layer_types
            .iter()
            .filter(|k| **k == Qwen38WgpuLayerType::Deltanet)
            .count();

        // The chunked-GDN scan route (issue 1150 follow-up 2): opt-in,
        // promote-only (`RIIR_QWEN38_GDN_CHUNKED=1` the exact literal). Off
        // = no scratch, no branch ever taken (the incumbent path
        // byte-identical, G3). The route needs the SQUARE GDN state the
        // chunkwise family indexes ([h, d, d]).
        let gdn_chunk_armed = crate::qwen38_gdn_chunked_route::armed();
        if gdn_chunk_armed && hd_v != config.head_k_dim {
            return Err(format!(
                "RIIR_QWEN38_GDN_CHUNKED=1 requires the square GDN state \
                 (head_v {hd_v} != head_k {}) — refuse loud, never mis-index",
                config.head_k_dim
            ));
        }
        let gdn_chunk = gdn_chunk_armed
            .then(|| crate::qwen38_gdn_chunked_route::GdnChunkedScratch::new(&client, n_v, hd_v));
        if gdn_chunk_armed {
            eprintln!(
                "[Issue 1150] chunked-GDN scan route armed (window {}, {} windows/chunk; \
                 lossy-class arm — argmax disclosure required, never a parity claim)",
                crate::qwen38_gdn_chunked_route::GDN_CHUNK_C,
                chunk / crate::qwen38_gdn_chunked_route::GDN_CHUNK_C,
            );
        }

        if lm_q6k_armed {
            eprintln!(
                "[Issue 1150] Q6_K packed tail armed (~2.1 GB resident, the 10.7 GB f32 \
                 dequant skipped; 1e-5 re-association class — never a parity claim)"
            );
        }
        println!(
            "[qwen38-wgpu] loaded: {} layers ({gdn_count} GDN / {} attn), vocab {vocab}, \
             wte host {big_gb:.1} GB, lm_head {lm_chunks} chunks of {lm_chunk_rows} rows, \
             ctx {ctx_len}, chunk {chunk}",
            config.n_layer,
            config.n_layer - gdn_count,
        );

        let decode_only = !layers.iter().all(Qwen38WgpuLayerWeights::has_gemm);
        if decode_only {
            eprintln!(
                "[qwen38-wgpu] packed layer weights without a batched kernel: prompts are \
                 ingested one token at a time"
            );
        }
        Ok(Self {
            client,
            config,
            layers,
            decode_only,
            wte_host,
            lm_head_chunks,
            lm_head_q6k_chunks,
            lm_head_q6k_d,
            lm_chunk_rows,
            output_norm,
            chunk,
            max_ctx: ctx_len,
            x_b,
            norm_x_b,
            tmp_b,
            qkv_b,
            conv_out_b,
            qkvx_exp_b,
            rec_b,
            rec_n_b,
            z_b,
            beta_b,
            decay_b,
            a_b,
            b_b,
            qg_b,
            q_b,
            gate_b,
            attn_out_b,
            k_b,
            v_b,
            gateup_b,
            up_b,
            hidden_b,
            logits_b,
            norm_x_b_h,
            hidden_b_h,
            rec_n_b_h,
            attn_out_b_h,
            attn_tensor,
            #[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
            census,
            ablate,
            #[cfg(feature = "cq3_calibrate")]
            cq3_capture: None,
            x,
            capture_staging,
            norm_x,
            tmp,
            qkv,
            qkv_exp,
            rec,
            z,
            beta,
            decay,
            a_raw,
            b_raw,
            qg,
            q,
            gate,
            attn_out,
            k,
            v,
            mlp_gate,
            mlp_up,
            mlp_hidden: mlp_hidden_h,
            logits,
            gdn_states,
            conv_states,
            kv_key_caches,
            kv_value_caches,
            gdn_chunk,
            pass_states: None,
            loop_lora: None,
            loop_lora_scratch: None,
            rope_rows: None,
            rope_decode_pos: None,
            pos: 0,
        })
    }

    /// Issue 1260 T1 leg (2): give layers `layers` `passes` independent
    /// state sets (GDN S, conv, KV), all zeroed, pass 0 active. `passes = 1`
    /// drops back to the stock single set. Layers outside the range keep
    /// their one shared set. The extra sets cost `(passes − 1) ×` the
    /// range's state bytes on the device.
    pub fn alloc_pass_states(
        &mut self,
        passes: usize,
        layers: std::ops::Range<usize>,
    ) -> Result<(), String> {
        let n = self.layers.len();
        if passes == 0 {
            return Err("alloc_pass_states: passes must be >= 1".into());
        }
        if layers.start >= layers.end || layers.end > n {
            return Err(format!(
                "pass-state range {layers:?} invalid for {n} layers"
            ));
        }
        if self.pass_states.is_some() {
            self.select_pass(0)?;
        }
        self.pass_states = None;
        if passes == 1 {
            return Ok(());
        }
        let parked = (0..passes)
            .map(|p| (p > 0).then(|| self.zeroed_parked(&layers)))
            .collect();
        self.pass_states = Some(PassStates {
            range: layers,
            active: 0,
            parked,
        });
        Ok(())
    }

    /// Issue 1260 T1 leg (4): arm (or disarm with `None`) a looped-adapter
    /// LoRA bank — every wrapped GEMM of a covered layer then adds its
    /// LoRA delta. Scratch grows to the bank's widest projection once.
    pub fn arm_loop_lora(
        &mut self,
        bank: Option<std::sync::Arc<crate::qwen38_loop_lora::GpuLoraSet>>,
    ) {
        if let Some(b) = bank.as_ref() {
            let (have_out, have_r) = self
                .loop_lora_scratch
                .as_ref()
                .map_or((0, 0), |s| (s.2, s.3));
            if b.max_out > have_out || b.max_rank_pad > have_r {
                let (out, r) = (b.max_out.max(have_out), b.max_rank_pad.max(have_r));
                let p = self.chunk;
                let h = self.client.empty(p * r * 4);
                let d = self.client.empty(p * out * 4);
                self.loop_lora_scratch = Some((h, d, out, r));
            }
        }
        self.loop_lora = bank;
    }

    /// The leg-(4) hook: `out += LoRA(src)` for layer `li`'s `site` when the
    /// armed bank covers it (two f32 tile GEMMs + one add); a no-op on the
    /// stock lane. `src` is the base GEMM's f32 SOURCE (never the f16 twin).
    fn loop_lora_add(
        &self,
        li: usize,
        site: crate::qwen38_loop_lora::LoopLoraSite,
        src: &Handle,
        out: &Handle,
        p: usize,
    ) {
        let Some(l) = self.loop_lora.as_ref().and_then(|b| b.get(li, site)) else {
            return;
        };
        let (h, d, _, _) = self
            .loop_lora_scratch
            .as_ref()
            .expect("armed bank has scratch");
        let r = l.rank_pad;
        unsafe {
            if p == 1 {
                // Decode (T2.0): the tile GEMM needs p % 32 — one row rides
                // the GEMV kernel (`out[m] = W[m × n] · x[n]`), same layout.
                crate::gemv_cubecl::GemvCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    l.a.clone(),
                    src.clone(),
                    h.clone(),
                    r,
                    l.in_dim,
                );
                crate::gemv_cubecl::GemvCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    l.b.clone(),
                    h.clone(),
                    d.clone(),
                    l.out_dim,
                    r,
                );
            } else {
                crate::gemm_q4k_tile_cubecl::GemmF32TileCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    l.a.clone(),
                    src.clone(),
                    h.clone(),
                    r,
                    l.in_dim,
                    p,
                );
                crate::gemm_q4k_tile_cubecl::GemmF32TileCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    l.b.clone(),
                    h.clone(),
                    d.clone(),
                    l.out_dim,
                    r,
                    p,
                );
            }
            crate::norms_cubecl::ResidualAddCubeCL::launch::<ActiveRuntime>(
                &self.client,
                out.clone(),
                d.clone(),
                out.clone(),
                p * l.out_dim,
            );
        }
    }

    /// Number of state sets on the pass range (1 = stock lane).
    pub fn pass_count(&self) -> usize {
        self.pass_states.as_ref().map_or(1, |ps| ps.parked.len())
    }

    /// Make pass `pass`'s state set live for the range (a handle swap).
    pub fn select_pass(&mut self, pass: usize) -> Result<(), String> {
        let count = self.pass_count();
        if pass >= count {
            return Err(format!("select_pass({pass}) but only {count} pass set(s)"));
        }
        let Some(mut ps) = self.pass_states.take() else {
            return Ok(());
        };
        if ps.active != pass {
            let incoming = ps.parked[pass].take().expect("non-active pass is parked");
            let outgoing = self.swap_live_states(&ps.range, incoming);
            ps.parked[ps.active] = Some(outgoing);
            ps.active = pass;
        }
        self.pass_states = Some(ps);
        Ok(())
    }

    /// Swap `incoming` into the live vectors over `range`; return the
    /// handles it displaced.
    fn swap_live_states(
        &mut self,
        range: &std::ops::Range<usize>,
        mut incoming: ParkedStates,
    ) -> ParkedStates {
        for (i, li) in range.clone().enumerate() {
            std::mem::swap(&mut self.gdn_states[li], &mut incoming.gdn[i]);
            std::mem::swap(&mut self.conv_states[li], &mut incoming.conv[i]);
            std::mem::swap(&mut self.kv_key_caches[li], &mut incoming.key[i]);
            std::mem::swap(&mut self.kv_value_caches[li], &mut incoming.value[i]);
        }
        incoming
    }

    fn state_dims(&self) -> StateDims {
        StateDims {
            gdn: self.config.n_v_heads * self.config.head_k_dim * self.config.head_v_dim,
            conv: self.config.l_qkv_out() * self.config.conv_kernel,
            kv: self.max_ctx * self.config.kvd(),
        }
    }

    /// Fresh zeroed handles shaped like the live set over `range`.
    fn zeroed_parked(&self, range: &std::ops::Range<usize>) -> ParkedStates {
        let dims = self.state_dims();
        let zero = |live: &Option<Handle>, elems: usize| {
            live.as_ref()
                .map(|_| self.client.create_from_slice(&vec![0u8; elems * 4]))
        };
        let r = range.clone();
        ParkedStates {
            gdn: r
                .clone()
                .map(|li| zero(&self.gdn_states[li], dims.gdn))
                .collect(),
            conv: r
                .clone()
                .map(|li| zero(&self.conv_states[li], dims.conv))
                .collect(),
            key: r
                .clone()
                .map(|li| zero(&self.kv_key_caches[li], dims.kv))
                .collect(),
            value: r
                .map(|li| zero(&self.kv_value_caches[li], dims.kv))
                .collect(),
        }
    }

    pub fn pos(&self) -> usize {
        self.pos
    }
    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Full context reset (KV, GDN recurrent S, conv states — all re-zeroed).
    pub fn zero_state(&mut self) {
        let dims = StateDims {
            gdn: self.config.n_v_heads * self.config.head_k_dim * self.config.head_v_dim,
            conv: self.config.l_qkv_out() * self.config.conv_kernel,
            kv: self.max_ctx * self.config.kvd(),
        };
        let mut zeros_gdn = vec![0u8; dims.gdn * 4];
        let mut zeros_conv = vec![0u8; dims.conv * 4];
        let mut zeros_kv = vec![0u8; dims.kv * 4];
        for s in self.gdn_states.iter_mut() {
            if s.is_some() {
                *s = Some(self.client.create_from_slice(&zeros_gdn));
            }
        }
        for s in self.conv_states.iter_mut() {
            if s.is_some() {
                *s = Some(self.client.create_from_slice(&zeros_conv));
            }
        }
        for s in self.kv_key_caches.iter_mut() {
            if s.is_some() {
                *s = Some(self.client.create_from_slice(&zeros_kv));
            }
        }
        for s in self.kv_value_caches.iter_mut() {
            if s.is_some() {
                *s = Some(self.client.create_from_slice(&zeros_kv));
            }
        }
        zeros_gdn.fill(1);
        zeros_conv.fill(1);
        zeros_kv.fill(1);
        let _ = (zeros_gdn, zeros_conv, zeros_kv);
        // Issue 1260 T1 leg (2): every parked pass set re-zeroes too (the
        // active one already did above, through the live vectors).
        if let Some(mut ps) = self.pass_states.take() {
            for slot in ps.parked.iter_mut() {
                if slot.is_some() {
                    *slot = Some(self.zeroed_parked(&ps.range));
                }
            }
            self.pass_states = Some(ps);
        }
        self.pos = 0;
    }

    /// The compute client (state-io lanes outside this module — the
    /// FlashStates cell harness — read/write state handles through it).
    pub fn client(&self) -> &ComputeClient<ActiveRuntime> {
        &self.client
    }

    /// The (K, V) cache handles of one attention layer.
    pub fn kv_cache_handles(&self, li: usize) -> Option<(Handle, Handle)> {
        Some((
            self.kv_key_caches.get(li)?.clone()?,
            self.kv_value_caches.get(li)?.clone()?,
        ))
    }

    /// One layer's GDN recurrent-state handle (attention layers carry None).
    pub fn gdn_state_handle(&self, li: usize) -> Option<Handle> {
        self.gdn_states.get(li)?.clone()
    }

    /// One layer's conv-window handle (attention layers carry None).
    pub fn conv_state_handle(&self, li: usize) -> Option<Handle> {
        self.conv_states.get(li)?.clone()
    }

    /// Write ONE layer's state slot in place (the buffer keeps its
    /// allocation — data move, never a re-home; the restore-over-live
    /// posture the FlashStates harness walks use). `bytes` is the raw
    /// little-endian f32 payload, exactly [`Self::state_bytes_len`] long
    /// for the kind.
    pub fn write_layer_state(&self, li: usize, kind: StateKind, bytes: &[u8]) {
        let slot = match kind {
            StateKind::Gdn => self.gdn_states.get(li).and_then(|s| s.as_ref()),
            StateKind::Conv => self.conv_states.get(li).and_then(|s| s.as_ref()),
            StateKind::KvKey => self.kv_key_caches.get(li).and_then(|s| s.as_ref()),
            StateKind::KvValue => self.kv_value_caches.get(li).and_then(|s| s.as_ref()),
        };
        if let Some(h) = slot {
            self.client
                .write(h, cubecl::bytes::Bytes::from_bytes_vec(bytes.to_vec()));
        }
    }

    /// Read ONE layer's state slot (the per-layer half of
    /// [`Self::checkpoint_state`] — the FlashStates capture path reads the
    /// small GDN/conv slots without the whole-window KV rows).
    ///
    /// `Ok(None)` = the layer has no such state; `Err` = the read failed.
    pub fn layer_state_bytes(&self, li: usize, kind: StateKind) -> Result<Option<Vec<u8>>, String> {
        let dims = StateDims {
            gdn: self.config.n_v_heads * self.config.head_k_dim * self.config.head_v_dim,
            conv: self.config.l_qkv_out() * self.config.conv_kernel,
            kv: self.max_ctx * self.config.kvd(),
        };
        let (slots, len) = match kind {
            StateKind::Gdn => (&self.gdn_states, dims.gdn),
            StateKind::Conv => (&self.conv_states, dims.conv),
            StateKind::KvKey => (&self.kv_key_caches, dims.kv),
            StateKind::KvValue => (&self.kv_value_caches, dims.kv),
        };
        slots
            .get(li)
            .and_then(|s| s.as_ref())
            .map(|h| self.read_state(h, len, li, kind))
            .transpose()
    }

    /// One state buffer's bytes; a failed read is an `Err`, never a zeroed
    /// state (Issue 1375).
    fn read_state(
        &self,
        h: &Handle,
        len: usize,
        li: usize,
        kind: StateKind,
    ) -> Result<Vec<u8>, String> {
        checked_bytes(
            self.client.read_one(h.clone()),
            len * 4,
            &format!("qwen38 dense {kind:?} state, layer {li}"),
        )
    }

    /// f32 element count of one layer's state slot for `kind` (the harness
    /// sizes arenas and staging from it).
    pub fn state_elems(&self, kind: StateKind) -> usize {
        match kind {
            StateKind::Gdn => {
                self.config.n_v_heads * self.config.head_k_dim * self.config.head_v_dim
            }
            StateKind::Conv => self.config.l_qkv_out() * self.config.conv_kernel,
            StateKind::KvKey | StateKind::KvValue => self.max_ctx * self.config.kvd(),
        }
    }

    /// The prompt-ingest chunk (tokens per batched pass) — the drive
    /// partition's batch width.
    pub fn chunk_tokens(&self) -> usize {
        self.chunk
    }

    fn argmax_first(v: &[f32]) -> u32 {
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, &x) in v.iter().enumerate() {
            if x > bv {
                bv = x;
                best = i;
            }
        }
        best as u32
    }

    /// The logits row behind `handle`. A failed, short or degenerate read is
    /// an `Err`, never token 0 (Issue 1375). An ablation cell leaves buffers
    /// stale on purpose, so only the read itself is checked there.
    fn read_logits(&self, handle: &Handle) -> Result<Vec<f32>, String> {
        let what = "qwen38 dense logits";
        let row = checked_f32(
            self.client.read_one(handle.clone()),
            self.config.vocab_size,
            what,
        )?;
        if self.ablate.is_none() {
            check_logits(&row, what)?;
        }
        Ok(row)
    }

    /// One decode step: token at `pos`, returns the greedy argmax.
    pub fn forward_token(&mut self, token: u32, pos: usize) -> Result<u32, String> {
        self.forward_token_inner(token, pos, None, None)
    }

    /// Issue 1179 T1: one decode step that additionally reads back the FULL
    /// logits row and (optionally) the residual stream after the named
    /// layers. The forward path is byte-identical to
    /// [`Self::forward_token`] — the captures are pure read-backs of `x`
    /// (20 KB per layer) and the logits handle.
    /// Returns (argmax, logits, per-capture-layer x rows in `capture_layers`
    /// order).
    ///
    /// i1243 T3-d Design A: the captured residuals are copied DEVICE-side
    /// into a staging buffer during the step (no host readback mid-stream
    /// — the 2026-12-25 bookings proved every mid-forward `read_one`
    /// fails on this box while post-step reads succeed) and read ONCE
    /// post-step. Readbacks that STILL fail never escape as garbage: the
    /// boundary validates and refuses loud naming the layer/pos. Callers
    /// already propagate the Err.
    pub fn forward_token_capture(
        &mut self,
        token: u32,
        pos: usize,
        capture_layers: &[usize],
    ) -> Result<TokenCapture, String> {
        let mut logits = Vec::new();
        let argmax =
            self.forward_token_inner(token, pos, Some(capture_layers), Some(&mut logits))?;
        // i1243 T3-d Design A: the captured residuals rode device-side
        // staging copies during the step (`token_layers`); ONE post-step
        // host readback of the whole staging buffer — the class the
        // 2026-12-25 logits probe proved working on this box, where every
        // mid-forward `read_one(self.x)` fails. Post-step read + bounded
        // retry, then the same loud fence on any empty row (deferred,
        // never weakened).
        let staging = self.capture_staging.clone().ok_or_else(|| {
            format!(
                "capture pass completed without a staging buffer (capture_layers {capture_layers:?} matched no layer) at pos {pos}"
            )
        })?;
        let e = self.config.n_embd;
        let total = capture_layers.len() * e;
        const CAPTURE_READ_RETRIES: usize = 4;
        const CAPTURE_READ_RETRY_DELAY_MS: u64 = 50;
        let mut bytes = self
            .client
            .read_one(staging)
            .map(|b| bytemuck::cast_slice(&b).to_vec())
            .unwrap_or_default();
        if bytes.is_empty() {
            for attempt in 1..=CAPTURE_READ_RETRIES {
                std::thread::sleep(std::time::Duration::from_millis(
                    CAPTURE_READ_RETRY_DELAY_MS,
                ));
                bytes = self
                    .client
                    .read_one(self.capture_staging.clone().expect("staging checked"))
                    .map(|b| bytemuck::cast_slice(&b).to_vec())
                    .unwrap_or_default();
                if !bytes.is_empty() {
                    eprintln!(
                        "[i1243-capture] staging readback bridged on retry {attempt} at pos {pos}"
                    );
                    break;
                }
            }
        }
        if bytes.len() < total {
            return Err(format!(
                "capture staging readback returned {} f32 (want {total}) at pos {pos} — the device read failed (the i1243 mid-forward readback class, read post-step); refusing loud instead of laundering it into the capture data",
                bytes.len()
            ));
        }
        let mut captures: Vec<Vec<f32>> = Vec::with_capacity(capture_layers.len());
        for slot in 0..capture_layers.len() {
            captures.push(bytes[slot * e..(slot + 1) * e].to_vec());
        }
        for (i, row) in captures.iter().enumerate() {
            if row.is_empty() {
                return Err(format!(
                    "capture readback for layer {} returned an EMPTY row at pos {pos} — \
                     the device read failed (degraded allocator / wedge class); refusing \
                     loud instead of laundering it into the capture data",
                    capture_layers[i]
                ));
            }
        }
        Ok((argmax, logits, captures))
    }

    /// Issue 1300: one decode step whose logits READBACK is DEFERRED - the
    /// full step (embed + layers + tail) DISPATCHES into `into_b` (the
    /// caller alternates `self.logits` / `self.logits_b`) and returns
    /// WITHOUT the blocking GPU->host read. The caller reads the buffer
    /// later via [`Self::chunk_logits`] (logits_b) or
    /// [`Self::token_logits`] (logits) - by which time later steps have
    /// been dispatched, so the GPU pipeline overlaps with the CPU read.
    /// The kernel sequence is identical to [`Self::forward_token_capture`]
    /// (same launches, same order); only the CPU-side readback TIMING
    /// moves - per-position logits bits are device-identical, so the
    /// downstream folds/digests are bit-identical. Capture layers are
    /// unsupported on the deferred path (the census reads none); captures
    /// need the immediate form.
    pub fn forward_token_capture_deferred(
        &mut self,
        token: u32,
        pos: usize,
        into_b: bool,
    ) -> Result<(), String> {
        if pos + 1 > self.max_ctx {
            return Err(format!("pos {} exceeds ctx {}", pos, self.max_ctx));
        }
        self.token_embed(token)?;
        self.token_layers(0..self.layers.len(), pos, None);
        if into_b {
            let out = self.logits_b.clone();
            self.token_tail_logits_launch_into(&out);
        } else {
            let out = self.logits.clone();
            self.token_tail_logits_launch_into(&out);
        }
        self.pos = pos + 1;
        Ok(())
    }

    /// Issue 1300: the deferred step's greedy argmax + full logits row -
    /// the blocking read the pipeline deferred (the caller invokes this
    /// AFTER later steps' dispatches).
    pub fn read_deferred_capture(&self, from_b: bool) -> Result<(u32, Vec<f32>), String> {
        let logits = if from_b {
            self.read_logits(&self.logits_b)
        } else {
            self.read_logits(&self.logits)
        }?;
        let argmax = Self::argmax_first(&logits);
        Ok((argmax, logits))
    }

    fn forward_token_inner(
        &mut self,
        token: u32,
        pos: usize,
        capture_layers: Option<&[usize]>,
        logits_out: Option<&mut Vec<f32>>,
    ) -> Result<u32, String> {
        if pos + 1 > self.max_ctx {
            return Err(format!("pos {} exceeds ctx {}", pos, self.max_ctx));
        }
        self.token_embed(token)?;
        self.token_layers(0..self.layers.len(), pos, capture_layers);
        let logits = self.token_tail_logits()?;
        if let Some(out) = logits_out {
            *out = logits.clone();
        }
        self.pos = pos + 1;
        Ok(Self::argmax_first(&logits))
    }

    /// Issue 1260 T2.0 — the layer-range seam over the DECODE body (leg 1's
    /// chunk seam, one row): runs layers `layers` for one token at `pos` on
    /// the resident hidden row ([`Self::token_hidden_handle`]). Embeds only
    /// when the range starts at 0; norm + lm_head (readable via
    /// [`Self::token_logits`]) and the `pos` advance only when it ends at the
    /// last layer. The decode body carries no cross-layer fusion, so ANY cut
    /// is bit-identical to [`Self::forward_token`].
    pub fn forward_token_range(
        &mut self,
        token: u32,
        pos: usize,
        layers: std::ops::Range<usize>,
    ) -> Result<(), String> {
        let n = self.layers.len();
        if layers.start >= layers.end || layers.end > n {
            return Err(format!("layer range {layers:?} invalid for {n} layers"));
        }
        if pos + 1 > self.max_ctx {
            return Err(format!("pos {} exceeds ctx {}", pos, self.max_ctx));
        }
        if layers.start == 0 {
            self.token_embed(token)?;
        }
        let last = layers.end == n;
        self.token_layers(layers, pos, None);
        if last {
            self.token_tail_logits_launch();
            self.pos = pos + 1;
        }
        Ok(())
    }

    /// Plan 622 T5.3 — [`Self::forward_token_range`] with the KV write slot
    /// (`slot`: append row + attention length `slot + 1`) DECOUPLED from the
    /// rotation position `rope_pos`. The pruned decode fold runs layers
    /// `> L` at the packed slot clock while rotating at the full-prompt
    /// clock; `rope_pos == slot` is the stock call, bit for bit.
    pub fn forward_token_range_at(
        &mut self,
        token: u32,
        slot: usize,
        rope_pos: usize,
        layers: std::ops::Range<usize>,
    ) -> Result<(), String> {
        self.rope_decode_pos = Some(rope_pos);
        let r = self.forward_token_range(token, slot, layers);
        self.rope_decode_pos = None;
        r
    }

    /// Plan 622 T5.2 — [`Self::ingest_chunk_range`] with PACKED KV slots
    /// `base_slot..base_slot + chunk` and per-row ORIGINAL rotation
    /// positions `rope_rows` (length `chunk`, strictly ascending — the
    /// kept set's order). Causality is by slot, which is the kept order, so
    /// a kept query attends exactly to the kept keys before it (the CPU
    /// reference's subset-softmax law). `rope_rows = base_slot..` is the
    /// stock call, bit for bit.
    pub fn ingest_chunk_range_at(
        &mut self,
        tokens: &[u32],
        base_slot: usize,
        rope_rows: &[usize],
        layers: std::ops::Range<usize>,
    ) -> Result<(), String> {
        if rope_rows.len() != self.chunk {
            return Err(format!(
                "ingest_chunk_range_at needs {} rope rows, got {}",
                self.chunk,
                rope_rows.len()
            ));
        }
        if rope_rows.windows(2).any(|w| w[1] <= w[0]) {
            return Err("ingest_chunk_range_at: rope rows must be strictly ascending".into());
        }
        self.rope_rows = Some(rope_rows.to_vec());
        let r = self.ingest_chunk_range(tokens, base_slot, layers);
        self.rope_rows = None;
        r
    }

    /// Read the decode body's resident hidden row (`[n_embd]` f32).
    pub fn token_hidden(&self) -> Result<Vec<f32>, String> {
        self.client
            .read_one(self.x.clone())
            .map(|b| bytemuck::cast_slice::<u8, f32>(&b)[..self.config.n_embd].to_vec())
            .map_err(|e| format!("token_hidden read: {e:?}"))
    }

    /// Replace the decode body's resident hidden row (length `n_embd`) —
    /// the seam a range starting above layer 0 consumes.
    pub fn set_token_hidden(&mut self, row: &[f32]) -> Result<(), String> {
        let e = self.config.n_embd;
        if row.len() != e {
            return Err(format!(
                "set_token_hidden needs {e} floats, got {}",
                row.len()
            ));
        }
        self.client.write(
            &self.x,
            cubecl::bytes::Bytes::from_bytes_vec(bytemuck::cast_slice(row).to_vec()),
        );
        Ok(())
    }

    /// The decode body's resident hidden row (`[n_embd]` f32).
    pub fn token_hidden_handle(&self) -> Handle {
        self.x.clone()
    }

    /// The decode tail's logits `[vocab]` (after a range ending at the last
    /// layer, or a `forward_token`).
    pub fn token_logits(&self) -> Result<Vec<f32>, String> {
        self.read_logits(&self.logits)
    }

    /// x = wte[token] — host lookup + row upload (module doc: Metal buffer
    /// limits forbid the 5 GB f32 wte buffer).
    fn token_embed(&mut self, token: u32) -> Result<(), String> {
        let (vocab, e) = (self.config.vocab_size, self.config.n_embd);
        let t = token as usize;
        if t >= vocab {
            return Err(format!("token {t} out of vocab {vocab}"));
        }
        // Issue 1178 T1: the `d_embed` ablation cell skips the write — the
        // row bytes go stale under the layers (measurement-only, fixed
        // topology; see qwen38_ablate).
        if !self.ablate_skip("d_embed") {
            self.client.write(
                &self.x,
                cubecl::bytes::Bytes::from_bytes_vec(
                    bytemuck::cast_slice(&self.wte_host[t * e..(t + 1) * e]).to_vec(),
                ),
            );
        }
        Ok(())
    }

    fn token_layers(
        &mut self,
        range: std::ops::Range<usize>,
        pos: usize,
        capture_layers: Option<&[usize]>,
    ) {
        let eps = self.config.rms_norm_eps;
        for li in range {
            let lw = self.layers[li].clone();
            match lw.kind {
                Qwen38WgpuLayerType::Deltanet => self.decode_gdn_layer(li, &lw, eps),
                Qwen38WgpuLayerType::Attention => self.decode_attn_layer(li, &lw, pos, eps),
            }
            // Issue 1179 T1: the residual stream AFTER layer li is the
            // speculator's captured feature (uzu capture_residual = the
            // post-layer residual add — the next layer's input).
            if let Some(layers) = capture_layers
                && layers.contains(&li)
            {
                // i1243 T3-d Design A: the post-layer-li residual is COPIED
                // device-side into the capture staging buffer — NO host
                // readback mid-stream. The 2026-12-25 bookings #9–#12
                // proved the mid-forward `read_one(self.x)` fails
                // deterministically on this box (256/256 retry battery,
                // sync-quiesced too) while post-step reads (the logits
                // probe, exit 0) succeed; `forward_token_capture` reads
                // the whole staging ONCE after the step and splits rows.
                // `captures_out` no longer fills here — the caller's vec
                // is built post-step from the staging read.
                let slot = layers.iter().position(|l| l == &li);
                let slot = match slot {
                    Some(s) => s,
                    None => continue,
                };
                let e = self.config.n_embd;
                // The staging is created (and creation-verified) AT LOAD —
                // the lazy mid-run creation was booking #13's casualty
                // (created inside the still-active reservation cascade, its
                // host readback never worked). None ⇒ the load-time verify
                // failed; skip the copy and let the caller refuse loud.
                let Some(staging) = self.capture_staging.clone() else {
                    return;
                };
                let src = self.x.clone();
                let slot_off = (slot * e * 4) as u64;
                // Safety: src (x, e f32) and the dst slot view (staging at
                // byte offset slot·e·4, e f32) do not overlap; views cover
                // ≥ e f32 each (the flashstates_cell arena-slot form).
                unsafe {
                    crate::copy_range_cubecl::copy_range_f32_launch(
                        &self.client,
                        src,
                        staging.offset_start(slot_off),
                        e,
                    );
                }
            }
        }
    }

    /// Tail: norm + lm_head, then the logits read.
    fn token_tail_logits(&mut self) -> Result<Vec<f32>, String> {
        self.token_tail_logits_launch();
        self.read_logits(&self.logits)
    }

    fn token_tail_logits_launch(&mut self) {
        let out = self.logits.clone();
        self.token_tail_logits_launch_into(&out);
    }

    /// Issue 1300: the tail launch into an EXPLICIT buffer - the decode
    /// loop's double-buffered readback pipeline writes the inactive logits
    /// buffer while the CPU reads the active one (the kernels execute in
    /// dispatch order on the stream, so the sequencing is exact; only the
    /// CPU-side readback TIMING moves - the math is untouched).
    fn token_tail_logits_launch_into(&mut self, out: &Handle) {
        let (vocab, e, eps) = (
            self.config.vocab_size,
            self.config.n_embd,
            self.config.rms_norm_eps,
        );
        unsafe {
            if !self.ablate_skip("d_out_norm") {
                crate::norms_cubecl::RmsNormCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    self.x.clone(),
                    self.output_norm.clone(),
                    self.norm_x.clone(),
                    e,
                    eps,
                );
            }
            if !self.ablate_skip("d_lm_head") {
                for (ci, chunk_handle) in self.lm_head_chunks.iter().enumerate() {
                    let c0 = ci * self.lm_chunk_rows;
                    let rows = self.lm_chunk_rows.min(vocab - c0);
                    let dst = out.clone().offset_start((c0 * 4) as u64);
                    crate::gemv_cubecl::GemvCubeCL::launch::<ActiveRuntime>(
                        &self.client,
                        chunk_handle.clone(),
                        self.norm_x.clone(),
                        dst,
                        rows,
                        e,
                    );
                }
                for (ci, w_handle) in self.lm_head_q6k_chunks.iter().enumerate() {
                    let c0 = ci * self.lm_chunk_rows;
                    let rows = self.lm_chunk_rows.min(vocab - c0);
                    let dst = out.clone().offset_start((c0 * 4) as u64);
                    crate::gemv_q6k_cubecl::GemvQ6KCubeCL::launch::<ActiveRuntime>(
                        &self.client,
                        w_handle.clone(),
                        self.lm_head_q6k_d[ci].clone(),
                        self.norm_x.clone(),
                        dst,
                        rows,
                        e,
                    );
                }
            }
        }
    }

    fn decode_gdn_layer(&mut self, li: usize, lw: &Qwen38WgpuLayerWeights, eps: f32) {
        let c = &self.config;
        let e = c.n_embd;
        let l_qkv = c.l_qkv_out();
        let n_v = c.n_v_heads;
        let hd_v = c.head_v_dim;
        let state = self.gdn_states[li].clone().expect("gdn state");
        let conv_state = self.conv_states[li].clone().expect("conv state");
        let qkv = lw.qkv.clone().expect("qkv");
        let z_w = lw.z.clone().expect("z");
        let alpha = lw.ssm_alpha.clone().expect("alpha");
        let beta_w = lw.ssm_beta.clone().expect("beta");
        let conv_w = lw.ssm_conv1d.clone().expect("conv1d");
        let ssm_a = lw.ssm_a.clone().expect("ssm_a");
        let dt_bias = lw.ssm_dt_bias.clone().expect("dt_bias");
        let ssm_norm = lw.ssm_norm.clone().expect("ssm_norm");
        let ssm_out = lw.ssm_out.clone().expect("ssm_out");

        unsafe {
            if !self.ablate_skip("d_entry_norm") {
                crate::norms_cubecl::RmsNormCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    self.x.clone(),
                    lw.attn_norm.clone(),
                    self.norm_x.clone(),
                    e,
                    eps,
                );
            }
            if !self.ablate_skip("d_gdn_gemm") {
                qkv.gemv(&self.client, self.norm_x.clone(), self.qkv.clone());
                z_w.gemv(&self.client, self.norm_x.clone(), self.z.clone());
                alpha.gemv(&self.client, self.norm_x.clone(), self.a_raw.clone());
                beta_w.gemv(&self.client, self.norm_x.clone(), self.b_raw.clone());
            }
            // Issue 1260 T2.0: the looped-adapter LoRA (no-op unarmed).
            self.loop_lora_add(
                li,
                crate::qwen38_loop_lora::LoopLoraSite::GdnQkv,
                &self.norm_x,
                &self.qkv,
                1,
            );
            self.loop_lora_add(
                li,
                crate::qwen38_loop_lora::LoopLoraSite::GdnA,
                &self.norm_x,
                &self.a_raw,
                1,
            );
            self.loop_lora_add(
                li,
                crate::qwen38_loop_lora::LoopLoraSite::GdnB,
                &self.norm_x,
                &self.b_raw,
                1,
            );
            if !self.ablate_skip("d_gdn_stage") {
                crate::deltanet_cubecl::DeltanetBetaDecayCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    self.a_raw.clone(),
                    self.b_raw.clone(),
                    ssm_a,
                    dt_bias,
                    self.beta.clone(),
                    self.decay.clone(),
                    n_v,
                );
                crate::deltanet_cubecl::DeltanetConv1dCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    self.qkv.clone(),
                    conv_w,
                    conv_state,
                    l_qkv,
                    c.conv_kernel,
                );
                crate::deltanet_cubecl::ExpandAndL2NormalizeHeadsCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    self.qkv.clone(),
                    self.qkv_exp.clone(),
                    c.n_k_heads,
                    n_v,
                    hd_v,
                );
            }
            if !self.ablate_skip("d_gdn_scan") {
                crate::deltanet_cubecl::DeltanetRecurrenceRowParCubeCL::launch_with_gpu_handles::<
                    ActiveRuntime,
                >(
                    &self.client,
                    self.qkv_exp.clone(),
                    self.beta.clone(),
                    self.decay.clone(),
                    state,
                    self.rec.clone(),
                    n_v,
                    hd_v,
                );
            }
            if !self.ablate_skip("d_gdn_post") {
                crate::norms_cubecl::RmsNormZgateFusedCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    self.rec.clone(),
                    ssm_norm,
                    self.z.clone(),
                    n_v,
                    hd_v,
                    eps,
                );
                ssm_out.gemv(&self.client, self.rec.clone(), self.tmp.clone());
            }
            self.loop_lora_add(
                li,
                crate::qwen38_loop_lora::LoopLoraSite::GdnOut,
                &self.rec,
                &self.tmp,
                1,
            );
            if !self.ablate_skip("d_residual") {
                crate::norms_cubecl::ResidualAddCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    self.x.clone(),
                    self.tmp.clone(),
                    self.x.clone(),
                    e,
                );
            }
            self.decode_mlp(li, lw, eps);
        }
    }

    fn decode_attn_layer(&mut self, li: usize, lw: &Qwen38WgpuLayerWeights, pos: usize, eps: f32) {
        // Plan 622 T5.3: the rotation position (== `pos` on the stock lane).
        let rope_pos = self.rope_decode_pos.unwrap_or(pos);
        let c = &self.config;
        let e = c.n_embd;
        let hd = c.head_dim;
        let kvd = c.kvd();
        let key_cache = self.kv_key_caches[li].clone().expect("key cache");
        let value_cache = self.kv_value_caches[li].clone().expect("value cache");
        let wq = lw.attn_q.clone().expect("attn_q");
        let wk = lw.attn_k.clone().expect("attn_k");
        let wv = lw.attn_v.clone().expect("attn_v");
        let wo = lw.attn_output.clone().expect("attn_output");
        let q_norm = lw.attn_q_norm.clone().expect("q_norm");
        let k_norm = lw.attn_k_norm.clone().expect("k_norm");

        unsafe {
            if !self.ablate_skip("d_entry_norm") {
                crate::norms_cubecl::RmsNormCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    self.x.clone(),
                    lw.attn_norm.clone(),
                    self.norm_x.clone(),
                    e,
                    eps,
                );
            }
            if !self.ablate_skip("d_attn_gemm") {
                wq.gemv(&self.client, self.norm_x.clone(), self.qg.clone());
                wk.gemv(&self.client, self.norm_x.clone(), self.k.clone());
                wv.gemv(&self.client, self.norm_x.clone(), self.v.clone());
            }
            self.loop_lora_add(
                li,
                crate::qwen38_loop_lora::LoopLoraSite::AttnQ,
                &self.norm_x,
                &self.qg,
                1,
            );
            self.loop_lora_add(
                li,
                crate::qwen38_loop_lora::LoopLoraSite::AttnK,
                &self.norm_x,
                &self.k,
                1,
            );
            self.loop_lora_add(
                li,
                crate::qwen38_loop_lora::LoopLoraSite::AttnV,
                &self.norm_x,
                &self.v,
                1,
            );
            if !self.ablate_skip("d_attn_stage") {
                crate::qwen_attention_cubecl::QwenSplitQgCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    self.qg.clone(),
                    self.q.clone(),
                    self.gate.clone(),
                    hd,
                    c.n_head,
                );
                crate::norms_cubecl::RmsNormQkFusedCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    self.q.clone(),
                    self.k.clone(),
                    q_norm,
                    k_norm,
                    c.n_head,
                    c.n_kv_head,
                    hd,
                    eps,
                );
                crate::qwen_attention_cubecl::QwenRopePartialCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    self.q.clone(),
                    self.k.clone(),
                    rope_pos,
                    c.rotary_dim,
                    hd,
                    c.n_head,
                    c.n_kv_head,
                    c.rope_theta,
                );
                crate::qwen_attention_cubecl::QwenKvCacheAppendCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    self.k.clone(),
                    self.v.clone(),
                    key_cache.clone(),
                    value_cache.clone(),
                    kvd,
                    pos,
                );
            }
            if !self.ablate_skip("d_attn_scores") {
                crate::qwen_attention_cubecl::QwenAttentionDecodeGatedCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    self.q.clone(),
                    key_cache,
                    value_cache,
                    self.gate.clone(),
                    self.attn_out.clone(),
                    hd,
                    c.n_head,
                    c.n_kv_head,
                    pos + 1,
                );
            }
            if !self.ablate_skip("d_attn_gemm") {
                wo.gemv(&self.client, self.attn_out.clone(), self.tmp.clone());
            }
            self.loop_lora_add(
                li,
                crate::qwen38_loop_lora::LoopLoraSite::AttnO,
                &self.attn_out,
                &self.tmp,
                1,
            );
            if !self.ablate_skip("d_residual") {
                crate::norms_cubecl::ResidualAddCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    self.x.clone(),
                    self.tmp.clone(),
                    self.x.clone(),
                    e,
                );
            }
            self.decode_mlp(li, lw, eps);
        }
    }

    /// SwiGLU MLP (both layer kinds): norm → gate/up GEMVs → silu(gate)·up →
    /// down GEMV → residual.
    fn decode_mlp(&mut self, li: usize, lw: &Qwen38WgpuLayerWeights, eps: f32) {
        let e = self.config.n_embd;
        let mlp = self.config.mlp_hidden;
        let gate = &lw.ffn_gate;
        let up = &lw.ffn_up;
        let down = &lw.ffn_down;
        if !self.ablate_skip("d_ffn") {
            unsafe {
                crate::norms_cubecl::RmsNormCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    self.x.clone(),
                    lw.post_attention_norm.clone(),
                    self.norm_x.clone(),
                    e,
                    eps,
                );
                gate.gemv(&self.client, self.norm_x.clone(), self.mlp_gate.clone());
                up.gemv(&self.client, self.norm_x.clone(), self.mlp_up.clone());
                self.loop_lora_add(
                    li,
                    crate::qwen38_loop_lora::LoopLoraSite::MlpUp,
                    &self.norm_x,
                    &self.mlp_up,
                    1,
                );
                crate::deltanet_cubecl::DeltanetGatingCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    self.mlp_gate.clone(),
                    self.mlp_up.clone(),
                    self.mlp_hidden.clone(),
                    mlp,
                );
                down.gemv(&self.client, self.mlp_hidden.clone(), self.tmp.clone());
                self.loop_lora_add(
                    li,
                    crate::qwen38_loop_lora::LoopLoraSite::MlpDown,
                    &self.mlp_hidden,
                    &self.tmp,
                    1,
                );
            }
        }
        if !self.ablate_skip("d_residual") {
            unsafe {
                crate::norms_cubecl::ResidualAddCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    self.x.clone(),
                    self.tmp.clone(),
                    self.x.clone(),
                    e,
                );
            }
        }
    }

    /// Prompt ingest: batched chunk passes of `self.chunk` tokens (state-safe),
    /// ragged tail through the decode path. Returns the last row's greedy
    /// argmax (the decode seed).
    ///
    /// With `RIIR_QWEN38_STAGE_TIMERS=1` (exact literal), prints a
    /// synchronized per-stage breakdown after the pass — issue 1150
    /// follow-up 1. Diagnostic-only: every stage ends in a `client.sync()`,
    /// so the sum EXCEEDS the free-running pass time; read the shares, not
    /// the total. Env-off = the production byte-path, no timers.
    pub fn ingest(&mut self, tokens: &[u32], base_pos: usize) -> Result<u32, String> {
        if base_pos + tokens.len() > self.max_ctx {
            return Err(format!(
                "ingest {} tokens at {} exceeds ctx {}",
                tokens.len(),
                base_pos,
                self.max_ctx
            ));
        }
        let mut timers = if StageTimers::enabled() {
            Some(StageTimers::default())
        } else {
            None
        };
        let mut last = 0u32;
        let mut p = 0usize;
        while !self.decode_only && tokens.len() - p >= self.chunk {
            let snap = timers
                .as_ref()
                .map(|t| (t.wte_upload_ms, t.gdn_ms, t.attn_ms, t.tail_logits_ms));
            self.ingest_chunk_gpu(
                &tokens[p..p + self.chunk],
                base_pos + p,
                timers.as_mut(),
                None,
            )?;
            if let Some(t) = timers.as_mut() {
                let t0 = std::time::Instant::now();
                last = self.read_chunk_argmax()?;
                t.read_argmax_ms += t0.elapsed().as_secs_f64() * 1e3;
                t.chunks += 1;
                if let Some(s) = snap {
                    t.chunk_rows.push((
                        t.wte_upload_ms - s.0,
                        t.gdn_ms - s.1,
                        t.attn_ms - s.2,
                        t.tail_logits_ms - s.3,
                    ));
                }
            } else {
                last = self.read_chunk_argmax()?;
            }
            p += self.chunk;
        }
        if !tokens[p..].is_empty() {
            let t0 = std::time::Instant::now();
            for (i, &t) in tokens[p..].iter().enumerate() {
                last = self.forward_token(t, base_pos + p + i)?;
            }
            if let Some(st) = timers.as_mut() {
                // forward_token syncs internally (its logits read); the
                // wall time around the loop is honest without extra syncs.
                st.ragged_tail_ms += t0.elapsed().as_secs_f64() * 1e3;
            }
        }
        if let Some(t) = timers.as_ref() {
            t.print(tokens.len());
            if !t.chunk_rows.is_empty() {
                let rows: Vec<String> = t
                    .chunk_rows
                    .iter()
                    .enumerate()
                    .map(|(i, (w, g, a, l))| {
                        format!(
                            "c{i} kv{}: {:.0}/{:.0}/{:.0}/{:.0}",
                            (i + 1) * 512,
                            w,
                            g,
                            a,
                            l
                        )
                    })
                    .collect();
                println!(
                    "[stage-timers] per-chunk (wte/gdn/attn/tail) ms: {}",
                    rows.join(", ")
                );
            }
        }
        // Issue 1172: the census reads once per ingest — one
        // wait_until_completed on the last marker (the in-order queue
        // drains everything before it with it), never a per-section sync.
        #[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
        if let Some(c) = self.census.as_mut() {
            match c.finish() {
                Ok(rep) => rep.print(),
                Err(e) => eprintln!("[gdn-census] finish failed: {e}"),
            }
        }
        self.pos = base_pos + tokens.len();
        Ok(last)
    }

    /// Issue 1179 T1: ingest that additionally captures the residual stream
    /// after `capture_layers` for EVERY ingested token (the speculator's
    /// feature feed) and returns the LAST position's full logits (the
    /// prefill sample's distribution). The forward path is byte-identical
    /// to [`Self::ingest`] — the captures are pure x/x_b read-backs.
    /// Returns (per-capture-layer rows, flattened [n_tokens × n_embd] in
    /// layer order, last-position logits).
    pub fn ingest_capture(
        &mut self,
        tokens: &[u32],
        base_pos: usize,
        capture_layers: &[usize],
    ) -> Result<(Vec<Vec<f32>>, Vec<f32>), String> {
        let mut feats: Vec<Vec<f32>> = capture_layers.iter().map(|_| Vec::new()).collect();
        let mut last_logits = Vec::new();
        let mut p = 0usize;
        while !self.decode_only && tokens.len() - p >= self.chunk {
            self.ingest_chunk_gpu(
                &tokens[p..p + self.chunk],
                base_pos + p,
                None,
                Some((capture_layers, &mut feats)),
            )?;
            last_logits = self.read_logits(&self.logits_b)?;
            p += self.chunk;
        }
        if !tokens[p..].is_empty() {
            for (i, &t) in tokens[p..].iter().enumerate() {
                let (_, logits, caps) =
                    self.forward_token_capture(t, base_pos + p + i, capture_layers)?;
                for (l, cap) in caps.into_iter().enumerate() {
                    feats[l].extend_from_slice(&cap);
                }
                last_logits = logits;
            }
        }
        self.pos = base_pos + tokens.len();
        Ok((feats, last_logits))
    }

    /// Issue 1179 T1: a full checkpoint of the recurrent state (GDN S,
    /// conv, KV key/value — every Some handle). The verify loop restores
    /// it when a specdec cycle's draft chain partially mismatches (the
    /// recurrent states are cumulative — truncation cannot roll them back).
    /// With per-pass sets mounted (Issue 1260) it covers the ACTIVE pass's
    /// set only — parked passes are not captured.
    pub fn checkpoint_state(&self) -> Result<StateCheckpoint, String> {
        let mut rows = Vec::new();
        let dims = StateDims {
            gdn: self.config.n_v_heads * self.config.head_k_dim * self.config.head_v_dim,
            conv: self.config.l_qkv_out() * self.config.conv_kernel,
            kv: self.max_ctx * self.config.kvd(),
        };
        for (li, s) in self.gdn_states.iter().enumerate() {
            if let Some(h) = s {
                rows.push((
                    li,
                    StateKind::Gdn,
                    self.read_state(h, dims.gdn, li, StateKind::Gdn)?,
                ));
            }
        }
        for (li, s) in self.conv_states.iter().enumerate() {
            if let Some(h) = s {
                rows.push((
                    li,
                    StateKind::Conv,
                    self.read_state(h, dims.conv, li, StateKind::Conv)?,
                ));
            }
        }
        for (li, s) in self.kv_key_caches.iter().enumerate() {
            if let Some(h) = s {
                rows.push((
                    li,
                    StateKind::KvKey,
                    self.read_state(h, dims.kv, li, StateKind::KvKey)?,
                ));
            }
        }
        for (li, s) in self.kv_value_caches.iter().enumerate() {
            if let Some(h) = s {
                rows.push((
                    li,
                    StateKind::KvValue,
                    self.read_state(h, dims.kv, li, StateKind::KvValue)?,
                ));
            }
        }
        Ok(StateCheckpoint { rows })
    }

    /// Restore a [`Self::checkpoint_state`] snapshot (writes every saved
    /// buffer back at its layer slot).
    pub fn restore_state(&mut self, cp: &StateCheckpoint) {
        for (li, kind, bytes) in &cp.rows {
            let slot = match kind {
                StateKind::Gdn => self.gdn_states.get_mut(*li).and_then(|s| s.as_mut()),
                StateKind::Conv => self.conv_states.get_mut(*li).and_then(|s| s.as_mut()),
                StateKind::KvKey => self.kv_key_caches.get_mut(*li).and_then(|s| s.as_mut()),
                StateKind::KvValue => self.kv_value_caches.get_mut(*li).and_then(|s| s.as_mut()),
            };
            if let Some(h) = slot {
                self.client
                    .write(h, cubecl::bytes::Bytes::from_bytes_vec(bytes.clone()));
            }
        }
    }

    /// One batched pass over exactly `self.chunk` tokens (a multiple of 64 —
    /// GEMM tiles 32, chunked conv walks 64-token sub-chunks).
    ///
    /// Timer mode (`timers = Some`): each stage ends in a blocking
    /// `client.sync()` before its clock stops — real GPU wall per stage,
    /// at the cost of serializing the queue (diagnostic-only).
    fn ingest_chunk_gpu(
        &mut self,
        tokens: &[u32],
        base_pos: usize,
        mut timers: Option<&mut StageTimers>,
        capture: Option<(&[usize], &mut Vec<Vec<f32>>)>,
    ) -> Result<(), String> {
        self.chunk_embed(tokens, timers.as_deref_mut());
        self.chunk_layers(
            base_pos,
            0..self.layers.len(),
            timers.as_deref_mut(),
            capture,
        )?;
        self.chunk_tail_logits(timers);
        Ok(())
    }

    /// Issue 1260 T1 leg (1) — the layer-range seam over the chunk path.
    /// Runs layers `layers` of one `self.chunk`-token pass on the resident
    /// hidden buffer: the embedding upload rides only when the range starts
    /// at 0, the final-norm + lm_head tail only when it ends at the last
    /// layer. Between ranges the caller may read/replace the hidden rows
    /// ([`Self::chunk_hidden`] / [`Self::set_chunk_hidden`]) — the looped
    /// adapter's entry/mixer hook. A cut never carries the cross-layer
    /// residual+norm fusion across it (the next layer re-norms from x_b),
    /// so the FULL range is bit-identical to [`Self::ingest`]'s chunk pass
    /// (it IS that pass) and a cut range agrees to the fused-vs-split norm
    /// rounding.
    pub fn ingest_chunk_range(
        &mut self,
        tokens: &[u32],
        base_pos: usize,
        layers: std::ops::Range<usize>,
    ) -> Result<(), String> {
        let n = self.layers.len();
        if tokens.len() != self.chunk {
            return Err(format!(
                "ingest_chunk_range needs exactly {} tokens, got {}",
                self.chunk,
                tokens.len()
            ));
        }
        if layers.start >= layers.end || layers.end > n {
            return Err(format!("layer range {layers:?} invalid for {n} layers"));
        }
        if base_pos + self.chunk > self.max_ctx {
            return Err(format!("chunk at {base_pos} exceeds ctx {}", self.max_ctx));
        }
        if layers.start == 0 {
            self.chunk_embed(tokens, None);
        }
        let last = layers.end == n;
        self.chunk_layers(base_pos, layers, None, None)?;
        if last {
            self.chunk_tail_logits(None);
            self.pos = base_pos + self.chunk;
        }
        Ok(())
    }

    /// Layer count of the mounted model (the range seam's bound).
    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    /// Read the chunk's resident hidden rows `[chunk × n_embd]` (the
    /// residual stream between two [`Self::ingest_chunk_range`] calls).
    pub fn chunk_hidden(&self) -> Result<Vec<f32>, String> {
        self.client
            .read_one(self.x_b.clone())
            .map(|b| {
                bytemuck::cast_slice::<u8, f32>(&b)[..self.chunk * self.config.n_embd].to_vec()
            })
            .map_err(|e| format!("chunk_hidden read: {e:?}"))
    }

    /// The resident hidden buffer itself (`[chunk × n_embd]` f32 rows at
    /// offset 0) — the looped adapter's device row arm reads and rewrites it
    /// in place between [`Self::ingest_chunk_range`] calls (Issue 1260 leg 6).
    pub fn chunk_hidden_handle(&self) -> Handle {
        self.x_b.clone()
    }

    /// Replace the chunk's resident hidden rows (length `chunk × n_embd`).
    pub fn set_chunk_hidden(&mut self, rows: &[f32]) -> Result<(), String> {
        let want = self.chunk * self.config.n_embd;
        if rows.len() != want {
            return Err(format!(
                "set_chunk_hidden needs {want} floats, got {}",
                rows.len()
            ));
        }
        self.client.write(
            &self.x_b,
            cubecl::bytes::Bytes::from_bytes_vec(bytemuck::cast_slice(rows).to_vec()),
        );
        Ok(())
    }

    /// The last chunk-tail logits `[vocab]` (written by a range ending at
    /// the last layer, or by the ingest chunk pass).
    pub fn chunk_logits(&self) -> Result<Vec<f32>, String> {
        self.read_logits(&self.logits_b)
    }

    /// x_b <- wte[tokens] — host gather + one block upload (~10 MB).
    fn chunk_embed(&mut self, tokens: &[u32], mut timers: Option<&mut StageTimers>) {
        let e = self.config.n_embd;
        let vocab = self.config.vocab_size;
        let p = self.chunk;

        // x_b <- wte[tokens] — host gather + one block upload (~10 MB).
        // Issue 1174: `wte_upload` ablation skips the gather AND the write
        // (x_b stays stale — measurement-only).
        let wte_t0 = timers.is_some().then(std::time::Instant::now);
        let wte_gather_t0 = timers.is_some().then(std::time::Instant::now);
        if !self.ablate_skip("wte_upload") {
            let mut block = vec![0.0f32; p * e];
            for (i, &t) in tokens.iter().enumerate() {
                let t = t as usize;
                if t >= vocab {
                    panic!("token {t} out of vocab {vocab}");
                }
                block[i * e..(i + 1) * e].copy_from_slice(&self.wte_host[t * e..(t + 1) * e]);
            }
            if let (Some(t), Some(t0)) = (timers.as_mut(), wte_gather_t0) {
                t.wte_gather_ms += t0.elapsed().as_secs_f64() * 1e3;
            }
            let wte_write_t0 = timers.is_some().then(std::time::Instant::now);
            self.client.write(
                &self.x_b,
                cubecl::bytes::Bytes::from_bytes_vec(bytemuck::cast_slice(&block).to_vec()),
            );
            if let (Some(t), Some(t0)) = (timers.as_mut(), wte_write_t0) {
                t.wte_write_ms += t0.elapsed().as_secs_f64() * 1e3;
            }
        } else if let (Some(t), Some(t0)) = (timers.as_mut(), wte_gather_t0) {
            t.wte_gather_ms += t0.elapsed().as_secs_f64() * 1e3;
        }
        if let (Some(t), Some(t0)) = (timers.as_mut(), wte_t0) {
            pollster::block_on(self.client.sync()).ok();
            let total = t0.elapsed().as_secs_f64() * 1e3;
            t.wte_sync_ms += total - t.wte_gather_ms - t.wte_write_ms;
            t.wte_upload_ms += total;
        }
    }

    /// The chunk pass over `range` on the resident x_b. The cross-layer
    /// residual+norm fusion never crosses `range.end`.
    fn chunk_layers(
        &mut self,
        base_pos: usize,
        range: std::ops::Range<usize>,
        mut timers: Option<&mut StageTimers>,
        mut capture: Option<(&[usize], &mut Vec<Vec<f32>>)>,
    ) -> Result<(), String> {
        let e = self.config.n_embd;
        let p = self.chunk;
        let eps = self.config.rms_norm_eps;
        // Issue 1173 F3 cross-layer arm: when layer li's mlp_residual fuses
        // with layer li+1's input_norm, the next iteration must skip its
        // norm launch (norm_x_b [+ twin] is already fresh). One bool
        // threaded across the loop; the first layer never starts prefetched.
        let mut norm_prefetched = false;
        let end = range.end;
        for li in range {
            let lw = self.layers[li].clone();
            let next_attn_norm = if li + 1 < end {
                self.layers.get(li + 1).map(|nl| nl.attn_norm.clone())
            } else {
                None
            };
            let layer_t0 = timers.is_some().then(std::time::Instant::now);
            match lw.kind {
                Qwen38WgpuLayerType::Deltanet => {
                    norm_prefetched =
                        self.prefill_gdn_layer(li, &lw, eps, norm_prefetched, next_attn_norm)?;
                }
                Qwen38WgpuLayerType::Attention => {
                    norm_prefetched = self.prefill_attn_layer(
                        li,
                        &lw,
                        base_pos,
                        eps,
                        norm_prefetched,
                        next_attn_norm,
                    )?;
                }
            }
            // Issue 1179 T1: the chunk's post-layer residual rows (the
            // speculator's feature feed) — one [chunk × n_embd] read per
            // captured layer per chunk.
            if let Some((layers, sink)) = capture.as_mut()
                && layers.contains(&li)
            {
                let idx = layers.iter().position(|&l| l == li).expect("capture idx");
                let rows = checked_f32(
                    self.client.read_one(self.x_b.clone()),
                    p * e,
                    &format!("qwen38 dense chunk capture, layer {li}"),
                )?;
                sink[idx].extend_from_slice(&rows);
            }
            if let (Some(t), Some(t0)) = (timers.as_mut(), layer_t0) {
                pollster::block_on(self.client.sync()).ok();
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                match lw.kind {
                    Qwen38WgpuLayerType::Deltanet => t.gdn_ms += ms,
                    Qwen38WgpuLayerType::Attention => t.attn_ms += ms,
                }
            }
        }

        Ok(())
    }

    /// Last-row logits: offset slice row p-1, norm, per-chunk GEMV.
    fn chunk_tail_logits(&mut self, mut timers: Option<&mut StageTimers>) {
        let e = self.config.n_embd;
        let vocab = self.config.vocab_size;
        let p = self.chunk;
        let eps = self.config.rms_norm_eps;
        let tail_t0 = timers.is_some().then(std::time::Instant::now);
        unsafe {
            let last = self.x_b.clone().offset_start(((p - 1) * e * 4) as u64);
            if !self.ablate_skip("tail_norm") {
                crate::norms_cubecl::RmsNormCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    last,
                    self.output_norm.clone(),
                    self.tmp_b.clone(),
                    e,
                    eps,
                );
            }
            if !self.ablate_skip("lm_head_gemm") {
                for (ci, chunk_handle) in self.lm_head_chunks.iter().enumerate() {
                    let c0 = ci * self.lm_chunk_rows;
                    let rows = self.lm_chunk_rows.min(vocab - c0);
                    let out = self.logits_b.clone().offset_start((c0 * 4) as u64);
                    crate::gemv_cubecl::GemvCubeCL::launch::<ActiveRuntime>(
                        &self.client,
                        chunk_handle.clone(),
                        self.tmp_b.clone(),
                        out,
                        rows,
                        e,
                    );
                }
                for (ci, w_handle) in self.lm_head_q6k_chunks.iter().enumerate() {
                    let c0 = ci * self.lm_chunk_rows;
                    let rows = self.lm_chunk_rows.min(vocab - c0);
                    let out = self.logits_b.clone().offset_start((c0 * 4) as u64);
                    crate::gemv_q6k_cubecl::GemvQ6KCubeCL::launch::<ActiveRuntime>(
                        &self.client,
                        w_handle.clone(),
                        self.lm_head_q6k_d[ci].clone(),
                        self.tmp_b.clone(),
                        out,
                        rows,
                        e,
                    );
                }
            }
        }
        if let (Some(t), Some(t0)) = (timers.as_mut(), tail_t0) {
            pollster::block_on(self.client.sync()).ok();
            t.tail_logits_ms += t0.elapsed().as_secs_f64() * 1e3;
        }
    }

    /// Doc-hidden debug readback (the lens-lane debug-harness convention;
    /// issue 1245 bisect): read `tmp_b[0..tmp_elems]` — the chunk tail's
    /// normed-last-row scratch — and optionally `x_b` row `x_row` (the
    /// final residual row the tail norm reads). Pure read-back, no launch,
    /// no posture change.
    #[doc(hidden)]
    pub fn debug_read_scratch(
        &self,
        tmp_elems: usize,
        x_row: Option<usize>,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), String> {
        let mut tmp = self
            .client
            .read_one(self.tmp_b.clone())
            .map(|b| bytemuck::cast_slice(&b).to_vec())
            .map_err(|e| format!("tmp_b read: {e:?}"))?;
        tmp.truncate(tmp_elems);
        let xrow = match x_row {
            Some(r) => {
                let e = self.config.n_embd;
                let xb = self
                    .client
                    .read_one(self.x_b.clone())
                    .map(|b| bytemuck::cast_slice(&b).to_vec())
                    .map_err(|e| format!("x_b read: {e:?}"))?;
                let start = r * e;
                Some(
                    xb.get(start..start + e)
                        .ok_or_else(|| format!("row {r} out of x_b ({} rows)", xb.len() / e))?
                        .to_vec(),
                )
            }
            None => None,
        };
        Ok((tmp, xrow))
    }

    /// Greedy argmax over the chunk path's logits (after `ingest_chunk_gpu`).
    fn read_chunk_argmax(&self) -> Result<u32, String> {
        Ok(Self::argmax_first(&self.read_logits(&self.logits_b)?))
    }

    /// Public read of the LAST chunk/step's logits buffer (the i701 cell's
    /// teacher-forced scorer; a pure read-back, no launch, no posture
    /// change — the buffer holds whatever the last tail-logits pass wrote).
    pub fn last_logits(&self) -> Result<Vec<f32>, String> {
        self.read_logits(&self.logits_b)
    }

    /// Issue 1170 half-B staging: under the F16ACT posture, cast the f32
    /// activation to its f16 twin and return the twin (the half×half GEMM
    /// reads it); otherwise return the f32 source unchanged (the mixed
    /// path). One site per producing buffer — the cast runs once per
    /// producer per chunk, never once per GEMM.
    fn gemm_input(&self, twin: &Option<Handle>, src: &Handle, n: usize) -> Handle {
        match twin {
            Some(h) => {
                // Issue 1174: the `f16_cast` ablation skips the launch but
                // keeps the twin handle — the consuming GEMM's geometry
                // (half×half reads) must not change, only the bytes go
                // stale (measurement-only).
                if !self.ablate_skip("f16_cast") {
                    unsafe {
                        crate::elementwise_cubecl::CastF32ToF16CubeCL::launch::<ActiveRuntime>(
                            &self.client,
                            src.clone(),
                            h.clone(),
                            n,
                        );
                    }
                }
                h.clone()
            }
            None => src.clone(),
        }
    }

    /// Issue 1173: the staging input when a fused producer (F1/F2/F3) ALREADY
    /// wrote the f16 twin fresh this chunk — the twin itself, no cast launch;
    /// the incumbent [`Self::gemm_input`] cast otherwise. `twin_fresh` must
    /// be true only when the twin's bytes were written by a fused kernel in
    /// THIS chunk after `src` last changed.
    fn gemm_input_fresh(
        &self,
        twin: &Option<Handle>,
        src: &Handle,
        n: usize,
        twin_fresh: bool,
    ) -> Handle {
        if let Some(t) = twin.as_ref().filter(|_| twin_fresh) {
            return t.clone();
        }
        self.gemm_input(twin, src, n)
    }

    /// Issue 1173 F2 helper: the batched norm + f16 staging twin in ONE
    /// launch when armed and the posture carries the twin; the incumbent
    /// [`crate::norms_cubecl::RmsNormBatchedCubeCL`] launch otherwise (no
    /// twin = nothing to fuse). Returns whether the TWIN is already fresh
    /// (the caller's `gemm_input` must not re-cast).
    fn norm_batched_staged(
        &self,
        input: Handle,
        gamma: Handle,
        out: Handle,
        twin: Option<Handle>,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> bool {
        unsafe {
            match twin {
                Some(t) if crate::norms_fused_batched_cubecl::fuse_norm_cast() => {
                    crate::norms_fused_batched_cubecl::RmsNormTwinBatchedCubeCL::launch::<
                        ActiveRuntime,
                    >(&self.client, input, gamma, out, Some(t), rows, dim, eps);
                    true
                }
                _ => {
                    crate::norms_cubecl::RmsNormBatchedCubeCL::launch::<ActiveRuntime>(
                        &self.client,
                        input,
                        gamma,
                        out,
                        rows,
                        dim,
                        eps,
                    );
                    false
                }
            }
        }
    }

    /// Issue 1173 F3 helper: fused residual-add + norm (+ optional f16 twin)
    /// when armed — ONE launch replacing `ResidualAdd` + the caller's next
    /// norm (+ its cast). Disarmed or twin-less, the plain residual add (the
    /// norm stays with the caller). Returns whether the NORM was produced
    /// (true = the caller's norm site must skip its launch; the twin, when
    /// any, is fresh).
    fn residual_norm_staged(
        &self,
        x: Handle,
        residual: Handle,
        gamma: Handle,
        out: Handle,
        twin: Option<Handle>,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> bool {
        if crate::norms_fused_batched_cubecl::fuse_resid_norm() {
            unsafe {
                crate::norms_fused_batched_cubecl::ResidualRmsNormTwinBatchedCubeCL::launch::<
                    ActiveRuntime,
                >(&self.client, x, residual, gamma, out, twin, rows, dim, eps);
            }
            true
        } else {
            unsafe {
                crate::norms_cubecl::ResidualAddCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    x.clone(),
                    residual,
                    x,
                    rows * dim,
                );
            }
            false
        }
    }

    /// Issue 1172 census: place a GPU-timestamp marker opening section
    /// `name`, hazard-pinned on `hazards` (the boundary buffers — the
    /// measured section's outputs plus the next section's inputs — so the
    /// marker is sandwiched between adjacent sections; see the census
    /// module). Only on the instrumented layer, only when armed.
    fn census_mark(
        &mut self,
        li: usize,
        name: &'static str,
        hazards: &[Handle],
    ) -> Result<(), String> {
        #[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
        {
            let client = &self.client;
            if let Some(c) = self.census.as_mut().filter(|c| c.layer() == li) {
                return c.mark(client, name, hazards);
            }
        }
        #[cfg(not(all(feature = "metal_tensor_gemm", target_os = "macos")))]
        {
            let _ = (li, name, hazards);
        }
        Ok(())
    }

    /// Issue 1172 census: whether layer `li` is the instrumented one.
    fn census_matches(&self, li: usize) -> bool {
        #[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
        {
            self.census.as_ref().is_some_and(|c| c.layer() == li)
        }
        #[cfg(not(all(feature = "metal_tensor_gemm", target_os = "macos")))]
        {
            let _ = li;
            false
        }
    }

    /// Issue 1186 T2b: whether the CQ3 capture session is installed. One
    /// bool read per tap site when disarmed (the census posture).
    fn cq3_armed(&self) -> bool {
        #[cfg(feature = "cq3_calibrate")]
        {
            self.cq3_capture.is_some()
        }
        #[cfg(not(feature = "cq3_calibrate"))]
        {
            false
        }
    }

    /// Issue 1174: swap the ablation cell (the bench bin's matrix mode —
    /// one model load, many cells). `None` = the production launch set.
    pub fn set_ablate(&mut self, ablate: Option<crate::qwen38_ablate::Ablate>) {
        self.ablate = ablate;
    }

    /// Issue 1186 T2b (plan 629): install the CQ3 capture session. The
    /// driver constructs it (`CaptureSession::with_layers`) and the boot
    /// log names the armed posture — unarmed boots never call this and
    /// stay byte-identical.
    #[cfg(feature = "cq3_calibrate")]
    pub fn set_cq3_capture(&mut self, session: Option<crate::qwen38_cq3_capture::CaptureSession>) {
        if let Some(s) = &session {
            println!(
                "[cq3-capture] armed dir={} sites={} budget_rows_per_file={}",
                s.dir().display(),
                crate::qwen38_cq3_capture::CAPTURE_SITES.len(),
                s.budget_rows_per_file(),
            );
        }
        self.cq3_capture = session;
    }

    /// Issue 1186 T2b: take the finished session back (flush + ledger are
    /// the driver's `finish` call; this just uninstalls).
    #[cfg(feature = "cq3_calibrate")]
    pub fn take_cq3_capture(&mut self) -> Option<crate::qwen38_cq3_capture::CaptureSession> {
        self.cq3_capture.take()
    }

    /// Issue 1186 T2b: one capture tap — sync THEN read back `handle`
    /// (`rows × d_in` f32) and append to the (layer, site) sink. The sync
    /// is the tap's own ordering (never a serving cost: disarmed = the
    /// caller's `is_some` guard is false, one bool). Cfg-split like
    /// [`Self::census_mark`]: the unarmed posture compiles to `Ok(())`.
    fn cq3_tap(
        &mut self,
        li: usize,
        site: &'static str,
        handle: &Handle,
        rows: usize,
        d_in: usize,
    ) -> Result<(), String> {
        #[cfg(feature = "cq3_calibrate")]
        {
            let armed = self.cq3_capture.is_some();
            if !armed {
                return Ok(());
            }
            pollster::block_on(self.client.sync())
                .map_err(|e| format!("cq3 capture sync: {e:?}"))?;
            let bytes = self
                .client
                .read_one(handle.clone())
                .map_err(|e| format!("cq3 capture read {site}: {e:?}"))?;
            let vals: Vec<f32> = bytemuck::cast_slice(&bytes).to_vec();
            self.cq3_capture
                .as_mut()
                .expect("armed checked above")
                .tap_rows(li, site, rows, d_in, &vals)?;
        }
        #[cfg(not(feature = "cq3_calibrate"))]
        {
            let _ = (li, site, handle, rows, d_in);
        }
        Ok(())
    }

    /// Issue 1174: whether `class`'s launches are skipped in this cell.
    /// The check is a branch per launch site — None ablate = one pointer
    /// compare off the GPU critical path.
    fn ablate_skip(&self, class: &str) -> bool {
        self.ablate.as_ref().is_some_and(|a| a.skip(class))
    }

    /// One GDN layer of the chunked prefill pass. Returns whether THIS
    /// layer fused its mlp_residual with the NEXT layer's input_norm (issue
    /// 1173 F3 cross-layer arm) — the loop threads it so the next layer
    /// skips its norm launch.
    fn prefill_gdn_layer(
        &mut self,
        li: usize,
        lw: &Qwen38WgpuLayerWeights,
        eps: f32,
        norm_prefetched: bool,
        next_attn_norm: Option<Handle>,
    ) -> Result<bool, String> {
        // Config fields copied into locals — the census marks borrow `self`
        // mutably mid-function, so no config reference may outlive the
        // prologue.
        let e = self.config.n_embd;
        let l_qkv = self.config.l_qkv_out();
        let n_v = self.config.n_v_heads;
        let hd_v = self.config.head_v_dim;
        let n_k_heads = self.config.n_k_heads;
        let conv_kernel = self.config.conv_kernel;
        let p = self.chunk;
        let state = self.gdn_states[li].clone().expect("gdn state");
        let conv_state = self.conv_states[li].clone().expect("conv state");
        let qkv = lw.qkv.clone().expect("qkv");
        let z_w = lw.z.clone().expect("z");
        let alpha = lw.ssm_alpha.clone().expect("alpha");
        let beta_w = lw.ssm_beta.clone().expect("beta");
        let conv_w = lw.ssm_conv1d.clone().expect("conv1d");
        let ssm_a = lw.ssm_a.clone().expect("ssm_a");
        let dt_bias = lw.ssm_dt_bias.clone().expect("dt_bias");
        let ssm_norm = lw.ssm_norm.clone().expect("ssm_norm");
        let ssm_out = lw.ssm_out.clone().expect("ssm_out");

        // The clone is load-bearing: a from_ref(&self.x_b) argument would
        // share-borrow self across the &mut self call (E0502) — clone into
        // a local, then slice the local (clippy-clean).
        let x_b = self.x_b.clone();
        self.census_mark(li, "input_norm", std::slice::from_ref(&x_b))?;
        // Issue 1173 F2 (norm + f16 twin in one launch) / F3 cross-layer
        // (the previous layer's mlp_residual already computed this norm).
        let mut norm_twin_fresh = norm_prefetched && self.norm_x_b_h.is_some();
        if !norm_prefetched && !self.ablate_skip("input_norm") {
            norm_twin_fresh = self.norm_batched_staged(
                self.x_b.clone(),
                lw.attn_norm.clone(),
                self.norm_x_b.clone(),
                self.norm_x_b_h.clone(),
                p,
                e,
                eps,
            );
        }
        let mut gemm_hz = vec![self.norm_x_b.clone()];
        if let Some(t) = self.norm_x_b_h.clone() {
            gemm_hz.push(t);
        }
        self.census_mark(li, "gemm_qkv_z_ab", &gemm_hz)?;
        let norm_in =
            self.gemm_input_fresh(&self.norm_x_b_h, &self.norm_x_b, p * e, norm_twin_fresh);
        if self.cq3_armed() {
            self.cq3_tap(li, "gdn_qkvz_in", &norm_in, p, e)?;
        }
        if !self.ablate_skip("gemm_qkv_z_ab") {
            qkv.gemm(&self.client, norm_in.clone(), self.qkv_b.clone(), p);
            z_w.gemm(&self.client, norm_in.clone(), self.z_b.clone(), p);
            alpha.gemm(&self.client, norm_in.clone(), self.a_b.clone(), p);
            beta_w.gemm(&self.client, norm_in, self.b_b.clone(), p);
        }
        // Issue 1260 leg (4): the looped-adapter LoRA deltas (no-op unarmed).
        let src = self.norm_x_b.clone();
        self.loop_lora_add(
            li,
            crate::qwen38_loop_lora::LoopLoraSite::GdnQkv,
            &src,
            &self.qkv_b,
            p,
        );
        self.loop_lora_add(
            li,
            crate::qwen38_loop_lora::LoopLoraSite::GdnA,
            &src,
            &self.a_b,
            p,
        );
        self.loop_lora_add(
            li,
            crate::qwen38_loop_lora::LoopLoraSite::GdnB,
            &src,
            &self.b_b,
            p,
        );
        self.census_mark(
            li,
            "beta_decay",
            &[
                self.qkv_b.clone(),
                self.z_b.clone(),
                self.a_b.clone(),
                self.b_b.clone(),
            ],
        )?;
        unsafe {
            if !self.ablate_skip("beta_decay") {
                crate::deltanet_cubecl::DeltanetBetaDecayBatchedCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    self.a_b.clone(),
                    self.b_b.clone(),
                    ssm_a,
                    dt_bias,
                    self.beta_b.clone(),
                    self.decay_b.clone(),
                    n_v,
                    p,
                );
            }
        }
        self.census_mark(
            li,
            "conv1d",
            &[
                self.beta_b.clone(),
                self.decay_b.clone(),
                self.qkv_b.clone(),
            ],
        )?;
        unsafe {
            // Chunked conv1d+SiLU over sliced 64-token sub-chunks (state-safe:
            // the public launcher is conv + ordered carry-update). Input and
            // output are SEPARATE buffers — in-place races the window reads.
            if !self.ablate_skip("conv1d") {
                let f4 = 4u64;
                let mut t0 = 0usize;
                while t0 < p {
                    let in_chunk = self
                        .qkv_b
                        .clone()
                        .offset_start(t0 as u64 * l_qkv as u64 * f4);
                    let out_chunk = self
                        .conv_out_b
                        .clone()
                        .offset_start(t0 as u64 * l_qkv as u64 * f4);
                    crate::deltanet_chunked_cubecl::DeltanetChunkedConv1dCubeCL::launch::<
                        ActiveRuntime,
                    >(
                        &self.client,
                        in_chunk,
                        out_chunk,
                        conv_w.clone(),
                        conv_state.clone(),
                        64,
                        l_qkv,
                        conv_kernel,
                        conv_kernel, // carry_stride = ks (conv_state layout)
                        1,           // carry_idx_offset = 1 (skip position 0)
                    );
                    t0 += 64;
                }
            }
        }
        let conv_out_b = self.conv_out_b.clone();
        self.census_mark(li, "expand_l2", std::slice::from_ref(&conv_out_b))?;
        unsafe {
            if !self.ablate_skip("expand_l2") {
                crate::deltanet_cubecl::ExpandAndL2NormalizeHeadsBatchedCubeCL::launch::<
                    ActiveRuntime,
                >(
                    &self.client,
                    self.conv_out_b.clone(),
                    self.qkvx_exp_b.clone(),
                    n_k_heads,
                    n_v,
                    hd_v,
                    p,
                );
            }
        }
        self.census_mark(
            li,
            "scan",
            &[
                self.qkvx_exp_b.clone(),
                self.beta_b.clone(),
                self.decay_b.clone(),
            ],
        )?;
        unsafe {
            if self.ablate_skip("scan") {
                // No launch of either scan route (the chunked route is
                // refused under ablation at construction — the multi-token
                // recurrence is the only reachable arm here).
            } else if crate::qwen38_gdn_chunked_route::armed() {
                // The chunked-scan route (issue 1150 follow-up 2): the
                // Issue-734-T4 chunkwise family over 64-token windows —
                // opt-in, LOSSY-CLASS (the route module's numerics
                // disclosure; argmax-stable, not bit-identical). Same qkvx /
                // beta / decay inputs, same state handle, same rec_b layout.
                let v_dim = n_v * hd_v;
                let scratch = self
                    .gdn_chunk
                    .as_ref()
                    .expect("RIIR_QWEN38_GDN_CHUNKED=1 but the window scratch is missing");
                let win = crate::qwen38_gdn_chunked_route::GDN_CHUNK_C;
                let mut w0 = 0usize;
                while w0 < p {
                    crate::qwen38_gdn_chunked_route::ingest_window(
                        &self.client,
                        scratch,
                        self.qkvx_exp_b
                            .clone()
                            .offset_start(w0 as u64 * (3 * v_dim) as u64 * 4),
                        self.beta_b.clone().offset_start(w0 as u64 * n_v as u64 * 4),
                        self.decay_b
                            .clone()
                            .offset_start(w0 as u64 * n_v as u64 * 4),
                        state.clone(),
                        self.rec_b
                            .clone()
                            .offset_start(w0 as u64 * v_dim as u64 * 4),
                        n_v,
                        hd_v,
                    );
                    w0 += win;
                }
            } else {
                crate::deltanet_cubecl::DeltanetRecurrenceMultiTokenCubeCL::launch_with_gpu_handles::<
                    ActiveRuntime,
                >(
                    &self.client,
                    self.qkvx_exp_b.clone(),
                    self.beta_b.clone(),
                    self.decay_b.clone(),
                    state,
                    self.rec_b.clone(),
                    n_v,
                    hd_v,
                    p,
                );
            }
        }
        let rec_b = self.rec_b.clone();
        self.census_mark(li, "norm_ssm", std::slice::from_ref(&rec_b))?;
        // Issue 1173 F1: norm_ssm + z-gate (+ the f16 twin) in ONE launch.
        let ssm_twin_fresh = crate::norms_fused_batched_cubecl::fuse_ssm_zgate();
        unsafe {
            if !self.ablate_skip("norm_ssm") {
                if ssm_twin_fresh {
                    crate::norms_fused_batched_cubecl::RmsNormZgateBatchedF16CubeCL::launch::<
                        ActiveRuntime,
                    >(
                        &self.client,
                        self.rec_b.clone(),
                        ssm_norm,
                        self.z_b.clone(),
                        self.rec_n_b.clone(),
                        self.rec_n_b_h.clone(),
                        p * n_v,
                        hd_v,
                        eps,
                    );
                } else {
                    crate::norms_cubecl::RmsNormBatchedCubeCL::launch::<ActiveRuntime>(
                        &self.client,
                        self.rec_b.clone(),
                        ssm_norm,
                        self.rec_n_b.clone(),
                        p * n_v,
                        hd_v,
                        eps,
                    );
                }
            }
        }
        self.census_mark(li, "z_gate", &[self.rec_n_b.clone(), self.z_b.clone()])?;
        if !ssm_twin_fresh && !self.ablate_skip("z_gate") {
            unsafe {
                crate::deltanet_cubecl::DeltanetZGatingCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    self.rec_n_b.clone(),
                    self.z_b.clone(),
                    p * n_v * hd_v,
                );
            }
        }
        let mut ssm_hz = vec![self.rec_n_b.clone()];
        if let Some(t) = self.rec_n_b_h.clone() {
            ssm_hz.push(t);
        }
        self.census_mark(li, "ssm_out_gemm", &ssm_hz)?;
        let ssm_in = self.gemm_input_fresh(
            &self.rec_n_b_h,
            &self.rec_n_b,
            p * n_v * hd_v,
            ssm_twin_fresh,
        );
        if self.cq3_armed() {
            self.cq3_tap(li, "gdn_out_in", &ssm_in, p, n_v * hd_v)?;
        }
        if !self.ablate_skip("ssm_out_gemm") {
            ssm_out.gemm(&self.client, ssm_in, self.tmp_b.clone(), p);
        }
        self.loop_lora_add(
            li,
            crate::qwen38_loop_lora::LoopLoraSite::GdnOut,
            &self.rec_n_b,
            &self.tmp_b,
            p,
        );
        self.census_mark(li, "residual_gdn", &[self.x_b.clone(), self.tmp_b.clone()])?;
        // Issue 1173 F3 (same-layer arm): residual add + the MLP input norm
        // (+ twin) in one launch; plain residual add when disarmed.
        let mlp_norm_prefetched = if !self.ablate_skip("residual_gdn") {
            self.residual_norm_staged(
                self.x_b.clone(),
                self.tmp_b.clone(),
                lw.post_attention_norm.clone(),
                self.norm_x_b.clone(),
                self.norm_x_b_h.clone(),
                p,
                e,
                eps,
            )
        } else {
            false
        };
        let census_mlp = self.census_matches(li);
        if census_mlp {
            let x_b = self.x_b.clone();
            self.census_mark(li, "mlp_norm_gateup", std::slice::from_ref(&x_b))?;
        }
        let next_prefetched = self.prefill_mlp(
            li,
            lw,
            p,
            eps,
            census_mlp.then_some(li),
            mlp_norm_prefetched,
            next_attn_norm,
        )?;
        if census_mlp {
            let x_b = self.x_b.clone();
            self.census_mark(li, "end", std::slice::from_ref(&x_b))?;
        }
        Ok(next_prefetched)
    }

    /// One attention layer of the chunked prefill pass. Returns the F3
    /// cross-layer prefetch flag (see `prefill_gdn_layer`).
    fn prefill_attn_layer(
        &mut self,
        li: usize,
        lw: &Qwen38WgpuLayerWeights,
        base_pos: usize,
        eps: f32,
        norm_prefetched: bool,
        next_attn_norm: Option<Handle>,
    ) -> Result<bool, String> {
        // Config fields copied into locals — the capture taps borrow `self`
        // mutably mid-function (the GDN fn's prologue law; same reason).
        let c = self.config.clone();
        let e = c.n_embd;
        let hd = c.head_dim;
        let kvd = c.kvd();
        let p = self.chunk;
        let key_cache = self.kv_key_caches[li].clone().expect("key cache");
        let value_cache = self.kv_value_caches[li].clone().expect("value cache");
        let wq = lw.attn_q.clone().expect("attn_q");
        let wk = lw.attn_k.clone().expect("attn_k");
        let wv = lw.attn_v.clone().expect("attn_v");
        let wo = lw.attn_output.clone().expect("attn_output");
        let q_norm = lw.attn_q_norm.clone().expect("q_norm");
        let k_norm = lw.attn_k_norm.clone().expect("k_norm");

        unsafe {
            // Issue 1173 F2 / F3-cross: skip when the previous layer's
            // mlp_residual already computed this norm; the fused norm+twin
            // otherwise (the incumbent batched norm when disarmed).
            let mut norm_twin_fresh = norm_prefetched && self.norm_x_b_h.is_some();
            if !norm_prefetched && !self.ablate_skip("input_norm") {
                norm_twin_fresh = self.norm_batched_staged(
                    self.x_b.clone(),
                    lw.attn_norm.clone(),
                    self.norm_x_b.clone(),
                    self.norm_x_b_h.clone(),
                    p,
                    e,
                    eps,
                );
            }
            let norm_in =
                self.gemm_input_fresh(&self.norm_x_b_h, &self.norm_x_b, p * e, norm_twin_fresh);
            if self.cq3_armed() {
                self.cq3_tap(li, "attn_qkv_in", &norm_in, p, e)?;
            }
            if !self.ablate_skip("attn_qkv_gemm") {
                wq.gemm(&self.client, norm_in.clone(), self.qg_b.clone(), p);
                wk.gemm(&self.client, norm_in.clone(), self.k_b.clone(), p);
                wv.gemm(&self.client, norm_in, self.v_b.clone(), p);
            }
            let src = self.norm_x_b.clone();
            self.loop_lora_add(
                li,
                crate::qwen38_loop_lora::LoopLoraSite::AttnQ,
                &src,
                &self.qg_b,
                p,
            );
            self.loop_lora_add(
                li,
                crate::qwen38_loop_lora::LoopLoraSite::AttnK,
                &src,
                &self.k_b,
                p,
            );
            self.loop_lora_add(
                li,
                crate::qwen38_loop_lora::LoopLoraSite::AttnV,
                &src,
                &self.v_b,
                p,
            );
            if !self.ablate_skip("split_qg") {
                crate::qwen_attention_cubecl::QwenSplitQgBatchedCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    self.qg_b.clone(),
                    self.q_b.clone(),
                    self.gate_b.clone(),
                    hd,
                    c.n_head,
                    p,
                );
            }
            if !self.ablate_skip("qk_norm") {
                crate::norms_cubecl::RmsNormQkFusedCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    self.q_b.clone(),
                    self.k_b.clone(),
                    q_norm,
                    k_norm,
                    p * c.n_head,
                    p * c.n_kv_head,
                    hd,
                    eps,
                );
            }
            if !self.ablate_skip("rope") {
                match self.rope_rows.as_deref() {
                    // Plan 622 T5.2: packed rows keep their ORIGINAL
                    // positions — one launch per maximal contiguous run
                    // (K = full is one run at `rows[0]`, the stock launch).
                    Some(rows) => {
                        let mut r0 = 0usize;
                        while r0 < rows.len() {
                            let mut r1 = r0 + 1;
                            while r1 < rows.len() && rows[r1] == rows[r1 - 1] + 1 {
                                r1 += 1;
                            }
                            crate::qwen_attention_cubecl::QwenRopePartialBatchedCubeCL::launch_run::<
                                ActiveRuntime,
                            >(
                                &self.client,
                                self.q_b.clone(),
                                self.k_b.clone(),
                                c.rotary_dim,
                                hd,
                                c.n_head,
                                c.n_kv_head,
                                c.rope_theta,
                                r0,
                                r1 - r0,
                                rows[r0],
                            );
                            r0 = r1;
                        }
                    }
                    None => {
                        crate::qwen_attention_cubecl::QwenRopePartialBatchedCubeCL::launch::<
                            ActiveRuntime,
                        >(
                            &self.client,
                            self.q_b.clone(),
                            self.k_b.clone(),
                            c.rotary_dim,
                            hd,
                            c.n_head,
                            c.n_kv_head,
                            c.rope_theta,
                            p,
                            base_pos,
                        );
                    }
                }
            }
            if !self.ablate_skip("kv_cache_fill") {
                crate::qwen_attention_cubecl::QwenKvCacheFillSplitBatchedCubeCL::launch::<
                    ActiveRuntime,
                >(
                    &self.client,
                    self.k_b.clone(),
                    self.v_b.clone(),
                    key_cache.clone(),
                    value_cache.clone(),
                    kvd,
                    p,
                    base_pos,
                );
            }
            let (kv_read, vv_read) = if base_pos > 0 {
                (key_cache.clone(), value_cache.clone())
            } else {
                (self.k_b.clone(), self.v_b.clone())
            };
            // Issue 1171: the tensor-flash arm when armed + routable; the
            // tiled CubeCL arm otherwise (the fallback guard stays — a
            // sub-64-row cache would not route, and p=512 chunks never
            // produce one). Issue 1174: `attn_scores` skips BOTH arms —
            // skipping one would swap the launch set, not remove it.
            let skip_scores = self.ablate_skip("attn_scores");
            let routed_tensor = if skip_scores {
                false
            } else {
                match &self.attn_tensor {
                    #[cfg(all(feature = "metal_tensor_gemm", target_os = "macos"))]
                    Some(attn) if crate::attention_prefill_metal_tensor::MetalTensorAttentionPrefill::
                        routable(hd, base_pos, p) =>
                    {
                        let host = crate::gemm_dense_f16_metal_zero_copy::dense_mm()
                            .expect("ATTN_TENSOR armed without the dense context");
                        attn
                            .dispatch(
                                host.as_ref(),
                                &self.client,
                                &self.q_b.clone(),
                                &kv_read,
                                &vv_read,
                                &self.gate_b.clone(),
                                &self.attn_out_b.clone(),
                                c.n_head,
                                c.n_kv_head,
                                p,
                                base_pos,
                            )
                            .map_err(|e| format!("tensor attention: {e}"))?;
                        true
                    }
                    _ => false,
                }
            };
            if !routed_tensor && !skip_scores {
                crate::qwen_attention_cubecl::QwenAttentionPrefillTiledCubeCL::launch::<
                    ActiveRuntime,
                >(
                    &self.client,
                    self.q_b.clone(),
                    kv_read,
                    vv_read,
                    self.gate_b.clone(),
                    self.attn_out_b.clone(),
                    hd,
                    c.n_head,
                    c.n_kv_head,
                    p,
                    base_pos,
                );
            }
            let wo_in = self.gemm_input(&self.attn_out_b_h, &self.attn_out_b, p * c.n_head * hd);
            if self.cq3_armed() {
                self.cq3_tap(li, "attn_o_in", &wo_in, p, c.n_head * hd)?;
            }
            if !self.ablate_skip("attn_out_gemm") {
                wo.gemm(&self.client, wo_in, self.tmp_b.clone(), p);
            }
            self.loop_lora_add(
                li,
                crate::qwen38_loop_lora::LoopLoraSite::AttnO,
                &self.attn_out_b,
                &self.tmp_b,
                p,
            );
            // Issue 1173 F3 (same-layer arm): residual + the MLP input norm.
            let mlp_norm_prefetched = if !self.ablate_skip("attn_residual") {
                self.residual_norm_staged(
                    self.x_b.clone(),
                    self.tmp_b.clone(),
                    lw.post_attention_norm.clone(),
                    self.norm_x_b.clone(),
                    self.norm_x_b_h.clone(),
                    p,
                    e,
                    eps,
                )
            } else {
                false
            };
            self.prefill_mlp(li, lw, p, eps, None, mlp_norm_prefetched, next_attn_norm)
        }
    }

    /// SwiGLU MLP (batched). Returns the F3 cross-layer prefetch flag: when
    /// the trailing residual fused with the NEXT layer's input_norm (issue
    /// 1173), the caller's loop must tell the next layer to skip its norm
    /// launch — `norm_x_b` (+ twin) already holds it.
    #[allow(
        clippy::too_many_arguments,
        reason = "the fused-norm flags + census layer are the fused-kernel interface"
    )]
    fn prefill_mlp(
        &mut self,
        li: usize,
        lw: &Qwen38WgpuLayerWeights,
        p: usize,
        eps: f32,
        census_li: Option<usize>,
        norm_prefetched: bool,
        next_attn_norm: Option<Handle>,
    ) -> Result<bool, String> {
        let e = self.config.n_embd;
        let mlp = self.config.mlp_hidden;
        let gate = &lw.ffn_gate;
        let up = &lw.ffn_up;
        let down = &lw.ffn_down;
        // Issue 1173 F2 / F3-cross: the norm is skipped entirely when the
        // caller's residual fusion already computed it.
        let mut norm_twin_fresh = norm_prefetched && self.norm_x_b_h.is_some();
        if !norm_prefetched && !self.ablate_skip("mlp_norm") {
            norm_twin_fresh = self.norm_batched_staged(
                self.x_b.clone(),
                lw.post_attention_norm.clone(),
                self.norm_x_b.clone(),
                self.norm_x_b_h.clone(),
                p,
                e,
                eps,
            );
        }
        // The cast sits OUTSIDE the gateup gate (verdict round 1, bench
        // 945): skipping the GEMM class must not skip its input cast, or
        // the gateup delta double-counts one f16_cast per layer that the
        // `f16_cast` class also counts.
        let norm_in =
            self.gemm_input_fresh(&self.norm_x_b_h, &self.norm_x_b, p * e, norm_twin_fresh);
        if self.cq3_armed() {
            self.cq3_tap(li, "mlp_gateup_in", &norm_in, p, e)?;
        }
        if !self.ablate_skip("mlp_gateup_gemm") {
            gate.gemm(&self.client, norm_in.clone(), self.gateup_b.clone(), p);
            up.gemm(&self.client, norm_in, self.up_b.clone(), p);
        }
        self.loop_lora_add(
            li,
            crate::qwen38_loop_lora::LoopLoraSite::MlpUp,
            &self.norm_x_b,
            &self.up_b,
            p,
        );
        if let Some(cli) = census_li {
            let mut act_hz = vec![
                self.norm_x_b.clone(),
                self.gateup_b.clone(),
                self.up_b.clone(),
            ];
            if let Some(t) = self.norm_x_b_h.clone() {
                act_hz.push(t);
            }
            self.census_mark(cli, "mlp_act", &act_hz)?;
        }
        unsafe {
            if !self.ablate_skip("mlp_act") {
                crate::deltanet_cubecl::DeltanetGatingCubeCL::launch::<ActiveRuntime>(
                    &self.client,
                    self.gateup_b.clone(),
                    self.up_b.clone(),
                    self.hidden_b.clone(),
                    p * mlp,
                );
            }
        }
        if let Some(cli) = census_li {
            let mut down_hz = vec![self.hidden_b.clone()];
            if let Some(t) = self.hidden_b_h.clone() {
                down_hz.push(t);
            }
            self.census_mark(cli, "mlp_down_gemm", &down_hz)?;
        }
        let down_in = self.gemm_input(&self.hidden_b_h, &self.hidden_b, p * mlp);
        if self.cq3_armed() {
            self.cq3_tap(li, "mlp_down_in", &down_in, p, mlp)?;
        }
        if !self.ablate_skip("mlp_down_gemm") {
            down.gemm(&self.client, down_in, self.tmp_b.clone(), p);
        }
        self.loop_lora_add(
            li,
            crate::qwen38_loop_lora::LoopLoraSite::MlpDown,
            &self.hidden_b,
            &self.tmp_b,
            p,
        );
        if let Some(cli) = census_li {
            self.census_mark(cli, "mlp_residual", &[self.x_b.clone(), self.tmp_b.clone()])?;
        }
        // Issue 1173 F3 (cross-layer arm): residual add + the NEXT layer's
        // input norm (+ twin) in one launch — the fused kernel writes the
        // next layer's norm_x_b with the next layer's γ. No next layer (the
        // chunk's last) → the plain residual add.
        let next_prefetched = if self.ablate_skip("mlp_residual") {
            false
        } else {
            match next_attn_norm {
                Some(gamma) => self.residual_norm_staged(
                    self.x_b.clone(),
                    self.tmp_b.clone(),
                    gamma,
                    self.norm_x_b.clone(),
                    self.norm_x_b_h.clone(),
                    p,
                    e,
                    eps,
                ),
                None => unsafe {
                    crate::norms_cubecl::ResidualAddCubeCL::launch::<ActiveRuntime>(
                        &self.client,
                        self.x_b.clone(),
                        self.tmp_b.clone(),
                        self.x_b.clone(),
                        p * e,
                    );
                    false
                },
            }
        };
        Ok(next_prefetched)
    }
}
