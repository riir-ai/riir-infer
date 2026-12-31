//! The Alderson event-encoder + gated-recurrent state step, ported from
//! the divergentlabs/alderson preview bundle (safetensors) to a
//! flat-`Vec<f32>` CPU forward (Issue 1368).
//!
//! **What this is:** a transcription of the bundle's ONNX graphs
//! (`encoder.onnx`, `state_step.onnx`) into Rust, verified per-stage
//! against ONNX-runtime CPU on the real checkpoint (the G1 fixture
//! `tests/fixtures/alderson_g1_fixture.bin` pins ORT outputs over 256
//! events × 3 buckets + batched cases + 64 state steps; the numpy
//! mirror of this exact recipe measured ≤ 2e-5 encoder / ≤ 5e-7 state
//! step vs ORT before the Rust port; G1 bars: event_emb ≤ 1e-3, state
//! outputs ≤ 1e-4 abs).
//!
//! Two releases load, selected by the manifest and pinned by graph sha256
//! ([`RELEASES`]): v1.0.0, whose encoder is described here, and v3.0.0
//! (Issue 1395), whose encoder is a different network ([`encoder_v3`]). The
//! state step is one graph in both; only its trained values differ.
//!
//! **Decoded recipe (graph-verified, do not guess), v1 encoder:**
//! - encoder: pre-LN 7-block transformer, hidden 256, 4 heads × 64,
//!   RoPE **rotate-half** with per-position angles `pos · freq`
//!   ([`ROT_FREQ`], duplicated halves), scale 1/8, GELU-erf gated MLP
//!   (`Wi` [768,256]: gate = rows 0..384, up = 384..768, `Wo` [256,384]),
//!   LN eps 1e-5, **no bias** on any backbone norm. `embeddings.norm`
//!   IS layer 0's attn norm: the residual base for block 0 is the LN'd
//!   embedding and block 0 takes NO second norm (the one transcription
//!   trap — measured 4.2 maxabs on layer-0 attention when doubled).
//!   Attention masks are ADDITIVE (0 / f32::MIN): layers {0,3,6} =
//!   pad-only **bidirectional**; layers {1,2,4,5} = pad + symmetric
//!   ±64 window (both confirmed empirically from the graph's mask
//!   tensors). Pools: masked mean (denominator `max(Σmask, 1e-6)`),
//!   masked max (pad → −10000), additive attention pool
//!   (`tanh(mixed·uᵀ)·vᵀ`, pad → −10000); concat [mean; max; attn] →
//!   `pool_proj` → GELU → **+ mean** (residual) → final LN (WITH bias)
//!   → `event_emb`; `base_logit` / `taxonomy_head` are linear heads.
//!   The 4 layer weights are **pre-softmax** in safetensors — the graph
//!   bakes softmax(lw); taps = outputs of blocks {3,4,5} and
//!   `final_norm(block6)`.
//! - state step: fully connected f32 cell ([`StateStepWeights::step`]
//!   doc carries the recipe). State layout: 4 heads × (16×13 memory
//!   matrix ⊕ 48 aux = 2×24 buffers) = 256 per head-row (2 KB f16).
//!   Scatter-built constants: `M = [1,1,1,keep]` (slot 3 = 1−σ(base
//!   gate)), `S = [1.8,1.8,1.8,1]`; the write path is `β·S·M` (NOT
//!   β·S² — measured 1.31 maxabs divergence before the fix),
//!   `gate = relu(1 − |1 − β·S·M|)`, `we = min(w·M, gate)`.
//!
//! Posture: opt-in `alderson_port`, OFFLINE by construction (a
//! measurement/parity lane, never a serving path — unarmed builds
//! compile the lane to nothing, the G3 house law). GEMM uses the same
//! crate + version + call shape as the laya lane's seam
//! (`crates/riir-infer-laya/src/laya/riir/ops.rs`), so matching shapes
//! are bit-identical to that lane's matmuls.

use anyhow::{Context, Result, ensure};

#[cfg(feature = "alderson_decision")]
pub mod decision;
pub mod encoder_v3;
pub mod onnx_weights;

use encoder_v3::{EncoderV3Scratch, EncoderV3Weights};
use onnx_weights::{OnnxWeights, WeightSource};

pub use crate::trigger_vote_safetensors::StFile;

// ---------------------------------------------------------------------------
// constants (graph-pinned)
// ---------------------------------------------------------------------------

/// RoPE inverse-frequency table, exact f32 bits from the encoder graph
/// initializer (`/backbone/rotary_emb/Constant_1_output_0`;
/// head_dim 64 → 32 frequencies, θ = 160000: `freq[i] = θ^(−i/32)`).
/// Pinned as data, never re-derived — the parity gate compares outputs.
/// The literals carry more digits than f32 needs ON PURPOSE: they are the
/// f32-exact shortest-roundtrip spellings copied from the graph dump.
#[allow(clippy::excessive_precision)]
pub const ROT_FREQ: [f32; 32] = [
    1.000_000_0e0,
    6.876_560_4e-1,
    4.728_708_0e-1,
    3.251_724_5e-1,
    2.236_068_0e-1,
    1.537_645_6e-1,
    1.057_371_2e-1,
    7.271_077_5e-2,
    5.000_000_1e-2,
    3.438_280_2e-2,
    2.364_354_0e-2,
    1.625_862_3e-2,
    1.118_034_0e-2,
    7.688_228_0e-3,
    5.286_856_6e-3,
    3.635_538_5e-3,
    2.499_999_9e-3,
    1.719_140_1e-3,
    1.182_177_0e-3,
    8.129_311_6e-4,
    5.590_170_0e-4,
    3.844_114_0e-4,
    2.643_428_2e-4,
    1.817_769_4e-4,
    1.250_000_1e-4,
    8.595_699_9e-5,
    5.910_885_4e-5,
    4.064_655_5e-5,
    2.795_085_1e-5,
    1.922_057_0e-5,
    1.321_714_1e-5,
    9.088_847_0e-6,
];

const LN_EPS: f32 = 1e-5;
const ATTN_SCALE: f32 = 0.125;
const MASK_ADD: f32 = -3.402_823_5e38;
const NEG_SCORE: f32 = -10_000.0;
const MEAN_EPS: f32 = 1e-6;
const WINDOW: i64 = 64;
// the graph initializer's exact f32 (1.4142135) — not the f64 constant
// narrowed; the parity gate compares against the graph's op.
#[allow(clippy::approx_constant)]
const INV_SQRT2: f32 = 1.414_213_5;
const POOL_HEADS: usize = 128;

/// state-step constants (graph-pinned initializers / op attributes).
/// The literal spellings are the f32-exact shortest-roundtrip forms from
/// the graph dump — never re-derive or prettify them.
///
/// Trained values are NOT here: `log_tau_base`, `base_scale_raw`, `base_bias`
/// and `mdyn_scale` differ per release and are read from the bundle.
const TAU_DELTA_SCALE: f32 = 1.2;
#[allow(clippy::approx_constant)] // graph-pinned f32 spellings, not the f64 consts
const LN2: f32 = 0.693_147_2;
const DT_MAX: f32 = 2.592e6;
const LAMDT_MAX: f32 = 40.0;
const BASE_SCALE_MIN: f32 = 0.35;
const BASE_SCALE_MAX: f32 = 2.5;
const DELTA_DIV: f32 = 3.0;
const DELTA_SCALE: f32 = 5.0;
const EVENT_REFINE_SCALE: f32 = 0.35;
const CHAIN_GATE_SCALE: f32 = 8.0;
const GATE_FLOOR: f32 = 0.1;
const GATE_SPAN: f32 = 0.9;
const S_FILL: f32 = 1.8;
const NORM_EPS: f32 = 1e-6;
const ATT_HAS_EPS: f32 = 1e-4;
const N_HEADS: usize = 4;
const MEM_ROWS: usize = 16;
const MEM_COLS: usize = 13;
const MEM_PER_HEAD: usize = MEM_ROWS * MEM_COLS; // 208
const AUX_PER_HEAD: usize = 48;
const STATE_PER_HEAD: usize = 256;
const N_STAGES: usize = 8;

/// Which network a bundle carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Release {
    V1,
    V3,
}

/// One supported upstream release.
#[derive(Debug, Clone, Copy)]
pub struct ReleasePin {
    pub release: Release,
    pub schema: &'static str,
    pub version: &'static str,
    /// The graphs this port transcribes. A bundle that carries the same
    /// version string over a different graph is not the ported model.
    pub encoder_sha: &'static str,
    pub state_sha: &'static str,
}

/// Every release this port reads. The schema string alone cannot select one:
/// upstream's `alderson.v2` covers both 2.0.0 (v1's network, retrained, never
/// verified here) and 3.0.0 (a different encoder).
pub const RELEASES: [ReleasePin; 2] = [
    ReleasePin {
        release: Release::V1,
        schema: "alderson.v1",
        version: "1.0.0",
        encoder_sha: "f99a313d4e76fbd42765b0ed69ec343e7b75628983b2872cf0af10d4cf448335",
        state_sha: "2d2616312b6d11e0bbd353572e5d047d0f297cd58d3972faa0cf5df8346e7429",
    },
    ReleasePin {
        release: Release::V3,
        schema: "alderson.v2",
        version: "3.0.0",
        encoder_sha: "fc412f908893edd69c29fd740a4a3cfa1b534045fa13c72ab1076fab284e6edc",
        state_sha: "a51aaee6f132f343c693c17bfbaf9ba0e080b556ae53a4e071efa74d62a9cbb7",
    },
];

// ---------------------------------------------------------------------------
// config + manifest
// ---------------------------------------------------------------------------

/// The parsed `manifest.json` (sha-pinned; thresholds are logit-domain,
/// pre-calibration).
#[derive(Debug, Clone)]
pub struct AldersonConfig {
    pub release: Release,
    pub embed_dim: usize,
    pub ctx_dim: usize,
    pub num_heads: usize,
    pub head_state_dim: usize,
    pub state_bytes_fp16: usize,
    pub max_length: usize,
    pub fixed_buckets: Vec<usize>,
    pub default_threshold: f32,
    pub inline_threshold: f32,
    /// v3's decision-layer thresholds, absent in v1. Applied by `decision`.
    pub inline_neural_block_threshold: Option<f32>,
    pub inline_neural_solo_threshold: Option<f32>,
    pub prefilter_safe_threshold: Option<f32>,
    pub prefilter_concordance_threshold: Option<f32>,
    pub encoder_sha: String,
    pub state_sha: String,
    pub tokenizer_sha: String,
}

impl AldersonConfig {
    /// Parse the manifest and pin-check the bundle files it names.
    pub fn from_bundle(dir: &std::path::Path) -> Result<Self> {
        let path = graph_dir(dir).join("manifest.json");
        let raw = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        let v: serde_json::Value =
            serde_json::from_slice(&raw).with_context(|| format!("parsing {}", path.display()))?;
        let text = |k: &str| v.get(k).and_then(|s| s.as_str()).unwrap_or("(absent)");
        let (schema, version) = (text("schema_version"), text("version"));
        let pin = RELEASES
            .iter()
            .find(|p| p.schema == schema && p.version == version)
            .with_context(|| {
                format!(
                    "manifest schema_version {schema} version {version} is not a ported release \
                     (alderson.v1 1.0.0, alderson.v2 3.0.0)"
                )
            })?;
        let get_u = |k: &str| -> Result<usize> {
            v.get(k)
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .with_context(|| format!("manifest.{k}"))
        };
        let get_f = |k: &str| -> Result<f32> {
            v.get(k)
                .and_then(|x| x.as_f64())
                .map(|x| x as f32)
                .with_context(|| format!("manifest.{k}"))
        };
        let buckets = v
            .get("fixed_buckets")
            .and_then(|b| b.as_array())
            .context("manifest.fixed_buckets")?;
        ensure!(!buckets.is_empty(), "manifest.fixed_buckets is empty");
        let fixed_buckets = buckets
            .iter()
            .map(|b| b.as_u64().map(|b| b as usize).context("bucket entry"))
            .collect::<Result<Vec<_>>>()?;
        let sha = |k: &str| -> Result<String> {
            v.get("sha256")
                .and_then(|s| s.get(k))
                .and_then(|s| s.as_str())
                .map(str::to_owned)
                .with_context(|| format!("manifest.sha256.{k}"))
        };
        let cfg = Self {
            release: pin.release,
            embed_dim: get_u("embed_dim")?,
            ctx_dim: get_u("ctx_dim")?,
            num_heads: get_u("num_heads")?,
            head_state_dim: get_u("head_state_dim")?,
            state_bytes_fp16: get_u("state_bytes_fp16")?,
            max_length: get_u("max_length")?,
            fixed_buckets,
            default_threshold: get_f("default_threshold")?,
            inline_threshold: get_f("inline_threshold")?,
            inline_neural_block_threshold: get_f("inline_neural_block_threshold").ok(),
            inline_neural_solo_threshold: get_f("inline_neural_solo_threshold").ok(),
            prefilter_safe_threshold: get_f("prefilter_safe_threshold").ok(),
            prefilter_concordance_threshold: get_f("prefilter_concordance_threshold").ok(),
            encoder_sha: sha("encoder.onnx")?,
            state_sha: sha("state_step.onnx")?,
            tokenizer_sha: sha("tokenizer.json")?,
        };
        ensure!(
            cfg.embed_dim == 256 && cfg.num_heads == 4 && cfg.head_state_dim == 256,
            "manifest geometry {}x{}x{} != the pinned 256/4/256 preview",
            cfg.embed_dim,
            cfg.num_heads,
            cfg.head_state_dim
        );
        ensure!(
            cfg.encoder_sha == pin.encoder_sha && cfg.state_sha == pin.state_sha,
            "manifest names graphs {}/{} but {version} was ported from {}/{}",
            cfg.encoder_sha,
            cfg.state_sha,
            pin.encoder_sha,
            pin.state_sha
        );
        // bundle pins travel with the config; a drifted bundle is a
        // different model and refuses before any weight is read.
        let onnx = graph_dir(dir);
        for (file, pin) in [
            ("encoder.onnx", &cfg.encoder_sha),
            ("state_step.onnx", &cfg.state_sha),
            ("tokenizer.json", &cfg.tokenizer_sha),
        ] {
            let p = onnx.join(file);
            let digest =
                file_sha256_hex(&p).with_context(|| format!("digesting {}", p.display()))?;
            ensure!(
                digest == *pin,
                "{} sha256 {digest} != pinned {pin} — the bundle drifted",
                file
            );
        }
        Ok(cfg)
    }
}

/// Where the manifest and graphs live: `onnx/` in the published repository,
/// the bundle root when only the runtime files were downloaded.
fn graph_dir(bundle: &std::path::Path) -> std::path::PathBuf {
    let nested = bundle.join("onnx");
    if nested.is_dir() {
        nested
    } else {
        bundle.to_path_buf()
    }
}

fn file_sha256_hex(path: &std::path::Path) -> Result<String> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    Ok(sha256_hex(&bytes))
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut s = String::with_capacity(64);
    for b in Sha256::digest(bytes) {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

// ---------------------------------------------------------------------------
// gemm + numerics (the laya seam's crate, version and call shapes)
// ---------------------------------------------------------------------------

fn num_threads() -> Option<usize> {
    static THREADS: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| {
        if let Ok(t) = std::env::var("RAYON_NUM_THREADS")
            && let Ok(t) = t.parse::<usize>()
            && (t > 0)
        {
            return Some(t);
        }
        std::thread::available_parallelism()
            .ok()
            .map(|p| p.get().min(8))
    })
}

fn parallelism(m: usize, n: usize, k: usize) -> gemm::Parallelism {
    // below ~8 MFLOP the pool join costs more than the compute (the laya
    // seam's measured cut, reused verbatim)
    if m.saturating_mul(n).saturating_mul(k).saturating_mul(2) < 8_000_000 {
        return gemm::Parallelism::None;
    }
    match num_threads() {
        Some(t) if t > 1 => gemm::Parallelism::Rayon(t),
        _ => gemm::Parallelism::None,
    }
}

/// dst[m×n] ← a[m×k] @ w[n×k]ᵀ (W row-major `[out, in]` — the `x @ W.t()`
/// shape; same crate + call shape as the laya seam).
///
/// # Panics
/// Asserts the exact extents gemm walks.
fn matmul_w_into(a: &[f32], m: usize, k: usize, w: &[f32], n: usize, dst: &mut [f32]) {
    assert_eq!(a.len(), m * k, "lhs extent");
    assert_eq!(w.len(), n * k, "weight extent");
    assert_eq!(dst.len(), m * n, "dst extent");
    // SAFETY: the asserts pin the operand extents; the strides keep every
    // element access inside them.
    unsafe {
        gemm::gemm(
            m,
            n,
            k,
            dst.as_mut_ptr(),
            1,
            n as isize,
            false,
            a.as_ptr(),
            1,
            k as isize,
            w.as_ptr(),
            k as isize,
            1,
            0.0,
            1.0,
            false,
            false,
            false,
            parallelism(m, n, k),
        );
    }
}

/// dst[m×n] ← a[m×k] @ b[k×n], both row-major (attention `probs @ v`).
///
/// # Panics
/// Asserts the exact extents gemm walks.
fn matmul_into(a: &[f32], m: usize, k: usize, b: &[f32], n: usize, dst: &mut [f32]) {
    assert_eq!(a.len(), m * k, "lhs extent");
    assert_eq!(b.len(), k * n, "rhs extent");
    assert_eq!(dst.len(), m * n, "dst extent");
    // SAFETY: as `matmul_w_into`.
    unsafe {
        gemm::gemm(
            m,
            n,
            k,
            dst.as_mut_ptr(),
            1,
            n as isize,
            false,
            a.as_ptr(),
            1,
            k as isize,
            b.as_ptr(),
            1,
            n as isize,
            0.0,
            1.0,
            false,
            false,
            false,
            parallelism(m, n, k),
        );
    }
}

fn gelu_erf(v: f32) -> f32 {
    // (erf(v/√2) + 1) · 0.5 · v — the graph's exact op order (Div, Erf,
    // Add 1, Mul, Mul 0.5), libm::erff like the laya lane pins.
    (libm::erff(v / INV_SQRT2) + 1.0) * 0.5 * v
}

/// The erf-GELU, public for the cell bin's known-point gate.
#[must_use]
pub fn gelu_pub(v: f32) -> f32 {
    gelu_erf(v)
}

/// LayerNorm over one `dim`-wide row slice (weight-only or weight+bias).
fn layer_norm_row(row: &mut [f32], w: &[f32], b: Option<&[f32]>) {
    let dim = row.len();
    let mut sum = 0.0f32;
    for &v in row.iter() {
        sum += v;
    }
    let mu = sum / dim as f32;
    let mut var = 0.0f32;
    for v in row.iter() {
        let d = v - mu;
        var += d * d;
    }
    let inv = 1.0 / (var / dim as f32 + LN_EPS).sqrt();
    for (j, v) in row.iter_mut().enumerate() {
        *v = (*v - mu) * inv * w[j] + b.map_or(0.0, |bb| bb[j]);
    }
}

fn layer_norm_into(x: &mut [f32], rows: usize, dim: usize, w: &[f32], b: Option<&[f32]>) {
    for r in 0..rows {
        layer_norm_row(&mut x[r * dim..(r + 1) * dim], w, b);
    }
}

/// Row-wise softmax over `x` viewed [rows × cols].
fn softmax_rows(x: &mut [f32], rows: usize, cols: usize) {
    for r in 0..rows {
        let row = &mut x[r * cols..(r + 1) * cols];
        let mut m = f32::NEG_INFINITY;
        for &v in row.iter() {
            m = m.max(v);
        }
        let mut sum = 0.0f32;
        for v in row.iter_mut() {
            *v = (*v - m).exp();
            sum += *v;
        }
        let inv = 1.0 / sum;
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// rotate-half in place over `total_rows` 64-wide rows; the table row for
/// global row r is position `p = (r / N_HEADS) % s` (heads share the
/// per-position table).
fn rotate_half_rows(x: &mut [f32], total_rows: usize, s: usize, sin: &[f32], cos: &[f32]) {
    let mut buf = [0.0f32; 64];
    for r in 0..total_rows {
        let p = (r / N_HEADS) % s;
        let row = &mut x[r * 64..(r + 1) * 64];
        buf.copy_from_slice(row);
        let sin = &sin[p * 64..(p + 1) * 64];
        let cos = &cos[p * 64..(p + 1) * 64];
        for (d, v) in row.iter_mut().enumerate() {
            let pair = if d < 32 { buf[d + 32] } else { buf[d - 32] };
            let rotated = if d < 32 { -pair } else { pair };
            *v = buf[d] * cos[d] + rotated * sin[d];
        }
    }
}

fn softplus(v: f32) -> f32 {
    (1.0 + v.exp()).ln()
}

/// `relu(σ(x) − 0.1) / 0.9` — the graph's write-gate shaping (Sub, Relu,
/// Div by 0.9).
fn relu_shift(v: f32) -> f32 {
    let g = sigmoid(v) - GATE_FLOOR;
    if g > 0.0 { g / GATE_SPAN } else { 0.0 }
}

fn l2_norm_rows(x: &mut [f32], rows: usize, dim: usize, eps: f32) {
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        let mut sq = 0.0f32;
        for &v in row.iter() {
            sq += v * v;
        }
        let inv = 1.0 / sq.sqrt().max(eps);
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
}

// ---------------------------------------------------------------------------
// weights
// ---------------------------------------------------------------------------

fn wt(src: &dyn WeightSource, name: &str) -> Result<Vec<f32>> {
    src.tensor_f32(name)
}

fn expect_shape(src: &dyn WeightSource, name: &str, want: &[usize]) -> Result<()> {
    let got = src
        .shape(name)
        .with_context(|| format!("tensor {name} missing"))?;
    ensure!(got == want, "tensor {name} shape {got:?} != {want:?}");
    Ok(())
}

/// Encoder weights (dequantized f32 at load — the ONNX runs the same
/// f32-upcast weights: fp16 storage, f32 compute is the vendor posture).
#[derive(Debug, Clone)]
pub struct EncoderWeights {
    pub tok_emb: Vec<f32>, // [vocab, 256]
    pub vocab: usize,
    pub emb_norm: Vec<f32>, // [256] — ALSO layer 0's attn norm
    pub layers: Vec<LayerWeights>,
    pub final_norm: Vec<f32>,
    /// softmaxed layer weights (safetensors carries the pre-softmax row).
    pub layer_weights: [f32; 4],
    pub attn_u: Vec<f32>,    // [128, 256]
    pub attn_u_b: Vec<f32>,  // [128]
    pub attn_v: Vec<f32>,    // [1, 128]
    pub attn_v_b: Vec<f32>,  // [1]
    pub pool_proj: Vec<f32>, // [256, 768]
    pub pool_proj_b: Vec<f32>,
    pub norm_w: Vec<f32>,
    pub norm_b: Vec<f32>,
    pub binary_head: Vec<f32>, // [1, 256]
    pub binary_head_b: Vec<f32>,
    pub taxonomy_head: Vec<f32>, // [17, 256]
    pub taxonomy_head_b: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct LayerWeights {
    pub attn_norm: Vec<f32>, // [256] (layer 0's row is unused — embeddings.norm is it)
    pub wqkv: Vec<f32>,      // [768, 256]
    pub wo: Vec<f32>,        // [256, 256]
    pub mlp_norm: Vec<f32>,  // [256]
    pub wi: Vec<f32>,        // [768, 256]
    pub wo2: Vec<f32>,       // [256, 384]
}

impl EncoderWeights {
    pub fn load(st: &StFile) -> Result<Self> {
        let tok_emb = wt(st, "encoder.backbone.embeddings.tok_embeddings.weight")?;
        ensure!(tok_emb.len() % 256 == 0, "tok_embeddings not 256-wide");
        let vocab = tok_emb.len() / 256;
        let mut layers = Vec::with_capacity(7);
        for l in 0..7 {
            // layer 0 has NO attn_norm row — embeddings.norm IS layer 0's
            // attn norm (the graph reads it once at the bottom). Load a
            // zero row there so the struct stays uniform; the forward
            // never consults it (block 0 takes the embedding LN).
            let attn_norm = if l == 0 {
                st.tensor_info("encoder.backbone.layers.0.attn_norm.weight")
                    .map(|_| ())
                    .unwrap_or_default();
                vec![0.0f32; 256]
            } else {
                wt(st, &format!("encoder.backbone.layers.{l}.attn_norm.weight"))?
            };
            layers.push(LayerWeights {
                attn_norm,
                wqkv: wt(st, &format!("encoder.backbone.layers.{l}.attn.Wqkv.weight"))?,
                wo: wt(st, &format!("encoder.backbone.layers.{l}.attn.Wo.weight"))?,
                mlp_norm: wt(st, &format!("encoder.backbone.layers.{l}.mlp_norm.weight"))?,
                wi: wt(st, &format!("encoder.backbone.layers.{l}.mlp.Wi.weight"))?,
                wo2: wt(st, &format!("encoder.backbone.layers.{l}.mlp.Wo.weight"))?,
            });
        }
        for (name, shape) in [
            ("encoder.backbone.embeddings.norm.weight", vec![256usize]),
            ("encoder.backbone.final_norm.weight", vec![256]),
            ("encoder.layer_weights", vec![4]),
            ("encoder.attn_u.weight", vec![128, 256]),
            ("encoder.attn_u.bias", vec![128]),
            ("encoder.attn_v.weight", vec![1, 128]),
            ("encoder.attn_v.bias", vec![1]),
            ("encoder.pool_proj.weight", vec![256, 768]),
            ("encoder.pool_proj.bias", vec![256]),
            ("encoder.norm.weight", vec![256]),
            ("encoder.norm.bias", vec![256]),
            ("encoder.binary_head.weight", vec![1, 256]),
            ("encoder.binary_head.bias", vec![1]),
            ("encoder.taxonomy_head.weight", vec![17, 256]),
            ("encoder.taxonomy_head.bias", vec![17]),
        ] {
            expect_shape(st, name, &shape)?;
        }
        // pre-softmax layer weights → softmax in f32 (the graph bakes it)
        let lw_raw = wt(st, "encoder.layer_weights")?;
        let max = lw_raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut exps = [0.0f32; 4];
        let mut sum = 0.0f32;
        for (i, v) in lw_raw.iter().enumerate() {
            exps[i] = (v - max).exp();
            sum += exps[i];
        }
        let layer_weights = [exps[0] / sum, exps[1] / sum, exps[2] / sum, exps[3] / sum];
        Ok(Self {
            tok_emb,
            vocab,
            emb_norm: wt(st, "encoder.backbone.embeddings.norm.weight")?,
            layers,
            final_norm: wt(st, "encoder.backbone.final_norm.weight")?,
            layer_weights,
            attn_u: wt(st, "encoder.attn_u.weight")?,
            attn_u_b: wt(st, "encoder.attn_u.bias")?,
            attn_v: wt(st, "encoder.attn_v.weight")?,
            attn_v_b: wt(st, "encoder.attn_v.bias")?,
            pool_proj: wt(st, "encoder.pool_proj.weight")?,
            pool_proj_b: wt(st, "encoder.pool_proj.bias")?,
            norm_w: wt(st, "encoder.norm.weight")?,
            norm_b: wt(st, "encoder.norm.bias")?,
            binary_head: wt(st, "encoder.binary_head.weight")?,
            binary_head_b: wt(st, "encoder.binary_head.bias")?,
            taxonomy_head: wt(st, "encoder.taxonomy_head.weight")?,
            taxonomy_head_b: wt(st, "encoder.taxonomy_head.bias")?,
        })
    }
}

/// State-step weights (f32 in every source).
#[derive(Debug, Clone)]
pub struct StateStepWeights {
    /// Per-head log time constants.
    pub log_tau_base: [f32; 4],
    pub base_scale_raw: f32,
    pub base_bias: f32,
    pub mdyn_scale: f32,
    pub film0_w: Vec<f32>, // [128, 28]
    pub film0_b: Vec<f32>,
    pub film2_w: Vec<f32>, // [512, 128]
    pub film2_b: Vec<f32>,
    pub film_norm_w: Vec<f32>,
    pub film_norm_b: Vec<f32>,
    pub ped0_w: Vec<f32>, // [96, 285]
    pub ped0_b: Vec<f32>,
    pub ped3_w: Vec<f32>, // [1, 96]
    pub ped3_b: Vec<f32>,
    pub tau_w: Vec<f32>, // [4, 285]
    pub tau_b: Vec<f32>,
    pub q_w: Vec<f32>, // [64, 285]
    pub q_b: Vec<f32>,
    pub k_w: Vec<f32>,
    pub k_b: Vec<f32>,
    pub v_w: Vec<f32>, // [52, 285]
    pub v_b: Vec<f32>,
    pub beta_w: Vec<f32>, // [52, 285]
    pub beta_b: Vec<f32>,
    pub write_w: Vec<f32>,
    pub write_b: Vec<f32>,
    pub out_gate_w: Vec<f32>,
    pub out_gate_b: Vec<f32>,
    pub reg_write_w: Vec<f32>, // [96, 285]
    pub reg_write_b: Vec<f32>,
    pub reg2_event_w: Vec<f32>,
    pub reg2_event_b: Vec<f32>,
    pub prior_w: Vec<f32>, // [4, 24, 24]
    pub fuse0_w: Vec<f32>, // [224, 533]
    pub fuse0_b: Vec<f32>,
    pub fuse1_w: Vec<f32>, // [224]
    pub fuse1_b: Vec<f32>,
    pub fuse4_w: Vec<f32>, // [128, 224]
    pub fuse4_b: Vec<f32>,
    pub fuse5_w: Vec<f32>,
    pub fuse5_b: Vec<f32>,
    pub event_refine_w: Vec<f32>, // [1, 128]
    pub event_refine_b: Vec<f32>,
    pub chain_gate_w: Vec<f32>,
    pub chain_gate_b: Vec<f32>,
    pub chain_delta_w: Vec<f32>,
    pub chain_delta_b: Vec<f32>,
    pub stage_w: Vec<f32>, // [8, 128]
    pub stage_b: Vec<f32>,
}

impl StateStepWeights {
    /// `log_tau_base` is the tensor holding the per-head time constants: the
    /// exporter folded it, so its name depends on the release and the source.
    pub fn load(st: &dyn WeightSource, log_tau_base: &str) -> Result<Self> {
        let g = |n: &str| wt(st, &format!("core.{n}"));
        let scalar = |n: &str| -> Result<f32> {
            match g(n)?[..] {
                [v] => Ok(v),
                ref v => anyhow::bail!("tensor core.{n} holds {} values, not 1", v.len()),
            }
        };
        let tau = wt(st, log_tau_base)?;
        for (name, shape) in [
            ("core.film.net.0.weight", vec![128usize, 28]),
            ("core.film.net.2.weight", vec![512, 128]),
            ("core.pre_event_delta.0.weight", vec![96, 285]),
            ("core.pre_event_delta.3.weight", vec![1, 96]),
            ("core.q_proj.weight", vec![64, 285]),
            ("core.k_proj.weight", vec![64, 285]),
            ("core.v_proj.weight", vec![52, 285]),
            ("core.beta_proj.weight", vec![52, 285]),
            ("core.write_proj.weight", vec![52, 285]),
            ("core.out_gate_proj.weight", vec![52, 285]),
            ("core.reg_write_gate.weight", vec![96, 285]),
            ("core.reg2_event_gate.weight", vec![96, 285]),
            ("core.tau_delta_proj.weight", vec![4, 285]),
            ("core.reg2_prior_weight", vec![4, 24, 24]),
            ("core.fuse.0.weight", vec![224, 533]),
            ("core.fuse.4.weight", vec![128, 224]),
            ("core.stage_head.weight", vec![8, 128]),
        ] {
            expect_shape(st, name, &shape)?;
        }
        Ok(Self {
            log_tau_base: tau
                .as_slice()
                .try_into()
                .with_context(|| format!("tensor {log_tau_base} must hold 4 values"))?,
            base_scale_raw: scalar("base_scale_raw")?,
            base_bias: scalar("base_bias")?,
            mdyn_scale: scalar("mdyn_scale")?,
            film0_w: g("film.net.0.weight")?,
            film0_b: g("film.net.0.bias")?,
            film2_w: g("film.net.2.weight")?,
            film2_b: g("film.net.2.bias")?,
            film_norm_w: g("film.norm.weight")?,
            film_norm_b: g("film.norm.bias")?,
            ped0_w: g("pre_event_delta.0.weight")?,
            ped0_b: g("pre_event_delta.0.bias")?,
            ped3_w: g("pre_event_delta.3.weight")?,
            ped3_b: g("pre_event_delta.3.bias")?,
            tau_w: g("tau_delta_proj.weight")?,
            tau_b: g("tau_delta_proj.bias")?,
            q_w: g("q_proj.weight")?,
            q_b: g("q_proj.bias")?,
            k_w: g("k_proj.weight")?,
            k_b: g("k_proj.bias")?,
            v_w: g("v_proj.weight")?,
            v_b: g("v_proj.bias")?,
            beta_w: g("beta_proj.weight")?,
            beta_b: g("beta_proj.bias")?,
            write_w: g("write_proj.weight")?,
            write_b: g("write_proj.bias")?,
            out_gate_w: g("out_gate_proj.weight")?,
            out_gate_b: g("out_gate_proj.bias")?,
            reg_write_w: g("reg_write_gate.weight")?,
            reg_write_b: g("reg_write_gate.bias")?,
            reg2_event_w: g("reg2_event_gate.weight")?,
            reg2_event_b: g("reg2_event_gate.bias")?,
            prior_w: g("reg2_prior_weight")?,
            fuse0_w: g("fuse.0.weight")?,
            fuse0_b: g("fuse.0.bias")?,
            fuse1_w: g("fuse.1.weight")?,
            fuse1_b: g("fuse.1.bias")?,
            fuse4_w: g("fuse.4.weight")?,
            fuse4_b: g("fuse.4.bias")?,
            fuse5_w: g("fuse.5.weight")?,
            fuse5_b: g("fuse.5.bias")?,
            event_refine_w: g("event_refine_head.weight")?,
            event_refine_b: g("event_refine_head.bias")?,
            chain_gate_w: g("chain_gate_head.weight")?,
            chain_gate_b: g("chain_gate_head.bias")?,
            chain_delta_w: g("chain_delta_head.weight")?,
            chain_delta_b: g("chain_delta_head.bias")?,
            stage_w: g("stage_head.weight")?,
            stage_b: g("stage_head.bias")?,
        })
    }
}

// ---------------------------------------------------------------------------
// encoder forward
// ---------------------------------------------------------------------------

/// One event's token ids + mask, bucket-fixed.
#[derive(Debug, Clone)]
pub struct EncoderInput {
    pub ids: Vec<i64>,
    pub mask: Vec<bool>,
}

impl EncoderInput {
    /// Pad/truncate `ids` to `bucket` (mask = first `ids.len()` true).
    /// Pad rows are masked out of attention keys and every pool, so the
    /// pad id's embedding never reaches an output.
    pub fn bucketed(ids: &[i64], bucket: usize) -> Self {
        let mut v = ids.to_vec();
        v.resize(bucket, 0);
        let mask = (0..bucket).map(|i| i < ids.len()).collect();
        Self { ids: v, mask }
    }
}

/// Validate a batch and return `(events, bucket length)`.
fn check_batch(inputs: &[EncoderInput], vocab: usize) -> Result<(usize, usize)> {
    let b = inputs.len();
    ensure!(b > 0, "empty batch");
    let s = inputs[0].ids.len();
    ensure!(s > 0, "empty sequence");
    for (i, inp) in inputs.iter().enumerate() {
        ensure!(
            inp.ids.len() == s && inp.mask.len() == s,
            "input {i} length != bucket {s}"
        );
        for &id in &inp.ids {
            ensure!(
                id >= 0 && (id as usize) < vocab,
                "input {i} id {id} out of vocab (0..{vocab})"
            );
        }
    }
    Ok((b, s))
}

/// Encoder output.
#[derive(Debug, Clone)]
pub struct EncoderOutput {
    /// [B, 256] — the final LayerNorm'd event embedding.
    pub event_emb: Vec<f32>,
    /// [B] — the binary head logit.
    pub base_logit: Vec<f32>,
    /// [B, 17] — taxonomy head logits (not an ONNX output; computed for
    /// completeness, unverified by G1). Empty for v3, which has no such head.
    pub taxonomy_logits: Vec<f32>,
}

/// Encoder scratch, reused across forwards (steady-state zero-alloc at a
/// fixed shape).
#[derive(Default)]
pub struct EncoderScratch {
    h: Vec<f32>,
    n: Vec<f32>,
    qkv: Vec<f32>,
    qr: Vec<f32>,
    kr: Vec<f32>,
    scores: Vec<f32>,
    ctx: Vec<f32>,
    proj: Vec<f32>,
    ff: Vec<f32>,
    act: Vec<f32>,
    qh: Vec<f32>,
    kh: Vec<f32>,
    vh: Vec<f32>,
    ch: Vec<f32>,
    hiddens: [Vec<f32>; 7],
    hf: Vec<f32>,
    rope_sin: Vec<f32>,
    rope_cos: Vec<f32>,
    mixed: Vec<f32>,
    pool_u: Vec<f32>,
    pool_v: Vec<f32>,
    cat: Vec<f32>,
    out: Vec<f32>,
    /// v3's buffers; unused by a v1 bundle.
    v3: EncoderV3Scratch,
    /// Debug tap: the LN'd embeddings (captured once per forward).
    pub debug_ln_emb: Vec<f32>,
    /// Debug tap: the block-0 qkv projection rows ([B*S, 768]).
    pub debug_qkv0: Vec<f32>,
    /// Debug tap: the block-0 roped Q (first 256 channels, [B*S, 256]).
    pub debug_qr0: Vec<f32>,
    /// Debug tap: the block-0 roped K (second 256 channels, [B*S, 256]).
    pub debug_kr0: Vec<f32>,
    /// Debug tap: block-0 Q BEFORE rotation (the raw copy).
    pub debug_qr_pre: Vec<f32>,
    /// Debug tap: the block-0 head-0 score row ([S, S] first row).
    pub debug_sc0: Vec<f32>,
}

impl EncoderScratch {
    /// Debug tap: the post-block-0 hidden state (row-major [B,S,256]).
    /// Observability for the parity lane; unarmed builds never call it.
    pub fn last_block0(&self) -> &[f32] {
        &self.hiddens[0]
    }

    /// Debug tap: the pooled mixed hidden ([B,S,256]).
    pub fn last_mixed(&self) -> &[f32] {
        &self.mixed
    }
}

impl EncoderWeights {
    /// rope tables [S][64]: angle = (pos as f32) · freq, halves duplicated —
    /// the graph's exact construction (Range → Cast f32 → Mul → Concat).
    fn rope_tables(&self, s: usize, sc: &mut EncoderScratch) {
        sc.rope_sin.clear();
        sc.rope_cos.clear();
        sc.rope_sin.reserve(s * 64);
        sc.rope_cos.reserve(s * 64);
        for pos in 0..s {
            let p = pos as f32;
            for rep in 0..2 {
                for f in ROT_FREQ.iter() {
                    let ang = p * *f;
                    sc.rope_sin.push(ang.sin());
                    sc.rope_cos.push(ang.cos());
                }
                let _ = rep;
            }
        }
    }

    /// Run the encoder over one batch (all inputs share one bucket length —
    /// the model's fixed-bucket posture).
    pub fn forward(
        &self,
        inputs: &[EncoderInput],
        sc: &mut EncoderScratch,
    ) -> Result<EncoderOutput> {
        let (b, s) = check_batch(inputs, self.vocab)?;
        self.rope_tables(s, sc);
        let rows = b * s;

        // embeddings + the bottom LN (this LN IS layer 0's attn norm; the
        // residual base for block 0 is the LN'd embedding itself)
        sc.h.clear();
        sc.h.reserve(rows * 256);
        for inp in inputs {
            for &id in &inp.ids {
                let off = id as usize * 256;
                sc.h.extend_from_slice(&self.tok_emb[off..off + 256]);
            }
        }
        layer_norm_into(&mut sc.h, rows, 256, &self.emb_norm, None);
        sc.debug_ln_emb.clear();
        sc.debug_ln_emb.extend_from_slice(&sc.h);

        for l in 0..7 {
            let lw = &self.layers[l];
            // pre-attention norm — block 0 re-uses the embedding LN
            sc.n.clear();
            sc.n.extend_from_slice(&sc.h);
            if l != 0 {
                layer_norm_into(&mut sc.n, rows, 256, &lw.attn_norm, None);
            }
            // qkv [rows, 768], layout [qkv(3)][head(4)][dim(64)]
            sc.qkv.resize(rows * 768, 0.0);
            matmul_w_into(&sc.n, rows, 256, &lw.wqkv, 768, &mut sc.qkv);
            if l == 0 {
                sc.debug_qkv0.clear();
                sc.debug_qkv0.extend_from_slice(&sc.qkv);
            }
            // rope on q (first 256 channels) and k (next 256) — the qkv
            // buffer is [row, 768], so the Q/K planes are STRIDED gathers
            // (a linear copy of the first rows*256 elements would take
            // full rows 0..21 — Q,K,V interleaved — and rotate garbage).
            sc.qr.resize(rows * 256, 0.0);
            sc.kr.resize(rows * 256, 0.0);
            for r in 0..rows {
                let src = r * 768;
                sc.qr[r * 256..(r + 1) * 256].copy_from_slice(&sc.qkv[src..src + 256]);
                sc.kr[r * 256..(r + 1) * 256].copy_from_slice(&sc.qkv[src + 256..src + 512]);
            }
            if l == 0 {
                sc.debug_qr_pre.clear();
                sc.debug_qr_pre.extend_from_slice(&sc.qr);
            }
            let (sin, cos) = (&sc.rope_sin, &sc.rope_cos);
            rotate_half_rows(&mut sc.qr, rows * N_HEADS, s, sin, cos);
            if l == 0 {
                sc.debug_qr0.clear();
                sc.debug_qr0.extend_from_slice(&sc.qr);
            }
            rotate_half_rows(&mut sc.kr, rows * N_HEADS, s, sin, cos);
            if l == 0 {
                sc.debug_kr0.clear();
                sc.debug_kr0.extend_from_slice(&sc.kr);
            }

            // per (batch, head): scores → additive mask → softmax → ctx
            sc.ctx.resize(rows * 256, 0.0);
            sc.qh.resize(s * 64, 0.0);
            sc.kh.resize(s * 64, 0.0);
            sc.vh.resize(s * 64, 0.0);
            sc.ch.resize(s * 64, 0.0);
            let windowed = !matches!(l, 0 | 3 | 6);
            for (bi, inp_row) in inputs.iter().enumerate() {
                let mask = &inp_row.mask;
                for head in 0..N_HEADS {
                    for p in 0..s {
                        let src = (bi * s + p) * 256 + head * 64;
                        sc.qh[p * 64..(p + 1) * 64].copy_from_slice(&sc.qr[src..src + 64]);
                        sc.kh[p * 64..(p + 1) * 64].copy_from_slice(&sc.kr[src..src + 64]);
                        // V lives in the [row, 768] qkv buffer at channel
                        // offset 512 — strided, never a linear plane.
                        let vsrc = (bi * s + p) * 768 + 512 + head * 64;
                        sc.vh[p * 64..(p + 1) * 64].copy_from_slice(&sc.qkv[vsrc..vsrc + 64]);
                    }
                    sc.scores.resize(s * s, 0.0);
                    // scores = qh @ khᵀ — kh is [s,64] row-major, so the
                    // transposing call shape (w-style) is the correct one
                    // (the plain call would read kh as [64,s] and scatter).
                    matmul_w_into(&sc.qh, s, 64, &sc.kh, s, &mut sc.scores);
                    if l == 0 && bi == 0 && head == 0 {
                        sc.debug_sc0.clear();
                        sc.debug_sc0.extend_from_slice(&sc.scores);
                    }
                    for v in sc.scores.iter_mut() {
                        *v *= ATTN_SCALE;
                    }
                    for (qi, row) in sc.scores.chunks_mut(s).enumerate() {
                        for (kj, cell) in row.iter_mut().enumerate() {
                            let open =
                                mask[kj] && (!windowed || (qi as i64 - kj as i64).abs() <= WINDOW);
                            if !open {
                                *cell += MASK_ADD;
                            }
                        }
                    }
                    softmax_rows(&mut sc.scores, s, s);
                    matmul_into(&sc.scores, s, s, &sc.vh, 64, &mut sc.ch);
                    for p in 0..s {
                        let dst = (bi * s + p) * 256 + head * 64;
                        sc.ctx[dst..dst + 64].copy_from_slice(&sc.ch[p * 64..(p + 1) * 64]);
                    }
                }
            }
            // Wo + residual
            sc.proj.resize(rows * 256, 0.0);
            matmul_w_into(&sc.ctx, rows, 256, &lw.wo, 256, &mut sc.proj);
            for (hv, pv) in sc.h.iter_mut().zip(sc.proj.iter()) {
                *hv += pv;
            }
            // MLP: gate-first GELU-erf
            sc.n.copy_from_slice(&sc.h);
            layer_norm_into(&mut sc.n, rows, 256, &lw.mlp_norm, None);
            sc.ff.resize(rows * 768, 0.0);
            matmul_w_into(&sc.n, rows, 256, &lw.wi, 768, &mut sc.ff);
            sc.act.resize(rows * 384, 0.0);
            for r in 0..rows {
                let ff = &sc.ff[r * 768..(r + 1) * 768];
                let act = &mut sc.act[r * 384..(r + 1) * 384];
                for j in 0..384 {
                    act[j] = gelu_erf(ff[j]) * ff[384 + j];
                }
            }
            sc.proj.resize(rows * 256, 0.0);
            matmul_w_into(&sc.act, rows, 384, &lw.wo2, 256, &mut sc.proj);
            for (hv, pv) in sc.h.iter_mut().zip(sc.proj.iter()) {
                *hv += pv;
            }
            sc.hiddens[l].clear();
            sc.hiddens[l].extend_from_slice(&sc.h);
        }

        // weighted layer sum: taps = blocks {3,4,5} + final_norm(block6)
        sc.hf.clear();
        sc.hf.extend_from_slice(&sc.h);
        layer_norm_into(&mut sc.hf, rows, 256, &self.final_norm, None);
        sc.mixed.resize(rows * 256, 0.0);
        let lw = &self.layer_weights;
        for r in 0..rows {
            for j in 0..256 {
                let off = r * 256 + j;
                sc.mixed[off] = lw[0] * sc.hiddens[3][off]
                    + lw[1] * sc.hiddens[4][off]
                    + lw[2] * sc.hiddens[5][off]
                    + lw[3] * sc.hf[off];
            }
        }

        // pools per batch row
        let mut mean = vec![0.0f32; b * 256];
        let mut pooled_max = vec![0.0f32; b * 256];
        let mut attn_p = vec![0.0f32; b * 256];
        for bi in 0..b {
            let mask = &inputs[bi].mask;
            let mut cnt = 0.0f32;
            for &m in mask.iter() {
                if m {
                    cnt += 1.0;
                }
            }
            let denom = cnt.max(MEAN_EPS);
            let any = cnt > 0.0;
            for j in 0..256 {
                let mut acc = 0.0f32;
                let mut mx = f32::NEG_INFINITY;
                for (p, m) in mask.iter().enumerate() {
                    let val = sc.mixed[(bi * s + p) * 256 + j];
                    if *m {
                        acc += val;
                        mx = mx.max(val);
                    }
                }
                mean[bi * 256 + j] = acc / denom;
                pooled_max[bi * 256 + j] = if any { mx } else { NEG_SCORE };
            }
            // attention pool: tanh(mixed·uᵀ + b_u)·vᵀ + b_v, pad → −10000
            sc.pool_u.resize(s * POOL_HEADS, 0.0);
            matmul_w_into(
                &sc.mixed[bi * s * 256..(bi + 1) * s * 256],
                s,
                256,
                &self.attn_u,
                POOL_HEADS,
                &mut sc.pool_u,
            );
            for (i, v) in sc.pool_u.iter_mut().enumerate() {
                *v = (*v + self.attn_u_b[i % POOL_HEADS]).tanh();
            }
            sc.pool_v.resize(s, 0.0);
            matmul_w_into(&sc.pool_u, s, POOL_HEADS, &self.attn_v, 1, &mut sc.pool_v);
            for (p, v) in sc.pool_v.iter_mut().enumerate() {
                *v += self.attn_v_b[0];
                if !mask[p] {
                    *v = NEG_SCORE;
                }
            }
            softmax_rows(&mut sc.pool_v, 1, s);
            for j in 0..256 {
                let mut acc = 0.0f32;
                for p in 0..s {
                    acc += sc.pool_v[p] * sc.mixed[(bi * s + p) * 256 + j];
                }
                attn_p[bi * 256 + j] = acc;
            }
        }
        sc.cat.clear();
        for bi in 0..b {
            sc.cat.extend_from_slice(&mean[bi * 256..(bi + 1) * 256]);
            sc.cat
                .extend_from_slice(&pooled_max[bi * 256..(bi + 1) * 256]);
            sc.cat.extend_from_slice(&attn_p[bi * 256..(bi + 1) * 256]);
        }
        sc.out.resize(b * 256, 0.0);
        matmul_w_into(&sc.cat, b, 768, &self.pool_proj, 256, &mut sc.out);
        for (i, v) in sc.out.iter_mut().enumerate() {
            *v = gelu_erf(*v + self.pool_proj_b[i % 256]) + mean[i];
        }
        layer_norm_into(&mut sc.out, b, 256, &self.norm_w, Some(&self.norm_b));
        let event_emb = sc.out.clone();
        let mut head = vec![0.0f32; b];
        matmul_w_into(&event_emb, b, 256, &self.binary_head, 1, &mut head);
        for v in head.iter_mut() {
            *v += self.binary_head_b[0];
        }
        let mut tax = vec![0.0f32; b * 17];
        matmul_w_into(&event_emb, b, 256, &self.taxonomy_head, 17, &mut tax);
        for (i, v) in tax.iter_mut().enumerate() {
            *v += self.taxonomy_head_b[i % 17];
        }
        Ok(EncoderOutput {
            event_emb,
            base_logit: head,
            taxonomy_logits: tax,
        })
    }
}

// ---------------------------------------------------------------------------
// state step forward
// ---------------------------------------------------------------------------

/// One step's inputs (a batch of B entities stepped in parallel).
#[derive(Debug, Clone)]
pub struct StateStepInput {
    /// [B, 256] event embeddings.
    pub u_t: Vec<f32>,
    /// [B, 28] context features.
    pub f_t: Vec<f32>,
    /// [B] elapsed seconds (clamped [0, 2.592e6] in-graph).
    pub dt_t: Vec<f32>,
    /// [B, 4, 256] previous state.
    pub state_prev: Vec<f32>,
    /// [B] base-z scalar per entity.
    pub z_base_t: Vec<f32>,
}

/// One step's outputs.
#[derive(Debug, Clone)]
pub struct StateStepOutput {
    pub event_logit: Vec<f32>,   // [B]
    pub entity_logit: Vec<f32>,  // [B]
    pub stage_logits: Vec<f32>,  // [B, 8]
    pub surprise_norm: Vec<f32>, // [B, 4]
    pub next_state: Vec<f32>,    // [B, 4, 256]
}

/// State-step scratch.
#[derive(Default)]
pub struct StateStepScratch {
    x: Vec<f32>,
    proj: Vec<f32>,
    mem_new: Vec<f32>,
    aux_new: Vec<f32>,
    fused: Vec<f32>,
    h: Vec<f32>,
    att: Vec<f32>,
    /// Debug taps (the parity lane reads them; never a serving path).
    pub debug_x: Vec<f32>,
    pub debug_mem_new: Vec<f32>,
    pub debug_aux_new: Vec<f32>,
    pub debug_beta: Vec<f32>,
    pub debug_wgate: Vec<f32>,
    pub debug_read: Vec<f32>,
    pub debug_att: Vec<f32>,
    pub debug_d: Vec<f32>,
}

impl StateStepWeights {
    /// Step every entity one tick.
    ///
    /// Recipe (graph-verified): FiLM-condition u_t (gelu 28→128→512,
    /// tanh(gate)+1 gate, shift add, LN) → x = [c, f_t, z] (285) →
    /// survival σ(scale·z + bias + 5·tanh(Δ/3)) → keep = 1−σ → decay
    /// d = exp(−clip(ln2·exp(−(τ + 1.2·tanh Δτ))·dt)) → q/k (L2-normed
    /// 16-dim per head) + v (tanh, L2-normed 13-dim) over the decayed
    /// 16×13 memory: surprise = 1−cos(vn, att_n) gated by ‖att‖>1e-4 →
    /// write β·S·M (S=[1.8,1.8,1.8,1], M=[1,1,1,keep]),
    /// gate = relu(1−|1−βSM|), we = min(w·M, gate),
    /// mem ← mem·d − k⊗(βSM·att) + k⊗(we·tanh v) → read σ(out)·(qn·mem)
    /// → aux max-merges (rw·M; re·M·max_j(σ(prior)·auxd0)) → fuse LN-MLP
    /// over [x | mdyn_scale·read | aux | surprise] → heads.
    pub fn step(
        &self,
        input: &StateStepInput,
        sc: &mut StateStepScratch,
    ) -> Result<StateStepOutput> {
        ensure!(input.u_t.len().is_multiple_of(256), "u_t must be [B,256]");
        let b = input.u_t.len() / 256;
        ensure!(b > 0, "empty batch");
        ensure!(input.f_t.len() == b * 28, "f_t must be [B,28]");
        ensure!(input.dt_t.len() == b, "dt_t must be [B]");
        ensure!(
            input.state_prev.len() == b * N_HEADS * STATE_PER_HEAD,
            "state_prev must be [B,4,256]"
        );
        ensure!(input.z_base_t.len() == b, "z_base_t must be [B]");

        // FiLM conditioning
        sc.proj.resize(b * 128, 0.0);
        matmul_w_into(&input.f_t, b, 28, &self.film0_w, 128, &mut sc.proj);
        for (i, v) in sc.proj.iter_mut().enumerate() {
            *v = gelu_erf(*v + self.film0_b[i % 128]);
        }
        let mut g2 = vec![0.0f32; b * 512];
        matmul_w_into(&sc.proj, b, 128, &self.film2_w, 512, &mut g2);
        for (i, v) in g2.iter_mut().enumerate() {
            *v += self.film2_b[i % 512];
        }
        sc.x.resize(b * 285, 0.0);
        for r in 0..b {
            let row = &mut sc.x[r * 285..(r + 1) * 285];
            let g2 = &g2[r * 512..(r + 1) * 512];
            for j in 0..256 {
                let uc = input.u_t[r * 256 + j] * (g2[j].tanh() + 1.0);
                row[j] = uc + g2[256 + j];
            }
            layer_norm_row(&mut row[..256], &self.film_norm_w, Some(&self.film_norm_b));
            row[256..284].copy_from_slice(&input.f_t[r * 28..(r + 1) * 28]);
            row[284] = input.z_base_t[r];
        }
        let x = &sc.x;

        // base gate + refine path logit
        let scale = softplus(self.base_scale_raw).clamp(BASE_SCALE_MIN, BASE_SCALE_MAX);
        sc.proj.resize(b * 96, 0.0);
        matmul_w_into(x, b, 285, &self.ped0_w, 96, &mut sc.proj);
        for (i, v) in sc.proj.iter_mut().enumerate() {
            *v = gelu_erf(*v + self.ped0_b[i % 96]);
        }
        let mut p2 = vec![0.0f32; b];
        matmul_w_into(&sc.proj, b, 96, &self.ped3_w, 1, &mut p2);
        let mut s_logit = vec![0.0f32; b];
        for r in 0..b {
            let delta = ((p2[r] + self.ped3_b[0]) / DELTA_DIV).tanh() * DELTA_SCALE;
            s_logit[r] = scale * input.z_base_t[r] + self.base_bias + delta;
        }
        let mut keep = vec![0.0f32; b];
        for (i, v) in keep.iter_mut().enumerate() {
            *v = 1.0 - sigmoid(s_logit[i]);
        }

        // decay clocks
        let mut tau = vec![0.0f32; b * 4];
        matmul_w_into(x, b, 285, &self.tau_w, 4, &mut tau);
        let mut dmat = vec![0.0f32; b * 4];
        for r in 0..b {
            let dtc = input.dt_t[r].clamp(0.0, DT_MAX);
            for hs in 0..N_HEADS {
                let tdel = (tau[r * 4 + hs] + self.tau_b[hs]).tanh() * TAU_DELTA_SCALE;
                let lam = (-(self.log_tau_base[hs] + tdel)).exp() * LN2;
                dmat[r * 4 + hs] = (-(lam * dtc).clamp(0.0, LAMDT_MAX)).exp();
            }
        }

        // scatter-built M ([1,1,1,keep]); S is [1.8,1.8,1.8,1]
        let mut mmat = vec![1.0f32; b * 4];
        for r in 0..b {
            mmat[r * 4 + 3] = keep[r];
        }

        // q/k/v
        let mut qm = vec![0.0f32; b * 64];
        matmul_w_into(x, b, 285, &self.q_w, 64, &mut qm);
        for (i, v) in qm.iter_mut().enumerate() {
            *v += self.q_b[i % 64];
        }
        l2_norm_rows(&mut qm, b * N_HEADS, MEM_ROWS, NORM_EPS);
        let mut km = vec![0.0f32; b * 64];
        matmul_w_into(x, b, 285, &self.k_w, 64, &mut km);
        for (i, v) in km.iter_mut().enumerate() {
            *v += self.k_b[i % 64];
        }
        l2_norm_rows(&mut km, b * N_HEADS, MEM_ROWS, NORM_EPS);
        let mut vm = vec![0.0f32; b * 52];
        matmul_w_into(x, b, 285, &self.v_w, 52, &mut vm);
        for (i, v) in vm.iter_mut().enumerate() {
            *v = (*v + self.v_b[i % 52]).tanh();
        }
        // the surprise cos reads the L2-normed copy; the memory WRITE term
        // reads the UN-normed tanh (the graph's Tanh_2 vs Div_3 split).
        let tv = vm.clone();
        l2_norm_rows(&mut vm, b * N_HEADS, MEM_COLS, NORM_EPS);

        // attention of k against the decayed memory: att[b,h,j] (13-wide)
        sc.att.resize(b * 4 * MEM_COLS, 0.0);
        for r in 0..b {
            for hs in 0..N_HEADS {
                for j in 0..MEM_COLS {
                    let mut dot = 0.0f32;
                    for i in 0..MEM_ROWS {
                        let mem = input.state_prev[r * 1024 + hs * 256 + i * MEM_COLS + j];
                        dot += km[r * 64 + hs * MEM_ROWS + i] * mem * dmat[r * 4 + hs];
                    }
                    sc.att[(r * 4 + hs) * MEM_COLS + j] = dot;
                }
            }
        }
        sc.debug_att.clear();
        sc.debug_att.extend_from_slice(&sc.att);
        // surprise: 1 − cos(vn, att_n), gated by ‖att‖ > 1e-4
        let mut surprise = vec![0.0f32; b * 4];
        for r in 0..b {
            for hs in 0..N_HEADS {
                let att = &sc.att[(r * 4 + hs) * MEM_COLS..(r * 4 + hs + 1) * MEM_COLS];
                let mut sq = 0.0f32;
                for &a in att.iter() {
                    sq += a * a;
                }
                let norm = sq.sqrt();
                let has = if norm > ATT_HAS_EPS { 1.0f32 } else { 0.0 };
                let inv = 1.0 / norm.max(NORM_EPS);
                let mut cos = 0.0f32;
                for j in 0..MEM_COLS {
                    cos += vm[r * 52 + hs * MEM_COLS + j] * att[j] * inv;
                }
                surprise[r * 4 + hs] = has * (1.0 - cos);
            }
        }

        // write machinery
        sc.debug_x.clear();
        sc.debug_x.extend_from_slice(x);
        sc.debug_d.clear();
        sc.debug_d.extend_from_slice(&dmat);
        let mut beta = vec![0.0f32; b * 52];
        matmul_w_into(x, b, 285, &self.beta_w, 52, &mut beta);
        for (i, v) in beta.iter_mut().enumerate() {
            *v = sigmoid(*v + self.beta_b[i % 52]);
        }
        sc.debug_beta.clear();
        sc.debug_beta.extend_from_slice(&beta);
        let mut wgate = vec![0.0f32; b * 52];
        matmul_w_into(x, b, 285, &self.write_w, 52, &mut wgate);
        for (i, v) in wgate.iter_mut().enumerate() {
            *v = relu_shift(*v + self.write_b[i % 52]);
        }
        sc.debug_wgate.clear();
        sc.debug_wgate.extend_from_slice(&wgate);
        sc.mem_new.resize(b * 4 * MEM_PER_HEAD, 0.0);
        sc.debug_mem_new.clear();
        for r in 0..b {
            for hs in 0..N_HEADS {
                let m_sc = mmat[r * 4 + hs];
                let s_sc = if hs == 3 { 1.0 } else { S_FILL };
                let att = &sc.att[(r * 4 + hs) * MEM_COLS..(r * 4 + hs + 1) * MEM_COLS];
                for i in 0..MEM_ROWS {
                    let k_n = km[r * 64 + hs * MEM_ROWS + i];
                    for j in 0..MEM_COLS {
                        let memd = input.state_prev[r * 1024 + hs * 256 + i * MEM_COLS + j]
                            * dmat[r * 4 + hs];
                        let beta_sm = beta[r * 52 + hs * MEM_COLS + j] * s_sc * m_sc;
                        let gate = (1.0 - (1.0 - beta_sm).abs()).max(0.0);
                        let we = (wgate[r * 52 + hs * MEM_COLS + j] * m_sc).min(gate);
                        let tv = tv[r * 52 + hs * MEM_COLS + j];
                        sc.mem_new[r * 832 + hs * MEM_PER_HEAD + i * MEM_COLS + j] =
                            memd - k_n * (beta_sm * att[j]) + k_n * (we * tv);
                    }
                }
            }
        }

        sc.debug_mem_new.extend_from_slice(&sc.mem_new);
        // read: σ(out)·(qn · mem_new)
        let mut ogate = vec![0.0f32; b * 52];
        matmul_w_into(x, b, 285, &self.out_gate_w, 52, &mut ogate);
        for (i, v) in ogate.iter_mut().enumerate() {
            *v = sigmoid(*v + self.out_gate_b[i % 52]);
        }
        let mut read = vec![0.0f32; b * 52];
        for r in 0..b {
            for hs in 0..N_HEADS {
                for j in 0..MEM_COLS {
                    let mut dot = 0.0f32;
                    for i in 0..MEM_ROWS {
                        dot += qm[r * 64 + hs * MEM_ROWS + i]
                            * sc.mem_new[r * 832 + hs * MEM_PER_HEAD + i * MEM_COLS + j];
                    }
                    read[r * 52 + hs * MEM_COLS + j] = ogate[r * 52 + hs * MEM_COLS + j] * dot;
                }
            }
        }
        sc.debug_read.clear();
        sc.debug_read.extend_from_slice(&read);

        // aux: two 24-wide buffers per head, max-merged against gated writes
        sc.aux_new.resize(b * 4 * AUX_PER_HEAD, 0.0);
        let mut rw = vec![0.0f32; b * 96];
        matmul_w_into(x, b, 285, &self.reg_write_w, 96, &mut rw);
        for (i, v) in rw.iter_mut().enumerate() {
            *v = relu_shift(*v + self.reg_write_b[i % 96]);
        }
        let mut re = vec![0.0f32; b * 96];
        matmul_w_into(x, b, 285, &self.reg2_event_w, 96, &mut re);
        for (i, v) in re.iter_mut().enumerate() {
            *v = relu_shift(*v + self.reg2_event_b[i % 96]);
        }
        for r in 0..b {
            for hs in 0..N_HEADS {
                let aux_off = r * 1024 + hs * 256 + MEM_PER_HEAD;
                let d = dmat[r * 4 + hs];
                let m_sc = mmat[r * 4 + hs];
                for j in 0..24 {
                    let decayed = input.state_prev[aux_off + j] * d;
                    let w0 = rw[r * 96 + hs * 24 + j] * m_sc;
                    sc.aux_new[r * 192 + hs * 48 + j] = decayed.max(w0);
                }
                for k_col in 0..24 {
                    let decayed = input.state_prev[aux_off + 24 + k_col] * d;
                    let mut prop = f32::NEG_INFINITY;
                    for j in 0..24 {
                        let pv = sigmoid(self.prior_w[hs * 576 + j * 24 + k_col])
                            * input.state_prev[aux_off + j]
                            * d;
                        prop = prop.max(pv);
                    }
                    let w1 = re[r * 96 + hs * 24 + k_col] * m_sc * prop;
                    sc.aux_new[r * 192 + hs * 48 + 24 + k_col] = decayed.max(w1);
                }
            }
        }

        sc.debug_aux_new.clear();
        sc.debug_aux_new.extend_from_slice(&sc.aux_new);
        // fuse: LN→GEMM→LN→GELU over [x | mdyn·read | aux | surprise] (533)
        sc.fused.resize(b * 533, 0.0);
        for r in 0..b {
            let row = &mut sc.fused[r * 533..(r + 1) * 533];
            row[..285].copy_from_slice(&sc.x[r * 285..(r + 1) * 285]);
            for j in 0..52 {
                row[285 + j] = self.mdyn_scale * read[r * 52 + j];
            }
            row[337..529].copy_from_slice(&sc.aux_new[r * 192..(r + 1) * 192]);
            row[529..533].copy_from_slice(&surprise[r * 4..(r + 1) * 4]);
        }
        let mut z = vec![0.0f32; b * 224];
        matmul_w_into(&sc.fused, b, 533, &self.fuse0_w, 224, &mut z);
        for (i, v) in z.iter_mut().enumerate() {
            *v += self.fuse0_b[i % 224];
        }
        layer_norm_into(&mut z, b, 224, &self.fuse1_w, Some(&self.fuse1_b));
        for v in z.iter_mut() {
            *v = gelu_erf(*v);
        }
        sc.h.resize(b * 128, 0.0);
        matmul_w_into(&z, b, 224, &self.fuse4_w, 128, &mut sc.h);
        for (i, v) in sc.h.iter_mut().enumerate() {
            *v += self.fuse4_b[i % 128];
        }
        layer_norm_into(&mut sc.h, b, 128, &self.fuse5_w, Some(&self.fuse5_b));
        for v in sc.h.iter_mut() {
            *v = gelu_erf(*v);
        }
        let mut head1 = vec![0.0f32; b];
        matmul_w_into(&sc.h, b, 128, &self.event_refine_w, 1, &mut head1);
        let mut cg = vec![0.0f32; b];
        matmul_w_into(&sc.h, b, 128, &self.chain_gate_w, 1, &mut cg);
        let mut cd = vec![0.0f32; b];
        matmul_w_into(&sc.h, b, 128, &self.chain_delta_w, 1, &mut cd);
        let mut stage = vec![0.0f32; b * N_STAGES];
        matmul_w_into(&sc.h, b, 128, &self.stage_w, N_STAGES, &mut stage);
        for (i, v) in stage.iter_mut().enumerate() {
            *v += self.stage_b[i % N_STAGES];
        }
        let mut event_logit = vec![0.0f32; b];
        let mut entity_logit = vec![0.0f32; b];
        for r in 0..b {
            event_logit[r] = s_logit[r] + (head1[r] + self.event_refine_b[0]) * EVENT_REFINE_SCALE;
            let g = sigmoid(cg[r] + self.chain_gate_b[0]) * CHAIN_GATE_SCALE;
            let dlt = sigmoid(cd[r] + self.chain_delta_b[0]);
            entity_logit[r] = s_logit[r] + g * dlt;
        }
        let mut next_state = vec![0.0f32; b * N_HEADS * STATE_PER_HEAD];
        // per-head interleave: each head-row = [208 mem | 48 aux] (the
        // numpy mirror's concatenate(mem(B,4,208), aux(B,4,48), axis=-1))
        for r in 0..b {
            for hs in 0..N_HEADS {
                let dst = r * 1024 + hs * 256;
                next_state[dst..dst + 208]
                    .copy_from_slice(&sc.mem_new[r * 832 + hs * 208..r * 832 + (hs + 1) * 208]);
                next_state[dst + 208..dst + 256]
                    .copy_from_slice(&sc.aux_new[r * 192 + hs * 48..r * 192 + (hs + 1) * 48]);
            }
        }
        Ok(StateStepOutput {
            event_logit,
            entity_logit,
            stage_logits: stage,
            surprise_norm: surprise,
            next_state,
        })
    }
}

// ---------------------------------------------------------------------------
// tokenizer glue + model facade
// ---------------------------------------------------------------------------

/// The bundle tokenizer (HF `tokenizer.json` — GPT-2 BPE + NFC +
/// TemplateProcessing [CLS]…[SEP]), loaded via the `tokenizers` crate
/// (the vendor's own dep choice; already in the workspace tree via the
/// clef lane).
pub struct AldersonTokenizer {
    inner: tokenizers::Tokenizer,
}

impl AldersonTokenizer {
    pub fn from_file(path: &std::path::Path) -> Result<Self> {
        let inner = tokenizers::Tokenizer::from_file(path)
            .map_err(|e| anyhow::anyhow!("loading {}: {e}", path.display()))?;
        Ok(Self { inner })
    }

    /// Encode one text into a fixed bucket: the tokenizer's own template
    /// processing applies, the sequence truncates to the bucket, the tail
    /// pads under mask=false. (OUR serving glue — the vendor's padding
    /// convention is not in the bundle; G1/G2 never exercise this path.)
    pub fn encode_bucket(&self, text: &str, bucket: usize) -> Result<EncoderInput> {
        let enc = self
            .inner
            .encode(text, true)
            .map_err(|e| anyhow::anyhow!("encode: {e}"))?;
        let ids: Vec<i64> = enc
            .get_ids()
            .iter()
            .take(bucket)
            .map(|&i| i as i64)
            .collect();
        Ok(EncoderInput::bucketed(&ids, bucket))
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }
}

/// The bundle's encoder: one network per release.
pub enum AldersonEncoder {
    V1(Box<EncoderWeights>),
    V3(Box<EncoderV3Weights>),
}

impl AldersonEncoder {
    /// Run one batch (all inputs share one bucket length).
    pub fn forward(
        &self,
        inputs: &[EncoderInput],
        sc: &mut EncoderScratch,
    ) -> Result<EncoderOutput> {
        match self {
            Self::V1(w) => w.forward(inputs, sc),
            Self::V3(w) => w.forward(inputs, &mut sc.v3),
        }
    }
}

/// The whole bundle: config + encoder + state step + tokenizer.
pub struct AldersonModel {
    pub config: AldersonConfig,
    pub encoder: AldersonEncoder,
    pub state: StateStepWeights,
    pub tokenizer: Option<AldersonTokenizer>,
}

impl AldersonModel {
    /// Load a bundle directory. The manifest selects the release and its sha
    /// pins are verified against the on-disk files before any weight is read.
    ///
    /// v1 reads the safetensors sibling (its f16 values are the graph's). v3
    /// reads the two pinned `.onnx` files, because v3's safetensors is rounded
    /// to f16 and does not reproduce the graph ([`onnx_weights`]).
    pub fn load_bundle(dir: &std::path::Path) -> Result<Self> {
        let config = AldersonConfig::from_bundle(dir)?;
        let (encoder, state) = match config.release {
            Release::V1 => {
                let st_path = dir.join("alderson-v1.safetensors");
                let st = StFile::open(&st_path)
                    .with_context(|| format!("opening {}", st_path.display()))?;
                (
                    AldersonEncoder::V1(Box::new(EncoderWeights::load(&st)?)),
                    StateStepWeights::load(&st, "core.log_tau_base")?,
                )
            }
            Release::V3 => {
                let open = |file: &str, pin: &str| {
                    OnnxWeights::open_pinned(&graph_dir(dir).join(file), pin)
                };
                let encoder = open("encoder.onnx", &config.encoder_sha)?;
                let state = open("state_step.onnx", &config.state_sha)?;
                (
                    AldersonEncoder::V3(Box::new(EncoderV3Weights::load(&encoder)?)),
                    StateStepWeights::load(&state, "onnx::Add_578")?,
                )
            }
        };
        let tk_path = graph_dir(dir).join("tokenizer.json");
        let tokenizer = if tk_path.exists() {
            Some(AldersonTokenizer::from_file(&tk_path)?)
        } else {
            None
        };
        Ok(Self {
            config,
            encoder,
            state,
            tokenizer,
        })
    }

    /// Convenience: encode texts into one bucket and run the encoder.
    pub fn encode_events(
        &self,
        texts: &[&str],
        bucket: usize,
        sc: &mut EncoderScratch,
    ) -> Result<EncoderOutput> {
        let tk = self
            .tokenizer
            .as_ref()
            .context("bundle carries no tokenizer.json")?;
        let inputs = texts
            .iter()
            .map(|t| tk.encode_bucket(t, bucket))
            .collect::<Result<Vec<_>>>()?;
        self.encoder.forward(&inputs, sc)
    }
}
