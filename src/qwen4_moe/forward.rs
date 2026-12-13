//! Qwen4-35B-A3B CPU-reference decode forward (Issue 1305 T2) — the oracle
//! lane the EXL3 serving work pins against.
//!
//! Transcription authority: HuggingFace `transformers`
//! `models/qwen4_moe/modeling_qwen4_moe.py` (Apache-2.0, fetched 2026-12-10),
//! cross-checked against the pack author's serving engine (exllamav3
//! `architecture/qwen4_exp.py` + `modules/`), whose architecture note pins the
//! same shape: Qwen3.5-MoE lineage with QSA sparse full-attention layers, a
//! **sigmoid**-gated GDN output norm, low-rank gated-residual hyper-connections
//! IN PLACE of input/post layernorms (4 fp32 streams), and NO final model norm
//! — the combine-less `hyper_connection_mixer` collapses the streams before
//! the head.
//!
//! Per decode step (HF `Qwen4MoeTextModel.forward`, batch 1, text-only):
//!
//! ```text
//! streams = embed[token] repeated hc_count times      # [hc × hidden]
//! for each layer:
//!     [PLE layer only] streams += ple(streams, token)  # qwen4_moe::ple
//!     (mixed, post) = attn_hc.mix(streams)             # gated residual
//!     y = GDN layer (qwen4 flavor) | QSA layer         # qwen4_moe::qsa
//!     streams += y ⊗ post                              # against the RAW stack
//!     (mixed, post) = mlp_hc.mix(streams)
//!     y = MoE (256 routed / 8 kept, norm_topk_prob, + shared)
//!     streams += y ⊗ post
//! final = hyper_connection_mixer.mix(streams)          # combine-less
//! logits = lm_head · final
//! ```
//!
//! Substrate reuse: the GDN body composes the deltanet lane's PUBLIC kernels
//! (`causal_conv1d_update`, `gated_deltanet_step_par_inplace`) and the shared
//! math (`rmsnorm_with_gamma_eps`, `fast_sigmoid`); the QSA and PLE lanes live
//! beside this file. Two family-scoped deltas vs the qwen35 substrate body,
//! each pinned at its source:
//!
//! 1. **Output gate = sigmoid** (`config.output_gate_type = "sigmoid"` → HF
//!    `ACT2FN["sigmoid"]`; the qwen35 substrate hard-codes silu). The gated
//!    norm's gamma stays PLAIN (HF `Qwen4MoeTextRMSNormGated` multiplies the
//!    raw weight; only `Qwen4MoeTextRMSNorm` is 1-centered).
//! 2. **Head expansion = repeat-interleave** (`v_head j ↔ k_head j / repeat`,
//!    HF `repeat_interleave`, confirmed in the pack author's CUDA kernel —
//!    `gdn.cu:553 k_head = head / group`). The substrate's
//!    `expand_l2_normalized_heads_into` is tiled (`j % n_k_heads`) — that law
//!    is llama.cpp/qwen3.5-GGUF's (Issue 594, measured on the real Bonsai
//!    checkpoint), NOT a universal convention; qwen4 follows its own HF
//!    reference. This module carries a local interleave variant and the
//!    substrate fn is untouched.
//!
//! The QK l2norm carries HF's explicit eps (`x · rsqrt(Σx² + 1e-6)`, the
//! FLA-aligned form), unlike the substrate's eps-free body — the same 1-ulp
//! class at normal magnitudes, pinned here because T3 parity reads HF.
//!
//! Scope (the T2 reference lane): batch 1, one token per call, positions
//! sequential from 0; f32 weights (the EXL3/BF16 dequant is the loader's
//! concern — `A_log` arrives under the substrate's Issue-594 convention:
//! [`Qwen4GdnLayer::a_log`] HOLDS `−exp(A_log_raw)`, applied once at load, so
//! the recurrence consumes it without a second `−exp`). Prefill and the GPU
//! arms are later legs.
//!
//! Determinism (Issue-940 law): every reduction folds sequentially in
//! ascending index order (softmax, gate sums, the MoE expert accumulation in
//! ascending expert order — HF's per-expert `index_add_` loop order; both
//! down-projections are full matvecs scaled then added, never folded early);
//! both top-k sites break ties to the lowest index. Steps allocate nothing
//! after construction.

use crate::qwen4_moe::Qwen4LayerKind;
use crate::qwen4_moe::Qwen4TextConfig;
use crate::qwen4_moe::ngram::NgramTable;
use crate::qwen4_moe::pack::vendor_from_group;
use crate::qwen4_moe::ple::{PleConvState, PleScratch, PleWeights, forward_ple_step};
use crate::qwen4_moe::qsa::{QsaLayerWeights, QsaScratch, QsaState, forward_qsa_step};
use crate::qwen4_moe::vendor::{
    VendorBundle, VendorLinear, VendorMoEExpert, vendor_conv1d_fused_into,
    vendor_moe_token_reduce_into, vendor_numerics_armed, vendor_site_forward_into,
};
use crate::qwen4_moe::vendor_gdn::{
    vendor_ba_gate_into, vendor_gated_rmsnorm_into, vendor_scan_128_step_into,
};
use crate::qwen4_moe::vendor_hc::vendor_hc_mix_into;
use crate::qwen4_moe::vendor_mlp::{
    vendor_router_scores_into, vendor_router_topk_into, vendor_silu_mul_into,
};
use crate::rope::RopeFreqTable;
use crate::simd::fast_sigmoid;
use crate::types::rmsnorm_with_gamma_eps;

// ---------------------------------------------------------------------------
// Shared math
// ---------------------------------------------------------------------------

/// Row-major matvec: `out = weight · x` (`weight` `[rows, cols]`, SIMD rows).
#[inline]
/// The i1305 T3 rounding-injection falsifier's arm (reviewer verdict
/// e2153b15, 2026-12-12): when `RIIR_QWEN4_FP_ROUND=1`, every linear
/// OUTPUT rounds through bf16 — the vendor's activation dtype class at
/// every projection. When `RIIR_QWEN4_FP16_ROUND=1`, through fp16 — the
/// vendor's LINEAR-OUTPUT class (the gemv writes fp16 y; bf16 is the
/// scan-input class). The pair separates WIDTH noise (bf16) from the
/// oracle's actual output width (fp16): if fp16 self-decay is mild while
/// bf16 self-decay reproduces the oracle gap, the gap is width-class;
/// if both decay the same, the gap is accumulation-order class. Read
/// once, offline lane only.
pub(crate) fn fp_round_armed() -> bool {
    static ARMED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ARMED.get_or_init(|| {
        std::env::var("RIIR_QWEN4_FP_ROUND").as_deref() == Ok("1")
            || std::env::var("RIIR_QWEN4_FP16_ROUND").as_deref() == Ok("1")
    })
}

pub(crate) fn matvec(out: &mut [f32], weight: &[f32], x: &[f32], cols: usize) {
    let rows = out.len();
    debug_assert_eq!(weight.len(), rows * cols, "matvec weight shape");
    crate::simd::simd_matmul_rows(out, weight, x, rows, cols);
    if fp_round_armed() {
        let fp16 = std::env::var("RIIR_QWEN4_FP16_ROUND").as_deref() == Ok("1");
        for v in out.iter_mut() {
            *v = if fp16 {
                half::f16::from_f32(*v).to_f32()
            } else {
                half::bf16::from_f32(*v).to_f32()
            };
        }
    }
}

/// HF `Qwen4MoeTextRMSNorm`: `x · rsqrt(mean(x²) + eps) · (1 + w)` — the
/// 1-centered gamma every Qwen4 norm EXCEPT the GDN gated norm carries
/// (`hc_norm`, `q_norm`, `k_norm`, the indexer norms, the PLE norms).
#[inline]
pub(crate) fn rmsnorm_1centered(x: &mut [f32], raw_gamma: &[f32], eps: f64) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let sum_sq = crate::simd::simd_sum_sq(x, n);
    let inv = 1.0 / (sum_sq / n as f32 + eps as f32).sqrt();
    for (xi, &w) in x.iter_mut().zip(raw_gamma) {
        *xi = *xi * inv * (1.0 + w);
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x * fast_sigmoid(x)
}

/// Softplus: ln(1 + exp(x)), numerically stable (the deltanet body's law).
#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        0.0
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Normalize + interleave-expand `n_src_heads` heads of `head_dim` into
/// `n_src_heads × repeat` heads: source head `j` lands at dst heads
/// `[j·repeat, (j+1)·repeat)` — HF `repeat_interleave` semantics, the qwen4
/// family law (see the module header for the substrate's opposing tile law).
/// Each SOURCE head is eps-l2-normalized once, then placed — bit-equal to
/// place-then-normalize (the same bytes), at `1/repeat` of the norm work.
fn l2norm_interleave_into(
    src: &[f32],
    n_src_heads: usize,
    head_dim: usize,
    repeat: usize,
    dst: &mut [f32],
) {
    let block = n_src_heads * head_dim;
    let eps = 1e-6f32;
    dst[..block].copy_from_slice(&src[..block]);
    for h in 0..n_src_heads {
        let head = &mut dst[h * head_dim..(h + 1) * head_dim];
        let sum_sq = crate::simd::simd_sum_sq(head, head_dim);
        let inv = 1.0 / (sum_sq + eps).sqrt();
        crate::simd::simd_scale_inplace(head, inv);
    }
    // Place source head j at dst heads [j·repeat, (j+1)·repeat). Descending j
    // keeps every copy a forward copy_within (non-overlapping when repeat ≥ 1
    // only if descending — j's destination block j·repeat.. is at or past j's
    // own slot, so ascending would self-overlap through the repeat chain).
    for j in (0..n_src_heads).rev() {
        for r in 0..repeat {
            let dst_h = j * repeat + r;
            if dst_h != j {
                dst.copy_within(j * head_dim..(j + 1) * head_dim, dst_h * head_dim);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

/// One GDN (linear-attention) layer's weights, f32 rows row-major.
///
/// Loader law (the substrate's Issue-594 convention): [`a_log`] arrives as
/// `−exp(A_log_raw)` — applied ONCE at load, exactly like the GGUF lane's
/// converter, so the recurrence body consumes it directly.
pub struct Qwen4GdnLayer {
    pub in_proj_qkv: Vec<f32>,
    pub in_proj_z: Vec<f32>,
    pub in_proj_a: Vec<f32>,
    pub in_proj_b: Vec<f32>,
    pub out_proj: Vec<f32>,
    /// Depthwise conv kernel `[conv_dim, kernel]`.
    pub conv1d: Vec<f32>,
    /// `−exp(A_log_raw)` per V head (see the loader law above).
    pub a_log: Vec<f32>,
    /// The RAW `A_log` checkpoint values per V head (the T8 arm's `__expf
    /// (as_float(a_log[h]))` reads the RAW positive tensor — the vendor
    /// kernel never sees the pre-negated form; stage-3, plan 643).
    pub a_log_raw: Vec<f32>,
    pub dt_bias: Vec<f32>,
    /// The gated norm's PLAIN gamma `[value_head_dim]` (shared per head).
    pub norm: Vec<f32>,
    /// The vendor-exact T2 arm for `out_proj` (plan 643 stage-1 wiring;
    /// fp32 C — the census call-site map's GDN out_proj row). `None` = the
    /// f32 reference (`matvec`); armed only when
    /// `RIIR_QWEN4_VENDOR_NUMERICS=1` armed the load.
    pub vendor_out_proj: Option<VendorLinear>,
    /// The vendor-exact T6 arm for the qkv/z bundle (plan 643 stage-1 T6
    /// wiring): the fused qkv/z mgemm + conv1d epilogue — the conv input
    /// stays fp32 (the fused arm never materializes a rounded qkv), the
    /// conv_out and the state window are written by the epilogue, and `s_z`
    /// is the fp32 C store. `None` = the reference matvecs + bf16 pre-round
    /// + the substrate conv.
    pub vendor_gdn_bundle: Option<VendorBundle>,
}

impl Qwen4GdnLayer {
    pub fn validate_shapes(&self, cfg: &Qwen4TextConfig) -> Result<(), String> {
        let d = cfg.hidden_size;
        let n_k = cfg.linear_num_key_heads;
        let n_v = cfg.linear_num_value_heads;
        let kd = cfg.linear_key_head_dim;
        let vd = cfg.linear_value_head_dim;
        let conv_dim = (2 * n_k + n_v) * kd;
        let checks = [
            ("in_proj_qkv", self.in_proj_qkv.len(), conv_dim * d),
            ("in_proj_z", self.in_proj_z.len(), n_v * vd * d),
            ("in_proj_a", self.in_proj_a.len(), n_v * d),
            ("in_proj_b", self.in_proj_b.len(), n_v * d),
            ("out_proj", self.out_proj.len(), d * n_v * vd),
            (
                "conv1d",
                self.conv1d.len(),
                conv_dim * cfg.linear_conv_kernel_dim,
            ),
            ("a_log", self.a_log.len(), n_v),
            ("a_log_raw", self.a_log_raw.len(), n_v),
            ("dt_bias", self.dt_bias.len(), n_v),
            ("norm", self.norm.len(), vd),
        ];
        for (name, got, want) in checks {
            if got != want {
                return Err(format!(
                    "gdn {name}: {got} element(s), expected {want} (shape mismatch)"
                ));
            }
        }
        Ok(())
    }
}

/// One routed expert: `gate/up` rows `[inter, hidden]`, `down` `[hidden, inter]`.
pub struct Qwen4Expert {
    pub gate_proj: Vec<f32>,
    pub up_proj: Vec<f32>,
    pub down_proj: Vec<f32>,
}

/// The routed-expert storage of one MoE layer (issue 1305 T3). The fixtures
/// materialize f32 ([`ExpertStore::Dense`]); the real 4.0 bpw pack holds the
/// routed experts PACKED ([`ExpertStore::Packed`]) — 256 experts × 40 layers
/// materialized would be ~129 GB of f32, so the packed arm decodes the
/// selected experts on demand into the layer's scratch. The forward loop is
/// ONE loop over both arms (`Qwen4MoeLayer::expert_rows`).
pub enum ExpertStore {
    Dense(Vec<Qwen4Expert>),
    Packed(PackedExperts),
}

impl ExpertStore {
    pub fn num_experts(&self) -> usize {
        match self {
            ExpertStore::Dense(v) => v.len(),
            ExpertStore::Packed(p) => p.n_experts,
        }
    }

    /// The three matrices of expert `e` as f32 rows `[out, in]` (dense
    /// borrows; packed decodes into the layer's scratch — the borrow holds
    /// the scratch guard). Loud, named refusals.
    pub fn expert_rows(&self, e: usize) -> Result<ExpertRows<'_>, String> {
        match self {
            ExpertStore::Dense(v) => v
                .get(e)
                .map(ExpertRows::Dense)
                .ok_or_else(|| format!("expert {e} out of range ({len} dense)", len = v.len())),
            ExpertStore::Packed(p) => p.decode_expert(e).map(ExpertRows::Packed),
        }
    }
}

/// Borrowed expert rows: dense experts borrow the stored matrices; packed
/// experts hold the decode-scratch guard for the step.
pub enum ExpertRows<'a> {
    Dense(&'a Qwen4Expert),
    Packed(std::cell::RefMut<'a, PackedScratch>),
}

impl ExpertRows<'_> {
    pub fn gate(&self) -> &[f32] {
        match self {
            ExpertRows::Dense(e) => &e.gate_proj,
            ExpertRows::Packed(s) => &s.gate,
        }
    }

    pub fn up(&self) -> &[f32] {
        match self {
            ExpertRows::Dense(e) => &e.up_proj,
            ExpertRows::Packed(s) => &s.up,
        }
    }

    pub fn down(&self) -> &[f32] {
        match self {
            ExpertRows::Dense(e) => &e.down_proj,
            ExpertRows::Packed(s) => &s.down,
        }
    }
}

/// On-demand EXL3 decode seat for one MoE layer's routed experts (issue 1305
/// T3). Holds the open pack by `Arc` plus the layer's group-key prefix; every
/// decode is `dequantize_f32_parallel` (bit-identical to the verified
/// Issue-001 CPU reference — rayon over disjoint row strips, pinned by
/// `parallel_matches_scalar_bit_identical`) followed by a pure permutation
/// transpose into the scratch (the matvec's
/// `[out, in]` row convention; the Issue-940 fold order lives in the matvec
/// and is unchanged by a permutation).
pub struct PackedExperts {
    pack: std::sync::Arc<crate::quant::exl3_pack::Exl3Pack>,
    /// Group-key prefix: row `{prefix}.{i}.gate_proj` etc.
    prefix: String,
    pub n_experts: usize,
    pub mi: usize,
    pub d: usize,
    scratch: std::cell::RefCell<PackedScratch>,
}

/// Decode scratch for one packed-expert step (`gate`/`up` `[mi, d]`, `down`
/// `[d, mi]` — the transposed row-major forms).
pub struct PackedScratch {
    pub(crate) gate: Vec<f32>,
    pub(crate) up: Vec<f32>,
    pub(crate) down: Vec<f32>,
}

impl PackedExperts {
    /// One layer's on-demand decode seat (`prefix` names the group-key
    /// prefix: `{prefix}.{i}.gate_proj` …).
    pub fn new(
        pack: std::sync::Arc<crate::quant::exl3_pack::Exl3Pack>,
        prefix: String,
        n_experts: usize,
        mi: usize,
        d: usize,
    ) -> Self {
        Self {
            pack,
            prefix,
            n_experts,
            mi,
            d,
            scratch: std::cell::RefCell::new(PackedScratch {
                gate: Vec::new(),
                up: Vec::new(),
                down: Vec::new(),
            }),
        }
    }

    fn decode_expert(&self, e: usize) -> Result<std::cell::RefMut<'_, PackedScratch>, String> {
        if e >= self.n_experts {
            return Err(format!(
                "expert {e} out of range ({} packed at '{}')",
                self.n_experts, self.prefix
            ));
        }
        let mut scratch = self
            .scratch
            .try_borrow_mut()
            .map_err(|_| "packed-expert scratch already borrowed (reentrant step)".to_string())?;
        let jobs = [
            ("gate_proj", self.mi, self.d, 0usize),
            ("up_proj", self.mi, self.d, 1usize),
            ("down_proj", self.d, self.mi, 2usize),
        ];
        for (suffix, rows, cols, slot) in jobs {
            let name = format!("{}.{}.{}", self.prefix, e, suffix);
            let layer = self
                .pack
                .layer(&name)
                .map_err(|err| format!("group '{name}': {err:#}"))?;
            if layer.in_features != cols || layer.out_features != rows {
                return Err(format!(
                    "group '{name}': geometry {}×{} != expected {}×{}",
                    layer.in_features, layer.out_features, cols, rows
                ));
            }
            match slot {
                0 => dequant_transposed_into(&layer, &mut scratch.gate),
                1 => dequant_transposed_into(&layer, &mut scratch.up),
                _ => dequant_transposed_into(&layer, &mut scratch.down),
            }
        }
        Ok(scratch)
    }

    /// The T5 vendor seat (plan 643 stage-2 wiring — the stage-2 record's
    /// loader-side piece): expert `e`'s three ring-decoded linears as a
    /// [`VendorMoEExpert`], decoded ON DEMAND (~12 MB transient per expert
    /// at the 35B shapes; the offline parity posture — the routed store is
    /// never materialized, the memory law holds). Loud on a half-K /
    /// non-mul1 group (`vendor_from_layer` refuses — the census violations;
    /// the Qwen4 routed experts are uniformly K4 mul1).
    pub fn vendor_expert(&self, e: usize) -> Result<VendorMoEExpert, String> {
        if e >= self.n_experts {
            return Err(format!(
                "expert {e} out of range ({} packed at '{}')",
                self.n_experts, self.prefix
            ));
        }
        let seat = |suffix: &str, what: &str| -> Result<VendorLinear, String> {
            vendor_from_group(&self.pack, &format!("{}.{}.{}", self.prefix, e, suffix))
                .map_err(|err| format!("vendor expert {what} '{e}': {err:#}"))
        };
        Ok(VendorMoEExpert::new(
            seat("gate_proj", "gate")?,
            seat("up_proj", "up")?,
            seat("down_proj", "down")?,
        ))
    }
}

/// `dequantize_f32_parallel` (W as `[in][out]`, bit-identical to the
/// verified Issue-001 reference) followed by a pure-permutation transpose
/// into `out` as `[out][in]` row-major. No arithmetic: every element moves
/// once, so the matvec's ascending-index fold order (Issue-940 law) is
/// untouched.
fn dequant_transposed_into(layer: &crate::quant::exl3::Exl3Layer<'_>, out: &mut Vec<f32>) {
    let (kin, nout) = (layer.in_features, layer.out_features);
    let w = layer.dequantize_f32_parallel();
    out.clear();
    out.resize(kin * nout, 0.0);
    for i in 0..kin {
        let src = &w[i * nout..(i + 1) * nout];
        for (o, &v) in src.iter().enumerate() {
            out[o * kin + i] = v;
        }
    }
}

/// One MoE layer: the router, the shared expert, and the routed experts.
pub struct Qwen4MoeLayer {
    /// Router `[num_experts, hidden]`.
    pub router: Vec<f32>,
    /// Shared-expert scalar gate `[hidden]` (a single row).
    pub shared_gate: Vec<f32>,
    /// Shared expert `gate/up` rows `[shared_inter, hidden]` and
    /// `down` `[hidden, shared_inter]`.
    pub shared_gate_proj: Vec<f32>,
    pub shared_up_proj: Vec<f32>,
    pub shared_down_proj: Vec<f32>,
    pub experts: ExpertStore,
    /// The vendor-exact T2 arm for the shared expert's `down_proj` (plan
    /// 643 stage-1 wiring; fp32 C — the plain `exl3_gemm_gr` site).
    pub vendor_shared_down: Option<VendorLinear>,
    /// The vendor-exact T6 arm for the shared gate/up pair (plan 643
    /// stage-1 T6 wiring): the fused 2-matrix `BC_GatedMLP` mgemm, half-C
    /// stores — the one-RN-to-fp16 `gu` statics the vendor's SiLU-mul (T11,
    /// a later stage) would consume. `None` = the reference matvecs.
    pub vendor_shared_gu: Option<VendorBundle>,
}

impl Qwen4MoeLayer {
    pub fn validate_shapes(&self, cfg: &Qwen4TextConfig) -> Result<(), String> {
        let d = cfg.hidden_size;
        let si = cfg.shared_expert_intermediate_size;
        let mi = cfg.moe_intermediate_size;
        if self.experts.num_experts() != cfg.num_experts {
            return Err(format!(
                "moe experts: {} present, config declares {}",
                self.experts.num_experts(),
                cfg.num_experts
            ));
        }
        if let ExpertStore::Packed(p) = &self.experts {
            let geometry = [
                ("mi", p.mi, cfg.moe_intermediate_size),
                ("d", p.d, cfg.hidden_size),
            ];
            for (name, got, want) in geometry {
                if got != want {
                    return Err(format!("moe packed experts: {name} {got} != config {want}"));
                }
            }
            // Geometry (n_experts × mi × d) fully determines every packed
            // group's element count; `expert_rows` re-checks per group at
            // decode time (loud, named).
        }
        let bad = |name: String, got: usize, want: usize| -> Option<String> {
            if got != want {
                Some(format!(
                    "moe {name}: {got} element(s), expected {want} (shape mismatch)"
                ))
            } else {
                None
            }
        };
        let checks = [
            bad("router".into(), self.router.len(), cfg.num_experts * d),
            bad("shared_gate".into(), self.shared_gate.len(), d),
            bad(
                "shared_gate_proj".into(),
                self.shared_gate_proj.len(),
                si * d,
            ),
            bad("shared_up_proj".into(), self.shared_up_proj.len(), si * d),
            bad(
                "shared_down_proj".into(),
                self.shared_down_proj.len(),
                d * si,
            ),
        ];
        if let Some(c) = checks.into_iter().flatten().next() {
            return Err(c);
        }
        if let ExpertStore::Dense(list) = &self.experts {
            for (i, e) in list.iter().enumerate() {
                let checks = [
                    bad(format!("expert{i}.gate"), e.gate_proj.len(), mi * d),
                    bad(format!("expert{i}.up"), e.up_proj.len(), mi * d),
                    bad(format!("expert{i}.down"), e.down_proj.len(), d * mi),
                ];
                if let Some(c) = checks.into_iter().flatten().next() {
                    return Err(c);
                }
            }
        }
        Ok(())
    }
}

/// One gated-residual site (HF `Qwen4MoeTextGatedResidual`).
///
/// `inject` is `Some` for the per-layer attn/mlp sites (the
/// `block_inject_weight` 2σ re-injection gates) and `None` for the final
/// combine-less mixer.
pub struct Qwen4Hc {
    /// 1-centered group norm raw gammas `[hc × hidden]`.
    pub hc_norm: Vec<f32>,
    /// The low-rank mix gate: down `[rank, hc×hidden]`, up `[hc×hidden, rank]`.
    pub mix_down: Vec<f32>,
    pub mix_up: Vec<f32>,
    /// Site form only: `[hc, hc×hidden]` re-injection weights.
    pub inject: Option<Vec<f32>>,
    /// The vendor-exact T12 arm tables (plan 643 stage 4; armed load
    /// only — None on the reference posture).
    pub vendor_hc: Option<crate::qwen4_moe::vendor_hc::VendorHc>,
}

impl Qwen4Hc {
    pub fn validate_shapes(&self, cfg: &Qwen4TextConfig, site: bool) -> Result<(), String> {
        let hc_hidden = cfg.hc_count * cfg.hidden_size;
        let rank = cfg.hc_lowrank;
        let bad = |name: &str, got: usize, want: usize| -> Option<String> {
            (got != want)
                .then(|| format!("hc {name}: {got} element(s), expected {want} (shape mismatch)"))
        };
        let checks = [
            bad("hc_norm", self.hc_norm.len(), hc_hidden),
            bad("mix_down", self.mix_down.len(), rank * hc_hidden),
            bad("mix_up", self.mix_up.len(), hc_hidden * rank),
        ];
        if let Some(c) = checks.into_iter().flatten().next() {
            return Err(c);
        }
        match (&self.inject, site) {
            (Some(w), true) => {
                if w.len() != cfg.hc_count * hc_hidden {
                    return Err(format!(
                        "hc inject: {} element(s), expected {} (shape mismatch)",
                        w.len(),
                        cfg.hc_count * hc_hidden
                    ));
                }
            }
            (None, false) => {}
            (Some(_), false) => {
                return Err("final mixer must not carry an inject weight".to_string());
            }
            (None, true) => return Err("site form requires the inject weight".to_string()),
        }
        Ok(())
    }
}

/// One decoder layer's weights: the attention half (GDN or QSA), the MoE,
/// both gated-residual sites, and the PLE module on its layer.
pub struct Qwen4LayerWeights {
    pub kind: Qwen4LayerKind,
    pub gdn: Option<Qwen4GdnLayer>,
    pub qsa: Option<QsaLayerWeights>,
    pub moe: Qwen4MoeLayer,
    pub attn_hc: Qwen4Hc,
    pub mlp_hc: Qwen4Hc,
    pub ple: Option<PleWeights>,
}

/// The whole model's weights (f32 reference posture).
pub struct Qwen4ModelWeights {
    /// Token embedding `[vocab, hidden]` (the packs store BF16 — dequant is
    /// the loader's concern; the reference consumes f32).
    pub embed: Vec<f32>,
    /// Per-layer weights in model order (the layer's kind drives dispatch).
    pub layers: Vec<Qwen4LayerWeights>,
    /// The final combine-less mixer (no inject weight).
    pub final_mixer: Qwen4Hc,
    /// LM head `[vocab, hidden]` (untied on the 35B).
    pub lm_head: Vec<f32>,
    /// The vendor-exact T2 arm for `lm_head` (plan 643 stage-1 wiring; the
    /// census: the EXL3 head rides the plain ladder at decode, fp16 C —
    /// sig09). `None` = the f32 reference.
    pub vendor_lm_head: Option<VendorLinear>,
    /// The mmap'd n-gram table; `Some` iff the config arms PLE (the T0
    /// falsifier: a text-only forward without it is not parity).
    pub ngram_table: Option<NgramTable>,
}

impl Qwen4ModelWeights {
    /// Shape-validate everything against the config (loud, named, first
    /// failure returned).
    pub fn validate_shapes(&self, cfg: &Qwen4TextConfig) -> Result<(), String> {
        if self.embed.len() != cfg.vocab_size * cfg.hidden_size {
            return Err(format!(
                "embed: {} element(s), expected {}",
                self.embed.len(),
                cfg.vocab_size * cfg.hidden_size
            ));
        }
        if self.lm_head.len() != cfg.vocab_size * cfg.hidden_size {
            return Err(format!(
                "lm_head: {} element(s), expected {}",
                self.lm_head.len(),
                cfg.vocab_size * cfg.hidden_size
            ));
        }
        if self.layers.len() != cfg.layer_types.len() {
            return Err(format!(
                "layers: {} present, config declares {}",
                self.layers.len(),
                cfg.layer_types.len()
            ));
        }
        self.final_mixer.validate_shapes(cfg, false)?;
        let ple_blocks: Vec<usize> = (0..cfg.layer_types.len())
            // The T1 view (`Qwen4MoeConfig::is_ple_layer`): ids are 1-based.
            .filter(|&i| cfg.ple_layer_ids.contains(&(i + 1)))
            .collect();
        for (i, layer) in self.layers.iter().enumerate() {
            if layer.kind != cfg.layer_types[i] {
                return Err(format!(
                    "layer {i}: kind {:?} != config {:?}",
                    layer.kind, cfg.layer_types[i]
                ));
            }
            match (&layer.gdn, &layer.qsa, layer.kind) {
                (Some(_), None, Qwen4LayerKind::Gdn) => {}
                (None, Some(_), Qwen4LayerKind::Qsa) => {}
                _ => {
                    return Err(format!(
                        "layer {i}: weights do not match kind {:?} (exactly one of gdn/qsa)",
                        layer.kind
                    ));
                }
            }
            if let Some(g) = &layer.gdn {
                g.validate_shapes(cfg)?;
            }
            if let Some(q) = &layer.qsa {
                q.validate_shapes(cfg)?;
            }
            layer.moe.validate_shapes(cfg)?;
            layer.attn_hc.validate_shapes(cfg, true)?;
            layer.mlp_hc.validate_shapes(cfg, true)?;
            let has_ple = layer.ple.is_some();
            if has_ple != ple_blocks.contains(&i) {
                return Err(format!(
                    "layer {i}: ple presence {has_ple} != config's ple_layer_ids"
                ));
            }
            if let Some(p) = &layer.ple {
                p.validate_shapes(cfg)?;
            }
        }
        // The T0 falsifier: PLE armed in the config requires the side table.
        if !ple_blocks.is_empty() && self.ngram_table.is_none() {
            return Err(
                "config arms ple_layer_ids but no n-gram table is mounted — a text-only \
                 forward without the table is not Qwen4 parity (issue 1305 T0 falsifier)"
                    .to_string(),
            );
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Decode state + scratch
// ---------------------------------------------------------------------------

/// One GDN layer's decode state.
pub struct GdnState {
    /// Recurrence state `[n_v_heads × key_dim × value_dim]`.
    pub ssm: Vec<f32>,
    /// Conv sliding window `[conv_dim × kernel]`.
    pub conv: Vec<f32>,
}

/// The model's decode state (batch 1). Construct once per sequence via
/// [`Qwen4ModelWeights::new_state`]; reset with [`Qwen4DecodeState::reset`].
pub struct Qwen4DecodeState {
    max_positions: usize,
    eos: i64,
    /// Per-GDN-layer states (in layer order, GDN layers only).
    pub gdn: Vec<GdnState>,
    /// Per-QSA-layer states (in layer order, QSA layers only).
    pub qsa: Vec<QsaState>,
    /// The PLE context ring: the two ids preceding the next token
    /// (eos-initialized at construction, advanced by [`forward_token_into`]).
    pub ple_ctx: [i64; 2],
    /// The PLE layer's dilated-conv window state.
    pub ple_conv: Option<PleConvState>,
    /// The next write position (the model-level clock; every layer's cache
    /// slot equals this at its step).
    pub pos: usize,
}

impl Qwen4DecodeState {
    /// Zero everything in place, restoring the freshly-constructed state
    /// WITHOUT reallocating (capacities keep; the per-sequence reset).
    pub fn reset(&mut self) {
        for g in &mut self.gdn {
            g.ssm.fill(0.0);
            g.conv.fill(0.0);
        }
        for q in &mut self.qsa {
            q.reset();
        }
        self.ple_ctx = [self.eos; 2];
        if let Some(c) = &mut self.ple_conv {
            c.reset();
        }
        self.pos = 0;
    }

    /// The run's position bound (the bounded-cache law's disclosure).
    pub fn max_positions(&self) -> usize {
        self.max_positions
    }
}

/// Per-step scratch (all buffers preallocated; the step allocates nothing).
pub struct Qwen4ForwardScratch {
    gdn_qkv: Vec<f32>,
    gdn_z: Vec<f32>,
    gdn_ab: Vec<f32>,
    gdn_q_exp: Vec<f32>,
    gdn_k_exp: Vec<f32>,
    gdn_beta: Vec<f32>,
    gdn_decay: Vec<f32>,
    gdn_out: Vec<f32>,
    layer_out: Vec<f32>,
    hc_mixed: Vec<f32>,
    hc_normed: Vec<f32>,
    hc_gate_t: Vec<f32>,
    hc_gate_w: Vec<f32>,
    hc_inject: Vec<f32>,
    moe_logits: Vec<f32>,
    moe_sel_pairs: Vec<(f32, usize)>,
    moe_top_vals: Vec<f32>,
    moe_top_idx: Vec<usize>,
    moe_gate: Vec<f32>,
    moe_up: Vec<f32>,
    moe_hidden: Vec<f32>,
    moe_down: Vec<f32>,
    moe_acc: Vec<f32>,
    streams: Vec<f32>,
    /// The QSA layer's scratch — `selected` is the observable the gates pin
    /// (the attended window per step).
    pub qsa_scratch: QsaScratch,
    pub ple_scratch: Option<PleScratch>,
}

impl Qwen4ForwardScratch {
    pub fn new(cfg: &Qwen4TextConfig, max_positions: usize) -> Self {
        let d = cfg.hidden_size;
        let hc_hidden = cfg.hc_count * d;
        let n_k = cfg.linear_num_key_heads;
        let n_v = cfg.linear_num_value_heads;
        let kd = cfg.linear_key_head_dim;
        let conv_dim = (2 * n_k + n_v) * kd;
        let rank = cfg.hc_lowrank;
        let mi = cfg
            .moe_intermediate_size
            .max(cfg.shared_expert_intermediate_size);
        Self {
            gdn_qkv: vec![0.0; conv_dim],
            gdn_z: vec![0.0; n_v * cfg.linear_value_head_dim],
            gdn_ab: vec![0.0; 2 * n_v],
            gdn_q_exp: vec![0.0; n_v * kd],
            gdn_k_exp: vec![0.0; n_v * kd],
            gdn_beta: vec![0.0; n_v],
            gdn_decay: vec![0.0; n_v],
            gdn_out: vec![0.0; n_v * cfg.linear_value_head_dim],
            layer_out: vec![0.0; d],
            hc_mixed: vec![0.0; d],
            hc_normed: vec![0.0; hc_hidden],
            hc_gate_t: vec![0.0; rank],
            hc_gate_w: vec![0.0; hc_hidden],
            hc_inject: vec![0.0; cfg.hc_count],
            moe_logits: vec![0.0; cfg.num_experts],
            moe_sel_pairs: Vec::with_capacity(cfg.num_experts_per_tok),
            moe_top_vals: vec![0.0; cfg.num_experts_per_tok],
            moe_top_idx: vec![0usize; cfg.num_experts_per_tok],
            moe_gate: vec![0.0; mi],
            moe_up: vec![0.0; mi],
            moe_hidden: vec![0.0; mi],
            moe_down: vec![0.0; d],
            moe_acc: vec![0.0; d],
            streams: vec![0.0; hc_hidden],
            qsa_scratch: QsaScratch::new(cfg, max_positions),
            ple_scratch: (!cfg.ple_layer_ids.is_empty()).then(|| PleScratch::new(cfg)),
        }
    }
}

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

impl Qwen4ModelWeights {
    /// A fresh decode state: zeroed GDN recurrence + conv windows, empty QSA
    /// caches, an eos-initialized PLE ring, and the bounded KV pools sized to
    /// `max_positions` (the Issue-929 law — the KV allocation is bounded by
    /// the run's length, never the config's context ceiling).
    pub fn new_state(&self, cfg: &Qwen4TextConfig, max_positions: usize) -> Qwen4DecodeState {
        let n_k = cfg.linear_num_key_heads;
        let n_v = cfg.linear_num_value_heads;
        let kd = cfg.linear_key_head_dim;
        let vd = cfg.linear_value_head_dim;
        let kernel = cfg.linear_conv_kernel_dim;
        let conv_dim = (2 * n_k + n_v) * kd;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let eos = cfg.eos_token_id as i64;

        let mut gdn = Vec::new();
        let mut qsa = Vec::new();
        let mut ple_conv = None;
        for kind in &cfg.layer_types {
            match kind {
                Qwen4LayerKind::Gdn => gdn.push(GdnState {
                    ssm: vec![0.0; n_v * kd * vd],
                    conv: vec![0.0; conv_dim * kernel],
                }),
                Qwen4LayerKind::Qsa => qsa.push(QsaState::new(
                    cfg.indexer_head_dim,
                    cfg.indexer_compress_ratio,
                    kv_dim,
                    max_positions,
                )),
            }
        }
        if !cfg.ple_layer_ids.is_empty() {
            let state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
            ple_conv = Some(PleConvState::new(cfg.hc_count * cfg.hidden_size, state_len));
        }
        Qwen4DecodeState {
            max_positions,
            eos,
            gdn,
            qsa,
            ple_ctx: [eos; 2],
            ple_conv,
            pos: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Sub-blocks
// ---------------------------------------------------------------------------

/// The gated-residual mix (HF `GatedResidual._mix_ref`):
///
/// 1. `normed = per-stream 1-centered group norm(streams)`
/// 2. `t = silu(down · normed / hc)`, `w = σ(up · t)`
/// 3. `mixed = mean_c(w_c ⊙ normed_c)`
/// 4. site form: `post = 2σ(inject · normed / hc)` per stream
///
/// Writes `mixed` and (site form) `post`; `normed` lands in `normed_out` for
/// gate tests. The caller re-injects against its own RAW stream stack (HF adds
/// the block output onto the un-normed `hyper_input`).
#[allow(clippy::too_many_arguments)]
fn hc_mix(
    cfg: &Qwen4TextConfig,
    hc: &Qwen4Hc,
    streams: &[f32],
    normed_out: &mut [f32],
    gate_t: &mut [f32],
    gate_w: &mut [f32],
    post_out: &mut [f32],
    mixed_out: &mut [f32],
) {
    let d = cfg.hidden_size;
    let hc_count = cfg.hc_count;
    let hc_hidden = hc_count * d;
    let rank = cfg.hc_lowrank;
    let eps = cfg.rms_norm_eps;

    // The vendor-exact T12 arm (plan 643 stage 4): the decode mix pair
    // (gr_dots_decode_kernel + gr_finalize_decode_kernel) at R = 1 over
    // the pre-folded streams — the caller applies the deferred residual
    // inline first (the A3 bit-invariance law makes this the kernel's
    // FOLD arm bit-identically; the mix itself neither folds nor writes
    // streams). mixed receives the fp16-valued f32 (the HALF_OUT static
    // widened — consumers see the vendor's fp16 grid exactly); post the
    // 2σ inject gates. Armed-path allocation disclosed (the offline
    // parity posture; the unarmed reference stays alloc-free).
    if let (true, Some(vh)) = (vendor_numerics_armed(), hc.vendor_hc.as_ref()) {
        let post_present = hc.inject.is_some();
        let m = vh.fn_rows(post_present);
        let mut dots = vec![0.0f32; (m + 1) * hc_count];
        vendor_hc_mix_into(
            mixed_out,
            post_present.then_some(post_out),
            streams,
            &mut dots,
            vh,
            d,
            hc_count,
            eps as f32,
            post_present,
        );
        return;
    }

    // 1. Per-stream 1-centered group norm.
    normed_out[..hc_hidden].copy_from_slice(&streams[..hc_hidden]);
    for c in 0..hc_count {
        let off = c * d;
        rmsnorm_1centered(
            &mut normed_out[off..off + d],
            &hc.hc_norm[off..off + d],
            eps,
        );
    }

    // 2. The low-rank mix gate.
    matvec(gate_t, &hc.mix_down, normed_out, hc_hidden);
    for t in gate_t.iter_mut().take(rank) {
        *t = silu(*t / hc_count as f32);
    }
    matvec(gate_w, &hc.mix_up, gate_t, rank);
    for w in gate_w.iter_mut().take(hc_hidden) {
        *w = fast_sigmoid(*w);
    }

    // 3. mixed = mean_c(w_c ⊙ normed_c).
    for i in 0..d {
        let mut acc = 0.0f32;
        for c in 0..hc_count {
            acc += gate_w[c * d + i] * normed_out[c * d + i];
        }
        mixed_out[i] = acc / hc_count as f32;
    }

    // 4. The site-form injection gate.
    if let Some(w) = &hc.inject {
        matvec(post_out, w, normed_out, hc_hidden);
        for v in post_out.iter_mut().take(hc_count) {
            *v = 2.0 * fast_sigmoid(*v / hc_count as f32);
        }
    }
}

/// The shared expert's `down` row written into `down`, returning the sigmoid
/// gate scalar `gsig` (the REFERENCE spelling: the fp32 dot +
/// `fast_sigmoid`). Each stage takes its armed vendor branch when the vendor
/// state exists (T6 gate/up half-C stores, T11 fp16 SiLU-mul, T2 down fp32 C)
/// — the section-4 chain verbatim, extracted so the armed T5 token-reduce
/// branch can compute the merge input BEFORE the reduction without
/// duplicating the block; the statements are byte-identical either way.
#[allow(clippy::too_many_arguments)]
fn moe_shared_row_into(
    moe: &Qwen4MoeLayer,
    x: &[f32],
    d: usize,
    si: usize,
    gate: &mut [f32],
    up: &mut [f32],
    hidden: &mut [f32],
    down: &mut [f32],
) -> f32 {
    match &moe.vendor_shared_gu {
        Some(pair) => {
            let x16: Vec<half::f16> = x.iter().map(|&v| half::f16::from_f32(v)).collect();
            let outs = pair.forward(&x16);
            for i in 0..si {
                gate[i] = half::f16::from_f32(outs[0][i]).to_f32();
                up[i] = half::f16::from_f32(outs[1][i]).to_f32();
            }
        }
        None => {
            matvec(gate, &moe.shared_gate_proj, x, d);
            matvec(up, &moe.shared_up_proj, x, d);
        }
    }
    // The vendor T11 arm when armed: the fp16 SiLU-mul chain (the shared
    // expert's dispatched activation — act_mul_kernel_h<ACT_SILU>, act_limit
    // 0; every op fp16 RN; the h2exp/h2rcp SFU class disclosed). The gate/up
    // inputs are the fp16 `gu` statics' values — the armed vendor_shared_gu
    // arm above already stores them half-rounded (the None branch is
    // unreachable armed — the loader builds both all-or-none). Else the f32
    // reference silu·up (byte-identical to pre-stage-4 boots).
    if vendor_numerics_armed() {
        let g16: Vec<half::f16> = gate[..si].iter().map(|&v| half::f16::from_f32(v)).collect();
        let u16: Vec<half::f16> = up[..si].iter().map(|&v| half::f16::from_f32(v)).collect();
        let mut h16buf = vec![half::f16::from_f32(0.0); si];
        vendor_silu_mul_into(&mut h16buf, &g16, &u16);
        for i in 0..si {
            hidden[i] = h16buf[i].to_f32();
        }
    } else {
        for i in 0..si {
            hidden[i] = silu(gate[i]) * up[i];
        }
    }
    let gate_scalar = crate::simd::simd_dot_f32(&moe.shared_gate[..d], x, d);
    let gsig = fast_sigmoid(gate_scalar);
    // The vendor-exact T2 arm when armed (fp32 C; the plain `exl3_gemm_gr`
    // site), else the reference.
    match &moe.vendor_shared_down {
        Some(vl) => vendor_site_forward_into(down, vl, hidden, false),
        None => matvec(down, &moe.shared_down_proj, hidden, si),
    }
    gsig
}

/// The MoE block (HF `Qwen4MoeTextSparseMoeBlock`): router → top-k → each
/// selected expert a full swiglu matvec triple scaled by its weight,
/// accumulated in ASCENDING expert order (HF's per-expert `index_add_` loop
/// order), then the sigmoid-gated shared expert added.
/// Routing semantics are the ORACLE's (exllamav3 `routing_std`, the parity
/// reference — NOT HF's spellings): top-k selects on the RAW logits (never
/// softmaxed probabilities — with hundreds of experts the K-th margin sits
/// below the probability rounding, and a probability-order selection can
/// reorder near-ties the raw-logit order cannot; measured: moe@li22/li11
/// diverged at exactly this class, bench 1322 diagnosis), then softmax over
/// ONLY the K selected logits (global-max shifted), the K exps summed in
/// DESCENDING score order with the 1e-20 floor folded into the sum, and the
/// weights carry fp16 rounding (the kernel's `__float2half_rn`) before
/// scaling. Exact-math equivalent to HF's softmax-all → top-k → renorm, but
/// not fp-equivalent — the oracle is the authority.
#[allow(clippy::too_many_arguments)]
fn moe_forward(
    cfg: &Qwen4TextConfig,
    moe: &Qwen4MoeLayer,
    x: &[f32],
    logits: &mut [f32],
    sel: &mut Vec<(f32, usize)>,
    top_vals: &mut [f32],
    top_idx: &mut [usize],
    gate: &mut [f32],
    up: &mut [f32],
    hidden: &mut [f32],
    down: &mut [f32],
    acc: &mut [f32],
    out: &mut [f32],
) -> Result<(), String> {
    let d = cfg.hidden_size;
    let mi = cfg.moe_intermediate_size;
    let si = cfg.shared_expert_intermediate_size;
    let k = cfg.num_experts_per_tok;

    // 1. Router logits. The vendor T13 arm when armed (plan 643 stage-4):
    //    routing_proj_f32 — x consumed through fp16 (the hidden static),
    //    the fp32 gemv rows kernel (vec16, 4 warps, the seeded warp-0
    //    fold), then routing_std_topk_kernel<float> on the FULL fp32
    //    scores (exp_det softmax, the +1e-20 floor, the retire-winner
    //    top-k with lowest-index ties, weights __float2half_rn;
    //    per_expert_scale/bias absent on Qwen4). Else the reference
    //    matvec + select/softmax (f32-x precision-band residue).
    if vendor_numerics_armed() {
        let x16: Vec<half::f16> = x.iter().map(|&v| half::f16::from_f32(v)).collect();
        let gate_t16: Vec<half::f16> = moe.router.iter().map(|&v| half::f16::from_f32(v)).collect();
        vendor_router_scores_into(logits, &x16, &gate_t16, cfg.num_experts, d);
        vendor_router_topk_into(top_idx, top_vals, logits, cfg.num_experts, k);
    } else {
        matvec(logits, &moe.router, x, d);

        // Attribution debug (offline lane only; qwen4_parity --trace arms it):
        // the selection margins are the hypersensitivity read — if the rank-k/k+1
        // gap sits at the input-precision noise class, a flipped expert is the
        // divergence mechanism, not a transcription defect.
        if crate::qwen4_moe::moe_debug_armed() {
            let mut idx: Vec<usize> = (0..cfg.num_experts).collect();
            idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
            let m8 = logits[idx[k - 1]];
            let m9 = if cfg.num_experts > k {
                logits[idx[k]]
            } else {
                f32::NEG_INFINITY
            };
            let top: Vec<(usize, f32)> = idx.iter().take(k + 2).map(|&i| (i, logits[i])).collect();
            let gdot: f32 = moe.shared_gate.iter().zip(x).map(|(g, xi)| g * xi).sum();
            println!(
                "[moe-debug] rank{k}={m8:.6} rank{}={m9:.6} margin={:.6} gdot={gdot:.6} top={top:?}",
                k,
                m8 - m9
            );
        }

        // 2. Top-k on the RAW logits (pinned tie law — the oracle's warp_topk
        //    also retires lowest-index ties), then softmax over the selection
        //    only: exp(l - global_max) per selected logit, summed over the K in
        //    DESCENDING score order (sel's order; the oracle's first_k lane
        //    order), + 1e-20 folded into the denominator, weights fp16-rounded
        //    (the oracle's __float2half_rn) before any expert sees them.
        let mut m = logits[0];
        for &l in logits.iter().skip(1) {
            if l > m {
                m = l;
            }
        }
        select_top_k(logits, k, sel);
        let mut sum = 1e-20f32;
        for (slot, &(v, _)) in sel.iter().enumerate() {
            let e = (v - m).exp();
            top_vals[slot] = e;
            sum += e;
        }
        for (slot, &(_, e)) in sel.iter().enumerate() {
            top_vals[slot] = half::f16::from_f32(top_vals[slot] / sum).to_f32();
            top_idx[slot] = e;
        }
    }

    // 3. THE ARMED T5 DISPATCH (plan 643 stage-2 wiring — the stage-2
    //    record's remaining leg, landed): the routed experts' DP4A decode
    //    twin per slot (gate/up half-C gemv → the handoff epilogue → the
    //    down fp32 gemv), then the kernel-B token reduction with the merge
    //    CARRYING the shared row — the vendor's `out_bszn` IS routed+merged
    //    (`p.sh_out` set on Qwen4: the shared expert is BC-fused + the
    //    width-1 fp16 gate passes the `add_sigmoid_gate_proj` arm, the T5
    //    record), so the shared row is computed FIRST (the merge input) and
    //    the reference `acc + gsig·down` tail below is REPLACED by the
    //    merge. Per-slot expert tables ride the slot's own down-svh
    //    (`p.d_svh[sj.local]`). No fallback: armed + a non-packed store
    //    refuses (never a silent reference); the moe-debug probe lane below
    //    is reference-posture only (the armed branch skips it). The
    //    reference path below runs byte-identically when unarmed (the env
    //    law).
    if vendor_numerics_armed() {
        let pe = match &moe.experts {
            ExpertStore::Packed(pe) => pe,
            ExpertStore::Dense(_) => {
                return Err(
                    "armed T5 (RIIR_QWEN4_VENDOR_NUMERICS=1) needs the packed expert \
                     store (the real EXL3 pack); the dense fixture store has no vendor \
                     seat — refusing, never a silent fallback"
                        .to_string(),
                );
            }
        };
        // The slot-fold order law: the kernel's sh_part fold is warp-order
        // over DP4A_WARPS=8 warps — one slot per warp at topk ≤ 8, which is
        // when the transcription's serial slot-order accumulate matches
        // (the real pack's decode posture; the 35B derivation lands ksplit
        // 1 there too).
        if k > 8 {
            return Err(format!(
                "armed T5: topk {k} > DP4A_WARPS 8 — the slot-order fold law \
                 holds at topk ≤ 8 only"
            ));
        }
        if moe.vendor_shared_gu.is_none() || moe.vendor_shared_down.is_none() {
            return Err(
                "armed T5: the shared-expert vendor arms are missing — the armed \
                 loader builds them all-or-none; refusing, never a silent fallback"
                    .to_string(),
            );
        }
        // The merge input first: the shared expert's `down` row at the
        // armed posture (T6 gate/up half-C + T11 fp16 SiLU-mul + T2 down
        // fp32 C — the dispatched shared chain). `gsig` is the REFERENCE
        // spelling and is NOT consumed here — the reduce's merge carries
        // its OWN gate spelling (the kernel's sh_gate block dot +
        // `_sigmoid_fast_exp`).
        let _gsig = moe_shared_row_into(moe, x, d, si, gate, up, hidden, down);
        let x16: Vec<half::f16> = x.iter().map(|&v| half::f16::from_f32(v)).collect();
        let mut d_outs: Vec<Vec<f32>> = Vec::with_capacity(k);
        let mut d_svh_tables: Vec<Vec<f32>> = Vec::with_capacity(k);
        for (slot, &e) in top_idx.iter().take(k).enumerate() {
            let vh = pe
                .vendor_expert(e)
                .map_err(|err| format!("armed T5 slot {slot} (expert {e}): {err}"))?;
            let (_gg, _uu, _act, dd) = vh.forward_slot(&x16, vh.down_suh(), k);
            d_svh_tables.push(vh.down_svh().to_vec());
            d_outs.push(dd);
        }
        let drefs: Vec<&[f32]> = d_outs.iter().map(|v| v.as_slice()).collect();
        let tables: Vec<&[f32]> = d_svh_tables.iter().map(|v| v.as_slice()).collect();
        let locals: Vec<usize> = (0..k).collect();
        vendor_moe_token_reduce_into(
            out,
            &drefs,
            &top_vals[..k],
            &tables,
            &locals,
            Some(down),
            Some(&moe.shared_gate),
            Some(&x16),
        );
        if crate::qwen4_moe::moe_debug_armed() {
            let ns = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
            let sel: Vec<String> = (0..k)
                .map(|s| format!("{}:{:.4}", top_idx[s], top_vals[s]))
                .collect();
            let dn: Vec<String> = d_outs.iter().map(|v| format!("{:.3}", ns(v))).collect();
            let gdot_ref = crate::simd::simd_dot_f32(&moe.shared_gate[..d], x, d);
            // The routed sum WITHOUT the merge (the reference debug's
            // routed_norm counterpart), recomputed through the same reduce.
            let mut routed_only = vec![0.0f32; d];
            let none: Option<&[f32]> = None;
            vendor_moe_token_reduce_into(
                &mut routed_only,
                &drefs,
                &top_vals[..k],
                &tables,
                &locals,
                none,
                None,
                None,
            );
            println!(
                "[moe-t5] sel=[{}] d_norms=[{}] routed_norm={:.4} sh_norm={:.4} gsig_ref={:.6} out_norm={:.4}",
                sel.join(","),
                dn.join(","),
                ns(&routed_only),
                ns(down),
                fast_sigmoid(gdot_ref),
                ns(out)
            );
        }
        return Ok(());
    }

    // 3b. The reference routed path (UNARMED posture only — the armed
    //     branch above returned): full down matvec, scale, accumulate —
    //     HF's association (scale AFTER the down projection, never folded
    //     early), ascending expert order.
    acc[..d].fill(0.0);
    for slot in 0..k {
        let e = top_idx[slot];
        let wgt = top_vals[slot];
        let rows = moe.experts.expert_rows(e)?;
        matvec(gate, rows.gate(), x, d);
        matvec(up, rows.up(), x, d);
        for i in 0..mi {
            hidden[i] = silu(gate[i]) * up[i];
        }
        matvec(down, rows.down(), hidden, mi);
        if crate::qwen4_moe::moe_debug_armed() {
            let n: f32 = down.iter().map(|v| v * v).sum::<f32>().sqrt();
            // Hypersensitivity probe (issue-1305 T3): perturb the input by
            // ULP-class relative eps and re-run this expert's triple — a
            // huge out_norm swing means the layer amplifies the
            // f32-vs-bf16 input class legitimately (physics, not a bug);
            // a stable norm points at a decode defect instead.
            let xin = x.to_vec();
            let eps = 1e-6f32;
            let xnorm: f32 = xin.iter().map(|v| v * v).sum::<f32>().sqrt();
            let mut xp = xin.clone();
            for v in xp.iter_mut() {
                *v += eps * xnorm / xin.len() as f32;
            }
            let mut g2 = vec![0.0f32; mi];
            let mut u2 = vec![0.0f32; mi];
            let mut h2 = vec![0.0f32; mi];
            let mut d2 = vec![0.0f32; d];
            matvec(&mut g2, rows.gate(), &xp, d);
            matvec(&mut u2, rows.up(), &xp, d);
            for i in 0..mi {
                h2[i] = silu(g2[i]) * u2[i];
            }
            matvec(&mut d2, rows.down(), &h2, mi);
            let n2: f32 = d2.iter().map(|v| v * v).sum::<f32>().sqrt();
            let g_n: f32 = gate.iter().map(|v| v * v).sum::<f32>().sqrt();
            let near0 = gate.iter().filter(|g| g.abs() < 0.01).count();
            println!(
                "[moe-debug-exp] e={e} w={wgt:.6} out_norm={n:.4} pert_norm={n2:.4} gate_norm={g_n:.4} near0_g={near0}/{mi}"
            );
        }
        for i in 0..d {
            acc[i] += wgt * down[i];
        }
    }

    // 4. The shared expert: gate/up/down swiglu scaled by σ(scalar gate),
    //    added AFTER the routed sum (HF's order). The stages take their
    //    armed vendor branches (T6 gate/up half-C, T11 fp16 SiLU-mul, T2
    //    down fp32 C) — the chain verbatim in [`moe_shared_row_into`].
    //    Unreachable with the armed T5 branch above (it returned — the
    //    merge carried this row); the reference tail keeps the HF add.
    let gsig = moe_shared_row_into(moe, x, d, si, gate, up, hidden, down);
    if crate::qwen4_moe::moe_debug_armed() {
        let acc_n: f32 = acc.iter().map(|v| v * v).sum::<f32>().sqrt();
        let sh_n: f32 = down.iter().map(|v| v * v).sum::<f32>().sqrt();
        let out_n: f32 = acc
            .iter()
            .zip(down.iter())
            .map(|(a, s)| (a + gsig * s) * (a + gsig * s))
            .sum::<f32>()
            .sqrt();
        let x_n: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        println!(
            "[moe-debug-sum] x_norm={x_n:.4} routed_norm={acc_n:.4} shared_out_norm={sh_n:.4} gsig={gsig:.6} final_norm={out_n:.4}"
        );
        // Direction-resolved sensitivity probe (issue-1305 T3): the DC
        // probe measured amplification <= 1 along the all-ones direction
        // only; the real engine divergence direction is arbitrary. Perturb
        // along deterministic pseudo-random unit directions at the
        // realistic magnitude classes and report the output response.
        if crate::qwen4_moe::moe_debug_probe_layer() == Some(22) {
            let mut seed = 0x9E3779B9u64;
            let mut next = move || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            for dir_i in 0..4u64 {
                let mut dir: Vec<f32> = (0..d)
                    .map(|_| (next() % 2001) as f32 / 1000.0 - 1.0)
                    .collect();
                let dn: f32 = dir.iter().map(|v| v * v).sum::<f32>().sqrt();
                for v in dir.iter_mut() {
                    *v /= dn;
                }
                for rel in [1e-4f32, 1e-3, 1e-2, 5e-2, 1.3e-1] {
                    let xp: Vec<f32> = x
                        .iter()
                        .zip(dir.iter())
                        .map(|(xi, di)| xi + rel * x_n * di)
                        .collect();
                    let mut g2 = vec![0.0f32; mi];
                    let mut u2 = vec![0.0f32; mi];
                    let mut h2 = vec![0.0f32; mi];
                    let mut d2 = vec![0.0f32; d];
                    let mut acc2 = vec![0.0f32; d];
                    for slot in 0..k {
                        let e = top_idx[slot];
                        let wgt = top_vals[slot];
                        let rows = moe.experts.expert_rows(e).expect("probe rows");
                        matvec(&mut g2, rows.gate(), &xp, d);
                        matvec(&mut u2, rows.up(), &xp, d);
                        for i in 0..mi {
                            h2[i] = silu(g2[i]) * u2[i];
                        }
                        matvec(&mut d2, rows.down(), &h2, mi);
                        for i in 0..d {
                            acc2[i] += wgt * d2[i];
                        }
                    }
                    let n2: f32 = acc2.iter().map(|v| v * v).sum::<f32>().sqrt();
                    let cosd =
                        acc.iter().zip(acc2.iter()).map(|(a, b)| a * b).sum::<f32>() / (acc_n * n2);
                    println!(
                        "[moe-probe] dir{dir_i} rel={rel:.0e} routed_norm={n2:.4} rel_swing={:.3e} cos={cosd:.4}",
                        (n2 - acc_n).abs() / acc_n
                    );
                }
            }
        }
    }
    for i in 0..d {
        out[i] = acc[i] + gsig * down[i];
    }
    Ok(())
}

/// Top-k of `scores` into `sel` as `(score, index)` descending by score —
/// ties resolve to the LOWEST index (the pinned law).
fn select_top_k(scores: &[f32], k: usize, sel: &mut Vec<(f32, usize)>) {
    sel.clear();
    for (i, &s) in scores.iter().enumerate() {
        if sel.len() < k {
            let pos = sel.partition_point(|&(gs, _): &(f32, usize)| gs >= s);
            sel.insert(pos, (s, i));
        } else if s > sel[k - 1].0 {
            let pos = sel.partition_point(|&(gs, _): &(f32, usize)| gs >= s);
            sel.insert(pos, (s, i));
            sel.pop();
        }
    }
}

// ---------------------------------------------------------------------------
// GDN layer (the qwen4 flavor)
// ---------------------------------------------------------------------------

/// One GDN decode step. Same skeleton as the substrate's
/// `forward_deltanet_layer` (projection → conv → gates → expand+norm →
/// recurrence → gated norm → out-proj) with the two qwen4 deltas: the
/// SIGMOID output gate and the INTERLEAVED head expansion with the eps'd
/// l2norm (see the module header). Consumes the substrate's public kernels.
#[allow(clippy::too_many_arguments)]
fn gdn_forward(
    cfg: &Qwen4TextConfig,
    layer: &Qwen4GdnLayer,
    state: &mut GdnState,
    qkv: &mut [f32],
    z: &mut [f32],
    ab: &mut [f32],
    q_exp: &mut [f32],
    k_exp: &mut [f32],
    beta: &mut [f32],
    decay: &mut [f32],
    gdn_out: &mut [f32],
    x: &[f32],
    out: &mut [f32],
) {
    let d = cfg.hidden_size;
    let n_k = cfg.linear_num_key_heads;
    let n_v = cfg.linear_num_value_heads;
    let kd = cfg.linear_key_head_dim;
    let vd = cfg.linear_value_head_dim;
    let kernel = cfg.linear_conv_kernel_dim;
    let conv_dim = (2 * n_k + n_v) * kd;
    let v_dim = n_v * vd;

    // 1. Projections — the vendor T6 arm when armed: the fused qkv/z mgemm
    //    (the conv input stays fp32 — the fused epilogue never materializes
    //    a rounded qkv, so the reference's bf16 pre-round is deliberately
    //    NOT applied on this path), the conv1d fused into the epilogue
    //    (conv_out bf16 + the state window shift in one step), and `s_z` as
    //    the fp32 C store; else the reference matvecs + bf16 pre-round +
    //    the substrate conv.
    match &layer.vendor_gdn_bundle {
        Some(bundle) => {
            let x16: Vec<half::f16> = x.iter().map(|&v| half::f16::from_f32(v)).collect();
            let outs = bundle.forward(&x16);
            vendor_conv1d_fused_into(
                &mut qkv[..conv_dim],
                &outs[0],
                &layer.conv1d,
                &mut state.conv,
                conv_dim,
                kernel,
            );
            debug_assert_eq!(outs[1].len(), z.len(), "vendor z width");
            z.copy_from_slice(&outs[1]);
        }
        None => {
            matvec(qkv, &layer.in_proj_qkv, x, d);
            matvec(z, &layer.in_proj_z, x, d);

            // 1b. The oracle's qkv is a BF16 tensor from the projection onward
            //    (gdn.cu takes `const bfloat16* mixed_qkv`; the conv kernel consumes
            //    the same bf16 values and the scan's q/k/v loads round-trip bf16).
            //    Ours rounds qkv through bf16 here — before conv and scan (issue
            //    1305 T3, the oracle-is-authority law).
            for q in qkv[..conv_dim].iter_mut() {
                *q = half::bf16::from_f32(*q).to_f32();
            }

            // 2. Depthwise causal conv + silu (the substrate kernel updates the
            //    window in place).
            crate::deltanet::forward::causal_conv1d_update(
                qkv,
                &layer.conv1d,
                &mut state.conv,
                conv_dim,
                kernel,
            );
            // The oracle's conv window is a bf16 TENSOR (GDNLayerState.conv_state,
            // gated_delta_net.py L286-288 — dtype = torch.bfloat16 unconditionally):
            // every window write/read rounds through bf16. Ours must too (issue 1305
            // T3, the state-precision law — the oracle is the authority).
            for c in state.conv.iter_mut() {
                *c = half::bf16::from_f32(*c).to_f32();
            }
        }
    }
    // 3–7. Split → gates → head expansion → the scan → the gated norm.
    //
    // The vendor stage-3 arm (plan 643) when the lane is armed AND the
    // shapes select the kernel_128 V_SPLIT=4 posture (the launcher's own
    // gate: bsz 1, kd ≤ 128, vd == 128, n_v ≤ 64): T8's rows kernel (beta/g
    // gates), T9's scan_body_128 step, T10's gated RMSNorm. Armed +
    // ineligible REFUSES (an offline parity lane never silently falls back
    // — the armed posture promises the vendor numerics). Else the reference
    // chain, byte-identical to pre-stage-3 boots.
    let stage3_shapes =
        cfg.linear_key_head_dim == 128 && cfg.linear_value_head_dim == 128 && n_v <= 64;
    if vendor_numerics_armed() {
        assert!(
            stage3_shapes,
            "vendor stage-3 armed but the shapes miss the kernel_128 V_SPLIT=4 posture \
             (kd {}, vd {}, n_v {}) — the lane refuses, never silently falls back",
            cfg.linear_key_head_dim, cfg.linear_value_head_dim, n_v,
        );
        // T8 (gdn_ba_gate_gemv_rows_kernel<1>): x consumed through fp16 (the
        // block input's half static), the packed [b; a] rows, no bias, beta
        // bf16-RN + g fp32. `decay` carries the log-decay g from here on.
        let x16: Vec<half::f16> = x.iter().map(|&v| half::f16::from_f32(v)).collect();
        let b16: Vec<half::f16> = layer
            .in_proj_b
            .iter()
            .map(|&v| half::f16::from_f32(v))
            .collect();
        let a16: Vec<half::f16> = layer
            .in_proj_a
            .iter()
            .map(|&v| half::f16::from_f32(v))
            .collect();
        vendor_ba_gate_into(
            beta,
            decay,
            &x16,
            &b16,
            &a16,
            &layer.dt_bias,
            &layer.a_log_raw,
            n_v,
            d,
        );
        // T9 (scan_body_128<V_SPLIT=4>): q/k/v from the bf16 conv_out, one
        // step, RZ bf16 out + RN-half state. scale = 1/sqrtf(kd) — the host
        // fp32 spelling (gdn.cu:1161).
        let scale = 1.0f32 / (kd as f32).sqrt();
        vendor_scan_128_step_into(gdn_out, qkv, beta, decay, &mut state.ssm, n_k, n_v, scale);
        // T10 (gated_rms_norm_kernel<32, half, bf16, float>): x = the T9
        // bf16 out (read-before-write per element — the vendor's y is a
        // separate static, ours reuses gdn_out in place), gate = z (the
        // fp32 s_z), out half-RN (feeds o_proj as half — the
        // vendor_site_forward_into fp16 cast reads it exactly). eps arrives
        // as a C++ float — the f32 rounding IS the vendor's.
        vendor_gated_rmsnorm_into(gdn_out, &layer.norm, z, cfg.rms_norm_eps as f32, n_v, vd);
    } else {
        matvec(&mut ab[..n_v], &layer.in_proj_a, x, d);
        matvec(&mut ab[n_v..2 * n_v], &layer.in_proj_b, x, d);

        // 3. Split post-conv q | k | v.
        let q_slice = &qkv[..n_k * kd];
        let k_slice = &qkv[n_k * kd..2 * n_k * kd];
        let v_slice = &qkv[2 * n_k * kd..2 * n_k * kd + v_dim];

        // 4. Gates: β = σ(b); decay = exp(a_log · softplus(a + dt_bias)) —
        //    `a_log` ALREADY carries −exp(A_log_raw) (the loader law). The
        //    oracle's beta tensor is bf16 (kernel load `__bfloat162float(beta
        //    [head])`), g f32 (`spec_g` torch.float) — β rounds through bf16.
        for h in 0..n_v {
            beta[h] = half::bf16::from_f32(fast_sigmoid(ab[n_v + h])).to_f32();
            let a_val = ab[h] + layer.dt_bias[h];
            decay[h] = (layer.a_log[h] * softplus(a_val)).exp();
        }

        // 5. Head expansion (INTERLEAVED, eps'd l2norm — the qwen4 law) on the
        //    bf16-rounded q/k (the kernel normalizes the bf16-loaded values).
        let repeat = n_v / n_k;
        l2norm_interleave_into(q_slice, n_k, kd, repeat, q_exp);
        l2norm_interleave_into(k_slice, n_k, kd, repeat, k_exp);

        // 6. The gated delta-rule recurrence — the EXLLAMAV3 association order
        //    (raw-state dot, scalar-decay — issue 1305 T3 bench-1322 diagnosis;
        //    the llama.cpp order stays pinned for the existing consumers).
        crate::deltanet::forward::gated_deltanet_step_par_inplace_rawdot(
            q_exp,
            k_exp,
            v_slice,
            &mut state.ssm,
            beta,
            decay,
            n_v,
            kd,
            vd,
            gdn_out,
        );
        // The oracle's recurrence state is an FP16 TENSOR (GDNLayerState
        // default `state_dtype = torch.float` is OVERRIDDEN by the Cache
        // constructor's `recurrent_dtype: torch.dtype = torch.half` —
        // cache.py L106 + L186; the oracle script builds Cache() bare, so the
        // state pool is fp16). Every state write/read rounds through fp16 —
        // the delta rule amplifies the f32-vs-f16 state difference step over
        // step (the measured accumulating fingerprint). Ours must too (issue
        // 1305 T3, the state-precision law).
        for s in state.ssm.iter_mut() {
            *s = half::f16::from_f32(*s).to_f32();
        }

        // 7. Gated norm: per-head RMSNorm with the PLAIN gamma, then × σ(z) —
        //    the qwen4 sigmoid gate (`output_gate_type = "sigmoid"`).
        for h in 0..n_v {
            rmsnorm_with_gamma_eps(
                &mut gdn_out[h * vd..(h + 1) * vd],
                &layer.norm,
                cfg.rms_norm_eps,
            );
        }
        for (o, &zv) in gdn_out[..v_dim].iter_mut().zip(&z[..v_dim]) {
            *o *= fast_sigmoid(zv);
        }
    }

    // 8. Output projection — the vendor-exact T2 arm when armed (fp32 C;
    // the census call-site map's GDN out_proj row), else the reference.
    match &layer.vendor_out_proj {
        Some(vl) => vendor_site_forward_into(out, vl, gdn_out, false),
        None => matvec(out, &layer.out_proj, gdn_out, v_dim),
    }
}

// ---------------------------------------------------------------------------
// The token forward
// ---------------------------------------------------------------------------

/// The parity-attribution trace sink: `(site, layer_index, stream_stack)`.
pub type ForwardTraceSink<'a> = dyn FnMut(&'static str, usize, &[f32]) + 'a;

impl Qwen4ModelWeights {
    /// One decode step: embedding → hc stream stack → layers → final mixer →
    /// LM head. Writes logits (`[vocab]`) to `logits`; `state.pos` advances
    /// and the PLE ring shifts in the consumed token.
    ///
    /// Refuses loud past the state's `max_positions` bound (the bounded-cache
    /// law: the run length is declared at state construction).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_token_into(
        &self,
        cfg: &Qwen4TextConfig,
        state: &mut Qwen4DecodeState,
        scratch: &mut Qwen4ForwardScratch,
        rope: &RopeFreqTable,
        token: usize,
        logits: &mut [f32],
    ) -> Result<(), String> {
        self.forward_token_impl(cfg, state, scratch, rope, token, logits, None)
    }

    /// [`forward_token_into`] with a per-site hidden-state trace sink (the
    /// issue-1305 T3 parity-attribution lane). The sink receives
    /// `(site, layer_index, stream_stack)` at each pipeline site — `embed`
    /// (post hc expand), `ple` / `attn` / `moe` (per layer, post
    /// re-injection), `final` (the collapsed pre-head stream). One closure,
    /// zero allocation.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_token_trace_into(
        &self,
        cfg: &Qwen4TextConfig,
        state: &mut Qwen4DecodeState,
        scratch: &mut Qwen4ForwardScratch,
        rope: &RopeFreqTable,
        token: usize,
        logits: &mut [f32],
        mut sink: impl FnMut(&'static str, usize, &[f32]),
    ) -> Result<(), String> {
        self.forward_token_impl(cfg, state, scratch, rope, token, logits, Some(&mut sink))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_token_impl(
        &self,
        cfg: &Qwen4TextConfig,
        state: &mut Qwen4DecodeState,
        scratch: &mut Qwen4ForwardScratch,
        rope: &RopeFreqTable,
        token: usize,
        logits: &mut [f32],
        mut trace: Option<&mut ForwardTraceSink<'_>>,
    ) -> Result<(), String> {
        let d = cfg.hidden_size;
        let hc = cfg.hc_count;
        if state.pos >= state.max_positions() {
            return Err(format!(
                "decode position {} past the state's max_positions {} — construct the \
                 state with a larger bound (issue 929 bounded-cache law)",
                state.pos,
                state.max_positions()
            ));
        }
        if logits.len() != cfg.vocab_size {
            return Err(format!(
                "logits buffer {} != vocab {}",
                logits.len(),
                cfg.vocab_size
            ));
        }
        if token >= cfg.vocab_size {
            return Err(format!("token {token} out of vocab {}", cfg.vocab_size));
        }
        let pos = state.pos;

        // 1. Embed, then repeat across the hc streams.
        let e_off = token * d;
        let emb = &self.embed[e_off..e_off + d];
        for c in 0..hc {
            scratch.streams[c * d..(c + 1) * d].copy_from_slice(emb);
        }
        if let Some(sink) = trace.as_mut() {
            (*sink)("embed", 0, &scratch.streams);
        }

        // 2. The layers.
        let mut gdn_i = 0usize;
        let mut qsa_i = 0usize;
        for (li, layer) in self.layers.iter().enumerate() {
            // PLE adds into the streams ahead of the attention site.
            if layer.ple.is_some() {
                let (table, ple_w, ple_scratch, conv) = match (
                    self.ngram_table.as_ref(),
                    &layer.ple,
                    scratch.ple_scratch.as_mut(),
                    state.ple_conv.as_mut(),
                ) {
                    (Some(t), Some(w), Some(s), Some(c)) => (t, w, s, c),
                    _ => {
                        return Err(format!(
                            "layer {li}: PLE armed but a table/weights/scratch/state half is \
                             missing"
                        ));
                    }
                };
                forward_ple_step(
                    cfg,
                    ple_w,
                    table,
                    ple_scratch,
                    &state.ple_ctx,
                    token as i64,
                    conv,
                    &mut scratch.streams,
                )?;
                if let Some(sink) = trace.as_mut() {
                    (*sink)("ple", li, &scratch.streams);
                }
            }

            // — attention site —
            hc_mix(
                cfg,
                &layer.attn_hc,
                &scratch.streams,
                &mut scratch.hc_normed,
                &mut scratch.hc_gate_t,
                &mut scratch.hc_gate_w,
                &mut scratch.hc_inject,
                &mut scratch.hc_mixed,
            );
            match layer.kind {
                Qwen4LayerKind::Gdn => {
                    let g = layer.gdn.as_ref().ok_or("gdn weights missing")?;
                    let st = &mut state.gdn[gdn_i];
                    gdn_i += 1;
                    gdn_forward(
                        cfg,
                        g,
                        st,
                        &mut scratch.gdn_qkv,
                        &mut scratch.gdn_z,
                        &mut scratch.gdn_ab,
                        &mut scratch.gdn_q_exp,
                        &mut scratch.gdn_k_exp,
                        &mut scratch.gdn_beta,
                        &mut scratch.gdn_decay,
                        &mut scratch.gdn_out,
                        &scratch.hc_mixed,
                        &mut scratch.layer_out,
                    );
                }
                Qwen4LayerKind::Qsa => {
                    let q = layer.qsa.as_ref().ok_or("qsa weights missing")?;
                    let st = &mut state.qsa[qsa_i];
                    qsa_i += 1;
                    forward_qsa_step(
                        cfg,
                        q,
                        st,
                        &mut scratch.qsa_scratch,
                        rope,
                        &scratch.hc_mixed,
                        pos,
                        &mut scratch.layer_out,
                    );
                }
            }
            // Re-injection against the RAW stream stack (HF's `hyper_input`).
            // Armed (plan 643 stage 4): the fold spelling `fmaf(ph, y, s)` —
            // the deferred-apply form the next linked mix folds (the A3
            // bit-invariance law). The reference keeps its own mul+add
            // spelling (the unarmed bytes are pinned).
            for c in 0..hc {
                let pc = scratch.hc_inject[c];
                if vendor_numerics_armed() {
                    for i in 0..d {
                        let idx = c * d + i;
                        scratch.streams[idx] =
                            pc.mul_add(scratch.layer_out[i], scratch.streams[idx]);
                    }
                } else {
                    for i in 0..d {
                        scratch.streams[c * d + i] += pc * scratch.layer_out[i];
                    }
                }
            }
            if let Some(sink) = trace.as_mut() {
                (*sink)("attn", li, &scratch.streams);
            }

            // — MoE site —
            hc_mix(
                cfg,
                &layer.mlp_hc,
                &scratch.streams,
                &mut scratch.hc_normed,
                &mut scratch.hc_gate_t,
                &mut scratch.hc_gate_w,
                &mut scratch.hc_inject,
                &mut scratch.hc_mixed,
            );
            moe_forward(
                cfg,
                &layer.moe,
                &scratch.hc_mixed,
                &mut scratch.moe_logits,
                &mut scratch.moe_sel_pairs,
                &mut scratch.moe_top_vals,
                &mut scratch.moe_top_idx,
                &mut scratch.moe_gate,
                &mut scratch.moe_up,
                &mut scratch.moe_hidden,
                &mut scratch.moe_down,
                &mut scratch.moe_acc,
                &mut scratch.layer_out,
            )?;
            // Re-injection against the RAW stream stack. Armed: the fold
            // spelling, EXCEPT at the flush boundary — the PLE breaks the
            // hc chain (link_sites law), so the injection preceding a
            // PLE-carrying layer runs the vendor's IMMEDIATE hc_apply
            // form (plain mul + add — deliberately NOT the fold's fma;
            // hc_mix.cu:1725-1741). The PLE of layer li runs ahead of
            // layer li's attention, so the boundary here is the next
            // layer's ple module.
            let mlp_flush = self
                .layers
                .get(li + 1)
                .is_some_and(|next| next.ple.is_some());
            for c in 0..hc {
                let pc = scratch.hc_inject[c];
                if vendor_numerics_armed() && !mlp_flush {
                    for i in 0..d {
                        let idx = c * d + i;
                        scratch.streams[idx] =
                            pc.mul_add(scratch.layer_out[i], scratch.streams[idx]);
                    }
                } else if vendor_numerics_armed() {
                    // the immediate hc_apply flush form
                    for i in 0..d {
                        let o = pc * scratch.layer_out[i];
                        scratch.streams[c * d + i] += o;
                    }
                } else {
                    for i in 0..d {
                        scratch.streams[c * d + i] += pc * scratch.layer_out[i];
                    }
                }
            }
            if let Some(sink) = trace.as_mut() {
                (*sink)("moe", li, &scratch.streams);
            }
        }

        // 3. The final combine-less mixer, then the head.
        hc_mix(
            cfg,
            &self.final_mixer,
            &scratch.streams,
            &mut scratch.hc_normed,
            &mut scratch.hc_gate_t,
            &mut scratch.hc_gate_w,
            &mut scratch.hc_inject,
            &mut scratch.hc_mixed,
        );
        if let Some(sink) = trace.as_mut() {
            (*sink)("final", 0, &scratch.hc_mixed);
        }
        // The vendor-exact T2 arm when armed (fp16 C — sig09, the EXL3 head
        // rides the plain ladder at decode), else the reference.
        match &self.vendor_lm_head {
            Some(vl) => vendor_site_forward_into(logits, vl, &scratch.hc_mixed, true),
            None => matvec(logits, &self.lm_head, &scratch.hc_mixed, d),
        }

        // 4. Advance the clocks: the PLE ring shifts in the consumed token.
        state.ple_ctx = [state.ple_ctx[1], token as i64];
        state.pos += 1;
        Ok(())
    }

    /// [`forward_token_into`] with an owned logits buffer (the reference
    /// lane's convenience form).
    pub fn forward_token(
        &self,
        cfg: &Qwen4TextConfig,
        state: &mut Qwen4DecodeState,
        scratch: &mut Qwen4ForwardScratch,
        rope: &RopeFreqTable,
        token: usize,
    ) -> Result<Vec<f32>, String> {
        let mut logits = vec![0.0f32; cfg.vocab_size];
        self.forward_token_into(cfg, state, scratch, rope, token, &mut logits)?;
        Ok(logits)
    }
}

// ---------------------------------------------------------------------------
// In-module laws (the forward's own arithmetic, hand-checkable)
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// THE interleave law: source head j lands at dst heads [j·repeat,
    /// (j+1)·repeat) — not the substrate's tile. Head order after expansion
    /// for 2 sources × repeat 2: [h0, h0, h1, h1]; the eps'd l2norm applies
    /// to each source head once (dst copies share its bytes).
    #[test]
    fn head_expansion_is_interleave_not_tile() {
        let src = vec![3.0f32, 4.0, 0.0, 0.0]; // |h0| = 5, |h1| = 0
        let mut dst = vec![0.0f32; 4 * 2];
        l2norm_interleave_into(&src, 2, 2, 2, &mut dst);
        let inv0 = 1.0 / (25.0f32 + 1e-6).sqrt();
        // dst heads: [h0', h0', h1', h1'] (h1 zero stays zero through the eps
        // normalize: 0 · inv = 0).
        for (head, want) in [(0, [3.0 * inv0, 4.0 * inv0]), (1, [3.0 * inv0, 4.0 * inv0])] {
            assert_eq!(dst[head * 2], want[0]);
            assert_eq!(dst[head * 2 + 1], want[1]);
        }
        assert_eq!(dst[4], 0.0);
        assert_eq!(dst[5], 0.0);
        assert_eq!(dst[6], 0.0);
        assert_eq!(dst[7], 0.0);
    }

    /// The pinned tie law: equal scores keep the LOWEST index, and the
    /// selection is descending by score.
    #[test]
    fn top_k_ties_break_to_the_lowest_index() {
        let scores = [0.3f32, 0.9, 0.3, 0.9, 0.1];
        let mut sel = Vec::new();
        select_top_k(&scores, 3, &mut sel);
        // Descending: 0.9 (idx 1), 0.9 (idx 3), 0.3 (idx 0 — the first 0.3,
        // NOT idx 2).
        assert_eq!(sel[0], (0.9, 1));
        assert_eq!(sel[1], (0.9, 3));
        assert_eq!(sel[2], (0.3, 0));
    }

    /// The 1-centered norm: `x · rsqrt(mean(x²) + eps) · (1 + w)` — with a
    /// zero raw gamma the output is the pure normalized vector; a raw gamma
    /// of 1 scales by 2.
    #[test]
    fn rmsnorm_1centered_law() {
        let eps = 1e-6f64;
        // mean(2², 2²) = 4 → inv = 1/sqrt(4 + 1e-6); zero gamma = identity
        // scale.
        let mut x = vec![2.0f32, 2.0];
        rmsnorm_1centered(&mut x, &[0.0, 0.0], eps);
        let want = 2.0 / (4.0f32 + 1e-6f32).sqrt();
        assert_eq!(x[0], want);
        assert_eq!(x[1], want);
        // gamma raw 1 → ×2.
        let mut x = vec![2.0f32, 2.0];
        rmsnorm_1centered(&mut x, &[1.0, 1.0], eps);
        assert_eq!(x[0], want * 2.0);
    }

    /// The gated-residual mix on a hand case (hc 2, hidden 2, rank 1):
    /// with zero mix weights the gate w = σ(σ(0)·0…) — down output 0 → silu 0
    /// → up output 0 → w = σ(0) = 0.5 for every element, so mixed = mean of
    /// the normed streams; with inject weights zero, post = 2σ(0) = 1.
    #[test]
    fn hc_mix_zero_weights_mean_of_normed_and_unit_inject() {
        // The hand case shrinks the streams to 2×2 while keeping the shared
        // fixture's other geometry irrelevant (unused fields stay at shell
        // values).
        let cfg = Qwen4TextConfig {
            hidden_size: 2,
            hc_count: 2,
            hc_lowrank: 1,
            ..fixture_cfg()
        };
        let hc = Qwen4Hc {
            hc_norm: vec![0.0; 4],
            mix_down: vec![0.0; 4],
            mix_up: vec![0.0; 4],
            inject: Some(vec![0.0; 2 * 4]),
            vendor_hc: None,
        };
        let streams = [1.0f32, 1.0, 3.0, -3.0];
        let mut normed = vec![0.0; 4];
        let mut t = vec![0.0; 1];
        let mut w = vec![0.0; 4];
        let mut post = vec![0.0; 2];
        let mut mixed = vec![0.0; 2];
        hc_mix(
            &cfg,
            &hc,
            &streams,
            &mut normed,
            &mut t,
            &mut w,
            &mut post,
            &mut mixed,
        );
        // Stream 0: mean(1,1) = 1 → normed 1·rsqrt(1+eps)·(1+0) each.
        // Stream 1: mean(9,9) = 9 → normed ±3/3 with the same eps slip.
        let inv1 = 1.0 / (1.0f32 + 1e-6f32).sqrt();
        let inv9 = 1.0 / (9.0f32 + 1e-6f32).sqrt();
        assert_eq!(normed[0], inv1);
        assert_eq!(normed[1], inv1);
        assert_eq!(normed[2], 3.0 * inv9);
        assert_eq!(normed[3], -3.0 * inv9);
        // w = 0.5 everywhere: mixed = mean_c(0.5 ⊙ normed_c).
        assert_eq!(mixed[0], (0.5 * inv1 + 0.5 * 3.0 * inv9) / 2.0);
        assert_eq!(mixed[1], (0.5 * inv1 - 0.5 * 3.0 * inv9) / 2.0);
        // post = 2σ(0) = 1 per stream.
        assert_eq!(post[0], 1.0);
        assert_eq!(post[1], 1.0);
    }

    /// MoE: the routing weights follow the ORACLE's semantics (exllamav3
    /// `routing_std`): top-k on raw logits, softmax over the selection only,
    /// each weight fp16-rounded — so the sum sits within the fp16 rounding
    /// of 1 (the kernel's own weights don't sum to exactly 1 either); a
    /// router row aligned with one expert's input direction routes there;
    /// the shared gate is a scalar sigmoid.
    #[test]
    fn moe_routes_and_renormalizes() {
        let (cfg, moe, x) = moe_fixture();
        let mut logits = vec![0.0; cfg.num_experts];
        let mut sel = Vec::new();
        let mut top_vals = vec![0.0; cfg.num_experts_per_tok];
        let mut top_idx = vec![0usize; cfg.num_experts_per_tok];
        let mi = cfg
            .moe_intermediate_size
            .max(cfg.shared_expert_intermediate_size);
        let mut gate = vec![0.0; mi];
        let mut up = vec![0.0; mi];
        let mut hidden = vec![0.0; mi];
        let mut down = vec![0.0; cfg.hidden_size];
        let mut acc = vec![0.0; cfg.hidden_size];
        let mut out = vec![0.0; cfg.hidden_size];
        moe_forward(
            &cfg,
            &moe,
            &x,
            &mut logits,
            &mut sel,
            &mut top_vals,
            &mut top_idx,
            &mut gate,
            &mut up,
            &mut hidden,
            &mut down,
            &mut acc,
            &mut out,
        )
        .unwrap();
        // The fp16-rounded weights sum to 1 within the fp16 band (each
        // weight carries one fp16 rounding — the oracle's
        // __float2half_rn(e)/sum contract; the sum is not exactly 1).
        let wsum: f32 = top_vals.iter().sum();
        assert!(
            (wsum - 1.0).abs() < 1e-2,
            "top-k weights renormalize (fp16 band): {wsum}"
        );
        // The aligned expert ranks first.
        assert_eq!(top_idx[0], 2, "the aligned expert routes first");
        // And the top weight is the largest probability: the aligned row's
        // logit dominates the fixture's random ones by construction.
        assert!(top_vals[0] > top_vals[1]);
    }

    /// The shared fixture config — a scaled-down Qwen4 exercising every
    /// piece (interleaved GDN 2k→4v heads, QSA with a tight indexer budget,
    /// 4-expert MoE, hc-4 streams, PLE on block 1; the gates test carries the
    /// same shapes as JSON through the strict decoder).
    /// `pub(crate)` so the sibling modules' test mods consume one builder.
    pub(crate) fn fixture_cfg() -> Qwen4TextConfig {
        Qwen4TextConfig {
            hidden_size: 64,
            num_hidden_layers: 4,
            layer_types: vec![
                Qwen4LayerKind::Gdn,
                Qwen4LayerKind::Gdn,
                Qwen4LayerKind::Qsa,
                Qwen4LayerKind::Gdn,
            ],
            // 2 GDN + 1 QSA per 3 blocks on the fixture (the consistency
            // law the strict decoder enforces: full at (i+1) % interval).
            full_attention_interval: 3,
            vocab_size: 96,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: false,
            max_position_embeddings: 4096,
            attention_bias: false,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 32,
            partial_rotary_factor: 0.25, // rotary 8
            rope_theta: 1e7,
            mrope_section: [2, 1, 1], // sum 4 = rotary/2
            indexer_n_heads: 2,
            indexer_kv_heads: 1,
            indexer_head_dim: 8,
            indexer_budget: 8,
            indexer_compress_ratio: 4,
            linear_num_key_heads: 2,
            linear_num_value_heads: 4,
            linear_key_head_dim: 8,
            linear_value_head_dim: 8,
            linear_conv_kernel_dim: 4,
            output_gate_type: "sigmoid".to_string(),
            mamba_ssm_dtype: "float32".to_string(),
            num_experts: 4,
            num_experts_per_tok: 2,
            moe_intermediate_size: 16,
            shared_expert_intermediate_size: 16,
            router_aux_loss_coef: 1e-3,
            norm_topk_prob: true,
            hc_count: 4,
            hc_lowrank: 8,
            ple_layer_ids: vec![2], // 1-based: block 1 (a GDN block)
            ple_embed_dim: 64,      // 4 heads × row_dim 16 (the format law: 16-multiple)
            ple_conv_kernel_size: 4,
            ngram_size: 3,
            ngram_vocab_size_base: 100,
            heads_per_ngram: 2,
            split_ngram_parts: 8,
            make_ngram_vocab_size_divisible_by: 64,
            mtp_num_hidden_layers: 0,
            mtp_use_dedicated_embeddings: false,
            mtp_hybrid: true,
            mtp_layer_types: Vec::new(),
            eos_token_id: 42,
        }
    }

    fn moe_fixture() -> (Qwen4TextConfig, Qwen4MoeLayer, Vec<f32>) {
        let mut cfg = fixture_cfg();
        cfg.hidden_size = 4;
        cfg.num_experts = 4;
        cfg.num_experts_per_tok = 2;
        cfg.moe_intermediate_size = 4;
        cfg.shared_expert_intermediate_size = 4;
        let x = vec![1.0f32, -2.0, 0.5, 0.0];
        // Router: expert 2's row aligned with x (dot = 1+4+0.5 = 5.5);
        // the other rows are small noise.
        let mut router = vec![0.0f32; 4 * 4];
        router[2 * 4..3 * 4].copy_from_slice(&[0.5, -1.0, 0.25, 0.0]);
        let experts = ExpertStore::Dense(
            (0..4)
                .map(|_| Qwen4Expert {
                    gate_proj: vec![0.1; 4 * 4],
                    up_proj: vec![0.1; 4 * 4],
                    down_proj: vec![0.1; 4 * 4],
                })
                .collect(),
        );
        let moe = Qwen4MoeLayer {
            router,
            shared_gate: vec![0.3; 4],
            shared_gate_proj: vec![0.1; 4 * 4],
            shared_up_proj: vec![0.1; 4 * 4],
            shared_down_proj: vec![0.1; 4 * 4],
            experts,
            vendor_shared_down: None,
            vendor_shared_gu: None,
        };
        (cfg, moe, x)
    }
}
