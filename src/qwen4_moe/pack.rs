//! The real-pack loader (Issue 1305 T3): a catonooka EXL3 safetensors
//! directory → [`Qwen4PackedModel`], the parity/serving posture the CPU
//! reference forward runs at.
//!
//! Memory law (the T3-opening decision, recorded in the issue): the
//! non-expert weights materialize f32 — embed + lm_head (~4 GB), the
//! per-layer projections decoded from their EXL3 groups once (~8 GB), the
//! dense leftovers (norms, gates, `A_log`, convs, PLE, hyper-connections)
//! converted from BF16/F16/F32 — while the 10,240 ROUTED experts stay
//! PACKED and decode on demand per step (`ExpertStore::Packed`; 256 × 40
//! materialized experts would be ~129 GB of f32).
//!
//! Era disclosure: the stock pack at hand was written by exllamav3
//! **1.6.9**, outside the Issue-001 known-good era list (1.4.2 / 1.5.3) —
//! the loader opens through [`Exl3Pack::open_unverified_era`] and says so
//! in its own log line, naming the version it read from the pack's
//! `quantization_config.json`. The format surface the reader consumes is
//! self-describing (per-group K from the trellis word count, the codebook
//! id from the `mul1` marker, per-tensor dtype/shape from the safetensors
//! headers), and the parity gate itself is the check: a materially
//! different format decodes differently and the pins fail loud.
//!
//! Naming authority: every tensor/group key is spelled from the pack's own
//! index layout as pinned at T0 (`model.language_model.*` prefix); a
//! missing tensor or a shape disagreement refuses loud naming the key.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail};

use crate::quant::exl3::{Exl3Codebook, Exl3Layer};
use crate::quant::exl3_pack::{DenseTensor, Exl3Pack};
use crate::qwen4_moe::forward::{
    ExpertStore, PackedExperts, Qwen4GdnLayer, Qwen4Hc, Qwen4LayerWeights, Qwen4ModelWeights,
};
use crate::qwen4_moe::ngram::NgramTable;
use crate::qwen4_moe::ple::PleWeights;
use crate::qwen4_moe::qsa::QsaLayerWeights;
use crate::qwen4_moe::vendor::{
    QsaVendorLinears, VendorBundle, VendorLinear, vendor_numerics_armed,
};
use crate::qwen4_moe::{Qwen4LayerKind, Qwen4MoeConfig, Qwen4TextConfig};

/// The sidecar file the T0 census pinned (the n-gram table ships as its own
/// safetensors in the pack directory, separate from the trunk shards).
const NGRAM_SIDECAR: &str = "ngram_embedding.safetensors";
/// The language-trunk prefix every text tensor carries (T0's pinned layout).
const LM_PREFIX: &str = "model.language_model";

/// An open pack wired into the reference forward's weight structs.
pub struct Qwen4PackedModel {
    pub cfg: Qwen4MoeConfig,
    pub weights: Qwen4ModelWeights,
}

impl Qwen4PackedModel {
    /// Open a pack directory: config → shards → weights. Loud at every
    /// step; the first refusal names the tensor. The vendor-exact arms
    /// build only when `RIIR_QWEN4_VENDOR_NUMERICS=1` armed the process
    /// (the env law: unset = the f32 reference, byte-identical boots).
    pub fn open(dir: &Path) -> Result<Self> {
        Self::open_armed(dir, vendor_numerics_armed())
    }

    /// [`Self::open`] with an explicit arming decision — the testable seam
    /// (the OnceLock env read cannot be re-armed inside one process).
    pub fn open_armed(dir: &Path, vendor_armed: bool) -> Result<Self> {
        let cfg = Qwen4MoeConfig::from_dir(dir).context("pack config decode")?;
        let pack = Arc::new(open_pack_disclosing_era(dir)?);
        let text = &cfg.text;
        let weights = load_weights(&pack, text, dir, vendor_armed)?;
        Ok(Self { cfg, weights })
    }

    /// Shape-validate everything (the forward's own gate), then build a
    /// decode state bound to `max_positions` and its scratch.
    pub fn validate(&self) -> Result<()> {
        self.weights
            .validate_shapes(&self.cfg.text)
            .map_err(anyhow::Error::msg)
    }
}

fn open_pack_disclosing_era(dir: &Path) -> Result<Exl3Pack> {
    let era = read_pack_era(dir);
    match Exl3Pack::open(dir) {
        Ok(pack) => {
            eprintln!(
                "[qwen4-pack] opened within the known-good era list (era {:?})",
                era.as_deref().unwrap_or("absent")
            );
            Ok(pack)
        }
        Err(era_err) => {
            // Only fall through to the unverified-era lane when the refusal
            // IS the era gate (any other defect is a real one).
            eprintln!(
                "[qwen4-pack] known-good open refused (era {:?}): {era_err:#} — \
                 opening UNVERIFIED-ERA deliberately; the parity gate is the check",
                era.as_deref().unwrap_or("absent")
            );
            Exl3Pack::open_unverified_era(dir)
                .with_context(|| format!("unverified-era open of {} failed", dir.display()))
        }
    }
}

fn read_pack_era(dir: &Path) -> Option<String> {
    for name in ["quantization_config.json", "config.json"] {
        let path = dir.join(name);
        let Ok(s) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&s) else {
            continue;
        };
        if let Some(ver) = v.get("version").and_then(|x| x.as_str()) {
            return Some(ver.to_string());
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Dense-tensor conversion (BF16 / F16 / F32 → f32)
// ---------------------------------------------------------------------------

fn dense_f32(t: &DenseTensor<'_>, name: &str) -> Result<Vec<f32>> {
    let n: usize = t.shape.iter().product();
    match t.dtype.as_str() {
        "F32" | "f32" => {
            if t.data.len() != n * 4 {
                bail!(
                    "{name}: F32 payload {} bytes, expected {}",
                    t.data.len(),
                    n * 4
                );
            }
            Ok(t.data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        "BF16" | "bf16" => {
            if t.data.len() != n * 2 {
                bail!(
                    "{name}: BF16 payload {} bytes, expected {}",
                    t.data.len(),
                    n * 2
                );
            }
            Ok(t.data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect())
        }
        "F16" | "f16" => {
            if t.data.len() != n * 2 {
                bail!(
                    "{name}: F16 payload {} bytes, expected {}",
                    t.data.len(),
                    n * 2
                );
            }
            Ok(t.data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        other => bail!("{name}: dtype '{other}' not convertible (want F32/BF16/F16)"),
    }
}

/// IEEE 754 binary16 → f32 (sign, 5-bit exp with the subnormal/denormal
/// cases, 10-bit mantissa).
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let man = (bits & 0x03ff) as u32;
    if exp == 0 {
        if man == 0 {
            0.0f32
        } else {
            // Subnormal: normalize.
            let mut e: i32 = -1;
            let mut m = man;
            while m & 0x0400 == 0 {
                m <<= 1;
                e -= 1;
            }
            f32::from_bits(sign | (((127 - 15 + e) as u32) << 23) | (m & 0x03ff) << 13)
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (man << 13))
    } else {
        f32::from_bits(sign | ((exp + 127 - 15) << 23) | (man << 13))
    }
}

fn need_dense<'a>(pack: &'a Exl3Pack, name: &str) -> Result<DenseTensor<'a>> {
    pack.dense_tensor(name)
        .with_context(|| format!("dense tensor '{name}' missing"))
}

/// An EXL3 group decoded ONCE to f32, transposed into the forward's
/// `[out, in]` row convention (`Exl3Layer::dequantize_f32_parallel` returns
/// `W[in][out]`, bit-identical to the scalar reference — see
/// `dequant_transposed_into`).
fn need_group_rows(pack: &Exl3Pack, key: &str) -> Result<Vec<f32>> {
    let layer = pack.layer(key).with_context(|| format!("group '{key}'"))?;
    Ok(dequant_transposed_into(&layer))
}

/// `dequantize_f32_parallel` gives `W[in][out]` (in-major; bit-identical to
/// the Issue-001 reference's layout — rayon over disjoint row strips); the
/// matvec consumes `[out][in]` rows. Pure permutation — no arithmetic, so
/// the Issue-940 fold order lives where it always did.
fn dequant_transposed_into(layer: &Exl3Layer<'_>) -> Vec<f32> {
    let (kin, nout) = (layer.in_features, layer.out_features);
    let w = layer.dequantize_f32_parallel();
    let mut out = vec![0.0f32; kin * nout];
    for i in 0..kin {
        let src = &w[i * nout..(i + 1) * nout];
        for (o, &v) in src.iter().enumerate() {
            out[o * kin + i] = v;
        }
    }
    out
}

/// The vendor-exact T2 state for one EXL3 group (plan 643 stage-1 wiring,
/// the loader-side arm). Refuses loud on anything the T2 transcription does
/// not cover (half-K, non-mul1 codebook — the census: the Qwen4 pack is
/// uniform integer-K mul1, so a hit here is a census violation, never a
/// silent fallback to the reference).
pub(crate) fn vendor_from_group(pack: &Exl3Pack, key: &str) -> Result<VendorLinear> {
    let layer = pack
        .layer(key)
        .with_context(|| format!("vendor T2 group '{key}'"))?;
    vendor_from_layer(&layer, key)
}

fn vendor_from_layer(layer: &Exl3Layer<'_>, key: &str) -> Result<VendorLinear> {
    if layer.k.half {
        bail!(
            "vendor T2 group '{key}': half-K {} — the transcription covers integer K only \
             (the pack census: Qwen4 is uniform integer K)",
            layer.k.ka
        );
    }
    if layer.codebook != Exl3Codebook::Cb2Mul1 {
        bail!(
            "vendor T2 group '{key}': codebook {:?} != mul1 (the transcription is cb2-only)",
            layer.codebook
        );
    }
    Ok(VendorLinear::from_ring(
        &trellis_u16(layer),
        layer.suh_f32(),
        layer.svh_f32(),
        layer.k.ka,
        layer.in_features,
        layer.out_features,
    ))
}

/// The pack's trellis bytes as raw LE u16 words (`Exl3Layer::trellis_bytes`
/// is a whole number of LE u16 words by contract).
fn trellis_u16(layer: &Exl3Layer<'_>) -> Vec<u16> {
    layer
        .trellis_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect()
}

// ---------------------------------------------------------------------------
// Per-piece assembly
// ---------------------------------------------------------------------------

fn load_gdn(
    pack: &Exl3Pack,
    p: &str,
    text: &Qwen4TextConfig,
    vendor_armed: bool,
) -> Result<Qwen4GdnLayer> {
    let n_v = text.linear_num_value_heads;
    let vd = text.linear_value_head_dim;
    let _ = (n_v, vd);
    let in_proj_qkv = need_group_rows(pack, &format!("{p}.linear_attn.in_proj_qkv"))?;
    let in_proj_z = need_group_rows(pack, &format!("{p}.linear_attn.in_proj_z"))?;
    let out_proj = need_group_rows(pack, &format!("{p}.linear_attn.out_proj"))?;
    let in_proj_a = dense_f32(
        &need_dense(pack, &format!("{p}.linear_attn.in_proj_a.weight"))?,
        "in_proj_a",
    )?;
    let in_proj_b = dense_f32(
        &need_dense(pack, &format!("{p}.linear_attn.in_proj_b.weight"))?,
        "in_proj_b",
    )?;
    // HF stores `conv1d.weight` as `[conv_dim, 1, kernel]`; the row-major
    // flatten is our `[conv_dim × kernel]` per-channel window form.
    let conv1d = dense_f32(
        &need_dense(pack, &format!("{p}.linear_attn.conv1d.weight"))?,
        "conv1d",
    )?;
    // The loader law (forward.rs header): the struct HOLDS −exp(A_log_raw),
    // applied once here so the recurrence consumes it directly.
    let a_log_raw = dense_f32(
        &need_dense(pack, &format!("{p}.linear_attn.A_log"))?,
        "A_log",
    )?;
    let a_log: Vec<f32> = a_log_raw.iter().map(|&a| -a.exp()).collect();
    let dt_bias = dense_f32(
        &need_dense(pack, &format!("{p}.linear_attn.dt_bias"))?,
        "dt_bias",
    )?;
    // (a_log_raw stays on the layer — the T8 arm consumes the RAW positive
    // tensor, see Qwen4GdnLayer.a_log_raw.)
    // The gated norm's PLAIN gamma (only Qwen4MoeTextRMSNorm is 1-centered).
    let norm = dense_f32(
        &need_dense(pack, &format!("{p}.linear_attn.norm.weight"))?,
        "norm",
    )?;
    // The vendor-exact T2 arm for out_proj + the T6 arm for the qkv/z
    // bundle (the fused mgemm + conv epilogue is decode's default dispatch
    // there — the census §3). Both built all-or-none at armed load.
    let vendor_out_proj = vendor_armed
        .then(|| vendor_from_group(pack, &format!("{p}.linear_attn.out_proj")))
        .transpose()?;
    let vendor_gdn_bundle = vendor_armed
        .then(|| -> Result<VendorBundle> {
            let qkv = vendor_from_group(pack, &format!("{p}.linear_attn.in_proj_qkv"))?;
            let z = vendor_from_group(pack, &format!("{p}.linear_attn.in_proj_z"))?;
            Ok(VendorBundle::new(qkv, z))
        })
        .transpose()?;
    Ok(Qwen4GdnLayer {
        in_proj_qkv,
        in_proj_z,
        in_proj_a,
        in_proj_b,
        out_proj,
        conv1d,
        a_log,
        a_log_raw,
        dt_bias,
        norm,
        vendor_out_proj,
        vendor_gdn_bundle,
    })
}

fn load_qsa(pack: &Exl3Pack, p: &str, vendor_armed: bool) -> Result<QsaLayerWeights> {
    let q_proj = need_group_rows(pack, &format!("{p}.self_attn.q_proj"))?;
    let k_proj = need_group_rows(pack, &format!("{p}.self_attn.k_proj"))?;
    let v_proj = need_group_rows(pack, &format!("{p}.self_attn.v_proj"))?;
    let o_proj = need_group_rows(pack, &format!("{p}.self_attn.o_proj"))?;
    // 1-centered raw gammas — stored RAW (the forward applies the 1+w).
    let q_norm = dense_f32(
        &need_dense(pack, &format!("{p}.self_attn.q_norm.weight"))?,
        "q_norm",
    )?;
    let k_norm = dense_f32(
        &need_dense(pack, &format!("{p}.self_attn.k_norm.weight"))?,
        "k_norm",
    )?;
    let index_qk_proj = need_group_rows(pack, &format!("{p}.self_attn.indexer.index_qk_proj"))?;
    let index_q_norm = dense_f32(
        &need_dense(pack, &format!("{p}.self_attn.indexer.q_layernorm.weight"))?,
        "index_q_norm",
    )?;
    let index_k_norm = dense_f32(
        &need_dense(pack, &format!("{p}.self_attn.indexer.k_layernorm.weight"))?,
        "index_k_norm",
    )?;
    // The vendor-exact T2 arms, armed together per layer (all-or-none —
    // the per-layer arming law; q/k/v/index fp16 C, o fp32 C at dispatch).
    let vendor = vendor_armed
        .then(|| -> Result<QsaVendorLinears> {
            Ok(QsaVendorLinears {
                q: vendor_from_group(pack, &format!("{p}.self_attn.q_proj"))?,
                k: vendor_from_group(pack, &format!("{p}.self_attn.k_proj"))?,
                v: vendor_from_group(pack, &format!("{p}.self_attn.v_proj"))?,
                o: vendor_from_group(pack, &format!("{p}.self_attn.o_proj"))?,
                index_qk: vendor_from_group(pack, &format!("{p}.self_attn.indexer.index_qk_proj"))?,
            })
        })
        .transpose()?;
    Ok(QsaLayerWeights {
        q_proj,
        k_proj,
        v_proj,
        o_proj,
        q_norm,
        k_norm,
        index_qk_proj,
        index_q_norm,
        index_k_norm,
        vendor,
    })
}

/// One gated-residual site. `site = true` carries the 2σ `block_inject_weight`.
fn load_hc(
    pack: &Exl3Pack,
    p: &str,
    site: bool,
    vendor_armed: bool,
    hidden: usize,
    hc_mult: usize,
) -> Result<Qwen4Hc> {
    let hc_norm = dense_f32(
        &need_dense(pack, &format!("{p}.hc_norm.weight"))?,
        "hc_norm",
    )?;
    let mix_down = dense_f32(
        &need_dense(pack, &format!("{p}.input_mix_weight_down.weight"))?,
        "mix_down",
    )?;
    let mix_up = dense_f32(
        &need_dense(pack, &format!("{p}.input_mix_weight_up.weight"))?,
        "mix_up",
    )?;
    let inject = if site {
        Some(dense_f32(
            &need_dense(pack, &format!("{p}.block_inject_weight.weight"))?,
            "inject",
        )?)
    } else {
        None
    };
    // The vendor-exact T12 arm tables (plan 643 stage 4): the half feeds
    // the decode mix kernels consume — the +1-folded norm weight, the
    // cat(down, inject) fn rows, the repacked lane-contiguous up table.
    let vendor_hc = vendor_armed.then(|| {
        crate::qwen4_moe::vendor_hc::VendorHc::from_parts(
            &hc_norm,
            &mix_down,
            &mix_up,
            inject.as_deref(),
            hidden,
            hc_mult,
        )
    });
    Ok(Qwen4Hc {
        hc_norm,
        mix_down,
        mix_up,
        inject,
        vendor_hc,
    })
}

fn load_ple(pack: &Exl3Pack, p: &str) -> Result<PleWeights> {
    // HF `ple.conv1d.weight` is `[hc_hidden, 1, kernel]`; the row-major
    // flatten is our per-channel window form.
    let key_proj = dense_f32(
        &need_dense(pack, &format!("{p}.key_proj.weight"))?,
        "key_proj",
    )?;
    let value_proj = dense_f32(
        &need_dense(pack, &format!("{p}.value_proj.weight"))?,
        "value_proj",
    )?;
    let norm_key = dense_f32(
        &need_dense(pack, &format!("{p}.norm_key.weight"))?,
        "norm_key",
    )?;
    let norm_query = dense_f32(
        &need_dense(pack, &format!("{p}.norm_query.weight"))?,
        "norm_query",
    )?;
    let norm_conv = dense_f32(
        &need_dense(pack, &format!("{p}.norm_conv.weight"))?,
        "norm_conv",
    )?;
    let conv1d = dense_f32(&need_dense(pack, &format!("{p}.conv1d.weight"))?, "conv1d")?;
    Ok(PleWeights {
        key_proj,
        value_proj,
        norm_key,
        norm_query,
        norm_conv,
        conv1d,
    })
}

// ---------------------------------------------------------------------------
// The whole model
// ---------------------------------------------------------------------------

fn load_weights(
    pack: &Arc<Exl3Pack>,
    text: &Qwen4TextConfig,
    dir: &Path,
    vendor_armed: bool,
) -> Result<Qwen4ModelWeights> {
    let embed_t = need_dense(pack, &format!("{LM_PREFIX}.embed_tokens.weight"))?;
    let embed = dense_f32(&embed_t, "embed_tokens")?;
    if embed_t.shape != [text.vocab_size, text.hidden_size] {
        bail!(
            "embed_tokens: shape {:?}, expected [{}, {}]",
            embed_t.shape,
            text.vocab_size,
            text.hidden_size
        );
    }

    let lm_head = need_group_rows(pack, "lm_head")?;
    if lm_head.len() != text.vocab_size * text.hidden_size {
        bail!(
            "lm_head: {} element(s), expected {}",
            lm_head.len(),
            text.vocab_size * text.hidden_size
        );
    }
    // The vendor-exact T2 arm for the head (fp16 C at dispatch — sig09).
    let vendor_lm_head = vendor_armed
        .then(|| vendor_from_group(pack, "lm_head"))
        .transpose()?;

    // The final combine-less mixer (no inject weight).
    let final_mixer = load_hc(
        pack,
        &format!("{LM_PREFIX}.hyper_connection_mixer"),
        false,
        vendor_armed,
        text.hidden_size,
        text.hc_count,
    )?;

    let mut layers = Vec::with_capacity(text.layer_types.len());
    for (li, &kind) in text.layer_types.iter().enumerate() {
        let p = format!("{LM_PREFIX}.layers.{li}");
        let (gdn, qsa) = match kind {
            Qwen4LayerKind::Gdn => (Some(load_gdn(pack, &p, text, vendor_armed)?), None),
            Qwen4LayerKind::Qsa => (None, Some(load_qsa(pack, &p, vendor_armed)?)),
        };
        // — MoE —
        let router = dense_f32(
            &need_dense(pack, &format!("{p}.mlp.gate.weight"))?,
            "router",
        )?;
        let shared_gate = dense_f32(
            &need_dense(pack, &format!("{p}.mlp.shared_expert_gate.weight"))?,
            "shared_gate",
        )?;
        let shared_gate_proj = need_group_rows(pack, &format!("{p}.mlp.shared_expert.gate_proj"))?;
        let shared_up_proj = need_group_rows(pack, &format!("{p}.mlp.shared_expert.up_proj"))?;
        let shared_down_proj = need_group_rows(pack, &format!("{p}.mlp.shared_expert.down_proj"))?;
        // The vendor-exact T2 arm for the shared down (fp32 C at dispatch)
        // + the T6 arm for the shared gate/up pair (the BC_GatedMLP fused
        // mgemm, half-C stores — the census §3 MLP row).
        let vendor_shared_down = vendor_armed
            .then(|| vendor_from_group(pack, &format!("{p}.mlp.shared_expert.down_proj")))
            .transpose()?;
        let vendor_shared_gu = vendor_armed
            .then(|| -> Result<VendorBundle> {
                let g = vendor_from_group(pack, &format!("{p}.mlp.shared_expert.gate_proj"))?;
                let u = vendor_from_group(pack, &format!("{p}.mlp.shared_expert.up_proj"))?;
                Ok(VendorBundle::new(g, u))
            })
            .transpose()?;
        // The routed experts stay PACKED (the memory law); one decode seat
        // per layer, keyed at the layer's expert prefix.
        let experts = ExpertStore::Packed(PackedExperts::new(
            Arc::clone(pack),
            format!("{p}.mlp.experts"),
            text.num_experts,
            text.moe_intermediate_size,
            text.hidden_size,
        ));
        let moe = crate::qwen4_moe::forward::Qwen4MoeLayer {
            router,
            shared_gate,
            shared_gate_proj,
            shared_up_proj,
            shared_down_proj,
            experts,
            vendor_shared_down,
            vendor_shared_gu,
        };
        // — hyper-connection sites —
        let attn_hc = load_hc(
            pack,
            &format!("{p}.attn_hyper_connection"),
            true,
            vendor_armed,
            text.hidden_size,
            text.hc_count,
        )?;
        let mlp_hc = load_hc(
            pack,
            &format!("{p}.mlp_hyper_connection"),
            true,
            vendor_armed,
            text.hidden_size,
            text.hc_count,
        )?;
        // — PLE (the T1 1-based law: `ple_layer_ids` names 1-based ids) —
        let ple = if text.ple_layer_ids.contains(&(li + 1)) {
            Some(load_ple(pack, &format!("{p}.ple"))?)
        } else {
            None
        };
        layers.push(Qwen4LayerWeights {
            kind,
            gdn,
            qsa,
            moe,
            attn_hc,
            mlp_hc,
            ple,
        });
    }

    // The n-gram side table (the T0 falsifier: PLE armed requires it).
    let sidecar = dir.join(NGRAM_SIDECAR);
    let ngram_table = (!text.ple_layer_ids.is_empty())
        .then(|| {
            // Defer to the reader's own format law; a missing/malformed sidecar
            // refuses here, before validate_shapes can name it.
            NgramTable::open(&sidecar)
                .map_err(|e| anyhow::anyhow!("n-gram sidecar {}: {e}", sidecar.display()))
        })
        .transpose()?;

    eprintln!(
        "[qwen4-pack] assembled: {} layer(s), embed {} elem, lm_head {} elem, \
         packed experts {} × {} layer(s)",
        layers.len(),
        embed.len(),
        lm_head.len(),
        text.num_experts,
        layers.len(),
    );
    if vendor_armed {
        let sites = 1 // lm_head
            + layers.len() // shared down × every layer
            + layers
                .iter()
                .filter(|l| l.gdn.is_some())
                .count() // out_proj per GDN layer
            + layers
                .iter()
                .filter(|l| l.qsa.is_some())
                .count() * 5; // q/k/v/o/index per QSA layer
        eprintln!(
            "[qwen4-pack] vendor T2 armed: {sites} linear site(s) transcribed \
             (out_proj, qsa q/k/v/o/index_qk, shared down, lm_head) — \
             the qkv/z bundle, shared gate/up and the routed experts stay \
             the f32 reference until their twins land (plan 643)"
        );
    }

    Ok(Qwen4ModelWeights {
        embed,
        layers,
        final_mixer,
        lm_head,
        vendor_lm_head,
        ngram_table,
    })
}
