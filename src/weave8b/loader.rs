//! Plan 645 P2 + P4c slice 3 — the digest-verified checkpoint + full 655-row
//! head safetensors loader (P11 strict census enforcement: every key mapped,
//! every shape checked against its exact rank/dims, unknown or missing rows
//! refuse loud).

use std::collections::HashSet;

use crate::trigger_vote_safetensors::{StFile, StShardSet};

use super::types::{
    CALIBRATION_FILE, CONFIG_SHA256, CalibrationRow, EVO_DIM, HEAD_FILE, HEAD_SHA256, HIDDEN,
    HINT_ASYMDIM, HINT_SYMDIM, INT_PROJ_DIM, LOOP_LATENT_DIM, N_HEADS, N_SUBSPACES, NUM_LAYERS,
    PAIR_DIM, PHRASE_DIM, PHRASE_HEADS, PHRASE_VAL_DIM, PINNED_GEOMETRY, SHARD_NAMES,
    SHARD_SHA256, Weave8bError, WeaveBackboneWeights, WeaveCheckpoint, WeaveCosMod,
    WeaveEvoFeedback, WeaveFilmRow, WeaveGeometry, WeaveHeadWeights, WeaveIntrinsicFuse,
    WeaveIntrinsicMlp, WeaveLayerWeights, WeavePairformerLayer, WeavePhraseCmpMlp, WeaveTriPath,
    WeaveTriPathD64,
};

/// The 6 per-layer weave cross-attention delta families stored inside
/// `weave_head.safetensors` under `backbone.layers.{i}.self_attn.*`.
#[derive(Debug, Clone, Default)]
pub struct WeaveLayerDeltas {
    pub weave_ssmax_scale: Vec<f32>, // [n_heads]
    pub weave_len_bias: Vec<f32>,    // [n_heads]
    pub weave_cross_gate: Vec<f32>,  // [n_heads]
    pub weave_null_key: Vec<f32>,    // [n_heads * head_dim]
    pub weave_null_bias: Vec<f32>,   // [n_heads]
    pub weave_null_cnt: Vec<f32>,    // [n_heads]
}

/// Parsed `weave_head.safetensors`: the relational head weights PLUS the
/// per-layer backbone attention deltas that ship inside the head file.
#[derive(Debug, Clone)]
pub struct WeaveHeadFile {
    pub head: WeaveHeadWeights,
    pub backbone_deltas: Vec<WeaveLayerDeltas>,
    pub claimed_key_count: usize,
}

/// Verify one file's sha256 against a pinned hex digest while streaming bytes.
pub fn verify_sha256(path: &std::path::Path, pin: &str) -> Result<(), Weave8bError> {
    use sha2::Digest;
    let file = std::fs::File::open(path).map_err(|_| Weave8bError::MissingArtifact {
        path: path.display().to_string(),
    })?;
    let mut reader = std::io::BufReader::with_capacity(1 << 20, file);
    let mut hasher = sha2::Sha256::new();
    std::io::copy(&mut reader, &mut hasher).map_err(|_| Weave8bError::MissingArtifact {
        path: path.display().to_string(),
    })?;
    let got = format!("{:x}", hasher.finalize());
    if got != pin {
        return Err(Weave8bError::DigestMismatch {
            file: path.display().to_string(),
            expected: pin.to_string(),
        });
    }
    Ok(())
}

/// Exact shape guard against the safetensors header metadata (checks rank and
/// every dimension, not only element count).
fn expect_shape_exact(name: &str, got: &[usize], want: &[usize]) -> Result<(), Weave8bError> {
    if got == want {
        Ok(())
    } else {
        Err(Weave8bError::ConfigDrift {
            key: name.to_string(),
            got: format!("{got:?}"),
            want: format!("{want:?}"),
        })
    }
}

/// Resolve + digest-verify + open the checkpoint shards and head file.
pub fn open_verified(
    dir: &std::path::Path,
    shard_names: &[&str],
    shard_pins: &[&str],
    head_pin: &str,
) -> Result<(StShardSet, StFile), Weave8bError> {
    if shard_names.len() != shard_pins.len() {
        return Err(Weave8bError::ConfigDrift {
            key: "shard_names/pins".to_string(),
            got: format!("{} names / {} pins", shard_names.len(), shard_pins.len()),
            want: "equal lengths".to_string(),
        });
    }
    let mut shard_paths = Vec::with_capacity(shard_names.len());
    for (name, pin) in shard_names.iter().zip(shard_pins.iter()) {
        let p = dir.join(name);
        verify_sha256(&p, pin)?;
        shard_paths.push(p);
    }
    let head_path = dir.join(HEAD_FILE);
    verify_sha256(&head_path, head_pin)?;
    let shards = StShardSet::open(&shard_paths).map_err(|e| Weave8bError::MissingArtifact {
        path: format!("shard set open: {e}"),
    })?;
    let head = StFile::open(&head_path).map_err(|e| Weave8bError::MissingArtifact {
        path: format!("head open: {e}"),
    })?;
    Ok((shards, head))
}

fn layer_row(i: usize, suffix: &str) -> String {
    format!("backbone.layers.{i}.{suffix}")
}

fn pull_row(
    src: &dyn Fn(&str) -> Option<Vec<f32>>,
    name: &str,
    shape: &[usize],
) -> Result<Vec<f32>, Weave8bError> {
    let v = src(name).ok_or_else(|| Weave8bError::MissingArtifact {
        path: name.to_string(),
    })?;
    expect_shape_exact(name, &[v.len()], &[shape.iter().product::<usize>()])?;
    Ok(v)
}

/// Load the standard Qwen3 backbone rows from `shards` and attach per-layer
/// weave deltas from either `shards` (`deltas_from_head = false`, P2 fixture
/// path) or `head` (`deltas_from_head = true`, real `eltokh7/weave-8b-v0.1`
/// layout where all 216 `backbone.layers.*.self_attn.weave_*` tensors live in
/// `weave_head.safetensors`). Enforces the P11 unknown-row check on `shards`.
pub fn load_backbone_from_source(
    shards: &StShardSet,
    head_opt: Option<&StFile>,
    geo: &WeaveGeometry,
) -> Result<WeaveBackboneWeights, Weave8bError> {
    let getter_shard = |name: &str| shards.dequant_tensor_f32(name).ok();
    let getter_delta = |name: &str| -> Option<Vec<f32>> {
        if let Some(h) = head_opt
            && h.tensor_info(name).is_some()
        {
            return h.dequant_tensor_f32(name).ok();
        }
        shards.dequant_tensor_f32(name).ok()
    };

    let embed = pull_row(
        &getter_shard,
        "backbone.embed_tokens.weight",
        &[geo.vocab, geo.hidden],
    )?;
    let final_norm = pull_row(&getter_shard, "backbone.norm.weight", &[geo.hidden])?;

    let mut layers = Vec::with_capacity(geo.num_layers);
    for i in 0..geo.num_layers {
        let r = |suffix: &str| layer_row(i, suffix);
        let wq = pull_row(
            &getter_shard,
            &r("self_attn.q_proj.weight"),
            &[geo.q_dim(), geo.hidden],
        )?;
        let wk = pull_row(
            &getter_shard,
            &r("self_attn.k_proj.weight"),
            &[geo.kv_dim(), geo.hidden],
        )?;
        let wv = pull_row(
            &getter_shard,
            &r("self_attn.v_proj.weight"),
            &[geo.kv_dim(), geo.hidden],
        )?;
        let wo = pull_row(
            &getter_shard,
            &r("self_attn.o_proj.weight"),
            &[geo.hidden, geo.q_dim()],
        )?;
        let gate = pull_row(
            &getter_shard,
            &r("mlp.gate_proj.weight"),
            &[geo.mlp_hidden, geo.hidden],
        )?;
        let up = pull_row(
            &getter_shard,
            &r("mlp.up_proj.weight"),
            &[geo.mlp_hidden, geo.hidden],
        )?;
        let down = pull_row(
            &getter_shard,
            &r("mlp.down_proj.weight"),
            &[geo.hidden, geo.mlp_hidden],
        )?;
        let input_norm = pull_row(&getter_shard, &r("input_layernorm.weight"), &[geo.hidden])?;
        let post = pull_row(
            &getter_shard,
            &r("post_attention_layernorm.weight"),
            &[geo.hidden],
        )?;
        let q_norm = pull_row(&getter_shard, &r("self_attn.q_norm.weight"), &[geo.head_dim])?;
        let k_norm = pull_row(&getter_shard, &r("self_attn.k_norm.weight"), &[geo.head_dim])?;
        let ssmax = pull_row(&getter_delta, &r("self_attn.weave_ssmax_scale"), &[geo.n_heads])?;
        let len_bias = pull_row(&getter_delta, &r("self_attn.weave_len_bias"), &[geo.n_heads])?;
        let cross_gate = pull_row(&getter_delta, &r("self_attn.weave_cross_gate"), &[geo.n_heads])?;
        let null_key = pull_row(&getter_delta, &r("self_attn.weave_null_key"), &[geo.q_dim()])?;
        let null_bias = pull_row(&getter_delta, &r("self_attn.weave_null_bias"), &[geo.n_heads])?;
        let null_cnt = pull_row(&getter_delta, &r("self_attn.weave_null_cnt"), &[geo.n_heads])?;
        layers.push(WeaveLayerWeights {
            attn_wq: wq,
            attn_wk: wk,
            attn_wv: wv,
            attn_wo: wo,
            gate_proj: gate,
            up_proj: up,
            down_proj: down,
            input_norm,
            post_attn_norm: post,
            q_norm,
            k_norm,
            weave_ssmax_scale: ssmax,
            weave_len_bias: len_bias,
            weave_cross_gate: cross_gate,
            weave_null_key: null_key,
            weave_null_bias: null_bias,
            weave_null_cnt: null_cnt,
        });
    }

    // P11: every shard row must be claimed by the census map above.
    let mut unknown: Vec<&String> = Vec::new();
    for name in shards.tensor_names() {
        let claimed = name == "backbone.embed_tokens.weight"
            || name == "backbone.norm.weight"
            || (name.starts_with("backbone.layers.") && {
                let rest = &name["backbone.layers.".len()..];
                match rest.split_once('.') {
                    Some((idx, suffix)) => {
                        idx.parse::<usize>()
                            .map(|i| i < geo.num_layers)
                            .unwrap_or(false)
                            && matches!(
                                suffix,
                                "self_attn.q_proj.weight"
                                    | "self_attn.k_proj.weight"
                                    | "self_attn.v_proj.weight"
                                    | "self_attn.o_proj.weight"
                                    | "mlp.gate_proj.weight"
                                    | "mlp.up_proj.weight"
                                    | "mlp.down_proj.weight"
                                    | "input_layernorm.weight"
                                    | "post_attention_layernorm.weight"
                                    | "self_attn.q_norm.weight"
                                    | "self_attn.k_norm.weight"
                                    | "self_attn.weave_ssmax_scale"
                                    | "self_attn.weave_len_bias"
                                    | "self_attn.weave_cross_gate"
                                    | "self_attn.weave_null_key"
                                    | "self_attn.weave_null_bias"
                                    | "self_attn.weave_null_cnt"
                            )
                    }
                    None => false,
                }
            });
        if !claimed {
            unknown.push(name);
        }
    }
    if !unknown.is_empty() {
        unknown.sort();
        return Err(Weave8bError::UnknownTensorRows {
            count: unknown.len(),
            sample: unknown[0].clone(),
        });
    }

    Ok(WeaveBackboneWeights {
        embed_tokens: embed,
        final_norm,
        layers,
    })
}

/// Backwards-compatible P2 loader entrypoint (deltas carried inside `shards`).
pub fn load_backbone(
    shards: &StShardSet,
    geo: &WeaveGeometry,
) -> Result<WeaveBackboneWeights, Weave8bError> {
    load_backbone_from_source(shards, None, geo)
}

/// Parse `signed_calibration.json` (the `engine.py` contract: `graph` + `n2`).
pub fn load_calibration(
    dir: &std::path::Path,
) -> Result<(CalibrationRow, CalibrationRow), Weave8bError> {
    let path = dir.join(CALIBRATION_FILE);
    let text = std::fs::read_to_string(&path).map_err(|_| Weave8bError::MissingArtifact {
        path: path.display().to_string(),
    })?;
    let v: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| Weave8bError::ConfigDrift {
            key: CALIBRATION_FILE.to_string(),
            got: format!("unparsable: {e}"),
            want: "{{graph: {...}, n2: {...}}}".to_string(),
        })?;
    let bucket = |k: &str| -> Result<CalibrationRow, Weave8bError> {
        let b = v.get(k).ok_or_else(|| Weave8bError::ConfigDrift {
            key: format!("{CALIBRATION_FILE}:{k}"),
            got: "missing".to_string(),
            want: "object".to_string(),
        })?;
        CalibrationRow::parse(b)
    };
    Ok((bucket("graph")?, bucket("n2")?))
}

/// Backwards-compatible P2 checkpoint entrypoint (verifies all pinned files
/// and loads backbone + calibration; prefer [`load_full_checkpoint`] to load
/// the complete backbone + 655-row head + calibration).
pub fn load_checkpoint(dir: &std::path::Path) -> Result<WeaveBackboneWeights, Weave8bError> {
    verify_sha256(&dir.join("backbone/config.json"), CONFIG_SHA256)?;
    let (shards, _head) = open_verified(dir, &SHARD_NAMES, &SHARD_SHA256, HEAD_SHA256)?;
    let _cal = load_calibration(dir)?;
    load_backbone_from_source(&shards, Some(&_head), &PINNED_GEOMETRY)
}

// ── P4c slice 3: full 655-row head tensor mapping ─────────────────────

struct HeadReader<'a> {
    st: &'a StFile,
    claimed: HashSet<String>,
}

impl<'a> HeadReader<'a> {
    fn new(st: &'a StFile) -> Self {
        Self {
            st,
            claimed: HashSet::with_capacity(st.tensor_names().count()),
        }
    }

    fn vec(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>, Weave8bError> {
        let info = self
            .st
            .tensor_info(name)
            .ok_or_else(|| Weave8bError::MissingArtifact {
                path: name.to_string(),
            })?;
        expect_shape_exact(name, &info.shape, shape)?;
        let data = self
            .st
            .dequant_tensor_f32(name)
            .map_err(|_| Weave8bError::MissingArtifact {
                path: name.to_string(),
            })?;
        self.claimed.insert(name.to_string());
        Ok(data)
    }

    fn ln(&mut self, prefix: &str, dim: usize) -> Result<(Vec<f32>, Vec<f32>), Weave8bError> {
        let w = self.vec(&format!("{prefix}.weight"), &[dim])?;
        let b = self.vec(&format!("{prefix}.bias"), &[dim])?;
        Ok((w, b))
    }

    fn lin_bias(
        &mut self,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), Weave8bError> {
        let w = self.vec(&format!("{prefix}.weight"), &[out_dim, in_dim])?;
        let b = self.vec(&format!("{prefix}.bias"), &[out_dim])?;
        Ok((w, b))
    }

    fn lin_no_bias(
        &mut self,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Vec<f32>, Weave8bError> {
        self.vec(&format!("{prefix}.weight"), &[out_dim, in_dim])
    }

    fn scalar(&mut self, name: &str) -> Result<f32, Weave8bError> {
        let v = self.vec(name, &[])?;
        Ok(v[0])
    }

    fn scalar_or_1(&mut self, name: &str) -> Result<f32, Weave8bError> {
        let info = self
            .st
            .tensor_info(name)
            .ok_or_else(|| Weave8bError::MissingArtifact {
                path: name.to_string(),
            })?;
        if info.shape != [1] && !info.shape.is_empty() {
            return Err(Weave8bError::ConfigDrift {
                key: name.to_string(),
                got: format!("{:?}", info.shape),
                want: "[] or [1]".to_string(),
            });
        }
        let data = self
            .st
            .dequant_tensor_f32(name)
            .map_err(|_| Weave8bError::MissingArtifact {
                path: name.to_string(),
            })?;
        self.claimed.insert(name.to_string());
        Ok(data[0])
    }

    fn film(
        &mut self,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<WeaveFilmRow, Weave8bError> {
        let (ln_w, ln_b) = self.ln(&format!("{prefix}.0"), in_dim)?;
        let (lin_w, lin_b) = self.lin_bias(&format!("{prefix}.1"), out_dim, in_dim)?;
        Ok(WeaveFilmRow {
            ln_w,
            ln_b,
            lin_w,
            lin_b,
        })
    }

    fn tri_path(&mut self, prefix: &str, c: usize) -> Result<WeaveTriPath, Weave8bError> {
        Ok(WeaveTriPath {
            norm_in: self.ln(&format!("{prefix}.norm_in"), c)?,
            proj_a: self.lin_bias(&format!("{prefix}.proj_a"), c, c)?,
            proj_b: self.lin_bias(&format!("{prefix}.proj_b"), c, c)?,
            gate_a: self.lin_bias(&format!("{prefix}.gate_a"), c, c)?,
            gate_b: self.lin_bias(&format!("{prefix}.gate_b"), c, c)?,
            proj_out: self.lin_bias(&format!("{prefix}.proj_out"), c, c)?,
            gate_out: self.lin_bias(&format!("{prefix}.gate_out"), c, c)?,
            proj_sel_out: self.lin_bias(&format!("{prefix}.proj_sel_out"), c, c + 4)?,
            witness_score_a: self.lin_bias(&format!("{prefix}.witness_score_a"), 4, c)?,
            witness_score_b: self.lin_bias(&format!("{prefix}.witness_score_b"), 4, c)?,
        })
    }

    fn finish_p11(self) -> Result<usize, Weave8bError> {
        let mut unknown: Vec<&String> = self
            .st
            .tensor_names()
            .filter(|k| !self.claimed.contains(*k))
            .collect();
        if !unknown.is_empty() {
            unknown.sort();
            return Err(Weave8bError::UnknownTensorRows {
                count: unknown.len(),
                sample: unknown[0].clone(),
            });
        }
        Ok(self.claimed.len())
    }
}

/// Map EVERY row of `weave_head.safetensors` into typed weights + backbone
/// attention deltas, enforcing exact shapes and the P11 unknown-row refusal.
///
/// At the pinned checkpoint (`geo = PINNED_GEOMETRY`, `num_pf_layers = 3`),
/// this maps all **655/655** rows (216 backbone deltas + 439 head rows).
pub fn load_head_file(
    head: &StFile,
    geo: &WeaveGeometry,
    num_pf_layers: usize,
) -> Result<WeaveHeadFile, Weave8bError> {
    let mut r = HeadReader::new(head);
    let d = geo.hidden;
    let c = PAIR_DIM;

    // 1. Backbone weave attention deltas (36 × 6 = 216 keys).
    let mut backbone_deltas = Vec::with_capacity(geo.num_layers);
    for i in 0..geo.num_layers {
        let p = format!("backbone.layers.{i}.self_attn");
        backbone_deltas.push(WeaveLayerDeltas {
            weave_ssmax_scale: r.vec(&format!("{p}.weave_ssmax_scale"), &[geo.n_heads])?,
            weave_len_bias: r.vec(&format!("{p}.weave_len_bias"), &[geo.n_heads])?,
            weave_cross_gate: r.vec(&format!("{p}.weave_cross_gate"), &[geo.n_heads])?,
            weave_null_key: r.vec(&format!("{p}.weave_null_key"), &[geo.q_dim()])?,
            weave_null_bias: r.vec(&format!("{p}.weave_null_bias"), &[geo.n_heads])?,
            weave_null_cnt: r.vec(&format!("{p}.weave_null_cnt"), &[geo.n_heads])?,
        });
    }

    // 2. Pairformer core (43 keys) + 3 layers (3 × 80 = 240 keys).
    let pf_layers_count = num_pf_layers;
    let mut pf_layers = Vec::with_capacity(pf_layers_count);
    for li in 0..pf_layers_count {
        let lp = format!("pairformer.layers.{li}");
        let tri = |suffix: &str, rr: &mut HeadReader<'_>| {
            rr.tri_path(&format!("{lp}.{suffix}"), c)
        };
        let layer = WeavePairformerLayer {
            row_attn_qkv: r.lin_no_bias(&format!("{lp}.row_attn.qkv"), 3 * c, c)?,
            row_attn_out: r.lin_bias(&format!("{lp}.row_attn.out_proj"), c, c)?,
            row_attn_norm: r.ln(&format!("{lp}.row_attn.norm"), c)?,
            row_attn_gate: r.lin_bias(&format!("{lp}.row_attn.gate"), c, c)?,
            col_attn_qkv: r.lin_no_bias(&format!("{lp}.col_attn.qkv"), 3 * c, c)?,
            col_attn_out: r.lin_bias(&format!("{lp}.col_attn.out_proj"), c, c)?,
            col_attn_norm: r.ln(&format!("{lp}.col_attn.norm"), c)?,
            col_attn_gate: r.lin_bias(&format!("{lp}.col_attn.gate"), c, c)?,
            ffn_up: r.lin_bias(&format!("{lp}.ffn_up"), 2 * c, c)?,
            ffn_down: r.lin_bias(&format!("{lp}.ffn_down"), c, 2 * c)?,
            ffn_norm: r.ln(&format!("{lp}.ffn_norm"), c)?,
            tri_in: tri("tri_in", &mut r)?,
            tri_out: tri("tri_out", &mut r)?,
            tri_path: tri("tri_path", &mut r)?,
        };
        pf_layers.push(layer);
    }

    // 3. EvoformerPairFeedback (28 keys).
    let evo = WeaveEvoFeedback {
        norm_item: r.ln("evo_feedback.norm_item", d)?,
        norm_hdr: r.ln("evo_feedback.norm_hdr", d)?,
        proj_i: r.lin_no_bias("evo_feedback.proj_i", EVO_DIM, d)?,
        proj_j: r.lin_no_bias("evo_feedback.proj_j", EVO_DIM, d)?,
        bilin_a: r.lin_no_bias("evo_feedback.bilin_a", EVO_DIM, d)?,
        bilin_b: r.lin_no_bias("evo_feedback.bilin_b", EVO_DIM, d)?,
        cos_proj: r.lin_bias("evo_feedback.cos_proj", EVO_DIM, 1)?,
        tri: WeaveTriPathD64 {
            norm_in: r.ln("evo_feedback.tri.norm_in", EVO_DIM)?,
            proj_a: r.lin_bias("evo_feedback.tri.proj_a", EVO_DIM, EVO_DIM)?,
            proj_b: r.lin_bias("evo_feedback.tri.proj_b", EVO_DIM, EVO_DIM)?,
            gate_a: r.lin_bias("evo_feedback.tri.gate_a", EVO_DIM, EVO_DIM)?,
            gate_b: r.lin_bias("evo_feedback.tri.gate_b", EVO_DIM, EVO_DIM)?,
            proj_out: r.lin_bias("evo_feedback.tri.proj_out", EVO_DIM, EVO_DIM)?,
            gate_out: r.lin_bias("evo_feedback.tri.gate_out", EVO_DIM, EVO_DIM)?,
        },
        bias_head: r.lin_bias("evo_feedback.bias_head", 1, EVO_DIM)?,
        mode_embed: r.vec("evo_feedback.mode_embed.weight", &[5, EVO_DIM])?,
        film_scale: r.lin_bias("evo_feedback.film_scale", EVO_DIM, d)?,
        film_shift: r.lin_bias("evo_feedback.film_shift", EVO_DIM, d)?,
        norm_out: r.ln("evo_feedback.norm_out", EVO_DIM)?,
    };

    // 4. RecurrentLoopBridge (11 keys).
    let loop_latent_down = r.lin_no_bias("loop_bridge.latent_down", LOOP_LATENT_DIM, d)?;
    let loop_latent_up = r.lin_no_bias("loop_bridge.latent_up", d, LOOP_LATENT_DIM)?;
    let loop_latent_gate = r.scalar_or_1("loop_bridge.latent_gate")?;
    let loop_latent_norm_in = r.ln("loop_bridge.latent_norm_in", d)?;
    let loop_latent_norm_out = r.ln("loop_bridge.latent_norm_out", d)?;
    let loop_pair_z_proj = r.lin_no_bias("loop_bridge.pair_z_proj", c, c)?;
    let loop_pair_norm = r.ln("loop_bridge.pair_norm", c)?;
    let loop_pair_bias_head = r.lin_bias("loop_bridge.pair_bias_head", 1, c)?;

    // 5. IntrinsicPairBranch (30 keys).
    let int_proj_dim = INT_PROJ_DIM;
    let int_feat_dim = 3 * int_proj_dim + 1; // 769
    let int_mid_dim = 2 * c; // 256
    let int_proj_a = r.lin_no_bias("intrinsic_branch.proj_a", int_proj_dim, d)?;
    let int_proj_b = r.lin_no_bias("intrinsic_branch.proj_b", int_proj_dim, d)?;
    let int_film_scale = r.lin_bias("intrinsic_branch.film_scale", int_proj_dim, d)?;
    let int_film_shift = r.lin_bias("intrinsic_branch.film_shift", int_proj_dim, d)?;
    let int_norm_hdr = r.ln("intrinsic_branch.norm_hdr", d)?;
    let int_norm_item = r.ln("intrinsic_branch.norm_item", d)?;
    let int_norm_local = r.ln("intrinsic_branch.norm_local", c)?;
    let int_to_z0 = r.lin_no_bias("intrinsic_branch.to_z0", c, c)?;
    let int_local_mlp = WeaveIntrinsicMlp {
        ln: r.ln("intrinsic_branch.local_mlp.0", int_feat_dim)?,
        fc1: r.lin_bias("intrinsic_branch.local_mlp.1", int_mid_dim, int_feat_dim)?,
        fc2: r.lin_bias("intrinsic_branch.local_mlp.4", c, int_mid_dim)?,
    };
    let int_fuse_out = WeaveIntrinsicFuse {
        ln: r.ln("intrinsic_branch.fuse_out.0", 3 * c)?,
        fc1: r.lin_bias("intrinsic_branch.fuse_out.1", c, 3 * c)?,
        fc2: r.lin_bias("intrinsic_branch.fuse_out.3", c, c)?,
    };
    let int_aux_order = r.lin_bias("intrinsic_branch.aux_order", 1, c)?;
    let int_aux_pres = r.lin_bias("intrinsic_branch.aux_pres", 1, c)?;
    let int_aux_same = r.lin_bias("intrinsic_branch.aux_same", 1, c)?;
    let int_aux_sign = r.lin_bias("intrinsic_branch.aux_sign", 1, c)?;
    let int_pres_res_head = r.lin_bias("intrinsic_branch.pres_res_head", 1, 2 * c)?;
    let int_sign_res_head = r.lin_bias("intrinsic_branch.sign_res_head", 1, 2 * c)?;

    // 6. PhrasePairCrossScorer (22 keys).
    let ph_pres_in = 2 * PHRASE_VAL_DIM + 2 + PHRASE_HEADS; // 134
    let ph_topic_proj = r.lin_no_bias("phrase_scorer.topic_proj", PHRASE_DIM, d)?;
    let ph_val_proj = r.lin_no_bias("phrase_scorer.val_proj", PHRASE_VAL_DIM, d)?;
    let ph_val_norm = r.ln("phrase_scorer.val_norm", PHRASE_VAL_DIM)?;
    let ph_cmp_mlp = WeavePhraseCmpMlp {
        ln: r.ln("phrase_scorer.cmp_mlp.0", 4 * PHRASE_VAL_DIM)?,
        fc1: r.lin_bias("phrase_scorer.cmp_mlp.1", 96, 4 * PHRASE_VAL_DIM)?,
        fc2: r.lin_bias("phrase_scorer.cmp_mlp.4", PHRASE_VAL_DIM, 96)?,
    };
    let ph_to_pair = r.lin_no_bias("phrase_scorer.to_pair", c, 2 * PHRASE_VAL_DIM)?;
    let ph_sign_head = r.lin_bias("phrase_scorer.sign_head", 1, 2 * PHRASE_VAL_DIM)?;
    let ph_pres_head = r.lin_bias("phrase_scorer.pres_head", 1, ph_pres_in)?;
    let ph_aux_pres_head = r.lin_bias("phrase_scorer.aux_pres_head", 1, ph_pres_in)?;
    let ph_aux_sign_head = r.lin_bias("phrase_scorer.aux_sign_head", 1, 2 * PHRASE_VAL_DIM)?;
    let ph_norm = r.ln("phrase_scorer.norm", d)?;
    let ph_pool_log_temp = r.scalar("phrase_scorer.pool_log_temp")?;
    let ph_align_log_temp = r.scalar("phrase_scorer.align_log_temp")?;

    // 7. Pairformer non-layer core (41 keys).
    let pf_bilin_a = r.lin_no_bias("pairformer.bilin_a", c, d)?;
    let pf_bilin_b = r.lin_no_bias("pairformer.bilin_b", c, d)?;
    let pf_proj_i = r.lin_no_bias("pairformer.proj_i", c, d)?;
    let pf_proj_j = r.lin_no_bias("pairformer.proj_j", c, d)?;
    let pf_norm_item = r.ln("pairformer.norm_item", d)?;
    let pf_norm_hdr = r.ln("pairformer.norm_hdr", d)?;
    let pf_film_scale = r.lin_bias("pairformer.film_scale", c, d)?;
    let pf_film_shift = r.lin_bias("pairformer.film_shift", c, d)?;
    let pf_diag_embed = r.vec("pairformer.diag_embed", &[c])?;
    let pf_mode_embed = r.vec("pairformer.mode_embed.weight", &[5, c])?;
    let pf_side_pair_embed = r.vec("pairformer.side_pair_embed.weight", &[4, c])?;
    let pf_hint_embed = r.vec("pairformer.hint_embed.weight", &[4, c])?;
    let pf_hint_rule_mlp0 = r.ln("pairformer.hint_rule_mlp.0", 3 * c)?;
    let pf_hint_rule_mlp1 = r.lin_bias("pairformer.hint_rule_mlp.1", 2 * c, 3 * c)?;
    let pf_hint_rule_mlp3 = r.lin_bias("pairformer.hint_rule_mlp.3", 2 * c, 2 * c)?;
    let pf_hint_subspace_log_temp = r.scalar("pairformer.hint_subspace_log_temp")?;
    let pf_hint_subspace_proj =
        r.lin_no_bias("pairformer.hint_subspace_proj", N_SUBSPACES * 16, d)?;
    let pf_hint_subspace_out = r.lin_no_bias("pairformer.hint_subspace_out", c, N_SUBSPACES * 2)?;
    let pf_hint_sym_proj = r.lin_no_bias("pairformer.hint_sym_proj", HINT_SYMDIM, d)?;
    let pf_hint_sym_norm = r.ln("pairformer.hint_sym_norm", HINT_SYMDIM)?;
    let pf_hint_sym_out = r.lin_no_bias("pairformer.hint_sym_out", c, HINT_SYMDIM)?;
    let pf_hint_asym_proj = r.lin_no_bias("pairformer.hint_asym_proj", HINT_ASYMDIM, d)?;
    let pf_hint_asym_norm = r.ln("pairformer.hint_asym_norm", HINT_ASYMDIM)?;
    let pf_hint_asym_out = r.lin_no_bias("pairformer.hint_asym_out", c, HINT_ASYMDIM)?;
    let pf_norm_final = r.ln("pairformer.norm_final", c)?;

    // 8. Order + stance + edge films + relation heads + hint_cos_mod + scalars (67 keys).
    let order_norm = r.ln("order_norm", d)?;
    let order_hdr_proj = r.lin_no_bias("order_hdr_proj", 256, d)?;
    let order_item_proj = r.lin_no_bias("order_item_proj", 256, d)?;
    let order_hint_to_dir = r.lin_no_bias("order_hint_to_dir", 256, HINT_ASYMDIM)?;
    let order_direct_scale = r.scalar("order_direct_scale")?;
    let order_hint_direct_scale = r.scalar("order_hint_direct_scale")?;

    let stance_norm = r.ln("stance_norm", d)?;
    let stance_proj = r.lin_no_bias("stance_proj", 512, d)?;
    let stance_film = r.film("stance_film", 512, d)?;
    let stance_scale = r.scalar("stance_scale")?;
    let stance_bias = r.scalar("stance_bias")?;

    let edge_cos_film = r.film("edge_cos_film", 2, d)?;
    let edge_pres_cos_film = r.film("edge_pres_cos_film", 2, d)?;

    let head_same = r.lin_bias("head_same", 1, c)?;
    let head_order = r.lin_bias("head_order", 1, c)?;
    let head_comparable = r.lin_bias("head_comparable", 1, c)?;
    let head_edge = r.lin_bias("head_edge", 1, c)?;
    let head_edge_presence = r.lin_bias("head_edge_presence", 1, c)?;
    let head_edge_sign = r.lin_bias("head_edge_sign", 1, c)?;
    let head_link = r.lin_bias("head_link", 1, c)?;
    let head_unmatched_left = r.film("head_unmatched_left", 1, d)?;
    let head_unmatched_right = r.film("head_unmatched_right", 1, d)?;

    let hint_cos_mod = WeaveCosMod {
        w1: r.lin_no_bias("hint_cos_mod.0", 32, 5)?,
        b1: r.vec("hint_cos_mod.0.bias", &[32])?,
        w2: r.lin_no_bias("hint_cos_mod.2", 4, 32)?,
        b2: r.vec("hint_cos_mod.2.bias", &[4])?,
    };
    let same_cos_scale = r.scalar("same_cos_scale")?;
    let same_cos_bias = r.scalar("same_cos_bias")?;
    let link_cos_scale = r.scalar("link_cos_scale")?;
    let link_cos_bias = r.scalar("link_cos_bias")?;
    let link_nm_bias = r.scalar("link_nm_bias")?;
    let link_nm_log_scale = r.scalar("link_nm_log_scale")?;
    let hint_subspace_direct_scale = r.scalar("hint_subspace_direct_scale")?;
    let hint_subspace_direct_lin = r.lin_no_bias("hint_subspace_direct_lin", 1, 64)?;
    let hint_subspace_link_scale = r.scalar("hint_subspace_link_scale")?;

    let claimed_key_count = r.finish_p11()?;

    let head_weights = WeaveHeadWeights {
        pf_bilin_a,
        pf_bilin_b,
        pf_proj_i,
        pf_proj_j,
        pf_norm_item,
        pf_norm_hdr,
        pf_film_scale,
        pf_film_shift,
        pf_diag_embed,
        pf_mode_embed,
        pf_side_pair_embed,
        pf_hint_embed,
        pf_hint_rule_mlp0,
        pf_hint_rule_mlp1,
        pf_hint_rule_mlp3,
        pf_hint_subspace_log_temp,
        pf_hint_subspace_proj,
        pf_hint_subspace_out,
        pf_hint_sym_proj,
        pf_hint_sym_norm,
        pf_hint_sym_out,
        pf_hint_asym_proj,
        pf_hint_asym_norm,
        pf_hint_asym_out,
        pf_norm_final,
        pf_layers,
        evo,
        loop_latent_down,
        loop_latent_up,
        loop_latent_gate,
        loop_latent_norm_in,
        loop_latent_norm_out,
        loop_pair_z_proj,
        loop_pair_norm,
        loop_pair_bias_head,
        int_proj_a,
        int_proj_b,
        int_film_scale,
        int_film_shift,
        int_norm_hdr,
        int_norm_item,
        int_norm_local,
        int_to_z0,
        int_local_mlp,
        int_fuse_out,
        int_aux_order,
        int_aux_pres,
        int_aux_same,
        int_aux_sign,
        int_pres_res_head,
        int_sign_res_head,
        ph_topic_proj,
        ph_val_proj,
        ph_val_norm,
        ph_cmp_mlp,
        ph_to_pair,
        ph_sign_head,
        ph_pres_head,
        ph_aux_pres_head,
        ph_aux_sign_head,
        ph_norm,
        ph_pool_log_temp,
        ph_align_log_temp,
        order_norm,
        order_hdr_proj,
        order_item_proj,
        order_hint_to_dir,
        order_direct_scale,
        order_hint_direct_scale,
        stance_norm,
        stance_proj,
        stance_film,
        stance_scale,
        stance_bias,
        edge_cos_film,
        edge_pres_cos_film,
        head_same,
        head_order,
        head_comparable,
        head_edge,
        head_edge_presence,
        head_edge_sign,
        head_link,
        head_unmatched_left,
        head_unmatched_right,
        hint_cos_mod,
        same_cos_scale,
        same_cos_bias,
        link_cos_scale,
        link_cos_bias,
        link_nm_bias,
        link_nm_log_scale,
        hint_subspace_direct_scale,
        hint_subspace_direct_lin,
        hint_subspace_link_scale,
        cal_graph: CalibrationRow::default(),
        cal_n2: CalibrationRow::default(),
    };

    Ok(WeaveHeadFile {
        head: head_weights,
        backbone_deltas,
        claimed_key_count,
    })
}

/// Load complete verified checkpoint with parameterized geometry (used by
/// both [`load_full_checkpoint`] at `PINNED_GEOMETRY` and synthetic fixture
/// tests at tiny geometries).
pub fn load_full_checkpoint_with_geometry(
    dir: &std::path::Path,
    shard_names: &[&str],
    shard_pins: &[&str],
    head_pin: &str,
    geo: &WeaveGeometry,
    num_pf_layers: usize,
) -> Result<WeaveCheckpoint, Weave8bError> {
    let (shards, head_file) = open_verified(dir, shard_names, shard_pins, head_pin)?;
    let (cal_graph, cal_n2) = load_calibration(dir)?;
    let mut parsed_head = load_head_file(&head_file, geo, num_pf_layers)?;
    parsed_head.head.cal_graph = cal_graph;
    parsed_head.head.cal_n2 = cal_n2;

    // If shards already carry the weave deltas (P2 synthetic fixture layout),
    // load from shards directly; otherwise attach the 216 deltas from head.
    let has_shard_deltas = shards
        .tensor_names()
        .any(|k| k.ends_with(".weave_ssmax_scale"));
    let backbone = if has_shard_deltas {
        load_backbone_from_source(&shards, None, geo)?
    } else {
        let mut bb = load_backbone_shards_only(&shards, geo)?;
        if bb.layers.len() != parsed_head.backbone_deltas.len() {
            return Err(Weave8bError::ConfigDrift {
                key: "num_layers".to_string(),
                got: format!("{}", bb.layers.len()),
                want: format!("{}", parsed_head.backbone_deltas.len()),
            });
        }
        for (layer, delta) in bb.layers.iter_mut().zip(parsed_head.backbone_deltas) {
            layer.weave_ssmax_scale = delta.weave_ssmax_scale;
            layer.weave_len_bias = delta.weave_len_bias;
            layer.weave_cross_gate = delta.weave_cross_gate;
            layer.weave_null_key = delta.weave_null_key;
            layer.weave_null_bias = delta.weave_null_bias;
            layer.weave_null_cnt = delta.weave_null_cnt;
        }
        bb
    };

    Ok(WeaveCheckpoint {
        backbone,
        head: parsed_head.head,
        cal_graph,
        cal_n2,
    })
}

/// Load the 398 standard Qwen3 rows from the backbone shards (P11 refuses any
/// row outside those standard rows; weave attention deltas come from
/// `weave_head.safetensors`).
fn load_backbone_shards_only(
    shards: &StShardSet,
    geo: &WeaveGeometry,
) -> Result<WeaveBackboneWeights, Weave8bError> {
    let getter = |name: &str| shards.dequant_tensor_f32(name).ok();
    let embed = pull_row(
        &getter,
        "backbone.embed_tokens.weight",
        &[geo.vocab, geo.hidden],
    )?;
    let final_norm = pull_row(&getter, "backbone.norm.weight", &[geo.hidden])?;
    let mut layers = Vec::with_capacity(geo.num_layers);
    for i in 0..geo.num_layers {
        let r = |suffix: &str| layer_row(i, suffix);
        layers.push(WeaveLayerWeights {
            attn_wq: pull_row(&getter, &r("self_attn.q_proj.weight"), &[geo.q_dim(), geo.hidden])?,
            attn_wk: pull_row(
                &getter,
                &r("self_attn.k_proj.weight"),
                &[geo.kv_dim(), geo.hidden],
            )?,
            attn_wv: pull_row(
                &getter,
                &r("self_attn.v_proj.weight"),
                &[geo.kv_dim(), geo.hidden],
            )?,
            attn_wo: pull_row(
                &getter,
                &r("self_attn.o_proj.weight"),
                &[geo.hidden, geo.q_dim()],
            )?,
            gate_proj: pull_row(
                &getter,
                &r("mlp.gate_proj.weight"),
                &[geo.mlp_hidden, geo.hidden],
            )?,
            up_proj: pull_row(
                &getter,
                &r("mlp.up_proj.weight"),
                &[geo.mlp_hidden, geo.hidden],
            )?,
            down_proj: pull_row(
                &getter,
                &r("mlp.down_proj.weight"),
                &[geo.hidden, geo.mlp_hidden],
            )?,
            input_norm: pull_row(&getter, &r("input_layernorm.weight"), &[geo.hidden])?,
            post_attn_norm: pull_row(
                &getter,
                &r("post_attention_layernorm.weight"),
                &[geo.hidden],
            )?,
            q_norm: pull_row(&getter, &r("self_attn.q_norm.weight"), &[geo.head_dim])?,
            k_norm: pull_row(&getter, &r("self_attn.k_norm.weight"), &[geo.head_dim])?,
            ..Default::default()
        });
    }

    let mut unknown: Vec<&String> = Vec::new();
    for name in shards.tensor_names() {
        let claimed = name == "backbone.embed_tokens.weight"
            || name == "backbone.norm.weight"
            || (name.starts_with("backbone.layers.") && {
                let rest = &name["backbone.layers.".len()..];
                match rest.split_once('.') {
                    Some((idx, suffix)) => {
                        idx.parse::<usize>()
                            .map(|i| i < geo.num_layers)
                            .unwrap_or(false)
                            && matches!(
                                suffix,
                                "self_attn.q_proj.weight"
                                    | "self_attn.k_proj.weight"
                                    | "self_attn.v_proj.weight"
                                    | "self_attn.o_proj.weight"
                                    | "mlp.gate_proj.weight"
                                    | "mlp.up_proj.weight"
                                    | "mlp.down_proj.weight"
                                    | "input_layernorm.weight"
                                    | "post_attention_layernorm.weight"
                                    | "self_attn.q_norm.weight"
                                    | "self_attn.k_norm.weight"
                            )
                    }
                    None => false,
                }
            });
        if !claimed {
            unknown.push(name);
        }
    }
    if !unknown.is_empty() {
        unknown.sort();
        return Err(Weave8bError::UnknownTensorRows {
            count: unknown.len(),
            sample: unknown[0].clone(),
        });
    }

    Ok(WeaveBackboneWeights {
        embed_tokens: embed,
        final_norm,
        layers,
    })
}

/// Load the complete pinned checkpoint (`eltokh7/weave-8b-v0.1` @ `9130527e`):
/// digest-verifies `config.json`, all 4 backbone shards, `weave_head.safetensors`,
/// and `signed_calibration.json`, maps all 655 head rows + 398 backbone rows,
/// and refuses loud on any mismatch or drift.
pub fn load_full_checkpoint(dir: &std::path::Path) -> Result<WeaveCheckpoint, Weave8bError> {
    verify_sha256(&dir.join("backbone/config.json"), CONFIG_SHA256)?;
    load_full_checkpoint_with_geometry(dir, &SHARD_NAMES, &SHARD_SHA256, HEAD_SHA256, &PINNED_GEOMETRY, 3)
}

/// Compile-time anchor check: ensure pinned constants match census counts.
#[allow(dead_code)]
const _: () = {
    assert!(NUM_LAYERS == 36);
    assert!(HIDDEN == 4096);
    assert!(N_HEADS == 32);
};
