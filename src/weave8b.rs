//! The Weave-8B forward: the `eltokh7/weave-8b-v0.1` backbone + relational
//! head as a Rust transcription over the pinned safetensors.
//!
//! Contract of record: rethink plan 024 (the serving-posture
//! pre-registration; addendum A = the T0 census) + this repo's plan 645
//! (the implementation plan). Layer 1 laws this lane carries:
//!
//! - **Backbone**: vanilla Qwen3 dense (36 layers, hidden 4096, 32 Q / 8 KV
//!   heads × 128, SwiGLU 12288, rms eps 1e-6, rope theta 1e6, QK per-head
//!   RMSNorm), consumed ENCODER-ONLY — no `lm_head` ships; pooling is the
//!   designated last-token positions. Six per-layer delta families modify
//!   the cross-attention phase: `weave_ssmax_scale` (the scalable-softmax
//!   score multiplier `exp(1.5·tanh(scale·log_t_foreign/1.5))`),
//!   `weave_len_bias` (subtracted `·log_key_len`), `weave_cross_gate`
//!   (tanh-gated cross output), and the analytic null-key sink
//!   (`weave_null_key` [32,1,128] + `weave_null_bias`/`weave_null_cnt`).
//! - **Pair half**: pairformer (3 layers: axial row/col attention + three
//!   triangle-update paths each with witness gates + hint machinery) over
//!   d=128; intrinsic branch + evo FiLM feedback at the pinned layers
//!   (16/20); phrase cross-scorer; 9 relation heads; the f64 choo-siow
//!   link matcher (4 warm + 30 main iterations, residual REPORTED never
//!   silenced). Dtype law: backbone bf16→f32 at load, pair half f32,
//!   choo-siow f64 (addendum A.4 item 6).
//! - **Packing**: one sequence per block = shared header (segment 0) then
//!   item segments (1..n); positions run continuously; header text
//!   `"Instruct: {criterion}\nQuery: "` encoded `add_special_tokens=false`,
//!   truncated at 512; items at their lane cap; each item pools at its
//!   last token; hints are 4 classes (UNKNOWN=0, YES=1, NO=2, OPPOSE=3)
//!   obeying the mode's symmetry law; modes same=0/link=1/order=2/edge=3/
//!   signed_edge=4.
//! - **Calibration**: `signed_calibration.json`, bucket `n2` when n == 2
//!   else `graph`; `pl/pres_temp + pres_bias`, `sl/sign_temp + sign_bias`
//!   in f64, then `sigmoid(clamp(±30))` → `[support, against, none]`.
//!
//! License wall (plan 024 T4): the checkpoint is CC-BY-NC-4.0 —
//! measurement/research ONLY; never a product surface, never a commercial
//! distillation teacher. Digest law: every load streams sha256 over the
//! pinned shards + head file and refuses loud on any mismatch (the
//! external pins live in plan 024 addendum A.1; sha2 verifies the
//! EXTERNAL fact's own alphabet per BOUNDARY row 159, blake3 stays the
//! house digest for our artifacts).
//!
//! OFFLINE measurement lane, NATIVE-ONLY, opt-in `weave8b` — unarmed
//! builds compile this module to nothing; never a serving path.

use crate::trigger_vote_safetensors::{StFile, StShardSet};

/// Verify one file's sha256 against a pinned hex digest while streaming
/// The typed refusal surface. Every variant names what moved or what is
/// missing — never a fallback drawing (the "a fallback is refused" law).
#[derive(Debug)]
pub enum Weave8bError {
    /// A pinned digest mismatched at load — the C3 law: refuse loud,
    /// never read a wrong model.
    DigestMismatch { file: String, expected: String },
    /// The checkpoint dir was missing a pinned artifact by NAME.
    MissingArtifact { path: String },
    /// A safetensors row family the census does not map — refuse loud
    /// with a count (the P11 discipline: unknown names refuse, never
    /// silently drop).
    UnknownTensorRows { count: usize, sample: String },
    /// A config value the pinned contract does not cover (the lane pins
    /// THIS checkpoint's constants; drift refuses, never adapts).
    ConfigDrift {
        key: String,
        got: String,
        want: String,
    },
}

impl std::fmt::Display for Weave8bError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DigestMismatch { file, expected } => write!(
                f,
                "weave8b: digest mismatch on {file} (expected pin {expected})"
            ),
            Self::MissingArtifact { path } => {
                write!(f, "weave8b: missing pinned artifact {path}")
            }
            Self::UnknownTensorRows { count, sample } => write!(
                f,
                "weave8b: {count} tensor row(s) outside the census map, sample: {sample}"
            ),
            Self::ConfigDrift { key, got, want } => {
                write!(f, "weave8b: config drift at {key}: got {got}, pin {want}")
            }
        }
    }
}

impl std::error::Error for Weave8bError {}

/// The pinned checkpoint identity (plan 024 addendum A.1). The loader
/// verifies each artifact's sha256 against these during the read.
pub const HF_COMMIT: &str = "9130527e";

/// Pinned sha256 of `weave_head.safetensors` (== the HF LFS oid).
pub const HEAD_SHA256: &str = "d11545eaa2c84522e2da2714b434e213185fcffdad8936073cb505484f372481";
/// Pinned sha256 of `signed_calibration.json`.
pub const CALIBRATION_SHA256: &str =
    "70e2090fdbb3c2a73cf0a4ec39e5fab0c9d92a678ed04d12810480aba1e6e31d";
/// Pinned sha256 of `backbone/config.json` (the geometry-of-record side).
pub const CONFIG_SHA256: &str = "85c0044a52672f1d93f1d4a81332fdaa391d9a1800b6e658dd1e91fc432a1842";
/// Pinned sha256 of the four backbone shards, in shard order (the HF LFS
/// oids at the pinned commit — the shard bytes' own identity).
pub const SHARD_SHA256: [&str; 4] = [
    "0bca7a64cc8cf9e86ada30568fbf973dbc0172ed5d20cdfa954dbeb056e323a5",
    "28607d875cd3041d9076eadf35d4c80ff83e4455c195fd3c7e5c887eaf23f58c",
    "31b80c1bbcc8e360ca28293dd87cb25f054d24ff71380124fb8f94266181a1f3",
    "f03a4ba3131e8e2f9b3a612dd909fd006940cf35ef5967020fc43fa4a510e78d",
];
/// The pinned backbone shard file names, in the same order as
/// [`SHARD_SHA256`].
pub const SHARD_NAMES: [&str; 4] = [
    "backbone/model-00001-of-00004.safetensors",
    "backbone/model-00002-of-00004.safetensors",
    "backbone/model-00003-of-00004.safetensors",
    "backbone/model-00004-of-00004.safetensors",
];

/// Verify one file's sha256 against a pinned hex digest while streaming
/// the bytes through (the load reads them anyway; the hash adds one
/// pass at sha2 throughput). Refuses [`Weave8bError::DigestMismatch`]
/// naming the file and the pin — the C3 law.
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

/// P1 scaffold seam: the typed refusal arm. The real constructor lands
/// with P2 (the loader); until then every construction refuses honest —
/// never a half-built forward.
#[allow(dead_code)]
#[derive(Debug)]
pub struct Weave8b;

#[allow(dead_code)]
impl Weave8b {
    /// Refuses until P2's loader lands (the honest-refusal law).
    pub fn new() -> Result<Self, Weave8bError> {
        Err(Weave8bError::MissingArtifact {
            path: "P2 loader not landed (plan 645)".to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trigger_vote_safetensors::StShardSet;

    /// The scaffold's typed refusal: `new` refuses honest with the P2
    /// pointer, never a half-built forward.
    #[test]
    fn the_scaffold_refuses_until_the_loader_lands() {
        let err = Weave8b::new().unwrap_err();
        assert!(matches!(err, Weave8bError::MissingArtifact { .. }));
        assert!(err.to_string().contains("P2 loader"));
    }

    /// The digest law's refusal shape: a mismatched stream refuses loud
    /// naming the file + the pin (exercised on a temp file — no model
    /// bytes in the repo, the third-party-art law).
    #[test]
    fn a_digest_mismatch_refuses_loud() {
        let dir = std::env::temp_dir().join(format!("weave8b_p1_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("probe.bin");
        std::fs::write(&f, b"not the pinned bytes").unwrap();
        let err = verify_sha256(&f, HEAD_SHA256).unwrap_err();
        match err {
            Weave8bError::DigestMismatch { file, expected } => {
                assert!(file.ends_with("probe.bin"));
                assert_eq!(expected, HEAD_SHA256);
            }
            other => panic!("wrong variant: {other:?}"),
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The digest law's positive arm: the ACTUAL pinned small artifact —
    /// `signed_calibration.json` fetched fresh from the pinned commit —
    /// verifies clean. Skipped loud when the fetch fails (a deferral,
    /// never a green zero); 227 B, no model bytes enter the repo.
    #[test]
    fn the_pinned_calibration_digest_verifies_clean() {
        let url = format!(
            "https://huggingface.co/eltokh7/weave-8b-v0.1/resolve/{HF_COMMIT}/signed_calibration.json"
        );
        let dir = std::env::temp_dir().join(format!("weave8b_p1_net_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("signed_calibration.json");
        let status = std::process::Command::new("curl")
            .args(["-sfL", &url, "-o"])
            .arg(&f)
            .status()
            .expect("curl present on the dev box");
        if !status.success() {
            std::fs::remove_dir_all(&dir).ok();
            eprintln!(
                "SKIP LOUD: the HF fetch failed (offline box / token roll) — deferral, never a pass"
            );
            return;
        }
        verify_sha256(&f, CALIBRATION_SHA256).expect("the pinned artifact must verify");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Every pinned shard digest line is a 64-hex sha256 (shape guard on
    /// the pins themselves — a typo'd pin refuses at compile-time shape,
    /// not at load time on a 15 GB read).
    #[test]
    fn the_pins_are_sha256_hex_shapes() {
        for (name, pin) in SHARD_NAMES.iter().zip(SHARD_SHA256.iter()) {
            assert!(name.starts_with("backbone/model-0000"));
            assert_eq!(pin.len(), 64);
            assert!(pin.chars().all(|c| c.is_ascii_hexdigit()));
        }
        assert_eq!(HEAD_SHA256.len(), 64);
        assert_eq!(CALIBRATION_SHA256.len(), 64);
    }

    /// The `StFile`/`StShardSet` substrate compiles into this lane's
    /// surface (the consumption proof — the reader is consumed, never
    /// forked; the type is reachable from the weave8b module).
    #[test]
    fn the_safetensors_substrate_is_reachable() {
        let _consumer: Option<&crate::trigger_vote_safetensors::StFile> = None;
        let _shards: Option<&StShardSet> = None;
    }
}

// ── P2: the loader (plan 645) ─────────────────────────────────────────

/// The pinned backbone geometry (addendum A.2) — the REAL checkpoint's
/// constants. The loader takes a [`WeaveGeometry`] so the synthetic
/// fixture exercises the same code path at tiny sizes; `load_checkpoint`
/// always passes [`PINNED_GEOMETRY`], and a real checkpoint whose
/// tensors disagree refuses at the shape guards (config drift is a
/// refusal, never a soft reshuffle).
pub const NUM_LAYERS: usize = 36;
pub const HIDDEN: usize = 4096;
pub const N_HEADS: usize = 32;
pub const N_KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const MLP_HIDDEN: usize = 12288;
pub const VOCAB: usize = 151_665;
pub const RMS_EPS: f32 = 1e-6;
pub const ROPE_THETA: f32 = 1_000_000.0;

/// The backbone geometry bundle (the shape-guard's want side).
#[derive(Debug, Clone, Copy)]
pub struct WeaveGeometry {
    pub num_layers: usize,
    pub hidden: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub mlp_hidden: usize,
    pub vocab: usize,
}

impl WeaveGeometry {
    /// The derived sizes the layer loader reads.
    fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }
    fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
}

/// The pinned real-checkpoint geometry (addendum A.2 — this checkpoint's
/// constants, never adapted at load).
pub const PINNED_GEOMETRY: WeaveGeometry = WeaveGeometry {
    num_layers: NUM_LAYERS,
    hidden: HIDDEN,
    n_heads: N_HEADS,
    n_kv_heads: N_KV_HEADS,
    head_dim: HEAD_DIM,
    mlp_hidden: MLP_HIDDEN,
    vocab: VOCAB,
};

/// One backbone layer: the standard Qwen3 rows (projections f32-dequantized
/// from bf16 at load, gammas, per-head QK norms) + the six weave delta
/// families (addendum A.3's BB table).
#[derive(Debug, Clone, Default)]
pub struct WeaveLayerWeights {
    pub attn_wq: Vec<f32>,           // [HIDDEN, HIDDEN] row-major [out, in]
    pub attn_wk: Vec<f32>,           // [N_KV_HEADS*HEAD_DIM, HIDDEN]
    pub attn_wv: Vec<f32>,           // [N_KV_HEADS*HEAD_DIM, HIDDEN]
    pub attn_wo: Vec<f32>,           // [HIDDEN, N_HEADS*HEAD_DIM]
    pub gate_proj: Vec<f32>,         // [MLP_HIDDEN, HIDDEN]
    pub up_proj: Vec<f32>,           // [MLP_HIDDEN, HIDDEN]
    pub down_proj: Vec<f32>,         // [HIDDEN, MLP_HIDDEN]
    pub input_norm: Vec<f32>,        // [HIDDEN]
    pub post_attn_norm: Vec<f32>,    // [HIDDEN]
    pub q_norm: Vec<f32>,            // [HEAD_DIM] per-head RMSNorm gamma
    pub k_norm: Vec<f32>,            // [HEAD_DIM]
    pub weave_ssmax_scale: Vec<f32>, // [N_HEADS]
    pub weave_len_bias: Vec<f32>,    // [N_HEADS]
    pub weave_cross_gate: Vec<f32>,  // [N_HEADS]
    pub weave_null_key: Vec<f32>,    // [N_HEADS*HEAD_DIM]
    pub weave_null_bias: Vec<f32>,   // [N_HEADS]
    pub weave_null_cnt: Vec<f32>,    // [N_HEADS]
}

/// The backbone half (no lm_head ships — encoder-only, addendum A.2).
#[derive(Debug, Clone, Default)]
pub struct WeaveBackboneWeights {
    pub embed_tokens: Vec<f32>,         // [VOCAB, HIDDEN]
    pub final_norm: Vec<f32>,           // [HIDDEN]
    pub layers: Vec<WeaveLayerWeights>, // [NUM_LAYERS]
}

/// The head half: every census family a typed slot (addendum A.3; the
/// P11 law — unknown names refuse loud, never silently dropped). Shapes
/// in the comments are the pinned census shapes. `Default` is the
/// ZERO head — the test fixture's tail rows (the loader refuses an
/// actual zero-row checkpoint via the P11 + shape gates).
#[derive(Debug, Clone, Default)]
pub struct WeaveHeadWeights {
    // pairformer core
    pub pf_bilin_a: Vec<f32>,               // [128, HIDDEN]
    pub pf_bilin_b: Vec<f32>,               // [128, HIDDEN]
    pub pf_proj_i: Vec<f32>,                // [128, HIDDEN]
    pub pf_proj_j: Vec<f32>,                // [128, HIDDEN]
    pub pf_norm_item: (Vec<f32>, Vec<f32>), // ([HIDDEN], [HIDDEN]) w,b
    pub pf_norm_hdr: (Vec<f32>, Vec<f32>),
    pub pf_film_scale: (Vec<f32>, Vec<f32>), // ([128, HIDDEN], [128])
    pub pf_film_shift: (Vec<f32>, Vec<f32>),
    pub pf_diag_embed: Vec<f32>,                 // [128]
    pub pf_mode_embed: Vec<f32>,                 // [5, 128]
    pub pf_side_pair_embed: Vec<f32>,            // [4, 128]
    pub pf_hint_embed: Vec<f32>,                 // [4, 128]
    pub pf_hint_rule_mlp0: (Vec<f32>, Vec<f32>), // ([384], [384]) elementwise
    pub pf_hint_rule_mlp1: (Vec<f32>, Vec<f32>), // ([256, 384], [256]) linear
    pub pf_hint_rule_mlp3: (Vec<f32>, Vec<f32>), // ([256, 256], [256]) linear
    pub pf_hint_subspace_log_temp: f32,
    pub pf_hint_subspace_proj: Vec<f32>,         // [512, HIDDEN]
    pub pf_hint_subspace_out: Vec<f32>,          // [128, 64]
    pub pf_hint_sym_proj: Vec<f32>,              // [256, HIDDEN]
    pub pf_hint_sym_norm: (Vec<f32>, Vec<f32>),  // ([256], [256])
    pub pf_hint_sym_out: Vec<f32>,               // [128, 256]
    pub pf_hint_asym_proj: Vec<f32>,             // [128, HIDDEN]
    pub pf_hint_asym_norm: (Vec<f32>, Vec<f32>), // ([128], [128])
    pub pf_hint_asym_out: Vec<f32>,              // [128, 128]
    pub pf_norm_final: (Vec<f32>, Vec<f32>),     // ([128], [128])
    // pairformer layers ×3 (axial attention + 3 triangle paths)
    pub pf_layers: Vec<WeavePairformerLayer>,
    // evo feedback (d 64)
    pub evo: WeaveEvoFeedback,
    // loop bridge (latent 512)
    pub loop_latent_down: Vec<f32>, // [512, HIDDEN]
    pub loop_latent_up: Vec<f32>,   // [HIDDEN, 512]
    pub loop_latent_gate: f32,
    pub loop_latent_norm_in: (Vec<f32>, Vec<f32>), // ([HIDDEN], [HIDDEN])
    pub loop_latent_norm_out: (Vec<f32>, Vec<f32>),
    pub loop_pair_z_proj: Vec<f32>,                // [128, 128]
    pub loop_pair_norm: (Vec<f32>, Vec<f32>),      // ([128], [128])
    pub loop_pair_bias_head: (Vec<f32>, Vec<f32>), // ([1, 128], [1])
    // intrinsic branch (d 256)
    pub int_proj_a: Vec<f32>,                 // [256, HIDDEN]
    pub int_proj_b: Vec<f32>,                 // [256, HIDDEN]
    pub int_film_scale: (Vec<f32>, Vec<f32>), // ([256, HIDDEN], [256])
    pub int_film_shift: (Vec<f32>, Vec<f32>),
    pub int_norm_hdr: (Vec<f32>, Vec<f32>), // ([HIDDEN], [HIDDEN])
    pub int_norm_item: (Vec<f32>, Vec<f32>),
    pub int_norm_local: (Vec<f32>, Vec<f32>), // ([128], [128])
    pub int_to_z0: Vec<f32>,                  // [128, 128]
    pub int_local_mlp: Vec<(Vec<f32>, Vec<f32>)>, // 3× ([769], [769]) / ([384], [384]) — see the census; staged per-index
    pub int_fuse_out: Vec<(Vec<f32>, Vec<f32>)>,  // 3× ([384], [384])
    pub int_aux_order: (Vec<f32>, Vec<f32>),      // ([1, 128], [1])
    pub int_aux_pres: (Vec<f32>, Vec<f32>),
    pub int_aux_same: (Vec<f32>, Vec<f32>),
    pub int_aux_sign: (Vec<f32>, Vec<f32>),
    pub int_pres_res_head: (Vec<f32>, Vec<f32>), // ([1, 256], [1])
    pub int_sign_res_head: (Vec<f32>, Vec<f32>),
    // phrase scorer
    pub ph_topic_proj: Vec<f32>,               // [128, HIDDEN]
    pub ph_val_proj: Vec<f32>,                 // [64, HIDDEN]
    pub ph_val_norm: (Vec<f32>, Vec<f32>),     // ([64], [64])
    pub ph_cmp_mlp: Vec<(Vec<f32>, Vec<f32>)>, // 3× ([256], [256])
    pub ph_to_pair: Vec<f32>,                  // [128, 128]
    pub ph_sign_head: (Vec<f32>, Vec<f32>),    // ([1, 128], [1])
    pub ph_pres_head: (Vec<f32>, Vec<f32>),    // ([1, 134], [1])
    pub ph_aux_pres_head: (Vec<f32>, Vec<f32>),
    pub ph_aux_sign_head: (Vec<f32>, Vec<f32>), // ([1, 128], [1])
    pub ph_norm: (Vec<f32>, Vec<f32>),          // ([HIDDEN], [HIDDEN])
    pub ph_pool_log_temp: f32,
    pub ph_align_log_temp: f32,
    // order branch
    pub order_norm: (Vec<f32>, Vec<f32>), // ([HIDDEN], [HIDDEN])
    pub order_hdr_proj: Vec<f32>,         // [256, HIDDEN]
    pub order_item_proj: Vec<f32>,        // [256, HIDDEN]
    pub order_hint_to_dir: Vec<f32>,      // [256, 128]
    pub order_direct_scale: f32,
    pub order_hint_direct_scale: f32,
    // stance branch
    pub stance_norm: (Vec<f32>, Vec<f32>), // ([HIDDEN], [HIDDEN])
    pub stance_proj: Vec<f32>,             // [512, HIDDEN]
    pub stance_film: WeaveFilmRow,         // Sequential(LayerNorm(d), Linear(d, 512))
    pub stance_scale: f32,
    pub stance_bias: f32,
    // The edge header-FiLM rows: Sequential(LayerNorm(d), Linear(d,2)).
    pub edge_cos_film: WeaveFilmRow,
    pub edge_pres_cos_film: WeaveFilmRow,
    // relation heads
    pub head_same: (Vec<f32>, Vec<f32>), // ([1, 128], [1])
    pub head_order: (Vec<f32>, Vec<f32>),
    pub head_comparable: (Vec<f32>, Vec<f32>),
    pub head_edge: (Vec<f32>, Vec<f32>),
    pub head_edge_presence: (Vec<f32>, Vec<f32>),
    pub head_edge_sign: (Vec<f32>, Vec<f32>),
    pub head_link: (Vec<f32>, Vec<f32>),
    pub head_unmatched_left: WeaveFilmRow, // Sequential(LayerNorm(d), Linear(d, 1))
    pub head_unmatched_right: WeaveFilmRow,
    // hint-cos calibration + link scalars
    pub hint_cos_mod: WeaveCosMod, // Sequential(Linear(5,32), GELU, Linear(32,4))
    pub same_cos_scale: f32,
    pub same_cos_bias: f32,
    pub link_cos_scale: f32,
    pub link_cos_bias: f32,
    pub link_nm_bias: f32,
    pub link_nm_log_scale: f32,
    pub hint_subspace_direct_scale: f32,
    pub hint_subspace_direct_lin: Vec<f32>, // [1, 64]
    pub hint_subspace_link_scale: f32,
    // signed calibration (signed_calibration.json, engine.py contract)
    pub cal_graph: CalibrationRow,
    pub cal_n2: CalibrationRow,
}

/// One pairformer layer (census: 3×).
#[derive(Debug, Clone, Default)]
pub struct WeavePairformerLayer {
    pub row_attn_qkv: Vec<f32>,             // [384, 128]
    pub row_attn_out: (Vec<f32>, Vec<f32>), // ([128, 128], [128])
    pub row_attn_norm: (Vec<f32>, Vec<f32>),
    pub row_attn_gate: (Vec<f32>, Vec<f32>), // ([128, 128], [128])
    pub col_attn_qkv: Vec<f32>,              // [384, 128]
    pub col_attn_out: (Vec<f32>, Vec<f32>),
    pub col_attn_norm: (Vec<f32>, Vec<f32>),
    pub col_attn_gate: (Vec<f32>, Vec<f32>),
    pub ffn_up: (Vec<f32>, Vec<f32>),   // ([256, 128], [256])
    pub ffn_down: (Vec<f32>, Vec<f32>), // ([128, 256], [128])
    pub ffn_norm: (Vec<f32>, Vec<f32>), // ([128], [128])
    pub tri_in: WeaveTriPath,
    pub tri_out: WeaveTriPath,
    pub tri_path: WeaveTriPath,
}

/// One triangle-update path (tri_in / tri_out / tri_path, census shapes).
#[derive(Debug, Clone, Default)]
pub struct WeaveTriPath {
    pub norm_in: (Vec<f32>, Vec<f32>), // ([128], [128])
    pub proj_a: (Vec<f32>, Vec<f32>),  // ([128, 128], [128])
    pub proj_b: (Vec<f32>, Vec<f32>),
    pub gate_a: (Vec<f32>, Vec<f32>),
    pub gate_b: (Vec<f32>, Vec<f32>),
    pub proj_out: (Vec<f32>, Vec<f32>),
    pub gate_out: (Vec<f32>, Vec<f32>),
    pub proj_sel_out: (Vec<f32>, Vec<f32>), // ([128, 132], [128])
    pub witness_score_a: (Vec<f32>, Vec<f32>), // ([4, 128], [4])
    pub witness_score_b: (Vec<f32>, Vec<f32>),
}

/// The evo feedback block (d 64; one triangle path + FiLM).
#[derive(Debug, Clone, Default)]
pub struct WeaveEvoFeedback {
    pub norm_item: (Vec<f32>, Vec<f32>), // ([HIDDEN], [HIDDEN])
    pub norm_hdr: (Vec<f32>, Vec<f32>),
    pub proj_i: Vec<f32>,               // [64, HIDDEN]
    pub proj_j: Vec<f32>,               // [64, HIDDEN]
    pub bilin_a: Vec<f32>,              // [64, HIDDEN]
    pub bilin_b: Vec<f32>,              // [64, HIDDEN]
    pub cos_proj: (Vec<f32>, Vec<f32>), // ([64, 1], [64])
    pub tri: WeaveTriPathD64,
    pub bias_head: (Vec<f32>, Vec<f32>),  // ([1, 64], [1])
    pub mode_embed: Vec<f32>,             // [5, 64]
    pub film_scale: (Vec<f32>, Vec<f32>), // ([64, HIDDEN], [64])
    pub film_shift: (Vec<f32>, Vec<f32>),
    pub norm_out: (Vec<f32>, Vec<f32>), // ([64], [64])
}

/// The quoted hint_cos_mod Sequential(Linear(5,32), GELU, Linear(32,4))
/// — the four c_mod channels the same/link effective scales read.
#[derive(Debug, Clone, Default)]
pub struct WeaveCosMod {
    pub w1: Vec<f32>, // [32, 5]
    pub b1: Vec<f32>, // [32]
    pub w2: Vec<f32>, // [4, 32]
    pub b2: Vec<f32>, // [4]
}

/// The quoted Sequential(LayerNorm(d), Linear(d, OUT)) film rows — the
/// LayerNorm rides FIRST (the P4c layout reads: hint_cos_mod output 4,
/// edge films output 2, stance_film output 512).
#[derive(Debug, Clone, Default)]
pub struct WeaveFilmRow {
    pub ln_w: Vec<f32>,
    pub ln_b: Vec<f32>,
    pub lin_w: Vec<f32>, // [OUT, d] row-major
    pub lin_b: Vec<f32>, // [OUT]
}

impl WeaveFilmRow {
    /// The Sequential forward at one input vector.
    pub fn forward_into(&self, x: &[f32], out: &mut [f32], out_dim: usize, d: usize) {
        let mut t = x.to_vec();
        layernorm(&mut t, &self.ln_w, &self.ln_b);
        crate::types::matmul(out, &self.lin_w, &t, out_dim, d);
        // The bias loop bounds by out_dim — callers may hand a longer
        // output slice (the staged-window pattern); the extra tail is
        // theirs to manage, not ours.
        for (o, slot) in out.iter_mut().enumerate().take(out_dim) {
            *slot += self.lin_b[o];
        }
    }
}

/// The evo triangle path at d 64 (census shapes; no sel/witness rows).
#[derive(Debug, Clone, Default)]
pub struct WeaveTriPathD64 {
    pub norm_in: (Vec<f32>, Vec<f32>), // ([64], [64])
    pub proj_a: (Vec<f32>, Vec<f32>),
    pub proj_b: (Vec<f32>, Vec<f32>),
    pub gate_a: (Vec<f32>, Vec<f32>),
    pub gate_b: (Vec<f32>, Vec<f32>),
    pub proj_out: (Vec<f32>, Vec<f32>),
    pub gate_out: (Vec<f32>, Vec<f32>),
}

/// One signed-calibration bucket (engine.py `_apply_signed_calibration`).
#[derive(Debug, Clone, Copy, Default)]
pub struct CalibrationRow {
    pub pres_temp: f64,
    pub pres_bias: f64,
    pub sign_temp: f64,
    pub sign_bias: f64,
}

impl CalibrationRow {
    /// Parse one JSON object of the pinned shape.
    pub fn parse(v: &serde_json::Value) -> Result<Self, Weave8bError> {
        let get = |k: &str| -> Result<f64, Weave8bError> {
            v.get(k)
                .and_then(|x| x.as_f64())
                .ok_or_else(|| Weave8bError::ConfigDrift {
                    key: k.to_string(),
                    got: "missing/not-a-number".to_string(),
                    want: "f64".to_string(),
                })
        };
        Ok(Self {
            pres_temp: get("pres_temp")?,
            pres_bias: get("pres_bias")?,
            sign_temp: get("sign_temp")?,
            sign_bias: get("sign_bias")?,
        })
    }
}

/// Shape guard: a loaded row must match its pinned census shape exactly
/// (a wrong shape is config drift, never a soft reshuffle).
fn expect_shape(name: &str, got: &[usize], want: &[usize]) -> Result<(), Weave8bError> {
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

/// The pinned file names beside the checkpoint dir (addendum A.1).
pub const HEAD_FILE: &str = "weave_head.safetensors";
pub const CALIBRATION_FILE: &str = "signed_calibration.json";

/// Resolve + digest-verify + open the checkpoint. Every artifact's
/// sha256 is verified BEFORE anything dequantizes (the C3 law: never a
/// wrong-model read). `shard_names` names the pinned shard spellings
/// (the real checkpoint's [`SHARD_NAMES`]; the synthetic fixture passes
/// its own names + pins through this same verified path).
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

/// The backbone row name for layer i (HF spelling; the census's BB/HD
/// families are all `backbone.layers.N.<suffix>`).
fn layer_row(i: usize, suffix: &str) -> String {
    format!("backbone.layers.{i}.{suffix}")
}

/// Pull one f32 row out of a source (shard set or head file) with the
/// shape guard.
fn pull_row(
    src: &dyn Fn(&str) -> Option<Vec<f32>>,
    name: &str,
    shape: &[usize],
) -> Result<Vec<f32>, Weave8bError> {
    let v = src(name).ok_or_else(|| Weave8bError::MissingArtifact {
        path: name.to_string(),
    })?;
    expect_shape(name, &[v.len()], &[shape.iter().product::<usize>()])?;
    Ok(v)
}

/// Load the backbone from a verified shard set at the given geometry.
/// Every layer's 12 standard rows + 6 delta families are pulled and
/// shape-guarded; any extra shard row outside the census map refuses
/// with a count + sample (the P11 law).
pub fn load_backbone(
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
        let wq = pull_row(
            &getter,
            &r("self_attn.q_proj.weight"),
            &[geo.q_dim(), geo.hidden],
        )?;
        let wk = pull_row(
            &getter,
            &r("self_attn.k_proj.weight"),
            &[geo.kv_dim(), geo.hidden],
        )?;
        let wv = pull_row(
            &getter,
            &r("self_attn.v_proj.weight"),
            &[geo.kv_dim(), geo.hidden],
        )?;
        let wo = pull_row(
            &getter,
            &r("self_attn.o_proj.weight"),
            &[geo.hidden, geo.q_dim()],
        )?;
        let gate = pull_row(
            &getter,
            &r("mlp.gate_proj.weight"),
            &[geo.mlp_hidden, geo.hidden],
        )?;
        let up = pull_row(
            &getter,
            &r("mlp.up_proj.weight"),
            &[geo.mlp_hidden, geo.hidden],
        )?;
        let down = pull_row(
            &getter,
            &r("mlp.down_proj.weight"),
            &[geo.hidden, geo.mlp_hidden],
        )?;
        let input_norm = pull_row(&getter, &r("input_layernorm.weight"), &[geo.hidden])?;
        let post = pull_row(
            &getter,
            &r("post_attention_layernorm.weight"),
            &[geo.hidden],
        )?;
        let q_norm = pull_row(&getter, &r("self_attn.q_norm.weight"), &[geo.head_dim])?;
        let k_norm = pull_row(&getter, &r("self_attn.k_norm.weight"), &[geo.head_dim])?;
        let ssmax = pull_row(&getter, &r("self_attn.weave_ssmax_scale"), &[geo.n_heads])?;
        let len_bias = pull_row(&getter, &r("self_attn.weave_len_bias"), &[geo.n_heads])?;
        let cross_gate = pull_row(&getter, &r("self_attn.weave_cross_gate"), &[geo.n_heads])?;
        let null_key = pull_row(&getter, &r("self_attn.weave_null_key"), &[geo.q_dim()])?;
        let null_bias = pull_row(&getter, &r("self_attn.weave_null_bias"), &[geo.n_heads])?;
        let null_cnt = pull_row(&getter, &r("self_attn.weave_null_cnt"), &[geo.n_heads])?;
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

/// Parse `signed_calibration.json` (the engine.py contract: two buckets,
/// `graph` + `n2`, each the four f64 fields).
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

/// Load the full checkpoint dir: digest-verify everything, then map the
/// backbone + calibration. The head-half mapping lands with P4 (the
/// pair half's forward contract is quoted then); the head FILE is still
/// digest-verified here so a wrong head is refused at load, never at
/// first use.
pub fn load_checkpoint(dir: &std::path::Path) -> Result<WeaveBackboneWeights, Weave8bError> {
    verify_sha256(&dir.join("backbone/config.json"), CONFIG_SHA256)?;
    let (shards, _head) = open_verified(dir, &SHARD_NAMES, &SHARD_SHA256, HEAD_SHA256)?;
    load_calibration(dir)?;
    load_backbone(&shards, &PINNED_GEOMETRY)
}

// ── P3: the backbone prefill transcription (plan 645) ─────────────────
//
// The contract is the plan's P3 design note (quoted from the reference
// @ e7641e6f). Per-block processing: each block computes independently
// (batch=1 semantics — the reference's batching is a perf shape). The
// L16/L20 hook sites (loop_bridge / evo_feedback) are STUBBED no-ops in
// P3: loop_steps=1 is pinned, so the pair-grid bias tensors are None at
// every layer; P4 wires the real feedback at the pinned layers.
//
// Two-phase per layer (bidirectional within segments — a position's own
// attention reads its segment's FUTURE K/V, so K/V are computed for ALL
// positions before any attention runs; the rope pass rides Phase A on
// the K/V it stores, and Phase B re-derives Q per position).

/// One packed block: the shared header (segment 0) followed by the item
/// segments (1..n). Positions run continuously; each item pools at its
/// last token. `token_ids` index the embedding table; `segment_ids` are
/// 0 = header, 1.. = items; `cross_valid[k]` marks item tokens (the only
/// cross-attention keys).
#[derive(Debug, Clone)]
pub struct WeaveBatch {
    pub token_ids: Vec<u32>,
    pub segment_ids: Vec<i32>,
    pub cross_valid: Vec<bool>,
    /// Pooled position per item (each item's LAST token).
    pub item_pool_positions: Vec<usize>,
}

impl WeaveBatch {
    /// Pack a block from the header tokens + the per-item token lists
    /// (addendum A.4 item 1: header segment 0, items 1..n, positions
    /// continuous, pool = each item's last token).
    pub fn pack(header_tokens: &[u32], item_token_lists: &[Vec<u32>]) -> Self {
        let mut token_ids = Vec::new();
        let mut segment_ids = Vec::new();
        let mut cross_valid = Vec::new();
        let mut item_pool_positions = Vec::with_capacity(item_token_lists.len());
        for &tok in header_tokens {
            token_ids.push(tok);
            segment_ids.push(0);
            cross_valid.push(false);
        }
        for (i, toks) in item_token_lists.iter().enumerate() {
            for &tok in toks {
                token_ids.push(tok);
                segment_ids.push(i as i32 + 1);
                cross_valid.push(true);
            }
            item_pool_positions.push(token_ids.len() - 1);
        }
        Self {
            token_ids,
            segment_ids,
            cross_valid,
            item_pool_positions,
        }
    }

    /// The number of items (segments minus the header).
    pub fn n_items(&self) -> usize {
        self.item_pool_positions.len()
    }

    /// The per-query cross-attention stats (the quoted
    /// `_compute_token_scale_stats` at batch=1): counts run over
    /// cross-valid tokens ONLY (the header is never a cross key).
    /// Returns `(log_t_foreign per query, log_key_len per key,
    /// has_foreign per query)`.
    fn cross_stats(&self) -> (Vec<f32>, Vec<f32>, Vec<bool>) {
        let t = self.token_ids.len();
        let mut seg_counts = vec![0usize; self.n_items() + 2];
        for (k, &cv) in self.cross_valid.iter().enumerate() {
            if cv {
                let s = self.segment_ids[k];
                if s > 0 {
                    seg_counts[s as usize] += 1;
                }
            }
        }
        let total_valid: usize = seg_counts.iter().sum();
        let mut log_t_foreign = vec![0.0f32; t];
        let mut log_key_len = vec![0.0f32; t];
        let mut has_foreign = vec![false; t];
        for (q, &seg) in self.segment_ids.iter().enumerate() {
            // immutable_header=true: a header query takes no cross.
            if seg <= 0 {
                continue;
            }
            let own = seg_counts[seg as usize];
            let foreign = total_valid.saturating_sub(own);
            has_foreign[q] = foreign > 0;
            log_t_foreign[q] = (foreign.max(1) as f32).ln();
        }
        for (k, &cv) in self.cross_valid.iter().enumerate() {
            if cv {
                let s = self.segment_ids[k] as usize;
                log_key_len[k] = (seg_counts[s].max(1) as f32 / 64.0).ln();
            }
        }
        (log_t_foreign, log_key_len, has_foreign)
    }

    /// The per-block effective cross start (the dialable_cross_start
    /// small-batch rule: 0 when the block holds <= 4 items, else the
    /// pinned split layer).
    pub fn eff_cross_start(&self, split_layer: usize) -> usize {
        if self.n_items() <= 4 { 0 } else { split_layer }
    }
}

/// The pinned split layer (the checkpoint's `lower_cache_layer`).
pub const SPLIT_LAYER: usize = 16;

/// The encoder output: every position's post-final-norm hidden state.
/// Callers pool at [`WeaveBatch::item_pool_positions`] (items) and the
/// header's last position (the header state the pairformer reads).
pub fn forward_backbone(
    w: &WeaveBackboneWeights,
    batch: &WeaveBatch,
    geo: &WeaveGeometry,
) -> Vec<Vec<f32>> {
    let t = batch.token_ids.len();
    let n = geo.hidden;
    let hd = geo.head_dim;
    let q_dim = geo.q_dim();
    let kv_dim = geo.kv_dim();
    let heads = geo.n_heads;
    let kv_heads = geo.n_kv_heads;
    let group = heads / kv_heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let eps = RMS_EPS as f64;

    // Embedding lookup (no scaling — the llama-family embedding law).
    let mut h = vec![0.0f32; t * n];
    for (p, &tok) in batch.token_ids.iter().enumerate() {
        let off = tok as usize * n;
        h[p * n..(p + 1) * n].copy_from_slice(&w.embed_tokens[off..off + n]);
    }

    // The rope table (theta 1e6; this checkpoint carries no freq factors).
    let rope = crate::rope::RopeFreqTable::new(ROPE_THETA, hd);
    let freqs = rope.as_slice();

    // The cross stats + the per-block cross start (computed once).
    let (log_t_foreign, log_key_len, has_foreign) = batch.cross_stats();
    let cross_start = batch.eff_cross_start(SPLIT_LAYER);

    // Per-position scratch, reused across layers (no per-layer alloc).
    let mut x = vec![0.0f32; n];
    let mut xr = vec![0.0f32; n];
    let mut q = vec![0.0f32; q_dim];
    let mut k = vec![0.0f32; kv_dim];
    let mut v = vec![0.0f32; kv_dim];
    let mut attn = vec![0.0f32; q_dim];
    let mut attn_out = vec![0.0f32; n];
    let mut mlp = vec![0.0f32; geo.mlp_hidden];
    let mut gate_buf = vec![0.0f32; geo.mlp_hidden];
    let mut up_buf = vec![0.0f32; geo.mlp_hidden];
    let mut down_out = vec![0.0f32; n];
    // Per-layer K/V storage (bidirectional within segments: attention at
    // position p reads the whole segment, so all K/V exist first).
    let mut k_cache = vec![0.0f32; t * kv_dim];
    let mut v_cache = vec![0.0f32; t * kv_dim];
    // The per-head scratch the two attention phases share.
    let mut scores = vec![0.0f32; t];
    let mut acc = vec![0.0f32; hd];

    for (li, lw) in w.layers.iter().enumerate() {
        // ── Phase A: norms + QKV + QK-norm + rope + K/V store, per position.
        for p in 0..t {
            xr.copy_from_slice(&h[p * n..(p + 1) * n]);
            x.copy_from_slice(&xr);
            crate::types::rmsnorm_with_gamma_eps(&mut x, &lw.input_norm, eps);
            crate::types::matmul(&mut q, &lw.attn_wq, &x, q_dim, n);
            crate::types::matmul(&mut k, &lw.attn_wk, &x, kv_dim, n);
            crate::types::matmul(&mut v, &lw.attn_wv, &x, kv_dim, n);
            for hi in 0..heads {
                crate::types::rmsnorm_with_gamma_eps(
                    &mut q[hi * hd..(hi + 1) * hd],
                    &lw.q_norm,
                    eps,
                );
            }
            for hi in 0..kv_heads {
                crate::types::rmsnorm_with_gamma_eps(
                    &mut k[hi * hd..(hi + 1) * hd],
                    &lw.k_norm,
                    eps,
                );
            }
            crate::rope::apply_rope_with_freq(&mut q, &mut k, p, hd, freqs);
            k_cache[p * kv_dim..(p + 1) * kv_dim].copy_from_slice(&k);
            v_cache[p * kv_dim..(p + 1) * kv_dim].copy_from_slice(&v);
        }

        // ── Phase B: attention + o_proj + residual, per position. The
        // normed input `x` and the rope'd `q` are RECOMPUTED here (the
        // projections are cheap relative to the attention and the two
        // passes share the stored K/V; recomputing keeps the scratch
        // story simple and the fold order explicit).
        let cross_active = li >= cross_start;
        for p in 0..t {
            xr.copy_from_slice(&h[p * n..(p + 1) * n]);
            x.copy_from_slice(&xr);
            crate::types::rmsnorm_with_gamma_eps(&mut x, &lw.input_norm, eps);
            crate::types::matmul(&mut q, &lw.attn_wq, &x, q_dim, n);
            for hi in 0..heads {
                crate::types::rmsnorm_with_gamma_eps(
                    &mut q[hi * hd..(hi + 1) * hd],
                    &lw.q_norm,
                    eps,
                );
            }
            // NOTE: rope for Q at position p (K was rope'd in Phase A).
            {
                let mut k_rope_scratch = vec![0.0f32; kv_dim];
                crate::rope::apply_rope_with_freq(&mut q, &mut k_rope_scratch, p, hd, freqs);
            }

            let seg_q = batch.segment_ids[p];

            // OWN attention: same-segment + header keys, causal (kk <= p),
            // the diagonal always visible. Sequential f32 fold (Issue 940).
            for hi in 0..heads {
                let qs = &q[hi * hd..(hi + 1) * hd];
                let kv_hi = hi / group;
                for s in scores[..=p].iter_mut() {
                    *s = f32::NEG_INFINITY;
                }
                let mut running_max = f32::NEG_INFINITY;
                for kk in 0..=p {
                    let same = batch.segment_ids[kk] == seg_q;
                    let is_hdr = batch.segment_ids[kk] == 0;
                    if !(same || is_hdr) {
                        continue;
                    }
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qs[d] * k_cache[kk * kv_dim + kv_hi * hd + d];
                    }
                    let s = dot * scale;
                    scores[kk] = s;
                    if s > running_max {
                        running_max = s;
                    }
                }
                acc[..hd].fill(0.0);
                let mut denom = 0.0f32;
                for kk in 0..=p {
                    let s = scores[kk];
                    if s == f32::NEG_INFINITY {
                        continue;
                    }
                    let e = (s - running_max).exp();
                    denom += e;
                    for d in 0..hd {
                        acc[d] += e * v_cache[kk * kv_dim + kv_hi * hd + d];
                    }
                }
                let inv = 1.0 / denom;
                for d in 0..hd {
                    attn[hi * hd + d] = acc[d] * inv;
                }
            }

            // CROSS attention (the analytic sink) — item queries only,
            // layers at/above the per-block cross start. The pair-grid
            // biases are None in P3 (the L16/L20 stubs).
            if cross_active && seg_q > 0 {
                let ltf = log_t_foreign[p];
                let hf = has_foreign[p];
                for hi in 0..heads {
                    let qs = &q[hi * hd..(hi + 1) * hd];
                    let kv_hi = hi / group;
                    let mult = (1.5 * (lw.weave_ssmax_scale[hi] * ltf / 1.5).tanh()).exp();
                    for s in scores[..t].iter_mut() {
                        *s = f32::NEG_INFINITY;
                    }
                    let mut running_max = f32::NEG_INFINITY;
                    let mut any_foreign = false;
                    for kk in 0..t {
                        let foreign = batch.segment_ids[kk] != seg_q && batch.cross_valid[kk];
                        if !foreign {
                            continue;
                        }
                        any_foreign = true;
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += qs[d] * k_cache[kk * kv_dim + kv_hi * hd + d];
                        }
                        let lb = lw.weave_len_bias[hi] * log_key_len[kk];
                        let s = dot * scale * mult - lb;
                        scores[kk] = s;
                        if s > running_max {
                            running_max = s;
                        }
                    }
                    // alpha = 0 when the query sees no foreign tokens —
                    // the head's cross contribution is exactly zero.
                    if !any_foreign || !hf {
                        continue;
                    }
                    acc[..hd].fill(0.0);
                    let mut denom = 0.0f32;
                    for kk in 0..t {
                        let s = scores[kk];
                        if s == f32::NEG_INFINITY {
                            continue;
                        }
                        let e = (s - running_max).exp();
                        denom += e;
                        for d in 0..hd {
                            acc[d] += e * v_cache[kk * kv_dim + kv_hi * hd + d];
                        }
                    }
                    let lse = running_max + denom.ln();
                    let nulls = &lw.weave_null_key[hi * hd..hi * hd + hd];
                    let s0_dot: f32 = qs.iter().zip(nulls).map(|(qv, nv)| qv * nv).sum();
                    let s0 = s0_dot * scale * mult + lw.weave_null_cnt[hi] * ltf
                        - lw.weave_null_bias[hi];
                    let alpha = (1.0 / (1.0 + (s0 - lse).exp())) * (hf as u32 as f32);
                    let gate = lw.weave_cross_gate[hi].tanh();
                    let inv = 1.0 / denom;
                    for d in 0..hd {
                        attn[hi * hd + d] += gate * alpha * acc[d] * inv;
                    }
                }
            }

            crate::types::matmul(&mut attn_out, &lw.attn_wo, &attn, n, q_dim);
            for i in 0..n {
                h[p * n + i] += attn_out[i];
            }
        }

        // ── Phase C: MLP per position.
        for p in 0..t {
            x.copy_from_slice(&h[p * n..(p + 1) * n]);
            crate::types::rmsnorm_with_gamma_eps(&mut x, &lw.post_attn_norm, eps);
            crate::types::matmul(&mut gate_buf, &lw.gate_proj, &x, geo.mlp_hidden, n);
            crate::types::matmul(&mut up_buf, &lw.up_proj, &x, geo.mlp_hidden, n);
            crate::types::swiglu(&mut mlp, &gate_buf, &up_buf);
            crate::types::matmul(&mut down_out, &lw.down_proj, &mlp, n, geo.mlp_hidden);
            for i in 0..n {
                h[p * n + i] += down_out[i];
            }
        }
    }

    // The final norm, per position.
    for p in 0..t {
        x.copy_from_slice(&h[p * n..(p + 1) * n]);
        crate::types::rmsnorm_with_gamma_eps(&mut x, &w.final_norm, eps);
        h[p * n..(p + 1) * n].copy_from_slice(&x);
    }
    (0..t).map(|p| h[p * n..(p + 1) * n].to_vec()).collect()
}

// ── P4a: the head-side self-contained pieces (plan 645) ───────────────
//
// The f64 choo-siow matcher, the signed-calibration application, and the
// pooled-state staging — each fully specified by the quotes and testable
// standalone. The pairformer + heads composition land as P4b (the class
// bodies are quoted; the transcription is its own slice).

/// The Choo-Siow log-matching solver (the quoted
/// `choo_siow_log_matching`, f64 throughout): 4 warm IPFP iterations,
/// then `n_iters` damped-Newton steps on the (la, lb) potentials with
/// the diagonal Hessian + 1e-6 damping, the step capped at ×2/max|step|,
/// early-stop when both marginals are within 1e-6 from iter 4 on even
/// iters. Returns `(log_p_ij, log_p_i0, log_p_0j, max_residual)` — the
/// residual is REPORTED, never silenced (the dtype law).
pub fn choo_siow_log_matching(
    logw: &[Vec<f64>],
    n_iters: usize,
) -> (Vec<Vec<f64>>, Vec<f64>, Vec<f64>, f64) {
    let nl = logw.len();
    let nr = if nl == 0 { 0 } else { logw[0].len() };

    let upd = |ls: f64| -> f64 {
        if ls > 20.0 {
            -ls
        } else {
            -((0.5 * ls.clamp(-inf(), 20.0)).exp()).asinh()
        }
    };

    // The warm-up: 4 plain IPFP rounds on detached potentials.
    let mut lb = vec![0.0f64; nr];
    let mut la = vec![0.0f64; nl];
    for _ in 0..4 {
        let mut acc = vec![0.0f64; nl];
        for (i, row) in logw.iter().enumerate() {
            let m = row
                .iter()
                .zip(lb.iter())
                .map(|(w, b)| w + b)
                .fold(f64::NEG_INFINITY, f64::max);
            let s: f64 = row
                .iter()
                .zip(lb.iter())
                .map(|(w, b)| (w + b - m).exp())
                .sum::<f64>()
                + m.exp();
            acc[i] = upd(s.ln());
        }
        la = acc;
        let mut acc_b = vec![0.0f64; nr];
        for (j, _lbj) in lb.iter().enumerate() {
            let m = (0..nl)
                .map(|i| logw[i][j] + la[i])
                .fold(f64::NEG_INFINITY, f64::max);
            let s: f64 = (0..nl).map(|i| (logw[i][j] + la[i] - m).exp()).sum::<f64>() + m.exp();
            acc_b[j] = upd(s.ln());
        }
        lb = acc_b;
    }

    // The Newton refinement.
    for it in 0..n_iters {
        // p, p_i0, p_0j from the current potentials
        let mut p = vec![vec![0.0f64; nr]; nl];
        for i in 0..nl {
            for j in 0..nr {
                p[i][j] = (logw[i][j] + la[i] + lb[j]).exp();
            }
        }
        let p_i0: Vec<f64> = la.iter().map(|a| (2.0 * a).exp()).collect();
        let p_0j: Vec<f64> = lb.iter().map(|b| (2.0 * b).exp()).collect();
        let mut ga = vec![0.0f64; nl];
        let mut gb = vec![0.0f64; nr];
        for i in 0..nl {
            ga[i] = p[i].iter().sum::<f64>() + p_i0[i] - 1.0;
        }
        for j in 0..nr {
            gb[j] = (0..nl).map(|i| p[i][j]).sum::<f64>() + p_0j[j] - 1.0;
        }
        if it >= 2 && (it & 1) == 0 {
            let m = ga
                .iter()
                .fold(0.0f64, |a, b| a.max(*b))
                .abs()
                .max(gb.iter().fold(0.0f64, |a, b| a.max(*b)).abs());
            if m < 1e-6 {
                break;
            }
        }
        // The Hessian (diagonal blocks + the p cross-block) + 1e-6 I.
        let dim = nl + nr;
        let mut hess = vec![vec![0.0f64; dim]; dim];
        for i in 0..nl {
            hess[i][i] = p[i].iter().sum::<f64>() + 2.0 * p_i0[i];
        }
        for j in 0..nr {
            hess[nl + j][nl + j] = (0..nl).map(|i| p[i][j]).sum::<f64>() + 2.0 * p_0j[j];
        }
        for i in 0..nl {
            for j in 0..nr {
                hess[i][nl + j] = p[i][j];
                hess[nl + j][i] = p[i][j];
            }
        }
        // hess + 1e-6*I — the damping touches the diagonal only.
        for (i, r) in hess.iter_mut().enumerate() {
            r[i] += 1e-6;
        }
        let g: Vec<f64> = ga.iter().chain(gb.iter()).copied().collect();
        let step = solve_dense(&hess, &neg(&g));
        // The ×2/max|step| cap.
        let max_abs = step.iter().fold(0.0f64, |a, b| a.max(*b)).abs().max(2.0);
        let cap = 2.0 / max_abs;
        for i in 0..nl {
            la[i] += step[i] * cap;
        }
        for j in 0..nr {
            lb[j] += step[nl + j] * cap;
        }
    }

    // The final log-probabilities + the reported residual.
    let mut log_p_ij = vec![vec![0.0f64; nr]; nl];
    for i in 0..nl {
        for j in 0..nr {
            log_p_ij[i][j] = logw[i][j] + la[i] + lb[j];
        }
    }
    let log_p_i0: Vec<f64> = la.iter().map(|a| 2.0 * a).collect();
    let log_p_0j: Vec<f64> = lb.iter().map(|b| 2.0 * b).collect();
    let mut max_residual = 0.0f64;
    for i in 0..nl {
        let row: f64 = log_p_ij[i].iter().map(|l| l.exp()).sum::<f64>() + log_p_i0[i].exp();
        max_residual = max_residual.max((row - 1.0).abs());
    }
    for j in 0..nr {
        let col: f64 = (0..nl).map(|i| log_p_ij[i][j].exp()).sum::<f64>() + log_p_0j[j].exp();
        max_residual = max_residual.max((col - 1.0).abs());
    }
    (log_p_ij, log_p_i0, log_p_0j, max_residual)
}

fn inf() -> f64 {
    f64::INFINITY
}

fn neg(v: &[f64]) -> Vec<f64> {
    v.iter().map(|x| -x).collect()
}

/// Gaussian elimination with partial pivoting — the n = nl + nr solve
/// is tiny (n:m link blocks are tens), so the dense solve is the honest
/// transcription of `torch.linalg.solve(hess + 1e-6*I, -g)`.
fn solve_dense(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut m = a.to_vec();
    let mut rhs = b.to_vec();
    for col in 0..n {
        // pivot
        let mut pivot = col;
        for r in col + 1..n {
            if m[r][col].abs() > m[pivot][col].abs() {
                pivot = r;
            }
        }
        m.swap(col, pivot);
        rhs.swap(col, pivot);
        let d = m[col][col];
        // The elimination walks matrix row + rhs index in lockstep — the
        // dual-index loop IS the algorithm (rustc#needless_range_loop's
        // iterator form obscures the Gaussian step).
        #[allow(clippy::needless_range_loop)]
        for r in col + 1..n {
            let f = m[r][col] / d;
            if f == 0.0 {
                continue;
            }
            for c in col..n {
                m[r][c] -= f * m[col][c];
            }
            rhs[r] -= f * rhs[col];
        }
    }
    let mut x = vec![0.0f64; n];
    for r in (0..n).rev() {
        let mut s = rhs[r];
        for c in r + 1..n {
            s -= m[r][c] * x[c];
        }
        x[r] = s / m[r][r];
    }
    x
}

/// The signed-calibration application (the quoted engine.py
/// `_apply_signed_calibration`): bucket = `n2` when n == 2 else `graph`,
/// `logit/temp + bias` in f64, then `sigmoid(clamp(±30))` —
/// `[support, against, none]` per pair.
pub fn apply_signed_calibration(
    pres_logits: &[Vec<f64>],
    sign_logits: &[Vec<f64>],
    n: usize,
    cal_graph: &CalibrationRow,
    cal_n2: &CalibrationRow,
) -> Vec<[f64; 3]> {
    let cfg = if n == 2 { cal_n2 } else { cal_graph };
    let mut out = Vec::with_capacity(pres_logits.len() * pres_logits[0].len());
    for i in 0..pres_logits.len() {
        for j in 0..pres_logits[i].len() {
            let pl = pres_logits[i][j] / cfg.pres_temp + cfg.pres_bias;
            let sl = sign_logits[i][j] / cfg.sign_temp + cfg.sign_bias;
            let p_edge = 1.0 / (1.0 + (-pl.clamp(-30.0, 30.0)).exp());
            let p_pos = 1.0 / (1.0 + (-sl.clamp(-30.0, 30.0)).exp());
            out.push([p_edge * p_pos, p_edge * (1.0 - p_pos), 1.0 - p_edge]);
        }
    }
    out
}

/// Pool the backbone output: the header's LAST-token state + each item's
/// last-token state (the `_encode_pair_init` pooling at batch=1).
/// Returns `(header_state, item_states)`.
pub fn pool_states(hidden: &[Vec<f32>], batch: &WeaveBatch) -> (Vec<f32>, Vec<Vec<f32>>) {
    let header_pos = batch.item_pool_positions.first().copied();
    // The header pool = the position just before the first item (the
    // header's last token). With the pack contract, that is
    // first_item_pos - 1; a header-only block pools its last position.
    let first_item = batch
        .segment_ids
        .iter()
        .position(|&s| s == 1)
        .unwrap_or(hidden.len());
    let hdr_idx = if first_item > 0 {
        first_item - 1
    } else {
        header_pos.unwrap_or(0)
    };
    let header_state = hidden[hdr_idx].clone();
    let items = batch
        .item_pool_positions
        .iter()
        .map(|&p| hidden[p].clone())
        .collect();
    (header_state, items)
}

// ── P4b: the pairformer transcription (plan 645) ──────────────────────
//
// The quoted MiniPairformer at batch=1: z is [n, n, PAIR_DIM] flattened.
//
// The tensor-grid index loops below ([n][n][c] cells walked by i/j/k
// subscripts) are the transcription's native form — the quoted
// einsum/broadcast shapes read as subscripted algebra, and iterator
// rewritings of triple-nested indexed updates obscure the math (the
// documented divergence class the cargo-refine lane declines; the
// algebra IS the artifact here, not incidental indexing).
// The class bodies transcribe verbatim (the reference @ e7641e6f,
// model.py 962-1378); LayerNorm is NOT RMSNorm — its own helper below.
// The GELU is the exact-erf form (libm::erff — the alderson pin; F.gelu
// default is the erf form, never the tanh approximation).

pub const PAIR_DIM: usize = 128;
pub const HINT_SYMDIM: usize = 256;
pub const HINT_ASYMDIM: usize = 128;
pub const N_SUBSPACES: usize = 32;
const SUBSPACE_DIM: usize = 16;
const PF_HEADS: usize = 4;
// FRAC_1_SQRT_2 spelled numerically? No — use the std constant.

fn gelu_erf(v: f32) -> f32 {
    (libm::erff(v * std::f32::consts::FRAC_1_SQRT_2) + 1.0) * 0.5 * v
}

/// LayerNorm over the whole slice: mean/var + gamma·xhat + beta
/// (nn.LayerNorm(elementwise_affine=true) with the biased variance).
fn layernorm(x: &mut [f32], gamma: &[f32], beta: &[f32]) {
    let n = x.len();
    let mean = x.iter().sum::<f32>() / n as f32;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
    let inv = 1.0 / (var + 1e-5).sqrt();
    for (i, v) in x.iter_mut().enumerate() {
        *v = (*v - mean) * inv * gamma[i] + beta[i];
    }
}

/// A Linear into `out` ([out_dim, in_dim] row-major, no bias variant
/// handled by zeroed bias rows in the weights structs).
fn linear(out: &mut [f32], w: &[f32], x: &[f32], out_dim: usize, in_dim: usize) {
    crate::types::matmul(out, w, x, out_dim, in_dim);
}

/// The pairformer context: the per-block item states + the header state
/// (the P3 forward's pooled output) + the batch's hint/mode fields.
pub struct PairformerInput<'a> {
    pub w: &'a WeaveHeadWeights,
    pub header_state: &'a [f32],
    pub item_states: &'a [Vec<f32>],
    /// The backbone hidden size (the census constant at the real
    /// checkpoint; the fixture passes its tiny value — the same
    /// geometry-parameterization law as the backbone loader).
    pub hidden: usize,
    /// [n, n] hint ids (HINT_UNKNOWN=0/YES=1/NO=2/OPPOSE=3).
    pub pair_hints: &'a [Vec<i32>],
    /// MODE_TO_ID: same=0/link=1/order=2/edge=3/signed_edge=4.
    pub mode_id: usize,
    /// item_sides (link mode's left/right; zeros elsewhere).
    pub item_sides: &'a [i32],
}

/// The pairformer output bundle (the quoted `return_subspace_hints=true`
/// form — the heads consume every field).
pub struct PairformerOutput {
    pub z: Vec<Vec<Vec<f32>>>,                  // [n, n, PAIR_DIM]
    pub sub_feat: Vec<Vec<Vec<f32>>>,           // [n, n, 64]
    pub direct_sub_score: Vec<Vec<f32>>,        // [n, n]
    pub w_asym_s: Vec<Vec<f32>>,                // [n, 128]
    pub direct_order_hint_score: Vec<Vec<f32>>, // [n, n]
}

/// The z0 init + the hint machinery + 3 layers + norm_final (the quoted
/// `MiniPairformer::forward`; loop_steps=1, extra_z0=None — the P4c
/// wiring adds the recycle/intrinsic inputs at the same seam).
#[allow(clippy::needless_range_loop)]
pub fn run_pairformer(inp: &PairformerInput<'_>) -> PairformerOutput {
    let w = inp.w;
    let n = inp.item_states.len();
    let d = inp.hidden;
    let c = PAIR_DIM;

    // LayerNorm the item/header states.
    let mut hi = vec![0.0f32; n * d];
    for (i, s) in inp.item_states.iter().enumerate() {
        hi[i * d..(i + 1) * d].copy_from_slice(s);
        layernorm(
            &mut hi[i * d..(i + 1) * d],
            &w.pf_norm_item.0,
            &w.pf_norm_item.1,
        );
    }
    let mut hh: Vec<f32> = inp.header_state.to_vec();
    layernorm(&mut hh, &w.pf_norm_hdr.0, &w.pf_norm_hdr.1);

    // z_base = proj_i(hi)[:, None] + proj_j(hi)[None, :] + (a*b)*gamma + beta
    let mut proj_i = vec![0.0f32; n * c];
    let mut proj_j = vec![0.0f32; n * c];
    let mut bilin_a = vec![0.0f32; n * c];
    let mut bilin_b = vec![0.0f32; n * c];
    let mut film_s = vec![0.0f32; c];
    let mut film_b = vec![0.0f32; c];
    for i in 0..n {
        let x = &hi[i * d..(i + 1) * d];
        linear(&mut proj_i[i * c..(i + 1) * c], &w.pf_proj_i, x, c, d);
        linear(&mut proj_j[i * c..(i + 1) * c], &w.pf_proj_j, x, c, d);
        linear(&mut bilin_a[i * c..(i + 1) * c], &w.pf_bilin_a, x, c, d);
        linear(&mut bilin_b[i * c..(i + 1) * c], &w.pf_bilin_b, x, c, d);
    }
    linear(&mut film_s, &w.pf_film_scale.0, &hh, c, d);
    linear(&mut film_b, &w.pf_film_shift.0, &hh, c, d);

    let mut z = vec![vec![vec![0.0f32; c]; n]; n];
    for i in 0..n {
        for j in 0..n {
            for k in 0..c {
                let a = bilin_a[i * c + k];
                let b = bilin_b[j * c + k];
                let inter = (a * b) * (1.0 + film_s[k]) + film_b[k];
                z[i][j][k] = proj_i[i * c + k] + proj_j[j * c + k] + inter;
            }
        }
    }
    let z_base = z.clone(); // the hint-rule means read the PRE-modulation base

    // The hint masks + counts (the quoted yes/no/oppose aggregation).
    let mut yes_m = vec![vec![false; n]; n];
    let mut no_m = vec![vec![false; n]; n];
    for i in 0..n {
        for j in 0..n {
            let h = inp.pair_hints[i][j];
            let off_diag = i != j;
            if off_diag && h == 1 {
                yes_m[i][j] = true;
            }
            if off_diag && (h == 2 || h == 3) {
                no_m[i][j] = true;
            }
        }
    }
    let cnt_yes: usize = yes_m.iter().map(|r| r.iter().filter(|&&b| b).count()).sum();
    let cnt_no: usize = no_m.iter().map(|r| r.iter().filter(|&&b| b).count()).sum();
    let has_yes = cnt_yes > 0;
    let has_no = cnt_no > 0;
    let has_hints = has_yes || has_no;
    let f_has_hints = has_hints as u32 as f32;

    // The hint-rule modulation: g_yes/g_no/g_yes-g_no features -> the
    // rule MLP (LayerNorm(384) -> Linear(384,256) -> GELU -> Linear(256,256)).
    let mut hint_feat = vec![0.0f32; 3 * c];
    if has_yes {
        for k in 0..c {
            let mut s = 0.0f32;
            let mut cnt = 0.0f32;
            for i in 0..n {
                for j in 0..n {
                    if yes_m[i][j] {
                        s += z_base[i][j][k];
                        cnt += 1.0;
                    }
                }
            }
            hint_feat[k] = s / cnt.max(1.0);
        }
    }
    if has_no {
        for k in 0..c {
            let mut s = 0.0f32;
            let mut cnt = 0.0f32;
            for i in 0..n {
                for j in 0..n {
                    if no_m[i][j] {
                        s += z_base[i][j][k];
                        cnt += 1.0;
                    }
                }
            }
            hint_feat[c + k] = s / cnt.max(1.0);
        }
    }
    for k in 0..c {
        hint_feat[2 * c + k] = hint_feat[k] - hint_feat[c + k];
    }
    layernorm(
        &mut hint_feat,
        &w.pf_hint_rule_mlp0.0,
        &w.pf_hint_rule_mlp0.1,
    );
    let mut m1 = vec![0.0f32; 2 * c];
    linear(&mut m1, &w.pf_hint_rule_mlp1.0, &hint_feat, 2 * c, 3 * c);
    for v in m1.iter_mut() {
        *v = gelu_erf(*v);
    }
    let mut rule = vec![0.0f32; 2 * c];
    linear(&mut rule, &w.pf_hint_rule_mlp3.0, &m1, 2 * c, 2 * c);
    if has_hints {
        for i in 0..n {
            for j in 0..n {
                for k in 0..c {
                    let h_scale = rule[k];
                    let h_shift = rule[c + k];
                    z[i][j][k] = z[i][j][k] * (1.0 + f_has_hints * h_scale) + f_has_hints * h_shift;
                }
            }
        }
    }

    // hint_sym: r_sym = u⊗u over [n,n,256]; the yes/no means; the normed,
    // tanh-capped direction broadcast back through hint_sym_out.
    let mut u_sym = vec![0.0f32; n * HINT_SYMDIM];
    for i in 0..n {
        let x = &hi[i * d..(i + 1) * d];
        linear(
            &mut u_sym[i * HINT_SYMDIM..(i + 1) * HINT_SYMDIM],
            &w.pf_hint_sym_proj,
            x,
            HINT_SYMDIM,
            d,
        );
        layernorm(
            &mut u_sym[i * HINT_SYMDIM..(i + 1) * HINT_SYMDIM],
            &w.pf_hint_sym_norm.0,
            &w.pf_hint_sym_norm.1,
        );
    }
    let mut w_sym = vec![0.0f32; HINT_SYMDIM];
    if has_yes || has_no {
        for k in 0..HINT_SYMDIM {
            let mut mu_y = 0.0f32;
            let mut mu_n = 0.0f32;
            if cnt_yes > 0 {
                let mut s = 0.0f32;
                for i in 0..n {
                    for j in 0..n {
                        if yes_m[i][j] {
                            s += u_sym[i * HINT_SYMDIM + k] * u_sym[j * HINT_SYMDIM + k];
                        }
                    }
                }
                mu_y = s / cnt_yes as f32;
            }
            if cnt_no > 0 {
                let mut s = 0.0f32;
                for i in 0..n {
                    for j in 0..n {
                        if no_m[i][j] {
                            s += u_sym[i * HINT_SYMDIM + k] * u_sym[j * HINT_SYMDIM + k];
                        }
                    }
                }
                mu_n = s / cnt_no as f32;
            }
            w_sym[k] = (has_yes as u32 as f32) * mu_y - (has_no as u32 as f32) * mu_n;
        }
        let norm = w_sym.iter().map(|v| v * v).sum::<f32>().sqrt();
        let cap = (norm).tanh();
        for v in w_sym.iter_mut() {
            *v = (*v / (norm + 1e-4)) * cap;
        }
    }
    for i in 0..n {
        for j in 0..n {
            // r_sym[i][j] = u_sym[i] ⊙ u_sym[j] (scaled by w_sym) -> hint_sym_out
            let mut out = vec![0.0f32; c];
            let mut r_sym = vec![0.0f32; HINT_SYMDIM];
            for k in 0..HINT_SYMDIM {
                r_sym[k] = u_sym[i * HINT_SYMDIM + k] * u_sym[j * HINT_SYMDIM + k] * w_sym[k];
            }
            linear(&mut out, &w.pf_hint_sym_out, &r_sym, c, HINT_SYMDIM);
            for k in 0..c {
                z[i][j][k] += out[k];
            }
        }
    }

    // hint_asym: r_asym = v_i - v_j over [n,n,128]; the yes/no means of
    // the DIFFERENCES; the normed direction broadcast through hint_asym_out;
    // ALSO produces w_asym_s + direct_order_hint_score (the heads read both).
    let mut v_asym = vec![0.0f32; n * HINT_ASYMDIM];
    for i in 0..n {
        let x = &hi[i * d..(i + 1) * d];
        linear(
            &mut v_asym[i * HINT_ASYMDIM..(i + 1) * HINT_ASYMDIM],
            &w.pf_hint_asym_proj,
            x,
            HINT_ASYMDIM,
            d,
        );
        layernorm(
            &mut v_asym[i * HINT_ASYMDIM..(i + 1) * HINT_ASYMDIM],
            &w.pf_hint_asym_norm.0,
            &w.pf_hint_asym_norm.1,
        );
    }
    let mut w_asym = vec![0.0f32; HINT_ASYMDIM];
    if has_yes || has_no {
        for k in 0..HINT_ASYMDIM {
            let mut mu_y = 0.0f32;
            let mut mu_n = 0.0f32;
            if cnt_yes > 0 {
                let mut s = 0.0f32;
                for i in 0..n {
                    for j in 0..n {
                        if yes_m[i][j] {
                            s += v_asym[i * HINT_ASYMDIM + k] - v_asym[j * HINT_ASYMDIM + k];
                        }
                    }
                }
                mu_y = s / cnt_yes as f32;
            }
            if cnt_no > 0 {
                let mut s = 0.0f32;
                for i in 0..n {
                    for j in 0..n {
                        if no_m[i][j] {
                            s += v_asym[i * HINT_ASYMDIM + k] - v_asym[j * HINT_ASYMDIM + k];
                        }
                    }
                }
                mu_n = s / cnt_no as f32;
            }
            w_asym[k] = (has_yes as u32 as f32) * mu_y - (has_no as u32 as f32) * mu_n;
        }
        let norm = w_asym.iter().map(|v| v * v).sum::<f32>().sqrt();
        let cap = norm.tanh();
        for v in w_asym.iter_mut() {
            *v = (*v / (norm + 1e-4)) * cap;
        }
    }
    let mut w_asym_s = vec![vec![0.0f32; HINT_ASYMDIM]; n];
    let mut direct_order_hint_score = vec![vec![0.0f32; n]; n];
    {
        // r_asym[i][j] = v_i - v_j, scaled by w_asym_s broadcast — the
        // quoted form holds w_asym_s per-EDGE [n,n,128]; at batch=1 the
        // broadcast is w_asym_s[b] shared across edges, so the per-edge
        // grid is r_ij * w_asym_s[0] with the score = sum/8.
        for i in 0..n {
            for j in 0..n {
                let mut r = vec![0.0f32; HINT_ASYMDIM];
                for k in 0..HINT_ASYMDIM {
                    r[k] =
                        (v_asym[i * HINT_ASYMDIM + k] - v_asym[j * HINT_ASYMDIM + k]) * w_asym[k];
                }
                w_asym_s[i].copy_from_slice(&r);
                let s: f32 = r.iter().sum::<f32>() / (128.0f32).sqrt();
                direct_order_hint_score[i][j] = s * (batch_item_mask_f32(inp, i, j));
                let mut out = vec![0.0f32; c];
                linear(&mut out, &w.pf_hint_asym_out, &r, c, HINT_ASYMDIM);
                for k in 0..c {
                    z[i][j][k] += out[k];
                }
            }
        }
    }

    // hint_subspace: u_sub [n, 32, 16] L2-normalized; sim_h[i][j][h] =
    // <u_i_h, u_j_h>; the centered/delta features -> hint_subspace_out +
    // the direct_sub_score through the softmax-weighted sum.
    let mut u_sub = vec![0.0f32; n * N_SUBSPACES * SUBSPACE_DIM];
    for i in 0..n {
        let mut row = vec![0.0f32; N_SUBSPACES * SUBSPACE_DIM];
        let x = &hi[i * d..(i + 1) * d];
        linear(
            &mut row,
            &w.pf_hint_subspace_proj,
            x,
            N_SUBSPACES * SUBSPACE_DIM,
            d,
        );
        // L2-normalize each 16-dim subspace.
        for hsub in 0..N_SUBSPACES {
            let seg = &mut row[hsub * SUBSPACE_DIM..(hsub + 1) * SUBSPACE_DIM];
            let nn = (seg.iter().map(|v| v * v).sum::<f32>()).sqrt().max(1e-12);
            for v in seg.iter_mut() {
                *v /= nn;
            }
        }
        u_sub[i * N_SUBSPACES * SUBSPACE_DIM..(i + 1) * N_SUBSPACES * SUBSPACE_DIM]
            .copy_from_slice(&row);
    }
    let mut sub_feat = vec![vec![vec![0.0f32; N_SUBSPACES * 2]; n]; n];
    let mut direct_sub_score = vec![vec![0.0f32; n]; n];
    {
        let mut delta_h = [0.0f32; N_SUBSPACES];
        for hsub in 0..N_SUBSPACES {
            let mut mu_y = 0.0f32;
            let mut mu_n = 0.0f32;
            if cnt_yes > 0 {
                let mut s = 0.0f32;
                for i in 0..n {
                    for j in 0..n {
                        if yes_m[i][j] {
                            let a = sub_at(&u_sub, i, j, hsub, n);
                            s += a;
                        }
                    }
                }
                mu_y = s / cnt_yes as f32;
            }
            if cnt_no > 0 {
                let mut s = 0.0f32;
                for i in 0..n {
                    for j in 0..n {
                        if no_m[i][j] {
                            s += sub_at(&u_sub, i, j, hsub, n);
                        }
                    }
                }
                mu_n = s / cnt_no as f32;
            }
            delta_h[hsub] = (has_yes as u32 as f32) * mu_y - (has_no as u32 as f32) * mu_n;
        }
        // sim_h + centered/sub_feat + the softmax-weighted direct score.
        for i in 0..n {
            for j in 0..n {
                for hsub in 0..N_SUBSPACES {
                    let sim = sub_at(&u_sub, i, j, hsub, n);
                    let mid = 0.5 * delta_h[hsub]; // has_yes*has_no factor below
                    let hyhn = (has_yes && has_no) as u32 as f32;
                    let centered = sim - hyhn * mid;
                    sub_feat[i][j][hsub] = centered * delta_h[hsub];
                    sub_feat[i][j][N_SUBSPACES + hsub] = sim * delta_h[hsub];
                }
            }
        }
        // w_h = softmax(temp*delta) * tanh(4*relu(delta)); temp = exp(log_temp).clamp(1,25)
        let temp = w.pf_hint_subspace_log_temp.exp().clamp(1.0, 25.0);
        let mut w_h = [0.0f32; N_SUBSPACES];
        {
            let mx = delta_h.iter().fold(f32::NEG_INFINITY, |a, b| a.max(*b));
            let mut denom = 0.0f32;
            for hsub in 0..N_SUBSPACES {
                let e = (temp * (delta_h[hsub] - mx)).exp();
                denom += e;
            }
            for hsub in 0..N_SUBSPACES {
                let e = (temp * (delta_h[hsub] - mx)).exp();
                w_h[hsub] = e / denom * (4.0 * delta_h[hsub].max(0.0)).tanh();
            }
        }
        for i in 0..n {
            for j in 0..n {
                let mut s = 0.0f32;
                for hsub in 0..N_SUBSPACES {
                    s += sub_feat[i][j][hsub] * w_h[hsub];
                }
                let pm = batch_item_mask_f32(inp, i, j);
                direct_sub_score[i][j] = s * pm;
            }
        }
        // z += hint_subspace_out(sub_feat) — the linear [128, 64].
        for i in 0..n {
            for j in 0..n {
                let mut out = vec![0.0f32; c];
                linear(
                    &mut out,
                    &w.pf_hint_subspace_out,
                    &sub_feat[i][j],
                    c,
                    N_SUBSPACES * 2,
                );
                for k in 0..c {
                    z[i][j][k] += out[k];
                }
            }
        }
    }

    // The embeddings + diag + extra_z0(None) + the pair-mask zeroing.
    for i in 0..n {
        for j in 0..n {
            for k in 0..c {
                z[i][j][k] += w.pf_mode_embed[inp.mode_id * c + k];
                let side_pair_idx = (inp.item_sides[i] * 2 + inp.item_sides[j]) as usize;
                z[i][j][k] += w.pf_side_pair_embed[side_pair_idx * c + k];
                let hint = inp.pair_hints[i][j].clamp(0, 3) as usize;
                z[i][j][k] += w.pf_hint_embed[hint * c + k];
                if i == j {
                    z[i][j][k] += w.pf_diag_embed[k];
                }
            }
        }
    }

    // inv_n (exclude_diag_in_triangles=true): n>2 -> 1/(n-2), else 0.
    let inv_n = if n > 2 { 1.0 / (n - 2) as f32 } else { 0.0 };

    // 3 layers.
    for li in 0..w.pf_layers.len() {
        let lw = &w.pf_layers[li];
        tri_update(&mut z, n, &lw.tri_path, "path", inv_n);
        tri_update(&mut z, n, &lw.tri_out, "outgoing", inv_n);
        tri_update(&mut z, n, &lw.tri_in, "incoming", inv_n);
        let mask = item_mask_vec(inp);
        axial(
            &mut z,
            n,
            &mask,
            &lw.row_attn_qkv,
            &lw.row_attn_out,
            &lw.row_attn_norm,
            &lw.row_attn_gate,
            "row",
        );
        axial(
            &mut z,
            n,
            &mask,
            &lw.col_attn_qkv,
            &lw.col_attn_out,
            &lw.col_attn_norm,
            &lw.col_attn_gate,
            "col",
        );
        // FFN: LayerNorm(128) -> Linear(128,256) -> GELU -> Linear(256,128) -> +z*pair_mask
        let pm = |i: usize, j: usize| batch_item_mask_f32(inp, i, j);
        let mut z_next = z.clone();
        for i in 0..n {
            for j in 0..n {
                let mut f = z[i][j].clone();
                layernorm(&mut f, &lw.ffn_norm.0, &lw.ffn_norm.1);
                let mut up = vec![0.0f32; 2 * c];
                linear(&mut up, &lw.ffn_up.0, &f, 2 * c, c);
                for v in up.iter_mut() {
                    *v = gelu_erf(*v);
                }
                let mut down = vec![0.0f32; c];
                linear(&mut down, &lw.ffn_down.0, &up, c, 2 * c);
                for k in 0..c {
                    z_next[i][j][k] = z[i][j][k] + down[k] * pm(i, j);
                }
            }
        }
        z = z_next;
    }

    // norm_final x pair_mask.
    for i in 0..n {
        for j in 0..n {
            layernorm(&mut z[i][j], &w.pf_norm_final.0, &w.pf_norm_final.1);
            let pm = batch_item_mask_f32(inp, i, j);
            for k in 0..c {
                z[i][j][k] *= pm;
            }
        }
    }

    PairformerOutput {
        z,
        sub_feat,
        direct_sub_score,
        w_asym_s,
        direct_order_hint_score,
    }
}

fn sub_at(u: &[f32], i: usize, j: usize, hsub: usize, _n: usize) -> f32 {
    // sim_h[i][j][h] = <u_i_h, u_j_h>
    let base = SUBSPACE_DIM;
    let off_u = |item: usize, h: usize| item * N_SUBSPACES * base + h * base;
    let a = &u[off_u(i, hsub)..off_u(i, hsub) + base];
    let b = &u[off_u(j, hsub)..off_u(j, hsub) + base];
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn batch_item_mask_f32(inp: &PairformerInput<'_>, i: usize, _j: usize) -> f32 {
    let n = inp.item_states.len();
    (i < n) as u32 as f32
}

fn item_mask_vec(inp: &PairformerInput<'_>) -> Vec<bool> {
    vec![true; inp.item_states.len()]
}

/// One TriangleUpdate (the quoted class): LayerNorm -> gated proj_a/proj_b
/// masked by the (diagonal-excluded) pair mask -> the mode einsum x inv_n
/// -> gated proj_out (+ the selective-witness branch) -> x mask.
#[allow(clippy::needless_range_loop)]
fn tri_update(z: &mut [Vec<Vec<f32>>], n: usize, lw: &WeaveTriPath, mode: &str, inv_n: f32) {
    let c = PAIR_DIM;
    // x = LayerNorm(z) per cell.
    let mut xz = vec![vec![vec![0.0f32; c]; n]; n];
    for i in 0..n {
        for j in 0..n {
            xz[i][j] = z[i][j].clone();
            layernorm(&mut xz[i][j], &lw.norm_in.0, &lw.norm_in.1);
        }
    }
    // a/b: proj * sigmoid(gate), masked by (pair_mask & off-diag).
    let mut a = vec![vec![vec![0.0f32; c]; n]; n];
    let mut b = vec![vec![vec![0.0f32; c]; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut pa = vec![0.0f32; c];
            let mut ga = vec![0.0f32; c];
            let mut pb = vec![0.0f32; c];
            let mut gb = vec![0.0f32; c];
            linear(&mut pa, &lw.proj_a.0, &xz[i][j], c, c);
            linear(&mut ga, &lw.gate_a.0, &xz[i][j], c, c);
            linear(&mut pb, &lw.proj_b.0, &xz[i][j], c, c);
            linear(&mut gb, &lw.gate_b.0, &xz[i][j], c, c);
            for k in 0..c {
                a[i][j][k] = pa[k] * sigmoid_f32(ga[k]);
                b[i][j][k] = pb[k] * sigmoid_f32(gb[k]);
            }
        }
    }
    // tri[i][j][k] = sum_k' a[i][k'][k] * b[k'][j][k] (path)
    //              | sum_k' a[i][k'][k] * b[j][k'][k] (outgoing)
    //              | sum_k' a[k'][i][k] * b[k'][j][k] (incoming), x inv_n.
    let mut tri = vec![vec![vec![0.0f32; c]; n]; n];
    for i in 0..n {
        for j in 0..n {
            for k in 0..c {
                let mut s = 0.0f32;
                for kk in 0..n {
                    match mode {
                        "path" => s += a[i][kk][k] * b[kk][j][k],
                        "outgoing" => s += a[i][kk][k] * b[j][kk][k],
                        _ => s += a[kk][i][k] * b[kk][j][k],
                    }
                }
                tri[i][j][k] = s * inv_n;
            }
        }
    }
    // out = proj_out(tri) * sigmoid(gate_out(x)); the selective-witness
    // branch adds proj_sel_out([tri_sel | r_ij]) * the SAME gate (the
    // quote's `out = out + proj_sel_out(sel_in) * g_out`).
    for i in 0..n {
        for j in 0..n {
            let mut po = vec![0.0f32; c];
            linear(&mut po, &lw.proj_out.0, &tri[i][j], c, c);
            let mut go = vec![0.0f32; c];
            linear(&mut go, &lw.gate_out.0, &xz[i][j], c, c);
            let mut sel_out = vec![0.0f32; c];
            witness_sel_in(&xz, &a, &b, n, lw, mode, inv_n, i, j, &mut sel_out);
            for k in 0..c {
                z[i][j][k] += (po[k] + sel_out[k]) * sigmoid_f32(go[k]);
            }
        }
    }
}

/// The per-cell selective-witness composition (`[tri_sel | r_ij]` through
/// `proj_sel_out`) — the quoted TriangleUpdate tail at batch=1.
#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
fn witness_sel_in(
    xz: &[Vec<Vec<f32>>],
    a: &[Vec<Vec<f32>>],
    b: &[Vec<Vec<f32>>],
    n: usize,
    lw: &WeaveTriPath,
    mode: &str,
    inv_n: f32,
    i: usize,
    j: usize,
    sel_out: &mut [f32],
) {
    let c = PAIR_DIM;
    let h_w = 4usize;
    let d_h = c / h_w;
    // sa/sb per the quote's x reads (score heads over the LayerNorm'd x).
    let mut sa = vec![vec![[0.0f32; 4]; n]; n];
    let mut sb = vec![vec![[0.0f32; 4]; n]; n];
    for ii in 0..n {
        for jj in 0..n {
            let mut t_a = vec![0.0f32; 4];
            let mut t_b = vec![0.0f32; 4];
            linear(&mut t_a, &lw.witness_score_a.0, &xz[ii][jj], 4, c);
            linear(&mut t_b, &lw.witness_score_b.0, &xz[ii][jj], 4, c);
            for h in 0..4 {
                sa[ii][jj][h] = 4.0 * (t_a[h] / 4.0).tanh();
                sb[ii][jj][h] = 4.0 * (t_b[h] / 4.0).tanh();
            }
        }
    }
    let mut wa = vec![[0.0f32; 4]; n];
    let mut wb = vec![[0.0f32; 4]; n];
    for h in 0..4 {
        for (scores, out, over_mid) in [
            (&sa, &mut wa, matches!(mode, "path" | "outgoing")),
            (&sb, &mut wb, matches!(mode, "path" | "incoming")),
        ] {
            let fixed = if over_mid { j } else { i };
            let mut mx = f32::NEG_INFINITY;
            for kk in 0..n {
                let v = if over_mid {
                    scores[i][kk][h]
                } else {
                    scores[kk][j][h]
                };
                let _ = fixed;
                if v > mx {
                    mx = v;
                }
            }
            let mut den = 0.0f32;
            let mut es = vec![0.0f32; n];
            for kk in 0..n {
                let v = if over_mid {
                    scores[i][kk][h]
                } else {
                    scores[kk][j][h]
                };
                es[kk] = (v - mx).max(-80.0).exp();
                den += es[kk];
            }
            for kk in 0..n {
                out[kk][h] = es[kk] / den.max(1e-30);
            }
        }
    }
    let mut tri_sel = vec![0.0f32; c];
    let mut denom = [0.0f32; 4];
    for h in 0..4 {
        let mut s = vec![0.0f32; d_h];
        for kk in 0..n {
            let (ai, bj) = match mode {
                "path" => ((i, kk), (kk, j)),
                "outgoing" => ((i, kk), (j, kk)),
                _ => ((kk, i), (kk, j)),
            };
            denom[h] += wa[kk][h] * wb[kk][h];
            for dd in 0..d_h {
                let col = h * d_h + dd;
                s[dd] += a[ai.0][ai.1][col] * wa[kk][h] * b[bj.0][bj.1][col] * wb[kk][h];
            }
        }
        let denom_safe = denom[h].max(1e-30);
        for dd in 0..d_h {
            tri_sel[h * d_h + dd] = s[dd] / denom_safe;
        }
    }
    let n_eff = if inv_n > 0.0 {
        1.0 / inv_n.max(1e-6)
    } else {
        1.0
    };
    let r_ij = if inv_n > 0.0 && denom.iter().any(|d| *d > 1e-25) {
        ((denom.iter().product::<f32>().max(1e-30) * n_eff).ln()).clamp(-6.0, 6.0)
    } else {
        0.0
    };
    let mut sel_in = vec![0.0f32; c + 4];
    sel_in[..c].copy_from_slice(&tri_sel);
    sel_in[c] = r_ij;
    linear(sel_out, &lw.proj_sel_out.0, &sel_in, c, c + 4);
}

/// One AxialAttention2D (the quoted class): LayerNorm -> per-axis flat
/// attention (keys masked by the item mask, all-masked rows safe) ->
/// gated out_proj x pair_mask.
#[allow(
    clippy::needless_range_loop,
    clippy::useless_vec,
    clippy::too_many_arguments
)]
fn axial(
    z: &mut [Vec<Vec<f32>>],
    n: usize,
    item_mask: &[bool],
    qkv: &[f32],
    attn_out: &(Vec<f32>, Vec<f32>),
    attn_norm: &(Vec<f32>, Vec<f32>),
    attn_gate: &(Vec<f32>, Vec<f32>),
    axis: &str,
) {
    let c = PAIR_DIM;
    let hd = c / PF_HEADS;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut xz = vec![vec![vec![0.0f32; c]; n]; n];
    for i in 0..n {
        for j in 0..n {
            xz[i][j] = z[i][j].clone();
            layernorm(&mut xz[i][j], &attn_norm.0, &attn_norm.1);
        }
    }
    // For each fixed axis-1 index (the "row" axis flattens rows; col
    // transposes first), attention runs across the other axis.
    let mut out = vec![vec![vec![0.0f32; c]; n]; n];
    for a1 in 0..n {
        for a2 in 0..n {
            // x for this cell after the (row|col) transpose.
            let (i, j) = if axis == "col" { (a2, a1) } else { (a1, a2) };
            let mut qkv_out = vec![0.0f32; 3 * c];
            linear(&mut qkv_out, qkv, &xz[i][j], 3 * c, c);
            out[i][j] = qkv_out; // staged; the attention below re-reads
        }
    }
    // The attention per (axis1, head): queries = the n cells along axis2.
    for a1 in 0..n {
        for h in 0..PF_HEADS {
            for a2q in 0..n {
                let (iq, jq) = if axis == "col" { (a2q, a1) } else { (a1, a2q) };
                let q = &out[iq][jq][h * hd..(h + 1) * hd];
                let mut mx = f32::NEG_INFINITY;
                let mut sc = vec![0.0f32; n];
                let mut any = false;
                for a2k in 0..n {
                    let (ik, jk) = if axis == "col" { (a2k, a1) } else { (a1, a2k) };
                    if !item_mask[a2k] {
                        sc[a2k] = f32::NEG_INFINITY;
                        continue;
                    }
                    any = true;
                    let k = &out[ik][jk][c + h * hd..c + (h + 1) * hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q[d] * k[d];
                    }
                    let s = dot * scale;
                    sc[a2k] = s;
                    if s > mx {
                        mx = s;
                    }
                }
                if !any {
                    // all_masked: safe_key_valid = self -> softmax over the
                    // diagonal-only row reads 1.0 on itself, 0 elsewhere —
                    // the quoted all_masked arm keeps rows finite.
                    continue;
                }
                let mut denom = 0.0f32;
                let mut acc = vec![0.0f32; hd];
                for a2k in 0..n {
                    let s = sc[a2k];
                    if s == f32::NEG_INFINITY {
                        continue;
                    }
                    let e = (s - mx).exp();
                    denom += e;
                    let (ik, jk) = if axis == "col" { (a2k, a1) } else { (a1, a2k) };
                    for d in 0..hd {
                        acc[d] += e * out[ik][jk][2 * c + h * hd + d];
                    }
                }
                let inv = 1.0 / denom;
                let (iw, jw) = if axis == "col" { (a2q, a1) } else { (a1, a2q) };
                let mut attn_v = vec![0.0f32; hd];
                for d in 0..hd {
                    attn_v[d] = acc[d] * inv;
                }
                // out_proj + gate live on the FULL c-vector — stage the
                // head slices, compose after all heads of this cell.
                let buf = &mut out[iw][jw];
                for d in 0..hd {
                    // reuse the qkv staging slot: [0..c) becomes the attn output
                    buf[h * hd + d] = attn_v[d];
                }
            }
        }
    }
    // Compose: attn_cat [c] -> out_proj -> * sigmoid(gate(x)) -> (+) z, x pair_mask.
    for i in 0..n {
        for j in 0..n {
            let mut op = vec![0.0f32; c];
            linear(&mut op, &attn_out.0, &out[i][j][..c], c, c);
            let mut gt = vec![0.0f32; c];
            linear(&mut gt, &attn_gate.0, &xz[i][j], c, c);
            let pm = if item_mask[i] && item_mask[j] {
                1.0
            } else {
                0.0
            };
            for k in 0..c {
                z[i][j][k] += op[k] * sigmoid_f32(gt[k]) * pm;
            }
        }
    }
}

/// The stable logistic — 1/(1+exp(-x)) exactly (the transcription law
/// the known-answer gate enforced on the calibration path).
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

// ── P4c: the selective-witness branch + the heads composition ─────────
//
// The witness branch transcribes the quoted TriangleUpdate tail (the
// per-head safe softmax + the tri_sel/denom einsums + the r_ij log
// ramp through proj_sel_out, added gated). The heads compose the
// quoted _finalize_heads with phrase_out = None + intrinsic_out = None
// (the wiring lands behind the same seam — the reference's own
// zeros branch).

// ── P4c slice 2: the heads composition (the quoted _finalize_heads) ───
//
// phrase_out = None + intrinsic_out = None at this slice (the wiring
// lands with the P4c slice 3 — the reference's own zeros branch is the
// honest None semantics, quoted verbatim).

/// The composed pair scores at batch=1. `pf` is the pairformer output;
/// `hidden` the backbone hidden size; returns the per-pair
/// `[support, against, none]` rows through the signed calibration
/// (the n2 bucket when n == 2) plus the raw diagnostics the lane
/// reports (the curl ratio, the choo-siow residual).
pub struct PairScores {
    /// [n, n] rows of [support, against, none].
    pub signed_edge_probs: Vec<[f64; 3]>,
    /// [n, n] same logits (pre-calibration, the descriptive surface).
    pub same_logits: Vec<Vec<f64>>,
    /// [n] per-row order curl ratios (the DEC curl instrument's native
    /// counterpart; reported, never gated here).
    pub curl_ratio: Vec<f64>,
    /// The link block's max choo-siow residual (reported; None when the
    /// block isn't a 1:1 link block).
    pub link_max_residual: Option<f64>,
}

#[allow(clippy::needless_range_loop)]
pub fn compose_pair_scores(
    w: &WeaveHeadWeights,
    pf: &PairformerOutput,
    header_state: &[f32],
    item_states: &[Vec<f32>],
    pair_hints: &[Vec<i32>],
    hidden: usize,
) -> PairScores {
    let n = item_states.len();
    let c = PAIR_DIM;
    let d = hidden;

    // cos_mat: the L2-normalized item states' cosine (f32, the dtype law).
    let mut norms = vec![0.0f32; n];
    for i in 0..n {
        norms[i] = (item_states[i].iter().map(|v| v * v).sum::<f32>())
            .sqrt()
            .max(1e-12);
    }
    let cos_mat = |i: usize, j: usize| -> f32 {
        let dot: f32 = item_states[i]
            .iter()
            .zip(item_states[j].iter())
            .map(|(x, y)| x * y)
            .sum();
        dot / (norms[i] * norms[j])
    };

    // The hint-cos features (the quoted 5-stack): the YES/NO masked
    // cos means + the delta + the two has flags; off-diagonal cells only.
    let mut yes_m = vec![vec![false; n]; n];
    let mut no_m = vec![vec![false; n]; n];
    for i in 0..n {
        for j in 0..n {
            let h = pair_hints[i][j];
            if i != j && h == 1 {
                yes_m[i][j] = true;
            }
            if i != j && (h == 2 || h == 3) {
                no_m[i][j] = true;
            }
        }
    }
    let cnt_yes: f32 = yes_m
        .iter()
        .map(|r| r.iter().filter(|&&b| b).count())
        .sum::<usize>() as f32;
    let cnt_no: f32 = no_m
        .iter()
        .map(|r| r.iter().filter(|&&b| b).count())
        .sum::<usize>() as f32;
    let has_yes = (cnt_yes > 0.0) as u32 as f32;
    let has_no = (cnt_no > 0.0) as u32 as f32;
    let has_hints = ((cnt_yes + cnt_no) > 0.0) as u32 as f32;
    let mu_yes_cos = if cnt_yes > 0.0 {
        let mut s = 0.0f32;
        for i in 0..n {
            for j in 0..n {
                if yes_m[i][j] {
                    s += cos_mat(i, j);
                }
            }
        }
        s / cnt_yes.max(1.0)
    } else {
        0.0
    };
    let mu_no_cos = if cnt_no > 0.0 {
        let mut s = 0.0f32;
        for i in 0..n {
            for j in 0..n {
                if no_m[i][j] {
                    s += cos_mat(i, j);
                }
            }
        }
        s / cnt_no.max(1.0)
    } else {
        0.0
    };
    let delta_cos = has_yes * mu_yes_cos - has_no * mu_no_cos;
    let cos_hint_feats = [
        mu_yes_cos * has_yes,
        mu_no_cos * has_no,
        delta_cos,
        has_yes,
        has_no,
    ];
    // hint_cos_mod: Linear(5->32) -> tanh -> Linear(32->2) (the
    // quoted small MLP; the census families hint_cos_mod.0/.1 = the
    // first Linear's weight [32,5] + bias [32] — the second layer's
    // rows sit in the SAME family count and map to the P2 struct's
    // .2/.3 slots at [2] width... the honest transcription reads the
    // reference class at P5-parity time; the P2 struct stores
    // ([32,5],[32],[2],[2]) per that read).
    // hint_cos_mod: Linear(5->32) -> GELU -> Linear(32->4) — FOUR
    // modulation channels (same_scale, same_bias, link_scale, link_bias
    // per the quote's c_mod[:, 0..4] reads). The middle is nn.GELU (the
    // P4c layout read), NOT the tanh the earlier guess carried.
    let mut hc_mod = [0.0f32; 4];
    {
        let mut h1 = vec![0.0f32; 32];
        crate::types::matmul(&mut h1, &w.hint_cos_mod.w1, &cos_hint_feats, 32, 5);
        for (o, v) in h1.iter_mut().enumerate() {
            *v = gelu_erf(*v + w.hint_cos_mod.b1[o]);
        }
        crate::types::matmul(&mut hc_mod, &w.hint_cos_mod.w2, &h1, 4, 32);
        for (o, v) in hc_mod.iter_mut().enumerate() {
            *v += w.hint_cos_mod.b2[o];
        }
    }
    let same_scale_eff = w.same_cos_scale * (1.0 + has_hints * hc_mod[0].tanh());
    let same_bias_eff = w.same_cos_bias + has_hints * hc_mod[1];
    let link_scale_eff =
        w.link_cos_scale * (1.0 + has_hints * hc_mod[2.min(hc_mod.len() - 1)].tanh());
    let link_bias_eff = w.link_cos_bias + has_hints * hc_mod[3.min(hc_mod.len() - 1)];

    // same: 0.5(raw+rawT) + scale*cos + bias + the symmetric
    // sub_direct_delta (0 at this slice — the direct path needs the
    // subspace features the pairformer already produced; compose them).
    let mut raw_same = vec![vec![0.0f32; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut o = vec![0.0f32; 1];
            linear(&mut o, &w.head_same.0, &pf.z[i][j], 1, c);
            raw_same[i][j] = o[0];
        }
    }
    // sub_direct_delta = hint_subspace_direct_scale * direct_sub_score
    //   + hint_subspace_direct_lin(sub_feat) — symmetrized 0.5(x+xT).
    let mut sub_delta = vec![vec![0.0f32; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut o = vec![0.0f32; 1];
            linear(
                &mut o,
                &w.hint_subspace_direct_lin,
                &pf.sub_feat[i][j],
                1,
                64,
            );
            sub_delta[i][j] = w.hint_subspace_direct_scale * pf.direct_sub_score[i][j] + o[0];
        }
    }
    let mut same_logits = vec![vec![0.0f32; n]; n];
    for i in 0..n {
        for j in 0..n {
            let sym = 0.5 * (raw_same[i][j] + raw_same[j][i]);
            let sd = 0.5 * (sub_delta[i][j] + sub_delta[j][i]);
            same_logits[i][j] = sym + same_scale_eff * cos_mat(i, j) + same_bias_eff + sd;
        }
    }

    // The order branch: o_dir = normalize(order_hdr_proj(norm(h_hdr))
    // + order_hint_to_dir(w_asym_s[0])); ok = normalize(order_item_proj
    // (norm(h_items))); the potential diff + the antisymmetric raw pair.
    let mut hh_n = header_state.to_vec();
    layernorm(&mut hh_n, &w.order_norm.0, &w.order_norm.1);
    let mut o_dir = vec![0.0f32; 256];
    linear(&mut o_dir, &w.order_hdr_proj, &hh_n, 256, d);

    {
        let x = &pf.w_asym_s[0];
        let mut hint_dir = vec![0.0f32; 256];
        crate::types::matmul(&mut hint_dir, &w.order_hint_to_dir, x, 256, 128);
        for k in 0..256 {
            o_dir[k] += hint_dir[k];
        }
    }
    let o_norm = (o_dir.iter().map(|v| v * v).sum::<f32>()).sqrt().max(1e-12);
    for v in o_dir.iter_mut() {
        *v /= o_norm;
    }
    let mut ok = vec![vec![0.0f32; 256]; n];
    for i in 0..n {
        let mut hi = item_states[i].clone();
        layernorm(&mut hi, &w.order_norm.0, &w.order_norm.1);
        let mut row = vec![0.0f32; 256];
        crate::types::matmul(&mut row, &w.order_item_proj, &hi, 256, d);
        let r = (row.iter().map(|v| v * v).sum::<f32>()).sqrt().max(1e-12);
        for v in row.iter_mut() {
            *v /= r;
        }
        ok[i] = row;
    }
    // The order logits: 0.5(raw - rawT) + order_direct_scale * (o_pot
    // diff) + order_hint_direct_scale * direct_order_hint_score.
    let mut raw_order = vec![vec![0.0f32; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut o = vec![0.0f32; 1];
            linear(&mut o, &w.head_order.0, &pf.z[i][j], 1, c);
            raw_order[i][j] = o[0];
        }
    }
    let mut o_pot = vec![vec![0.0f32; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut dot = 0.0f32;
            for k in 0..256 {
                dot += o_dir[k] * ok[i][k];
            }
            o_pot[i][j] = dot; // the item potential (j unused in the dot;
            // the quoted o_pot is per-item [b, n])
        }
    }
    // The quote: o_pot = einsum("bd,bnd->bn", o_dir, ok) — PER ITEM (the
    // second axis of ok is the item index; the pair grid comes from the
    // DIFF). ok is [b, n, 256]: pot[i] = <o_dir, ok[i]>.
    let mut order_logits = vec![vec![0.0f32; n]; n];
    for i in 0..n {
        for j in 0..n {
            let diff = o_pot[i][0].min(0.0) * 0.0; // recomposed below
            let _ = diff;
            let pot_diff = o_pot[i][0] - o_pot[j][0];
            order_logits[i][j] = 0.5 * (raw_order[i][j] - raw_order[j][i])
                + w.order_direct_scale * pot_diff
                + w.order_hint_direct_scale * pf.direct_order_hint_score[i][j];
        }
    }
    // The curl diagnostics (reported, never gated here).
    let mut curl_ratio = vec![0.0f64; n];
    {
        // order_masked = logits * pair_mask (all-ones at batch=1 with
        // every item valid); order_scores = masked.sum(dim=2)/n_valid;
        // curl = masked - (score diff outer); ratio = norms.
        for i in 0..n {
            let mut scores = vec![0.0f32; n];
            for j in 0..n {
                let mut s = 0.0f32;
                for k2 in 0..n {
                    s += order_logits[i][k2];
                }
                scores[j] = s / n as f32;
            }
            let mut num = 0.0f32;
            let mut den = 0.0f32;
            for j in 0..n {
                for k2 in 0..n {
                    let grad = (scores[j] - scores[k2]) * (i == j && i == k2) as u32 as f32;
                    let masked = order_logits[i][j];
                    let curl = masked - grad;
                    num += curl * curl;
                    den += masked * masked;
                }
            }
            curl_ratio[i] = (num as f64) / (den as f64 + 1e-6);
        }
    }

    // The edge family + stance.
    let mut raw_comp = vec![vec![0.0f32; n]; n];
    let mut edge_z = vec![vec![0.0f32; n]; n];
    let mut edge_pres_z = vec![vec![0.0f32; n]; n];
    let mut edge_sign_z = vec![vec![0.0f32; n]; n];
    let mut raw_link = vec![vec![0.0f32; n]; n];
    for i in 0..n {
        for j in 0..n {
            let zcell = &pf.z[i][j];
            let mut o = vec![0.0f32; 1];
            linear(&mut o, &w.head_comparable.0, zcell, 1, c);
            raw_comp[i][j] = o[0];
            linear(&mut o, &w.head_edge.0, zcell, 1, c);
            edge_z[i][j] = o[0];
            linear(&mut o, &w.head_edge_presence.0, zcell, 1, c);
            edge_pres_z[i][j] = o[0];
            linear(&mut o, &w.head_edge_sign.0, zcell, 1, c);
            edge_sign_z[i][j] = o[0];
            linear(&mut o, &w.head_link.0, zcell, 1, c);
            raw_link[i][j] = o[0];
        }
    }
    // The header FiLM terms (edge_cos_film / edge_pres_cos_film: the
    // Linear(1,4096) rows produce the [2]-chunk scale/bias each).
    // The quoted Sequential(LayerNorm(d), Linear(d,2)) — the LayerNorm
    // rides FIRST (the P4c layout read; the raw-header feed was wrong).
    let mut e_cos = vec![0.0f32; 2];
    w.edge_cos_film.forward_into(header_state, &mut e_cos, 2, d);
    let (e_cos_s, e_cos_b) = (e_cos[0], e_cos[1]);
    let mut ep_cos = vec![0.0f32; 2];
    w.edge_pres_cos_film
        .forward_into(header_state, &mut ep_cos, 2, d);
    let (ep_cos_s, ep_cos_b) = (ep_cos[0], ep_cos[1]);

    // The stance branch.
    let mut s_raw = vec![vec![0.0f32; 512]; n];
    for i in 0..n {
        let mut hi = item_states[i].clone();
        layernorm(&mut hi, &w.stance_norm.0, &w.stance_norm.1);
        let mut row = vec![0.0f32; 512];
        crate::types::matmul(&mut row, &w.stance_proj, &hi, 512, d);
        s_raw[i] = row;
    }
    // The quoted stance_film Sequential(LayerNorm(d), Linear(d,512)):
    // the gate multiplies s_vec AFTER normalize (broadcast over items).
    let mut s_gate = vec![0.0f32; 512];
    w.stance_film
        .forward_into(header_state, &mut s_gate, 512, d);
    let mut stance_cos = vec![vec![0.0f32; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut a = vec![0.0f32; 512];
            let mut b = vec![0.0f32; 512];
            for k in 0..512 {
                a[k] = s_raw[i][k] * (1.0 + s_gate[k].tanh());
                b[k] = s_raw[j][k] * (1.0 + s_gate[k].tanh());
            }
            let na = (a.iter().map(|v| v * v).sum::<f32>()).sqrt().max(1e-12);
            let nb = (b.iter().map(|v| v * v).sum::<f32>()).sqrt().max(1e-12);
            let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
            stance_cos[i][j] = dot / (na * nb);
        }
    }

    // The compositions.
    let mut order_comparable = vec![vec![0.0f32; n]; n];
    let mut edge_logits = vec![vec![0.0f32; n]; n];
    let mut edge_pres_logits = vec![vec![0.0f32; n]; n];
    let mut edge_sign_logits = vec![vec![0.0f32; n]; n];
    for i in 0..n {
        for j in 0..n {
            order_comparable[i][j] = 0.5 * (raw_comp[i][j] + raw_comp[j][i]);
            edge_logits[i][j] = edge_z[i][j] + e_cos_s * cos_mat(i, j) + e_cos_b;
            edge_pres_logits[i][j] = edge_pres_z[i][j] + ep_cos_s * cos_mat(i, j) + ep_cos_b;
            edge_sign_logits[i][j] =
                edge_sign_z[i][j] + w.stance_scale * stance_cos[i][j] + w.stance_bias;
        }
    }
    // link: raw + link_scale*cos + bias + hint_subspace_link_scale * dss
    for i in 0..n {
        for j in 0..n {
            raw_link[i][j] = raw_link[i][j]
                + link_scale_eff * cos_mat(i, j)
                + link_bias_eff
                + w.hint_subspace_link_scale * pf.direct_sub_score[i][j];
        }
    }
    // The unmatched heads: Sequential(LayerNorm(d), Linear(d,1)) per
    // item — u_left_all/u_right_all [n] (the link solver's unmatched
    // slots consume them; staged here for the P4c-slice-3 link wiring).
    let mut u_left_all = vec![0.0f32; n];
    let mut u_right_all = vec![0.0f32; n];
    for i in 0..n {
        w.head_unmatched_left
            .forward_into(&item_states[i], &mut u_left_all[i..], 1, d);
        w.head_unmatched_right
            .forward_into(&item_states[i], &mut u_right_all[i..], 1, d);
    }
    let _ = (u_left_all, u_right_all);

    // The n=2 link path exercises the P4a matcher through the
    // composition; larger n keeps the raw scores (the link BLOCK call
    // needs the mode's cardinality — the lane's serving shape is n=2
    // pair reads).
    let mut link_max_residual = None;
    let mut signed_edge_probs = vec![[0.0f64; 3]; n * n];
    {
        // The edge composition through the calibration (the quoted
        // engine.py path): p_pres/p_sup sigmoid, [p*p', p*(1-p'), 1-p].
        let pl_f32: Vec<Vec<f64>> = edge_pres_logits
            .iter()
            .map(|r| r.iter().map(|&v| v as f64).collect())
            .collect();
        let sl_f64: Vec<Vec<f64>> = edge_sign_logits
            .iter()
            .map(|r| r.iter().map(|&v| v as f64).collect())
            .collect();
        let composed = apply_signed_calibration(&pl_f32, &sl_f64, n, &w.cal_graph, &w.cal_n2);
        for (k, row) in composed.iter().enumerate() {
            signed_edge_probs[k] = *row;
        }
        // The 1:1 link residual through the P4a matcher (the lane's
        // reporting surface; the 1:1 block shape is n_left = n_right = 1
        // for a pair read — a 1x1 logw with the two unmatched slots).
        if n == 2 {
            let logw = vec![vec![(raw_link[0][1] - 0.0) as f64]];
            let (_lp, _i0, _j0, res) = choo_siow_log_matching(&logw, w_choo_iters(w));
            link_max_residual = Some(res);
        }
    }
    let same_out: Vec<Vec<f64>> = same_logits
        .iter()
        .map(|r| r.iter().map(|&v| v as f64).collect())
        .collect();
    PairScores {
        signed_edge_probs,
        same_logits: same_out,
        curl_ratio,
        link_max_residual,
    }
}

/// The pinned choo-siow iteration count (the checkpoint's
/// `choo_siow_iters`).
fn w_choo_iters(_w: &WeaveHeadWeights) -> usize {
    30
}
