//! Plan 645 / rethink plan 024 — Weave-8B constants, typed error surface,
//! weight structs, and I/O bundle types.
//!
//! Every shape in this file matches the pinned HF checkpoint
//! `eltokh7/weave-8b-v0.1` @ `9130527e` (`weave_head.safetensors`: 655 F32
//! rows = 216 backbone delta rows + 439 head rows; 4 BF16 backbone shards =
//! 398 rows; `signed_calibration.json`: `graph` + `n2`).

/// The pinned checkpoint HF commit (plan 024 addendum A.1).
pub const HF_COMMIT: &str = "9130527e";

/// Pinned sha256 of `weave_head.safetensors` (== the HF LFS oid).
pub const HEAD_SHA256: &str = "d11545eaa2c84522e2da2714b434e213185fcffdad8936073cb505484f372481";
/// Pinned sha256 of `signed_calibration.json`.
pub const CALIBRATION_SHA256: &str =
    "70e2090fdbb3c2a73cf0a4ec39e5fab0c9d92a678ed04d12810480aba1e6e31d";
/// Pinned sha256 of `backbone/config.json`.
pub const CONFIG_SHA256: &str = "85c0044a52672f1d93f1d4a81332fdaa391d9a1800b6e658dd1e91fc432a1842";
/// Pinned sha256 of the four backbone shards, in shard order (HF LFS oids).
pub const SHARD_SHA256: [&str; 4] = [
    "0bca7a64cc8cf9e86ada30568fbf973dbc0172ed5d20cdfa954dbeb056e323a5",
    "28607d875cd3041d9076eadf35d4c80ff83e4455c195fd3c7e5c887eaf23f58c",
    "31b80c1bbcc8e360ca28293dd87cb25f054d24ff71380124fb8f94266181a1f3",
    "f03a4ba3131e8e2f9b3a612dd909fd006940cf35ef5967020fc43fa4a510e78d",
];
/// The pinned backbone shard file names, matching [`SHARD_SHA256`].
pub const SHARD_NAMES: [&str; 4] = [
    "backbone/model-00001-of-00004.safetensors",
    "backbone/model-00002-of-00004.safetensors",
    "backbone/model-00003-of-00004.safetensors",
    "backbone/model-00004-of-00004.safetensors",
];

/// The pinned file names beside the checkpoint dir (addendum A.1).
pub const HEAD_FILE: &str = "weave_head.safetensors";
pub const CALIBRATION_FILE: &str = "signed_calibration.json";

/// Pinned Qwen3-Embedding-8B backbone geometry (addendum A.2).
pub const NUM_LAYERS: usize = 36;
pub const HIDDEN: usize = 4096;
pub const N_HEADS: usize = 32;
pub const N_KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const MLP_HIDDEN: usize = 12288;
pub const VOCAB: usize = 151_665;
pub const RMS_EPS: f32 = 1e-6;
pub const ROPE_THETA: f32 = 1_000_000.0;

/// Pinned Weave relational architecture constants (`meta.json` @ `9130527e`).
pub const SPLIT_LAYER: usize = 16;
pub const EVO_LAYER: usize = 20;
pub const PAIR_DIM: usize = 128;
pub const HINT_SYMDIM: usize = 256;
pub const HINT_ASYMDIM: usize = 128;
pub const N_SUBSPACES: usize = 32;
pub const SUBSPACE_DIM: usize = 16;
pub const PF_HEADS: usize = 4;
pub const PHRASE_DIM: usize = 128;
pub const PHRASE_HEADS: usize = 4;
pub const PHRASE_VAL_DIM: usize = 64;
pub const PHRASE_MAX_BINS: usize = 24;
pub const EVO_DIM: usize = 64;
pub const LOOP_LATENT_DIM: usize = 512;
pub const INT_PROJ_DIM: usize = 256;
pub const CHOO_SIOW_ITERS: usize = 30;

/// Total tensors in `weave_head.safetensors` at the real checkpoint pin:
/// 216 backbone delta rows (36 × 6) + 439 head rows = 655.
pub const PINNED_HEAD_TENSOR_COUNT: usize = 655;

/// The backbone geometry bundle (parameterized so synthetic fixtures exercise
/// the same loader + forward paths at tiny sizes).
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
    pub(crate) fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }
    pub(crate) fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
}

/// The pinned real-checkpoint geometry (addendum A.2).
pub const PINNED_GEOMETRY: WeaveGeometry = WeaveGeometry {
    num_layers: NUM_LAYERS,
    hidden: HIDDEN,
    n_heads: N_HEADS,
    n_kv_heads: N_KV_HEADS,
    head_dim: HEAD_DIM,
    mlp_hidden: MLP_HIDDEN,
    vocab: VOCAB,
};

/// Typed refusal surface — every variant names what moved or what is missing.
#[derive(Debug)]
pub enum Weave8bError {
    /// A pinned digest mismatched at load (the C3 law).
    DigestMismatch { file: String, expected: String },
    /// The checkpoint dir was missing a pinned artifact by name.
    MissingArtifact { path: String },
    /// A safetensors row outside the census map (the P11 law).
    UnknownTensorRows { count: usize, sample: String },
    /// A config or tensor shape outside the pinned contract.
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

/// One backbone layer: standard Qwen3 projections + QK norms + the 6 weave
/// cross-attention delta families (addendum A.3's BB table).
#[derive(Debug, Clone, Default)]
pub struct WeaveLayerWeights {
    pub attn_wq: Vec<f32>,           // [N_HEADS*HEAD_DIM, HIDDEN]
    pub attn_wk: Vec<f32>,           // [N_KV_HEADS*HEAD_DIM, HIDDEN]
    pub attn_wv: Vec<f32>,           // [N_KV_HEADS*HEAD_DIM, HIDDEN]
    pub attn_wo: Vec<f32>,           // [HIDDEN, N_HEADS*HEAD_DIM]
    pub gate_proj: Vec<f32>,         // [MLP_HIDDEN, HIDDEN]
    pub up_proj: Vec<f32>,           // [MLP_HIDDEN, HIDDEN]
    pub down_proj: Vec<f32>,         // [HIDDEN, MLP_HIDDEN]
    pub input_norm: Vec<f32>,        // [HIDDEN]
    pub post_attn_norm: Vec<f32>,    // [HIDDEN]
    pub q_norm: Vec<f32>,            // [HEAD_DIM]
    pub k_norm: Vec<f32>,            // [HEAD_DIM]
    pub weave_ssmax_scale: Vec<f32>, // [N_HEADS]
    pub weave_len_bias: Vec<f32>,    // [N_HEADS]
    pub weave_cross_gate: Vec<f32>,  // [N_HEADS]
    pub weave_null_key: Vec<f32>,    // [N_HEADS*HEAD_DIM]
    pub weave_null_bias: Vec<f32>,   // [N_HEADS]
    pub weave_null_cnt: Vec<f32>,    // [N_HEADS]
}

/// The backbone half (no `lm_head` ships — encoder-only, addendum A.2).
#[derive(Debug, Clone, Default)]
pub struct WeaveBackboneWeights {
    pub embed_tokens: Vec<f32>,         // [VOCAB, HIDDEN]
    pub final_norm: Vec<f32>,           // [HIDDEN]
    pub layers: Vec<WeaveLayerWeights>, // [NUM_LAYERS]
}

/// Complete loaded Weave-8B checkpoint: backbone shards + relational head +
/// signed calibration buckets.
#[derive(Debug, Clone)]
pub struct WeaveCheckpoint {
    pub backbone: WeaveBackboneWeights,
    pub head: WeaveHeadWeights,
    pub cal_graph: CalibrationRow,
    pub cal_n2: CalibrationRow,
}

/// Every census family in `weave_head.safetensors` (addendum A.3; 655 rows =
/// 216 backbone deltas + 439 head rows).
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
    pub pf_hint_rule_mlp0: (Vec<f32>, Vec<f32>), // ([384], [384]) LayerNorm
    pub pf_hint_rule_mlp1: (Vec<f32>, Vec<f32>), // ([256, 384], [256]) Linear
    pub pf_hint_rule_mlp3: (Vec<f32>, Vec<f32>), // ([256, 256], [256]) Linear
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
    // pairformer layers ×3 (axial attention + 3 triangle paths + FFN)
    pub pf_layers: Vec<WeavePairformerLayer>,
    // evo feedback (d 64)
    pub evo: WeaveEvoFeedback,
    // loop bridge (latent 512)
    pub loop_latent_down: Vec<f32>, // [512, HIDDEN]
    pub loop_latent_up: Vec<f32>,   // [HIDDEN, 512]
    pub loop_latent_gate: f32,      // [1]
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
    pub int_local_mlp: WeaveIntrinsicMlp,     // LN(769)->Lin(769,256)->GELU->Lin(256,128)
    pub int_fuse_out: WeaveIntrinsicFuse,     // LN(384)->Lin(384,128)->GELU->Lin(128,128)
    pub int_aux_order: (Vec<f32>, Vec<f32>),  // ([1, 128], [1])
    pub int_aux_pres: (Vec<f32>, Vec<f32>),
    pub int_aux_same: (Vec<f32>, Vec<f32>),
    pub int_aux_sign: (Vec<f32>, Vec<f32>),
    pub int_pres_res_head: (Vec<f32>, Vec<f32>), // ([1, 256], [1])
    pub int_sign_res_head: (Vec<f32>, Vec<f32>),
    // phrase scorer
    pub ph_topic_proj: Vec<f32>,               // [128, HIDDEN]
    pub ph_val_proj: Vec<f32>,                 // [64, HIDDEN]
    pub ph_val_norm: (Vec<f32>, Vec<f32>),     // ([64], [64])
    pub ph_cmp_mlp: WeavePhraseCmpMlp,         // LN(256)->Lin(256,96)->GELU->Lin(96,64)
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
    // edge header-FiLM rows: Sequential(LayerNorm(d), Linear(d, 2))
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
    pub row_attn_qkv: Vec<f32>,              // [384, 128]
    pub row_attn_out: (Vec<f32>, Vec<f32>),  // ([128, 128], [128])
    pub row_attn_norm: (Vec<f32>, Vec<f32>), // ([128], [128])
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

/// One triangle-update path (`tri_in` / `tri_out` / `tri_path`).
#[derive(Debug, Clone, Default)]
pub struct WeaveTriPath {
    pub norm_in: (Vec<f32>, Vec<f32>),         // ([128], [128])
    pub proj_a: (Vec<f32>, Vec<f32>),          // ([128, 128], [128])
    pub proj_b: (Vec<f32>, Vec<f32>),          // ([128, 128], [128])
    pub gate_a: (Vec<f32>, Vec<f32>),          // ([128, 128], [128])
    pub gate_b: (Vec<f32>, Vec<f32>),          // ([128, 128], [128])
    pub proj_out: (Vec<f32>, Vec<f32>),        // ([128, 128], [128])
    pub gate_out: (Vec<f32>, Vec<f32>),        // ([128, 128], [128])
    pub proj_sel_out: (Vec<f32>, Vec<f32>),    // ([128, 132], [128])
    pub witness_score_a: (Vec<f32>, Vec<f32>), // ([4, 128], [4])
    pub witness_score_b: (Vec<f32>, Vec<f32>), // ([4, 128], [4])
}

/// `IntrinsicPairBranch.local_mlp`:
/// `Sequential(LayerNorm(769), Linear(769, 256), GELU, Dropout, Linear(256, 128))`.
#[derive(Debug, Clone, Default)]
pub struct WeaveIntrinsicMlp {
    pub ln: (Vec<f32>, Vec<f32>),   // ([769], [769])
    pub fc1: (Vec<f32>, Vec<f32>),  // ([256, 769], [256])
    pub fc2: (Vec<f32>, Vec<f32>),  // ([128, 256], [128])
}

/// `IntrinsicPairBranch.fuse_out`:
/// `Sequential(LayerNorm(384), Linear(384, 128), GELU, Linear(128, 128))`.
#[derive(Debug, Clone, Default)]
pub struct WeaveIntrinsicFuse {
    pub ln: (Vec<f32>, Vec<f32>),  // ([384], [384])
    pub fc1: (Vec<f32>, Vec<f32>), // ([128, 384], [128])
    pub fc2: (Vec<f32>, Vec<f32>), // ([128, 128], [128])
}

/// `PhrasePairCrossScorer.cmp_mlp`:
/// `Sequential(LayerNorm(256), Linear(256, 96), GELU, Dropout, Linear(96, 64), GELU)`.
#[derive(Debug, Clone, Default)]
pub struct WeavePhraseCmpMlp {
    pub ln: (Vec<f32>, Vec<f32>),  // ([256], [256])
    pub fc1: (Vec<f32>, Vec<f32>), // ([96, 256], [96])
    pub fc2: (Vec<f32>, Vec<f32>), // ([64, 96], [64])
}

/// The evo feedback block (`EvoformerPairFeedback`, d 64; one triangle path + FiLM).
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

/// The quoted `hint_cos_mod` `Sequential(Linear(5,32), GELU, Linear(32,4))`.
#[derive(Debug, Clone, Default)]
pub struct WeaveCosMod {
    pub w1: Vec<f32>, // [32, 5]
    pub b1: Vec<f32>, // [32]
    pub w2: Vec<f32>, // [4, 32]
    pub b2: Vec<f32>, // [4]
}

/// The quoted `Sequential(LayerNorm(d), Linear(d, OUT))` film rows.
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
        super::pairformer::layernorm(&mut t, &self.ln_w, &self.ln_b);
        crate::types::matmul(out, &self.lin_w, &t, out_dim, d);
        for (o, slot) in out.iter_mut().enumerate().take(out_dim) {
            *slot += self.lin_b[o];
        }
    }
}

/// The evo triangle path at d 64 (`exclude_diag = true`, `mode = "path"`, no witness).
#[derive(Debug, Clone, Default)]
pub struct WeaveTriPathD64 {
    pub norm_in: (Vec<f32>, Vec<f32>),  // ([64], [64])
    pub proj_a: (Vec<f32>, Vec<f32>),   // ([64, 64], [64])
    pub proj_b: (Vec<f32>, Vec<f32>),   // ([64, 64], [64])
    pub gate_a: (Vec<f32>, Vec<f32>),   // ([64, 64], [64])
    pub gate_b: (Vec<f32>, Vec<f32>),   // ([64, 64], [64])
    pub proj_out: (Vec<f32>, Vec<f32>), // ([64, 64], [64])
    pub gate_out: (Vec<f32>, Vec<f32>), // ([64, 64], [64])
}

/// One signed-calibration bucket (`engine.py` `_apply_signed_calibration`).
#[derive(Debug, Clone, Copy, Default)]
pub struct CalibrationRow {
    pub pres_temp: f64,
    pub pres_bias: f64,
    pub sign_temp: f64,
    pub sign_bias: f64,
}

impl CalibrationRow {
    pub(crate) fn parse(v: &serde_json::Value) -> Result<Self, Weave8bError> {
        let get = |k: &str| -> Result<f64, Weave8bError> {
            v.get(k)
                .and_then(|x| x.as_f64())
                .ok_or_else(|| Weave8bError::ConfigDrift {
                    key: format!("{CALIBRATION_FILE}:{k}"),
                    got: format!("{:?}", v.get(k)),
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

/// Pair-grid bias `[n_items + 1, n_items + 1]` indexed by `segment_ids`
/// (`0` = header row/col of zeros, `1..=n_items` = item pair bias), broadcast
/// over heads in cross-attention (`model.py` `_make_pair_bias_score_mod`).
#[derive(Debug, Clone)]
pub struct WeavePairBias {
    pub n_items: usize,
    /// Flat row-major `(n_items + 1) * (n_items + 1)` bias values.
    pub grid: Vec<f32>,
}

impl WeavePairBias {
    #[inline]
    pub fn at(&self, seg_q: i32, seg_k: i32) -> f32 {
        let stride = self.n_items + 1;
        let sq = (seg_q.max(0) as usize).min(self.n_items);
        let sk = (seg_k.max(0) as usize).min(self.n_items);
        self.grid[sq * stride + sk]
    }
}

/// One packed block: shared header (segment 0) followed by item segments
/// (`1..=n`). Positions run continuously; each item pools at its last token.
#[derive(Debug, Clone)]
pub struct WeaveBatch {
    pub token_ids: Vec<u32>,
    pub segment_ids: Vec<i32>,
    pub cross_valid: Vec<bool>,
    /// Pooled position per item (each item's LAST token).
    pub item_pool_positions: Vec<usize>,
}

impl WeaveBatch {
    /// Pack a block from the header tokens + the per-item token lists.
    pub fn pack(header_tokens: &[u32], item_token_lists: &[Vec<u32>]) -> Self {
        let mut token_ids =
            Vec::with_capacity(header_tokens.len() + item_token_lists.iter().map(Vec::len).sum::<usize>());
        let mut segment_ids = Vec::with_capacity(token_ids.capacity());
        let mut cross_valid = Vec::with_capacity(token_ids.capacity());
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
            if !toks.is_empty() {
                item_pool_positions.push(token_ids.len() - 1);
            }
        }
        Self {
            token_ids,
            segment_ids,
            cross_valid,
            item_pool_positions,
        }
    }

    /// Number of items (segments minus the header).
    pub fn n_items(&self) -> usize {
        self.item_pool_positions.len()
    }

    /// Header pool position: the last segment-0 token (`h_len - 1`), or 0 if empty.
    pub fn header_pos(&self) -> usize {
        self.segment_ids
            .iter()
            .rposition(|&s| s == 0)
            .unwrap_or(0)
    }

    /// Per-query cross-attention stats (`_compute_token_scale_stats` at batch=1):
    /// returns `(log_t_foreign, log_key_len, has_foreign)`.
    pub(crate) fn cross_stats(&self) -> (Vec<f32>, Vec<f32>, Vec<bool>) {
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

    /// Effective cross start (`dialable_cross_start = true`):
    /// `0` when `n_items <= 4`, else `split_layer` (16).
    pub fn eff_cross_start(&self, split_layer: usize) -> usize {
        if self.n_items() <= 4 {
            0
        } else {
            split_layer
        }
    }
}

/// Eval-mode output of `IntrinsicPairBranch::compute_local` (aux heads are
/// train-only and return `None` in eval mode per `model.py` L1844-1851).
#[derive(Debug, Clone)]
pub struct IntrinsicOutput {
    /// `[n_items][n_items][PAIR_DIM]` local pair representations.
    pub z_local: Vec<Vec<Vec<f32>>>,
    /// Whether `item_mask` enables the branch for this block (false when
    /// `eff_cross_start < split_layer`, matching `model.py` L2721-2734 where
    /// `z_local` is zeroed and `item_mask` is all-false).
    pub active: bool,
}

/// Eval-mode output of `PhrasePairCrossScorer::forward` (`model.py` L1624-1631).
#[derive(Debug, Clone)]
pub struct PhraseOutput {
    /// `[n_items][n_items][PAIR_DIM]` — added into `extra_z0` before pairformer layers.
    pub phrase_to_pair: Vec<Vec<Vec<f32>>>,
    /// `[n_items][n_items]` — added to `edge_pres_logits` in `_finalize_heads`.
    pub phrase_pres_logit: Vec<Vec<f32>>,
    /// `[n_items][n_items]` — added to `edge_sign_logits` in `_finalize_heads`.
    pub phrase_sign_logit: Vec<Vec<f32>>,
    /// `[n_items][n_items]` — `sim_sym[:, :, 0]` diagnostic.
    pub tok_sim_top: Vec<Vec<f32>>,
}

/// The pairformer context (batch=1).
pub struct PairformerInput<'a> {
    pub w: &'a WeaveHeadWeights,
    pub header_state: &'a [f32],
    pub item_states: &'a [Vec<f32>],
    /// Backbone hidden size (4096 at real checkpoint; tiny value in fixtures).
    pub hidden: usize,
    /// `[n, n]` hint ids (`HINT_UNKNOWN=0/YES=1/NO=2/OPPOSE=3`).
    pub pair_hints: &'a [Vec<i32>],
    /// `MODE_TO_ID`: same=0/link=1/order=2/edge=3/signed_edge=4.
    pub mode_id: usize,
    /// `item_sides` (link mode's left/right; zeros elsewhere).
    pub item_sides: &'a [i32],
    /// Optional per-item mask (defaults to all-true when `None`).
    pub item_mask: Option<&'a [bool]>,
}

/// Optional P4c slice-3 pair-init inputs injected into `run_pairformer`:
/// `phrase_to_pair` + intrinsic `z_local` (`project_z0` before layers, `fuse`
/// after layers), matching `WeaveModel::_run_pairformer` (`model.py` L2648-2682).
#[derive(Debug, Clone, Copy)]
pub struct PairformerExtras<'a> {
    pub phrase_to_pair: Option<&'a [Vec<Vec<f32>>]>,
    pub intrinsic: Option<&'a IntrinsicOutput>,
    pub recycle_z0: Option<&'a [Vec<Vec<f32>>]>,
}

impl<'a> PairformerExtras<'a> {
    pub fn with_intrinsic(intrinsic: Option<&'a IntrinsicOutput>) -> Self {
        Self {
            phrase_to_pair: None,
            intrinsic,
            recycle_z0: None,
        }
    }
}

/// The pairformer output bundle (quoted `return_subspace_hints=true`).
#[derive(Debug, Clone)]
pub struct PairformerOutput {
    pub z: Vec<Vec<Vec<f32>>>,                  // [n, n, PAIR_DIM]
    pub sub_feat: Vec<Vec<Vec<f32>>>,           // [n, n, 64]
    pub direct_sub_score: Vec<Vec<f32>>,        // [n, n]
    pub w_asym_s: Vec<Vec<f32>>,                // [n, 128]
    pub direct_order_hint_score: Vec<Vec<f32>>, // [n, n]
}

/// The composed pair scores at batch=1.
#[derive(Debug, Clone)]
pub struct PairScores {
    /// `[n * n]` rows of `[support, against, none]` after signed calibration.
    pub signed_edge_probs: Vec<[f64; 3]>,
    /// `[n, n]` same logits.
    pub same_logits: Vec<Vec<f64>>,
    /// `[n, n]` order logits.
    pub order_logits: Vec<Vec<f64>>,
    /// `[n, n]` order comparable logits.
    pub order_comparable_logits: Vec<Vec<f64>>,
    /// `[n, n]` edge logits.
    pub edge_logits: Vec<Vec<f64>>,
    /// `[n, n]` calibrated-before-calibration edge presence logits.
    pub edge_pres_logits: Vec<Vec<f64>>,
    /// `[n, n]` calibrated-before-calibration edge sign logits.
    pub edge_sign_logits: Vec<Vec<f64>>,
    /// `[n, n]` raw link logits.
    pub raw_link_logits: Vec<Vec<f64>>,
    /// Scalar block DEC order curl ratio (`‖order_curl‖₂ / (‖order_masked‖₂ + 1e-6)`).
    pub curl_ratio: f64,
    /// Link block max choo-siow residual (reported, never silenced; `None` when
    /// not a 1:1 link block).
    pub link_max_residual: Option<f64>,
}
