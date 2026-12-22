//! The target-geometry census (riir-infer Issue 1270 — riir-train Research
//! 509, arXiv:2611.38504 "Manifold Pretraining Engineering"): the
//! checkpoint↔DESIGNED-manifold arm of the alignment-census family. For a
//! concept's identified items (numbers first, months second) the model's
//! residual states `H_L` at the matched relative depths are compared with
//! the items' CLOSED-FORM target coordinates `F_G` (helix / circle) through
//! the centred-Gram linear CKA — relation-only matching, invariant to
//! translation, rotation and isotropic scaling.
//!
//! Complementary to Issue 1268 (`alignment_census`): that arm answers "did
//! this checkpoint drift from THAT checkpoint" (paired Procrustes, two
//! models); this arm answers "does this checkpoint carry the geometry the
//! computation needs" (one model vs a designed target). Offline by
//! construction — a census instrument, never a serving path.
//!
//! # Consumed substrate (one home each, never a fork)
//!
//! - Targets: `katgpt_core::geometry_targets` (`helix3_into`,
//!   `helix3_n_into`, `circle_into` — katgpt-rs Issue 1258).
//! - Statistic: `katgpt_core::data_probe::linear_cka_into` (feature-space
//!   form, f64 sequential folds, Issue-940 order pin, the measured
//!   shape-degeneracy flag — katgpt-rs Issue 1258).
//! - Depth pairing + deterministic RNG: `alignment_census::layer_at_fraction`
//!   and `alignment_census_fixture::SplitMix64` (Issue 1268, consumed).
//! - Capture: the `closed_form_write::CaptureSink` seam (the bin).
//!
//! # Item identification (the T1 refusal contract)
//!
//! An item is identified when `encode(prefix + item_text)` equals
//! `encode(prefix)` followed by the item's own tokens (prefix stability),
//! every item's token sequence is distinct, and — under the STRICT
//! [`ItemReadout::SingleToken`] posture — the item is exactly one token.
//! Measured 2026-12-03 on the qwen35 GGUF tokenizer
//! (`tokenizer.ggml.pre = qwen35`): every digit is its own pre-token, so
//! only 0..9 are single-token and the numbers concept REFUSES loud under the
//! strict posture (the issue's premise "every number ≤ 999 is single-token"
//! does not hold for this family). [`ItemReadout::LastToken`] is the
//! explicit opt-in multi-token posture — the residual at the item's FINAL
//! sub-token — carried per row in the payload so the two postures are
//! never pooled.
//!
//! # Regime law (the 1268 v2 lesson)
//!
//! Every row carries `k` (the measured centred rank of H, or its dimension
//! bound when the rank cannot reach `n−1` — the substrate's `rank_h`),
//! `n_items`, the target width `df`, and the substrate's
//! `shape_degenerate` flag. A shuffled-pairing baseline (the regime floor,
//! same H, permuted item→target rows) rides beside every clean read:
//! readings are quoted against their own regime baseline, never pooled
//! blind across rows; distinctness bands come from the first real cell.

use anyhow::{Context as _, Result, bail};
use katgpt_core::data_probe::{LinearCkaScratch, linear_cka_into};
use katgpt_core::geometry_targets::{
    HELIX3_N_PERIODS, HELIX3_PERIODS, circle_into, helix_dims, helix3_into, helix3_n_into,
};
use rayon::prelude::*;

use crate::alignment_census::layer_at_fraction;
use crate::alignment_census_fixture::SplitMix64;
use crate::target_geometry_readiness::ReadinessRecord;

/// Canonical payload magic (the census-family convention: ALGC1/NEUCEN1).
pub const CGEO_MAGIC: &[u8; 5] = b"CGEO1";
/// Payload format version (bumped with the golden fixture, never silently).
/// v2 (T3+T4): rows grew `n_fit` + a flags byte (bit0 shape-degenerate,
/// bit1 fit-interpolates), row kinds 3/4 (the T4 self-read arm), and a
/// trailing readiness section (T3). v3 (T5): a trailing ablation section
/// (the subspace-ablation arm records) appended after readiness. A v1/v2
/// payload refuses loud at the version check — never misparsed into the
/// wider row.
pub const FORMAT_VERSION: u8 = 3;
/// Fewest items a relation Gram is read over (below this the centred Gram
/// has rank ≤ 2 and every CKA reading is near-trivially high).
pub const MIN_ITEMS: usize = 4;
/// Default shuffled-pairing permutations per (concept, depth) — the regime
/// floor is their MEAN.
pub const DEFAULT_SHUFFLES: usize = 4;
/// The T2 noise ladder: additive Gaussian noise on the TARGET at `ε × σ_F`
/// (σ_F = RMS of the centred target), projected OFF the centred target's
/// column space (see `off_manifold_noise` — the property that makes strict
/// monotonicity provable at every n, not a coin flip on small concepts).
/// Six levels (the issue's ≥ 5); one draw reused across levels (common
/// random numbers).
pub const LADDER_EPS: [f64; 6] = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0];
/// The PAPER's gain endpoints (arXiv:2611.38504): `(CKA, gain in points)`.
/// PROVENANCE rows only — rendered beside the ladder, never written into
/// the payload, never a measured-here claim (the Research-509 weakest-point
/// law).
pub const PAPER_PROVENANCE: [(f64, f64); 2] = [(0.95, 11.8), (0.29, -6.9)];
/// T4 self-read arm: the ridge of the closed-form (dual / kernel) least-
/// squares read-out, RELATIVE to the train fold's mean kernel diagonal
/// (`λ = SELF_READ_RIDGE_REL · tr(K)/n_fit`). Pinned, not tuned — a
/// numerical floor that makes the centred (rank n_fit−1) kernel solvable,
/// near the minimum-norm interpolant. Changing it bumps FORMAT_VERSION.
pub const SELF_READ_RIDGE_REL: f64 = 1e-3;
/// Domain tag XOR'd into the probe-digest seed for the T4 fold draw — a
/// SEPARATE SplitMix64 stream, so the T1/T2 draws (shuffles, ladder noise)
/// stay bit-identical to the v1 rows of the same probe pool.
const FOLD_SEED_TAG: u64 = 0x1270_7404_5E1F_0000;
/// The paper's self-read provenance (arXiv:2611.38504 via riir-train
/// Research 509 §1 "Targets" row): targets read out of a mature model work
/// 75–85% as well as the clean helix. PROVENANCE only — rendered beside the
/// T4 rows, never written into the payload, never a measured-here claim.
pub const PAPER_SELF_READ_GAIN_FRACTION: (f64, f64) = (0.75, 0.85);
/// Month surface forms (space-prefixed — the BPE word-start form).
pub const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

/// A concept family with a closed-form target manifold.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Concept {
    /// Numbers ≤ 99 on the 9-dim helix (periods {2,5,10,100} ⊕ x/100).
    NumbersHelix3 = 1,
    /// Numbers ≤ 999 on the 11-dim helix_N (adds T = 1000 ⊕ x/1000).
    NumbersHelixN = 2,
    /// The 12 months on the unit circle (2 dims).
    MonthsCircle = 3,
}

impl Concept {
    pub fn id(self) -> u8 {
        self as u8
    }

    pub fn from_id(id: u8) -> Option<Self> {
        match id {
            1 => Some(Self::NumbersHelix3),
            2 => Some(Self::NumbersHelixN),
            3 => Some(Self::MonthsCircle),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::NumbersHelix3 => "numbers-helix3",
            Self::NumbersHelixN => "numbers-helixN",
            Self::MonthsCircle => "months-circle",
        }
    }

    /// The numbers concept for items `0..=max`: helix3 when `max ≤ 99`,
    /// helix_N when `max ≤ 999`; beyond the designed domain refuses.
    pub fn numbers_for_max(max: i64) -> Result<Self, CensusRefusal> {
        match max {
            m if m < 0 => Err(CensusRefusal::OutOfDomain { value: m }),
            0..=99 => Ok(Self::NumbersHelix3),
            100..=999 => Ok(Self::NumbersHelixN),
            m => Err(CensusRefusal::OutOfDomain { value: m }),
        }
    }

    /// Target row width.
    pub fn target_dims(self) -> usize {
        match self {
            Self::NumbersHelix3 => helix_dims(&HELIX3_PERIODS),
            Self::NumbersHelixN => helix_dims(&HELIX3_N_PERIODS),
            Self::MonthsCircle => 2,
        }
    }

    /// Default item values (the issue's pre-registered pools).
    pub fn default_values(self) -> Vec<i64> {
        match self {
            Self::NumbersHelix3 => (0..=99).collect(),
            Self::NumbersHelixN => (0..=999).collect(),
            Self::MonthsCircle => (0..12).collect(),
        }
    }

    /// The item's surface text (space-prefixed word-start form).
    pub fn item_text(self, value: i64) -> String {
        match self {
            Self::NumbersHelix3 | Self::NumbersHelixN => format!(" {value}"),
            Self::MonthsCircle => format!(" {}", MONTHS[value.rem_euclid(12) as usize]),
        }
    }

    /// Write the item's closed-form target row into `out`
    /// (`out.len() == target_dims()`), via the katgpt-core constructors.
    pub fn target_row_into(self, value: i64, out: &mut [f64]) {
        match self {
            Self::NumbersHelix3 => helix3_into(value as f64, out),
            Self::NumbersHelixN => helix3_n_into(value as f64, out),
            Self::MonthsCircle => circle_into(value as f64, 12.0, out),
        }
    }
}

/// Which token position identifies a (possibly multi-token) item.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ItemReadout {
    /// STRICT: the item must be exactly one token (the issue's posture).
    SingleToken = 0,
    /// Opt-in: the residual at the item's FINAL sub-token.
    LastToken = 1,
}

impl ItemReadout {
    pub fn id(self) -> u8 {
        self as u8
    }

    pub fn from_id(id: u8) -> Option<Self> {
        match id {
            0 => Some(Self::SingleToken),
            1 => Some(Self::LastToken),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::SingleToken => "single-token",
            Self::LastToken => "last-token",
        }
    }
}

/// The typed refusals (loud, never a silent zero reading).
#[derive(Clone, Debug, PartialEq)]
pub enum CensusRefusal {
    /// STRICT posture: the item tokenizes to more than one token.
    ItemNotSingleToken { item: String, n_tokens: usize },
    /// The item contributed no token of its own (empty tail).
    ItemEmpty { item: String },
    /// `encode(prefix + item)` does not start with `encode(prefix)`.
    PrefixUnstable { item: String },
    /// Two items share one token sequence (or one value) — unidentifiable.
    DuplicateItems { a: String, b: String },
    /// Fewer than [`MIN_ITEMS`] items.
    TooFewItems { n: usize },
    /// A value outside the concept's designed domain.
    OutOfDomain { value: i64 },
    /// A ternary GGUF: no dense capture hook (the 1268 recorded follow-up).
    TernaryBody,
    /// A state batch with zero centred energy (all rows identical).
    DegenerateBatch { depth_frac_x1000: u32 },
    /// A non-finite state value.
    NonFiniteState { depth_frac_x1000: u32 },
}

impl std::fmt::Display for CensusRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ItemNotSingleToken { item, n_tokens } => write!(
                f,
                "item {item:?} is {n_tokens} tokens under the strict single-token readout — \
                 unidentifiable for this checkpoint family (opt in to --readout last-token \
                 explicitly; the posture is carried per row)"
            ),
            Self::ItemEmpty { item } => write!(f, "item {item:?} contributed no token"),
            Self::PrefixUnstable { item } => write!(
                f,
                "item {item:?}: encode(prefix + item) does not extend encode(prefix) — \
                 the item position is not identifiable"
            ),
            Self::DuplicateItems { a, b } => {
                write!(f, "items {a:?} and {b:?} are not distinct — unidentifiable")
            }
            Self::TooFewItems { n } => write!(
                f,
                "{n} items < MIN_ITEMS {MIN_ITEMS} — a relation Gram this small reads trivially high"
            ),
            Self::OutOfDomain { value } => {
                write!(f, "value {value} outside the concept's designed domain")
            }
            Self::TernaryBody => write!(
                f,
                "ternary GGUF: the dense prefill's batched_mlp hook is the capture seam's only \
                 write-site — the ternary capture hook is the recorded follow-up (issue 1268); \
                 refusing rather than mis-shaping the file"
            ),
            Self::DegenerateBatch { depth_frac_x1000 } => write!(
                f,
                "degenerate state batch at depth {depth_frac_x1000}/1000: zero centred energy \
                 (all item rows identical) — no relation geometry to read"
            ),
            Self::NonFiniteState { depth_frac_x1000 } => {
                write!(f, "non-finite state at depth {depth_frac_x1000}/1000")
            }
        }
    }
}

impl std::error::Error for CensusRefusal {}

/// Body dispatch BEFORE any weight load (the sink_audit lesson): a ternary
/// `token_embd` type refuses typed.
pub fn refuse_ternary_body(
    token_embd: Option<crate::gguf_loader::GgmlType>,
) -> Result<(), CensusRefusal> {
    use crate::gguf_loader::GgmlType;
    match token_embd {
        Some(GgmlType::Q2_0 | GgmlType::PTQ1_0) => Err(CensusRefusal::TernaryBody),
        _ => Ok(()),
    }
}

/// The identified probe pool: per item its full prompt tokens and the
/// readout position (the item's final sub-token).
#[derive(Clone, Debug, PartialEq)]
pub struct ItemPlan {
    pub values: Vec<i64>,
    pub tokens: Vec<Vec<usize>>,
    pub readout_pos: Vec<usize>,
    /// Max item sub-token count (1 under the strict posture).
    pub max_item_tokens: usize,
}

/// Identify `values` for `concept` under `readout` with the checkpoint's
/// tokenizer (`encode`). Refuses typed on any identifiability failure.
pub fn identify_items(
    concept: Concept,
    values: &[i64],
    prefix: &str,
    readout: ItemReadout,
    encode: impl Fn(&str) -> Vec<usize>,
) -> Result<ItemPlan, CensusRefusal> {
    if values.len() < MIN_ITEMS {
        return Err(CensusRefusal::TooFewItems { n: values.len() });
    }
    let domain_max = match concept {
        Concept::NumbersHelix3 => 99,
        Concept::NumbersHelixN => 999,
        Concept::MonthsCircle => 11,
    };
    for &v in values {
        if !(0..=domain_max).contains(&v) {
            return Err(CensusRefusal::OutOfDomain { value: v });
        }
    }
    let prefix_tokens = encode(prefix);
    let mut tokens = Vec::with_capacity(values.len());
    let mut readout_pos = Vec::with_capacity(values.len());
    let mut max_item_tokens = 0usize;
    for &v in values {
        let item = concept.item_text(v);
        let full = encode(&format!("{prefix}{item}"));
        if !full.starts_with(&prefix_tokens) {
            return Err(CensusRefusal::PrefixUnstable { item });
        }
        let tail = full.len() - prefix_tokens.len();
        if tail == 0 {
            return Err(CensusRefusal::ItemEmpty { item });
        }
        if readout == ItemReadout::SingleToken && tail != 1 {
            return Err(CensusRefusal::ItemNotSingleToken {
                item,
                n_tokens: tail,
            });
        }
        max_item_tokens = max_item_tokens.max(tail);
        readout_pos.push(full.len() - 1);
        tokens.push(full);
    }
    // Distinctness (values AND token sequences) — sorted index scan, O(n log n).
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| tokens[a].cmp(&tokens[b]).then(values[a].cmp(&values[b])));
    for w in order.windows(2) {
        if tokens[w[0]] == tokens[w[1]] {
            return Err(CensusRefusal::DuplicateItems {
                a: concept.item_text(values[w[0]]),
                b: concept.item_text(values[w[1]]),
            });
        }
    }
    let mut sorted_vals = values.to_vec();
    sorted_vals.sort_unstable();
    for w in sorted_vals.windows(2) {
        if w[0] == w[1] {
            let t = concept.item_text(w[0]);
            return Err(CensusRefusal::DuplicateItems { a: t.clone(), b: t });
        }
    }
    Ok(ItemPlan {
        values: values.to_vec(),
        tokens,
        readout_pos,
        max_item_tokens,
    })
}

/// BLAKE3 over the probe pool's canonical description (concept, readout,
/// prefix, every item's value + token sequence + readout position) — the
/// G1 seed and the payload's provenance key.
pub fn probe_digest(
    concept: Concept,
    readout: ItemReadout,
    prefix: &str,
    plan: &ItemPlan,
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(CGEO_MAGIC);
    h.update(&[concept.id(), readout.id()]);
    h.update(&(prefix.len() as u64).to_le_bytes());
    h.update(prefix.as_bytes());
    h.update(&(plan.values.len() as u64).to_le_bytes());
    for ((v, toks), pos) in plan.values.iter().zip(&plan.tokens).zip(&plan.readout_pos) {
        h.update(&v.to_le_bytes());
        h.update(&(toks.len() as u64).to_le_bytes());
        for &t in toks {
            h.update(&(t as u64).to_le_bytes());
        }
        h.update(&(*pos as u64).to_le_bytes());
    }
    *h.finalize().as_bytes()
}

/// One concept's captured states at the matched depths.
#[derive(Clone, Debug)]
pub struct ConceptStore {
    pub concept: Concept,
    pub readout: ItemReadout,
    /// Item values, row order of every state batch.
    pub values: Vec<i64>,
    /// [`probe_digest`] hex (the RNG key — no unseeded draw).
    pub probe_digest_hex: String,
    /// Residual width.
    pub n_embd: usize,
    /// Per matched depth `j = 1..=M`: `[n_items × n_embd]` row-major.
    pub states: Vec<Vec<f32>>,
}

/// Census configuration.
#[derive(Clone, Debug)]
pub struct CensusConfig {
    pub matched_depths: usize,
    pub shuffles: usize,
}

impl Default for CensusConfig {
    fn default() -> Self {
        Self {
            matched_depths: crate::alignment_census::DEFAULT_MATCHED_DEPTHS,
            shuffles: DEFAULT_SHUFFLES,
        }
    }
}

/// The matched layers for `n_layer` (j = 1..=M) — the 1268 pairing, consumed.
pub fn matched_layers(matched_depths: usize, n_layer: usize) -> Vec<usize> {
    (1..=matched_depths)
        .map(|j| layer_at_fraction(j, matched_depths, n_layer))
        .collect()
}

/// Row kind.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowKind {
    /// CKA(H, F) — the T1 reading.
    Clean = 0,
    /// Mean CKA over the shuffled item→target pairings — the regime floor.
    ShuffledFloor = 1,
    /// CKA(H, F + ε·σ_F·N) — the T2 ladder rung (`eps_x1000`).
    Ladder = 2,
    /// T4: CKA(F̂, F) — the model's own HELD-OUT read-out coordinates
    /// (2-fold cross-fit closed-form least squares from the states) vs the
    /// clean target.
    SelfRead = 3,
    /// T4 control: the same cross-fit read-out fitted to the SHUFFLED
    /// targets, CKA vs those shuffled targets — mean over the census's
    /// permutations (the fit-anything chance level, held-out).
    SelfReadShuffled = 4,
}

impl RowKind {
    fn from_id(id: u8) -> Option<Self> {
        match id {
            0 => Some(Self::Clean),
            1 => Some(Self::ShuffledFloor),
            2 => Some(Self::Ladder),
            3 => Some(Self::SelfRead),
            4 => Some(Self::SelfReadShuffled),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Clean => "clean",
            Self::ShuffledFloor => "shuffled",
            Self::Ladder => "ladder",
            Self::SelfRead => "self-read",
            Self::SelfReadShuffled => "self-shuffled",
        }
    }
}

/// One payload row (fixed width, 28 bytes canonical).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CgeoRow {
    pub kind: RowKind,
    pub concept: Concept,
    pub readout: ItemReadout,
    /// `j * 1000 / matched_depths`.
    pub depth_frac_x1000: u32,
    /// The matched absolute layer.
    pub layer: u16,
    /// Ladder ε × 1000 (0 for every non-ladder row).
    pub eps_x1000: u32,
    /// Measured centred rank of H (or its dimension bound) — the regime key.
    pub k: u16,
    pub n_items: u16,
    /// Target width.
    pub df: u8,
    /// The substrate's shape-degeneracy flag of THIS row's CKA call
    /// (rank of the left operand ≥ n−1): H for clean/shuffled/ladder rows,
    /// the df-wide read-out F̂ for the T4 self rows.
    pub shape_degenerate: bool,
    /// T4 rows: the larger train-fold size of the cross-fit read-out (0 on
    /// every other row kind).
    pub n_fit: u16,
    /// T4 rows: the IN-SAMPLE read-out would interpolate ANY target
    /// (`n_fit − 1 ≤ k` — the paper's regression-loss law, n ≤ rank), so an
    /// in-sample read is a meaningless 1.0 by construction; only the
    /// held-out read is reported. False on every other row kind.
    pub fit_interpolates: bool,
    /// The CKA value (f64 bits in the payload — exact).
    pub cka: f64,
}

const ROW_BYTES: usize = 1 + 1 + 1 + 4 + 2 + 4 + 2 + 2 + 1 + 2 + 1 + 8;

/// Per-concept probe header carried in the payload.
#[derive(Clone, Debug, PartialEq)]
pub struct ProbeHeader {
    pub concept: Concept,
    pub readout: ItemReadout,
    pub n_items: u32,
    pub probe_digest_hex: String,
}

/// The CGEO1 artifact.
#[derive(Clone, Debug, PartialEq)]
pub struct CgeoArtifact {
    pub format_version: u8,
    pub model_digest_hex: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub matched_depths: usize,
    pub shuffles: usize,
    pub probes: Vec<ProbeHeader>,
    pub rows: Vec<CgeoRow>,
    /// T3 readiness records (attached after the census by the bin; empty
    /// when no readiness probe ran).
    pub readiness: Vec<ReadinessRecord>,
    /// T5 subspace-ablation records (attached by the bin's `--ablation`
    /// arm; empty when the arm did not run).
    pub ablation: Vec<crate::target_geometry_ablation::AblationRecord>,
}

/// The `[n × df]` target matrix for `values`.
pub fn target_matrix(concept: Concept, values: &[i64]) -> Vec<f64> {
    let df = concept.target_dims();
    let mut f = vec![0.0f64; values.len() * df];
    for (i, &v) in values.iter().enumerate() {
        concept.target_row_into(v, &mut f[i * df..(i + 1) * df]);
    }
    f
}

/// RMS of the column-centred target (ascending sequential folds).
fn centred_rms(f: &[f64], n: usize, df: usize) -> f64 {
    let mut acc = 0.0f64;
    for j in 0..df {
        let mut mean = 0.0f64;
        for i in 0..n {
            mean += f[i * df + j];
        }
        mean /= n as f64;
        for i in 0..n {
            let c = f[i * df + j] - mean;
            acc += c * c;
        }
    }
    (acc / (n * df) as f64).sqrt()
}

/// The T2 ladder's noise: a Gaussian `[n × df]` draw, column-centred, with
/// its projection onto the centred target's column space removed (modified
/// Gram–Schmidt, fixed ascending order), then scaled to unit RMS.
///
/// Why off-manifold: with `Fcᵀ Nc = 0` the CKA of the target against its
/// noised copy is `‖A‖² / (‖A‖·‖A + s²B‖)` with `A = FcᵀFc`, `B = NcᵀNc`
/// (both PSD, so `⟨A, B⟩ ≥ 0`) — STRICTLY decreasing in `s > 0` at every
/// `n`. A raw (on-manifold-leaking) draw saturates at the small-n chance
/// floor `CKA(F, N)` instead (measured at n = 12, df = 2: 0.2851 at ε = 4
/// then 0.2861 at ε = 8 — not monotone), which would make the ladder a
/// coin flip on small concepts like the months.
fn off_manifold_noise(f: &[f64], n: usize, df: usize, rng: &mut SplitMix64) -> Vec<f64> {
    let centre = |m: &mut [f64]| {
        for j in 0..df {
            let mut mean = 0.0f64;
            for i in 0..n {
                mean += m[i * df + j];
            }
            mean /= n as f64;
            for i in 0..n {
                m[i * df + j] -= mean;
            }
        }
    };
    // Orthonormal basis of the centred target columns (column-major).
    let mut fc = f.to_vec();
    centre(&mut fc);
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(df);
    for j in 0..df {
        let mut v: Vec<f64> = (0..n).map(|i| fc[i * df + j]).collect();
        for q in &basis {
            let dot: f64 = q.iter().zip(&v).map(|(a, b)| a * b).sum();
            for (x, qi) in v.iter_mut().zip(q) {
                *x -= dot * qi;
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-12 {
            v.iter_mut().for_each(|x| *x /= norm);
            basis.push(v);
        }
    }
    // Irwin–Hall sum of 12 uniforms in [-1,1) has variance 4 → /2.
    let mut z: Vec<f64> = (0..n * df).map(|_| rng.gaussian() * 0.5).collect();
    centre(&mut z);
    for j in 0..df {
        for q in &basis {
            let mut dot = 0.0f64;
            for i in 0..n {
                dot += q[i] * z[i * df + j];
            }
            for i in 0..n {
                z[i * df + j] -= dot * q[i];
            }
        }
    }
    let rms = (z.iter().map(|x| x * x).sum::<f64>() / (n * df) as f64).sqrt();
    if rms > 0.0 {
        z.iter_mut().for_each(|x| *x /= rms);
    }
    z
}

fn seed_from_hex(hex: &str) -> u64 {
    u64::from_le_bytes(
        blake3::hash(hex.as_bytes()).as_bytes()[..8]
            .try_into()
            .expect("8 bytes"),
    )
}

/// Validate one depth's batch: finite, non-zero centred energy.
fn validate_batch(h: &[f32], n: usize, d: usize, frac: u32) -> Result<(), CensusRefusal> {
    if h.iter().any(|x| !x.is_finite()) {
        return Err(CensusRefusal::NonFiniteState {
            depth_frac_x1000: frac,
        });
    }
    let first = &h[..d];
    if (1..n).all(|i| h[i * d..(i + 1) * d] == *first) {
        return Err(CensusRefusal::DegenerateBatch {
            depth_frac_x1000: frac,
        });
    }
    Ok(())
}

/// The T4 cross-fit fold assignment: a balanced 2-fold split (fold 0 gets
/// `⌈n/2⌉` items) drawn by a Fisher–Yates shuffle on its OWN SplitMix64
/// stream keyed on the probe digest (G1 — no unseeded draw).
pub fn self_read_folds(n: usize, probe_digest_hex: &str) -> Vec<u8> {
    let mut rng = SplitMix64(seed_from_hex(probe_digest_hex) ^ FOLD_SEED_TAG);
    let mut order: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    let mut folds = vec![0u8; n];
    for &i in &order[n.div_ceil(2)..] {
        folds[i] = 1;
    }
    folds
}

/// One factored fit: train rows, test rows, the Cholesky factor of the
/// train fold's ridged centred kernel, and the test×train cross kernel
/// (both centred by the TRAIN mean — the held-out rows never touch the fit).
struct FoldFit {
    train: Vec<usize>,
    test: Vec<usize>,
    /// Lower-triangular `[n_tr × n_tr]` Cholesky factor of `K + λI`.
    chol: Vec<f64>,
    /// `[n_te × n_tr]`.
    cross: Vec<f64>,
}

impl FoldFit {
    fn new(h: &[f32], d: usize, train: Vec<usize>, test: Vec<usize>) -> Option<Self> {
        let nt = train.len();
        let ne = test.len();
        let mut mu = vec![0.0f64; d];
        for &i in &train {
            for (m, &x) in mu.iter_mut().zip(&h[i * d..(i + 1) * d]) {
                *m += x as f64;
            }
        }
        mu.iter_mut().for_each(|m| *m /= nt as f64);
        let centred = |rows: &[usize]| -> Vec<f64> {
            let mut out = Vec::with_capacity(rows.len() * d);
            for &i in rows {
                out.extend(
                    h[i * d..(i + 1) * d]
                        .iter()
                        .zip(&mu)
                        .map(|(&x, m)| x as f64 - m),
                );
            }
            out
        };
        let tr = centred(&train);
        let te = centred(&test);
        let dot = |a: &[f64], b: &[f64]| {
            let mut acc = 0.0f64;
            for (x, y) in a.iter().zip(b) {
                acc += x * y;
            }
            acc
        };
        let mut k = vec![0.0f64; nt * nt];
        for i in 0..nt {
            for j in 0..=i {
                let v = dot(&tr[i * d..(i + 1) * d], &tr[j * d..(j + 1) * d]);
                k[i * nt + j] = v;
                k[j * nt + i] = v;
            }
        }
        let mut trace = 0.0f64;
        for i in 0..nt {
            trace += k[i * nt + i];
        }
        if trace.is_nan() || trace <= 0.0 {
            return None;
        }
        let lambda = SELF_READ_RIDGE_REL * trace / nt as f64;
        for i in 0..nt {
            k[i * nt + i] += lambda;
        }
        // In-place Cholesky (lower), ascending sequential folds.
        for j in 0..nt {
            let mut diag = k[j * nt + j];
            for p in 0..j {
                diag -= k[j * nt + p] * k[j * nt + p];
            }
            if diag.is_nan() || diag <= 0.0 {
                return None;
            }
            let ljj = diag.sqrt();
            k[j * nt + j] = ljj;
            for i in (j + 1)..nt {
                let mut v = k[i * nt + j];
                for p in 0..j {
                    v -= k[i * nt + p] * k[j * nt + p];
                }
                k[i * nt + j] = v / ljj;
            }
        }
        let mut cross = vec![0.0f64; ne * nt];
        for a in 0..ne {
            for b in 0..nt {
                cross[a * nt + b] = dot(&te[a * d..(a + 1) * d], &tr[b * d..(b + 1) * d]);
            }
        }
        Some(Self {
            train,
            test,
            chol: k,
            cross,
        })
    }

    /// Write the read-out prediction of `f` (`[n × df]`) for every TEST row
    /// into `out` (`[n × df]`, rows indexed by item): `F̂ = C·(K+λI)⁻¹·(F_tr −
    /// μ_F) + μ_F`, the dual form of the ridge least-squares read-out.
    fn predict_into(&self, f: &[f64], df: usize, out: &mut [f64]) {
        let nt = self.train.len();
        let l = &self.chol;
        let mut mu_f = vec![0.0f64; df];
        for &i in &self.train {
            for (m, &x) in mu_f.iter_mut().zip(&f[i * df..(i + 1) * df]) {
                *m += x;
            }
        }
        mu_f.iter_mut().for_each(|m| *m /= nt as f64);
        let mut alpha = vec![0.0f64; nt];
        for c in 0..df {
            // Forward then backward substitution on column c.
            for i in 0..nt {
                let mut v = f[self.train[i] * df + c] - mu_f[c];
                for p in 0..i {
                    v -= l[i * nt + p] * alpha[p];
                }
                alpha[i] = v / l[i * nt + i];
            }
            for i in (0..nt).rev() {
                let mut v = alpha[i];
                for p in (i + 1)..nt {
                    v -= l[p * nt + i] * alpha[p];
                }
                alpha[i] = v / l[i * nt + i];
            }
            for (a, &row) in self.test.iter().enumerate() {
                let mut v = mu_f[c];
                for (cx, al) in self.cross[a * nt..(a + 1) * nt].iter().zip(&alpha) {
                    v += cx * al;
                }
                out[row * df + c] = v;
            }
        }
    }
}

/// The T4 read-out: one or two factored fits covering every item exactly
/// once as a TEST row. Built once per depth; every target (clean +
/// shuffled) reuses the factorization.
pub struct SelfReadFit {
    fits: Vec<FoldFit>,
    /// The larger train-fold size.
    pub n_fit: usize,
}

impl SelfReadFit {
    /// 2-fold cross-fit (fit on one fold, read the other, then swap).
    /// `None` when a train fold has zero centred energy.
    pub fn held_out(h: &[f32], n: usize, d: usize, folds: &[u8]) -> Option<Self> {
        let split = |t: u8| -> (Vec<usize>, Vec<usize>) { (0..n).partition(|&i| folds[i] != t) };
        let (tr0, te0) = split(0);
        let (tr1, te1) = split(1);
        let n_fit = tr0.len().max(tr1.len());
        Some(Self {
            fits: vec![FoldFit::new(h, d, tr0, te0)?, FoldFit::new(h, d, tr1, te1)?],
            n_fit,
        })
    }

    /// The IN-SAMPLE read-out (fit on all items, read the same items) —
    /// the degenerate-by-construction posture, exposed ONLY so the fixture
    /// can prove it fits a shuffled target ≈ perfectly when n−1 ≤ rank.
    /// Never a census row.
    pub fn in_sample(h: &[f32], n: usize, d: usize) -> Option<Self> {
        let all: Vec<usize> = (0..n).collect();
        Some(Self {
            fits: vec![FoldFit::new(h, d, all.clone(), all)?],
            n_fit: n,
        })
    }

    /// Predict every item's read-out coordinates of `f` into `out`.
    pub fn predict_into(&self, f: &[f64], df: usize, out: &mut [f64]) {
        for fit in &self.fits {
            fit.predict_into(f, df, out);
        }
    }

    /// CKA of the read-out of `f` vs `f` itself (the substrate scorer,
    /// read-out cast to f32 — df-wide, so the scorer's shape-degeneracy
    /// question is asked of F̂, not of the 1024-wide states).
    pub fn cka(&self, f: &[f64], n: usize, df: usize) -> katgpt_core::data_probe::LinearCka {
        let mut hat = vec![0.0f64; n * df];
        self.predict_into(f, df, &mut hat);
        let hat32: Vec<f32> = hat.iter().map(|&x| x as f32).collect();
        let mut scratch = LinearCkaScratch::with_capacity(n, df, df);
        linear_cka_into(&hat32, f, n, df, df, &mut scratch)
    }
}

/// Run the census over `stores` (one per concept) for one model.
pub fn run_census(
    model_digest_hex: &str,
    n_layer: usize,
    stores: &[ConceptStore],
    cfg: &CensusConfig,
) -> Result<CgeoArtifact> {
    let m = cfg.matched_depths;
    if m == 0 {
        bail!("target-geometry census: matched_depths must be ≥ 1");
    }
    let Some(n_embd) = stores.first().map(|s| s.n_embd) else {
        bail!("target-geometry census: no concept stores");
    };
    let layers = matched_layers(m, n_layer);
    let mut probes = Vec::with_capacity(stores.len());
    let mut rows = Vec::new();
    for store in stores {
        let n = store.values.len();
        let d = store.n_embd;
        if d != n_embd {
            bail!("target-geometry census: concept stores disagree on n_embd");
        }
        if n < MIN_ITEMS {
            return Err(CensusRefusal::TooFewItems { n }.into());
        }
        if store.states.len() != m {
            bail!(
                "target-geometry census: {} state batches for {m} matched depths",
                store.states.len()
            );
        }
        let df = store.concept.target_dims();
        let f = target_matrix(store.concept, &store.values);
        let sigma_f = centred_rms(&f, n, df);

        // The deterministic draws, keyed on the probe digest (G1): the
        // shuffle permutations and the ONE noise matrix shared by every
        // ladder rung (common random numbers).
        let mut rng = SplitMix64(seed_from_hex(&store.probe_digest_hex));
        let perms: Vec<Vec<usize>> = (0..cfg.shuffles)
            .map(|_| {
                let mut p: Vec<usize> = (0..n).collect();
                for i in (1..n).rev() {
                    let j = (rng.next_u64() % (i as u64 + 1)) as usize;
                    p.swap(i, j);
                }
                p
            })
            .collect();
        let noise = off_manifold_noise(&f, n, df, &mut rng);
        // T4 folds: a separate stream (the T1/T2 draws above stay v1-identical).
        let folds = self_read_folds(n, &store.probe_digest_hex);

        for (j, h) in store.states.iter().enumerate() {
            if h.len() != n * d {
                bail!(
                    "target-geometry census: state batch {j} is {} values, want n·d = {}",
                    h.len(),
                    n * d
                );
            }
            validate_batch(h, n, d, ((j + 1) * 1000 / m) as u32)?;
        }

        // Per depth (independent work, each its own scratch — rayon is
        // order-preserving on collect, so the row order is deterministic).
        let per_depth: Vec<Vec<CgeoRow>> = store
            .states
            .par_iter()
            .enumerate()
            .map(|(j, h)| -> Result<Vec<CgeoRow>, CensusRefusal> {
                let frac = ((j + 1) * 1000 / m) as u32;
                let mut scratch = LinearCkaScratch::with_capacity(n, d, df);
                let base = CgeoRow {
                    kind: RowKind::Clean,
                    concept: store.concept,
                    readout: store.readout,
                    depth_frac_x1000: frac,
                    layer: layers[j] as u16,
                    eps_x1000: 0,
                    k: 0,
                    n_items: n as u16,
                    df: df as u8,
                    shape_degenerate: false,
                    n_fit: 0,
                    fit_interpolates: false,
                    cka: 0.0,
                };
                let clean = linear_cka_into(h, &f, n, d, df, &mut scratch);
                let base = CgeoRow {
                    k: clean.rank_h as u16,
                    shape_degenerate: clean.shape_degenerate,
                    ..base
                };
                let mut out = Vec::with_capacity(4 + LADDER_EPS.len());
                out.push(CgeoRow {
                    cka: clean.value,
                    ..base
                });
                let mut fbuf = vec![0.0f64; n * df];
                if !perms.is_empty() {
                    let mut acc = 0.0f64;
                    for p in &perms {
                        for (i, &src) in p.iter().enumerate() {
                            fbuf[i * df..(i + 1) * df]
                                .copy_from_slice(&f[src * df..(src + 1) * df]);
                        }
                        acc += linear_cka_into(h, &fbuf, n, d, df, &mut scratch).value;
                    }
                    out.push(CgeoRow {
                        kind: RowKind::ShuffledFloor,
                        cka: acc / perms.len() as f64,
                        ..base
                    });
                }
                for &eps in &LADDER_EPS {
                    let s = eps * sigma_f;
                    for (o, (&t, &z)) in fbuf.iter_mut().zip(f.iter().zip(&noise)) {
                        *o = t + s * z;
                    }
                    out.push(CgeoRow {
                        kind: RowKind::Ladder,
                        eps_x1000: (eps * 1000.0).round() as u32,
                        cka: linear_cka_into(h, &fbuf, n, d, df, &mut scratch).value,
                        ..base
                    });
                }
                // T4: the held-out self-read (cross-fit closed-form read-out).
                let fit = SelfReadFit::held_out(h, n, d, &folds).ok_or(
                    CensusRefusal::DegenerateBatch {
                        depth_frac_x1000: frac,
                    },
                )?;
                let self_base = CgeoRow {
                    kind: RowKind::SelfRead,
                    n_fit: fit.n_fit as u16,
                    fit_interpolates: fit.n_fit <= base.k as usize + 1,
                    ..base
                };
                let own = fit.cka(&f, n, df);
                out.push(CgeoRow {
                    shape_degenerate: own.shape_degenerate,
                    cka: own.value,
                    ..self_base
                });
                if !perms.is_empty() {
                    let mut acc = 0.0f64;
                    let mut any_degenerate = false;
                    for p in &perms {
                        for (i, &src) in p.iter().enumerate() {
                            fbuf[i * df..(i + 1) * df]
                                .copy_from_slice(&f[src * df..(src + 1) * df]);
                        }
                        let r = fit.cka(&fbuf, n, df);
                        any_degenerate |= r.shape_degenerate;
                        acc += r.value;
                    }
                    out.push(CgeoRow {
                        kind: RowKind::SelfReadShuffled,
                        shape_degenerate: any_degenerate,
                        cka: acc / perms.len() as f64,
                        ..self_base
                    });
                }
                Ok(out)
            })
            .collect::<Result<_, _>>()?;
        rows.extend(per_depth.into_iter().flatten());
        probes.push(ProbeHeader {
            concept: store.concept,
            readout: store.readout,
            n_items: n as u32,
            probe_digest_hex: store.probe_digest_hex.clone(),
        });
    }
    Ok(CgeoArtifact {
        format_version: FORMAT_VERSION,
        model_digest_hex: model_digest_hex.to_string(),
        n_layer,
        n_embd,
        matched_depths: m,
        shuffles: cfg.shuffles,
        probes,
        rows,
        readiness: Vec::new(),
        ablation: Vec::new(),
    })
}

/// Is the T2 ladder strictly decreasing for `(concept, depth)` — clean
/// first, then every rung in ascending ε? `None` when the rows are absent.
pub fn ladder_strictly_decreasing(
    rows: &[CgeoRow],
    concept: Concept,
    depth_frac_x1000: u32,
) -> Option<bool> {
    let sel = |kind: RowKind| {
        rows.iter().filter(move |r| {
            r.kind == kind && r.concept == concept && r.depth_frac_x1000 == depth_frac_x1000
        })
    };
    let clean = sel(RowKind::Clean).next()?.cka;
    let mut ladder: Vec<&CgeoRow> = sel(RowKind::Ladder).collect();
    if ladder.len() < 5 {
        return None;
    }
    ladder.sort_by_key(|r| r.eps_x1000);
    let mut prev = clean;
    for r in ladder {
        if r.cka >= prev {
            return Some(false);
        }
        prev = r.cka;
    }
    Some(true)
}

impl CgeoArtifact {
    /// Canonical bytes: magic + version + header + probes + rows (f64 as
    /// bits), pinned field order. No HashMap, no float formatting.
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(64 + self.rows.len() * ROW_BYTES);
        b.extend_from_slice(CGEO_MAGIC);
        b.push(self.format_version);
        for v in [
            self.n_layer,
            self.n_embd,
            self.matched_depths,
            self.shuffles,
        ] {
            b.extend_from_slice(&(v as u32).to_le_bytes());
        }
        put_str(&mut b, &self.model_digest_hex);
        b.extend_from_slice(&(self.probes.len() as u32).to_le_bytes());
        for p in &self.probes {
            b.push(p.concept.id());
            b.push(p.readout.id());
            b.extend_from_slice(&p.n_items.to_le_bytes());
            put_str(&mut b, &p.probe_digest_hex);
        }
        b.extend_from_slice(&(self.rows.len() as u32).to_le_bytes());
        for r in &self.rows {
            b.push(r.kind as u8);
            b.push(r.concept.id());
            b.push(r.readout.id());
            b.extend_from_slice(&r.depth_frac_x1000.to_le_bytes());
            b.extend_from_slice(&r.layer.to_le_bytes());
            b.extend_from_slice(&r.eps_x1000.to_le_bytes());
            b.extend_from_slice(&r.k.to_le_bytes());
            b.extend_from_slice(&r.n_items.to_le_bytes());
            b.push(r.df);
            b.extend_from_slice(&r.n_fit.to_le_bytes());
            b.push(r.shape_degenerate as u8 | (r.fit_interpolates as u8) << 1);
            b.extend_from_slice(&r.cka.to_bits().to_le_bytes());
        }
        b.extend_from_slice(&(self.readiness.len() as u32).to_le_bytes());
        for rec in &self.readiness {
            rec.put(&mut b);
        }
        b.extend_from_slice(&(self.ablation.len() as u32).to_le_bytes());
        for rec in &self.ablation {
            rec.put(&mut b);
        }
        b.shrink_to_fit();
        b
    }

    /// BLAKE3 over the canonical bytes.
    pub fn digest(&self) -> [u8; 32] {
        *blake3::hash(&self.canonical_bytes()).as_bytes()
    }

    pub fn digest_hex(&self) -> String {
        self.digest().iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Canonical bytes + the 32-byte BLAKE3 trailer.
    pub fn artifact_bytes(&self) -> Vec<u8> {
        let mut b = self.canonical_bytes();
        b.extend_from_slice(&self.digest());
        b
    }

    /// Parse + verify (trailer, magic, version) — a torn or foreign file
    /// refuses loud, never parses half.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let body_len = bytes
            .len()
            .checked_sub(32)
            .context("CGEO1: too short for the BLAKE3 trailer")?;
        let (body, trailer) = bytes.split_at(body_len);
        if trailer != blake3::hash(body).as_bytes() {
            bail!("CGEO1: BLAKE3 trailer mismatch (torn or foreign file)");
        }
        let mut c = Cursor(body);
        if c.take(5)? != CGEO_MAGIC {
            bail!("CGEO1: bad magic");
        }
        let version = c.u8()?;
        if version != FORMAT_VERSION {
            bail!(
                "CGEO1: format version {version} unsupported (this reader pins v{FORMAT_VERSION})"
            );
        }
        let n_layer = c.u32()? as usize;
        let n_embd = c.u32()? as usize;
        let matched_depths = c.u32()? as usize;
        let shuffles = c.u32()? as usize;
        let model_digest_hex = c.string()?;
        let n_probes = c.u32()? as usize;
        let mut probes = Vec::with_capacity(n_probes.min(16));
        for _ in 0..n_probes {
            let concept = Concept::from_id(c.u8()?).context("CGEO1: unknown concept id")?;
            let readout = ItemReadout::from_id(c.u8()?).context("CGEO1: unknown readout id")?;
            let n_items = c.u32()?;
            let probe_digest_hex = c.string()?;
            probes.push(ProbeHeader {
                concept,
                readout,
                n_items,
                probe_digest_hex,
            });
        }
        let n_rows = c.u32()? as usize;
        if c.0.len() < n_rows * ROW_BYTES + 4 {
            bail!(
                "CGEO1: row body is {} bytes, want ≥ {n_rows} × {ROW_BYTES} + the readiness count",
                c.0.len()
            );
        }
        let mut rows = Vec::with_capacity(n_rows);
        for _ in 0..n_rows {
            let kind = RowKind::from_id(c.u8()?).context("CGEO1: unknown row kind")?;
            let concept = Concept::from_id(c.u8()?).context("CGEO1: unknown concept id")?;
            let readout = ItemReadout::from_id(c.u8()?).context("CGEO1: unknown readout id")?;
            let depth_frac_x1000 = c.u32()?;
            let layer = c.u16()?;
            let eps_x1000 = c.u32()?;
            let k = c.u16()?;
            let n_items = c.u16()?;
            let df = c.u8()?;
            let n_fit = c.u16()?;
            let flags = c.u8()?;
            if flags > 0b11 {
                bail!("CGEO1: bad row flags {flags:#04b}");
            }
            let shape_degenerate = flags & 1 != 0;
            let fit_interpolates = flags & 2 != 0;
            let self_kind = matches!(kind, RowKind::SelfRead | RowKind::SelfReadShuffled);
            if !self_kind && (n_fit != 0 || fit_interpolates) {
                bail!("CGEO1: n_fit/fit_interpolates set on a non-self-read row");
            }
            let cka = f64::from_bits(u64::from_le_bytes(c.take(8)?.try_into().expect("8")));
            rows.push(CgeoRow {
                kind,
                concept,
                readout,
                depth_frac_x1000,
                layer,
                eps_x1000,
                k,
                n_items,
                df,
                shape_degenerate,
                n_fit,
                fit_interpolates,
                cka,
            });
        }
        let n_ready = c.u32()? as usize;
        let mut readiness = Vec::with_capacity(n_ready.min(16));
        for _ in 0..n_ready {
            readiness.push(ReadinessRecord::parse(&mut c)?);
        }
        let n_abl = c.u32()? as usize;
        let mut ablation = Vec::with_capacity(n_abl.min(16));
        for _ in 0..n_abl {
            ablation.push(crate::target_geometry_ablation::AblationRecord::parse(
                &mut c,
            )?);
        }
        if !c.0.is_empty() {
            bail!(
                "CGEO1: {} trailing bytes after the ablation section",
                c.0.len()
            );
        }
        Ok(Self {
            format_version: version,
            model_digest_hex,
            n_layer,
            n_embd,
            matched_depths,
            shuffles,
            probes,
            rows,
            readiness,
            ablation,
        })
    }

    /// Write `target_geometry_census.cgeo` into `dir`; returns the digest hex.
    pub fn write(&self, dir: &std::path::Path) -> Result<String> {
        std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        let path = dir.join("target_geometry_census.cgeo");
        std::fs::write(&path, self.artifact_bytes())
            .with_context(|| format!("write {}", path.display()))?;
        Ok(self.digest_hex())
    }

    /// The deterministic text report (numbers only; the report never
    /// verdicts — bands come from the first real cells).
    pub fn render(&self, title: &str) -> String {
        let mut out = String::new();
        out.push_str("target-geometry census (linear CKA, model states vs closed-form targets)\n");
        out.push_str(&format!(
            "  model: {title} (digest {})\n  layers {} | n_embd {} | matched depths {} | shuffles {}\n",
            self.model_digest_hex, self.n_layer, self.n_embd, self.matched_depths, self.shuffles
        ));
        for p in &self.probes {
            out.push_str(&format!(
                "  probe {} [{}] n={} digest {}\n",
                p.concept.label(),
                p.readout.label(),
                p.n_items,
                p.probe_digest_hex
            ));
        }
        out.push_str("  concept          readout       depth layer     k    n df degen  clean    shuffled  ladder(eps:cka...)  monotone\n");
        for r in self.rows.iter().filter(|r| r.kind == RowKind::Clean) {
            let floor = self
                .rows
                .iter()
                .find(|x| {
                    x.kind == RowKind::ShuffledFloor
                        && x.concept == r.concept
                        && x.depth_frac_x1000 == r.depth_frac_x1000
                })
                .map(|x| format!("{:.6}", x.cka))
                .unwrap_or_else(|| "-".into());
            let ladder: Vec<String> = self
                .rows
                .iter()
                .filter(|x| {
                    x.kind == RowKind::Ladder
                        && x.concept == r.concept
                        && x.depth_frac_x1000 == r.depth_frac_x1000
                })
                .map(|x| format!("{}:{:.4}", x.eps_x1000 as f64 / 1000.0, x.cka))
                .collect();
            let mono = match ladder_strictly_decreasing(&self.rows, r.concept, r.depth_frac_x1000) {
                Some(true) => "yes",
                Some(false) => "NO",
                None => "-",
            };
            out.push_str(&format!(
                "  {:<16} {:<12} {:>2}.{:03} {:>5} {:>5} {:>4} {:>2} {:<5}  {:.6} {:>9}  {}  {}\n",
                r.concept.label(),
                r.readout.label(),
                r.depth_frac_x1000 / 1000,
                r.depth_frac_x1000 % 1000,
                r.layer,
                r.k,
                r.n_items,
                r.df,
                r.shape_degenerate,
                r.cka,
                floor,
                ladder.join(" "),
                mono
            ));
        }
        // T4: the held-out self-read arm (never the in-sample fit).
        out.push_str(
            "  T4 self-read (2-fold cross-fit closed-form read-out F̂ from H; CKA(F̂, F) held-out)\n",
        );
        out.push_str(
            "  concept          depth layer n_fit interp  self-read  self-shuffled  F̂-degen\n",
        );
        for r in self.rows.iter().filter(|r| r.kind == RowKind::SelfRead) {
            let ctrl = self
                .rows
                .iter()
                .find(|x| {
                    x.kind == RowKind::SelfReadShuffled
                        && x.concept == r.concept
                        && x.depth_frac_x1000 == r.depth_frac_x1000
                })
                .map(|x| format!("{:.6}", x.cka))
                .unwrap_or_else(|| "-".into());
            out.push_str(&format!(
                "  {:<16} {:>1}.{:03} {:>5} {:>5} {:<6}  {:.6}  {:>13}  {}\n",
                r.concept.label(),
                r.depth_frac_x1000 / 1000,
                r.depth_frac_x1000 % 1000,
                r.layer,
                r.n_fit,
                r.fit_interpolates,
                r.cka,
                ctrl,
                r.shape_degenerate
            ));
        }
        if self
            .rows
            .iter()
            .any(|r| r.kind == RowKind::SelfRead && r.fit_interpolates)
        {
            out.push_str(
                "  NOTE interp=true: n_fit−1 ≤ k — the IN-SAMPLE read-out interpolates ANY target \
                 (an in-sample CKA would read 1.0 by construction, the paper's n ≤ rank law); \
                 only the held-out read above is reported, against its shuffled-target control\n",
            );
        }
        out.push_str(&format!(
            "  PROVENANCE (arXiv:2611.38504, NOT measured here): self-read targets work {:.0}–{:.0}% as well as the clean target\n",
            PAPER_SELF_READ_GAIN_FRACTION.0 * 100.0,
            PAPER_SELF_READ_GAIN_FRACTION.1 * 100.0
        ));
        for rec in &self.readiness {
            out.push_str(&crate::target_geometry_readiness::render_record(rec));
        }
        if !self.ablation.is_empty() {
            out.push_str(
                "  T5 subspace ablation (DIAGNOSTIC, report-only): does the read-out subspace \
                 localize? matched-random band = the same procedure on random frames\n",
            );
            out.push_str(
                "  concept          depth layer mode         r  intact  ablated     geo  band [min..max]        dom\n",
            );
            for r in &self.ablation {
                let foreign = r
                    .foreign_concept
                    .map(|c| c.label().to_string())
                    .unwrap_or_else(|| "-".into());
                out.push_str(&format!(
                    "  {:<16} {:>1}.{:03} {:>5} {:<12} {:>2}  {:.4}  {:>7.4}  {:.4}  [{:.4}..{:.4}] {:>7.1}{}\n",
                    r.concept.label(),
                    r.depth_frac_x1000 / 1000,
                    r.depth_frac_x1000 % 1000,
                    r.layer,
                    r.mode.label(),
                    r.rank_removed,
                    r.intact_read_cka,
                    r.ablated_read_cka,
                    r.ablated_geometry_cka,
                    r.control_min,
                    r.control_max,
                    r.dominance(),
                    if r.mode == crate::target_geometry_ablation::AblationMode::ForeignSubstitute {
                        format!(" ←{foreign}")
                    } else {
                        String::new()
                    },
                ));
            }
            let (lo, hi) = crate::target_geometry_ablation::PAPER_SWAP_COLLAPSE;
            out.push_str(&format!(
                "  PROVENANCE (arXiv:2611.38504, NOT measured here): swapping another concept's \
                 coordinates collapses the read {:.0}% → {:.0}% (inference-time)\n",
                lo * 100.0,
                hi * 100.0
            ));
        }
        for (cka, gain) in PAPER_PROVENANCE {
            out.push_str(&format!(
                "  PROVENANCE (arXiv:2611.38504, NOT measured here): CKA {cka:.2} → gain {gain:+.1} pts\n"
            ));
        }
        out
    }
}

fn put_str(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u32).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}

/// The CGEO byte cursor (shared with the readiness section's parser).
pub(crate) struct Cursor<'a>(pub(crate) &'a [u8]);

impl<'a> Cursor<'a> {
    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.0.len() < n {
            bail!("CGEO1: truncated");
        }
        let (h, t) = self.0.split_at(n);
        self.0 = t;
        Ok(h)
    }
    pub(crate) fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    pub(crate) fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().expect("2")))
    }
    pub(crate) fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4")))
    }
    pub(crate) fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(u64::from_le_bytes(
            self.take(8)?.try_into().expect("8"),
        )))
    }
    pub(crate) fn string(&mut self) -> Result<String> {
        let len = self.u32()? as usize;
        Ok(std::str::from_utf8(self.take(len)?)
            .context("CGEO1: string field not UTF-8")?
            .to_string())
    }
}
