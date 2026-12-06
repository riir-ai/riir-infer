//! Budgeted allocation search over frozen checkpoints (Issue 1301 T0,
//! the Chantless distill — `../.research/052_Chantless_Capability_Extraction.md`):
//! the SEARCH-ALLOCATE-GATE loop the workspace lacked. The two shipped
//! cousins solve a GIVEN operating point — `mint.rs` consumes a deletion
//! rate, `twt_skip_amputation`/`hydra_budget` rank single-axis skip arms;
//! nothing searched an allocation across cut axes under a byte budget.
//! Clean-room implementation: chantless (Apache-2.0, pinned `e34fc82a`)
//! is cited as inspiration, zero code reuse.
//!
//! Three pieces, all modelless (search + measurement + deterministic
//! construction — the modelless-first mandate):
//!
//! 1. **The artifact** ([`AllocMask`], magic `MSALLOC1`): a declarative
//!    allocation over tier/drop/switch/width-cut rows with the RIMSK
//!    binding law — base-BLAKE3 + format version + digest + optional
//!    Ed25519 + the typed refusal battery (the router-frozen law rides
//!    [`super::mask_codec::refused_tensor_name`]). Canonical row order
//!    (sorted, duplicates/conflicts refused) makes the artifact
//!    self-describing and input-order independent.
//! 2. **The allocators**: greedy stepwise with failure feedback
//!    ([`search_greedy`] — a probe oracle vetoed after each tentative
//!    acceptance reverts + blacklists the culprit, the neuron_census
//!    ledger shape) and the one-shot additive surrogate
//!    ([`search_surrogate`] — measured marginals only, the Bench-991
//!    law: raw-slope measured marginal, never a fitted parametric
//!    gain). Both consume PRE-MEASURED [`Candidate`] rows — the
//!    measurement (teacher-match probes at the census posture) is T1's
//!    lane, never searched here.
//! 3. **The acceptance gate** ([`accept_gate`]): the issue's
//!    pre-registered G3 bars as named constants — a corrupted-objective
//!    mask cannot pass a gate fed the true scores (the T0 anti-leak
//!    arms).
//!
//! Determinism laws (every path): canonical candidate corpus digest,
//! descending-marginal pick with the ascending canonical-tuple tie law
//! (first-index, the Issue-940 family), NaN/Inf marginals refuse at
//! construction, same corpus + seed → byte-identical artifacts. The
//! search never reads the clock, the environment, or an RNG.

use std::collections::BTreeMap;

use super::mask_codec::{SigningKey, VerifyingKey, refused_tensor_name};
use ed25519_dalek::{Signer, Verifier};

pub const MAGIC: [u8; 8] = *b"MSALLOC1";
pub const FORMAT_VERSION: u32 = 1;
const SIG_LEN: usize = 64;

/// Tier vocabulary: the GGML type codes a [`AllocKind::Tier`] row may
/// name (F16 = 1, Q8_0 = 8, Q4_K = 12, Q6_K = 14). Widening the table
/// is a format-version act, never a silent extension.
pub const TIER_CODES: &[u8] = &[1, 8, 12, 14];

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MaskSearchError {
    #[error("bad magic: expected MSALLOC1, found {0:02x?}")]
    BadMagic([u8; 8]),
    #[error("unknown format version {found} (supported: {supported})")]
    UnknownVersion { found: u32, supported: u32 },
    #[error("reserved flags word is {0}; v1 pins 0")]
    BadFlags(u32),
    #[error(
        "base-model digest mismatch: artifact binds {found:02x?}, this model is {expected:02x?}"
    )]
    BaseMismatch { expected: [u8; 32], found: [u8; 32] },
    #[error("truncated header")]
    TruncatedHeader,
    #[error("truncated row map")]
    TruncatedMap,
    #[error("truncated signature")]
    TruncatedSignature,
    #[error("payload digest mismatch: declared {expected:02x?}, decoded {found:02x?}")]
    PayloadTampered { expected: [u8; 32], found: [u8; 32] },
    #[error("empty tensor name")]
    EmptyName,
    #[error("router/gate-logit tensor refused by format: {0} (router-frozen law)")]
    RouterTensorRefused(String),
    #[error("tier code {0} outside the pinned vocabulary {1:02x?}")]
    BadTierCode(u8, &'static [u8]),
    #[error(
        "{kind} row on {name} group {group} carries payload {payload}; only width-cut rows carry one"
    )]
    BadPayload {
        kind: &'static str,
        name: String,
        group: u32,
        payload: u32,
    },
    #[error("width cut on {0} keeps 0 elements")]
    BadWidthCut(String),
    #[error("width-cut row on {0} must address group 0, found {1}")]
    BadWidthCutGroup(String, u32),
    #[error("duplicate allocation row: {kind} on {name} group {group}")]
    DuplicateRow {
        kind: &'static str,
        name: String,
        group: u32,
    },
    #[error("conflicting rows on {name} group {group}: a group cannot be both tiered and dropped")]
    ConflictingRows { name: String, group: u32 },
    #[error("{0} trailing bytes after the artifact end")]
    TrailingBytes(usize),
    #[error("malformed signature: expected {expected} bytes, found {found}")]
    MalformedSignature { expected: usize, found: usize },
    #[error("signature verification failed")]
    BadSignature,
    #[error("artifact is unsigned but a trusted key was supplied")]
    UnsignedArtifact,
    #[error("candidate {kind} on {name} group {group} carries a non-finite marginal")]
    NonFiniteMarginal {
        kind: &'static str,
        name: String,
        group: u32,
    },
    #[error("duplicate candidate target: {kind} on {name} group {group}")]
    DuplicateTarget {
        kind: &'static str,
        name: String,
        group: u32,
    },
    #[error(
        "foreign candidate corpus: ledger digest {found:02x?}, candidates digest {expected:02x?}"
    )]
    ForeignCorpus { expected: [u8; 32], found: [u8; 32] },
    #[error("budget drift: ledger declared {saved}, this run declares {declared}")]
    BudgetDrift { declared: u64, saved: u64 },
    #[error("tensor {0} is not in the model index")]
    UnknownTensor(String),
    #[error("{name} group {group} out of range (tensor carries {count})")]
    OutOfRange {
        name: String,
        group: u32,
        count: u32,
    },
    #[error("width cut on {name} keeps {kept} of {count} rows")]
    BadKeptWidth { name: String, kept: u32, count: u32 },
    #[error("switch on {name} row {row} sits beyond the width cut (kept {kept})")]
    SwitchBeyondWidthCut { name: String, row: u32, kept: u32 },
    #[error(
        "{kind} edit on {name} is a builder-lane edit: bytes move only at re-quantization, the zero-byte switch lane cannot execute it"
    )]
    BuilderLaneEdit { kind: &'static str, name: String },
}

/// The allocation axis of one row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum AllocKind {
    /// Re-tier one quantization group to `payload` (a [`TIER_CODES`] GGML type).
    Tier = 0,
    /// Drop one group entirely (the builder reclaims its bytes; the
    /// artifact only declares).
    Drop = 1,
    /// Silence one output row in place (the zero-byte switch class; the
    /// deletion_mask apply lanes execute it).
    Switch = 2,
    /// Cut the tensor's second dimension to `payload` elements, highest
    /// indices dropped.
    WidthCut = 3,
}

impl AllocKind {
    fn name(self) -> &'static str {
        match self {
            AllocKind::Tier => "tier",
            AllocKind::Drop => "drop",
            AllocKind::Switch => "switch",
            AllocKind::WidthCut => "width_cut",
        }
    }
}

/// One allocation row. Constructed only through [`AllocRow::new`] — the
/// kind-specific validation is the format's refusal battery.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct AllocRow {
    pub tensor_name: String,
    pub kind: AllocKind,
    /// Tier/Drop/Switch: the group / output-row index. WidthCut: 0.
    pub group_index: u32,
    /// Tier: the target GGML type code. WidthCut: the kept width in
    /// elements. Drop/Switch: 0.
    pub payload: u32,
}

impl AllocRow {
    pub fn new(
        tensor_name: impl Into<String>,
        kind: AllocKind,
        group_index: u32,
        payload: u32,
    ) -> Result<Self, MaskSearchError> {
        let tensor_name = tensor_name.into();
        if tensor_name.is_empty() {
            return Err(MaskSearchError::EmptyName);
        }
        if refused_tensor_name(&tensor_name) {
            return Err(MaskSearchError::RouterTensorRefused(tensor_name));
        }
        match kind {
            AllocKind::Tier => {
                let code = u8::try_from(payload)
                    .map_err(|_| MaskSearchError::BadTierCode(u8::MAX, TIER_CODES))?;
                if !TIER_CODES.contains(&code) {
                    return Err(MaskSearchError::BadTierCode(code, TIER_CODES));
                }
            }
            AllocKind::Drop | AllocKind::Switch => {
                if payload != 0 {
                    return Err(MaskSearchError::BadPayload {
                        kind: kind.name(),
                        name: tensor_name.clone(),
                        group: group_index,
                        payload,
                    });
                }
            }
            AllocKind::WidthCut => {
                if group_index != 0 {
                    return Err(MaskSearchError::BadWidthCutGroup(
                        tensor_name.clone(),
                        group_index,
                    ));
                }
                if payload == 0 {
                    return Err(MaskSearchError::BadWidthCut(tensor_name.clone()));
                }
            }
        }
        Ok(Self {
            tensor_name,
            kind,
            group_index,
            payload,
        })
    }
}

/// The declarative allocation mask (magic `MSALLOC1`). Rows are held in
/// canonical order — sorted by (tensor_name, kind, group_index) — and
/// duplicates + tier/drop conflicts refuse at construction, so two
/// constructions from the same row SET are byte-identical regardless of
/// input order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllocMask {
    /// BLAKE3 digest of the bound base model (the RIMSK binding law).
    pub base_model_blake3: [u8; 32],
    /// The byte budget the search declared. Advisory — the artifact
    /// records it, never re-derives it.
    pub budget_bytes: u64,
    pub rows: Vec<AllocRow>,
}

impl AllocMask {
    pub fn new(
        base_model_blake3: [u8; 32],
        budget_bytes: u64,
        rows: Vec<AllocRow>,
    ) -> Result<Self, MaskSearchError> {
        let mut rows = rows;
        rows.sort();
        for window in rows.windows(2) {
            let (a, b) = (&window[0], &window[1]);
            if a.tensor_name == b.tensor_name && a.kind == b.kind && a.group_index == b.group_index
            {
                return Err(MaskSearchError::DuplicateRow {
                    kind: a.kind.name(),
                    name: a.tensor_name.clone(),
                    group: a.group_index,
                });
            }
            if a.tensor_name == b.tensor_name
                && a.group_index == b.group_index
                && matches!(
                    (a.kind, b.kind),
                    (AllocKind::Tier, AllocKind::Drop) | (AllocKind::Drop, AllocKind::Tier)
                )
            {
                return Err(MaskSearchError::ConflictingRows {
                    name: a.tensor_name.clone(),
                    group: a.group_index,
                });
            }
        }
        Ok(Self {
            base_model_blake3,
            budget_bytes,
            rows,
        })
    }

    /// True when applying this mask is a no-op: no rows at all.
    pub fn is_identity(&self) -> bool {
        self.rows.is_empty()
    }

    /// Serialize: magic | version | flags | base | budget | rows |
    /// digest | [signature]. The digest covers the whole pre-tail
    /// (header + rows); the optional Ed25519 signature covers the same
    /// span (the RIMSK discipline).
    pub fn pack(&self, signing_key: Option<&SigningKey>) -> Result<Vec<u8>, MaskSearchError> {
        let mut out = Vec::with_capacity(64 + self.rows.len() * 16);
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&self.base_model_blake3);
        out.extend_from_slice(&self.budget_bytes.to_le_bytes());
        out.extend_from_slice(&(self.rows.len() as u32).to_le_bytes());
        for row in &self.rows {
            let name = row.tensor_name.as_bytes();
            let name_len = u16::try_from(name.len()).map_err(|_| MaskSearchError::TruncatedMap)?;
            out.push(row.kind as u8);
            out.extend_from_slice(&name_len.to_le_bytes());
            out.extend_from_slice(name);
            out.extend_from_slice(&row.group_index.to_le_bytes());
            out.extend_from_slice(&row.payload.to_le_bytes());
        }
        let digest = blake3::hash(&out);
        out.extend_from_slice(digest.as_bytes());
        let sig_len = if signing_key.is_some() {
            SIG_LEN as u32
        } else {
            0
        };
        out.extend_from_slice(&sig_len.to_le_bytes());
        if let Some(key) = signing_key {
            let signature = key.sign(&out);
            out.extend_from_slice(&signature.to_bytes());
        }
        Ok(out)
    }
}

/// Decode an artifact. `expected_base` is the loaded model's BLAKE3 — a
/// mismatch refuses BEFORE the rows are touched (the wrong-base law).
/// `trusted_key`, when given, demands a valid Ed25519 signature; an
/// unsigned artifact refuses under a trusted key (the RIMSK contract).
pub fn decode(
    bytes: &[u8],
    expected_base: &[u8; 32],
    trusted_key: Option<&VerifyingKey>,
) -> Result<AllocMask, MaskSearchError> {
    let tail = 36; // digest + sig_len
    if bytes.len() < 60 + tail {
        return Err(MaskSearchError::TruncatedHeader);
    }
    if bytes[..8] != MAGIC {
        return Err(MaskSearchError::BadMagic(
            bytes[..8].try_into().expect("slice is 8 bytes"),
        ));
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().expect("slice is 4 bytes"));
    if version != FORMAT_VERSION {
        return Err(MaskSearchError::UnknownVersion {
            found: version,
            supported: FORMAT_VERSION,
        });
    }
    let flags = u32::from_le_bytes(bytes[12..16].try_into().expect("slice is 4 bytes"));
    if flags != 0 {
        return Err(MaskSearchError::BadFlags(flags));
    }
    let found_base: [u8; 32] = bytes[16..48].try_into().expect("slice is 32 bytes");
    if found_base != *expected_base {
        return Err(MaskSearchError::BaseMismatch {
            expected: *expected_base,
            found: found_base,
        });
    }
    let budget = u64::from_le_bytes(bytes[48..56].try_into().expect("slice is 8 bytes"));
    let row_count =
        u32::from_le_bytes(bytes[56..60].try_into().expect("slice is 4 bytes")) as usize;
    let mut pos = 60;
    let mut rows = Vec::with_capacity(row_count.min(4096));
    for _ in 0..row_count {
        if pos + 7 > bytes.len() {
            return Err(MaskSearchError::TruncatedMap);
        }
        let kind_code = bytes[pos];
        let kind = AllocKind::try_from(kind_code).map_err(|_| MaskSearchError::TruncatedMap)?;
        pos += 1;
        let name_len =
            u16::from_le_bytes(bytes[pos..pos + 2].try_into().expect("slice is 2 bytes")) as usize;
        pos += 2;
        if pos + name_len + 8 > bytes.len() {
            return Err(MaskSearchError::TruncatedMap);
        }
        let name = bytes[pos..pos + name_len]
            .get(..)
            .and_then(|s| std::str::from_utf8(s).ok())
            .ok_or(MaskSearchError::TruncatedMap)?
            .to_owned();
        pos += name_len;
        let group = u32::from_le_bytes(bytes[pos..pos + 4].try_into().expect("slice is 4 bytes"));
        let payload = u32::from_le_bytes(
            bytes[pos + 4..pos + 8]
                .try_into()
                .expect("slice is 4 bytes"),
        );
        pos += 8;
        rows.push(AllocRow::new(name, kind, group, payload)?);
    }
    if pos + 32 > bytes.len() {
        return Err(MaskSearchError::TruncatedSignature);
    }
    let declared: [u8; 32] = bytes[pos..pos + 32].try_into().expect("slice is 32 bytes");
    let found = blake3::hash(&bytes[..pos]);
    if found.as_bytes() != &declared {
        return Err(MaskSearchError::PayloadTampered {
            expected: declared,
            found: *found.as_bytes(),
        });
    }
    pos += 32;
    if pos + 4 > bytes.len() {
        return Err(MaskSearchError::TruncatedSignature);
    }
    let sig_len =
        u32::from_le_bytes(bytes[pos..pos + 4].try_into().expect("slice is 4 bytes")) as usize;
    pos += 4;
    let signed_end = pos + sig_len;
    if signed_end > bytes.len() {
        return Err(MaskSearchError::TruncatedSignature);
    }
    let signature: Option<[u8; SIG_LEN]> = if sig_len == 0 {
        None
    } else {
        if sig_len != SIG_LEN {
            return Err(MaskSearchError::MalformedSignature {
                expected: SIG_LEN,
                found: sig_len,
            });
        }
        Some(bytes[pos..signed_end].try_into().map_err(|_| {
            MaskSearchError::MalformedSignature {
                expected: SIG_LEN,
                found: sig_len,
            }
        })?)
    };
    if let (Some(key), Some(sig_bytes)) = (trusted_key, signature) {
        let sig = ed25519_dalek::Signature::from_bytes(&sig_bytes);
        key.verify(&bytes[..pos], &sig)
            .map_err(|_| MaskSearchError::BadSignature)?;
    }
    if trusted_key.is_some() && signature.is_none() {
        return Err(MaskSearchError::UnsignedArtifact);
    }
    if signed_end != bytes.len() {
        return Err(MaskSearchError::TrailingBytes(bytes.len() - signed_end));
    }
    AllocMask::new(*expected_base, budget, rows)
}

impl TryFrom<u8> for AllocKind {
    type Error = ();
    fn try_from(code: u8) -> Result<Self, ()> {
        match code {
            0 => Ok(AllocKind::Tier),
            1 => Ok(AllocKind::Drop),
            2 => Ok(AllocKind::Switch),
            3 => Ok(AllocKind::WidthCut),
            _ => Err(()),
        }
    }
}

/// One measured allocation candidate handed to the allocators. The
/// measurement (teacher-match marginal at the census posture) is the
/// caller's — this type only carries it. The delta's sign convention
/// is the caller's too: the budget is a ceiling on the running net,
/// so a shrink cell records bytes-FREED as positive and the budget as
/// the freed target; the docs' tier-up-positive reading is the
/// reallocation posture.
#[derive(Debug, Clone)]
pub struct Candidate {
    pub row: AllocRow,
    /// Net bytes this row adds to the built model (tier up = positive,
    /// drop = negative). The budget is a running net.
    pub delta_bytes: i64,
    /// Measured teacher-match marginal; higher wins. Non-finite refuses.
    pub marginal: f64,
}

impl Candidate {
    pub fn new(row: AllocRow, delta_bytes: i64, marginal: f64) -> Result<Self, MaskSearchError> {
        if !marginal.is_finite() {
            return Err(MaskSearchError::NonFiniteMarginal {
                kind: row.kind.name(),
                name: row.tensor_name.clone(),
                group: row.group_index,
            });
        }
        Ok(Self {
            row,
            delta_bytes,
            marginal,
        })
    }
}

/// The canonical candidate-corpus digest: BLAKE3 over every candidate's
/// canonical encoding in canonical row order. Input order cannot move
/// it — the determinism anchor for resume + the shuffled-input arm.
pub fn corpus_digest(candidates: &[Candidate]) -> [u8; 32] {
    let mut indexed: Vec<&Candidate> = candidates.iter().collect();
    indexed.sort_by(|a, b| canonical_cmp(&a.row, &b.row));
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"i1301-corpus-v1");
    hasher.update(&(indexed.len() as u32).to_le_bytes());
    for cand in indexed {
        let name = cand.row.tensor_name.as_bytes();
        hasher.update(&(name.len() as u32).to_le_bytes());
        hasher.update(name);
        hasher.update(&(cand.row.kind as u8).to_le_bytes());
        hasher.update(&cand.row.group_index.to_le_bytes());
        hasher.update(&cand.row.payload.to_le_bytes());
        hasher.update(&cand.delta_bytes.to_le_bytes());
        hasher.update(&cand.marginal.to_le_bytes());
    }
    *hasher.finalize().as_bytes()
}

fn canonical_cmp(a: &AllocRow, b: &AllocRow) -> std::cmp::Ordering {
    (&a.tensor_name, a.kind, a.group_index).cmp(&(&b.tensor_name, b.kind, b.group_index))
}

/// The acceptance gate — the issue's pre-registered G3 form. A mask
/// passes iff its teacher-match beats the matched-byte uniform control
/// by at least `beat_control_pp` AND its relative golden-NLL retention
/// loss stays within `max(retention_floor_rel, retention_se_multiple ·
/// SE)`. Non-finite scores refuse (never compare NaN).
#[derive(Debug, Clone, Copy)]
pub struct GateBars {
    pub beat_control_pp: f64,
    pub retention_floor_rel: f64,
    pub retention_se_multiple: f64,
}

impl GateBars {
    /// The Issue-1301 T1 pre-registration: +2.0 pp over the
    /// uniform-at-matched-bytes control; retention Δ ≤ max(1.0%,
    /// 2.5·SE). PRE-REGISTERED in the issue — never retuned after a
    /// cell runs.
    pub const I1301_T1: GateBars = GateBars {
        beat_control_pp: 2.0,
        retention_floor_rel: 0.01,
        retention_se_multiple: 2.5,
    };
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum GateRefusal {
    #[error("below the control margin by {deficit:.4} pp (bar {bar:.2})")]
    BelowControl { deficit: f64, bar: f64 },
    #[error(
        "retention loss {loss:.6} exceeds the bound {bound:.6} (max(1.0%, {multiple}·SE {se:.6}))"
    )]
    RetentionLoss {
        loss: f64,
        bound: f64,
        multiple: f64,
        se: f64,
    },
    #[error("non-finite score")]
    NonFinite,
}

/// The typed acceptance verdict for one candidate mask.
pub fn accept_gate(
    search_match: f64,
    uniform_match: f64,
    retention_loss: f64,
    retention_se: f64,
    bars: &GateBars,
) -> Result<(), GateRefusal> {
    if !(search_match.is_finite()
        && uniform_match.is_finite()
        && retention_loss.is_finite()
        && retention_se.is_finite())
    {
        return Err(GateRefusal::NonFinite);
    }
    let margin_pp = (search_match - uniform_match) * 100.0;
    if margin_pp < bars.beat_control_pp {
        return Err(GateRefusal::BelowControl {
            deficit: bars.beat_control_pp - margin_pp,
            bar: bars.beat_control_pp,
        });
    }
    let bound = bars
        .retention_floor_rel
        .max(bars.retention_se_multiple * retention_se);
    if retention_loss > bound {
        return Err(GateRefusal::RetentionLoss {
            loss: retention_loss,
            bound,
            multiple: bars.retention_se_multiple,
            se: retention_se,
        });
    }
    Ok(())
}

/// One probe episode in the search ledger.
#[derive(Debug, Clone, PartialEq)]
pub struct Episode {
    pub step: u32,
    pub row: AllocRow,
    pub outcome: EpisodeOutcome,
    pub accepted_bytes_after: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EpisodeOutcome {
    Accepted,
    Vetoed(String),
}

/// The search ledger: every probe episode in acceptance order, the
/// corpus digest it ran against, and the final artifact digest (the
/// BLAKE3 trailer law — foreign-corpus and torn-tail refusals live in
/// [`resume_greedy`]).
#[derive(Debug, Clone)]
pub struct SearchLedger {
    pub corpus_digest: [u8; 32],
    pub budget_bytes: u64,
    pub episodes: Vec<Episode>,
    pub final_mask_digest: [u8; 32],
}

impl SearchLedger {
    /// BLAKE3 over the canonical episode encoding + the final mask
    /// digest. Same search → same trailer, any box.
    pub fn ledger_digest(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"i1301-ledger-v1");
        hasher.update(&self.corpus_digest);
        hasher.update(&self.budget_bytes.to_le_bytes());
        hasher.update(&(self.episodes.len() as u32).to_le_bytes());
        for ep in &self.episodes {
            let name = ep.row.tensor_name.as_bytes();
            hasher.update(&(name.len() as u32).to_le_bytes());
            hasher.update(name);
            hasher.update(&(ep.row.kind as u8).to_le_bytes());
            hasher.update(&ep.row.group_index.to_le_bytes());
            hasher.update(&ep.row.payload.to_le_bytes());
            hasher.update(&ep.step.to_le_bytes());
            hasher.update(&ep.accepted_bytes_after.to_le_bytes());
            match &ep.outcome {
                EpisodeOutcome::Accepted => {
                    hasher.update(&[0u8]);
                }
                EpisodeOutcome::Vetoed(reason) => {
                    hasher.update(&[1u8]);
                    hasher.update(&(reason.len() as u32).to_le_bytes());
                    hasher.update(reason.as_bytes());
                }
            }
        }
        hasher.update(&self.final_mask_digest);
        *hasher.finalize().as_bytes()
    }
}

/// Greedy stepwise allocation with failure feedback. Repeatedly picks
/// the best admissible candidate (descending marginal, the canonical
/// tie law), accepts it, and consults `oracle` — a veto reverts the row
/// and blacklists it forever. A candidate that does not fit the
/// remaining budget sits OUT one round (a later drop can free bytes for
/// it); when no admissible candidate remains the loop ends. The oracle
/// must be a deterministic function of the mask for [`resume_greedy`]
/// to reproduce this run bit-for-bit.
pub fn search_greedy(
    base_model_blake3: [u8; 32],
    budget_bytes: u64,
    candidates: &[Candidate],
    mut oracle: impl FnMut(&AllocMask) -> Result<(), String>,
) -> Result<(AllocMask, SearchLedger), MaskSearchError> {
    let mut state = SearchState::prepare(base_model_blake3, budget_bytes, candidates)?;
    state.run(&mut oracle);
    Ok(state.finish())
}

/// The one-shot additive surrogate: a single pass in objective order,
/// accept iff the row fits the budget, no oracle. The Bench-991 law
/// governs the marginals it consumes — measured raw-slope numbers,
/// re-measured by the caller after each acceptance if it wants the
/// failure-feedback form.
pub fn search_surrogate(
    base_model_blake3: [u8; 32],
    budget_bytes: u64,
    candidates: &[Candidate],
) -> Result<(AllocMask, SearchLedger), MaskSearchError> {
    let mut state = SearchState::prepare(base_model_blake3, budget_bytes, candidates)?;
    state.run_surrogate();
    Ok(state.finish())
}

/// Resume a greedy search from a saved ledger: the corpus must digest
/// identically (a foreign corpus refuses loud), accepted rows re-land
/// without re-probing, vetoed rows stay blacklisted, and the loop
/// continues with the fresh oracle. With a stateless oracle this is
/// bit-identical to the unbroken run — the kill/resume identity the T0
/// gate pins.
pub fn resume_greedy(
    base_model_blake3: [u8; 32],
    budget_bytes: u64,
    candidates: &[Candidate],
    saved: &SearchLedger,
    mut oracle: impl FnMut(&AllocMask) -> Result<(), String>,
) -> Result<(AllocMask, SearchLedger), MaskSearchError> {
    let mut state = SearchState::prepare(base_model_blake3, budget_bytes, candidates)?;
    if state.corpus_digest != saved.corpus_digest {
        return Err(MaskSearchError::ForeignCorpus {
            expected: state.corpus_digest,
            found: saved.corpus_digest,
        });
    }
    if state.budget != saved.budget_bytes {
        return Err(MaskSearchError::BudgetDrift {
            declared: state.budget,
            saved: saved.budget_bytes,
        });
    }
    for ep in &saved.episodes {
        let Some(idx) = state.canonical_index(&ep.row) else {
            return Err(MaskSearchError::ForeignCorpus {
                expected: state.corpus_digest,
                found: saved.corpus_digest,
            });
        };
        match &ep.outcome {
            EpisodeOutcome::Accepted => {
                state.accept_index(idx, ep.step);
            }
            EpisodeOutcome::Vetoed(reason) => {
                state.blacklist(idx);
                state.episodes.push(Episode {
                    step: ep.step,
                    row: ep.row.clone(),
                    outcome: EpisodeOutcome::Vetoed(reason.clone()),
                    accepted_bytes_after: ep.accepted_bytes_after,
                });
            }
        }
        state.step = ep.step + 1;
    }
    state.run(&mut oracle);
    Ok(state.finish())
}

struct SearchState {
    base: [u8; 32],
    budget: u64,
    /// Candidates in canonical row order (the decision lattice).
    ordered: Vec<Candidate>,
    /// Ordered index -> live/blacklisted/vetoed.
    live: Vec<bool>,
    accepted_rows: Vec<AllocRow>,
    accepted_bytes: i64,
    step: u32,
    corpus_digest: [u8; 32],
    episodes: Vec<Episode>,
}

impl SearchState {
    fn prepare(
        base: [u8; 32],
        budget: u64,
        candidates: &[Candidate],
    ) -> Result<Self, MaskSearchError> {
        let mut seen: Vec<(u8, &str, u32)> = Vec::with_capacity(candidates.len());
        for cand in candidates {
            let key = (
                cand.row.kind as u8,
                cand.row.tensor_name.as_str(),
                cand.row.group_index,
            );
            if seen.contains(&key) {
                return Err(MaskSearchError::DuplicateTarget {
                    kind: cand.row.kind.name(),
                    name: cand.row.tensor_name.clone(),
                    group: cand.row.group_index,
                });
            }
            seen.push(key);
        }
        let mut ordered = candidates.to_vec();
        ordered.sort_by(|a, b| {
            canonical_cmp(&a.row, &b.row)
                .then_with(|| {
                    a.marginal
                        .partial_cmp(&b.marginal)
                        .expect("finite by construction")
                })
                .reverse()
        });
        let ordered_len = ordered.len();
        let corpus = corpus_digest(candidates);
        Ok(Self {
            base,
            budget,
            ordered,
            live: vec![true; ordered_len],
            accepted_rows: Vec::new(),
            accepted_bytes: 0,
            step: 0,
            corpus_digest: corpus,
            episodes: Vec::new(),
        })
    }

    fn canonical_index(&self, row: &AllocRow) -> Option<usize> {
        self.ordered.iter().position(|c| &c.row == row)
    }

    fn best_admissible(&self) -> Option<usize> {
        let mut best: Option<usize> = None;
        for (i, cand) in self.ordered.iter().enumerate() {
            if !self.live[i] {
                continue;
            }
            if self.accepted_bytes + cand.delta_bytes > self.budget as i64 {
                continue;
            }
            let better = match best {
                None => true,
                Some(b) => {
                    let a = cand;
                    let bb = &self.ordered[b];
                    a.marginal
                        .partial_cmp(&bb.marginal)
                        .expect("finite by construction")
                        .then_with(|| {
                            bb.delta_bytes
                                .cmp(&a.delta_bytes)
                                .then_with(|| canonical_cmp(&a.row, &bb.row))
                        })
                        .is_gt()
                }
            };
            if better {
                best = Some(i);
            }
        }
        best
    }

    fn accept_index(&mut self, idx: usize, step: u32) {
        let cand = &self.ordered[idx];
        self.accepted_rows.push(cand.row.clone());
        self.accepted_bytes += cand.delta_bytes;
        self.live[idx] = false;
        self.episodes.push(Episode {
            step,
            row: cand.row.clone(),
            outcome: EpisodeOutcome::Accepted,
            accepted_bytes_after: self.accepted_bytes,
        });
    }

    fn has_positive_live(&self) -> bool {
        self.ordered
            .iter()
            .zip(self.live.iter())
            .any(|(c, &l)| l && c.marginal > 0.0)
    }

    fn blacklist(&mut self, idx: usize) {
        self.live[idx] = false;
    }

    fn run(&mut self, oracle: &mut impl FnMut(&AllocMask) -> Result<(), String>) {
        while let Some(idx) = self.best_admissible() {
            // The enabler law: a non-positive-marginal row is taken only
            // while some positive-marginal candidate is still live (it
            // frees bytes FOR that row). Once no winner remains, free
            // losers are never taken.
            if self.ordered[idx].marginal <= 0.0 && !self.has_positive_live() {
                break;
            }
            let row = self.ordered[idx].row.clone();
            let delta = self.ordered[idx].delta_bytes;
            let step = self.step;
            self.accepted_rows.push(row.clone());
            self.accepted_bytes += delta;
            self.live[idx] = false;
            self.step += 1;
            let mask = AllocMask {
                base_model_blake3: self.base,
                budget_bytes: self.budget,
                rows: self.accepted_rows.clone(),
            };
            match oracle(&mask) {
                Ok(()) => self.episodes.push(Episode {
                    step,
                    row,
                    outcome: EpisodeOutcome::Accepted,
                    accepted_bytes_after: self.accepted_bytes,
                }),
                Err(reason) => {
                    self.accepted_rows.pop();
                    self.accepted_bytes -= delta;
                    self.episodes.push(Episode {
                        step,
                        row,
                        outcome: EpisodeOutcome::Vetoed(reason),
                        accepted_bytes_after: self.accepted_bytes,
                    });
                }
            }
        }
    }

    fn run_surrogate(&mut self) {
        // Objective order for the single pass: marginal desc, canonical
        // tuple ties. The ordered vec stays canonical-row order (the
        // decision lattice) — this pass walks its own ranking.
        let mut order: Vec<usize> = (0..self.ordered.len()).collect();
        order.sort_by(|&a, &b| {
            let (ca, cb) = (&self.ordered[a], &self.ordered[b]);
            cb.marginal
                .partial_cmp(&ca.marginal)
                .expect("finite by construction")
                .then_with(|| canonical_cmp(&ca.row, &cb.row))
        });
        for i in order {
            let cand = &self.ordered[i];
            // The single-pass additive form consumes winners only — no
            // enabler lookahead (that is the greedy's job). The walk is
            // in descending-marginal order, so the first non-positive
            // ends it.
            if cand.marginal <= 0.0 {
                break;
            }
            if self.accepted_bytes + cand.delta_bytes > self.budget as i64 {
                continue;
            }
            let step = self.step;
            self.accept_index(i, step);
            self.step += 1;
        }
    }

    fn finish(self) -> (AllocMask, SearchLedger) {
        let mask = AllocMask::new(self.base, self.budget, self.accepted_rows)
            .expect("accepted rows pass row validation");
        let packed = mask.pack(None).expect("canonical mask packs");
        let ledger = SearchLedger {
            corpus_digest: self.corpus_digest,
            budget_bytes: self.budget,
            episodes: self.episodes,
            final_mask_digest: *blake3::hash(&packed).as_bytes(),
        };
        (mask, ledger)
    }
}

/// The per-tensor facts the apply planner needs (shape-blind until it
/// sees the model index).
#[derive(Debug, Clone, Copy)]
pub struct TensorIndexEntry {
    /// Quantization group count (tier/drop address space).
    pub group_count: u32,
    /// Output-row count (switch address space; also the width-cut ceiling).
    pub row_count: u32,
    /// The tensor's current GGML type code (no-op tier detection).
    pub ggml_type: u8,
}

/// One planned edit the apply lanes execute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlannedEdit {
    Retier { group: u32, to: u8 },
    DropGroup { group: u32 },
    SilenceRow { row: u32 },
    WidthCut { kept: u32 },
}

/// The apply-path pre-condition: partition a mask into per-tensor edits
/// against the model index. An empty mask — or one whose only tier rows
/// restate each tensor's current type — plans ZERO edits
/// (`plan.noop()`), the identity arm's half the forward-level T2 leg
/// proves byte-for-byte.
#[derive(Debug, Clone)]
pub struct ApplyPlan {
    pub per_tensor: BTreeMap<String, Vec<PlannedEdit>>,
    pub noop_rows: u32,
}

impl ApplyPlan {
    pub fn edit_count(&self) -> usize {
        self.per_tensor.values().map(|v| v.len()).sum()
    }

    pub fn noop(&self) -> bool {
        self.edit_count() == 0
    }
}

/// Build the apply plan. Shape-aware refusals live HERE, not in the
/// artifact — the mask is shape-blind by design.
pub fn plan(
    mask: &AllocMask,
    index: &BTreeMap<String, TensorIndexEntry>,
) -> Result<ApplyPlan, MaskSearchError> {
    let mut per_tensor: BTreeMap<String, Vec<PlannedEdit>> = BTreeMap::new();
    let mut noop_rows = 0u32;
    let mut width_cuts: BTreeMap<&str, u32> = BTreeMap::new();
    for row in &mask.rows {
        let Some(entry) = index.get(&row.tensor_name) else {
            return Err(MaskSearchError::UnknownTensor(row.tensor_name.clone()));
        };
        match row.kind {
            AllocKind::Tier => {
                if row.group_index >= entry.group_count {
                    return Err(MaskSearchError::OutOfRange {
                        name: row.tensor_name.clone(),
                        group: row.group_index,
                        count: entry.group_count,
                    });
                }
                if row.payload as u8 == entry.ggml_type {
                    noop_rows += 1;
                } else {
                    per_tensor.entry(row.tensor_name.clone()).or_default().push(
                        PlannedEdit::Retier {
                            group: row.group_index,
                            to: row.payload as u8,
                        },
                    );
                }
            }
            AllocKind::Drop => {
                if row.group_index >= entry.group_count {
                    return Err(MaskSearchError::OutOfRange {
                        name: row.tensor_name.clone(),
                        group: row.group_index,
                        count: entry.group_count,
                    });
                }
                per_tensor.entry(row.tensor_name.clone()).or_default().push(
                    PlannedEdit::DropGroup {
                        group: row.group_index,
                    },
                );
            }
            AllocKind::Switch => {
                if row.group_index >= entry.row_count {
                    return Err(MaskSearchError::OutOfRange {
                        name: row.tensor_name.clone(),
                        group: row.group_index,
                        count: entry.row_count,
                    });
                }
                per_tensor.entry(row.tensor_name.clone()).or_default().push(
                    PlannedEdit::SilenceRow {
                        row: row.group_index,
                    },
                );
            }
            AllocKind::WidthCut => {
                if row.payload > entry.row_count || row.payload == 0 {
                    return Err(MaskSearchError::BadKeptWidth {
                        name: row.tensor_name.clone(),
                        kept: row.payload,
                        count: entry.row_count,
                    });
                }
                width_cuts.insert(row.tensor_name.as_str(), row.payload);
                per_tensor
                    .entry(row.tensor_name.clone())
                    .or_default()
                    .push(PlannedEdit::WidthCut { kept: row.payload });
            }
        }
    }
    for row in &mask.rows {
        if (row.kind == AllocKind::Switch)
            && let Some(&kept) = width_cuts.get(row.tensor_name.as_str())
            && (row.group_index >= kept)
        {
            return Err(MaskSearchError::SwitchBeyondWidthCut {
                name: row.tensor_name.clone(),
                row: row.group_index,
                kept,
            });
        }
    }
    Ok(ApplyPlan {
        per_tensor,
        noop_rows,
    })
}

/// The zero-byte switch class laid out as the deletion lanes' bitmask
/// (the i1208 RIMSK artifact `apply_mask_at_load` / the q2 lane
/// execute): one section per planned tensor over a contiguous
/// keep-bit stream, `cleared` carrying the (start, len) weight spans
/// every [`AllocKind::Switch`] row zeroes (row-major: row `r` covers
/// `r·cols .. (r+1)·cols`). A noop plan (`plan.noop()`) yields no
/// sections and nothing cleared — the identity arm's executed half.
/// `shapes` is the tensor geometry the index alone does not carry
/// (name → (rows, cols), row-major); a tensor the plan names that the
/// shapes map lacks refuses (`UnknownTensor`) — never a silent
/// partial layout.
///
/// [`AllocKind::Tier`]/[`AllocKind::Drop`]/[`AllocKind::WidthCut`]
/// edits are BUILDER-LANE edits (bytes move only at re-quantization) —
/// they refuse here, typed, never silently skipped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwitchBitmask {
    pub sections: Vec<super::mask_codec::MaskSection>,
    /// (start, len) weight spans to clear (bit 0 = delete) inside the
    /// sections' shared bit stream, in stream order.
    pub cleared: Vec<(u64, u64)>,
    pub total_bits: u64,
}

pub fn switch_sections(
    plan: &ApplyPlan,
    shapes: &BTreeMap<String, (u32, u32)>,
) -> Result<SwitchBitmask, MaskSearchError> {
    for (name, edits) in &plan.per_tensor {
        for edit in edits {
            let kind = match edit {
                PlannedEdit::Retier { .. } => "tier",
                PlannedEdit::DropGroup { .. } => "drop",
                PlannedEdit::WidthCut { .. } => "width_cut",
                PlannedEdit::SilenceRow { .. } => continue,
            };
            return Err(MaskSearchError::BuilderLaneEdit {
                kind,
                name: name.clone(),
            });
        }
    }
    let mut sections = Vec::with_capacity(plan.per_tensor.len());
    let mut cleared = Vec::new();
    let mut offset = 0u64;
    for (name, edits) in &plan.per_tensor {
        let Some(&(rows, cols)) = shapes.get(name) else {
            return Err(MaskSearchError::UnknownTensor(name.clone()));
        };
        let row_len = cols as u64;
        let section_base = offset;
        for edit in edits {
            let PlannedEdit::SilenceRow { row } = edit else {
                unreachable!("builder-lane edits refused above");
            };
            if *row >= rows {
                return Err(MaskSearchError::OutOfRange {
                    name: name.clone(),
                    group: *row,
                    count: rows,
                });
            }
            // Absolute stream position: the section base + the row's
            // tensor-relative span (the parity gate pins this — a
            // tensor-relative span lands in an earlier section).
            cleared.push((section_base + *row as u64 * row_len, row_len));
        }
        let count = rows as u64 * row_len;
        // AllocRow::new already refuses router names, so the codec's
        // own refusal battery is unreachable here — this arm is that
        // same router-frozen law's second gate, mapped to its class.
        let section = super::mask_codec::MaskSection::new(name.clone(), offset, count)
            .map_err(|_| MaskSearchError::RouterTensorRefused(name.clone()))?;
        sections.push(section);
        offset += count;
    }
    Ok(SwitchBitmask {
        sections,
        cleared,
        total_bits: offset,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> [u8; 32] {
        [7u8; 32]
    }

    fn row(name: &str, kind: AllocKind, group: u32, payload: u32) -> AllocRow {
        AllocRow::new(name, kind, group, payload).expect("valid row")
    }

    fn cand(
        name: &str,
        kind: AllocKind,
        group: u32,
        payload: u32,
        delta: i64,
        m: f64,
    ) -> Candidate {
        Candidate::new(row(name, kind, group, payload), delta, m).expect("valid candidate")
    }

    #[test]
    fn row_refusals_cover_the_battery() {
        assert!(matches!(
            AllocRow::new("", AllocKind::Drop, 0, 0),
            Err(MaskSearchError::EmptyName)
        ));
        assert!(matches!(
            AllocRow::new("blk.0.ffn_gate_inp.weight", AllocKind::Drop, 0, 0),
            Err(MaskSearchError::RouterTensorRefused(_))
        ));
        assert!(matches!(
            AllocRow::new("t", AllocKind::Tier, 0, 9),
            Err(MaskSearchError::BadTierCode(9, _))
        ));
        assert!(matches!(
            AllocRow::new("t", AllocKind::Drop, 0, 3),
            Err(MaskSearchError::BadPayload { .. })
        ));
        assert!(matches!(
            AllocRow::new("t", AllocKind::WidthCut, 2, 8),
            Err(MaskSearchError::BadWidthCutGroup(_, 2))
        ));
        assert!(matches!(
            AllocRow::new("t", AllocKind::WidthCut, 0, 0),
            Err(MaskSearchError::BadWidthCut(_))
        ));
    }

    #[test]
    fn mask_canonicalizes_and_refuses_duplicates_conflicts() {
        let a = AllocMask::new(
            base(),
            1000,
            vec![
                row("b", AllocKind::Tier, 1, 8),
                row("a", AllocKind::Drop, 3, 0),
            ],
        )
        .expect("ok");
        let b = AllocMask::new(
            base(),
            1000,
            vec![
                row("a", AllocKind::Drop, 3, 0),
                row("b", AllocKind::Tier, 1, 8),
            ],
        )
        .expect("ok");
        assert_eq!(a, b, "input order cannot move the canonical mask");
        assert_eq!(a.pack(None).unwrap(), b.pack(None).unwrap());
        assert!(matches!(
            AllocMask::new(
                base(),
                1000,
                vec![
                    row("t", AllocKind::Drop, 1, 0),
                    row("t", AllocKind::Drop, 1, 0)
                ]
            ),
            Err(MaskSearchError::DuplicateRow { .. })
        ));
        assert!(matches!(
            AllocMask::new(
                base(),
                1000,
                vec![
                    row("t", AllocKind::Tier, 1, 8),
                    row("t", AllocKind::Drop, 1, 0)
                ]
            ),
            Err(MaskSearchError::ConflictingRows { .. })
        ));
        assert!(AllocMask::new(base(), 1000, vec![]).unwrap().is_identity());
    }

    #[test]
    fn pack_decode_roundtrip_and_refusals() {
        let mask = AllocMask::new(
            base(),
            4096,
            vec![
                row("blk.0.ffn_up.weight", AllocKind::Tier, 5, 8),
                row("blk.1.attn_q.weight", AllocKind::Switch, 12, 0),
                row("blk.2.ffn_down.weight", AllocKind::WidthCut, 0, 512),
            ],
        )
        .expect("ok");
        let bytes = mask.pack(None).unwrap();
        let back = decode(&bytes, &base(), None).expect("roundtrip");
        assert_eq!(back, mask);
        assert!(!back.is_identity());

        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(matches!(
            decode(&bad_magic, &base(), None),
            Err(MaskSearchError::BadMagic(_))
        ));
        let mut bad_version = bytes.clone();
        bad_version[8] = 9;
        assert!(matches!(
            decode(&bad_version, &base(), None),
            Err(MaskSearchError::UnknownVersion { found: 9, .. })
        ));
        let mut bad_flags = bytes.clone();
        bad_flags[12] = 1;
        assert!(matches!(
            decode(&bad_flags, &base(), None),
            Err(MaskSearchError::BadFlags(1))
        ));
        let other_base = [9u8; 32];
        assert!(matches!(
            decode(&bytes, &other_base, None),
            Err(MaskSearchError::BaseMismatch { .. })
        ));
        let mut tampered = bytes.clone();
        tampered[48] ^= 0xff; // the budget field — structurally inert,
        // so the refusal comes from the digest
        assert!(matches!(
            decode(&tampered, &base(), None),
            Err(MaskSearchError::PayloadTampered { .. } | MaskSearchError::BadSignature)
        ));
        // Unsigned artifact: cutting into the digest/sig_len region
        // refuses loud (never panics) — a short tail is a short tail.
        assert!(decode(&bytes[..bytes.len() - 8], &base(), None).is_err());
        assert!(decode(&bytes[..bytes.len() - 2], &base(), None).is_err());
        // Signed artifact: cutting signature bytes is the
        // TruncatedSignature arm proper.
        let skey = SigningKey::from_bytes(&[0x13u8; 32]);
        let signed = AllocMask::new(base(), 4096, mask.rows.clone())
            .expect("ok")
            .pack(Some(&skey))
            .expect("pack");
        assert!(matches!(
            decode(&signed[..signed.len() - 8], &base(), None),
            Err(MaskSearchError::TruncatedSignature)
        ));
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(matches!(
            decode(&trailing, &base(), None),
            Err(MaskSearchError::TrailingBytes(1))
        ));
    }

    #[test]
    fn signature_roundtrip_and_unsigned_refusal() {
        // The i1208_mask_codec convention: a pinned test seed, never a
        // thread_rng draw (the global-RNG law).
        const TEST_SIGNING_SEED: [u8; 32] = [0x13u8; 32];
        let key = SigningKey::from_bytes(&TEST_SIGNING_SEED);
        let mask = AllocMask::new(base(), 64, vec![row("t", AllocKind::Drop, 0, 0)]).expect("ok");
        let signed = mask.pack(Some(&key)).unwrap();
        let vk = key.verifying_key();
        assert!(decode(&signed, &base(), Some(&vk)).is_ok());
        let mut tampered = signed.clone();
        let mid = tampered.len() - SIG_LEN - 1;
        tampered[mid] ^= 0x01; // one byte before the signature — the last
        // sig_len byte → a malformed length, or a digest break when the
        // flip lands in the payload
        assert!(matches!(
            decode(&tampered, &base(), Some(&vk)),
            Err(MaskSearchError::PayloadTampered { .. }
                | MaskSearchError::BadSignature
                | MaskSearchError::MalformedSignature { .. }
                | MaskSearchError::TruncatedSignature)
        ));
        // Signed artifact without a trusted key: accepted, carried
        // unverified (the RIMSK contract — trusting is opt-in).
        assert!(decode(&signed, &base(), None).is_ok());
        let unsigned = mask.pack(None).unwrap();
        assert!(matches!(
            decode(&unsigned, &base(), Some(&vk)),
            Err(MaskSearchError::UnsignedArtifact)
        ));
    }

    #[test]
    fn greedy_determinism_budget_and_veto_ledger() {
        let cands = |m_shift: f64| {
            vec![
                cand("a", AllocKind::Tier, 0, 12, 300, 0.5 + m_shift),
                cand("b", AllocKind::Drop, 1, 0, -100, 0.9 + m_shift),
                cand("c", AllocKind::Switch, 2, 0, 0, 0.4 + m_shift),
                cand("d", AllocKind::Tier, 1, 14, 700, 0.95 + m_shift),
            ]
        };
        // No oracle vetoes: d (0.95) → b (0.9, frees bytes) → a (0.5) → c.
        let (m1, l1) = search_greedy(base(), 1000, &cands(0.0), |_| Ok(())).expect("search");
        let (m2, l2) = search_greedy(base(), 1000, &cands(0.0), |_| Ok(())).expect("search");
        assert_eq!(
            m1.pack(None).unwrap(),
            m2.pack(None).unwrap(),
            "determinism ×2"
        );
        assert_eq!(l1.ledger_digest(), l2.ledger_digest());
        assert_eq!(m1.rows.len(), 4);
        // Budget: never exceeded (drops only relax).
        assert!(l1.episodes.iter().all(|e| e.accepted_bytes_after <= 1000));

        // Input order independence: shuffled corpus → identical bytes.
        let mut shuffled = cands(0.0);
        shuffled.reverse();
        let (m3, l3) = search_greedy(base(), 1000, &shuffled, |_| Ok(())).expect("search");
        assert_eq!(m1.pack(None).unwrap(), m3.pack(None).unwrap());
        assert_eq!(l1.ledger_digest(), l3.ledger_digest());

        // Veto oracle: refuse everything after the first acceptance.
        let mut calls = 0u32;
        let (mv, lv) = search_greedy(base(), 1000, &cands(0.0), |_| {
            calls += 1;
            if calls > 1 {
                Err("probe failed".to_owned())
            } else {
                Ok(())
            }
        })
        .expect("search");
        assert_eq!(mv.rows.len(), 1, "every later pick was reverted");
        assert_eq!(lv.episodes.len(), 4, "three vetoed episodes recorded");
        assert!(
            lv.episodes
                .iter()
                .skip(1)
                .all(|e| matches!(e.outcome, EpisodeOutcome::Vetoed(_)))
        );
    }

    #[test]
    fn budget_feasibility_sits_out_then_recovers() {
        // d costs 700; a costs 300 → both fit 800 individually, but
        // d+a = 1000 > 800: pick order d → a(infeasible, sits out) → b
        // (drop, frees) → a now fits? d(700)+b(−100)=600, +a(300)=900
        // > 800 → a stays out; c(0) accepted.
        let cands = vec![
            cand("a", AllocKind::Tier, 0, 12, 300, 0.5),
            cand("b", AllocKind::Drop, 1, 0, -100, 0.9),
            cand("c", AllocKind::Switch, 2, 0, 0, 0.4),
            cand("d", AllocKind::Tier, 1, 14, 700, 0.95),
        ];
        let (m, l) = search_greedy(base(), 800, &cands, |_| Ok(())).expect("search");
        assert_eq!(m.rows.len(), 3);
        assert!(l.episodes.iter().all(|e| e.accepted_bytes_after <= 800));
    }

    #[test]
    fn surrogate_single_pass_and_corpus_digest_order_free() {
        let cands = || {
            vec![
                cand("a", AllocKind::Tier, 0, 12, 300, 0.5),
                cand("b", AllocKind::Drop, 1, 0, -100, 0.9),
                cand("c", AllocKind::Switch, 2, 0, 0, 0.4),
                cand("d", AllocKind::Tier, 1, 14, 700, 0.95),
            ]
        };
        let (m, l) = search_surrogate(base(), 700, &cands()).expect("search");
        // Walk order (marginal desc): d(+700) → a(+300): 1000 > 700 → out;
        // b(−100) → 600; c(0) → 600. The ARTIFACT rows are canonically
        // sorted, so the walk order is visible in the LEDGER, not the mask.
        assert_eq!(m.rows.len(), 3);
        assert!(m.rows.iter().all(|r| r.tensor_name != "a"), "a never fits");
        assert!(
            m.rows.iter().any(|r| r.tensor_name == "d"),
            "d accepted first"
        );
        assert_eq!(l.episodes[0].row.tensor_name, "d", "walk order: d first");
        assert!(
            l.episodes
                .iter()
                .all(|e| e.outcome == EpisodeOutcome::Accepted)
        );
        let mut shuffled = cands();
        shuffled.reverse();
        assert_eq!(
            corpus_digest(&cands()),
            corpus_digest(&shuffled),
            "corpus digest is input-order free"
        );
    }

    #[test]
    fn resume_reproduces_the_unbroken_run() {
        let cands = || {
            vec![
                cand("a", AllocKind::Tier, 0, 12, 300, 0.5),
                cand("b", AllocKind::Drop, 1, 0, -100, 0.9),
                cand("c", AllocKind::Switch, 2, 0, 0, 0.4),
                cand("d", AllocKind::Tier, 1, 14, 700, 0.95),
            ]
        };
        let (full, lfull) = search_greedy(base(), 1000, &cands(), |_| Ok(())).expect("search");
        // Interrupted prefix: first two episodes only.
        let mut interrupted = SearchLedger {
            corpus_digest: lfull.corpus_digest,
            budget_bytes: 1000,
            episodes: lfull.episodes[..2].to_vec(),
            final_mask_digest: [0u8; 32],
        };
        let (resumed, lresumed) =
            resume_greedy(base(), 1000, &cands(), &interrupted, |_| Ok(())).expect("resume");
        assert_eq!(
            full.pack(None).unwrap(),
            resumed.pack(None).unwrap(),
            "kill/resume bit-identity under a stateless oracle"
        );
        interrupted.final_mask_digest = lresumed.final_mask_digest;
        assert_eq!(full.pack(None).unwrap(), resumed.pack(None).unwrap());

        // Foreign corpus refuses loud.
        let foreign: Vec<Candidate> = cands().into_iter().take(2).collect();
        assert!(matches!(
            resume_greedy(base(), 1000, &foreign, &lfull, |_| Ok(())),
            Err(MaskSearchError::ForeignCorpus { .. })
        ));
    }

    #[test]
    fn accept_gate_pre_registered_bars() {
        let bars = GateBars::I1301_T1;
        // Clear pass: +3 pp over control, retention inside the SE band.
        assert!(accept_gate(0.95, 0.92, 0.004, 0.003, &bars).is_ok());
        // Below the control margin.
        assert!(matches!(
            accept_gate(0.93, 0.92, 0.0, 0.0, &bars),
            Err(GateRefusal::BelowControl { .. })
        ));
        // Retention over max(floor, 2.5·SE).
        assert!(matches!(
            accept_gate(0.99, 0.92, 0.05, 0.003, &bars),
            Err(GateRefusal::RetentionLoss { .. })
        ));
        // The SE leg widens the bound: 2.5·0.03 = 0.075 > 0.05 → pass.
        assert!(accept_gate(0.99, 0.92, 0.05, 0.03, &bars).is_ok());
        // NaN refuses.
        assert!(matches!(
            accept_gate(f64::NAN, 0.9, 0.0, 0.0, &bars),
            Err(GateRefusal::NonFinite)
        ));
    }

    #[test]
    fn plan_identity_and_shape_refusals() {
        let mut index = BTreeMap::new();
        index.insert(
            "blk.0.ffn_up.weight".to_owned(),
            TensorIndexEntry {
                group_count: 16,
                row_count: 512,
                ggml_type: 8,
            },
        );
        index.insert(
            "blk.0.ffn_down.weight".to_owned(),
            TensorIndexEntry {
                group_count: 16,
                row_count: 512,
                ggml_type: 12,
            },
        );
        // Empty mask → noop plan.
        let empty = AllocMask::new(base(), 0, vec![]).unwrap();
        let p = plan(&empty, &index).expect("plan");
        assert!(p.noop());
        assert!(p.edit_count() == 0);
        // Noop tiers (restating the current type) → still noop.
        let noop = AllocMask::new(
            base(),
            0,
            vec![
                row("blk.0.ffn_up.weight", AllocKind::Tier, 3, 8),
                row("blk.0.ffn_down.weight", AllocKind::Tier, 7, 12),
            ],
        )
        .unwrap();
        let p = plan(&noop, &index).expect("plan");
        assert!(p.noop());
        assert_eq!(p.noop_rows, 2);
        // Real edits plan; shape refusals fire.
        let real = AllocMask::new(
            base(),
            0,
            vec![
                row("blk.0.ffn_up.weight", AllocKind::Tier, 3, 12),
                row("blk.0.ffn_up.weight", AllocKind::Switch, 100, 0),
                row("blk.0.ffn_down.weight", AllocKind::WidthCut, 0, 384),
            ],
        )
        .unwrap();
        let p = plan(&real, &index).expect("plan");
        assert_eq!(p.edit_count(), 3);
        assert!(matches!(
            plan(
                &AllocMask::new(base(), 0, vec![row("nope", AllocKind::Drop, 0, 0)]).unwrap(),
                &index
            ),
            Err(MaskSearchError::UnknownTensor(_))
        ));
        assert!(matches!(
            plan(
                &AllocMask::new(
                    base(),
                    0,
                    vec![row("blk.0.ffn_up.weight", AllocKind::Switch, 999, 0)]
                )
                .unwrap(),
                &index
            ),
            Err(MaskSearchError::OutOfRange { .. })
        ));
        assert!(matches!(
            plan(
                &AllocMask::new(
                    base(),
                    0,
                    vec![row("blk.0.ffn_down.weight", AllocKind::WidthCut, 0, 600)]
                )
                .unwrap(),
                &index
            ),
            Err(MaskSearchError::BadKeptWidth { .. })
        ));
        // Switch beyond a width cut on the SAME tensor refuses loud.
        let mixed = AllocMask::new(
            base(),
            0,
            vec![
                row("blk.0.ffn_down.weight", AllocKind::WidthCut, 0, 100),
                row("blk.0.ffn_down.weight", AllocKind::Switch, 200, 0),
            ],
        )
        .unwrap();
        assert!(matches!(
            plan(&mixed, &index),
            Err(MaskSearchError::SwitchBeyondWidthCut { .. })
        ));
    }

    #[test]
    fn candidate_refusals() {
        assert!(matches!(
            Candidate::new(row("t", AllocKind::Drop, 0, 0), 1, f64::NAN),
            Err(MaskSearchError::NonFiniteMarginal { .. })
        ));
        let c = || cand("t", AllocKind::Drop, 0, 0, 1, 0.5);
        let dup = vec![c(), c()];
        assert!(matches!(
            search_greedy(base(), 100, &dup, |_| Ok(())),
            Err(MaskSearchError::DuplicateTarget { .. })
        ));
    }
}
