//! Alderson's decision layer (Issue 1396): a raw request or log line in, a
//! tier out.
//!
//! The parent module stops at logits. This one adds what upstream wraps around
//! the two graphs, ported from its Apache-2.0 Rust engine (each file names its
//! source and its changes):
//!
//! 1. [`waf_fastpath`]: provably clean HTTP requests are allowed unparsed.
//! 2. [`canon`]: the event becomes one line of canonical text, secrets redacted.
//! 3. [`waf_lexers`] and [`sql_guard`]: a proven HTTP exploit is blocked.
//! 4. [`prefilter`]: clearly benign HTTP is allowed.
//! 5. [`engine`]: everything else runs the encoder and one state step for the
//!    actor and the target, then the thresholds pick the tier.
//!
//! State ([`entity`]) is per tenant, in memory, and carried from event to event,
//! so the order of events matters. Nothing here reads a clock: every request
//! must carry its timestamp.
//!
//! v3.0.0 only. A v1 bundle has no prefilter and no block thresholds and is
//! refused ([`DecisionError::UnsupportedRelease`]).

// The ported files keep upstream's control flow so they can be read against it.
#![allow(clippy::collapsible_if)]

mod canon;
mod engine;
mod entity;
pub mod prefilter;
mod sql_guard;
mod waf_fastpath;
mod waf_lexers;
mod waf_normalize;

use serde::{Deserialize, Serialize};

pub use engine::{
    AldersonForward, DecisionConfig, DecisionEngine, EventForward, PendingEvent, Screened,
    bucket_input,
};
pub use entity::Limits;

pub const NUM_STAGES: usize = 8;
pub const STAGE_NAMES: [&str; NUM_STAGES] = [
    "recon",
    "initial_access",
    "execution",
    "persistence",
    "priv_esc",
    "credential_access",
    "lateral_movement",
    "exfiltration",
];

/// The refusals a caller may want to tell apart (`anyhow::Error::downcast_ref`).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DecisionError {
    #[error(
        "the decision layer needs an alderson.v2 3.0.0 bundle, got {schema} {version}: \
         other releases ship no stage-1 prefilter or block thresholds"
    )]
    UnsupportedRelease { schema: String, version: String },
    #[error("{file} sha256 {got} != pinned {expected}: the bundle drifted")]
    PrefilterDigest {
        file: String,
        expected: String,
        got: String,
    },
    #[error("the request carries no finite `ts`; this library never reads a clock")]
    MissingTimestamp,
}

/// One event to score. Field names and defaults are upstream's JSON contract.
#[derive(Debug, Clone, Deserialize)]
pub struct ScoreEventRequest {
    #[serde(alias = "text", alias = "log")]
    pub raw: String,
    #[serde(default = "default_anon")]
    pub entity_id: String,
    #[serde(default = "default_tenant")]
    pub tenant_id: String,
    /// `http_waf`, `cloud_iam`, `host_ebpf`, `mcp_agent`; anything else detects.
    #[serde(default = "default_auto")]
    pub surface: String,
    pub target_id: Option<String>,
    /// Seconds since the epoch. Required: see [`DecisionError::MissingTimestamp`].
    pub ts: Option<f64>,
    pub http_status: Option<u16>,
    #[serde(default = "default_unknown")]
    pub entity_role: String,
    #[serde(default = "default_crit")]
    pub asset_criticality: f32,
    #[serde(default)]
    pub route_expected_prose: bool,
}

fn default_anon() -> String {
    "anon".to_string()
}
fn default_tenant() -> String {
    "default".to_string()
}
fn default_auto() -> String {
    "auto".to_string()
}
fn default_unknown() -> String {
    "unknown".to_string()
}
fn default_crit() -> f32 {
    0.5
}

/// What to do with the event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Tier {
    Allow,
    Watch,
    Verify,
    IncidentPage,
    AutoBlock,
    /// The entity is allowlisted by feedback; scores are still computed.
    Allowlisted,
}

impl Tier {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Allow => "allow",
            Self::Watch => "watch",
            Self::Verify => "verify",
            Self::IncidentPage => "incident_page",
            Self::AutoBlock => "auto_block",
            Self::Allowlisted => "allowlisted",
        }
    }
}

/// Which step produced the decision. The first three never run the network.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Exit {
    Fastpath,
    Lexical,
    Prefilter,
    Neural,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EvidenceItem {
    pub ts: f64,
    pub surface: &'static str,
    pub event_score: f32,
    pub entity_score: f32,
    pub delta_score: f32,
    pub top_stage: &'static str,
    pub syntax_evidence: String,
}

/// Scores are logits. On an early exit they are the fixed or prefilter values
/// upstream reports there, not network outputs.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ScoreDecision {
    pub tenant_id: String,
    pub entity_id: String,
    pub target_id: String,
    pub ts: f64,
    pub dt_sec: f32,
    pub surface: &'static str,
    pub tier: Tier,
    pub exit: Exit,
    pub event_score: f32,
    pub entity_score: f32,
    pub target_entity_score: f32,
    pub base_score: f32,
    pub syntax_hit: bool,
    pub syntax_evidence: String,
    /// Up to four attack stages at probability 0.45 or more, highest first.
    pub active_stages: Vec<(&'static str, f32)>,
    pub top_evidence: Vec<EvidenceItem>,
}
