// Ported from github.com/divergentlabsxyz/alderson at
// a50e14e5fd0a83da9aae372c83bf3b37ed9cc5ab, rust/aldersond/src/engine.rs.
// Licensed under the Apache License, Version 2.0; see licenses/alderson-APACHE-2.0.txt.
// Changed: the two graphs run behind `EventForward` instead of ONNX Runtime
// sessions, `&mut self` replaces the locks, the network-free exits are split out
// as `screen`, and servers, hooks, metrics, latency fields and the micro-batch
// path are dropped.

//! `score_event`: the three network-free exits, the two graphs, the tier.

use std::collections::{HashMap, HashSet};
use std::path::{Component, Path};

use anyhow::{Context, Result, ensure};
use half::f16;
use serde::Deserialize;

use super::canon::{CompiledDetectors, is_stage15_exempt};
use super::entity::{Limits, TenantRegistry, TenantStore};
use super::prefilter::Stage1Prefilter;
use super::sql_guard::truncate_utf8;
use super::waf_fastpath::is_strictly_safe_http_fastpath;
use super::{
    DecisionError, EvidenceItem, Exit, NUM_STAGES, STAGE_NAMES, ScoreDecision, ScoreEventRequest,
    Tier,
};
use crate::alderson::{
    AldersonConfig, AldersonModel, EncoderInput, EncoderScratch, N_HEADS, RELEASES, Release,
    STATE_PER_HEAD, StateStepInput, StateStepOutput, StateStepScratch, graph_dir,
};

/// Features upstream computes; the model reads the first [`MODEL_CTX_DIM`].
const CONTEXT_FEATURE_DIM: usize = 40;
const MODEL_CTX_DIM: usize = 28;
const STATE_ELEMS: usize = N_HEADS * STATE_PER_HEAD;
/// Token cap for `http_waf` events; other surfaces use the model's maximum.
const HTTP_MAX_TOKENS: usize = 96;

// ---------------------------------------------------------------------------
// the network seam
// ---------------------------------------------------------------------------

/// The two graphs the engine calls. A test can stand in for the network.
pub trait EventForward {
    /// Embedding `[256]` and base logit of `text`, read through at most
    /// `max_tokens` tokens.
    fn encode(&mut self, text: &str, max_tokens: usize) -> Result<(Vec<f32>, f32)>;
    fn step(&mut self, input: &StateStepInput) -> Result<StateStepOutput>;
}

/// The bundle's own encoder, tokenizer and state step.
pub struct AldersonForward {
    model: AldersonModel,
    pad_id: i64,
    encoder_scratch: EncoderScratch,
    step_scratch: StateStepScratch,
}

impl AldersonForward {
    pub fn new(model: AldersonModel) -> Result<Self> {
        let tk = &model.tokenizer.as_ref().context("no tokenizer.json")?.inner;
        let pad_id = tk
            .token_to_id("[PAD]")
            .or_else(|| tk.token_to_id("<pad>"))
            .map_or(0, i64::from);
        Ok(Self {
            model,
            pad_id,
            encoder_scratch: EncoderScratch::default(),
            step_scratch: StateStepScratch::default(),
        })
    }
}

impl EventForward for AldersonForward {
    fn encode(&mut self, text: &str, max_tokens: usize) -> Result<(Vec<f32>, f32)> {
        let tk = self.model.tokenizer.as_ref().context("no tokenizer.json")?;
        let enc = tk
            .inner
            .encode(text, true)
            .map_err(|e| anyhow::anyhow!("tokenize error: {e}"))?;
        let cfg = &self.model.config;
        let cap = max_tokens.min(cfg.max_length).max(16);
        let input = bucket_input(enc.get_ids(), &cfg.fixed_buckets, cap, self.pad_id);
        let out = self
            .model
            .encoder
            .forward(std::slice::from_ref(&input), &mut self.encoder_scratch)?;
        Ok((out.event_emb, out.base_logit[0]))
    }

    fn step(&mut self, input: &StateStepInput) -> Result<StateStepOutput> {
        self.model.state.step(input, &mut self.step_scratch)
    }
}

/// Fit `ids` into the smallest bucket that holds them, at most `cap` tokens.
/// A text that does not fit keeps its last id: that is the closing `[SEP]`.
#[must_use]
pub fn bucket_input(ids: &[u32], buckets: &[usize], cap: usize, pad_id: i64) -> EncoderInput {
    let want = ids.len().clamp(1, cap);
    let bucket = buckets
        .iter()
        .copied()
        .find(|&b| want <= b)
        .unwrap_or(cap)
        .min(cap);
    let n = ids.len().min(bucket);
    let mut out: Vec<i64> = ids[..n].iter().map(|&i| i64::from(i)).collect();
    if ids.len() > bucket && n > 1 {
        out[n - 1] = i64::from(ids[ids.len() - 1]);
    }
    out.resize(bucket, pad_id);
    EncoderInput {
        ids: out,
        mask: (0..bucket).map(|i| i < n).collect(),
    }
}

// ---------------------------------------------------------------------------
// configuration and loading
// ---------------------------------------------------------------------------

/// The manifest's decision thresholds (logits) and the state caps.
#[derive(Debug, Clone, Copy)]
pub struct DecisionConfig {
    pub max_length: usize,
    pub default_threshold: f32,
    pub neural_block_threshold: f32,
    pub neural_solo_threshold: f32,
    pub prefilter_concordance_threshold: f32,
    pub limits: Limits,
}

impl DecisionConfig {
    pub fn from_manifest(cfg: &AldersonConfig) -> Result<Self> {
        ensure!(
            cfg.ctx_dim == MODEL_CTX_DIM,
            "manifest.ctx_dim {} != the ported {MODEL_CTX_DIM}",
            cfg.ctx_dim
        );
        Ok(Self {
            max_length: cfg.max_length,
            default_threshold: cfg.default_threshold,
            neural_block_threshold: cfg
                .inline_neural_block_threshold
                .context("manifest.inline_neural_block_threshold")?,
            neural_solo_threshold: cfg
                .inline_neural_solo_threshold
                .context("manifest.inline_neural_solo_threshold")?,
            prefilter_concordance_threshold: cfg.prefilter_concordance_threshold.unwrap_or(2.0),
            limits: Limits::default(),
        })
    }
}

/// The manifest fields the parent's [`AldersonConfig`] does not read.
#[derive(Deserialize)]
struct PrefilterManifest {
    schema_version: String,
    version: String,
    stage1_prefilter: Option<String>,
    #[serde(default)]
    prefilter_safe_threshold: Option<f32>,
    #[serde(default)]
    sha256: HashMap<String, String>,
}

fn load_prefilter(bundle: &Path) -> Result<Stage1Prefilter> {
    let dir = graph_dir(bundle);
    let path = dir.join("manifest.json");
    let raw = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    let m: PrefilterManifest =
        serde_json::from_slice(&raw).with_context(|| format!("parsing {}", path.display()))?;
    if !RELEASES
        .iter()
        .any(|r| r.release == Release::V3 && r.schema == m.schema_version && r.version == m.version)
    {
        return Err(DecisionError::UnsupportedRelease {
            schema: m.schema_version,
            version: m.version,
        }
        .into());
    }
    let name = m.stage1_prefilter.context("manifest.stage1_prefilter")?;
    ensure!(
        !name.is_empty()
            && Path::new(&name)
                .components()
                .all(|c| matches!(c, Component::Normal(_))),
        "manifest artifact path {name:?} leaves the bundle"
    );
    let pin = m
        .sha256
        .get(&name)
        .with_context(|| format!("manifest.sha256.{name}"))?;
    Stage1Prefilter::load_pinned(&dir.join(&name), pin, m.prefilter_safe_threshold)
}

// ---------------------------------------------------------------------------
// the engine
// ---------------------------------------------------------------------------

struct PreparedContext {
    f_vec: Vec<f32>,
    dt_sec: f32,
    actor_state_prev: Vec<f32>,
    target_state_prev: Vec<f32>,
    target_dt: f32,
    prior_hi: u32,
    prev_ent_s: f32,
    is_al: bool,
    thr_off: f32,
    err_1m: usize,
}

/// An event the network-free exits did not settle.
pub struct PendingEvent {
    canon: String,
    surface: &'static str,
    target_id: String,
    now_ts: f64,
    syntax_flags: [f32; 8],
    syntax_hit: bool,
    syntax_evidence: String,
    sql_in_prose: bool,
    pf_score: Option<f32>,
}

impl PendingEvent {
    /// The text the encoder reads.
    #[must_use]
    pub fn canonical(&self) -> &str {
        &self.canon
    }
}

/// The outcome of [`DecisionEngine::screen`].
pub enum Screened {
    Decided(Box<ScoreDecision>),
    Pending(Box<PendingEvent>),
}

/// The scorer: detectors, prefilter, network and per-tenant state.
pub struct DecisionEngine<F = AldersonForward> {
    config: DecisionConfig,
    detectors: CompiledDetectors,
    prefilter: Stage1Prefilter,
    forward: F,
    tenants: TenantRegistry,
}

impl DecisionEngine {
    /// Load a v3.0.0 bundle; every file it reads is checked against the
    /// manifest's sha256 first.
    pub fn load(bundle: &Path) -> Result<Self> {
        let prefilter = load_prefilter(bundle)?;
        let model = AldersonModel::load_bundle(bundle)?;
        let config = DecisionConfig::from_manifest(&model.config)?;
        Ok(Self::new(AldersonForward::new(model)?, prefilter, config))
    }
}

/// A target that names one machine or resource: its own score can raise the
/// decision, and its aux registers seed the actor's.
fn is_specific_asset(target_id: &str) -> bool {
    target_id.starts_with("pod:") || target_id.starts_with("host:") || target_id.starts_with("res:")
}

impl<F: EventForward> DecisionEngine<F> {
    pub fn new(forward: F, prefilter: Stage1Prefilter, config: DecisionConfig) -> Self {
        Self {
            config,
            detectors: CompiledDetectors::new(),
            prefilter,
            forward,
            tenants: TenantRegistry::new(config.limits),
        }
    }

    /// An operator's verdict on a past decision. A false positive adds 0.15 to
    /// the surface's threshold offset (at most 0.75) and allowlists
    /// `entity_id`; a confirmed hit takes 0.05 back. Returns the new offset.
    pub fn record_feedback(
        &mut self,
        tenant_id: &str,
        surface: &str,
        is_false_positive: bool,
        entity_id: Option<&str>,
    ) -> f32 {
        self.tenants
            .get_or_create(tenant_id)
            .record_feedback(surface, is_false_positive, entity_id)
    }

    fn handle_stage1_syntax_hit(
        &mut self,
        req: &ScoreEventRequest,
        surface: &'static str,
        target_id: String,
        syntax_evidence: String,
        now_ts: f64,
    ) -> ScoreDecision {
        let (is_al, top_evidence) = {
            let tenant = self.tenants.get_or_create(&req.tenant_id);
            let is_al = tenant.allowlist_entities.contains(&req.entity_id);
            if is_al {
                (true, Vec::new())
            } else {
                let slot = tenant.touch_actor(&req.entity_id, STATE_ELEMS, now_ts);
                slot.last_ts = now_ts;
                slot.high_hits = slot.high_hits.saturating_add(1);
                slot.last_ent_score = 6.0;
                slot.evidence.push(EvidenceItem {
                    ts: now_ts,
                    surface,
                    event_score: 6.0,
                    entity_score: 6.0,
                    delta_score: 6.0,
                    top_stage: "initial_access",
                    syntax_evidence: syntax_evidence.clone(),
                });
                // upstream's order: a full list drops the item just pushed
                slot.evidence.truncate(5);
                (false, slot.evidence.iter().take(3).cloned().collect())
            }
        };
        ScoreDecision {
            tenant_id: req.tenant_id.clone(),
            entity_id: req.entity_id.clone(),
            target_id,
            ts: now_ts,
            dt_sec: 0.0,
            surface,
            tier: if is_al {
                Tier::Allowlisted
            } else {
                Tier::AutoBlock
            },
            exit: Exit::Lexical,
            event_score: 6.0,
            entity_score: 6.0,
            target_entity_score: 6.0,
            base_score: 6.0,
            syntax_hit: true,
            syntax_evidence,
            active_stages: vec![("initial_access", 0.99)],
            top_evidence,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_context_in_tenant(
        detectors: &CompiledDetectors,
        tenant: &mut TenantStore,
        req: &ScoreEventRequest,
        canon: &str,
        surface: &str,
        target_id: &str,
        syntax_flags: &[f32; 8],
        sql_in_prose: bool,
        now_ts: f64,
    ) -> PreparedContext {
        let is_al = tenant.allowlist_entities.contains(&req.entity_id);
        let thr_off = *tenant.threshold_offsets.get(surface).unwrap_or(&0.0);

        let slot = tenant.touch_actor(&req.entity_id, STATE_ELEMS, now_ts);
        let dt = (now_ts - slot.last_ts).max(0.0) as f32;
        let prev_err = slot.last_was_err;
        slot.last_ts = now_ts;

        let mut f = [0.0f32; CONTEXT_FEATURE_DIM];
        f[..8].copy_from_slice(syntax_flags);

        let is_denied =
            detectors.denied_re.is_match(canon) || matches!(req.http_status, Some(401) | Some(403));
        let is_4xx = matches!(req.http_status, Some(400..=499)) || is_denied;
        let is_5xx = matches!(req.http_status, Some(500..=599));
        let is_2xx = matches!(req.http_status, Some(200..=299))
            || (canon.contains("status=Success") && !is_denied);
        let is_priv = detectors.priv_re.is_match(canon);
        f[8] = if is_2xx { 1.0 } else { 0.0 };
        f[9] = if is_4xx { 1.0 } else { 0.0 };
        f[10] = if is_5xx { 1.0 } else { 0.0 };
        f[11] = if is_denied { 1.0 } else { 0.0 };
        f[12] = if is_priv { 1.0 } else { 0.0 };
        f[13] = if prev_err && is_2xx { 1.0 } else { 0.0 };
        slot.last_was_err = is_4xx || is_5xx || is_denied;

        let surf_idx = match surface {
            "http_waf" => 14,
            "cloud_iam" => 15,
            "host_ebpf" => 16,
            "mcp_agent" => 17,
            _ => 15,
        };
        f[surf_idx] = 1.0;

        let age_days = ((now_ts - slot.first_ts).max(0.0) / 86400.0) as f32;
        f[18] = 0.0;
        f[19] = 1.0 / (1.0 + 0.5 * (slot.win_events.len() as f32));
        f[20] = ((1.0 + age_days).ln() / 5.5).min(1.0);
        f[21] = if detectors.auto_role_re.is_match(&req.entity_role)
            || req.route_expected_prose
            || sql_in_prose
        {
            1.0
        } else {
            0.0
        };
        f[22] = req.asset_criticality.clamp(0.0, 1.0);

        f[23] = ((1.0 + dt).ln() / 8.0).min(1.0);
        f[24] = if dt > 0.0 && dt < 2.0 { 1.0 } else { 0.0 };
        f[25] = if (10.0..=60.0).contains(&dt) {
            1.0
        } else {
            0.0
        };
        f[26] = if dt > 300.0 { 1.0 } else { 0.0 };
        f[27] = if detectors.egress_re.is_match(canon) {
            1.0
        } else {
            0.0
        };

        let cur_op = detectors
            .op_re
            .captures(canon)
            .map(|c| c[1].to_string())
            .unwrap_or_default();
        let cutoff_15m = now_ts - 900.0;
        let cutoff_1m = now_ts - 60.0;
        while let Some(front) = slot.win_events.front() {
            if front.0 < cutoff_15m {
                slot.win_events.pop_front();
            } else {
                break;
            }
        }
        let prior_err_15m = slot.win_events.iter().filter(|x| x.3).count();
        let prior_err_ops: HashSet<&str> = slot
            .win_events
            .iter()
            .filter(|x| x.3 && !x.1.is_empty())
            .map(|x| x.1.as_str())
            .collect();
        let rec2priv = prior_err_15m >= 2 && prior_err_ops.len() >= 2 && is_priv && is_2xx;
        if slot.win_events.len() == 64 {
            slot.win_events.pop_front();
        }
        slot.win_events.push_back((
            now_ts,
            cur_op.clone(),
            target_id.to_string(),
            is_denied,
            is_priv,
        ));

        let cnt_15m = slot.win_events.len() as f32;
        let cnt_1m = slot.win_events.iter().filter(|x| x.0 >= cutoff_1m).count() as f32;
        let uniq_ops_len = slot
            .win_events
            .iter()
            .filter(|x| !x.1.is_empty())
            .map(|x| x.1.as_str())
            .collect::<HashSet<&str>>()
            .len();
        let uniq_tgts_len = slot
            .win_events
            .iter()
            .filter(|x| !x.2.starts_with("surface:"))
            .map(|x| x.2.as_str())
            .collect::<HashSet<&str>>()
            .len();
        let err_15m = slot.win_events.iter().filter(|x| x.3).count() as f32;
        let err_1m = slot
            .win_events
            .iter()
            .filter(|x| x.3 && x.0 >= cutoff_1m)
            .count();
        let priv_15m = slot.win_events.iter().filter(|x| x.4).count() as f32;

        let burst = ((cnt_1m - slot.ewma_rate_1m) / (1.0 + slot.ewma_rate_1m)).max(0.0);
        slot.ewma_rate_1m = if slot.ewma_rate_1m > 0.0 {
            0.85 * slot.ewma_rate_1m + 0.15 * cnt_1m
        } else {
            cnt_1m
        };

        let prev_op_owned = slot.last_op.clone();
        if !cur_op.is_empty() {
            slot.last_op = cur_op.clone();
        }
        let prior_hi = slot.high_hits;
        let prev_ent_s = slot.last_ent_score;
        let mut a_st = slot.state_f32();

        let trans_rarity =
            if !prev_op_owned.is_empty() && !cur_op.is_empty() && prev_op_owned != cur_op {
                tenant.record_transition(format!("{}->{}", prev_op_owned, cur_op))
            } else {
                0.0
            };

        f[28] = ((1.0 + cnt_1m).ln() / 4.5).min(1.0);
        f[29] = ((1.0 + cnt_15m).ln() / 5.5).min(1.0);
        f[30] = (burst / 5.0).min(1.0);
        f[31] = ((1.0 + uniq_ops_len as f32).ln() / 3.2).min(1.0);
        f[32] = ((1.0 + uniq_tgts_len as f32).ln() / 3.5).min(1.0);
        f[33] = err_15m / cnt_15m.max(1.0);
        f[34] = if rec2priv { 1.0 } else { 0.0 };
        f[35] = trans_rarity;
        f[36] = ((1.0 + priv_15m).ln() / 3.2).min(1.0);

        let t_st: Vec<f32> = match tenant.targets.get(target_id) {
            Some(v) => v.iter().map(|x| x.to_f32()).collect(),
            None => vec![0.0f32; STATE_ELEMS],
        };
        let t_dt = tenant.record_target_ts(target_id, now_ts);

        if is_specific_asset(target_id) {
            let hs = STATE_PER_HEAD;
            for h_i in 0..N_HEADS {
                let base = h_i * hs;
                for r_i in 208..hs {
                    if t_st[base + r_i] > a_st[base + r_i] {
                        a_st[base + r_i] = t_st[base + r_i];
                    }
                }
            }
        }

        PreparedContext {
            f_vec: f[..MODEL_CTX_DIM].to_vec(),
            dt_sec: dt,
            actor_state_prev: a_st,
            target_state_prev: t_st,
            target_dt: t_dt,
            prior_hi,
            prev_ent_s,
            is_al,
            thr_off,
            err_1m,
        }
    }
    /// Run the exits that need no network. A lexical hit updates the actor's
    /// state; the two allow exits leave no trace, as upstream.
    pub fn screen(&mut self, req: &ScoreEventRequest) -> Result<Screened> {
        let now_ts = req
            .ts
            .filter(|t| t.is_finite())
            .ok_or(DecisionError::MissingTimestamp)?;
        let allow = |target_id, surface, exit, score| {
            Screened::Decided(Box::new(ScoreDecision {
                tenant_id: req.tenant_id.clone(),
                entity_id: req.entity_id.clone(),
                target_id,
                ts: now_ts,
                dt_sec: 0.0,
                surface,
                tier: Tier::Allow,
                exit,
                event_score: score,
                entity_score: score,
                target_entity_score: score,
                base_score: score,
                syntax_hit: false,
                syntax_evidence: String::new(),
                active_stages: Vec::new(),
                top_evidence: Vec::new(),
            }))
        };

        if (req.surface == "http_waf" || req.surface == "auto")
            && is_strictly_safe_http_fastpath(&req.raw, req.http_status)
        {
            let path_seg = req.raw.split_whitespace().nth(1).unwrap_or("/");
            let clean_path = path_seg.split('?').next().unwrap_or(path_seg);
            let raw_target = req
                .target_id
                .clone()
                .filter(|t| !t.trim().is_empty())
                .unwrap_or_else(|| format!("route:{}", truncate_utf8(clean_path, 80)));
            let target_id = self.detectors.scrub_pii(&raw_target);
            return Ok(allow(target_id, "http_waf", Exit::Fastpath, -5.5));
        }

        let canon = self.detectors.canonicalize(&req.raw);
        let surface = self.detectors.detect_surface(&canon, &req.surface);
        let target_id = self
            .detectors
            .extract_target(&canon, surface, req.target_id.as_deref());
        let (syntax_flags, syntax_hit, syntax_evidence, sql_in_prose) = self
            .detectors
            .check_syntax(&req.raw, &canon, surface, req.route_expected_prose);

        // Stage 1: a proven HTTP exploit blocks here, before the network can be
        // flooded, and still counts against the entity.
        if surface == "http_waf" && syntax_hit {
            return Ok(Screened::Decided(Box::new(self.handle_stage1_syntax_hit(
                req,
                surface,
                target_id,
                syntax_evidence,
                now_ts,
            ))));
        }

        // Stage 1.5: clearly benign HTTP leaves; structured payloads and
        // borderline requests go on to the encoder.
        let pf_score = (surface == "http_waf").then(|| self.prefilter.score_canon(&canon));
        if let Some(pf_score) = pf_score {
            if !matches!(req.http_status, Some(s) if s >= 400)
                && !is_stage15_exempt(&req.raw, &canon, pf_score)
                && pf_score < self.prefilter.safe_threshold
            {
                let score = pf_score.min(-2.5);
                return Ok(allow(target_id, surface, Exit::Prefilter, score));
            }
        }
        Ok(Screened::Pending(Box::new(PendingEvent {
            canon,
            surface,
            target_id,
            now_ts,
            syntax_flags,
            syntax_hit,
            syntax_evidence,
            sql_in_prose,
            pf_score,
        })))
    }

    /// Score one event and update the state it touches.
    pub fn score_event(&mut self, req: &ScoreEventRequest) -> Result<ScoreDecision> {
        match self.screen(req)? {
            Screened::Decided(d) => Ok(*d),
            Screened::Pending(p) => self.score_pending(req, *p),
        }
    }

    fn score_pending(&mut self, req: &ScoreEventRequest, p: PendingEvent) -> Result<ScoreDecision> {
        let PendingEvent {
            canon,
            surface,
            target_id,
            now_ts,
            syntax_flags,
            syntax_hit,
            syntax_evidence,
            sql_in_prose,
            pf_score: pf_score_opt,
        } = p;
        // The event counts in the windows even if the forward below fails.
        let ctx = Self::prepare_context_in_tenant(
            &self.detectors,
            self.tenants.get_or_create(&req.tenant_id),
            req,
            &canon,
            surface,
            &target_id,
            &syntax_flags,
            sql_in_prose,
            now_ts,
        );

        let max_tok = if surface == "http_waf" {
            HTTP_MAX_TOKENS
        } else {
            self.config.max_length
        };
        let (u_vec, base_score) = self.forward.encode(&canon, max_tok)?;

        // row 0 steps the actor, row 1 the target, on the same event
        let step = self.forward.step(&StateStepInput {
            u_t: [u_vec.as_slice(), &u_vec].concat(),
            f_t: [ctx.f_vec.as_slice(), &ctx.f_vec].concat(),
            dt_t: vec![ctx.dt_sec, ctx.target_dt],
            state_prev: [ctx.actor_state_prev.as_slice(), &ctx.target_state_prev].concat(),
            z_base_t: vec![base_score, base_score],
        })?;
        let (stg_s, st_next) = (&step.stage_logits, &step.next_state);
        let event_score = step.event_logit[0];
        let actor_ent_score = step.entity_logit[0];
        let target_ent_score = step.entity_logit[1];

        let eff_ent_score = if is_specific_asset(&target_id) && (syntax_hit || event_score >= 0.0) {
            actor_ent_score.max(target_ent_score)
        } else {
            actor_ent_score
        };

        let mut active_stages: Vec<(&'static str, f32)> = (0..NUM_STAGES)
            .filter_map(|i| {
                let p = 1.0 / (1.0 + (-stg_s[i].clamp(-20.0, 20.0)).exp());
                if p >= 0.45 {
                    Some((STAGE_NAMES[i], (p * 1000.0).round() / 1000.0))
                } else {
                    None
                }
            })
            .collect();
        active_stages.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        active_stages.truncate(4);

        let is_benign_sql_prose = sql_in_prose && !syntax_hit;
        let is_cloud_audit_tamper = surface == "cloud_iam"
            && !canon.contains("status=Failure")
            && self.detectors.cloud_tamper_re.is_match(&canon);
        let is_http_auth_bruteforce = surface == "http_waf"
            && matches!(req.http_status, Some(401) | Some(403))
            && ctx.err_1m >= 10;
        let ent_thr = self.config.default_threshold.max(0.0) + ctx.thr_off;
        let is_borderline = eff_ent_score >= ent_thr && !is_benign_sql_prose;
        let neural_auto_block = should_neural_auto_block(
            &self.config,
            surface,
            is_benign_sql_prose,
            base_score,
            pf_score_opt,
            ctx.thr_off,
        );
        let syntax_evidence = if !syntax_hit && neural_auto_block {
            format!("neural:high_conf(z={:.2})", base_score)
        } else {
            syntax_evidence
        };
        let tier = if ctx.is_al {
            Tier::Allowlisted
        } else if is_benign_sql_prose {
            Tier::Allow
        } else if syntax_hit || neural_auto_block {
            Tier::AutoBlock
        } else if is_cloud_audit_tamper
            || is_http_auth_bruteforce
            || eff_ent_score >= ent_thr + 0.85
            || (is_borderline && ctx.prior_hi >= 1)
        {
            Tier::IncidentPage
        } else if is_borderline || event_score >= ent_thr - 1.0 {
            Tier::Verify
        } else if event_score >= ent_thr - 2.0 {
            Tier::Watch
        } else {
            Tier::Allow
        };

        let delta_s = eff_ent_score - ctx.prev_ent_s;
        let top_stage = active_stages.first().map(|x| x.0).unwrap_or("none");

        let top_evidence = {
            let tenant = self.tenants.get_or_create(&req.tenant_id);
            let out_ev = if let Some(slot) = tenant.actors.get_mut(&req.entity_id) {
                if !is_benign_sql_prose {
                    slot.set_state_f32(&st_next[..STATE_ELEMS]);
                    slot.last_ent_score = eff_ent_score;
                    if is_borderline {
                        slot.high_hits = slot.high_hits.saturating_add(1);
                    }
                    if syntax_hit || is_borderline || delta_s >= 0.5 {
                        slot.evidence.push(EvidenceItem {
                            ts: now_ts,
                            surface,
                            event_score,
                            entity_score: eff_ent_score,
                            delta_score: delta_s,
                            top_stage,
                            syntax_evidence: syntax_evidence.clone(),
                        });
                        slot.evidence.sort_by(|a, b| {
                            b.delta_score
                                .partial_cmp(&a.delta_score)
                                .unwrap_or(std::cmp::Ordering::Equal)
                        });
                        slot.evidence.truncate(5);
                    }
                }
                if matches!(tier, Tier::AutoBlock | Tier::IncidentPage | Tier::Verify) {
                    slot.evidence.iter().take(3).cloned().collect()
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };
            if !is_benign_sql_prose {
                let t_fp16: Vec<f16> = st_next[STATE_ELEMS..STATE_ELEMS * 2]
                    .iter()
                    .map(|&v| f16::from_f32(v))
                    .collect();
                tenant.set_target_state(&target_id, t_fp16);
            }
            out_ev
        };

        Ok(ScoreDecision {
            tenant_id: req.tenant_id.clone(),
            entity_id: req.entity_id.clone(),
            target_id,
            ts: now_ts,
            dt_sec: ctx.dt_sec,
            surface,
            tier,
            exit: Exit::Neural,
            event_score,
            entity_score: eff_ent_score,
            target_entity_score: target_ent_score,
            base_score,
            syntax_hit,
            syntax_evidence,
            active_stages,
            top_evidence,
        })
    }
}

/// Block an HTTP event on the network's word alone. Two signals must agree: the
/// encoder's base logit, and the prefilter's score of the same text.
fn should_neural_auto_block(
    cfg: &DecisionConfig,
    surface: &str,
    is_benign_sql_prose: bool,
    base_score: f32,
    pf_score: Option<f32>,
    thr_off: f32,
) -> bool {
    if surface != "http_waf" || is_benign_sql_prose {
        return false;
    }
    let Some(pf_s) = pf_score else {
        return false;
    };
    let nb_thr = cfg.neural_block_threshold;
    let solo_thr = cfg.neural_solo_threshold;
    let pf_scale = cfg.prefilter_concordance_threshold.max(0.5);
    let slope = ((solo_thr - nb_thr) / pf_scale).clamp(0.20, 0.80);
    if pf_s >= 0.0 {
        base_score >= nb_thr + thr_off
            && (base_score + slope * pf_s.clamp(0.0, 2.5)) >= solo_thr + thr_off
    } else {
        pf_s >= -1.5 && base_score >= solo_thr + 1.1 + thr_off
    }
}
