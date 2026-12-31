//! Issue 1396 gates — the hermetic battery of the Alderson decision layer: no
//! bundle, a scripted stand-in for the two graphs. Agreement with upstream's
//! engine on real weights is `alderson-decision-cell`; the lexers' own cases
//! are the unit tests ported beside them.

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;

use anyhow::Result;
use half::f16;
use riir_infer_core::alderson::decision::prefilter::Stage1Prefilter;
use riir_infer_core::alderson::decision::{
    DecisionConfig, DecisionEngine, DecisionError, EventForward, Exit, Limits, ScoreDecision,
    ScoreEventRequest, Screened, Tier, bucket_input,
};
use riir_infer_core::alderson::{StateStepInput, StateStepOutput};
use serde_json::json;

const STATE: usize = 1024;

/// What the scripted network answers, and what it was asked.
#[derive(Default)]
struct Script {
    base: f32,
    event: f32,
    /// Entity logits of the actor row and the target row.
    entity: [f32; 2],
    stages: [f32; 8],
    next_state: f32,
    texts: Vec<(String, usize)>,
    steps: Vec<StateStepInput>,
}

#[derive(Clone)]
struct Fake(Rc<RefCell<Script>>);

impl EventForward for Fake {
    fn encode(&mut self, text: &str, max_tokens: usize) -> Result<(Vec<f32>, f32)> {
        let mut s = self.0.borrow_mut();
        s.texts.push((text.to_owned(), max_tokens));
        Ok((vec![0.5; 256], s.base))
    }

    fn step(&mut self, input: &StateStepInput) -> Result<StateStepOutput> {
        let mut s = self.0.borrow_mut();
        s.steps.push(input.clone());
        Ok(StateStepOutput {
            event_logit: vec![s.event; 2],
            entity_logit: s.entity.to_vec(),
            stage_logits: [s.stages, s.stages].concat(),
            surprise_norm: vec![0.0; 8],
            next_state: vec![s.next_state; STATE * 2],
        })
    }
}

/// `ALPF` bytes: `dim` weights, a bias, and a safe threshold.
fn prefilter_bytes(bias: f32, weights: &[f32]) -> Vec<u8> {
    let mut b = b"ALPF".to_vec();
    b.extend((weights.len() as u32).to_le_bytes());
    b.extend(bias.to_le_bytes());
    b.extend((-1.65f32).to_le_bytes());
    for &w in weights {
        b.extend(f16::from_f32(w).to_le_bytes());
    }
    b
}

/// An engine with v3.0.0's thresholds whose prefilter scores every text `pf`.
fn engine_with(pf: f32, limits: Limits) -> (DecisionEngine<Fake>, Rc<RefCell<Script>>) {
    let script = Rc::new(RefCell::new(Script {
        base: -3.0,
        event: -5.0,
        entity: [-5.0; 2],
        stages: [-9.0; 8],
        ..Script::default()
    }));
    let prefilter = Stage1Prefilter::parse(&prefilter_bytes(pf, &[0.0; 16]), None).expect("parse");
    let config = DecisionConfig {
        max_length: 256,
        default_threshold: 0.0,
        neural_block_threshold: 4.4,
        neural_solo_threshold: 5.1,
        prefilter_concordance_threshold: 2.0,
        limits,
    };
    let engine = DecisionEngine::new(Fake(script.clone()), prefilter, config);
    (engine, script)
}

fn engine(pf: f32) -> (DecisionEngine<Fake>, Rc<RefCell<Script>>) {
    engine_with(pf, Limits::default())
}

fn request(raw: &str, surface: &str, ts: f64) -> ScoreEventRequest {
    serde_json::from_value(json!({"raw": raw, "surface": surface, "entity_id": "e1", "ts": ts}))
        .expect("request")
}

const CLOUD: &str = "op=s3:GetObject status=Success actor=IAMUser/bob";
const CLEAN_GET: &str = "GET /assets/app.css HTTP/1.1\r\nHost: shop.example.com\r\n\r\n";
const SQLI: &str = "GET /search?q=1%27%20UNION%20SELECT%20password%20FROM%20users-- HTTP/1.1";
/// HTTP that no early exit settles: a body rules out stage 0, the query marker
/// exempts it from the prefilter, and nothing in it is an exploit.
const HTTP_NEURAL: &str =
    "POST /page?note=a--b HTTP/1.1\r\nHost: shop.example.com\r\n\r\n{\"n\":1}";

// --- refusals --------------------------------------------------------------

struct TempBundle(PathBuf);

impl TempBundle {
    fn new(name: &str, manifest: &serde_json::Value) -> Self {
        let dir = std::env::temp_dir().join(format!("i1396_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp bundle");
        std::fs::write(dir.join("manifest.json"), manifest.to_string()).expect("manifest");
        std::fs::write(
            dir.join("stage1_prefilter.bin"),
            prefilter_bytes(0.0, &[0.0; 16]),
        )
        .expect("prefilter");
        Self(dir)
    }

    fn refusal(&self) -> anyhow::Error {
        match DecisionEngine::load(&self.0) {
            Ok(_) => panic!("must refuse"),
            Err(e) => e,
        }
    }
}

impl Drop for TempBundle {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn only_v3_bundles_load() {
    for (schema, version) in [("alderson.v1", "1.0.0"), ("alderson.v2", "2.0.0")] {
        let b = TempBundle::new(
            &format!("release_{version}"),
            &json!({"schema_version": schema, "version": version}),
        );
        assert_eq!(
            b.refusal().downcast_ref::<DecisionError>(),
            Some(&DecisionError::UnsupportedRelease {
                schema: schema.into(),
                version: version.into(),
            })
        );
    }
}

#[test]
fn a_drifted_prefilter_refuses_before_any_weight_is_read() {
    let pin = "3b3bacc319ae63d636adbc51de6027450018f2f250f2714504792260f8edafbb";
    let b = TempBundle::new(
        "digest",
        &json!({
            "schema_version": "alderson.v2", "version": "3.0.0",
            "stage1_prefilter": "stage1_prefilter.bin",
            "sha256": {"stage1_prefilter.bin": pin},
        }),
    );
    match b.refusal().downcast_ref::<DecisionError>() {
        Some(DecisionError::PrefilterDigest { expected, got, .. }) => {
            assert_eq!(expected, pin);
            assert_ne!(got, pin);
        }
        other => panic!("wrong refusal: {other:?}"),
    }
}

#[test]
fn a_prefilter_path_outside_the_bundle_refuses() {
    for name in ["../stage1_prefilter.bin", "/etc/hosts", ""] {
        let b = TempBundle::new(
            "escape",
            &json!({
                "schema_version": "alderson.v2", "version": "3.0.0",
                "stage1_prefilter": name, "sha256": {name: "00"},
            }),
        );
        let text = format!("{:#}", b.refusal());
        assert!(text.contains("leaves the bundle"), "{name:?}: {text}");
    }
}

#[test]
fn malformed_prefilters_refuse() {
    let good = prefilter_bytes(0.0, &[0.0; 16]);
    assert!(Stage1Prefilter::parse(&good, None).is_ok());
    let mut magic = good.clone();
    magic[0] = b'X';
    let mut dim = good.clone();
    dim[4..8].copy_from_slice(&15u32.to_le_bytes());
    let mut zero = good.clone();
    zero[4..8].copy_from_slice(&0u32.to_le_bytes());
    for bad in [&magic[..], &dim, &zero, &good[..good.len() - 1], &good[..9]] {
        assert!(Stage1Prefilter::parse(bad, None).is_err());
    }
}

#[test]
fn a_request_without_a_timestamp_refuses() {
    let (mut eng, _) = engine(0.0);
    let mut req = request(CLEAN_GET, "auto", 1.0);
    for ts in [None, Some(f64::NAN), Some(f64::INFINITY)] {
        req.ts = ts;
        let err = eng.score_event(&req).expect_err("must refuse");
        assert_eq!(
            err.downcast_ref::<DecisionError>(),
            Some(&DecisionError::MissingTimestamp)
        );
    }
}

// --- the network-free exits ------------------------------------------------

#[test]
fn each_early_exit_skips_the_network() {
    let (mut eng, script) = engine(-4.0);
    let d = eng
        .score_event(&request(CLEAN_GET, "auto", 1.0))
        .expect("score");
    assert_eq!(
        (d.exit, d.tier, d.base_score),
        (Exit::Fastpath, Tier::Allow, -5.5)
    );
    assert_eq!(d.target_id, "route:/assets/app.css");

    let d = eng.score_event(&request(SQLI, "auto", 2.0)).expect("score");
    assert_eq!(
        (d.exit, d.tier, d.syntax_hit),
        (Exit::Lexical, Tier::AutoBlock, true)
    );
    assert!(!d.syntax_evidence.is_empty());
    assert_eq!(d.top_evidence.len(), 1);

    // stage 0 takes no body, so this one reaches stage 1.5
    let raw = "POST /items HTTP/1.1\r\nHost: a.example\r\n\r\n{\"n\":1}";
    let d = eng.score_event(&request(raw, "auto", 3.0)).expect("score");
    assert_eq!(
        (d.exit, d.tier, d.base_score),
        (Exit::Prefilter, Tier::Allow, -4.0)
    );

    assert!(script.borrow().texts.is_empty(), "the network must not run");

    // an error status sends the same request to the network
    let mut req = request(raw, "auto", 4.0);
    req.http_status = Some(500);
    assert_eq!(eng.score_event(&req).expect("score").exit, Exit::Neural);
}

#[test]
fn prefilter_score_is_the_normalised_signed_ngram_sum() {
    let fnv = |tag: u32, s: &[u8]| {
        s.iter().fold(
            (2_166_136_261 ^ tag).wrapping_mul(16_777_619),
            |h: u32, &b| (h ^ u32::from(b)).wrapping_mul(16_777_619),
        )
    };
    // "abc": one trigram (tag 3, weight 1) and one word (tag 1, weight 1.5)
    let (tri, word) = (fnv(3, b"abc"), fnv(1, b"abc"));
    let dim = 1usize << 12;
    let slot = |h: u32| h as usize & (dim - 1);
    let sign = |h: u32| if (h >> 16) & 1 == 0 { 1.0f32 } else { -1.0 };
    assert_ne!(slot(tri), slot(word));
    let mut w = vec![0.0f32; dim];
    w[slot(tri)] = 2.0;
    w[slot(word)] = -0.5;
    let mut pf = Stage1Prefilter::parse(&prefilter_bytes(0.25, &w), Some(-9.0)).expect("parse");
    assert_eq!(pf.safe_threshold, -9.0, "the manifest overrides the file");
    let want = 0.25 + (sign(tri) * 2.0 - sign(word) * 0.75) / (1.0f32 + 2.25).sqrt();
    for _ in 0..2 {
        // twice: the scratch must not leak between calls
        assert!((pf.score_canon("ABC") - want).abs() < 1e-6);
    }
    assert_eq!(pf.score_canon(""), 0.25);
}

// --- the tier ladder -------------------------------------------------------

fn cloud(eng: &mut DecisionEngine<Fake>, entity: &str, ts: f64) -> ScoreDecision {
    let mut req = request(CLOUD, "auto", ts);
    req.entity_id = entity.into();
    eng.score_event(&req).expect("score")
}

#[test]
fn tiers_follow_the_two_scores() {
    let (mut eng, script) = engine(0.0);
    for (i, (event, entity, tier)) in [
        (-2.01, -5.0, Tier::Allow),
        (-2.0, -5.0, Tier::Watch),
        (-1.0, -5.0, Tier::Verify),
        (-5.0, 0.0, Tier::Verify),
        (-5.0, 0.85, Tier::IncidentPage),
    ]
    .into_iter()
    .enumerate()
    {
        script.borrow_mut().event = event;
        script.borrow_mut().entity = [entity; 2];
        // a fresh entity each time: a prior high hit raises the tier
        let d = cloud(&mut eng, &format!("fresh{i}"), 10.0);
        assert_eq!((d.surface, d.tier), ("cloud_iam", tier), "{event} {entity}");
    }
}

#[test]
fn a_second_borderline_event_pages() {
    let (mut eng, script) = engine(0.0);
    script.borrow_mut().entity = [0.1; 2];
    assert_eq!(cloud(&mut eng, "a", 1.0).tier, Tier::Verify);
    assert_eq!(cloud(&mut eng, "a", 2.0).tier, Tier::IncidentPage);
    assert_eq!(cloud(&mut eng, "b", 3.0).tier, Tier::Verify);
}

#[test]
fn audit_tampering_pages_whatever_the_scores() {
    let (mut eng, _) = engine(0.0);
    let ok = "op=cloudtrail:DeleteTrail status=Success actor=IAMUser/m";
    let denied = "op=cloudtrail:DeleteTrail status=Failure err=AccessDenied";
    let tier = |eng: &mut DecisionEngine<Fake>, raw| {
        eng.score_event(&request(raw, "cloud_iam", 1.0))
            .expect("score")
            .tier
    };
    assert_eq!(tier(&mut eng, ok), Tier::IncidentPage);
    assert_eq!(tier(&mut eng, denied), Tier::Allow);
}

#[test]
fn ten_denied_logins_in_a_minute_page() {
    let (mut eng, _) = engine(0.0);
    let mut req = request(HTTP_NEURAL, "http_waf", 0.0);
    req.http_status = Some(401);
    let tiers: Vec<Tier> = (0..10)
        .map(|i| {
            req.ts = Some(100.0 + f64::from(i));
            eng.score_event(&req).expect("score").tier
        })
        .collect();
    assert_eq!(tiers[8], Tier::Allow);
    assert_eq!(tiers[9], Tier::IncidentPage);
    // the window slides: an hour later one denial is one denial
    req.ts = Some(3_700.0);
    assert_eq!(eng.score_event(&req).expect("score").tier, Tier::Allow);
}

#[test]
fn a_neural_block_needs_both_signals() {
    // (prefilter score, base logit, blocked); slope = (5.1 - 4.4) / 2 = 0.35
    for (pf, base, blocked) in [
        (2.0, 4.41, true),
        (2.0, 4.39, false),
        (0.0, 4.9, false),
        (0.0, 5.11, true),
        (-1.0, 6.1, false),
        (-1.0, 6.21, true),
        (-1.6, 9.0, false),
    ] {
        let (mut eng, script) = engine(pf);
        script.borrow_mut().base = base;
        let d = eng
            .score_event(&request(HTTP_NEURAL, "auto", 1.0))
            .expect("score");
        assert_eq!(d.exit, Exit::Neural);
        assert_eq!(d.tier == Tier::AutoBlock, blocked, "pf {pf} base {base}");
        if blocked {
            assert_eq!(d.syntax_evidence, format!("neural:high_conf(z={base:.2})"));
        }
    }
    // never off http_waf
    let (mut eng, script) = engine(2.0);
    script.borrow_mut().base = 9.0;
    assert_eq!(cloud(&mut eng, "a", 1.0).tier, Tier::Allow);
}

#[test]
fn stages_are_the_probable_ones_highest_first() {
    let (mut eng, script) = engine(0.0);
    script.borrow_mut().stages = [0.0, 3.0, -0.3, 1.0, 2.0, 0.5, -9.0, -9.0];
    let d = cloud(&mut eng, "a", 1.0);
    let names: Vec<&str> = d.active_stages.iter().map(|s| s.0).collect();
    assert_eq!(
        names,
        [
            "initial_access",
            "priv_esc",
            "persistence",
            "credential_access"
        ]
    );
    assert_eq!(d.active_stages[0].1, 0.953);
}

// --- feedback --------------------------------------------------------------

#[test]
fn feedback_offsets_are_bounded_and_per_surface() {
    let (mut eng, _) = engine(0.0);
    let mut last = 0.0;
    for _ in 0..7 {
        last = eng.record_feedback("t", "cloud_iam", true, None);
    }
    assert_eq!(last, 0.75);
    assert!((eng.record_feedback("t", "cloud_iam", false, None) - 0.70).abs() < 1e-6);
    assert_eq!(eng.record_feedback("t", "http_waf", false, None), 0.0);
    assert_eq!(eng.record_feedback("other", "cloud_iam", true, None), 0.15);
}

#[test]
fn feedback_moves_the_threshold_and_allowlists_the_entity() {
    let (mut eng, script) = engine(0.0);
    script.borrow_mut().entity = [0.1; 2];
    assert_eq!(cloud(&mut eng, "a", 1.0).tier, Tier::Verify);
    eng.record_feedback("default", "cloud_iam", true, Some("a"));
    // 0.1 is now below the 0.15 offset for everyone; "a" is exempt outright
    assert_eq!(cloud(&mut eng, "b", 2.0).tier, Tier::Allow);
    assert_eq!(cloud(&mut eng, "a", 3.0).tier, Tier::Allowlisted);

    let mut attack = request(SQLI, "auto", 4.0);
    assert_eq!(
        eng.score_event(&attack).expect("score").tier,
        Tier::AutoBlock
    );
    attack.entity_id = "a".into();
    let d = eng.score_event(&attack).expect("score");
    assert_eq!((d.tier, d.top_evidence.len()), (Tier::Allowlisted, 0));
}

// --- state -----------------------------------------------------------------

#[test]
fn state_is_carried_through_f16_per_actor_and_target() {
    let (mut eng, script) = engine(0.0);
    script.borrow_mut().next_state = 0.1;
    let first = cloud(&mut eng, "a", 100.0);
    let second = cloud(&mut eng, "a", 107.5);
    cloud(&mut eng, "b", 110.0);
    assert_eq!((first.dt_sec, second.dt_sec), (0.0, 7.5));

    let stored = f16::from_f32(0.1).to_f32();
    let s = script.borrow();
    let row = |i: usize, r: usize| &s.steps[i].state_prev[r * STATE..(r + 1) * STATE];
    assert!(row(0, 0).iter().chain(row(0, 1)).all(|&v| v == 0.0));
    assert!(row(1, 0).iter().chain(row(1, 1)).all(|&v| v == stored));
    // "b" is new, the target is not
    assert!(row(2, 0).iter().all(|&v| v == 0.0));
    assert!(row(2, 1).iter().all(|&v| v == stored));
    assert_eq!(s.steps[2].dt_t, [0.0, 2.5]);
    assert!(s.steps.iter().all(|i| i.f_t.len() == 2 * 28));
}

#[test]
fn a_named_asset_lends_its_registers_and_its_score() {
    let (mut eng, script) = engine(0.0);
    script.borrow_mut().next_state = 0.5;
    let ev = |entity: &str, ts| {
        let mut r = request("op=process_exec bin=/bin/ls pod=web-1", "auto", ts);
        r.entity_id = entity.into();
        r
    };
    eng.score_event(&ev("a", 1.0)).expect("score");
    script.borrow_mut().event = 0.0;
    script.borrow_mut().entity = [-3.0, 0.2];
    let d = eng.score_event(&ev("b", 2.0)).expect("score");
    assert_eq!(
        (d.surface, d.target_id.as_str()),
        ("host_ebpf", "pod:web-1")
    );
    assert_eq!((d.entity_score, d.target_entity_score), (0.2, 0.2));
    // a new actor inherits the target's 48 aux registers per head, not its memory
    let s = script.borrow();
    for (i, &v) in s.steps[1].state_prev[..STATE].iter().enumerate() {
        assert_eq!(v, if i % 256 >= 208 { 0.5 } else { 0.0 }, "element {i}");
    }
}

#[test]
fn an_evicted_actor_starts_over() {
    let limits = Limits {
        actors: 2,
        ..Limits::default()
    };
    let (mut eng, _) = engine_with(0.0, limits);
    for (entity, ts) in [("a", 1.0), ("b", 2.0), ("a", 3.0), ("c", 4.0)] {
        cloud(&mut eng, entity, ts);
    }
    assert_eq!(cloud(&mut eng, "a", 5.0).dt_sec, 2.0, "recently used stays");
    assert_eq!(cloud(&mut eng, "b", 9.0).dt_sec, 0.0, "stalest was dropped");
}

#[test]
fn the_early_allows_leave_no_trace() {
    let (mut eng, _) = engine(-4.0);
    eng.score_event(&request(CLEAN_GET, "auto", 1.0))
        .expect("score");
    let mut req = request(HTTP_NEURAL, "auto", 50.0);
    req.http_status = Some(500);
    assert_eq!(eng.score_event(&req).expect("score").dt_sec, 0.0);
}

// --- what the encoder reads ------------------------------------------------

fn canonical(raw: &str) -> String {
    let (mut eng, _) = engine(0.0);
    match eng.screen(&request(raw, "auto", 1.0)).expect("screen") {
        Screened::Pending(p) => p.canonical().to_owned(),
        Screened::Decided(d) => panic!("settled early: {d:?}"),
    }
}

/// This test binary is built with `serde_json/preserve_order` on (a workspace
/// dev-dependency asks for it); upstream sorts keys.
#[test]
fn json_fields_flatten_in_key_order() {
    let raw = r#"{"tool_name":"run","mcp_server":"ops","arguments":{"z":1,"a":{"y":2,"b":3}}}"#;
    assert_eq!(canonical(raw), "op=mcp:ops:run args=a.b=3 a.y=2 z=1");
}

#[test]
fn secrets_never_reach_the_encoder() {
    let text = canonical(
        r#"{"tool_name":"login","mcp_server":"ops","arguments":{"user":"bob","password":"hunter2hunter2"}}"#,
    );
    assert!(!text.contains("hunter2"), "{text}");
    assert!(text.contains("REDACTED_SECRET"), "{text}");
}

#[test]
fn http_reads_96_tokens_and_the_rest_256() {
    let (mut eng, script) = engine(0.0);
    eng.score_event(&request(HTTP_NEURAL, "auto", 1.0))
        .expect("score");
    cloud(&mut eng, "a", 2.0);
    let caps: Vec<usize> = script.borrow().texts.iter().map(|t| t.1).collect();
    assert_eq!(caps, [96, 256]);
}

#[test]
fn a_truncated_text_keeps_its_closing_token() {
    const SEP: u32 = 50_282;
    let buckets = [32, 48, 64, 80, 96, 128, 192, 256];
    let ids = |n: u32| -> Vec<u32> { (1..n).chain([SEP]).collect() };
    let check = |n: u32, cap: usize, bucket: usize| {
        let input = bucket_input(&ids(n), &buckets, cap, 7);
        let real = bucket.min(n as usize);
        assert_eq!(input.ids.len(), bucket, "{n} tokens, cap {cap}");
        assert_eq!(input.ids[real - 1], i64::from(SEP));
        assert!(input.ids[real..].iter().all(|&i| i == 7));
        assert_eq!(input.mask.iter().filter(|&&m| m).count(), real);
        assert_eq!(input.ids[real - 2], real as i64 - 1);
    };
    check(10, 96, 32);
    check(33, 96, 48);
    check(96, 96, 96);
    check(97, 96, 96);
    check(300, 96, 96);
    check(300, 256, 256);
}
