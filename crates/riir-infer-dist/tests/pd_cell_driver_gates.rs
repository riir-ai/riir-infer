//! Issue 1327 — the PD-topology cell DRIVER gates (the booking
//! instrument's glue, hermetic + fast): the wire arm is per-stream
//! oracle-identical with a correct class census, the replicas arm merges
//! both replicas' records, the phase arm reuses decode stages cleanly,
//! the driver-level G1 (composed tokens vs the per-request oracle) holds,
//! the PD1 line codec round-trips, the per-class census is a
//! known-answer, and the sweep glue reads a floor fail as 0.0 with one
//! probed cell.

#[path = "../../../tests/common/synth_bonsai2.rs"]
mod synth;

use std::sync::Arc;
use std::time::Duration;

use riir_infer_core::deltanet::{QwenDeltaNetTernaryWeights, WeightScope};
use riir_infer_core::types::Config;

use riir_infer_dist::multi::MultiRequest;
use riir_infer_dist::pd_cell::{PhaseSplitOpts, Slo};
use riir_infer_dist::pd_driver::{
    ArmParams, ArmSample, CellSamples, Class, ClassShape, CpuPlant, SoloLegs, StagePlant,
    StageRole, adjudicate, census_by_class, class_of, run_arm_phase_split, run_arm_replicas,
    run_arm_wire, solo_legs, sweep_goodput,
};
use riir_infer_dist::runner::HeadOptions;
use riir_infer_dist::stage::{ArtifactIdentity, TernaryCpuStage};

/// Gate-local tiny shapes: distinct, well under the fixture's capacity,
/// fast at the debug posture.
const P: ClassShape = ClassShape::new(24, 3, 1);
const D: ClassShape = ClassShape::new(8, 8, 1);
const SHAPES: (ClassShape, ClassShape) = (P, D);

fn load(name: &str) -> (Config, Arc<QwenDeltaNetTernaryWeights>, ArtifactIdentity) {
    let bytes = synth::build_gguf(
        &synth::synth_metadata(false),
        &synth::synth_tensors_bonsai2(),
    );
    let path = synth::write_tmp(name, &bytes);
    let (c, w) =
        riir_infer_core::gguf_loader::load_qwen_deltanet_ternary_weights_gguf_scoped(&path, |c| {
            WeightScope::full(c.n_layer)
        })
        .expect("load synth");
    let id = ArtifactIdentity::of_gguf(&path).expect("identity");
    let _ = std::fs::remove_file(&path);
    (c, Arc::new(w), id)
}

fn plant(name: &'static str) -> CpuPlant {
    let (config, weights, identity) = load(name);
    CpuPlant {
        config,
        weights,
        identity,
    }
}

fn opts() -> HeadOptions {
    HeadOptions {
        prefill_chunk: 8,
        min_batched: 2,
        ..HeadOptions::default()
    }
}

fn ps_opts() -> PhaseSplitOpts {
    PhaseSplitOpts {
        handoff_chunk_bytes: 32 << 10,
    }
}

// ── arm (a): the wire arm is oracle-identical + correctly classed ────────

#[test]
fn wire_arm_is_per_stream_oracle_and_classes_its_records() {
    let p = plant("pdw");
    let horizon = 3;
    let mut pr = ArmParams::new(50.0, horizon, 7, SHAPES);
    pr.opts = opts();
    let sample = run_arm_wire::<TernaryCpuStage, _>(&p, &pr).expect("wire arm run");
    assert_eq!(
        sample.records.len(),
        horizon,
        "horizon joins → horizon records"
    );
    assert_eq!(sample.emitted.len(), horizon);
    // Per-stream walls present; the token-stream identity through the
    // wire runner is the multi_stream_g1 gate's pin — here the production
    // COUNT + the class tagging are the driver's own pin.
    for (seq, req) in sample.emitted.iter().enumerate() {
        let rec = &sample.records[seq];
        assert_eq!(rec.tokens, req.max_new, "stream {seq} produced its max_new");
        assert!(rec.ttft.is_some());
        // Class tagging resolves for every record (class_of panics loud
        // on an unknown shape — reaching here proves the census join).
        let _ = class_of(req, SHAPES);
    }
    // The census runs (both classes present across 3 mixed draws at
    // seed 7 is NOT guaranteed — assert only the total).
    let legs = solo_legs::<TernaryCpuStage>(&p, SHAPES, opts()).expect("solo legs");
    let a = sample.census(SHAPES, legs.slos());
    assert_eq!(a.total, horizon);
}

fn one_oracle(p: &CpuPlant, req: &MultiRequest) -> Vec<u32> {
    let mut stages = [p.build(StageRole::Full).expect("oracle stage")];
    let mut refs: Vec<&mut TernaryCpuStage> = stages.iter_mut().collect();
    let mut recs =
        riir_infer_dist::pd_cell::run_colocated_multi(&mut refs, std::slice::from_ref(req), opts())
            .expect("oracle run");
    recs.pop().expect("one record").generated
}

// ── arm (d): the replicas merge ─────────────────────────────────────────

#[test]
fn replicas_arm_merges_both_replicas_records() {
    let p = plant("pdd");
    let horizon = 2; // per replica
    let mut pr = ArmParams::new(50.0, horizon, 11, SHAPES);
    pr.opts = opts();
    let sample = run_arm_replicas::<TernaryCpuStage, _>(&p, &pr).expect("replicas run");
    assert_eq!(
        sample.records.len(),
        2 * horizon,
        "both replicas' records merged (re-indexed 0..2n)"
    );
    assert_eq!(sample.emitted.len(), 2 * horizon);
}

// ── arm (c): stage reuse + the driver-level G1 ────────────

#[test]
fn phase_arm_reuses_stages_and_stays_oracle_identical() {
    let p = plant("pdr");
    let horizon = 6;
    let mut pr = ArmParams::new(5000.0, horizon, 5, SHAPES);
    pr.opts = opts();
    for slots in [1, 2] {
        let sample = run_arm_phase_split::<TernaryCpuStage, _>(&p, slots, ps_opts(), &pr)
            .expect("more requests than stages must run");
        assert_eq!(sample.decode_tokens.len(), horizon);
        for (seq, toks) in &sample.decode_tokens {
            let want = one_oracle(&p, &sample.emitted[*seq]);
            assert_eq!(toks, &want, "slots {slots}: stream {seq} saw stale state");
        }
    }
    run_arm_phase_split::<TernaryCpuStage, _>(&p, 0, ps_opts(), &pr)
        .expect_err("a decode host with no stage must refuse");
}

#[test]
fn phase_arm_g1_composed_tokens_match_the_per_request_oracle() {
    let p = plant("pdg");
    let horizon = 2;
    let mut pr = ArmParams::new(50.0, horizon, 3, SHAPES);
    pr.opts = opts();
    let sample = run_arm_phase_split::<TernaryCpuStage, _>(&p, horizon, ps_opts(), &pr)
        .expect("phase arm run");
    assert_eq!(sample.records.len(), horizon);
    assert_eq!(sample.decode_tokens.len(), horizon);
    for (seq, toks) in &sample.decode_tokens {
        let req = &sample.emitted[*seq];
        let want = one_oracle(&p, req);
        assert_eq!(
            toks, &want,
            "phase-split stream {seq} diverged from the oracle"
        );
    }
    // The handoff disclosure lines exist per stream.
    assert_eq!(sample.handoff_walls.len(), horizon);
    assert_eq!(sample.import_walls.len(), horizon);
}

// ── the census: known answer ────────────────────────────────────────────

#[test]
fn census_by_class_known_answer() {
    let legs = SoloLegsFixture::legs();
    let mk = |seq: usize, ttft_ms: u64, tpot_ms: Option<u64>, tokens: usize| {
        riir_infer_dist::pd_driver::record(
            seq,
            Some(Duration::from_millis(ttft_ms)),
            tpot_ms.map(Duration::from_millis),
            tokens,
        )
    };
    let reqs = vec![
        MultiRequest::new(vec![0; P.prompt_len], P.max_new), // seq 0 = P
        MultiRequest::new(vec![0; D.prompt_len], D.max_new), // seq 1 = D
        MultiRequest::new(vec![0; D.prompt_len], D.max_new), // seq 2 = D
    ];
    // seq0 P: TTFT under the P pin (met) · seq1 D: both legs met ·
    // seq2 D: TPOT over the bar (miss).
    let records = vec![
        mk(0, 10, Some(1), P.max_new),
        mk(1, 100, Some(15), D.max_new),
        mk(2, 100, Some(20), D.max_new),
    ];
    let a = census_by_class(&records, &reqs, SHAPES, legs);
    assert_eq!(a.total, 3);
    assert_eq!(a.met, 2, "P met + D(met) + D(miss) = 2");
    // An unknown shape panics loud (the census cannot silently mis-class).
    let bad = vec![MultiRequest::new(vec![0; 999], 1)];
    let result = std::panic::catch_unwind(|| {
        census_by_class(&[mk(0, 1, Some(1), 1)], &bad, SHAPES, legs);
    });
    assert!(
        result.is_err(),
        "an out-of-shape request must refuse the census"
    );
}

struct SoloLegsFixture;

impl SoloLegsFixture {
    fn legs() -> riir_infer_dist::pd_driver::CellSlos {
        riir_infer_dist::pd_driver::CellSlos {
            p: Slo {
                max_ttft: Duration::from_millis(100),
                max_tpot: Duration::from_millis(1000),
            },
            d: Slo {
                max_ttft: Duration::from_millis(223),
                max_tpot: Duration::from_millis(16),
            },
        }
    }
}

// ── the PD1 line codec round-trips ──────────────────────────────────────

#[test]
fn pd1_lines_roundtrip() {
    use riir_infer_dist::pd_driver::lines::{Line, parse};
    let cases: Vec<(&str, Line)> = vec![
        (
            "PD1 request 0 P 24 3",
            Line::Request {
                seq: 0,
                class: Class::P,
                prompt_len: 24,
                max_new: 3,
            },
        ),
        (
            "PD1 request 1 D 8 8",
            Line::Request {
                seq: 1,
                class: Class::D,
                prompt_len: 8,
                max_new: 8,
            },
        ),
        (
            "PD1 head 1 1234 5678 8",
            Line::Head {
                seq: 1,
                ttft: Duration::from_micros(1234),
                tpot: Some(Duration::from_micros(5678)),
                tokens: 8,
            },
        ),
        (
            "PD1 head 2 1234 0 1",
            Line::Head {
                seq: 2,
                ttft: Duration::from_micros(1234),
                tpot: None,
                tokens: 1,
            },
        ),
        (
            "PD1 prefill 3 999 4545 65536 42 8",
            Line::Prefill {
                seq: 3,
                ttft: Duration::from_micros(999),
                handoff_wall: Duration::from_micros(4545),
                state_bytes: 65536,
                first_token: 42,
                max_new: 8,
            },
        ),
        (
            "PD1 decode 4 77 616 5,6,7",
            Line::Decode {
                seq: 4,
                import_wall: Duration::from_micros(77),
                tpot: Some(Duration::from_micros(616)),
                tokens: vec![5, 6, 7],
            },
        ),
        (
            "PD1 solo 10 20 30",
            Line::Solo {
                p_ttft: Duration::from_micros(10),
                d_ttft: Duration::from_micros(20),
                d_tpot: Duration::from_micros(30),
            },
        ),
    ];
    for (line, want) in &cases {
        let got = parse(line).expect("parse").expect("a PD1 line");
        assert_eq!(&got, want, "roundtrip: {line}");
    }
    // Non-PD1 lines skip; malformed PD1 lines refuse loud.
    assert!(parse("cargo build log line").expect("skip").is_none());
    assert!(parse("PD1 nope 1 2").is_err());
    assert!(parse("PD1 request 9 X 1 1").is_err(), "bad class refuses");
}

// ── the sweep glue: a floor fail reads 0.0 with one probed cell ─────────

#[test]
fn sweep_floor_fail_is_zero_with_one_probed_cell() {
    let legs = SoloLegsFixture::legs();
    let sample = ArmSample::plain(vec![], vec![], Duration::ZERO, "never passes");
    let (gp, cells) =
        sweep_goodput(|_rate| Ok(sample.clone()), SHAPES, legs, 1.0, 10.0, 3).expect("sweep");
    assert_eq!(gp, 0.0, "a floor that never attains reads 0.0");
    assert_eq!(
        cells.len(),
        1,
        "the floor probed ONCE (no bisection past a dead floor)"
    );
}

/// 0 vs 0 means no rate was low enough, not that the arms are equal.
#[test]
fn g4_is_no_verdict_when_neither_arm_holds_any_rate() {
    let empty = ArmSample::plain(vec![], vec![], Duration::ZERO, "");
    let solo = SoloLegs {
        p_ttft: Duration::from_secs(1),
        d_ttft: Duration::from_millis(100),
        d_tpot: Duration::from_millis(10),
    };
    let g4 = |c, d| {
        let arms = CellSamples {
            a: &empty,
            c: &empty,
            d: &empty,
        };
        let row = adjudicate(solo, arms, Some(c), Some(d), None, (P, D))
            .into_iter()
            .find(|r| r.name == "G4")
            .expect("G4 row");
        (row.pass, row.detail.starts_with("NO VERDICT"))
    };
    assert_eq!(g4(0.0, 0.0), (false, true));
    // A real tie still goes to replication; the strict win still passes.
    assert_eq!(g4(0.1, 0.1), (false, false));
    assert_eq!(g4(0.0, 0.1), (false, false));
    assert_eq!(g4(0.2, 0.1), (true, false));
}

/// One unloaded request always meets its own pins.
#[test]
fn solo_requests_meet_the_pins_they_set() {
    let solo = SoloLegs {
        p_ttft: Duration::from_secs(197),
        d_ttft: Duration::from_secs(151),
        d_tpot: Duration::from_millis(110),
    };
    let rec =
        |ttft, tokens| riir_infer_dist::pd_driver::record(0, Some(ttft), Some(solo.d_tpot), tokens);
    assert!(rec(solo.p_ttft, 8).meets(&solo.p_slo()));
    assert!(rec(solo.d_ttft, 512).meets(&solo.d_slo()));
    assert!(!rec(solo.d_ttft * 3, 512).meets(&solo.d_slo()));
}
