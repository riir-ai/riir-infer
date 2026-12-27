//! Issue 1327 — the PD phase-split harness gates (H1–H4, hermetic).
//!
//! G1: the phase-split composed stream (prefill replica's first token +
//! the decode host's continuation) is BIT-IDENTICAL to the 1-box oracle;
//! the negative control proves a FRESH (never-imported) decode stage
//! DIVERGES (the gate can fail). H1: the seeded arrival schedule is
//! deterministic, rate-scaled, and drives the REAL admission seam
//! end-to-end over loopback. H2: the SLO census and the goodput
//! bisection on known-answer fixtures. H4: the colocated wave engine is
//! per-stream bit-identical to the oracle (chunked prefill included);
//! the round-robin dispatch partitions and preserves order.

#[path = "../../../tests/common/synth_bonsai2.rs"]
mod synth;

use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use riir_infer_core::deltanet::{QwenDeltaNetTernaryWeights, WeightScope};
use riir_infer_core::multi_host::LayerRange;
use riir_infer_core::types::Config;

use riir_infer_dist::multi::{
    Admission, AdmissionSource, MultiRequest, run_head_multi_admit, run_tail_multi,
};
use riir_infer_dist::pd_cell::{
    Attainment, PhaseSplitOpts, PoissonArrivals, PrefillHandoffReport, RequestClass, Slo,
    StreamRecord, WorkloadSpec, attainment, dispatch_round_robin, join_phase_records,
    run_colocated_multi, run_phase_decode_host, run_phase_prefill, search_goodput,
};
use riir_infer_dist::runner::{HeadOptions, run_local_with};
use riir_infer_dist::stage::{ArtifactIdentity, StageCompute, TernaryCpuStage};
use riir_infer_dist::transport::{Direction, FrameKind, PeerKey, TcpTransport, Transport};

const PROMPT: [u32; 8] = [7, 13, 42, 100, 5, 11, 2, 9];
const MAX_NEW: usize = 6;

/// `name` must be unique per call site: `write_tmp` keys on pid only,
/// and the tests in this binary run concurrently (the shared-temp-path
/// class).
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

fn full_stage(
    _name: &'static str,
    config: &Config,
    w: &Arc<QwenDeltaNetTernaryWeights>,
    id: ArtifactIdentity,
) -> TernaryCpuStage {
    let n = config.n_layer as u32;
    TernaryCpuStage::new(config.clone(), w.clone(), LayerRange::full(n), id).expect("stage")
}

/// The 1-box oracle: per-position greedy (default options).
fn oracle(
    config: &Config,
    w: &Arc<QwenDeltaNetTernaryWeights>,
    id: ArtifactIdentity,
    prompt: &[u32],
    max_new: usize,
) -> Vec<u32> {
    let mut s = full_stage("pd-oracle", config, w, id);
    run_local_with(&mut s, prompt, max_new, HeadOptions::default())
}

/// One loopback phase-split run: the prefill role on the caller thread,
/// the decode host on a spawned thread (its reader thread inside).
/// Returns (prefill report, decode records).
fn phase_split_pair(
    name: &'static str,
    config: &Config,
    w: &Arc<QwenDeltaNetTernaryWeights>,
    id: ArtifactIdentity,
    seq: usize,
    max_new: usize,
    chunk_bytes: usize,
) -> (
    std::io::Result<PrefillHandoffReport>,
    std::io::Result<Vec<riir_infer_dist::pd_cell::PhaseDecodeRecord>>,
) {
    let key = [7u8; 32];
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (tc, tw) = (config.clone(), w.clone());
    let decode = thread::spawn(move || {
        let mut stages = vec![full_stage(name, &tc, &tw, id)];
        let (sock, _) = listener.accept().unwrap();
        let link = TcpTransport::new(sock, PeerKey(key), Direction::Upstream).unwrap();
        run_phase_decode_host(&mut stages, link)
    });
    let sock = TcpStream::connect(addr).unwrap();
    let mut link = TcpTransport::new(sock, PeerKey(key), Direction::Downstream).unwrap();
    let mut prefill_stage = full_stage("pd-prefill", config, w, id);
    let report = run_phase_prefill(
        &mut prefill_stage,
        &mut link,
        seq,
        &PROMPT,
        max_new,
        HeadOptions::default(),
        PhaseSplitOpts {
            handoff_chunk_bytes: chunk_bytes,
        },
    );
    link.send_frame(FrameKind::Shutdown, &[]).unwrap();
    (report, decode.join().unwrap())
}

// ── H3: G1 bit-identity + the fresh-state negative ──────────────────────

#[test]
fn phase_split_g1_bit_identity_through_the_handoff() {
    let (config, w, id) = load("pd-g1.gguf");
    let want = oracle(&config, &w, id, &PROMPT, MAX_NEW);
    let (report, decode) = phase_split_pair("pd-g1-dec", &config, &w, id, 0, MAX_NEW, 64);
    let rep = report.expect("prefill role");
    assert_eq!(rep.first_token, want[0], "first token diverged");
    assert_eq!(rep.prompt_len, PROMPT.len());
    assert!(rep.state_bytes > 0);
    assert!(rep.handoff_wall > Duration::ZERO);
    let records = decode.expect("decode host");
    assert_eq!(records.len(), 1, "one handoff, one record");
    let rec = &records[0];
    assert_eq!(rec.seq, 0);
    assert!(rec.import_wall > Duration::ZERO);
    let got = rec.generated.clone();
    assert_eq!(
        got.first().copied(),
        Some(rep.first_token),
        "the decode host echoes the handoff token first"
    );
    assert_eq!(got, want, "phase-split stream != 1-box oracle");
    // TPOT over the decode-produced tokens exists (max_new 6 → 5 instants).
    assert!(rec.tpot().is_some(), "tpot missing on a 6-token stream");
}

#[test]
fn phase_split_fresh_decode_state_diverges() {
    // The negative control: a decode stage that NEVER imports the handoff
    // (fresh state, same first token) must diverge — the G1 gate can fail.
    let (config, w, id) = load("pd-neg.gguf");
    let mut s = full_stage("pd-neg-dec", &config, &w, id);
    let oracle_logits = {
        let mut full = full_stage("pd-neg-oracle", &config, &w, id);
        let empty: [f32; 0] = [];
        for (pos, &t) in PROMPT.iter().enumerate() {
            full.step(t, pos, &empty);
        }
        full.step(PROMPT[0], PROMPT.len(), &empty).to_vec()
    };
    let fresh_logits = s.step(PROMPT[0], PROMPT.len(), &empty_logits()).to_vec();
    assert_ne!(
        oracle_logits, fresh_logits,
        "a fresh-state decode matched the imported-state continuation — \
         the negative control cannot fail"
    );
}

fn empty_logits() -> [f32; 0] {
    []
}

// ── H4: colocated wave engine + dispatch ────────────────────────────────

#[test]
fn colocated_multi_is_per_stream_bit_identical_to_the_oracle() {
    let (config, w, id) = load("pd-coloc.gguf");
    let reqs = vec![
        MultiRequest::new(PROMPT.to_vec(), MAX_NEW),
        MultiRequest::new(vec![3, 1, 4, 1, 5], 4),
        MultiRequest::new(vec![9, 8, 7], 2),
    ];
    // Chunked prefill (the batched path), interleaved with decode feeds.
    let opts = HeadOptions {
        prefill_chunk: 4,
        min_batched: 2,
        ..HeadOptions::default()
    };
    let mut stages: Vec<TernaryCpuStage> = (0..reqs.len())
        .map(|_| full_stage("pd-coloc-dec", &config, &w, id))
        .collect();
    // distinct names per stage would trip the tmp-key law — stages share
    // the SAME loaded weights (Arc), no tmp writes below, so one name is
    // fine; the name above is only the stage's identity tag.
    let mut refs: Vec<&mut TernaryCpuStage> = stages.iter_mut().collect();
    let records = run_colocated_multi(&mut refs, &reqs, opts).expect("colocated run");
    assert_eq!(records.len(), 3);
    for (i, rec) in records.iter().enumerate() {
        let want = oracle(&config, &w, id, &reqs[i].prompt, reqs[i].max_new);
        assert_eq!(
            rec.generated, want,
            "stream {i} diverged under interleaving"
        );
    }
    // The 6-token stream carries 5 decode instants → a TPOT read.
    assert!(records[0].tpot().is_some());
}

#[test]
fn dispatch_round_robin_partitions_and_preserves_order() {
    let items: Vec<usize> = (0..5).collect();
    let parts = dispatch_round_robin(&items, 2);
    assert_eq!(parts[0], vec![&0, &2, &4]);
    assert_eq!(parts[1], vec![&1, &3]);
    let one = dispatch_round_robin(&items, 1);
    assert_eq!(one[0].len(), 5);
}

// ── H1: the seeded arrival driver ───────────────────────────────────────

#[test]
fn arrival_schedule_is_deterministic_and_rate_scaled() {
    let a = PoissonArrivals::schedule(42, 2.0, 16);
    let b = PoissonArrivals::schedule(42, 2.0, 16);
    assert_eq!(a, b, "same seed must replay the same schedule");
    let fast = PoissonArrivals::schedule(42, 4.0, 8);
    for (f, s) in fast.iter().zip(a.iter()) {
        let rel = (f - s / 2.0).abs() / s.max(1e-12);
        assert!(rel < 1e-9, "rate doubling must halve deltas (rel {rel})");
    }
    let other = PoissonArrivals::schedule(43, 2.0, 16);
    assert_ne!(a, other, "different seeds must diverge");
}

/// A tiny scripted admission for the engine-level integration.

#[test]
fn arrivals_drive_the_wire_admission_seam_end_to_end() {
    // The H1 integration: PoissonArrivals through run_head_multi_admit
    // over loopback — 4 mixed-class joins, per-stream token identity.
    let (config, w, id) = load("pd-arrive.gguf");
    let classes = vec![RequestClass::new(8, 3, 1), RequestClass::new(5, 2, 1)];
    let workload = WorkloadSpec::new(classes, 0xFEED, 256);
    let mut arrivals = PoissonArrivals::new(7, 500.0, workload, 4, Duration::from_millis(5));
    let key = [9u8; 32];
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (tc, tw) = (config.clone(), w.clone());
    let n = config.n_layer as u32;
    let k = n / 2;
    // The admission seam grows the pool through the factory on every
    // Join (PoolTable::admit appends a built stage). Build real
    // head-range stages; weights are Arc-shared, no artifact re-read.
    let (fc, fw, fid) = (config.clone(), w.clone(), id);
    let mut factory = move |_seq: usize| -> std::io::Result<TernaryCpuStage> {
        TernaryCpuStage::new(fc.clone(), fw.clone(), LayerRange::new(0, k), fid)
            .map_err(std::io::Error::other)
    };
    let tail = thread::spawn(move || {
        let mut stages: Vec<TernaryCpuStage> = (0..4)
            .map(|_| {
                TernaryCpuStage::new(tc.clone(), tw.clone(), LayerRange::new(n / 2, n), id).unwrap()
            })
            .collect();
        let (sock, _) = listener.accept().unwrap();
        let mut link = TcpTransport::new(sock, PeerKey(key), Direction::Upstream).unwrap();
        let mut refs: Vec<&mut dyn StageCompute> = stages
            .iter_mut()
            .map(|s| s as &mut dyn StageCompute)
            .collect();
        run_tail_multi(&mut refs, &mut link, |_, _, _| {})
    });
    let sock = TcpStream::connect(addr).unwrap();
    let mut link = TcpTransport::new(sock, PeerKey(key), Direction::Downstream).unwrap();
    // One prebuilt slot satisfies the non-empty door; joins 0..3 land on
    // the factory's builds (pool 1 → 5).
    let mut pool: Vec<TernaryCpuStage> =
        vec![TernaryCpuStage::new(config.clone(), w.clone(), LayerRange::new(0, k), id).unwrap()];
    let reports = run_head_multi_admit(
        &mut pool,
        &mut link,
        &[],
        &mut arrivals,
        &mut factory,
        HeadOptions::default(),
    )
    .expect("head run");
    tail.join().unwrap().expect("tail run");
    assert_eq!(reports.len(), 4, "horizon 4 → four streams");
    assert_eq!(arrivals.arrival_offsets.len(), 4);
    // Per-stream identity: each report's tokens must equal the oracle run
    // of the request the driver emitted for that slot.
    for (k, rep) in reports.iter().enumerate() {
        let req = &arrivals.emitted_requests[k];
        assert_eq!(
            rep.generated.len(),
            req.max_new,
            "stream {k} produced its max_new"
        );
        let want = oracle(&config, &w, id, &req.prompt, req.max_new);
        assert_eq!(
            rep.generated, want,
            "stream {k} diverged under arrival-driven interleaving"
        );
    }
}

// ── H2: SLO census + the goodput sweep ──────────────────────────────────

#[test]
fn slo_census_counts_both_legs_and_degenerates_honestly() {
    let slo = Slo {
        max_ttft: Duration::from_millis(100),
        max_tpot: Duration::from_millis(10),
    };
    let records = vec![
        StreamRecord {
            seq: 0,
            ttft: Some(Duration::from_millis(50)),
            tpot: Some(Duration::from_millis(5)),
            tokens: 6,
            ..Default::default()
        },
        StreamRecord {
            seq: 1,
            ttft: Some(Duration::from_millis(50)),
            tpot: Some(Duration::from_millis(50)),
            tokens: 6,
            ..Default::default()
        },
        StreamRecord {
            seq: 2,
            ttft: Some(Duration::from_millis(500)),
            tpot: Some(Duration::from_millis(5)),
            tokens: 6,
            ..Default::default()
        },
        StreamRecord {
            seq: 3,
            ttft: Some(Duration::from_millis(50)),
            tpot: None,
            tokens: 6,
            ..Default::default()
        },
        StreamRecord {
            seq: 4,
            ttft: Some(Duration::from_millis(50)),
            tpot: None,
            tokens: 1,
            ..Default::default()
        },
    ];
    let a = attainment(&records, &slo);
    assert_eq!(a.total, 5);
    assert_eq!(
        a.met, 2,
        "tpot-miss, ttft-miss, unmeasured-miss miss; ok + single-token pass"
    );
    assert!((a.ratio() - 0.4).abs() < 1e-12);
    assert!(!a.meets(0.9));
    assert!(
        attainment(&[], &slo).ratio() == 0.0,
        "empty census never vacuous-passes"
    );
}

#[test]
fn join_phase_records_takes_ttft_from_prefill_and_tpot_from_decode() {
    let prefill = vec![riir_infer_dist::pd_cell::PrefillHandoffReport {
        seq: 3,
        first_token: 1,
        prompt_len: 8,
        max_new: 5,
        ttft: Duration::from_millis(12),
        handoff_wall: Duration::from_micros(700),
        state_bytes: 4096,
    }];
    let decode = vec![riir_infer_dist::pd_cell::PhaseDecodeRecord {
        seq: 3,
        generated: vec![1, 2, 3, 4, 5],
        decode_instants: vec![],
        import_wall: Duration::from_micros(250),
    }];
    let joined = join_phase_records(&prefill, &decode);
    assert_eq!(joined.len(), 1);
    assert_eq!(joined[0].seq, 3);
    assert_eq!(joined[0].tokens, 5);
    assert!(joined[0].tpot.is_none(), "no instants → no fabricated TPOT");
}

#[test]
fn goodput_search_bisects_a_monotone_synthetic() {
    let mut calls = 0usize;
    let (best, cells) = search_goodput(
        |rate| {
            calls += 1;
            let met = if rate < 4.0 { 10 } else { 4 };
            Ok(Attainment { total: 10, met })
        },
        1.0,
        10.0,
        8,
        0.9,
    )
    .expect("sweep");
    assert!(
        (3.5..4.05).contains(&best),
        "best {best} must bracket the knee at 4"
    );
    assert_eq!(cells.first().unwrap().rate, 1.0, "the floor probe is first");
    assert!(calls >= 9, "floor + 8 rounds; got {calls}");
    // The floor itself failing = no passing rate → 0.0.
    let (none, cells0) = search_goodput(
        |rate| {
            Ok(Attainment {
                total: 10,
                met: if rate < 0.5 { 10 } else { 4 },
            })
        },
        1.0,
        10.0,
        3,
        0.9,
    )
    .unwrap();
    assert_eq!(none, 0.0);
    assert_eq!(cells0.len(), 1, "a failed floor probes once and stops");
    assert!(
        search_goodput(|_| Ok(Attainment::default()), 0.0, 10.0, 3, 0.9).is_err(),
        "lo <= 0 refuses"
    );
}

#[test]
fn splitmix64_is_uniform_enough_for_the_harness() {
    let mut r = riir_infer_dist::pd_cell::SplitMix64::new(1);
    let mut ones = 0u32;
    for _ in 0..10_000 {
        if r.next_f64() < 0.5 {
            ones += 1;
        }
    }
    let drift = (ones as f64 - 5_000.0).abs();
    assert!(
        drift < 400.0,
        "bit drift {drift} too wide for a harness RNG"
    );
    // next_range stays inside its bound.
    let mut r = riir_infer_dist::pd_cell::SplitMix64::new(2);
    for _ in 0..1_000 {
        let v = r.next_range(3, 9);
        assert!((3..=9).contains(&v));
    }
}

/// The SLO sees what the caller waits for: the queue before the first token,
/// and the handoff spread over the tokens after it.
#[test]
fn attainment_counts_the_queue_and_the_handoff() {
    let slo = Slo {
        max_ttft: Duration::from_millis(100),
        max_tpot: Duration::from_millis(10),
    };
    let rec = |queue_ms, handoff_ms| StreamRecord {
        ttft: Some(Duration::from_millis(50)),
        tpot: Some(Duration::from_millis(8)),
        tokens: 11,
        queue: Duration::from_millis(queue_ms),
        handoff: Duration::from_millis(handoff_ms),
        ..Default::default()
    };
    assert!(rec(50, 20).meets(&slo), "both exactly at the bar");
    assert!(!rec(51, 0).meets(&slo), "queue wait pushes TTFT over");
    assert!(!rec(0, 21).meets(&slo), "handoff pushes TPOT over");
}

/// Requests that fall due while the engine is busy report how late they were
/// picked up; building the engine before the first poll costs them nothing.
#[test]
fn arrivals_report_queue_waits_from_the_first_poll() {
    let spec = WorkloadSpec::new(vec![RequestClass::new(4, 2, 1)], 1, 256);
    let mut arr = PoissonArrivals::new(7, 1e6, spec, 2, Duration::ZERO);
    std::thread::sleep(Duration::from_millis(60)); // the engine's build
    let mut joins = 0;
    while joins < 2 {
        match arr.poll().unwrap() {
            Admission::Join(_) if joins == 0 => {
                joins += 1;
                std::thread::sleep(Duration::from_millis(30)); // request 0's service
            }
            Admission::Join(_) => joins += 1,
            _ => {}
        }
    }
    assert!(arr.queue_waits[0] < Duration::from_millis(30));
    assert!(arr.queue_waits[1] >= Duration::from_millis(25));
}

/// Two replicas with one seed split exactly the requests, in time and content,
/// that a single host would have received.
#[test]
fn shares_partition_the_system_trace() {
    let run = |index: usize, of: usize| {
        let spec = WorkloadSpec::new(
            vec![RequestClass::new(4, 2, 1), RequestClass::new(8, 3, 1)],
            5,
            64,
        );
        let mut arr =
            PoissonArrivals::new(77, 2000.0, spec, 9, Duration::ZERO).with_share(index, of);
        loop {
            if let Admission::Close = arr.poll().unwrap() {
                break;
            }
        }
        let reqs: Vec<_> = arr
            .emitted_requests
            .iter()
            .map(|r| (r.prompt.clone(), r.max_new))
            .collect();
        arr.arrival_offsets
            .iter()
            .map(|o| o.to_bits())
            .zip(reqs)
            .collect::<Vec<_>>()
    };
    let (whole, a, b) = (run(0, 1), run(0, 2), run(1, 2));
    assert_eq!((whole.len(), a.len(), b.len()), (9, 5, 4));
    for (k, want) in whole.iter().enumerate() {
        assert_eq!(want, if k % 2 == 0 { &a[k / 2] } else { &b[k / 2] });
    }
}
