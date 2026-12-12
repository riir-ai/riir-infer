//! Issue 1266 T3 — the honest warm-up leg's correctness gate.
//!
//! The measurement cells run a warm-up prefill session before the measured
//! one (symmetric with the vehicle's warm-pass posture) over the SAME stage
//! processes. Two invariants make that honest rather than a wall read over
//! dirty state:
//!
//! 1. **Reset identity (per stage):** a session → `reset_state()` → session
//!    again produces the byte-identical stream a FRESH stage produces. The
//!    warm-up's numerics never leak into the measured pass.
//! 2. **Session identity (wire-level, real loopback TCP):** a head that
//!    serves a warm-up session then the measured session over the same tail
//!    process (the `--serve-sessions 2` posture) yields the measured stream
//!    the fresh 1-box oracle yields.
//!
//! Flags default 0/1 — the incumbent cold single pass — so the default
//! builds are untouched (G3 by construction); this gate arms the postures
//! explicitly.

#[path = "../../../tests/common/synth_bonsai2.rs"]
mod synth;

use std::net::TcpStream;
use std::sync::Arc;
use std::thread;

use riir_infer_core::deltanet::{QwenDeltaNetTernaryWeights, WeightScope};
use riir_infer_core::multi_host::LayerRange;
use riir_infer_core::types::Config;
use riir_infer_dist::runner::{HeadOptions, run_head_with, run_local, run_tail};
use riir_infer_dist::stage::{ArtifactIdentity, StageCompute, TernaryCpuStage};
use riir_infer_dist::transport::{Direction, PeerKey, TcpTransport};

const PROMPT: [u32; 5] = [7, 13, 42, 100, 5];
const MAX_NEW: usize = 6;

/// Write the synth fixture and return (config, weights, identity, path).
/// `name` must be unique per call site: `write_tmp` keys on pid only, and
/// the tests in this binary run concurrently (the shared-temp-path class).
fn load(
    name: &str,
) -> (
    Config,
    Arc<QwenDeltaNetTernaryWeights>,
    ArtifactIdentity,
    std::path::PathBuf,
) {
    let bytes = synth::build_gguf(
        &synth::synth_metadata(false),
        &synth::synth_tensors_bonsai2(),
    );
    let path = synth::write_tmp(name, &bytes);
    let (c, w) = riir_infer_core::gguf_loader::load_qwen_deltanet_ternary_weights_gguf_scoped(
        &path,
        |cfg| WeightScope::full(cfg.n_layer),
    )
    .expect("load synth");
    let id = ArtifactIdentity::of_gguf(&path).expect("identity");
    (c, Arc::new(w), id, path)
}

/// The fresh-stage oracle stream.
fn fresh_stream(
    config: &Config,
    w: &Arc<QwenDeltaNetTernaryWeights>,
    id: ArtifactIdentity,
) -> Vec<u32> {
    let n = config.n_layer as u32;
    let mut s = TernaryCpuStage::new(config.clone(), w.clone(), LayerRange::full(n), id).unwrap();
    run_local(&mut s, &PROMPT, MAX_NEW)
}

/// Invariant 1: warm session → reset → measured session == fresh stage.
#[test]
fn reset_state_restores_fresh_sequence_numerics() {
    let (config, w, id, path) = load("i1266_warmup_reset");
    let _ = std::fs::remove_file(&path);
    let want = fresh_stream(&config, &w, id);
    let n = config.n_layer as u32;
    let mut s = TernaryCpuStage::new(
        config.clone(),
        w.clone(),
        LayerRange::full(n),
        want_id("i1266_warmup_reset_b"),
    )
    .unwrap();
    // Warm session: a full prefill + decode over dirty-able state.
    let warm = run_local(&mut s, &PROMPT, MAX_NEW);
    assert!(!warm.is_empty(), "warm session produced no tokens");
    // The reset under gate: state back to fresh.
    StageCompute::reset_state(&mut s);
    let measured = run_local(&mut s, &PROMPT, MAX_NEW);
    assert_eq!(
        measured, want,
        "reset did not restore fresh-sequence numerics"
    );
    // And a SECOND reset round is just as clean (the reset is not
    // once-only — the cells may run more than two sessions).
    StageCompute::reset_state(&mut s);
    let again = run_local(&mut s, &PROMPT, MAX_NEW);
    assert_eq!(again, want, "second reset round drifted");
}

/// The artifact identity binds the GGUF bytes; the synth fixture rebuild is
/// deterministic (same seed → same bytes → same identity), so a second
/// `load` of the same fixture yields the SAME identity.
fn want_id(name: &str) -> ArtifactIdentity {
    let bytes = synth::build_gguf(
        &synth::synth_metadata(false),
        &synth::synth_tensors_bonsai2(),
    );
    let path = synth::write_tmp(name, &bytes);
    let id = ArtifactIdentity::of_gguf(&path).expect("identity");
    let _ = std::fs::remove_file(&path);
    id
}

/// Invariant 2: the two-session loopback — the tail serves BOTH sessions
/// (reset between), the head runs warm-up then measured; the MEASURED
/// stream must equal the fresh 1-box oracle. This is the `--warmup-rounds
/// 1 --serve-sessions 2` posture the dist harness cells arm, minus the bin
/// (the runner level, real TCP).
#[test]
fn two_session_loopback_measured_matches_fresh() {
    let (config, w, id, path) = load("i1266_warmup_sessions");
    let _ = std::fs::remove_file(&path);
    let want = fresh_stream(&config, &w, id);
    let n = config.n_layer as u32;
    let split = n / 2;

    let key = PeerKey::from_hex("00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff")
        .expect("key");
    let tail_key = key.clone();
    let warm_key = key.clone();
    let measured_key = key.clone();

    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().unwrap();

    // Tail thread: serves TWO sessions with a reset between (the bin's
    // --serve-sessions 2 posture at the runner level).
    let tail_w = w.clone();
    let tail_config = config.clone();
    let tail_id = want_id("i1266_warmup_tail");
    let tail_handle = thread::spawn(move || {
        let mut tail_stage =
            TernaryCpuStage::new(tail_config, tail_w, LayerRange::new(split, n), tail_id)
                .expect("tail stage");
        for session in 0..2usize {
            if session > 0 {
                StageCompute::reset_state(&mut tail_stage);
            }
            let (sock, _) = listener.accept().expect("accept");
            let mut link =
                TcpTransport::new(sock, tail_key.clone(), Direction::Upstream).expect("tail link");
            run_tail(&mut tail_stage, &mut link, |_, _| {}).expect("tail serve");
        }
    });

    // Head: warm-up session (discarded) then the measured session, over
    // the same head stage with a reset between (the bin's --warmup-rounds
    // 1 posture at the runner level).
    let head_id = want_id("i1266_warmup_head");
    let mut head_stage = TernaryCpuStage::new(
        config.clone(),
        w.clone(),
        LayerRange::new(0, split),
        head_id,
    )
    .expect("head stage");
    let opts = || HeadOptions::default();
    let dial = move || TcpStream::connect(addr).expect("dial");

    // Warm-up session.
    {
        let mut link =
            TcpTransport::new(dial(), warm_key, Direction::Downstream).expect("warm link");
        let wr = run_head_with(&mut head_stage, &mut link, &PROMPT, MAX_NEW, opts())
            .expect("warm session");
        assert!(!wr.generated.is_empty(), "warm session produced no tokens");
    }
    StageCompute::reset_state(&mut head_stage);

    // Measured session.
    let measured = {
        let mut link =
            TcpTransport::new(dial(), measured_key, Direction::Downstream).expect("measured link");
        let r = run_head_with(&mut head_stage, &mut link, &PROMPT, MAX_NEW, opts())
            .expect("measured session");
        r.generated
    };

    tail_handle.join().expect("tail thread");
    assert_eq!(
        measured, want,
        "measured session drifted from the fresh oracle"
    );
}
