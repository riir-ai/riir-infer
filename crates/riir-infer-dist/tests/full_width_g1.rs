//! Plan 641 (riir-infer issue 1263 T1) — the full-width dist prefill body's
//! runner-seam gates over the CPU synth pair (the `two_stage_g1` harness).
//!
//! 1. **Block-posture bit-identity**: the head block driver + the tail
//!    accumulation store produce the SAME token stream and tail logits as
//!    the incumbent chunked loop — at every split, at exact and ragged
//!    block widths, and at the arm-A whole-prompt shape. The design
//!    premise (a block call at any width is bit-identical to the same rows
//!    through the incumbent per-frame calls), pinned at the runner level.
//! 2. **The admission refusals**: a block width below the wire frame
//!    width / off the wire-grid alignment, the budget refusal arithmetic
//!    (the pure matcher), and the promote-only env matchers.
//! 3. **The multi-stream typed refusal** (plan 641 §4).
//!
//! ```sh
//! CARGO_TARGET_DIR=/tmp/i1263 cargo test -p riir-infer-dist \
//!   --features dist_full_width --test full_width_g1
//! ```

#![cfg(feature = "dist_full_width")]

#[path = "../../../tests/common/synth_bonsai2.rs"]
mod synth;

use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::thread;

use riir_infer_core::deltanet::{QwenDeltaNetTernaryWeights, WeightScope};
use riir_infer_core::multi_host::{
    LayerRange, env_arms_full_width, env_arms_session_release, full_width_block_from_env_value,
};
use riir_infer_core::types::Config;
use riir_infer_dist::argmax_first;
use riir_infer_dist::multi::{MultiRequest, run_head_multi};
use riir_infer_dist::runner::{HeadOptions, TailBlock, run_head_with, run_tail_block};
use riir_infer_dist::stage::{ArtifactIdentity, StageCompute, TernaryCpuStage};
use riir_infer_dist::transport::{Direction, PeerKey, TcpTransport, Transport};

/// 37 tokens: ragged at wire 8 (final chunk 5) and at block 16 (final
/// block 5), a whole-prompt arm-A shape, and misaligned block widths
/// (12 % 8 != 0) to refuse. VOCAB is 256, so every id is legal.
const PROMPT_LEN: usize = 37;
const MAX_NEW: usize = 4;
const KEY: [u8; 32] = [11u8; 32];

fn prompt() -> Vec<u32> {
    (0..PROMPT_LEN)
        .map(|i| ((i * 7 + 3) % 256) as u32)
        .collect()
}

/// `name` must be unique per call site: `write_tmp` keys on pid only, and
/// the tests in this binary run concurrently (the shared-temp-path class).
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

/// 1-box reference: per-position tokens + every position's logits.
fn reference(
    config: &Config,
    w: &Arc<QwenDeltaNetTernaryWeights>,
    id: ArtifactIdentity,
    prompt: &[u32],
) -> (Vec<u32>, Vec<Vec<f32>>) {
    let n = config.n_layer as u32;
    let mut s = TernaryCpuStage::new(config.clone(), w.clone(), LayerRange::full(n), id).unwrap();
    let empty: [f32; 0] = [];
    let mut logits = Vec::new();
    let mut next = 0;
    for (pos, &t) in prompt.iter().enumerate() {
        let l = s.step(t, pos, &empty).to_vec();
        next = argmax_first(&l);
        logits.push(l);
    }
    let mut toks = vec![next];
    for i in 1..MAX_NEW {
        let l = s.step(next, prompt.len() + i - 1, &empty).to_vec();
        next = argmax_first(&l);
        logits.push(l);
        toks.push(next);
    }
    (toks, logits)
}

struct PairOutcome {
    head: std::io::Result<Vec<u32>>,
    tail: std::io::Result<(usize, Vec<Vec<f32>>)>,
}

#[allow(clippy::too_many_arguments)]
fn run_pair_split(
    config: &Config,
    w: &Arc<QwenDeltaNetTernaryWeights>,
    k: u32,
    id: ArtifactIdentity,
    opts: HeadOptions,
    tail_block: TailBlock,
) -> PairOutcome {
    let n = config.n_layer as u32;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let tc = config.clone();
    let tw = w.clone();
    let tail = thread::spawn(move || {
        let mut stage = TernaryCpuStage::new(tc, tw, LayerRange::new(k, n), id).unwrap();
        let (sock, _) = listener.accept().unwrap();
        let mut link = TcpTransport::new(sock, PeerKey(KEY), Direction::Upstream).unwrap();
        let mut seen = Vec::new();
        run_tail_block(
            &mut stage,
            &mut link,
            |_, l| seen.push(l.to_vec()),
            tail_block,
        )
        .map(|s| (s, seen))
    });
    let mut stage =
        TernaryCpuStage::new(config.clone(), w.clone(), LayerRange::new(0, k), id).unwrap();
    let sock = TcpStream::connect(addr).unwrap();
    let mut link = TcpTransport::new(sock, PeerKey(KEY), Direction::Downstream).unwrap();
    let head = run_head_with(&mut stage, &mut link, &prompt(), MAX_NEW, opts).map(|r| r.generated);
    drop(link); // a refusing head must not leave the tail blocked on read
    PairOutcome {
        head,
        tail: tail.join().unwrap(),
    }
}

/// The tail logits a chunked run reports: the last prompt position, then
/// every decode step (chunked non-reply frames carry no logits capture).
fn want_tail(want_logits: &[Vec<f32>]) -> &[Vec<f32>] {
    &want_logits[PROMPT_LEN - 1..]
}

fn assert_tail_identical(tag: &str, logits: &[Vec<f32>], want: &[Vec<f32>]) {
    assert_eq!(logits.len(), want.len(), "{tag}: tail capture count");
    for (p, (a, b)) in logits.iter().zip(want).enumerate() {
        assert!(
            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "{tag}: tail logits #{p} not bit-identical"
        );
    }
}

/// The block posture (head block driver + tail accumulation store) must be
/// bit-identical to the per-position reference at every split, at exact and
/// ragged block widths, and at arm A's whole-prompt shape.
#[test]
fn full_width_block_posture_is_bit_identical_every_split() {
    let (config, w, id) = load("riir_dist_fw_g1");
    let want_prompt = prompt();
    let (want_toks, want_logits) = reference(&config, &w, id, &want_prompt);
    let want = want_tail(&want_logits);
    let n = config.n_layer as u32;
    // (wire_chunk, block width): ragged block tail at 16 over 37, arm A
    // (whole prompt), an exact frame-per-block posture — the wire width
    // 16 EVENS to 13 for a 37-token prompt (`prefill_width`'s no-ragged-
    // tail law), so the block width must ride the EVENED grid (26 = 2×13),
    // and a width over the prompt (clamps to arm A).
    let cases = [(8usize, 16usize), (8, PROMPT_LEN), (16, 26), (8, 64)];
    for (wire, w_c) in cases {
        let opts = HeadOptions {
            prefill_chunk: wire,
            min_batched: 0,
            full_width_block: Some(w_c),
            ..HeadOptions::default()
        };
        for k in 1..n {
            let tag = format!("wire {wire} block {w_c} split@{k}");
            let out = run_pair_split(&config, &w, k, id, opts, TailBlock::Explicit(w_c));
            let toks = out.head.expect(&tag);
            let (steps, logits) = out.tail.expect(&tag);
            assert_eq!(toks, want_toks, "{tag}: token stream diverged");
            assert_eq!(steps, PROMPT_LEN + MAX_NEW - 1, "{tag}: step count");
            assert_tail_identical(&tag, &logits, want);
        }
    }
}

/// The TAIL at a DIFFERENT width than the head (asymmetric arming — the
/// law the 2-box cells rely on: each box arms its own compute posture)
/// must stay bit-identical: width-identity, not shared configuration.
#[test]
fn tail_at_a_different_block_width_stays_bit_identical() {
    let (config, w, id) = load("riir_dist_fw_asym");
    let want_prompt = prompt();
    let (want_toks, want_logits) = reference(&config, &w, id, &want_prompt);
    let want = want_tail(&want_logits);
    let opts = HeadOptions {
        prefill_chunk: 8,
        min_batched: 0,
        full_width_block: Some(16),
        ..HeadOptions::default()
    };
    for (head_wc, tail_wc) in [(16usize, 8usize), (16, 37), (16, 5)] {
        let tag = format!("head {head_wc} tail {tail_wc}");
        let out = run_pair_split(&config, &w, 2, id, opts, TailBlock::Explicit(tail_wc));
        let toks = out.head.expect(&tag);
        let (_, logits) = out.tail.expect(&tag);
        assert_eq!(toks, want_toks, "{tag}: stream diverged");
        assert_tail_identical(&tag, &logits, want);
    }
}

/// The head admission refusals: an off-grid block width (would cut a frame
/// at a block boundary), and one below the wire frame width — both refuse
/// BEFORE `Begin` (the tail thread must see a clean disconnect, never a
/// mid-stream shape error).
#[test]
fn head_admission_refuses_off_grid_and_sub_frame_widths() {
    let (config, w, id) = load("riir_dist_fw_admission");
    let n = config.n_layer as u32;
    // (wire, w_c): 12 % 8 != 0 and != prompt_len; 4 < 8; 0 is not a width.
    for (wire, w_c) in [(8usize, 12usize), (8, 4), (8, 0)] {
        let opts = HeadOptions {
            prefill_chunk: wire,
            min_batched: 0,
            full_width_block: Some(w_c),
            ..HeadOptions::default()
        };
        let mut stage =
            TernaryCpuStage::new(config.clone(), w.clone(), LayerRange::full(n), id).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        // The peer side only parks the socket; the head must refuse before
        // any frame, so the peer reads EOF and exits.
        let peer = thread::spawn(move || {
            let (sock, _) = listener.accept().unwrap();
            let mut link = TcpTransport::new(sock, PeerKey(KEY), Direction::Upstream).unwrap();
            let mut sink = Vec::new();
            let _ = link.recv_frame_into(&mut sink);
        });
        let sock = TcpStream::connect(addr).unwrap();
        let mut link = TcpTransport::new(sock, PeerKey(KEY), Direction::Downstream).unwrap();
        let err = run_head_with(&mut stage, &mut link, &prompt(), 1, opts)
            .expect_err("off-grid width must refuse");
        let msg = err.to_string();
        assert!(
            msg.contains("multiple of the wire frame width") || msg.contains("whole prompt"),
            "wire {wire} w_c {w_c}: unexpected refusal: {msg}"
        );
        drop(link);
        let _ = peer.join();
    }
}

/// The budget-refusal matcher (the ONE formula home in riir-infer-gpu):
/// above-budget names every number, at/under is silent, and an overflowing
/// product refuses too (an overflow IS an over-budget quantity).
#[test]
fn budget_refusal_matcher_arithmetic() {
    let r = riir_infer_gpu::dist_full_width_budget_refusal;
    // 32768 × 5120 × 4 = 671 MB: inside the default 1 GiB, above 512 MiB.
    assert!(r(32768, 5120, 1 << 30).is_none());
    let msg = r(32768, 5120, 512 << 20).expect("over budget must refuse");
    assert!(msg.contains("671088640"), "{msg}");
    assert!(msg.contains("536870912"), "{msg}");
    assert!(msg.contains("RIIR_DIST_FULL_WIDTH_BUDGET"), "{msg}");
    // At the budget exactly: not a refusal (the ceiling is inclusive).
    assert!(r(4, 4, 64).is_none());
    // Overflow: refuse, never a silent pass.
    assert!(r(usize::MAX, 5120, usize::MAX).is_some());
}

/// The promote-only env matchers (the ONE homes in
/// `riir_infer_core::multi_host`): the arm reads exact `1`/`true`/`on`
/// only; the block width reads a positive integer only.
#[test]
fn promote_only_env_matchers() {
    for v in ["1", "true", "on", " on "] {
        assert!(
            env_arms_full_width(Some(v)),
            "{v} must arm (trimmed literal)"
        );
    }
    for v in [None, Some("0"), Some(""), Some("yes"), Some("TRUE")] {
        assert!(
            !env_arms_full_width(v),
            "{v:?} must NOT arm (promote-only: exact literals only)"
        );
    }
    // i1335 — the session-release matcher: the same promote-only literals,
    // the same ONE-home law (read by the dist stage seam's reset_state).
    for v in ["1", "true", "on", " on "] {
        assert!(
            env_arms_session_release(Some(v)),
            "{v} must arm the session-release census + pool release (trimmed literal)"
        );
    }
    for v in [None, Some("0"), Some(""), Some("yes"), Some("TRUE")] {
        assert!(
            !env_arms_session_release(v),
            "{v:?} must NOT arm the session release (promote-only: exact literals only)"
        );
    }
    assert_eq!(full_width_block_from_env_value(None), None);
    assert_eq!(full_width_block_from_env_value(Some("0")), None);
    assert_eq!(full_width_block_from_env_value(Some("8192")), Some(8192));
    assert_eq!(
        full_width_block_from_env_value(Some(" 16384 ")),
        Some(16384)
    );
    assert_eq!(full_width_block_from_env_value(Some("-4")), None);
    assert_eq!(full_width_block_from_env_value(Some("x")), None);
}

/// The multi-stream lane declines the posture TYPED (plan 641 §4) — before
/// any wire traffic.
#[test]
fn multi_stream_lane_declines_the_posture() {
    let (config, w, id) = load("riir_dist_fw_multi");
    let n = config.n_layer as u32;
    let mut s0 =
        TernaryCpuStage::new(config.clone(), w.clone(), LayerRange::new(0, 1), id).unwrap();
    let mut s1 =
        TernaryCpuStage::new(config.clone(), w.clone(), LayerRange::new(1, n), id).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let peer = thread::spawn(move || {
        let (sock, _) = listener.accept().unwrap();
        let mut link = TcpTransport::new(sock, PeerKey(KEY), Direction::Upstream).unwrap();
        let mut sink = Vec::new();
        let _ = link.recv_frame_into(&mut sink);
    });
    let sock = TcpStream::connect(addr).unwrap();
    let mut link = TcpTransport::new(sock, PeerKey(KEY), Direction::Downstream).unwrap();
    let reqs = vec![
        MultiRequest::new(vec![1, 2, 3], 2),
        MultiRequest::new(vec![4, 5], 2),
    ];
    let opts = HeadOptions {
        prefill_chunk: 8,
        min_batched: 0,
        full_width_block: Some(8),
        ..HeadOptions::default()
    };
    let mut stages: [&mut dyn StageCompute; 2] = [&mut s0, &mut s1];
    let err = run_head_multi(&mut stages, &mut link, &reqs, opts)
        .expect_err("multi-stream must decline the posture");
    assert!(
        err.to_string().contains("single-stream"),
        "unexpected refusal: {err}"
    );
    drop(link);
    let _ = peer.join();
}
