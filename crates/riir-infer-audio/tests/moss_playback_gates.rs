//! The T5 playback gates (issue 1392): the text front-end against the pinned
//! G1c fixture oracle, and the AVAudioEngine playback path end to end.
//! Real-model/audio cells are `#[ignore]`d, executed explicitly:
//!
//! ```text
//! RIIR_MOSS_1392_ROOT=.raw/moss-1392 RIIR_MOSS_1392_FIXTURES=.raw/moss-1392-fixtures-g1c \
//!   cargo test -p riir-infer-audio --features tts-ane \
//!   --test moss_playback_gates -- --ignored --nocapture
//! ```
//!
//! Skip law: without the packages/fixtures the real cells print SKIP LOUD
//! naming the remedy — a deferral, never a green.

#![cfg(all(feature = "tts-ane", target_os = "macos"))]

use riir_infer_ane::ComputeUnits;
use riir_infer_audio::tts::moss_prompt::{MossPrompt, PROMPT_MAX_ROWS, PROMPT_ROWS};
use riir_infer_audio::tts::moss_speaker::MossBackend;
use riir_infer_audio::tts::moss_synth::MossSynth;
use riir_infer_audio::tts::{SpeakOpts, Speaker};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn seat_or_skip(tag: &str) -> Option<(PathBuf, Option<PathBuf>)> {
    let Ok(root) = std::env::var("RIIR_MOSS_1392_ROOT") else {
        println!(
            "SKIP LOUD [{tag}]: set RIIR_MOSS_1392_ROOT (the pinned packages + config + \
             tokenizer + voices) — restore them per issue 1392 (a deferral, never a green)"
        );
        return None;
    };
    let fixtures = std::env::var("RIIR_MOSS_1392_FIXTURES")
        .ok()
        .map(PathBuf::from);
    Some((root.into(), fixtures))
}

/// Fixture row format (the pinned generator): u32-LE valid, then 256 × 17
/// little-endian i32 cells (68 bytes per row).
fn read_fixture(path: &Path) -> Result<(usize, Vec<i32>), Box<dyn std::error::Error>> {
    let data = std::fs::read(path)?;
    let valid = u32::from_le_bytes(data[..4].try_into()?) as usize;
    let rows: Vec<i32> = data[4..4 + PROMPT_ROWS * 68]
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(i32::from_le_bytes)
        .collect();
    Ok((valid, rows))
}

/// The text front-end's byte oracle: for every G1c fixture the assembled
/// prompt (rows + valid + guard token count) must equal the pinned
/// generator's output exactly — tokenizer, scaffolding, padding, order.
#[test]
#[ignore]
fn prompt_parity_g1c() {
    let Some((root, Some(fixtures))) = seat_or_skip("prompt_parity_g1c") else {
        println!(
            "SKIP LOUD [prompt_parity_g1c]: set RIIR_MOSS_1392_FIXTURES (the G1c fixture dir)"
        );
        return;
    };
    let prompt = MossPrompt::load(&root, None).expect("load");
    let manifest: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixtures.join("manifest.json")).expect("manifest.json"),
    )
    .expect("manifest json");
    let texts: Vec<String> = manifest["texts"]
        .as_array()
        .expect("texts array")
        .iter()
        .map(|t| t.as_str().expect("text string").to_owned())
        .collect();
    let token_counts: Vec<usize> = serde_json::from_str::<serde_json::Value>(
        &std::fs::read_to_string(fixtures.join("tokens.json")).expect("tokens.json"),
    )
    .expect("tokens json")["tokens"]
        .as_array()
        .expect("tokens array")
        .iter()
        .map(|t| t.as_u64().expect("token count") as usize)
        .collect();
    assert_eq!(texts.len(), token_counts.len(), "fixture sidecars agree");
    let mut mismatches = 0usize;
    for (i, text) in texts.iter().enumerate() {
        let planned = prompt.plan(text).expect("plan");
        assert_eq!(planned.len(), 1, "fixture {i} packs to one utterance");
        let u = &planned[0];
        let (want_valid, want_rows) =
            read_fixture(&fixtures.join(format!("{i}.bin"))).expect("fixture");
        if u.valid != want_valid || u.rows != want_rows {
            mismatches += 1;
            let first = u
                .rows
                .iter()
                .zip(want_rows.iter())
                .position(|(a, b)| a != b)
                .map(|p| (p / 17, p % 17));
            println!(
                "MISMATCH fixture {i}: valid {} vs {want_valid}, rows.len() {} vs {}, first divergent row/col {first:?}",
                u.valid,
                u.rows.len(),
                want_rows.len()
            );
            continue;
        }
        // The guard input is the utterance text's SentencePiece token count —
        // the formula the G1c sidecar counted (min(375, max(24, 8×tokens))
        // through guard_frames), re-derived here against the sidecar.
        assert_eq!(
            u.guard,
            MossSynth::guard_frames(token_counts[i]),
            "fixture {i} guard"
        );
    }
    assert_eq!(
        mismatches, 0,
        "{mismatches} fixture(s) diverged from the pinned generator"
    );
    println!(
        "prompt_parity_g1c: {} fixtures byte-identical (rows + valid + guard)",
        texts.len()
    );
}

/// The playback path: stream one utterance's chunks into a PcmPlayer, start
/// Packing: a text assembled from every fixture sentence must plan into
/// multiple utterances, each inside the pinned window with well-formed
/// shapes (padded width, guard floor, non-empty text).
#[test]
#[ignore]
fn packing_window() {
    let Some((root, Some(fixtures))) = seat_or_skip("packing_window") else {
        println!("SKIP LOUD [packing_window]: set RIIR_MOSS_1392_FIXTURES (the G1c fixture dir)");
        return;
    };
    let prompt = MossPrompt::load(&root, None).expect("load");
    let manifest: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixtures.join("manifest.json")).expect("manifest.json"),
    )
    .expect("manifest json");
    let texts: Vec<String> = manifest["texts"]
        .as_array()
        .expect("texts array")
        .iter()
        .map(|t| t.as_str().expect("text string").to_owned())
        .collect();
    let long = texts.join(" ");
    let utts = prompt.plan(&long).expect("plan");
    println!(
        "packing_window: {} sentences → {} utterances",
        texts.len(),
        utts.len()
    );
    assert!(
        utts.len() > 1,
        "long text must pack into multiple utterances"
    );
    for u in &utts {
        assert!(
            u.valid <= PROMPT_MAX_ROWS,
            "utterance over the window: {}",
            u.valid
        );
        assert_eq!(u.rows.len(), PROMPT_ROWS * 17, "padded row width");
        assert!(u.guard >= 24, "guard floor");
        assert!(!u.text.is_empty());
    }
}

/// The playback path: stream one utterance's chunks into a PcmPlayer, start
/// playback, and poll until the scheduled audio has rendered. Realtime cell
/// (~ a few seconds for the shortest fixture text).
#[test]
#[ignore]
fn playback_chunk_gate() {
    let Some((root, _)) = seat_or_skip("playback_chunk_gate") else {
        return;
    };
    let prompt = MossPrompt::load(&root, None).expect("load");
    let (synth, placements) = MossSynth::load(&root, ComputeUnits::CpuAndNe).expect("load");
    println!(
        "playback_chunk_gate: frame placement {} ane ops (full ANE: {})",
        placements[2].ane_ops,
        placements.iter().all(|p| p.passes()),
    );
    let text = "The weather is nice today.";
    let utts = prompt.plan(text).expect("plan");
    let utt = &utts[0];
    let player = riir_infer_audio::tts::pcm::PcmPlayer::new(prompt.sample_rate()).expect("player");
    player.play();
    let mut chunks = 0usize;
    for chunk in synth.stream(&utt.rows, utt.valid, 0x1392, utt.guard) {
        match chunk {
            Ok(c) => {
                player.schedule_f16_stereo(&c.pcm).expect("schedule");
                chunks += 1;
            }
            Err(e) => panic!("synthesis refused: {e}"),
        }
    }
    assert!(chunks > 0, "at least one chunk");
    let scheduled = player.scheduled_frames();
    println!("playback_chunk_gate: {chunks} chunk(s), scheduled {scheduled} frames");
    let deadline = Instant::now() + Duration::from_secs(60);
    while player.played_frames() < scheduled {
        assert!(Instant::now() < deadline, "playback never drained");
        std::thread::sleep(Duration::from_millis(20));
    }
    println!(
        "playback_chunk_gate: drained {} frames; stopping",
        player.played_frames()
    );
    player.stop();
}

/// The product smoke: `speak` + `wait` end to end through the Speaker
/// trait — the same call shape riir-react's `speak` verb will make.
#[test]
#[ignore]
fn speaker_wait_gate() {
    let Some((root, _)) = seat_or_skip("speaker_wait_gate") else {
        return;
    };
    let (backend, placements) =
        MossBackend::load(&root, ComputeUnits::CpuAndNe, None).expect("load");
    println!(
        "speaker_wait_gate: voice {:?}, frame placement {} ane ops",
        backend.voice(),
        placements[2].ane_ops,
    );
    backend
        .speak(
            "Hello from the moss backend. This is the playback smoke.",
            &SpeakOpts::default(),
        )
        .expect("speak")
        .wait()
        .expect("wait");
    println!("speaker_wait_gate: completed");
}

/// Cancel before wait: nothing was playing, so `wait` answers Ok and
/// returns promptly (no synthesis, no engine).
#[test]
#[ignore]
fn cancel_before_wait_gate() {
    let Some((root, _)) = seat_or_skip("cancel_before_wait_gate") else {
        return;
    };
    let (backend, _) = MossBackend::load(&root, ComputeUnits::CpuAndNe, None).expect("load");
    let handle = backend
        .speak("Never played.", &SpeakOpts::default())
        .expect("speak");
    handle.cancel();
    handle.cancel();
    let t0 = Instant::now();
    handle.wait().expect("wait after cancel");
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "cancel must skip synthesis"
    );
    println!("cancel_before_wait_gate: completed in {:?}", t0.elapsed());
}
