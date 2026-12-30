//! The T2 streaming gate (issue 1392): the library `MossSynth` stream
//! against a test-local deferred decode of the same codes — the
//! decode-timing-invariance claim (streaming must be byte-identical to
//! offline for the same seed + guard). The real packages are
//! `#[ignore]`d model material, executed explicitly:
//!
//! ```text
//! RIIR_MOSS_1392_ROOT=.raw/moss-1392 RIIR_MOSS_1392_PROMPTS=.raw/moss-1392-prompts \
//!   cargo test -p riir-infer-audio --features tts-ane \
//!   --test moss_stream_gates -- --ignored --nocapture
//! ```
//!
//! Skip law: without the packages the real-model test prints SKIP LOUD
//! naming the remedy and returns — a deferral, never a green.

#![cfg(all(feature = "tts-ane", target_os = "macos"))]

use riir_infer_ane::{ComputeUnits, LoadedModel, TensorInput as I, TensorOutput as O};
use riir_infer_audio::tts::moss::Stage;
use riir_infer_audio::tts::moss_synth::{CONTEXT_FRAMES, MossSynth, SynthesisError};
use std::fs;
use std::path::{Path, PathBuf};

fn seat_or_skip(tag: &str) -> Option<(PathBuf, PathBuf)> {
    let (Ok(root), Ok(prompts)) = (
        std::env::var("RIIR_MOSS_1392_ROOT"),
        std::env::var("RIIR_MOSS_1392_PROMPTS"),
    ) else {
        println!(
            "SKIP LOUD [{tag}]: set RIIR_MOSS_1392_ROOT (pinned packages) and \
             RIIR_MOSS_1392_PROMPTS (prompt fixtures) — restore them per issue 1392 \
             (a deferral, never a green)"
        );
        return None;
    };
    Some((root.into(), prompts.into()))
}

/// The offline oracle: decode the whole utterance at the end, writing
/// interleaved stereo f16 bytes — the exact deferred shape the stream must
/// reproduce (test-local, independent of the library's streaming path).
fn decode_oracle(
    codec: &LoadedModel,
    codes: &[[i32; 16]],
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut out = Vec::new();
    let names = [
        "keys_0", "values_0", "keys_1", "values_1", "keys_2", "values_2", "keys_3", "values_3",
    ];
    let next: Vec<String> = names.iter().map(|n| format!("new_{n}")).collect();
    let dims: [[usize; 4]; 8] = [
        [4, 4, 499, 64],
        [4, 4, 499, 64],
        [2, 4, 799, 64],
        [2, 4, 799, 64],
        [2, 4, 1199, 64],
        [2, 4, 1199, 64],
        [4, 4, 1599, 64],
        [4, 4, 1599, 64],
    ];
    let mut cache = dims.map(|d| vec![0u16; d.iter().product()]);
    let mut target = cache.clone();
    let mut pcm = vec![0u16; 2 * 12 * 3840];
    for (i, chunk) in codes.chunks(12).enumerate() {
        let mut input = [0u16; 192];
        for (a, b) in input.iter_mut().zip(chunk.as_flattened()) {
            *a = half::f16::from_f64(*b as f64).to_bits();
        }
        let past = [half::f16::from_f64((12 * i) as f64).to_bits()];
        let mut ins: Vec<(&str, &[usize], I)> = vec![
            ("codes", &[12usize, 16][..], I::F16(&input)),
            ("past_frames", &[1, 1][..], I::F16(&past)),
        ];
        let mut outs = vec![("audio", &[2usize, 46080][..], O::F16(&mut pcm))];
        for (j, buf) in target.iter_mut().enumerate() {
            ins.push((names[j], &dims[j], I::F16(&cache[j])));
            outs.push((&next[j], &dims[j], O::F16(buf)));
        }
        codec.predict_mixed(&ins, &mut outs)?;
        std::mem::swap(&mut cache, &mut target);
        for t in 0..chunk.len() * 3840 {
            for value in [pcm[t], pcm[t + 46080]] {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
    Ok(out)
}

fn prompt_fixture(
    prompts: &Path,
    name: &str,
) -> Result<(usize, Vec<i32>), Box<dyn std::error::Error>> {
    let data = fs::read(prompts.join(name))?;
    let valid = u32::from_le_bytes(data[..4].try_into()?) as usize;
    let rows = data[4..4 + 256 * 68]
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(i32::from_le_bytes)
        .collect::<Vec<_>>();
    Ok((valid, rows))
}

fn collect(
    synth: &MossSynth,
    rows: &[i32],
    valid: usize,
    seed: u64,
    guard: usize,
) -> (Vec<u8>, usize, usize, Option<SynthesisError>) {
    let mut bytes = Vec::new();
    let mut chunks = 0usize;
    let mut frames = 0usize;
    let mut err = None;
    for item in synth.stream(rows, valid, seed, guard) {
        match item {
            Ok(c) => {
                chunks += 1;
                frames += c.frames;
                for w in &c.pcm {
                    bytes.extend_from_slice(&w.to_le_bytes());
                }
            }
            Err(e) => {
                err = Some(e);
                break;
            }
        }
    }
    (bytes, chunks, frames, err)
}

#[test]
fn guard_and_context_math() {
    assert_eq!(MossSynth::guard_frames(0), 24);
    assert_eq!(MossSynth::guard_frames(1000), 375);
    assert_eq!(CONTEXT_FRAMES, 512);
}

/// Decode-timing invariance over the REAL packages: the streamed
/// concatenation must equal (a) a test-local whole-file decode of the same
/// codes and (b) a second stream run byte for byte.
#[test]
#[ignore]
fn stream_matches_deferred_decode() {
    let Some((root, prompts)) = seat_or_skip("stream_matches_deferred_decode") else {
        return;
    };
    let (synth, placements) = MossSynth::load(&root, ComputeUnits::CpuAndNe).expect("load");
    println!("placements: {placements:?}");
    let (valid, rows) = prompt_fixture(&prompts, "0.bin").expect("fixture");
    let seed = 0x1392u64;
    let guard = 375usize;

    let codes = synth
        .synthesize_codes(&rows, valid, seed, guard)
        .expect("codes terminate");
    println!("codes: {} frames", codes.len());

    let (streamed, chunks, stream_frames, err) = collect(&synth, &rows, valid, seed, guard);
    assert!(
        err.is_none(),
        "stream refused where offline terminated: {err:?}"
    );
    assert_eq!(stream_frames, codes.len(), "streamed frame count");
    assert!(chunks >= 1, "at least one chunk");

    let oracle = decode_oracle(synth.stage(Stage::Chunk), &codes).expect("oracle decode");
    assert_eq!(
        streamed.len(),
        oracle.len(),
        "streamed {} vs offline {} bytes",
        streamed.len(),
        oracle.len()
    );
    if streamed != oracle {
        let diff = streamed
            .iter()
            .zip(&oracle)
            .position(|(a, b)| a != b)
            .expect("declared unequal");
        panic!("first byte divergence at {diff}");
    }
    println!(
        "stream == offline oracle: {} bytes, {chunks} chunks",
        streamed.len()
    );

    let (again, _, _, again_err) = collect(&synth, &rows, valid, seed, guard);
    assert!(again_err.is_none());
    assert_eq!(streamed, again, "stream determinism across runs");
}

/// The typed refusals fire before any model call: an empty or oversized
/// prompt grid refuses as `BadPrompt` (fail-closed, never a silent
/// substitute), and the guard refusal is the typed trip the scorer counts.
#[test]
fn typed_refusals() {
    let Some((root, _prompts)) = seat_or_skip("typed_refusals") else {
        return;
    };
    let (synth, _) = MossSynth::load(&root, ComputeUnits::CpuAndNe).expect("load");
    let rows = vec![0i32; 256 * 17];
    for valid in [0usize, 257] {
        let err = synth
            .synthesize_codes(&rows, valid, 1, 100)
            .expect_err("BadPrompt");
        assert!(matches!(err, SynthesisError::BadPrompt { .. }), "{err}");
        assert!(matches!(
            synth.stream(&rows, valid, 1, 100).next(),
            Some(Err(SynthesisError::BadPrompt { .. }))
        ));
    }
}
