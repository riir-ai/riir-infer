//! The G2 latency cell (issue 1392 T3, bars from the G2 gate row): tier-1
//! time-to-first-audio on a 3-sentence input — cold (first synthesis after a
//! fresh load) ≤ 800 ms, warm (subsequent syntheses on the loaded synth)
//! ≤ 300 ms. Interleaved rounds (fresh load → cold synthesis → two warm
//! syntheses), p50 over rounds; runs on the NE arm. Quote
//! `../riir-reflex/scripts/bench_preflight.sh`'s PROVENANCE line beside the
//! numbers (box state is part of every latency claim).
//!
//! ```text
//! MOSS_G2_FIXTURES=.raw/moss-1392-fixtures-g1c \
//!   cargo run --release -p riir-infer-audio --features tts-ane \
//!   --example moss_g2 -- .raw/moss-1392
//! ```
use riir_infer_ane::ComputeUnits;
use riir_infer_audio::tts::moss_synth::MossSynth;
use std::{fs, path::PathBuf, time::Instant};

const ROUNDS: usize = 5;
/// Fixture 16 of the G1c set — three sentences, 26 tokens, guard 208.
const FIXTURE: usize = 16;

fn main() {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let root = args.next().expect("packages root");
    let fixtures = std::env::var("MOSS_G2_FIXTURES")
        .map(PathBuf::from)
        .expect("MOSS_G2_FIXTURES (the fixture dir)");
    let data = fs::read(fixtures.join(format!("{FIXTURE}.bin"))).expect("fixture bin");
    let valid = u32::from_le_bytes(data[..4].try_into().unwrap()) as usize;
    let rows: Vec<i32> = data[4..4 + 256 * 68]
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(i32::from_le_bytes)
        .collect();
    let guard = MossSynth::guard_frames(26);
    println!("fixture {FIXTURE} valid={valid} guard={guard} rounds={ROUNDS}");

    let mut cold = Vec::new();
    let mut warm = Vec::new();
    let mut frames = Vec::new();
    for round in 0..ROUNDS {
        let t_load = Instant::now();
        let (synth, placements) = MossSynth::load(&root, ComputeUnits::CpuAndNe).expect("load");
        println!(
            "round {round} load {:?} (frame placement {} ane ops)",
            t_load.elapsed(),
            placements[2].ane_ops
        );
        for w in 0..3 {
            let t0 = Instant::now();
            let mut ttfa = None;
            let mut n = 0usize;
            for chunk in synth.stream(&rows, valid, 0x1392, guard) {
                match chunk {
                    Ok(c) => {
                        if ttfa.is_none() {
                            ttfa = Some(t0.elapsed());
                        }
                        n += c.frames;
                    }
                    Err(e) => panic!("synthesis refused: {e}"),
                }
            }
            let ttfa = ttfa.expect("at least one chunk");
            println!(
                "round {round} synth {w} ttfa={ttfa:?} total={:?} frames={n}",
                t0.elapsed()
            );
            if w == 0 {
                cold.push(ttfa);
            } else {
                warm.push(ttfa);
            }
            frames.push(n);
        }
    }
    let p50 = |v: &mut Vec<_>| {
        v.sort();
        v[v.len() / 2]
    };
    println!(
        "G2 RESULT cold_ttfa_p50={:?} warm_ttfa_p50={:?} cold_n={} warm_n={} frames_median={} (bars: cold <= 800ms, warm <= 300ms)",
        p50(&mut cold),
        p50(&mut warm),
        cold.len(),
        warm.len(),
        frames[frames.len() / 2],
    );
}
