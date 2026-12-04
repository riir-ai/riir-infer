//! Cold + warm `respond` latency (`.issues/1299`). Prints box state
//! beside the numbers; a latency without its box state is not a measurement.
//!
//! `cargo run --release -p riir-infer-fm --features apple-fm --example fm_hint_timing`

use std::time::{Duration, Instant};

use riir_infer_fm::{FmResponder, availability};

const INSTRUCTIONS: &str =
    "Reply with exactly one line: '#' followed by the index of the best candidate. Nothing else.";
const PROMPT: &str =
    "Goal: open the settings. Candidates: #0 Back, #1 Settings gear, #2 Close. Pick one.";
const WARM: usize = 21;

fn main() {
    if let Err(r) = availability() {
        eprintln!("unavailable: {r}");
        std::process::exit(2);
    }
    let sh = |c: &str| {
        std::process::Command::new("sh")
            .args(["-c", c])
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_default()
    };
    println!(
        "box: {} | {} | load {}",
        sh("sw_vers -productVersion"),
        sh("sysctl -n machdep.cpu.brand_string"),
        sh("sysctl -n vm.loadavg"),
    );
    let r = FmResponder::new(INSTRUCTIONS);
    let deadline = Duration::from_secs(30);
    let t = Instant::now();
    let first = r.respond(PROMPT, 8, deadline).expect("cold answer");
    println!(
        "cold  {:>7.1} ms  -> {first:?}",
        t.elapsed().as_secs_f64() * 1e3
    );
    let mut ms: Vec<f64> = (0..WARM)
        .map(|_| {
            let t = Instant::now();
            let out = r.respond(PROMPT, 8, deadline).expect("warm answer");
            assert_eq!(out.trim(), first.trim(), "greedy answers must agree");
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    ms.sort_by(f64::total_cmp);
    println!(
        "warm  n={WARM}  min {:.1}  p50 {:.1}  max {:.1} ms (fresh session per call)",
        ms[0],
        ms[WARM / 2],
        ms[WARM - 1]
    );
}
