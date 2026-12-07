//! Is the on-device model smart enough to DRAW? (riir-react draw-lane probe.)
//!
//! Fingerprints the loaded model (context size, supported languages — a rough
//! generation indicator) and asks it for a drawing under the few-shot scaffold
//! — the shape the lane ships (raw and DSL shapes measured worse: raw returns
//! garbage, the parts-DSL comes back malformed; the scaffold WORKS but the 3B
//! copies the example instead of following the request). Prints box state
//! beside every number; a latency without its box state is not a measurement.
//!
//! `cargo run --release -p riir-infer-fm --features apple-fm --example fm_draw_probe -- [subject]`

use std::time::{Duration, Instant};

use foundation_models::SystemLanguageModel;
use riir_infer_fm::{FmResponder, availability};

fn respond(instr: &str, prompt: &str, tokens: u32) {
    let rr = FmResponder::new(instr);
    let t = Instant::now();
    match rr.respond(prompt, tokens, Duration::from_secs(45)) {
        Ok(svg) => {
            println!(
                "--- {:>7.1} ms, {} bytes:",
                t.elapsed().as_secs_f64() * 1e3,
                svg.len()
            );
            println!("{svg}");
        }
        Err(e) => println!(
            "--- {:>7.1} ms — ERROR {e}",
            t.elapsed().as_secs_f64() * 1e3
        ),
    }
}

fn main() {
    let subject = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "a cat that winks".into());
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
    if let Err(r) = availability() {
        eprintln!("unavailable: {r}");
        std::process::exit(2);
    }
    // Generation fingerprint: no public model id exists, so context size +
    // language coverage stand in (the gen-2 on-device model carried a 4k window).
    println!(
        "model: context_size={} · supported_languages={} · locale_en={}",
        SystemLanguageModel::context_size(),
        SystemLanguageModel::supported_languages().len(),
        SystemLanguageModel::supports_locale("en_US"),
    );

    let prompt = format!("Draw {subject}.");
    println!("== FEWSHOT-CAT (subject example in scaffold, 900 tokens)");
    respond(FEWSHOT_CAT, &prompt, 900);
    println!("== FEWSHOT-DOG (generalization probe, 900 tokens)");
    respond(FEWSHOT_CAT, "Draw a dog.", 900);
}

const FEWSHOT_CAT: &str = "You turn a drawing request into pen strokes for an SVG canvas \
with viewBox 0 0 100 100 (y grows downward). Reply ONLY with SVG lines, one <path> per line, \
no <svg> wrapper, no text. Use only M, L, C and Z commands, at most 14 paths of at most 12 \
segments each. A cat looks like:\n\
<path d=\"M 30 58 C 30 42 39 33 50 33 C 61 33 70 42 70 58 C 70 74 61 83 50 83 C 39 83 30 74 30 58 Z\"/>\n\
<path d=\"M 33 37 L 30 22 L 44 31\"/>\n\
<path d=\"M 67 37 L 70 22 L 56 31\"/>\n\
<path d=\"M 40 56 L 40 63\"/>\n\
<path d=\"M 60 56 L 60 63\"/>\n\
<path d=\"M 44 70 C 48 74 52 74 56 70\"/>\n\
<path d=\"M 22 66 L 34 68\"/>\n\
<path d=\"M 22 72 L 34 71\"/>\n\
<path d=\"M 78 66 L 66 68\"/>\n\
<path d=\"M 78 72 L 66 71\"/>\n\
Change what the request asks for (a wink means ONE eye is a short slanted line instead of a \
tall line) and keep everything else. Match that size, stroke count and simplicity.";
