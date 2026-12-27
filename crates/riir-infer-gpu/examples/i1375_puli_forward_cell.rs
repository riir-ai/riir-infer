//! i1375 T1/T2/T3 — Loyal Puli decode on CUDA or Metal with the
//! real file.
//!
//! 1. Parity: the prompt and the greedy tokens after it go through the device
//!    forward and the CPU one; prints cosine, both top-1s and the CPU's top-1
//!    margin per position. The CPU multiplies by f32 activations, the device
//!    by Q8 ones, so the logits are close, not equal.
//! 2. Speed: decode-only tokens/s after the prompt, wall time around `step`
//!    (embedding, uploads and the greedy read-back included).
//!    Then once more for the last 128 positions of a 2048-token context, where
//!    attention reads the whole window.
//! 3. Profile (CUDA): each pass kind on its own, early and late in a 2048-token context.
//!
//!   cargo run --release -p riir-infer-gpu --features puli_forward_cuda \ (or puli_forward_metal)
//!     --example i1375_puli_forward_cell -- <gguf> [parity positions] [reps]
//!
//! `<gguf> tools` instead runs T5: five tool-calling conversations through the
//! chat renderer, the forward and the turn parser. Exits 1 if one fails.

#[cfg(any(
    all(feature = "puli_forward_cuda", not(target_os = "macos")),
    all(feature = "puli_forward_metal", target_os = "macos")
))]
mod cell {
    use riir_infer_core::gguf_loader::GgufFile;
    use riir_infer_core::muse_glimmer_chat::{
        Effort, Markers, Message, Prompt, Tool, ToolCall, Turn, render,
    };
    use riir_infer_core::tokenizer::BpeTokenizer;
    use riir_infer_core::transformer::muse_glimmer::{
        MuseGlimmerScratch, build_forward_context, build_kv_cache, forward_muse_glimmer,
        load_muse_glimmer_gguf,
    };
    #[cfg(not(target_os = "macos"))]
    use riir_infer_gpu::puli_forward_cuda::PuliForwardCuda as Gpu;
    use riir_infer_gpu::puli_forward_host::PuliForward;
    #[cfg(target_os = "macos")]
    use riir_infer_gpu::puli_forward_metal::PuliForwardMetal as Gpu;
    use serde_json::{Value, json};
    use std::error::Error;
    use std::path::Path;
    use std::time::Instant;

    const PROMPT: &str = "The capital of Hungary is Budapest. The capital of France is";
    const DECODE: usize = 128;
    const LONG: usize = 2048;

    fn top1(logits: &[f32]) -> (usize, f32) {
        let (mut best, mut second) = ((0, f32::NEG_INFINITY), f32::NEG_INFINITY);
        for (i, &v) in logits.iter().enumerate() {
            if v > best.1 {
                second = best.1;
                best = (i, v);
            } else {
                second = second.max(v);
            }
        }
        (best.0, best.1 - second)
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
        for (&x, &y) in a.iter().zip(b) {
            let (x, y) = (f64::from(x), f64::from(y));
            ab += x * y;
            aa += x * x;
            bb += y * y;
        }
        ab / (aa * bb).sqrt()
    }

    fn tool(name: &str, description: &str, parameters: &str) -> Tool {
        Tool {
            name: name.to_string(),
            description: description.to_string(),
            parameters: parameters.to_string(),
        }
    }

    /// The model's calls with their arguments typed by the tool's schema.
    fn typed(turn: &Turn, tools: &[Tool]) -> Vec<(String, Value)> {
        let schema = |name: &str| {
            let tool = tools.iter().find(|t| t.name == name);
            tool.and_then(|t| serde_json::from_str(&t.parameters).ok())
                .unwrap_or_default()
        };
        turn.calls
            .iter()
            .map(|c| (c.name.clone(), Value::Object(c.to_json(&schema(&c.name)))))
            .collect()
    }

    fn tools(path: &str) -> Result<(), Box<dyn Error>> {
        const MAX_NEW: usize = 512;
        let tokenizer = BpeTokenizer::from_gguf(&GgufFile::open(Path::new(path))?)?;
        let markers = Markers::from_tokenizer(&tokenizer)?;
        let (params, weights) = load_muse_glimmer_gguf(Path::new(path))?;
        let mut gpu = Gpu::new(&params, &weights, 3072)?;
        drop(weights);

        let tools = [
            tool(
                "get_weather",
                "Current weather in one city.",
                r#"{"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}"#,
            ),
            tool(
                "create_event",
                "Create a calendar event.",
                r#"{"type": "object", "properties": {"title": {"type": "string"}, "attendees": {"type": "array", "items": {"type": "string"}}, "duration_minutes": {"type": "integer"}}, "required": ["title", "attendees", "duration_minutes"]}"#,
            ),
        ];
        let user = |text: &str| Message::User(text.to_string());
        let budapest = ToolCall {
            name: "get_weather".to_string(),
            arguments: vec![("city".to_string(), "Budapest".to_string())],
        };
        let answered = vec![
            user("What is the weather in Budapest?"),
            Message::Assistant {
                reasoning: String::new(),
                content: String::new(),
                calls: vec![budapest],
            },
            Message::Tool {
                name: "get_weather".to_string(),
                content: r#"{"temperature_c": 21, "sky": "clear"}"#.to_string(),
            },
        ];
        let weather = |city: &str| ("get_weather".to_string(), json!({ "city": city }));
        let event =
            json!({"title": "Standup", "attendees": ["Anna", "Bela"], "duration_minutes": 15});
        // (name, conversation, the exact calls wanted, a string the answer holds)
        let cases = [
            (
                "one call",
                vec![user("What is the weather in Budapest?")],
                vec![weather("Budapest")],
                "",
            ),
            (
                "parallel calls",
                vec![user("What is the weather in Budapest and in Szeged?")],
                vec![weather("Budapest"), weather("Szeged")],
                "",
            ),
            (
                "typed arguments",
                vec![user(
                    "Create a 15 minute event titled \"Standup\" with Anna and Bela.",
                )],
                vec![("create_event".to_string(), event)],
                "",
            ),
            (
                "no call",
                vec![user("What is 17 + 25? Just the number.")],
                vec![],
                "42",
            ),
            ("answer from a result", answered, vec![], "21"),
        ];
        let mut failed = 0;
        for (name, messages, calls, answer) in cases {
            let prompt = Prompt {
                system: "",
                tools: &tools,
                effort: Effort::Low,
                current_date: "2026-12-27",
            };
            let ids = tokenizer.encode(&render(&prompt, &messages)?);
            gpu.reset();
            let mut next = 0;
            for &id in &ids {
                next = gpu.step(id)?;
            }
            let mut out = vec![next];
            while !markers.is_stop(next) && out.len() < MAX_NEW {
                next = gpu.step(next)?;
                out.push(next);
            }
            let turn = markers.parse(&out, |ids| tokenizer.decode(ids));
            let ok = turn.complete
                && turn.malformed.is_empty()
                && typed(&turn, &tools) == calls
                && turn.content.contains(answer);
            failed += usize::from(!ok);
            let verdict = if ok { "PASS" } else { "FAIL" };
            println!(
                "{verdict} {name}: {} prompt tokens, {} new",
                ids.len(),
                out.len()
            );
            println!("  raw: {:?}\n  {turn:?}", tokenizer.decode(&out));
        }
        match failed {
            0 => Ok(()),
            n => Err(format!("{n} tool conversation(s) failed").into()),
        }
    }

    pub fn run() -> Result<(), Box<dyn Error>> {
        let mut args = std::env::args().skip(1);
        let path = args
            .next()
            .ok_or("usage: <gguf> [parity positions] [reps]")?;
        let mode = args.next();
        if mode.as_deref() == Some("tools") {
            return tools(&path);
        }
        let parity: usize = mode.map_or(Ok(16), |v| v.parse())?;
        let reps: usize = args.next().map_or(Ok(3), |v| v.parse())?;

        let tokenizer = BpeTokenizer::from_gguf(&GgufFile::open(Path::new(&path))?)?;
        let prompt = tokenizer.encode_with_bos(PROMPT);
        println!("prompt {prompt:?}");
        let max_positions = (prompt.len() + DECODE).max(parity).max(LONG);

        let start = Instant::now();
        let (params, weights) = load_muse_glimmer_gguf(Path::new(&path))?;
        println!("read {:.1} s, {params:?}", start.elapsed().as_secs_f64());
        let start = Instant::now();
        let mut gpu = Gpu::new(&params, &weights, max_positions)?;
        println!("upload {:.1} s", start.elapsed().as_secs_f64());

        if parity > 0 {
            let mut ctx = build_forward_context(&params, parity);
            let mut cache = build_kv_cache(&params, parity);
            let mut scratch = MuseGlimmerScratch::new(&params, parity);
            let (mut agree, mut worst) = (0, f64::INFINITY);
            let mut next = 0;
            for pos in 0..parity {
                let token = prompt.get(pos).copied().unwrap_or(next);
                next = gpu.step(token)?;
                let got = gpu.logits()?;
                let want = forward_muse_glimmer(
                    &mut ctx,
                    &weights,
                    &params,
                    &mut cache,
                    &mut scratch,
                    token,
                    pos,
                );
                let cos = cosine(&got, want);
                let (cpu, margin) = top1(want);
                agree += usize::from(cpu == next);
                worst = worst.min(cos);
                println!(
                    "pos {pos} token {token}: cos {cos:.6} gpu {next} cpu {cpu} margin {margin:.3}"
                );
            }
            println!("parity: top-1 {agree}/{parity}, worst cosine {worst:.6}");
            gpu.reset();
        }
        drop(weights);

        for rep in 0..reps {
            gpu.reset();
            let mut next = 0;
            for &token in &prompt {
                next = gpu.step(token)?;
            }
            let mut text = vec![next];
            let start = Instant::now();
            for _ in 0..DECODE {
                next = gpu.step(next)?;
                text.push(next);
            }
            let ms = start.elapsed().as_secs_f64() * 1e3 / DECODE as f64;
            println!("rep {rep}: {ms:.3} ms/token, {:.2} tok/s", 1e3 / ms);
            if rep == 0 {
                println!("text: {}", tokenizer.decode(&text));
            }
        }
        if reps > 0 {
            gpu.reset();
            let mut next = 0;
            for pos in 0..LONG - DECODE {
                next = gpu.step(prompt.get(pos).copied().unwrap_or(next))?;
            }
            let start = Instant::now();
            for _ in 0..DECODE {
                next = gpu.step(next)?;
            }
            let ms = start.elapsed().as_secs_f64() * 1e3 / DECODE as f64;
            println!(
                "last {DECODE} of {LONG}: {ms:.3} ms/token, {:.2} tok/s",
                1e3 / ms
            );
        }
        #[cfg(not(target_os = "macos"))]
        for pos in [100, LONG - 1] {
            for (name, ms) in gpu.profile(pos, 50)? {
                println!("profile at {pos}: {name:<16} {ms:.3} ms/token");
            }
        }
        Ok(())
    }
}

#[cfg(any(
    all(feature = "puli_forward_cuda", not(target_os = "macos")),
    all(feature = "puli_forward_metal", target_os = "macos")
))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    cell::run()
}

#[cfg(not(any(
    all(feature = "puli_forward_cuda", not(target_os = "macos")),
    all(feature = "puli_forward_metal", target_os = "macos")
)))]
fn main() {
    eprintln!("needs --features puli_forward_cuda on a CUDA box, puli_forward_metal on a Mac");
    std::process::exit(2);
}
