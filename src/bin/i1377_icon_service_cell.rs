//! Issue 1377 — the icon-service swap cell: Loyal Puli 1.5 as the SVG-writer
//! behind the iconkit v0 mock (seal-tactics proposal 012 T1a, the v1 swap).
//!
//! Serves the v1 half of the R2 contract's generation leg: job in
//! `{prompt, class knobs, size}` → the model writes SVG source text, the
//! cell reports the latency row and a structural self-check against the
//! hostile-input spec. It serves TEXT only — rasterization, the ICONPACK0
//! bake and the GEN1 receipt stay mint-side (`tactics-mint::iconkit`), the
//! wire never moves.
//!
//! The authoritative hostile-input GATE is the mint-side sanitizer
//! (`iconkit::sanitizer`). The check here is a SELF-CHECK for the artifact's
//! honesty row only — a second implementation shipped as the gate would be a
//! fork, and this is not it.
//!
//! The pinned style contract's bytes are embedded verbatim from
//! `tactics-mint/src/iconkit/policy.rs` (`STYLE_PROMPT`); the BLAKE3 assert
//! against the pinned hex makes any divergence between the two copies a loud
//! refusal, not a silent drift. The policy module stays authoritative.
//!
//! Determinism: greedy decode (argmax), one dot per task, disjoint writes —
//! thread-count independent (the 1365 T1 contract). Run with any
//! RAYON_NUM_THREADS.

use std::collections::BTreeSet;
use std::io::Write;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};

use riir_infer_core::gguf_loader::GgufFile;
use riir_infer_core::tokenizer::BpeTokenizer;
use riir_infer_core::transformer::muse_glimmer::{
    MuseGlimmerScratch, build_forward_context, build_kv_cache, forward_muse_glimmer,
    load_muse_glimmer_gguf,
};

/// The pinned style contract (seal-tactics `tactics-mint/src/iconkit/policy.rs`
/// `STYLE_PROMPT`, copied verbatim; the BLAKE3 assert below pins the pair).
const STYLE_PROMPT: &str = "You draw game icons as flat sharp-vector art: bold angular silhouettes, \
clean hard edges, two-to-four flat colours per icon on a solid plate background, dark outline strokes, \
no gradients, no anti-aliasing, no text, no photorealism, no pixel-art dithering. Center the subject, \
fill at least half the plate, keep silhouettes readable at 24 pixels, and render as plain SVG shapes only.";

/// The pinned digest (policy.rs `STYLE_PROMPT_DIGEST_HEX`, provenance form).
const STYLE_PROMPT_DIGEST_HEX: &str =
    "75be37f752e14c89aec0ef57f4e744c775828390a3acb382b0a21420ad1b0de6";

/// The user-prompt caps (proposal 012 R2 via the policy law: 512 B / 12 words).
const MAX_PROMPT_BYTES: usize = 512;
const MAX_PROMPT_WORDS: usize = 12;

/// The v1 model id DEFAULT — the service-config value the swap flips to
/// (`iconkit-mock-v0` is the v0 value; the receipt's `model_id` travels with
/// every mint and marks real-model output as NOT mock). `--model-id`
/// overrides when the cell runs a different file (e.g. the PULI_T1 ternary
/// of the v2 lane) so the artifact never lies about what generated it.
const MODEL_ID: &str = "puli-1.5-dense-q4km";

/// The hostile-input element allowlist (proposal 012 R2; the mint-side
/// sanitizer is the authoritative gate — this set is the self-check's copy
/// of the SPEC, which the proposal owns). `svg` itself is allowed as the
/// root; `defs`/`use` are the internal-only containers.
const ALLOWED_ELEMENTS: [&str; 11] = [
    "path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "g", "svg", "defs", "use",
];

fn main() -> Result<()> {
    let mut gguf_path = PathBuf::new();
    let mut class = String::from("potion");
    let mut subject = String::from("a red health potion in a round flask");
    let mut size: usize = 256;
    let mut max_new_tokens: usize = 2048;
    let mut max_positions: usize = 4096;
    let mut out = PathBuf::from("i1377_icon_service_cell.json");
    let mut svg_out: Option<PathBuf> = None;
    let mut threads: Option<usize> = None;
    let mut model_id: Option<String> = None;
    let mut strict_gate = true;
    let mut backend = String::from("native");
    let mut llama_cli = PathBuf::new();
    let mut llama_ngl: usize = 999;

    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--gguf" => gguf_path = PathBuf::from(args.next().expect("--gguf needs a path")),
            "--class" => class = args.next().expect("--class needs a wire word"),
            "--subject" => subject = args.next().expect("--subject needs text"),
            "--size" => size = args.next().expect("--size N").parse()?,
            "--max-new-tokens" => {
                max_new_tokens = args.next().expect("--max-new-tokens N").parse()?
            }
            "--max-positions" => max_positions = args.next().expect("--max-positions N").parse()?,
            "--out" => out = PathBuf::from(args.next().expect("--out needs a path")),
            "--svg-out" => {
                svg_out = Some(PathBuf::from(args.next().expect("--svg-out needs a path")))
            }
            "--threads" => threads = Some(args.next().expect("--threads N").parse()?),
            "--model-id" => model_id = Some(args.next().expect("--model-id needs a value")),
            "--backend" => {
                backend = args.next().expect("--backend native|exec").to_owned();
                anyhow::ensure!(
                    backend == "native" || backend == "exec",
                    "--backend must be native or exec, got {backend}"
                );
            }
            "--llama-cli" => {
                llama_cli = PathBuf::from(args.next().expect("--llama-cli needs a path"))
            }
            "--llama-ngl" => llama_ngl = args.next().expect("--llama-ngl N").parse()?,
            "--no-strict-gate" => strict_gate = false,
            other => bail!("unknown arg {other}"),
        }
    }
    anyhow::ensure!(!gguf_path.as_os_str().is_empty(), "--gguf is required");
    if let Some(t) = threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global()
            .ok();
    }

    // The style-contract digest assert: the embedded bytes must hash to the
    // pinned hex, or the copy drifted from the authoritative policy const.
    let style_digest = blake3_hex(STYLE_PROMPT.as_bytes());
    anyhow::ensure!(
        style_digest == STYLE_PROMPT_DIGEST_HEX,
        "the embedded style prompt drifted from the pinned digest: {style_digest} != {STYLE_PROMPT_DIGEST_HEX}"
    );

    // The user-prompt screen (the policy law's caps; the vocabulary screen
    // runs mint-side at enqueue — this cell only enforces the caps).
    anyhow::ensure!(!subject.is_empty(), "--subject is required");
    let subject_bytes = subject.len();
    let subject_words = subject.split_whitespace().count();
    anyhow::ensure!(
        subject_bytes <= MAX_PROMPT_BYTES && subject_words <= MAX_PROMPT_WORDS,
        "subject exceeds the prompt-policy caps: {subject_bytes} B / {subject_words} words (max {MAX_PROMPT_BYTES} B / {MAX_PROMPT_WORDS} words)"
    );
    let class = class_wire(&class)?;
    let user_text = format!("{subject}. Class: {class}. Render at {size}x{size}.");

    // The chat-shaped prompt carries its own BOS — encode, not encode_with_bos.
    let prompt_text = riir_infer_core::muse_glimmer_chat::render(
        &riir_infer_core::muse_glimmer_chat::Prompt {
            system: STYLE_PROMPT,
            tools: &[],
            effort: riir_infer_core::muse_glimmer_chat::Effort::Low,
            current_date: "",
        },
        &[riir_infer_core::muse_glimmer_chat::Message::User(user_text)],
    )?;

    // Honest-by-default label: the artifact's model_id is the GGUF file stem
    // unless the service config names it — the label never claims a file it
    // did not run.
    let model_id = model_id.unwrap_or_else(|| {
        gguf_path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| MODEL_ID.to_owned())
    });

    // The v1 serving arm is stock llama.cpp Metal on bmo (bench 1388): exec
    // mode wraps that binary so the cell produces the same artifact schema
    // over the serving generator. The native path below stays the parity and
    // audit arm (our CPU forward).
    if backend == "exec" {
        anyhow::ensure!(
            !llama_cli.as_os_str().is_empty(),
            "--backend exec needs --llama-cli <path>"
        );
        return run_exec(ExecRun {
            cli: &llama_cli,
            gguf_path: &gguf_path,
            prompt_text: &prompt_text,
            model_id: &model_id,
            class,
            size,
            subject: &subject,
            style_digest: &style_digest,
            max_new_tokens,
            ngl: llama_ngl,
            threads: threads.unwrap_or(8),
            out: &out,
            svg_out: svg_out.as_deref(),
            strict_gate,
        });
    }

    let t0 = std::time::Instant::now();
    let (params, weights) = load_muse_glimmer_gguf(&gguf_path)?;
    let load_s = t0.elapsed().as_secs_f64();
    eprintln!(
        "[i1377] loaded: layers {} embd {} vocab {} — {:.1}s",
        params.n_layer, params.n_embd, params.vocab_size, load_s
    );

    let gguf = GgufFile::open(&gguf_path).context("reopen for tokenizer metadata")?;
    let tok = BpeTokenizer::from_gguf(&gguf).context("BPE tokenizer from gguf")?;
    let markers = riir_infer_core::muse_glimmer_chat::Markers::from_tokenizer(&tok)
        .context("chat turn markers")?;
    let prompt_ids = tok.encode(&prompt_text);
    anyhow::ensure!(
        prompt_ids.len() + max_new_tokens < max_positions,
        "prompt {} + max-new {} exceeds --max-positions {}",
        prompt_ids.len(),
        max_new_tokens,
        max_positions
    );

    let mut ctx = build_forward_context(&params, max_positions);
    let mut cache = build_kv_cache(&params, max_positions);
    let mut scratch = MuseGlimmerScratch::new(&params, max_positions);

    let prefill_t = std::time::Instant::now();
    let mut ids: Vec<usize> = prompt_ids.clone();
    for (pos, &token) in prompt_ids.iter().enumerate() {
        forward_muse_glimmer(
            &mut ctx,
            &weights,
            &params,
            &mut cache,
            &mut scratch,
            token,
            pos,
        );
    }
    let prefill_s = prefill_t.elapsed().as_secs_f64();

    // Greedy walk: argmax feeds the next position. Stop on EOS, on the
    // closing </svg> marker (rolling-window decode), or on the token cap.
    let eos = tok.eos_id();
    let gen_t = std::time::Instant::now();
    let mut generated: Vec<usize> = Vec::with_capacity(max_new_tokens);
    let mut stop_reason = "max_tokens";
    'walk: for _ in 0..max_new_tokens {
        let pos = ids.len() - 1;
        let logits = forward_muse_glimmer(
            &mut ctx,
            &weights,
            &params,
            &mut cache,
            &mut scratch,
            ids[pos],
            pos,
        );
        let next = argmax(logits);
        if markers.is_stop(next) {
            stop_reason = "eot";
            break 'walk;
        }
        ids.push(next);
        generated.push(next);
        if next == eos {
            stop_reason = "eos";
            break 'walk;
        }
        if generated.len() >= 12 {
            let tail = tok.decode(&generated[generated.len() - 12..]);
            if tail.contains("</svg>") {
                stop_reason = "svg_close";
                break 'walk;
            }
        }
    }
    let gen_s = gen_t.elapsed().as_secs_f64();
    let tokens_per_s = generated.len() as f64 / gen_s.max(1e-9);

    // The generated ids carry the turn scaffold ("<|message|>" decodes as
    // literal text) — parse the turn so the SVG extraction sees only the
    // message bodies (reasoning first, then the answer).
    let raw = tok.decode(&generated);
    let turn = markers.parse(&generated, |ids| tok.decode(ids));
    let body = if turn.content.trim().is_empty() {
        turn.reasoning.clone()
    } else {
        turn.content.clone()
    };
    let candidate = if body.trim().is_empty() {
        raw.clone()
    } else {
        body
    };
    let extracted = extract_svg(&candidate);
    let svg_extracted = extracted.is_some();
    let svg_text = extracted.unwrap_or(candidate);

    let selfcheck = gate_selfcheck(&svg_text);
    if let Some(path) = &svg_out {
        std::fs::write(path, &svg_text).with_context(|| format!("write {}", path.display()))?;
    }

    let artifact = serde_json::json!({
        "issue": "1377",
        "model_id": model_id,
        "gguf": gguf_path,
        "class": class,
        "size": size,
        "subject": subject,
        "style_digest": style_digest,
        "prompt_tokens": prompt_ids.len(),
        "generated_tokens": generated.len(),
        "stop_reason": stop_reason,
        "load_s": load_s,
        "prefill_s": prefill_s,
        "gen_s": gen_s,
        "tokens_per_s": tokens_per_s,
        "svg_bytes": svg_text.len(),
        "svg_blake3": blake3_hex(svg_text.as_bytes()),
        "svg_extracted": svg_extracted,
        "turn_complete": turn.complete,
        "reasoning_chars": turn.reasoning.len(),
        "content_chars": turn.content.len(),
        "gate_selfcheck": selfcheck,
        "latency_row": {
            "note": "quote nothing until the bmo row exists",
            "tokens_per_s": tokens_per_s,
            "gen_s": gen_s,
        },
    });
    let mut f = std::fs::File::create(&out).with_context(|| format!("create {}", out.display()))?;
    serde_json::to_writer_pretty(&mut f, &artifact)?;
    writeln!(f)?;
    eprintln!(
        "[i1377] {} tokens in {:.1}s ({:.1} t/s), stop {} — svg {} B, selfcheck {}",
        generated.len(),
        gen_s,
        tokens_per_s,
        stop_reason,
        svg_text.len(),
        if selfcheck.ok { "PASS" } else { "REFUSE" }
    );
    if !selfcheck.ok {
        if strict_gate {
            bail!(
                "the generated SVG failed the self-check: {:?}",
                selfcheck.refusals
            );
        }
        eprintln!(
            "[i1377] self-check refusals (non-strict smoke): {:?}",
            selfcheck.refusals
        );
    }
    Ok(())
}

fn argmax(logits: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best
}

/// The exec-mode run (bench 1388's serving arm): the pinned prompt through a
/// llama.cpp binary, the same artifact schema. The turn parse is skipped by
/// design — `Markers::parse` keys on token ids and the exec path has none —
/// so extraction rides the same text fallback the native path uses when the
/// turn parse is empty. Greedy decode (`--temp 0`); the full window runs (no
/// token-stream early stop) — at the 1388 rates that costs seconds, not
/// minutes.
struct ExecRun<'a> {
    cli: &'a PathBuf,
    gguf_path: &'a PathBuf,
    prompt_text: &'a str,
    model_id: &'a str,
    class: &'a str,
    size: usize,
    subject: &'a str,
    style_digest: &'a str,
    max_new_tokens: usize,
    ngl: usize,
    threads: usize,
    out: &'a PathBuf,
    svg_out: Option<&'a std::path::Path>,
    strict_gate: bool,
}

fn run_exec(r: ExecRun<'_>) -> Result<()> {
    let mut cmd = std::process::Command::new(r.cli);
    // Bare -p is the raw-completion path on the 1388 build (5f85959): no
    // chat template is applied, the rendered prompt rides verbatim (it
    // carries its own BOS), and a piped stdout exits after one completion.
    // That build speaks -st/--single-turn, never -no-cnv; --special keeps
    // marker tokens visible like the native decode's literal-text markers.
    cmd.arg("-m")
        .arg(r.gguf_path)
        .arg("-p")
        .arg(r.prompt_text)
        .arg("--temp")
        .arg("0")
        .arg("-n")
        .arg(r.max_new_tokens.to_string())
        .arg("-ngl")
        .arg(r.ngl.to_string())
        .arg("-t")
        .arg(r.threads.to_string())
        .arg("--special")
        .arg("--no-display-prompt")
        // The 5f85959 build defaults --perf off; the runs/tps parse reads
        // its stderr lines, so ask for them explicitly.
        .arg("--perf");
    let t0 = std::time::Instant::now();
    let output = cmd
        .output()
        .with_context(|| format!("spawn {}", r.cli.display()))?;
    let wall_s = t0.elapsed().as_secs_f64();
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    anyhow::ensure!(
        output.status.success(),
        "llama-cli exited {:?} — stderr tail: {}",
        output.status.code(),
        stderr_tail(&stderr, 600)
    );

    let prompt_tokens = perf_runs(&stdout, &stderr, "prompt eval time");
    let eval_runs = perf_runs(&stdout, &stderr, "eval time");
    let prompt_tps = perf_tps(&stdout, &stderr, "prompt eval time");
    let eval_tps = perf_tps(&stdout, &stderr, "eval time");

    let candidate = stdout.clone();
    let extracted = extract_svg(&candidate);
    let svg_extracted = extracted.is_some();
    let svg_text = extracted.unwrap_or(candidate);

    let selfcheck = gate_selfcheck(&svg_text);
    if let Some(path) = r.svg_out {
        std::fs::write(path, &svg_text).with_context(|| format!("write {}", path.display()))?;
    }

    let artifact = serde_json::json!({
        "issue": "1377",
        "backend": "exec",
        "llama_cli": r.cli,
        "model_id": r.model_id,
        "gguf": r.gguf_path,
        "class": r.class,
        "size": r.size,
        "subject": r.subject,
        "style_digest": r.style_digest,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": eval_runs,
        "stop_reason": "exec_full_window",
        "exec": {
            "wall_s": wall_s,
            "ngl": r.ngl,
            "threads": r.threads,
            "prompt_tps": prompt_tps,
            "eval_tps": eval_tps,
            "stderr_tail": stderr_tail(&stderr, 1500),
        },
        "svg_bytes": svg_text.len(),
        "svg_blake3": blake3_hex(svg_text.as_bytes()),
        "svg_extracted": svg_extracted,
        "turn_complete": serde_json::Value::Null,
        "reasoning_chars": serde_json::Value::Null,
        "content_chars": serde_json::Value::Null,
        "gate_selfcheck": selfcheck,
        "latency_row": {
            "note": "bmo row = bench 1388 (stock-Metal); quote 1K ~22s / 2K ~46s, never a band",
            "wall_s": wall_s,
        },
    });
    let mut f =
        std::fs::File::create(r.out).with_context(|| format!("create {}", r.out.display()))?;
    serde_json::to_writer_pretty(&mut f, &artifact)?;
    writeln!(f)?;
    eprintln!(
        "[i1377-exec] wall {:.1}s (prompt {}/eval {:#?} t/s) — svg {} B, extracted {}, selfcheck {}",
        wall_s,
        prompt_tokens.map_or_else(|| "?".into(), |v| v.to_string()),
        eval_tps,
        svg_text.len(),
        svg_extracted,
        if selfcheck.ok { "PASS" } else { "REFUSE" }
    );
    if !selfcheck.ok {
        if r.strict_gate {
            bail!(
                "the generated SVG failed the self-check: {:?}",
                selfcheck.refusals
            );
        }
        eprintln!(
            "[i1377-exec] self-check refusals (non-strict smoke): {:?}",
            selfcheck.refusals
        );
    }
    Ok(())
}

/// The last `max` chars of a stream, for diagnosis tails.
fn stderr_tail(stderr: &str, max: usize) -> String {
    let bytes = stderr.as_bytes();
    if bytes.len() <= max {
        return stderr.to_owned();
    }
    let mut cut = bytes.len() - max;
    while cut < bytes.len() && (bytes[cut] & 0b1100_0000) == 0b1000_0000 {
        cut += 1; // never split a UTF-8 continuation
    }
    stderr[cut..].to_owned()
}

/// llama.cpp perf line: `<label> = <ms> ms / <N> runs (...)` — the runs
/// count. Recent builds log to STDOUT (retry4's stderr was empty), so both
/// streams are searched; `eval time` skips the prompt line.
fn perf_runs(stdout: &str, stderr: &str, label: &str) -> Option<u64> {
    for line in stdout.lines().chain(stderr.lines()) {
        if label == "eval time" && line.contains("prompt eval time") {
            continue;
        }
        if !line.contains(label) {
            continue;
        }
        let after = line.split("ms /").nth(1)?;
        let runs: String = after
            .trim_start()
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        return runs.parse().ok();
    }
    None
}

/// Same line shape, the trailing `... tokens per second)` float.
fn perf_tps(stdout: &str, stderr: &str, label: &str) -> Option<f64> {
    for line in stdout.lines().chain(stderr.lines()) {
        if label == "eval time" && line.contains("prompt eval time") {
            continue;
        }
        if !line.contains(label) {
            continue;
        }
        let idx = line.find("tokens per second)")?;
        let before = &line[..idx];
        let num: String = before
            .chars()
            .rev()
            .take_while(|c| c.is_ascii_digit() || *c == '.')
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        return num.parse().ok();
    }
    None
}

/// Cut the first `<svg` … last `</svg>` span, if one exists.
fn extract_svg(raw: &str) -> Option<String> {
    let start = raw.find("<svg")?;
    let end = raw.rfind("</svg>")? + "</svg>".len();
    if end <= start {
        return None;
    }
    Some(raw[start..end].to_owned())
}

/// The artifact's structural self-check against the R2 hostile-input spec —
/// NOT the authoritative gate (that is the mint-side sanitizer).
fn gate_selfcheck(svg: &str) -> SelfCheck {
    let mut refusals: Vec<String> = Vec::new();
    let mut tags: BTreeSet<String> = BTreeSet::new();

    if svg.len() > 128 * 1024 {
        refusals.push(format!("byte cap: {} > 128 KiB", svg.len()));
    }
    let mut depth: usize = 0;
    let mut nodes: usize = 0;
    let bytes = svg.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            if svg[i..].starts_with("<!--") {
                let skip = svg[i..].find("-->").map_or(svg.len() - i, |p| p + 3);
                i += skip;
                continue;
            }
            if svg[i..].starts_with("<?") || svg[i..].starts_with("<!") {
                let skip = svg[i..].find('>').map_or(svg.len() - i, |p| p + 1);
                i += skip;
                continue;
            }
            let close = svg[i..].find('>').unwrap_or(svg.len() - i);
            let inner = &svg[i + 1..i + close];
            let is_end = inner.starts_with('/');
            let name = inner
                .trim_start_matches('/')
                .split(|c: char| c.is_whitespace() || c == '>' || c == '/')
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            if !name.is_empty() {
                nodes += 1;
                if nodes > 4096 {
                    refusals.push("node cap: > 4096".to_owned());
                    break;
                }
                if is_end {
                    depth = depth.saturating_sub(1);
                } else {
                    if !inner.ends_with('/') {
                        depth += 1;
                        if depth > 32 {
                            refusals.push("depth cap: > 32".to_owned());
                            break;
                        }
                    }
                    tags.insert(name.clone());
                    if !ALLOWED_ELEMENTS.contains(&name.as_str()) {
                        refusals.push(format!("element not in the allowlist: <{name}>"));
                    }
                }
            }
            i += close + 1;
        } else {
            i += 1;
        }
    }
    let lower = svg.to_ascii_lowercase();
    for hostile in [
        "<script",
        "<image",
        "<foreignobject",
        "xlink:href=\"http",
        "href=\"http",
        "data:",
        "onload",
        "onclick",
    ] {
        if lower.contains(hostile) {
            refusals.push(format!("hostile content: {hostile}"));
        }
    }
    if !lower.contains("viewbox") {
        refusals.push("missing viewBox (the rasterizer needs the plate)".to_owned());
    }
    SelfCheck {
        ok: refusals.is_empty(),
        tags: tags.into_iter().collect(),
        refusals,
    }
}

#[derive(serde::Serialize)]
struct SelfCheck {
    ok: bool,
    tags: Vec<String>,
    refusals: Vec<String>,
}

/// The closed item-class set's wire words (the canonical tag encoding lives
/// mint-side — the cell consumes the wire word only).
fn class_wire(word: &str) -> Result<&'static str> {
    match word {
        "weapon" | "armor" | "potion" | "scroll" | "material" => Ok(match word {
            "weapon" => "weapon",
            "armor" => "armor",
            "potion" => "potion",
            "scroll" => "scroll",
            _ => "material",
        }),
        other => bail!("unknown class wire word: {other}"),
    }
}

fn blake3_hex(bytes: &[u8]) -> String {
    hex(blake3::hash(bytes).as_bytes())
}

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}
