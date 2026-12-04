//! Issue 1260 T2.2 — the paired-cell generation harness (the T2
//! pre-registration in `.issues/1260_loop_adapter_consumer_lane.md` is the
//! contract; every pin below is copied from it, never tuned on outputs).
//!
//! Arms: `a` (T = 1 stock), `b<K>` (training-free damped control, K = T),
//! `c<T>` (the trained adapter looped T times). One durable JSONL row per
//! (arm, item), flushed as it lands; a manifest binds the corpus BLAKE3 +
//! the pins; `--resume` skips rows already written and refuses a changed
//! corpus or pin set. Questbench rows are scored here (exact integer
//! match); clippy rows record the extracted code — their verifier (lint
//! absent AND compiles) is the T2.3 scorer's job (it needs cargo per item).
//!
//! ```text
//! qwen38_looped_t2 --model <27B.gguf> --adapter-dir <looped-qwen38-v3.1> \
//!     --state-dir ~/uzu27b/runs/i1260_t2 --arms a,b2,c2,b3,c3 \
//!     --provenance "$(bench_preflight.sh | grep PROVENANCE)" [--resume]
//! ```

use std::collections::HashSet;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use riir_infer_core::deltanet::loop_adapter::{LoopAdapter, LoopConfig};
use riir_infer_core::gguf_loader::GgufFile;
use riir_infer_core::tokenizer::BpeTokenizer;
use riir_infer_gpu::qwen38_dense_cubecl::Qwen38WgpuForward;
use riir_infer_gpu::qwen38_loop_lora::{lane_hybrid_dims, lane_layer_types, Qwen38LoopedSession};
use serde_json::{json, Value};

/// Pre-registered pins (T2 pre-registration, 2026-12-01).
const N_QUEST: usize = 120;
const N_CLIPPY: usize = 80;
const MAX_NEW: usize = 2048;
const CHUNK: usize = 64;
const CTX: usize = 4096;
const PINS: &str = "i1260-t2 v2: quest120+clippy80, chat-template thinking-on, greedy, \
                    max_new 2048, answer after </think>: quest=last integer, clippy=last fenced \
                    block else bare tail. v2 (i1275): the v1 fence premise voided 399/400 stored \
                    clippy rows — the verifier's compile is the parse gate; v1 state dirs refuse \
                    at the manifest check";

struct Args {
    model: PathBuf,
    adapter_dir: PathBuf,
    quest: PathBuf,
    clippy: PathBuf,
    state_dir: PathBuf,
    arms: Vec<Arm>,
    provenance: String,
    resume: bool,
    limit: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    Stock,
    Damped(usize),
    Adapter(usize),
}

impl Arm {
    fn parse(s: &str) -> Result<Self, String> {
        let num = |t: &str| t.parse::<usize>().map_err(|e| format!("arm {s}: {e}"));
        match (s.get(..1), s.get(1..)) {
            (Some("a"), Some("")) => Ok(Self::Stock),
            (Some("b"), Some(k)) => Ok(Self::Damped(num(k)?)),
            (Some("c"), Some(t)) => Ok(Self::Adapter(num(t)?)),
            _ => Err(format!("arm {s}: expected a | b<K> | c<T>")),
        }
    }

    fn tag(self) -> String {
        match self {
            Self::Stock => "a".into(),
            Self::Damped(k) => format!("b{k}"),
            Self::Adapter(t) => format!("c{t}"),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Quest,
    Clippy,
}

struct Item {
    id: String,
    kind: Kind,
    prompt: String,
    expected: Option<String>,
}

fn parse_args() -> Result<Args, String> {
    let home = PathBuf::from(std::env::var_os("HOME").unwrap_or_default());
    let mut a = Args {
        model: home.join("uzu27b/models/qwen3.8-27b-Q4_K_M.gguf"),
        adapter_dir: home.join("uzu27b/models/looped-qwen38-v3.1"),
        quest: home.join("git/riir-train/data/plan333_questbench.jsonl"),
        clippy: home.join("git/riir-train/data/clippy_l4_rlvr.jsonl"),
        state_dir: home.join("uzu27b/runs/i1260_t2"),
        arms: vec![
            Arm::Stock,
            Arm::Damped(2),
            Arm::Adapter(2),
            Arm::Damped(3),
            Arm::Adapter(3),
        ],
        provenance: String::new(),
        resume: false,
        limit: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut val = || it.next().ok_or(format!("{flag} needs a value"));
        match flag.as_str() {
            "--model" => a.model = val()?.into(),
            "--adapter-dir" => a.adapter_dir = val()?.into(),
            "--quest" => a.quest = val()?.into(),
            "--clippy" => a.clippy = val()?.into(),
            "--state-dir" => a.state_dir = val()?.into(),
            "--arms" => {
                a.arms = val()?
                    .split(',')
                    .map(Arm::parse)
                    .collect::<Result<_, _>>()?;
            }
            "--provenance" => a.provenance = val()?,
            "--resume" => a.resume = true,
            // Smoke only: a limited run writes to its own state dir and is
            // never the cell (the manifest records the limit).
            "--limit" => a.limit = Some(val()?.parse().map_err(|e| format!("--limit: {e}"))?),
            other => return Err(format!("unknown flag {other}")),
        }
    }
    Ok(a)
}

fn read_jsonl(path: &Path) -> Result<Vec<Value>, String> {
    let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    std::io::BufReader::new(f)
        .lines()
        .filter(|l| !matches!(l, Ok(t) if t.trim().is_empty()))
        .map(|l| {
            let l = l.map_err(|e| e.to_string())?;
            serde_json::from_str(&l).map_err(|e| format!("{}: {e}", path.display()))
        })
        .collect()
}

/// The pinned item list: first `N_QUEST` questbench rows + first `N_CLIPPY`
/// clippy rows, file order (both files are id-ordered as committed).
fn load_items(a: &Args) -> Result<(Vec<Item>, String), String> {
    // Strings verbatim; numbers (questbench `expected` is a JSON int) by
    // their canonical JSON text — the scorer compares integer strings.
    let str_of = |v: &Value, k: &str| match v.get(k)? {
        Value::String(t) => Some(t.clone()),
        n @ Value::Number(_) => Some(n.to_string()),
        _ => None,
    };
    let mut items = Vec::new();
    for v in read_jsonl(&a.quest)?.into_iter().take(N_QUEST) {
        items.push(Item {
            id: str_of(&v, "item_id").ok_or("quest row without item_id")?,
            kind: Kind::Quest,
            prompt: str_of(&v, "prompt").ok_or("quest row without prompt")?,
            expected: Some(str_of(&v, "expected").ok_or("quest row without expected")?),
        });
    }
    for (i, v) in read_jsonl(&a.clippy)?
        .into_iter()
        .take(N_CLIPPY)
        .enumerate()
    {
        let lint = str_of(&v, "lint").unwrap_or_default();
        items.push(Item {
            id: format!("clippy:{i}:{lint}"),
            kind: Kind::Clippy,
            prompt: str_of(&v, "prompt").ok_or("clippy row without prompt")?,
            expected: None,
        });
    }
    let mut h = blake3::Hasher::new();
    h.update(PINS.as_bytes());
    for it in &items {
        h.update(it.id.as_bytes());
        h.update(&[0]);
        h.update(it.prompt.as_bytes());
        h.update(&[0]);
        h.update(it.expected.as_deref().unwrap_or("").as_bytes());
        h.update(&[0]);
    }
    if let Some(n) = a.limit {
        items.truncate(n);
    }
    Ok((items, h.finalize().to_hex().to_string()))
}

/// Text after the LAST `</think>` (None = the model never closed its
/// thinking — no answer, scored wrong per the pins).
fn after_think(text: &str) -> Option<&str> {
    text.rfind("</think>")
        .map(|i| &text[i + "</think>".len()..])
}

/// Questbench: the last (optionally negative) integer in the answer text.
fn last_integer(s: &str) -> Option<String> {
    let b = s.as_bytes();
    let mut end = None;
    for i in (0..b.len()).rev() {
        if b[i].is_ascii_digit() {
            end = Some(i + 1);
            break;
        }
    }
    let end = end?;
    let mut start = end;
    while start > 0 && b[start - 1].is_ascii_digit() {
        start -= 1;
    }
    if start > 0 && b[start - 1] == b'-' {
        start -= 1;
    }
    Some(s[start..end].to_string())
}

/// Clippy answer: the last fenced code block's body, else — when the model
/// emitted bare code after `</think>` (i1275: the v1 fence premise voided
/// 399/400 stored rows) — the trimmed bare tail. The verifier's compile gate
/// is the parse gate: a prose tail scores Fail, the same class a missing
/// answer scores, so no syntax pass is taken here.
fn clippy_answer(tail: &str) -> Option<String> {
    if let Some(body) = last_fenced(tail) {
        return Some(body);
    }
    let bare = tail.trim();
    if bare.is_empty() {
        None
    } else {
        Some(bare.to_string())
    }
}

/// Clippy: the body of the last fenced code block.
fn last_fenced(s: &str) -> Option<String> {
    let close = s.rfind("```")?;
    let open = s[..close].rfind("```")?;
    let block = &s[open + 3..close];
    let body = block.split_once('\n').map_or(block, |(_, b)| b);
    Some(body.trim_end().to_string())
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

struct Gen {
    prompt_tokens: usize,
    tokens: Vec<u32>,
    hit_cap: bool,
    wall_ms: f64,
}

/// Ingest the prompt (full chunks via `step`, the ragged tail via
/// `step_token`) and greedy-decode to `<|im_end|>` / EOS / the cap.
fn generate(s: &mut Qwen38LoopedSession<'_>, prompt: &[u32], stops: &[u32]) -> Result<Gen, String> {
    let t0 = std::time::Instant::now();
    s.reset()?;
    let chunk = s.chunk_tokens();
    let full = prompt.len() / chunk * chunk;
    let mut logits = Vec::new();
    for c in prompt[..full].chunks_exact(chunk) {
        logits = s.step(c)?;
    }
    for &t in &prompt[full..] {
        logits = s.step_token(t)?;
    }
    let mut out = Vec::new();
    let mut hit_cap = true;
    while out.len() < MAX_NEW {
        let next = argmax(&logits);
        if stops.contains(&next) {
            hit_cap = false;
            break;
        }
        out.push(next);
        logits = s.step_token(next)?;
    }
    Ok(Gen {
        prompt_tokens: prompt.len(),
        tokens: out,
        hit_cap,
        wall_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

/// The done set: (arm, id) pairs already written. The HashSet dedups stored
/// duplicates (the bmo cell appended 6–7× pre-fix, i1275 T1a) so a resumed
/// run re-runs nothing.
fn load_done(rows_path: &Path) -> Result<HashSet<(String, String)>, String> {
    if !rows_path.exists() {
        return Ok(HashSet::new());
    }
    Ok(read_jsonl(rows_path)?
        .iter()
        .filter_map(|v| {
            Some((
                v.get("arm")?.as_str()?.to_string(),
                v.get("id")?.as_str()?.to_string(),
            ))
        })
        .collect())
}

/// The resume gate (i1275 T1a): an item already stored for this arm is never
/// re-run — a resumed run adds zero rows for done items.
fn todo_items<'a>(items: &'a [Item], tag: &str, done: &HashSet<(String, String)>) -> Vec<&'a Item> {
    items
        .iter()
        .filter(|it| !done.contains(&(tag.to_string(), it.id.clone())))
        .collect()
}

/// Exclusive-run lock for a state dir: `run.lock` is created atomically
/// (`create_new`) and removed on Drop. A second process refuses fail-closed —
/// concurrent boots share the in-memory `done` set and race the rows append,
/// which duplicated stored rows 6–7× in the bmo cell (i1275 T1a). A crashed
/// run leaves the lock behind: the refusal names the holder pid and the
/// manual remedy — no liveness probe without a libc dep.
struct StateLock {
    path: PathBuf,
}

impl StateLock {
    fn acquire(dir: &Path) -> Result<Self, String> {
        let path = dir.join("run.lock");
        std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
            .map_err(|e| {
                let holder = std::fs::read_to_string(&path).unwrap_or_default();
                format!(
                    "state dir is held ({}: {holder}) — concurrent runs race the rows \
                     append; if no qwen38_looped_t2 process is alive, remove the lock \
                     file and retry: {e}",
                    path.display()
                )
            })?;
        let epoch = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        std::fs::write(&path, format!("pid={} epoch={epoch}\n", std::process::id()))
            .map_err(|e| format!("lock write: {e}"))?;
        Ok(Self { path })
    }
}

impl Drop for StateLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn run() -> Result<(), String> {
    let a = parse_args()?;
    let (items, corpus_b3) = load_items(&a)?;
    std::fs::create_dir_all(&a.state_dir).map_err(|e| format!("state dir: {e}"))?;
    let _lock = StateLock::acquire(&a.state_dir)?;
    let manifest_path = a.state_dir.join("manifest.json");
    let rows_path = a.state_dir.join("rows.jsonl");
    let manifest = json!({
        "issue": "riir-infer 1260 T2",
        "pins": PINS,
        "corpus_blake3": corpus_b3,
        "n_items": items.len(),
        "limit": a.limit,
        "model": a.model.display().to_string(),
        "adapter_dir": a.adapter_dir.display().to_string(),
        "chunk": CHUNK,
        "ctx": CTX,
    });
    if manifest_path.exists() {
        let old: Value = serde_json::from_str(
            &std::fs::read_to_string(&manifest_path).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("manifest: {e}"))?;
        if old != manifest {
            return Err(format!(
                "manifest mismatch in {} — corpus or pins changed; a changed pin voids the cell \
                 (use a fresh --state-dir)",
                a.state_dir.display()
            ));
        }
        if !a.resume {
            return Err("state dir already holds a run — pass --resume to continue it".into());
        }
    } else {
        std::fs::write(
            &manifest_path,
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .map_err(|e| format!("manifest write: {e}"))?;
    }
    let done = load_done(&rows_path)?;
    let mut rows = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&rows_path)
        .map_err(|e| format!("rows: {e}"))?;

    // The packed-Q4 posture (~17 GB) — the 1260 leg-5 load recipe.
    unsafe {
        std::env::set_var("RIIR_QWEN38_DENSE_MM2D", "0");
        std::env::set_var("RIIR_QWEN38_ATTN_TENSOR", "0");
        std::env::set_var("RIIR_QWEN38_DENSE_MM2D_F16ACT", "0");
    }
    let mut fwd = Qwen38WgpuForward::new(&a.model, CTX, CHUNK)?;
    let gg = GgufFile::open(&a.model).map_err(|e| format!("gguf: {e}"))?;
    let tok = BpeTokenizer::from_gguf(&gg).map_err(|e| format!("tokenizer: {e}"))?;
    let mut stops = vec![tok.eos_id() as u32];
    if let Some(id) = tok.token_to_id("<|im_end|>") {
        stops.push(id as u32);
    }
    let cfg = LoopConfig::from_ckpt_json(
        &std::fs::read_to_string(a.adapter_dir.join("ckpt_200.json"))
            .map_err(|e| format!("ckpt json: {e}"))?,
    )
    .map_err(|e| e.to_string())?;
    let core = cfg.core_start..cfg.core_end;
    let adapter = LoopAdapter::load(
        &a.adapter_dir.join("ckpt_200.safetensors"),
        cfg,
        &lane_layer_types(&fwd.config),
        &lane_hybrid_dims(&fwd.config),
    )
    .map_err(|e| e.to_string())?;

    for arm in &a.arms {
        let tag = arm.tag();
        let todo = todo_items(&items, &tag, &done);
        eprintln!(
            "[t2] arm {tag}: {} / {} items to run",
            todo.len(),
            items.len()
        );
        if todo.is_empty() {
            continue;
        }
        let mut s = match *arm {
            Arm::Stock => Qwen38LoopedSession::new(&mut fwd, None, core.clone(), 1)?,
            Arm::Damped(k) => Qwen38LoopedSession::new_damped(&mut fwd, core.clone(), k)?,
            Arm::Adapter(t) => Qwen38LoopedSession::new(&mut fwd, Some(&adapter), core.clone(), t)?,
        };
        for it in todo {
            let text = format!(
                "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n",
                it.prompt
            );
            let prompt: Vec<u32> = tok.encode(&text).into_iter().map(|t| t as u32).collect();
            let row = if prompt.len() + MAX_NEW > CTX {
                json!({"arm": tag, "id": it.id, "error": "prompt + max_new exceeds ctx",
                       "prompt_tokens": prompt.len(), "correct": false})
            } else {
                let g = generate(&mut s, &prompt, &stops)?;
                let ids: Vec<usize> = g.tokens.iter().map(|&t| t as usize).collect();
                let out = tok.decode(&ids);
                let tail = after_think(&out);
                let (answer, correct) = match it.kind {
                    Kind::Quest => {
                        let ans = tail.and_then(last_integer);
                        let ok = ans.as_deref() == it.expected.as_deref().map(str::trim);
                        (ans, Value::Bool(ok))
                    }
                    Kind::Clippy => (tail.and_then(clippy_answer), Value::Null),
                };
                json!({
                    "arm": tag, "id": it.id,
                    "kind": if it.kind == Kind::Quest { "quest" } else { "clippy" },
                    "prompt_tokens": g.prompt_tokens, "gen_tokens": g.tokens.len(),
                    "hit_cap": g.hit_cap, "closed_think": tail.is_some(),
                    "answer": answer, "expected": it.expected, "correct": correct,
                    "wall_ms": g.wall_ms, "provenance": a.provenance, "text": out,
                })
            };
            writeln!(rows, "{row}").map_err(|e| format!("row write: {e}"))?;
            rows.flush().map_err(|e| format!("row flush: {e}"))?;
            eprintln!(
                "[t2] {tag} {} gen {} correct {}",
                it.id,
                row.get("gen_tokens").unwrap_or(&Value::Null),
                row.get("correct").unwrap_or(&Value::Null)
            );
        }
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("[t2] error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extraction_follows_the_pins() {
        assert_eq!(after_think("x</think> y"), Some(" y"));
        assert_eq!(after_think("no close"), None);
        assert_eq!(last_integer("cells 3 and 12."), Some("12".into()));
        assert_eq!(last_integer("answer: -7"), Some("-7".into()));
        assert_eq!(last_integer("none"), None);
        assert_eq!(
            last_fenced("a ```rust\nfn f() {}\n``` b ```rust\nfn g() {}\n```"),
            Some("fn g() {}".into())
        );
        assert_eq!(Arm::parse("b3"), Ok(Arm::Damped(3)));
        assert_eq!(Arm::parse("a"), Ok(Arm::Stock));
        assert!(Arm::parse("z1").is_err());
        assert!(Arm::parse("").is_err());
    }

    #[test]
    fn clippy_answer_takes_fenced_then_bare() {
        // A fenced block still wins — v1 behavior preserved.
        assert_eq!(
            clippy_answer("x ```rust\nfn f() {}\n``` y"),
            Some("fn f() {}".into())
        );
        // Bare tail: the i1275 defect class (no fences at all — 399/400
        // stored rows voided under v1).
        assert_eq!(clippy_answer(" fn g() {} "), Some("fn g() {}".into()));
        // Empty / whitespace tail → None (the scorer still scores it fail).
        assert_eq!(clippy_answer("   "), None);
        assert_eq!(clippy_answer(""), None);
        // Fenced preferred over trailing prose.
        assert_eq!(
            clippy_answer("```rust\nfn a() {}\n```\nnote."),
            Some("fn a() {}".into())
        );
    }

    #[test]
    fn load_done_dedups_stored_duplicates() {
        let dir = std::env::temp_dir().join(format!("i1275_done_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("rows.jsonl");
        std::fs::write(
            &p,
            concat!(
                r#"{"arm":"a","id":"q1"}"#,
                "\n",
                r#"{"arm":"a","id":"q1"}"#,
                "\n",
                r#"{"arm":"b2","id":"q1"}"#,
                "\n",
            ),
        )
        .unwrap();
        let done = load_done(&p).unwrap();
        assert_eq!(done.len(), 2);
        assert!(done.contains(&("a".into(), "q1".into())));
        assert!(done.contains(&("b2".into(), "q1".into())));
        // The resume gate: zero todo for done (arm, id).
        let items = vec![Item {
            id: "q1".into(),
            kind: Kind::Quest,
            prompt: String::new(),
            expected: None,
        }];
        assert!(todo_items(&items, "a", &done).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn state_lock_is_exclusive_and_released_on_drop() {
        let dir = std::env::temp_dir().join(format!("i1275_lock_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        {
            let _l = StateLock::acquire(&dir).unwrap();
            assert!(StateLock::acquire(&dir).is_err());
        }
        // Drop removed the lock: re-acquirable.
        let l2 = StateLock::acquire(&dir).unwrap();
        drop(l2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
