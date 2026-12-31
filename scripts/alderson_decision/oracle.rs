//! Decision oracle: upstream's own engine, one event at a time, one process.
//! Not built here: copy into `rust/aldersond/src/bin/` of an upstream checkout at
//! a50e14e5, set ORT_DYLIB_PATH, `cargo build --release --bin oracle`.
//! usage: oracle <bundle> <events.jsonl> <out.jsonl> [intra_threads=4]
#![allow(dead_code)]
#[path = "../engine.rs"]
mod engine;
#[path = "../hooks.rs"]
mod hooks;
#[path = "../sql_guard.rs"]
mod sql_guard;
#[path = "../waf_lexers.rs"]
mod waf_lexers;

use anyhow::{anyhow, Context, Result};
use mimalloc::MiMalloc;
use serde::Deserialize;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

#[derive(Deserialize)]
struct Op {
    op: String,
}
#[derive(Deserialize)]
struct Feedback {
    tenant_id: String,
    surface: String,
    is_false_positive: bool,
    entity_id: Option<String>,
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        return Err(anyhow!("usage: oracle <bundle> <events.jsonl> <out.jsonl> [threads]"));
    }
    let threads: usize = a.get(4).map(|s| s.parse()).transpose()?.unwrap_or(4);
    let sc = engine::AldersonSidecar::load(Path::new(&a[1]), "default", threads, 1, true, None)?;
    let rd = BufReader::new(File::open(&a[2])?);
    let mut out = BufWriter::new(File::create(&a[3])?);
    for (i, line) in rd.lines().enumerate() {
        let line = line?;
        let op: Op = serde_json::from_str(&line).with_context(|| format!("line {}", i + 1))?;
        let js = match op.op.as_str() {
            "score" => {
                let req: engine::ScoreEventRequest = serde_json::from_str(&line)?;
                if req.ts.is_none() {
                    return Err(anyhow!("line {}: ts missing", i + 1));
                }
                serde_json::to_string(&sc.score_event(&req)?)?
            }
            "feedback" => {
                let f: Feedback = serde_json::from_str(&line)?;
                serde_json::to_string(&sc.record_feedback(
                    &f.tenant_id, &f.surface, f.is_false_positive, f.entity_id.as_deref(),
                ))?
            }
            o => return Err(anyhow!("line {}: op {o}", i + 1)),
        };
        out.write_all(js.as_bytes())?;
        out.write_all(b"\n")?;
    }
    out.flush()?;
    Ok(())
}
