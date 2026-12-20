//! Issue 1348 T1 — corpus doc exporter for the suffix-table census.
//!
//! Reads the T5.4 static chat corpus (`../riir-train/data/chat_probe`,
//! HuggingFace `datasets` page JSON), formats every conversation with the
//! league model's qwen3 chat template shape (the SAME template the Bench
//! 895 driver prompts with, so the fitted table sees the serving
//! distribution), tokenizes with the league model's own BPE (from the GGUF
//! metadata) and writes one token-ID document per line for the
//! out-of-tree `../engramer-rs` fit driver (`examples/fit_export.rs`).
//!
//! The exporter is tokenizer-only (no forward); it carries the census
//! posture's required-features anyway so a default build skips it loudly
//! (the green-zero law) and the whole census lane builds under one
//! feature set.
//!
//! Usage:
//!   cargo run --release --features deltanet_ternary_inference,bonsai2_hadamard \
//!     --bin i1348_corpus_docs -- --gguf ../riir-train/data/Ternary-Bonsai-2-27B-PQ2_0.gguf \
//!     --corpus-dir ../riir-train/data/chat_probe --out .raw/issue1348/docs.tsv

use anyhow::Context;
use riir_infer_core::gguf_loader::GgufFile;
use riir_infer_core::tokenizer::BpeTokenizer;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

struct Args {
    gguf: PathBuf,
    corpus_dir: PathBuf,
    out: PathBuf,
}

fn parse_args() -> anyhow::Result<Args> {
    let args: Vec<String> = std::env::args().collect();
    let mut a = Args {
        gguf: PathBuf::new(),
        corpus_dir: PathBuf::from("../riir-train/data/chat_probe"),
        out: PathBuf::from(".raw/issue1348/docs.tsv"),
    };
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--gguf" => a.gguf = args[i + 1].clone().into(),
            "--corpus-dir" => a.corpus_dir = args[i + 1].clone().into(),
            "--out" => a.out = args[i + 1].clone().into(),
            other => anyhow::bail!("unknown arg {other} (see the module doc)"),
        }
        i += 2;
    }
    anyhow::ensure!(!a.gguf.as_os_str().is_empty(), "--gguf is required");
    Ok(a)
}

/// The qwen3 turn shape the Bench 895 driver prompts with. Corpus docs are
/// formatted with the same template so table keys live in the serving
/// distribution; the census prompts themselves are NOT in the corpus.
fn format_conversation(messages: &[serde_json::Value]) -> String {
    let mut doc = String::new();
    for msg in messages {
        let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        let content = msg
            .get("content")
            .and_then(|c| c.as_str())
            .unwrap_or_default();
        doc.push_str("<|im_start|>");
        doc.push_str(role);
        doc.push('\n');
        doc.push_str(content);
        doc.push_str("<|im_end|>\n");
    }
    // Close at an assistant open: the serving shape the drafter drafts from.
    doc.push_str("<|im_start|>assistant\n");
    doc
}

fn main() -> anyhow::Result<()> {
    let args = parse_args()?;
    let gguf = GgufFile::open(&args.gguf)?;
    let tok = BpeTokenizer::from_gguf(&gguf).context("gpt2 BPE tokenizer from gguf")?;

    let mut pages: Vec<PathBuf> = std::fs::read_dir(&args.corpus_dir)
        .with_context(|| format!("read {}", args.corpus_dir.display()))?
        .filter_map(|e| {
            let p = e.ok()?.path();
            (p.extension().is_some_and(|x| x == "json")).then_some(p)
        })
        .collect();
    pages.sort();
    anyhow::ensure!(
        !pages.is_empty(),
        "no page_*.json under {}",
        args.corpus_dir.display()
    );

    if let Some(parent) = args.out.parent()
        && (!parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut out = BufWriter::with_capacity(1 << 20, std::fs::File::create(&args.out)?);
    let (mut docs, mut total_tokens, mut total_chars) = (0usize, 0u64, 0u64);
    for page in &pages {
        let raw =
            std::fs::read_to_string(page).with_context(|| format!("read {}", page.display()))?;
        let page_json: serde_json::Value =
            serde_json::from_str(&raw).with_context(|| format!("parse {}", page.display()))?;
        let rows = page_json
            .get("rows")
            .and_then(|r| r.as_array())
            .context("page has no rows array")?;
        for row in rows {
            let messages = row
                .get("row")
                .and_then(|r| r.get("messages"))
                .and_then(|m| m.as_array())
                .context("row has no messages array")?;
            if messages.is_empty() {
                continue;
            }
            let doc = format_conversation(messages);
            total_chars += doc.len() as u64;
            let ids = tok.encode(&doc);
            if ids.len() < 8 {
                continue;
            }
            for (i, id) in ids.iter().enumerate() {
                if i > 0 {
                    out.write_all(b" ")?;
                }
                write!(out, "{id}")?;
            }
            out.write_all(b"\n")?;
            docs += 1;
            total_tokens += ids.len() as u64;
        }
    }
    out.flush()?;
    println!(
        "[1348] corpus: {} pages -> {} docs, {} tokens, {} chars; vocab={}",
        pages.len(),
        docs,
        total_tokens,
        total_chars,
        tok.vocab_size()
    );
    println!("[1348] docs.tsv: {}", args.out.display());
    Ok(())
}
