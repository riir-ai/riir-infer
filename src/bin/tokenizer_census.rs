//! Issue 1360 T4 / T2 front — the tokenizer-fitness census over real GGUF
//! vocabularies (OFFLINE, REPORT-ONLY; the `weight_audit` posture).
//!
//! Loads the GGUF tokenizer METADATA only (vocab + merges + token types —
//! tensors are never read), runs the census (match precision/recall,
//! fertility, token-to-term entropy over the N5 variant relation) against a
//! natural-language corpus slice, and prints the canonical fixed-precision
//! artifact with its BLAKE3 digest.
//!
//! ```text
//! cargo run --release --features text_norm --bin tokenizer-census -- \
//!     --gguf <model.gguf> --corpus <file-or-dir> [--corpus <…>] [--out <artifact.json>]
//! ```
//!
//! Code/identifier text is out of scope (the paper excludes it): when
//! walking a corpus DIR, only `.md`/`.txt` files are read and fenced code
//! blocks inside markdown are stripped. The census is a diagnostic reading,
//! not a bar — GGUF serving tokenizers are generation-facing.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use riir_infer_core::gguf_loader::GgufFile;
use riir_infer_core::text_norm::NormLevel;
use riir_infer_core::tokenizer::BpeTokenizer;
use riir_infer_core::tokenizer_census::{
    CensusRow, canonical_artifact, corpus_digest_of, run_census,
};

fn main() -> Result<()> {
    let mut ggufs: Vec<PathBuf> = Vec::new();
    let mut corpus_paths: Vec<PathBuf> = Vec::new();
    let mut out: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--gguf" => ggufs.push(
                args.next()
                    .context("--gguf needs a path")
                    .map(PathBuf::from)?,
            ),
            "--corpus" => corpus_paths.push(
                args.next()
                    .context("--corpus needs a file or directory")
                    .map(PathBuf::from)?,
            ),
            "--out" => out = Some(PathBuf::from(args.next().context("--out needs a path")?)),
            other => bail!("unknown argument {other:?} (--gguf/--corpus/--out)"),
        }
    }
    if ggufs.is_empty() {
        bail!("no --gguf given (report-only: the census needs a tokenizer)");
    }
    if corpus_paths.is_empty() {
        bail!("no --corpus given");
    }

    // Corpus: collect natural-language docs, strip fenced code blocks.
    let mut files: Vec<PathBuf> = Vec::new();
    for p in &corpus_paths {
        collect_text_files(p, &mut files)?;
    }
    files.sort();
    if files.is_empty() {
        bail!("corpus holds no .md/.txt files");
    }
    let mut corpus_bytes = Vec::new();
    let mut docs: Vec<String> = Vec::new();
    for f in &files {
        let bytes =
            std::fs::read(f).with_context(|| format!("reading corpus file {}", f.display()))?;
        corpus_bytes.extend_from_slice(&bytes);
        let text = String::from_utf8_lossy(&bytes);
        let stripped = strip_fenced_code(&text);
        for para in stripped.split("\n\n") {
            let para = para.trim();
            // Natural-language slice: drop headings and markdown list noise
            // at the paragraph granularity; short fragments add no signal.
            if para.len() >= 80 && !para.starts_with('#') && para.chars().any(|c| c == ' ') {
                docs.push(para.to_string());
            }
        }
    }
    if docs.is_empty() {
        bail!("corpus produced no natural-language paragraphs");
    }
    let corpus_digest = corpus_digest_of(&corpus_bytes);
    println!(
        "corpus: {} file(s), {} doc(s), digest {}",
        files.len(),
        docs.len(),
        &corpus_digest[..16]
    );

    // Tokenizers: GGUF metadata only.
    let mut rows: Vec<CensusRow> = Vec::new();
    for gguf_path in &ggufs {
        let gguf = GgufFile::open(gguf_path)
            .with_context(|| format!("opening {}", gguf_path.display()))?;
        let model = gguf.metadata_string("tokenizer.ggml.model").unwrap_or("?");
        if model != "gpt2" {
            bail!(
                "{}: tokenizer.ggml.model = {model:?} — this front reads gpt2-family BPE \
                 vocabularies only",
                gguf_path.display()
            );
        }
        let tokenizer = BpeTokenizer::from_gguf(&gguf)
            .with_context(|| format!("loading BPE vocab from {}", gguf_path.display()))?;
        // Both arms per tokenizer — the N0 → N5 recall delta is the paper's
        // story (raw pipeline vs normalized reading; the pair universe is
        // N5-fixed so the two rows are directly comparable).
        for level in [NormLevel::N0, NormLevel::N5] {
            let report = run_census(&tokenizer, &docs, level);
            println!(
                "{} [{:?}]: vocab {} tokens, {} docs, {} pairs, hits {}",
                gguf_path.display(),
                level,
                tokenizer.vocab_size(),
                report.row.docs,
                report.row.pairs,
                report.row.hits
            );
            rows.push(report.row);
        }
    }

    let (json, digest) = canonical_artifact(&rows, &corpus_digest);
    println!("artifact: {json}");
    println!("blake3: {digest}");
    if let Some(out_path) = out {
        std::fs::write(&out_path, json.as_bytes())
            .with_context(|| format!("writing {}", out_path.display()))?;
        println!("written: {}", out_path.display());
    }
    Ok(())
}

/// Recursively collect `.md`/`.txt` files (code/identifier corpora are out
/// of scope — the paper excludes code).
fn collect_text_files(path: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if path.is_file() {
        let matches = path
            .extension()
            .is_some_and(|e| e == "md" || e == "txt" || e == "markdown");
        if matches {
            out.push(path.to_path_buf());
        }
        return Ok(());
    }
    let mut entries: Vec<PathBuf> = Vec::new();
    for entry in
        std::fs::read_dir(path).with_context(|| format!("reading dir {}", path.display()))?
    {
        let entry = entry.with_context(|| format!("walking dir {}", path.display()))?;
        entries.push(entry.path());
    }
    entries.sort();
    for p in entries {
        if p.is_dir() {
            // Target dirs and dot-dirs are never corpus.
            let skip = p
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|name| name.starts_with('.') || name == "target");
            if skip {
                continue;
            }
            collect_text_files(&p, out)?;
        } else {
            collect_text_files(&p, out)?;
        }
    }
    Ok(())
}

/// Strip fenced code blocks (``` … ```) — the census's natural-language
/// scoping rule for markdown corpora.
fn strip_fenced_code(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_fence = false;
    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            in_fence = !in_fence;
            out.push('\n');
            continue;
        }
        if !in_fence {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}
