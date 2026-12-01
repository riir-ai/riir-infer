//! kv-depth-census — plan 640 Phase 0 T0.1 census CLI: one pass per
//! checkpoint over the first N tokens, then the per-full-attention-PAIR
//! angular-similarity table over the captured K/V rows (per position
//! class, fixed cosine histogram), the self-copy drift control, and a
//! BLAKE3-pinned canonical table.
//!
//! ```bash
//! cargo run --release --features kv_depth_census --bin kv-depth-census -- \
//!     ../riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf \
//!     --n 512 --out .benchmarks/kv_depth_census_report.txt
//! ```
//!
//! Determinism (G1): the digest is taken over the canonical payload
//! bytes (fixed precision), so a re-run over the same checkpoint +
//! corpus + window must reproduce it byte-for-byte.
//!
//! REPORT-ONLY + OFFLINE (plan 640's die-loud Phase-0 pre-flight): the
//! lane pools NOTHING — this bin reads the capture and prints a table.
//! The T0.2 pre-registration derives τ_m from the control checkpoint's
//! table BEFORE any league read.
//!
//! Body dispatch mirrors `sink_audit`: gemma2/llama → the dense-body
//! census (true (ℓ, ℓ+1) adjacency — `full_attention_interval` absent
//! from those headers); qwen35 hybrids → ternary-by-dtype (Q2_0/PTQ1_0)
//! or dense, consecutive-FA-slot adjacency (the interval read from the
//! header and disclosed, never inferred).

use std::path::PathBuf;

use anyhow::{Context, Result, bail};

use riir_infer_core::corpus_text::load_corpus_text;
use riir_infer_core::deltanet::effective_rotary_dim;
use riir_infer_core::deltanet::sink_audit::{SinkCensus, run_census, run_census_ternary};
use riir_infer_core::gguf_loader::{
    GgmlType, GgufFile, config_from_gguf_metadata, load_gemma2_f16_direct, load_llama_weights_gguf,
    load_qwen_deltanet_ternary_weights_gguf, load_qwen_deltanet_weights_gguf,
};
use riir_infer_core::kv_depth_census::{
    COS_BIN_EDGES, DepthCensusParams, DepthCensusTable, PositionClass, canonical_payload,
    run_depth_census, table_digest,
};
use riir_infer_core::rope::RopeFreqTable;
use riir_infer_core::tokenizer::{BpeTokenizer, SentencePieceGgufTokenizer};
use riir_infer_core::transformer::sink_audit_dense::run_census_dense;
use riir_infer_core::transformer::{forward_gemma2_f16, forward_llama};
use riir_infer_core::types::Config;

const DEFAULT_CORPUS: &str = "../riir-train/data/chat_probe";
const DEFAULT_N: usize = 512;
const DEFAULT_SINKS: usize = 4;
const DEFAULT_WINDOW: usize = 256;
const DEFAULT_BUCKET: usize = 64;

struct Args {
    model: PathBuf,
    corpus: PathBuf,
    n: usize,
    n_sink: usize,
    recent_window: usize,
    bucket: usize,
    out: Option<PathBuf>,
}

fn parse_args() -> Args {
    let mut a = Args {
        model: PathBuf::new(),
        corpus: PathBuf::from(DEFAULT_CORPUS),
        n: DEFAULT_N,
        n_sink: DEFAULT_SINKS,
        recent_window: DEFAULT_WINDOW,
        bucket: DEFAULT_BUCKET,
        out: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--corpus" => a.corpus = val(&mut it, "corpus").into(),
            "--n" => a.n = val(&mut it, "n").parse().expect("--n <int>"),
            "--sink" => a.n_sink = val(&mut it, "sink").parse().expect("--sink <int>"),
            "--window" => a.recent_window = val(&mut it, "window").parse().expect("--window <int>"),
            "--bucket" => a.bucket = val(&mut it, "bucket").parse().expect("--bucket <int>"),
            "--out" => a.out = Some(val(&mut it, "out").into()),
            other => {
                if a.model.as_os_str().is_empty() && !other.starts_with('-') {
                    a.model = other.into();
                } else {
                    eprintln!("unknown arg {other}");
                    std::process::exit(2);
                }
            }
        }
    }
    if a.model.as_os_str().is_empty() {
        eprintln!(
            "kv-depth-census <model.gguf> [--corpus PATH] [--n N] [--sink K] [--window W] \
             [--bucket B] [--out PATH]"
        );
        std::process::exit(2);
    }
    a
}

fn val(it: &mut impl Iterator<Item = String>, name: &str) -> String {
    it.next()
        .unwrap_or_else(|| panic!("--{name} needs a value"))
}

/// `[bos] + tokens`, refusing a corpus shorter than the window.
fn with_bos(bos: usize, tokens: Vec<usize>, n: usize) -> Result<Vec<usize>> {
    let mut out = Vec::with_capacity(tokens.len() + 1);
    out.push(bos);
    out.extend(tokens);
    if out.len() < n {
        bail!(
            "corpus encodes {} tokens (with BOS) < the census window {n}",
            out.len()
        );
    }
    println!("# tokens: {} encoded incl. BOS={bos} (need {n})", out.len());
    Ok(out)
}

/// The dense-transformer census (llama/gemma2 bodies) — mirrors
/// `sink_audit`'s dense lane. BOS is prepended when the tokenizer has
/// one; the census window N counts it.
fn census_dense(args: &Args, gguf: GgufFile, corpus_text: &str) -> Result<(Config, SinkCensus)> {
    match gguf.architecture() {
        Some("gemma2") => {
            let config = config_from_gguf_metadata(&gguf)?;
            let tok = SentencePieceGgufTokenizer::from_gguf(&gguf)?;
            let tokens = with_bos(tok.bos_id(), tok.encode(corpus_text), args.n)?;
            let weights = load_gemma2_f16_direct(&gguf, &config)?;
            let t1 = std::time::Instant::now();
            let c = run_census_dense(&config, &tokens, args.n, |ctx, cache, tok, pos, cfg| {
                forward_gemma2_f16(ctx, &weights, cache, tok, pos, cfg);
            })
            .map_err(anyhow::Error::msg)
            .context("census pass")?;
            println!(
                "# census pass: {:.1}s (gemma2-f16 body)",
                t1.elapsed().as_secs_f32()
            );
            Ok((config, c))
        }
        Some("llama") => {
            let tok = BpeTokenizer::from_gguf(&gguf)?;
            drop(gguf);
            let tokens = with_bos(tok.bos_id(), tok.encode(corpus_text), args.n)?;
            let (config, weights) = load_llama_weights_gguf(&args.model)?;
            let t1 = std::time::Instant::now();
            let c = run_census_dense(&config, &tokens, args.n, |ctx, cache, tok, pos, cfg| {
                forward_llama(ctx, &weights, cache, tok, pos, cfg);
            })
            .map_err(anyhow::Error::msg)
            .context("census pass")?;
            println!(
                "# census pass: {:.1}s (llama body)",
                t1.elapsed().as_secs_f32()
            );
            Ok((config, c))
        }
        other => bail!("dense census: unsupported architecture {other:?} (gemma2 | llama)"),
    }
}

/// Print the human-readable table summary (the canonical payload rides
/// to `--out` verbatim; the digest pins it).
fn print_table(t: &DepthCensusTable) {
    println!(
        "# depth census: interval={} n_positions={} kv_dim={} n_kv_head={} hd={} bucket={} sink={} window={} pairs={}",
        match t.full_attention_interval {
            Some(v) => v.to_string(),
            None => "none".to_string(),
        },
        t.n_positions,
        t.kv_dim,
        t.n_kv_head,
        t.head_dim,
        t.params.bucket,
        t.params.n_sink,
        t.params.recent_window,
        t.pairs.len(),
    );
    println!(
        "# self-copy drift (max |1-cos(x,x)|): {:.3e} — {}",
        t.self_copy_max_drift,
        if t.self_copy_max_drift <= 1e-12 {
            "SOUND (one fold pass; sqrt round-trip ≈ 1 ULP)"
        } else {
            "INDICTS THE INSTRUMENT — do not credit pair similarities"
        }
    );
    println!(
        "# histogram edges: {:?} (bin i = [edge[i], edge[i+1]))",
        COS_BIN_EDGES
    );
    println!(
        "# pair | K sink/recent/middle mean | V sink/recent/middle mean | K>=0.9 frac sink/mid | V>=0.9 frac sink/mid"
    );
    let k09 = COS_BIN_EDGES
        .iter()
        .position(|&e| e >= 0.9)
        .unwrap_or(COS_BIN_EDGES.len() - 1);
    for p in &t.pairs {
        let mean = |rows: &[riir_infer_core::kv_depth_census::SideClassRow; 3],
                    c: PositionClass| { rows[c.idx()].stats.mean_cos() };
        let frac = |rows: &[riir_infer_core::kv_depth_census::SideClassRow; 3],
                    c: PositionClass,
                    edge: usize| rows[c.idx()].stats.frac_at_or_above(edge);
        println!(
            "{:>4}->{:<4} | {:.4} {:.4} {:.4} | {:.4} {:.4} {:.4} | {:.4} {:.4} | {:.4} {:.4}",
            p.layer_a,
            p.layer_b,
            mean(&p.k, PositionClass::Sink),
            mean(&p.k, PositionClass::Recent),
            mean(&p.k, PositionClass::Middle),
            mean(&p.v, PositionClass::Sink),
            mean(&p.v, PositionClass::Recent),
            mean(&p.v, PositionClass::Middle),
            frac(&p.k, PositionClass::Sink, k09),
            frac(&p.k, PositionClass::Middle, k09),
            frac(&p.v, PositionClass::Sink, k09),
            frac(&p.v, PositionClass::Middle, k09),
        );
    }
}

fn main() -> Result<()> {
    let args = parse_args();

    // Body dispatch mirrors sink_audit: the dense loader mis-shapes a
    // PQ2_0 ternary file, so the probe happens before any weight load.
    let probe =
        GgufFile::open(&args.model).with_context(|| format!("open {}", args.model.display()))?;
    // The plan's adjacency premise: the interval is read from the
    // checkpoint HEADER, disclosed, never inferred (`{arch}.
    // full_attention_interval` — the hisa_plan key spelling; None on a
    // dense header means true (ℓ, ℓ+1) adjacency). Read BEFORE the
    // dense body's `drop(gguf)`.
    let interval = probe
        .architecture()
        .and_then(|arch| probe.metadata_u64(&format!("{arch}.full_attention_interval")));
    let corpus_text = load_corpus_text(&args.corpus)
        .with_context(|| format!("load corpus {}", args.corpus.display()))?;

    let (config, census, _body): (Config, SinkCensus, &str) = if matches!(
        probe.architecture(),
        Some("gemma2" | "llama")
    ) {
        let (config, c) = census_dense(&args, probe, &corpus_text)?;
        (config, c, "dense")
    } else {
        let is_ternary = probe
            .tensor_info("token_embd.weight")
            .map(|info| matches!(info.ggml_type, GgmlType::Q2_0 | GgmlType::PTQ1_0))
            .unwrap_or(false);
        let body = if is_ternary { "ternary" } else { "dense" };
        let tokens = {
            let tok = BpeTokenizer::from_gguf(&probe).context("gpt2 BPE tokenizer from gguf")?;
            with_bos(tok.bos_id(), tok.encode(&corpus_text), args.n)?
        };
        let (config, c) = if is_ternary {
            let t0 = std::time::Instant::now();
            let (config, weights) = load_qwen_deltanet_ternary_weights_gguf(&args.model)
                .with_context(|| format!("load (ternary) {}", args.model.display()))?;
            let attn = weights
                .layer_types
                .iter()
                .filter(|&&t| t == riir_infer_core::types::DeltaNetLayerType::Attention)
                .count();
            println!(
                "# model: qwen35 hybrid | body=ternary | layers={} attn_layers={} folded={} | load {:.1}s",
                config.n_layer,
                attn,
                weights.rotation.is_some(),
                t0.elapsed().as_secs_f32()
            );
            let rope_freq = RopeFreqTable::new(config.rope_theta, effective_rotary_dim(&config));
            let t1 = std::time::Instant::now();
            let c = run_census_ternary(&weights, &config, &tokens, &rope_freq, args.n)
                .map_err(anyhow::Error::msg)
                .context("census pass")?;
            println!(
                "# census pass: {:.1}s (ternary body)",
                t1.elapsed().as_secs_f32()
            );
            (config, c)
        } else {
            let t0 = std::time::Instant::now();
            let (config, weights) = load_qwen_deltanet_weights_gguf(&args.model)
                .with_context(|| format!("load {}", args.model.display()))?;
            let attn = weights
                .layer_types
                .iter()
                .filter(|&&t| t == riir_infer_core::types::DeltaNetLayerType::Attention)
                .count();
            println!(
                "# model: qwen35 hybrid | body=dense | layers={} attn_layers={} | load {:.1}s",
                config.n_layer,
                attn,
                t0.elapsed().as_secs_f32()
            );
            let rope_freq = RopeFreqTable::new(config.rope_theta, effective_rotary_dim(&config));
            let t1 = std::time::Instant::now();
            let c = run_census(&weights, &config, &tokens, &rope_freq, args.n)
                .map_err(anyhow::Error::msg)
                .context("census pass")?;
            println!(
                "# census pass: {:.1}s (dense body)",
                t1.elapsed().as_secs_f32()
            );
            (config, c)
        };
        (config, c, body)
    };
    let _ = config; // the census's config — the table carries the geometry

    println!(
        "# header full_attention_interval: {} (pair adjacency: {})",
        match interval {
            Some(v) => v.to_string(),
            None => "none".to_string(),
        },
        if interval.is_some() {
            "consecutive FA slots (hybrid gap)"
        } else {
            "true (l, l+1)"
        }
    );

    let params = DepthCensusParams::from_policy(args.n_sink, args.recent_window, args.bucket);

    let table = run_depth_census(&census.kv, interval, params).map_err(anyhow::Error::msg)?;
    print_table(&table);

    let payload = canonical_payload(&table);
    let digest = blake3::Hash::from_bytes(table_digest(&table));
    println!("blake3(canonical payload): {}", digest.to_hex());

    if let Some(out) = &args.out {
        std::fs::write(out, &payload)
            .with_context(|| format!("write canonical payload {}", out.display()))?;
        println!("# canonical payload: {}", out.display());
    }
    Ok(())
}
