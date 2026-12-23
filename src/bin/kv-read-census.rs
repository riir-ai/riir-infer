//! kv-read-census — the Issue-1356 T1 front: the KV layer-READING census's
//! capture + identity-control cell over a frozen checkpoint.
//!
//! ```bash
//! cargo run --release --features kv_read_census --bin kv-read-census -- \
//!     ../riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf \
//!     --corpus <text> --n 512 --out .benchmarks/i1356_t1/kvread1.txt
//! cargo run --release --features kv_read_census --bin kv-read-census -- --self-test
//! ```
//!
//! The run: two teacher-forced passes over the SAME corpus slice (the
//! plain forward vs the census posture — window-sized cache + the armed
//! Q capture), paired f64 golden NLLs, the identity gate
//! (mean |Δnll| ≤ 1e-4 — the `spike_census_t3_kv_ab` G0 pattern), then
//! the capture summary and the KVREAD1 canonical payload with its
//! BLAKE3 pin. **A failed identity gate refuses the run LOUD** (exit 1):
//! the instrument is indicted, never the checkpoint.
//!
//! Scope: qwen3.5-hybrid bodies (dense + ternary) — the issue's first
//! cell class. The dense-transformer bodies (gemma2/llama) refuse with
//! a typed message in T1.

use std::path::PathBuf;

use anyhow::{Context, Result, bail};

use riir_infer_core::corpus_text::load_corpus_text;
use riir_infer_core::deltanet::effective_rotary_dim;
use riir_infer_core::gguf_loader::{
    GgmlType, GgufFile, load_qwen_deltanet_ternary_weights_gguf, load_qwen_deltanet_weights_gguf,
};
use riir_infer_core::kv_read_census::{
    IDENTITY_TOLERANCE, IdentityReport, KVREAD1_MAGIC, LayerNormRow, ReadCensusBody,
    ReadCensusReport, attn_prob_row_from_rows, canonical_payload, fa_layers, identity_gate,
    run_identity_pair, summarize,
};
use riir_infer_core::rope::RopeFreqTable;
use riir_infer_core::tokenizer::BpeTokenizer;

const DEFAULT_CORPUS: &str = "../riir-train/data/chat_probe";
const DEFAULT_N: usize = 512;

struct Args {
    model: PathBuf,
    corpus: PathBuf,
    n: usize,
    out: Option<PathBuf>,
}

fn parse_args() -> Result<Args> {
    let mut a = Args {
        model: PathBuf::from("../riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf"),
        corpus: PathBuf::from(DEFAULT_CORPUS),
        n: DEFAULT_N,
        out: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(f) = it.next() {
        let mut val = |name: &str| -> String {
            it.next()
                .unwrap_or_else(|| panic!("--{name} needs a value"))
        };
        match f.as_str() {
            "--n" => a.n = val("n").parse().unwrap(),
            "--corpus" => a.corpus = val("corpus").into(),
            "--out" => a.out = Some(val("out").into()),
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            other if other.starts_with('-') => bail!("unknown arg {other}"),
            other => a.model = other.into(),
        }
    }
    Ok(a)
}

fn print_help() {
    println!(
        "kv-read-census <model.gguf> [--corpus PATH] [--n N] [--out FILE] | --self-test\n\n\
         Issue 1356 T1: the KV layer-READING census's capture + identity cell\n\
         over the first N tokens (full-attention layers only). Two teacher-forced\n\
         passes (plain vs census posture), paired f64 golden NLLs, the identity\n\
         gate (mean |dnll| <= 1e-4), then the KVREAD1 payload + BLAKE3. A failed\n\
         identity refuses the run loud: the INSTRUMENT is indicted, never the\n\
         checkpoint.\n\n\
         --self-test: the hermetic fixture battery (no model)."
    );
}

// ── the hermetic fixture battery (no model) ────────────────────────────

fn self_test() -> Result<()> {
    let mut failed = 0usize;
    let mut check = |name: &str, ok: bool| {
        if ok {
            println!("self-test: {name} ok");
        } else {
            eprintln!("self-test: {name} FAILED");
            failed += 1;
        }
    };

    // 1. The map reader: uniform scores → 1/n each, deterministic ×2.
    let q = [1.0f32, 1.0, 1.0, 1.0];
    let mut keys = Vec::new();
    for _ in 0..3 {
        keys.extend_from_slice(&q);
    }
    let mut s1 = Vec::new();
    let mut d1 = Vec::new();
    let mut s2 = Vec::new();
    let mut d2 = Vec::new();
    let hd = q.len();
    let r1 = attn_prob_row_from_rows(&q, &keys, 2, hd, 0, hd, 10.0, &mut s1, &mut d1);
    let r2 = attn_prob_row_from_rows(&q, &keys, 2, hd, 0, hd, 10.0, &mut s2, &mut d2);
    let uniform_ok = r1.is_ok()
        && r2.is_ok()
        && d1.len() == 3
        && d1
            .iter()
            .zip(d2.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
        && d1.iter().all(|p| (p - 1.0 / 3.0).abs() < 1e-12)
        && ((d1.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    check("attn_prob_row uniform + determinism", uniform_ok);

    // 2. The dominant-key known answer.
    let q = [1.0f32];
    let keys = vec![1.0f32, 0.0, 0.0];
    let mut s = Vec::new();
    let mut d = Vec::new();
    let dom_ok = attn_prob_row_from_rows(&q, &keys, 2, 1, 0, 1, 10.0, &mut s, &mut d).is_ok()
        && d[0] > 0.999;
    check("attn_prob_row dominant key", dom_ok);

    // 3. Torn/NaN refusals.
    let q_nan = [f32::NAN];
    let keys = vec![1.0f32];
    let mut s3 = Vec::new();
    let mut d3 = Vec::new();
    let refuse_ok = attn_prob_row_from_rows(&q, &keys, 2, 1, 0, 1, 10.0, &mut s3, &mut d3).is_err()
        && attn_prob_row_from_rows(&q_nan, &keys, 0, 1, 0, 1, 10.0, &mut s3, &mut d3).is_err();
    check("attn_prob_row torn/NaN refusals", refuse_ok);

    // 4. The identity gate: identical pass / over-bar fail / refusals.
    let plain = vec![1.0f64, 2.0, 3.0, 4.0];
    let r = identity_gate(&plain, &plain, IDENTITY_TOLERANCE);
    let over: Vec<f64> = plain.iter().map(|v| v + 1e-3).collect();
    let gate_ok = r
        .as_ref()
        .is_ok_and(|g| g.passed && g.mean_abs_delta == 0.0)
        && identity_gate(&plain, &over, IDENTITY_TOLERANCE).is_ok_and(|g| !g.passed)
        && identity_gate(&plain, &plain[..3], IDENTITY_TOLERANCE).is_err()
        && identity_gate(&[], &[], IDENTITY_TOLERANCE).is_err();
    check("identity_gate verdicts + refusals", gate_ok);

    // 5. The canonical payload: deterministic + content-sensitive.
    let report = fixture_report();
    let a = canonical_payload(&report);
    let b = canonical_payload(&fixture_report());
    let mut c = fixture_report();
    c.identity.passed = false;
    let payload_ok = a == b && a.starts_with(KVREAD1_MAGIC) && a != canonical_payload(&c);
    check("canonical_payload determinism", payload_ok);

    if failed == 0 {
        println!("self-test: ALL PASS");
        Ok(())
    } else {
        bail!("self-test: {failed} fixture arm(s) FAILED")
    }
}

fn fixture_report() -> ReadCensusReport {
    ReadCensusReport {
        n_positions: 8,
        attn_layers: vec![2, 6],
        n_head: 4,
        n_kv_head: 2,
        head_dim: 16,
        kv_dim: 32,
        identity: IdentityReport {
            scored: 8,
            plain_mean_nll: 3.25,
            census_mean_nll: 3.25,
            mean_abs_delta: 0.0,
            max_abs_delta: 0.0,
            tolerance: IDENTITY_TOLERANCE,
            passed: true,
        },
        per_layer: vec![
            LayerNormRow {
                layer: 2,
                k_l2_mean: 4.5,
                v_l2_mean: 3.5,
            },
            LayerNormRow {
                layer: 6,
                k_l2_mean: 5.5,
                v_l2_mean: 4.5,
            },
        ],
    }
}

// ── the real cell ──────────────────────────────────────────────────────

fn main() -> Result<()> {
    if std::env::args().any(|a| a == "--self-test") {
        return self_test();
    }
    let args = parse_args()?;

    // Body dispatch FIRST (the sink_audit law: the dense loader mis-shapes
    // a PQ2_0 ternary file). T1's identity lane covers the qwen3.5-hybrid
    // bodies; the dense-transformer bodies refuse typed.
    let probe =
        GgufFile::open(&args.model).with_context(|| format!("open {}", args.model.display()))?;
    if matches!(probe.architecture(), Some("gemma2" | "llama")) {
        bail!(
            "kv-read-census T1: the dense-transformer body {:?} is not wired — \
             the identity lane covers the qwen3.5-hybrid bodies (dense | ternary)",
            probe.architecture()
        );
    }
    let is_ternary = probe
        .tensor_info("token_embd.weight")
        .map(|info| matches!(info.ggml_type, GgmlType::Q2_0 | GgmlType::PTQ1_0))
        .unwrap_or(false);

    let corpus_text = load_corpus_text(&args.corpus)
        .with_context(|| format!("load corpus {}", args.corpus.display()))?;
    let tokens = {
        let tok = BpeTokenizer::from_gguf(&probe).context("gpt2 BPE tokenizer from gguf")?;
        tok.encode(&corpus_text)
    };
    if tokens.len() < args.n + 1 {
        bail!(
            "corpus encodes {} tokens < the identity window {} (n scored predictions need n+1 tokens)",
            tokens.len(),
            args.n
        );
    }
    println!(
        "# corpus: {} | {} tokens encoded (need {}) | body={}",
        args.corpus.display(),
        tokens.len(),
        args.n + 1,
        if is_ternary { "ternary" } else { "dense" }
    );

    let t0 = std::time::Instant::now();
    // Each branch owns its weights (the body enum borrows them for the
    // pair's two passes) and returns the owned report.
    let report = if is_ternary {
        let (config, weights) = load_qwen_deltanet_ternary_weights_gguf(&args.model)
            .with_context(|| format!("load (ternary) {}", args.model.display()))?;
        println!(
            "# model: qwen35 hybrid | body=ternary | layers={} fa_layers={} heads={} kv_heads={} hd={} folded={}",
            config.n_layer,
            fa_layers(&weights.layer_types).len(),
            config.n_head,
            config.n_kv_head,
            config.head_dim,
            weights.rotation.is_some()
        );
        let rope_freq = RopeFreqTable::new(config.rope_theta, effective_rotary_dim(&config));
        let (read, identity) = run_identity_pair(
            &ReadCensusBody::Ternary(&weights),
            &config,
            &rope_freq,
            &tokens,
            args.n,
        )
        .map_err(anyhow::Error::msg)
        .context("identity pair")?;
        println!(
            "# identity pair: {:.1}s (plain + census passes)",
            t0.elapsed().as_secs_f32()
        );
        summarize(&read, &identity).map_err(anyhow::Error::msg)?
    } else {
        let (config, weights) = load_qwen_deltanet_weights_gguf(&args.model)
            .with_context(|| format!("load {}", args.model.display()))?;
        println!(
            "# model: qwen35 hybrid | body=dense | layers={} fa_layers={} heads={} kv_heads={} hd={}",
            config.n_layer,
            fa_layers(&weights.layer_types).len(),
            config.n_head,
            config.n_kv_head,
            config.head_dim
        );
        let rope_freq = RopeFreqTable::new(config.rope_theta, effective_rotary_dim(&config));
        let (read, identity) = run_identity_pair(
            &ReadCensusBody::Dense(&weights),
            &config,
            &rope_freq,
            &tokens,
            args.n,
        )
        .map_err(anyhow::Error::msg)
        .context("identity pair")?;
        println!(
            "# identity pair: {:.1}s (plain + census passes)",
            t0.elapsed().as_secs_f32()
        );
        summarize(&read, &identity).map_err(anyhow::Error::msg)?
    };

    // The gate decides the run: a miss is the instrument's indictment.
    let identity = &report.identity;
    println!(
        "# identity: scored={} plain_nll={:.9} census_nll={:.9} mean_abs_delta={:.9} \
         max_abs_delta={:.9} tolerance={:.1e} -> {}",
        identity.scored,
        identity.plain_mean_nll,
        identity.census_mean_nll,
        identity.mean_abs_delta,
        identity.max_abs_delta,
        identity.tolerance,
        if identity.passed { "PASS" } else { "FAIL" }
    );
    if !identity.passed {
        bail!(
            "IDENTITY GATE FAILED: mean |dnll| {:.3e} > {:.1e} over {} tokens — \
             the census instrument is indicted (never the checkpoint)",
            identity.mean_abs_delta,
            identity.tolerance,
            identity.scored
        );
    }

    for row in &report.per_layer {
        println!(
            "# layer {} k_l2_mean={:.6} v_l2_mean={:.6}",
            row.layer, row.k_l2_mean, row.v_l2_mean
        );
    }

    let payload = canonical_payload(&report);
    let hash = blake3::hash(payload.as_bytes()).to_hex().to_string();
    println!("blake3(canonical payload): {hash}");
    if let Some(out) = args.out.clone() {
        if let Some(dir) = out.parent() {
            std::fs::create_dir_all(dir).with_context(|| format!("mkdir {}", dir.display()))?;
        }
        std::fs::write(&out, &payload).with_context(|| format!("write {}", out.display()))?;
        println!("# payload: {}", out.display());
    }
    Ok(())
}
