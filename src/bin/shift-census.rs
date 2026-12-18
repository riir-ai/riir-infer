//! The shift-census front (Issue 1324 T1a, `shift_census`).
//!
//! `--self-test` — the fixture battery in-process (the canary vehicle):
//! the whole one-token-shift swap machinery proven hermetically on a tiny
//! seeded hybrid model, plus the needle-builder determinism gates.
//!
//! The real cell — `--gguf <qwen35 GGUF> --corpus <text> --out <path>`
//! `[--body dense|ternary]`: loads the weights (dense default; `--body
//! ternary` loads via `load_qwen_deltanet_ternary_weights_gguf` — a folded
//! Bonsai file needs `bonsai2_hadamard` at the run's build, the loader
//! refuses loud otherwise — the sink_audit posture), tokenizes the corpus +
//! builds the needle set (digest-pinned), runs the census (base capture +
//! determinism repeat + one shift run per full-attention layer + the
//! disarm-inert check), enforces every canary floor, writes the frozen
//! SHIFTC1 artifact and verifies the round trip. Instrument-grade — never a
//! serving path.
//!
//! CPU-cheap by design: the T1a instrument run is the dense 0.8B on one box
//! (m3); the Bonsai-2.5-27B census (bmo, GPU) is the follow-up booking after
//! the instrument passes its gates.

use anyhow::{Context, bail};
use riir_infer_core::deltanet::shift_census::{
    CensusMeta, ShiftVerdict, config_digest, run_census,
};
use riir_infer_core::deltanet::shift_census_fixture::{run_all, run_all_ternary};
use riir_infer_core::gguf_loader::GgufFile;
use riir_infer_core::rope::RopeFreqTable;
use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let mut self_test = false;
    let mut gguf: Option<PathBuf> = None;
    let mut corpus: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut window: usize = 384;
    let mut needles_per_family: usize = 12;
    let mut needle_seed: u64 = 0x1324;
    let mut body_arg: Option<String> = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--self-test" => self_test = true,
            "--gguf" => gguf = Some(PathBuf::from(args.next().context("--gguf needs a path")?)),
            "--corpus" => {
                corpus = Some(PathBuf::from(args.next().context("--corpus needs a path")?))
            }
            "--out" => out = Some(PathBuf::from(args.next().context("--out needs a path")?)),
            "--window" => {
                window = args
                    .next()
                    .context("--window needs a value")?
                    .parse()
                    .context("--window is a number")?
            }
            "--needles-per-family" => {
                needles_per_family = args
                    .next()
                    .context("--needles-per-family needs a value")?
                    .parse()
                    .context("--needles-per-family is a number")?
            }
            "--needle-seed" => {
                needle_seed = args
                    .next()
                    .context("--needle-seed needs a value")?
                    .parse()
                    .context("--needle-seed is a number")?
            }
            "--body" => body_arg = Some(args.next().context("--body needs a value")?.to_string()),
            other => bail!("unknown argument {other}"),
        }
    }

    if self_test {
        let gates = run_all().map_err(|e| anyhow::anyhow!(e))?;
        let ternary = run_all_ternary().map_err(|e| anyhow::anyhow!(e))?;
        // The needle-builder gates need a real tokenizer — only available at
        // the real-cell posture; the hermetic batteries cover the swap
        // machinery (dense + ternary) and the batteries are the --self-test
        // contract.
        for (label, gs) in [("dense", &gates), ("ternary", &ternary)] {
            for g in gs {
                println!(
                    "{} [{}] {} — {}",
                    if g.ok { "PASS" } else { "FAIL" },
                    label,
                    g.name,
                    g.detail
                );
            }
        }
        let failed: Vec<&riir_infer_core::deltanet::shift_census_fixture::GateResult> = gates
            .iter()
            .chain(ternary.iter())
            .filter(|g| !g.ok)
            .collect();
        if !failed.is_empty() {
            bail!("self-test: {} gate(s) FAILED", failed.len());
        }
        println!(
            "self-test: {} dense + {} ternary gates, all PASS (fixture models, seeded fills, no checkpoint)",
            gates.len(),
            ternary.len()
        );
        return Ok(());
    }

    let gguf = gguf.ok_or_else(|| anyhow::anyhow!("--gguf required for the real cell"))?;
    let corpus = corpus.ok_or_else(|| anyhow::anyhow!("--corpus required for the real cell"))?;
    let out = out.ok_or_else(|| anyhow::anyhow!("--out required for the real cell"))?;
    let body_kind = body_arg.unwrap_or_else(|| "dense".to_string());
    if body_kind != "dense" && body_kind != "ternary" {
        bail!("--body must be dense|ternary, got {body_kind}");
    }

    // --- load the weights (per --body) + tokenizer ---
    // A FOLDED ternary file (Bonsai-2.5-27B PQ2_0) needs the bonsai2_hadamard
    // feature at the RUN's build — the loader refuses loud otherwise (the
    // sink_audit posture).
    let (config, weights_dense, weights_ternary) = if body_kind == "ternary" {
        let (c, w) = riir_infer_core::gguf_loader::load_qwen_deltanet_ternary_weights_gguf(&gguf)
            .with_context(|| format!("load ternary weights from {}", gguf.display()))?;
        (c, None, Some(w))
    } else {
        let (c, w) = riir_infer_core::gguf_loader::load_qwen_deltanet_weights_gguf(&gguf)
            .with_context(|| format!("load dense weights from {}", gguf.display()))?;
        (c, Some(w), None)
    };
    let gfile = GgufFile::open(&gguf)?;
    let tokenizer = riir_infer_core::tokenizer::BpeTokenizer::from_gguf(&gfile)?;

    // --- digests (model = whole file, the sink_audit convention) ---
    let model_bytes = std::fs::read(&gguf)?;
    let model_digest = digest_hex(&blake3_hex(&model_bytes));
    drop(model_bytes);
    let corpus_text = riir_infer_core::corpus_text::load_corpus_text(&corpus)?;
    let corpus_tokens = tokenizer.encode(&corpus_text);
    if corpus_tokens.len() < 64 {
        bail!(
            "corpus too small: {} tokens after encoding (need >= 64)",
            corpus_tokens.len()
        );
    }
    let window = window.min(corpus_tokens.len() - 1);
    let corpus_window: Vec<usize> = corpus_tokens[..window].to_vec();
    let corpus_token_bytes: Vec<u8> = corpus_window
        .iter()
        .flat_map(|t| (*t as u32).to_le_bytes())
        .collect();
    let corpus_digest = digest_hex(&blake3_hex(&corpus_token_bytes));

    // --- needles ---
    let needles = riir_infer_core::deltanet::shift_census::build_needles(
        &tokenizer,
        needles_per_family,
        needle_seed,
    );
    let needle_digest = digest_hex(&needles.digest);
    let longest_needle = needles.max_len();
    let max_needle_tokens = needles
        .instances
        .iter()
        .map(|i| i.tokens.len())
        .max()
        .unwrap_or(0);
    if window < max_needle_tokens {
        // The cache/record window is the max of both suites — sized inside
        // run_posture; this print is the disclosure, not a refusal.
        println!(
            "note: needle instances reach {max_needle_tokens} tokens (corpus window {window})"
        );
    }
    let _ = longest_needle;

    // --- the census ---
    let rope_freq = RopeFreqTable::new(
        config.rope_theta,
        riir_infer_core::deltanet::forward::effective_rotary_dim(&config),
    );
    let suites = riir_infer_core::deltanet::shift_census::SuiteTokens {
        corpus: &corpus_window,
        needles: &needles.instances,
    };
    let layer_types = weights_dense
        .as_ref()
        .map(|w| w.layer_types.clone())
        .or_else(|| weights_ternary.as_ref().map(|w| w.layer_types.clone()))
        .expect("one body's weights are loaded");
    let cfg_digest = config_digest(&config, &layer_types);
    let cfg_hex = digest_hex(&cfg_digest);
    let meta = CensusMeta {
        model_path: gguf.display().to_string(),
        model_digest,
        corpus_digest,
        needle_digest,
        config_digest: cfg_hex,
        window,
        body: if body_kind == "ternary" {
            "ternary"
        } else {
            "dense"
        },
    };
    let started = std::time::Instant::now();
    let census = match body_kind.as_str() {
        "dense" => run_census(
            &riir_infer_core::deltanet::shift_census::CensusBody::Dense(
                weights_dense
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("--body dense needs a dense GGUF"))?,
            ),
            &config,
            &rope_freq,
            &suites,
            meta,
        )
        .map_err(|e| anyhow::anyhow!(e))?,
        "ternary" => run_census(
            &riir_infer_core::deltanet::shift_census::CensusBody::Ternary(
                weights_ternary
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("--body ternary needs a ternary GGUF (load_qwen_deltanet_ternary_weights_gguf)"))?,
            ),
            &config,
            &rope_freq,
            &suites,
            meta,
        )
        .map_err(|e| anyhow::anyhow!(e))?,
        other => bail!("--body must be dense|ternary, got {other}"),
    };
    let wall = started.elapsed();

    // --- report ---
    println!(
        "shift-census: base corpus NLL {:.6} | needle exact {:.4} (tight {:.4} deep {:.4}) | needle NLL {:.6}",
        census.base.corpus_pooled_nll,
        census.base.needle_exact,
        census.base.needle_exact_tight,
        census.base.needle_exact_deep,
        census.base.needle_nll,
    );
    println!(
        "canaries: determinism_x2={} score_pass={} fresh_bit_identity={} consumed_is_previous={} disarm_inert={}",
        census.canaries.determinism_x2,
        census.canaries.score_pass,
        census.canaries.fresh_bit_identity,
        census.canaries.consumed_is_previous,
        census.canaries.disarm_inert,
    );
    println!(
        "{:>8} {:>12} {:>12} {:>10} {:>10} {:>12} {:>18}",
        "layer", "dNLL", "needle-NLL", "exact", "base", "exact-drop", "verdict"
    );
    for row in &census.rows {
        println!(
            "{:>8} {:+12.6} {:+12.6} {:>10.4} {:>10.4} {:>12.4} {:>18}",
            row.layer_idx,
            row.corpus_nll_shift - row.corpus_nll_base,
            row.needle_nll_shift - row.needle_nll_base,
            row.needle_exact_shift,
            row.needle_exact_base,
            row.needle_exact_base - row.needle_exact_shift,
            row.verdict.as_str(),
        );
    }
    println!(
        "census wall: {:.1?} (window {window}, {} needles, body dense)",
        wall,
        needles.instances.len()
    );

    // --- artifact + round-trip verify ---
    let artifact_digest = census.write_artifact(&out)?;
    let readback = riir_infer_core::deltanet::shift_census::ShiftCensus::read_artifact(&out)
        .map_err(|e| anyhow::anyhow!(e))?;
    if readback.rows.len() != census.rows.len() {
        bail!("artifact round trip: row count mismatch");
    }
    for (a, b) in readback.rows.iter().zip(census.rows.iter()) {
        let verdict_match = a.verdict == b.verdict;
        let nll_match = (a.corpus_nll_shift - b.corpus_nll_shift).abs() < 1e-15;
        if !verdict_match || !nll_match {
            bail!("artifact round trip: row {} mismatch", a.layer_idx);
        }
    }
    println!(
        "artifact: {} written (payload digest {} bytes {})",
        out.display(),
        artifact_digest
            .iter()
            .map(|b| format!("{b:02x}"))
            .take(8)
            .collect::<String>(),
        std::fs::metadata(&out)?.len(),
    );
    // One frozen read per suite: the artifact IS the frozen read — every
    // reported row lands in it, digests pin model/corpus/needles.
    let refused = census
        .rows
        .iter()
        .filter(|r| r.verdict == ShiftVerdict::RefusedCatastrophic)
        .map(|r| r.layer_idx)
        .collect::<Vec<_>>();
    if !refused.is_empty() {
        println!(
            "catastrophic layers refused (>{:.0?}pp needle exact drop): {:?} — the layer-35 class",
            riir_infer_core::deltanet::shift_census::CATASTROPHIC_DROP * 100.0,
            refused
        );
    }
    Ok(())
}

/// blake3 digest of the bytes (the raw 32-byte value; `digest_hex` renders it).
fn blake3_hex(bytes: &[u8]) -> [u8; 32] {
    *blake3::hash(bytes).as_bytes()
}

/// Lowercase hex for a 32-byte digest.
fn digest_hex(d: &[u8; 32]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}
