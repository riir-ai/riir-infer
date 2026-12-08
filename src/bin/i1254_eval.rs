//! `i1254_eval` — the Plato's-Key cell's P4 driver + P5 eval arms
//! (Issue 1254), staged and resumable like the capture phase. The
//! recipient GGUF's HEADER architecture selects the arm: `llama` = A1
//! (the cross-arch adjudication, Llama-3.2-3B-Base), `qwen35` = A2
//! (the same-architecture in-range control, Ternary-Bonsai-2-27B —
//! needs `--features i1254_fit,deltanet_ternary_inference`).
//!
//! Reads the two capture stores (donor + recipient) under `--state`,
//! joins the paired sets, runs the baseline gate, fits every (ℓA, ℓB)
//! combo in the 22–38% depth band, selects on the VAL split, runs the
//! TEST arms (transfer + controls + ceiling + the report-only extras),
//! and writes the G1 verdict + raw tables under `--out`. Every stage
//! persists its result file first — a killed run resumes from the
//! stage files, never restarts (the owner compute decree).
//!
//! ```bash
//! cargo run --release --bin i1254_eval --features i1254_fit -- \
//!     --recipient /path/Llama-3.2-3B-Base.Q8_0.gguf \
//!     --state .i1254_state/ --out .i1254_out/
//! ```
//!
//! Pre-registered reading rules: `riir_infer_core::i1254_eval` module
//! doc (pinned BEFORE any run — this bin computes, never adjudicates
//! by claim). Not a benchmark: wall clocks are provenance only.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde::Serialize;

use riir_infer_core::gguf_loader::{GgufFile, load_llama_weights_gguf};
use riir_infer_core::i1254_capture::{CaptureRow, CaptureStore, baseline_per_split, join_paired};
use riir_infer_core::i1254_corpus::{MATCH_WINDOW_TOKENS, corpus_digest, load_corpus, relation_of};
#[cfg(feature = "deltanet_ternary_inference")]
use riir_infer_core::i1254_eval::TernarySwapForward;
use riir_infer_core::i1254_eval::{
    ArmItems, ComboVal, DARK_MAX_FACTS, G1Inputs, ItemOutcome, LlamaSwapForward,
    MIN_BASELINE_TRAIN, MIN_TEST_PAIRS, PairedRead, SwapForward, Variant,
    chained_roundtrip_cosine, dark_fact_indices, effective_rank, eval_variant,
    eval_variant_items, fit_combo, g1_verdict, icl_prompt, least_squares_scale,
    mean_cosine_combo, paired_read, rank1_candidates, rank1_rank, read_fit_artifact,
    resolve_eval_facts, select_combo, wilson_lcb, write_fit_artifact, write_json_atomic,
};
use riir_infer_core::tokenizer::BpeTokenizer;

/// The run's sequence budget — the ctx clamp both architecture arms
/// share (the checkpoint's 128k-class context_length never sizes the
/// cache; the dark arm's ICL budget check reads the same number).
const EVAL_CTX: usize = 512;

#[derive(Serialize, Clone, serde::Deserialize)]
struct ArmResult {
    arm: String,
    layer_a: usize,
    layer_b: usize,
    n: usize,
    hits: usize,
    rate: f64,
    wilson_lcb: f64,
}

#[derive(Serialize)]
struct RunReport {
    corpus_digest: String,
    recipient_model: String,
    mode: String,
    pool_train: usize,
    pool_val: usize,
    pool_test: usize,
    rank_effective: usize,
    rank_deviation_from_protocol: bool,
    baseline: Vec<(String, f64)>,
    selected: Option<ComboVal>,
    selected_digest: Option<String>,
    mknn_combo: Option<(usize, usize, f64)>,
    mknn_test: Option<ArmResult>,
    scale_law: Option<(f64, f64)>,
    chained_roundtrip_cosine: Option<f64>,
    arms: Vec<ArmResult>,
    dark: Option<DarkReport>,
    g1: Option<riir_infer_core::i1254_eval::G1Verdict>,
    disclosures: Vec<String>,
}

#[derive(Serialize, serde::Deserialize)]
struct DarkReport {
    n_dark: usize,
    icl_hits: usize,
    rank1_of_n_hits: usize,
    rank1_median: Option<f64>,
    paraphrase: String,
}

fn main() -> Result<()> {
    let res = run();
    if let Err(e) = &res {
        let msg = format!("{e:#}");
        if msg.contains("NEEDS THE TERNARY FEATURE") {
            std::process::exit(3);
        }
    }
    res
}

fn run() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut recipient: Option<String> = None;
    let mut state = PathBuf::from(".i1254_state/");
    let mut out = PathBuf::from(".i1254_out/");
    let mut limit_dark = DARK_MAX_FACTS;
    let mut icl_k = 2usize;
    let mut skip_dark = false;
    let mut dump_items = false;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--recipient" => recipient = Some(args.next().context("--recipient needs a value")?),
            "--state" => state = PathBuf::from(args.next().context("--state needs a value")?),
            "--out" => out = PathBuf::from(args.next().context("--out needs a value")?),
            "--limit-dark" => {
                limit_dark = args
                    .next()
                    .context("--limit-dark needs a value")?
                    .parse()
                    .context("--limit-dark must be an integer")?
            }
            "--icl-k" => {
                icl_k = args
                    .next()
                    .context("--icl-k needs a value")?
                    .parse()
                    .context("--icl-k must be an integer")?
            }
            "--skip-dark" => skip_dark = true,
            "--dump-items" => dump_items = true,
            other => bail!("unknown arg {other:?}"),
        }
    }
    let recipient_path = recipient.context("--recipient PATH (the llama BASE GGUF) is required")?;

    std::fs::create_dir_all(&out)?;
    let t0 = Instant::now();

    let facts = load_corpus().map_err(|e| anyhow::anyhow!("corpus: {e}"))?;
    eprintln!(
        "[p0] corpus: {} facts · digest {}",
        facts.len(),
        corpus_digest()
    );

    // ── stage join ──────────────────────────────────────────────────────
    let donor = CaptureStore::open(&state, "donor").context("donor store")?;
    let recip = CaptureStore::open(&state, "recipient").context("recipient store")?;
    let (train, val, test) = join_paired(&donor, &recip, &facts)?;
    eprintln!(
        "[p1] paired pools: train {} · val {} · test {}",
        train.len(),
        val.len(),
        test.len()
    );
    let rank = effective_rank(train.len())?;
    eprintln!(
        "[p1] effective rank {rank} (protocol 256 adapted by the min-anchor law: {})",
        if rank == 256 {
            "no deviation"
        } else {
            "DEVIATION — rides the report"
        }
    );

    // ── baseline gate (verdict round-1; REFUSAL, never a table) ─────────
    let baseline = baseline_per_split(&recip, &facts)?;
    let mut baseline_rates: Vec<(String, f64)> = Vec::with_capacity(3);
    for (i, name) in ["train", "val", "test"].iter().enumerate() {
        let (hits, total) = baseline[i];
        let rate = if total == 0 {
            0.0
        } else {
            hits as f64 / total as f64
        };
        baseline_rates.push(((*name).to_string(), rate));
        eprintln!("[p2] recipient baseline {name}: {hits}/{total} = {rate:.4}");
    }
    if baseline_rates[0].1 < MIN_BASELINE_TRAIN {
        bail!(
            "BASELINE GATE REFUSAL (recipient): train baseline recall {:.4} < {MIN_BASELINE_TRAIN} \
             — the recipient's direct-prompt recall is broken (tokenizer mismatch / mis-applied \
             rope scaling are the named causes); no transfer table is produced",
            baseline_rates[0].1
        );
    }
    if test.len() < MIN_TEST_PAIRS {
        bail!(
            "POOL GATE REFUSAL: paired test pool {} < MIN_TEST_PAIRS {MIN_TEST_PAIRS} — the G1 \
             arithmetic would read binomial noise; expand the corpus (the named remedy) instead",
            test.len()
        );
    }

    // ── the recipient forward ───────────────────────────────────────────
    let recipient_full = PathBuf::from(&recipient_path);
    let (arch, tok) = {
        let gguf = GgufFile::open(&recipient_full)
            .with_context(|| format!("opening recipient {}", recipient_full.display()))?;
        let arch = gguf.architecture().unwrap_or("unknown").to_string();
        let tok = BpeTokenizer::from_gguf(&gguf).context("recipient BPE tokenizer")?;
        (arch, tok)
    };

    // Exactly one pair is filled; the other stays None.
    #[allow(
        unused_assignments,
        reason = "the match arms fill exactly one pair per architecture; the None init is \n                  the not-taken arm's placeholder"
    )]
    let mut llama_parts: Option<(
        riir_infer_core::types::Config,
        riir_infer_core::llama_layer::LlamaTransformerWeights,
    )> = None;
    #[cfg(feature = "deltanet_ternary_inference")]
    let mut ternary_parts: Option<(
        riir_infer_core::types::Config,
        riir_infer_core::deltanet::QwenDeltaNetTernaryWeights,
    )> = None;
    #[cfg(not(feature = "deltanet_ternary_inference"))]
    let ternary_parts: Option<std::convert::Infallible> = None;

    let mode: &'static str = match arch.as_str() {
        "llama" => {
            let (mut config, weights) =
                load_llama_weights_gguf(&recipient_full).with_context(|| {
                    format!("loading recipient weights {}", recipient_full.display())
                })?;
            // ctx clamp (the capture phase's own law): never the checkpoint's
            // 128k-class context_length.
            config.block_size = EVAL_CTX;
            eprintln!(
                "[p3] recipient (llama): d={} layers={} ctx_clamped={}",
                config.n_embd, config.n_layer, config.block_size
            );
            llama_parts = Some((config, weights));
            "A1"
        }
        "qwen35" => {
            #[cfg(not(feature = "deltanet_ternary_inference"))]
            {
                bail!(
                    "A2 RECIPIENT NEEDS THE TERNARY FEATURE (exit 3): rebuild with \
                     --features i1254_fit,deltanet_ternary_inference — the A2 recipient of \
                     record (Ternary-Bonsai-2-27B PQ2_0) runs the ternary body; a feature-off \
                     build refuses, never a silent skip"
                );
            }
            #[cfg(feature = "deltanet_ternary_inference")]
            {
                use riir_infer_core::gguf_loader::GgmlType;
                use riir_infer_core::gguf_loader::load_qwen_deltanet_ternary_weights_gguf;
                // The ternary body discriminator (sink_audit's law): the
                // globals tensor's dtype decides — before any weight load.
                {
                    let probe = GgufFile::open(&recipient_full)?;
                    let is_ternary = probe
                        .tensor_info("token_embd.weight")
                        .map(|info| matches!(info.ggml_type, GgmlType::Q2_0 | GgmlType::PTQ1_0))
                        .unwrap_or(false);
                    if !is_ternary {
                        bail!(
                            "A2 recipient GGUF body is DENSE — the A2 recipient of record is \
                             the PQ2_0 ternary checkpoint (Ternary-Bonsai-2-27B); a dense \
                             qwen35-architecture file is not this cell's arm"
                        );
                    }
                }
                let (mut config, weights) = load_qwen_deltanet_ternary_weights_gguf(
                    &recipient_full,
                )
                .with_context(|| {
                    format!(
                        "loading recipient weights (ternary) {}",
                        recipient_full.display()
                    )
                })?;
                // Issue-929 clamp: never the model's 128k-class block_size.
                config.block_size = EVAL_CTX;
                eprintln!(
                    "[p3] recipient (ternary): layers={} n_embd={} folded={} vocab={} ctx_clamped={}",
                    config.n_layer,
                    config.n_embd,
                    weights.rotation.is_some(),
                    config.vocab_size,
                    config.block_size
                );
                ternary_parts = Some((config, weights));
                "A2"
            }
        }
        other => bail!(
            "recipient GGUF header architecture is '{other}', expected 'llama' (A1) or \
             'qwen35' (A2) — the architecture law: headers, never filenames"
        ),
    };

    let llama_fwd = llama_parts
        .as_ref()
        .map(|(config, weights)| LlamaSwapForward {
            config,
            weights,
            tok: &tok,
        });
    #[cfg(feature = "deltanet_ternary_inference")]
    let ternary_fwd = ternary_parts
        .as_ref()
        .map(|(config, weights)| TernarySwapForward {
            config,
            weights,
            tok: &tok,
        });
    let fwd: &dyn SwapForward = if let Some(f) = llama_fwd.as_ref() {
        f
    } else {
        #[cfg(feature = "deltanet_ternary_inference")]
        {
            ternary_fwd
                .as_ref()
                .with_context(|| "A2 mode but the ternary forward handle is missing")?
        }
        #[cfg(not(feature = "deltanet_ternary_inference"))]
        {
            let _ = &ternary_parts; // the qwen35 branch already refused loud
            unreachable!("the qwen35 branch refuses loud without the ternary feature");
        }
    };

    let donor_band = donor.read_meta()?.band;
    let recip_band = recip.read_meta()?.band;
    let mut disclosures: Vec<String> = vec![
        "the paper's paraphrase dark-memory check is NAMED-UNAVAILABLE: the corpus carries \n         no paraphrase registry"
            .into(),
        "rank adaptation by the min-anchor law (n ≥ 2r) when the paired pool is short — \n         the effective rank rides the report"
            .into(),
    ];
    if mode == "A1" {
        disclosures.push(
            "Q8_0 recipient weights vs the paper's full precision (no F16 BASE GGUF mirror \n             exists; activations stay f32) — recorded, never silent"
                .into(),
        );
    } else {
        disclosures.push(
            "A2 = the same-architecture in-range control (isolates training variance): the \n             G1 arithmetic is REPORTED under the same pre-registered rules; the verdict of \n             record stays A1's cross-arch adjudication"
                .into(),
        );
    }
    let mut report = RunReport {
        corpus_digest: corpus_digest(),
        recipient_model: recipient_path.clone(),
        mode: mode.to_string(),
        pool_train: train.len(),
        pool_val: val.len(),
        pool_test: test.len(),
        rank_effective: rank,
        rank_deviation_from_protocol: rank != 256,
        baseline: baseline_rates.clone(),
        selected: None,
        selected_digest: None,
        mknn_combo: None,
        mknn_test: None,
        scale_law: None,
        chained_roundtrip_cosine: None,
        arms: Vec::new(),
        dark: None,
        g1: None,
        disclosures: Vec::new(),
    };
    let _ = &donor_band;

    // ── stage fits + val selection (resumable per combo) ────────────────
    let val_dir = out.join("val");
    std::fs::create_dir_all(&val_dir)?;
    let mut vals: Vec<ComboVal> = Vec::new();
    let mut skipped_combos: Vec<String> = Vec::new();
    let vt0 = Instant::now();
    for (slot_b, &lb) in recip_band.iter().enumerate() {
        for (slot_a, &la) in donor_band.iter().enumerate() {
            let path = val_dir.join(format!("{la}_{lb}.json"));
            let skip_path = val_dir.join(format!("{la}_{lb}.skip"));
            let cv = if path.exists() {
                let raw = std::fs::read_to_string(&path)?;
                serde_json::from_str::<ComboVal>(&raw)
                    .with_context(|| format!("resume {}", path.display()))?
            } else if skip_path.exists() {
                // Resume past a previously-typed skip (idempotent): the combo's
                // fit refused for a DATA reason recorded at skip time.
                let reason = std::fs::read_to_string(&skip_path)?;
                eprintln!(
                    "[p4] val (\u{2113}A {la}, \u{2113}B {lb}): SKIPPED (resumed; {})",
                    reason.trim()
                );
                skipped_combos.push(format!("(\u{2113}A {la}, \u{2113}B {lb}): {}", reason.trim()));
                continue;
            } else {
                let fit = match fit_combo(la, lb, slot_a, slot_b, &train) {
                    Ok(f) => f,
                    Err(e) => {
                        // A rank-deficient PAIR is a per-combo data defect (the
                        // paired anchors at this layer pair do not determine a
                        // rotation), not an unusable capture — the same
                        // loud-counted-skip class as join_paired's plane-count
                        // drift, never a whole-grid fatal (the band-bail lesson:
                        // one structurally-possible condition must not make the
                        // A1 verdict unreachable). The marker file makes the
                        // skip survive resume; the disclosure rides the report.
                        let msg = format!("{e:#}");
                        if msg.contains("rank deficient") {
                            std::fs::write(&skip_path, &msg)?;
                            eprintln!(
                                "[p4] val (\u{2113}A {la}, \u{2113}B {lb}): SKIPPED — {msg} · in {:.1?}",
                                vt0.elapsed()
                            );
                            skipped_combos.push(format!("(\u{2113}A {la}, \u{2113}B {lb}): {msg}"));
                            continue;
                        }
                        return Err(e);
                    }
                };
                let digest = write_fit_artifact(&fit, &out)?;
                let eval_facts = resolve_eval_facts(&val, &facts, &tok)?;
                let variant = Variant::transfer(fit.clone());
                let (rate, hits, n) = eval_variant(&variant, &val, &eval_facts, &facts, &tok, fwd)?;
                let cv = ComboVal {
                    layer_a: la,
                    layer_b: lb,
                    rank: fit.rank,
                    n_train: fit.n_train,
                    n_val: n,
                    transfer_rate: rate,
                    procrustes_scaled_residual: fit.procrustes_scaled_residual,
                    pc_energy_a: fit.pc_energy_a,
                    pc_energy_b: fit.pc_energy_b,
                    scale: fit.scale,
                };
                write_json_atomic(&path, &cv)?;
                eprintln!(
                    "[p4] val (ℓA {la}, ℓB {lb}): {hits}/{n} = {rate:.4} · digest {digest} · in {:.1?}",
                    vt0.elapsed()
                );
                cv
            };
            vals.push(cv);
        }
    }
    let sel_idx = select_combo(&vals)?;
    let sel = vals[sel_idx].clone();
    report.selected = Some(sel.clone());
    if !skipped_combos.is_empty() {
        disclosures.push(format!(
            "grid: {} of {} (ℓA,ℓB) combos SKIPPED rank-deficient (loud-counted, the paired anchors do not determine the rotation at those pairs); selection ran on the {} survivors",
            skipped_combos.len(),
            vals.len() + skipped_combos.len(),
            vals.len()
        ));
        for sc in &skipped_combos {
            disclosures.push(format!("skipped combo {sc}"));
        }
    }
    eprintln!(
        "[p5] selected combo (ℓA {}, ℓB {}): val rate {:.4} of {} combos ({} rank-deficient skips)",
        sel.layer_a,
        sel.layer_b,
        sel.transfer_rate,
        vals.len(),
        skipped_combos.len()
    );

    // The selected combo's slots (band lookup — the bands are the stores'
    // own metas; a missing layer refuses loud).
    let slot_a = donor_band
        .iter()
        .position(|&l| l == sel.layer_a)
        .with_context(|| format!("selected donor layer {} not in band", sel.layer_a))?;
    let slot_b = recip_band
        .iter()
        .position(|&l| l == sel.layer_b)
        .with_context(|| format!("selected recipient layer {} not in band", sel.layer_b))?;
    // The artifact files are SLOT-named (write_fit_artifact keys the path
    // from fit.meta.layer_a/b, which carry the band-relative slots since the
    // 9a78754 fix) — the v1 re-capture crashed here reading absolute-named
    // paths that were never written (24_24 vs the on-disk 10_10).
    let fit = read_fit_artifact(&out, slot_a, slot_b)?;
    report.selected_digest = Some(riir_infer_core::i1254_fit::artifact_digest(
        &riir_infer_core::i1254_fit::encode_artifact(&fit).map_err(|e| anyhow::anyhow!("{e}"))?,
    ));

    // ── stage test arms (resumable per arm) ─────────────────────────────
    let arms_dir = out.join("test_arms");
    std::fs::create_dir_all(&arms_dir)?;
    let eval_test = resolve_eval_facts(&test, &facts, &tok)?;

    let run_arm = |name: &str, variant: &Variant| -> Result<ArmResult> {
        let path = arms_dir.join(format!("{name}.json"));
        let items_path = arms_dir.join(format!("{name}_per_item.json"));
        if path.exists() && (!dump_items || items_path.exists()) {
            let raw = std::fs::read_to_string(&path)?;
            let res: ArmResult = serde_json::from_str(&raw)
                .with_context(|| format!("resume {}", path.display()))?;
            if !dump_items {
                return Ok(res);
            }
            // Per-arm resume under --dump-items: the aggregate AND the
            // per-item dump must both persist and agree on n, else the
            // arm re-runs (a dump-only kill never loses the resume law).
            if let Ok(raw_items) = std::fs::read_to_string(&items_path)
                && let Ok(items) = serde_json::from_str::<ArmItems>(&raw_items)
                && items.n == res.n
                && items.items.len() == res.n
            {
                eprintln!("[p6] test {name}: resume aggregate + per-item dump");
                return Ok(res);
            }
        }
        let (rate, hits, n, hits_vec) =
            eval_variant_items(variant, &test, &eval_test, &facts, &tok, fwd)?;
        if dump_items {
            let items = ArmItems {
                arm: name.to_string(),
                n,
                items: test
                    .iter()
                    .zip(hits_vec)
                    .map(|(p, hit)| ItemOutcome {
                        fact_idx: p.fact,
                        hit,
                    })
                    .collect(),
            };
            write_json_atomic(&items_path, &items)?;
        }
        let res = ArmResult {
            arm: name.to_string(),
            layer_a: variant.fit.meta.layer_a as usize,
            layer_b: variant.fit.meta.layer_b as usize,
            n,
            hits,
            rate,
            wilson_lcb: wilson_lcb(hits, n),
        };
        write_json_atomic(&path, &res)?;
        eprintln!(
            "[p6] test {name}: {hits}/{n} = {rate:.4} (LCB {:.4})",
            res.wilson_lcb
        );
        Ok(res)
    };

    let transfer = run_arm("transfer", &Variant::transfer(fit.clone()))?;
    let identity = run_arm("identity", &Variant::identity(&fit))?;
    let random = run_arm("random_rotation", &Variant::random_rotation(&fit)?)?;
    let shuffled = run_arm("shuffled", &Variant::shuffled(fit.clone()))?;

    // The paired offline re-read (Bench 1298's named diagnostic): only
    // meaningful with --dump-items; identity-vs-shuffled is THE named
    // read (the 2 pp inversion), the rest ride as context. The lines go
    // to stderr so the stdout contract holds (the G1 line stays last).
    if dump_items {
        let load_items = |name: &str| -> Result<ArmItems> {
            let raw = std::fs::read_to_string(arms_dir.join(format!("{name}_per_item.json")))
                .with_context(|| format!("per-item dump for {name}"))?;
            serde_json::from_str(&raw).with_context(|| format!("parse {name}_per_item.json"))
        };
        let reads: Vec<PairedRead> = [
            ("identity", "shuffled"),
            ("transfer", "identity"),
            ("transfer", "random_rotation"),
            ("random_rotation", "shuffled"),
        ]
        .iter()
        .map(|(a, b)| paired_read(&load_items(a)?, &load_items(b)?))
        .collect::<Result<Vec<_>>>()?;
        for r in &reads {
            eprintln!(
                "[p6] PAIRED_READ {} vs {}: n {} · a_only {} · b_only {} · mcnemar p {:.4}",
                r.a_arm,
                r.b_arm,
                r.n,
                r.a_only_hit,
                r.b_only_hit,
                r.mcnemar_p_two_sided
            );
        }
        write_json_atomic(&arms_dir.join("paired_re_read.json"), &reads)?;
    }

    // self-swap machinery ceiling: the recipient→recipient fit at ℓB.
    // A1 cross-arch: the (don,rec) swap shape requires equal dims (the fit
    // runs on the original train set, d_a = the donor width; the swapped
    // eval set carries recipient-width keys) — the ceiling is a REPORT-ONLY
    // extra and the G1 verdict reads transfer/identity/random/shuffled
    // only, so the dim-class refusal here SKIPS loud-counted with a resume
    // marker (the v7 lesson at the fit-combo grid) instead of fataling
    // before the G1. The A1-honest recipient self-map ceiling is the
    // follow-up item, not this run's gate.
    let ceiling_path = arms_dir.join("self_swap_ceiling.json");
    let ceiling_skip_path = arms_dir.join("self_swap_ceiling.skip");
    let ceiling = if ceiling_path.exists() {
        let raw = std::fs::read_to_string(&ceiling_path)?;
        serde_json::from_str::<ArmResult>(&raw)?
    } else if ceiling_skip_path.exists() {
        let reason = std::fs::read_to_string(&ceiling_skip_path)?;
        eprintln!("[p6] test self_swap_ceiling: SKIPPED (resumed; {})", reason.trim());
        disclosures.push(format!(
            "self-swap ceiling SKIPPED for this pair (resumed; {})",
            reason.trim()
        ));
        ArmResult {
            arm: "self_swap_ceiling".into(),
            layer_a: sel.layer_b,
            layer_b: sel.layer_b,
            n: 0,
            hits: 0,
            rate: f64::NAN,
            wilson_lcb: f64::NAN,
        }
    } else {
        let ceiling_attempt = || -> Result<ArmResult> {
                let self_fit = fit_combo(sel.layer_b, sel.layer_b, slot_b, slot_b, &train)?;
                // The self fit's recipient side IS the donor side here: build the
                // variant by hand so the donor key comes from the RECIPIENT store
                // (paired.rec_keys at slot_b) — the PairedKeys shape carries both,
                // so a relabeled fit over (rec, rec) planes is the honest shape.
                let mut swapped = test.clone();
                for p in &mut swapped {
                    std::mem::swap(&mut p.don_keys, &mut p.rec_keys);
                }
                let mut self_fit_r = self_fit;
                // The meta carries BAND-RELATIVE slots (the 9a78754 law): every
                // consumer indexes the paired planes with it. The v1 re-capture
                // crashed here with sel.layer_b (absolute 24) into an 11-plane
                // vector — the third site of the absolute-vs-slot class.
                self_fit_r.meta = riir_infer_core::i1254_fit::FitMeta {
                    layer_a: slot_b as u32,
                    layer_b: slot_b as u32,
                };
                let variant = Variant::transfer(self_fit_r);
                let eval_self = resolve_eval_facts(&swapped, &facts, &tok)?;
                let (rate, hits, n) = eval_variant(&variant, &swapped, &eval_self, &facts, &tok, fwd)?;
                let res = ArmResult {
                    arm: "self_swap_ceiling".into(),
                    layer_a: sel.layer_b,
                    layer_b: sel.layer_b,
                    n,
                    hits,
                    rate,
                    wilson_lcb: wilson_lcb(hits, n),
                };
                write_json_atomic(&ceiling_path, &res)?;
                eprintln!(
                    "[p6] test self_swap_ceiling: {hits}/{n} = {rate:.4} (LCB {:.4})",
                    res.wilson_lcb
                );
                Ok(res)
        };
        match ceiling_attempt() {
            Ok(res) => res,
            Err(e) => {
                let msg = format!("{e:#}");
                if msg.contains("donor key len") || msg.contains("recipient key len") {
                    std::fs::write(&ceiling_skip_path, &msg)?;
                    eprintln!("[p6] test self_swap_ceiling: SKIPPED — {msg}");
                    disclosures.push(format!(
                        "self-swap ceiling SKIPPED — cross-arch dim class: {msg}"
                    ));
                    ArmResult {
                        arm: "self_swap_ceiling".into(),
                        layer_a: sel.layer_b,
                        layer_b: sel.layer_b,
                        n: 0,
                        hits: 0,
                        rate: f64::NAN,
                        wilson_lcb: f64::NAN,
                    }
                } else {
                    return Err(e);
                }
            }
        }
    };

    // ── G1 verdict ──────────────────────────────────────────────────────
    let g1 = g1_verdict(&G1Inputs {
        transfer: transfer.rate,
        identity: identity.rate,
        random: random.rate,
        shuffled: shuffled.rate,
        n_test: test.len(),
    });
    report.arms = vec![
        transfer.clone(),
        identity.clone(),
        random.clone(),
        shuffled.clone(),
        ceiling.clone(),
    ];
    report.g1 = Some(g1.clone());
    eprintln!(
        "[G1] outcome = {:?} · transfer {:.4} (LCB {:.4}) · identity {:.4} · random {:.4} · shuffled {:.4} · n {}",
        g1.outcome,
        g1.transfer,
        wilson_lcb((g1.transfer * g1.n_test as f64).round() as usize, g1.n_test),
        g1.identity,
        g1.random,
        g1.shuffled,
        g1.n_test
    );

    // ── report-only extras (each guarded by its own resume file) ────────
    // scale-law arm: LS scale vs spread scale at the selected combo.
    let scale_path = arms_dir.join("scale_law.json");
    if scale_path.exists() {
        report.scale_law = Some(serde_json::from_str(&std::fs::read_to_string(
            &scale_path,
        )?)?);
    } else {
        let s_ls = least_squares_scale(&fit, &train)?;
        let pair = (fit.scale, s_ls);
        write_json_atomic(&scale_path, &pair)?;
        report.scale_law = Some(pair);
        eprintln!(
            "[p7] scale law: spread {:.6} · LS {:.6} · rel dev {:.2e}",
            fit.scale,
            s_ls,
            (s_ls - fit.scale).abs() / fit.scale
        );
    }

    // chained round-trip (A1's two-model composition probe).
    let chain_path = arms_dir.join("chained_roundtrip.json");
    if chain_path.exists() {
        report.chained_roundtrip_cosine = Some(serde_json::from_str(&std::fs::read_to_string(
            &chain_path,
        )?)?);
    } else {
        let rank = effective_rank(train.len())?;
        let (don_t, rec_t, n_t, _, _) =
            riir_infer_core::i1254_eval::flatten_combo(&train, slot_a, slot_b)?;
        let rev = riir_infer_core::i1254_fit::fit_pc_space_procrustes(
            // Slot law (see the ceiling note): the meta feeds plane indices.
            riir_infer_core::i1254_fit::FitMeta {
                layer_a: slot_b as u32,
                layer_b: slot_a as u32,
            },
            &rec_t,
            &don_t,
            n_t,
            rank,
        )
        .map_err(|e| anyhow::anyhow!("reverse fit: {e}"))?;
        let cos = chained_roundtrip_cosine(&fit, &rev, &train)?;
        write_json_atomic(&chain_path, &cos)?;
        report.chained_roundtrip_cosine = Some(cos);
        eprintln!("[p7] chained round-trip cosine: {cos:.4}");
    }

    // mKNN-style contrast (same-arch only; the cross-arch A1 pair has no
    // raw cosine — record the named unavailability instead of a number).
    let mknn_path = arms_dir.join("mknn_contrast.json");
    if mknn_path.exists() {
        report.mknn_combo = serde_json::from_str(&std::fs::read_to_string(&mknn_path)?)?;
    } else {
        let mk_attempt = || -> Result<Option<(usize, usize, f64)>> {
            match mean_cosine_combo(&train, slot_a, slot_b) {
                Ok(c) => Ok(Some((sel.layer_a, sel.layer_b, c))),
                Err(e) => {
                    let msg = format!("{e}");
                    if msg.contains("same-architecture only") {
                        Ok(None) // named unavailability for the cross-arch pair
                    } else {
                        Err(anyhow::anyhow!(msg))
                    }
                }
            }
        };
        let mk: Option<(usize, usize, f64)> = mk_attempt()?;
        write_json_atomic(&mknn_path, &mk)?;
        report.mknn_combo = mk;
    }

    // ── dark-memory arm (report-only, capped, resumable; A1-only) ────────
    if !skip_dark && mode != "A1" {
        eprintln!(
            "[p8] dark arm SKIPPED for A2 — pre-registered A1-only; the disclosure rides the report"
        );
    }
    if !skip_dark && mode == "A1" {
        let dark_path = arms_dir.join("dark_memory.json");
        if dark_path.exists() {
            report.dark = Some(serde_json::from_str(&std::fs::read_to_string(&dark_path)?)?);
        } else {
            let donor_rows: Vec<CaptureRow> = donor.read_rows()?;
            let recip_rows: Vec<CaptureRow> = recip.read_rows()?;
            let mut dark = dark_fact_indices(&donor_rows, &recip_rows, &facts);
            dark.truncate(limit_dark);
            eprintln!(
                "[p8] dark-memory arm: {} test dark facts (cap {limit_dark})",
                dark.len()
            );
            let mut icl_hits = 0usize;
            let mut rank1_hits = 0usize;
            let mut ranks: Vec<f64> = Vec::new();
            for &fi in &dark {
                let fact = &facts[fi];
                let rel = relation_of(fact.rel).map_err(|e| anyhow::anyhow!("fact {fi}: {e}"))?;
                // ICL: k solved exemplars then the query, greedy window.
                let (icl_full, icl_prefix) = icl_prompt(rel, fact, &facts, icl_k)?;
                let (toks, _icl_pos) =
                    riir_infer_core::i1254_capture::subject_tokens(&tok, &icl_full, &icl_prefix)
                        .map_err(|e| {
                            anyhow::anyhow!("dark fact {fi}: ICL boundary law failed: {e}")
                        })?;
                if toks.len() + MATCH_WINDOW_TOKENS + 1 > EVAL_CTX {
                    continue; // counted as a non-hit (ctx), the disclosure rides the report
                }
                let gen_toks = fwd.generate_window_plain(&toks);
                if riir_infer_core::i1254_capture::recall_decision(&gen_toks, &tok, fact, rel) {
                    icl_hits += 1;
                }
                // rank-1-of-≤50: teacher-forced sum logprob over candidates.
                let cands = rank1_candidates(rel, &facts, &tok);
                if cands.is_empty() {
                    continue;
                }
                let direct = riir_infer_core::i1254_corpus::build_prompt(rel, &fact.subj);
                let (dp_prefix, _) = riir_infer_core::i1254_corpus::prompt_parts(rel, &fact.subj);
                let (dtoks, _dpos) =
                    riir_infer_core::i1254_capture::subject_tokens(&tok, &direct, &dp_prefix)
                        .map_err(|e| anyhow::anyhow!("dark fact {fi}: direct span: {e}"))?;
                let true_text = format!(" {}", fact.obj.first().context("empty obj")?);
                let true_toks = tok.encode(&true_text);
                let rank = rank1_rank(fwd, &dtoks, &cands, &true_toks)?;
                if rank == Some(1) {
                    rank1_hits += 1;
                }
                if let Some(r) = rank {
                    ranks.push(r as f64);
                }
            }
            ranks.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let median = if ranks.is_empty() {
                None
            } else {
                Some(ranks[ranks.len() / 2])
            };
            let dark_report = DarkReport {
                n_dark: dark.len(),
                icl_hits,
                rank1_of_n_hits: rank1_hits,
                rank1_median: median,
                paraphrase: "NAMED-UNAVAILABLE (no paraphrase registry in the corpus)".into(),
            };
            write_json_atomic(&dark_path, &dark_report)?;
            report.dark = Some(dark_report);
            eprintln!(
                "[p8] dark arm done: ICL {icl_hits}/{} · rank1 {rank1_hits}/{} in {:.1?}",
                dark.len(),
                dark.len(),
                t0.elapsed()
            );
        }
    }

    // ── report ──────────────────────────────────────────────────────────
    report.disclosures = disclosures;
    let report_path = out.join("report.json");
    write_json_atomic(&report_path, &report)?;
    eprintln!(
        "[done] report {} in {:.1?}",
        report_path.display(),
        t0.elapsed()
    );
    // The G1 line is the bin's LAST stdout line (the pipeline greps it).
    println!(
        "G1_OUTCOME {:?} transfer {:.4} identity {:.4} random {:.4} shuffled {:.4} n_test {} mode {}",
        g1.outcome, g1.transfer, g1.identity, g1.random, g1.shuffled, g1.n_test, mode
    );
    Ok(())
}
