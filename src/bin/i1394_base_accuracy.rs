//! i1394_base_accuracy — the B-T1 base-accuracy admissibility battery
//! front (riir-infer Issue 1394 / plan 647 P-T1.1a).
//!
//! Two modes:
//!
//! **`--build`** — construct + FREEZE the item files (BLAKE3-stamped;
//! option/letter/digit tokens pre-encoded by the model's own tokenizer,
//! so the run lane consumes ids only). Sources: reflex's frozen
//! `mmlupro_jdi` + `gsm8k` dataset pages on disk, TriviaQA pages fetched
//! by `scripts/i1394_fetch_trivia.sh` into `.raw/i1394/trivia_qa/`,
//! and the deterministic direct-arith generator (the full single-digit
//! space, n=100).
//!
//! **default (`--run`)** — load the dense host (the census posture; a
//! ternary checkpoint refuses loud), score every requested axis, print
//! the pre-registered ladder (`INSTRUMENT-FAIL > INADMISSIBLE >
//! SATISFIED`), and write the per-axis report under `--out`.
//!
//! ```text
//! cargo run --release --features task_accuracy --bin i1394_base_accuracy -- --build
//! cargo run --release --features task_accuracy --bin i1394_base_accuracy --
//! ```
//!
//! The battery is ~1 h of amo CPU (the gsm8k generation leg dominates).
//! Report-only; the admissibility verdicts are FINAL for this prereg.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};

use riir_infer_core::deltanet::weights::QwenDeltaNetWeights;
use riir_infer_core::gguf_loader::{GgmlType, GgufFile, load_qwen_deltanet_weights_gguf};
use riir_infer_core::rope::RopeFreqTable;
use riir_infer_core::task_accuracy::{self as ta, AccuracyItem, AccuracyOption, Axis, ItemSet};
use riir_infer_core::tokenizer::BpeTokenizer;
use riir_infer_core::types::Config;

const DEFAULT_MODEL: &str = "../riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf";
const DEFAULT_ITEMS_DIR: &str = ".benchmarks/i1394_b1_items";
const DEFAULT_OUT: &str = ".benchmarks/i1394_b1_admissibility";
const DEFAULT_MMLU_DIR: &str = "../riir-reflex/.raw/datasets/mmlupro_jdi";
const DEFAULT_GSM8K_DIR: &str = "../riir-reflex/.raw/datasets/gsm8k";
const DEFAULT_TRIVIA_DIR: &str = ".raw/i1394/trivia_qa";
/// The prereg's gsm8k decode budget (the A-T0 posture: 384 tok).
const GSM8K_MAX_NEW: usize = 384;
/// The bounded cache (5-shot gsm8k prompt ~900 + 384 gen).
const MAX_POSITIONS: usize = 2048;
/// Build selection salts (fixed — the item files are frozen anyway;
/// recorded in the manifest so a rebuild reproduces byte-identically).
const SALT: u64 = 0x0013_94B1_u64;

struct Args {
    mode_build: bool,
    axes: Vec<Axis>,
    model: PathBuf,
    items_dir: PathBuf,
    out: PathBuf,
    mmlu_dir: PathBuf,
    gsm8k_dir: PathBuf,
    trivia_dir: PathBuf,
    control_drop_floor: f64,
}

fn parse_args() -> Result<Args> {
    let mut a = Args {
        mode_build: false,
        axes: Axis::ALL.to_vec(),
        model: PathBuf::from(DEFAULT_MODEL),
        items_dir: PathBuf::from(DEFAULT_ITEMS_DIR),
        out: PathBuf::from(DEFAULT_OUT),
        mmlu_dir: PathBuf::from(DEFAULT_MMLU_DIR),
        gsm8k_dir: PathBuf::from(DEFAULT_GSM8K_DIR),
        trivia_dir: PathBuf::from(DEFAULT_TRIVIA_DIR),
        control_drop_floor: 0.0,
    };
    let mut axes_raw = String::new();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut take_value = |name: &str| -> Result<String> {
            it.next()
                .ok_or_else(|| anyhow::anyhow!("{name} needs a value"))
        };
        match arg.as_str() {
            "--build" => a.mode_build = true,
            "--run" => a.mode_build = false,
            "--axes" => axes_raw = take_value("--axes")?,
            "--model" => a.model = PathBuf::from(take_value("--model")?),
            "--items-dir" => a.items_dir = PathBuf::from(take_value("--items-dir")?),
            "--out" => a.out = PathBuf::from(take_value("--out")?),
            "--mmlu-dir" => a.mmlu_dir = PathBuf::from(take_value("--mmlu-dir")?),
            "--gsm8k-dir" => a.gsm8k_dir = PathBuf::from(take_value("--gsm8k-dir")?),
            "--trivia-dir" => a.trivia_dir = PathBuf::from(take_value("--trivia-dir")?),
            "--floor" => {
                a.control_drop_floor = take_value("--floor")?.parse().context("--floor f64")?
            }
            other => bail!("unknown flag {other}"),
        }
    }
    if !axes_raw.is_empty() {
        let mut axes = Vec::new();
        for part in axes_raw.split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            let axis = Axis::parse(part)
                .with_context(|| format!("unknown axis '{part}' (mmlu_knowledge|mmlu_reasoning|direct_arith|trivia|gsm8k|prose)"))?;
            axes.push(axis);
        }
        if axes.is_empty() {
            bail!("--axes parsed to nothing");
        }
        a.axes = axes;
    }
    if !(0.0..0.20).contains(&a.control_drop_floor) {
        bail!("--floor must be in [0, 0.20) (pre-control stage: 0.0)");
    }
    Ok(a)
}

// ── Host load (the grafts_cell dense-hybrid shape) ──────────────────────

struct Host {
    config: Config,
    weights: QwenDeltaNetWeights,
    _rope_freq: RopeFreqTable,
    tok: BpeTokenizer,
    model_blake3: String,
}

fn load_host(model: &Path) -> Result<Host> {
    let probe = GgufFile::open(model).with_context(|| format!("open {}", model.display()))?;
    let is_ternary = probe
        .tensor_info("token_embd.weight")
        .map(|info| matches!(info.ggml_type, GgmlType::Q2_0 | GgmlType::PTQ1_0))
        .unwrap_or(false);
    if is_ternary {
        bail!(
            "i1394_base_accuracy: ternary checkpoint refused (B-T1 is the DENSE hybrid census posture over the 0.8B control)"
        );
    }
    let tok = BpeTokenizer::from_gguf(&probe).context("BPE tokenizer from gguf")?;
    drop(probe);
    println!(
        "# model blake3: hashing ({} MiB)…",
        model.metadata().map(|m| m.len() / (1 << 20)).unwrap_or(0)
    );
    let started = Instant::now();
    let mut h = blake3::Hasher::new();
    let mut file = std::fs::File::open(model)?;
    std::io::copy(&mut file, &mut h).context("hash model file")?;
    let model_blake3 = h.finalize().to_hex().to_string();
    println!(
        "# model blake3 {} ({:.1}s)",
        &model_blake3[..16],
        started.elapsed().as_secs_f32()
    );
    let (config, weights) = load_qwen_deltanet_weights_gguf(model)
        .with_context(|| format!("load {}", model.display()))?;
    let rope_freq = RopeFreqTable::new(
        config.rope_theta,
        riir_infer_core::deltanet::effective_rotary_dim(&config),
    );
    println!(
        "# model: qwen35 hybrid dense | layers={} n_embd={} vocab={}",
        config.n_layer, config.n_embd, config.vocab_size
    );
    Ok(Host {
        config,
        weights,
        _rope_freq: rope_freq,
        tok,
        model_blake3,
    })
}

// ── Build mode ──────────────────────────────────────────────────────────

fn build_mode(a: &Args, tok: &BpeTokenizer) -> Result<()> {
    std::fs::create_dir_all(&a.items_dir)?;
    let mut manifest = serde_json::json!({
        "lane": "i1394-B1-items",
        "salt": SALT,
        "model": a.model.display().to_string(),
        "prompt_styles": {
            "mmlu": ta::PROMPT_STYLE_MMLU,
            "trivia": ta::PROMPT_STYLE_TRIVIA,
            "arith": ta::PROMPT_STYLE_ARITH,
            "gsm8k": ta::PROMPT_STYLE_GSM8K,
            "prose": ta::PROMPT_STYLE_PROSE,
        },
        "mmlu_split": "reasoning = category==math; knowledge = all other categories (the 073 paper's Knowledge/Math mapping)",
        "arith_space": "full single-digit space: 55 add (a+b<=9) + 45 sub (a-b>=1) = 100, seeded order",
        "gsm8k_few_shot": "first five dataset rows in file order, calculator annotations stripped",
        "trivia_distractors": "3 distinct golds of other selected items, seeded key-sort walk",
        "files": {},
    });

    for axis in a.axes.iter().copied() {
        let started = Instant::now();
        let set = match axis {
            Axis::MmluKnowledge | Axis::MmluReasoning => build_mmlu_set(a, tok, axis)?,
            Axis::DirectArith => build_arith_set(a, tok)?,
            Axis::Trivia => build_trivia_set(a, tok)?,
            Axis::Gsm8k => build_gsm8k_set(a, tok)?,
            Axis::Prose => build_prose_set(tok)?,
        };
        let path = a.items_dir.join(ItemSet::items_file_name(axis));
        let text = serde_json::to_string_pretty(&set)?;
        std::fs::write(&path, &text)?;
        let digest = ta::item_set_digest(&path)?;
        println!(
            "# built {} n={} ({:.1}s) → {} blake3 {}",
            axis.name(),
            set.items.len(),
            started.elapsed().as_secs_f32(),
            path.display(),
            &digest[..16]
        );
        manifest["files"][axis.name()] = serde_json::json!({
            "path": path.display().to_string(),
            "blake3": digest,
            "n": set.items.len(),
            "n_target": set.n_target,
            "prompt_style": set.prompt_style,
            "build_notes": set.build_notes,
        });
    }
    let manifest_path = a.items_dir.join("manifest.json");
    std::fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?)?;
    println!("# manifest → {}", manifest_path.display());
    Ok(())
}

fn build_mmlu_set(a: &Args, tok: &BpeTokenizer, axis: Axis) -> Result<ItemSet> {
    let pages = ta::load_pages(&a.mmlu_dir)?;
    let rows: Vec<serde_json::Value> = pages
        .into_iter()
        .flat_map(|p| p.rows.into_iter().map(|r| r.row))
        .collect();
    let n = axis.n_target();
    let reasoning = axis == Axis::MmluReasoning;
    let drafts = ta::build_mmlu_drafts(
        rows,
        reasoning,
        n,
        SALT.wrapping_add(if reasoning { 1 } else { 0 }),
    )?;
    let mut items = Vec::with_capacity(drafts.len());
    let mut dropped = 0usize;
    let mut notes = Vec::new();
    for d in drafts {
        let n_options = count_options(&d.prompt);
        let mut letters = Vec::with_capacity(n_options);
        let mut ok = true;
        for &letter in ta::MMLU_LETTERS.iter().take(n_options) {
            match ta::encode_letter(tok, &d.prompt, letter) {
                Ok(id) => letters.push(id),
                Err(e) => {
                    notes.push(format!("item {}: letter encode refused: {e}", d.id));
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            dropped += 1;
            continue;
        }
        items.push(AccuracyItem {
            id: d.id.clone(),
            prompt: d.prompt.clone(),
            options: Vec::new(),
            gold: d.gold,
            letter_tokens: letters,
            gold_int: None,
            passage_tokens: Vec::new(),
            category: d.category.clone(),
        });
    }
    if dropped > 0 {
        notes.insert(
            0,
            format!("{dropped} items dropped at letter-encode (suffix != 1)"),
        );
    }
    Ok(ItemSet {
        axis,
        n_target: n,
        prompt_style: ta::PROMPT_STYLE_MMLU.to_string(),
        build_notes: notes,
        digit_tokens: [usize::MAX; 10],
        items,
    })
}

/// Count the rendered option lines in an MMLU prompt (`"X. "` at a line
/// head, X a letter) — the option count the letter encoder must cover.
fn count_options(prompt: &str) -> usize {
    prompt
        .lines()
        .filter(|line| {
            let mut chars = line.chars();
            matches!(chars.next(), Some(c) if ta::MMLU_LETTERS.contains(&c))
                && chars.next() == Some('.')
                && chars.next() == Some(' ')
        })
        .count()
}

fn build_arith_set(a: &Args, tok: &BpeTokenizer) -> Result<ItemSet> {
    let _ = a;
    let reference = ta::arith_digit_reference();
    let digit_map = riir_infer_core::grafts_cell::digit_tokens(tok, &reference)
        .context("arith digit-token map")?;
    let drafts = ta::build_arith_drafts(SALT.wrapping_add(2));
    let mut notes = Vec::new();
    let prefix = ta::ARITH_EXEMPLARS;
    let items: Vec<AccuracyItem> = drafts
        .into_iter()
        .map(|(id, prompt_tail, gold)| AccuracyItem {
            id,
            prompt: format!("{prefix}{prompt_tail}"),
            options: Vec::new(),
            gold,
            letter_tokens: Vec::new(),
            gold_int: None,
            passage_tokens: Vec::new(),
            category: String::new(),
        })
        .collect();
    if items.len() != 100 {
        notes.push(format!(
            "arith space produced {} items (expected 100)",
            items.len()
        ));
    }
    Ok(ItemSet {
        axis: Axis::DirectArith,
        n_target: 100,
        prompt_style: ta::PROMPT_STYLE_ARITH.to_string(),
        build_notes: notes,
        digit_tokens: digit_map,
        items,
    })
}

fn build_trivia_set(a: &Args, tok: &BpeTokenizer) -> Result<ItemSet> {
    let pages = ta::load_pages(&a.trivia_dir)?;
    let rows: Vec<serde_json::Value> = pages
        .into_iter()
        .flat_map(|p| p.rows.into_iter().map(|r| r.row))
        .collect();
    let n = Axis::Trivia.n_target();
    let drafts = ta::build_trivia_drafts(rows, n, SALT.wrapping_add(3))?;
    let mut items = Vec::with_capacity(drafts.len());
    let mut dropped = 0usize;
    let mut notes = Vec::new();
    for d in drafts {
        let mut encoded: Vec<(String, Vec<usize>)> = Vec::with_capacity(4);
        let mut ok = true;
        for text in std::iter::once(&d.gold).chain(d.distractors.iter()) {
            match ta::encode_candidate(tok, &d.prompt, text) {
                Ok(tokens) => encoded.push((text.clone(), tokens)),
                Err(e) => {
                    notes.push(format!("item {}: candidate encode refused: {e}", d.id));
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            dropped += 1;
            continue;
        }
        // Option order: seeded key-sort over candidate texts (gold index
        // recorded post-shuffle — a frozen per-item permutation).
        let mut keyed: Vec<(u64, String, Vec<usize>)> = encoded
            .into_iter()
            .map(|(text, tokens)| {
                (
                    ta::fnv_key(SALT.wrapping_add(4), &format!("{}:{text}", d.id)),
                    text,
                    tokens,
                )
            })
            .collect();
        keyed.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        let gold = keyed
            .iter()
            .position(|(_, text, _)| *text == d.gold)
            .context("gold lost in option shuffle")?;
        items.push(AccuracyItem {
            id: d.id,
            prompt: d.prompt,
            options: keyed
                .into_iter()
                .map(|(_, text, tokens)| AccuracyOption { text, tokens })
                .collect(),
            gold,
            letter_tokens: Vec::new(),
            gold_int: None,
            passage_tokens: Vec::new(),
            category: String::new(),
        });
    }
    if dropped > 0 {
        notes.insert(
            0,
            format!("{dropped} items dropped at candidate encode (boundary merge)"),
        );
    }
    Ok(ItemSet {
        axis: Axis::Trivia,
        n_target: n,
        prompt_style: ta::PROMPT_STYLE_TRIVIA.to_string(),
        build_notes: notes,
        digit_tokens: [usize::MAX; 10],
        items,
    })
}

fn build_gsm8k_set(a: &Args, _tok: &BpeTokenizer) -> Result<ItemSet> {
    let pages = ta::load_pages(&a.gsm8k_dir)?;
    let rows: Vec<serde_json::Value> = pages
        .into_iter()
        .flat_map(|p| p.rows.into_iter().map(|r| r.row))
        .collect();
    let n = Axis::Gsm8k.n_target();
    let drafts = ta::build_gsm8k_drafts(rows, n, SALT.wrapping_add(5))?;
    let mut notes = Vec::new();
    if drafts.len() < n {
        notes.push(format!(
            "only {} usable gsm8k rows (target {n})",
            drafts.len()
        ));
    }
    let items = drafts
        .into_iter()
        .map(|(id, prompt, gold_int)| AccuracyItem {
            id,
            prompt,
            options: Vec::new(),
            gold: 0,
            letter_tokens: Vec::new(),
            gold_int: Some(gold_int),
            passage_tokens: Vec::new(),
            category: String::new(),
        })
        .collect();
    Ok(ItemSet {
        axis: Axis::Gsm8k,
        n_target: n,
        prompt_style: ta::PROMPT_STYLE_GSM8K.to_string(),
        build_notes: notes,
        digit_tokens: [usize::MAX; 10],
        items,
    })
}

fn build_prose_set(tok: &BpeTokenizer) -> Result<ItemSet> {
    let tokens = tok.encode(ta::PROSE_PASSAGE);
    if tokens.len() < 16 {
        bail!(
            "prose passage encoded to {} tokens — tokenizer mismatch",
            tokens.len()
        );
    }
    Ok(ItemSet {
        axis: Axis::Prose,
        n_target: 1,
        prompt_style: ta::PROMPT_STYLE_PROSE.to_string(),
        build_notes: Vec::new(),
        digit_tokens: [usize::MAX; 10],
        items: vec![AccuracyItem {
            id: "prose_pd_austen_v1".to_string(),
            prompt: String::new(),
            options: Vec::new(),
            gold: 0,
            letter_tokens: Vec::new(),
            gold_int: None,
            passage_tokens: tokens,
            category: String::new(),
        }],
    })
}

// ── Run mode ────────────────────────────────────────────────────────────

fn run_axis(host: &Host, axis: Axis, items_dir: &Path, floor: f64) -> ta::AxisReport {
    let started = Instant::now();
    let path = items_dir.join(ItemSet::items_file_name(axis));
    let mut scorer = ta::AccuracyScorer::new(&host.config, &host.weights, MAX_POSITIONS);
    let mut run = || -> Result<ta::AxisReport> {
        let set = ta::load_item_set(&path)?;
        match axis {
            Axis::MmluKnowledge | Axis::MmluReasoning => {
                let (n, correct) = set.items.iter().try_fold(
                    (0usize, 0usize),
                    |(done, correct), item| -> Result<(usize, usize)> {
                        let (picked, _) = scorer.score_letters(&host.tok, item)?;
                        progress(axis, done + 1, set.items.len(), started);
                        Ok((done + 1, correct + usize::from(picked == item.gold)))
                    },
                )?;
                finish_accuracy(axis, set, n, correct, floor)
            }
            Axis::Trivia => {
                let (n, correct) = set.items.iter().try_fold(
                    (0usize, 0usize),
                    |(done, correct), item| -> Result<(usize, usize)> {
                        let (picked, _) = scorer.score_candidates(&host.tok, item)?;
                        progress(axis, done + 1, set.items.len(), started);
                        Ok((done + 1, correct + usize::from(picked == item.gold)))
                    },
                )?;
                finish_accuracy(axis, set, n, correct, floor)
            }
            Axis::DirectArith => {
                if set.digit_tokens.contains(&usize::MAX) {
                    bail!("digit token map unbuilt in the item file");
                }
                let (n, correct) = set.items.iter().try_fold(
                    (0usize, 0usize),
                    |(done, correct), item| -> Result<(usize, usize)> {
                        let picked = scorer.score_digits(&host.tok, item, &set.digit_tokens)?;
                        progress(axis, done + 1, set.items.len(), started);
                        Ok((done + 1, correct + usize::from(picked == item.gold)))
                    },
                )?;
                finish_accuracy(axis, set, n, correct, floor)
            }
            Axis::Gsm8k => {
                let eos_ids = [151_645usize, host.tok.eos_id()];
                let mut parsed_strict = 0usize;
                let mut n = 0usize;
                let mut correct = 0usize;
                let mut parse_fail = 0usize;
                for item in &set.items {
                    let Some(gold) = item.gold_int else {
                        bail!("gsm8k item {} missing gold_int", item.id);
                    };
                    let prompt = host.tok.encode(&item.prompt);
                    let gen_tokens = scorer.generate(&prompt, GSM8K_MAX_NEW, &eos_ids)?;
                    let text = host.tok.decode(&gen_tokens);
                    match ta::gsm8k_parse_prediction(&text) {
                        Some(pred) => {
                            if text.contains("####") {
                                parsed_strict += 1;
                            }
                            correct += usize::from(pred == gold);
                        }
                        None => parse_fail += 1,
                    }
                    n += 1;
                    progress(axis, n, set.items.len(), started);
                }
                let mut report = finish_accuracy(axis, set, n, correct, floor)?;
                report.note = Some(format!(
                    "####-parsed {parsed_strict}/{n}; unparsed {parse_fail} (counted wrong); max_new {GSM8K_MAX_NEW}"
                ));
                Ok(report)
            }
            Axis::Prose => {
                let item = set
                    .items
                    .first()
                    .context("prose item file carries no items")?;
                let (mean_nll, tokens) = scorer.score_prose(&item.passage_tokens)?;
                Ok(ta::AxisReport {
                    axis: axis.name().to_string(),
                    kind: "nll".to_string(),
                    n_scored: tokens,
                    n_target: Some(set.n_target),
                    correct: None,
                    acc: None,
                    mean_nll: Some(mean_nll),
                    tokens_scored: Some(tokens),
                    verdict: "RECORDED".to_string(),
                    note: Some(
                        "no accuracy window — the B-T2 prose observable is a paired ΔNLL"
                            .to_string(),
                    ),
                })
            }
        }
    };
    match run() {
        Ok(report) => report,
        Err(e) => {
            println!("# {}: INSTRUMENT-FAIL — {e:#}", axis.name());
            ta::AxisReport {
                axis: axis.name().to_string(),
                kind: "accuracy".to_string(),
                n_scored: 0,
                n_target: Some(axis.n_target()),
                correct: None,
                acc: None,
                mean_nll: None,
                tokens_scored: None,
                verdict: "INSTRUMENT-FAIL".to_string(),
                note: Some(format!("{e:#}")),
            }
        }
    }
}

fn progress(axis: Axis, done: usize, total: usize, started: Instant) {
    if done == total || done.is_multiple_of(50) {
        println!(
            "# {}: {}/{} ({:.0}s)",
            axis.name(),
            done,
            total,
            started.elapsed().as_secs_f32()
        );
    }
}

fn finish_accuracy(
    axis: Axis,
    set: ItemSet,
    n: usize,
    correct: usize,
    floor: f64,
) -> Result<ta::AxisReport> {
    if n == 0 {
        bail!("axis {} scored zero items", axis.name());
    }
    let acc = correct as f64 / n as f64;
    let verdict = ta::admissibility_verdict(acc, floor);
    let chance = match axis {
        Axis::MmluKnowledge | Axis::MmluReasoning | Axis::Trivia => 4.0,
        Axis::DirectArith => 10.0,
        Axis::Gsm8k => 0.0,
        Axis::Prose => unreachable!("prose is never accuracy-scored"),
    };
    let note = if chance > 0.0 {
        format!("chance≈{:.3}", 1.0 / chance)
    } else {
        "generation axis — no chance floor".to_string()
    };
    Ok(ta::AxisReport {
        axis: axis.name().to_string(),
        kind: "accuracy".to_string(),
        n_scored: n,
        n_target: Some(set.n_target),
        correct: Some(correct),
        acc: Some(acc),
        mean_nll: None,
        tokens_scored: None,
        verdict: verdict.label().to_string(),
        note: Some(note),
    })
}

fn run_mode(a: &Args, host: &Host) -> Result<()> {
    std::fs::create_dir_all(&a.out)?;
    let mut reports = Vec::new();
    for axis in a.axes.iter().copied() {
        let report = run_axis(host, axis, &a.items_dir, a.control_drop_floor);
        println!(
            "# {} → {} {}",
            report.axis,
            report.verdict,
            report
                .acc
                .map(|v| format!("acc={v:.3}"))
                .or_else(|| report.mean_nll.map(|v| format!("mean_nll={v:.4}")))
                .unwrap_or_default()
        );
        reports.push(report);
    }
    for line in ta::ladder_lines(&reports) {
        println!("{line}");
    }
    let report = serde_json::json!({
        "lane": "i1394-B1-base-accuracy",
        "model": a.model.display().to_string(),
        "model_blake3": host.model_blake3,
        "window": ta::ACC_WINDOW,
        "floor_base": ta::FLOOR_BASE,
        "control_drop_floor": a.control_drop_floor,
        "mmlu_split": "reasoning = category==math; knowledge = all other categories (the 073 Knowledge/Math mapping)",
        "axes": reports,
    });
    let out_path = a.out.join("b1_admissibility_report.json");
    std::fs::write(&out_path, serde_json::to_string_pretty(&report)?)?;
    println!("# report → {}", out_path.display());
    Ok(())
}

fn main() -> Result<()> {
    let a = parse_args()?;
    if !a.model.exists() {
        bail!(
            "model {} missing — B-T1 is the Qwen3.5-0.8B-Base-Q8_0 control (the census posture)",
            a.model.display()
        );
    }
    let host = load_host(&a.model)?;
    if a.mode_build {
        build_mode(&a, &host.tok)
    } else {
        run_mode(&a, &host)
    }
}
