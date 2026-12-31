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
    mode_pilot: bool,
    mode_screen: bool,
    axes: Vec<Axis>,
    model: PathBuf,
    items_dir: PathBuf,
    out: PathBuf,
    mmlu_dir: PathBuf,
    gsm8k_dir: PathBuf,
    trivia_dir: PathBuf,
    control_drop_floor: f64,
    pilot_sites: usize,
    pilot_seed: u64,
    doses: Vec<f32>,
    /// P-T1.3b frozen widths {32, 128, 512} (clamped to mlp_hidden per arm).
    screen_widths: Vec<usize>,
    /// P-T1.3b frozen block-start seed.
    screen_seed: u64,
}

fn parse_args() -> Result<Args> {
    let mut a = Args {
        mode_build: false,
        mode_pilot: false,
        mode_screen: false,
        axes: Axis::ALL.to_vec(),
        model: PathBuf::from(DEFAULT_MODEL),
        items_dir: PathBuf::from(DEFAULT_ITEMS_DIR),
        out: PathBuf::from(DEFAULT_OUT),
        mmlu_dir: PathBuf::from(DEFAULT_MMLU_DIR),
        gsm8k_dir: PathBuf::from(DEFAULT_GSM8K_DIR),
        trivia_dir: PathBuf::from(DEFAULT_TRIVIA_DIR),
        control_drop_floor: 0.0,
        pilot_sites: 12,
        pilot_seed: 0x1394_A100,
        doses: vec![0.0, 0.25, 0.5, 0.75, 1.0],
        screen_widths: vec![32, 128, 512],
        screen_seed: 0x1394_B200,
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
            "--pilot" => a.mode_pilot = true,
            "--screen" => a.mode_screen = true,
            "--screen-widths" => {
                let raw = take_value("--screen-widths")?;
                a.screen_widths = raw
                    .split(',')
                    .map(|s| s.trim().parse::<usize>().context("--screen-widths usize"))
                    .collect::<Result<Vec<_>>>()?;
                if a.screen_widths.is_empty() {
                    bail!("--screen-widths parsed to nothing");
                }
            }
            "--screen-seed" => {
                a.screen_seed = take_value("--screen-seed")?
                    .parse()
                    .context("--screen-seed u64")?
            }
            "--pilot-sites" => {
                a.pilot_sites = take_value("--pilot-sites")?
                    .parse()
                    .context("--pilot-sites usize")?
            }
            "--pilot-seed" => {
                a.pilot_seed = take_value("--pilot-seed")?
                    .parse()
                    .context("--pilot-seed u64")?
            }
            "--doses" => {
                let raw = take_value("--doses")?;
                a.doses = raw
                    .split(',')
                    .map(|s| s.trim().parse::<f32>().context("--doses f32"))
                    .collect::<Result<Vec<_>>>()?;
                if a.doses.is_empty() || a.doses.len() < 5 {
                    bail!("--doses needs ≥5 rungs (the 1241 min_doses floor)");
                }
            }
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
    let mut forms_used: std::collections::BTreeMap<&'static str, usize> = Default::default();
    for d in drafts {
        let n_options = count_options(&d.prompt);
        match ta::encode_letters_block(tok, &d.prompt, n_options) {
            Err(e) => {
                notes.push(format!("item {}: letter encode refused: {e}", d.id));
                dropped += 1;
            }
            Ok((form, letters)) => {
                *forms_used.entry(form).or_default() += 1;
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
        }
    }
    for (form, count) in &forms_used {
        notes.insert(0, format!("letter form {form:?}: {count} items"));
    }
    if dropped > 0 {
        notes.push(format!("{dropped} items dropped at letter-encode"));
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

// ── Pilot mode (P-T1.3: the specificity-ranked candidate shortlist) ────

/// One pilot cell's reading.
#[derive(Debug, Clone, serde::Serialize)]
struct PilotCell {
    layer: usize,
    column: u32,
    dose: f32,
    acc_pilot: f64,
    delta_acc: f64,
    prose_mean_nll: f64,
    delta_prose_nll: f64,
    /// The no-op tripwire: bits identical to the base pass (dose 1.0
    /// must reproduce the base per-item bits exactly).
    bits_match_base: bool,
}

fn pilot_mode(a: &Args, host: &Host) -> Result<()> {
    let started = Instant::now();
    let path = a.items_dir.join(ItemSet::items_file_name(Axis::Trivia));
    let set = ta::load_item_set(&path)?;
    let pilot_n = 100.min(set.items.len());
    if pilot_n < 100 {
        bail!(
            "trivia item file carries {} items — the frozen pilot slice needs 100",
            set.items.len()
        );
    }
    // The FROZEN split (plan 647 P-T1.2 §1): pilot = items[0..100]; the
    // test slice [100..200] is never touched here.
    let pilot = &set.items[..pilot_n];
    let prose_set = ta::load_item_set(&a.items_dir.join(ItemSet::items_file_name(Axis::Prose)))?;
    let prose_tokens = prose_set
        .items
        .first()
        .context("prose item file empty")?
        .passage_tokens
        .clone();

    let mut scorer = ta::AccuracyScorer::new(&host.config, &host.weights, MAX_POSITIONS);

    // The base pass (no push): per-item bits + the prose readout.
    println!("# pilot base pass: {} items + prose", pilot.len());
    let base_bits = score_trivia_bits(&mut scorer, &host.tok, pilot)?;
    let base_acc = base_bits.iter().filter(|&&b| b).count() as f64 / pilot.len() as f64;
    let (base_prose, _) = scorer.score_prose(&prose_tokens)?;
    println!("# pilot base: acc={base_acc:.3} prose_nll={base_prose:.4}");

    // Seeded site selection: 12 distinct layers + a column each (the
    // freeze's seeded column sample — no KL census artifact exists for
    // this checkpoint).
    let n_layer = host.config.n_layer;
    let mlp = host.config.mlp_hidden;
    let mut keyed: Vec<(u64, usize)> = (0..n_layer)
        .map(|l| (ta::fnv_key(a.pilot_seed, &format!("layer{l}")), l))
        .collect();
    keyed.sort_by(|x, y| x.0.cmp(&y.0).then(x.1.cmp(&y.1)));
    keyed.truncate(a.pilot_sites);
    let sites: Vec<(usize, u32)> = keyed
        .iter()
        .enumerate()
        .map(|(i, (_, l))| {
            let col =
                (ta::fnv_key(a.pilot_seed.wrapping_add(7 + i as u64), "col") % mlp as u64) as u32;
            (*l, col)
        })
        .collect();
    for (l, c) in &sites {
        println!("# site: layer={l} col={c}");
    }

    let mut cells: Vec<PilotCell> = Vec::new();
    for &(layer, column) in sites.iter() {
        let mut site_bits_eq: Option<bool> = None;
        for &dose in &a.doses {
            let cell_started = Instant::now();
            scorer.arm_decode_push(layer, column, dose)?;
            let bits = score_trivia_bits(&mut scorer, &host.tok, pilot)?;
            let (prose, _) = scorer.score_prose(&prose_tokens)?;
            scorer.disarm_decode_push();
            let acc = bits.iter().filter(|&&b| b).count() as f64 / pilot.len() as f64;
            let bits_match_base = bits == base_bits;
            if dose == 1.0 {
                site_bits_eq = Some(bits_match_base);
            }
            cells.push(PilotCell {
                layer,
                column,
                dose,
                acc_pilot: acc,
                delta_acc: acc - base_acc,
                prose_mean_nll: prose,
                delta_prose_nll: prose - base_prose,
                bits_match_base,
            });
            println!(
                "# cell {}/{} layer={layer} col={column} dose={dose}: acc={acc:.3} Δ={:.3} proseΔ={:.4} bits_eq={} ({:.0}s)",
                cells.len(),
                sites.len() * a.doses.len(),
                acc - base_acc,
                prose - base_prose,
                bits_match_base,
                cell_started.elapsed().as_secs_f32()
            );
        }
        // The per-site dose-1.0 tripwire is a HARD assert (an armed
        // identity that moves bits means the hook is broken — fail fast,
        // never spend the remaining sites on a void pilot).
        assert!(
            site_bits_eq == Some(true),
            "armed dose-1.0 identity MOVED bits at layer={layer} col={column} — the push hook is broken, pilot void"
        );
    }

    // Per-site specificity (the freeze's score): site_drop = max over
    // doses of (base_acc − acc); collateral = max |Δprose|; spec = drop − collateral.
    let mut sites_report: Vec<serde_json::Value> = Vec::new();
    for &(layer, column) in &sites {
        let site_cells: Vec<&PilotCell> = cells
            .iter()
            .filter(|c| c.layer == layer && c.column == column)
            .collect();
        let drop = site_cells
            .iter()
            .map(|c| base_acc - c.acc_pilot)
            .fold(0.0f64, |m, v| v.max(m));
        let collateral = site_cells
            .iter()
            .map(|c| c.delta_prose_nll.abs())
            .fold(0.0f64, |m, v| v.max(m));
        sites_report.push(serde_json::json!({
            "layer": layer,
            "column": column,
            "site_drop": drop,
            "collateral_prose": collateral,
            "specificity": drop - collateral,
        }));
    }
    sites_report.sort_by(|a, b| {
        let sa = a["specificity"].as_f64().unwrap_or(0.0);
        let sb = b["specificity"].as_f64().unwrap_or(0.0);
        sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
    });
    println!("# specificity-ranked shortlist:");
    for s in &sites_report {
        println!(
            "#   layer={} col={} drop={:.3} collateral={:.4} spec={:.3}",
            s["layer"], s["column"], s["site_drop"], s["collateral_prose"], s["specificity"]
        );
    }

    std::fs::create_dir_all(&a.out)?;
    let report = serde_json::json!({
        "lane": "i1394-B1-pilot-attribution",
        "model_blake3": host.model_blake3,
        "pilot_seed": a.pilot_seed,
        "n_sites": sites.len(),
        "doses": a.doses,
        "pilot_items": pilot.len(),
        "base": {"acc": base_acc, "prose_mean_nll": base_prose},
        "sites": sites_report,
        "cells": cells,
        "wall_secs": started.elapsed().as_secs_f64(),
    });
    let out_path = a.out.join("pilot_report.json");
    std::fs::write(&out_path, serde_json::to_string_pretty(&report)?)?;
    println!(
        "# pilot report → {} ({:.0}s total)",
        out_path.display(),
        started.elapsed().as_secs_f32()
    );
    Ok(())
}

/// One screen cell's reading (the P-T1.3b block arm: scale 0.0, one cell
/// per (layer, width)).
#[derive(serde::Serialize)]
struct ScreenCell {
    layer: usize,
    width: usize,
    col_start: u32,
    col_end_incl: u32,
    acc_pilot: f64,
    delta_acc: f64,
    prose_mean_nll: f64,
    delta_prose_nll: f64,
    bits_match_base: bool,
}

/// The P-T1.3b contiguous-block screen (frozen in plan 647 BEFORE any
/// cell): the SAME 12 seeded layers as the pilot, one seeded contiguous
/// block per (layer, width) at scale 0.0 (full suppression — the max-effect
/// arm), the in-run base pass doubling as the determinism receipt vs the
/// frozen pilot base (a mismatch refuses loud). The 5pp presence check is
/// applied at READOUT, not here; the test slice [100..200] is never read.
fn screen_mode(a: &Args, host: &Host) -> Result<()> {
    let started = Instant::now();
    let path = a.items_dir.join(ItemSet::items_file_name(Axis::Trivia));
    let set = ta::load_item_set(&path)?;
    if set.items.len() < 100 {
        bail!(
            "trivia item file carries {} items — the frozen pilot slice needs 100",
            set.items.len()
        );
    }
    let pilot = &set.items[..100];
    let prose_set = ta::load_item_set(&a.items_dir.join(ItemSet::items_file_name(Axis::Prose)))?;
    let prose_tokens = prose_set
        .items
        .first()
        .context("prose item file empty")?
        .passage_tokens
        .clone();

    let mut scorer = ta::AccuracyScorer::new(&host.config, &host.weights, MAX_POSITIONS);

    // The base pass: the screen's own reading + the frozen-base
    // determinism receipt (plan 647 P-T1.3b §3).
    println!("# screen base pass: {} items + prose", pilot.len());
    let base_bits = score_trivia_bits(&mut scorer, &host.tok, pilot)?;
    let base_acc = base_bits.iter().filter(|&&b| b).count() as f64 / pilot.len() as f64;
    let (base_prose, _) = scorer.score_prose(&prose_tokens)?;
    println!("# screen base: acc={base_acc:.3} prose_nll={base_prose:.4}");
    const FROZEN_BASE_ACC: f64 = 0.760;
    const FROZEN_BASE_PROSE: f64 = 2.5915715283330885;
    if base_bits.iter().filter(|&&b| b).count() != 76 {
        bail!(
            "screen base acc {base_acc:.3} != the frozen pilot base {FROZEN_BASE_ACC} — determinism receipt FAILED, screen refused"
        );
    }
    if (base_prose - FROZEN_BASE_PROSE).abs() > 1e-9 {
        bail!(
            "screen base prose {base_prose} != the frozen pilot base {FROZEN_BASE_PROSE} — determinism receipt FAILED, screen refused"
        );
    }

    // The SAME 12 seeded layers as the pilot (the same fnv_key ordering,
    // seed 0x1394_A100 — recorded in pilot_report.json).
    let n_layer = host.config.n_layer;
    let mlp = host.config.mlp_hidden;
    let mut keyed: Vec<(u64, usize)> = (0..n_layer)
        .map(|l| (ta::fnv_key(a.pilot_seed, &format!("layer{l}")), l))
        .collect();
    keyed.sort_by(|x, y| x.0.cmp(&y.0).then(x.1.cmp(&y.1)));
    keyed.truncate(a.pilot_sites);
    let layers: Vec<usize> = keyed.iter().map(|(_, l)| *l).collect();

    // Frozen widths, clamped per arm (a clamp is disclosed in the report).
    let widths: Vec<usize> = a
        .screen_widths
        .iter()
        .map(|&w| w.min(mlp))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut clamped = Vec::new();
    for (&raw, &eff) in a.screen_widths.iter().zip(widths.iter()) {
        if raw != eff {
            clamped.push(serde_json::json!({"requested": raw, "effective": eff}));
        }
    }

    let mut cells: Vec<ScreenCell> = Vec::new();
    let total = layers.len() * widths.len();
    for &layer in &layers {
        for &w in &widths {
            let cell_started = Instant::now();
            let start = (ta::fnv_key(a.screen_seed, &format!("block:{layer}:{w}"))
                % (mlp - w + 1) as u64) as u32;
            let end = start + w as u32 - 1;
            scorer.arm_block_push(layer, start, end, 0.0)?;
            let bits = score_trivia_bits(&mut scorer, &host.tok, pilot)?;
            let (prose, _) = scorer.score_prose(&prose_tokens)?;
            scorer.disarm_decode_push();
            let acc = bits.iter().filter(|&&b| b).count() as f64 / pilot.len() as f64;
            let cell = ScreenCell {
                layer,
                width: w,
                col_start: start,
                col_end_incl: end,
                acc_pilot: acc,
                delta_acc: acc - base_acc,
                prose_mean_nll: prose,
                delta_prose_nll: prose - base_prose,
                bits_match_base: bits == base_bits,
            };
            println!(
                "# cell {}/{} layer={layer} W={w} cols=[{start},{end}]: acc={acc:.3} Δ={:.3} proseΔ={:.4} bits_eq={} ({:.0}s)",
                cells.len() + 1,
                total,
                cell.delta_acc,
                cell.delta_prose_nll,
                cell.bits_match_base,
                cell_started.elapsed().as_secs_f32()
            );
            cells.push(cell);
        }
    }

    // Per-site specificity (the pilot's score, verbatim): drop = max
    // (base − acc) over the site's cells; collateral = max |Δprose|.
    let mut sites_report: Vec<serde_json::Value> = Vec::new();
    for &layer in &layers {
        for &w in &widths {
            let site_cells: Vec<&ScreenCell> = cells
                .iter()
                .filter(|c| c.layer == layer && c.width == w)
                .collect();
            let drop = site_cells
                .iter()
                .map(|c| base_acc - c.acc_pilot)
                .fold(0.0f64, |m, v| v.max(m));
            let collateral = site_cells
                .iter()
                .map(|c| c.delta_prose_nll.abs())
                .fold(0.0f64, |m, v| v.max(m));
            sites_report.push(serde_json::json!({
                "layer": layer,
                "width": w,
                "site_drop": drop,
                "collateral_prose": collateral,
                "specificity": drop - collateral,
            }));
        }
    }
    sites_report.sort_by(|a, b| {
        let sa = a["specificity"].as_f64().unwrap_or(0.0);
        let sb = b["specificity"].as_f64().unwrap_or(0.0);
        sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
    });
    println!("# specificity-ranked screen table:");
    for s in &sites_report {
        println!(
            "#   layer={} W={} drop={:.3} collateral={:.4} spec={:.3}",
            s["layer"], s["width"], s["site_drop"], s["collateral_prose"], s["specificity"]
        );
    }
    // The frozen 5pp presence check (the screen's ONLY decision).
    let best_drop = sites_report
        .iter()
        .map(|s| s["site_drop"].as_f64().unwrap_or(0.0))
        .fold(0.0f64, |m, v| v.max(m));
    let presence = best_drop >= 0.05;
    println!(
        "# presence check (≥5pp): best_drop={best_drop:.3} → {}",
        if presence {
            "SIGNAL — B-T2 prereg legal"
        } else {
            "NULL — the Lane B death row per the freeze"
        }
    );

    std::fs::create_dir_all(&a.out)?;
    let report = serde_json::json!({
        "lane": "i1394-B1-block-screen",
        "model_blake3": host.model_blake3,
        "pilot_seed": a.pilot_seed,
        "screen_seed": a.screen_seed,
        "layers": layers,
        "widths_requested": a.screen_widths,
        "widths_effective": widths,
        "clamped": clamped,
        "mlp_hidden": mlp,
        "arm": "scale 0.0 full suppression (the frozen max-effect arm)",
        "presence_threshold_pp": 5.0,
        "presence": presence,
        "best_drop": best_drop,
        "pilot_items": pilot.len(),
        "base": {"acc": base_acc, "prose_mean_nll": base_prose},
        "frozen_base": {"acc": FROZEN_BASE_ACC, "prose_mean_nll": FROZEN_BASE_PROSE},
        "sites": sites_report,
        "cells": cells,
        "wall_secs": started.elapsed().as_secs_f64(),
    });
    let out_path = a.out.join("block_screen_report.json");
    std::fs::write(&out_path, serde_json::to_string_pretty(&report)?)?;
    println!(
        "# screen report → {} ({:.0}s total)",
        out_path.display(),
        started.elapsed().as_secs_f32()
    );
    Ok(())
}

/// Per-item correctness bits over the pilot slice (the frozen paired
/// observable at cell grain).
fn score_trivia_bits(
    scorer: &mut ta::AccuracyScorer,
    tok: &BpeTokenizer,
    items: &[AccuracyItem],
) -> Result<Vec<bool>> {
    let mut bits = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let (picked, _) = scorer.score_candidates(tok, item)?;
        bits.push(picked == item.gold);
        if (i + 1) % 25 == 0 {
            println!("#   {}/{} items", i + 1, items.len());
        }
    }
    Ok(bits)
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
    } else if a.mode_pilot {
        pilot_mode(&a, &host)
    } else if a.mode_screen {
        screen_mode(&a, &host)
    } else {
        run_mode(&a, &host)
    }
}
