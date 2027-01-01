//! Issue 1397 T1b — the LEND reader-share capture legs on Bonsai-2.5-27B
//! (ternary, the model-scope-law priority model) at the 32K ladder, via
//! the EXISTING attention-mass tap (`prefill_with_attn_mass_tap`,
//! passive readback, the 32K chunked shape supported from day one). NO
//! new GPU census body: the tap is consumed, and every record/payload/
//! state shape is the shared `riir_infer_core::reader_share_census`
//! machinery the T1a CPU legs run.
//!
//! Rows are `f32`-activation GPU posture (`kv_read_census_gpu`'s own law
//! — never pooled with the CPU 8-bit control rows; the leg rows carry
//! the model digest, the payload names the posture). The frozen 32K
//! corpus was tokenized with the 0.8B's BPE; this lane RE-DERIVES token
//! spans with Bonsai's own tokenizer (the issue's re-derive + disclose
//! rule): the frozen char spans are the truth, the derived spans are
//! recorded per leg, and the per-trial token-count delta is disclosed
//! in the run banner.
//!
//! Leg shape (the tap is prefill-only):
//! - full rows (default): run 1 = plain prefill(prompt) + the greedy
//!   decode (8 steps) for the answer + the exact filter; run 2 = tap
//!   prefill(prompt + gen) capturing Q rows at the answer-predicting
//!   positions [L-1 .. L+6] and the K/V valid prefixes. Two prefills
//!   per leg.
//! - prompt-only (`--prompt-only`): ONE tap prefill(prompt) capturing
//!   the last prompt row [L-1] + the decode; the gen-position rows are
//!   not captured (disclosed — T2 scores the first answer-token
//!   position only).
//!
//! ```bash
//! cargo run --release -p riir-infer-gpu --features reader_share_gpu \
//!   --bin reader-share-gpu -- <bonsai.gguf> \
//!   --rs-corpus corpus_32768.txt --rs-state ~/i1397-state/reader-share-32k-bonsai \
//!   [--prompt-only] [--rs-budget-mins N]
//! ```

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use blake3::Hasher;

use riir_infer_core::deltanet::ternary_weights::{QwenDeltaNetTernaryWeights, set_ternary_q8_act};
use riir_infer_core::gguf_loader::{GgufFile, load_qwen_deltanet_ternary_weights_gguf};
use riir_infer_core::kv_read_census::fa_layers;
use riir_infer_core::kv_token_class::{
    GEN_LEN, READER_SHARE_TRIALS_PER_BAND, ReaderShareTokenSpans, argmax_first,
    reader_share_token_spans, score_generation,
};
use riir_infer_core::reader_share_census::{
    FrozenTrial, LegRow, READER_SHARE_TASKS, ReaderShareCapture, ReaderShareState,
    ReaderShareSummary, aggregate_summary_rows, parse_frozen_corpus, reader_share_summary_payload,
};
use riir_infer_core::tokenizer::BpeTokenizer;
use riir_infer_core::types::Config;
use riir_infer_gpu::cubecl_runtime::CubeCLContext;
use riir_infer_gpu::ternary_deltanet_gpu_forward::{AttnMassTapSpec, TernaryDeltanetGpuForward};

struct Args {
    model: String,
    corpus: Option<PathBuf>,
    state: PathBuf,
    budget_mins: Option<u64>,
    prompt_only: bool,
}

fn parse_args() -> Result<Args> {
    let mut a = Args {
        model: String::new(),
        corpus: None,
        state: dirs_home().join("i1397-state/reader-share-32k-bonsai"),
        budget_mins: None,
        prompt_only: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(f) = it.next() {
        let mut val = |name: &str| -> String {
            it.next()
                .unwrap_or_else(|| panic!("--{name} needs a value"))
        };
        match f.as_str() {
            "--rs-corpus" => a.corpus = Some(val("rs-corpus").into()),
            "--rs-state" => a.state = val("rs-state").into(),
            "--rs-budget-mins" => a.budget_mins = Some(val("rs-budget-mins").parse().unwrap()),
            "--prompt-only" => a.prompt_only = true,
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            other if other.starts_with('-') => bail!("unknown arg {other}"),
            other => a.model = other.to_string(),
        }
    }
    if a.model.is_empty() {
        print_help();
        bail!(
            "usage: reader-share-gpu <bonsai.gguf> --rs-corpus <frozen corpus> [--rs-state DIR] [--prompt-only] [--rs-budget-mins N]"
        );
    }
    let Some(corpus) = a.corpus.clone() else {
        bail!("--rs-corpus is required (the frozen 32K corpus file)");
    };
    ensure!(
        corpus.exists(),
        "frozen corpus {} does not exist (ship it from the amo state dir)",
        corpus.display()
    );
    Ok(a)
}

fn print_help() {
    println!(
        "reader-share-gpu <bonsai.gguf> --rs-corpus FILE [--rs-state DIR] [--prompt-only] [--rs-budget-mins N]\n\n\
         Issue 1397 T1b: the reader-share capture legs at the 32K ladder over the\n\
         attention-mass tap (f32 GPU posture; Bonsai tokenizer — spans re-derived\n\
         and disclosed, never the frozen 0.8B advisory). Full rows (default) run a\n\
         second tap prefill over prompt+gen; --prompt-only captures the last\n\
         prompt row and decodes from its logits."
    );
}

fn dirs_home() -> PathBuf {
    std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."))
}

fn file_blake3(path: &std::path::Path) -> Result<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut h = Hasher::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f
            .read(&mut buf)
            .with_context(|| format!("read {}", path.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().to_hex().to_string())
}

/// One leg's derived Bonsai-side inputs (the frozen char spans + the
/// Bonsai tokenizer's own segmentation).
struct DriftTrial {
    tokens: Vec<usize>,
    spans: ReaderShareTokenSpans,
}

/// The [`argmax_first`] token id and its logit margin over the runner-up, so
/// the anchor can disclose a near-tie pick. Returns the INDEX, never the logit
/// value: Issue 1400 was the value used as a token id.
fn pick_with_margin(logits: &[f32]) -> (usize, f32) {
    let best = argmax_first(logits);
    let second = logits
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != best)
        .fold(f32::NEG_INFINITY, |m, (_, &v)| m.max(v));
    (best, logits[best] - second)
}

/// One leg's model-side results.
struct LegCapture {
    gen_ids: Vec<usize>,
    /// Top-2 logit margin at each generation pick (v_top − v_second),
    /// ascending step order — the knife-edge diagnostic for the anchor
    /// determinism adjudication (a near-tie pick flips across runs
    /// where a healthy-margin pick cannot).
    margins: Vec<f32>,
    capture: ReaderShareCapture,
}

/// One leg's forward work: a fresh sequence (reset + zeroed attention
/// caches), then
/// - prompt-only: ONE tap prefill over the prompt (row = the last prompt
///   position), the greedy decode continues the same state;
/// - full: plain prefill + greedy decode for the answer, then a second
///   tap prefill over prompt+gen (teacher-forced — the model's own
///   greedy output, so the forced run IS the free run numerically)
///   capturing the Q rows at every answer-predicting position.
fn run_leg_capture(
    fwd: &mut TernaryDeltanetGpuForward,
    weights: &QwenDeltaNetTernaryWeights,
    config: &Config,
    fa: &[usize],
    tokens: &[usize],
    prompt_only: bool,
) -> Result<LegCapture, String> {
    let l = tokens.len();
    let kvd = config.n_kv_head * config.head_dim;
    fwd.reset_state();
    fwd.zero_attention_caches();
    let mut margins: Vec<f32> = Vec::with_capacity(GEN_LEN);
    let (gen_ids, cap) = if prompt_only {
        let spec = AttnMassTapSpec {
            layers: fa.to_vec(),
            row_positions: vec![l - 1],
        };
        let (logits, cap) = fwd.prefill_with_attn_mass_tap(tokens, &spec);
        let mut out_ids = Vec::with_capacity(GEN_LEN);
        let (id, margin) = pick_with_margin(&logits);
        margins.push(margin);
        out_ids.push(id);
        for _ in 1..GEN_LEN {
            fwd.set_input_token(weights, *out_ids.last().expect("gen seeded"));
            let out = fwd.forward_token();
            let (id, margin) = pick_with_margin(&out);
            margins.push(margin);
            out_ids.push(id);
        }
        (out_ids, cap)
    } else {
        let logits = fwd.prefill(tokens);
        let mut out_ids = Vec::with_capacity(GEN_LEN);
        let (id, margin) = pick_with_margin(&logits);
        margins.push(margin);
        out_ids.push(id);
        for _ in 1..GEN_LEN {
            fwd.set_input_token(weights, *out_ids.last().expect("gen seeded"));
            let out = fwd.forward_token();
            let (id, margin) = pick_with_margin(&out);
            margins.push(margin);
            out_ids.push(id);
        }
        fwd.reset_state();
        fwd.zero_attention_caches();
        let mut forced = Vec::with_capacity(l + GEN_LEN);
        forced.extend_from_slice(tokens);
        forced.extend_from_slice(&out_ids[..GEN_LEN - 1]);
        let row_positions: Vec<usize> = ((l - 1)..(l + GEN_LEN - 1)).collect();
        let spec = AttnMassTapSpec {
            layers: fa.to_vec(),
            row_positions,
        };
        let (_, cap) = fwd.prefill_with_attn_mass_tap(&forced, &spec);
        (out_ids, cap)
    };
    let n_written = cap.k_prefix.first().map(Vec::len).unwrap_or(0) / kvd;
    Ok(LegCapture {
        gen_ids,
        margins,
        capture: ReaderShareCapture {
            attn_layers: fa.to_vec(),
            n_written,
            k_rows: cap.k_prefix,
            q_rows: cap.q_rows,
            q_positions: Vec::new(),
            kv_dim: kvd,
            head_dim: config.head_dim,
            n_head: config.n_head,
            n_kv_head: config.n_kv_head,
        },
    })
}

fn main() -> Result<()> {
    let args = parse_args()?;
    // f32 activations (the GPU posture's own law — the CPU census rounds
    // to 8 bits; never pool the rows).
    set_ternary_q8_act(false);

    let corpus = args.corpus.as_ref().expect("validated at parse");
    let corpus_bytes =
        std::fs::read_to_string(corpus).with_context(|| format!("read {}", corpus.display()))?;
    let corpus_digest = blake3::hash(corpus_bytes.as_bytes()).to_hex().to_string();
    let (length, trials) = parse_frozen_corpus(&corpus_bytes).map_err(anyhow::Error::msg)?;
    let wanted = 3 * READER_SHARE_TRIALS_PER_BAND;
    ensure!(
        trials.len() == 2 * wanted,
        "frozen corpus carries {} trials, want {}",
        trials.len(),
        2 * wanted
    );

    let probe = GgufFile::open(std::path::Path::new(&args.model))
        .with_context(|| format!("open {}", args.model))?;
    let tok = BpeTokenizer::from_gguf(&probe).context("bonsai BPE tokenizer from gguf")?;
    let enc = |s: &str| tok.encode(s);
    let dec = |ids: &[usize]| tok.decode(ids);

    // Re-derive every trial's token segmentation under BONSAI's tokenizer
    // (the frozen advisory is 0.8B-side; the char spans are the truth).
    // The decoded-content pin rides per trial (the freeze-time check).
    let t0 = Instant::now();
    let mut drift_trials: Vec<DriftTrial> = Vec::with_capacity(trials.len());
    let mut max_len = 0usize;
    let mut drift_min = i64::MAX;
    let mut drift_max = i64::MIN;
    for ft in &trials {
        let toks = enc(&ft.trial.text);
        let spans = reader_share_token_spans(&ft.trial, &enc)
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("trial {} bonsai spans", ft.index))?;
        let d = |span: (usize, usize)| tok.decode(&toks[span.0..span.1]).trim().to_string();
        let needle = &ft.trial.text[ft.trial.needle_char_span.0..ft.trial.needle_char_span.1];
        let word = &ft.trial.text[ft.trial.query_char_span.0..ft.trial.query_char_span.1];
        ensure!(
            d(spans.needle) == needle.trim(),
            "trial {}: bonsai needle span drifts",
            ft.index
        );
        ensure!(
            d(spans.gold) == ft.trial.gold,
            "trial {}: bonsai gold span drifts",
            ft.index
        );
        ensure!(
            d(spans.query) == word,
            "trial {}: bonsai query span drifts",
            ft.index
        );
        max_len = max_len.max(toks.len());
        let delta = toks.len() as i64 - ft.prompt_tokens as i64;
        drift_min = drift_min.min(delta);
        drift_max = drift_max.max(delta);
        drift_trials.push(DriftTrial {
            tokens: toks,
            spans,
        });
    }
    println!(
        "# bonsai re-derivation: {} trials, token delta vs the frozen advisory [{drift_min}, {drift_max}], max {max_len} tokens, in {:.1}s",
        trials.len(),
        t0.elapsed().as_secs_f32()
    );

    let state = ReaderShareState::open(&args.state).map_err(anyhow::Error::msg)?;
    let model_digest = file_blake3(std::path::Path::new(&args.model))?;
    let posture = if args.prompt_only {
        "prompt-only"
    } else {
        "full"
    };
    let meta_path = state.root.join("meta.row");
    let meta_line = format!(
        "meta model={} model_blake3={model_digest} posture={posture} length={length}\n",
        args.model
    );
    match std::fs::read_to_string(&meta_path) {
        Ok(prev) => {
            let field = |key: &str| {
                prev.lines()
                    .find_map(|l| l.split_whitespace().find_map(|f| f.strip_prefix(key)))
                    .unwrap_or_default()
                    .to_string()
            };
            ensure!(
                field("model_blake3=") == model_digest,
                "state dir is pinned to model {}, this run carries {model_digest}",
                field("model_blake3=")
            );
            ensure!(
                field("posture=") == posture,
                "state dir is pinned to posture {}, this run carries {posture} — \
                 the two capture shapes are different records, never one cursor",
                field("posture=")
            );
        }
        Err(_) => state
            .write_atomic(&meta_path, &meta_line)
            .map_err(anyhow::Error::msg)?,
    }

    let (mut config, weights) =
        load_qwen_deltanet_ternary_weights_gguf(std::path::Path::new(&args.model))
            .map_err(|e| anyhow::anyhow!("load {}: {e}", args.model))?;
    let fa = fa_layers(&weights.layer_types);
    // The KV caches size to the longest leg + the generation tail.
    config.block_size = max_len + GEN_LEN;
    println!(
        "# model: bonsai ternary | layers={} fa_layers={} heads={} kv_heads={} hd={} | block_size={} | corpus {} ({} trials) | posture={posture} | state {}",
        config.n_layer,
        fa.len(),
        config.n_head,
        config.n_kv_head,
        config.head_dim,
        config.block_size,
        corpus.display(),
        trials.len(),
        args.state.display(),
    );
    let ctx = CubeCLContext::new().map_err(|e| anyhow::anyhow!("GPU init: {e}"))?;
    let mut fwd = TernaryDeltanetGpuForward::new(&ctx, &config, &weights);

    // The leg walk (resumable, budgeted at trial boundaries).
    let started = Instant::now();
    let mut stopped_early = false;
    'tasks: for task in READER_SHARE_TASKS {
        let next = state.next_leg_index(length, task);
        let task_trials: Vec<&FrozenTrial> =
            trials.iter().filter(|t| t.trial.task == task).collect();
        for (k, ft) in task_trials.iter().enumerate().skip(next) {
            if let Some(budget) = args.budget_mins
                && started.elapsed().as_secs() > budget * 60
            {
                println!(
                    "# budget {budget}m reached at {}/{k}/{wanted} — stopping at the trial boundary (cursor resumable)",
                    task.name()
                );
                stopped_early = true;
                break 'tasks;
            }
            let dt = &drift_trials[ft.index];
            let leg_t = Instant::now();
            let leg = run_leg_capture(
                &mut fwd,
                &weights,
                &config,
                &fa,
                &dt.tokens,
                args.prompt_only,
            )
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("leg {}/{}/{k}", length, task.name()))?;
            // The Q positions ride the capture's own record (full mode
            // captures [L-1..L+6]; prompt-only [L-1]).
            let mut capture = leg.capture;
            capture.q_positions = if args.prompt_only {
                vec![dt.tokens.len() - 1]
            } else {
                ((dt.tokens.len() - 1)..(dt.tokens.len() + GEN_LEN - 1)).collect()
            };
            let gen_text = dec(&leg.gen_ids);
            let row = LegRow {
                index: k,
                task,
                band: ft.trial.band,
                key_count: ft.trial.key_count,
                gold: ft.trial.gold.clone(),
                prompt_tokens: dt.tokens.len(),
                gen_len: GEN_LEN,
                gen_ids: leg.gen_ids.clone(),
                exact: score_generation(&gen_text, &ft.trial.gold).exact,
                // The tap prefill carries no per-token NLL series (a
                // capture-only leg; T2 reads the rows, not the losses).
                mean_prompt_nll: 0.0,
                nll_count: 0,
                char_spans: [
                    ft.trial.needle_char_span,
                    ft.trial.gold_char_span,
                    ft.trial.query_char_span,
                ],
                tok_spans: [dt.spans.needle, dt.spans.gold, dt.spans.query],
                capture_digest: capture.digest_hex(),
                corpus_digest: corpus_digest.clone(),
                model_digest: model_digest.clone(),
                gen_text,
            };
            state
                .write_leg(length, task, &row, &capture)
                .map_err(anyhow::Error::msg)?;
            println!(
                "[reader-share-gpu] leg {length}/{}/{} band={} keys={} exact={} ptoks={} gen=\"{}\" in {:.1}s",
                task.name(),
                k,
                row.band,
                row.key_count,
                row.exact as u8,
                row.prompt_tokens,
                row.gen_text.replace('\n', " "),
                leg_t.elapsed().as_secs_f32()
            );
        }
    }

    // Determinism anchors: re-run leg 0 per task once the set completed,
    // byte-compare (gen ids + capture digest).
    let mut anchor_results: Vec<(&'static str, bool)> = Vec::new();
    if !stopped_early {
        for task in READER_SHARE_TASKS {
            let anchor_path = state
                .root
                .join("legs")
                .join(length.to_string())
                .join(format!("anchor_{}.row", task.name()));
            if anchor_path.exists() {
                let ok = std::fs::read_to_string(&anchor_path)
                    .map(|t| t.contains(" match=1"))
                    .unwrap_or(false);
                anchor_results.push((task.name(), ok));
                continue;
            }
            let Some(row0) = state.read_leg(length, task, 0) else {
                anchor_results.push((task.name(), false));
                continue;
            };
            let ft0 = trials
                .iter()
                .find(|t| t.trial.task == task)
                .expect("frozen trial for the task");
            let dt0 = &drift_trials[ft0.index];
            let re = run_leg_capture(
                &mut fwd,
                &weights,
                &config,
                &fa,
                &dt0.tokens,
                args.prompt_only,
            )
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("anchor {length}/{}", task.name()))?;
            let mut capture = re.capture;
            capture.q_positions = if args.prompt_only {
                vec![dt0.tokens.len() - 1]
            } else {
                ((dt0.tokens.len() - 1)..(dt0.tokens.len() + GEN_LEN - 1)).collect()
            };
            let cap_digest = capture.digest_hex();
            let cap_match = cap_digest == row0.capture_digest;
            let gen_match = re.gen_ids == row0.gen_ids;
            let ok = cap_match && gen_match;
            let gen_hash = blake3::hash(
                &re.gen_ids
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
            .to_hex()
            .to_string();
            let orig_hash = blake3::hash(
                &row0
                    .gen_ids
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
            .to_hex()
            .to_string();
            let margins_csv = re
                .margins
                .iter()
                .map(|m| format!("{m:.6}"))
                .collect::<Vec<_>>()
                .join(",");
            let line = format!(
                "anchor task={} trial=0 gen_match={} capture_match={} \
                 regen_digest={} regen_genhash={} orig_genhash={} margins={} \
                 regen_gen=\"{}\" orig_gen=\"{}\"\n",
                task.name(),
                gen_match as u8,
                cap_match as u8,
                &cap_digest[..16],
                &gen_hash[..16],
                &orig_hash[..16],
                margins_csv,
                dec(&re.gen_ids).replace('\n', " "),
                row0.gen_text.replace('\n', " "),
            );
            state
                .write_atomic(&anchor_path, &line)
                .map_err(anyhow::Error::msg)?;
            // The fresh-vs-fresh comparison needs every anchor run's
            // digest + gen hash recorded beside the previous ones (a
            // match=0 row is skipped on re-run — the history is the only
            // cross-run evidence).
            let hist_path = state
                .root
                .join("legs")
                .join(length.to_string())
                .join(format!("anchor_{}.hist", task.name()));
            let mut hist = std::fs::read_to_string(&hist_path).unwrap_or_default();
            hist.push_str(&format!(
                "hist task={} epoch={} digest={} genhash={} margins={} gen=\"{}\"\n",
                task.name(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0),
                &cap_digest[..16],
                &gen_hash[..16],
                margins_csv,
                dec(&re.gen_ids).replace('\n', " "),
            ));
            state
                .write_atomic(&hist_path, &hist)
                .map_err(anyhow::Error::msg)?;
            println!(
                "[reader-share-gpu] anchor {length}/{} gen_match={} capture_match={} margins={margins_csv}",
                task.name(),
                gen_match as u8,
                cap_match as u8
            );
            anchor_results.push((task.name(), ok));
        }
    }
    let anchor_ok = if stopped_early {
        None
    } else {
        Some(anchor_results.iter().all(|(_, ok)| *ok))
    };

    // The readshare1 summary over what ran.
    let mut all_rows = Vec::new();
    let mut legs_per_task = Vec::new();
    let mut parse_null = 0usize;
    for task in READER_SHARE_TASKS {
        let rows = state.read_all_legs(length, task, wanted);
        parse_null += rows
            .iter()
            .filter(|r| !r.gen_text.chars().any(|c| c.is_ascii_digit()))
            .count();
        legs_per_task.push((task, rows.len()));
        all_rows.extend(rows);
    }
    let summary = ReaderShareSummary {
        length,
        model_digest: model_digest.clone(),
        corpus_digest: corpus_digest.clone(),
        identity_passed: true,
        identity_digest: format!("gpu-tap-{posture}"),
        rows: aggregate_summary_rows(&all_rows),
        legs_per_task,
        wanted_per_task: wanted,
        anchor_ok,
        parse_null,
    };
    let payload = reader_share_summary_payload(&summary);
    let digest = blake3::hash(payload.as_bytes()).to_hex().to_string();
    let out = state.root.join(format!("summary_{length}.txt"));
    state
        .write_atomic(&out, &payload)
        .map_err(anyhow::Error::msg)?;
    println!("{payload}");
    println!("blake3(readshare1 payload): {digest}");
    println!("# summary: {}", out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::pick_with_margin;

    #[test]
    fn pick_is_the_index_not_the_logit_value() {
        // Top logit 15.5 sits at index 3: the id is 3, not 15.
        assert_eq!(pick_with_margin(&[1.0, 13.0, 2.0, 15.5]), (3, 2.5));
        // A tie keeps the first index and reports a zero margin.
        assert_eq!(pick_with_margin(&[16.0, 4.0, 16.0]), (0, 0.0));
    }
}
