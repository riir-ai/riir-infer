//! `i1254_capture` — the Plato's-Key cell's resumable per-fact capture
//! phase (Issue 1254 A1).
//!
//! One side per invocation (`--side donor|recipient`): loads its model
//! (donor = ternary PQ2_0 via the ternary forward's `layer_capture` tap;
//! recipient = llama BASE via the Issue-395 [`CaptureHook`]), walks the
//! canonical corpus ([`riir_infer_core::i1254_corpus`]) in order, and
//! writes per-fact band keys + recall rows into the resumable capture
//! store. The fit phase joins the two stores (the P4 driver, next unit;
//! the fit math is the landed [`riir_infer_core::i1254_fit`]).
//!
//! Resume law (owner compute decree): a killed/rebooted run re-enters and
//! skips every fact already rowed (its keys file validated first) — the
//! append-only store IS the checkpoint.
//!
//! ```bash
//! cargo run --release --bin i1254_capture --features deltanet_ternary_inference -- \
//!     --side donor --donor /path/Ternary-Bonsai-2.5-27B-PQ2_0.gguf \
//!     --state .i1254_state/ --ctx 512
//! cargo run --release --bin i1254_capture -- \
//!     --side recipient --recipient /path/Llama-3.2-3B-Base.Q8_0.gguf \
//!     --state .i1254_state/ --ctx 512
//! ```
//!
//! A feature-off build refuses the donor side LOUD (exit 3) — never a
//! silent half-run. Not a benchmark: wall clocks are provenance only.
//!
//! [`CaptureHook`]: riir_infer_core::i1254_capture::CaptureHook

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};

use riir_infer_core::gguf_loader::{GgufFile, load_llama_weights_gguf};
use riir_infer_core::i1254_capture::{
    CaptureHook, CaptureMeta, CaptureRow, CaptureStore, argmax_first, depth_band, file_blake3,
    recall_decision, subject_tokens,
};
use riir_infer_core::i1254_corpus::{
    Fact, MATCH_WINDOW_TOKENS, Split, build_prompt, corpus_digest, load_corpus, prompt_parts,
    relation_of, split_assignment_digest, split_of,
};
use riir_infer_core::tokenizer::BpeTokenizer;
use riir_infer_core::transformer::{
    ForwardContext, MultiLayerKVCache, NoHook, forward_llama, forward_llama_hooked,
};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut side: Option<String> = None;
    let mut recipient: Option<String> = None;
    let mut donor: Option<String> = None;
    let mut state = PathBuf::from(".i1254_state/");
    let mut ctx = 512usize;
    let mut limit: Option<usize> = None;
    let mut ternary = false;
    let mut rels: Option<String> = None;
    let mut per_rel_limit: Option<usize> = None;
    let mut dump: Option<PathBuf> = None;
    let mut eos_suppress: usize = 0;
    let mut few_shot: usize = 0;
    let mut few_shot_rels: Option<String> = None;

    while let Some(a) = args.next() {
        match a.as_str() {
            "--side" => side = Some(args.next().context("--side needs a value")?),
            "--recipient" => recipient = Some(args.next().context("--recipient needs a value")?),
            "--donor" => donor = Some(args.next().context("--donor needs a value")?),
            "--state" => state = PathBuf::from(args.next().context("--state needs a value")?),
            "--ctx" => {
                ctx = args
                    .next()
                    .context("--ctx needs a value")?
                    .parse()
                    .context("--ctx must be an integer")?
            }
            "--ternary" => ternary = true,
            "--limit" => {
                limit = Some(
                    args.next()
                        .context("--limit needs a value")?
                        .parse()
                        .context("--limit must be an integer")?,
                )
            }
            "--rels" => rels = Some(args.next().context("--rels needs a value")?),
            "--per-rel-limit" => {
                per_rel_limit = Some(
                    args.next()
                        .context("--per-rel-limit needs a value")?
                        .parse()
                        .context("--per-rel-limit must be an integer")?,
                )
            }
            "--few-shot" => {
                few_shot = args
                    .next()
                    .context("--few-shot needs a value")?
                    .parse()
                    .context("--few-shot must be an integer")?;
            }
            "--few-shot-rels" => {
                few_shot_rels = Some(args.next().context("--few-shot-rels needs a value")?);
            }
            "--eos-suppress-window" => {
                eos_suppress = args
                    .next()
                    .context("--eos-suppress-window needs a value")?
                    .parse()
                    .context("--eos-suppress-window must be an integer")?;
            }
            "--dump-continuations" => {
                dump = Some(PathBuf::from(
                    args.next().context("--dump-continuations needs a value")?,
                ))
            }
            other => bail!("unknown arg {other:?}"),
        }
    }
    let side = side.context("--side donor|recipient is required")?;
    let facts = load_corpus().map_err(|e| anyhow::anyhow!("corpus: {e}"))?;
    eprintln!(
        "[p0] corpus: {} facts · corpus_digest {} · split_digest {}",
        facts.len(),
        corpus_digest(),
        split_assignment_digest(&facts)
    );

    let diag = DiagDump::new(rels.as_deref(), per_rel_limit, dump.as_deref())?;
    let mut diag = diag;
    let res = match side.as_str() {
        "recipient" => {
            let path = recipient.context("--recipient PATH is required for --side recipient")?;
            if ternary {
                run_recipient_ternary(&path, &state, &facts, ctx, limit, eos_suppress, few_shot, few_shot_rels.as_deref(), &mut diag)
            } else {
                run_recipient(&path, &state, &facts, ctx, limit, &mut diag)
            }
        }
        "donor" => {
            if ternary {
                bail!(
                    "--ternary applies to --side recipient only — the donor side is \
                      always the ternary body (A1 donor of record)"
                )
            }
            let path = donor.context("--donor PATH is required for --side donor")?;
            run_donor(&path, &state, &facts, ctx, limit, eos_suppress, few_shot, few_shot_rels.as_deref(), &mut diag)
        }
        other => bail!("--side must be donor|recipient, got {other:?}"),
    };
    if let Err(e) = &res {
        let msg = format!("{e:#}");
        if msg.contains("CAPTURE NEEDS THE TERNARY FEATURE") {
            std::process::exit(3);
        }
    }
    res
}

/// The row's split char, RECOMPUTED from the corpus at write time (the
/// join re-checks it — one law, two enforcement points).
fn split_char_of(fact: &Fact) -> char {
    match split_of(&fact.subj) {
        Split::Train => 'T',
        Split::Val => 'V',
        Split::Test => 'S',
    }
}

fn run_recipient(
    path: &str,
    state: &Path,
    facts: &[Fact],
    ctx: usize,
    limit: Option<usize>,
    diag: &mut DiagDump,
) -> Result<()> {
    let recipient_path = PathBuf::from(path);
    let gguf = GgufFile::open(&recipient_path)
        .with_context(|| format!("opening recipient {}", recipient_path.display()))?;
    let arch = gguf.architecture().unwrap_or("unknown").to_string();
    if arch != "llama" {
        bail!(
            "recipient GGUF header architecture is '{arch}', expected 'llama' \
             (the architecture law: headers, never filenames)"
        );
    }
    let tok = BpeTokenizer::from_gguf(&gguf).context("recipient BPE tokenizer")?;
    drop(gguf);
    let (mut config, weights) = load_llama_weights_gguf(&recipient_path)
        .with_context(|| format!("loading recipient weights {}", recipient_path.display()))?;
    // ⛔ ctx clamp: the checkpoint's context_length must never size the
    // KV cache — clamp to the actual sequence budget.
    config.block_size = ctx;
    let rope_table = weights.build_rope_freq_table(&config);
    eprintln!(
        "[p0] recipient: d={} layers={} kv_heads={} head_dim={} vocab={} rope_factors={} ctx_clamped={}",
        config.n_embd,
        config.n_layer,
        config.n_kv_head,
        config.head_dim,
        config.vocab_size,
        weights.rope_freq_weights.is_some(),
        config.block_size
    );
    eprintln!(
        "[p0] provenance: blake3 {} …",
        file_blake3(&recipient_path)?
    );

    let band = depth_band(config.n_layer);
    let band_static: &'static [usize] = Box::leak(band.clone().into_boxed_slice());
    eprintln!(
        "[p0] depth band 22–38%: layers {band:?} of {}",
        config.n_layer
    );

    // ── G3 real-model identity: plain ≡ hooked(NoHook), bit-exact ──
    {
        let probe = "The capital of France is";
        let tokens = tok.encode_with_bos(probe);
        let run = |hooked: bool| -> Vec<Vec<f32>> {
            let cache = &mut MultiLayerKVCache::new(&config);
            let mut fctx = ForwardContext::new(&config);
            fctx.rope_freq_table = rope_table.clone();
            let mut hook = NoHook;
            let mut snap = Vec::new();
            for (pos, &t) in tokens.iter().enumerate() {
                let logits = if hooked {
                    forward_llama_hooked(&mut fctx, &weights, cache, t, pos, &config, &mut hook)
                } else {
                    forward_llama(&mut fctx, &weights, cache, t, pos, &config)
                };
                snap.push(logits.to_vec());
            }
            snap
        };
        let plain = run(false);
        let hooked = run(true);
        for (pos, (a, b)) in plain.iter().zip(&hooked).enumerate() {
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "G3 REAL-MODEL IDENTITY FAILED at pos {pos} logit {i} — the seam is not a no-op"
                );
            }
        }
        eprintln!("[p1] G3 PASS: {} positions bit-identical", plain.len());
    }

    let store = CaptureStore::open(state, "recipient").context("capture store")?;
    let done = store.load_done()?;
    eprintln!("[p2] resume: {} fact(s) already captured", done.len());

    let mut attempted = 0usize;
    let mut hits = 0usize;
    let mut skips_boundary = 0usize;
    let mut skips_ctx = 0usize;
    let mut resumed = 0usize;
    let t0 = Instant::now();
    for (fi, fact) in facts.iter().enumerate() {
        if done.contains(&fi) {
            resumed += 1;
            continue;
        }
        if limit.is_some_and(|l| attempted >= l) {
            break;
        }
        if !diag.pass(fact.rel) {
            continue;
        }
        attempted += 1;
        let rel = relation_of(fact.rel).map_err(|e| anyhow::anyhow!("fact {fi}: {e}"))?;
        let prompt = build_prompt(rel, &fact.subj);
        let (prefix, _suffix) = prompt_parts(rel, &fact.subj);
        let split_char = split_char_of(fact);
        let row_base =
            |boundary_ok: bool, recall: bool, note: &str, subj_pos: usize, n_tokens: usize| {
                CaptureRow {
                    fact: fi,
                    rel: fact.rel.to_string(),
                    split: split_char,
                    subj_pos,
                    n_tokens,
                    recall,
                    boundary_ok,
                    note: note.to_string(),
                }
            };
        let Ok((tokens, subj_pos)) = subject_tokens(&tok, &prompt, &prefix) else {
            skips_boundary += 1;
            store.append_row(&row_base(false, false, "boundary", 0, 0))?;
            continue;
        };
        if tokens.len() + MATCH_WINDOW_TOKENS + 1 > ctx {
            skips_ctx += 1;
            store.append_row(&row_base(true, false, "ctx", subj_pos, tokens.len()))?;
            continue;
        }
        // Prefill with the capture hook armed at the subject position only
        // (the other positions run the plain forward — NoHook monomorphizes
        // away there by construction).
        let cache = &mut MultiLayerKVCache::new(&config);
        let mut fctx = ForwardContext::new(&config);
        fctx.rope_freq_table = rope_table.clone();
        let mut hook = CaptureHook::new(band_static);
        let mut logits = Vec::new();
        for (pos, &t) in tokens.iter().enumerate() {
            let out = if pos == subj_pos {
                hook = CaptureHook::new(band_static);
                forward_llama_hooked(&mut fctx, &weights, cache, t, pos, &config, &mut hook)
                    .to_vec()
            } else {
                forward_llama(&mut fctx, &weights, cache, t, pos, &config).to_vec()
            };
            logits = out;
        }
        // Greedy window (the paired filter's recipient half).
        let mut gen_toks: Vec<usize> = Vec::with_capacity(MATCH_WINDOW_TOKENS);
        let mut next = argmax_first(&logits);
        for _ in 0..MATCH_WINDOW_TOKENS {
            if next == tok.eos_id() {
                break;
            }
            gen_toks.push(next);
            let pos = tokens.len() + gen_toks.len() - 1;
            let out = forward_llama(&mut fctx, &weights, cache, next, pos, &config).to_vec();
            next = argmax_first(&out);
        }
        let hit = recall_decision(&gen_toks, &tok, fact, rel);
        if hit {
            hits += 1;
        }
        diag.record(fi, fact, &prompt, &gen_toks, &tok, hit)?;
        // Keys: the captured band slots (never a half-captured write —
        // every slot must have snapped, else refuse loud).
        let mut planes: Vec<Vec<f32>> = Vec::with_capacity(band.len());
        for (slot, captured) in hook.captured.iter().enumerate() {
            match captured {
                Some(v) => planes.push(v.clone()),
                None => bail!(
                    "fact {fi}: band slot {slot} (layer {}) did not capture — the hook saw fewer layers than the band",
                    band[slot]
                ),
            }
        }
        store.write_keys(fi, &planes)?;
        store.append_row(&row_base(true, hit, "", subj_pos, tokens.len()))?;
        if attempted.is_multiple_of(25) {
            eprintln!(
                "[p2] {attempted} facts ({hits} recalled) in {:.1?}",
                t0.elapsed()
            );
        }
    }
    let meta = CaptureMeta {
        side: "recipient".into(),
        model_path: recipient_path.display().to_string(),
        model_blake3: file_blake3(&recipient_path)?,
        n_layer: config.n_layer,
        band,
        dim: config.n_embd,
        ctx,
        facts_attempted: attempted,
        recall_hits: hits,
        skips_boundary,
        skips_ctx,
    };
    store.write_meta(&meta)?;
    eprintln!(
        "[done] recipient capture: {attempted} attempted ({resumed} resumed-past), {hits} recalled, \
         boundary skips {skips_boundary}, ctx skips {skips_ctx} in {:.1?}",
        t0.elapsed()
    );
    Ok(())
}

fn run_donor(
    path: &str,
    state: &Path,
    facts: &[Fact],
    ctx: usize,
    limit: Option<usize>,
    eos_suppress: usize,
    few_shot: usize,
    few_shot_rels: Option<&str>,
    diag: &mut DiagDump,
) -> Result<()> {
    run_ternary_side(path, state, "donor", facts, ctx, limit, eos_suppress, few_shot, few_shot_rels, diag)
}

/// The A2 ternary recipient capture (Issue 1254): the SAME ternary
/// capture loop as the donor, side `recipient` — the Bonsai-2-27B
/// recipient of record (PQ2_0, header-verified `qwen35`) captured at
/// the 22–38% band with its own greedy recall (the paired filter's
/// recipient half). The store shape is identical, so the eval bin's
/// join + fit + arms run unchanged over the A2 pair.
fn run_recipient_ternary(
    path: &str,
    state: &Path,
    facts: &[Fact],
    ctx: usize,
    limit: Option<usize>,
    eos_suppress: usize,
    few_shot: usize,
    few_shot_rels: Option<&str>,
    diag: &mut DiagDump,
) -> Result<()> {
    let recipient_path = PathBuf::from(path);
    let gguf = GgufFile::open(&recipient_path)
        .with_context(|| format!("opening recipient {}", recipient_path.display()))?;
    let arch = gguf.architecture().unwrap_or("unknown").to_string();
    if arch != "qwen35" {
        bail!(
            "ternary recipient GGUF header architecture is '{arch}', expected 'qwen35' \n             (the architecture law: headers, never filenames — the A2 recipient of \n             record is Ternary-Bonsai-2-27B-PQ2_0)"
        );
    }
    drop(gguf);
    run_ternary_side(path, state, "recipient", facts, ctx, limit, eos_suppress, few_shot, few_shot_rels, diag)
}

/// The ternary capture loop, parameterized by store side (`donor` =
/// the A1 donor Bonsai-2.5, `recipient` = the A2 ternary recipient
/// Bonsai-2). The dense-body refusal stays: BOTH sides of the cell
/// are ternary PQ2_0 checkpoints (sink_audit's globals-tensor dtype
/// discriminator, before any weight load).
fn run_ternary_side(
    path: &str,
    state: &Path,
    side: &str,
    facts: &[Fact],
    ctx: usize,
    limit: Option<usize>,
    eos_suppress: usize,
    few_shot: usize,
    few_shot_rels: Option<&str>,
    diag: &mut DiagDump,
) -> Result<()> {
    #[cfg(not(feature = "deltanet_ternary_inference"))]
    {
        let _ = (path, state, side, facts, ctx, limit);
        bail!(
            "TERNARY CAPTURE NEEDS THE TERNARY FEATURE (exit 3): rebuild with \
             --features deltanet_ternary_inference — both sides of the cell run the \
             ternary body (the A1 donor Bonsai-2.5 and the A2 recipient Bonsai-2, \
             both PQ2_0); a feature-off build refuses, never a silent skip."
        );
    }
    #[cfg(feature = "deltanet_ternary_inference")]
    {
        use riir_infer_core::deltanet::forward::{
            HybridCache, HybridForwardScratch, effective_rotary_dim,
        };
        use riir_infer_core::deltanet::ternary_forward::forward_qwen_deltanet_ternary_with_capture;
        use riir_infer_core::gguf_loader::load_qwen_deltanet_ternary_weights_gguf;
        use riir_infer_core::rope::RopeFreqTable;

        let side_path = PathBuf::from(path);
        // The ternary body discriminator (sink_audit's law): the globals
        // tensor's dtype decides — BEFORE any weight load.
        {
            use riir_infer_core::gguf_loader::GgmlType;
            let probe = GgufFile::open(&side_path)
                .with_context(|| format!("open {}", side_path.display()))?;
            let is_ternary = probe
                .tensor_info("token_embd.weight")
                .map(|info| matches!(info.ggml_type, GgmlType::Q2_0 | GgmlType::PTQ1_0))
                .unwrap_or(false);
            if !is_ternary {
                bail!(
                    "ternary GGUF body is DENSE — both sides of the cell are the PQ2_0\
                     ternary checkpoints (the A1 donor Bonsai-2.5, the A2 recipient\
                     Bonsai-2); a dense body is not this cell's arm"
                );
            }
        }
        let (mut don_config, don_weights) = load_qwen_deltanet_ternary_weights_gguf(&side_path)
            .with_context(|| format!("load ternary weights {}", side_path.display()))?;
        let gguf = GgufFile::open(&side_path)?;
        let tok = BpeTokenizer::from_gguf(&gguf).context("donor BPE tokenizer")?;
        drop(gguf);
        // Issue-929 clamp: never the model's 128k-class block_size.
        don_config.block_size = ctx;
        let don_rope = RopeFreqTable::new(don_config.rope_theta, effective_rotary_dim(&don_config));
        eprintln!(
            "[p3] ternary({side}): layers={} n_embd={} folded={} vocab={} ctx_clamped={}",
            don_config.n_layer,
            don_config.n_embd,
            don_weights.rotation.is_some(),
            don_config.vocab_size,
            don_config.block_size
        );
        eprintln!("[p3] provenance: blake3 {} …", file_blake3(&side_path)?);

        let band = depth_band(don_config.n_layer);
        eprintln!(
            "[p3] depth band 22–38%: layers {band:?} of {}",
            don_config.n_layer
        );

        let store = CaptureStore::open(state, side).context("capture store")?;
        let done = store.load_done()?;
        eprintln!("[p3] resume: {} fact(s) already captured", done.len());

        let mut attempted = 0usize;
        let mut hits = 0usize;
        let mut skips_boundary = 0usize;
        let mut skips_ctx = 0usize;
        let mut resumed = 0usize;
        let t0 = Instant::now();
        for (fi, fact) in facts.iter().enumerate() {
            if done.contains(&fi) {
                resumed += 1;
                continue;
            }
            if limit.is_some_and(|l| attempted >= l) {
                break;
            }
            if !diag.pass(fact.rel) {
                continue;
            }
            attempted += 1;
            let rel = relation_of(fact.rel).map_err(|e| anyhow::anyhow!("fact {fi}: {e}"))?;
            let prompt = build_prompt(rel, &fact.subj);
            let (prefix, _suffix) = prompt_parts(rel, &fact.subj);
            let split_char = split_char_of(fact);
            let row_base =
                |boundary_ok: bool, recall: bool, note: &str, subj_pos: usize, n_tokens: usize| {
                    CaptureRow {
                        fact: fi,
                        rel: fact.rel.to_string(),
                        split: split_char,
                        subj_pos,
                        n_tokens,
                        recall,
                        boundary_ok,
                        note: note.to_string(),
                    }
                };
            let Some((probe_tokens, probe_subj_pos)) = subject_tokens(&tok, &prompt, &prefix)
                .map_err(|e| e.to_string())
                .ok()
            else {
                skips_boundary += 1;
                store.append_row(&row_base(false, false, "boundary", 0, 0))?;
                continue;
            };
            // The i1259 F1 arm: N few-shot exemplars (same relation, TRAIN
            // split, deterministic corpus order, never this fact) prefix the
            // probe — the format anchor against the echo-loop degeneration
            // (the T0+F2 classification: 7 relations emit the prompt's own
            // phrasing back instead of the answer). Per-segment tokenization
            // with boundary asserts: exemplar tokens (no BOS) ++ probe tokens
            // (with BOS); the capture position shifts by the prefix length.
            // Default 0 = tokens/subj_pos are the probe's own, byte-identical.
            // Per-relation arming (the v1 lesson measured): few-shot anchors
            // the echo family (co 12/12, an 9/12, lg 11/12 under F1+F2) but
            // BREAKS relations F2 already solved (c fell 11/12 -> 0/12 — the
            // model chains the exemplar list instead of answering, recency
            // anchored on the last block entry). --few-shot-rels names the
            // relations that get the anchor; the rest stay F2-only. The
            // first-N-in-corpus-order selection is replaced by stride
            // sampling (decorrelates the recency tail) + an explicit
            // probe-subject exclusion (a block entry sharing the probe's
            // subject pre-answers or mis-answers it).
            let few_shot_armed = few_shot > 0
                && match few_shot_rels {
                    None => true,
                    Some(csv) => csv
                        .split(',')
                        .map(|r| r.trim())
                        .filter(|r| !r.is_empty())
                        .any(|r| r == fact.rel),
                };
            let mut exemplar_toks: Vec<usize> = Vec::new();
            if few_shot_armed {
                let subj_n = fact.subj.to_lowercase();
                let train_of_rel: Vec<usize> = facts
                    .iter()
                    .enumerate()
                    .filter(|(xi, xf)| {
                        xf.rel == fact.rel
                            && *xi != fi
                            && split_of(&xf.subj) == Split::Train
                            && !xf.subj.to_lowercase().contains(&subj_n)
                            && !subj_n.contains(&xf.subj.to_lowercase())
                    })
                    .map(|(xi, _)| xi)
                    .collect();
                let count = train_of_rel.len();
                if count < few_shot {
                    bail!(
                        "fact {fi}: --few-shot {few_shot} requested but only {count} \
                         eligible TRAIN-split exemplars exist for relation {}",
                        fact.rel
                    );
                }
                let stride = (count / few_shot).max(1);
                let start = fi % count;
                let mut picked = 0usize;
                let mut k = start;
                while picked < few_shot {
                    let xi = train_of_rel[(k % count + count) % count];
                    k += stride;
                    let xf = &facts[xi];
                    let xr = relation_of(xf.rel).map_err(|e| anyhow::anyhow!("fact {xi}: {e}"))?;
                    let mut block_text = build_prompt(xr, &xf.subj);
                    block_text.push(' ');
                    block_text.push_str(xf.obj.first().map(String::as_str).unwrap_or(""));
                    block_text.push_str("\n\n");
                    let seg = tok.encode(&block_text);
                    if seg.is_empty() {
                        bail!("fact {fi}: exemplar {xi} encoded empty");
                    }
                    exemplar_toks.extend_from_slice(&seg);
                    picked += 1;
                }
            }
            let mut tokens = probe_tokens;
            let mut subj_pos = probe_subj_pos;
            if !exemplar_toks.is_empty() {
                // Boundary asserts (per-segment law): the exemplar prefix
                // carries no BOS (the probe's own BOS at index 0 stays the
                // sequence start only when the prefix is PREPENDED before it
                // — instead the prefix rides AFTER the BOS: BOS + exemplars
                // + probe-body). Rebuild: probe_tokens[0] is BOS; splice the
                // exemplars between BOS and the probe body.
                let bos = tokens[0];
                let body = tokens[1..].to_vec();
                let mut full = Vec::with_capacity(exemplar_toks.len() + 1 + body.len());
                full.push(bos);
                full.extend_from_slice(&exemplar_toks);
                full.extend_from_slice(&body);
                // Asserts: BOS at 0; the probe body is a suffix; the subject
                // position shifted by exactly the exemplar length.
                assert_eq!(full[0], bos, "F1: BOS must stay at index 0");
                assert_eq!(&full[full.len() - body.len()..], &body[..], "F1: probe body must survive the splice");
                tokens = full;
                subj_pos = exemplar_toks.len() + probe_subj_pos;
            }
            if tokens.len() + MATCH_WINDOW_TOKENS + 1 > ctx {
                skips_ctx += 1;
                store.append_row(&row_base(true, false, "ctx", subj_pos, tokens.len()))?;
                continue;
            }
            let cache = &mut HybridCache::with_layer_types_bounded(
                &don_config,
                &don_weights.layer_types,
                ctx,
            );
            let scratch = &mut HybridForwardScratch::new(&don_config);
            // The forward returns a slice INTO the caller's buffer.
            let mut logits = vec![0.0f32; don_config.vocab_size];
            let mut band_keys: Vec<Vec<f32>> = band
                .iter()
                .map(|_| vec![0.0f32; don_config.n_embd])
                .collect();
            // The forward writes INTO the caller's `logits` buffer and
            // returns the live prefix — capture its length (the borrow
            // ends with the statement), never a self-copy.
            let mut out_len = logits.len();
            for (pos, &t) in tokens.iter().enumerate() {
                let capture = if pos == subj_pos {
                    Some(&mut band_keys[..])
                } else {
                    None
                };
                let out = forward_qwen_deltanet_ternary_with_capture(
                    &mut logits,
                    &don_weights,
                    cache,
                    t,
                    pos,
                    &don_config,
                    scratch,
                    &don_rope,
                    capture,
                );
                out_len = out.len();
            }
            // Greedy window (the paired filter's donor half).
            // The i1259 F2 arm: when --eos-suppress-window K is armed and the
            // argmax is EOS within the first K generated tokens, EOS is masked
            // out of a scratch copy of the CURRENT step's live logits and the
            // masked argmax continues instead — the T0 classification measured
            // 47 percent immediate-EOS rows on this donor (the decode refuses
            // raw completions it actually knows: " Alexander Graham" then
            // EOS). Default 0 = the loop is bit-identical to the unarmed
            // capture. The suppression reads the RETURNED slice of the step
            // that produced `next` (the v1 bug indexed the caller buffer with
            // the stale prefill out_len after a greedy forward had drained it
            // — panic 248320-vs-0, job 365a4d62); the scratch reuses one
            // allocation across the window (no per-step realloc).
            let mut eos_scratch: Vec<f32> = Vec::new();
            let mut gen_toks: Vec<usize> = Vec::with_capacity(MATCH_WINDOW_TOKENS);
            let mut live: &[f32] = &logits[..out_len];
            for _ in 0..MATCH_WINDOW_TOKENS {
                let mut next = argmax_first(live);
                if next == tok.eos_id() {
                    if !(eos_suppress > 0 && gen_toks.len() < eos_suppress) {
                        break;
                    }
                    eos_scratch.clear();
                    eos_scratch.extend_from_slice(live);
                    eos_scratch[tok.eos_id()] = f32::NEG_INFINITY;
                    next = argmax_first(&eos_scratch);
                    if next == tok.eos_id() {
                        break;
                    }
                }
                gen_toks.push(next);
                let pos = tokens.len() + gen_toks.len() - 1;
                let out = forward_qwen_deltanet_ternary_with_capture(
                    &mut logits,
                    &don_weights,
                    cache,
                    next,
                    pos,
                    &don_config,
                    scratch,
                    &don_rope,
                    None,
                );
                live = out;
            }
            let hit = recall_decision(&gen_toks, &tok, fact, rel);
            if hit {
                hits += 1;
            }
            diag.record(fi, fact, &prompt, &gen_toks, &tok, hit)?;
            store.write_keys(fi, &band_keys)?;
            store.append_row(&row_base(true, hit, "", subj_pos, tokens.len()))?;
            if attempted.is_multiple_of(10) {
                eprintln!(
                    "[p3] {attempted} facts ({hits} recalled) in {:.1?}",
                    t0.elapsed()
                );
            }
        }
        let meta = CaptureMeta {
            side: side.into(),
            model_path: side_path.display().to_string(),
            model_blake3: file_blake3(&side_path)?,
            n_layer: don_config.n_layer,
            band,
            dim: don_config.n_embd,
            ctx,
            facts_attempted: attempted,
            recall_hits: hits,
            skips_boundary,
            skips_ctx,
        };
        store.write_meta(&meta)?;
        eprintln!(
            "[done] donor capture: {attempted} attempted ({resumed} resumed-past), {hits} recalled, \
             boundary skips {skips_boundary}, ctx skips {skips_ctx} in {:.1?}",
            t0.elapsed()
        );
        Ok(())
    }
}

/// The i1259 diagnostic surface (default-absent = byte-identical legs): a
/// relation filter + per-relation cap for cheap targeted runs, and an
/// optional sidecar JSONL persisting the greedy continuations the store
/// rows drop (the zero-relation classification needs the TEXT, not just
/// the recall bool). Every armed behavior is opt-in by flag; unarmed legs
/// are bit-identical to the 58c4e48 capture.
struct DiagDump {
    file: Option<std::fs::File>,
    per_rel: Option<usize>,
    counts: std::collections::HashMap<String, usize>,
}

impl DiagDump {
    fn new(
        rels: Option<&str>,
        per_rel: Option<usize>,
        dump: Option<&Path>,
    ) -> Result<Self> {
        let rel_set: Option<std::collections::HashSet<String>> = rels.map(|s| {
            s.split(',')
                .map(|r| r.trim().to_string())
                .filter(|r| !r.is_empty())
                .collect()
        });
        if let Some(set) = &rel_set {
            for r in set {
                relation_of(r).map_err(|e| anyhow::anyhow!("--rels: {e}"))?;
            }
        }
        if rel_set.is_some() || per_rel.is_some() {
            eprintln!(
                "[diag] relation filter armed: rels={:?} per-rel-limit={per_rel:?}",
                rel_set
            );
        }
        let file = match dump {
            Some(p) => {
                let f = std::fs::File::create(p)
                    .with_context(|| format!("--dump-continuations {}", p.display()))?;
                eprintln!("[diag] continuation dump armed: {}", p.display());
                Some(f)
            }
            None => None,
        };
        Ok(Self {
            file,
            per_rel,
            counts: std::collections::HashMap::new(),
        })
    }

    /// Relation admission: the filter (when armed) plus the per-relation
    /// cap. Runs BEFORE `attempted` increments, so both counters count
    /// only admitted facts.
    fn pass(&mut self, rel: &str) -> bool {
        if self.per_rel.is_none() {
            return true;
        }
        let c = self.counts.entry(rel.to_string()).or_insert(0);
        if *c >= self.per_rel.unwrap_or(usize::MAX) {
            return false;
        }
        *c += 1;
        true
    }

    /// Persist the greedy continuation verbatim (detokenized), the
    /// verdict, and the accepted objects — the classification record.
    /// Write errors refuse loud: a diagnostic that silently loses rows is
    /// worse than no diagnostic.
    fn record(
        &mut self,
        fi: usize,
        fact: &Fact,
        prompt: &str,
        gen_toks: &[usize],
        tok: &BpeTokenizer,
        hit: bool,
    ) -> Result<()> {
        use std::io::Write;
        let Some(f) = self.file.as_mut() else { return Ok(()) };
        let continuation = if gen_toks.is_empty() {
            String::new()
        } else {
            tok.decode(&gen_toks[..gen_toks.len().min(MATCH_WINDOW_TOKENS)])
        };
        let line = format!(
            "{{\"fact\":{fi},\"rel\":{},\"subj\":{},\"prompt\":{},\"continuation\":{},\"n_gen\":{},\"recall\":{},\"objects\":{}}}\n",
            json_str(fact.rel),
            json_str(&fact.subj),
            json_str(prompt),
            json_str(&continuation),
            gen_toks.len(),
            hit,
            json_str(&fact.obj.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(" | ")),
        );
        f.write_all(line.as_bytes())
            .with_context(|| format!("diag continuation dump write (fact {fi})"))?;
        Ok(())
    }
}
/// Minimal JSON string escape (the corpus surface is plain text; this
/// covers quotes, backslashes and control bytes without a serde dep).
fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
