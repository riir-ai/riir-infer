//! target-geometry-census — Issue 1270 front (the alignment-census bin
//! shape): `--self-test` runs the planted-geometry fixture battery
//! in-process; `--gguf/--out` is the census cell — identify the concept's
//! items with the checkpoint's own tokenizer (typed loud refusal when
//! unidentifiable), run one whole-prompt capture prefill per item through
//! the closed_form_write CaptureSink seam at the matched layers, read the
//! residual at the item's final token, then linear CKA vs the closed-form
//! targets per (concept, matched depth) + the shuffled regime floor + the
//! T2 noise ladder + the T4 held-out self-read arm → CGEO1 (v2) artifact +
//! BLAKE3 digest + report. `--readiness` (T3) adds the held-out few-shot
//! month-offset probe (inference-only, restricted argmax over the 12 month
//! tokens) and the typed EARLY / MID-BAND / LATE verdict record.
//! `--ablation` (T5) adds the subspace-ablation arm over the same stores
//! (matched-direction project-out / foreign-substitute vs a matched-random
//! band; diagnostic only) — needs `--concept all` for the foreign mode.
//!
//! Ternary GGUFs refuse loud BEFORE any weight load (the dense prefill's
//! batched_mlp hook is the capture seam's only write-site — the 1268
//! recorded follow-up).

use std::path::PathBuf;

use anyhow::{Context as _, Result, bail};
use riir_infer_core::closed_form_write::CaptureSink;
use riir_infer_core::deltanet::effective_rotary_dim;
use riir_infer_core::deltanet::forward::{
    HybridCache, HybridForwardScratch, PrefillContext, prefill_qwen_deltanet_into,
};
use riir_infer_core::gguf_loader::{GgufFile, load_qwen_deltanet_weights_gguf};
use riir_infer_core::rope::RopeFreqTable;
use riir_infer_core::target_geometry_ablation::{AblationConfig, run_ablation};
use riir_infer_core::target_geometry_census::{
    CensusConfig, Concept, ConceptStore, DEFAULT_SHUFFLES, ItemReadout, identify_items,
    matched_layers, probe_digest, refuse_ternary_body, run_census,
};
use riir_infer_core::target_geometry_readiness::{
    DEFAULT_SHOTS, ProbeOutcome, build_readiness, month_offset_probe, month_prompt,
    query_set_digest, restricted_argmax,
};
use riir_infer_core::tokenizer::BpeTokenizer;

fn main() -> Result<()> {
    let args = Args::parse()?;
    if args.self_test {
        let n = riir_infer_core::target_geometry_census_fixture::run_all()
            .context("fixture battery")?;
        println!("# self-test: {n} fixture gates PASS");
        return Ok(());
    }
    let gguf = args
        .gguf
        .clone()
        .context("--gguf required (or --self-test)")?;
    let out = args.out.clone().context("--out required")?;

    // Body dispatch BEFORE any weight load.
    let probe = GgufFile::open(&gguf).with_context(|| format!("open {}", gguf.display()))?;
    refuse_ternary_body(probe.tensor_info("token_embd.weight").map(|i| i.ggml_type))?;
    let tok = BpeTokenizer::from_gguf(&probe).context("BPE tokenizer from gguf")?;
    println!(
        "# tokenizer.ggml.pre = {}",
        probe
            .metadata_string("tokenizer.ggml.pre")
            .unwrap_or("<none>")
    );

    // Item identification FIRST (typed loud refusal before the weight load).
    let concepts: Vec<Concept> = match args.concept.as_str() {
        "numbers" => vec![Concept::numbers_for_max(args.max_number)?],
        "months" => vec![Concept::MonthsCircle],
        "all" => vec![
            Concept::numbers_for_max(args.max_number)?,
            Concept::MonthsCircle,
        ],
        other => bail!("--concept must be numbers|months|all, got {other}"),
    };
    let mut plans = Vec::with_capacity(concepts.len());
    for &c in &concepts {
        let values: Vec<i64> = match c {
            Concept::MonthsCircle => c.default_values(),
            _ => (0..=args.max_number).collect(),
        };
        let plan = identify_items(c, &values, &args.prefix, args.readout, |s| tok.encode(s))
            .map_err(|e| anyhow::anyhow!("{}: {e}", c.label()))?;
        let digest = probe_digest(c, args.readout, &args.prefix, &plan);
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        println!(
            "# {} [{}]: {} items identified, max item tokens {}, probe digest {}",
            c.label(),
            args.readout.label(),
            plan.values.len(),
            plan.max_item_tokens,
            &hex[..16]
        );
        plans.push((c, plan, hex));
    }
    drop(probe);

    let t0 = std::time::Instant::now();
    let model_bytes = std::fs::read(&gguf).with_context(|| format!("read {}", gguf.display()))?;
    let model_digest = blake3::hash(&model_bytes).to_hex().to_string();
    drop(model_bytes);
    let (config, weights) = load_qwen_deltanet_weights_gguf(&gguf)
        .with_context(|| format!("load {}", gguf.display()))?;
    let layers = matched_layers(args.matched_depths, config.n_layer);
    println!(
        "# model: qwen35 hybrid | body=dense | layers={} n_embd={} | matched layers {:?} | load {:.1}s | digest {}",
        config.n_layer,
        config.n_embd,
        layers,
        t0.elapsed().as_secs_f32(),
        &model_digest[..16]
    );

    // One capture prefill per item; the cache/scratch reset between items
    // (Issue 838 H1 — no realloc), the sink captures the distinct matched
    // layers, the readout row is the item's final token.
    let mut capture_layers = layers.clone();
    capture_layers.sort_unstable();
    capture_layers.dedup();
    let rope = RopeFreqTable::new(config.rope_theta, effective_rotary_dim(&config));
    // Bounded KV (the Issue-929 lesson): sized to the longest item prompt,
    // never the model's full context_length — the unbounded cache's per-item
    // reset zeroed the whole 262k-position KV (measured 5.3 s/prefill).
    let max_positions = plans
        .iter()
        .flat_map(|(_, p, _)| p.tokens.iter().map(Vec::len))
        .max()
        .unwrap_or(1);
    let mut cache =
        HybridCache::with_layer_types_bounded(&config, &weights.layer_types, max_positions);
    let mut scratch = HybridForwardScratch::new(&config);
    let mut logits = vec![0.0f32; config.vocab_size];
    let n_embd = config.n_embd;
    let mut stores = Vec::with_capacity(plans.len());
    for (concept, plan, hex) in &plans {
        let n = plan.values.len();
        let mut states = vec![vec![0.0f32; n * n_embd]; layers.len()];
        let t1 = std::time::Instant::now();
        for (i, (seq, &pos)) in plan.tokens.iter().zip(&plan.readout_pos).enumerate() {
            cache.reset();
            let mut ctx = PrefillContext::new(&config, seq.len());
            ctx.closed_form_capture = Some(CaptureSink::new(capture_layers.clone()));
            prefill_qwen_deltanet_into(
                &weights,
                &config,
                &mut cache,
                seq,
                &mut scratch,
                &rope,
                &mut ctx,
                &mut logits,
                None,
            );
            let sink = ctx
                .closed_form_capture
                .take()
                .context("capture sink vanished")?;
            if sink.rows != seq.len() || sink.n != n_embd {
                bail!(
                    "capture sink shape {}x{} vs prompt {}x{n_embd}",
                    sink.rows,
                    sink.n,
                    seq.len()
                );
            }
            for (j, &layer) in layers.iter().enumerate() {
                let li = sink
                    .layers
                    .iter()
                    .position(|&l| l == layer)
                    .context("matched layer not captured")?;
                let row = &sink.resids[li][pos * n_embd..(pos + 1) * n_embd];
                states[j][i * n_embd..(i + 1) * n_embd].copy_from_slice(row);
            }
        }
        println!(
            "# {} capture: {n} prefills in {:.1}s",
            concept.label(),
            t1.elapsed().as_secs_f32()
        );
        stores.push(ConceptStore {
            concept: *concept,
            readout: args.readout,
            values: plan.values.clone(),
            probe_digest_hex: hex.clone(),
            n_embd,
            states,
        });
    }

    let cfg = CensusConfig {
        matched_depths: args.matched_depths,
        shuffles: args.shuffles,
    };
    let t2 = std::time::Instant::now();
    let mut artifact = run_census(&model_digest, config.n_layer, &stores, &cfg)?;
    println!("# census arithmetic: {:.1}s", t2.elapsed().as_secs_f32());

    // T3: the held-out few-shot months probe (inference-only).
    if args.readiness {
        let (_, _, months_hex) = plans
            .iter()
            .find(|(c, _, _)| *c == Concept::MonthsCircle)
            .context("--readiness needs the months concept (--concept months|all)")?;
        if plans.iter().any(|(c, _, _)| *c != Concept::MonthsCircle) {
            println!(
                "# readiness: numbers concept REFUSED (multi-token answers under qwen35's \
                 digit split — a first-token argmax is not the concept's accuracy)"
            );
        }
        let (exemplars, queries) = month_offset_probe(args.shots, months_hex)?;
        let month_values = Concept::MonthsCircle.default_values();
        let mut prompts = Vec::with_capacity(queries.len());
        let mut candidates = Vec::with_capacity(queries.len());
        for q in &queries {
            let text = month_prompt(&exemplars, q);
            // The answers must identify single-token AFTER this prompt
            // (typed loud refusal otherwise) — their tokens are the
            // restricted-argmax candidates.
            let plan = identify_items(
                Concept::MonthsCircle,
                &month_values,
                &text,
                ItemReadout::SingleToken,
                |s| tok.encode(s),
            )
            .map_err(|e| anyhow::anyhow!("readiness probe answers: {e}"))?;
            candidates.push(
                plan.tokens
                    .iter()
                    .map(|t| *t.last().expect("non-empty"))
                    .collect::<Vec<usize>>(),
            );
            prompts.push(tok.encode(&text));
        }
        let qdigest = query_set_digest(&exemplars, &queries, &prompts, &candidates);
        let max_len = prompts.iter().map(Vec::len).max().unwrap_or(1);
        let mut pcache =
            HybridCache::with_layer_types_bounded(&config, &weights.layer_types, max_len);
        let t3 = std::time::Instant::now();
        let mut n_correct = 0u32;
        for ((q, seq), cand) in queries.iter().zip(&prompts).zip(&candidates) {
            pcache.reset();
            let mut ctx = PrefillContext::new(&config, seq.len());
            prefill_qwen_deltanet_into(
                &weights,
                &config,
                &mut pcache,
                seq,
                &mut scratch,
                &rope,
                &mut ctx,
                &mut logits,
                None,
            );
            if restricted_argmax(&logits, cand) == q.answer as usize {
                n_correct += 1;
            }
        }
        println!(
            "# readiness probe: {} held-out queries ({} shots, ≤ {max_len} tokens) in {:.1}s",
            queries.len(),
            args.shots,
            t3.elapsed().as_secs_f32()
        );
        let rec = build_readiness(
            &artifact,
            &ProbeOutcome {
                concept: Concept::MonthsCircle,
                shots: args.shots as u8,
                n_queries: queries.len() as u32,
                n_correct,
                query_digest_hex: qdigest,
            },
        )?;
        if rec.verdict.negative_gain_warning {
            eprintln!(
                "WARNING: readiness LATE — accuracy {:.4} above the negative-gain edge; a \
                 designed-manifold prior is predicted to HURT (paper inverted-U law)",
                rec.accuracy()
            );
        }
        artifact.readiness.push(rec);
    }

    // T5: the subspace-ablation arm over the same stores (diagnostic only).
    if args.ablation {
        if stores.len() < 2 {
            println!(
                "# T5: single concept — foreign-substitute mode OFF (mode needs a second \
                 concept's store; run --concept all)"
            );
        }
        let cfg = AblationConfig {
            controls: args.ablation_controls,
            foreign_mode: stores.len() > 1,
        };
        let t5 = std::time::Instant::now();
        let records = run_ablation(&stores, &layers, &cfg)?;
        println!(
            "# T5 ablation: {} records over {} store(s) in {:.1}s",
            records.len(),
            stores.len(),
            t5.elapsed().as_secs_f32()
        );
        artifact.ablation = records;
    }

    let out_dir = PathBuf::from(&out);
    let digest = artifact.write(&out_dir).context("write artifact")?;
    print!("{}", artifact.render(&gguf.display().to_string()));
    println!(
        "# artifact: {} (digest {digest}) [CGEO1]",
        out_dir.join("target_geometry_census.cgeo").display()
    );
    println!(
        "target-geometry-census digest={digest} rows={}",
        artifact.rows.len()
    );
    Ok(())
}

struct Args {
    gguf: Option<PathBuf>,
    out: Option<PathBuf>,
    concept: String,
    max_number: i64,
    readout: ItemReadout,
    prefix: String,
    matched_depths: usize,
    shuffles: usize,
    readiness: bool,
    shots: usize,
    ablation: bool,
    ablation_controls: usize,
    self_test: bool,
}

impl Args {
    fn parse() -> Result<Args> {
        let mut a = Args {
            gguf: None,
            out: None,
            concept: "all".into(),
            max_number: 999,
            readout: ItemReadout::SingleToken,
            prefix: String::new(),
            matched_depths: riir_infer_core::alignment_census::DEFAULT_MATCHED_DEPTHS,
            shuffles: DEFAULT_SHUFFLES,
            readiness: false,
            shots: DEFAULT_SHOTS,
            ablation: false,
            ablation_controls: riir_infer_core::target_geometry_ablation::DEFAULT_CONTROLS,
            self_test: false,
        };
        let mut it = std::env::args().skip(1);
        while let Some(flag) = it.next() {
            let mut val = || it.next().with_context(|| format!("{flag} needs a value"));
            match flag.as_str() {
                "--gguf" => a.gguf = Some(PathBuf::from(val()?)),
                "--out" => a.out = Some(PathBuf::from(val()?)),
                "--concept" => a.concept = val()?,
                "--max-number" => a.max_number = val()?.parse().context("--max-number parse")?,
                "--readout" => {
                    a.readout = match val()?.as_str() {
                        "single-token" => ItemReadout::SingleToken,
                        "last-token" => ItemReadout::LastToken,
                        other => bail!("--readout must be single-token|last-token, got {other}"),
                    }
                }
                "--prefix" => a.prefix = val()?,
                "--matched-depths" => {
                    a.matched_depths = val()?.parse().context("--matched-depths parse")?
                }
                "--shuffles" => a.shuffles = val()?.parse().context("--shuffles parse")?,
                "--readiness" => a.readiness = true,
                "--shots" => a.shots = val()?.parse().context("--shots parse")?,
                "--ablation" => a.ablation = true,
                "--ablation-controls" => {
                    a.ablation_controls = val()?.parse().context("--ablation-controls parse")?;
                    if a.ablation_controls
                        < riir_infer_core::target_geometry_ablation::MIN_CONTROLS
                    {
                        bail!(
                            "--ablation-controls must be ≥ {} (a thinner band prices nothing)",
                            riir_infer_core::target_geometry_ablation::MIN_CONTROLS
                        );
                    }
                }
                "--self-test" => a.self_test = true,
                other => bail!(
                    "unknown flag {other} (flags: --gguf --out --concept --max-number --readout \
                     --prefix --matched-depths --shuffles --readiness --shots --ablation \
                     --ablation-controls --self-test)"
                ),
            }
        }
        Ok(a)
    }
}
