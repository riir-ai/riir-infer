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
//! `--ablation-forward` (1274 T1, build with `--features ablation_forward`)
//! adds the mid-prefill forward-injection arm: per hook depth the capture
//! prefills re-run with the ablation hook armed (every prompt row projected
//! onto the complement of the matched directions at the layer boundary),
//! the hooked store reads with the same held-out folds — the ANCHOR read
//! must bit-match the T5 post-hoc read (shared arithmetic), the
//! matched-random band reuses the SAME control seeds in-forward, and the
//! propagation reads at every matched depth carry the posture finding
//! (downstream layers consume the ablated stream). Report-only; the
//! artifact's wire is untouched.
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

    // T1 (`ablation_forward`): the mid-prefill forward-injection arm — the
    // paper's literal inference-time posture (arXiv:2611.38504), beside the
    // T5 capture-side arm above. Directions + means come from the CLEAN
    // stores with the SAME T5 arithmetic; per hook depth the capture
    // prefills re-run with the hook armed and the hooked store reads with
    // the SAME held-out folds. Report-only — the artifact's wire is
    // untouched; the verdict doc is the .benchmarks record.
    #[cfg(feature = "ablation_forward")]
    if args.ablation_forward {
        forward_injection_arm(
            &stores,
            &plans,
            &config,
            &weights,
            &mut cache,
            &mut scratch,
            &rope,
            &mut logits,
            n_embd,
            &layers,
            &capture_layers,
            args.ablation_forward_rank,
            args.ablation_controls,
        )?;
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
    #[cfg(feature = "ablation_forward")]
    ablation_forward: bool,
    #[cfg(feature = "ablation_forward")]
    ablation_forward_rank: usize,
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
            #[cfg(feature = "ablation_forward")]
            ablation_forward: false,
            #[cfg(feature = "ablation_forward")]
            ablation_forward_rank: 1,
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
                    if a.ablation_controls < riir_infer_core::target_geometry_ablation::MIN_CONTROLS
                    {
                        bail!(
                            "--ablation-controls must be ≥ {} (a thinner band prices nothing)",
                            riir_infer_core::target_geometry_ablation::MIN_CONTROLS
                        );
                    }
                }
                "--ablation-forward" => {
                    #[cfg(not(feature = "ablation_forward"))]
                    bail!("--ablation-forward needs a build with --features ablation_forward");
                    #[cfg(feature = "ablation_forward")]
                    {
                        a.ablation_forward = true;
                    }
                }
                "--ablation-forward-rank" => {
                    #[cfg(not(feature = "ablation_forward"))]
                    bail!("--ablation-forward-rank needs a build with --features ablation_forward");
                    #[cfg(feature = "ablation_forward")]
                    {
                        a.ablation_forward_rank =
                            val()?.parse().context("--ablation-forward-rank parse")?;
                        if a.ablation_forward_rank == 0 {
                            bail!("--ablation-forward-rank must be ≥ 1");
                        }
                    }
                }
                "--self-test" => a.self_test = true,
                other => bail!(
                    "unknown flag {other} (flags: --gguf --out --concept --max-number --readout \
                     --prefix --matched-depths --shuffles --readiness --shots --ablation \
                     --ablation-controls --ablation-forward --ablation-forward-rank --self-test)"
                ),
            }
        }
        Ok(a)
    }
}

/// The T1 forward-injection arm (1274, feature `ablation_forward`). Per
/// clean store: intact + post-hoc reads (the SAME T5 arithmetic —
/// `matched_directions` + `centred_mean` + `project_into` + the SAME
/// held-out folds), then per hook depth one hooked capture pass per item
/// (the hook projects every prompt row at the boundary), the ANCHOR read
/// (must bit-match the post-hoc read — shared arithmetic; a divergence is
/// named loud for adjudication), the matched-random band on the SAME
/// control seeds in-forward, and the propagation reads at every other
/// matched depth (upstream depths must stay bit-CLEAN — a leak is a
/// bail). Report-only stdout; the artifact's wire is untouched.
#[cfg(feature = "ablation_forward")]
#[allow(clippy::too_many_arguments)]
fn forward_injection_arm(
    stores: &[riir_infer_core::target_geometry_census::ConceptStore],
    plans: &[(
        riir_infer_core::target_geometry_census::Concept,
        riir_infer_core::target_geometry_census::ItemPlan,
        String,
    )],
    config: &riir_infer_core::types::Config,
    weights: &riir_infer_core::deltanet::weights::QwenDeltaNetWeights,
    cache: &mut HybridCache,
    scratch: &mut HybridForwardScratch,
    rope: &RopeFreqTable,
    logits: &mut [f32],
    n_embd: usize,
    layers: &[usize],
    capture_layers: &[usize],
    rank: usize,
    controls: usize,
) -> Result<()> {
    use riir_infer_core::target_geometry_ablation::{
        ForwardHook, centred_mean, control_seed, matched_directions, project_into, random_frame,
    };
    use riir_infer_core::target_geometry_census::{SelfReadFit, self_read_folds, target_matrix};

    let t1 = std::time::Instant::now();
    let m = layers.len();
    let total_passes: usize = stores
        .iter()
        .map(|s| m * (1 + controls) * s.values.len())
        .sum();
    println!(
        "# T1 forward-injection: rank {rank}, {controls} controls/depth, {total_passes} hooked \
         capture passes (hook projects EVERY prompt row at the boundary — the global-removal \
         posture)"
    );

    for (store, (concept, plan, _hex)) in stores.iter().zip(plans) {
        assert_eq!(store.concept, *concept, "store/plan order");
        let n = store.values.len();
        let d = store.n_embd;
        let df = store.concept.target_dims();
        let f = target_matrix(store.concept, &store.values);
        let folds = self_read_folds(n, &store.probe_digest_hex);
        let frac_at = |j: usize| ((j + 1) * 1000 / m) as u32;

        // Intact reads per depth (the clean store).
        let mut intact = Vec::with_capacity(m);
        for (j, h) in store.states.iter().enumerate() {
            let fit = SelfReadFit::held_out(h, n, d, &folds).with_context(|| {
                format!(
                    "{}: intact fold degenerate at depth {}",
                    store.concept.label(),
                    frac_at(j)
                )
            })?;
            intact.push(fit.cka(&f, n, df).value);
        }
        // Post-hoc reads + the hook material per depth (identical inputs to
        // the T5 arm's own computation, so the anchor compares like-for-like).
        let mut posthoc = Vec::with_capacity(m);
        let mut proj_buf = Vec::with_capacity(n * d);
        for (j, h) in store.states.iter().enumerate() {
            let (us, _sig) =
                matched_directions(h, &f, n, d, df, store.concept).with_context(|| {
                    format!(
                        "{}: directions at depth {}",
                        store.concept.label(),
                        frac_at(j)
                    )
                })?;
            if us.len() < rank {
                bail!(
                    "{}: carrier rank {} at depth {} < rank {rank}",
                    store.concept.label(),
                    us.len(),
                    frac_at(j)
                );
            }
            let mu = centred_mean(h, n, d);
            project_into(h, &mu, &us[..rank], &[], &mut proj_buf);
            let fit = SelfReadFit::held_out(&proj_buf, n, d, &folds).with_context(|| {
                format!(
                    "{}: post-hoc fold degenerate at depth {}",
                    store.concept.label(),
                    frac_at(j)
                )
            })?;
            posthoc.push((mu, us, fit.cka(&f, n, df).value));
        }

        println!(
            "# [{}] forward-injection: {m} hook depths × (1 matched + {controls} controls) × \
             {n} items",
            store.concept.label()
        );
        for j in 0..m {
            let hook_layer = layers[j];
            let frac = frac_at(j);
            let (mu, us, posthoc_read) = &posthoc[j];
            let tdepth = std::time::Instant::now();

            // Matched capture: the hook armed at this depth's layer.
            let hooked = capture_states_hooked(
                &plan.tokens,
                &plan.readout_pos,
                config,
                weights,
                cache,
                scratch,
                rope,
                logits,
                n_embd,
                layers,
                capture_layers,
                Some(ForwardHook {
                    layer: hook_layer,
                    mu_h: mu.clone(),
                    remove: us[..rank].to_vec(),
                }),
            )
            .with_context(|| {
                format!(
                    "{}: hooked capture at depth {frac} (layer {hook_layer})",
                    store.concept.label()
                )
            })?;

            // Upstream depths must stay bit-CLEAN (the hook fires exactly once).
            for (j2, (h2, clean2)) in hooked.iter().zip(&store.states).enumerate().take(j) {
                if h2 != clean2 {
                    bail!(
                        "{}: hook d{frac} leaked upstream — depth {} rows diverged from the \
                         clean capture",
                        store.concept.label(),
                        frac_at(j2)
                    );
                }
            }
            // ANCHOR: boundary rows bit-equal the post-hoc projection.
            let mut proj = Vec::with_capacity(n * d);
            project_into(&store.states[j], mu, &us[..rank], &[], &mut proj);
            let anchor_bits = proj == hooked[j];
            if !anchor_bits {
                eprintln!(
                    "WARNING: [{}] anchor rows DIVERGED from the post-hoc projection at d{frac} \
                     — hook defect or a real posture finding; adjudicate before any verdict",
                    store.concept.label()
                );
            }
            let anchor_read = SelfReadFit::held_out(&hooked[j], n, d, &folds)
                .with_context(|| {
                    format!(
                        "{}: anchor fold degenerate at depth {frac}",
                        store.concept.label()
                    )
                })?
                .cka(&f, n, df)
                .value;

            // Band: the SAME control seeds as the post-hoc band, now
            // in-forward (mode 0, sub 0 — identical frames).
            let mut bmin = f64::INFINITY;
            let mut bmax = f64::NEG_INFINITY;
            let mut bacc = 0.0f64;
            for c in 0..controls {
                let seed = control_seed(
                    &store.probe_digest_hex,
                    frac,
                    riir_infer_core::target_geometry_ablation::AblationMode::TargetProjectOut as u8,
                    rank as u8,
                    c,
                    0,
                );
                let frame = random_frame(d, rank, seed).with_context(|| {
                    format!(
                        "{}: control frame at depth {frac} control {c}",
                        store.concept.label()
                    )
                })?;
                let ctl = capture_states_hooked(
                    &plan.tokens,
                    &plan.readout_pos,
                    config,
                    weights,
                    cache,
                    scratch,
                    rope,
                    logits,
                    n_embd,
                    layers,
                    capture_layers,
                    Some(ForwardHook {
                        layer: hook_layer,
                        mu_h: mu.clone(),
                        remove: frame,
                    }),
                )
                .with_context(|| {
                    format!(
                        "{}: control capture at depth {frac} control {c}",
                        store.concept.label()
                    )
                })?;
                let v = SelfReadFit::held_out(&ctl[j], n, d, &folds)
                    .with_context(|| {
                        format!(
                            "{}: control fold degenerate at depth {frac} control {c} — a band \
                             hole is a refusal, never a skipped control",
                            store.concept.label()
                        )
                    })?
                    .cka(&f, n, df)
                    .value;
                bmin = bmin.min(v);
                bmax = bmax.max(v);
                bacc += v;
            }
            let bmean = bacc / controls as f64;
            let dominance = (intact[j] - anchor_read) / (intact[j] - bmax).max(1e-9);
            println!(
                "# [{}] hook d{:03}/l{}: intact {:.4} | post-hoc {:.4} | anchor {:.4} (bits {}) \
                 | band [{:.4}..{:.4} mean {:.4}] | dominance {:.1} | {:.1}s",
                store.concept.label(),
                frac,
                hook_layer,
                intact[j],
                posthoc_read,
                anchor_read,
                if anchor_bits { "EQUAL" } else { "DIVERGED" },
                bmin,
                bmax,
                bmean,
                dominance,
                tdepth.elapsed().as_secs_f32()
            );
            // Propagation: every other matched depth's read on the hooked capture
            // + the state perturbation vs the clean capture (bit-equality and
            // max-abs delta — the posture finding's magnitude, not just its read).
            let mut prop = String::new();
            for (j2, h2) in hooked.iter().enumerate() {
                if j2 == j {
                    continue;
                }
                let r2 = SelfReadFit::held_out(h2, n, d, &folds)
                    .with_context(|| {
                        format!(
                            "{}: propagation fold degenerate at depth {}",
                            store.concept.label(),
                            frac_at(j2)
                        )
                    })?
                    .cka(&f, n, df)
                    .value;
                let clean2 = &store.states[j2];
                let bit_eq = h2 == clean2;
                let max_diff = h2
                    .iter()
                    .zip(clean2.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                prop.push_str(&format!(
                    " d{:03}/l{} {:.4}(intact {:.4}{})",
                    frac_at(j2),
                    layers[j2],
                    r2,
                    intact[j2],
                    if bit_eq {
                        ", bits=clean".to_string()
                    } else {
                        format!(", Δmax {max_diff:.2e}")
                    }
                ));
            }
            println!("# [{}]   propagation:{prop}", store.concept.label());
        }
    }
    println!(
        "# T1 forward-injection complete in {:.1}s",
        t1.elapsed().as_secs_f32()
    );
    Ok(())
}

/// One capture pass per item over a (possibly hooked) forward — the clean
/// capture loop's shape with the ablation hook armed. Returns one state
/// batch per MATCHED layer (row order = item order; each row is the
/// readout-position row of its layer's post-residual state). `layers` is
/// the matched list (one batch per entry), `capture_layers` its sorted
/// dedup (the sink's capture set) — the same pair the clean capture uses.
#[cfg(feature = "ablation_forward")]
#[allow(clippy::too_many_arguments)]
fn capture_states_hooked(
    tokens: &[Vec<usize>],
    readout_pos: &[usize],
    config: &riir_infer_core::types::Config,
    weights: &riir_infer_core::deltanet::weights::QwenDeltaNetWeights,
    cache: &mut HybridCache,
    scratch: &mut HybridForwardScratch,
    rope: &RopeFreqTable,
    logits: &mut [f32],
    n_embd: usize,
    layers: &[usize],
    capture_layers: &[usize],
    hook: Option<riir_infer_core::target_geometry_ablation::ForwardHook>,
) -> Result<Vec<Vec<f32>>> {
    let n = tokens.len();
    let mut states = vec![vec![0.0f32; n * n_embd]; layers.len()];
    for (i, (seq, &pos)) in tokens.iter().zip(readout_pos).enumerate() {
        cache.reset();
        let mut ctx = PrefillContext::new(config, seq.len());
        if let Some(h) = hook.as_ref() {
            ctx.ablation_hook = Some(h.clone());
        }
        ctx.closed_form_capture = Some(CaptureSink::new(capture_layers.to_vec()));
        prefill_qwen_deltanet_into(
            weights, config, cache, seq, scratch, rope, &mut ctx, logits, None,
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
            states[j][i * n_embd..(i + 1) * n_embd]
                .copy_from_slice(&sink.resids[li][pos * n_embd..(pos + 1) * n_embd]);
        }
    }
    Ok(states)
}
