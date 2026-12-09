//! alignment-census — Issue 1268 front (the spike-code-census bin shape):
//! `--self-test` runs the fixture gates in-process (the canary vehicle);
//! `--gguf-a/--gguf-b/--corpus/--out` is the census cell — capture BOTH
//! checkpoints' residual-stream states over ONE pinned probe window, then
//! the four closed-form terms at matched relative depths (Procrustes
//! nuclear-norm / Koopman ΔH / Haar dyadic / sparse top-32 KL) → ALGC1
//! artifact + BLAKE3 digest + report.
//!
//! Body dispatch (the sink_audit lesson: detect the body BEFORE any weight
//! load):
//!
//! - DENSE: the whole-prompt prefill with the `closed_form_write`
//!   CaptureSink seam (the batched_mlp hook).
//! - TERNARY (i1268 item 1, feature `alignment_census_ternary`, implies
//!   `deltanet_ternary_inference`; a folded league file needs
//!   `bonsai2_hadamard` at the RUN's build): the decode body's Issue-594
//!   capture hook (`forward_qwen_deltanet_ternary_with_capture` — the
//!   same post-layer residual tap), the cache bounded to the probe window
//!   (the Issue-929 lesson), and the KL prefix logits harvested from the
//!   same decode pass (no re-decode). A build without the feature refuses
//!   a ternary GGUF loud, naming the rebuild.
//!
//! `--rotate-copy` is the REAL-state falsifier arm: B = a seeded Givens
//! rotation of A's captures (digest provenance spelled `rotated@<digest>`),
//! which must read ≈ 0 — the coordinate-frame invariance on real states
//! (posture-independent: the states are f32 residual rows in both).

use std::path::PathBuf;

use anyhow::{Context as _, Result, bail};
use riir_infer_core::alignment_census::{
    CensusConfig, DEFAULT_K_MAX, DEFAULT_KL_POSITIONS, DEFAULT_MATCHED_DEPTHS, KlSnapshot,
    ModelStore,
};
use riir_infer_core::closed_form_write::CaptureSink;
use riir_infer_core::corpus_text::load_corpus_text;
use riir_infer_core::deltanet::effective_rotary_dim;
use riir_infer_core::deltanet::forward::{
    HybridCache, HybridForwardScratch, PrefillContext, prefill_qwen_deltanet_into,
};
use riir_infer_core::gguf_loader::{GgmlType, GgufFile, load_qwen_deltanet_weights_gguf};
use riir_infer_core::rope::RopeFreqTable;
use riir_infer_core::tokenizer::BpeTokenizer;

fn main() -> Result<()> {
    let args = Args::parse()?;
    if args.self_test {
        let n = riir_infer_core::alignment_census_fixture::run_all().context("fixture battery")?;
        #[allow(unused_mut)]
        let mut total = n;
        #[cfg(feature = "alignment_census_ternary")]
        {
            let t = riir_infer_core::alignment_census_fixture::ternary::run_all()
                .context("ternary fixture battery")?;
            total += t;
        }
        #[cfg(not(feature = "alignment_census_ternary"))]
        let _ = &mut total;
        println!("# self-test: {total} fixture gates PASS");
        return Ok(());
    }
    let gguf_a = args
        .gguf_a
        .clone()
        .context("--gguf-a required (or --self-test)")?;
    let corpus = args.corpus.clone().context("--corpus required")?;
    let out = args.out.clone().context("--out required")?;
    let rotate_copy = args.rotate_copy;
    let gguf_b = if rotate_copy {
        None
    } else {
        Some(
            args.gguf_b
                .clone()
                .context("--gguf-b required (or --rotate-copy)")?,
        )
    };

    let window = args.tokens;
    if !window.is_power_of_two() {
        bail!(
            "--tokens must be a power of two (the Haar descent needs a dyadic window), got {window}"
        );
    }

    // Body dispatch BEFORE any weight load (the sink_audit lesson):
    // detect each side's body from the GGUF header, then run BOTH through
    // the SAME body's capture posture — a mixed pair is refused loud (the
    // terms compare matched depths; a dense-vs-ternary pair is not a
    // same-body comparison and the window models would disagree anyway).
    let mut bodies: Vec<(&str, bool)> = Vec::new();
    for (label, path) in [("a", gguf_a.as_path())]
        .into_iter()
        .chain(gguf_b.iter().map(|p| ("b", p.as_path())))
    {
        let probe =
            GgufFile::open(path).with_context(|| format!("open {label} {}", path.display()))?;
        let is_ternary = probe
            .tensor_info("token_embd.weight")
            .map(|info| matches!(info.ggml_type, GgmlType::Q2_0 | GgmlType::PTQ1_0))
            .unwrap_or(false);
        bodies.push((label, is_ternary));
    }
    let a_ternary = bodies[0].1;
    if bodies.iter().any(|(_, t)| *t != a_ternary) {
        bail!(
            "mixed bodies: the census pairs one body class (both dense or both ternary); \
             got a mix"
        );
    }
    if a_ternary {
        #[cfg(not(feature = "alignment_census_ternary"))]
        {
            let _ = &bodies;
            bail!(
                "ternary GGUF: the ternary capture posture needs --features \
                 alignment_census_ternary (implies deltanet_ternary_inference; a folded \
                 league file also needs bonsai2_hadamard at the run's build) — the dense \
                 loader would mis-shape a PQ2_0 file"
            );
        }
        #[cfg(feature = "alignment_census_ternary")]
        let _ = &bodies;
    }

    // Corpus + tokenizer (the fleet corpus loader) + the digest-keyed
    // deterministic window offset (the 1241 pattern: no unseeded draw).
    let corpus_text =
        load_corpus_text(&corpus).with_context(|| format!("load corpus {}", corpus.display()))?;
    let corpus_digest = blake3::hash(corpus_text.as_bytes()).to_hex().to_string();
    let tokens = {
        let probe = GgufFile::open(&gguf_a).context("reopen gguf-a for the tokenizer")?;
        let tok = BpeTokenizer::from_gguf(&probe).context("gpt2 BPE tokenizer from gguf")?;
        tok.encode(&corpus_text)
    };
    if tokens.len() < window {
        bail!(
            "corpus encodes {} tokens < the census window {window} — shorten --tokens or grow the corpus",
            tokens.len()
        );
    }
    let mut seed_rng = riir_infer_core::alignment_census_fixture::SplitMix64(u64::from_le_bytes(
        blake3::hash(corpus_digest.as_bytes()).as_bytes()[..8]
            .try_into()
            .expect("8-byte slice"),
    ));
    let offset = (seed_rng.next_u64() as usize) % (tokens.len() - window + 1);
    let seq: Vec<usize> = tokens[offset..offset + window].to_vec();
    println!(
        "# probe window: tokens[{offset}..{}] ({} of {}) | corpus digest {}",
        offset + window,
        window,
        tokens.len(),
        &corpus_digest[..16.min(corpus_digest.len())]
    );

    // Model A: load + capture (ALL layers) + the KL prefix passes.
    let store_a = capture_store_dispatch(&gguf_a, &seq, DEFAULT_KL_POSITIONS, "a", a_ternary)?;
    let store_b = match &gguf_b {
        Some(path) => capture_store_dispatch(path, &seq, DEFAULT_KL_POSITIONS, "b", a_ternary)?,
        None => {
            // The real-state falsifier arm: B = a Givens rotation of A's
            // captures, keyed on A's own digest (deterministic).
            let rotated_states = riir_infer_core::alignment_census::rotate_model_states(
                &store_a.states,
                store_a.n_embd,
            )?;
            println!(
                "# posture: --rotate-copy (B = rotated A; the coordinate-frame falsifier on real states)"
            );
            ModelStore {
                digest_hex: format!("rotated@{}", store_a.digest_hex),
                n_layer: store_a.n_layer,
                n_embd: store_a.n_embd,
                window: store_a.window,
                states: rotated_states,
                kl: store_a.kl.clone(),
            }
        }
    };

    let cfg = CensusConfig {
        k_max: args.k_max,
        matched_depths: args.matched_depths,
        kl_temperature: args.kl_temperature,
    };
    let t2 = std::time::Instant::now();
    let artifact =
        riir_infer_core::alignment_census::run_census(&store_a, &store_b, &cfg, &corpus_digest)
            .context("census arithmetic")?;
    println!("# census arithmetic: {:.1}s", t2.elapsed().as_secs_f32());

    let out_dir = PathBuf::from(&out);
    let digest = artifact.write(&out_dir).context("write artifact")?;
    let title_a = gguf_a.display().to_string();
    let title_b = gguf_b
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "<rotated copy of a>".to_string());
    print!("{}", artifact.render(&title_a, &title_b));
    let rows = artifact.rows.len();
    println!(
        "# artifact: {} (digest {digest}) [ALGC1]",
        out_dir.join("alignment_census.algc").display()
    );
    println!("alignment-census digest={digest} rows={rows}");
    Ok(())
}

/// Body dispatch: route to the dense or ternary capture posture by the
/// header-detected body class (the dispatch decision was made BEFORE any
/// weight load; `is_ternary` is that detection's result).
fn capture_store_dispatch(
    gguf: &std::path::Path,
    seq: &[usize],
    kl_positions: usize,
    label: &str,
    is_ternary: bool,
) -> Result<ModelStore> {
    if is_ternary {
        #[cfg(feature = "alignment_census_ternary")]
        {
            capture_store_ternary(gguf, seq, kl_positions, label)
        }
        #[cfg(not(feature = "alignment_census_ternary"))]
        {
            let _ = (gguf, seq, kl_positions, label);
            unreachable!("ternary posture refused loud at the dispatch gate")
        }
    } else {
        capture_store(gguf, seq, kl_positions, label)
    }
}

/// Stream-hash a file in 4 MiB chunks — the 27B league files are ~7.25 GB
/// and a whole-file `fs::read` would spike RSS by the file size for a
/// digest. (Ternary-posture only: the dense files hashed so far are
/// 0.8B-class and the dense path reads them whole.)
#[cfg(feature = "alignment_census_ternary")]
fn hash_file_streaming(path: &std::path::Path) -> Result<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut h = blake3::Hasher::new();
    let mut buf = vec![0u8; 4 * 1024 * 1024];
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

/// Load a TERNARY qwen35-hybrid checkpoint (the folded league files need
/// `bonsai2_hadamard` at the build — the loader refuses loud otherwise),
/// capture ALL layers' post-layer residual states via the decode body's
/// Issue-594 hook over the probe window, and harvest the KL prefix logits
/// from the SAME decode pass (the decode posture yields logits at every
/// position; no fresh prefix re-decodes).
#[cfg(feature = "alignment_census_ternary")]
fn capture_store_ternary(
    gguf: &std::path::Path,
    seq: &[usize],
    kl_positions: usize,
    label: &str,
) -> Result<ModelStore> {
    use riir_infer_core::alignment_census::ternary_posture::capture_states_ternary;
    use riir_infer_core::gguf_loader::load_qwen_deltanet_ternary_weights_gguf;

    let t0 = std::time::Instant::now();
    let model_digest = hash_file_streaming(gguf)?;
    let (config, weights) = load_qwen_deltanet_ternary_weights_gguf(gguf)
        .with_context(|| format!("load {}", gguf.display()))?;
    let folded = weights.rotation.is_some();
    println!(
        "# model {label}: qwen35 hybrid | body=ternary{} | layers={} n_embd={} | load {:.1}s | digest {}",
        if folded { " (folded)" } else { "" },
        config.n_layer,
        config.n_embd,
        t0.elapsed().as_secs_f32(),
        &model_digest[..16]
    );

    let t1 = std::time::Instant::now();
    let out = capture_states_ternary(&weights, &config, seq, kl_positions, 32)
        .map_err(anyhow::Error::msg)
        .with_context(|| format!("{label} capture pass"))?;
    let n_states = out.states.len();
    println!(
        "# {label} capture pass: {:.1}s ({} layers x {} positions, n={}) — KL prefixes {}",
        t1.elapsed().as_secs_f32(),
        n_states,
        seq.len(),
        config.n_embd,
        out.kl.len(),
    );

    Ok(ModelStore {
        digest_hex: model_digest,
        n_layer: config.n_layer,
        n_embd: config.n_embd,
        window: seq.len(),
        states: out.states,
        kl: out.kl,
    })
}

/// Load a dense qwen35-hybrid checkpoint, run the whole-prompt capture
/// prefill (ALL layers via the CaptureSink), then the KL prefix passes.
fn capture_store(
    gguf: &std::path::Path,
    seq: &[usize],
    kl_positions: usize,
    label: &str,
) -> Result<ModelStore> {
    let t0 = std::time::Instant::now();
    let model_bytes = std::fs::read(gguf).with_context(|| format!("read {}", gguf.display()))?;
    let model_digest = blake3::hash(&model_bytes).to_hex().to_string();
    let (config, weights) = load_qwen_deltanet_weights_gguf(gguf)
        .with_context(|| format!("load {}", gguf.display()))?;
    println!(
        "# model {label}: qwen35 hybrid | body=dense | layers={} n_embd={} | load {:.1}s | file {} B | digest {}",
        config.n_layer,
        config.n_embd,
        t0.elapsed().as_secs_f32(),
        model_bytes.len(),
        &model_digest[..16]
    );
    drop(model_bytes);

    // The capture pass: ALL layers, whole prompt (the sink rides the
    // whole-prompt prefill only — chunking would break its row bookkeeping).
    let layers: Vec<usize> = (0..config.n_layer).collect();
    let mut cache = HybridCache::with_layer_types(&config, &weights.layer_types);
    let mut scratch = HybridForwardScratch::new(&config);
    let mut prefill_ctx = PrefillContext::new(&config, seq.len());
    prefill_ctx.closed_form_capture = Some(CaptureSink::new(layers.clone()));
    let rope = RopeFreqTable::new(config.rope_theta, effective_rotary_dim(&config));
    let v = config.vocab_size;
    let mut logits = vec![0.0f32; v];
    let t1 = std::time::Instant::now();
    prefill_qwen_deltanet_into(
        &weights,
        &config,
        &mut cache,
        seq,
        &mut scratch,
        &rope,
        &mut prefill_ctx,
        &mut logits,
        None,
    );
    let sink = prefill_ctx
        .closed_form_capture
        .take()
        .context("capture sink vanished")?;
    assert_eq!(sink.rows, seq.len(), "capture rows must equal the window");
    assert_eq!(sink.n, config.n_embd, "capture residual width vs config");
    println!(
        "# {label} capture pass: {:.1}s ({} layers x {} positions, n={})",
        t1.elapsed().as_secs_f32(),
        sink.layers.len(),
        sink.rows,
        sink.n
    );
    let states = sink.resids;

    // The KL prefix passes: fresh cache + scratch per prefix (no capture —
    // the sink's row bookkeeping is whole-prompt-only), logits at each
    // prefix boundary. Prefixes spread evenly over the window, ascending;
    // the last prefix is the full window.
    let mut kl = Vec::with_capacity(kl_positions);
    for p in 1..=kl_positions {
        let prefix = seq.len() * p / kl_positions;
        if prefix == 0 || prefix > seq.len() {
            continue;
        }
        let mut p_cache = HybridCache::with_layer_types(&config, &weights.layer_types);
        let mut p_scratch = HybridForwardScratch::new(&config);
        let mut p_ctx = PrefillContext::new(&config, prefix);
        let mut p_logits = vec![0.0f32; v];
        prefill_qwen_deltanet_into(
            &weights,
            &config,
            &mut p_cache,
            &seq[..prefix],
            &mut p_scratch,
            &rope,
            &mut p_ctx,
            &mut p_logits,
            None,
        );
        kl.push(KlSnapshot {
            prefix,
            logits: p_logits,
        });
    }
    println!("# {label} KL passes: {} prefixes", kl.len());

    Ok(ModelStore {
        digest_hex: model_digest,
        n_layer: config.n_layer,
        n_embd: config.n_embd,
        window: seq.len(),
        states,
        kl,
    })
}

// `rotate_model_states` moved to `riir_infer_core::alignment_census`
// (i1269: the GPU capture bin consumes the same construction — one home,
// never a per-bin copy; a divergent rotation would compare different
// falsifier models).

struct Args {
    gguf_a: Option<PathBuf>,
    gguf_b: Option<PathBuf>,
    corpus: Option<PathBuf>,
    out: Option<PathBuf>,
    tokens: usize,
    k_max: usize,
    matched_depths: usize,
    kl_temperature: f32,
    rotate_copy: bool,
    self_test: bool,
}

impl Args {
    fn parse() -> Result<Args> {
        let mut a = Args {
            gguf_a: None,
            gguf_b: None,
            corpus: None,
            out: None,
            tokens: 256,
            k_max: DEFAULT_K_MAX,
            matched_depths: DEFAULT_MATCHED_DEPTHS,
            kl_temperature: 1.0,
            rotate_copy: false,
            self_test: false,
        };
        let mut it = std::env::args().skip(1);
        while let Some(flag) = it.next() {
            let mut val = || it.next().with_context(|| format!("{flag} needs a value"));
            match flag.as_str() {
                "--gguf-a" => a.gguf_a = Some(PathBuf::from(val()?)),
                "--gguf-b" => a.gguf_b = Some(PathBuf::from(val()?)),
                "--corpus" => a.corpus = Some(PathBuf::from(val()?)),
                "--out" => a.out = Some(PathBuf::from(val()?)),
                "--tokens" => a.tokens = val()?.parse().context("--tokens parse")?,
                "--k-max" => a.k_max = val()?.parse().context("--k-max parse")?,
                "--matched-depths" => {
                    a.matched_depths = val()?.parse().context("--matched-depths parse")?
                }
                "--kl-temperature" => {
                    a.kl_temperature = val()?.parse().context("--kl-temperature parse")?
                }
                "--rotate-copy" => a.rotate_copy = true,
                "--self-test" => a.self_test = true,
                other => bail!(
                    "unknown flag {other} (flags: --gguf-a --gguf-b --corpus --out --tokens \
                     --k-max --matched-depths --kl-temperature --rotate-copy --self-test)"
                ),
            }
        }
        Ok(a)
    }
}
