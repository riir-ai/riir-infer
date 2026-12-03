//! i1269 census-capture — the GPU decode posture of the Issue-1268
//! alignment census (the league-relevant qwen3.8 family):
//! `--gguf <league Q4_K_M> --corpus <text> --out <dir> --rotate-copy` —
//! capture the 27B dense checkpoint's residual stream through the Metal
//! dense session's decode `forward_token_capture` (the SAME post-layer
//! residual tap the CPU CaptureSink observes; the forward is the shipped
//! league decode lane, packed Q4_K in-kernel — the CPU prefill's ~110 GB
//! f32 residency is infeasible at 27B on every rig), then the SAME census
//! arithmetic + ALGC1 artifact (`run_census` + `rotate_model_states`,
//! consumed from `riir_infer_core::alignment_census`, never forked).
//!
//! One decode pass over the probe window serves BOTH the states (per-layer
//! rows, the sink.resids layout) and the KL snapshots (the decode logits
//! at position `prefix-1` are exactly the CPU prefill's next-token logits
//! for that prefix). G1 determinism: run twice, artifacts byte-identical.
//! The self-pair ≈ 0 and the rotated-copy ≈ 0 are the hook's own
//! falsifiers (the i1268 fixture semantics at the real checkpoint).

use std::path::PathBuf;

use anyhow::{Context as _, Result, bail};
use riir_infer_core::alignment_census::{
    CensusConfig, DEFAULT_K_MAX, DEFAULT_KL_POSITIONS, DEFAULT_MATCHED_DEPTHS, KlSnapshot,
    ModelStore, rotate_model_states,
};
use riir_infer_core::corpus_text::load_corpus_text;
use riir_infer_gpu::qwen38_dense_cubecl::Qwen38WgpuForward;

fn main() -> Result<()> {
    let args = Args::parse()?;
    if args.self_test {
        bail!(
            "--self-test is the CPU census bin's arm (alignment-census, root feature \
             alignment_census) — this bin is the GPU capture posture"
        );
    }
    let gguf = args.gguf.clone().context("--gguf required")?;
    let corpus = args.corpus.clone().context("--corpus required")?;
    let out = args.out.clone().context("--out required")?;
    let window = args.tokens;
    if !window.is_power_of_two() {
        bail!(
            "--tokens must be a power of two (the Haar descent needs a dyadic window), got {window}"
        );
    }

    // Corpus + tokenizer + the digest-keyed deterministic window offset —
    // the CPU census bin's exact derivation (byte-compatible: the same
    // corpus selects the same window across postures).
    let corpus_text =
        load_corpus_text(&corpus).with_context(|| format!("load corpus {}", corpus.display()))?;
    let corpus_digest = blake3::hash(corpus_text.as_bytes()).to_hex().to_string();
    let tokens = {
        let probe = riir_infer_core::gguf_loader::GgufFile::open(&gguf)
            .with_context(|| format!("open {} for the tokenizer", gguf.display()))?;
        let tok = riir_infer_core::tokenizer::BpeTokenizer::from_gguf(&probe)
            .context("gpt2 BPE tokenizer from gguf")?;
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

    let store_a = capture_store_gpu(&gguf, &seq, DEFAULT_KL_POSITIONS, "a")?;
    let store_b = if args.rotate_copy {
        let rotated_states = rotate_model_states(&store_a.states, store_a.n_embd)?;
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
    } else {
        let b = args
            .gguf_b
            .clone()
            .context("--gguf-b required (or --rotate-copy)")?;
        capture_store_gpu(&b, &seq, DEFAULT_KL_POSITIONS, "b")?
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
    let title_a = gguf.display().to_string();
    let title_b = if args.rotate_copy {
        "<rotated copy of a>".to_string()
    } else {
        args.gguf_b
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default()
    };
    print!("{}", artifact.render(&title_a, &title_b));
    let rows = artifact.rows.len();
    println!(
        "# artifact: {} (digest {digest}) [ALGC1]",
        out_dir.join("alignment_census.algc").display()
    );
    println!("alignment-census digest={digest} rows={rows}");
    Ok(())
}

/// The GPU decode capture: load the Metal dense session (packed Q4_K
/// in-kernel — the league serving posture), decode the probe window once
/// with ALL layers captured, harvest states + KL from the same pass.
fn capture_store_gpu(
    gguf: &std::path::Path,
    seq: &[usize],
    kl_positions: usize,
    label: &str,
) -> Result<ModelStore> {
    let t0 = std::time::Instant::now();
    // Streaming file digest (blake3 over the raw bytes, 64 KiB chunks) —
    // the same digest spelling the CPU census pins, without the 17 GB read.
    let model_digest = {
        use std::io::Read;
        let mut file =
            std::fs::File::open(gguf).with_context(|| format!("open {}", gguf.display()))?;
        let mut hasher = blake3::Hasher::new();
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            let n = file
                .read(&mut buf)
                .with_context(|| format!("read {}", gguf.display()))?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        hasher.finalize().to_hex().to_string()
    };

    let window = seq.len();
    // The decode session: ctx covers the window (+1 for the one-past decode
    // position bound), ingest chunk 64 (the packed-Q4 load posture).
    let mut fwd = Qwen38WgpuForward::new(gguf, window + 1, 64)
        .map_err(|e| anyhow::anyhow!("gpu session: {e}"))?;
    let n_layer = fwd.config.n_layer;
    let n_embd = fwd.config.n_embd;
    let vocab = fwd.config.vocab_size;
    println!(
        "# model {label}: qwen3.8 dense | body=gpu-decode | layers={n_layer} n_embd={n_embd} | load {:.1}s | digest {}",
        t0.elapsed().as_secs_f32(),
        &model_digest[..16]
    );

    // states[layer] = flat [window × n_embd] row-major, positions ascending
    // — the sink.resids layout, rebuilt from the per-position readbacks.
    let capture_layers: Vec<usize> = (0..n_layer).collect();
    let mut states: Vec<Vec<f32>> = vec![Vec::with_capacity(window * n_embd); n_layer];
    // The KL prefixes: the CPU bin's even spread, kept exact. The decode
    // logits at position `prefix - 1` are exactly the CPU prefill's
    // next-token logits for that prefix.
    let mut kl_prefixes: Vec<usize> = Vec::new();
    for p in 1..=kl_positions {
        let prefix = window * p / kl_positions;
        if prefix > 0 && prefix <= window && kl_prefixes.last() != Some(&prefix) {
            kl_prefixes.push(prefix);
        }
    }
    let mut kl_rows: std::collections::BTreeMap<usize, Vec<f32>> = Default::default();

    let t1 = std::time::Instant::now();
    for (pos, &token) in seq.iter().enumerate() {
        let token = u32::try_from(token).with_context(|| format!("token id {token} over u32"))?;
        let (_, logits, rows) = fwd
            .forward_token_capture(token, pos, &capture_layers)
            .map_err(|e| anyhow::anyhow!("decode capture at pos {pos}: {e}"))?;
        assert_eq!(rows.len(), n_layer, "capture rows vs layers");
        for (li, row) in rows.into_iter().enumerate() {
            assert_eq!(row.len(), n_embd, "capture row width vs n_embd");
            states[li].extend_from_slice(&row);
        }
        if kl_prefixes.contains(&(pos + 1)) {
            kl_rows.insert(pos + 1, logits);
        }
    }
    let mut kl = Vec::with_capacity(kl_rows.len());
    for prefix in kl_prefixes {
        let logits = kl_rows
            .remove(&prefix)
            .context("KL prefix logits vanished")?;
        assert_eq!(logits.len(), vocab, "KL logits width vs vocab");
        kl.push(KlSnapshot { prefix, logits });
    }
    println!(
        "# {label} gpu capture pass: {:.1}s ({} layers x {} positions, n={n_embd}, {} KL prefixes)",
        t1.elapsed().as_secs_f32(),
        n_layer,
        window,
        kl.len()
    );

    Ok(ModelStore {
        digest_hex: model_digest,
        n_layer,
        n_embd,
        window,
        states,
        kl,
    })
}

struct Args {
    gguf: Option<PathBuf>,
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
            gguf: None,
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
                "--gguf" | "--gguf-a" => a.gguf = Some(PathBuf::from(val()?)),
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
                    "unknown flag {other} (flags: --gguf --gguf-b --corpus --out --tokens \
                     --k-max --matched-depths --kl-temperature --rotate-copy --self-test)"
                ),
            }
        }
        Ok(a)
    }
}
