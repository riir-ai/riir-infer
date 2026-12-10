//! unembed-cache-cell — Issue 1320 T1 front (the harness cell over a REAL
//! league checkpoint): `--self-test` runs the fixture gates in-process
//! (the canary vehicle); `--gguf/--corpus/--out` runs the cell:
//!
//! 1. Dense dispatch guard (the sink_audit lesson: refuse a ternary GGUF
//!    BEFORE any weight load — the dense body is this cell's only posture).
//! 2. One whole-prompt prefill; the last-layer states come off
//!    `PrefillContext::hidden_rows` (a core field — no capture feature
//!    graph). The prefill final-norms ONLY the last row in place, so the
//!    cell normalizes rows 0..N-2 itself with the same `final_norm`
//!    (every state is final-norm-normalized exactly once — the key/query
//!    spaces stay consistent with the base logits' own input space).
//! 3. Chunked base-logit pass over the normalized states (one matmat per
//!    chunk; the cell's logits are SELF-consistent — the body's own last
//!    row logits are never mixed in).
//! 4. CAL fit (first CAL_POSITIONS eval positions, subsampled) → frozen
//!    constants → ONE test read over the rest: the rule + the three
//!    floors + the F1/F4 machinery + the F2/F3 controls.
//! 5. `UNCACHE1` artifact + BLAKE3 → `--out`.
//!
//! The corpus is a plain `.txt`/`.md` file or a datasets-server page dir
//! (`load_corpus_text`). The doc-read discipline (grammar-not-answers):
//! build the stream from TRAIN-pool text — never a benchmark test split
//! (the wikitext-2 TEST split on disk stays UNUSED by this cell).

use std::path::PathBuf;

use anyhow::{bail, Context as _, Result};

use riir_infer_core::corpus_text::load_corpus_text;
use riir_infer_core::deltanet::effective_rotary_dim;
use riir_infer_core::deltanet::forward::{
    prefill_qwen_deltanet_into, HybridCache, HybridForwardScratch, PrefillContext,
};
use riir_infer_core::gguf_loader::{load_qwen_deltanet_weights_gguf, GgmlType, GgufFile};
use riir_infer_core::rope::RopeFreqTable;
use riir_infer_core::tokenizer::BpeTokenizer;
use riir_infer_core::types::rmsnorm_with_gamma_eps;
use riir_infer_core::unembed_cache_census::{self, Arm, FrozenCell};

fn main() -> Result<()> {
    let args = Args::parse()?;
    if args.self_test {
        let n = unembed_cache_census::run_self_test();
        println!("# self-test: {n} fixture gates PASS");
        return Ok(());
    }
    let gguf = args
        .gguf
        .clone()
        .context("--gguf required (or --self-test)")?;
    let corpus = args.corpus.clone().context("--corpus required")?;
    let out = args.out.clone().context("--out required")?;

    // Body dispatch BEFORE any weight load (the sink_audit lesson).
    let probe = GgufFile::open(&gguf).with_context(|| format!("open {}", gguf.display()))?;
    let is_ternary = probe
        .tensor_info("token_embd.weight")
        .map(|info| matches!(info.ggml_type, GgmlType::Q2_0 | GgmlType::PTQ1_0))
        .unwrap_or(false);
    if is_ternary {
        bail!(
            "ternary GGUF: this cell's prefill is the DENSE hybrid body only — \
             the ternary read is the recorded follow-up slice (issue 1320); \
             refusing rather than mis-shaping the file"
        );
    }

    // Corpus + tokenizer.
    let corpus_text =
        load_corpus_text(&corpus).with_context(|| format!("load corpus {}", corpus.display()))?;
    let corpus_digest = blake3::hash(corpus_text.as_bytes()).to_hex().to_string();
    let tokens: Vec<usize> = {
        let tok = BpeTokenizer::from_gguf(&probe).context("BPE tokenizer from gguf")?;
        tok.encode(&corpus_text)
    };
    if tokens.len() < args.tokens {
        bail!(
            "corpus encodes {} tokens < the read window {} — shorten --tokens or grow the corpus",
            tokens.len(),
            args.tokens
        );
    }

    // Model digest + load.
    let t0 = std::time::Instant::now();
    let model_bytes = std::fs::read(&gguf).with_context(|| format!("read {}", gguf.display()))?;
    let model_digest = blake3::hash(&model_bytes).to_hex().to_string();
    let (config, weights) = load_qwen_deltanet_weights_gguf(&gguf)
        .with_context(|| format!("load {}", gguf.display()))?;
    println!(
        "# model: qwen35 hybrid | body=dense | layers={} n_embd={} vocab={} | load {:.1}s | file {} B",
        config.n_layer,
        config.n_embd,
        config.vocab_size,
        t0.elapsed().as_secs_f32(),
        model_bytes.len()
    );
    drop(model_bytes);
    drop(probe);

    let n_tok = args.tokens;
    let seq: Vec<usize> = tokens[..n_tok].to_vec();

    // 1. Whole-prompt prefill (one pass; states land in ctx.hidden).
    let mut cache = HybridCache::with_layer_types(&config, &weights.layer_types);
    let mut scratch = HybridForwardScratch::new(&config);
    let mut prefill_ctx = PrefillContext::new(&config, n_tok);
    let rope = RopeFreqTable::new(config.rope_theta, effective_rotary_dim(&config));
    let v = config.vocab_size;
    let mut logits = vec![0.0f32; v];
    let t1 = std::time::Instant::now();
    prefill_qwen_deltanet_into(
        &weights,
        &config,
        &mut cache,
        &seq,
        &mut scratch,
        &rope,
        &mut prefill_ctx,
        &mut logits,
        None,
    );
    println!(
        "# prefill: {:.1}s ({} tokens)",
        t1.elapsed().as_secs_f32(),
        n_tok
    );

    // 2. Harvest + normalize. The prefill left rows 0..N-2 RAW (last-layer
    //    residuals) and row N-1 final-norm-normalized in place. Copy the
    //    buffer out, normalize rows 0..N-2 with the same final_norm — every
    //    row is normalized exactly once.
    let n = config.n_embd;
    let mut states = prefill_ctx.hidden_rows()[..n_tok * n].to_vec();
    for p in 0..n_tok - 1 {
        let row = &mut states[p * n..(p + 1) * n];
        rmsnorm_with_gamma_eps(row, &weights.final_norm, config.rms_norm_eps);
    }

    // 3. Static doc-wide mean (the rule's centering; the streaming variant
    //    is the T3 optional arm).
    let mut mean = vec![0.0f32; n];
    for p in 0..n_tok {
        for i in 0..n {
            mean[i] += states[p * n + i];
        }
    }
    for m in &mut mean {
        *m /= n_tok as f32;
    }

    // 4. Chunked base-logit pass: self-consistent logits for eval positions
    //    0..N-1 (the body's own last-row logits are never mixed in).
    let eval = n_tok - 1;
    let chunk = 256usize;
    let mut base_logits = vec![0.0f32; eval * v];
    let t2 = std::time::Instant::now();
    for start in (0..eval).step_by(chunk) {
        let len = chunk.min(eval - start);
        let x = &states[start * n..(start + len) * n];
        let y = &mut base_logits[start * v..(start + len) * v];
        weights.lm_head.matmat(x, y, len);
    }
    println!(
        "# base-logit pass: {:.1}s ({} eval positions x {v} vocab, chunk {chunk})",
        t2.elapsed().as_secs_f32(),
        eval
    );

    // 5. CAL fit → frozen test read.
    let cell = FrozenCell {
        states: &states,
        tokens: &tokens[..n_tok],
        mean: &mean,
        d: n,
        base_logits: &base_logits,
        vocab: v,
    };
    let t3 = std::time::Instant::now();
    let (rule, knn, cc, dyn_c) = unembed_cache_census::fit_cal(&cell);
    println!(
        "# cal fit: {:.1}s (rule θ={} s={} α={} | knn λ={} T={} | cc λ={} T={} | dyn lr={})",
        t3.elapsed().as_secs_f32(),
        rule.theta,
        rule.slope,
        rule.alpha,
        knn.lambda,
        knn.temp,
        cc.lambda,
        cc.temp,
        dyn_c.lr
    );
    let t4 = std::time::Instant::now();
    let (reads, f2_gain, f3_gain, (ci_lo, ci_hi)) =
        unembed_cache_census::test_read(&cell, rule, knn, cc, dyn_c);
    println!("# test read: {:.1}s", t4.elapsed().as_secs_f32());
    println!("# rule 95% CI [{ci_lo:+.6}, {ci_hi:+.6}]");

    // 6. Report + artifact.
    let cell_id = format!(
        "model {}/corpus {}/tokens {}",
        &model_digest[..12],
        &corpus_digest[..12],
        n_tok
    );
    let (payload, digest) =
        unembed_cache_census::artifact(&cell_id, &reads, f2_gain, f3_gain, (ci_lo, ci_hi));
    std::fs::create_dir_all(&out).with_context(|| format!("mkdir {}", out.display()))?;
    let artifact_path = out.join("uncache1.txt");
    std::fs::write(&artifact_path, &payload)
        .with_context(|| format!("write {}", artifact_path.display()))?;
    println!(
        "# artifact: {} (blake3 {})",
        artifact_path.display(),
        digest
    );

    for r in &reads {
        println!(
            "arm {} gain {:+.6} n {} | near {:+.6} beyond {:+.6} echo_hit {:.4}",
            r.arm.name(),
            r.gain,
            r.n,
            r.gain_near,
            r.gain_beyond,
            r.echo_hit_mass
        );
    }
    println!("F2 shuffled-value gain {f2_gain:+.6} (must vanish)");
    println!("F3 random-key gain {f3_gain:+.6} (must vanish)");
    // The verdict lines are typed, never pooled: a MISS prints, it never
    // hides (the issue's discipline: a miss demotes in the same commit).
    let rule_row = reads.iter().find(|r| r.arm == Arm::Rule).unwrap();
    if rule_row.gain <= 0.0 {
        println!(
            "VERDICT: rule MISS (gain {} ≤ 0) — the arm demotes on this read",
            rule_row.gain
        );
    } else if rule_row.gain_beyond <= 0.0 {
        println!(
            "VERDICT: rule gain {} is NEAR-ONLY (beyond-horizon {}) — memory-proof MISS",
            rule_row.gain, rule_row.gain_beyond
        );
    } else if f2_gain.abs() > rule_row.gain.abs() * 0.5 {
        println!(
            "VERDICT: F2 did NOT vanish ({} vs {}) — binding not proven",
            f2_gain, rule_row.gain
        );
    } else {
        println!(
            "VERDICT: rule gain {:+.6} beyond-horizon {:+.6}, F2/F3 vanished — cell READ",
            rule_row.gain, rule_row.gain_beyond
        );
    }
    Ok(())
}

struct Args {
    self_test: bool,
    gguf: Option<PathBuf>,
    corpus: Option<PathBuf>,
    out: Option<PathBuf>,
    tokens: usize,
}

impl Args {
    fn parse() -> Result<Self> {
        let mut it = std::env::args().skip(1);
        let mut a = Args {
            self_test: false,
            gguf: None,
            corpus: None,
            out: None,
            tokens: 4_096,
        };
        while let Some(arg) = it.next() {
            match arg.as_str() {
                "--self-test" => a.self_test = true,
                "--gguf" => a.gguf = Some(PathBuf::from(next_val(&mut it, "--gguf")?)),
                "--corpus" => a.corpus = Some(PathBuf::from(next_val(&mut it, "--corpus")?)),
                "--out" => a.out = Some(PathBuf::from(next_val(&mut it, "--out")?)),
                "--tokens" => {
                    a.tokens = next_val(&mut it, "--tokens")?
                        .parse()
                        .context("--tokens <int>")?
                }
                other => bail!("unknown arg {other} (see the module doc)"),
            }
        }
        Ok(a)
    }
}

fn next_val(it: &mut impl Iterator<Item = String>, flag: &str) -> Result<String> {
    it.next().context(format!("{flag} needs a value"))
}
