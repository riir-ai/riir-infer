//! Issue 1243 T3-d slice 3 — the trace-Hessian integration cell bin.
//!
//! Consumes the T3-a2 trace harvest (`i1243_trace_harvest` jsonl, 512/512
//! BLAKE3-pinned greedy traces) by REPLAYING each recorded trace through
//! the same dense GPU session (`Qwen38WgpuForward::forward_token_capture`,
//! ALL layers) and feeding every decode step's per-layer capture rows into
//! the [`riir_infer_gpu::i1243_trace_hessian::TraceHessianSink`]. At run
//! end the sink folds to per-layer [`riir_infer_core::trace_hessian::LayerHessian`]
//! statistics and `plan_family_requant` emits the per-family requant plan
//! (the load-seam `scale_clip` generalization — never a GGUF write).
//!
//! **Replay-verify is the content gate.** The harvest's decode is greedy
//! (first-index ties, bit-reproducible at the same posture), so the replay
//! re-derives every recorded token: step i's returned argmax MUST equal
//! `trace_ids[i]`. A mismatch refuses loud naming (trace idx, step,
//! expected, got) — posture drift (env, driver, weights) can never poison
//! the activation census silently. `--no-replay-verify` is the disclosed
//! escape (the rows stay teacher-forced on the recorded ids; the artifact
//! posture line names it).
//!
//! **Capture scope: decode steps only.** The chunked prefill path's
//! capture seam is unproven (the 1245 garbage-argmax class lives there);
//! the prompt walks `ingest` exactly as the harvest did and the capture
//! rows come from the `tokens_per_trace` decode steps — the trace payload
//! positions. Disclosed in the artifact posture line.
//!
//! **Family map: the model's own block kinds** (`config.layer_types` —
//! `attn` / `gdn`), NOT the adapter's parity placeholder
//! (`dense_family_of` stays the fixture posture's resolver). Every block
//! carries an ffn inside it; the capture row is the post-block residual,
//! so the census keys on block KIND and the requant plan inherits that
//! granularity. The artifact `families=` line prints the map used.
//!
//! **Bounded token budget** (`--max-tokens`, default 8192 total across
//! traces): the sink buffers token-major per layer, so the budget bounds
//! the resident rows (~n_layers × budget × n_embd × 4 B ≈ 0.8 GiB at the
//! defaults). Traces feed in file order; truncated/skipped traces are
//! counted in the artifact.
//!
//! Device-lost watch: the Issue-1337 contract — one loud line + exit 3
//! (RESUMABLE) at the trace boundary; the post-loss buffer cascade can
//! never corrupt the sink mid-run.
//!
//! `--self-test` is the GPU-free fixture posture: synthetic capture rows
//! (deterministic SplitMix64) exercise the sink → statistics → plan →
//! artifact pipeline and pin the census invariants. OFFLINE census lane
//! only — never a serving path (the filed spec, issue 1243 lines 72–73).

use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, bail};
use blake3::Hasher;

use riir_infer_core::trace_hessian::{FamilyRequantPlan, LayerHessian, plan_family_requant};
use riir_infer_gpu::i1243_trace_hessian::{TraceHessianSink, dense_family_of};
use riir_infer_gpu::pool_poison;
use riir_infer_gpu::qwen38_dense_cubecl::{Qwen38WgpuForward, Qwen38WgpuLayerType};

/// The Issue-1337 device-lost contract exit code (RESUMABLE).
const DEVICE_LOST_EXIT: i32 = 3;

const DEFAULT_MAX_TRACES: usize = 8;
const DEFAULT_MAX_TOKENS: usize = 8192;
const DEFAULT_OUTLIER_K: f64 = 4.0;

struct Args {
    gguf: Option<PathBuf>,
    traces: Option<PathBuf>,
    out: Option<PathBuf>,
    max_traces: usize,
    max_tokens: usize,
    outlier_k: f64,
    replay_verify: bool,
    self_test: bool,
}

impl Args {
    fn parse() -> Result<Args> {
        let mut a = Args {
            gguf: None,
            traces: None,
            out: None,
            max_traces: DEFAULT_MAX_TRACES,
            max_tokens: DEFAULT_MAX_TOKENS,
            outlier_k: DEFAULT_OUTLIER_K,
            replay_verify: true,
            self_test: false,
        };
        let mut it = std::env::args().skip(1);
        while let Some(flag) = it.next() {
            let mut val = || it.next().with_context(|| format!("{flag} needs a value"));
            match flag.as_str() {
                "--gguf" => a.gguf = Some(PathBuf::from(val()?)),
                "--traces" => a.traces = Some(PathBuf::from(val()?)),
                "--out" => a.out = Some(PathBuf::from(val()?)),
                "--max-traces" => a.max_traces = val()?.parse().context("--max-traces parse")?,
                "--max-tokens" => a.max_tokens = val()?.parse().context("--max-tokens parse")?,
                "--outlier-k" => a.outlier_k = val()?.parse().context("--outlier-k parse")?,
                "--no-replay-verify" => a.replay_verify = false,
                "--self-test" => a.self_test = true,
                other => bail!(
                    "unknown flag {other} (flags: --gguf --traces --out --max-traces \
                     --max-tokens --outlier-k --no-replay-verify --self-test)"
                ),
            }
        }
        Ok(a)
    }
}

/// One parsed trace record (the fields the replay needs; the jsonl is the
/// harvest bin's canonical line — serde_json parses it, the pin itself is
/// NOT re-verified here: the T3-a2 adjudication verified 512/512 pins and
/// this cell's replay-verify is the stronger content gate over the ids).
struct TraceInput {
    idx: usize,
    suite: String,
    prompt: String,
    trace_ids: Vec<u32>,
}

fn parse_trace_lines(body: &str) -> Result<Vec<TraceInput>> {
    let mut out = Vec::new();
    for (line_no, line) in body.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let v: serde_json::Value =
            serde_json::from_str(line).with_context(|| format!("traces line {}", line_no + 1))?;
        if v.get("kind").and_then(|k| k.as_str()) != Some("trace") {
            continue; // skipped_long markers carry no payload
        }
        let ids: Vec<u32> = v
            .get("trace_ids")
            .and_then(|t| t.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_u64().map(|n| n as u32))
                    .collect()
            })
            .unwrap_or_default();
        if ids.is_empty() {
            continue;
        }
        out.push(TraceInput {
            idx: v.get("idx").and_then(|i| i.as_u64()).unwrap_or_default() as usize,
            suite: v
                .get("suite")
                .and_then(|s| s.as_str())
                .unwrap_or("?")
                .to_string(),
            prompt: v
                .get("prompt")
                .and_then(|p| p.as_str())
                .unwrap_or("")
                .to_string(),
            trace_ids: ids,
        });
    }
    Ok(out)
}

fn blake3_file(path: &Path) -> Result<String> {
    let mut f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut h = Hasher::new();
    let mut buf = vec![0u8; 64 * 1024];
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

/// The artifact's header facts (the run witnesses, serialized verbatim).
struct CensusFacts<'a> {
    gguf_digest: &'a str,
    traces_digest: &'a str,
    posture: &'a str,
    env_q6k: &'a str,
    env_affine32: &'a str,
    env_lmhead_q6k: &'a str,
    env_scale_clip: &'a str,
    families: &'a [String],
    traces_fed: usize,
    traces_truncated: usize,
    traces_skipped: usize,
    tokens_fed: usize,
    outlier_k: f64,
}

/// The canonical artifact body (everything through the final newline before
/// DIGEST) + the DIGEST line. Deterministic: fixed-precision floats, the
/// plan rows in first-appearance family order.
fn artifact_body(
    facts: &CensusFacts<'_>,
    layers: &[LayerHessian],
    plans: &[FamilyRequantPlan],
) -> String {
    let mut b = String::new();
    b.push_str("TRHESS1\n");
    b.push_str(&format!("gguf_blake3={}\n", facts.gguf_digest));
    b.push_str(&format!("traces_blake3={}\n", facts.traces_digest));
    b.push_str(&format!("posture={}\n", facts.posture));
    b.push_str(&format!("env_RIIR_QWEN38_LAYER_Q6K={}\n", facts.env_q6k));
    b.push_str(&format!(
        "env_RIIR_QWEN38_AFFINE32={}\n",
        facts.env_affine32
    ));
    b.push_str(&format!(
        "env_RIIR_QWEN38_LMHEAD_Q6K={}\n",
        facts.env_lmhead_q6k
    ));
    b.push_str(&format!(
        "env_RIIR_QWEN38_SCALE_CLIP={}\n",
        facts.env_scale_clip
    ));
    b.push_str(&format!("families={}\n", facts.families.join(",")));
    b.push_str(&format!("traces_fed={}\n", facts.traces_fed));
    b.push_str(&format!("traces_truncated={}\n", facts.traces_truncated));
    b.push_str(&format!("traces_skipped={}\n", facts.traces_skipped));
    b.push_str(&format!("tokens_fed={}\n", facts.tokens_fed));
    b.push_str(&format!("outlier_k={}\n", facts.outlier_k));
    b.push_str(&format!("n_layers={}\n", layers.len()));
    for (i, lh) in layers.iter().enumerate() {
        b.push_str(&format!(
            "L{i} family={} p99={:.6e} outliers={}\n",
            lh.family,
            lh.sens_p99(),
            lh.outlier_count(facts.outlier_k)
        ));
    }
    for p in plans {
        let cls = if p.clip_layers.is_empty() {
            "-".to_string()
        } else {
            p.clip_layers
                .iter()
                .map(|c| c.to_string())
                .collect::<Vec<_>>()
                .join(",")
        };
        let facs = if p.clip_factors.is_empty() {
            "-".to_string()
        } else {
            p.clip_factors
                .iter()
                .map(|c| format!("{c:.4}"))
                .collect::<Vec<_>>()
                .join(",")
        };
        b.push_str(&format!(
            "PLAN family={} clip_layers={cls} factors={facs}\n",
            p.family
        ));
    }
    let digest = blake3::hash(b.as_bytes()).to_hex().to_string();
    b.push_str(&format!("DIGEST {digest}\n"));
    b
}

fn env_witness(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| "unset".to_string())
}

fn run_self_test() -> Result<()> {
    // Deterministic SplitMix64 (local — the fixture's test RNG).
    struct SplitMix64(u64);
    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^ (z >> 31)
        }
    }
    let mut rng = SplitMix64(0x1243_5EC1_7A57_0003);

    // 3 layers × 12 tokens × 8 features.
    // L0 (attn parity): flat rows — the zero-sensitivity regime.
    // L1 (ffn parity): base 0.5 + a planted spike (token 7, feature 3).
    // L2 (attn parity): mild deterministic noise — the non-zero-median
    //     regime with NO outliers at k=4.
    const TOKENS: usize = 12;
    const FEATS: usize = 8;
    let mut sink = TraceHessianSink::new(3);
    for t in 0..TOKENS {
        let l0 = vec![0.5_f32; FEATS];
        let mut l1 = vec![0.5_f32; FEATS];
        if t == 7 {
            l1[3] = 40.0;
        }
        let l2: Vec<f32> = (0..FEATS)
            .map(|_| 0.45 + 0.1 * (rng.next_u64() % 1000) as f32 / 1000.0)
            .collect();
        sink.feed_token(&[l0, l1, l2]);
    }
    assert_eq!(sink.tokens_fed(), TOKENS, "sink token witness");
    let hs = sink.finish(dense_family_of);
    assert_eq!(hs.len(), 3, "capture-order fold");
    assert_eq!(hs[0].family, "attn");
    assert_eq!(hs[1].family, "ffn");
    assert!(
        hs[0].sens.iter().all(|&s| s == 0.0),
        "flat layer reads zero sensitivity"
    );
    assert!(hs[1].sens[3] > 10.0, "planted spike dominates its feature");
    assert_eq!(hs[1].outlier_count(4.0), 1, "exactly one outlier feature");
    assert!(
        hs[2].outlier_count(4.0) == 0 && hs[2].sens.iter().any(|&s| s > 0.0),
        "mild-noise layer: real spread, no outliers at k=4"
    );

    let plans = plan_family_requant(&hs, dense_family_of, 4.0);
    let ffn = plans
        .iter()
        .find(|p| p.family == "ffn")
        .expect("ffn plan present");
    assert_eq!(
        ffn.clip_layers,
        vec![1],
        "the spiked layer is the clip candidate"
    );
    let c = ffn.clip_factors[0];
    assert!(
        (0.5..=1.0).contains(&c),
        "factor {c} outside the (0.5..=1.0) contract"
    );

    // Artifact determinism: two builds byte-identical, digest self-consistent.
    let families: Vec<String> = hs.iter().map(|h| h.family.clone()).collect();
    let mk = || {
        artifact_body(
            &CensusFacts {
                gguf_digest: "selftest-gguf-digest",
                traces_digest: "selftest-traces-digest",
                posture: "self-test",
                env_q6k: "unset",
                env_affine32: "unset",
                env_lmhead_q6k: "unset",
                env_scale_clip: "unset",
                families: &families,
                traces_fed: 1,
                traces_truncated: 0,
                traces_skipped: 0,
                tokens_fed: TOKENS,
                outlier_k: 4.0,
            },
            &hs,
            &plans,
        )
    };
    let a1 = mk();
    let a2 = mk();
    assert_eq!(a1, a2, "artifact build determinism");
    let (body, digest_line) = a1.rsplit_once("DIGEST ").expect("DIGEST trailer present");
    let digest = digest_line.trim();
    let recomputed = blake3::hash(body.as_bytes()).to_hex().to_string();
    assert_eq!(digest, recomputed, "artifact digest binds the body");

    println!("[i1243-th-cell] self-test: sink fold + census invariants PASS");
    println!("[i1243-th-cell] self-test: requant plan keyed + factor contract PASS");
    println!("[i1243-th-cell] self-test: artifact determinism + digest PASS ({digest})");
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse()?;
    if args.self_test {
        return run_self_test();
    }
    let gguf = args.gguf.clone().context("--gguf required")?;
    let traces_path = args.traces.clone().context("--traces required")?;
    let out = args.out.clone().context("--out required")?;
    if args.max_tokens == 0 {
        bail!("--max-tokens must be > 0");
    }

    let traces_body = std::fs::read_to_string(&traces_path)
        .with_context(|| format!("read {}", traces_path.display()))?;
    let traces_digest = blake3_file(&traces_path)?;
    let all = parse_trace_lines(&traces_body)?;
    let selected: Vec<&TraceInput> = all.iter().take(args.max_traces).collect();
    if selected.is_empty() {
        bail!(
            "no trace records in {} (kind=trace with non-empty trace_ids)",
            traces_path.display()
        );
    }

    // Tokenizer + prompt re-encode (the harvest posture: plain encode).
    let probe = riir_infer_core::gguf_loader::GgufFile::open(&gguf)
        .with_context(|| format!("open {} for the tokenizer", gguf.display()))?;
    let tok = riir_infer_core::tokenizer::BpeTokenizer::from_gguf(&probe)
        .context("gpt2 BPE tokenizer from gguf")?;
    let mut prompts: Vec<Vec<u32>> = Vec::with_capacity(selected.len());
    for t in &selected {
        let ids: Vec<u32> = tok
            .encode(&t.prompt)
            .into_iter()
            .map(|t| t as u32)
            .collect();
        if ids.is_empty() {
            bail!("trace {} re-encoded to zero prompt tokens", t.idx);
        }
        prompts.push(ids);
    }

    // Session ctx: the max replay extent + 1 pad.
    let ctx_needed = selected
        .iter()
        .zip(prompts.iter())
        .map(|(t, ids)| ids.len() + t.trace_ids.len())
        .max()
        .expect("non-empty selection")
        + 1;
    let gguf_digest = blake3_file(&gguf)?;
    let t0 = std::time::Instant::now();
    let mut session = Qwen38WgpuForward::new(&gguf, ctx_needed, 64)
        .map_err(|e| anyhow::anyhow!("gpu session: {e}"))?;
    let n_layer = session.config.n_layer;
    let n_embd = session.config.n_embd;
    let initial = session
        .checkpoint_state()
        .unwrap_or_else(|e| panic!("[i1243-trace] boot checkpoint: {e}"));
    println!(
        "# model: qwen3.8 dense | {} layers n_embd={n_embd} | ctx={ctx_needed} | load {:.1}s | gguf blake3 {}",
        n_layer,
        t0.elapsed().as_secs_f32(),
        &gguf_digest[..16]
    );

    // The family map: the model's own block kinds (the parity refinement).
    let family_names: Vec<String> = session
        .config
        .layer_types
        .iter()
        .map(|k| match k {
            Qwen38WgpuLayerType::Attention => "attn".to_string(),
            Qwen38WgpuLayerType::Deltanet => "gdn".to_string(),
        })
        .collect();

    let capture_layers: Vec<usize> = (0..n_layer).collect();
    let mut sink = TraceHessianSink::new(n_layer);
    let mut budget = args.max_tokens;
    let mut traces_fed = 0usize;
    let mut traces_truncated = 0usize;
    let mut traces_skipped = 0usize;
    let mut tokens_fed = 0usize;
    let replay_gate = args.replay_verify;

    let t1 = std::time::Instant::now();
    for (ti, (t, ids)) in selected.iter().zip(prompts.iter()).enumerate() {
        if budget == 0 {
            traces_skipped += selected.len() - traces_fed - traces_skipped;
            break;
        }
        let prefill_len = ids.len() - 1;
        session.restore_state(&initial);
        if prefill_len > 0 {
            let _ = session
                .ingest(&ids[..prefill_len], 0)
                .map_err(|e| anyhow::anyhow!("trace {} prefill: {e}", t.idx))?;
        }
        let steps = t.trace_ids.len().min(budget);
        if steps < t.trace_ids.len() {
            traces_truncated += 1;
        }
        // Capture-width gate (defense in depth — the substrate boundary
        // now refuses empty rows, but the sink's census arithmetic must
        // never see a malformed row from ANY posture): every layer's row
        // must be exactly n_embd wide, or the census refuses loud naming
        // (trace, step, layer, expected, got).
        let width_gate = |rows: &[Vec<f32>], step: usize| -> Result<()> {
            for (li, row) in rows.iter().enumerate() {
                if row.len() != n_embd {
                    bail!(
                        "capture-width REFUSED: trace {} step {step} layer {li} row width {} != n_embd {n_embd} — \
                         the capture data is malformed (device readback fault class)",
                        t.idx,
                        row.len()
                    );
                }
            }
            Ok(())
        };
        // Step 0: the seed prompt token produces trace_ids[0].
        let (am, _, rows) = session
            .forward_token_capture(ids[prefill_len], prefill_len, &capture_layers)
            .map_err(|e| anyhow::anyhow!("trace {} step 0: {e}", t.idx))?;
        width_gate(&rows, 0)?;
        if replay_gate && am != t.trace_ids[0] {
            bail!(
                "replay-verify REFUSED: trace {} step 0 argmax {am} != recorded {} \
                 (posture drift — env/driver/weights differ from the harvest posture)",
                t.idx,
                t.trace_ids[0]
            );
        }
        sink.feed_token(&rows);
        tokens_fed += 1;
        // Steps 1..: feed trace_ids[i-1] at prefill_len+i, expect trace_ids[i].
        for i in 1..steps {
            let (am, _, rows) = session
                .forward_token_capture(t.trace_ids[i - 1], prefill_len + i, &capture_layers)
                .map_err(|e| anyhow::anyhow!("trace {} step {i}: {e}", t.idx))?;
            width_gate(&rows, i)?;
            if replay_gate && am != t.trace_ids[i] {
                bail!(
                    "replay-verify REFUSED: trace {} step {i} argmax {am} != recorded {} \
                     (posture drift — env/driver/weights differ from the harvest posture)",
                    t.idx,
                    t.trace_ids[i]
                );
            }
            sink.feed_token(&rows);
            tokens_fed += 1;
        }
        budget -= steps;
        traces_fed += 1;
        if let Some(detail) = pool_poison::poisoned() {
            eprintln!(
                "[i1243-th-cell] DEVICE LOST after trace {} — {} trace(s) fed, {} token(s); \
                 exiting per the 1337 contract: {detail}",
                t.idx, traces_fed, tokens_fed
            );
            std::process::exit(DEVICE_LOST_EXIT);
        }
        if (ti + 1).is_multiple_of(2) || ti + 1 == selected.len() {
            eprintln!(
                "[i1243-th-cell] progress {}/{} traces (last suite {}), {tokens_fed} token(s), {:.0}s",
                ti + 1,
                selected.len(),
                t.suite,
                t1.elapsed().as_secs_f32()
            );
        }
    }

    let hs = sink.finish(|i| family_names[i].clone());
    let plans = plan_family_requant(&hs, |i| family_names[i].clone(), args.outlier_k);

    let posture = if replay_gate {
        "replay-verify"
    } else {
        "teacher-forced-no-replay-verify"
    };
    let artifact = artifact_body(
        &CensusFacts {
            gguf_digest: &gguf_digest,
            traces_digest: &traces_digest,
            posture,
            env_q6k: &env_witness("RIIR_QWEN38_LAYER_Q6K"),
            env_affine32: &env_witness("RIIR_QWEN38_AFFINE32"),
            env_lmhead_q6k: &env_witness("RIIR_QWEN38_LMHEAD_Q6K"),
            env_scale_clip: &env_witness("RIIR_QWEN38_SCALE_CLIP"),
            families: &family_names,
            traces_fed,
            traces_truncated,
            traces_skipped,
            tokens_fed,
            outlier_k: args.outlier_k,
        },
        &hs,
        &plans,
    );
    std::fs::create_dir_all(&out).with_context(|| format!("mkdir {}", out.display()))?;
    let artifact_path = out.join("trace_hessian_census.trhess");
    std::fs::write(&artifact_path, &artifact)
        .with_context(|| format!("write {}", artifact_path.display()))?;

    let capture_s = t1.elapsed().as_secs_f32();
    println!(
        "# capture pass: {traces_fed} trace(s) fed, {traces_truncated} truncated, \
         {traces_skipped} skipped-by-budget, {tokens_fed} token(s) x {n_layer} layers in {capture_s:.1}s"
    );
    println!("# per-layer census (outlier_k = {}):", args.outlier_k);
    for (i, lh) in hs.iter().enumerate() {
        println!(
            "  L{i:<3} {:>4}  p99={:.6e}  outliers={}",
            lh.family,
            lh.sens_p99(),
            lh.outlier_count(args.outlier_k)
        );
    }
    for p in &plans {
        if p.clip_layers.is_empty() {
            continue;
        }
        println!(
            "  PLAN {}: clip layers {:?} factors {:?}",
            p.family, p.clip_layers, p.clip_factors
        );
    }
    let digest = artifact
        .lines()
        .last()
        .and_then(|l| l.strip_prefix("DIGEST "))
        .unwrap_or("?")
        .to_string();
    println!(
        "# artifact: {} (digest {digest}) [TRHESS1]",
        artifact_path.display()
    );
    println!("trace-hessian traces={traces_fed} tokens={tokens_fed} digest={digest}");
    Ok(())
}

#[cfg(test)]
mod tests {
    // The GPU-free fixture battery rides the binary's own --self-test path —
    // one decision site, two invocation lanes (the i1250 fixture pattern).
    #[test]
    fn self_test_fixture_invariants() {
        super::run_self_test().expect("self-test fixture green");
    }
}
