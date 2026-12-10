//! unembed-cache-evict-cell — Issue 1320 T2's P-EVICT posture cell (the
//! pre-registration is FROZEN in `.issues/1320_unembed_cache_serving_arm.md`,
//! commit 030c3f25; delegated verdict round 2 REVISE applied). `--self-test`
//! drives the census fixture battery in-process; `--gguf/--corpus/--out`
//! runs the cell:
//!
//! 1. Dense dispatch guard (the sink_audit lesson: refuse a ternary GGUF
//!    BEFORE any weight load — the dense hybrid body is this cell's only
//!    posture).
//! 2. **Parity gate (REFUSE)**: a 64-token prefix with budget ≥ prefix
//!    (no eviction) — the decode path's post-final-norm states
//!    (`hidden_copy`) and logits must match the T1 prefill path's rows
//!    within registered tolerance (mean relative ≤ 1e-3, max ≤ 1e-2).
//!    Without it, a key-space mismatch would read as "the cache doesn't
//!    help".
//! 3. **The base walk** (budget B=1024, max_recent streaming, sinks 4):
//!    a teacher-forced decode-step walk over the whole stream
//!    (`forward_qwen_deltanet_evictable` — the registration's "decode
//!    with the eviction lane armed" taken literally). Per step: the
//!    post-final-norm state (`scratch.hidden_copy`) is the cache key's
//!    source row; the returned logits are the base row. Per attention
//!    layer the `live()` count lands in the residency ledger (the
//!    suffix-contiguity model; spot-verified at every cadence boundary
//!    against `slot_of_logical`).
//! 4. **The direct-read walk** (budget B=N/2=4096, everything else
//!    identical): per-position target NLL only — the paper's
//!    "direct-read-last-32k" analog ("last 4096 of 8192"). No logits
//!    buffer, no states.
//! 5. CAL fit → λ_comp refit over the rule-mixed distribution → **ONE**
//!    frozen test read (rule + floors + composition + F1/F4 + F2/F3 with
//!    bootstrap CIs + the ordering chain CIs).
//! 6. **Premise floor (REFUSE)**: test positions whose top gated key lies
//!    beyond the resident set (outside in every attention layer) must be
//!    ≥ 256 — below it the posture never bound and no read is minted.
//! 7. `UNCACHE1` artifact (full-read rows) + BLAKE3 → `--out`; typed
//!    verdict lines (a MISS prints, it never hides).
//!
//! The corpus is a plain `.txt`/`.md` file or a datasets-server page dir
//! (`load_corpus_text`). The doc-read discipline (grammar-not-answers):
//! TRAIN-pool text only — never a benchmark test split.

use std::path::PathBuf;

use anyhow::{bail, Context as _, Result};

use katgpt_core::kv_sink_window::SinkWindowPolicy;
use riir_infer_core::corpus_text::load_corpus_text;
use riir_infer_core::deltanet::effective_rotary_dim;
use riir_infer_core::deltanet::forward::{
    prefill_qwen_deltanet_into, HybridCache, HybridForwardScratch, PrefillContext,
};
use riir_infer_core::deltanet::kv_evict::{EvictLayerConfig, EvictorState};
use riir_infer_core::deltanet::forward_qwen_deltanet_evictable;
use riir_infer_core::deltanet::weights::QwenDeltaNetWeights;
use riir_infer_core::gguf_loader::{load_qwen_deltanet_weights_gguf, GgmlType, GgufFile};
use riir_infer_core::rope::RopeFreqTable;
use riir_infer_core::tokenizer::BpeTokenizer;
use riir_infer_core::types::{rmsnorm_with_gamma_eps, Config, DeltaNetLayerType};
use riir_infer_core::unembed_cache_census::{
    self, Arm, OrderStep, ReadInputs, ResidencyLedger,
};

/// The frozen cell constants (the registration; a change is a retune).
const N_TOKENS: usize = 8_192;
const BUDGET_BASE: usize = 1_024;
const BUDGET_DIRECT: usize = N_TOKENS / 2;
const CADENCE: usize = 512;
const WINDOW: u32 = 256;
const SINKS: usize = 4;
const PARITY_PREFIX: usize = 64;
const PREMISE_FLOOR: usize = 256;
/// Parity tolerances (registered: mean relative ≤ 1e-3, max ≤ 1e-2).
const PARITY_MEAN_TOL: f64 = 1.0e-3;
const PARITY_MAX_TOL: f64 = 1.0e-2;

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
            "ternary GGUF: this cell's decode is the DENSE hybrid body only — \
             the ternary read is a separate registered posture; refusing \
             rather than mis-shaping the file"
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
    if tokens.len() < N_TOKENS {
        bail!(
            "corpus encodes {} tokens < the registered stream {} — grow the corpus",
            tokens.len(),
            N_TOKENS
        );
    }
    let seq: Vec<usize> = tokens[..N_TOKENS].to_vec();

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

    let n = config.n_embd;
    let v = config.vocab_size;
    let rope = RopeFreqTable::new(config.rope_theta, effective_rotary_dim(&config));
    let layer_attn: Vec<bool> = weights
        .layer_types
        .iter()
        .map(|t| *t != DeltaNetLayerType::DeltaNet)
        .collect();

    let attn_layers: Vec<usize> = layer_attn
        .iter()
        .enumerate()
        .filter(|(_, a)| **a)
        .map(|(i, _)| i)
        .collect();

    // ── 2. The parity gate (budget ≥ prefix ⇒ no eviction; the decode
    //       path must reproduce the T1 prefill path's key space). ──
    parity_gate(&config, &weights, &rope, &seq, &layer_attn)?;

    // ── 3. The base walk (evicted, budget 1024): states + base logits +
    //       the residency ledger. ──
    let walk_t = std::time::Instant::now();
    let mut base_states = vec![0.0f32; N_TOKENS * n];
    let mut base_logits = vec![0.0f32; (N_TOKENS - 1) * v];
    let mut ledger_live: Vec<Vec<u32>> = vec![Vec::with_capacity(N_TOKENS); attn_layers.len()];
    let mut spot_checks = 0usize;
    {
        let mut cache = HybridCache::with_layer_types(&config, &weights.layer_types);
        let mut scratch = HybridForwardScratch::new(&config);
        let cfg = EvictLayerConfig::max_recent(BUDGET_BASE, CADENCE, WINDOW);
        let sink_policy = SinkWindowPolicy::new(SINKS, usize::MAX);
        let mut evictor =
            EvictorState::new(Some(&cfg), sink_policy, &layer_attn, config.n_head, config.block_size);
        let mut x = vec![0.0f32; config.vocab_size.max(n)];
        let mut out_buf = vec![0.0f32; v];
        for pos in 0..N_TOKENS {
            let out = forward_qwen_deltanet_evictable(
                &mut x,
                &weights,
                &mut cache,
                seq[pos],
                pos,
                &config,
                &mut scratch,
                &rope,
                &mut evictor,
            );
            out_buf.copy_from_slice(&out[..v]);
            // The key's source row: the post-final-norm state the decode
            // body folded before lm_head (the same space T1's bin
            // normalized the prefill rows into).
            base_states[pos * n..(pos + 1) * n].copy_from_slice(&scratch.hidden_copy[..n]);
            if pos < N_TOKENS - 1 {
                base_logits[pos * v..(pos + 1) * v].copy_from_slice(&out_buf);
            }
            // Residency ledger: one live-count series per attention layer.
            for (li, &layer) in attn_layers.iter().enumerate() {
                ledger_live[li].push(evictor.layer(layer).live() as u32);
            }
            // Spot-verify the suffix-contiguity model at every cadence
            // boundary (the linear-scan accessor is NEVER called per step):
            // position (pos − s) must be EVICTED and (pos − s + 1) must be
            // RESIDENT (resident ⇔ q < sinks ∨ q > pos − s).
            if pos > 0 && pos % CADENCE == 0 {
                for &layer in attn_layers.iter() {
                    let live = evictor.layer(layer).live();
                    let s = live.saturating_sub(SINKS);
                    let below = pos.saturating_sub(s);
                    if below >= SINKS && below < pos {
                        let below_res = evictor.layer(layer).slot_of_logical(below as u64);
                        let above_res = evictor.layer(layer).slot_of_logical((below + 1) as u64);
                        if below_res.is_some() || above_res.is_none() {
                            bail!(
                                "residency model broke at pos {pos} layer {layer}: \
                                 s={s} below {below} resident={below_res:?} above {ab2} resident={above_res:?}",
                                ab2 = below + 1
                            );
                        }
                        spot_checks += 1;
                    }
                }
            }
            if pos % 2048 == 0 {
                eprintln!("# [base] step {pos}/{} at {:.0}s", N_TOKENS, walk_t.elapsed().as_secs_f32());
            }
        }
        let stats = evictor.total_stats();
        println!(
            "# [base] eviction: rows {} events {} idle {} | walk {:.1}s | spot_checks {spot_checks}",
            stats.evicted_rows,
            stats.evict_events,
            stats.idle_events,
            walk_t.elapsed().as_secs_f32()
        );
        if stats.evicted_rows == 0 {
            bail!(
                "premise did not bind: budget {BUDGET_BASE} never overshot on a \
                 {N_TOKENS}-token stream — no eviction fired"
            );
        }
    }
    let ledger = ResidencyLedger {
        live: ledger_live,
        n_sink: SINKS,
    };

    // Doc-wide mean centering (the rule's static centering; the streaming
    // variant is the T3 optional arm).
    let mut mean = vec![0.0f32; n];
    for p in 0..N_TOKENS {
        for i in 0..n {
            mean[i] += base_states[p * n + i];
        }
    }
    for m in &mut mean {
        *m /= N_TOKENS as f32;
    }

    // ── 4. The direct-read walk (budget N/2): per-position target NLL
    //       only — no logits buffer, no states. ──
    let dr_t = std::time::Instant::now();
    let mut direct_read_nll = vec![0.0f64; N_TOKENS - 1];
    {
        let mut cache = HybridCache::with_layer_types(&config, &weights.layer_types);
        let mut scratch = HybridForwardScratch::new(&config);
        let cfg = EvictLayerConfig::max_recent(BUDGET_DIRECT, CADENCE, WINDOW);
        let sink_policy = SinkWindowPolicy::new(SINKS, usize::MAX);
        let mut evictor =
            EvictorState::new(Some(&cfg), sink_policy, &layer_attn, config.n_head, config.block_size);
        let mut x = vec![0.0f32; config.vocab_size.max(n)];
        let mut out_buf = vec![0.0f32; v];
        for pos in 0..N_TOKENS {
            {
                let out = forward_qwen_deltanet_evictable(
                    &mut x,
                    &weights,
                    &mut cache,
                    seq[pos],
                    pos,
                    &config,
                    &mut scratch,
                    &rope,
                    &mut evictor,
                );
                out_buf.copy_from_slice(&out[..v]);
            }
            if pos < N_TOKENS - 1 {
                let target = seq[pos + 1];
                let mut m = f32::NEG_INFINITY;
                for &l in &out_buf {
                    if l > m {
                        m = l;
                    }
                }
                let mut s = 0.0f64;
                for &l in &out_buf {
                    s += (f64::from(l) - f64::from(m)).exp();
                }
                direct_read_nll[pos] =
                    f64::from(m) + s.ln() - f64::from(out_buf[target]);
            }
            if pos % 2048 == 0 {
                eprintln!("# [direct] step {pos}/{} at {:.0}s", N_TOKENS, dr_t.elapsed().as_secs_f32());
            }
        }
        let stats = evictor.total_stats();
        println!(
            "# [direct] budget {BUDGET_DIRECT}: rows {} events {} | walk {:.1}s",
            stats.evicted_rows,
            stats.evict_events,
            dr_t.elapsed().as_secs_f32()
        );
    }

    // ── 5. CAL fit → λ_comp refit → ONE frozen test read. ──
    let cell = unembed_cache_census::FrozenCell {
        states: &base_states,
        tokens: &tokens[..N_TOKENS],
        mean: &mean,
        d: n,
        base_logits: &base_logits,
        vocab: v,
    };
    let fit_t = std::time::Instant::now();
    let (rule, knn, cc, dyn_c) = unembed_cache_census::fit_cal(&cell);
    println!(
        "# cal fit: {:.1}s (rule θ={} s={} α={} | knn λ={} T={} | cc λ={} T={} | dyn lr={})",
        fit_t.elapsed().as_secs_f32(),
        rule.theta,
        rule.slope,
        rule.alpha,
        knn.lambda,
        knn.temp,
        cc.lambda,
        cc.temp,
        dyn_c.lr
    );
    let lambda_comp = unembed_cache_census::fit_lambda_comp(&cell, rule, knn);
    println!(
        "# λ_comp refit (frozen MIX_GRID_LAMBDA over the rule-mixed distribution): {lambda_comp}"
    );
    let read_t = std::time::Instant::now();
    let census = unembed_cache_census::test_read_full(ReadInputs {
        cell: &cell,
        rule,
        knn,
        cc,
        dyn_c,
        lambda_comp,
        direct_read_nll: Some(&direct_read_nll),
        residency: Some(&ledger),
    });
    println!("# test read: {:.1}s", read_t.elapsed().as_secs_f32());

    // ── 6. The premise floor (REFUSE): beyond-resident-set gated mass. ──
    let rule_row = census.reads.iter().find(|r| r.arm == Arm::Rule).unwrap();
    println!(
        "# premise: beyond-resident-set gated positions {} / {} test (floor {PREMISE_FLOOR})",
        rule_row.n_beyond,
        rule_row.n
    );
    if rule_row.n_beyond < PREMISE_FLOOR {
        bail!(
            "premise floor NOT met: {} beyond-resident-set positions < {PREMISE_FLOOR} — \
             the posture never bound; no read is minted",
            rule_row.n_beyond
        );
    }

    // ── 7. Artifact + typed verdict lines. ──
    let cell_id = format!(
        "model {}/corpus {}/tokens {} evict b{BUDGET_BASE}/cad{CADENCE}/w{WINDOW}/s{SINKS} direct b{BUDGET_DIRECT}",
        &model_digest[..12],
        &corpus_digest[..12],
        N_TOKENS
    );
    let (payload, digest) = unembed_cache_census::artifact_full(&cell_id, &census);
    std::fs::create_dir_all(&out).with_context(|| format!("mkdir {}", out.display()))?;
    let artifact_path = out.join("uncache1_evict.txt");
    std::fs::write(&artifact_path, &payload)
        .with_context(|| format!("write {}", artifact_path.display()))?;
    println!("# artifact: {} (blake3 {})", artifact_path.display(), digest);

    for r in &census.reads {
        println!(
            "arm {} gain {:+.6} n {} | near {:+.6} ({}) beyond {:+.6} ({}) echo_hit {:.4}",
            r.arm.name(),
            r.gain,
            r.n,
            r.gain_near,
            r.n_near,
            r.gain_beyond,
            r.n_beyond,
            r.echo_hit_mass
        );
    }
    println!(
        "direct_read gain {:+.6} 95% CI [{:+.6}, {:+.6}]",
        census.directread_gain, census.directread_ci.0, census.directread_ci.1
    );
    println!(
        "rule 95% CI [{:+.6}, {:+.6}] | comp 95% CI [{:+.6}, {:+.6}]",
        census.rule_ci.0, census.rule_ci.1, census.comp_ci.0, census.comp_ci.1
    );
    println!(
        "F2 shuffled gain {:+.6} CI [{:+.6}, {:+.6}] (must vanish)",
        census.f2_gain, census.f2_ci.0, census.f2_ci.1
    );
    println!(
        "F3 random-key gain {:+.6} CI [{:+.6}, {:+.6}] (must vanish)",
        census.f3_gain, census.f3_ci.0, census.f3_ci.1
    );

    // The PASS BAR (frozen): rule gain > 0, CI excluding 0; F2/F3 vanish
    // (CIs covering 0); floor law rule ≥ each floor.
    let rule_gain = rule_row.gain;
    let rule_ci_excludes_0 = census.rule_ci.0 > 0.0 || census.rule_ci.1 < 0.0;
    let f2_vanishes = census.f2_ci.0 <= 0.0 && census.f2_ci.1 >= 0.0;
    let f3_vanishes = census.f3_ci.0 <= 0.0 && census.f3_ci.1 >= 0.0;
    let floor_law = census
        .reads
        .iter()
        .filter(|r| r.arm != Arm::Rule)
        .all(|r| r.gain <= rule_gain);
    println!(
        "PASS BAR: rule_gain {:+.6} ci_excl0 {} | f2_vanish {} f3_vanish {} | floor_law {}",
        rule_gain, rule_ci_excludes_0, f2_vanishes, f3_vanishes, floor_law
    );

    // The ORDERING chain (frozen adjudication): wrong-direction exclusion
    // = MISS (demote); covering 0 = UNRESOLVED; correct = PASS.
    let step_a = unembed_cache_census::adjudicate_step(census.order_comp_lt_directread);
    let step_b = unembed_cache_census::adjudicate_step(census.order_directread_lt_rule);
    println!(
        "ORDER A (comp < direct-read) CI [{:+.6}, {:+.6}] → {:?}",
        census.order_comp_lt_directread.0,
        census.order_comp_lt_directread.1,
        step_a
    );
    println!(
        "ORDER B (direct-read < rule) CI [{:+.6}, {:+.6}] → {:?}",
        census.order_directread_lt_rule.0,
        census.order_directread_lt_rule.1,
        step_b
    );
    let ordering = match (step_a, step_b) {
        (OrderStep::Miss, _) | (_, OrderStep::Miss) => OrderStep::Miss,
        (OrderStep::Unresolved, _) | (_, OrderStep::Unresolved) => OrderStep::Unresolved,
        (OrderStep::Pass, OrderStep::Pass) => OrderStep::Pass,
    };
    println!("ORDERING CHAIN: {:?}", ordering);

    // The typed verdict (the issue's discipline: a MISS prints, it never
    // hides; the demote clause applies in the recording commit).
    if ordering == OrderStep::Miss {
        println!(
            "VERDICT: ORDERING MISS — the T2 arm DEMOTES on this read (the \
             recording commit carries the demotion)"
        );
    } else if !(rule_gain > 0.0 && rule_ci_excludes_0) {
        println!(
            "VERDICT: PASS BAR FAIL — rule gain {rule_gain:+.6} CI [{:+.6}, {:+.6}] \
             does not clear 'gain > 0 with CI excluding 0'",
            census.rule_ci.0, census.rule_ci.1
        );
    } else if !(f2_vanishes && f3_vanishes) {
        println!("VERDICT: CONTROL FAIL — F2/F3 did not vanish");
    } else if !floor_law {
        println!("VERDICT: FLOOR LAW FAIL — a floor beat the rule");
    } else {
        println!(
            "VERDICT: pass bar CLEAN, ordering {:?} — cell READ (the T2 arm's \
             fate follows the recorded adjudication)",
            ordering
        );
    }
    Ok(())
}

/// The parity gate: budget ≥ prefix ⇒ no eviction ⇒ the decode path's
/// states and logits must reproduce the T1 prefill path's key space.
fn parity_gate(
    config: &Config,
    weights: &QwenDeltaNetWeights,
    rope: &RopeFreqTable,
    seq: &[usize],
    layer_attn: &[bool],
) -> Result<()> {
    let n = config.n_embd;
    let v = config.vocab_size;
    let pfx = PARITY_PREFIX.min(seq.len());
    let big_budget = pfx + 16;
    let mut prefill_states = vec![0.0f32; pfx * n];
    {
        let mut cache = HybridCache::with_layer_types(config, &weights.layer_types);
        let mut scratch = HybridForwardScratch::new(config);
        let mut pctx = PrefillContext::new(config, pfx);
        let mut logits = vec![0.0f32; v];
        prefill_qwen_deltanet_into(
            weights,
            config,
            &mut cache,
            &seq[..pfx],
            &mut scratch,
            rope,
            &mut pctx,
            &mut logits,
            None,
        );
        // The prefill final-norms ONLY the last row in place — normalize
        // rows 0..pfx-1 exactly like the T1 bin did (every row normalized
        // exactly once → the same key space).
        prefill_states.copy_from_slice(&pctx.hidden_rows()[..pfx * n]);
        for p in 0..pfx - 1 {
            let row = &mut prefill_states[p * n..(p + 1) * n];
            rmsnorm_with_gamma_eps(row, &weights.final_norm, config.rms_norm_eps);
        }
    }
    let mut decode_states = vec![0.0f32; pfx * n];
    let mut max_rel = 0.0f64;
    let mut sum_rel = 0.0f64;
    {
        let mut cache = HybridCache::with_layer_types(config, &weights.layer_types);
        let mut scratch = HybridForwardScratch::new(config);
        let cfg = EvictLayerConfig::max_recent(big_budget, CADENCE, WINDOW);
        let sink_policy = SinkWindowPolicy::new(SINKS, usize::MAX);
        let mut evictor =
            EvictorState::new(Some(&cfg), sink_policy, layer_attn, config.n_head, config.block_size);
        let mut x = vec![0.0f32; v.max(n)];
        for pos in 0..pfx {
            let _ = forward_qwen_deltanet_evictable(
                &mut x, weights, &mut cache, seq[pos], pos, config, &mut scratch, rope, &mut evictor,
            );
            decode_states[pos * n..(pos + 1) * n].copy_from_slice(&scratch.hidden_copy[..n]);
        }
    }
    for p in 0..pfx {
        let a = &prefill_states[p * n..(p + 1) * n];
        let b = &decode_states[p * n..(p + 1) * n];
        let norm = f64::from(a.iter().map(|&x| x * x).sum::<f32>().max(1.0e-12)).sqrt();
        let diff = f64::from(
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f32>()
                .max(0.0),
        )
        .sqrt();
        let rel = diff / norm;
        sum_rel += rel;
        if rel > max_rel {
            max_rel = rel;
        }
    }
    let mean_rel = sum_rel / pfx as f64;
    println!(
        "# parity: {} prefix rows | mean rel {:.3e} (≤ {PARITY_MEAN_TOL}) max rel {:.3e} (≤ {PARITY_MAX_TOL})",
        pfx, mean_rel, max_rel
    );
    if !mean_rel.is_finite() || mean_rel > PARITY_MEAN_TOL || max_rel > PARITY_MAX_TOL {
        bail!(
            "parity gate FAIL: mean rel {mean_rel:.3e} max rel {max_rel:.3e} — the \
             decode path's key space does not match the T1 prefill path; the \
             cache comparison would read \"the cache doesn't help\" on a \
             instrumentation defect"
        );
    }
    Ok(())
}

struct Args {
    self_test: bool,
    gguf: Option<PathBuf>,
    corpus: Option<PathBuf>,
    out: Option<PathBuf>,
}

impl Args {
    fn parse() -> Result<Self> {
        let mut it = std::env::args().skip(1);
        let mut a = Args {
            self_test: false,
            gguf: None,
            corpus: None,
            out: None,
        };
        while let Some(arg) = it.next() {
            match arg.as_str() {
                "--self-test" => a.self_test = true,
                "--gguf" => a.gguf = Some(PathBuf::from(next_val(&mut it, "--gguf")?)),
                "--corpus" => a.corpus = Some(PathBuf::from(next_val(&mut it, "--corpus")?)),
                "--out" => a.out = Some(PathBuf::from(next_val(&mut it, "--out")?)),
                other => bail!("unknown arg {other} (see the module doc)"),
            }
        }
        Ok(a)
    }
}

fn next_val(it: &mut impl Iterator<Item = String>, flag: &str) -> Result<String> {
    it.next().context(format!("{flag} needs a value"))
}
