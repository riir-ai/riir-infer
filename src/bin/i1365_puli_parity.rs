//! Issue 1365 T1/T2 — the muse-glimmer (Loyal Puli 30B) parity harness.
//!
//! Loads a `muse-glimmer` GGUF through the blocked-quant loader, runs the
//! CPU single-token decode forward over a fixed token-id prompt (token
//! IDs come from llama.cpp's `/tokenize` — the G5 contract is same-ids-in,
//! the tokenizer itself is not under test), and emits a JSON artifact:
//! per-position top-1 (id + logit) + top-K candidates, the greedy-walk
//! continuation ids, and wall timing. The llama.cpp opponent side is
//! driven separately (llama-cli `--logits` dump + its greedy text); the
//! comparison script joins the two artifacts.
//!
//! Determinism: every projection is row-parallel with one dot per task and
//! disjoint writes — thread-count independent. Run with any RAYON_NUM_THREADS.

use std::io::Write;

use anyhow::{Context, Result};
use std::path::PathBuf;

use riir_infer_core::transformer::muse_glimmer::{
    MuseGlimmerScratch, build_forward_context, build_kv_cache, forward_muse_glimmer,
    load_muse_glimmer_gguf,
};

fn main() -> anyhow::Result<()> {
    let mut gguf_path = PathBuf::new();
    let mut tokens_arg = String::new();
    let mut gen_tokens = 16usize;
    let mut out = PathBuf::from("i1365_parity_artifact.json");
    let mut topk = 5usize;
    let mut max_positions = 256usize;
    let mut threads: Option<usize> = None;
    let mut raw_out: Option<PathBuf> = None;

    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--gguf" => gguf_path = PathBuf::from(args.next().expect("--gguf needs a path")),
            "--tokens" => tokens_arg = args.next().expect("--tokens needs ids"),
            "--gen" => gen_tokens = args.next().expect("--gen N").parse()?,
            "--out" => out = PathBuf::from(args.next().expect("--out needs a path")),
            "--topk" => topk = args.next().expect("--topk K").parse()?,
            "--max-positions" => max_positions = args.next().expect("--max-positions N").parse()?,
            "--threads" => threads = Some(args.next().expect("--threads N").parse()?),
            // Raw full-vocab f32 logits per position (the fork's
            // puli-logits payload layout, per position): u32 nv, u32 ntok,
            // i32 ids[ntok], then ntok × nv f32. The raw cosine join reads
            // it back — the quantized dump's 6e-4 floor removed.
            "--raw-out" => {
                raw_out = Some(PathBuf::from(args.next().expect("--raw-out needs a path")))
            }
            other => anyhow::bail!("unknown arg '{other}'"),
        }
    }
    anyhow::ensure!(!gguf_path.as_os_str().is_empty(), "--gguf is required");
    anyhow::ensure!(
        !tokens_arg.is_empty(),
        "--tokens is required (comma-separated ids)"
    );

    if let Some(t) = threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global()
            .ok();
    }

    let prompt: Vec<usize> = tokens_arg
        .split(',')
        .map(|s| s.trim().parse())
        .collect::<Result<Vec<_>, _>>()
        .context("--tokens must be comma-separated integer ids")?;
    anyhow::ensure!(
        prompt.len() + gen_tokens < max_positions,
        "prompt {} + gen {} exceeds --max-positions {}",
        prompt.len(),
        gen_tokens,
        max_positions
    );

    let t0 = std::time::Instant::now();
    let (params, weights) = load_muse_glimmer_gguf(&gguf_path)?;
    let load_s = t0.elapsed().as_secs_f64();
    eprintln!(
        "[i1365] loaded: layers {} embd {} heads {}/{} hd {} ff {} vocab {} swa {} pattern {} eps {} logit_scale {} softcap {} rope_swa {} — {:.1}s",
        params.n_layer,
        params.n_embd,
        params.n_head,
        params.n_kv_head,
        params.head_dim,
        params.n_ff,
        params.vocab_size,
        params.sliding_window,
        params.swa_pattern,
        params.rms_eps,
        params.logit_scale,
        params.softcap,
        params.rope_theta_swa,
        load_s
    );

    let mut ctx = build_forward_context(&params, max_positions);
    let mut cache = build_kv_cache(&params, max_positions);
    let mut scratch = MuseGlimmerScratch::new(&params, max_positions);

    // Prefill: one sequential single-token pass per prompt position (the
    // parity contract is per-position logits, not batched prefill).
    let mut steps: Vec<serde_json::Value> = Vec::with_capacity(prompt.len() + gen_tokens);
    let mut ids: Vec<usize> = prompt.clone();
    let mut raw_positions: Vec<Vec<f32>> = Vec::new();
    let t1 = std::time::Instant::now();
    for (pos, &token) in ids.iter().enumerate() {
        let logits = forward_muse_glimmer(
            &mut ctx,
            &weights,
            &params,
            &mut cache,
            &mut scratch,
            token,
            pos,
        );
        let top = top_k(logits, topk);
        if raw_out.is_some() {
            raw_positions.push(logits.to_vec());
        }
        steps.push(serde_json::json!({
            "pos": pos,
            "token": token,
            "phase": "prefill",
            "top1": top[0].0,
            "top1_logit": top[0].1,
            "topk": top.iter().map(|(id, l)| serde_json::json!({"id": id, "logit": l})).collect::<Vec<_>>(),
        }));
    }

    // Greedy walk: argmax feeds the next position.
    for _ in 0..gen_tokens {
        let pos = ids.len() - 1;
        let logits = forward_muse_glimmer(
            &mut ctx,
            &weights,
            &params,
            &mut cache,
            &mut scratch,
            ids[pos],
            pos,
        );
        let top = top_k(logits, topk);
        let next = top[0].0;
        steps.push(serde_json::json!({
            "pos": pos,
            "token": ids[pos],
            "phase": "gen",
            "top1": top[0].0,
            "top1_logit": top[0].1,
            "topk": top.iter().map(|(id, l)| serde_json::json!({"id": id, "logit": l})).collect::<Vec<_>>(),
        }));
        ids.push(next);
        if ids.len() + 1 > max_positions {
            anyhow::bail!("hit --max-positions {}", max_positions);
        }
    }
    let infer_s = t1.elapsed().as_secs_f64();
    let n_fwd = steps.len();
    eprintln!(
        "[i1365] forward: {n_fwd} passes in {infer_s:.1}s ({:.2} s/pass)",
        infer_s / n_fwd as f64
    );

    let artifact = serde_json::json!({
        "lane": "i1365_t1_muse_glimmer_parity",
        "gguf": gguf_path.display().to_string(),
        "params": {
            "n_layer": params.n_layer,
            "n_embd": params.n_embd,
            "n_head": params.n_head,
            "n_kv_head": params.n_kv_head,
            "head_dim": params.head_dim,
            "n_ff": params.n_ff,
            "vocab_size": params.vocab_size,
            "sliding_window": params.sliding_window,
            "swa_pattern": params.swa_pattern,
            "rms_eps": params.rms_eps,
            "logit_scale": params.logit_scale,
            "softcap": params.softcap,
            "rope_theta_swa": params.rope_theta_swa,
        },
        "prompt_ids": prompt,
        "generated_ids": ids[prompt.len()..],
        "steps": steps,
        "load_secs": load_s,
        "infer_secs": infer_s,
    });
    let mut f = std::fs::File::create(&out)?;
    f.write_all(serde_json::to_string_pretty(&artifact)?.as_bytes())?;
    eprintln!("[i1365] artifact written to {}", out.display());

    if let Some(raw_path) = raw_out {
        let mut f = std::fs::File::create(&raw_path)?;
        let nv = params.vocab_size as u32;
        let nt = raw_positions.len() as u32;
        f.write_all(&nv.to_le_bytes())?;
        f.write_all(&nt.to_le_bytes())?;
        for &id in &ids[..nt as usize] {
            f.write_all(&(id as i32).to_le_bytes())?;
        }
        for row in &raw_positions {
            debug_assert_eq!(row.len(), nv as usize);
            for v in row {
                f.write_all(&v.to_le_bytes())?;
            }
        }
        eprintln!(
            "[i1365] raw logits ({} positions × {}) written to {}",
            nt,
            nv,
            raw_path.display()
        );
    }
    Ok(())
}

fn top_k(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    idx.truncate(k);
    idx.into_iter().map(|i| (i, logits[i])).collect()
}
