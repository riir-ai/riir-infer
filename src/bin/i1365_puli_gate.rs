//! Issue 1365 T2 — the muse-glimmer (Loyal Puli 30B) parity gate vs the
//! llama.cpp opponent's `--save-all-logits` dump.
//!
//! The dump (tools/perplexity/perplexity.cpp, verified at b13685-2):
//! header `_logits_` + i32 n_ctx, then i32 n_vocab + i32 n_chunk +
//! i32 tokens[n_chunk*n_ctx], then per chunk `nv = 2*((n_vocab+1)/2)+4`
//! u16 rows for chunk-local positions [n_ctx/2, n_ctx-1) — each row holds
//! f32 `scale` + f32 `min_log_prob` (= min_logit − max_logit − LSE) and
//! `n_vocab` u16 quantized LOG-SOFTMAX values
//! (`nearest_int((logit − min_logit)/scale)`, 0 below the floor).
//! llama.cpp evaluates each chunk with a CLEARED KV cache and chunk-local
//! positions, so this gate replays the same chunk-wise posture (fresh
//! cache per chunk, positions 0..n_ctx-1) — the SWA rope is
//! position-indexed and would not match a whole-file single pass.
//!
//! Verdict per row: top-1/top-5 id agreement (order-exact from the
//! quantized q) + cosine over the log-softmax support (llama's q > 0
//! entries; the floored entries sit ≥ 16 nats below max and carry no
//! mass). G5-class bars: top-1 = 100% (hard), mean cosine ≥ 0.999,
//! min cosine ≥ 0.99 (soft, reported).

use std::io::Write;

use riir_infer_core::transformer::muse_glimmer::{
    MuseGlimmerScratch, build_forward_context, build_kv_cache, forward_muse_glimmer,
    load_muse_glimmer_gguf,
};

fn main() -> anyhow::Result<()> {
    let mut gguf_path = String::new();
    let mut dump_path = String::new();
    let mut out = String::from("i1365_parity_verdict.json");
    let mut chunks: usize = usize::MAX;
    let mut probe: Option<String> = None;
    let mut max_positions = 600usize;
    let mut llama_acts = false;

    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--gguf" => gguf_path = args.next().expect("path"),
            "--dump" => dump_path = args.next().expect("path"),
            "--out" => out = args.next().expect("path"),
            "--chunks" => chunks = args.next().expect("n").parse()?,
            "--max-positions" => max_positions = args.next().expect("n").parse()?,
            "--llama-acts" => llama_acts = true,
            "--probe" => probe = Some(args.next().expect("path")),
            other => anyhow::bail!("unknown arg '{other}'"),
        }
    }

    if let Some(probe_path) = &probe {
        return probe_run(&gguf_path, probe_path, max_positions, llama_acts);
    }

    // ── parse the dump ──
    let raw = std::fs::read(&dump_path)?;
    anyhow::ensure!(&raw[..8] == b"_logits_", "not a logits dump");
    let n_ctx = i32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
    let mut off = 12usize;
    let n_vocab = i32::from_le_bytes(raw[off..off + 4].try_into().unwrap()) as usize;
    off += 4;
    let n_chunk = i32::from_le_bytes(raw[off..off + 4].try_into().unwrap()) as usize;
    off += 4;
    let tokens: Vec<i32> = (0..n_chunk * n_ctx)
        .map(|_| {
            let v = i32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
            off += 4;
            v
        })
        .collect();
    let nv = 2 * n_vocab.div_ceil(2) + 4;
    let rows_per_chunk = n_ctx / 2 - 1; // [n_ctx/2, n_ctx-1)
    let chunks_to_eval = chunks.min(n_chunk);
    anyhow::ensure!(n_ctx / 2 >= rows_per_chunk);
    eprintln!(
        "[i1365-gate] dump: n_ctx {n_ctx} n_vocab {n_vocab} n_chunk {n_chunk} rows/chunk {rows_per_chunk} nv {nv}"
    );

    riir_infer_core::transformer::muse_glimmer::set_llama_act_quant(llama_acts);

    // ── load the model ──
    let (params, weights) = load_muse_glimmer_gguf(std::path::Path::new(&gguf_path))?;
    anyhow::ensure!(
        params.vocab_size == n_vocab,
        "vocab mismatch: model {} dump {n_vocab}",
        params.vocab_size
    );
    eprintln!("[i1365-gate] model loaded");

    // The file's tokenizer metadata (the BOS-substitution posture below
    // must match the opponent's `add_bos` read).
    let gguf_meta = riir_infer_core::gguf_loader::GgufFile::open(std::path::Path::new(&gguf_path))?;

    let mut top1_match = 0usize;
    let mut top5_match = 0usize;
    let mut cos_sum = 0.0f64;
    let mut cos_min = f64::INFINITY;
    let mut rows_total = 0usize;
    let mut worst_rows: Vec<(f64, usize, usize)> = Vec::new(); // (cos, chunk, i)

    let mut ctx = build_forward_context(&params, max_positions);

    // The opponent's perplexity pass REPLACES each chunk's first token with
    // BOS before decoding (`tools/perplexity/perplexity.cpp`: `if (add_bos
    // && j == 0) tokens[seq_start] = llama_vocab_bos(vocab)` — restore
    // after). Replicate it exactly: a verbatim replay shifts chunk content
    // by one token whenever tokens[c*n_ctx] is not already BOS (chunk 0
    // usually starts at BOS, later chunks usually don't — the asymmetric
    // flip pattern that first showed this).
    let add_bos = gguf_meta
        .metadata_u64("tokenizer.ggml.bos_token_id")
        .map(|b| b as usize);
    let add_bos_flag = gguf_meta
        .metadata_string("tokenizer.ggml.add_bos_token")
        .map(|s| s == "true")
        .unwrap_or(true);

    for c in 0..chunks_to_eval {
        let mut toks: Vec<usize> = tokens[c * n_ctx..(c + 1) * n_ctx]
            .iter()
            .map(|&t| t as usize)
            .collect();
        if add_bos_flag {
            let bos = add_bos
                .ok_or_else(|| anyhow::anyhow!("add_bos_token is true but no bos_token_id"))?;
            toks[0] = bos;
        }
        // parse this chunk's rows
        let mut chunk_rows = Vec::with_capacity(rows_per_chunk);
        for i in 0..rows_per_chunk {
            let row_off = off + (c * rows_per_chunk + i) * nv * 2;
            let row = &raw[row_off..row_off + nv * 2];
            let scale = f32::from_bits(u32::from_le_bytes(row[0..4].try_into().unwrap()));
            let min_lp = f32::from_bits(u32::from_le_bytes(row[4..8].try_into().unwrap()));
            let q: Vec<u16> = row[8..]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect();
            chunk_rows.push((scale, min_lp, q));
        }

        // chunk-local posture: FRESH cache, positions 0..n_ctx-1
        let mut cache = build_kv_cache(&params, max_positions);
        let mut scratch = MuseGlimmerScratch::new(&params, max_positions);
        let t0 = std::time::Instant::now();
        for (pos, &tok) in toks.iter().take(n_ctx - 1).enumerate() {
            let logits = forward_muse_glimmer(
                &mut ctx,
                &weights,
                &params,
                &mut cache,
                &mut scratch,
                tok,
                pos,
            );
            let idx = pos as isize - (n_ctx / 2) as isize;
            if idx >= 0 && (idx as usize) < rows_per_chunk {
                let (scale, min_lp, q) = &chunk_rows[idx as usize];
                // our log-softmax
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse: f32 = logits.iter().map(|&l| (l - max).exp()).sum::<f32>().ln() + max;
                // llama's top-1 from q order (argmax q among nonzero; q=65535 is the max logit)
                let mut llama_top1 = 0usize;
                let mut llama_maxq = 0u16;
                for (i, &qv) in q.iter().enumerate() {
                    if qv > llama_maxq {
                        llama_maxq = qv;
                        llama_top1 = i;
                    }
                }
                let ours_top1 = argmax(logits);
                if llama_top1 == ours_top1 {
                    top1_match += 1;
                } else {
                    eprintln!(
                        "[i1365-gate] top1 MISMATCH chunk {c} pos {pos}: llama {llama_top1} ours {ours_top1}"
                    );
                }
                // top-5 sets
                let our_top5 = top5(logits);
                let llama_top5 = top5_q(q);
                let inter = llama_top5.iter().filter(|t| our_top5.contains(t)).count();
                if inter == 5 {
                    top5_match += 1;
                } else {
                    eprintln!(
                        "[i1365-gate] top5 chunk {c} pos {pos}: llama {:?} ours {:?}",
                        llama_top5, our_top5
                    );
                }
                // cosine over llama's nonzero support
                let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
                for (i, &qv) in q.iter().enumerate() {
                    if qv != 0 {
                        let a = min_lp + qv as f32 * scale;
                        let b = logits[i] - lse;
                        dot += a as f64 * b as f64;
                        na += a as f64 * a as f64;
                        nb += b as f64 * b as f64;
                    }
                }
                let cos = dot / (na.sqrt() * nb.sqrt());
                cos_sum += cos;
                cos_min = cos_min.min(cos);
                rows_total += 1;
                if cos < 0.999 {
                    worst_rows.push((cos, c, idx as usize));
                }
            }
        }
        eprintln!(
            "[i1365-gate] chunk {c}: {} forwards in {:.1}s",
            n_ctx - 1,
            t0.elapsed().as_secs_f64()
        );
    }

    let mean_cos = cos_sum / rows_total as f64;
    let verdict = serde_json::json!({
        "lane": "i1365_t2_muse_glimmer_parity_gate",
        "llama_act_posture": llama_acts,
        "gguf": gguf_path,
        "dump": dump_path,
        "rows_total": rows_total,
        "top1_match": top1_match,
        "top5_match": top5_match,
        "top1_rate": top1_match as f64 / rows_total as f64,
        "top5_rate": top5_match as f64 / rows_total as f64,
        "mean_cosine": mean_cos,
        "min_cosine": cos_min,
        "sub_0999_rows": worst_rows.len(),
        "worst_rows": worst_rows.iter().take(20).map(|(c, ch, i)| serde_json::json!({"cos": c, "chunk": ch, "row": i})).collect::<Vec<_>>(),
    });
    let mut f = std::fs::File::create(&out)?;
    f.write_all(serde_json::to_string_pretty(&verdict)?.as_bytes())?;
    eprintln!(
        "[i1365-gate] VERDICT: top1 {top1_match}/{rows_total} top5 {top5_match}/{rows_total} mean_cos {mean_cos:.6} min_cos {} — {}",
        if cos_min.is_finite() {
            format!("{cos_min:.6}")
        } else {
            "n/a".into()
        },
        out
    );
    Ok(())
}

fn argmax(logits: &[f32]) -> usize {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > bv {
            bv = v;
            best = i;
        }
    }
    best
}

fn top5(logits: &[f32]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    idx.truncate(5);
    idx
}

fn top5_q(q: &[u16]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..q.len()).collect();
    idx.sort_unstable_by(|&a, &b| q[b].cmp(&q[a]));
    idx.truncate(5);
    idx
}

/// The raw-logits probe: llama-logits-probe's dump (u32 nv, u32 ntok,
/// i32 tokens[ntok], then ntok × nv f32 rows) vs our sequential pass.
fn probe_run(
    gguf_path: &str,
    probe_path: &str,
    max_positions: usize,
    llama_acts: bool,
) -> anyhow::Result<()> {
    use riir_infer_core::transformer::muse_glimmer::{
        MuseGlimmerScratch, build_forward_context, build_kv_cache, forward_muse_glimmer,
        load_muse_glimmer_gguf,
    };
    let raw = std::fs::read(probe_path)?;
    let nv = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
    let ntok = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
    let tokens: Vec<usize> = (0..ntok)
        .map(|i| i32::from_le_bytes(raw[8 + 4 * i..12 + 4 * i].try_into().unwrap()) as usize)
        .collect();
    let rows_off = 8 + 4 * ntok;
    anyhow::ensure!(raw.len() == rows_off + ntok * nv * 4, "probe size mismatch");

    let (params, weights) = load_muse_glimmer_gguf(std::path::Path::new(gguf_path))?;
    anyhow::ensure!(params.vocab_size == nv);
    let mut ctx = build_forward_context(&params, max_positions.max(ntok + 1));
    let mut cache = build_kv_cache(&params, max_positions.max(ntok + 1));
    let mut scratch = MuseGlimmerScratch::new(&params, max_positions.max(ntok + 1));

    let mut cos_sum = 0.0;
    let mut cos_min = f64::INFINITY;
    for (pos, &tok) in tokens.iter().enumerate() {
        let logits = forward_muse_glimmer(
            &mut ctx,
            &weights,
            &params,
            &mut cache,
            &mut scratch,
            tok,
            pos,
        )
        .to_vec();
        let off = rows_off + pos * nv * 4;
        let ll: Vec<f32> = raw[off..off + nv * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        // log-softmax both sides
        let lse_a = logsumexp(&logits);
        let lse_l = logsumexp(&ll);
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..nv {
            let a = (logits[i] - lse_a) as f64;
            let b = (ll[i] - lse_l) as f64;
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        cos_sum += cos;
        cos_min = cos_min.min(cos);
        // top5 sets
        let mut ai: Vec<usize> = (0..nv).collect();
        ai.sort_unstable_by(|&x, &y| logits[y].total_cmp(&logits[x]));
        let mut li: Vec<usize> = (0..nv).collect();
        li.sort_unstable_by(|&x, &y| ll[y].total_cmp(&ll[x]));
        let shared = ai[..5].iter().filter(|t| li[..5].contains(t)).count();
        let gaps: Vec<(usize, f32, f32)> = (0..5)
            .map(|k| {
                let id = ai[k];
                let in_ll = li.iter().position(|&x| x == id);
                (
                    id,
                    logits[id] - lse_a,
                    match in_ll {
                        Some(_) => ll[id] - lse_l,
                        None => f32::NAN,
                    },
                )
            })
            .collect();
        eprintln!(
            "[probe] pos {pos}: cos {cos:.6} shared5 {shared}/5 ours_top1 {} llama_top1 {} ours_ls {}",
            ai[0],
            li[0],
            gaps.iter()
                .take(3)
                .map(|(id, a, b)| format!("{id}:{a:.3}/{:.3}", b))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
    eprintln!(
        "[probe] mean cos {:.6} min {} over {ntok} positions (llama_acts {llama_acts})",
        cos_sum / ntok as f64,
        if cos_min.is_finite() {
            format!("{cos_min:.6}")
        } else {
            "inf".into()
        }
    );
    Ok(())
}

fn logsumexp(v: &[f32]) -> f32 {
    let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let s: f32 = v.iter().map(|&x| (x - max).exp()).sum();
    max + s.ln()
}
