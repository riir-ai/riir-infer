//! Issue 1378 T0(a) — the paired teacher-forced loss gate: our-engine
//! PULI_T1 1.5 vs Q4_K_M 1.5, one frozen read (the prereg lives in the
//! issue; this bin executes exactly that design).
//!
//! Stages:
//! - `gate` (P1): the opponent dump's token stream, my-chunks of
//!   `--chunk-len` (fresh KV, chunk-local positions — the validated replay
//!   contract), score local `[score_from, chunk_len)`, dense pass then PULI
//!   pass per chunk, f64 LSE, per-position rows + chunk-local log-softmax
//!   retention for the readout cos. Raw dump tokens verbatim (the paired
//!   delta is intra-engine; the opponent's BOS-substitution perplexity
//!   posture is NOT replicated here — disclosed in the record). Chunk 0's
//!   PULI pass arms the drift hook (P6 rides it — zero extra PULI forwards).
//! - `determinism` (C1): chunk 0 re-run twice UNARMED, both models,
//!   byte-identical per-position rows; the PULI unarmed rows also compare
//!   against P1's armed run — the G3 (hook armed == unarmed) evidence.
//! - `control` (P2): dense leg on dump chunks 0-1 at the opponent posture
//!   (BOS substitution + `set_llama_act_quant(true)`) vs the dump's
//!   quantized log-softmax rows — the i1365 T2 gate's comparison math,
//!   soft bars.
//! - `weights` (P5): effective-domain rel-Frobenius over the depth subset
//!   with the embedding and output rows. `W_eff = diag(ref) · M · T · diag(d)`
//!   — the `puli_matvec_into` factorization, with T the block-diagonal
//!   512² Hadamard. Embedding rows use the forward's own order (H FIRST,
//!   then the `.d` signs).
//! - `drift` (P6): per-layer post-residual stream cos + rel-L2 + drift
//!   steps from the P1 chunk-0 captures.
//!
//! OFFLINE report-only; reads two GGUFs + a dump, writes one JSON + rows.

use std::io::Write as _;
use std::path::{Path, PathBuf};

use riir_infer_core::quant::puli_t1::{BlockPuliT1, dequantize_row_puli_t1};
use riir_infer_core::quant::q4k::{BlockQ4K, dequantize_row_q4_k};
use riir_infer_core::quant::q8kv::{BlockQ8_0, dequantize_row_q8_0};
use riir_infer_core::transformer::muse_glimmer::{
    MuseGlimmerParams, MuseGlimmerScratch, MuseGlimmerTransformerWeights, PULI_HADAMARD_N, PuliAux,
    QuantMat, build_forward_context, build_kv_cache, forward_muse_glimmer, hadamard_apply,
    load_muse_glimmer_gguf, set_llama_act_quant,
};

#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

struct Dump {
    n_ctx: usize,
    n_vocab: usize,
    n_chunk: usize,
    tokens: Vec<usize>,
    rows_off: usize,
    raw: Vec<u8>,
    nv: usize,
    rows_per_chunk: usize,
}

fn parse_dump(path: &Path) -> anyhow::Result<Dump> {
    let raw = std::fs::read(path)?;
    anyhow::ensure!(&raw[..8] == b"_logits_", "not a logits dump");
    let n_ctx = i32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
    let mut off = 12usize;
    let n_vocab = i32::from_le_bytes(raw[off..off + 4].try_into().unwrap()) as usize;
    off += 4;
    let n_chunk = i32::from_le_bytes(raw[off..off + 4].try_into().unwrap()) as usize;
    off += 4;
    let tokens: Vec<usize> = (0..n_chunk * n_ctx)
        .map(|_| {
            let v = i32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
            off += 4;
            usize::try_from(v).expect("negative token id in dump")
        })
        .collect();
    let nv = 2 * n_vocab.div_ceil(2) + 4;
    let rows_per_chunk = n_ctx / 2 - 1;
    Ok(Dump {
        n_ctx,
        n_vocab,
        n_chunk,
        tokens,
        rows_off: off,
        raw,
        nv,
        rows_per_chunk,
    })
}

fn dump_row(dump: &Dump, chunk: usize, i: usize) -> (f32, f32, &[u16]) {
    let row_off = dump.rows_off + (chunk * dump.rows_per_chunk + i) * dump.nv * 2;
    let row = &dump.raw[row_off..row_off + dump.nv * 2];
    let scale = f32::from_bits(u32::from_le_bytes(row[0..4].try_into().unwrap()));
    let min_lp = f32::from_bits(u32::from_le_bytes(row[4..8].try_into().unwrap()));
    let q: &[u16] = bytemuck::cast_slice(&row[8..]);
    (scale, min_lp, q)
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

struct Models {
    params: MuseGlimmerParams,
    puli: MuseGlimmerTransformerWeights,
    dense: MuseGlimmerTransformerWeights,
}

fn load_models(puli_path: &Path, dense_path: &Path) -> anyhow::Result<Models> {
    let (pp, pw) = load_muse_glimmer_gguf(puli_path)?;
    let (dp, dw) = load_muse_glimmer_gguf(dense_path)?;
    anyhow::ensure!(
        pp.vocab_size == dp.vocab_size
            && pp.n_layer == dp.n_layer
            && pp.n_embd == dp.n_embd
            && pp.n_ff == dp.n_ff
            && pp.n_head == dp.n_head
            && pp.n_kv_head == dp.n_kv_head
            && pp.head_dim == dp.head_dim,
        "checkpoint geometry mismatch"
    );
    anyhow::ensure!(
        pw.puli.is_some(),
        "puli checkpoint carries no puli.hadamard"
    );
    anyhow::ensure!(
        dw.puli.is_none(),
        "dense checkpoint unexpectedly carries puli aux"
    );
    Ok(Models {
        params: pp,
        puli: pw,
        dense: dw,
    })
}

/// One teacher-forced pass over `toks`, positions 0..len-1, scoring local
/// `[score_from, len)`. Returns per-position rows `(pos, nll, argmax)`, the
/// matching f64 log-softmax rows, and — when `capture` — the per-layer
/// post-residual streams.
#[allow(clippy::type_complexity)]
fn pass_rows(
    m: &Models,
    w: &MuseGlimmerTransformerWeights,
    toks: &[usize],
    score_from: usize,
    capture: bool,
) -> anyhow::Result<(
    Vec<(usize, f64, usize)>,
    Vec<Vec<f64>>,
    Option<Vec<Vec<f32>>>,
)> {
    let len = toks.len();
    let params = &m.params;
    let vocab = params.vocab_size;
    let mut cache = build_kv_cache(params, len);
    let mut scratch = MuseGlimmerScratch::new(params, len);
    if capture {
        scratch.drift_capture = Some(vec![vec![0.0f32; params.n_embd]; params.n_layer]);
    }
    let mut ctx = build_forward_context(params, len);
    let mut rows = Vec::new();
    let mut ls_rows = Vec::new();
    let mut l64 = vec![0.0f64; vocab];
    for (pos, &tok) in toks.iter().enumerate().take(len - 1) {
        let logits = forward_muse_glimmer(&mut ctx, w, params, &mut cache, &mut scratch, tok, pos);
        if pos + 1 >= score_from {
            let mut max = f64::NEG_INFINITY;
            for &l in logits.iter() {
                let l = l as f64;
                if l > max {
                    max = l;
                }
            }
            let mut lse = 0.0f64;
            for (i, &l) in logits.iter().enumerate() {
                let l = l as f64;
                lse += (l - max).exp();
                l64[i] = l - max; // staged: logit − max, LSE added below
            }
            lse = lse.ln() + max;
            let nll = -(logits[toks[pos + 1]] as f64 - lse);
            let ls: Vec<f64> = l64.iter().map(|v| v - lse).collect();
            rows.push((pos, nll, argmax(logits)));
            ls_rows.push(ls);
        }
    }
    let cap = scratch.drift_capture.take();
    Ok((rows, ls_rows, cap))
}

fn main() -> anyhow::Result<()> {
    let mut puli_path = PathBuf::new();
    let mut dense_path = PathBuf::new();
    let mut dump_path = PathBuf::new();
    let mut out = PathBuf::from("i1378_t0_loss_cell.json");
    let mut chunks = 8usize;
    let mut chunk_len = 128usize;
    let mut score_from = 64usize;
    let mut stages = String::from("all");
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--puli-gguf" => puli_path = PathBuf::from(args.next().expect("path")),
            "--dense-gguf" => dense_path = PathBuf::from(args.next().expect("path")),
            "--dump" => dump_path = PathBuf::from(args.next().expect("path")),
            "--out" => out = PathBuf::from(args.next().expect("path")),
            "--chunks" => chunks = args.next().expect("n").parse()?,
            "--chunk-len" => chunk_len = args.next().expect("n").parse()?,
            "--score-from" => score_from = args.next().expect("n").parse()?,
            "--stages" => stages = args.next().expect("s"),
            other => anyhow::bail!("unknown arg '{other}'"),
        }
    }
    anyhow::ensure!(chunk_len > score_from, "chunk_len must exceed score_from");
    let stage = |s: &str| stages == "all" || stages.split(',').any(|x| x.trim() == s);

    let dump = parse_dump(&dump_path)?;
    eprintln!(
        "[i1378] dump: n_ctx {} n_vocab {} n_chunk {} rows/chunk {}",
        dump.n_ctx, dump.n_vocab, dump.n_chunk, dump.rows_per_chunk
    );
    anyhow::ensure!(
        chunks * chunk_len <= dump.tokens.len(),
        "need {} tokens, dump carries {}",
        chunks * chunk_len,
        dump.tokens.len()
    );
    let models = load_models(&puli_path, &dense_path)?;
    let nl = models.params.n_layer;
    eprintln!(
        "[i1378] models loaded: {nl} layers, n_embd {}, vocab {}",
        models.params.n_embd, models.params.vocab_size
    );

    let mut artifact = serde_json::json!({
        "lane": "i1378_t0a_paired_loss_gate",
        "puli_gguf": puli_path,
        "dense_gguf": dense_path,
        "dump": dump_path,
        "chunks": chunks,
        "chunk_len": chunk_len,
        "score_from": score_from,
        "scored_positions": chunks * (chunk_len - score_from),
    });

    let mut chunk0_puli_rows: Vec<(usize, f64, usize)> = Vec::new();
    let mut drift_p: Option<Vec<Vec<f32>>> = None;
    let mut drift_d: Option<Vec<Vec<f32>>> = None;

    // ── P1: the paired gate ──
    if stage("gate") {
        let mut per_pos: Vec<(usize, f64, f64)> = Vec::new();
        let mut top1 = 0usize;
        let mut rows_total = 0usize;
        let mut cos_sum = 0.0f64;
        let mut cos_n = 0usize;
        for k in 0..chunks {
            let toks: Vec<usize> = dump.tokens[k * chunk_len..(k + 1) * chunk_len].to_vec();
            let t0 = std::time::Instant::now();
            let (d_rows, d_ls, d_cap) =
                pass_rows(&models, &models.dense, &toks, score_from, k == 0)?;
            let (p_rows, p_ls, p_cap) =
                pass_rows(&models, &models.puli, &toks, score_from, k == 0)?;
            if k == 0 {
                drift_d = d_cap;
                drift_p = p_cap;
                chunk0_puli_rows = p_rows.clone();
            }
            anyhow::ensure!(d_rows.len() == p_rows.len());
            for (i, ((pos, nd, ad), (_, np, ap))) in d_rows.iter().zip(p_rows.iter()).enumerate() {
                let _ = pos;
                per_pos.push((k * chunk_len + i + score_from, *np, *nd));
                if ad == ap {
                    top1 += 1;
                }
                rows_total += 1;
                // readout cos (f64 math over the retained f64 rows)
                let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
                for j in 0..d_ls[i].len() {
                    dot += p_ls[i][j] * d_ls[i][j];
                    na += p_ls[i][j] * p_ls[i][j];
                    nb += d_ls[i][j] * d_ls[i][j];
                }
                cos_sum += dot / (na.sqrt() * nb.sqrt());
                cos_n += 1;
            }
            eprintln!(
                "[i1378] chunk {k}: {}+{} fwds in {:.1}s",
                chunk_len - 1,
                chunk_len - 1,
                t0.elapsed().as_secs_f64()
            );
        }
        let n_pos = per_pos.len();
        let deltas: Vec<f64> = per_pos.iter().map(|(_, p, d)| p - d).collect();
        let mean = deltas.iter().sum::<f64>() / n_pos as f64;
        let var = deltas.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>() / (n_pos - 1) as f64;
        let sd = var.sqrt();
        let se = sd / (n_pos as f64).sqrt();
        let lcb95 = mean - 1.645 * se; // normal approx — preregistered
        // C3: shuffled pairing, fixed seed 0x1378
        let mut rng = SplitMix64(0x1378);
        let mut perm: Vec<usize> = (0..n_pos).collect();
        for i in (1..n_pos).rev() {
            let j = (rng.next() % (i as u64 + 1)) as usize;
            perm.swap(i, j);
        }
        let shuffled: Vec<f64> = per_pos
            .iter()
            .enumerate()
            .map(|(i, (_, p, _))| p - per_pos[perm[i]].2)
            .collect();
        let smean = shuffled.iter().sum::<f64>() / n_pos as f64;
        let svar = shuffled
            .iter()
            .map(|d| (d - smean) * (d - smean))
            .sum::<f64>()
            / (n_pos - 1) as f64;
        let slcb = smean - 1.645 * (svar.sqrt() / (n_pos as f64).sqrt());
        artifact["p1"] = serde_json::json!({
            "n_scored": n_pos,
            "mean_delta_nll": mean,
            "sd": sd,
            "se": se,
            "lcb95": lcb95,
            "floor": 0.010,
            "floor_met_and_lcb_positive": mean >= 0.010 && lcb95 > 0.0,
            "shuffled_mean": smean,
            "shuffled_lcb95": slcb,
            "shuffled_clears": slcb > 0.0,
            "top1_agree": top1,
            "top1_rate": top1 as f64 / rows_total as f64,
            "logit_cos_mean": cos_sum / cos_n as f64,
        });
        println!(
            "[i1378][P1] n {n_pos} mean ΔNLL {mean:.6} sd {sd:.4} lcb95 {lcb95:.6} | floor_met {} lcb>0 {} | shuffled lcb {slcb:.6} (must NOT clear) | top1 {top1}/{rows_total} cos {:.4}",
            mean >= 0.010,
            lcb95 > 0.0,
            cos_sum / cos_n as f64
        );
        let mut f = std::fs::File::create(out.with_extension("rows.jsonl"))?;
        for (gpos, p, d) in &per_pos {
            writeln!(f, "{{\"pos\":{gpos},\"nll_puli\":{p},\"nll_dense\":{d}}}")?;
        }
    }

    // ── C1: determinism on chunk 0, both models, unarmed; G3 armed==unarmed ──
    if stage("determinism") {
        let toks: Vec<usize> = dump.tokens[0..chunk_len].to_vec();
        let (ra, _, cap_a) = pass_rows(&models, &models.puli, &toks, score_from, false)?;
        let (rb, _, _) = pass_rows(&models, &models.puli, &toks, score_from, false)?;
        let bits = |r: &[(usize, f64, usize)]| {
            r.iter()
                .map(|(_, n, a)| (n.to_bits(), *a))
                .collect::<Vec<_>>()
        };
        let det = bits(&ra) == bits(&rb);
        let g3 = !chunk0_puli_rows.is_empty() && bits(&chunk0_puli_rows) == bits(&ra);
        let (da, _, _) = pass_rows(&models, &models.dense, &toks, score_from, false)?;
        let (db, _, _) = pass_rows(&models, &models.dense, &toks, score_from, false)?;
        let det_d = bits(&da) == bits(&db);
        // capture actually observed (non-zero streams)
        let cap_live = cap_a
            .as_ref()
            .map(|c| c[0].iter().any(|&v| v != 0.0))
            .unwrap_or(false);
        artifact["c1_determinism"] = serde_json::json!({
            "puli_x2_identical": det,
            "dense_x2_identical": det_d,
            "g3_armed_equals_unarmed": g3,
            "capture_live": cap_live,
        });
        println!(
            "[i1378][C1] puli ×2 {det} | dense ×2 {det_d} | G3 armed==unarmed {g3} | capture live {cap_live}"
        );
    }

    // ── P2: machinery control — dense leg at the opponent posture ──
    if stage("control") {
        set_llama_act_quant(true);
        let gguf = riir_infer_core::gguf_loader::GgufFile::open(&dense_path)?;
        let add_bos = gguf
            .metadata_u64("tokenizer.ggml.bos_token_id")
            .map(|b| b as usize);
        let add_bos_flag = gguf
            .metadata_string("tokenizer.ggml.add_bos_token")
            .map(|s| s == "true")
            .unwrap_or(true);
        let mut top1 = 0usize;
        let mut rows = 0usize;
        let mut cos_sum = 0.0f64;
        let mut flips = 0usize;
        let mut flip_tie = 0usize;
        let mut flip_real = 0usize;
        let mut flip_real_max = 0.0f64;
        let mut flip_gap_sum = 0.0f64;
        for c in 0..2usize.min(dump.n_chunk) {
            let mut toks: Vec<usize> = dump.tokens[c * dump.n_ctx..(c + 1) * dump.n_ctx].to_vec();
            if add_bos_flag {
                toks[0] = add_bos.expect("add_bos true but no bos id");
            }
            let mut cache = build_kv_cache(&models.params, dump.n_ctx);
            let mut scratch = MuseGlimmerScratch::new(&models.params, dump.n_ctx);
            let mut ctx = build_forward_context(&models.params, dump.n_ctx);
            for (pos, &tok) in toks.iter().enumerate().take(dump.n_ctx - 1) {
                let logits = forward_muse_glimmer(
                    &mut ctx,
                    &models.dense,
                    &models.params,
                    &mut cache,
                    &mut scratch,
                    tok,
                    pos,
                );
                let idx = pos as isize - (dump.n_ctx / 2) as isize;
                if idx >= 0 && (idx as usize) < dump.rows_per_chunk {
                    let (scale, min_lp, q) = dump_row(&dump, c, idx as usize);
                    let mut max = f32::NEG_INFINITY;
                    for &l in logits.iter() {
                        if l > max {
                            max = l;
                        }
                    }
                    let lse: f32 = logits.iter().map(|&l| (l - max).exp()).sum::<f32>().ln() + max;
                    let mut l_top1 = 0usize;
                    let mut l_maxq = 0u16;
                    for (i, &qv) in q.iter().enumerate() {
                        if qv > l_maxq {
                            l_maxq = qv;
                            l_top1 = i;
                        }
                    }
                    let ours_top1 = argmax(logits);
                    if l_top1 == ours_top1 {
                        top1 += 1;
                    } else {
                        // C2 margin diagnostic (i1378): in OUR log-softmax basis,
                        // how far below our top-1 does llama's pick sit? A flip
                        // at a sub-0.01-nat gap is the T1-recorded tie class
                        // (16/17 with one 0.002-nat flip); the gap sum bounds any
                        // NLL mass at stake in the disagreement.
                        let gap = (logits[ours_top1] - logits[l_top1]) as f64;
                        flips += 1;
                        flip_gap_sum += gap;
                        if gap < 0.01 {
                            flip_tie += 1;
                        } else {
                            flip_real += 1;
                            flip_real_max = flip_real_max.max(gap);
                        }
                    }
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
                    cos_sum += dot / (na.sqrt() * nb.sqrt());
                    rows += 1;
                }
            }
        }
        set_llama_act_quant(false);
        let top1_rate = top1 as f64 / rows as f64;
        let mean_cos = cos_sum / rows as f64;
        let pass = top1_rate >= 0.99 && mean_cos >= 0.99;
        artifact["p2_control"] = serde_json::json!({
            "rows": rows,
            "top1_rate": top1_rate,
            "mean_cos": mean_cos,
            "pass": pass,
            "flips": flips,
            "flip_gap_sum_nats": flip_gap_sum,
            "flip_tie_lt_0p01": flip_tie,
            "flip_real": flip_real,
            "flip_real_max_gap_nats": flip_real_max,
        });
        println!(
            "[i1378][P2] control rows {rows} top1 {top1_rate:.4} cos {mean_cos:.4} pass {pass} | flips {flips} (tie {flip_tie} / real {flip_real}, max real gap {flip_real_max:.4} nats, gap sum {flip_gap_sum:.4})"
        );
    }

    // ── P5: weight-divergence table (effective domain, depth subset) ──
    if stage("weights") {
        let pw = models.puli.puli.as_ref().expect("puli aux");
        let had: &[f32] = &pw.hadamard;
        let subset = [0usize, nl / 4, nl / 2, 3 * nl / 4, nl - 1];
        let mut table = serde_json::Map::new();
        for il in subset {
            let (pl, dl) = (&models.puli.layers[il], &models.dense.layers[il]);
            for (name, pm, aux, dm) in [
                ("attn_wq", &pl.attn_wq, &pl.puli.wq, &dl.attn_wq),
                ("attn_wk", &pl.attn_wk, &pl.puli.wk, &dl.attn_wk),
                ("attn_wv", &pl.attn_wv, &pl.puli.wv, &dl.attn_wv),
                ("attn_wo", &pl.attn_wo, &pl.puli.wo, &dl.attn_wo),
                ("attn_gate", &pl.attn_gate, &pl.puli.gate, &dl.attn_gate),
                ("ffn_gate", &pl.ffn_gate, &pl.puli.ffn_gate, &dl.ffn_gate),
                ("ffn_up", &pl.ffn_up, &pl.puli.ffn_up, &dl.ffn_up),
                ("ffn_down", &pl.ffn_down, &pl.puli.ffn_down, &dl.ffn_down),
            ] {
                eprintln!(
                    "[i1378][P5] L{il} {name}: pm {:?}×{} dm {:?}×{}",
                    pm.kind(),
                    pm.blocks_len(),
                    dm.kind(),
                    dm.blocks_len()
                );
                let rel = effective_rel_frobenius(pm, aux, had, dm)
                    .map_err(|e| e.context(format!("L{il}.{name}")))?;
                table.insert(format!("L{il}.{name}"), serde_json::json!(rel));
            }
            eprintln!("[i1378][P5] layer {il} done");
        }
        let rel = embd_rel_frobenius(
            &models.puli.tok_embd,
            &pw.tok_embd_d,
            had,
            &models.dense.tok_embd,
        )?;
        table.insert("tok_embd".into(), serde_json::json!(rel));
        let rel =
            effective_rel_frobenius(&models.puli.output, &pw.output, had, &models.dense.output)?;
        table.insert("output".into(), serde_json::json!(rel));
        artifact["p5_weight_table"] = serde_json::Value::Object(table);
        println!("[i1378][P5] weight table written");
    }

    // ── P6: activation drift from the P1 chunk-0 captures ──
    if stage("drift") {
        anyhow::ensure!(
            drift_p.is_some() && drift_d.is_some(),
            "drift captures missing — run the gate stage first (same invocation)"
        );
        let dp = drift_p.as_ref().expect("puli capture");
        let dd = drift_d.as_ref().expect("dense capture");
        let n = models.params.n_embd;
        let mut drift_rows = serde_json::Map::new();
        let mut steps: Vec<(usize, f64)> = Vec::new();
        let mut prev_rel = 0.0f64;
        for il in 0..nl {
            let (mut dot, mut na, mut nb, mut diff2, mut d2) =
                (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for j in 0..n {
                let p = dp[il][j] as f64;
                let d = dd[il][j] as f64;
                dot += p * d;
                na += p * p;
                nb += d * d;
                diff2 += (p - d) * (p - d);
                d2 += d * d;
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            let rel = diff2.sqrt() / d2.sqrt();
            drift_rows.insert(
                format!("L{il}"),
                serde_json::json!({ "cos": cos, "rel_l2": rel }),
            );
            if il > 0 {
                steps.push((il, rel - prev_rel));
            }
            prev_rel = rel;
        }
        steps.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let median_step = {
            let mut s: Vec<f64> = steps.iter().map(|(_, v)| *v).collect();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            s[s.len() / 2]
        };
        let candidates: Vec<usize> = steps
            .iter()
            .filter(|(_, v)| *v > 2.0 * median_step)
            .map(|(il, _)| *il)
            .collect();
        artifact["p6_drift"] = serde_json::json!({
            "layers": drift_rows,
            "median_step": median_step,
            "candidate_layers_step_gt_2x_median": candidates,
        });
        println!(
            "[i1378][P6] drift: median step {median_step:.5}, candidates (step > 2× median): {candidates:?}"
        );
    }

    let mut f = std::fs::File::create(&out)?;
    writeln!(f, "{}", serde_json::to_string_pretty(&artifact)?)?;
    println!("[i1378] artifact → {}", out.display());
    Ok(())
}

/// rel-Frobenius ‖W_eff(puli) − W_dense‖/‖W_dense‖, chunked rows.
/// W_eff[i, c·512+j] = ref[i] · d[c·512+j] · Σ_r M[i, c·512+r]·H[r, j]
/// (the `puli_matvec_into` factorization).
fn effective_rel_frobenius(
    pm: &QuantMat,
    aux: &PuliAux,
    had: &[f32],
    dm: &QuantMat,
) -> anyhow::Result<f64> {
    let rows = pm.rows();
    let cols = pm.cols();
    anyhow::ensure!(
        dm.rows() == rows && dm.cols() == cols,
        "shape mismatch {rows}x{cols}"
    );
    anyhow::ensure!(
        aux.d.len() == cols,
        "aux d width {} vs cols {cols}",
        aux.d.len()
    );
    let mut d_sum2 = 0.0f64;
    let mut diff_sum2 = 0.0f64;
    let mut mrow = vec![0.0f32; cols];
    let mut vrow = vec![0.0f32; cols];
    let mut drow = vec![0.0f32; cols];
    for i in 0..rows {
        dequant_mat_row(pm, i, &mut mrow)?;
        for c in 0..cols / PULI_HADAMARD_N {
            let mc = &mrow[c * PULI_HADAMARD_N..(c + 1) * PULI_HADAMARD_N];
            for j in 0..PULI_HADAMARD_N {
                let mut acc = 0.0f32;
                for r in 0..PULI_HADAMARD_N {
                    acc += mc[r] * had[r * PULI_HADAMARD_N + j];
                }
                vrow[c * PULI_HADAMARD_N + j] = acc * aux.d[c * PULI_HADAMARD_N + j];
            }
        }
        let rf = if aux.ref_.is_empty() {
            1.0
        } else {
            aux.ref_[i]
        };
        if rf != 1.0 {
            for v in vrow.iter_mut() {
                *v *= rf;
            }
        }
        dequant_mat_row(dm, i, &mut drow)?;
        for j in 0..cols {
            let p = vrow[j] as f64;
            let d = drow[j] as f64;
            d_sum2 += d * d;
            let e = p - d;
            diff_sum2 += e * e;
        }
    }
    Ok(diff_sum2.sqrt() / d_sum2.sqrt())
}

/// Embedding rows: e_eff = diag(d) · H · e_stored (H FIRST, then signs —
/// the forward's own embedding order).
fn embd_rel_frobenius(pm: &QuantMat, d: &[f32], had: &[f32], dm: &QuantMat) -> anyhow::Result<f64> {
    let rows = pm.rows();
    let cols = pm.cols();
    let mut d_sum2 = 0.0f64;
    let mut diff_sum2 = 0.0f64;
    let mut mrow = vec![0.0f32; cols];
    let mut hout = vec![0.0f32; cols];
    let mut drow = vec![0.0f32; cols];
    for i in 0..rows {
        dequant_mat_row(pm, i, &mut mrow)?;
        hadamard_apply(had, &mrow, &mut hout);
        for (j, h) in hout.iter_mut().enumerate() {
            *h *= d[j];
        }
        dequant_mat_row(dm, i, &mut drow)?;
        for j in 0..cols {
            let p = hout[j] as f64;
            let dv = drow[j] as f64;
            d_sum2 += dv * dv;
            let e = p - dv;
            diff_sum2 += e * e;
        }
    }
    Ok(diff_sum2.sqrt() / d_sum2.sqrt())
}

/// Dequant one matrix row into `out` (len = cols). Typed refusal on any
/// layout inconsistency (blocks shorter than rows × bpr, mis-sized `out`)
/// — never a slice panic; the error names the tensor-side tuple.
fn dequant_mat_row(m: &QuantMat, i: usize, out: &mut [f32]) -> anyhow::Result<()> {
    match m {
        QuantMat::F32 { cols, data, .. } => {
            let (s, e) = (i * *cols, (i + 1) * *cols);
            anyhow::ensure!(
                e <= data.len(),
                "F32 row {i} past end: {e} > {} (cols {cols})",
                data.len()
            );
            out.copy_from_slice(&data[s..e]);
        }
        QuantMat::Q8 { rows, cols, blocks } => {
            let bpr = *cols / 32;
            anyhow::ensure!(
                blocks.len() >= *rows * bpr,
                "Q8 blocks {} < rows {} × bpr {} (cols {cols}) — row {i} unreadable",
                blocks.len(),
                rows,
                bpr
            );
            let src: &[BlockQ8_0] = &blocks[i * bpr..(i + 1) * bpr];
            dequantize_row_q8_0(src, out);
        }
        QuantMat::Q4K { rows, cols, blocks } => {
            // Q4_K is a 256-weight superblock (144 B/block) — bpr = cols/256,
            // never the 32-weight divisor the 32-class variants use.
            let bpr = *cols / 256;
            anyhow::ensure!(
                blocks.len() >= *rows * bpr,
                "Q4K blocks {} < rows {} × bpr {} (cols {cols}) — row {i} unreadable",
                blocks.len(),
                rows,
                bpr
            );
            let src: &[BlockQ4K] = &blocks[i * bpr..(i + 1) * bpr];
            dequantize_row_q4_k(src, out);
        }
        QuantMat::Q41 { cols, blocks, .. } => {
            let bpr = *cols / 32;
            anyhow::ensure!(
                blocks.len() >= (i + 1) * bpr,
                "Q41 blocks {} < row {i} end {} (bpr {bpr}, cols {cols})",
                blocks.len(),
                (i + 1) * bpr
            );
            for (b, block) in blocks[i * bpr..(i + 1) * bpr].iter().enumerate() {
                let dv = half::f16::from_bits(block.d).to_f32();
                let mv = half::f16::from_bits(block.m).to_f32();
                for q in 0..16 {
                    let lo = u32::from(block.qs[q] & 0x0F);
                    let hi = u32::from(block.qs[q] >> 4);
                    out[b * 32 + q] = dv * lo as f32 + mv;
                    out[b * 32 + q + 16] = dv * hi as f32 + mv;
                }
            }
        }
        QuantMat::PuliT1 { cols, blocks, .. } => {
            let bpr = *cols / 128;
            anyhow::ensure!(
                blocks.len() >= (i + 1) * bpr,
                "PuliT1 blocks {} < row {i} end {} (bpr {bpr}, cols {cols})",
                blocks.len(),
                (i + 1) * bpr
            );
            let src: &[BlockPuliT1] = &blocks[i * bpr..(i + 1) * bpr];
            dequantize_row_puli_t1(src, out);
        }
    }
    Ok(())
}
