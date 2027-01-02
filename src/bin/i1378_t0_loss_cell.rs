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
//! - `control` with `--flip-capture <prefix>` (i1381 T1): additionally
//!   writes a per-row margin trace + one binary record per top-1 flip
//!   carrying BOTH full rows (our f32 logits, the opponent dequantized
//!   log-softmax) — the localization data.
//! - `xcheck` (i1381 T2, `--dump2 <path>`): dump-vs-dump cross-check —
//!   token-stream alignment asserted, then per-row top-1 agreement + cos
//!   (moment expansion, no row materialization). No forward; the models
//!   still load because this bin's posture loads them unconditionally.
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

fn top5(v: &[f32]) -> Vec<(usize, f32)> {
    // ascending-sorted insertion keeps the k-best; k=5 makes the shuffle-free
    // insertion the whole cost
    let mut heap: Vec<(f32, usize)> = Vec::with_capacity(5);
    for (i, &x) in v.iter().enumerate() {
        if heap.len() < 5 {
            heap.push((x, i));
            let mut j = heap.len() - 1;
            while j > 0 && heap[j].0 < heap[j - 1].0 {
                heap.swap(j, j - 1);
                j -= 1;
            }
        } else if x > heap[0].0 {
            heap[0] = (x, i);
            let mut j = 0;
            while j + 1 < heap.len() && heap[j].0 > heap[j + 1].0 {
                heap.swap(j, j + 1);
                j += 1;
            }
        }
    }
    heap.reverse();
    heap.into_iter().map(|(v, i)| (i, v)).collect()
}

/// i1381 T1/T2 row capture: per-row trace + one binary record per top-1
/// disagreement carrying both full rows (`f32[n_vocab]` per side). Side
/// meaning is per-lane: P2 control A = our dense forward, B = the opponent
/// dump row; xcheck A = the reference dump, B = the second dump. Binary
/// layout: `I1378T1` + u32 version + u32 n_vocab, then per flip 5×u32
/// (chunk, pos, gold, a_top1, b_top1) + f64 gap + a_row + b_row.
struct RowCapture {
    bin: Option<std::io::BufWriter<std::fs::File>>,
    trace: Option<std::io::BufWriter<std::fs::File>>,
    meta: Option<std::io::BufWriter<std::fs::File>>,
    n_vocab: usize,
    flips: Vec<serde_json::Value>,
}

impl RowCapture {
    fn open(prefix: Option<&Path>, n_vocab: usize) -> anyhow::Result<Self> {
        let Some(prefix) = prefix else {
            return Ok(Self {
                bin: None,
                trace: None,
                meta: None,
                n_vocab,
                flips: Vec::new(),
            });
        };
        let mut bin =
            std::io::BufWriter::new(std::fs::File::create(prefix.with_extension("rows.bin"))?);
        bin.write_all(b"I1378T1")?;
        bin.write_all(&1u32.to_le_bytes())?;
        bin.write_all(&(n_vocab as u32).to_le_bytes())?;
        let meta =
            std::io::BufWriter::new(std::fs::File::create(prefix.with_extension("flips.jsonl"))?);
        let trace =
            std::io::BufWriter::new(std::fs::File::create(prefix.with_extension("trace.jsonl"))?);
        Ok(Self {
            bin: Some(bin),
            trace: Some(trace),
            meta: Some(meta),
            n_vocab,
            flips: Vec::new(),
        })
    }

    fn armed(&self) -> bool {
        self.bin.is_some()
    }

    fn flush(&mut self) -> anyhow::Result<()> {
        if let Some(b) = self.bin.as_mut() {
            b.flush()?;
        }
        if let Some(m) = self.meta.as_mut() {
            m.flush()?;
        }
        if let Some(t) = self.trace.as_mut() {
            t.flush()?;
        }
        Ok(())
    }

    fn trace_row(&mut self, lane: &str, chunk: usize, pos: usize, agree: bool, gap: f64) {
        if let Some(t) = self.trace.as_mut() {
            let _ = writeln!(
                t,
                "{{\"lane\":\"{lane}\",\"chunk\":{chunk},\"pos\":{pos},\"agree\":{agree},\"gap_nats\":{gap}}}" // f64 Display round-trips
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_flip(
        &mut self,
        lane: &str,
        chunk: usize,
        pos: usize,
        gold: usize,
        a_top1: usize,
        b_top1: usize,
        gap: f64,
        a_row: &[f32],
        b_row: &[f32],
    ) -> anyhow::Result<()> {
        // our vocab may differ from the dump's — compare on the shared prefix
        let n = self.n_vocab.min(a_row.len()).min(b_row.len());
        if let Some(b) = self.bin.as_mut() {
            for v in [chunk, pos, gold, a_top1, b_top1] {
                b.write_all(&(v as u32).to_le_bytes())?;
            }
            b.write_all(&gap.to_le_bytes())?;
            b.write_all(bytemuck::cast_slice::<f32, u8>(&a_row[..n]))?;
            b.write_all(bytemuck::cast_slice::<f32, u8>(&b_row[..n]))?;
        }
        let (ta, tb) = (top5(a_row), top5(b_row));
        let j = serde_json::json!({
            "lane": lane,
            "chunk": chunk,
            "pos": pos,
            "gold": gold,
            "a_top1": a_top1,
            "b_top1": b_top1,
            "gap_nats": gap,
            "a_top5": ta.iter().map(|(i, v)| serde_json::json!({"i": i, "v": v})).collect::<Vec<_>>(),
            "b_top5": tb.iter().map(|(i, v)| serde_json::json!({"i": i, "v": v})).collect::<Vec<_>>(),
        });
        if let Some(m) = self.meta.as_mut() {
            writeln!(m, "{j}")?;
        }
        self.flips.push(j);
        Ok(())
    }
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
    let mut flip_capture: Option<PathBuf> = None;
    let mut dump2_path: Option<PathBuf> = None;
    // The control gate's inputs, stored by their stages and adjudicated
    // after all stages run (.docs/017 — the relational bar needs the
    // xcheck baseline, which may run in the same invocation):
    let mut control_stats: Option<ControlStats> = None;
    let mut baseline_artifact_path: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--puli-gguf" => puli_path = PathBuf::from(args.next().expect("path")),
            "--dense-gguf" => dense_path = PathBuf::from(args.next().expect("path")),
            "--dump" => dump_path = PathBuf::from(args.next().expect("path")),
            "--dump2" => dump2_path = Some(PathBuf::from(args.next().expect("path"))),
            "--flip-capture" => flip_capture = Some(PathBuf::from(args.next().expect("path"))),
            "--gate-baseline" => {
                baseline_artifact_path = Some(PathBuf::from(args.next().expect("path")))
            }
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
    // models load lazily: the xcheck stage needs only the two dumps
    let needs_models = ["gate", "determinism", "control", "weights", "drift"]
        .iter()
        .any(|s| stage(s));
    let models = if needs_models {
        Some(load_models(&puli_path, &dense_path)?)
    } else {
        None
    };
    let nl = models.as_ref().map(|m| m.params.n_layer).unwrap_or(0);
    if let Some(m) = models.as_ref() {
        eprintln!(
            "[i1378] models loaded: {nl} layers, n_embd {}, vocab {}",
            m.params.n_embd, m.params.vocab_size
        );
    }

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
        let models = models.as_ref().expect("models required for the gate stage");
        let mut per_pos: Vec<(usize, f64, f64)> = Vec::new();
        let mut top1 = 0usize;
        let mut rows_total = 0usize;
        let mut cos_sum = 0.0f64;
        let mut cos_n = 0usize;
        for k in 0..chunks {
            let toks: Vec<usize> = dump.tokens[k * chunk_len..(k + 1) * chunk_len].to_vec();
            let t0 = std::time::Instant::now();
            let (d_rows, d_ls, d_cap) =
                pass_rows(models, &models.dense, &toks, score_from, k == 0)?;
            let (p_rows, p_ls, p_cap) = pass_rows(models, &models.puli, &toks, score_from, k == 0)?;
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
        let models = models
            .as_ref()
            .expect("models required for the determinism stage");
        let toks: Vec<usize> = dump.tokens[0..chunk_len].to_vec();
        let (ra, _, cap_a) = pass_rows(models, &models.puli, &toks, score_from, false)?;
        let (rb, _, _) = pass_rows(models, &models.puli, &toks, score_from, false)?;
        let bits = |r: &[(usize, f64, usize)]| {
            r.iter()
                .map(|(_, n, a)| (n.to_bits(), *a))
                .collect::<Vec<_>>()
        };
        let det = bits(&ra) == bits(&rb);
        let g3 = !chunk0_puli_rows.is_empty() && bits(&chunk0_puli_rows) == bits(&ra);
        let (da, _, _) = pass_rows(models, &models.dense, &toks, score_from, false)?;
        let (db, _, _) = pass_rows(models, &models.dense, &toks, score_from, false)?;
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
        let models = models
            .as_ref()
            .expect("models required for the control stage");
        let mut capture = RowCapture::open(flip_capture.as_deref(), models.params.vocab_size)?;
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
                    let agree = l_top1 == ours_top1;
                    let gap = if agree {
                        0.0
                    } else {
                        // C2 margin diagnostic (i1378): in OUR log-softmax basis,
                        // how far below our top-1 does llama's pick sit? A flip
                        // at a sub-0.01-nat gap is the T1-recorded tie class
                        // (16/17 with one 0.002-nat flip); the gap sum bounds any
                        // NLL mass at stake in the disagreement.
                        (logits[ours_top1] - logits[l_top1]) as f64
                    };
                    capture.trace_row("p2_control", c, pos, agree, gap);
                    if agree {
                        top1 += 1;
                    } else {
                        flips += 1;
                        flip_gap_sum += gap;
                        if gap < 0.01 {
                            flip_tie += 1;
                        } else {
                            flip_real += 1;
                            flip_real_max = flip_real_max.max(gap);
                        }
                        if capture.armed() {
                            // i1381 T1: the opponent row dequantized to f32 so
                            // both sides of the flip sit on the comparable basis
                            // (log-softmax vs our raw logits — disclosed).
                            let opp_row: Vec<f32> = (0..dump.n_vocab)
                                .map(|i| min_lp + q[i] as f32 * scale)
                                .collect();
                            capture.record_flip(
                                "p2_control",
                                c,
                                pos,
                                toks[pos + 1],
                                ours_top1,
                                l_top1,
                                gap,
                                logits,
                                &opp_row,
                            )?;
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
        // `pass` keeps the preregistered absolute bar (bench 1384's prereg —
        // never re-graded); the ADJUDICATION is the verdict computed after
        // the stages run (the relational bar needs the xcheck baseline,
        // .docs/017). Storing the stats for that block:
        control_stats = Some(ControlStats {
            rows,
            top1_rate,
            mean_cos,
            flip_gap_sum,
            control_dump: dump_path.display().to_string(),
        });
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
        artifact["i1381_t1_flips"] = serde_json::Value::Array(capture.flips.clone());
        capture.flush()?;
        println!(
            "[i1378][P2] control rows {rows} top1 {top1_rate:.4} cos {mean_cos:.4} pass {pass} | flips {flips} (tie {flip_tie} / real {flip_real}, max real gap {flip_real_max:.4} nats, gap sum {flip_gap_sum:.4})"
        );
    }

    // ── X: dump-vs-dump cross-check (i1381 T2 third oracle; the control
    // gate's relational BASELINE source) — the verdict is adjudicated after
    // the stages run, so a same-invocation xcheck arms the gate (.docs/017). ──
    let mut xcheck_baseline: Option<RefBaseline> = None;
    if stage("xcheck") {
        let p2 = dump2_path
            .as_ref()
            .expect("--dump2 required for the xcheck stage");
        let d2 = parse_dump(p2)?;
        eprintln!(
            "[i1378][X] dump2: n_ctx {} n_vocab {} n_chunk {} rows/chunk {}",
            d2.n_ctx, d2.n_vocab, d2.n_chunk, d2.rows_per_chunk
        );
        anyhow::ensure!(
            d2.n_ctx == dump.n_ctx && d2.n_vocab == dump.n_vocab,
            "dump geometry mismatch: {}×{} vs {}×{}",
            dump.n_ctx,
            dump.n_vocab,
            d2.n_ctx,
            d2.n_vocab
        );
        let ncmp = 2usize.min(dump.n_chunk).min(d2.n_chunk);
        for c in 0..ncmp {
            let a = &dump.tokens[c * dump.n_ctx..(c + 1) * dump.n_ctx];
            let b = &d2.tokens[c * d2.n_ctx..(c + 1) * d2.n_ctx];
            anyhow::ensure!(
                a == b,
                "chunk {c} token streams differ — the dumps are not the same corpus/posture, refusing"
            );
        }
        let mut capture = RowCapture::open(flip_capture.as_deref(), dump.n_vocab)?;
        let nv = dump.n_vocab;
        let (mut rows, mut agree, mut cos_sum) = (0usize, 0usize, 0.0f64);
        let mut max_abs_diff = 0.0f64;
        let (mut flips, mut gap_sum) = (0usize, 0.0f64);
        for c in 0..ncmp {
            for i in 0..dump.rows_per_chunk {
                let (sa, ma, qa) = dump_row(&dump, c, i);
                let (sb, mb, qb) = dump_row(&d2, c, i);
                // A = ma + sa·qa, B = mb + sb·qb over the first nv entries;
                // cos comes from the quantized moments — no row materialized
                // on the hot path.
                let (mut sab, mut sa2, mut sb2, mut sa1, mut sb1) =
                    (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
                let (mut ta, mut ta_v) = (0usize, f32::NEG_INFINITY);
                let (mut tb, mut tb_v) = (0usize, f32::NEG_INFINITY);
                for j in 0..nv {
                    let a = ma + qa[j] as f32 * sa;
                    let b = mb + qb[j] as f32 * sb;
                    sab += qa[j] as f64 * qb[j] as f64;
                    sa2 += qa[j] as f64 * qa[j] as f64;
                    sb2 += qb[j] as f64 * qb[j] as f64;
                    sa1 += qa[j] as f64;
                    sb1 += qb[j] as f64;
                    let ad = (a - b).abs() as f64;
                    if ad > max_abs_diff {
                        max_abs_diff = ad;
                    }
                    if a > ta_v {
                        ta_v = a;
                        ta = j;
                    }
                    if b > tb_v {
                        tb_v = b;
                        tb = j;
                    }
                }
                let fab = sa as f64 * sb as f64 * sab
                    + ma as f64 * sb as f64 * sb1
                    + mb as f64 * sa as f64 * sa1
                    + (nv as f64) * ma as f64 * mb as f64;
                let fa2 = sa as f64 * sa as f64 * sa2
                    + 2.0 * ma as f64 * sa as f64 * sa1
                    + (nv as f64) * (ma * ma) as f64;
                let fb2 = sb as f64 * sb as f64 * sb2
                    + 2.0 * mb as f64 * sb as f64 * sb1
                    + (nv as f64) * (mb * mb) as f64;
                let cos = fab / (fa2.sqrt() * fb2.sqrt());
                cos_sum += cos;
                rows += 1;
                let ga = (ta_v - (ma + qa[tb] as f32 * sa)) as f64;
                let a_top = ta == tb;
                capture.trace_row("xcheck", c, dump.n_ctx / 2 + i, a_top, ga);
                if a_top {
                    agree += 1;
                } else {
                    flips += 1;
                    gap_sum += ga;
                    if capture.armed() {
                        let ra: Vec<f32> = (0..nv).map(|j| ma + qa[j] as f32 * sa).collect();
                        let rb: Vec<f32> = (0..nv).map(|j| mb + qb[j] as f32 * sb).collect();
                        capture.record_flip(
                            "xcheck",
                            c,
                            dump.n_ctx / 2 + i,
                            dump.tokens[c * dump.n_ctx + dump.n_ctx / 2 + i + 1],
                            ta,
                            tb,
                            ga,
                            &ra,
                            &rb,
                        )?;
                    }
                }
            }
        }
        let agree_rate = agree as f64 / rows as f64;
        artifact["xcheck"] = serde_json::json!({
            "dump": dump_path,
            "dump2": p2,
            "dump_blake3": file_blake3(&dump_path)?,
            "dump2_blake3": file_blake3(p2)?,
            "rows": rows,
            "top1_agree_rate": agree_rate,
            "cos_mean": cos_sum / rows as f64,
            "max_abs_diff": max_abs_diff,
            "flips": flips,
            "flip_gap_sum_nats": gap_sum,
        });
        artifact["i1381_xcheck_flips"] = serde_json::Value::Array(capture.flips.clone());
        capture.flush()?;
        xcheck_baseline = Some(RefBaseline {
            agree_rate,
            max_abs_diff,
            rows,
        });
        println!(
            "[i1378][X] rows {rows} agree {agree_rate:.4} cos {:.6} max|Δ| {max_abs_diff:.4} | flips {flips} gap sum {gap_sum:.4}",
            cos_sum / rows as f64
        );
    }

    // ── P5: weight-divergence table (effective domain, depth subset) ──
    if stage("weights") {
        let models = models
            .as_ref()
            .expect("models required for the weights stage");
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
        let models = models
            .as_ref()
            .expect("models required for the drift stage");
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

    // ── The control-gate adjudication (.docs/017) — runs after every
    // stage so a same-invocation xcheck arms the relational bar. Baseline
    // provenance, in preference order: (1) this invocation's xcheck, (2) a
    // prior artifact via --gate-baseline (its xcheck section). A bare
    // --ref-self-top1 rate is deliberately NOT accepted: a baseline must
    // carry its two-dump provenance (a bit-identical same-arithmetic pair
    // is refused by the gate itself). ──
    if let Some(cs) = control_stats {
        let mut baseline = xcheck_baseline;
        // The two dumps behind the baseline, recorded beside the verdict.
        let mut baseline_dumps = artifact["xcheck"]
            .get("dump")
            .map(|a| serde_json::json!([a, artifact["xcheck"]["dump2"]]));
        let mut baseline_source = if xcheck_baseline.is_some() {
            "same-invocation xcheck"
        } else {
            "none"
        };
        if baseline.is_none()
            && let Some(p) = baseline_artifact_path.as_ref()
        {
            let prior: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p)?)
                .map_err(|e| anyhow::anyhow!("--gate-baseline {}: {e}", p.display()))?;
            match artifact_baseline(&prior, &file_blake3(&dump_path)?)
                .map_err(|e| e.context(format!("--gate-baseline {}", p.display())))?
            {
                Some((b, dumps)) => {
                    baseline = Some(b);
                    baseline_dumps = Some(dumps);
                    baseline_source = "--gate-baseline artifact";
                }
                None => {
                    eprintln!(
                        "[i1378][GATE] control dump is not one side of the --gate-baseline pair — baseline REFUSED"
                    );
                    baseline_source = "control dump not in pair";
                }
            }
        }
        // Row-count law: the baseline must be measured over the SAME rows
        // the control scored.
        if let Some(b) = baseline.as_ref()
            && b.rows != cs.rows
        {
            eprintln!(
                "[i1378][GATE] baseline rows {} != control rows {} — baseline REFUSED (NEEDS-BASELINE)",
                b.rows, cs.rows
            );
            baseline = None;
            baseline_source = "row-count mismatch";
        }
        let gap_per_row = cs.flip_gap_sum / cs.rows as f64;
        let verdict = gate_verdict(cs.top1_rate, cs.mean_cos, gap_per_row, baseline);
        artifact["control_gate"] = serde_json::json!({
            "verdict": format!("{verdict:?}"),
            "gate": "docs/017 dense-vs-reference contract (relational fallback, .benchmarks/1385 basis)",
            "ref_self": baseline.map(|b| b.agree_rate),
            "ref_self_max_abs_diff": baseline.map(|b| b.max_abs_diff),
            "baseline_source": baseline_source,
            "baseline_dumps": baseline_dumps,
            "control_dump": cs.control_dump,
            "gap_sum_per_row": gap_per_row,
        });
        println!(
            "[i1378][GATE] control verdict {:?} | top1 {:.4} cos {:.4} gap/row {:.5} | ref_self {} ({})",
            verdict,
            cs.top1_rate,
            cs.mean_cos,
            gap_per_row,
            baseline
                .map(|b| format!("{:.4}", b.agree_rate))
                .unwrap_or_else(|| "none".into()),
            baseline_source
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

// ── The dense-vs-reference control gate (the i1381 bars re-derivation) ──
// Contract: riir-infer `.docs/017_dense_parity_gate_contract.md`; measured
// basis: `.benchmarks/1385_i1381_t1_t2_near_tie_noise_floor.md` (the prereg
// `top-1 >= 99%` bar is unmeasurable at near-tie-dense margin structure —
// the reference disagrees with ITSELF across matmul backends below the bar).
// `pass` keeps the preregistered absolute bar so a rerun can never silently
// re-grade bench 1384; `verdict` carries the adjudication.

/// The preregistered absolute top-1 bar (bench 1384's prereg, never re-graded).
pub const GATE_ABSOLUTE_TOP1: f64 = 0.99;
/// The cos axis. Against 0.999 the worst measured posture (0.99989) holds
/// ~9x margin — the margin-insensitive aggregate of the gate.
pub const GATE_COS: f64 = 0.999;
/// Per-row flip-gap-sum bound. DISCLOSED: only ~1.4x the worst observed
/// row rate (0.00143 nats/row, bench 1385) — it bounds accumulating
/// divergence, it is not a wide band.
pub const GATE_GAP_SUM_PER_ROW_NATS: f64 = 0.002;
/// The relational allowance epsilon. Basis: ~two standard errors of the
/// difference of two proportions at p ~= 0.02, n = 510
/// (2*sqrt(2*p*(1-p)/n) ~= 1.75 pp -> 2 pp, widening with row count).
pub const GATE_RELATIONAL_EPS: f64 = 0.02;
/// A baseline noisier than this cannot bound anything (a very noisy pair
/// would loosen the bar without limit).
pub const GATE_REF_SELF_FLOOR: f64 = 0.97;

/// Content identity of a reference dump (the side-of-pair law).
fn file_blake3(path: &Path) -> anyhow::Result<String> {
    let mut hasher = blake3::Hasher::new();
    std::io::copy(&mut std::fs::File::open(path)?, &mut hasher)?;
    Ok(hasher.finalize().to_hex().to_string())
}

/// A `--gate-baseline` artifact's xcheck section as a baseline. Side-of-pair
/// law: the control's dump must be one of the two measured dumps (by content —
/// paths differ across boxes), else `None`: the baseline belongs to another
/// reference or corpus, or carries no hashes.
fn artifact_baseline(
    prior: &serde_json::Value,
    control_hash: &str,
) -> anyhow::Result<Option<(RefBaseline, serde_json::Value)>> {
    let x = prior
        .get("xcheck")
        .ok_or_else(|| anyhow::anyhow!("no xcheck section (run the xcheck stage)"))?;
    let covers = ["dump_blake3", "dump2_blake3"]
        .iter()
        .any(|k| x[*k].as_str() == Some(control_hash));
    if !covers {
        return Ok(None);
    }
    let missing = |k: &str| anyhow::anyhow!("xcheck.{k} missing");
    let baseline = RefBaseline {
        agree_rate: x["top1_agree_rate"]
            .as_f64()
            .ok_or_else(|| missing("top1_agree_rate"))?,
        max_abs_diff: x["max_abs_diff"]
            .as_f64()
            .ok_or_else(|| missing("max_abs_diff"))?,
        rows: x["rows"].as_u64().ok_or_else(|| missing("rows"))? as usize,
    };
    Ok(Some((baseline, serde_json::json!([x["dump"], x["dump2"]]))))
}

/// The control stage's measured stats, stored for the deferred gate
/// adjudication (the relational bar needs the xcheck baseline, which may
/// run later in the same invocation).
struct ControlStats {
    rows: usize,
    top1_rate: f64,
    mean_cos: f64,
    flip_gap_sum: f64,
    control_dump: String,
}

/// The reference's own two-arithmetic self-agreement, measured by the
/// xcheck stage over two DIFFERENT matmul backends on the same weights,
/// tokens and rows. `max_abs_diff == 0.0` with agreement 1.0 marks a
/// bit-identical (same-arithmetic) pair — refused as a degenerate
/// baseline: it would make any bar look measurable.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RefBaseline {
    pub agree_rate: f64,
    pub max_abs_diff: f64,
    pub rows: usize,
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum ControlVerdict {
    /// top-1 clears the preregistered absolute bar (measurable at this
    /// margin structure) and both secondary axes hold.
    AbsolutePass,
    /// top-1 clears the relational bar `ref_self - eps` and both secondary
    /// axes hold. NOTE (the gate's own limit, disclosed): the activation-
    /// quant latch defect this lane found (q8_0 grid vs ggml's q8_K) PASSES
    /// this gate — flips moved, did not collapse. This is a gross-machinery
    /// fault check at near-tie-dense margin structure, not a correctness
    /// certificate.
    RelationalPass,
    /// No usable baseline (none measured, bit-identical pair, below the
    /// floor, or row count mismatch) and the absolute bar unmet.
    NeedsBaseline,
    /// A bar failed.
    Fail,
}

pub fn gate_verdict(
    top1_rate: f64,
    mean_cos: f64,
    gap_sum_per_row: f64,
    baseline: Option<RefBaseline>,
) -> ControlVerdict {
    // The secondary axes bind every verdict class. (Measured inputs are
    // finite by construction — a mean over rows > 0 — so the positive
    // comparisons are total here.)
    if mean_cos < GATE_COS || gap_sum_per_row > GATE_GAP_SUM_PER_ROW_NATS {
        return ControlVerdict::Fail;
    }
    if top1_rate >= GATE_ABSOLUTE_TOP1 {
        return ControlVerdict::AbsolutePass;
    }
    match baseline {
        Some(b)
            // Bit-identical pair (same arithmetic): not a baseline.
            if !(b.agree_rate >= 1.0 && b.max_abs_diff <= 0.0)
                && b.agree_rate >= GATE_REF_SELF_FLOOR =>
        {
            // A reference that agrees with itself at >= 0.99 makes the
            // absolute bar measurable: it stands, no relational fallback.
            if b.agree_rate < GATE_ABSOLUTE_TOP1
                && top1_rate >= b.agree_rate - GATE_RELATIONAL_EPS
            {
                ControlVerdict::RelationalPass
            } else {
                ControlVerdict::Fail
            }
        }
        _ => ControlVerdict::NeedsBaseline,
    }
}

#[cfg(test)]
mod gate_tests {
    use super::*;

    const B1385_REF_SELF: f64 = 0.9804; // stock Metal vs stock CPU, 10/510 (x_oldstock_vs_newstock.json)

    #[test]
    fn bench_1385_measured_rows_adjudicate() {
        // Our measured rows (bench 1385's table) vs the measured
        // baseline; cos/gap values are the measured worst/observed rows.
        let b = Some(RefBaseline {
            agree_rate: B1385_REF_SELF,
            max_abs_diff: 1e-4,
            rows: 510,
        });
        // OLD latch vs old-dump: 0.9745, cos 0.999935, 0.540/510 per row.
        assert_eq!(
            gate_verdict(0.9745, 0.999935, 0.540 / 510.0, b),
            ControlVerdict::RelationalPass
        );
        // q8_K latch vs the Metal dump: 0.9843, cos 0.9998984, 0.401/510.
        assert_eq!(
            gate_verdict(0.9843, 0.9998984, 0.401 / 510.0, b),
            ControlVerdict::RelationalPass
        );
        // The g10 row (the 1.0 dense file at the plain-CPU posture):
        // 0.9784, cos 1.0, 0.547/510 — corpus luck made the old absolute
        // read 510/510; the contract adjudicates the measured row.
        assert_eq!(
            gate_verdict(0.9784, 1.0, 0.547 / 510.0, b),
            ControlVerdict::RelationalPass
        );
    }

    #[test]
    fn below_the_relational_bar_fails() {
        let b = Some(RefBaseline {
            agree_rate: B1385_REF_SELF,
            max_abs_diff: 1e-4,
            rows: 510,
        });
        assert_eq!(gate_verdict(0.96, 0.9999, 0.001, b), ControlVerdict::Fail);
    }

    #[test]
    fn measurable_baseline_keeps_the_absolute_bar() {
        // ref_self >= 0.99: the absolute bar is measurable, so missing it
        // fails even inside ref_self - eps.
        for agree_rate in [0.99, 0.998, 1.0] {
            let b = Some(RefBaseline {
                agree_rate,
                max_abs_diff: 1e-4,
                rows: 510,
            });
            assert_eq!(gate_verdict(0.985, 0.9999, 0.001, b), ControlVerdict::Fail);
        }
    }

    #[test]
    fn artifact_baseline_requires_the_control_dump_in_the_pair() {
        let mut prior: serde_json::Value = serde_json::from_str(include_str!(
            "../../.benchmarks/i1381_t1/x_oldstock_vs_newstock.json"
        ))
        .unwrap();
        let control = prior["xcheck"]["dump_blake3"].as_str().unwrap().to_owned();
        let (b, _) = artifact_baseline(&prior, &control).unwrap().unwrap();
        assert_eq!(b.rows, 510);
        assert!((b.agree_rate - B1385_REF_SELF).abs() < 1e-4);
        // A control dump outside the pair is refused.
        assert!(artifact_baseline(&prior, "other").unwrap().is_none());
        // So is an artifact that carries no hashes.
        let x = prior["xcheck"].as_object_mut().unwrap();
        x.remove("dump_blake3");
        x.remove("dump2_blake3");
        assert!(artifact_baseline(&prior, &control).unwrap().is_none());
    }

    #[test]
    fn no_baseline_needs_baseline() {
        assert_eq!(
            gate_verdict(0.9745, 0.9999, 0.001, None),
            ControlVerdict::NeedsBaseline
        );
    }

    #[test]
    fn bit_identical_pair_is_refused() {
        let degenerate = Some(RefBaseline {
            agree_rate: 1.0,
            max_abs_diff: 0.0,
            rows: 510,
        });
        assert_eq!(
            gate_verdict(0.9745, 0.9999, 0.001, degenerate),
            ControlVerdict::NeedsBaseline
        );
    }

    #[test]
    fn below_floor_baseline_is_refused() {
        let noisy = Some(RefBaseline {
            agree_rate: 0.96,
            max_abs_diff: 1e-4,
            rows: 510,
        });
        assert_eq!(
            gate_verdict(0.9745, 0.9999, 0.001, noisy),
            ControlVerdict::NeedsBaseline
        );
    }

    #[test]
    fn absolute_path_needs_no_baseline() {
        assert_eq!(
            gate_verdict(0.995, 0.9995, 0.001, None),
            ControlVerdict::AbsolutePass
        );
    }

    #[test]
    fn secondary_axes_bind_every_class() {
        // cos under the axis: even a perfect top-1 fails.
        assert_eq!(
            gate_verdict(0.999, 0.9989, 0.001, None),
            ControlVerdict::Fail
        );
        // gap-sum per row over the bound.
        assert_eq!(
            gate_verdict(0.995, 0.9995, 0.0021, None),
            ControlVerdict::Fail
        );
        // ...and they bind the relational class too (else the relational
        // bar alone would pass a diverging engine).
        let b = Some(RefBaseline {
            agree_rate: B1385_REF_SELF,
            max_abs_diff: 1e-4,
            rows: 510,
        });
        assert_eq!(gate_verdict(0.98, 0.9999, 0.003, b), ControlVerdict::Fail);
    }
}
