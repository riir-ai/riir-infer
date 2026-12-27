//! Issue 1243 T1 remainder — the DENSE-lane golden-NLL census instrument.
//!
//! Wires the existing quant-resident dense Metal lane
//! ([`riir_infer_gpu::qwen38_dense_cubecl::Qwen38WgpuForward`]) into the
//! existing f64 golden oracle ([`riir_infer_core::golden_nll`]) so a
//! dense-quantized qwen35-arch checkpoint (e.g. the QDA-Q4/Q6 released
//! GGUFs) gets the same tail-faithful pooled reading the ternary
//! `si_zero_shot_ppl --golden-nll` lane produces — the lossy-surface
//! law's instrument for the dense family (per-family conditional
//! retention decides adoption; an aggregate never does).
//!
//! **Posture.** Teacher-forced over a corpus: the scored position's
//! target is the corpus's own next token. Default stride = the session
//! chunk (score at every chunk boundary through the fast chunked
//! prefill — logits are read once per chunk by the lane); `--stride 1`
//! decodes per token for per-position scoring. Both postures are
//! deterministic (greedy lane, no RNG; the readings' digest pins the
//! run).
//!
//! **Instrument-grade only** — never a serving path; the forward is
//! untouched, the logits are read.
//!
//! Pairing: run once per checkpoint with `--save`, diff the two JSONs
//! at the record level (pooled Δ-NLL + per-position flips) — the bin
//! stays single-checkpoint (the cell, not the diff, is this bin's job).
//!
//! Whole-file cfg keeps non-feature builds an empty binary; the Cargo
//! [[bin]] required-features row is the reader protection (the P43 law).

#![cfg(feature = "i1243_dense_golden")]

use std::path::PathBuf;

use riir_infer_core::corpus_text::load_corpus_text;
use riir_infer_core::golden_nll::GoldenNllScratch;
use riir_infer_core::tokenizer::BpeTokenizer;
use riir_infer_gpu::qwen38_dense_cubecl::Qwen38WgpuForward;

const DEFAULT_GGUF: &str = "/Users/katopz/uzu27b/models/qwen3.8-27b-Q4_K_M.gguf";
const DEFAULT_CTX: usize = 8192;
const DEFAULT_CHUNK: usize = 512;
const DEFAULT_MAX_POSITIONS: usize = 8192;

struct Args {
    gguf: String,
    corpus: String,
    label: String,
    ctx_len: usize,
    chunk: usize,
    stride: usize,
    max_positions: usize,
    /// Issue 1300: ignore any existing cursor and start the read over.
    fresh: bool,
    /// Issue 1300: the per-position checkpoint cadence (a cursor flush +
    /// a progress line every N scored positions; 0 disables).
    checkpoint_every: usize,
    save: Option<PathBuf>,
    /// Issue 1243 T5-p1 bar 4 — the per-family scale-spread census over
    /// the REAL checkpoint: weights-only read (no session, no forward, no
    /// corpus), ranked by p95/median of per-super-block max |w| over the
    /// family's Q6_K tensors. The round-1 candidate ranking; the top-3
    /// names land in the issue BEFORE the first clip booking.
    scale_report: bool,
}

fn parse_args() -> Args {
    let mut a = Args {
        gguf: DEFAULT_GGUF.to_string(),
        corpus: String::new(),
        label: String::new(),
        ctx_len: DEFAULT_CTX,
        chunk: DEFAULT_CHUNK,
        stride: DEFAULT_CHUNK,
        max_positions: DEFAULT_MAX_POSITIONS,
        fresh: false,
        checkpoint_every: 64,
        save: None,
        scale_report: false,
    };
    let argv: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < argv.len() {
        let flag = argv[i].clone();
        i += 1;
        let mut next = || {
            let v = argv
                .get(i)
                .map(|s| s.to_string())
                .expect("missing value after flag");
            i += 1;
            v
        };
        match flag.as_str() {
            "--gguf" => a.gguf = next(),
            "--corpus" => a.corpus = next(),
            "--label" => a.label = next(),
            "--ctx-len" => a.ctx_len = next().parse().expect("--ctx-len usize"),
            "--chunk" => a.chunk = next().parse().expect("--chunk usize"),
            "--stride" => a.stride = next().parse().expect("--stride usize"),
            "--max-positions" => a.max_positions = next().parse().expect("--max-positions usize"),
            "--fresh" => a.fresh = true,
            "--checkpoint-every" => {
                a.checkpoint_every = next().parse().expect("--checkpoint-every usize")
            }
            "--scale-report" => a.scale_report = true,
            "--save" => a.save = Some(PathBuf::from(next())),
            other => panic!("unknown flag {other}"),
        }
    }
    assert!(
        !a.corpus.is_empty() || a.scale_report,
        "--corpus is required (unless --scale-report)"
    );
    if a.label.is_empty() {
        a.label = PathBuf::from(&a.gguf)
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| a.gguf.clone());
    }
    a
}

// The scored reading at one teacher-forced position.
// `argmax` rides the row (Issue 1186 T3-prep (c)): paired runs — one
// unarmed, one CQ3-armed — diff their argmax ids into the retention
// gate's flip census (overall + per-family via the family mask), and
// their pooled golden NLLs into Δ-NLL. The bin stays single-checkpoint;
// the paired diff is the cell, not this bin.
#[derive(Clone)]
struct Row {
    pos: usize,
    nll: f64,
    inc_nll: f64,
    top2_margin: f64,
    argmax: u32,
}

// The save row's header fields (Issue 1323: grouped so the constructor
// stays a 3-arg fn the parse peg can drive directly).
struct SaveRowMeta<'a> {
    label: &'a str,
    gguf: &'a str,
    corpus: &'a str,
    cq3_env: &'a str,
    cq3_families_env: &'a str,
    /// Issue 1243 T5-p1 — the clip arming rides the artifact's provenance
    /// (the engagement-proof class): an unarmed run emits "".
    scale_clip_env: &'a str,
    stride: usize,
    chunk: usize,
    scored: usize,
    digest: u64,
}

// The save-row construction, extracted from main (i1323, pure code
// motion — emitted bytes unchanged) so the 1319 parse peg below drives
// THIS code: a frozen mirror of the literals cannot see bin-side drift,
// and the transposition class shipped exactly because nothing executed
// the emission. Any future literal regression reds the peg.
fn push_save_row(out: &mut String, meta: &SaveRowMeta<'_>, rows: &[Row]) {
    out.push_str("{\"label\":\"");
    out.push_str(meta.label);
    out.push_str("\",\"gguf\":\"");
    out.push_str(meta.gguf);
    out.push_str("\",\"corpus\":\"");
    out.push_str(meta.corpus);
    // Issue 1186 T3-prep (c) — the retention run's provenance rides the
    // saved JSON: the CQ3 arming (if any) and the family mask (if any)
    // are named beside the readings, so a paired diff can verify BOTH
    // runs' postures came from the same build + corpus. The corpus value
    // closes BEFORE the delimiter and the families tail quote is the
    // next fragment's own `","stride"` opener (the 1319 fix).
    out.push_str(&format!(
        "\",\"cq3_artifact\":\"{}\",\"cq3_families\":\"{}",
        meta.cq3_env, meta.cq3_families_env
    ));
    let digest = meta.digest;
    // The leading `"` closes the cq3_families VALUE (the 1319 quote
    // handoff — the previous fragment ends with the families value still
    // open); without it the families value swallows the comma and the
    // parse reds at the next key.
    out.push_str(&format!(
        "\",\"stride\":{},\"chunk\":{},\"scored\":{},\"digest\":\"{digest:016x}\",\"scale_clip\":\"{}\",\"\
         argmax_ids_saved\":true,\"rows\":[",
        meta.stride, meta.chunk, meta.scored, meta.scale_clip_env
    ));
    for (i, r) in rows.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"pos\":{},\"nll\":{:.17e},\"inc\":{:.17e},\"margin\":{:.17e},\"argmax\":{}}}",
            r.pos, r.nll, r.inc_nll, r.top2_margin, r.argmax
        ));
    }
    out.push_str("]}\n");
}

fn main() {
    let args = parse_args();
    if args.scale_report {
        scale_report_main(&args);
        return;
    }
    println!(
        "[i1243] dense golden census: gguf={} label={} corpus={} ctx={} chunk={} stride={} max_pos={}",
        args.gguf,
        args.label,
        args.corpus,
        args.ctx_len,
        args.chunk,
        args.stride,
        args.max_positions
    );

    let gg = riir_infer_core::gguf_loader::GgufFile::open(PathBuf::from(&args.gguf).as_path())
        .unwrap_or_else(|e| panic!("[i1243] gguf open: {e}"));
    let tok = BpeTokenizer::from_gguf(&gg).unwrap_or_else(|e| panic!("[i1243] tokenizer: {e}"));
    let vocab = tok.vocab_size();
    let text = load_corpus_text(PathBuf::from(&args.corpus).as_path())
        .unwrap_or_else(|e| panic!("[i1243] corpus: {e}"));
    let ids: Vec<u32> = tok.encode(&text).into_iter().map(|t| t as u32).collect();
    println!(
        "[i1243] corpus {} bytes -> {} tokens (vocab {vocab})",
        text.len(),
        ids.len()
    );
    assert!(ids.len() > 1, "corpus tokenizes to < 2 tokens");

    // Band thresholds — the same cliff coordinates the si-lane discloses
    // (the fp32 cliff where an fp32 consumer reads false zeros; the f64
    // cliff where even a max-subtract LSE absorbs the tail).
    use katgpt_core::softmax_fix::{FloatFormat, precision_cliff};
    let fp32_cliff = precision_cliff(FloatFormat::Fp32);
    let f64_cliff = precision_cliff(FloatFormat::Fp64);

    let mut session = Qwen38WgpuForward::new(
        PathBuf::from(&args.gguf).as_path(),
        args.ctx_len,
        args.chunk,
    )
    .unwrap_or_else(|e| panic!("[i1243] session: {e}"));

    let mut scratch = GoldenNllScratch::with_vocab(vocab);

    // Issue 1300: the durable cursor — [magic u64][t u64][n u64][rows:
    // (pos u64, nll f64 bits, inc_nll f64 bits, top2_margin f64 bits,
    // argmax u32) each] all little-endian. The fold/digest state is NOT
    // stored: on resume both recompute from the rows in the same
    // sequential order, bit-identical to an uninterrupted run.
    const CURSOR_MAGIC: u64 = 0x49_31_32_34_33_43_55_52; // "I1243CUR"
    const ROW_BYTES: usize = 8 + 8 + 8 + 8 + 4;

    fn row_encode(r: &Row, out: &mut Vec<u8>) {
        out.extend_from_slice(&(r.pos as u64).to_le_bytes());
        out.extend_from_slice(&r.nll.to_bits().to_le_bytes());
        out.extend_from_slice(&r.inc_nll.to_bits().to_le_bytes());
        out.extend_from_slice(&r.top2_margin.to_bits().to_le_bytes());
        out.extend_from_slice(&r.argmax.to_le_bytes());
    }

    fn row_decode(b: &[u8]) -> Row {
        Row {
            pos: u64::from_le_bytes(b[0..8].try_into().unwrap()) as usize,
            nll: f64::from_bits(u64::from_le_bytes(b[8..16].try_into().unwrap())),
            inc_nll: f64::from_bits(u64::from_le_bytes(b[16..24].try_into().unwrap())),
            top2_margin: f64::from_bits(u64::from_le_bytes(b[24..32].try_into().unwrap())),
            argmax: u32::from_le_bytes(b[32..36].try_into().unwrap()),
        }
    }

    fn cursor_path(save: &Option<PathBuf>) -> Option<PathBuf> {
        save.as_ref().map(|p| {
            let mut c = p.as_os_str().to_owned();
            c.push(".cursor");
            PathBuf::from(c)
        })
    }

    fn write_cursor(path: &std::path::Path, t: usize, rows: &[Row], started: std::time::Instant) {
        let mut buf = Vec::with_capacity(24 + rows.len() * ROW_BYTES);
        buf.extend_from_slice(&CURSOR_MAGIC.to_le_bytes());
        buf.extend_from_slice(&(t as u64).to_le_bytes());
        buf.extend_from_slice(&(rows.len() as u64).to_le_bytes());
        for r in rows {
            row_encode(r, &mut buf);
        }
        let tmp = path.with_extension("cursor.tmp");
        if std::fs::write(&tmp, &buf).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
        let elapsed = started.elapsed().as_secs_f64();
        let rate = if t > 1 {
            elapsed / (t as f64 - 1.0)
        } else {
            0.0
        };
        eprintln!(
            "[i1243] checkpoint: t={t} scored={} elapsed={elapsed:.1}s ({rate:.3}s/pos) -> {}",
            rows.len(),
            path.display()
        );
    }

    let mut rows: Vec<Row> = Vec::new();
    let mut scored = 0usize;

    if args.stride > 1 {
        // Issue 1245: the dense lane's chunked-prefill tail-logits
        // materialization is GARBAGE on every posture/chunk size (filed
        // with the reproduction) — the chunk posture reads it and would
        // silently quote garbage readings. Refuse loud until the fix
        // lands; the census runs the decode posture (--stride 1).
        panic!(
            "[i1243] the chunk posture is refused: the dense lane's prefill tail-logits \
             read is garbage (riir-infer issue 1245) — run --stride 1 (decode path, sane)"
        );
    }

    if args.stride == 0 {
        panic!("[i1243] --stride 0 is invalid");
    }

    {
        // Decode posture (stride 1): per-token, per-position scoring —
        // the posture the i1245 control proved sane.
        let cursor = cursor_path(&args.save);
        let mut resume_t = 0usize;
        if let (Some(cpath), false) = (&cursor, args.fresh)
            && cpath.is_file()
        {
            match std::fs::read(cpath) {
                Ok(buf)
                    if buf.len() >= 24
                        && u64::from_le_bytes(buf[0..8].try_into().unwrap()) == CURSOR_MAGIC =>
                {
                    let ct = u64::from_le_bytes(buf[8..16].try_into().unwrap()) as usize;
                    let n = u64::from_le_bytes(buf[16..24].try_into().unwrap()) as usize;
                    let need = 24 + n * ROW_BYTES;
                    if buf.len() == need {
                        rows = (0..n)
                            .map(|i| row_decode(&buf[24 + i * ROW_BYTES..24 + (i + 1) * ROW_BYTES]))
                            .collect();
                        resume_t = ct;
                        scored = rows.len();
                        eprintln!(
                            "[i1243] RESUMED from cursor {}: t={ct} rows={} (the folds + digest recompute from the rows, bit-identical to an uninterrupted run)",
                            cpath.display(),
                            rows.len()
                        );
                    } else {
                        eprintln!(
                            "[i1243] cursor {} has the wrong size ({}B, expected {need}B) - starting fresh",
                            cpath.display(),
                            buf.len()
                        );
                    }
                }
                Ok(_) => eprintln!(
                    "[i1243] cursor {} has a bad magic - starting fresh",
                    cpath.display()
                ),
                Err(e) => eprintln!(
                    "[i1243] cursor {} unreadable ({e}) - starting fresh",
                    cpath.display()
                ),
            }
        }
        session
            .ingest(&ids[..1], 0)
            .unwrap_or_else(|e| panic!("[i1243] seed: {e}"));
        let decode_limit = ids
            .len()
            .min(args.max_positions + 1)
            .min(args.ctx_len.saturating_sub(1));
        let started = std::time::Instant::now();
        // Issue 1300: the readback PIPELINE - dispatch step t+1's kernels
        // before reading step t's logits (the forward for t+1 depends only
        // on the token ids, never on t's read logits; the NLL/argmax are
        // side-readings). Depth-2 via the two logits buffers (the decode
        // tail writes `self.logits` or `self.logits_b`, alternating; the
        // read of step t targets the buffer t wrote, which step t+2 would
        // only overwrite AFTER the read happened). The kernel sequence is
        // identical to the immediate form - only the readback timing moves
        // (the digests are bit-identical; the fixture receipts in 1300).
        let mut pending_from_b: Option<bool> = None;
        let mut pending_t: Option<usize> = None;
        let mut pending_token: Option<u32> = None;
        for t in 1..decode_limit {
            let into_b = (t - 1).is_multiple_of(2);
            if t <= resume_t {
                session
                    .forward_token_capture_deferred(ids[t - 1], t - 1, into_b)
                    .unwrap_or_else(|e| panic!("[i1243] resume-replay @{t}: {e}"));
                continue;
            }
            // Read the pending step (whose buffer step t just declined to
            // touch - t wrote the OTHER buffer) BEFORE dispatching t.
            if let (Some(pt), Some(pb), _tok) = (pending_t, pending_from_b, pending_token) {
                let (argmax, logits) = session
                    .read_deferred_capture(pb)
                    .unwrap_or_else(|e| panic!("[i1243] deferred read @{pt}: {e}"));
                let target = ids[pt] as usize;
                let g = scratch.read_target(&logits, target);
                let mut max_l = f32::NEG_INFINITY;
                for &l in &logits {
                    max_l = max_l.max(l);
                }
                let mut sum = 0.0f64;
                for &l in &logits {
                    sum += (f64::from(l) - f64::from(max_l)).exp();
                }
                let inc_nll = f64::from(max_l) + sum.ln() - f64::from(logits[target]);
                rows.push(Row {
                    pos: pt - 1,
                    nll: g.nll,
                    inc_nll,
                    top2_margin: g.top2_margin,
                    argmax,
                });
                scored += 1;
                if let Some(cpath) = &cursor
                    && args.checkpoint_every > 0
                    && scored.is_multiple_of(args.checkpoint_every)
                {
                    write_cursor(cpath, pt, &rows, started);
                }
            }
            session
                .forward_token_capture_deferred(ids[t - 1], t - 1, into_b)
                .unwrap_or_else(|e| panic!("[i1243] decode @{t}: {e}"));
            pending_from_b = Some(into_b);
            pending_t = Some(t);
            pending_token = Some(ids[t - 1]);
            let _ = pending_token;
        }
        // Drain: the last dispatched step's readback.
        if let (Some(pt), Some(pb)) = (pending_t, pending_from_b) {
            let (argmax, logits) = session
                .read_deferred_capture(pb)
                .unwrap_or_else(|e| panic!("[i1243] deferred read @{pt}: {e}"));
            let target = ids[pt] as usize;
            let g = scratch.read_target(&logits, target);
            let mut max_l = f32::NEG_INFINITY;
            for &l in &logits {
                max_l = max_l.max(l);
            }
            let mut sum = 0.0f64;
            for &l in &logits {
                sum += (f64::from(l) - f64::from(max_l)).exp();
            }
            let inc_nll = f64::from(max_l) + sum.ln() - f64::from(logits[target]);
            rows.push(Row {
                pos: pt - 1,
                nll: g.nll,
                inc_nll,
                top2_margin: g.top2_margin,
                argmax,
            });
            scored += 1;
        }
        if let Some(cpath) = &cursor {
            // The run completed: the cursor's job is done - remove it so a
            // re-run starts fresh rather than resuming a completed read.
            let _ = std::fs::remove_file(cpath);
        }
    }

    assert!(
        scored > 0,
        "no positions scored (corpus too short for the stride)"
    );

    // The census table — pooled golden reading + the confidence-band
    // split at the fp32/f64 cliffs (the shapes the si-lane prints, so
    // dense-vs-ternary records stay comparable) + the digest identity.
    let mut golden_sum = 0.0f64;
    let mut inc_sum = 0.0f64;
    let mut margin_sum = 0.0f64;
    let mut confident = 0usize;
    let mut golden_confident_sum = 0.0f64;
    let mut deep = 0usize;
    let mut golden_deep_sum = 0.0f64;
    let mut disagrees = 0usize;
    let mut max_abs_delta = 0.0f64;
    for r in &rows {
        golden_sum += r.nll;
        inc_sum += r.inc_nll;
        margin_sum += r.top2_margin;
        if r.top2_margin >= fp32_cliff {
            confident += 1;
            golden_confident_sum += r.nll;
        }
        if r.top2_margin >= f64_cliff {
            deep += 1;
            golden_deep_sum += r.nll;
        }
        let d = (r.nll - r.inc_nll).abs();
        if d > 0.0 {
            disagrees += 1;
        }
        if d > max_abs_delta {
            max_abs_delta = d;
        }
    }
    let n = rows.len() as f64;
    // The digest identity: an FNV-1a fold over the f64 bit patterns of
    // the per-position golden NLLs (std-only; the corpus path + position
    // count + pooled value carry the rest of the identity).
    let mut digest: u64 = 0xcbf2_9ce4_8422_2325;
    for r in &rows {
        for b in r.nll.to_bits().to_le_bytes() {
            digest ^= b as u64;
            digest = digest.wrapping_mul(0x1000_001b_0000_0001);
        }
    }
    println!(
        "[i1243] pooled golden NLL/pos {:.12} (incumbent form {:.12}, Δ oracle-vs-incumbent {:.3e})",
        golden_sum / n,
        inc_sum / n,
        (golden_sum - inc_sum) / n
    );
    println!(
        "[i1243] mean top-2 margin {:.4} nats | confident(≥fp32 cliff {fp32_cliff:.2}) {confident}/{} sum {:.6} | deep(≥f64 cliff {f64_cliff:.2}) {deep}/{deep_total} sum {golden_deep_sum:.6}",
        margin_sum / n,
        rows.len(),
        golden_confident_sum,
        deep_total = rows.len(),
    );
    println!(
        "[i1243] oracle-vs-incumbent disagreement census: {disagrees}/{} positions differ, max|Δ| {:.3e}",
        rows.len(),
        max_abs_delta
    );
    println!(
        "[i1243] digest nll_fold={digest:016x} scored={scored} corpus_bytes={} label={}",
        text.len(),
        args.label
    );

    if let Some(save) = &args.save {
        let cq3_env = std::env::var("RIIR_QWEN38_CQ3").unwrap_or_default();
        let cq3_families_env = std::env::var("RIIR_QWEN38_CQ3_FAMILIES").unwrap_or_default();
        let scale_clip_env = std::env::var("RIIR_QWEN38_SCALE_CLIP").unwrap_or_default();
        let meta = SaveRowMeta {
            label: &args.label,
            gguf: &args.gguf,
            corpus: &args.corpus,
            cq3_env: &cq3_env,
            cq3_families_env: &cq3_families_env,
            scale_clip_env: &scale_clip_env,
            stride: args.stride,
            chunk: args.chunk,
            scored,
            digest,
        };
        let mut out = String::new();
        push_save_row(&mut out, &meta, &rows);
        std::fs::write(save, out)
            .unwrap_or_else(|e| panic!("[i1243] save {}: {e}", save.display()));
        println!(
            "[i1243] readings saved to {} (argmax ids per position — the paired flip census reads them)",
            save.display()
        );
    }
}
// ── Issue 1243 T5-p1 bar 4 — the per-family scale-spread census ────

/// The preregistration's round-1 candidate set, in the family_census
/// slugs (the prereg's tensor-vocabulary names translate 1:1:
/// attn_qkv→gdn_qkv, ssm_out→gdn_out, attn_output→attn_out).
const T5_CANDIDATE_SLUGS: [&str; 11] = [
    "token_embd",
    "attn_gate",
    "gdn_qkv",
    "gdn_out",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_out",
];

/// Nearest-rank percentile: `idx = ceil(p·n) − 1` — always INSIDE the
/// sample (the percentile-index law: a `(p·n) as usize` index lands on
/// the MAX for small n). Returns (index, value, tail support `n − idx`).
fn nearest_rank(sorted: &[f32], p: f64) -> (f32, usize) {
    let n = sorted.len();
    assert!(n > 0, "nearest_rank on an empty sample");
    let idx = ((p * n as f64).ceil() as usize)
        .saturating_sub(1)
        .min(n - 1);
    (sorted[idx], n - idx)
}

/// The weights-only scale census (no session, no forward, no corpus):
/// walk the checkpoint's tensors, classify each into its family, and for
/// every candidate-family Q6_K tensor collect the per-super-block max
/// |w| distribution. Families rank by p95/median spread over the POOLED
/// blocks; families with < 8 Q6_K tensors stay in the table marked
/// ineligible (the prereg's candidate rule).
fn scale_report_main(args: &Args) {
    println!(
        "[i1243] scale-spread report (weights-only): gguf={}",
        args.gguf
    );
    let gg = riir_infer_core::gguf_loader::GgufFile::open(PathBuf::from(&args.gguf).as_path())
        .unwrap_or_else(|e| panic!("[i1243] gguf open: {e}"));

    // Per-candidate-family accumulators, in the prereg's set order.
    let mut maxima: Vec<Vec<f32>> = vec![Vec::new(); T5_CANDIDATE_SLUGS.len()];
    let mut tensors: Vec<usize> = vec![0; T5_CANDIDATE_SLUGS.len()];
    let mut classified_out = 0usize;

    for info in &gg.tensor_infos {
        let Some(classified) = riir_infer_core::family_census::classify(&info.name) else {
            classified_out += 1;
            continue;
        };
        let slug = classified.family.slug();
        let Some(slot) = T5_CANDIDATE_SLUGS.iter().position(|s| *s == slug) else {
            continue;
        };
        if info.ggml_type != riir_infer_core::gguf_loader::GgmlType::Q6_K {
            // Non-Q6_K storage in a candidate family: disclosed, never
            // folded into the ranking (round 1 clips Q6_K only).
            eprintln!(
                "[i1243] {}: {} is {:?} — kept native, not ranked (round 1 is Q6_K-only)",
                slug, info.name, info.ggml_type
            );
            continue;
        }
        tensors[slot] += 1;
        let blocks = gg
            .q6k_tensor_blocks(&info.name)
            .unwrap_or_else(|e| panic!("[i1243] {}: {e}", info.name));
        let mut vals = [0.0_f32; riir_infer_core::quant::q6k::QK_K];
        for b in blocks {
            riir_infer_core::quant::q6k::dequantize_row_q6_k(std::slice::from_ref(b), &mut vals);
            let mut m = 0.0_f32;
            for &v in &vals {
                let a = v.abs();
                if a > m {
                    m = a;
                }
            }
            maxima[slot].push(m);
        }
    }

    // Rank: eligible = ≥ 8 Q6_K tensors (the prereg's candidate rule);
    // order by p95/median spread desc, ties by p95 desc, then slug.
    let mut ranked: Vec<(String, usize, usize, f32, f32, f64, bool)> = Vec::new();
    for (slot, slug) in T5_CANDIDATE_SLUGS.iter().enumerate() {
        let n = maxima[slot].len();
        if n == 0 {
            println!(
                "[i1243] {slug:<11} tensors={:<3} NO Q6_K TENSORS (not ranked)",
                tensors[slot]
            );
            continue;
        }
        maxima[slot].sort_by(|a, b| a.total_cmp(b));
        let (p50, tail50) = nearest_rank(&maxima[slot], 0.5);
        let (p95, tail95) = nearest_rank(&maxima[slot], 0.95);
        let spread = if p50 > 0.0 {
            f64::from(p95 / p50)
        } else {
            f64::INFINITY
        };
        let eligible = tensors[slot] >= 8;
        let t = tensors[slot];
        println!(
            "[i1243] {slug:<11} tensors={t:<3} blocks={n:<10} p50={p50:.6} (tail {tail50}) p95={p95:.6} (tail {tail95}) spread={spread:.4} eligible={eligible}",
        );
        ranked.push((
            slug.to_string(),
            tensors[slot],
            n,
            p50,
            p95,
            spread,
            eligible,
        ));
    }
    println!("[i1243] unclassified tensor names (outside every family grammar): {classified_out}");

    ranked.sort_by(|a, b| {
        b.5.total_cmp(&a.5)
            .then(b.4.total_cmp(&a.4))
            .then(a.0.cmp(&b.0))
    });
    let eligible: Vec<_> = ranked.iter().filter(|r| r.6).collect();
    println!("[i1243] ranked (spread desc; eligible = ≥ 8 Q6_K tensors):");
    for (i, r) in ranked.iter().enumerate() {
        println!(
            "[i1243]   #{} {}{} tensors={} blocks={} p50={:.6} p95={:.6} spread={:.4}",
            i + 1,
            r.0,
            if r.6 { "" } else { " (ineligible)" },
            r.1,
            r.2,
            r.3,
            r.4,
            r.5
        );
    }
    let top3: Vec<String> = eligible.iter().take(3).map(|r| r.0.clone()).collect();
    if top3.len() < 3 {
        panic!(
            "[i1243] only {} eligible families — the prereg expects ≥ 3 (≥ 8 Q6_K tensors each)",
            top3.len()
        );
    }
    println!(
        "[i1243] T5 round-1 candidate ranking (p95/median of per-super-block max |w|, \
         Q6_K tensors only): top-3 = {}",
        top3.join(",")
    );
}

// The 1319 parse peg — drives the bin's REAL construction (push_save_row
// above), not a frozen mirror of the literals (i1323, the prior holder's
// hardening note): a mirror cannot see bin-side drift, and the 1319
// transposition class shipped exactly because nothing executed the
// emission. A future literal regression now reds at the exact-bytes peg
// AND at the parse; a malformed emission reds at the parse.
//
// Postures: empty-env (the real artifacts' posture — the 1319
// byte-identity evidence posture, preverify2 PASS) parses with every
// key/value surviving; a non-empty cq3/families posture pins
// value-survival at both ends (the transposition class eats adjacent
// values); the rows-array shape is pinned with one row and with an
// empty list.
#[test]
fn save_row_emission_parses_and_keys_survive() {
    let (stride, chunk, scored): (u64, u64, u64) = (1, 512, 2048);
    let row = Row {
        pos: 0,
        nll: 1.0,
        inc_nll: 1.0,
        top2_margin: 0.1,
        argmax: 5,
    };

    // Empty-env posture = the real artifacts' posture.
    let mut out = String::new();
    push_save_row(
        &mut out,
        &SaveRowMeta {
            label: "lab",
            gguf: "/m.gguf",
            corpus: "/c.txt",
            cq3_env: "",
            cq3_families_env: "",
            scale_clip_env: "",
            stride: stride as usize,
            chunk: chunk as usize,
            scored: scored as usize,
            digest: 0xDEAD_BEEF_1234_5678u64,
        },
        std::slice::from_ref(&row),
    );
    let v: serde_json::Value =
        serde_json::from_str(&out).expect("save row must parse (the 1319 transposition class)");
    assert_eq!(v["label"], "lab");
    assert_eq!(v["gguf"], "/m.gguf");
    assert_eq!(v["corpus"], "/c.txt");
    assert_eq!(v["cq3_artifact"], "");
    assert_eq!(v["cq3_families"], "");
    assert_eq!(v["scale_clip"], "");
    assert_eq!(v["stride"].as_u64(), Some(stride));
    assert_eq!(v["chunk"].as_u64(), Some(chunk));
    assert_eq!(v["scored"].as_u64(), Some(scored));
    let digest_hex = format!("{:016x}", 0xDEAD_BEEF_1234_5678u64);
    assert_eq!(v["digest"].as_str(), Some(digest_hex.as_str()));
    assert_eq!(v["argmax_ids_saved"], serde_json::Value::Bool(true));
    assert_eq!(v["rows"][0]["pos"], 0);
    assert_eq!(v["rows"][0]["argmax"], 5);
    // Exact-bytes peg on the known-good header: ANY byte change in the
    // emission reds here, even a well-formed one.
    assert!(
        out.starts_with(concat!(
            "{\"label\":\"lab\",\"gguf\":\"/m.gguf\",\"corpus\":\"/c.txt\",",
            "\"cq3_artifact\":\"\",\"cq3_families\":\"\",\"stride\":1,",
            "\"chunk\":512,\"scored\":2048,\"digest\":\"deadbeef12345678\",",
            "\"scale_clip\":\"\",\"argmax_ids_saved\":true,\"rows\":[{\"pos\":0,"
        )),
        "emission bytes drifted from the landed 1319 fix: {out}"
    );

    // Non-empty posture: values survive the parse (the transposition
    // class eats adjacent values).
    let mut armed = String::new();
    push_save_row(
        &mut armed,
        &SaveRowMeta {
            label: "x",
            gguf: "g",
            corpus: "c",
            cq3_env: "art_v1",
            cq3_families_env: "fam_a,fam_b",
            scale_clip_env: "gdn_qkv=0.9,ffn_down=0.8",
            stride: 2,
            chunk: 64,
            scored: 7,
            digest: 0xAAAA_BBBB_CCCC_DDDD,
        },
        &[],
    );
    let v2: serde_json::Value =
        serde_json::from_str(&armed).expect("non-empty cq3 posture must parse");
    assert_eq!(v2["cq3_artifact"], "art_v1");
    assert_eq!(v2["cq3_families"], "fam_a,fam_b");
    assert_eq!(v2["scale_clip"], "gdn_qkv=0.9,ffn_down=0.8");
    assert_eq!(v2["stride"].as_u64(), Some(2));
    assert!(
        v2["rows"].as_array().is_some_and(|a| a.is_empty()),
        "empty rows must stay an empty array"
    );
}
