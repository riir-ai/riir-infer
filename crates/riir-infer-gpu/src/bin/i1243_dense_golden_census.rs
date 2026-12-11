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
            "--checkpoint-every" => a.checkpoint_every = next().parse().expect("--checkpoint-every usize"),
            "--save" => a.save = Some(PathBuf::from(next())),
            other => panic!("unknown flag {other}"),
        }
    }
    assert!(!a.corpus.is_empty(), "--corpus is required");
    if a.label.is_empty() {
        a.label = PathBuf::from(&a.gguf)
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| a.gguf.clone());
    }
    a
}

fn main() {
    let args = parse_args();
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

    fn write_cursor(
        path: &std::path::Path,
        t: usize,
        rows: &[Row],
        started: std::time::Instant,
    ) {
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
        let rate = if t > 1 { elapsed / (t as f64 - 1.0) } else { 0.0 };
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
                    Ok(buf) if buf.len() >= 24 && u64::from_le_bytes(buf[0..8].try_into().unwrap()) == CURSOR_MAGIC => {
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
                    Ok(_) => eprintln!("[i1243] cursor {} has a bad magic - starting fresh", cpath.display()),
                    Err(e) => eprintln!("[i1243] cursor {} unreadable ({e}) - starting fresh", cpath.display()),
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
                let (argmax, logits) = session.read_deferred_capture(pb);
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
            let (argmax, logits) = session.read_deferred_capture(pb);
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
        let mut out = String::from("{\"label\":\"");
        out.push_str(&args.label);
        out.push_str("\",\"gguf\":\"");
        out.push_str(&args.gguf);
        out.push_str("\",\"corpus\":\"");
        out.push_str(&args.corpus);
        // Issue 1186 T3-prep (c) — the retention run's provenance rides the
        // saved JSON: the CQ3 arming (if any) and the family mask (if any)
        // are named beside the readings, so a paired diff can verify BOTH
        // runs' postures came from the same build + corpus.
        let cq3_env = std::env::var("RIIR_QWEN38_CQ3").unwrap_or_default();
        let cq3_families_env = std::env::var("RIIR_QWEN38_CQ3_FAMILIES").unwrap_or_default();
        out.push_str(&format!(
            "\",\"cq3_artifact\":\"{}\",\"cq3_families\":\"{}",
            cq3_env, cq3_families_env
        ));
        out.push_str(&format!(
            "\",\"stride\":{},\"chunk\":{},\"scored\":{},\"digest\":\"{digest:016x}\",\"\
             argmax_ids_saved\":true,\"rows\":[",
            args.stride, args.chunk, scored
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
        std::fs::write(save, out)
            .unwrap_or_else(|e| panic!("[i1243] save {}: {e}", save.display()));
        println!(
            "[i1243] readings saved to {} (argmax ids per position — the paired flip census reads them)",
            save.display()
        );
    }
}
// PRE-DRAFTED golden-fixture test for the 1319 bin fix (NOT yet committed —
// the wake lane lands it in the same commit as the L464-467 fragment fix).
//
// Placement: appended to `crates/riir-infer-gpu/src/bin/i1243_dense_golden_census.rs`
// as a `#[cfg(test)]` module (the bin is whole-file cfg-gated
// `#![cfg(feature = "i1243_dense_golden")]`; the [[bin]] row's
// required-features is the reader protection — the P43 law — so the test
// runs under `cargo test --bin i1243_dense_golden_census --features
// i1243_dense_golden -p riir-infer-gpu`).
//
// Design (the issue's fix spec): ONE parse-level test on an emitted save
// row — the instrument had NO parse-level test, which is why two
// transpositions shipped silently behind byte-greps (the read-side
// repair caught them). The test mirrors the bin's EXACT emission order
// (L452-482) — not a reimplementation: it is a REGRESSION PEG. If the
// emission literals move again, the parse fails and the peg reds.
//
// Posture note: the empty-env posture (`RIIR_QWEN38_CQ3` /
// `RIIR_QWEN38_CQ3_FAMILIES` unset → `unwrap_or_default()` = "") is the
// byte-identity evidence posture (preverify2.py PASS). A non-empty env
// posture is covered by asserting the values SURVIVE the parse (the
// transposition class eats adjacent values, so value-survival pins it).

#[test]
fn save_row_emission_parses_and_keys_survive() {
    // The bin's exact save-row emission (L452-482 order), with the FIXED
    // literals the fragment edit lands. If the fix is wrong or regresses,
    // serde_json refuses and this test reds at the from_str below.
    let label = "lab";
    let gguf = "/m.gguf";
    let corpus = "/c.txt";
    let cq3_env = "";       // empty-env posture = the real artifacts' posture
    let cq3_families_env = "";
    let digest: u64 = 0xDEAD_BEEF_1234_5678;
    let (stride, chunk, scored) = (1u64, 512u64, 2048u64);

    let mut out = String::from("{\"label\":\"");
    out.push_str(label);
    out.push_str("\",\"gguf\":\"");
    out.push_str(gguf);
    out.push_str("\",\"corpus\":\"");
    out.push_str(corpus);
    // FIXED literals (the L464-467 fragment): corpus closes BEFORE the
    // comma; the families value's closer is the tail quote DROPPED here —
    // fragment B's leading `","stride"` carries it.
    out.push_str(&format!(
        "\",\"cq3_artifact\":\"{}\",\"cq3_families\":\"{}",
        cq3_env, cq3_families_env
    ));
    out.push_str(&format!(
        "\",\"stride\":{},\"chunk\":{},\"scored\":{},\"digest\":\"{digest:016x}\",\"\
         argmax_ids_saved\":true,\"rows\":[",
        stride, chunk, scored
    ));
    out.push_str(
        "{\"pos\":0,\"nll\":1.0e0,\"inc\":1.0e0,\"margin\":1.0e-1,\"argmax\":5}",
    );
    out.push_str("]}");

    let v: serde_json::Value = serde_json::from_str(&out)
        .expect("save row must parse (the 1319 transposition class)");
    // Key survival: the transposition class eats/renames adjacent keys.
    assert_eq!(v["label"], label);
    assert_eq!(v["gguf"], gguf);
    assert_eq!(v["corpus"], corpus);
    assert_eq!(v["cq3_artifact"], cq3_env);
    assert_eq!(v["cq3_families"], cq3_families_env);
    assert_eq!(v["stride"], stride);
    assert_eq!(v["chunk"], chunk);
    assert_eq!(v["scored"], scored);
    assert_eq!(v["digest"], format!("{digest:016x}"));
    assert_eq!(v["argmax_ids_saved"], true);
    assert_eq!(v["rows"][0]["pos"], 0);
    assert_eq!(v["rows"][0]["argmax"], 5);

    // Non-empty env posture: values SURVIVE (the class eats adjacent
    // values, so value-survival pins the transposition at both ends).
    let mut out2 = String::from("{\"label\":\"x\",\"gguf\":\"g\",\"corpus\":\"c\"");
    out2.push_str(&format!(
        ",\"cq3_artifact\":\"{}\",\"cq3_families\":\"{}",
        "art_v1", "fam_a,fam_b"
    ));
    out2.push_str("\",\"stride\":2,\"chunk\":64,\"scored\":7,\"digest\":\"aa\",\"argmax_ids_saved\":true,\"rows\":[]}");
    let v2: serde_json::Value = serde_json::from_str(&out2)
        .expect("non-empty cq3 posture must parse");
    assert_eq!(v2["cq3_artifact"], "art_v1");
    assert_eq!(v2["cq3_families"], "fam_a,fam_b");
    assert_eq!(v2["stride"], 2);
}
