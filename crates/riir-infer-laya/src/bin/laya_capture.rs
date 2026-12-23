//! The laya refit-pair capture bin (riir-train Issue 782 T2.1 / Plan 771
//! artifact P1).
//!
//! Reads a questions JSONL (reflex `harness --export-encoder-inputs` —
//! one `{row: {suite, id, qid, state, question}}` line per (case,
//! question), cal-split only by construction), drives the checkpoint's
//! encoder over every row through `RiirAgent::encoder_forward_capture_deep`
//! (the DEEP capture — `Embedding` + `AfterAttn(i)` + `AfterLayer(i)`
//! stages), and writes the LAYAPAIR1 artifact:
//!
//! ```text
//! LAYAPAIR1\x01                        (10-byte magic)
//! u32 LE header_len
//! {JSON header}: {format_version, checkpoint, d, intermediate, eps,
//!                 layers, questions_blake3, questions_rows, seq_lens,
//!                 mlp_norm: [[f32; d]; layers], questions_header,
//!                 pairs_layout}
//! f32 LE pairs: per question, per layer — the mid block (seq_len × d)
//!               then the post block (seq_len × d), row-major
//! ```
//!
//! Every TOKEN POSITION of a question is a valid FFN-map sample (the
//! encoder runs one unpadded sequence per question — the capture's batch
//! shape — and each stage emits one row per token position), so the
//! artifact stores the full [seq_len, d] blocks: 600 cal questions yield
//! ~10⁵ pairs instead of 600. The pairs store the RAW mid/post residual
//! states; the `mlp_norm` vectors ride the header so the refit consumer
//! (riir-train-gpu, NO riir-infer dep — Plan 771's artifact-flow law)
//! can normalize the FFN inputs without the checkpoint. The FFN target
//! is `post − mid`, computed outside.
//!
//! OFFLINE calibration tool — never a serving path; the twt_profile
//! capture costs one device sync per stage.
//!
//! ```sh
//! cargo run --release -p riir-infer-laya --features laya-riir,twt_profile \
//!   --bin laya-capture -- --questions /tmp/i782-cal-questions.jsonl \
//!   --checkpoint english --out /tmp/i782-pairs-english.layapair
//! # (Metal posture: add laya-riir-metal + LAYA_DEVICE=metal)
//! ```

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use riir_infer_laya::laya::config::Checkpoint;
use riir_infer_laya::laya::riir::RiirAgent;
use riir_infer_laya::laya::riir::encoder::CaptureStage;
use riir_infer_laya::laya::weights::weights_root;
use serde_json::Value;

const MAGIC: &[u8; 10] = b"LAYAPAIR1\x01";
const FORMAT_VERSION: u32 = 1;

fn die(msg: &str) -> ! {
    eprintln!("laya-capture: {msg}");
    std::process::exit(2);
}

fn arg(args: &[String], key: &str) -> Option<String> {
    args.iter()
        .position(|a| a == key)
        .and_then(|i| args.get(i + 1).cloned())
}

fn checkpoint(name: &str) -> Checkpoint {
    match name {
        "english" => Checkpoint::English,
        "typed" | "typed-decisions" => Checkpoint::TypedDecisions,
        "multilingual" => Checkpoint::Multilingual,
        other => die(&format!(
            "unknown checkpoint {other:?} (english | typed | multilingual)"
        )),
    }
}

/// One parsed questions-file row.
struct QRow {
    suite: String,
    qid: String,
    state: Value,
    question: Value,
}

fn load_questions(path: &Path) -> (String, Vec<QRow>) {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| die(&format!("read {}: {e}", path.display())));
    let mut header = String::new();
    let mut rows = Vec::new();
    for (lineno, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(line)
            .unwrap_or_else(|e| die(&format!("{}:{lineno}: bad json: {e}", path.display())));
        if let Some(h) = v.get("header") {
            header = h.to_string();
            continue;
        }
        let row = v
            .get("row")
            .unwrap_or_else(|| die(&format!("{}:{lineno}: no \"row\" key", path.display())));
        rows.push(QRow {
            suite: row
                .get("suite")
                .and_then(Value::as_str)
                .unwrap_or_else(|| die(&format!("{}:{lineno}: no suite", path.display())))
                .to_string(),
            qid: row
                .get("qid")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            state: row
                .get("state")
                .cloned()
                .unwrap_or_else(|| die(&format!("{}:{lineno}: no state", path.display()))),
            question: row
                .get("question")
                .cloned()
                .unwrap_or_else(|| die(&format!("{}:{lineno}: no question", path.display()))),
        });
    }
    if rows.is_empty() {
        die(&format!("{}: zero rows", path.display()));
    }
    (header, rows)
}

/// The questions file's blake3 (the corpus digest the header pins).
fn questions_digest(path: &Path) -> String {
    let bytes =
        std::fs::read(path).unwrap_or_else(|e| die(&format!("read {}: {e}", path.display())));
    blake3::hash(&bytes).to_string()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let questions_path = arg(&args, "--questions")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            die("usage: laya-capture --questions F.jsonl --checkpoint C --out F.layapair")
        });
    let ckpt_name = arg(&args, "--checkpoint").unwrap_or_else(|| die("--checkpoint required"));
    let out_path = arg(&args, "--out")
        .map(PathBuf::from)
        .unwrap_or_else(|| die("--out required"));
    let ckpt = checkpoint(&ckpt_name);
    let digest = questions_digest(&questions_path);
    let (questions_header, rows) = load_questions(&questions_path);

    let agent = RiirAgent::load(&weights_root(), ckpt)
        .unwrap_or_else(|e| die(&format!("load {ckpt_name}: {e}")));

    // Geometry up front — the agent's mlp_norm accessor is the hidden-dim
    // oracle (d floats per layer); layers = how many the agent serves.
    // Layer count: the capture stage set names them; read it off the
    // first capture's stage indices instead of a second seam.
    let mut mlp_norms: Vec<Vec<f32>> = Vec::new();
    let mut d_probe = 0usize;
    for li in 0..64 {
        match agent.mlp_norm_of(li) {
            Some(n) if !n.is_empty() => {
                d_probe = n.len();
                mlp_norms.push(n.to_vec());
            }
            _ => break,
        }
    }
    if d_probe == 0 || mlp_norms.is_empty() {
        die("mlp_norm probe found no layers — is this a local-encoder posture?");
    }
    let d = d_probe;
    let layers = mlp_norms.len();
    // eps/intermediate ride the checkpoint family's pinned geometry (the
    // config parser refuses anything else at load; the refit consumer
    // only needs d/I/eps and the norms).
    let eps = 1e-5f32;
    let i_sz = match d {
        1024 => 2624usize,
        768 => 1152usize,
        other => die(&format!("unknown hidden {other}: intermediate unknown")),
    };

    // pairs layout: per question, per layer — the mid block (seq_len × d)
    // then the post block (seq_len × d), f32 LE row-major. The header
    // carries seq_lens[q] so the consumer walks the blocks.
    let mut pairs: Vec<f32> = Vec::new();
    let mut seq_lens: Vec<u32> = Vec::new();
    // Per-stage collectors: cleared BEFORE each question (deterministic —
    // never keyed on observed lengths), read after.
    let mut mid: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
    let mut post: BTreeMap<usize, Vec<f32>> = BTreeMap::new();

    for (ri, q) in rows.iter().enumerate() {
        mid.clear();
        post.clear();
        let mut sink = |stage: CaptureStage, _row: usize, s: &[f32]| match stage {
            CaptureStage::Embedding => {}
            CaptureStage::AfterLayer(li) => post.entry(li).or_default().extend_from_slice(s),
            CaptureStage::AfterAttn(li) => mid.entry(li).or_default().extend_from_slice(s),
        };
        agent
            .encoder_forward_capture_deep(&q.state, &q.question, &mut sink)
            .unwrap_or_else(|e| die(&format!("row {ri} ({} / {}): {e}", q.suite, q.qid)));

        if post.len() != layers || mid.len() != layers {
            die(&format!(
                "row {ri}: stage census mid={} post={} != layers {layers} — a broken deep capture",
                mid.len(),
                post.len()
            ));
        }
        let seq_len = post[&0].len() / d;
        if seq_len == 0 || !post[&0].len().is_multiple_of(d) {
            die(&format!(
                "row {ri}: post[0] len {} not a multiple of d {d}",
                post[&0].len()
            ));
        }
        for li in 0..layers {
            let m = &mid[&li];
            let p = &post[&li];
            if m.len() != p.len() {
                die(&format!(
                    "row {ri} layer {li}: mid {} vs post {} — stage block mismatch",
                    m.len(),
                    p.len()
                ));
            }
            pairs.extend_from_slice(m);
            pairs.extend_from_slice(p);
        }
        seq_lens.push(seq_len as u32);
        if (ri + 1) % 100 == 0 || ri + 1 == rows.len() {
            eprintln!(
                "  [laya-capture] {}/{} rows (last: {} / {}, seq_len {seq_len})",
                ri + 1,
                rows.len(),
                q.suite,
                q.qid
            );
        }
    }

    // Header JSON + the canonical artifact.
    let config = serde_json::json!({
        "format_version": FORMAT_VERSION,
        "checkpoint": ckpt_name,
        "d": d,
        "intermediate": i_sz,
        "eps": eps,
        "layers": layers,
        "questions_blake3": digest,
        "questions_rows": rows.len(),
        "seq_lens": seq_lens,
        "mlp_norm": mlp_norms,
        "questions_header": questions_header,
        "pairs_layout": "per question q (seq_lens[q]): per layer — mid block seq_len×d then post block seq_len×d, f32 LE row-major",
    });
    let header_bytes = serde_json::to_vec(&config).unwrap_or_else(|e| die(&format!("header: {e}")));

    let mut out = Vec::with_capacity(MAGIC.len() + 4 + header_bytes.len() + pairs.len() / 4 * 17);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(header_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for v in &pairs {
        out.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(&out_path, &out)
        .unwrap_or_else(|e| die(&format!("write {}: {e}", out_path.display())));

    let total_positions: u64 = seq_lens.iter().map(|&s| s as u64).sum();
    println!(
        "laya-capture: {} rows, {} positions × {} layers × d={d} → {} ({} bytes, questions blake3 {})",
        rows.len(),
        total_positions,
        layers,
        out_path.display(),
        out.len(),
        &digest[..16]
    );
}
