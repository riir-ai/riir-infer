//! i1361 T0 - the depth-hazard cell (Issue 1361; katgpt-rs Research 722,
//! arXiv:2612.04683). Zero-shot loop-count probe on the SERVED bytes:
//! paired per-position NLL at the PINNED loop count (the checkpoint's
//! own `dory.num_loops`) vs one loop BEYOND the trained range, over the
//! same eval slices of a held-out corpus. Report-only, offline,
//! deterministic (sequential f64 folds, ascending index - the Issue-940
//! law; no RNG anywhere: the corpus tokens are the data).
//!
//! Pre-registered reading (the issue's T0): Dory is loop-SAMPLED in
//! post-training, so the expectation is delta-ppl(k+1 vs k) <= +1% (no
//! degradation); delta-ppl >= +5% means the Inkling fixed-L hazard law
//! (+17.3%) generalizes to loop-sampled checkpoints - a surprising
//! corpus finding recorded either way. The convergence prior
//! (Bench 1236: per-loop KL ~ 0 by k = 3-4) predicts the first.
//!
//! # Usage
//!
//! ```text
//! cargo run --release --features dory --example i1361_t0_depth_hazard -- \
//!   --gguf ../riir-train/data/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf \
//!   --corpus ../riir-train/data/corpus/tinystories_heldout_163k.txt \
//!   [--k-pinned 4] [--k-shot 5] [--slice-len 2048] [--max-slices 2] \
//!   [--out .benchmarks/i1361_t0_depth_hazard_cell]
//! ```
//!
//! Defaults follow the capture lane's conventions (slice-len 2048; the
//! first slices of the stream). Output: `rows.json` (paired per-slice
//! summaries + difficulty-quartile strata) + a stdout summary line.
//! Timing rows are context only - the readouts are exact-determinism
//! quantities; run cells obey the quiet-window law.

use std::fs;
use std::path::PathBuf;

use riir_infer_core::dory::mixture_capture::target_logit_and_lse;
use riir_infer_core::dory::{DoryForward, DoryKvCache, load_dory_weights};
use riir_infer_core::gguf_loader::GgufFile;
use riir_infer_core::tokenizer::BpeTokenizer;
use serde::Serialize;

#[derive(Serialize)]
struct SliceRow {
    slice: usize,
    token_offset: usize,
    positions: usize,
    mean_nll_pinned: f64,
    mean_nll_shot: f64,
    mean_delta_nll: f64,
    delta_sd: f64,
    frac_worse: f64,
}

#[derive(Serialize)]
struct Stratum {
    quartile: usize,
    n: usize,
    mean_nll_pinned: f64,
    mean_delta_nll: f64,
}

#[derive(Serialize)]
struct Report {
    gguf: String,
    gguf_bytes: u64,
    corpus: String,
    corpus_bytes_blake3: String,
    stream_len: usize,
    k_pinned: usize,
    k_shot: usize,
    header_num_loops: u64,
    slice_len: usize,
    slices: Vec<SliceRow>,
    strata: Vec<Stratum>,
    mean_nll_pinned: f64,
    mean_nll_shot: f64,
    mean_delta_nll: f64,
    ppl_pinned: f64,
    ppl_shot: f64,
    ppl_ratio_pct: f64,
}

fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    let mut acc = 0.0f64;
    for &x in xs {
        acc += x;
    }
    acc / xs.len() as f64
}

fn main() {
    let mut gguf = PathBuf::from("../riir-train/data/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf");
    let mut corpus = PathBuf::from("../riir-train/data/corpus/tinystories_heldout_163k.txt");
    let mut out = PathBuf::from(".benchmarks/i1361_t0_depth_hazard_cell");
    let mut k_pinned: usize = 4;
    let mut k_shot: usize = 5;
    let mut slice_len = 2048usize;
    let mut max_slices: usize = 2;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--gguf" => gguf = PathBuf::from(args.next().expect("--gguf PATH")),
            "--corpus" => corpus = PathBuf::from(args.next().expect("--corpus FILE")),
            "--out" => out = PathBuf::from(args.next().expect("--out DIR")),
            "--k-pinned" => k_pinned = args.next().expect("--k-pinned N").parse().expect("N"),
            "--k-shot" => k_shot = args.next().expect("--k-shot N").parse().expect("N"),
            "--slice-len" => slice_len = args.next().expect("--slice-len N").parse().expect("N"),
            "--max-slices" => max_slices = args.next().expect("--max-slices N").parse().expect("N"),
            other => panic!(
                "unknown arg {other}; --gguf/--corpus/--out/--k-pinned/--k-shot/--slice-len/--max-slices"
            ),
        }
    }
    assert!(
        k_shot > k_pinned,
        "the cell compares zero-shot k_shot={k_shot} against pinned k_pinned={k_pinned}; k_shot must exceed it"
    );
    let corpus_bytes =
        fs::read(&corpus).unwrap_or_else(|e| panic!("--corpus {}: {e}", corpus.display()));
    let corpus_blake3 = blake3::Hasher::new()
        .update(&corpus_bytes)
        .finalize()
        .to_hex()
        .to_string();
    let gguf_bytes = fs::metadata(&gguf)
        .unwrap_or_else(|e| panic!("--gguf {}: {e}", gguf.display()))
        .len();

    let weights = load_dory_weights(&gguf).expect("load dory weights");
    let header_num_loops = weights.meta.num_loops as u64;
    let gguf_file = GgufFile::open(&gguf).expect("open gguf for vocab");
    let tokenizer = BpeTokenizer::from_gguf(&gguf_file).expect("load bpe tokenizer");
    let text = String::from_utf8_lossy(&corpus_bytes).into_owned();
    let stream: Vec<u32> = tokenizer
        .encode(&text)
        .into_iter()
        .map(|t| t as u32)
        .collect();
    println!(
        "[i1361-t0] corpus {} bytes -> {} tokens (vocab {}); header num_loops {}",
        corpus_bytes.len(),
        stream.len(),
        tokenizer.vocab_size(),
        header_num_loops
    );
    let vocab = tokenizer.vocab_size();
    drop(tokenizer);
    let fwd = DoryForward::new(&weights);

    let total_slices = (stream.len().saturating_sub(1) / slice_len).min(max_slices);
    assert!(total_slices >= 1, "corpus too small for one slice");

    // Per-arm, per-slice, per-position NLL. The paired read: same
    // slices, same token stream, only the loop count differs.
    let mut nll: [Vec<Vec<f64>>; 2] = [Vec::new(), Vec::new()];
    for (arm, &k) in [k_pinned, k_shot].iter().enumerate() {
        let t0 = std::time::Instant::now();
        for si in 0..total_slices {
            let toks = &stream[si * slice_len..si * slice_len + slice_len];
            let mut cache = DoryKvCache::new(&weights, k);
            let logits = fwd.prefill(toks, &mut cache).expect("prefill");
            let mut rows = Vec::with_capacity(toks.len() - 1);
            for p in 0..toks.len() - 1 {
                let target = toks[p + 1];
                assert!((target as usize) < vocab, "token out of vocab");
                let (logit_target, lse) = target_logit_and_lse(&logits[p], target);
                rows.push(-(logit_target as f64 - lse));
            }
            nll[arm].push(rows);
        }
        println!(
            "[i1361-t0] k={k}: {} slice(s) in {:.1}s",
            total_slices,
            t0.elapsed().as_secs_f64()
        );
    }

    let mut slice_rows = Vec::with_capacity(total_slices);
    let mut all_pinned: Vec<f64> = Vec::new();
    let mut all_shot: Vec<f64> = Vec::new();
    for si in 0..total_slices {
        let a = &nll[0][si];
        let b = &nll[1][si];
        let mut deltas = Vec::with_capacity(a.len());
        let mut worse = 0usize;
        for p in 0..a.len() {
            let d = b[p] - a[p];
            if d > 0.0 {
                worse += 1;
            }
            deltas.push(d);
        }
        let mean_delta = mean(&deltas);
        let mut var_acc = 0.0f64;
        for &d in &deltas {
            let c = d - mean_delta;
            var_acc += c * c;
        }
        let sd = (var_acc / deltas.len().max(1) as f64).sqrt();
        all_pinned.extend_from_slice(a);
        all_shot.extend_from_slice(b);
        slice_rows.push(SliceRow {
            slice: si,
            token_offset: si * slice_len,
            positions: a.len(),
            mean_nll_pinned: mean(a),
            mean_nll_shot: mean(b),
            mean_delta_nll: mean_delta,
            delta_sd: sd,
            frac_worse: worse as f64 / deltas.len() as f64,
        });
        let r = &slice_rows[si];
        println!(
            "[i1361-t0] slice {} offset {}: nll {:.4} -> {:.4} (delta {:+.5} sd {:.5}, worse {:.1}%)",
            r.slice,
            r.token_offset,
            r.mean_nll_pinned,
            r.mean_nll_shot,
            r.mean_delta_nll,
            r.delta_sd,
            r.frac_worse * 100.0
        );
    }

    // Difficulty strata (quartiles of the PINNED arm's NLL - the easy
    // band and the hard band read separately, the lossy-surface law).
    let mut order: Vec<usize> = (0..all_pinned.len()).collect();
    order.sort_by(|&x, &y| all_pinned[x].partial_cmp(&all_pinned[y]).unwrap());
    let n = all_pinned.len();
    let mut strata = Vec::with_capacity(4);
    for q in 0..4usize {
        let lo = q * n / 4;
        let hi = if q == 3 { n } else { (q + 1) * n / 4 };
        let mut dp = 0.0f64;
        let mut ds = 0.0f64;
        for &i in &order[lo..hi] {
            dp += all_pinned[i];
            ds += all_shot[i];
        }
        let c = (hi - lo) as f64;
        strata.push(Stratum {
            quartile: q,
            n: hi - lo,
            mean_nll_pinned: dp / c,
            mean_delta_nll: (ds - dp) / c,
        });
    }

    let mean_pinned = mean(&all_pinned);
    let mean_shot = mean(&all_shot);
    let report = Report {
        gguf: gguf.display().to_string(),
        gguf_bytes,
        corpus: corpus.display().to_string(),
        corpus_bytes_blake3: corpus_blake3,
        stream_len: stream.len(),
        k_pinned,
        k_shot,
        header_num_loops,
        slice_len,
        ppl_pinned: mean_pinned.exp(),
        ppl_shot: mean_shot.exp(),
        ppl_ratio_pct: ((mean_shot / mean_pinned) - 1.0) * 100.0,
        mean_nll_pinned: mean_pinned,
        mean_nll_shot: mean_shot,
        mean_delta_nll: mean_shot - mean_pinned,
        slices: slice_rows,
        strata,
    };
    println!(
        "[i1361-t0] SUMMARY k {k_pinned}->{k_shot}: ppl {:.4} -> {:.4} ({:+.3}%), mean dnll {:+.5} nats over {} positions",
        report.ppl_pinned,
        report.ppl_shot,
        report.ppl_ratio_pct,
        report.mean_delta_nll,
        all_pinned.len()
    );
    fs::create_dir_all(&out).expect("create out");
    let path = out.join("rows.json");
    fs::write(&path, serde_json::to_string_pretty(&report).expect("json")).expect("write rows");
    println!("[i1361-t0] DONE -> {}", path.display());
}
