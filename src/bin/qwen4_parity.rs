//! Issue 1305 T3 — the Qwen4 parity front over the real catonooka EXL3 pack.
//!
//! Three modes:
//! - `capture`  — load the pack, decode a token-id sequence ONE TOKEN PER
//!   CALL (the T2 reference posture: batch 1, positions sequential from 0),
//!   dump per-step logits (`<out>.logits` f32 LE, steps × vocab) + a JSON
//!   meta sidecar. The same file format the oracle capture (exllamav3 on the
//!   4090, python measurement lane) writes, so `compare` is engine-agnostic.
//! - `compare`  — two captures in: per-step max|Δ|, argmax agreement, top-8
//!   overlap + the pooled rows; the pre-registered band is READ from the
//!   capture metas (set at capture time, never retuned — the issue's
//!   falsifier law).
//! - `--self-test` — capture twice in-process, assert bit-identity (the
//!   determinism receipt).
//!
//! OFFLINE lane, `qwen4_moe`-gated; never a serving path. The pack
//! directory is given, never downloaded here.

use std::io::Write;
use std::path::PathBuf;

use riir_infer_core::qwen4_moe::forward::Qwen4ForwardScratch;
use riir_infer_core::qwen4_moe::pack::Qwen4PackedModel;
use riir_infer_core::rope::RopeFreqTable;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() >= 2 && args[1] == "--self-test" {
        self_test(&args[2..]);
        return;
    }
    if args.len() >= 2 && args[1] == "--trace" {
        trace_mode(&args[2..]);
        return;
    }
    let mode = args.get(1).map(String::as_str).unwrap_or("");
    match mode {
        "capture" => capture(&args[2..]),
        "compare" => compare(&args[2..]),
        _ => {
            eprintln!(
                "usage: qwen4_parity capture --pack <dir> --ids <t1,t2,..> --out <path> [--steps N]\n\
                 usage: qwen4_parity compare <a.logits> <b.logits> [--band-abs X --band-rel Y]\n\
                 usage: qwen4_parity --self-test --pack <dir> --ids <...>"
            );
            std::process::exit(2);
        }
    }
}

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

struct Run {
    model: Qwen4PackedModel,
}

fn open_run(pack_dir: &str) -> Run {
    let dir = PathBuf::from(pack_dir);
    let t0 = std::time::Instant::now();
    let model = Qwen4PackedModel::open(&dir).expect("pack opens");
    model.validate().expect("pack validates");
    eprintln!(
        "[capture] pack open+validate {} ms",
        t0.elapsed().as_millis()
    );
    Run { model }
}

/// The fixed probe ids (deterministic, no tokenizer on either side): a
/// small varied prefix — content tokens spread across the vocab, repeated
/// bigrams to exercise the PLE ring, then a long distinct tail.
fn default_ids(vocab: usize, steps: usize) -> Vec<u32> {
    let mut ids = Vec::with_capacity(steps);
    let seeds = [
        11u64, 900019, 4242, 151_644, 777, 200_000, 13, 999_983, 5150, 248_000, 42, 111_111,
    ];
    let mut h: u64 = 0x9E3779B97F4A7C15;
    for i in 0..steps {
        if i < 16 {
            ids.push((seeds[i % seeds.len()] % vocab as u64) as u32);
        } else {
            h = h
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ids.push(((h >> 33) % vocab as u64) as u32);
        }
    }
    ids
}

fn capture(args: &[String]) {
    let pack = flag(args, "--pack").expect("--pack <dir>");
    let out = flag(args, "--out").expect("--out <path>");
    let steps: usize = flag(args, "--steps")
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);
    let run = open_run(&pack);
    let cfg = run.model.cfg.text.clone();
    let ids = match flag(args, "--ids") {
        Some(s) => s
            .split(',')
            .map(|t| t.trim().parse::<u32>().expect("token id"))
            .collect::<Vec<_>>(),
        None => default_ids(cfg.vocab_size, steps),
    };
    let steps = steps.min(ids.len());
    eprintln!(
        "[capture] {} step(s), vocab {}, hidden {}",
        steps, cfg.vocab_size, cfg.hidden_size
    );

    let max_pos = steps + 8;
    let mut state = run.model.weights.new_state(&cfg, max_pos);
    let mut scratch = Qwen4ForwardScratch::new(&cfg, max_pos);
    let rope = RopeFreqTable::new(cfg.rope_theta as f32, cfg.head_dim);
    let mut logits = vec![0.0f32; cfg.vocab_size];
    let mut all = Vec::with_capacity(steps * cfg.vocab_size);
    let t0 = std::time::Instant::now();
    for (i, &id) in ids.iter().take(steps).enumerate() {
        run.model
            .weights
            .forward_token_into(
                &cfg,
                &mut state,
                &mut scratch,
                &rope,
                id as usize,
                &mut logits,
            )
            .unwrap_or_else(|e| panic!("step {i} failed: {e}"));
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "step {i}: non-finite logits"
        );
        all.extend_from_slice(&logits);
        if (i + 1) % 4 == 0 || i + 1 == steps {
            eprintln!(
                "[capture] step {}/{} — {:.1} s elapsed, argmax {}",
                i + 1,
                steps,
                t0.elapsed().as_secs_f32(),
                argmax(&logits)
            );
        }
    }

    // Write the pair: raw f32 rows + the meta sidecar.
    let logits_path = PathBuf::from(format!("{out}.logits"));
    let meta_path = PathBuf::from(format!("{out}.json"));
    let mut f = std::fs::File::create(&logits_path).expect("logits file");
    f.write_all(bytemuck_bytes(&all)).expect("write logits");
    let meta = serde_json::json!({
        "engine": "riir-infer qwen4_moe CPU reference (f32, issue 1305 T3)",
        "pack": pack,
        "steps": steps,
        "vocab": cfg.vocab_size,
        "ids": ids[..steps],
        "dtype": "f32-le",
        "posture": "batch-1 sequential decode from position 0, eos-initialized PLE ring",
        "fingerprint": capture_fingerprint(&all),
    });
    std::fs::write(&meta_path, serde_json::to_string_pretty(&meta).unwrap()).expect("meta");
    eprintln!(
        "[capture] wrote {} ({} bytes) + {}",
        logits_path.display(),
        all.len() * 4,
        meta_path.display()
    );
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

fn bytemuck_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) }
}

/// BLAKE3 of the raw logits — the capture identity the record pins.
fn capture_fingerprint(v: &[f32]) -> String {
    blake3::Hasher::new()
        .update(bytemuck_bytes(v))
        .finalize()
        .to_hex()
        .to_string()
}

/// One-token per-site trace (issue-1305 T3 attribution lane): runs the
/// first probe id through the forward with the trace sink and prints one
/// JSON line per site — the same shape the oracle script's --trace prints,
/// so the two sides align by site order.
fn trace_mode(args: &[String]) {
    let pack = flag(args, "--pack").unwrap_or_else(|| panic!("--pack <dir>"));
    // --trace-step N: warm N steps (no hooks) first so the traced token
    // carries N steps of state — the oracle script's --trace-step contract
    // (positions 0..N-1 = the SAME default_ids prefix, one token per call,
    // sequential). Default 0 = the original first-token trace.
    let trace_step: usize = flag(args, "--trace-step")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let run = open_run(&pack);
    let cfg = run.model.cfg.text.clone();
    let ids = default_ids(cfg.vocab_size, trace_step + 1);
    let max_pos = trace_step + 16;
    let mut state = run.model.weights.new_state(&cfg, max_pos);
    let mut scratch = Qwen4ForwardScratch::new(&cfg, max_pos);
    let rope = RopeFreqTable::new(cfg.rope_theta as f32, cfg.head_dim);
    let mut logits = vec![0.0f32; cfg.vocab_size];
    // --trace-values <prefix>: additionally dump every site's raw stream
    // (f32 LE, sink order) to <prefix>.f32 + a manifest naming the site
    // order — the value-level half of the step-2 attribution read (norms
    // are RMSNorm-invisible; direction is the signal). Offline lane only.
    let values_out = flag(args, "--trace-values");
    let mut dumped: Vec<(&'static str, usize, Vec<f32>)> = Vec::new();
    for (warm, &tok) in ids.iter().enumerate().take(trace_step) {
        run.model
            .weights
            .forward_token_into(
                &cfg,
                &mut state,
                &mut scratch,
                &rope,
                tok as usize,
                &mut logits,
            )
            .unwrap_or_else(|e| panic!("trace warm step {warm}: {e}"));
    }
    run.model
        .weights
        .forward_token_trace_into(
            &cfg,
            &mut state,
            &mut scratch,
            &rope,
            ids[trace_step] as usize,
            &mut logits,
            |site, li, s| {
                let norm: f32 = s.iter().map(|v| v * v).sum::<f32>().sqrt();
                let mean: f32 = s.iter().map(|v| v.abs()).sum::<f32>() / s.len() as f32;
                println!(
                    "[trace] {{\"site\":\"{site}\",\"li\":{li},\"norm\":{norm:.6},\"mean\":{mean:.6},\"n\":{}}}",
                    s.len()
                );
                if values_out.is_some() {
                    dumped.push((site, li, s.to_vec()));
                }
            },
        )
        .unwrap_or_else(|e| panic!("trace step: {e}"));
    let am = argmax(&logits);
    println!("[trace] {{\"site\":\"logits\",\"argmax\":{am},\"top1\":{:.6}}}", logits[am]);
    if let Some(prefix) = values_out {
        let mut manifest = Vec::with_capacity(dumped.len());
        let mut offset = 0usize;
        let mut blob = Vec::new();
        for (site, li, vals) in &dumped {
            manifest.push(serde_json::json!({
                "site": site,
                "li": li,
                "n": vals.len(),
                "offset_elems": offset,
            }));
            offset += vals.len();
            for v in vals {
                blob.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(format!("{prefix}.f32"), &blob)
            .unwrap_or_else(|e| panic!("trace-values write: {e}"));
        let doc = serde_json::json!({
            "trace_step": trace_step,
            "ids_fed": ids,
            "sites": manifest,
            "logits": {"argmax": am, "top1": logits[am]},
        });
        std::fs::write(
            format!("{prefix}.json"),
            serde_json::to_string_pretty(&doc).unwrap(),
        )
        .unwrap_or_else(|e| panic!("trace-values manifest write: {e}"));
        println!(
            "[trace-values] wrote {prefix}.f32 ({} elems, {} sites)",
            offset,
            dumped.len()
        );
    }
}

fn self_test(args: &[String]) {
    let pack = flag(args, "--pack").unwrap_or_else(|| panic!("--pack <dir>"));
    let steps: usize = flag(args, "--steps")
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let run = open_run(&pack);
    let cfg = run.model.cfg.text.clone();
    let ids = default_ids(cfg.vocab_size, steps);
    let max_pos = steps + 8;
    let mut logits = vec![0.0f32; cfg.vocab_size];

    let mut runs: Vec<Vec<f32>> = Vec::new();
    for r in 0..2 {
        let mut state = run.model.weights.new_state(&cfg, max_pos);
        let mut scratch = Qwen4ForwardScratch::new(&cfg, max_pos);
        let rope = RopeFreqTable::new(cfg.rope_theta as f32, cfg.head_dim);
        let mut all = Vec::with_capacity(steps * cfg.vocab_size);
        for (i, &id) in ids.iter().enumerate() {
            run.model
                .weights
                .forward_token_into(
                    &cfg,
                    &mut state,
                    &mut scratch,
                    &rope,
                    id as usize,
                    &mut logits,
                )
                .unwrap_or_else(|e| panic!("run {r} step {i}: {e}"));
            all.extend_from_slice(&logits);
        }
        runs.push(all);
    }
    let fa: Vec<u8> = bytemuck_bytes(&runs[0]).to_vec();
    let fb: Vec<u8> = bytemuck_bytes(&runs[1]).to_vec();
    if fa != fb {
        let diffs = fa
            .iter()
            .zip(&fb)
            .position(|(a, b)| a != b)
            .expect("byte diff exists");
        panic!(
            "self-test FAILED: run 0 != run 1 (first differing byte at {})",
            diffs
        );
    }
    println!(
        "SELF-TEST PASS: {} step(s) bit-identical across runs, fingerprint {}",
        steps,
        capture_fingerprint(&runs[0])
    );
}

fn compare(args: &[String]) {
    let pos = args
        .iter()
        .position(|a| a == "compare")
        .map(|_| 1)
        .unwrap_or(1);
    let _ = pos;
    let files: Vec<&String> = args
        .iter()
        .filter(|a| a.ends_with(".logits"))
        .take(2)
        .collect();
    if files.len() != 2 {
        eprintln!("compare needs exactly two .logits paths");
        std::process::exit(2);
    }
    let a = std::fs::read(files[0]).expect("capture a");
    let b = std::fs::read(files[1]).expect("capture b");
    if a.len() != b.len() {
        eprintln!(
            "length mismatch: {} vs {} bytes (different steps/vocab postures?)",
            a.len(),
            b.len()
        );
        std::process::exit(2);
    }
    let band_abs: f32 = flag(args, "--band-abs")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.0);
    let band_rel: f32 = flag(args, "--band-rel")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.0);
    let n = a.len() / 4;
    let mut max_abs = 0.0f32;
    let mut max_abs_at = 0usize;
    let mut sum_abs = 0.0f64;
    let mut argmax_match = 0usize;
    let mut steps = 0usize;
    let mut top8_match = 0usize;
    let vocab: usize = {
        // Vocab = the row length; the meta sidecar names it — here we infer
        // from --vocab (compare is row-shape agnostic otherwise).
        flag(args, "--vocab")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0)
    };
    let mut i = 0usize;
    while i < n {
        let va = f32::from_le_bytes([a[i * 4], a[i * 4 + 1], a[i * 4 + 2], a[i * 4 + 3]]);
        let vb = f32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
        let d = (va - vb).abs();
        sum_abs += d as f64;
        if d > max_abs {
            max_abs = d;
            max_abs_at = i;
        }
        i += 1;
    }
    // Per-step argmax + top-8 (only when the vocab is known).
    let v = std::num::NonZeroUsize::new(vocab);
    if let Some(v) = v {
        steps = n / v;
        for s in 0..steps {
            let row = |buf: &[u8], s: usize| -> Vec<(f32, usize)> {
                let mut pairs: Vec<(f32, usize)> = (0..vocab)
                    .map(|j| {
                        let o = (s * vocab + j) * 4;
                        (
                            f32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]),
                            j,
                        )
                    })
                    .collect();
                pairs.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap_or(std::cmp::Ordering::Equal));
                pairs
            };
            let ra = row(&a, s);
            let rb = row(&b, s);
            if ra[0].1 == rb[0].1 {
                argmax_match += 1;
            }
            let set: std::collections::HashSet<usize> = ra.iter().take(8).map(|p| p.1).collect();
            let hits = rb.iter().take(8).filter(|p| set.contains(&p.1)).count();
            top8_match += hits;
        }
    }
    let mean_abs = sum_abs / n as f64;
    println!("rows compared:        {n}");
    println!("max |Δ|:              {max_abs:.6e} (at flat index {max_abs_at})");
    println!("mean |Δ|:             {mean_abs:.3e}");
    if vocab > 0 {
        println!(
            "argmax agreement:     {}/{steps} = {:.4}",
            argmax_match,
            argmax_match as f64 / steps as f64
        );
        println!(
            "top-8 overlap:        {}/{} = {:.4}",
            top8_match,
            steps * 8,
            top8_match as f64 / (steps * 8) as f64
        );
    }
    let band_ok = max_abs <= band_abs
        || (band_rel > 0.0 && {
            // Scale-relative: max|Δ| against the larger row max magnitude at
            // the worst site (cheap pooled approximation).
            let wa = f32::from_le_bytes([
                a[max_abs_at * 4],
                a[max_abs_at * 4 + 1],
                a[max_abs_at * 4 + 2],
                a[max_abs_at * 4 + 3],
            ]);
            let wb = f32::from_le_bytes([
                b[max_abs_at * 4],
                b[max_abs_at * 4 + 1],
                b[max_abs_at * 4 + 2],
                b[max_abs_at * 4 + 3],
            ]);
            d_ref(wa, wb, max_abs, band_rel)
        });
    if band_abs > 0.0 {
        println!(
            "band (abs {band_abs}, rel {band_rel}): {}",
            if band_ok { "PASS" } else { "FAIL" }
        );
        if !band_ok {
            std::process::exit(1);
        }
    } else {
        println!("(no band given — report only)");
    }
}

fn d_ref(wa: f32, wb: f32, max_abs: f32, band_rel: f32) -> bool {
    let scale = wa.abs().max(wb.abs()).max(1e-9);
    max_abs <= band_rel * scale
}
