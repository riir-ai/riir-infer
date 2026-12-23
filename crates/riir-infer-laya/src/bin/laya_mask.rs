//! The laya mask bin (riir-train Issue 782 T2.2 / Plan 771 artifact P2).
//!
//! Reads the LAYAPAIR1 pairs artifact (the T2.1 capture), the F16 master
//! checkpoint, and a sparsity τ; computes the Wanda-class GLU-unit
//! saliency over the captured FFN inputs; writes the LAYAMASK1 artifact
//! (see `laya::riir::mask` — the pinned formula, fold orders, tie rule
//! and bit polarity live there).
//!
//! The FFN input per position is `x = layer_norm_nobias(mid, mlp_norm,
//! eps)` — `mid` rides the pairs blocks, the `mlp_norm` vectors and
//! `eps` ride the pairs header (the refit consumer needs no checkpoint;
//! the identity check below pins pairs ↔ checkpoint). The `acc_j` fold
//! is sequential ascending position order, f64, one pass over the whole
//! pairs body — all layers accumulate in the same pass (the block walk
//! is the artifact's own layout, never re-sorted).
//!
//! MASTER-ONLY: the mask ranks the float master's weights, so
//! `LAYA_WEIGHTS_VARIANT` must be unset (the Q8/Q4 sidecar postures
//! refuse). The artifact header pins BOTH parents by digest —
//! `pairs_blake3` (the whole pairs file) and `weights_blake3` (the used
//! `wi`/`mlp_wo` tensors, f32-as-bits LE, layer ascending) — checkpoint
//! identity from METADATA, never filename.
//!
//! OFFLINE calibration tool — never a serving path. CPU posture only
//! (no forward pass: the norm op runs host-side through the `Cpu`
//! backend, deterministic at every build).
//!
//! ```sh
//! cargo run --release -p riir-infer-laya --features laya-riir,twt_profile \
//!   --bin laya-mask -- --pairs /tmp/i782-pairs-english.layapair \
//!   --checkpoint english --tau 0.5 --out /tmp/i782-mask-english-t50.layamask
//! ```

use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use riir_infer_laya::laya::config::Checkpoint;
use riir_infer_laya::laya::riir::agent::DeviceKind;
use riir_infer_laya::laya::riir::agent::RiirAgent;
use riir_infer_laya::laya::riir::backend::{Backend, Cpu};
use riir_infer_laya::laya::riir::mask::{self, LayerMask, MASK_FORMAT_VERSION, UNIT_SCORE_FORMULA};
use riir_infer_laya::laya::weights::weights_root;
use serde_json::Value;

fn die(msg: &str) -> ! {
    eprintln!("laya-mask: {msg}");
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

fn get_u64(v: &Value, key: &str) -> u64 {
    v.get(key)
        .and_then(Value::as_u64)
        .unwrap_or_else(|| die(&format!("pairs header: no {key}")))
}

fn get_f64(v: &Value, key: &str) -> f64 {
    v.get(key)
        .and_then(Value::as_f64)
        .unwrap_or_else(|| die(&format!("pairs header: no {key}")))
}

fn get_str<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key)
        .and_then(Value::as_str)
        .unwrap_or_else(|| die(&format!("pairs header: no {key}")))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pairs_path = arg(&args, "--pairs").map(PathBuf::from).unwrap_or_else(|| {
        die("usage: laya-mask --pairs F.layapair --checkpoint C --tau T --out F.layamask")
    });
    let ckpt_name = arg(&args, "--checkpoint").unwrap_or_else(|| die("--checkpoint required"));
    let tau: f64 = arg(&args, "--tau")
        .unwrap_or_else(|| die("--tau required (the sparsity, in (0, 1))"))
        .parse()
        .unwrap_or_else(|e| die(&format!("--tau: {e}")));
    let out_path = arg(&args, "--out")
        .map(PathBuf::from)
        .unwrap_or_else(|| die("--out required"));

    if matches!(
        std::env::var("LAYA_WEIGHTS_VARIANT").as_deref(),
        Ok(v) if !v.is_empty()
    ) {
        die("LAYA_WEIGHTS_VARIANT is set — the mask ranks the F16 master; unset it");
    }

    // ── the pairs artifact header + streaming whole-file digest ───
    let mut pairs_file = std::fs::File::open(&pairs_path)
        .unwrap_or_else(|e| die(&format!("open {}: {e}", pairs_path.display())));
    let mut hasher = blake3::Hasher::new();
    let mut fixed = [0u8; 14];
    pairs_file
        .read_exact(&mut fixed)
        .unwrap_or_else(|e| die(&format!("read {}: {e}", pairs_path.display())));
    hasher.update(&fixed);
    if &fixed[..10] != b"LAYAPAIR1\x01" {
        die(&format!(
            "{}: bad magic (not LAYAPAIR1)",
            pairs_path.display()
        ));
    }
    let header_len = u32::from_le_bytes(fixed[10..14].try_into().expect("4 bytes")) as usize;
    let mut header_bytes = vec![0u8; header_len];
    pairs_file
        .read_exact(&mut header_bytes)
        .unwrap_or_else(|e| die(&format!("read {}: {e}", pairs_path.display())));
    hasher.update(&header_bytes);
    let header: Value = serde_json::from_slice(&header_bytes)
        .unwrap_or_else(|e| die(&format!("pairs header json: {e}")));
    // The rest streams through the digest only — the body is never
    // held in memory (the artifact is GB-class).
    let mut chunk = vec![0u8; 1 << 20];
    loop {
        let n = pairs_file
            .read(&mut chunk)
            .unwrap_or_else(|e| die(&format!("read {}: {e}", pairs_path.display())));
        if n == 0 {
            break;
        }
        hasher.update(&chunk[..n]);
    }
    let pairs_digest = hasher.finalize().to_string();
    let d = get_u64(&header, "d") as usize;
    let i_sz = get_u64(&header, "intermediate") as usize;
    let layers = get_u64(&header, "layers") as usize;
    let eps = get_f64(&header, "eps") as f32;
    let seq_lens: Vec<u32> = header
        .get("seq_lens")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .map(|v| {
                    v.as_u64()
                        .unwrap_or_else(|| die("pairs header: bad seq_lens"))
                        as u32
                })
                .collect()
        })
        .unwrap_or_else(|| die("pairs header: no seq_lens"));
    let mlp_norms: Vec<Vec<f32>> = header
        .get("mlp_norm")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .map(|v| {
                    v.as_array()
                        .map(|r| {
                            r.iter()
                                .map(|x| {
                                    x.as_f64()
                                        .map(|f| f as f32)
                                        .unwrap_or_else(|| die("pairs header: bad mlp_norm entry"))
                                })
                                .collect()
                        })
                        .unwrap_or_else(|| die("pairs header: bad mlp_norm row"))
                })
                .collect()
        })
        .unwrap_or_else(|| die("pairs header: no mlp_norm"));
    let questions_blake3 = get_str(&header, "questions_blake3").to_string();
    let pairs_header_ckpt = get_str(&header, "checkpoint").to_string();
    if seq_lens.is_empty() || mlp_norms.len() != layers {
        die(&format!(
            "pairs header: seq_lens {} / mlp_norm {} vs layers {layers}",
            seq_lens.len(),
            mlp_norms.len()
        ));
    }
    for (li, n) in mlp_norms.iter().enumerate() {
        if n.len() != d {
            die(&format!(
                "pairs header: mlp_norm[{li}] len {} != d {d}",
                n.len()
            ));
        }
    }
    let tokens_expect: u64 = seq_lens.iter().map(|&s| s as u64).sum();
    let data_start = (14 + header_len) as u64;

    // ── the checkpoint (CPU posture, master-only) ──────────────────
    let ckpt = checkpoint(&ckpt_name);
    let agent = RiirAgent::load_with_device(&weights_root(), ckpt, DeviceKind::Cpu)
        .unwrap_or_else(|e| die(&format!("load {ckpt_name}: {e}")));

    // ── preflight: geometry, identity, extents, weight refs ───────
    let agent_d = agent.mlp_norm_of(0).map(|n| n.len()).unwrap_or_else(|| {
        die("mlp_norm probe found no layers — is this a local-encoder posture?")
    });
    if agent_d != d {
        die(&format!(
            "geometry mismatch: pairs d {d} vs checkpoint d {agent_d}"
        ));
    }
    struct LayerRefs<'a> {
        wi: &'a [f32],
        mlp_wo: &'a [f32],
    }
    let mut weight_refs: Vec<LayerRefs<'_>> = Vec::with_capacity(layers);
    for (li, norm_header) in mlp_norms.iter().enumerate() {
        let lw = agent
            .layer_weights_of(li)
            .unwrap_or_else(|| die(&format!("layer {li}: no weights (ane posture?)")));
        if lw.wi.len() != 2 * i_sz * d || lw.mlp_wo.len() != d * i_sz {
            die(&format!(
                "layer {li}: wi {} (want {}), mlp_wo {} (want {})",
                lw.wi.len(),
                2 * i_sz * d,
                lw.mlp_wo.len(),
                d * i_sz
            ));
        }
        // Identity check: the pairs header's norm must be the
        // checkpoint's tensor bit-for-bit — this is the
        // pairs↔checkpoint binding (a mismatched capture refuses).
        let an = agent
            .mlp_norm_of(li)
            .unwrap_or_else(|| die(&format!("layer {li}: no mlp_norm")));
        if an != norm_header.as_slice() {
            die(&format!(
                "layer {li}: pairs-header mlp_norm != checkpoint tensor — the pairs artifact does not belong to this checkpoint"
            ));
        }
        weight_refs.push(LayerRefs {
            wi: lw.wi,
            mlp_wo: lw.mlp_wo,
        });
    }
    let weights_digest = mask::weights_digest(weight_refs.iter().map(|r| (r.wi, r.mlp_wo)));

    // ── one pass over the pairs body: all layers' acc_j in one walk ─
    let file = std::fs::File::open(&pairs_path)
        .unwrap_or_else(|e| die(&format!("open {}: {e}", pairs_path.display())));
    let mut reader = BufReader::new(file);
    reader
        .seek(SeekFrom::Start(data_start))
        .unwrap_or_else(|e| die(&format!("seek pairs body: {e}")));
    let max_span = seq_lens.iter().max().copied().unwrap_or(0) as usize * d * 4;
    let mut scratch = vec![0u8; max_span];
    let mut row = vec![0f32; d];
    let mut xn = vec![0f32; d];
    let mut sq: Vec<f32> = Vec::new();
    let cpu = Cpu;
    let mut accs: Vec<Vec<f64>> = vec![vec![0.0; d]; layers];
    let mut folded: u64 = 0;
    for (qi, &seq) in seq_lens.iter().enumerate() {
        let span = seq as usize * d * 4;
        for (li, norms) in mlp_norms.iter().enumerate() {
            reader
                .read_exact(&mut scratch[..span])
                .unwrap_or_else(|e| die(&format!("q {qi} layer {li}: mid block: {e}")));
            for pos in 0..seq as usize {
                let rb = &scratch[pos * d * 4..][..d * 4];
                for (dst, ch) in row.iter_mut().zip(rb.as_chunks::<4>().0) {
                    *dst = f32::from_le_bytes(*ch);
                }
                cpu.layer_norm_nobias_into(&row, norms, eps, d, &mut sq, &mut xn);
                let acc = &mut accs[li];
                for (a, v) in acc.iter_mut().zip(xn.iter()) {
                    let v = f64::from(*v);
                    *a += v * v;
                }
            }
            // Skip the post block (read forward, keep the walk exact).
            reader
                .seek_relative(span as i64)
                .unwrap_or_else(|e| die(&format!("q {qi} layer {li}: skip post: {e}")));
        }
        folded += seq as u64;
        if (qi + 1) % 100 == 0 || qi + 1 == seq_lens.len() {
            eprintln!(
                "  [laya-mask] {}/{} questions folded",
                qi + 1,
                seq_lens.len()
            );
        }
    }
    if folded != tokens_expect {
        die(&format!(
            "folded {folded} positions != header sum {tokens_expect}"
        ));
    }

    // ── per-layer scoring, ranking, bitset ─────────────────────────
    let mut records: Vec<(Vec<u64>, Vec<f64>)> = Vec::with_capacity(layers);
    let mut masked_counts: Vec<usize> = Vec::with_capacity(layers);
    for li in 0..layers {
        let cn = mask::column_norms(&accs[li], folded);
        let r = &weight_refs[li];
        let scores = mask::unit_scores(r.wi, r.mlp_wo, &cn, d, i_sz)
            .unwrap_or_else(|e| die(&format!("layer {li}: {e}")));
        let sel =
            mask::select_mask(&scores, tau).unwrap_or_else(|e| die(&format!("layer {li}: {e}")));
        masked_counts.push(sel.masked_count);
        records.push((sel.words, scores));
    }
    if masked_counts.windows(2).any(|w| w[0] != w[1]) {
        die(&format!(
            "masked counts diverged across layers: {masked_counts:?}"
        ));
    }
    let masked_per_layer = masked_counts[0];

    // ── the artifact ───────────────────────────────────────────────
    let header_json = serde_json::json!({
        "format_version": MASK_FORMAT_VERSION,
        "checkpoint": ckpt_name,
        "pairs_header_checkpoint": pairs_header_ckpt,
        "pairs_blake3": pairs_digest,
        "weights_blake3": hex(&weights_digest),
        "questions_blake3": questions_blake3,
        "d": d,
        "intermediate": i_sz,
        "layers": layers,
        "eps": f64::from(eps),
        "tau": tau,
        "tokens": folded,
        "masked_units_per_layer": masked_per_layer,
        "masked_units_total": masked_per_layer * layers,
        "unit_score_formula": UNIT_SCORE_FORMULA,
        "bits_layout": "per layer: ceil(intermediate/64) u64 LE words, bit k (word k/64, bit k%64) set = unit k MASKED (wi rows {k, k+I} and mlp_wo column k frozen-zero / not stored); survivors are 0 bits",
        "scores_layout": "per layer: intermediate f64 LE unit scores ascending unit index — the ranked order lets any tau be re-sliced without re-running the saliency",
        "tie_rule": "ascending score; equal scores: the HIGHER unit index is masked first (lower index survives)",
    });
    let layers_records: Vec<LayerMask<'_>> = records
        .iter()
        .map(|(w, s)| LayerMask {
            words: w,
            scores: s,
        })
        .collect();
    let bytes = mask::build_mask_bytes(&header_json, &layers_records);
    write_out(&out_path, &bytes);

    println!(
        "laya-mask: {layers} layers × I={i_sz} units, tau={tau} → {masked_per_layer} masked/layer ({} total), tokens={folded} → {} ({} bytes)",
        masked_per_layer * layers,
        out_path.display(),
        bytes.len(),
    );
    println!(
        "  pairs blake3 {} · weights blake3 {} · questions blake3 {}",
        &pairs_digest[..16],
        hex_short(&weights_digest),
        &questions_blake3[..16],
    );
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn hex_short(bytes: &[u8]) -> String {
    let full = hex(bytes);
    full[..16].to_string()
}

fn write_out(path: &Path, bytes: &[u8]) {
    std::fs::write(path, bytes).unwrap_or_else(|e| die(&format!("write {}: {e}", path.display())));
}
