//! state-weights-census — Issue 1321 front (the `lattice-census` bin shape):
//!
//! - `--self-test` runs the fixture battery in-process (the canary vehicle;
//!   the same battery the `tests/i1321_state_weight_census_gates.rs` row
//!   drives).
//! - `--gguf <path> --corpus <dir> --n N --cap-every K [--out file]` is the
//!   REAL cell: one decode walk over a league checkpoint, per-token realized
//!   write strength streamed per GDN layer, rank + absolute size + drift
//!   snapshotted at the pinned positions → the fixed-precision payload +
//!   BLAKE3 digest.
//!
//! Body dispatch (the sink_audit lesson: detect the body BEFORE any weight
//! load): v1 drives the TERNARY body only (Q2_0 / PTQ1_0 token embedding) —
//! a dense GGUF refuses loud naming the dense twin as the compile-window
//! extension. A folded league file additionally needs `bonsai2_hadamard` at
//! the run's build.
//!
//! Posture: OFFLINE REPORT-ONLY — the census reads a frozen checkpoint and
//! writes a report; it never gates, never tunes, never enters a serving
//! path. Zero forward-body edits (the states are durably held in
//! `HybridCache` between steps — the lattice-census extraction lesson).

use std::path::PathBuf;

use anyhow::{Context, Result, bail};

use riir_infer_core::corpus_text::load_corpus_text;
use riir_infer_core::deltanet::effective_rotary_dim;
use riir_infer_core::deltanet::forward::{HybridCache, HybridForwardScratch};
use riir_infer_core::deltanet::forward_qwen_deltanet_ternary;
use riir_infer_core::deltanet::lattice_census::census_state_snapshot;
use riir_infer_core::deltanet::state_weight_census::{
    MAX_SNAPSHOT_POSITIONS, SnapshotRow, StateWeightCensusReport, WriteStrengthRow, run_self_test,
    write_strength_row,
};
use riir_infer_core::gguf_loader::{GgmlType, GgufFile, load_qwen_deltanet_ternary_weights_gguf};
use riir_infer_core::rope::RopeFreqTable;
use riir_infer_core::tokenizer::BpeTokenizer;
use riir_infer_core::types::DeltaNetLayerType;

const DEFAULT_MODEL: &str = "../riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf";
const DEFAULT_CORPUS: &str = "../riir-train/data/chat_probe";
const DEFAULT_N: usize = 512;
const DEFAULT_CAP_EVERY: usize = 64;

struct Args {
    model: PathBuf,
    corpus: PathBuf,
    n: usize,
    cap_every: usize,
    out: Option<PathBuf>,
}

fn parse_args() -> Result<Args> {
    let mut a = Args {
        model: PathBuf::from(DEFAULT_MODEL),
        corpus: PathBuf::from(DEFAULT_CORPUS),
        n: DEFAULT_N,
        cap_every: DEFAULT_CAP_EVERY,
        out: None,
    };
    let mut it = std::env::args().skip(1);
    let mut self_test = false;
    while let Some(f) = it.next() {
        match f.as_str() {
            "--self-test" => self_test = true,
            "--n" => a.n = it.next().expect("--n value").parse().expect("n usize"),
            "--cap-every" => {
                a.cap_every = it
                    .next()
                    .expect("--cap-every value")
                    .parse()
                    .expect("cap-every usize")
            }
            "--corpus" => a.corpus = PathBuf::from(it.next().expect("--corpus value")),
            "--out" => a.out = Some(PathBuf::from(it.next().expect("--out value"))),
            other => {
                if other.starts_with('-') {
                    bail!("unknown flag {other}");
                }
                a.model = PathBuf::from(other);
            }
        }
    }
    if self_test {
        let ledger = run_self_test().context("state-weights-census self-test")?;
        print!("{ledger}");
        println!("# self-test PASS (11 gates)");
        std::process::exit(0);
    }
    Ok(a)
}

fn main() -> Result<()> {
    let args = parse_args()?;

    // The ternary dispatch FIRST (the sink_audit lesson: the dtype is the
    // discriminator).
    let probe =
        GgufFile::open(&args.model).with_context(|| format!("open {}", args.model.display()))?;
    let is_ternary = probe
        .tensor_info("token_embd.weight")
        .map(|info| matches!(info.ggml_type, GgmlType::Q2_0 | GgmlType::PTQ1_0))
        .unwrap_or(false);
    if !is_ternary {
        bail!(
            "state-weights-census v1 drives the TERNARY body only ({} is not Q2_0/PTQ1_0) — \
             the dense twin is the compile-window extension",
            args.model.display()
        );
    }

    let corpus_text = load_corpus_text(&args.corpus)
        .with_context(|| format!("load corpus {}", args.corpus.display()))?;
    let tokens = {
        let tok = BpeTokenizer::from_gguf(&probe).context("gpt2 BPE tokenizer from gguf")?;
        tok.encode(&corpus_text)
    };
    if tokens.len() < args.n {
        bail!(
            "corpus encodes {} tokens < the census window {} — shorten --n or grow the corpus",
            tokens.len(),
            args.n
        );
    }

    // Capture schedule: position 1 always (the drift reference), then every
    // --cap-every, capped.
    let mut positions: Vec<usize> = Vec::new();
    let mut p = 1usize;
    while p <= args.n && positions.len() < MAX_SNAPSHOT_POSITIONS {
        positions.push(p);
        p += args.cap_every;
    }
    if positions.len() >= MAX_SNAPSHOT_POSITIONS && p <= args.n {
        bail!(
            "capture schedule exceeds the snapshot budget {} — raise --cap-every",
            MAX_SNAPSHOT_POSITIONS
        );
    }
    println!(
        "# census: {} positions (pos 1 + every {}) over {} tokens",
        positions.len(),
        args.cap_every,
        args.n
    );

    let t0 = std::time::Instant::now();
    let (config, weights) = load_qwen_deltanet_ternary_weights_gguf(&args.model)
        .with_context(|| format!("load (ternary) {}", args.model.display()))?;
    let mut gdn_slots = Vec::new();
    for (idx, lt) in weights.layer_types.iter().enumerate() {
        if *lt == DeltaNetLayerType::DeltaNet {
            gdn_slots.push(idx);
        }
    }
    let n_gdn = gdn_slots.len();
    let folded = weights.rotation.is_some();
    println!(
        "# model: qwen35 hybrid ternary | layers={} gdn_layers={n_gdn} n_embd={} | folded={folded} | load {:.1}s",
        config.n_layer,
        config.n_embd,
        t0.elapsed().as_secs_f32()
    );

    let n_v_heads = config.deltanet_linear_n_value_heads;
    let d_k = config.deltanet_linear_head_dim;
    let d_v = config.deltanet_linear_head_dim;
    let head_elems = d_k * d_v;
    let state_dim = n_v_heads * head_elems;

    let rope_freq = RopeFreqTable::new(config.rope_theta, effective_rotary_dim(&config));
    let mut cache = HybridCache::with_layer_types_bounded(&config, &weights.layer_types, args.n);
    let mut scratch = HybridForwardScratch::new(&config);
    let mut logits = vec![0.0f32; config.vocab_size];

    // One reusable pre-step state copy per GDN layer (O(1) beyond the
    // cache; ~50 MB on a 27B — the family cost-bound law, disclosed).
    let mut prev_states = vec![vec![0.0f32; state_dim]; n_gdn];

    let mut write_strength: Vec<WriteStrengthRow> = Vec::with_capacity(args.n * n_gdn);
    let mut snapshots: Vec<SnapshotRow> = Vec::with_capacity(positions.len());
    let mut reference: Vec<Vec<f32>> = Vec::new();

    let t1 = std::time::Instant::now();
    for (i, &token) in tokens.iter().take(args.n).enumerate() {
        let pos = i;
        forward_qwen_deltanet_ternary(
            &mut logits,
            &weights,
            &mut cache,
            token,
            pos,
            &config,
            &mut scratch,
            &rope_freq,
        );
        for (slot, &layer_idx) in gdn_slots.iter().enumerate() {
            let cur = &cache.deltanet_state.recurrent_states[layer_idx];
            let prev = &mut prev_states[slot];
            write_strength.push(write_strength_row(
                pos, slot, prev, cur, n_v_heads, head_elems,
            )?);
            prev.copy_from_slice(cur);
        }
        let snap_pos = pos + 1;
        if positions.binary_search(&snap_pos).is_ok() {
            // The drift reference is the FIRST snapshot's state (pos 1),
            // captured wholesale on that pass.
            if reference.is_empty() {
                for &layer_idx in &gdn_slots {
                    reference.push(cache.deltanet_state.recurrent_states[layer_idx].clone());
                }
            }
            let mut geometry = Vec::with_capacity(n_gdn);
            let mut fro_rows = Vec::with_capacity(n_gdn);
            let mut drift_rows = Vec::with_capacity(n_gdn);
            for (slot, &layer_idx) in gdn_slots.iter().enumerate() {
                let state = &cache.deltanet_state.recurrent_states[layer_idx];
                geometry.push(census_state_snapshot(state, None, n_v_heads, d_k, d_v)?);
                let r = &reference[slot];
                let mut fro_row = Vec::with_capacity(n_v_heads);
                let mut drift_row = Vec::with_capacity(n_v_heads);
                for h in 0..n_v_heads {
                    let off = h * head_elems;
                    let mut abs_acc = 0.0f64;
                    let mut diff_acc = 0.0f64;
                    let mut ref_acc = 0.0f64;
                    for j in 0..head_elems {
                        let c = state[off + j] as f64;
                        let rv = r[off + j] as f64;
                        abs_acc += c * c;
                        diff_acc += (c - rv) * (c - rv);
                        ref_acc += rv * rv;
                    }
                    fro_row.push(abs_acc.sqrt());
                    if ref_acc <= 0.0 {
                        drift_row.push(None);
                    } else {
                        drift_row.push(Some(diff_acc.sqrt() / ref_acc.sqrt()));
                    }
                }
                fro_rows.push(fro_row);
                drift_rows.push(drift_row);
            }
            snapshots.push(SnapshotRow {
                pos: snap_pos,
                geometry,
                fro_abs: fro_rows,
                drift_rel: drift_rows,
            });
        }
    }
    println!(
        "# census pass: {:.1}s (ternary body, {} snapshots, {} write rows)",
        t1.elapsed().as_secs_f32(),
        snapshots.len(),
        write_strength.len()
    );

    let report = StateWeightCensusReport {
        walk: "checkpoint".to_string(),
        tokens: args.n,
        positions: snapshots.iter().map(|s| s.pos).collect(),
        shape: (n_gdn, n_v_heads, d_k, d_v),
        snapshots,
        write_strength,
        planted: None,
    };
    let payload = report.canonical_payload();
    let digest = report.digest();

    let means = report.mean_r_ent_per_layer();
    let mean_all = if means.is_empty() {
        0.0
    } else {
        means.iter().sum::<f64>() / means.len() as f64
    };
    let ws = report.mean_write_per_layer();
    let ws_all = if ws.is_empty() {
        0.0
    } else {
        ws.iter().sum::<f64>() / ws.len() as f64
    };
    println!(
        "# mean r_ent (all layers × points): {mean_all:.4} | mean realized write: {ws_all:.4} | digest={digest}"
    );

    match args.out {
        Some(out) => {
            std::fs::write(&out, &payload).with_context(|| format!("write {}", out.display()))?;
            println!(
                "# report → {} ({} bytes, blake3={digest})",
                out.display(),
                payload.len()
            );
        }
        None => {
            print!("{payload}");
            println!("# blake3={digest}");
        }
    }
    Ok(())
}
