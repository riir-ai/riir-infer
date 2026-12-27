//! Issue 1356: the read-reach, read-depth and KV-write lesion sweeps on the
//! resident GPU decoder, for folded or plain ternary checkpoints.
//!
//! **Its rows are not census rows.** Bench 1381: every control passes, but 8 of
//! 146 values miss the CPU payloads by more than 0.01 nats/token, the worst by
//! 0.155. Payloads are named `*.gpu-unqualified.txt` for that reason. Use the
//! CPU `kv-read-census` for anything quoted.
//!
//! ```bash
//! cargo run --release -p riir-infer-gpu --features kv_read_census_gpu \
//!     --bin kv-read-census-gpu -- <model.gguf> <corpus> <out-dir> [reach|depth|lesion ...]
//! ```
//!
//! Defaults match the CPU `kv-read-census`: n = 512, reaches 16, 64, 256 and
//! 1024, every kept count, 256 held-out calibration rows. `KV_READ_N`
//! overrides n and `KV_READ_KEPT=1,2,4` the kept counts. `KV_READ_NUDGE=1e-6`
//! scales layer 0's input norm by 1 + e, to measure how far a row moves under
//! a tiny change; such payloads are named `*.nudged.txt`. A failed control
//! writes no payload and exits 1.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use riir_infer_core::corpus_text::load_corpus_text;
use riir_infer_core::gguf_loader::{GgufFile, load_qwen_deltanet_ternary_weights_gguf};
use riir_infer_core::kv_read_census::{
    depth_canonical_payload, fa_layers, lesion_canonical_payload, reach_canonical_payload,
    run_depth_sweep, run_lesion_sweep, run_reach_sweep,
};
use riir_infer_core::tokenizer::BpeTokenizer;
use riir_infer_gpu::cubecl_runtime::CubeCLContext;
use riir_infer_gpu::kv_read_census_gpu::GpuCensusEngine;

const CAL_ROWS: usize = 256;

fn env_parse<T: std::str::FromStr>(key: &'static str) -> Result<Option<T>>
where
    T::Err: std::error::Error + Send + Sync + 'static,
{
    std::env::var(key)
        .ok()
        .map(|v| v.parse().context(key))
        .transpose()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [model, corpus, out, cells @ ..] = args.as_slice() else {
        bail!("usage: kv-read-census-gpu <model.gguf> <corpus> <out-dir> [reach|depth|lesion ...]");
    };
    let out = PathBuf::from(out);
    std::fs::create_dir_all(&out)?;
    let n: usize = env_parse("KV_READ_N")?.unwrap_or(512);
    let cells: Vec<&str> = if cells.is_empty() {
        vec!["reach", "depth", "lesion"]
    } else {
        cells.iter().map(String::as_str).collect()
    };

    let gguf = GgufFile::open(model.as_ref()).with_context(|| format!("open {model}"))?;
    let tokens = BpeTokenizer::from_gguf(&gguf)
        .context("tokenizer")?
        .encode(&load_corpus_text(corpus.as_ref()).with_context(|| format!("load {corpus}"))?);
    drop(gguf);
    let (config, mut weights) = load_qwen_deltanet_ternary_weights_gguf(model.as_ref())
        .map_err(|e| anyhow::anyhow!("load {model}: {e}"))?;
    let nudge: Option<f32> = env_parse("KV_READ_NUDGE")?;
    if let Some(e) = nudge {
        for x in weights.layers[0].input_norm.as_mut_slice() {
            *x *= 1.0 + e;
        }
        println!("nudge: layer 0 input norm x (1 + {e:e})");
    }
    let suffix = if nudge.is_some() {
        "nudged"
    } else {
        "gpu-unqualified"
    };
    let fa = fa_layers(&weights.layer_types).len();
    let ctx = CubeCLContext::new().map_err(|e| anyhow::anyhow!("GPU init: {e}"))?;
    let mut engine = GpuCensusEngine::new(&ctx, &config, &weights, n.max(CAL_ROWS));

    for cell in cells {
        let t = Instant::now();
        let (name, plain, controls, payload) = match cell {
            "reach" => {
                let r = run_reach_sweep(
                    &mut engine,
                    &tokens,
                    n,
                    &[16, 64, 256, 1024],
                    n + 1,
                    CAL_ROWS,
                )
                .map_err(anyhow::Error::msg)?;
                let controls = vec![
                    ("null", r.null_control_checked && r.null_control_exact),
                    ("liveness", r.liveness_ok),
                    ("readback", r.readback_ok),
                    ("determinism", r.determinism_ok),
                ];
                (
                    "kvread2",
                    r.plain_mean_nll,
                    controls,
                    reach_canonical_payload(&r),
                )
            }
            "depth" => {
                let kept: Vec<usize> = match std::env::var("KV_READ_KEPT") {
                    Ok(v) => v
                        .split(',')
                        .map(|k| k.trim().parse().context("KV_READ_KEPT"))
                        .collect::<Result<_>>()?,
                    Err(_) => (1..fa).collect(),
                };
                let r =
                    run_depth_sweep(&mut engine, &tokens, n, &kept).map_err(anyhow::Error::msg)?;
                let controls = vec![
                    ("selfmap", r.selfmap_exact),
                    ("null", r.null_exact),
                    ("engagement", r.engagement_ok),
                    ("liveness", r.liveness_ok),
                    ("determinism", r.determinism_ok),
                ];
                (
                    "kvread3",
                    r.plain_mean_nll,
                    controls,
                    depth_canonical_payload(&r),
                )
            }
            "lesion" => {
                let r = run_lesion_sweep(&mut engine, &tokens, n, n + 1, CAL_ROWS)
                    .map_err(anyhow::Error::msg)?;
                let controls = vec![
                    ("null", r.null_exact),
                    ("engagement", r.engagement_ok),
                    ("readback", r.readback_ok),
                    ("liveness", r.liveness_ok),
                    ("determinism", r.determinism_ok),
                ];
                (
                    "kvread4",
                    r.plain_mean_nll,
                    controls,
                    lesion_canonical_payload(&r),
                )
            }
            other => bail!("unknown cell {other}"),
        };
        println!(
            "{cell}: {:.1}s plain_nll={plain:.9} controls={controls:?} blake3={}",
            t.elapsed().as_secs_f64(),
            blake3::hash(payload.as_bytes()).to_hex()
        );
        ensure!(
            controls.iter().all(|(_, ok)| *ok),
            "{cell}: a control failed, no payload written"
        );
        std::fs::write(out.join(format!("{name}.{suffix}.txt")), payload)?;
    }
    Ok(())
}
