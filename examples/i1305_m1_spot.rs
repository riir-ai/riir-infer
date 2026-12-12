//! Issue-1305 T3 M1 spot check (bench-1322 diagnosis): decode the specific
//! (layer, expert) tensors the value-diff flagged via BOTH the parallel fast
//! path and the verified Issue-001 scalar reference, and compare bitwise.
//! The synth fixture proved packed≡dense on synthetic geometry; the REAL
//! pack is not per-expert byte-proven — this is that check.
//!
//! Usage: cargo run --release --features qwen4_moe --example i1305_m1_spot -- \
//!   <pack_dir> <layer> <expert>[,<expert>...]

use riir_infer_core::quant::exl3_pack::Exl3Pack;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let pack_dir = args.next().expect("pack dir");
    let layer: usize = args.next().expect("layer").parse().expect("layer num");
    let experts: Vec<usize> = args
        .next()
        .expect("experts csv")
        .split(',')
        .map(|s| s.parse().expect("expert num"))
        .collect();
    // --dump-json <path> writes {fro, absmax, mean, head32 (f32 bits as hex),
    // w32} per tensor for the numpy-oracle comparison (i1305 decode
    // adjudication, .raw/i1305_np_oracle.py).
    let dump = if args.next().as_deref() == Some("--dump-json") {
        Some(args.next().expect("dump path"))
    } else {
        None
    };

    let pack = Exl3Pack::open_unverified_era(std::path::Path::new(&pack_dir));
    let pack = match pack {
        Ok(p) => p,
        Err(e) => {
            eprintln!("open refused: {e:#}");
            std::process::exit(2);
        }
    };

    let mut dump_rows: Vec<(String, Vec<f32>)> = Vec::new();
    for e in &experts {
        for suffix in ["gate_proj", "up_proj", "down_proj"] {
            let key = format!("model.language_model.layers.{layer}.mlp.experts.{e}.{suffix}");
            let lay = match pack.layer(&key) {
                Ok(l) => l,
                Err(err) => {
                    println!("{key}: group error: {err:#}");
                    continue;
                }
            };
            let scalar = lay.dequantize_f32();
            let parallel = lay.dequantize_f32_parallel();
            let mismatches = scalar
                .iter()
                .zip(parallel.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let max_diff = scalar
                .iter()
                .zip(parallel.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let fro: f32 = scalar.iter().map(|v| v * v).sum::<f32>().sqrt();
            let max_abs = scalar.iter().fold(0.0f32, |a: f32, &b: &f32| a.max(b.abs()));
            println!(
                "{key}: n={} bit_mismatches={mismatches} max_abs_diff={max_diff:.3e} fro={fro:.2} max_w={max_abs:.4}",
                scalar.len()
            );
            if dump.is_some() {
                dump_rows.push((format!("e{e}.{suffix}"), scalar));
            }
        }
    }

    if let Some(path) = dump {
        use std::io::Write;
        let mut out = std::io::BufWriter::new(std::fs::File::create(&path)?);
        writeln!(out, "{{")?;
        let n = dump_rows.len();
        for (i, (key, w)) in dump_rows.iter().enumerate() {
            let fro: f64 = w.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
            let absmax = w.iter().fold(0.0f32, |a: f32, &b| a.max(b.abs()));
            let mean: f64 = w.iter().map(|&v| v as f64).sum::<f64>() / w.len() as f64;
            let head: Vec<String> = w
                .iter()
                .take(32)
                .map(|v| format!("\"{:08x}\"", v.to_bits()))
                .collect();
            let comma = if i + 1 < n { "," } else { "" };
            writeln!(
                out,
                "  \"{key}\": {{\"fro\": {fro:.8}, \"absmax\": {absmax:.8}, \"mean\": {mean:.8}, \"head32_hexbits\": [{}], \"n\": {}}}{comma}",
                head.join(", "),
                w.len()
            )?;
        }
        writeln!(out, "}}")?;
        println!("wrote {path}");
    }
    Ok(())
}
