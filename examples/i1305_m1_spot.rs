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

    let pack = Exl3Pack::open_unverified_era(std::path::Path::new(&pack_dir));
    let pack = match pack {
        Ok(p) => p,
        Err(e) => {
            eprintln!("open refused: {e:#}");
            std::process::exit(2);
        }
    };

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
        }
    }
    Ok(())
}
// (weight-norm variant appended below in main via env flag)
