//! `laya-prune8 <checkpoint-dir> <refit-dir>`: the FFN-pruned Q8 artifact
//! converter (riir-train Issue 782 T3). Serve with
//! `LAYA_WEIGHTS_VARIANT=q8p`; see [`riir_infer_laya::laya::riir::ffn_pruned`].

use std::path::Path;
use std::process::ExitCode;

use riir_infer_laya::laya::riir::ffn_pruned::convert_checkpoint;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [checkpoint, refit] = args.as_slice() else {
        eprintln!("usage: laya-prune8 <checkpoint-dir> <refit-dir>");
        return ExitCode::from(2);
    };
    match convert_checkpoint(Path::new(checkpoint), Path::new(refit)) {
        Ok(report) => {
            println!(
                "FFN width {} -> {:?} (mask {}, corpus {}, survivors moved up to {:.3})",
                report.full_width,
                report.widths,
                report.mask_blake3_8,
                report.pairs_blake3_8,
                report.max_survivor_drift
            );
            println!(
                "bytes {} as Q8, blake3 {}",
                report.convert.q8_bytes, report.convert.digest
            );
            println!("serve with LAYA_WEIGHTS_VARIANT=q8p");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("conversion refused: {e}");
            ExitCode::FAILURE
        }
    }
}
