//! TEMPORARY diagnostic probe (i1301 cell 7 parity follow-up — remove with
//! the diagnosis commit or keep as an instrument): replicate the control
//! scan's freed(num) curve over the REAL model header without any forward
//! pass. Mirrors `under_test_set` + `control_cut` exactly (Q8_0 FFN
//! tensors, groups = rows/32, group_bytes via GgmlType::tensor_bytes).
//!
//!     cargo run --release --example i1301_probe_control -- <model.gguf> [lo] [hi]

use riir_infer_core::gguf_loader::{GgmlType, GgufFile};

const ROWS_PER_GROUP: usize = 32;
const DEN: u64 = 1024;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args
        .get(1)
        .expect("usage: i1301_probe_control <model.gguf> [lo] [hi]");
    let lo: u64 = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(770);
    let hi: u64 = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(810);
    let search_freed: u64 = args.get(4).map(|s| s.parse().unwrap()).unwrap_or(49227776);

    let file = GgufFile::open(std::path::Path::new(path))?;
    // Qwen3.5-0.8B hybrid geometry (printed by the cell banner):
    // 24 layers, n_embd 1024, mlp 3584.
    let (n_embd, mlp) = (1024usize, 3584usize);
    let q8_0 = GgmlType::from_id(8).expect("q8_0");
    let q6k = GgmlType::from_id(14).expect("q6k");

    let mut uts: Vec<(String, u64, u64, u64)> = Vec::new(); // name, groups, base_b, tier_b
    for l in 0..24usize {
        for (f, suffix) in [
            ("gate", ".ffn_gate.weight"),
            ("up", ".ffn_up.weight"),
            ("down", ".ffn_down.weight"),
        ] {
            let name = format!("blk.{l}{suffix}");
            let Some(info) = file.tensor_infos.iter().find(|i| i.name == name) else {
                anyhow::bail!("tensor {name} missing from the header");
            };
            if info.shape.len() != 2 {
                anyhow::bail!("{name}: not 2D");
            }
            let (er, ec) = if f == "down" {
                (n_embd, mlp)
            } else {
                (mlp, n_embd)
            };
            let (r, c) = if info.shape[1] == er && info.shape[0] == ec {
                (er, ec)
            } else if info.shape[1] == ec && info.shape[0] == er {
                (ec, er)
            } else {
                anyhow::bail!("{name}: shape {:?} vs {er}x{ec}", info.shape);
            };
            if info.ggml_type.id() != 8 {
                anyhow::bail!("{name}: base type {}", info.ggml_type.id());
            }
            if r % ROWS_PER_GROUP != 0 {
                anyhow::bail!("{name}: rows {r} not divisible by {ROWS_PER_GROUP}");
            }
            let groups = (r / ROWS_PER_GROUP) as u64;
            let n = ROWS_PER_GROUP * c;
            uts.push((
                name,
                groups,
                q8_0.tensor_bytes(n) as u64,
                q6k.tensor_bytes(n) as u64,
            ));
        }
    }

    let total_groups: u64 = uts.iter().map(|(_, g, _, _)| *g).sum();
    let fullcut: u64 = uts.iter().map(|(_, g, b, t)| (b - t) * g).sum();
    let density = search_freed as f64 / fullcut as f64;
    let num0 = ((density * DEN as f64).round() as u64).max(1);
    println!(
        "uts={} groups={} fullcut={} density={:.6} num0={}",
        uts.len(),
        total_groups,
        fullcut,
        density,
        num0
    );
    for num in lo..=hi {
        let mut freed = 0u64;
        let mut g = 0u64;
        for (_, groups, b, t) in &uts {
            for _ in 0..*groups {
                if g * num % DEN < num {
                    freed += b - t;
                }
                g += 1;
            }
        }
        println!(
            "num={} freed={} delta={}",
            num,
            freed,
            freed.abs_diff(search_freed)
        );
    }

    // The FIXED committed scan shape (delta carried in the running state)
    // over the same curve — must pick the math argmin (784, delta 7,168).
    let fullcut_probe = fullcut;
    let density_p = search_freed as f64 / fullcut_probe as f64;
    let num0_p = ((density_p * DEN as f64).round() as u64).max(1);
    let scan_lo = num0_p.saturating_sub(8).max(1);
    let scan_hi = (num0_p + 8).min(DEN);
    let mut best: Option<(u64, u64, u64)> = None; // num, freed, DELTA
    for num in scan_lo..=scan_hi {
        let mut freed = 0u64;
        let mut g = 0u64;
        for (_, groups, b, t) in &uts {
            for _ in 0..*groups {
                if g * num % DEN < num {
                    freed += b - t;
                }
                g += 1;
            }
        }
        let d = freed.abs_diff(search_freed);
        if best.as_ref().is_none_or(|(_, _, bd)| d < *bd) {
            best = Some((num, freed, d));
        }
    }
    let (picked_num, picked_freed, picked_delta) = best.expect("scan window non-empty");
    println!(
        "FIXED-SCAN pick: num={} freed={} delta={} (window {}..={})",
        picked_num, picked_freed, picked_delta, scan_lo, scan_hi
    );
    Ok(())
}
