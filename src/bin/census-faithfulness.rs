//! `census-faithfulness` — the Issue 1351 front (katgpt-rs Research 717
//! §6): the joint complement-rescale arm over the Issue-1241 census.
//!
//! ```text
//! census-faithfulness --self-test
//! census-faithfulness --model <dense.gguf> --base-table <neuron_census.canonical> \
//!     --out <dir> [--threads N] [--masks 8] [--draws 32] [--no-r3]
//! ```
//!
//! Offline, report-only. Writes `<out>/census_faithfulness.canonical`
//! (BLAKE3 digest printed) + `<out>/report.md`.

use anyhow::{Context, Result, bail, ensure};
use riir_infer_core::neuron_census::{CensusVerdict, parse_artifact};
use riir_infer_core::neuron_census_faithfulness::{
    self as cf, CONTROL_DRAWS, CellSpec, DEFAULT_FAMILIES, MASKS, PlantedModel, Verdict,
};
use riir_infer_core::neuron_census_gguf::CensusShared;
use std::path::PathBuf;

fn arg(args: &[String], k: &str) -> Option<String> {
    args.iter()
        .position(|a| a == k)
        .and_then(|i| args.get(i + 1).cloned())
}

/// The hermetic self-test: the G1 planted-recovery + inert-detection
/// arms (the same fixture the unit tests assert).
fn self_test() -> Result<()> {
    let (l, w) = (4usize, 256usize);
    let total = l * w;
    let planted = cf::random_selection(total, 16, 42);
    let mut order = planted.clone();
    order.extend(cf::complement_of(&planted, total));
    let spec = CellSpec {
        order: &order,
        k0: 16,
        fake_order: None,
        fake_mults: &[],
        families: &DEFAULT_FAMILIES,
        masks: MASKS,
        draws: CONTROL_DRAWS,
    };
    let mut ws = vec![PlantedModel::new(l, w, &planted, 1.0, 1e-6); 4];
    let res = cf::run_cell(&mut ws, &spec);
    ensure!(
        res.verdict == Verdict::PassesRefuterOnly { k: 16 },
        "G1 planted recovery FAILED:\n{}",
        cf::report(&res)
    );
    let mut inert = PlantedModel::new(l, w, &planted, 1.0, 1e-6);
    inert.inert = true;
    let mut ws = vec![inert; 2];
    let res = cf::run_cell(&mut ws, &spec);
    ensure!(
        res.verdict == Verdict::Broken,
        "G1 inert-detection FAILED:\n{}",
        cf::report(&res)
    );
    println!(
        "self-test PASS: planted recovered (PassesRefuterOnly k=16), inert rescale caught (Broken)"
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--self-test") {
        return self_test();
    }
    let model = PathBuf::from(arg(&args, "--model").context("--model <dense.gguf> required")?);
    let table = PathBuf::from(
        arg(&args, "--base-table").context("--base-table <neuron_census.canonical> required")?,
    );
    let out = PathBuf::from(arg(&args, "--out").context("--out <dir> required")?);
    let threads: usize = arg(&args, "--threads")
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(8);
    let masks: usize = arg(&args, "--masks")
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(MASKS);
    let draws: usize = arg(&args, "--draws")
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(CONTROL_DRAWS);
    ensure!(masks >= 8, "the prereg requires M ≥ 8 complement masks");
    let no_r3 = args.iter().any(|a| a == "--no-r3");
    std::fs::create_dir_all(&out)?;

    let t0 = std::time::Instant::now();
    let shared = CensusShared::from_gguf(&model, &[])?;
    ensure!(
        shared.n_probes() == DEFAULT_FAMILIES.len(),
        "family map pins the default 8-probe set"
    );
    let (hdr, rows) = parse_artifact(&std::fs::read(&table)?)?;
    if hdr.weights_digest != shared.weights_digest() {
        bail!(
            "base table weights digest does not match the loaded checkpoint — refusing (execution-identity law)"
        );
    }
    let layers = shared.census_layers();
    let width = layers[0].neurons;
    ensure!(
        layers.iter().all(|l| l.neurons == width),
        "non-uniform width"
    );
    let total = layers.len() * width;
    ensure!(
        rows.len() == total,
        "base table rows {} ≠ surface {}",
        rows.len(),
        total
    );
    // The census ordering: SwitchFound first (the census's own selection
    // bar), then by effect desc; ties → (layer, column) ascending.
    let mut ranked: Vec<(bool, f64, u32)> = rows
        .iter()
        .map(|r| {
            (
                r.verdict == CensusVerdict::SwitchFound,
                r.effect,
                r.layer as u32 * width as u32 + r.column,
            )
        })
        .collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.total_cmp(&a.1)).then(a.2.cmp(&b.2)));
    let k0 = ranked.iter().filter(|r| r.0).count();
    ensure!(
        k0 > 0,
        "base table has no SwitchFound rows — no census selection bar"
    );
    let order: Vec<u32> = ranked.iter().map(|r| r.2).collect();
    eprintln!(
        "loaded in {:.1}s; surface {total} cols ({} layers × {width}); census bar k0 = {k0}",
        t0.elapsed().as_secs_f64(),
        layers.len()
    );

    let mut workers = (0..threads)
        .map(|_| shared.session(None))
        .collect::<Result<Vec<_>>>()?;
    let fake = if no_r3 {
        None
    } else {
        Some(workers[0].fake_dla_order(cf::seed_of(&[3351])))
    };
    let spec = CellSpec {
        order: &order,
        k0,
        fake_order: fake.as_deref(),
        fake_mults: &[1, 4],
        families: &DEFAULT_FAMILIES,
        masks,
        draws,
    };
    let t1 = std::time::Instant::now();
    let res = cf::run_cell(&mut workers, &spec);
    let wall = t1.elapsed().as_secs_f64();
    let bytes = cf::mint_artifact(&shared.weights_digest(), &res, masks, draws);
    let digest = cf::artifact_digest(&bytes);
    std::fs::write(out.join("census_faithfulness.canonical"), &bytes)?;
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    let wd: String = shared
        .weights_digest()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let mut rep = cf::report(&res);
    rep.push_str(&format!(
        "\nmodel: {}\nweights_digest: {wd}\nbase_table: {}\nmasks={masks} draws={draws} threads={threads} evals={} wall={wall:.1}s\nartifact blake3: {hex}\n",
        model.display(),
        table.display(),
        res.n_evals
    ));
    std::fs::write(out.join("report.md"), &rep)?;
    println!("{rep}");
    Ok(())
}
