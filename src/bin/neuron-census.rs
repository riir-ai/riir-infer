//! neuron-census — the Issue-1241 census front (the Fermion distill,
//! katgpt-rs Research 684).
//!
//! Postures:
//! - `--self-test` — runs the G1 fixture gates in-process (the
//!   planted-edit recovery battery + the parallel/serial twin gates)
//!   and prints the receipt. The canary vehicle — no model file
//!   needed.
//! - `--mechanics-check --model <gguf>` — the push/protocol gate on a
//!   REAL checkpoint: band ≡ full bit-identity, identity KL ≡ 0
//!   exactly (both postures), dose monotonicity on a live column,
//!   weights-digest canary.
//! - `--model <gguf> [--out DIR] [--layers 0-8,16-23] [--threads N]
//!   [--chunk K] [--limit N] [--resume]` — the T2 sweep cell over the
//!   activation-scale push + the layer-band prefix cache (the KL
//!   observable, 8 probes). Writes the state dir (cursor + rows
//!   ledger) and, at completion, the canonical artifact with its
//!   BLAKE3 trailer. `--limit N` caps every layer's candidates (the
//!   smoke posture — never resumed).
//!
//! Reader protection: `required-features = ["neuron_census"]` — a
//! default build never compiles this bin (the green-zero law).
//!
//! `--access-check <base> <chat> [--noise-band X]` — the T2 access
//! check over two minted artifacts (replicated / present-inert /
//! noise-marginal; band default 1e-3 nats, the Bench-1252 caveat).
//!
//! `--decoy-validate --model <gguf> --base <artifact> --chat
//! <artifact> [--floor-override F] [--candidates K] [--margin F]
//! [--state-dir DIR] [--dry-run]` — the T3 decoy-battery cell (issue
//! 1241): the pair read's top candidates re-applied as TRUE weight
//! writes, scored on the frozen held-out read through the two-sided
//! decoy battery. Serial; per-candidate resumable state.
//!
//! `--consume-validate --model <gguf> --base <artifact>
//! [--state-dir DIR] [--dry-run]` — the T4 consumption cell (issue
//! 1241): the pinned prior ranking vs seeded blind site search on the
//! same true-write scorer (one fresh frozen read), the pre-registered
//! Pareto GOAT bar. Serial; per-unit resumable state.

use anyhow::Context as _;
use riir_infer_core::neuron_census::{
    AccessClass, CensusConfig, CensusCursor, CensusVerdict, access_check,
    access_check_floor_override, mint_artifact, run_sweep_par, verify_artifact,
};
use riir_infer_core::neuron_census_gguf::{CensusShared, mechanics_check};
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let mut self_test = false;
    let mut mechanics = false;
    let mut access_files: Option<(String, String)> = None;
    let mut noise_band: Option<f64> = None;
    let mut floor_override: Option<f64> = None;
    let mut model: Option<String> = None;
    let mut out_dir: Option<String> = None;
    let mut layers_spec: Option<String> = None;
    let mut threads: Option<usize> = None;
    let mut chunk: Option<usize> = None;
    let mut limit: Option<usize> = None;
    let mut resume = false;
    let mut abs_floor: Option<f64> = None;
    let mut band_ratio: Option<f64> = None;
    let mut probes: Vec<String> = Vec::new();
    let mut order_screen: Option<String> = None;
    let mut stop_at: Option<usize> = None;
    let mut t4_report: Option<(String, String)> = None;
    let mut decoy_validate = false;
    let mut consume_validate = false;
    let mut base_artifact: Option<String> = None;
    let mut chat_artifact: Option<String> = None;
    let mut n_candidates: Option<usize> = None;
    let mut margin: Option<f64> = None;
    let mut state_dir: Option<String> = None;
    let mut dry_run = false;
    #[cfg_attr(
        not(feature = "readout_screen"),
        allow(unused_mut, unused_assignments, unused_variables)
    )]
    let mut t4_switches: Option<usize> = None;
    #[cfg_attr(
        not(feature = "readout_screen"),
        allow(unused_mut, unused_assignments, unused_variables)
    )]
    let mut t4_population: Option<usize> = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--self-test" => self_test = true,
            "--mechanics-check" => mechanics = true,
            "--access-check" => {
                let (Some(a), Some(b)) = (args.next(), args.next()) else {
                    eprintln!("neuron-census: --access-check needs two artifact paths");
                    std::process::exit(2);
                };
                access_files = Some((a, b));
            }
            "--noise-band" => noise_band = args.next().and_then(|v| v.parse().ok()),
            "--floor-override" => floor_override = args.next().and_then(|v| v.parse().ok()),
            "--model" => model = args.next(),
            "--out" => out_dir = args.next(),
            "--layers" => layers_spec = args.next(),
            "--threads" => threads = args.next().and_then(|v| v.parse().ok()),
            "--chunk" => chunk = args.next().and_then(|v| v.parse().ok()),
            "--limit" => limit = args.next().and_then(|v| v.parse().ok()),
            "--resume" => resume = true,
            "--abs-floor" => abs_floor = args.next().and_then(|v| v.parse().ok()),
            "--band-ratio" => band_ratio = args.next().and_then(|v| v.parse().ok()),
            "--probe" => {
                if let Some(p) = args.next() {
                    probes.push(p);
                }
            }
            "--order-screen" => order_screen = args.next(),
            "--max-confirmations" => stop_at = args.next().and_then(|v| v.parse().ok()),
            "--t4-report" => {
                let (Some(a), Some(b)) = (args.next(), args.next()) else {
                    eprintln!("neuron-census: --t4-report needs <artifact> <screen> paths");
                    std::process::exit(2);
                };
                t4_report = Some((a, b));
            }
            "--decoy-validate" => decoy_validate = true,
            "--consume-validate" => consume_validate = true,
            "--base" => base_artifact = args.next(),
            "--chat" => chat_artifact = args.next(),
            "--candidates" => n_candidates = args.next().and_then(|v| v.parse().ok()),
            "--margin" => margin = args.next().and_then(|v| v.parse().ok()),
            "--state-dir" => state_dir = args.next(),
            "--dry-run" => dry_run = true,
            "--t4-switches" => {
                #[cfg(feature = "readout_screen")]
                {
                    t4_switches = args.next().and_then(|v| v.parse().ok());
                }
                #[cfg(not(feature = "readout_screen"))]
                {
                    let _ = args.next();
                }
            }
            "--t4-population" => {
                #[cfg(feature = "readout_screen")]
                {
                    t4_population = args.next().and_then(|v| v.parse().ok());
                }
                #[cfg(not(feature = "readout_screen"))]
                {
                    let _ = args.next();
                }
            }
            "--help" | "-h" => {
                print_help();
                return;
            }
            other => {
                eprintln!("neuron-census: unknown argument {other:?} (see --help)");
                std::process::exit(2);
            }
        }
    }

    if self_test {
        run_self_test();
        return;
    }

    if decoy_validate {
        let (Some(base_path), Some(chat_path)) = (&base_artifact, &chat_artifact) else {
            eprintln!("neuron-census: --decoy-validate needs --base <artifact> --chat <artifact>");
            std::process::exit(2);
        };
        // A dry run is artifacts-only (selection + mapping); a battery
        // run needs the checkpoint the artifacts describe.
        if !dry_run && model.is_none() {
            eprintln!(
                "neuron-census: --decoy-validate (battery) needs --model <gguf> (--dry-run skips it)"
            );
            std::process::exit(2);
        }
        let cfg = riir_infer_core::neuron_census::decoy_cell::CellConfig {
            n_candidates: n_candidates.unwrap_or(10),
            margin: margin.unwrap_or(1e-4),
            noise_band: noise_band.unwrap_or(1e-3),
            floor_override,
            state_dir: state_dir.map(std::path::PathBuf::from),
            dry_run,
            ..Default::default()
        };
        if cfg.n_candidates < 1 {
            eprintln!("neuron-census: --candidates must be ≥ 1");
            std::process::exit(2);
        }
        let outcome = if dry_run {
            riir_infer_core::neuron_census::decoy_cell::run_cell_dry(
                std::path::Path::new(base_path),
                std::path::Path::new(chat_path),
                &cfg,
            )
        } else {
            riir_infer_core::neuron_census::decoy_cell::run_cell(
                std::path::Path::new(model.as_deref().unwrap_or("")),
                std::path::Path::new(base_path),
                std::path::Path::new(chat_path),
                &cfg,
            )
        };
        match outcome {
            Ok(rep) => {
                println!(
                    "decoy-cell: {} pass / {} fail / {} refused over {} candidates → lane verdict {}",
                    rep.n_pass,
                    rep.n_fail,
                    rep.n_refused,
                    rep.candidates.len(),
                    rep.lane_verdict
                );
                println!(
                    "  margin {:.2e} nats · noise band {:.2e} · digest {}",
                    rep.margin, rep.noise_band, rep.weights_digest
                );
                for p in &rep.held_out_probes {
                    println!("  held-out: {p:?}");
                }
            }
            Err(e) => {
                eprintln!("neuron-census decoy-validate FAIL: {e:#}");
                std::process::exit(1);
            }
        }
        return;
    }

    if consume_validate {
        let Some(base_path) = &base_artifact else {
            eprintln!("neuron-census: --consume-validate needs --base <artifact> (the digest pin)");
            std::process::exit(2);
        };
        if !dry_run && model.is_none() {
            eprintln!(
                "neuron-census: --consume-validate (cell) needs --model <gguf> (--dry-run skips it)"
            );
            std::process::exit(2);
        }
        let cfg = riir_infer_core::neuron_census::consume_cell::ConsumeConfig {
            state_dir: state_dir.map(std::path::PathBuf::from),
            dry_run,
            ..Default::default()
        };
        let outcome = if dry_run {
            Ok(riir_infer_core::neuron_census::consume_cell::run_consume_dry(&cfg))
        } else {
            riir_infer_core::neuron_census::consume_cell::run_consume_cell(
                std::path::Path::new(model.as_deref().unwrap_or("")),
                std::path::Path::new(base_path),
                &cfg,
            )
        };
        match outcome {
            Ok(rep) => {
                println!(
                    "consume-cell: prior-rank {:?} (cost {}) · battery arm {:?} (cost {}) · ",
                    rep.prior_rank, rep.prior_rank_cost, rep.prior_battery, rep.prior_battery_cost
                );
                for b in &rep.blind {
                    println!(
                        "  blind {:2}: {}{}",
                        b.seed,
                        match b.effect {
                            Some(v) => format!("cost {} effect {v:+.6}", b.cost),
                            None => "censored".to_string(),
                        },
                        if b.rung_used { " via f=9.0 rung" } else { "" }
                    );
                }
                println!(
                    "  GOAT: {} (cost wins {}/{} · quality_ok {}) {}",
                    rep.goat_verdict,
                    rep.goat_cost_wins,
                    rep.blind_seeds,
                    rep.goat_quality_ok,
                    rep.goat_reason
                );
                println!(
                    "  bar {} nats · budget {} · digest {} · wall {:.1}s · cost-honesty: authoring-stage only (the census sweep is sunk offline compute — the prior pays under amortization)",
                    rep.pass_bar, rep.blind_budget, rep.weights_digest, rep.seconds
                );
            }
            Err(e) => {
                eprintln!("neuron-census consume-validate FAIL: {e:#}");
                std::process::exit(1);
            }
        }
        return;
    }

    if let Some((base_path, chat_path)) = access_files {
        if let Err(e) = run_access_check(
            std::path::Path::new(&base_path),
            std::path::Path::new(&chat_path),
            noise_band,
            floor_override,
        ) {
            eprintln!("neuron-census access-check FAIL: {e:#}");
            std::process::exit(1);
        }
        return;
    }

    #[cfg(feature = "readout_screen")]
    if let Some((artifact_path, screen_path)) = t4_report {
        let (Some(sw), Some(pop)) = (t4_switches, t4_population) else {
            eprintln!("neuron-census: --t4-report needs --t4-switches N --t4-population M");
            std::process::exit(2);
        };
        if let Err(e) = run_t4_report(
            std::path::Path::new(&artifact_path),
            std::path::Path::new(&screen_path),
            sw,
            pop,
        ) {
            eprintln!("neuron-census t4-report FAIL: {e:#}");
            std::process::exit(1);
        }
        return;
    }
    #[cfg(not(feature = "readout_screen"))]
    if t4_report.is_some() {
        eprintln!("neuron-census: --t4-report needs a build with --features readout_screen");
        std::process::exit(2);
    }

    if mechanics {
        let Some(model_path) = model else {
            eprintln!("neuron-census: --mechanics-check needs --model <gguf>");
            std::process::exit(2);
        };
        match mechanics_check(std::path::Path::new(&model_path), &probes) {
            Ok(line) => println!("neuron-census {line}"),
            Err(e) => {
                eprintln!("neuron-census mechanics FAIL: {e:#}");
                std::process::exit(1);
            }
        }
        return;
    }

    if let Some(model_path) = model {
        if let Err(e) = run_sweep_cell(
            std::path::Path::new(&model_path),
            out_dir.as_deref(),
            layers_spec.as_deref(),
            threads,
            chunk,
            limit,
            resume,
            abs_floor,
            band_ratio,
            &probes,
            order_screen.as_deref(),
            stop_at,
        ) {
            eprintln!("neuron-census sweep FAIL: {e:#}");
            std::process::exit(1);
        }
        return;
    }

    print_help();
    std::process::exit(2);
}

/// The T2 access check: two minted artifacts in, the base-vs-chat
/// switch-set set operation out (report-only, stdout). Default band
/// 1e-3 nats — the issue-recorded quant-fragility caveat (Bench
/// 1252's Q8_0-vs-fp16 mean KL 4.81e-4; effects under the band are
/// typed NoiseMarginal, never pooled with the confident counts).
fn run_access_check(
    base_path: &std::path::Path,
    chat_path: &std::path::Path,
    noise_band: Option<f64>,
    floor_override: Option<f64>,
) -> anyhow::Result<()> {
    let band = noise_band.unwrap_or(1e-3);
    let base_bytes = std::fs::read(base_path)
        .with_context(|| format!("base artifact {}", base_path.display()))?;
    let chat_bytes = std::fs::read(chat_path)
        .with_context(|| format!("chat artifact {}", chat_path.display()))?;
    let rep = match floor_override {
        Some(floor) => access_check_floor_override(&base_bytes, &chat_bytes, band, floor)?,
        None => access_check(&base_bytes, &chat_bytes, band)?,
    };
    let hex = |d: &[u8; 32]| {
        d.iter()
            .take(8)
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    };
    if let Some(floor) = rep.floor_override {
        println!(
            "[access-check] floor OVERRIDE {floor:.1e} — switch-sets re-derived from the stored \n           effect/band fields (round-trip pin passed both sides); stored floors base {:.1e} chat {:.1e}",
            rep.stored_floor_base, rep.stored_floor_chat,
        );
    }
    println!(
        "[access-check] base {} ({}, switches {}) · chat {} ({}, switches {}) · band {band:.1e} nats",
        base_path.display(),
        hex(&rep.weights_digest_base),
        rep.switches_base,
        chat_path.display(),
        hex(&rep.weights_digest_chat),
        rep.switches_chat,
    );
    println!(
        "[access-check] replicated {} · present-inert base {} · present-inert chat {} · \
         noise-marginal {} · undecided base {} chat {}",
        rep.replicated,
        rep.present_inert_base,
        rep.present_inert_chat,
        rep.noise_marginal,
        rep.undecided_base,
        rep.undecided_chat,
    );
    println!(
        "[access-check] top-15 by max-side effect (layer:column class base_effect chat_effect):"
    );
    for s in rep.authoring_prior().into_iter().take(15) {
        let cls = match s.class {
            AccessClass::Replicated => "REPL".to_string(),
            AccessClass::PresentInert { present_in, .. } => format!("INERT({present_in})"),
            AccessClass::NoiseMarginal => "MARG".to_string(),
        };
        println!(
            "  L{:<2}:{:<5} {:>11} base {:.3e} chat {:.3e}",
            s.layer, s.column, cls, s.effect_base, s.effect_chat,
        );
    }
    if rep.noise_marginal > 0 {
        println!(
            "[access-check] note: {} site(s) under the {band:.1e} band are quant-fragile \
             (Bench 1252: Q8_0-vs-fp16 KL mean 4.81e-4) — never pooled with the confident counts",
            rep.noise_marginal
        );
    }
    Ok(())
}

/// Parse `--layers "0-8,16-23"` (inclusive ranges, comma-separated) —
/// `None` = every layer. Overlap refuses loud (two rows per candidate
/// would double-sweep).
fn parse_layers(spec: &str, n_layers: usize) -> anyhow::Result<Vec<usize>> {
    let mut selected = Vec::new();
    for part in spec.split(',') {
        let part = part.trim();
        let (a, b) = match part.split_once('-') {
            Some((a, b)) => (a.trim().parse::<usize>()?, b.trim().parse::<usize>()?),
            None => {
                let v: usize = part.parse()?;
                (v, v)
            }
        };
        anyhow::ensure!(a <= b, "layer range {a}-{b} descends");
        for l in a..=b {
            anyhow::ensure!(
                l < n_layers,
                "layer {l} out of range (the checkpoint has {n_layers})"
            );
            anyhow::ensure!(!selected.contains(&l), "layer {l} selected twice");
            selected.push(l);
        }
    }
    Ok(selected)
}

#[allow(clippy::too_many_arguments)]
fn run_sweep_cell(
    model_path: &std::path::Path,
    out_dir: Option<&str>,
    layers_spec: Option<&str>,
    threads: Option<usize>,
    chunk: Option<usize>,
    limit: Option<usize>,
    resume: bool,
    abs_floor: Option<f64>,
    band_ratio: Option<f64>,
    probes: &[String],
    order_screen: Option<&str>,
    stop_at: Option<usize>,
) -> anyhow::Result<()> {
    if resume && limit.is_some() {
        anyhow::bail!("--resume with --limit is refused — a limited run is a smoke, never resumed");
    }
    let cfg = CensusConfig {
        abs_floor: abs_floor.unwrap_or(CensusConfig::default().abs_floor),
        band_ratio: band_ratio.unwrap_or(CensusConfig::default().band_ratio),
        ..CensusConfig::default()
    };
    let out = out_dir.map_or_else(
        || std::path::PathBuf::from(".census/neuron_census"),
        std::path::PathBuf::from,
    );

    let t0 = Instant::now();
    let shared = CensusShared::from_gguf(model_path, probes)?;
    let load_s = t0.elapsed().as_secs_f64();
    let n_layers = shared.census_layers().len();

    let selected = match layers_spec {
        Some(spec) => parse_layers(spec, n_layers)?,
        None => (0..n_layers).collect(),
    };
    let filter = if selected.len() == n_layers {
        None
    } else {
        // Contiguous ascending run → one Range; otherwise refuse (the
        // session maps a Range; a scattered pick is a caller bug).
        for w in selected.windows(2) {
            anyhow::ensure!(
                w[1] == w[0] + 1,
                "--layers must be one contiguous range (got {:?})",
                selected
            );
        }
        Some(selected[0]..selected[selected.len() - 1] + 1)
    };
    if order_screen.is_some() && filter.is_some() {
        anyhow::bail!(
            "--order-screen with --layers is refused — the ordered posture sweeps the full table (the identity layer-id law)"
        );
    }

    let workers = threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    });
    let chunk = chunk.unwrap_or(16);

    // The screen order (issue 1250 T4): built from the RDMAP2 over the
    // loaded checkpoint's own layer table — a geometry mismatch refuses
    // loud (the screen was built from a different shape).
    let order: Option<(Vec<usize>, String)> = match order_screen {
        Some(path) => {
            let bytes = std::fs::read(path).with_context(|| format!("screen artifact {path}"))?;
            #[cfg(feature = "readout_screen")]
            {
                let o = riir_infer_core::neuron_census::build_screen_order(
                    shared.census_layers(),
                    &bytes,
                )?;
                println!(
                    "[census] screen order {} ({} candidates, digest {})",
                    path,
                    o.perm.len(),
                    &o.digest_hex[..16]
                );
                Some((o.perm, o.digest_hex))
            }
            #[cfg(not(feature = "readout_screen"))]
            {
                let _ = bytes;
                anyhow::bail!("--order-screen needs a build with --features readout_screen");
            }
        }
        None => None,
    };
    let order_digest = order.as_ref().map(|(_, d)| d.clone());

    let total: usize = shared
        .census_layers()
        .iter()
        .filter(|l| selected.contains(&(l.layer as usize)))
        .map(|l| limit.map_or(l.neurons, |lim| l.neurons.min(lim)))
        .sum();
    println!(
        "[census] load {load_s:.1}s · {} layers · {} candidates · {workers} threads · chunk {chunk}{}{}{}",
        selected.len(),
        total,
        if limit.is_some() {
            " · LIMIT (smoke)"
        } else {
            ""
        },
        if resume { " · RESUME" } else { "" },
        if order.is_some() {
            " · SCREEN-ORDERED"
        } else {
            ""
        },
    );

    let mut models: Vec<Box<dyn riir_infer_core::neuron_census::CensusModel>> =
        Vec::with_capacity(workers);
    for _ in 0..workers {
        models.push(Box::new(shared.session(filter.clone())?));
    }

    let t1 = Instant::now();
    let mut last_print = Instant::now();
    let mut done = 0usize;
    let switches_seen = std::cell::Cell::new(0usize);
    let stop_line = stop_at.map(|n| format!(" · stop@{n} switches"));
    let sweep = run_sweep_par(
        models,
        chunk,
        &cfg,
        &out,
        resume,
        limit,
        order.as_ref().map(|(p, _)| p.as_slice()),
        stop_at,
        &mut |_li, width, cursor: CensusCursor| {
            // One hook call = one row committed (in serial candidate order),
            // so the bin counts its own exact progress; the cursor names the
            // layer/column the commit landed at.
            done += 1;
            if last_print.elapsed().as_secs_f64() >= 1.0 {
                let rate = (done as f64) / (t1.elapsed().as_secs_f64());
                let remaining = total.saturating_sub(done);
                // eta holds SECONDS (remaining / per-second rate) — print it
                // as minutes explicitly (Issue 1257: the bare `{eta:.0}m`
                // label overstated every eta by ~60x and read as 116 days
                // on the bmo chat sweep when the real remaining was ~47 h).
                let eta_min = if rate > 0.0 {
                    remaining as f64 / rate / 60.0
                } else {
                    f64::NAN
                };
                println!(
                    "[census] L{} col {}/{} · {done}/{total} · {rate:.2}/s · eta {:.0}m{}",
                    cursor.layer_index,
                    cursor.next_column,
                    width,
                    eta_min,
                    stop_line.as_deref().unwrap_or(""),
                );
                last_print = Instant::now();
            }
        },
    )?;
    let _ = &switches_seen;
    let elapsed = t1.elapsed().as_secs_f64();
    let switches = sweep
        .rows
        .iter()
        .filter(|r| r.verdict == CensusVerdict::SwitchFound)
        .count();
    let artifact = mint_artifact(&sweep, &shared.weights_digest(), &cfg);
    let payload_len = verify_artifact(&artifact)
        .ok_or_else(|| anyhow::anyhow!("minted artifact failed its own BLAKE3 trailer"))?;
    let artifact_path = out.join("neuron_census.canonical");
    std::fs::write(&artifact_path, &artifact)?;
    let digest_hex: String = artifact[artifact.len() - 32..]
        .iter()
        .take(8)
        .map(|b| format!("{b:02x}"))
        .collect();

    println!(
        "[census] done: {} rows ({elapsed:.0}s, {:.2}/s effective) · SwitchFound {switches} · \
         artifact {} ({} B, payload {payload_len}, trailer {}){}",
        sweep.rows.len(),
        sweep.rows.len() as f64 / elapsed,
        artifact_path.display(),
        artifact.len(),
        digest_hex,
        order_digest
            .map(|d| format!("\n[census] order digest {d} — keep it: the resume binds it"))
            .unwrap_or_default(),
    );

    let mut ranked: Vec<_> = sweep.rows.iter().collect();
    ranked.sort_by(|a, b| {
        b.effect
            .partial_cmp(&a.effect)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    println!("[census] top-10 by effect (layer:column dose verdict effect band_mean):");
    for r in ranked.iter().take(10) {
        println!(
            "  L{:<2}:{:<5} dose {:.1} {:?} effect {:.6} band {:.6}",
            r.layer, r.column, r.best_dose, r.verdict, r.effect, r.band_mean,
        );
    }
    Ok(())
}

fn run_self_test() {
    let cfg = CensusConfig::default();
    match riir_infer_core::neuron_census_fixture::g1_receipt(&cfg) {
        Ok(r) => {
            println!("neuron-census G1 PASS (pre-registered bars: max(floor, 28×band))");
            println!("  planted column recovered rank-1: {}", r.top_column);
            println!("  effect        = {:.6}", r.effect);
            println!("  band mean     = {:.6}", r.band_mean);
            println!("  ratio         = {:.2} (bar 28.00)", r.ratio);
            println!("  false fires   = {} (pin 0)", r.false_fires);
            println!("  artifact len  = {} B (trailer verified)", r.artifact_len);
            println!("  leaderboard   = {:?}", r.leaderboard);
            println!(
                "  fixture seed  = {:#018x}",
                riir_infer_core::neuron_census_fixture::FIXTURE_SEED
            );
        }
        Err(e) => {
            eprintln!("neuron-census G1 FAIL: {e}");
            std::process::exit(1);
        }
    }
    match riir_infer_core::neuron_census_fixture::par_receipt(&cfg) {
        Ok(r) => {
            println!("neuron-census PAR PASS (parallel/serial twin gates)");
            println!("  rows equal serial bit-for-bit: {} rows", r.rows);
            println!(
                "  chunked resume artifact identical: {}",
                r.resume_identical
            );
            println!("  workers × chunk = {} × {}", r.workers, r.chunk);
        }
        Err(e) => {
            eprintln!("neuron-census PAR FAIL: {e}");
            std::process::exit(1);
        }
    }
    // The T4 screen-order gates (issue 1250) — only in a build carrying
    // the screen feature (the order machinery is feature-composed).
    #[cfg(feature = "readout_screen")]
    match riir_infer_core::neuron_census_fixture::order_receipt(&cfg) {
        Ok(r) => {
            println!("neuron-census ORDER PASS (screen-order gates)");
            println!(
                "  permutation deterministic + layer-grouped: {}",
                r.layer_grouped
            );
            println!("  ordered par == ordered serial bit-for-bit: {}", r.rows);
            println!("  ordered resume identical: {}", r.resume_identical);
            println!(
                "  wrong-screen resume refuses loud: {}",
                r.wrong_screen_refused
            );
            println!("  stop-at aborts at the target: {}", r.stopped_at_target);
        }
        Err(e) => {
            eprintln!("neuron-census ORDER FAIL: {e}");
            std::process::exit(1);
        }
    }
    // The T3 decoy-battery gate (issue 1241) — the canary through the
    // REAL scorer helpers on the fixture model.
    match riir_infer_core::neuron_census_fixture::t3_decoy_receipt() {
        Ok(r) => {
            println!("neuron-census T3-DECOY PASS (fixture canary gate)");
            println!("  chosen score  = {:.6}", r.chosen);
            println!("  site best     = {:.6}", r.site_best);
            println!("  direction best = {:.6}", r.direction_best);
            println!(
                "  separation    = {:+.6} (margin {:.4})",
                r.separation, r.margin
            );
            println!("  chosen passed the battery: {}", r.chosen_passed);
            println!("  decoy-as-chosen failed it (canary): {}", r.canary_failed);
        }
        Err(e) => {
            eprintln!("neuron-census T3-DECOY FAIL: {e}");
            std::process::exit(1);
        }
    }
    // The T4 consumption gate (issue 1241) — the prior-vs-blind
    // decision layer on the fixture surface, planted-ranking depth,
    // the typed negative, and scorer determinism.
    match riir_infer_core::neuron_census_fixture::t4_consume_receipt() {
        Ok(r) => {
            println!("neuron-census T4-CONSUME PASS (fixture consumption gate)");
            println!(
                "  prior depth   = {} (cost {})",
                r.prior_depth,
                r.prior_depth + 1
            );
            println!("  prior effect  = {:.6}", r.prior_effect);
            println!(
                "  blind passed  = {}/{} seeds · cost wins {}/{} · quality_ok {}",
                r.blind_passed, 4, r.cost_wins, 4, r.quality_ok
            );
            println!("  planted ranking verdict  = {}", r.goat);
            println!(
                "  flat ranking verdict     = {} (the typed negative)",
                r.flat_verdict
            );
            println!("  re-score bit-identical: {}", r.score_bit_identical);
        }
        Err(e) => {
            eprintln!("neuron-census T4-CONSUME FAIL: {e}");
            std::process::exit(1);
        }
    }
}

/// The T4 report posture: a completed ordered artifact + its screen →
/// the Leg-1 passes figure + the Leg-2 decile stats (report-only).
#[cfg(feature = "readout_screen")]
fn run_t4_report(
    artifact_path: &std::path::Path,
    screen_path: &std::path::Path,
    unordered_switches: usize,
    unordered_population: usize,
) -> anyhow::Result<()> {
    use riir_infer_core::neuron_census::t4_report;
    let artifact = std::fs::read(artifact_path)
        .with_context(|| format!("ordered artifact {}", artifact_path.display()))?;
    let screen = std::fs::read(screen_path)
        .with_context(|| format!("screen artifact {}", screen_path.display()))?;
    // The layer table comes from the artifact's own rows (the sweep was
    // full-table, so the max (layer, column) per layer is the width).
    let (_, rows) = riir_infer_core::neuron_census::parse_artifact(&artifact)?;
    let mut widths: std::collections::BTreeMap<u8, usize> = Default::default();
    for r in &rows {
        widths
            .entry(r.layer)
            .and_modify(|w| *w = (*w).max(r.column as usize + 1))
            .or_insert(r.column as usize + 1);
    }
    let layers: Vec<riir_infer_core::neuron_census::CensusLayer> = widths
        .into_iter()
        .map(|(layer, neurons)| riir_infer_core::neuron_census::CensusLayer { layer, neurons })
        .collect();
    let (leg1, leg2) = t4_report(
        &artifact,
        &screen,
        &layers,
        unordered_switches,
        unordered_population,
    )?;
    println!(
        "[t4] population {} · switches {} (unordered baseline: {unordered_switches}/{unordered_population})",
        leg2.population,
        rows.iter()
            .filter(|r| r.verdict == CensusVerdict::SwitchFound)
            .count(),
    );
    match leg1 {
        Some(passes) => {
            let ratio = passes as f64 / unordered_population as f64;
            println!(
                "[t4] LEG 1: the {unordered_switches}-th switch landed at sweep position {passes} → \
                 {:.1}% of the unordered passes (bar: ≤ 70.0% for the ≥30% savings) — {}",
                ratio * 100.0,
                if ratio <= 0.70 { "PASS" } else { "FAIL" }
            );
            println!(
                "[t4]         screen construction cost charged separately in the bench doc \
                 (one-time, ~630 s on the 1.95 M-unit screen ≈ 170 candidate-equivalents at the measured 0.27/s)"
            );
        }
        None => println!(
            "[t4] LEG 1: UNDECIDABLE — the artifact holds fewer switches than the unordered baseline"
        ),
    }
    println!(
        "[t4] LEG 2: top-decile {} units · {} switches · rate {:.5} vs overall {:.5} → ratio {:.2}× \
         (bar ≥ 2.0×) · LCL95 {:.2}× (bar > 1.0×) · support floor ≥ 30: {}",
        leg2.top_decile_n,
        leg2.top_decile_switches,
        leg2.top_decile_rate,
        leg2.overall_rate,
        leg2.ratio,
        leg2.lcl95_ratio,
        if leg2.top_decile_switches >= 30 {
            "MET"
        } else {
            "UNMET (UNDECIDED)"
        }
    );
    let l2_pass = leg2.ratio >= 2.0 && leg2.lcl95_ratio > 1.0 && leg2.top_decile_switches >= 30;
    println!(
        "[t4] LEG 2 verdict: {}",
        if l2_pass {
            "PASS"
        } else {
            "FAIL/UNDECIDED (see bars above)"
        }
    );
    Ok(())
}

fn print_help() {
    println!(
        "neuron-census — the Issue-1241 offline interventional neuron census\n\
         \n\
         USAGE:\n\
         \x20 neuron-census --self-test                        run the G1 + parallel/serial fixture gates\n\
         \x20 neuron-census --access-check <base> <chat>       the base-vs-chat switch-set set operation\n\
         \x20        [--noise-band X]                          (replicated / present-inert / noise-marginal;\n\
         \x20                                                  band default 1e-3 nats — Bench 1252 caveat)\n\
         \x20 neuron-census --mechanics-check --model <gguf>   the protocol gate on a real checkpoint\n\
         \x20        [--probe \"text\"] ...                      (band ≡ full bits, identity KL ≡ 0, dose\n\
         \x20                                                  monotone, digest canary)\n\
         \x20 neuron-census --model <gguf> [--out DIR]         the T2 sweep cell (KL observable,\n\
         \x20        [--threads N] [--chunk K] [--resume]      layer-band prefix cache, parallel workers;\n\
         \x20        [--abs-floor F] [--band-ratio R]          state dir + canonical artifact with BLAKE3\n\
         \x20        [--limit N]                               trailer; --limit is the smoke posture)\n\
         \x20        [--order-screen <rdmap2>]                 the T4 screen-ordered sweep (1250; needs\n\
         \x20                                                  a --features readout_screen build;\n\
         \x20                                                  refuses --layers/--limit)\n\
         \x20        [--max-confirmations N]                   stop new draws at N committed switches\n\
         \x20                                                  (the Leg-1 budget arm)\n\
         \x20 neuron-census --t4-report <artifact> <screen>    the T4 legs over a COMPLETED ordered
         \x20        [--t4-switches N] [--t4-population M]     sweep (report-only; needs the screen
         \x20                                                  feature build)
         \x20 neuron-census --decoy-validate --model <gguf>   the T3 decoy-battery cell (1241): the
         \x20        --base <artifact> --chat <artifact>       pair read's top candidates as TRUE
         \x20        [--floor-override F] [--candidates K]     weight writes over the frozen held-out
         \x20        [--margin F] [--state-dir DIR]            read; serial, per-candidate resumable;
         \x20        [--dry-run]                               dry-run = selection + mapping only
         \x20 neuron-census --consume-validate --model <gguf>  the T4 consumption cell (1241): the pinned
         \x20        --base <artifact>                         prior ranking vs seeded blind site search
         \x20        [--state-dir DIR] [--dry-run]             on the same scorer; the GOAT Pareto bar;
         \x20                                                  serial, per-unit resumable
         \n\
         The lane is opt-in (`neuron_census` feature), offline by construction, and never
         touches a serving path."
    );
}
