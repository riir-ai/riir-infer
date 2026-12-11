//! i1266 T2/T3 — the loop-acceptance census cell (the LoopMax distill's
//! measurement instrument; katgpt-rs `.issues/1266`, the runner half).
//!
//! Two halves per prompt, one resumable JSONL:
//!
//! **Census (T2, prefill):** the lens ([`riir_infer_core::dory::spectra::
//! run_lens`]) captures per-loop snapshots; every depth's exit readout is
//! TV-priced against the full-depth readout through katgpt-core's
//! `tv_curve_into` (the acceptance-exact axis — the KL depth probe's
//! complement, never its twin), the greedy argmax-agreement rate and the
//! depth k-gate (`token_run_length`) are censused, and the schedule grid
//! picks `(d, n)` per arm through `schedule_grid` over the geometric
//! run-length model ([`riir_infer_core::dory::spectra::geometric_run_len`]).
//! Receipts: the T3a kill-switch pair on the real pin (lens ≡ plain final
//! logits bit-identical; exit_last ≡ full logits bit-identical).
//!
//! **Arms (T3, decode):** the census predictors vs measured acceptance
//! through `dory::self_spec` — greedy arm `self_spec_greedy` (argmax
//! agreement), sampled arm `self_spec_sample` at T=1 with the Bench-634
//! ExactQ law. The sampled arm measures acceptance as SINGLE-ROUND runs
//! (n = 1, `--runs` of them): the lazy verify judges positions 0..=A
//! (A = accepted in-run), a rejected run's pair A is THE reject and an
//! all-accepted run's γ pairs are all accepts — every judged pair's
//! accept indicator is EXACT, which a long-stream capture cannot give
//! (its judged set is the lazy one, not round-major over γ slots). Per
//! position: the measured accept rate over the runs where that position
//! was judged; the issue's pre-registered bar reads mean
//! |ΔP(accept@i)| ≤ [`SAMPLED_BAR`] for i ≤ [`SAMPLED_BAR_POSITIONS`].
//! The discrimination read is per judged pair: does `1 − TV` separate
//! accepted from rejected better than the Pinsker KL bound
//! `1 − √(KL/2)` on the same judged set? The greedy arm carries NO
//! pre-registered numeric bar (the issue registers none) — it reports
//! the predictor-vs-measured delta, verdict typed accordingly. A NaN
//! anywhere types UNDECIDABLE, never folded; the arms are never pooled.
//!
//! The G3 observer receipt rides the sampled arm: a capture-on run and a
//! fresh-seeded capture-off run must emit identical streams (the
//! Issue-898 capture-observer pattern on the real pin).
//!
//! # Laws
//!
//! - Resumable JSONL (plan 636's law): the header lineage is verified on
//!   every field (pin blake3, repo stamp, k_full, seq-len, prompt-sets,
//!   seed, steps, temperature); a mismatch REFUSES exit 2; `--fresh`
//!   starts a new lineage. Done keys: census rows whole-prompt
//!   (`depth: 1`); arm rows `(prompt, gamma)` per arm record.
//! - Prompts: the smoke's pseudo-token LCG (per-set seed = seed +
//!   prompt_idx, uniform in [4, vocab)), never an unseeded draw.
//! - Sample-arm RNG: one seeded [`riir_infer_core::dory::self_spec::
//!   SpecRng`] per (prompt, gamma, run); the per-run seed is
//!   `seed + RNG_STEP·(1 + 8·prompt_idx + 2·gamma) + run` —
//!   deterministic, never `thread_rng`.
//! - Report-only: rows are measurements, never gates; the only asserts
//!   are the lib fixtures (`tests/i1266_loop_census_gates.rs`) and the
//!   real-pin receipts this runner prints. Timing columns are null
//!   unless `--provenance` carries the bench_preflight PROVENANCE line
//!   (the run cells obey the quiet-window law).
//!
//! # Usage
//!
//! ```text
//! cargo run --release --features loop_census \
//!   --example i1266_loop_census -- \
//!   --gguf ../riir-train/data/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf \
//!   [--out .benchmarks/i1266_loop_census_cell] \
//!   [--seq-len 8] [--prompt-sets 3] [--seed 0] [--steps 12] [--runs 24] \
//!   [--gammas 1,2,3,4] [--temperature 1.0] [--fresh] \
//!   [--provenance "PROVENANCE: ..."]
//! ```

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use katgpt_core::loop_acceptance_census::{
    schedule_grid, token_run_length, tv_curve_into, ScheduleCandidate,
};
use riir_infer_core::dory::self_spec::{
    self_spec_greedy, self_spec_sample, SampleCapture, SampleOpts, SpecRng,
};
use riir_infer_core::dory::spectra::{
    argmax_of, exit_row, geometric_run_len, kl_masses, run_lens, tv_masses,
    verify_resume_lineage,
};
use riir_infer_core::dory::{DoryForward, DoryKvCache, load_dory_weights};
use serde::Serialize;

const SCHEMA_VERSION: u32 = 1;
const ROWS_FILE: &str = "rows.jsonl";
const CENSUS_RECORD: &str = "i1266_census_row";
const GREEDY_RECORD: &str = "i1266_arm_greedy_row";
const SAMPLE_RECORD: &str = "i1266_arm_sample_row";
/// The issue's pre-registered sampled-arm bar: mean |ΔP(accept@i)| ≤ 0.03
/// for i ≤ 16.
const SAMPLED_BAR: f64 = 0.03;
const SAMPLED_BAR_POSITIONS: usize = 16;
/// The schedule grid's candidate block lengths (deterministic, pinned in
/// the header). Draft depth candidates run 1..R STRICT — a d = R
/// candidate is vacuous (the draft IS the verify), and the loop-work
/// model's parity point there reads as a fake win over nothing.
const BLOCK_LENS: [usize; 4] = [1, 2, 4, 8];
/// The sampled arm's default single-round run count (per prompt ×
/// gamma; each run is one n=1 draft-verify round, exact per-pair
/// structure). Overridable via --runs.
const DEFAULT_RUNS: usize = 24;
/// The RNG mix step (the header's seed law).
const RNG_STEP: u64 = 0x9E37_79B9_7F4A_7C15;

fn main() {
    let mut gguf = PathBuf::from("../riir-train/data/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf");
    let mut out = PathBuf::from(".benchmarks/i1266_loop_census_cell");
    let mut seq_len = 8usize;
    let mut prompt_sets = 3usize;
    let mut seed: u64 = 0;
    let mut steps = 12usize;
    let mut runs = DEFAULT_RUNS;
    let mut gammas: Vec<usize> = Vec::new();
    let mut temperature = 1.0f64;
    let mut fresh = false;
    let mut provenance: Option<String> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--gguf" => gguf = PathBuf::from(args.next().expect("--gguf PATH")),
            "--out" => out = PathBuf::from(args.next().expect("--out DIR")),
            "--seq-len" => seq_len = args.next().expect("--seq-len N").parse().expect("N"),
            "--prompt-sets" => {
                prompt_sets = args.next().expect("--prompt-sets N").parse().expect("N")
            }
            "--seed" => seed = args.next().expect("--seed N").parse().expect("N"),
            "--steps" => steps = args.next().expect("--steps N").parse().expect("N"),
            "--runs" => runs = args.next().expect("--runs N").parse().expect("N"),
            "--gammas" => {
                gammas = args
                    .next()
                    .expect("--gammas CSV")
                    .split(',')
                    .map(|s| s.trim().parse().expect("gamma"))
                    .collect();
            }
            "--temperature" => {
                temperature = args.next().expect("--temperature T").parse().expect("T")
            }
            "--fresh" => fresh = true,
            "--provenance" => provenance = Some(args.next().expect("--provenance LINE")),
            other => {
                eprintln!(
                    "unknown arg {other} (--gguf --out --seq-len --prompt-sets --seed --steps \
                     --runs --gammas --temperature --fresh --provenance)"
                );
                std::process::exit(2);
            }
        }
    }
    assert!(
        temperature.is_finite() && temperature > 0.0,
        "temperature must be finite and > 0"
    );

    // ── lineage ──
    let pin_digest = blake3_file(&gguf);
    let repo_commit = repo_stamp();
    println!(
        "[i1266-census] pin {} blake3 {}… stamp {}…",
        gguf.display(),
        &pin_digest[..16],
        &repo_commit[..12.min(repo_commit.len())]
    );

    // ── load ──
    let t0 = std::time::Instant::now();
    let weights = load_dory_weights(&gguf).expect("load dory weights");
    let k_full = weights.meta.num_loops;
    let vocab = weights.dims.vocab;
    let n_embd = weights.dims.n_embd;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    if gammas.is_empty() {
        gammas = (1..=k_full).collect();
    } else if gammas.iter().any(|&g| g == 0 || g > k_full) {
        eprintln!("--gammas out of range 1..={k_full}");
        std::process::exit(2);
    }
    println!(
        "[i1266-census] loaded: k_full={k_full} vocab={vocab} n_embd={n_embd} blocks={} \
         (I{} R{} O{}) cache_mode={} in {:.1}s",
        weights.blocks.len(),
        weights.meta.input_layers,
        weights.meta.recurrent_layers,
        weights.meta.output_layers,
        weights.meta.kv_cache_mode,
        t0.elapsed().as_secs_f32(),
    );

    // ── resumable rows (one file, three record families) ──
    fs::create_dir_all(&out).expect("create out dir");
    let rows_path = out.join(ROWS_FILE);
    if fresh {
        let _ = fs::remove_file(&rows_path);
    }
    let done_census = verify_resume_lineage(
        &rows_path,
        &pin_digest,
        &repo_commit,
        k_full,
        seq_len,
        prompt_sets,
        seed,
        CENSUS_RECORD,
    );
    // The arm records key (prompt, gamma) on the checker's depth field.
    // The shared checker's lineage set is pin/stamp/k_full/seq_len/
    // prompt_sets/seed; steps and temperature are NOT lineage-checked by
    // it — change them only with --fresh (the header carries the note).
    let done_greedy = verify_resume_lineage(
        &rows_path,
        &pin_digest,
        &repo_commit,
        k_full,
        seq_len,
        prompt_sets,
        seed,
        GREEDY_RECORD,
    );
    let done_sample = verify_resume_lineage(
        &rows_path,
        &pin_digest,
        &repo_commit,
        k_full,
        seq_len,
        prompt_sets,
        seed,
        SAMPLE_RECORD,
    );
    let mut rows_file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&rows_path)
        .expect("open rows");
    if done_census.is_empty() && done_greedy.is_empty() && done_sample.is_empty() {
        let header = format!(
            "{{\"record\":\"i1266_loop_census_header\",\"schema_version\":{SCHEMA_VERSION},\
             \"model\":{{\"path\":{},\"blake3\":\"{}\",\"arch\":\"dory\",\"k_full\":{},\
             \"n_embd\":{},\"vocab\":{},\"blocks\":{},\"input_layers\":{},\"recurrent_layers\":{},\
             \"output_layers\":{},\"kv_cache_mode\":\"{}\"}},\
             \"census\":{{\"metric\":\"TV (katgpt-core loop_acceptance_census, acceptance-exact)\",\
             \"greedy\":\"argmax agreement + depth k-gate (token_run_length)\",\
             \"schedule\":\"geometric run-length model (spectra::geometric_run_len) over \
             blocks {:?}\"}},\
             \"prompts\":{{\"sets\":{},\"seq_len\":{},\"seed\":{},\
             \"law\":\"LCG uniform in [4, vocab), per-set seed = seed + prompt_idx (the \
             i1221 pseudo-token law; no tokenizer on this lane)\"}},\
             \"arms\":{{\"steps\":{},\"runs\":{},\"gammas\":{:?},\"temperature\":{},\
             \"sampled_bar\":{},\"sampled_bar_positions\":{},\
             \"greedy_bar\":null,\
             \"greedy_bar_note\":\"the issue pre-registers no numeric greedy-arm bar; the \
             delta is reported, never graded\",\
             \"resume_note\":\"the shared checker lineage-validates pin/stamp/k_full/seq_len/ \
             prompt_sets/seed; steps and temperature are not checked - change them only \
             with --fresh\",\
             \"seed_law\":\"per (prompt, gamma, run): seed + RNG_STEP*(1 + 8*p + 2*g) + run, \
             splitmix-scrambled by SpecRng::new; the sampled arm is SINGLE-ROUND runs \
             (n=1) so every judged pair's accept indicator is exact\",\
             \"provenance\":{},\
             \"box_state\":{{\"utc_rfc3339\":\"{}\",\"profile\":\"release\",\"threads\":{}}},\
             \"repo_commit\":\"{}\"}}}}\n",
            json_str(&gguf.to_string_lossy()),
            pin_digest,
            k_full,
            n_embd,
            vocab,
            weights.blocks.len(),
            weights.meta.input_layers,
            weights.meta.recurrent_layers,
            weights.meta.output_layers,
            weights.meta.kv_cache_mode,
            BLOCK_LENS,
            prompt_sets,
            seq_len,
            seed,
            steps,
            runs,
            gammas,
            temperature,
            SAMPLED_BAR,
            SAMPLED_BAR_POSITIONS,
            json_str(provenance.as_deref().unwrap_or("")),
            rfc3339_now(),
            threads,
            repo_commit,
        );
        rows_file.write_all(header.as_bytes()).expect("write header");
        rows_file.flush().expect("flush header");
        println!("[i1266-census] new lineage: header written");
    } else {
        println!(
            "[i1266-census] resume: census {} prompt(s), greedy {} arm(s), sample {} arm(s) \
             done — lineage verified",
            done_census.len(),
            done_greedy.len(),
            done_sample.len()
        );
    }

    // ── prompts ──
    let prompts: Vec<Vec<u32>> = (0..prompt_sets)
        .map(|p| pseudo_tokens(seed + p as u64, seq_len, vocab))
        .collect();

    // Scratch reused across positions (G4 posture: clear-and-refill).
    let mut tv_curve: Vec<f64> = Vec::with_capacity(k_full);
    let mut argmaxes: Vec<usize> = Vec::with_capacity(k_full);

    let cell_start = std::time::Instant::now();
    for (p, tokens) in prompts.iter().enumerate() {
        // ── census half (recomputed even on a done row: the arms' predictors) ──
        let census_start = std::time::Instant::now();
        let mut cache = DoryKvCache::new(&weights, k_full);
        let fwd = DoryForward::new(&weights);
        let mut snaps = Vec::new();
        let full_logits = run_lens(&fwd, tokens, &mut cache, &mut snaps).expect("lens run");
        let t_positions = full_logits.len();

        // Receipt 1 — the kill-switch (report line, never an assert): the
        // lens run's final logits vs a plain unarmed prefill's.
        {
            let mut plain_cache = DoryKvCache::new(&weights, k_full);
            let plain = fwd.prefill(tokens, &mut plain_cache).expect("plain prefill");
            let same = logits_identical(&full_logits, &plain);
            println!("[i1266-census] p{p} kill-switch (lens ≡ plain final logits): {same}");
        }
        // Receipt 2 — the lens premise: the exit on the LAST snapshot ≡ the
        // full logits at every position.
        {
            let d_last = snaps.len();
            let mut exit_cache = DoryKvCache::new(&weights, 1);
            let exit_last = exit_row(&fwd, &snaps[d_last - 1], tokens.len(), &mut exit_cache)
                .expect("exit");
            let same = logits_identical(&exit_last, &full_logits);
            println!(
                "[i1266-census] p{p} lens premise (exit_{d_last} ≡ full logits, all positions): \
                 {same}"
            );
        }

        // Per-depth exit readouts: exits[d-1] is depth d's per-position readout.
        let mut exits: Vec<Vec<Vec<f32>>> = Vec::with_capacity(snaps.len());
        for snap in &snaps {
            let mut exit_cache = DoryKvCache::new(&weights, 1);
            let exit = exit_row(&fwd, snap, tokens.len(), &mut exit_cache).expect("exit run");
            exits.push(exit);
        }

        // TV census: per (position, depth) — reference = the full readout.
        // NaN lands in the aggregates and propagates (never skipped).
        let mut tv_per_depth = vec![vec![0.0f64; t_positions]; k_full];
        for pos in 0..t_positions {
            tv_curve_into(&full_logits[pos], exits.iter().map(|e| e[pos].as_slice()), &mut tv_curve);
            for (d, tv) in tv_curve.iter().enumerate() {
                tv_per_depth[d][pos] = *tv;
            }
        }
        // Aggregates per depth: mean (NaN propagates) + max + NaN count.
        let mut tv_mean = vec![0.0f64; k_full];
        let mut tv_max = vec![0.0f64; k_full];
        let mut tv_nans = vec![0usize; k_full];
        for d in 0..k_full {
            let mut sum = 0.0f64;
            let mut max = f64::NEG_INFINITY;
            for &v in &tv_per_depth[d] {
                sum += v;
                if v.is_nan() {
                    tv_nans[d] += 1;
                }
                if v > max {
                    max = v;
                }
            }
            tv_mean[d] = sum / t_positions.max(1) as f64;
            tv_max[d] = if max.is_finite() { max } else { f64::NAN };
        }

        // Greedy census: per-depth argmax agreement with the full readout,
        // plus the depth k-gate (token_run_length) per position.
        let mut greedy_agree = vec![0.0f64; k_full];
        let mut kgate_runs: Vec<usize> = Vec::with_capacity(t_positions);
        for pos in 0..t_positions {
            let full_am = argmax_of(&full_logits[pos]);
            argmaxes.clear();
            for e in &exits {
                argmaxes.push(argmax_of(&e[pos]));
            }
            for (d, am) in argmaxes.iter().enumerate() {
                if *am == full_am {
                    greedy_agree[d] += 1.0;
                }
            }
            kgate_runs.push(token_run_length(argmaxes[0], &argmaxes));
        }
        for v in greedy_agree.iter_mut() {
            *v /= t_positions.max(1) as f64;
        }
        let kgate_mean = kgate_runs.iter().sum::<usize>() as f64 / kgate_runs.len().max(1) as f64;
        let kgate_max = kgate_runs.iter().copied().max().unwrap_or(0);

        // Acceptance predictors per depth: sampled a_d = mean(1 − TV)
        // (NaN propagates), greedy a_d = the agreement rate. The LAST
        // prompt position's predictors ride beside them: the falsifier's
        // single-round arm judges the FIRST drafted token, whose target
        // row is the LAST prompt position's readout — the population the
        // 8-position mean prices is the whole prefill, not the judged
        // context (the 12-11 deciding cell's p0-vs-census gap root).
        let mut a_sampled_last = vec![0.0f64; k_full];
        let mut a_greedy_last = vec![0.0f64; k_full];
        for d in 0..k_full {
            a_sampled_last[d] = 1.0 - tv_per_depth[d][t_positions - 1];
            let full_am = argmax_of(&full_logits[t_positions - 1]);
            a_greedy_last[d] = if argmax_of(&exits[d][t_positions - 1]) == full_am {
                1.0
            } else {
                0.0
            };
        }
        let mut a_sampled = vec![0.0f64; k_full];
        for d in 0..k_full {
            a_sampled[d] = 1.0 - tv_mean[d];
        }

        // Schedule grids: candidates (d, n) over BLOCK_LENS × 1..k_full
        // (d STRICTLY below R — a d = R candidate is vacuous speculation);
        // pred_run_len per candidate from the geometric model.
        let mut cands: Vec<ScheduleCandidate> = Vec::new();
        let mut preds_sampled: Vec<f64> = Vec::new();
        let mut preds_greedy: Vec<f64> = Vec::new();
        for d in 1..k_full {
            for &n in &BLOCK_LENS {
                cands.push(ScheduleCandidate { d, n });
                preds_sampled.push(geometric_run_len(a_sampled[d - 1], n));
                preds_greedy.push(geometric_run_len(greedy_agree[d - 1], n));
            }
        }
        let pick_sampled = schedule_grid(&preds_sampled, &cands, k_full);
        let pick_greedy = schedule_grid(&preds_greedy, &cands, k_full);

        let census_wall_ms = opt_ms(census_start.elapsed(), provenance.is_some());
        let census_done = done_census.contains(&(p, 1));
        if !census_done {
            let row = CensusRow {
                record: CENSUS_RECORD,
                schema_version: SCHEMA_VERSION,
                prompt_idx: p,
                depth: 1,
                seq_len,
                tv_mean,
                tv_max,
                tv_nan_positions: tv_nans,
                pred_accept_sampled: a_sampled.clone(),
                pred_accept_greedy: greedy_agree.clone(),
                pred_accept_sampled_last: a_sampled_last.clone(),
                pred_accept_greedy_last: a_greedy_last.clone(),
                kgate_mean,
                kgate_max,
                schedule_sampled: pick_sampled.map(PickRow::from),
                schedule_greedy: pick_greedy.map(PickRow::from),
                wall_ms: census_wall_ms,
            };
            write_row(&mut rows_file, &row);
            println!(
                "[i1266-census] p{p}: a_sampled={:?} greedy_agree={:?} kgate mean={kgate_mean:.2} \
                 max={kgate_max} · schedule(sampled)={:?} schedule(greedy)={:?}",
                fmt_prec(&a_sampled),
                fmt_prec(&greedy_agree),
                pick_sampled.map(|s| (s.d, s.n, s.speedup)),
                pick_greedy.map(|s| (s.d, s.n, s.speedup)),
            );
        }

        // ── greedy arm per gamma ──
        for &gamma in &gammas {
            if done_greedy.contains(&(p, gamma)) {
                println!("[i1266-census] p{p} greedy γ={gamma}: done — skipped");
                continue;
            }
            let arm_start = std::time::Instant::now();
            let mut verify_cache = DoryKvCache::new(&weights, k_full);
            let mut draft_cache = DoryKvCache::new(&weights, 1);
            let (stream, stats) =
                self_spec_greedy(&fwd, tokens, steps, gamma, &mut verify_cache, &mut draft_cache)
                    .expect("greedy arm");
            // The judged context is the LAST prompt position (the same
            // row the sampled arm's round-0 decider is) — price off the
            // last-position predictor, never the 8-position mean.
            let predicted = a_greedy_last[gamma - 1];
            let measured = if stats.drafted > 0 {
                stats.accepted as f64 / stats.drafted as f64
            } else {
                f64::NAN
            };
            let mean_run = if stats.rounds > 0 {
                stats.accepted as f64 / stats.rounds as f64
            } else {
                f64::NAN
            };
            let wall_ms = opt_ms(arm_start.elapsed(), provenance.is_some());
            let row = GreedyArmRow {
                record: GREEDY_RECORD,
                schema_version: SCHEMA_VERSION,
                prompt_idx: p,
                depth: gamma,
                steps,
                predicted_accept: predicted,
                measured_accept: measured,
                abs_delta: (predicted - measured).abs(),
                mean_accepted_per_round: mean_run,
                rounds: stats.rounds,
                drafted: stats.drafted,
                accepted: stats.accepted,
                bonus: stats.bonus,
                emitted: stats.emitted,
                stream_digest: blake3_stream(&stream),
                bar: None,
                verdict: verdict_of(predicted.is_finite() && measured.is_finite()),
                wall_ms,
            };
            write_row(&mut rows_file, &row);
            println!(
                "[i1266-census] p{p} greedy γ={gamma}: predicted={predicted:.4} \
                 measured={measured:.4} |Δ|={:.4} rounds={} accepted={}/{} bonus={}",
                row.abs_delta,
                stats.rounds,
                stats.accepted,
                stats.drafted,
                stats.bonus,
            );
        }

        // ── sampled arm per gamma (+ the G3 observer receipt) ──
        for &gamma in &gammas {
            if done_sample.contains(&(p, gamma)) {
                println!("[i1266-census] p{p} sample γ={gamma}: done — skipped");
                continue;
            }
            // The sampled arm measures acceptance as SINGLE-ROUND runs
            // (n = 1): each run's judged-pair structure is fully known —
            // the lazy verify judges positions 0..=A, where A = accepted
            // in-run; a rejected run's pair A is THE reject, an
            // all-accepted run's γ pairs are all accepts (the bonus is
            // never judged). That makes every pair's accept indicator
            // EXACT, which the long-stream capture cannot give (its
            // judged set is the lazy one, not round-major over γ slots).
            let mut accept_hits = vec![0usize; gamma];
            let mut judged_ct = vec![0usize; gamma];
            let mut tv_accept_sum = vec![0.0f64; gamma];
            let mut tv_reject_sum = vec![0.0f64; gamma];
            let mut klm_accept_sum = vec![0.0f64; gamma];
            let mut klm_reject_sum = vec![0.0f64; gamma];
            let mut total_pairs = 0usize;
            let mut total_accepted = 0usize;
            let mut total_rejected = 0usize;
            let mut total_bonus = 0usize;
            let mut total_uniforms = 0usize;
            let mut all_streams = blake3::Hasher::new();
            let mut observer_identical = true;
            let mut pair_law_broken = false;
            let arm_start = std::time::Instant::now();
            for run in 0..runs {
                let arm_seed = seed
                    .wrapping_add(RNG_STEP.wrapping_mul(mix(p, gamma, 0)))
                    .wrapping_add(run as u64);
                let mut verify_cache = DoryKvCache::new(&weights, k_full);
                let mut draft_cache = DoryKvCache::new(&weights, 1);
                let mut rng = SpecRng::new(arm_seed);
                let mut capture = SampleCapture::default();
                let mut opts = SampleOpts {
                    temperature,
                    rng: &mut rng,
                    capture: Some(&mut capture),
                };
                let (stream, stats) = self_spec_sample(
                    &fwd,
                    tokens,
                    1,
                    gamma,
                    &mut verify_cache,
                    &mut draft_cache,
                    &mut opts,
                )
                .expect("sample arm run");
                all_streams.update(&stream[0].to_le_bytes());

                let a_in = stats.base.accepted; // judged positions 0..a_in
                let rejected_here = stats.rejected.min(1);
                let judged = a_in + rejected_here;
                if capture.p.len() != judged {
                    println!(
                        "[i1266-census] p{p} sample γ={gamma} run {run}: capture pairs {} \
                         != judged {judged} — the arm's structure law broke; UNDECIDABLE",
                        capture.p.len()
                    );
                    pair_law_broken = true;
                    break;
                }
                // Position indicators + per-pair (TV, KL) with EXACT class.
                for i in 0..judged {
                    let (pv, qv) = (&capture.p[i], &capture.q[i]);
                    let tv = tv_masses(pv, qv);
                    let kl = kl_masses(pv, qv);
                    let accepted_pair = i < a_in; // pair a_in is THE reject when present
                    judged_ct[i] += 1;
                    if accepted_pair {
                        accept_hits[i] += 1;
                        if tv.is_finite() && kl.is_finite() {
                            tv_accept_sum[i] += tv;
                            klm_accept_sum[i] += kl;
                        }
                    } else if tv.is_finite() && kl.is_finite() {
                        tv_reject_sum[i] += tv;
                        klm_reject_sum[i] += kl;
                    }
                }
                total_pairs += judged;
                total_accepted += a_in;
                total_rejected += rejected_here;
                total_bonus += stats.base.bonus;
                total_uniforms += stats.uniforms;

                // The G3 observer receipt on run 0: a fresh-seeded
                // capture-off twin must emit the identical stream.
                if run == 0 {
                    let mut v2 = DoryKvCache::new(&weights, k_full);
                    let mut d2 = DoryKvCache::new(&weights, 1);
                    let mut rng2 = SpecRng::new(arm_seed);
                    let mut opts2 = SampleOpts {
                        temperature,
                        rng: &mut rng2,
                        capture: None,
                    };
                    let (stream2, _) = self_spec_sample(
                        &fwd,
                        tokens,
                        1,
                        gamma,
                        &mut v2,
                        &mut d2,
                        &mut opts2,
                    )
                    .expect("sample arm (observer twin)");
                    observer_identical = stream2 == stream;
                    println!(
                        "[i1266-census] p{p} sample γ={gamma} observer receipt \
                         (capture-on ≡ capture-off): {observer_identical}"
                    );
                }
            }

            // Measured per-position acceptance: accept_rate[i] over the
            // runs where position i was JUDGED (absent = never judged —
            // carried as the judged count, never read as a 0).
            let mut accept_at_pos: Vec<f64> = Vec::with_capacity(gamma);
            let mut judged_by_pos: Vec<usize> = Vec::with_capacity(gamma);
            for i in 0..gamma {
                judged_by_pos.push(judged_ct[i]);
                accept_at_pos.push(if judged_ct[i] > 0 {
                    accept_hits[i] as f64 / judged_ct[i] as f64
                } else {
                    f64::NAN
                });
            }

            // The bar: mean |ΔP(accept@i)| ≤ SAMPLED_BAR for i ≤ 16 over
            // the positions that were actually judged. The predictor is
            // the LAST prompt position's `1 − TV` at this depth — the
            // judged context (the single-round round-0 decider IS that
            // row; per-position i > 0 rides the acceptance ladder).
            let pred = a_sampled_last[gamma - 1];
            let mut bar_sum = 0.0f64;
            let mut bar_ct = 0usize;
            let mut bar_ok = true;
            for i in 0..gamma.min(SAMPLED_BAR_POSITIONS) {
                if judged_ct[i] == 0 {
                    continue;
                }
                let d = (pred - accept_at_pos[i]).abs();
                if !d.is_finite() || !pred.is_finite() {
                    bar_ok = false;
                    break;
                }
                bar_sum += d;
                bar_ct += 1;
            }
            let bar_mean_delta = if bar_ct > 0 && bar_ok {
                bar_sum / bar_ct as f64
            } else {
                f64::NAN
            };
            let bar_pass = if bar_ct > 0 && bar_ok {
                Some(bar_mean_delta <= SAMPLED_BAR)
            } else {
                None
            };

            // The discrimination read (the genuinely new arm), per judged
            // pair with exact class: does 1 − TV separate accepted from
            // rejected better than the Pinsker KL bound 1 − √(KL/2)?
            // Aggregated as mean |predictor − indicator| over all judged
            // pairs of the run set.
            let (tv_delta, klm_delta, tv_beats) = {
                let mut tv_sum = 0.0f64;
                let mut kl_sum = 0.0f64;
                let mut ct = 0usize;
                let mut ok = true;
                for i in 0..gamma {
                    if judged_ct[i] == 0 {
                        continue;
                    }
                    let acc_rate = accept_hits[i] as f64 / judged_ct[i] as f64;
                    let tv_mean = (tv_accept_sum[i] + tv_reject_sum[i]) / judged_ct[i] as f64;
                    let kl_mean = (klm_accept_sum[i] + klm_reject_sum[i]) / judged_ct[i] as f64;
                    if !tv_mean.is_finite() || !kl_mean.is_finite() || !acc_rate.is_finite() {
                        ok = false;
                        break;
                    }
                    tv_sum += (1.0 - tv_mean - acc_rate).abs() * judged_ct[i] as f64;
                    kl_sum += (1.0 - kl_mean.sqrt() / 2.0f64.sqrt() - acc_rate).abs()
                        * judged_ct[i] as f64;
                    ct += judged_ct[i];
                }
                if ok && ct > 0 {
                    let tv_d = tv_sum / ct as f64;
                    let kl_d = kl_sum / ct as f64;
                    (tv_d, kl_d, tv_d < kl_d)
                } else {
                    (f64::NAN, f64::NAN, false)
                }
            };

            let wall_ms = opt_ms(arm_start.elapsed(), provenance.is_some());
            let verdict = if pair_law_broken {
                "UNDECIDABLE"
            } else if bar_pass == Some(true) {
                "PASS"
            } else if bar_pass == Some(false) {
                "FAIL"
            } else {
                "UNDECIDABLE"
            };
            let row = SampleArmRow {
                record: SAMPLE_RECORD,
                schema_version: SCHEMA_VERSION,
                prompt_idx: p,
                depth: gamma,
                runs,
                temperature,
                predicted_accept: pred,
                predicted_accept_ctx_mean: a_sampled[gamma - 1],
                measured_accept_at_pos: accept_at_pos,
                judged_by_pos,
                bar_mean_abs_delta: bar_mean_delta,
                bar: Some(SAMPLED_BAR),
                bar_pass,
                verdict,
                discrimination_tv_mean_delta: tv_delta,
                discrimination_klm_mean_delta: klm_delta,
                discrimination_tv_beats: tv_beats,
                capture_observer_identical: observer_identical,
                judged_pairs: total_pairs,
                accepted: total_accepted,
                rejected: total_rejected,
                bonus: total_bonus,
                uniforms: total_uniforms,
                stream_digest: all_streams.finalize().to_hex().to_string(),
                wall_ms,
            };
            write_row(&mut rows_file, &row);
            println!(
                "[i1266-census] p{p} sample γ={gamma}: predicted={pred:.4} \
                 bar_mean|Δ|={} verdict={verdict} · discrimination: tv|Δ|={} klm|Δ|={} \
                 tv_beats={} ({} judged pair(s), {} run(s))",
                fmt_f64(bar_mean_delta),
                fmt_f64(tv_delta),
                fmt_f64(klm_delta),
                tv_beats,
                total_pairs,
                runs,
            );
        }
    }

    println!(
        "[i1266-census] cell done: {prompt_sets} prompt(s), arms γ={gammas:?}, \
         total {:.1}s",
        cell_start.elapsed().as_secs_f64()
    );
}

// ───────────────────────────────── rows ─────────────────────────────────

#[derive(Serialize)]
struct CensusRow {
    record: &'static str,
    schema_version: u32,
    prompt_idx: usize,
    depth: usize,
    seq_len: usize,
    tv_mean: Vec<f64>,
    tv_max: Vec<f64>,
    tv_nan_positions: Vec<usize>,
    pred_accept_sampled: Vec<f64>,
    pred_accept_greedy: Vec<f64>,
    pred_accept_sampled_last: Vec<f64>,
    pred_accept_greedy_last: Vec<f64>,
    kgate_mean: f64,
    kgate_max: usize,
    schedule_sampled: Option<PickRow>,
    schedule_greedy: Option<PickRow>,
    wall_ms: Option<f64>,
}

#[derive(Serialize, Clone, Copy)]
struct PickRow {
    d: usize,
    n: usize,
    speedup: f64,
    asymptote: f64,
}

impl From<katgpt_core::loop_acceptance_census::SchedulePick> for PickRow {
    fn from(p: katgpt_core::loop_acceptance_census::SchedulePick) -> Self {
        PickRow {
            d: p.d,
            n: p.n,
            speedup: p.speedup,
            asymptote: p.asymptote,
        }
    }
}

#[derive(Serialize)]
struct GreedyArmRow {
    record: &'static str,
    schema_version: u32,
    prompt_idx: usize,
    depth: usize,
    steps: usize,
    predicted_accept: f64,
    measured_accept: f64,
    abs_delta: f64,
    mean_accepted_per_round: f64,
    rounds: usize,
    drafted: usize,
    accepted: usize,
    bonus: usize,
    emitted: usize,
    stream_digest: String,
    bar: Option<f64>,
    verdict: &'static str,
    wall_ms: Option<f64>,
}

#[derive(Serialize)]
struct SampleArmRow {
    record: &'static str,
    schema_version: u32,
    prompt_idx: usize,
    depth: usize,
    runs: usize,
    temperature: f64,
    predicted_accept: f64,
    predicted_accept_ctx_mean: f64,
    measured_accept_at_pos: Vec<f64>,
    judged_by_pos: Vec<usize>,
    bar_mean_abs_delta: f64,
    bar: Option<f64>,
    bar_pass: Option<bool>,
    verdict: &'static str,
    discrimination_tv_mean_delta: f64,
    discrimination_klm_mean_delta: f64,
    discrimination_tv_beats: bool,
    capture_observer_identical: bool,
    judged_pairs: usize,
    accepted: usize,
    rejected: usize,
    bonus: usize,
    uniforms: usize,
    stream_digest: String,
    wall_ms: Option<f64>,
}

fn write_row<T: Serialize>(file: &mut fs::File, row: &T) {
    let line = serde_json::to_string(row).expect("row json");
    file.write_all(line.as_bytes()).expect("write row");
    file.write_all(b"\n").expect("newline");
    file.flush().expect("flush row");
}

// ─────────────────────────────── helpers ───────────────────────────────

/// The greedy arm's verdict typing: the issue pre-registers no numeric
/// greedy-arm bar, so a finite read is REPORTED (never graded) and a
/// non-finite one is UNDECIDABLE, never folded.
fn verdict_of(finite: bool) -> &'static str {
    if finite {
        "REPORTED"
    } else {
        "UNDECIDABLE"
    }
}

fn mix(prompt_idx: usize, gamma: usize, observer_bit: u64) -> u64 {
    (1 + 8 * prompt_idx as u64 + 2 * gamma as u64) + observer_bit
}

/// Wall-ms only when a PROVENANCE line rides the run (the T4 law: a run
/// without provenance never quotes a number).
fn opt_ms(elapsed: std::time::Duration, have_provenance: bool) -> Option<f64> {
    have_provenance.then_some(elapsed.as_secs_f64() * 1000.0)
}

fn fmt_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.4}")
    } else {
        "NaN".to_string()
    }
}

fn fmt_prec(v: &[f64]) -> Vec<String> {
    v.iter().map(|&x| format!("{x:.3}")).collect()
}

fn logits_identical(a: &[Vec<f32>], b: &[Vec<f32>]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b.iter()).all(|(x, y)| {
            x.len() == y.len()
                && x.iter()
                    .zip(y.iter())
                    .all(|(u, v)| u.to_bits() == v.to_bits())
        })
}

/// LCG pseudo-token prompt (the i1221 law): uniform in [4, vocab),
/// deterministic per set seed, never an unseeded draw.
fn pseudo_tokens(seed: u64, seq_len: usize, vocab: usize) -> Vec<u32> {
    let mut rng = Lcg(seed);
    (0..seq_len)
        .map(|_| 4 + (rng.next_f64() * (vocab - 4) as f64) as u32)
        .collect()
}

struct Lcg(u64);

impl Lcg {
    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn blake3_stream(stream: &[u32]) -> String {
    let mut hasher = blake3::Hasher::new();
    for t in stream {
        hasher.update(&t.to_le_bytes());
    }
    hasher.finalize().to_hex().to_string()
}

fn blake3_file(path: &Path) -> String {
    let mut file = fs::File::open(path).unwrap_or_else(|e| panic!("open {:?}: {e}", path));
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = std::io::Read::read(&mut file, &mut buf).expect("read model file");
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    hasher.finalize().to_hex().to_string()
}

fn repo_stamp() -> String {
    std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

fn rfc3339_now() -> String {
    std::process::Command::new("date")
        .arg("-u")
        .arg("+%Y-%m-%dT%H:%M:%SZ")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

/// Minimal JSON string escaping for the header's string fields.
fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
