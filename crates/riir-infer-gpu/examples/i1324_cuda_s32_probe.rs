//! Issue 1324 T3 pre-building gate — the 4090's own 32k context-scaling share
//! (`S₃₂`) probe (CUDA, `cuda_graphs_forward`).
//!
//! The 2027-01-02 read-before-building note in `.issues/1324` pins the order:
//! Metal measured S₃₂ ≈ 34% (bench 1343); the CUDA lane must measure its OWN
//! share before any deferred-launch probe is built — `RUN ONLY IF S₃₂ > 10%`.
//!
//! Method (the T0/bench-1343 linear-share model, hardened from the two-point
//! CELL-A lesson): ONE fresh 32,768-token teacher-forced walk through the REAL
//! shipping CUDA decode path (`forward_token_graph_argmax` for filler steps,
//! `forward_token_graph_timed` inside each measurement window — the exact CUDA
//! graph the league serving posture runs), timing 128-token windows ending at
//! four context lengths `end ∈ {512, 4096, 16384, 32768}` (center `T = end −
//! window/2`). Four timed points solve OLS `step_us(T) = W₀ + k·T` cleanly
//! (the two-point fit was contaminated by the fixed-overhead endpoint), and the
//! steady-state share reads `S(T) = k·T / (W₀ + k·T)` — reported for BOTH the
//! GPU-sync axis (`sync_us`, pure kernel time) and the wall axis (sum of the
//! four stage timings) beside the direct empirical ratio `(mean_32k −
//! mean_512) / mean_32k` as a cross-check. `R²` is printed for both fits; a
//! fit below 0.98 marks the read UNRELIABLE (disclosed, never silent).
//!
//! Verdict (pre-registered in the issue): `S₃₂_wall > 10%` → the T3
//! deferred-launch probe is ELIGIBLE to build; `S₃₂_wall ≤ 10%` → the gate
//! refuses T3 on this hardware class and exits 0 with `t3_gate_pass: false`
//! durably written (a clean negative measurement, never a job crash). The
//! report also prints the T3 wall-ratio bar the CUDA arm would face:
//! `1 + 0.25 · S₃₂_wall · (|𝒦| / 16)`.
//!
//! Posture pins: folded `Ternary-Bonsai-2.5-27B-PQ2_0.gguf` (sha256
//! `103a11c9…`, verified by the rig wrapper and passed via `--gguf-sha256`),
//! corpus = the committed i1188 unit ×160 (≥ ctx + 1 tokens after BPE, unit
//! sha256 verified by wrapper and passed via `--unit-sha256`), `block_size`
//! clamped to `ctx + 512` (VRAM: ~6.8 GB weights + ~4.3 GB f32 KV + scratch
//! ≈ 12 GB of 24 GB). Every timed step asserts finite logits and feeds
//! `std::hint::black_box`; argmax diversity (`HashSet`) and mean NLL are
//! recorded per window (anti-absent-work defense, katgpt-rs Issue 855).
//!
//! Usage:
//! ```text
//! i1324_cuda_s32_probe --gguf <pq2_0.gguf> --gguf-sha256 <hex> \
//!   --corpus <i1188_corpus_unit.txt> --unit-sha256 <hex> \
//!   [--out <dir>] [--ctx 32768] [--window 128] [--warmup 8]
//! ```

#[cfg(all(feature = "cuda_graphs_forward", not(target_os = "macos")))]
mod imp {
    use std::collections::HashSet;
    use std::hint::black_box;
    use std::path::PathBuf;
    use std::time::Instant;

    use anyhow::{Context, Result, bail};
    use riir_infer_core::deltanet::ternary_weights::QwenDeltaNetTernaryWeights;
    use riir_infer_core::gguf_loader::{GgufFile, load_qwen_deltanet_ternary_weights_gguf};
    use riir_infer_core::quant::kvq_harness::nll;
    use riir_infer_core::tokenizer::BpeTokenizer;
    use riir_infer_core::types::Config;
    use riir_infer_gpu::ternary_deltanet_gpu_forward_cudarc::TernaryDeltanetGpuForwardCudarc;

    /// The 2.5 league model pin (sha256 prefix — full hash verified by wrapper).
    const GGUF_SHA256_PREFIX: &str = "103a11c94324029d8bae3f8152f30bba414730064cfb77438f8589db72e1";
    /// The committed corpus unit (`scripts/i1188_corpus_unit.txt`) sha256.
    const UNIT_SHA256: &str = "9f95700f8d447da6c9390df6fe5c6d5bd2c17e6274b71db9d4f83a44d4ae5934";
    /// 160 repeats × ~218 BPE tokens/unit ≈ 34,880 tokens (comfortable margin over 32,769).
    const UNIT_REPS: usize = 160;
    const DEFAULT_GGUF: &str = "../riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf";
    const DEFAULT_UNIT: &str = "scripts/i1188_corpus_unit.txt";

    /// Default window end positions (`[end − window, end)`). Filtered to `<= ctx`.
    const DEFAULT_WINDOW_ENDS: [usize; 4] = [512, 4096, 16_384, 32_768];

    struct Args {
        gguf: PathBuf,
        unit: PathBuf,
        out: PathBuf,
        ctx: usize,
        window: usize,
        warmup: usize,
        gguf_sha: String,
        unit_sha: String,
    }

    fn parse_args() -> Result<Args> {
        let mut a = Args {
            gguf: PathBuf::from(
                std::env::var("BONSAI_PQ2_0_GGUF").unwrap_or_else(|_| DEFAULT_GGUF.into()),
            ),
            unit: PathBuf::from(DEFAULT_UNIT),
            out: PathBuf::from("D:/tmp/i1324_s32_probe"),
            ctx: 32_768,
            window: 128,
            warmup: 8,
            gguf_sha: String::new(),
            unit_sha: String::new(),
        };
        let args: Vec<String> = std::env::args().collect();
        let mut i = 1;
        while i < args.len() {
            match args[i].as_str() {
                "--gguf" => {
                    a.gguf = args.get(i + 1).context("--gguf needs a value")?.into();
                    i += 2;
                }
                "--gguf-sha256" => {
                    a.gguf_sha = args
                        .get(i + 1)
                        .context("--gguf-sha256 needs a value")?
                        .clone();
                    i += 2;
                }
                "--unit-sha256" => {
                    a.unit_sha = args
                        .get(i + 1)
                        .context("--unit-sha256 needs a value")?
                        .clone();
                    i += 2;
                }
                "--corpus" | "--unit" => {
                    a.unit = args.get(i + 1).context("--corpus needs a value")?.into();
                    i += 2;
                }
                "--out" => {
                    a.out = args.get(i + 1).context("--out needs a value")?.into();
                    i += 2;
                }
                "--ctx" => {
                    a.ctx = args.get(i + 1).context("--ctx needs a value")?.parse()?;
                    i += 2;
                }
                "--window" => {
                    a.window = args.get(i + 1).context("--window needs a value")?.parse()?;
                    i += 2;
                }
                "--warmup" => {
                    a.warmup = args.get(i + 1).context("--warmup needs a value")?.parse()?;
                    i += 2;
                }
                other => bail!("unknown arg {other}"),
            }
        }
        if a.gguf_sha.is_empty() || a.unit_sha.is_empty() {
            bail!(
                "REFUSE: --gguf-sha256 and --unit-sha256 are REQUIRED (the rig wrapper computes \
                 both with sha256sum and refuses on pin mismatch before the GPU runs)"
            );
        }
        anyhow::ensure!(
            a.window >= 8 && a.ctx >= a.window * 2 + a.warmup,
            "invalid geometry: ctx={} window={} warmup={}",
            a.ctx,
            a.window,
            a.warmup
        );
        Ok(a)
    }

    fn argmax(v: &[f32]) -> usize {
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &x) in v.iter().enumerate() {
            if x > best_v {
                best_v = x;
                best = i;
            }
        }
        best
    }

    /// Ordinary least squares fit `y = k * x + b` over `(x_i, y_i)` pairs.
    /// Returns `(k, b, r2)`. Deterministic ascending fold.
    pub fn ols_fit(points: &[(f64, f64)]) -> (f64, f64, f64) {
        let n = points.len() as f64;
        let mx: f64 = points.iter().map(|p| p.0).sum::<f64>() / n;
        let my: f64 = points.iter().map(|p| p.1).sum::<f64>() / n;
        let mut cov = 0.0f64;
        let mut var = 0.0f64;
        for &(x, y) in points {
            let dx = x - mx;
            cov += dx * (y - my);
            var += dx * dx;
        }
        let k = if var > 0.0 { cov / var } else { 0.0 };
        let b = my - k * mx;
        let mut ss_res = 0.0f64;
        let mut ss_tot = 0.0f64;
        for &(x, y) in points {
            let pred = k * x + b;
            ss_res += (y - pred) * (y - pred);
            ss_tot += (y - my) * (y - my);
        }
        let r2 = if ss_tot > 0.0 {
            1.0 - ss_res / ss_tot
        } else {
            0.0
        };
        (k, b, r2)
    }

    /// Steady-state context-scaling share `S(T) = k*T / (W0 + k*T)`.
    pub fn steady_state_share(k: f64, w0: f64, t: f64) -> f64 {
        let denom = w0 + k * t;
        if denom > 0.0 { (k * t) / denom } else { 0.0 }
    }

    /// One timed window accumulator.
    struct WindowAccum {
        start: usize,
        end: usize,
        count: usize,
        sync_us_sum: f64,
        total_us_sum: f64,
        launch_us_sum: f64,
        nll_sum: f64,
        argmaxes: HashSet<usize>,
    }

    impl WindowAccum {
        fn mean_center(&self) -> f64 {
            0.5 * (self.start as f64 + (self.end - 1) as f64)
        }
    }

    /// Active window ends clamped to `ctx` (deduplicated, ascending).
    fn active_window_ends(ctx: usize) -> Vec<usize> {
        let mut ends: Vec<usize> = DEFAULT_WINDOW_ENDS
            .iter()
            .copied()
            .filter(|&e| e <= ctx)
            .collect();
        if ends.last().copied() != Some(ctx) {
            ends.push(ctx);
        }
        ends
    }

    pub fn run() -> Result<String> {
        let args = parse_args()?;
        std::fs::create_dir_all(&args.out)
            .with_context(|| format!("mkdir {}", args.out.display()))?;

        // ── posture pins ──
        if !args.gguf_sha.starts_with(GGUF_SHA256_PREFIX) {
            bail!(
                "REFUSE: gguf sha256 {} does not match the 2.5 league pin {GGUF_SHA256_PREFIX}…",
                args.gguf_sha
            );
        }
        if args.unit_sha != UNIT_SHA256 {
            bail!(
                "REFUSE: corpus unit sha256 {} != pin {UNIT_SHA256}",
                args.unit_sha
            );
        }
        println!(
            "# pins OK: gguf={} unit={}",
            args.gguf.display(),
            args.unit.display()
        );

        let unit_text = std::fs::read_to_string(&args.unit)
            .with_context(|| format!("read {}", args.unit.display()))?;
        let mut corpus = String::with_capacity(unit_text.len() * UNIT_REPS);
        for _ in 0..UNIT_REPS {
            corpus.push_str(&unit_text);
        }
        println!(
            "# corpus built: {} ×{UNIT_REPS} = {} bytes",
            args.unit.display(),
            corpus.len()
        );

        // ── model + tokenizer ──
        let t0 = Instant::now();
        let (mut config, weights): (Config, QwenDeltaNetTernaryWeights) =
            load_qwen_deltanet_ternary_weights_gguf(&args.gguf)
                .with_context(|| format!("load {}", args.gguf.display()))?;
        println!(
            "# loaded in {:.1}s — layers={} heads={}/{} kv={} hd={} rot={}",
            t0.elapsed().as_secs_f32(),
            config.n_layer,
            config.n_head,
            config.n_kv_head,
            config.n_kv_head,
            config.head_dim,
            weights.rotation.is_some()
        );

        let gguf = GgufFile::open(&args.gguf).context("re-open gguf for tokenizer")?;
        let tok = BpeTokenizer::from_gguf(&gguf).context("gpt2 BPE tokenizer")?;
        drop(gguf);
        let all_tokens = tok.encode(&corpus);
        let need = args.ctx + 1;
        anyhow::ensure!(
            all_tokens.len() >= need,
            "corpus tokenizes to {} tokens < ctx+1 = {need} — raise UNIT_REPS",
            all_tokens.len()
        );
        let tokens: Vec<usize> = all_tokens[..need].to_vec();
        println!("# tokens ready: {} (need {need})", all_tokens.len());

        // VRAM posture: clamp the cache window BEFORE forward construction.
        config.block_size = (args.ctx + 512).min(config.block_size);

        let ends = active_window_ends(args.ctx);
        println!(
            "# windows: {:?} (window={}, warmup={}, block_size={})",
            ends, args.window, args.warmup, config.block_size
        );

        let mut accums: Vec<WindowAccum> = ends
            .iter()
            .map(|&end| WindowAccum {
                start: end - args.window,
                end,
                count: 0,
                sync_us_sum: 0.0,
                total_us_sum: 0.0,
                launch_us_sum: 0.0,
                nll_sum: 0.0,
                argmaxes: HashSet::with_capacity(args.window),
            })
            .collect();

        // ── graph-ready forward (the shipping serving construction) ──
        let t_gpu = Instant::now();
        let mut fwd = TernaryDeltanetGpuForwardCudarc::new_graph_ready(&config, &weights)
            .context("GPU forward construct")?;
        // The bench-618 construction pattern: reset_state immediately after
        // construction, BEFORE the first graph call (the v2 cell's u32::MAX
        // argmax at pos 0 skipped this step).
        fwd.reset_state()
            .context("reset_state after construction")?;
        println!(
            "# gpu forward up in {:.1}s (state reset)",
            t_gpu.elapsed().as_secs_f32()
        );

        // ── single continuous walk: filler via argmax fast path, windows timed ──
        // The first `warmup` steps are FORCED through the timed full-logits
        // path (priming: graph capture + argmax-fence machinery warmed with
        // the full-read path before any argmax-only step — the v2 cell's
        // u32::MAX-at-pos-0 class; the parsed field was dead until v3).
        let t_walk = Instant::now();
        let vocab = config.vocab_size;
        for pos in 0..args.ctx {
            let win_idx = accums.iter().position(|w| pos >= w.start && pos < w.end);
            if let Some(wi) = win_idx {
                let (logits, t) = fwd
                    .forward_token_graph_timed(tokens[pos])
                    .with_context(|| format!("timed decode at pos {pos}"))?;
                anyhow::ensure!(
                    logits.iter().all(|v| v.is_finite()),
                    "non-finite logits at timed pos {pos}"
                );
                let step_nll = black_box(nll(&logits, tokens[pos + 1]) as f64);
                let am = black_box(argmax(&logits));
                anyhow::ensure!(am < vocab, "argmax {am} >= vocab {vocab} at pos {pos}");
                let acc = &mut accums[wi];
                acc.count += 1;
                acc.sync_us_sum += t.sync_us;
                acc.launch_us_sum += t.launch_us;
                acc.total_us_sum += t.htod_us + t.launch_us + t.sync_us + t.dtoh_us;
                acc.nll_sum += step_nll;
                acc.argmaxes.insert(am);
            } else if pos < args.warmup {
                // Priming steps: full-logits timed path, finite-asserted, not
                // counted in any window.
                let (logits, _t) = fwd
                    .forward_token_graph_timed(tokens[pos])
                    .with_context(|| format!("priming decode at pos {pos}"))?;
                anyhow::ensure!(
                    logits.iter().all(|v| v.is_finite()),
                    "non-finite logits at priming pos {pos}"
                );
                let am = black_box(argmax(&logits));
                anyhow::ensure!(
                    am < vocab,
                    "argmax {am} >= vocab {vocab} at priming pos {pos}"
                );
            } else {
                let am = fwd
                    .forward_token_graph_argmax(tokens[pos])
                    .with_context(|| format!("graph argmax decode at pos {pos}"))?;
                let am = black_box(am);
                anyhow::ensure!(am < vocab, "argmax {am} >= vocab {vocab} at pos {pos}");
            }
            if pos == args.warmup || (pos > 0 && pos % 4096 == 0) {
                eprintln!(
                    "# progress {pos}/{} — {:.1}s",
                    args.ctx,
                    t_walk.elapsed().as_secs_f64()
                );
            }
        }
        let walk_wall = t_walk.elapsed().as_secs_f64();

        for acc in &accums {
            anyhow::ensure!(
                acc.count == args.window,
                "window [{}, {}) recorded {} steps != expected {}",
                acc.start,
                acc.end,
                acc.count,
                args.window
            );
        }

        // ── 4-point OLS fits per axis ──
        let pts_sync: Vec<(f64, f64)> = accums
            .iter()
            .map(|a| (a.mean_center(), a.sync_us_sum / a.count as f64))
            .collect();
        let pts_wall: Vec<(f64, f64)> = accums
            .iter()
            .map(|a| (a.mean_center(), a.total_us_sum / a.count as f64))
            .collect();
        let (k_sync, b_sync, r2_sync) = ols_fit(&pts_sync);
        let (k_wall, b_wall, r2_wall) = ols_fit(&pts_wall);

        let t_ctx = args.ctx as f64;
        let s32_sync = steady_state_share(k_sync, b_sync, t_ctx);
        let s32_wall = steady_state_share(k_wall, b_wall, t_ctx);
        let ratio_sync = (pts_sync.last().unwrap().1 - pts_sync[0].1) / pts_sync.last().unwrap().1;
        let ratio_wall = (pts_wall.last().unwrap().1 - pts_wall[0].1) / pts_wall.last().unwrap().1;

        // Pre-registered T3 gate (wall share matching bench 1343's definition).
        let gate_pass = s32_wall > 0.10;
        let reliable = r2_sync >= 0.98 && r2_wall >= 0.98;
        let k_converted = 11usize; // bench 1352 |K| — DATA, never re-derived
        let t3_bar_wall = 1.0 + 0.25 * s32_wall * (k_converted as f64 / 16.0);
        let t3_bar_sync = 1.0 + 0.25 * s32_sync * (k_converted as f64 / 16.0);

        // ── durable report (markdown + JSON) ──
        let mut md = String::with_capacity(4096);
        md.push_str("# i1324 T3 pre-building gate — 4090 32k context-scaling share (S₃₂)\n\n");
        md.push_str(&format!(
            "- gguf: `{}` (sha256 `{}`)\n",
            args.gguf.display(),
            args.gguf_sha
        ));
        md.push_str(&format!(
            "- corpus: `{}` ×{UNIT_REPS} (unit sha256 `{}`, {} bytes, {} tokens)\n",
            args.unit.display(),
            UNIT_SHA256,
            corpus.len(),
            all_tokens.len()
        ));
        md.push_str(&format!(
            "- walk: ctx={} window={} warmup={} block_size={} wall={walk_wall:.1}s\n",
            args.ctx, args.window, args.warmup, config.block_size
        ));
        md.push_str("\n| window | center T | sync µs/step | launch µs/step | total µs/step | tok/s (wall) | mean NLL | distinct argmax |\n|---|---:|---:|---:|---:|---:|---:|---:|\n");
        for acc in &accums {
            let sync_m = acc.sync_us_sum / acc.count as f64;
            let launch_m = acc.launch_us_sum / acc.count as f64;
            let total_m = acc.total_us_sum / acc.count as f64;
            let nll_m = acc.nll_sum / acc.count as f64;
            let tps = if total_m > 0.0 { 1e6 / total_m } else { 0.0 };
            md.push_str(&format!(
                "| [{}, {}) | {:.1} | {:.1} | {:.1} | {:.1} | {:.2} | {:.4} | {}/{} |\n",
                acc.start,
                acc.end,
                acc.mean_center(),
                sync_m,
                launch_m,
                total_m,
                tps,
                nll_m,
                acc.argmaxes.len(),
                acc.count
            ));
        }
        md.push_str(&format!(
            "\n## Share fits\n\n\
             - GPU-sync axis: `k = {k_sync:.4} µs/ctx-token`, `W₀ = {b_sync:.1} µs`, `R² = {r2_sync:.6}`\n\
             - Wall axis:     `k = {k_wall:.4} µs/ctx-token`, `W₀ = {b_wall:.1} µs`, `R² = {r2_wall:.6}`\n\
             - **S₃₂ (GPU-sync) = {s32_sync:.4} ({:.2}%)** · **S₃₂ (wall) = {s32_wall:.4} ({:.2}%)**\n\
             - Empirical ratio (last vs first window): sync `{ratio_sync:.4}`, wall `{ratio_wall:.4}`\n\
             - Linear fit reliability (`R² >= 0.98` on both axes): **{}**\n\n\
             ## Pre-registered T3 gate verdict\n\n\
             - Gate (`S₃₂_wall > 10%`): **{}** — CUDA deferred-launch probe is **{}**\n\
             - Implied T3 wall-ratio bar: `1 + 0.25 · S₃₂_wall · (11/16)` = **{t3_bar_wall:.5}** (sync-axis: **{t3_bar_sync:.5}**)\n",
            s32_sync * 100.0,
            s32_wall * 100.0,
            if reliable { "RELIABLE" } else { "UNRELIABLE (R² < 0.98)" },
            if gate_pass { "PASS" } else { "FAIL" },
            if gate_pass { "ELIGIBLE to build" } else { "REFUSED on 4090" },
        ));

        let win_json: Vec<serde_json::Value> = accums
            .iter()
            .map(|a| {
                let sync_m = a.sync_us_sum / a.count as f64;
                let launch_m = a.launch_us_sum / a.count as f64;
                let total_m = a.total_us_sum / a.count as f64;
                let nll_m = a.nll_sum / a.count as f64;
                serde_json::json!({
                    "start": a.start,
                    "end": a.end,
                    "center_t": a.mean_center(),
                    "count": a.count,
                    "sync_us_mean": sync_m,
                    "launch_us_mean": launch_m,
                    "total_us_mean": total_m,
                    "mean_nll": nll_m,
                    "distinct_argmax": a.argmaxes.len(),
                })
            })
            .collect();
        let report_json = serde_json::json!({
            "gguf": args.gguf.display().to_string(),
            "gguf_sha256": args.gguf_sha,
            "unit": args.unit.display().to_string(),
            "unit_sha256": args.unit_sha,
            "corpus_bytes": corpus.len(),
            "corpus_tokens": all_tokens.len(),
            "ctx": args.ctx,
            "window": args.window,
            "warmup": args.warmup,
            "block_size": config.block_size,
            "walk_wall_s": walk_wall,
            "windows": win_json,
            "k_sync_us": k_sync,
            "b_sync_us": b_sync,
            "r2_sync": r2_sync,
            "k_wall_us": k_wall,
            "b_wall_us": b_wall,
            "r2_wall": r2_wall,
            "s32_sync": s32_sync,
            "s32_wall": s32_wall,
            "ratio_sync": ratio_sync,
            "ratio_wall": ratio_wall,
            "fit_reliable": reliable,
            "t3_gate_pass": gate_pass,
            "t3_bar_wall": t3_bar_wall,
            "t3_bar_sync": t3_bar_sync,
        });

        std::fs::write(args.out.join("report.md"), &md)?;
        std::fs::write(args.out.join("report.json"), format!("{report_json}\n"))?;
        println!("{md}");
        println!("# durable reports → {}", args.out.display());

        Ok(format!(
            "T3 GATE {} (fit_reliable={reliable}): S32_wall={:.2}% S32_sync={:.2}% bar_wall={t3_bar_wall:.5}",
            if gate_pass { "PASS" } else { "FAIL" },
            s32_wall * 100.0,
            s32_sync * 100.0,
        ))
    }

    #[cfg(test)]
    mod tests {
        use super::{ols_fit, steady_state_share};

        #[test]
        fn ols_and_share_recover_exact_linear_model() {
            // Exact W0 = 10_000 us, k = 0.5 us/ctx-token → at 32768:
            // S32 = 16384 / (10000 + 16384) = 0.62091503...
            let pts = [
                (448.0, 10_000.0 + 0.5 * 448.0),
                (4032.0, 10_000.0 + 0.5 * 4032.0),
                (16320.0, 10_000.0 + 0.5 * 16320.0),
                (32704.0, 10_000.0 + 0.5 * 32704.0),
            ];
            let (k, w0, r2) = ols_fit(&pts);
            assert!((k - 0.5).abs() < 1e-12, "k={k}");
            assert!((w0 - 10_000.0).abs() < 1e-9, "w0={w0}");
            assert!((r2 - 1.0).abs() < 1e-12, "r2={r2}");
            let s32 = steady_state_share(k, w0, 32_768.0);
            let expected = 16_384.0 / 26_384.0;
            assert!((s32 - expected).abs() < 1e-12, "s32={s32}");
        }
    }

    pub fn main() -> Result<()> {
        let msg = run()?;
        println!("{msg}");
        Ok(())
    }
}

#[cfg(all(feature = "cuda_graphs_forward", not(target_os = "macos")))]
fn main() -> anyhow::Result<()> {
    imp::main()
}

#[cfg(not(all(feature = "cuda_graphs_forward", not(target_os = "macos"))))]
fn main() {
    eprintln!(
        "REFUSE: i1324_cuda_s32_probe requires --features cuda_graphs_forward on a non-macOS CUDA host"
    );
    std::process::exit(2);
}
