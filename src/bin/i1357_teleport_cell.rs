//! i1357_teleport_cell — riir-infer Issue 1357: SwiGLU symmetry
//! teleportation as a quantize-export pre-conditioner, measured against
//! the mandatory AWQ-class control arm at matched bitrate.
//!
//! One dense qwen35 checkpoint (the shipped Q8_0 weights widened to f32 =
//! the reference), two passes of the existing dense forward:
//!
//! 1. **Calibration** (`--calib-tokens`): the FFN-input capture fills the
//!    per-layer rows the probe moments, the teleport solve and the AWQ grid
//!    search read.
//! 2. **Held-out reference** (`--eval-tokens`, a DIFFERENT corpus span):
//!    the reference logits (stored) + the held-out FFN-input rows (the
//!    layer-local eval rows).
//!
//! Arms (all fold their scales into the weights — identical format, so the
//! bitrate is matched EXACTLY): `incumbent` · `teleport` (pre-registered
//! ^0.25 damping) · `teleport_full` (single-jump sensitivity, damping 1.0 —
//! disclosed, never the adjudicated arm) · `awq` · `teleport+awq` ·
//! `shuffled+awq` (the additivity control: c_pre channel-permuted).
//!
//! Families: `ffn_down` (only W_down quantized) · `ffn_up` (only W_up) ·
//! `ffn` (gate+up+down). Per family: layer-local relative output error on
//! the held-out rows (split by layer kind) and end-to-end KL(ref‖arm),
//! golden ΔNLL and argmax flips over the held-out tokens. Secondary read:
//! per-layer σ(log v) of the probe second moments vs the per-layer
//! teleport retention delta (Spearman, report-only).
//!
//! Usage:
//! ```text
//! i1357_teleport_cell <model.gguf> <calib-corpus.txt> <eval-corpus.txt>
//!     [--calib-tokens 256] [--eval-tokens 384] [--local-rows 256]
//!     [--awq-rows 128] [--batch 32] [--ema-alpha 0.05] [--no-e2e]
//! ```

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use katgpt_core::act_channel_moments::ActChannelMoments;
use rayon::prelude::*;

use riir_infer_core::corpus_text::load_corpus_text;
use riir_infer_core::deltanet::forward::{
    HybridCache, HybridForwardScratch, forward_qwen_deltanet,
};
use riir_infer_core::deltanet::weights::QwenDeltaNetWeights;
use riir_infer_core::gguf_loader::{GgufFile, load_qwen_deltanet_weights_gguf};
use riir_infer_core::golden_nll::GoldenNllScratch;
use riir_infer_core::rope::RopeFreqTable;
use riir_infer_core::swiglu_teleport::{
    FfnInputCapture, PairProbe, QuantFormat, TeleportConfig, apply_pair_scale, awq_search,
    col_sq_norms_into, log_spread, round_trip_matrix, row_sq_norms_into, solve_scales_into,
};
use riir_infer_core::tokenizer::BpeTokenizer;
use riir_infer_core::types::{Config, DeltaNetLayerType};

const N_ARMS: usize = 6;
const ARMS: [&str; N_ARMS] = [
    "incumbent",
    "teleport",
    "teleport_full",
    "awq",
    "teleport+awq",
    "shuffled+awq",
];
const FAMILIES: [&str; 3] = ["ffn_down", "ffn_up", "ffn"];
const N_FMT: usize = QuantFormat::ALL.len();

struct Args {
    model: String,
    calib: String,
    eval: String,
    calib_tokens: usize,
    eval_tokens: usize,
    local_rows: usize,
    awq_rows: usize,
    batch: usize,
    ema_alpha: f64,
    e2e: bool,
}

fn parse_args() -> Result<Args> {
    let v: Vec<String> = std::env::args().skip(1).collect();
    if v.len() < 3 {
        bail!(
            "usage: i1357_teleport_cell <model.gguf> <calib.txt> <eval.txt> [--calib-tokens N] \
             [--eval-tokens N] [--local-rows N] [--awq-rows N] [--batch N] [--ema-alpha A] [--no-e2e]"
        );
    }
    let mut a = Args {
        model: v[0].clone(),
        calib: v[1].clone(),
        eval: v[2].clone(),
        calib_tokens: 256,
        eval_tokens: 384,
        local_rows: 256,
        awq_rows: 128,
        batch: 32,
        ema_alpha: 0.05,
        e2e: true,
    };
    let mut i = 3;
    while i < v.len() {
        let next = |i: usize| -> Result<&String> { v.get(i + 1).context("missing value") };
        match v[i].as_str() {
            "--calib-tokens" => a.calib_tokens = next(i)?.parse()?,
            "--eval-tokens" => a.eval_tokens = next(i)?.parse()?,
            "--local-rows" => a.local_rows = next(i)?.parse()?,
            "--awq-rows" => a.awq_rows = next(i)?.parse()?,
            "--batch" => a.batch = next(i)?.parse()?,
            "--ema-alpha" => a.ema_alpha = next(i)?.parse()?,
            "--no-e2e" => {
                a.e2e = false;
                i += 1;
                continue;
            }
            other => bail!("unknown arg {other}"),
        }
        i += 2;
    }
    Ok(a)
}

/// `y[t, rows] = x[t, cols] · Wᵀ`, token chunks in parallel (each chunk
/// is the forward's own batched SIMD kernel; outputs are per-element
/// independent, so the result is order-free).
fn par_matmat(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let t = x.len() / cols;
    let mut y = vec![0.0f32; t * rows];
    const CH: usize = 8;
    y.par_chunks_mut(CH * rows)
        .zip(x.par_chunks(CH * cols))
        .for_each(|(yc, xc)| {
            let b = xc.len() / cols;
            katgpt_core::simd::simd_matmul_rows_batched(yc, w, xc, rows, cols, b);
        });
    y
}

#[inline]
fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

fn swiglu_rows(g: &[f32], u: &[f32]) -> Vec<f32> {
    g.iter().zip(u).map(|(&a, &b)| silu(a) * b).collect()
}

/// `Σ‖a−b‖²`, `Σ‖b‖²` in f64 (sequential fold).
fn err_energy(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let d = x as f64 - y as f64;
        num += d * d;
        den += (y as f64) * (y as f64);
    }
    (num, den)
}

/// Max per-token relative error of `a` vs `b` (`[t, w]`).
fn max_token_rel(a: &[f32], b: &[f32], w: usize) -> f64 {
    let mut worst = 0.0f64;
    for (ra, rb) in a.chunks(w).zip(b.chunks(w)) {
        let (n, d) = err_energy(ra, rb);
        worst = worst.max((n / d.max(1e-300)).sqrt());
    }
    worst
}

/// Deterministic Fisher-Yates permutation of `c` (LCG, fixed seed).
fn shuffled(c: &[f32], seed: u64) -> Vec<f32> {
    let mut v = c.to_vec();
    let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for i in (1..v.len()).rev() {
        st = st
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let j = ((st >> 33) % (i as u64 + 1)) as usize;
        v.swap(i, j);
    }
    v
}

fn spearman(a: &[f64], b: &[f64]) -> f64 {
    fn ranks(v: &[f64]) -> Vec<f64> {
        let mut idx: Vec<usize> = (0..v.len()).collect();
        idx.sort_by(|&i, &j| v[i].total_cmp(&v[j]).then(i.cmp(&j)));
        let mut r = vec![0.0; v.len()];
        for (rank, &i) in idx.iter().enumerate() {
            r[i] = rank as f64;
        }
        r
    }
    let (ra, rb) = (ranks(a), ranks(b));
    let n = a.len() as f64;
    let (ma, mb) = (ra.iter().sum::<f64>() / n, rb.iter().sum::<f64>() / n);
    let (mut c, mut va, mut vb) = (0.0, 0.0, 0.0);
    for (&x, &y) in ra.iter().zip(&rb) {
        c += (x - ma) * (y - mb);
        va += (x - ma).powi(2);
        vb += (y - mb).powi(2);
    }
    c / (va * vb).sqrt().max(1e-300)
}

/// One token-stream pass through the dense forward with the FFN-input
/// capture armed; optionally stores logits (`[t, vocab]`).
fn run_pass(
    weights: &QwenDeltaNetWeights,
    config: &Config,
    rope: &RopeFreqTable,
    tokens: &[usize],
    cap_rows: usize,
    keep_logits: bool,
) -> (Vec<Vec<f32>>, Vec<f32>) {
    let mut cache = HybridCache::with_layer_types(config, &weights.layer_types);
    let mut scratch = HybridForwardScratch::new(config);
    scratch.ffn_input_capture = Some(FfnInputCapture::new(
        config.n_layer,
        config.n_embd,
        cap_rows,
    ));
    let v = config.vocab_size;
    let mut x = vec![0.0f32; v.max(config.n_embd) * 2];
    let mut logits = if keep_logits {
        Vec::with_capacity(tokens.len() * v)
    } else {
        Vec::new()
    };
    for (pos, &tok) in tokens.iter().enumerate() {
        let out = forward_qwen_deltanet(
            &mut x,
            weights,
            &mut cache,
            tok,
            pos,
            config,
            &mut scratch,
            rope,
        );
        if keep_logits {
            logits.extend_from_slice(&out[..v]);
        }
    }
    let cap = scratch.ffn_input_capture.take().expect("capture vanished");
    (cap.into_rows(), logits)
}

/// End-to-end reads of one arm vs the stored reference logits.
struct E2e {
    kl: f64,
    dnll: f64,
    abs_dnll: f64,
    flips: f64,
}

fn log_sum_exp(l: &[f32]) -> f64 {
    let mut m = f32::NEG_INFINITY;
    for &v in l {
        if v > m {
            m = v;
        }
    }
    let mut s = 0.0f64;
    for &v in l {
        s += ((v - m) as f64).exp();
    }
    m as f64 + s.ln()
}

fn argmax(l: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, &v) in l.iter().enumerate() {
        if v > l[best] {
            best = i;
        }
    }
    best
}

fn e2e_read(
    weights: &QwenDeltaNetWeights,
    config: &Config,
    rope: &RopeFreqTable,
    tokens: &[usize],
    ref_logits: &[f32],
    golden: &mut GoldenNllScratch,
) -> E2e {
    let v = config.vocab_size;
    let mut cache = HybridCache::with_layer_types(config, &weights.layer_types);
    let mut scratch = HybridForwardScratch::new(config);
    let mut x = vec![0.0f32; v.max(config.n_embd) * 2];
    let (mut kl, mut dnll, mut adnll, mut flips) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    let scored = tokens.len() - 1;
    for (pos, &tok) in tokens.iter().enumerate() {
        let out = forward_qwen_deltanet(
            &mut x,
            weights,
            &mut cache,
            tok,
            pos,
            config,
            &mut scratch,
            rope,
        );
        if pos == scored {
            break;
        }
        let r = &ref_logits[pos * v..(pos + 1) * v];
        let q = &out[..v];
        let (lr, lq) = (log_sum_exp(r), log_sum_exp(q));
        let mut k = 0.0f64;
        for (&rj, &qj) in r.iter().zip(q) {
            let pr = rj as f64 - lr;
            let pq = qj as f64 - lq;
            k += pr.exp() * (pr - pq);
        }
        kl += k;
        let target = tokens[pos + 1];
        let d = golden.read_target(q, target).nll - golden.read_target(r, target).nll;
        dnll += d;
        adnll += d.abs();
        if argmax(q) != argmax(r) {
            flips += 1;
        }
    }
    let n = scored as f64;
    E2e {
        kl: kl / n,
        dnll: dnll / n,
        abs_dnll: adnll / n,
        flips: flips as f64 / n,
    }
}

fn main() -> Result<()> {
    let a = parse_args()?;
    let t_all = Instant::now();
    let probe = GgufFile::open(Path::new(&a.model))?;
    let tok = BpeTokenizer::from_gguf(&probe)?;
    drop(probe);
    let (mut config, weights) = load_qwen_deltanet_weights_gguf(Path::new(&a.model))
        .with_context(|| format!("load {}", a.model))?;
    let (n, d_ff, n_layer) = (config.n_embd, config.mlp_hidden, config.n_layer);
    config.block_size = a.calib_tokens.max(a.eval_tokens);
    let rope = RopeFreqTable::new(config.rope_theta, config.rope_dimension_count);
    println!(
        "# i1357 teleport cell | model {} | layers={n_layer} n_embd={n} mlp_hidden={d_ff} vocab={} | load {:.1}s",
        a.model,
        config.vocab_size,
        t_all.elapsed().as_secs_f32()
    );
    let calib_tokens: Vec<usize> = tok
        .encode(&load_corpus_text(Path::new(&a.calib))?)
        .into_iter()
        .take(a.calib_tokens)
        .collect();
    let eval_tokens: Vec<usize> = tok
        .encode(&load_corpus_text(Path::new(&a.eval))?)
        .into_iter()
        .take(a.eval_tokens)
        .collect();
    println!(
        "# corpus: calib {} tokens ({}) digest {} | eval {} tokens ({}) digest {}",
        calib_tokens.len(),
        a.calib,
        &blake3::hash(bytemuck::cast_slice::<usize, u8>(&calib_tokens)).to_hex()[..16],
        eval_tokens.len(),
        a.eval,
        &blake3::hash(bytemuck::cast_slice::<usize, u8>(&eval_tokens)).to_hex()[..16],
    );
    println!(
        "# posture: probe EMA alpha={} batch={} (isotropic-upstream proxy, bias-corrected) | teleport {:?} | \
         AWQ grid 0..1 step 0.05 on {} rows | formats {}",
        a.ema_alpha,
        a.batch,
        TeleportConfig::PRE_REGISTERED,
        a.awq_rows,
        QuantFormat::ALL
            .iter()
            .map(|f| format!("{} ({:.4} bpw)", f.name(), f.bpw()))
            .collect::<Vec<_>>()
            .join(", ")
    );

    let t0 = Instant::now();
    let (calib_rows, _) = run_pass(
        &weights,
        &config,
        &rope,
        &calib_tokens,
        calib_tokens.len(),
        false,
    );
    let (eval_rows, ref_logits) =
        run_pass(&weights, &config, &rope, &eval_tokens, a.local_rows, a.e2e);
    println!(
        "# passes: calib + eval forward in {:.1}s",
        t0.elapsed().as_secs_f32()
    );

    let grid: Vec<f32> = (0..=20).map(|i| i as f32 * 0.05).collect();
    let full_cfg = TeleportConfig {
        damping: 1.0,
        ..TeleportConfig::PRE_REGISTERED
    };
    // per-layer, per-format, per-arm combined pair scale (c: up row ·c, down col /c)
    let mut scales: Vec<[[Vec<f32>; N_ARMS]; N_FMT]> = Vec::with_capacity(n_layer);
    // local[layer][fmt][arm][family] = (num, den)
    let mut local = vec![[[[(0.0f64, 0.0f64); 3]; N_ARMS]; N_FMT]; n_layer];
    let mut aniso = vec![(0.0f64, 0.0f64); n_layer];
    let mut g1_worst = (0.0f64, 0.0f64); // (pair, up-matrix)
    let mut awq_alpha = vec![[[0.0f32; 3]; N_FMT]; n_layer];

    println!("\n## per-layer (layer-local relative output error on held-out rows, ffn family)\n");
    println!(
        "| layer | kind | σlogv_up | σlogv_down | c range (pre) | fmt | incumbent | teleport | teleport_full | awq (α) | teleport+awq (α) | shuffled+awq (α) |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
    let t1 = Instant::now();
    for l in 0..n_layer {
        let lw = &weights.layers[l];
        let gate = lw.gate_proj.dense_data();
        let up = lw.up_proj.dense_data();
        let down = lw.down_proj.dense_data();
        let x_cal = &calib_rows[l];
        let x_ev = &eval_rows[l];
        let t_cal = x_cal.len() / n;

        // calibration hidden rows
        let g_cal = par_matmat(gate, d_ff, n, x_cal);
        let u_cal = par_matmat(up, d_ff, n, x_cal);
        let h_cal = swiglu_rows(&g_cal, &u_cal);

        // AWQ statistic: mean|h| (katgpt-core act_channel_moments)
        let mut mom = ActChannelMoments::new(&[d_ff]);
        mom.observe_batch(0, &h_cal);
        let mean_abs: Vec<f32> = mom.freeze().mean_abs(0).to_vec();

        // probe moments, EMA over calibration batches
        let mut down_col_sq = vec![0.0f64; d_ff];
        col_sq_norms_into(down, n, d_ff, &mut down_col_sq);
        let mut up_row_sq = vec![0.0f64; d_ff];
        row_sq_norms_into(up, d_ff, n, &mut up_row_sq);
        let mut probe = PairProbe::new(d_ff, n, a.ema_alpha);
        for start in (0..t_cal).step_by(a.batch) {
            for t in start..(start + a.batch).min(t_cal) {
                probe.observe(
                    &x_cal[t * n..(t + 1) * n],
                    &g_cal[t * d_ff..(t + 1) * d_ff],
                    &h_cal[t * d_ff..(t + 1) * d_ff],
                    &down_col_sq,
                );
            }
            probe.end_batch();
        }
        let (mut gu, mut gd) = (vec![0.0f64; d_ff], vec![0.0f64; d_ff]);
        probe.up_sq_into(&mut gu);
        probe.down_sq_into(&mut gd);
        aniso[l] = (log_spread(&gu), log_spread(&gd));
        let mut c_pre = vec![0.0f32; d_ff];
        let drift = solve_scales_into(
            &gu,
            &gd,
            &up_row_sq,
            &down_col_sq,
            TeleportConfig::PRE_REGISTERED,
            &mut c_pre,
        );
        assert!(drift < 1e-9, "layer {l}: geomean drift {drift}");
        let mut c_full = vec![0.0f32; d_ff];
        solve_scales_into(&gu, &gd, &up_row_sq, &down_col_sq, full_cfg, &mut c_full);

        // G1 on the real weights (pre-registered teleport + full)
        let g1_rows = t_cal.min(a.batch);
        let xg = &x_cal[..g1_rows * n];
        let y_ref_g1 = par_matmat(down, n, d_ff, &h_cal[..g1_rows * d_ff]);
        for c in [&c_pre, &c_full] {
            let (mut up_t, mut dn_t) = (up.to_vec(), down.to_vec());
            apply_pair_scale(&mut up_t, &mut dn_t, n, n, c);
            let u_t = par_matmat(&up_t, d_ff, n, xg);
            // per matrix: up' x vs c ⊙ (up x)
            let want: Vec<f32> = u_cal[..g1_rows * d_ff]
                .iter()
                .enumerate()
                .map(|(i, &v)| v * c[i % d_ff])
                .collect();
            g1_worst.1 = g1_worst.1.max(max_token_rel(&u_t, &want, d_ff));
            let h_t = swiglu_rows(&g_cal[..g1_rows * d_ff], &u_t);
            let y_t = par_matmat(&dn_t, n, d_ff, &h_t);
            g1_worst.0 = g1_worst.0.max(max_token_rel(&y_t, &y_ref_g1, n));
        }

        // AWQ-searched arms (per format)
        let awq_t = t_cal.min(a.awq_rows);
        let mut layer_scales: [[Vec<f32>; N_ARMS]; N_FMT] = Default::default();
        // the additivity control: c_pre with its channel assignment
        // destroyed (fixed Fisher-Yates, seed = layer) — same spread, no
        // signal. teleport+awq beating shuffled+awq is the signal's share;
        // parity means the extra gain is the second scale's degree of
        // freedom, not the gradient-balance read.
        let c_shuf = shuffled(&c_pre, l as u64 + 1);
        for (fi, &fmt) in QuantFormat::ALL.iter().enumerate() {
            // AWQ on top of a pre-applied pair scale `c` (h' = h/c,
            // mean|h'| = mean|h|/c); returns (alpha, combined c/s).
            let awq_on = |c: &[f32]| -> (f32, Vec<f32>) {
                let (mut up_t, mut dn_t) = (up.to_vec(), down.to_vec());
                apply_pair_scale(&mut up_t, &mut dn_t, n, n, c);
                let h_t: Vec<f32> = h_cal[..awq_t * d_ff]
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| v / c[i % d_ff])
                    .collect();
                let ma_t: Vec<f32> = mean_abs.iter().zip(c).map(|(&m, &ci)| m / ci).collect();
                let pick = awq_search(fmt, &dn_t, n, d_ff, &h_t, &ma_t, &grid);
                (
                    pick.alpha,
                    c.iter().zip(&pick.s).map(|(&ci, &s)| ci / s).collect(),
                )
            };
            let ones = vec![1.0f32; d_ff];
            let (a_awq, c_awq) = awq_on(&ones);
            let (a_tawq, c_tawq) = awq_on(&c_pre);
            let (a_sawq, c_sawq) = awq_on(&c_shuf);
            awq_alpha[l][fi] = [a_awq, a_tawq, a_sawq];
            layer_scales[fi] = [ones, c_pre.clone(), c_full.clone(), c_awq, c_tawq, c_sawq];
        }

        // layer-local eval on the held-out rows
        let g_ev = par_matmat(gate, d_ff, n, x_ev);
        let u_ev = par_matmat(up, d_ff, n, x_ev);
        let y_ref = par_matmat(down, n, d_ff, &swiglu_rows(&g_ev, &u_ev));
        for (fi, &fmt) in QuantFormat::ALL.iter().enumerate() {
            let gate_q = round_trip_matrix(fmt, gate, d_ff, n);
            let g_ev_q = par_matmat(&gate_q, d_ff, n, x_ev);
            for arm in 0..N_ARMS {
                let c = &layer_scales[fi][arm];
                let (mut up_a, mut dn_a) = (up.to_vec(), down.to_vec());
                apply_pair_scale(&mut up_a, &mut dn_a, n, n, c);
                let up_q = round_trip_matrix(fmt, &up_a, d_ff, n);
                let dn_q = round_trip_matrix(fmt, &dn_a, n, d_ff);
                let u_fp = par_matmat(&up_a, d_ff, n, x_ev);
                let u_q = par_matmat(&up_q, d_ff, n, x_ev);
                // ffn_down: fp gate/up, quantized down
                let y_d = par_matmat(&dn_q, n, d_ff, &swiglu_rows(&g_ev, &u_fp));
                // ffn_up: quantized up only
                let y_u = par_matmat(&dn_a, n, d_ff, &swiglu_rows(&g_ev, &u_q));
                // ffn: all three quantized
                let y_f = par_matmat(&dn_q, n, d_ff, &swiglu_rows(&g_ev_q, &u_q));
                local[l][fi][arm] = [
                    err_energy(&y_d, &y_ref),
                    err_energy(&y_u, &y_ref),
                    err_energy(&y_f, &y_ref),
                ];
            }
        }
        let (cmin, cmax) = c_pre.iter().fold((f32::INFINITY, 0.0f32), |(lo, hi), &v| {
            (lo.min(v), hi.max(v))
        });
        let kind = match weights.layer_types[l] {
            DeltaNetLayerType::DeltaNet => "gdn",
            _ => "attn",
        };
        for (fi, &fmt) in QuantFormat::ALL.iter().enumerate() {
            let rel = |arm: usize| {
                let (nu, de) = local[l][fi][arm][2];
                nu / de
            };
            println!(
                "| {l} | {kind} | {:.3} | {:.3} | [{cmin:.3}, {cmax:.3}] | {} | {:.4e} | {:.4e} | {:.4e} | {:.4e} ({:.2}) | {:.4e} ({:.2}) | {:.4e} ({:.2}) |",
                aniso[l].0,
                aniso[l].1,
                fmt.name(),
                rel(0),
                rel(1),
                rel(2),
                rel(3),
                awq_alpha[l][fi][0],
                rel(4),
                awq_alpha[l][fi][1],
                rel(5),
                awq_alpha[l][fi][2],
            );
        }
        scales.push(layer_scales);
    }
    println!("\n# per-layer phase {:.1}s", t1.elapsed().as_secs_f32());
    println!(
        "\n## G1 exactness (fp32, unquantized, teleport + teleport_full, first {} calib rows, every layer)\n\n\
         max per-token relative error: pair (MLP output) {:.3e} · up matrix (vs c⊙(W_up x)) {:.3e} · bar 1e-6 → {}",
        a.batch,
        g1_worst.0,
        g1_worst.1,
        if g1_worst.0 <= 1e-6 && g1_worst.1 <= 1e-6 {
            "PASS"
        } else {
            "FAIL"
        }
    );

    // per-family layer-local pooled (energy-weighted) + by layer kind
    println!("\n## per-family layer-local retention (pooled Σ‖Δy‖²/Σ‖y‖², held-out rows)\n");
    println!(
        "| fmt | family | layers | incumbent | teleport | teleport_full | awq | teleport+awq | shuffled+awq |"
    );
    println!("|---|---|---|---|---|---|---|---|---|");
    for (fi, &fmt) in QuantFormat::ALL.iter().enumerate() {
        for (fam, fam_name) in FAMILIES.iter().enumerate() {
            for (kind_name, sel) in [("all", None), ("gdn", Some(true)), ("attn", Some(false))] {
                let mut row = String::new();
                for arm in 0..N_ARMS {
                    let (mut nu, mut de) = (0.0f64, 0.0f64);
                    for (cell, kind) in local.iter().zip(&weights.layer_types) {
                        let is_gdn = *kind == DeltaNetLayerType::DeltaNet;
                        if sel.is_some_and(|g| g != is_gdn) {
                            continue;
                        }
                        nu += cell[fi][arm][fam].0;
                        de += cell[fi][arm][fam].1;
                    }
                    row.push_str(&format!(" {:.4e} |", nu / de));
                }
                println!("| {} | {fam_name} | {kind_name} |{row}", fmt.name());
            }
        }
    }

    // secondary read: anisotropy vs per-layer teleport retention delta
    println!(
        "\n## secondary read — σ(log v) vs per-layer teleport retention delta (Spearman, report-only)\n"
    );
    for (fi, &fmt) in QuantFormat::ALL.iter().enumerate() {
        let delta: Vec<f64> = (0..n_layer)
            .map(|l| {
                let inc = local[l][fi][0][2].0 / local[l][fi][0][2].1;
                let tel = local[l][fi][1][2].0 / local[l][fi][1][2].1;
                (inc - tel) / inc
            })
            .collect();
        let up: Vec<f64> = aniso.iter().map(|p| p.0).collect();
        let dn: Vec<f64> = aniso.iter().map(|p| p.1).collect();
        println!(
            "- {}: rho(σlogv_up, Δ) = {:.3} · rho(σlogv_down, Δ) = {:.3} · mean Δ = {:.4}",
            fmt.name(),
            spearman(&up, &delta),
            spearman(&dn, &delta),
            delta.iter().sum::<f64>() / n_layer as f64
        );
    }

    if a.e2e {
        println!(
            "\n## end-to-end per-family retention ({} held-out tokens; KL(ref‖arm), golden ΔNLL, argmax flips)\n",
            eval_tokens.len() - 1
        );
        println!("| fmt | family | arm | KL | ΔNLL | |ΔNLL| | flips |");
        println!("|---|---|---|---|---|---|---|");
        let mut golden = GoldenNllScratch::with_vocab(config.vocab_size);
        let t2 = Instant::now();
        for (fi, &fmt) in QuantFormat::ALL.iter().enumerate() {
            for (fam, fam_name) in FAMILIES.iter().enumerate() {
                for (arm, arm_name) in ARMS.iter().enumerate() {
                    let mut w = weights.clone();
                    w.layers.par_iter_mut().enumerate().for_each(|(l, lw)| {
                        let c = &scales[l][fi][arm];
                        let mut up_a = lw.up_proj.dense_data().to_vec();
                        let mut dn_a = lw.down_proj.dense_data().to_vec();
                        apply_pair_scale(&mut up_a, &mut dn_a, n, n, c);
                        if fam != 0 {
                            up_a = round_trip_matrix(fmt, &up_a, d_ff, n);
                        }
                        if fam != 1 {
                            dn_a = round_trip_matrix(fmt, &dn_a, n, d_ff);
                        }
                        if fam == 2 {
                            let gq = round_trip_matrix(fmt, lw.gate_proj.dense_data(), d_ff, n);
                            lw.gate_proj.dense_data_mut().copy_from_slice(&gq);
                        }
                        lw.up_proj.dense_data_mut().copy_from_slice(&up_a);
                        lw.down_proj.dense_data_mut().copy_from_slice(&dn_a);
                    });
                    let r = e2e_read(&w, &config, &rope, &eval_tokens, &ref_logits, &mut golden);
                    println!(
                        "| {} | {fam_name} | {arm_name} | {:.5e} | {:+.5e} | {:.5e} | {:.4} |",
                        fmt.name(),
                        r.kl,
                        r.dnll,
                        r.abs_dnll,
                        r.flips
                    );
                }
            }
        }
        println!("\n# e2e phase {:.1}s", t2.elapsed().as_secs_f32());
    }
    println!("\n# total {:.1}s", t_all.elapsed().as_secs_f32());
    Ok(())
}
