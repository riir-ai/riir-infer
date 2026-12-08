//! Issue 1255 T3 — the SNMF group-candidate confirmation GOAT cell.
//!
//! FOUR arms at the SAME candidate budget, joined against the completed
//! interventional census table (Issue 1241 base full sweep — the
//! confirmation oracle; deterministic per-candidate verdicts at the
//! pinned floor/band posture make the completed table THE interventional
//! measurement, per the Bench-1309 execution-identity law):
//!
//! - (a) SNMF group candidates — per layer, [`Snmf`] at the T0 posture
//!   (semi-NMF, closed-form ridge Z, hard WTA); every feature is a
//!   group, its delegate = the top-|z| support member, groups ranked by
//!   Y row-energy desc, ties (layer, feature) asc. Primary arm.
//! - (b) `census_screen::screen_auroc` top-k singles — the shipped
//!   per-unit activation screen over the SAME capture; per-position
//!   ag_news class labels recovered from the corpus pages (one-vs-rest
//!   per class present in the window, unit score = max |AUROC−½|), rank
//!   desc. The deciding baseline.
//! - (c) `ica_lens` FastICA directions — strict (no adaptive refit),
//!   per component the nominee = argmax |writing-map column|, ranked by
//!   |excess kurtosis| desc, ties (layer, component) asc. The §3-mandated
//!   classical-decomposition A/B.
//! - (d) seeded random singles — floor control only, never deciding.
//!
//! Bars + floors + the bootstrap live in `riir_infer_core::snmf_confirm`
//! (the decision layer; fixture gates in `tests/i1255_t3_confirm_gates.rs`).
//! Offline lane only — never a serving path, never a perf claim.
//!
//! ```bash
//! cargo run --release --features closed_form_write,neuron_census \
//!     --example snmf_t3_confirm_cell -- \
//!     --gguf /Users/katopz/git/riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf \
//!     --corpus /Users/katopz/git/riir-reflex/.raw/datasets/ag_news \
//!     --artifact ~/riir-bench/i1255/base/neuron_census.canonical \
//!     --out ~/riir-bench/i1255/t3_cell/
//! ```

use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, bail};
use rayon::prelude::*;
use riir_infer_core::closed_form_write::CaptureSink;
use riir_infer_core::corpus_text::load_corpus_pages;
use riir_infer_core::deltanet::effective_rotary_dim;
use riir_infer_core::deltanet::forward::{
    HybridCache, HybridForwardScratch, PrefillContext, prefill_qwen_deltanet_into,
};
use riir_infer_core::gguf_loader::{GgmlType, GgufFile, load_qwen_deltanet_weights_gguf};
use riir_infer_core::neuron_census::{CensusVerdict, parse_artifact};
use riir_infer_core::rope::RopeFreqTable;
use riir_infer_core::snmf_confirm::{
    self, Nominee, SplitMix64, T3Verdict, BAR_A_VS_B, BAR_A_VS_C, MIN_CONFIRMATIONS,
};
use riir_infer_core::tokenizer::BpeTokenizer;

const RANDOM_SEED_TAG: u64 = 0x724E_4430; // "rND0"-class tag, hex-legal
const BOOT_SEED_TAG: u64 = 0x733C_0001; // t3 cell 1

// ── posture constants (the pre-registered T3 posture) ───────────────────

/// Budget per arm (floor-support arithmetic: MIN_CONFIRMATIONS ÷ the
/// base-table overall rate 510/86016 = 5,059 → 6,000 covers any arm at
/// or above the random rate; the SNMF supply k×layers == 6,000 exactly).
const BUDGET: usize = 6_000;
/// SNMF groups per layer (the T0 k posture scaled to supply the budget:
/// 250 × 24 layers = 6,000).
const K_PER_LAYER: usize = 250;
/// FastICA components per layer (the classical fixed-point posture; the
/// measured m-linear cost keeps this at the katgpt default scale — the
/// arm's supply 64×24 = 1,536 is SUPPLY-SHORT vs BUDGET by design, a
/// pre-registered disclosure: the density comparison stays valid, the
/// floor risk isolates to this arm).
const ICA_COMPONENTS: usize = 64;
/// Concurrent FastICA layer lanes (each fit is single-threaded).
const ICA_LANES: usize = 10;
/// SNMF iterations (the T0 posture).
const ITERS: usize = 1500;
const LAMBDA: f64 = 1e-2;
const WTA_PCT: f64 = 1.0;
/// Capture window (the T0 posture — the digest must reproduce).
const WINDOW: usize = 768;

const DEFAULT_GGUF: &str = "/Users/katopz/git/riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf";
const DEFAULT_CORPUS: &str = "/Users/katopz/git/riir-reflex/.raw/datasets/ag_news";
const DEFAULT_ARTIFACT: &str = "/Users/katopz/riir-bench/i1255/base/neuron_census.canonical";

// ── Snmf (the T0 example's factorization, verbatim math) ────────────────
// Copied from examples/snmf_census_cell.rs — the T0/T2 lane's own
// self-contained example pattern (the primitive home decision is T4's,
// gated on this cell's verdict; a lib move before the verdict would
// presume the GOAT).

const CONV_TOL: f64 = 1e-12;
const CONV_PATIENCE: usize = 6;
const OBJ_EVERY: usize = 25;

struct SplitMix64Cell(u64);

impl SplitMix64Cell {
    fn next_unit(&mut self) -> f64 {
        loop {
            let z = self.next_u64();
            let v = (z >> 11) as f64 / (1u64 << 53) as f64;
            if v < 1.0 {
                return v;
            }
        }
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49B1_3311_1E85);
        z ^ (z >> 31)
    }
}

struct Snmf {
    n: usize,
    d: usize,
    k: usize,
    a: Vec<Vec<f64>>,
    at: Vec<Vec<f64>>,
    z: Vec<f64>,
    y: Vec<f64>,
    lambda: f64,
    wta: usize,
}

impl Snmf {
    fn new(a_rows: &[Vec<f64>], k: usize, lambda: f64, wta_pct: f64, seed: u64) -> Self {
        let n = a_rows.len();
        let d = a_rows[0].len();
        let wta = (((wta_pct / 100.0) * d as f64).ceil() as usize).clamp(1, d);
        let mut rng = SplitMix64Cell(seed);
        let y: Vec<f64> = (0..k * n).map(|_| rng.next_unit()).collect();
        Self {
            n,
            d,
            k,
            a: a_rows.to_vec(),
            at: Vec::new(),
            z: vec![0.0; d * k],
            y,
            lambda,
            wta,
        }
    }

    fn build_transpose(&mut self) {
        self.at = vec![vec![0.0; self.n]; self.d];
        for (s, row) in self.a.iter().enumerate() {
            for (r, &v) in row.iter().enumerate() {
                self.at[r][s] = v;
            }
        }
    }

    fn ridge_z_step(&mut self) {
        let (n, d, k) = (self.n, self.d, self.k);
        let mut m = vec![0.0f64; k * k];
        for j in 0..k {
            for i in j..k {
                let yj = &self.y[j * n..(j + 1) * n];
                let yi = &self.y[i * n..(i + 1) * n];
                let dot: f64 = yj.iter().zip(yi.iter()).map(|(&x, &v)| x * v).sum();
                m[j * k + i] = dot;
                m[i * k + j] = dot;
            }
            m[j * k + j] += self.lambda;
        }
        let w = 2 * k;
        let mut aug = vec![0.0f64; k * w];
        for j in 0..k {
            aug[j * w..j * w + k].copy_from_slice(&m[j * k..(j + 1) * k]);
            aug[j * w + k + j] = 1.0;
        }
        for col in 0..k {
            let mut piv = col;
            let mut best = aug[col * w + col].abs();
            for r in (col + 1)..k {
                let v = aug[r * w + col].abs();
                if v > best {
                    best = v;
                    piv = r;
                }
            }
            if best < 1e-300 {
                panic!(
                    "ridge step: singular normal matrix (lambda={})",
                    self.lambda
                );
            }
            if piv != col {
                for c in 0..w {
                    aug.swap(col * w + c, piv * w + c);
                }
            }
            let inv = 1.0 / aug[col * w + col];
            for c in 0..w {
                aug[col * w + c] *= inv;
            }
            for r in 0..k {
                if r == col {
                    continue;
                }
                let f = aug[r * w + col];
                if f == 0.0 {
                    continue;
                }
                for c in 0..w {
                    aug[r * w + c] -= f * aug[col * w + c];
                }
            }
        }
        let mut minv_t = vec![0.0f64; k * k];
        for i in 0..k {
            for j in 0..k {
                minv_t[j * k + i] = aug[i * w + k + j];
            }
        }
        let (at, y, minv_t) = (&self.at, &self.y, &minv_t);
        let chunk = (d / 24).max(1);
        let ranges: Vec<(usize, usize)> = (0..d)
            .step_by(chunk)
            .map(|r0| (r0, (r0 + chunk).min(d)))
            .collect();
        let updates: Vec<(usize, Vec<f64>)> = ranges
            .par_iter()
            .map(|&(r0, r1)| {
                let mut out = vec![0.0f64; (r1 - r0) * k];
                let mut b = vec![0.0f64; k];
                for (ri, r) in (r0..r1).enumerate() {
                    let at_row = &at[r];
                    for (i, y_row) in y.chunks_exact(n).enumerate() {
                        b[i] = at_row.iter().zip(y_row.iter()).map(|(&x, &v)| x * v).sum();
                    }
                    for (j, mrow) in minv_t.chunks_exact(k).enumerate() {
                        out[ri * k + j] = b.iter().zip(mrow.iter()).map(|(&x, &v)| x * v).sum();
                    }
                }
                (r0, out)
            })
            .collect();
        for (r0, out) in updates {
            self.z[r0 * k..r0 * k + out.len()].copy_from_slice(&out);
        }
    }

    fn y_update(&mut self) {
        let (n, d, k) = (self.n, self.d, self.k);
        let zt: Vec<Vec<f64>> = (0..k)
            .map(|j| (0..d).map(|r| self.z[r * k + j]).collect())
            .collect();
        let mut zz = vec![0.0f64; k * k];
        for j in 0..k {
            for i in j..k {
                let dot: f64 = zt[j].iter().zip(zt[i].iter()).map(|(&x, &v)| x * v).sum();
                zz[j * k + i] = dot;
                zz[i * k + j] = dot;
            }
        }
        let (a_ref, y_ref) = (&self.a, &self.y);
        let updates: Vec<(usize, Vec<f64>)> = (0..n)
            .into_par_iter()
            .map(|s| {
                let a_row = &a_ref[s];
                let mut new_col = vec![0.0f64; k];
                for j in 0..k {
                    let za: f64 = a_row.iter().zip(zt[j].iter()).map(|(&x, &v)| x * v).sum();
                    let neg = (-za).max(0.0);
                    let zz_y: f64 = zz[j * k..(j + 1) * k]
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| v * y_ref[i * n + s])
                        .sum();
                    let den = neg + zz_y;
                    let num = za.max(0.0);
                    new_col[j] = if den > 1e-12 {
                        y_ref[j * n + s] * num / (den + 1e-12)
                    } else {
                        0.0
                    };
                }
                (s, new_col)
            })
            .collect();
        for (s, col) in updates {
            for (j, v) in col.into_iter().enumerate() {
                self.y[j * n + s] = v;
            }
        }
    }

    fn normalize_and_wta(&mut self) {
        let (d, k) = (self.d, self.k);
        let mut keep = vec![false; d];
        for j in 0..k {
            let nrm: f64 = (0..d)
                .map(|r| self.z[r * k + j] * self.z[r * k + j])
                .sum::<f64>()
                .sqrt();
            if nrm <= 1e-300 {
                continue;
            }
            for s in 0..self.n {
                self.y[j * self.n + s] *= nrm;
            }
            for r in 0..d {
                self.z[r * k + j] /= nrm;
            }
            let mut col: Vec<(f64, usize)> =
                (0..d).map(|r| (self.z[r * k + j].abs(), r)).collect();
            col.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            keep.iter_mut().for_each(|v| *v = false);
            for &(_, r) in col.iter().take(self.wta) {
                keep[r] = true;
            }
            for (r, &keep_r) in keep.iter().enumerate() {
                if !keep_r {
                    self.z[r * k + j] = 0.0;
                }
            }
        }
    }

    fn run_progress(&mut self, iters: usize, layer: usize) {
        self.build_transpose();
        self.ridge_z_step();
        self.normalize_and_wta();
        let mut last = self.rel_residual();
        let mut stall = 0usize;
        let t0 = std::time::Instant::now();
        for it in 1..=iters {
            self.y_update();
            self.ridge_z_step();
            self.normalize_and_wta();
            if it % OBJ_EVERY == 0 {
                let cur = self.rel_residual();
                eprintln!(
                    "# layer {layer} snmf it {it}/{iters} rel {cur:.4} ({:.1}s)",
                    t0.elapsed().as_secs_f32()
                );
                if (last - cur).abs() < CONV_TOL * last.max(1e-300) {
                    stall += 1;
                    if stall >= CONV_PATIENCE {
                        eprintln!("# layer {layer} snmf converged at it {it}");
                        break;
                    }
                } else {
                    stall = 0;
                }
                last = cur;
            }
        }
    }

    fn run(&mut self, iters: usize) {
        self.build_transpose();
        self.ridge_z_step();
        self.normalize_and_wta();
        let mut last = self.rel_residual();
        let mut stall = 0usize;
        for it in 1..=iters {
            self.y_update();
            self.ridge_z_step();
            self.normalize_and_wta();
            if it % OBJ_EVERY == 0 {
                let cur = self.rel_residual();
                if (last - cur).abs() < CONV_TOL * last.max(1e-300) {
                    stall += 1;
                    if stall >= CONV_PATIENCE {
                        break;
                    }
                } else {
                    stall = 0;
                }
                last = cur;
            }
        }
    }

    fn rel_residual(&self) -> f64 {
        let (n, d, k) = (self.n, self.d, self.k);
        let a_partials: Vec<f64> = self
            .a
            .par_iter()
            .map(|row| row.iter().map(|&x| x * x).sum::<f64>())
            .collect();
        let a_norm = a_partials.iter().sum::<f64>().sqrt();
        let (a_ref, z_ref, y_ref) = (&self.a, &self.z, &self.y);
        let ss_partials: Vec<f64> = (0..n)
            .into_par_iter()
            .map(|s| {
                let a_row = &a_ref[s];
                let mut acc = 0.0;
                for r in 0..d {
                    let mut zy = 0.0;
                    for j in 0..k {
                        zy += z_ref[r * k + j] * y_ref[j * n + s];
                    }
                    let e = a_row[r] - zy;
                    acc += e * e;
                }
                acc
            })
            .collect();
        let ss = ss_partials.iter().sum::<f64>();
        if a_norm <= 0.0 {
            return 0.0;
        }
        ss.sqrt() / a_norm
    }

    /// Per-feature (delegate, y_energy, support_len): delegate = the
    /// top-|z| support member (ties lowest row index — the WTA sort rule).
    fn group_nominees(&self) -> Vec<(u32, f64)> {
        let (d, k) = (self.d, self.k);
        let mut out = Vec::with_capacity(k);
        for j in 0..k {
            let energy: f64 = self.y[j * self.n..(j + 1) * self.n].iter().sum();
            let mut best = (0.0f64, u32::MAX);
            for r in 0..d {
                let v = self.z[r * k + j];
                if v == 0.0 {
                    continue;
                }
                let av = v.abs();
                if av > best.0 {
                    best = (av, r as u32);
                }
            }
            if best.1 == u32::MAX {
                continue; // an all-zero support group nominates nothing
            }
            out.push((best.1, energy));
        }
        out
    }
}

// ── arm builders ────────────────────────────────────────────────────────

struct PerLayerArms {
    /// (delegate, y_energy) per group.
    snmf_groups: Vec<(u32, f64)>,
    /// unit → max |AUROC−½| over the classes present in the window.
    screen_scores: Vec<f64>,
    /// (nominee, |kurtosis|) per FastICA component.
    ica_dirs: Vec<(u32, f64)>,
}

fn parse_args() -> Result<(PathBuf, PathBuf, PathBuf, PathBuf, Option<String>, bool, usize, bool)> {
    let mut gguf = PathBuf::from(DEFAULT_GGUF);
    let mut corpus = PathBuf::from(DEFAULT_CORPUS);
    let mut artifact = PathBuf::from(DEFAULT_ARTIFACT);
    let mut out = PathBuf::from("~/riir-bench/i1255/t3_cell");
    let mut layers: Option<String> = None;
    let mut probe = false;
    let mut iters = ITERS;
    let mut skip_ica = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--gguf" => gguf = PathBuf::from(args.next().context("--gguf needs a path")?),
            "--corpus" => corpus = PathBuf::from(args.next().context("--corpus needs a path")?),
            "--artifact" => {
                artifact = PathBuf::from(args.next().context("--artifact needs a path")?)
            }
            "--out" => out = PathBuf::from(args.next().context("--out needs a path")?),
            "--layers" => layers = Some(args.next().context("--layers needs a list")?),
            "--probe" => probe = true,
            "--skip-ica" => skip_ica = true,
            "--iters" => iters = args.next().context("--iters needs N")?.parse()?,
            other => bail!("unknown arg {other}"),
        }
    }
    Ok((gguf, corpus, artifact, out, layers, probe, iters, skip_ica))
}

fn main() -> Result<()> {
    let (gguf, corpus, artifact_path, out, layers_arg, probe, iters, skip_ica) = parse_args()?;
    let t_start = std::time::Instant::now();

    // ── the confirmation oracle: the completed base table ──
    let artifact_bytes = std::fs::read(&artifact_path)
        .with_context(|| format!("read artifact {}", artifact_path.display()))?;
    let (header, rows) = parse_artifact(&artifact_bytes)
        .context("parse census artifact (trailer + row census)")?;
    println!(
        "# oracle: {} | rows {} | weights digest {} | push_scale {} floor {:+e} band {}",
        artifact_path.display(),
        rows.len(),
        hex_prefix(&header.weights_digest),
        header.push_scale,
        header.abs_floor,
        header.band_ratio,
    );
    let mut widths: std::collections::BTreeMap<u8, usize> = Default::default();
    let mut switch_count = 0usize;
    for r in &rows {
        widths
            .entry(r.layer)
            .and_modify(|w| *w = (*w).max(r.column as usize + 1))
            .or_insert(r.column as usize + 1);
        if r.verdict == CensusVerdict::SwitchFound {
            switch_count += 1;
        }
    }
    let layer_widths: Vec<(u8, usize)> = widths.into_iter().collect();
    let population: usize = layer_widths.iter().map(|(_, w)| *w).sum();
    let overall_rate = switch_count as f64 / population as f64;
    println!(
        "# oracle census: population {population} · switches {switch_count} · overall rate {overall_rate:.5} · floor support B = {BUDGET}"
    );

    // (layer, column) → SwitchFound? — a flat bitset keyed by the table.
    let layer_base: std::collections::HashMap<u8, usize> = layer_widths
        .iter()
        .scan(0usize, |acc, (_, w)| {
            let b = *acc;
            *acc += *w;
            Some(b)
        })
        .zip(layer_widths.iter().map(|(l, _)| *l))
        .map(|(b, l)| (l, b))
        .collect();
    let mut oracle_bits = vec![false; population];
    for r in &rows {
        if r.verdict == CensusVerdict::SwitchFound {
            let base = layer_base[&r.layer];
            oracle_bits[base + r.column as usize] = true;
        }
    }
    let oracle = |nom: Nominee| -> bool {
        let Some(&base) = layer_base.get(&nom.layer) else {
            return false; // a nominee outside the table cannot confirm
        };
        let Some(slot) = oracle_bits.get(base + nom.column as usize) else {
            return false; // u32::MAX-class delegates never confirm
        };
        *slot
    };

    // ── corpus: pages + per-row texts and classes (arm (b)'s labels) ──
    let pages = load_corpus_pages(&corpus)
        .with_context(|| format!("load corpus {}", corpus.display()))?;
    let corpus_text: String = {
        let mut t = String::new();
        for (_, text) in &pages {
            t.push_str(text);
        }
        t
    };
    let corpus_digest = blake3::hash(corpus_text.as_bytes()).to_hex().to_string();
    // Per-row (text, class) in concatenation order — the SAME extraction
    // the corpus loader does, plus the class field. Sorted file order =
    // the loader's order.
    let mut row_texts: Vec<String> = Vec::new();
    let mut row_class: Vec<Option<u8>> = Vec::new();
    let mut page_files: Vec<PathBuf> = std::fs::read_dir(&corpus)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".json") && (n.starts_with("page_") || n.contains('-')))
        })
        .collect();
    page_files.sort();
    for f in &page_files {
        let raw = std::fs::read_to_string(f)?;
        let v: serde_json::Value = serde_json::from_str(&raw)?;
        if let Some(rs) = v.get("rows").and_then(|r| r.as_array()) {
            for row in rs {
                if let Some(t) = row.pointer("/row/text").and_then(|t| t.as_str()) {
                    let mut text = String::from(t);
                    text.push('\n');
                    let class = row
                        .pointer("/row/label")
                        .and_then(|l| l.as_u64())
                        .map(|l| l as u8);
                    row_texts.push(text);
                    row_class.push(class);
                }
            }
        }
    }
    println!(
        "# corpus: {} pages · {} rows (class-labeled {}) · digest {}",
        page_files.len(),
        row_texts.len(),
        row_class.iter().flatten().count(),
        &corpus_digest[..16.min(corpus_digest.len())]
    );

    // ── model + capture (the T0 seam, verbatim) ──
    let probe_gguf =
        GgufFile::open(&gguf).with_context(|| format!("open {}", gguf.display()))?;
    let is_ternary = probe_gguf
        .tensor_info("token_embd.weight")
        .map(|info| matches!(info.ggml_type, GgmlType::Q2_0 | GgmlType::PTQ1_0))
        .unwrap_or(false);
    if is_ternary {
        bail!("ternary GGUF refused — the dense capture seam is the only write-site");
    }
    let tokens = {
        let tok = BpeTokenizer::from_gguf(&probe_gguf).context("BPE tokenizer")?;
        tok.encode(&corpus_text)
    };
    if tokens.len() < WINDOW {
        bail!("corpus encodes {} tokens < window {WINDOW}", tokens.len());
    }
    let seq: Vec<usize> = tokens[..WINDOW].to_vec();

    // Position → ag_news class (the per-row token offsets over the SAME
    // corpus text; ±1-token seam noise at the ~dozen row boundaries is
    // the disclosed approximation — AUROC is rank-based over the window).
    let tok2 = BpeTokenizer::from_gguf(&probe_gguf).context("BPE tokenizer (mapping)")?;
    let mut pos_class: Vec<Option<u8>> = Vec::with_capacity(WINDOW);
    'outer: for (text, class) in row_texts.iter().zip(row_class.iter()) {
        let row_toks = tok2.encode(text);
        for _ in 0..row_toks.len() {
            if pos_class.len() == WINDOW {
                break 'outer;
            }
            pos_class.push(*class);
        }
    }
    while pos_class.len() < WINDOW {
        pos_class.push(None);
    }
    let mut class_census = [0usize; 4];
    for c in pos_class.iter().flatten() {
        class_census[*c as usize] += 1;
    }
    println!("# window class census (positions): {class_census:?}");

    let (config, weights) = load_qwen_deltanet_weights_gguf(&gguf)
        .with_context(|| format!("load {}", gguf.display()))?;
    let mlp = config.mlp_hidden;
    let n_layers = weights.layers.len();
    println!(
        "# model: qwen35 hybrid | layers={n_layers} n_embd={} mlp={mlp} | load {:.1}s",
        config.n_embd,
        t_start.elapsed().as_secs_f32()
    );

    let layers_all: Vec<usize> = match &layers_arg {
        Some(spec) => spec
            .split(',')
            .map(|s| s.trim().parse::<usize>())
            .collect::<std::result::Result<Vec<_>, _>>()
            .context("--layers expects comma ints")?,
        None => (0..n_layers).collect(),
    };

    let mut cache = HybridCache::with_layer_types(&config, &weights.layer_types);
    let mut scratch = HybridForwardScratch::new(&config);
    let mut prefill_ctx = PrefillContext::new(&config, WINDOW);
    prefill_ctx.closed_form_capture = Some(CaptureSink::new(layers_all.clone()));
    let rope = RopeFreqTable::new(config.rope_theta, effective_rotary_dim(&config));
    let mut logits = vec![0.0f32; config.vocab_size];
    let t1 = std::time::Instant::now();
    prefill_qwen_deltanet_into(
        &weights,
        &config,
        &mut cache,
        &seq,
        &mut scratch,
        &rope,
        &mut prefill_ctx,
        &mut logits,
        None,
    );
    let sink = prefill_ctx
        .closed_form_capture
        .take()
        .context("capture sink vanished")?;
    println!(
        "# capture: {:.1}s ({} layers × {} positions × {} units)",
        t1.elapsed().as_secs_f32(),
        sink.layers.len(),
        sink.rows,
        sink.mlp
    );

    // Per-layer f32 rows (the T0 conversion) + the capture digest seed.
    struct LayerData {
        layer: usize,
        rows_f32: Vec<Vec<f32>>,
        rows_f64: Vec<Vec<f64>>,
        capture_digest: String,
    }
    let mut layers_data: Vec<LayerData> = Vec::with_capacity(layers_all.len());
    for (li, &layer) in layers_all.iter().enumerate() {
        let keys = &sink.keys[li];
        let rows_f32: Vec<Vec<f32>> = (0..sink.rows)
            .map(|p| keys[p * sink.mlp..(p + 1) * sink.mlp].to_vec())
            .collect();
        // The T0 digest convention (capture_digest_of): row count first,
        // then width, then the f32 row bits.
        let mut h = blake3::Hasher::new();
        h.update(&(rows_f32.len() as u64).to_le_bytes());
        h.update(&(sink.mlp as u64).to_le_bytes());
        for r in &rows_f32 {
            for v in r {
                h.update(&v.to_bits().to_le_bytes());
            }
        }
        let capture_digest = h.finalize().to_hex().to_string();
        let rows_f64: Vec<Vec<f64>> = rows_f32
            .iter()
            .map(|r| r.iter().map(|&x| x as f64).collect())
            .collect();
        layers_data.push(LayerData {
            layer,
            rows_f32,
            rows_f64,
            capture_digest,
        });
    }
    // The T0 reproduction receipt: layers 0 and 3 must match the pinned
    // capture digests (the fixture cell's pins) — a drift refuses loud.
    let t0_pins: [(usize, &str); 2] = [
        (0, "dbab1042"),
        (3, "e33cd18d"),
    ];
    for (layer, pin) in t0_pins {
        if layers_all.contains(&layer) {
            let d = &layers_data
                .iter()
                .find(|l| l.layer == layer)
                .expect("layer in capture")
                .capture_digest;
            if !d.starts_with(pin) {
                bail!(
                    "capture digest drift at layer {layer}: {d} does not reproduce the T0 pin {pin}… — the capture seam changed"
                );
            }
            println!("# capture digest layer {layer}: {pin}… ✓ (T0 pin reproduced)");
        }
    }

    // ── per-layer arms ──
    let seed_base = u64::from_le_bytes(
        blake3::hash(corpus_digest.as_bytes()).as_bytes()[..8].try_into()?,
    );
    let mut arms: Vec<PerLayerArms> = Vec::with_capacity(layers_data.len());
    // Pass 1: SNMF (rayon INSIDE each fit) + the activation screen —
    // sequential across layers.
    for ld in layers_data.iter() {
        let t2 = std::time::Instant::now();
        // (a) SNMF at the T0 posture, k = K_PER_LAYER.
        let snmf_seed = u64::from_le_bytes(
            blake3::hash(ld.capture_digest.as_bytes()).as_bytes()[..8].try_into()?,
        );
        let mut snmf = Snmf::new(&ld.rows_f64, K_PER_LAYER, LAMBDA, WTA_PCT, snmf_seed);
        snmf.run_progress(iters, ld.layer);
        let rel = snmf.rel_residual();
        let groups = snmf.group_nominees();

        // (b) the shipped screen: one-vs-rest AUROC per class present.
        let mut screen_scores = vec![0.0f64; mlp];
        {
            use katgpt_pruners::mech_attribution::census_screen::{
                ScreenParams, ScreenScratch, screen_auroc,
            };
            let mut acts = vec![0.0f32; mlp * WINDOW];
            for (p, row) in ld.rows_f32.iter().enumerate() {
                acts[p * mlp..(p + 1) * mlp].copy_from_slice(row);
            }
            for class in 0u8..4 {
                let present: Vec<bool> = pos_class
                    .iter()
                    .map(|c| c.map(|v| v == class).unwrap_or(false))
                    .collect();
                let n_pos = present.iter().filter(|&&b| b).count();
                if n_pos < 8 || WINDOW - n_pos < 8 {
                    continue; // the screen's own min_per_class floor
                }
                let params = ScreenParams {
                    seed: seed_base ^ (class as u64).wrapping_mul(0x9E37),
                    ..ScreenParams::default()
                };
                let mut scr = ScreenScratch::new(WINDOW, params.n_scrambles);
                let mut out = vec![katgpt_pruners::mech_attribution::census_screen::UnitScreen::default(); mlp];
                let verdict = screen_auroc(&acts, mlp, &present, &params, &mut scr, &mut out);
                if matches!(verdict, katgpt_pruners::mech_attribution::census_screen::ScreenVerdict::Screened { .. }) {
                    for u in &out {
                        let eff = (u.auroc - 0.5).abs();
                        if eff > screen_scores[u.unit as usize] {
                            screen_scores[u.unit as usize] = eff;
                        }
                    }
                }
            }
        }

        println!(
            "# layer {}: snmf rel {rel:.4} ({:.1}s) · groups {} · screen max {:.3}",
            ld.layer,
            t2.elapsed().as_secs_f32(),
            groups.len(),
            screen_scores.iter().cloned().fold(0.0f64, f64::max),
        );
        arms.push(PerLayerArms {
            snmf_groups: groups,
            screen_scores,
            ica_dirs: Vec::new(), // pass 2 fills this concurrently
        });
    }

    // Pass 2: strict FastICA (no adaptive refit) — the whitening eig is
    // a scalar cyclic Jacobi (3n³ × ≥20 sweeps at D=3584 ≈ 45-90 min per
    // layer, measured) — single-threaded and m-independent, so layers run
    // CONCURRENTLY (ICA_LANES at a time).
    if skip_ica {
        println!("# pass 2 SKIPPED (--skip-ica) — arm (c) empty, the join runs with the glue exercised only");
    } else {
        use katgpt_spectral::ica_lens::{FastIcaConfig, FastIcaScratch, fastica_into}; // dev-dep
        println!(
            "# pass 2: ica {} components/layer × {} layers, {} lanes",
            ICA_COMPONENTS,
            layers_data.len(),
            ICA_LANES
        );
        let t_ica = std::time::Instant::now();
        let configs: Vec<FastIcaConfig> = (0..layers_data.len())
            .map(|_| FastIcaConfig {
                n_components: ICA_COMPONENTS,
                adaptive_refit: false,
                min_components: ICA_COMPONENTS,
                ..FastIcaConfig::default()
            })
            .collect();
        let results: Vec<std::sync::Mutex<Option<Vec<(u32, f64)>>>> = (0..layers_data.len())
            .map(|_| std::sync::Mutex::new(None))
            .collect();
        for chunk_start in (0..layers_data.len()).step_by(ICA_LANES) {
            let chunk_end = (chunk_start + ICA_LANES).min(layers_data.len());
            rayon::scope_fifo(|scope| {
                for idx in chunk_start..chunk_end {
                    let ld = &layers_data[idx];
                    let results = &results;
                    let configs = &configs;
                    scope.spawn_fifo(move |_| {
                    let t3 = std::time::Instant::now();
                    let flat: Vec<f32> = ld.rows_f32.iter().flatten().copied().collect();
                    let mut scr = FastIcaScratch::with_capacity(WINDOW, mlp, ICA_COMPONENTS);
                    let mut reading = vec![0.0f32; ICA_COMPONENTS * mlp];
                    let mut writing = vec![0.0f32; mlp * ICA_COMPONENTS];
                    let mut scores = vec![0.0f32; WINDOW * ICA_COMPONENTS];
                    let mut kurt = vec![0.0f32; ICA_COMPONENTS];
                    let mut lim = vec![0.0f32; ICA_COMPONENTS];
                    let res = fastica_into(
                        &flat,
                        WINDOW,
                        mlp,
                        &configs[idx],
                        &mut scr,
                        &mut reading,
                        &mut writing,
                        &mut scores,
                        &mut kurt,
                        &mut lim,
                    );
                    let mut dirs = Vec::with_capacity(res.m_eff);
                    for j in 0..res.m_eff {
                        // nominee = argmax |writing-map column j| (ties lowest unit).
                        let mut best = (0.0f64, u32::MAX);
                        for u in 0..mlp {
                            let v = res.writing_map[u * ICA_COMPONENTS + j].abs() as f64;
                            if v > best.0 {
                                best = (v, u as u32);
                            }
                        }
                        dirs.push((best.1, res.component_kurtosis[j].abs() as f64));
                    }
                    println!(
                        "# layer {} ica: status {:?} m_eff {} unstable {} · {:.1}s",
                        ld.layer,
                        res.status,
                        res.m_eff,
                        res.n_unstable,
                        t3.elapsed().as_secs_f32()
                    );
                    *results[idx].lock().expect("ica result lock") = Some(dirs);
                    });
                }
            });
        }
        for (idx, slot) in results.iter().enumerate() {
            let dirs = slot
                .lock()
                .expect("ica result lock")
                .take()
                .expect("ica lane wrote its result");
            arms[idx].ica_dirs = dirs;
        }
        println!("# pass 2 done: {:.1}s", t_ica.elapsed().as_secs_f32());
    }

    if probe {
        println!("# probe: arms built — stopping before the join (no verdict read)");
        return Ok(());
    }

    // ── rank + budget per arm ──
    // (a) groups ranked by Y-energy desc, ties (layer asc, feature asc —
    // the per-layer lists are already in feature order).
    {
        let mut ranked: Vec<(u8, u32, f64)> = Vec::new();
        for (li, la) in arms.iter().enumerate() {
            for (delegate, energy) in la.snmf_groups.iter() {
                ranked.push((li as u8, *delegate, *energy));
            }
        }
        ranked.sort_by(|x, y| y.2.total_cmp(&x.2).then(x.0.cmp(&y.0)).then(x.1.cmp(&y.1)));
        let a_order: Vec<Nominee> = ranked
            .iter()
            .take(BUDGET)
            .map(|(l, c, _)| Nominee {
                layer: layer_id(*l, &layers_all),
                column: *c,
            })
            .collect();
        // (b) unit scores ranked desc, ties (layer asc, unit asc).
        let mut ranked_b: Vec<(u8, u32, f64)> = Vec::new();
        for (li, la) in arms.iter().enumerate() {
            for (u, &s) in la.screen_scores.iter().enumerate() {
                ranked_b.push((li as u8, u as u32, s));
            }
        }
        ranked_b.sort_by(|x, y| y.2.total_cmp(&x.2).then(x.0.cmp(&y.0)).then(x.1.cmp(&y.1)));
        let b_order: Vec<Nominee> = ranked_b
            .iter()
            .take(BUDGET)
            .map(|(l, c, _)| Nominee {
                layer: layer_id(*l, &layers_all),
                column: *c,
            })
            .collect();
        // (c) components by |kurtosis| desc, ties (layer asc, comp asc).
        let mut ranked_c: Vec<(u8, u32, f64)> = Vec::new();
        for (li, la) in arms.iter().enumerate() {
            for (j, (nom, kurt)) in la.ica_dirs.iter().enumerate() {
                ranked_c.push((li as u8, *nom, *kurt));
                let _ = j;
            }
        }
        ranked_c.sort_by(|x, y| y.2.total_cmp(&x.2).then(x.0.cmp(&y.0)).then(x.1.cmp(&y.1)));
        let c_order: Vec<Nominee> = ranked_c
            .iter()
            .take(BUDGET)
            .map(|(l, c, _)| Nominee {
                layer: layer_id(*l, &layers_all),
                column: *c,
            })
            .collect();
        // (d) seeded random singles, without replacement — capped at the
        // scope's population (a reduced-layer run has fewer candidates
        // than BUDGET; the loop would never fill otherwise).
        let mut rng = SplitMix64(seed_base ^ RANDOM_SEED_TAG);
        let scope_population: usize = layers_all
            .iter()
            .map(|l| {
                layer_widths
                    .iter()
                    .find(|(lw, _)| *lw == *l as u8)
                    .map(|(_, w)| *w)
                    .unwrap_or(0)
            })
            .sum();
        let d_target = BUDGET.min(scope_population);
        let mut d_order: Vec<Nominee> = Vec::with_capacity(d_target);
        let mut used = std::collections::BTreeSet::new();
        while d_order.len() < d_target {
            let li = rng.next_below(layers_all.len());
            let layer = layers_all[li] as u8;
            let w = layer_widths.iter().find(|(l, _)| *l == layer).map(|(_, w)| *w).unwrap_or(0);
            if w == 0 {
                continue;
            }
            let col = rng.next_below(w) as u32;
            let nom = Nominee { layer, column: col };
            if used.insert(nom) {
                d_order.push(nom);
            }
        }

        let seed = seed_base ^ BOOT_SEED_TAG;
        let outcome =
            snmf_confirm::run_confirm(&a_order, &b_order, &c_order, &d_order, &oracle, seed);
        print_outcome(&outcome, &layers_all);
        write_receipt(&out, &outcome, &corpus_digest, &artifact_path)?;
    }
    Ok(())
}

fn layer_id(local_idx: u8, layers_all: &[usize]) -> u8 {
    layers_all[local_idx as usize] as u8
}

fn hex_prefix(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s.chars().take(16).collect()
}

fn print_outcome(outcome: &snmf_confirm::T3Outcome, _layers_all: &[usize]) {
    let show = |name: &str, a: &snmf_confirm::ArmConfirm| {
        println!(
            "# arm ({name}): nominated {} · deduped {} · confirmed {} · density {:.5}",
            a.nominated, a.nominees, a.confirmed, a.density
        );
    };
    show("a", &outcome.a);
    show("b", &outcome.b);
    show("c", &outcome.c);
    show("d", &outcome.d);
    let cmp = |name: &str, c: &snmf_confirm::Comparison, bar: f64| {
        println!(
            "# {name}: ratio {:.3}× (bar ≥ {bar}) · bootstrap LCL95 {:.3} (bar > 1.0) · wilson crosscheck {:.3} · {}",
            c.ratio,
            c.lcl95,
            c.wilson_crosscheck,
            if c.bar_met && c.lcl_met { "PASS" } else { "FAIL" }
        );
    };
    cmp("a_vs_b", &outcome.vs_b, BAR_A_VS_B);
    cmp("a_vs_c", &outcome.vs_c, BAR_A_VS_C);
    println!(
        "# floors (≥ {MIN_CONFIRMATIONS} per deciding arm): a {} b {} c {}",
        outcome.a.confirmed >= MIN_CONFIRMATIONS,
        outcome.b.confirmed >= MIN_CONFIRMATIONS,
        outcome.c.confirmed >= MIN_CONFIRMATIONS
    );
    match &outcome.verdict {
        T3Verdict::Pass => println!("# T3 VERDICT: PASS — all deciding bars met"),
        T3Verdict::Negative { failed } => {
            println!("# T3 VERDICT: NEGATIVE — failing: {failed:?}")
        }
        T3Verdict::Undecided { short } => {
            println!("# T3 VERDICT: UNDECIDED — short arms: {short:?}")
        }
    }
}

fn write_receipt(
    out: &Path,
    outcome: &snmf_confirm::T3Outcome,
    corpus_digest: &str,
    artifact: &Path,
) -> Result<()> {
    std::fs::create_dir_all(out)?;
    let p = out.join("receipt.md");
    let body = format!(
        "# Issue 1255 T3 — SNMF group-candidate confirmation GOAT receipt\n\n\
         - oracle: {} (the completed 1241 base table; execution-identity per Bench 1309)\n\
         - corpus digest: {corpus_digest}\n\
         - budget {BUDGET}/arm · k {K_PER_LAYER}/layer · ica {ICA_COMPONENTS}/layer · iters {ITERS}\n\
         - floors ≥ {MIN_CONFIRMATIONS} · bars {BAR_A_VS_B}×/(b), {BAR_A_VS_C}×/(c) · bootstrap {} resamples seed {}\n\n\
         - arm (a): nominated {} deduped {} confirmed {} density {:.5}\n\
         - arm (b): nominated {} deduped {} confirmed {} density {:.5}\n\
         - arm (c): nominated {} deduped {} confirmed {} density {:.5}\n\
         - arm (d): nominated {} deduped {} confirmed {} density {:.5}\n\n\
         - a_vs_b: ratio {:.3} lcl95 {:.3} wilson {:.3}\n\
         - a_vs_c: ratio {:.3} lcl95 {:.3} wilson {:.3}\n\n\
         verdict: {:?}\n",
        artifact.display(),
        outcome.resamples,
        outcome.seed,
        outcome.a.nominated, outcome.a.nominees, outcome.a.confirmed, outcome.a.density,
        outcome.b.nominated, outcome.b.nominees, outcome.b.confirmed, outcome.b.density,
        outcome.c.nominated, outcome.c.nominees, outcome.c.confirmed, outcome.c.density,
        outcome.d.nominated, outcome.d.nominees, outcome.d.confirmed, outcome.d.density,
        outcome.vs_b.ratio, outcome.vs_b.lcl95, outcome.vs_b.wilson_crosscheck,
        outcome.vs_c.ratio, outcome.vs_c.lcl95, outcome.vs_c.wilson_crosscheck,
        outcome.verdict,
    );
    std::fs::write(&p, body)?;
    println!("# receipt: {}", p.display());
    Ok(())
}
