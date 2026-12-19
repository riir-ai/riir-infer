//! Issue 1352 T2 — the TCQ8/KM-15 three-arm quality cell driver over a
//! qwen35-hybrid GGUF, plus the `--g2b` matched-backend decode-latency arm.
//!
//! OFFLINE MEASUREMENT LANE — never a serving path, never a quality claim.
//! The bars, the split-result pre-registration and the falsifier live in
//! `.issues/1352_soma_trellis_quant_challenger.md`; this driver prints rows,
//! it does not adjudicate (RANK-ONLY posture, like the Issue-1188 ablation
//! tool). Soma's own "matches Q4 within 0.008" numbers are HEARSAY-LABELED
//! in the issue and never quoted as rows here — the cell produces our own.
//!
//! ## Arms (one frozen corpus read each, never a sweep)
//!
//! | arm | weights the forward reads | effective bpp |
//! |---|---|---|
//! | A `incumbent` | the GGUF's own quant, read as the harness reads it (G3: unchanged re-run) | census bytes over the substituted set |
//! | B `tcq8` | every eligible tensor: source f32 → `quantize_had128` → decode-to-dense → substitute | 2.296875 |
//! | C `km15` | every eligible tensor: source f32 → `km15_sub2bpp_1_65` → substitute | 1.6484375 |
//!
//! ## The seam (DISCLOSED choice)
//!
//! Two postures, picked by the `token_embd.weight` GGML type (the
//! implants_cell/sink_audit discriminator):
//!
//! - **dense lane** (`Qwen3.5-0.8B-Base-Q8_0.gguf` — the local validation
//!   target): every 2D weight loads as `Proj::Dense`; the substitution is an
//!   in-place `data` swap with the decoded dense — bit-faithful storage of
//!   the decode, ZERO recomposition loss. `wte` + `lm_head` are included
//!   here (both are substitutable dense containers); a tied lm_head shares
//!   token_embd's storage and is NOT re-counted in the bytes.
//! - **ternary lane** (`Ternary-Bonsai-2.5-27B-PQ2_0.gguf` — the league rig
//!   cell): projections are quant-resident (`ProjWeights`/`GateProjWeights`);
//!   the only in-place container without a serving-path type change is the
//!   Issue-1188 family-ablation seam — the decoded dense is re-stored via
//!   `from_dense_q8_0`. **Composed degradation, disclosed per row: incumbent
//!   PQ2_0 loss → TCQ8/KM-15 loss → Q8_0 re-store loss (~8.5 bpw, far finer
//!   than either arm).** `wte`/`lm_head` are bare `TernaryGroupWeights`
//!   fields — excluded (the Issue-1188 v1 law verbatim), counted + printed.
//!
//! ## Encode source (the issue's cell precondition)
//!
//! The arms encode `dequant(incumbent quant)` — the composed-degradation
//! disclosure the issue pre-registered (dense lane: Q8_0 → arm; ternary
//! lane: PQ2_0 → arm). Never presented as a clean TCQ8-vs-incumbent read.
//! Each arm RELOADS the checkpoint (the warm-load precedent, i1208_g2_cell)
//! so every arm's encode source is byte-identical by construction.
//!
//! ## Decode-to-dense lives HERE, not in the module
//!
//! `PackedTcq8Layer` exposes a decode GEMV only. The dense decode is this
//! example's own scalar symbol walk (coset rule inlined — the
//! `tests/i1352_tcq8_g1.rs` `reference_dequant_dot` template, extended to
//! emit coefficients × scale instead of dots), then one FWHT per 128-block
//! to un-rotate into the original basis: `H128` is orthogonal + symmetric,
//! so the same transform inverts it, bit-exact vs the module's encode
//! rotation (adds + one `1/√128` multiply, no FMA). KM-15 returns
//! original-basis dense directly (the module un-rotates its output).
//!
//! ## KM-15 calibration source (DISCLOSED per row)
//!
//! A deterministic synthetic Gaussian — seeded fixed LCG, sum-of-4-uniforms
//! centered/normalized, `n_calib × cols` per tensor (seed
//! `0x1352_7C08_2026_1220`), NEVER eval-corpus rows. The Hessian is
//! therefore the synthetic's, not the corpus's — disclosed on every KM-15
//! row.
//!
//! ## Corpus pin
//!
//! Default: `scripts/i1188_corpus_unit.txt` (in-tree, tracked, deterministic,
//! ~250 tokens — the 0.8B loop-validation read). League rig runs override
//! `--corpus` with the league slice. `--max-length` clamps to the corpus
//! with a loud disclosure; rungs are log-spaced like the harness of record.
//!
//! ## Determinism receipt
//!
//! The first substituted tensor is encoded TWICE; packed symbols, init
//! states and scales must be byte-identical (the G1 law, re-proven at cell
//! scale, near-zero cost).
//!
//! ## G2b (`--g2b`)
//!
//! TCQ8 `gemv_had128` vs the incumbent PQ2_0-class ternary GEMV and the
//! Q8_0 GEMV at matched synthetic shapes — BOTH SIDES CPU (the recorded
//! matched-backend decision in the issue; never CPU-vs-Metal). Interleaved
//! (a,b,c) repetition triples, per-arm medians — never sequential arms (the
//! sequential-A/B audit law: a sequential ratio measures the box).
//! Semantics disclosed per row: TCQ8's decode is `deq(W) @ H128 @ x` (its
//! Hadamard is part of the decode cost); the incumbents are plain
//! `W @ x`. REPORT-only: no bar is run locally (the issue's ≥1.0× bar
//! adjudicates on the rig record).
//!
//! ## Usage
//!
//! ```text
//! cargo run --release --features tcq8,bonsai2_hadamard --example i1352_tcq8_cell -- \
//!   --gguf ../riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf
//! cargo run --release --features tcq8,bonsai2_hadamard --example i1352_tcq8_cell -- --g2b
//! # league rig cell (amo/bmo, --exclusive --est 4h):
//! cargo run --release --features tcq8,bonsai2_hadamard --example i1352_tcq8_cell -- \
//!   --gguf ../riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf \
//!   --corpus <league-slice.txt> --max-length 2048 --min-length 128 --rungs 8 --score-window 128
//! ```
//!
//! G2c note: the driver reports encode wall time and its own byte totals;
//! peak RSS is captured by the runner wrapper (`/usr/bin/time -l`) — a
//! number the driver cannot see is never invented here.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};

use katgpt_core::TernaryGroupWeights;
use riir_infer_core::corpus_text::load_corpus_text;
use riir_infer_core::deltanet::forward::{
    HybridCache, HybridForwardScratch, effective_rotary_dim, forward_qwen_deltanet,
};
use riir_infer_core::deltanet::ternary_forward::forward_qwen_deltanet_ternary;
use riir_infer_core::deltanet::ternary_weights::{
    GateProjWeights, ProjWeights, QwenDeltaNetTernaryWeights,
};
use riir_infer_core::deltanet::weights::{Proj, QwenDeltaNetWeights};
use riir_infer_core::gguf_loader::{GgmlType, GgufFile};
use riir_infer_core::quant::tcq8::{PackedTcq8Layer, km15_sub2bpp_1_65};
use riir_infer_core::rope::RopeFreqTable;
use riir_infer_core::tokenizer::BpeTokenizer;
use riir_infer_core::types::{Config, DeltaNetLayerType};

/// Pinned default corpus (in-tree, tracked, deterministic). Override with
/// `--corpus` for the league rig slice.
const DEFAULT_CORPUS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/scripts/i1188_corpus_unit.txt");
/// KM-15 synthetic calibration seed (fixed; never eval-corpus rows).
const CALIB_SEED: u64 = 0x1352_7C08_2026_1220;
/// G2b synthetic fixture seeds (shape-keyed so every shape gets its own
/// deterministic vector from one family).
const G2B_W_SEED: u64 = 0x1352_6E2B_57E5_0001;
const G2B_X_SEED: u64 = 0x1352_6E2B_58E5_0002;
const TCQ8_BPP: f64 = 2.296875;
const KM15_BPP: f64 = 1.6484375;

// ── deterministic generators (the G1 fixture's LCG family) ──────────────

struct Lcg(u64);

impl Lcg {
    fn next_unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / 16_777_216.0
    }
}

/// Pseudo-Gaussian: sum of 4 uniforms − 2, × √3 — mean 0, variance 1 (the
/// G1 fixture's 4-uniform shape, centered + normalized).
fn gaussian_vec(seed: u64, len: usize) -> Vec<f32> {
    let norm = 3.0f32.sqrt();
    let mut rng = Lcg(seed);
    (0..len)
        .map(|_| {
            (rng.next_unit() + rng.next_unit() + rng.next_unit() + rng.next_unit() - 2.0) * norm
        })
        .collect()
}

// ── TCQ8 decode-to-dense (the example's own decode; the module ships a
//    decode GEMV only) ─────────────────────────────────────────────────────

/// Scalar FWHT, block-128 — the module's `fwht128_inplace` math in scalar
/// form (adds + one `1/√128` multiply; no FMA, so bit-identical to the
/// NEON arm on the same platform). `H128` orthogonal + symmetric: applying
/// it to the decoded coefficients returns the original basis.
fn fwht128_inplace(v: &mut [f32]) {
    const BLOCK: usize = 128;
    let inv = 1.0 / (BLOCK as f32).sqrt();
    for blk in v.as_chunks_mut::<BLOCK>().0 {
        let mut h = 1usize;
        while h < BLOCK {
            let step = h * 2;
            let mut i = 0usize;
            while i < BLOCK {
                for j in i..(i + h) {
                    let a = blk[j];
                    let b = blk[j + h];
                    blk[j] = a + b;
                    blk[j + h] = a - b;
                }
                i += step;
            }
            h = step;
        }
        for val in blk.iter_mut() {
            *val *= inv;
        }
    }
}

/// The NF3 centroid for one `(coset, q)` pair — the coset rule inlined, the
/// G1 test's second-implementation table (kept local to this example; the
/// module's LUT stays the first).
fn walk_centroid(coset: usize, q: usize) -> f32 {
    match (coset, q) {
        (0, 0) => -1.7479,
        (0, 1) => 0.1748,
        (1, 0) => -1.0500,
        (1, 1) => 0.5006,
        (2, 0) => -0.5006,
        (2, 1) => 1.0500,
        (3, 0) => -0.1748,
        _ => 1.7479,
    }
}

/// The coset rule, inlined independently of the LUT:
/// `s' = ((s << 1) | b) & 7`; `c` from `(s, b)`; `w = NF3[c + 4q]`.
#[inline(always)]
fn walk_next(state: &mut usize, sym: u8) -> f32 {
    let b = (sym >> 1) as usize;
    let q = (sym & 1) as usize;
    let p0 = *state & 3;
    let is_high = (*state >> 2) & 1;
    let parity = p0 & 1;
    let coset = if is_high == 0 {
        parity + 2 * b
    } else {
        parity + 2 * (1 - b)
    };
    *state = ((*state << 1) | b) & 7;
    walk_centroid(coset, q)
}

/// Decode a packed TCQ8 layer to DENSE f32 in the ORIGINAL weight basis:
/// walk the 2-bit symbols with the coset rule (the G1 test's independent
/// scalar walk, extended to emit `centroid × scale` coefficients), then
/// un-rotate each 128-block. No LUT — the walk IS the second
/// implementation.
fn tcq8_decode_to_dense(layer: &PackedTcq8Layer) -> Vec<f32> {
    let groups_per_row = layer.cols / 64;
    let mut rotated = vec![0.0f32; layer.rows * layer.cols];
    for (r, row) in rotated.chunks_exact_mut(layer.cols).enumerate() {
        for (g, grp) in row.as_chunks_mut::<64>().0.iter_mut().enumerate() {
            let gi = r * groups_per_row + g;
            let scale = f32::from_bits((layer.scales_bf16[gi] as u32) << 16);
            let mut state = layer.init_states[gi] as usize;
            let syms = &layer.packed_symbols[gi * 16..gi * 16 + 16];
            for (slot4, &byte) in grp.as_chunks_mut::<4>().0.iter_mut().zip(syms.iter()) {
                for (k, slot) in slot4.iter_mut().enumerate() {
                    let sym = (byte >> (k * 2)) & 0b11;
                    *slot = walk_next(&mut state, sym) * scale;
                }
            }
        }
    }
    fwht128_inplace(&mut rotated);
    rotated
}

fn rel_l2(got: &[f32], want: &[f32]) -> f32 {
    let ref_sq: f32 = want.iter().map(|v| v * v).sum::<f32>().max(1e-30);
    let err: f32 = got
        .iter()
        .zip(want.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f32>()
        / ref_sq;
    err.sqrt()
}

// ── args ────────────────────────────────────────────────────────────────

struct Args {
    gguf: PathBuf,
    corpus: PathBuf,
    min_length: usize,
    max_length: usize,
    rungs_n: usize,
    score_window: usize,
    n_calib: usize,
    g2b: bool,
    g2b_reps: usize,
    g2b_shapes: Vec<(usize, usize)>,
    /// Arm selection: the league cell splits across rig windows (the
    /// measured KM-15 encode rate makes the 27B arm a many-hour pass — the
    /// G2c pin's finding). `incumbent` is the Δ baseline and always runs.
    arms: Vec<ArmKind>,
}

fn parse_arm(s: &str) -> Result<ArmKind> {
    match s {
        "incumbent" | "a" => Ok(ArmKind::Incumbent),
        "tcq8" | "b" => Ok(ArmKind::Tcq8),
        "km15" | "c" => Ok(ArmKind::Km15),
        other => bail!("unknown arm '{other}' (incumbent|tcq8|km15)"),
    }
}

fn parse_args() -> Result<Args> {
    let mut a = Args {
        gguf: PathBuf::new(),
        corpus: PathBuf::from(DEFAULT_CORPUS),
        min_length: 64,
        max_length: 192,
        rungs_n: 4,
        score_window: 64,
        n_calib: 64,
        g2b: false,
        g2b_reps: 24,
        g2b_shapes: vec![(1024, 1024), (2048, 1024), (1024, 5120)],
        arms: vec![ArmKind::Incumbent, ArmKind::Tcq8, ArmKind::Km15],
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--gguf" => a.gguf = PathBuf::from(it.next().context("--gguf needs a path")?),
            "--corpus" => a.corpus = PathBuf::from(it.next().context("--corpus needs a path")?),
            "--min-length" => a.min_length = it.next().context("n")?.parse()?,
            "--max-length" => a.max_length = it.next().context("n")?.parse()?,
            "--rungs" => a.rungs_n = it.next().context("n")?.parse()?,
            "--score-window" => a.score_window = it.next().context("n")?.parse()?,
            "--n-calib" => a.n_calib = it.next().context("n")?.parse()?,
            "--g2b" => a.g2b = true,
            "--arms" => {
                let raw = it.next().context("arms list")?;
                a.arms = raw.split(',').map(parse_arm).collect::<Result<Vec<_>>>()?;
            }
            "--g2b-reps" => a.g2b_reps = it.next().context("n")?.parse()?,
            "--g2b-shapes" => {
                let raw = it.next().context("shapes list")?;
                let mut shapes = Vec::new();
                for s in raw.split(',') {
                    let (r, c) = s
                        .split_once('x')
                        .with_context(|| format!("shape '{s}' — expected ROWSxCOLS"))?;
                    shapes.push((r.parse()?, c.parse()?));
                }
                a.g2b_shapes = shapes;
            }
            other => bail!("unknown arg {other}"),
        }
    }
    if !a.g2b {
        ensure!(!a.gguf.as_os_str().is_empty(), "--gguf is required");
    }
    ensure!(
        a.min_length >= 4 && a.max_length > a.min_length,
        "4 <= min-length < max-length"
    );
    ensure!(
        a.score_window >= 8 && a.score_window <= a.min_length,
        "8 <= score-window <= min-length"
    );
    ensure!(a.rungs_n >= 2, "rungs >= 2");
    ensure!(a.n_calib >= 1, "n-calib >= 1");
    ensure!(a.g2b_reps >= 4, "g2b-reps >= 4");
    if !a.arms.contains(&ArmKind::Incumbent) {
        // The incumbent is the Δ baseline AND the G3 re-run — always on.
        a.arms.insert(0, ArmKind::Incumbent);
    }
    Ok(a)
}

// ── census (GGUF-side disclosure table + incumbent bytes) ────────────────

#[derive(Clone)]
struct CensusRow {
    name: String,
    rows: usize,
    cols: usize,
    elements: u64,
    bytes: u64,
    ty: String,
}

/// (all rows, name-keyed map) — the census walk is the ungated
/// `family_census` classifier; this only carries name/shape/type/bytes.
fn census_pass(gguf: &GgufFile) -> (Vec<CensusRow>, HashMap<String, CensusRow>) {
    let census = riir_infer_core::family_census::census_of(gguf);
    let mut rows = Vec::with_capacity(census.rows.len());
    let mut map = HashMap::with_capacity(census.rows.len());
    for r in &census.rows {
        let elements: u64 = r.shape.iter().product::<usize>() as u64;
        let (tens_rows, tens_cols) = if r.shape.len() == 2 {
            (r.shape[1], r.shape[0])
        } else {
            (0, 0)
        };
        let row = CensusRow {
            name: r.name.clone(),
            rows: tens_rows,
            cols: tens_cols,
            elements,
            bytes: r.byte_len,
            ty: format!("{:?}", r.ggml_type),
        };
        map.insert(row.name.clone(), row.clone());
        rows.push(row);
    }
    (rows, map)
}

/// The incumbent's bytes/elements over the arm-substitutable set, derived
/// from the census (the same mechanical gate the apply walk uses: 2D,
/// cols % 128, the substitutable name shapes; globals included on the dense
/// lane, excluded on the ternary lane).
fn substituted_set_sums(map: &HashMap<String, CensusRow>, kind: LaneKind) -> (u64, u64) {
    let mut elements = 0u64;
    let mut bytes = 0u64;
    for r in map.values() {
        if r.rows == 0 || r.cols == 0 || !r.cols.is_multiple_of(128) {
            continue;
        }
        let is_global = r.name == "token_embd.weight" || r.name == "output.weight";
        if kind == LaneKind::Ternary && is_global {
            continue;
        }
        elements += r.elements;
        bytes += r.bytes;
    }
    (elements, bytes)
}

// ── lane detection + loading ────────────────────────────────────────────

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LaneKind {
    Dense,
    Ternary,
}

fn detect_lane(gguf: &GgufFile) -> Result<LaneKind> {
    let ty = gguf
        .tensor_info("token_embd.weight")
        .context("tensor 'token_embd.weight' not found")?
        .ggml_type;
    Ok(match ty {
        GgmlType::Q2_0 | GgmlType::PTQ1_0 => LaneKind::Ternary,
        _ => LaneKind::Dense,
    })
}

enum Lane {
    Dense(QwenDeltaNetWeights),
    Ternary(QwenDeltaNetTernaryWeights),
}

fn load_lane(path: &Path, kind: LaneKind) -> Result<(Config, Lane)> {
    match kind {
        LaneKind::Dense => {
            let (config, weights) =
                riir_infer_core::gguf_loader::load_qwen_deltanet_weights_gguf(path)
                    .with_context(|| format!("dense load {}", path.display()))?;
            Ok((config, Lane::Dense(weights)))
        }
        LaneKind::Ternary => {
            let (config, weights) =
                riir_infer_core::gguf_loader::load_qwen_deltanet_ternary_weights_gguf(path)
                    .with_context(|| format!("ternary load {}", path.display()))?;
            Ok((config, Lane::Ternary(weights)))
        }
    }
}

// ── the frozen-read scorer ──────────────────────────────────────────────

struct PosRead {
    nll: f64,
    argmax: usize,
}

struct Reader {
    config: Config,
    cache: HybridCache,
    scratch: HybridForwardScratch,
    rope: RopeFreqTable,
    x: Vec<f32>,
}

impl Reader {
    fn new(config: &Config, layer_types: &[DeltaNetLayerType]) -> Self {
        Self {
            config: config.clone(),
            cache: HybridCache::with_layer_types(config, layer_types),
            scratch: HybridForwardScratch::new(config),
            rope: RopeFreqTable::new(config.rope_theta, effective_rotary_dim(config)),
            x: vec![0.0f32; config.n_embd.max(config.vocab_size)],
        }
    }

    /// One frozen read: per rung the cache resets, the prefix feeds
    /// `0..=l`, and every scored position accumulates (f64-LSE NLL,
    /// first-strict argmax) — the harness-of-record scoring contract.
    fn run_read(
        &mut self,
        lane: &mut Lane,
        seq: &[usize],
        rungs: &[usize],
        score_window: usize,
    ) -> Vec<PosRead> {
        let mut rows = Vec::new();
        for &l in rungs {
            self.cache.reset();
            let score_from = l.saturating_sub(score_window);
            for pos in 0..=l {
                let logits: &[f32] = match lane {
                    Lane::Dense(w) => forward_qwen_deltanet(
                        &mut self.x,
                        w,
                        &mut self.cache,
                        seq[pos],
                        pos,
                        &self.config,
                        &mut self.scratch,
                        &self.rope,
                    ),
                    Lane::Ternary(w) => forward_qwen_deltanet_ternary(
                        &mut self.x,
                        w,
                        &mut self.cache,
                        seq[pos],
                        pos,
                        &self.config,
                        &mut self.scratch,
                        &self.rope,
                    ),
                };
                if pos >= score_from && pos + 1 < seq.len() {
                    let target = seq[pos + 1];
                    let mut max_l = f32::NEG_INFINITY;
                    for &v in logits.iter() {
                        if v > max_l {
                            max_l = v;
                        }
                    }
                    let mut sum = 0.0f64;
                    for &v in logits.iter() {
                        sum += (f64::from(v) - f64::from(max_l)).exp();
                    }
                    let lse = f64::from(max_l) + sum.ln();
                    let mut argmax = 0usize;
                    let mut best = f32::NEG_INFINITY;
                    for (i, &v) in logits.iter().enumerate() {
                        if v > best {
                            best = v;
                            argmax = i;
                        }
                    }
                    rows.push(PosRead {
                        nll: lse - f64::from(logits[target]),
                        argmax,
                    });
                }
            }
        }
        rows
    }
}

// ── arm application (the substitution seam) ─────────────────────────────

/// One arm's produce output: the decoded dense + the packed-byte total the
/// arm wrote (for the G2c pin). Closures NEVER touch the shared stats —
/// they return their contribution instead (no double borrows).
type Produce<'a> = &'a mut dyn FnMut(&[f32], usize, usize) -> Result<(Vec<f32>, u64)>;

#[derive(Default)]
struct ApplyStats {
    tensors: u32,
    elements: u64,
    incumbent_bytes: u64,
    skipped_cols: u32,
    wall_secs: f64,
    packed_bytes: u64,
}

/// Substitution of ONE dense-lane projection: the eligibility gate
/// (rows != 0, cols % 128), the timed produce call, the byte accounting.
/// `produce` receives the SOURCE f32 (taken out of the container — no
/// extra copy) and returns the decoded dense to store.
fn subst_dense_proj(
    proj: &mut Proj,
    gguf_name: &str,
    map: &HashMap<String, CensusRow>,
    stats: &mut ApplyStats,
    produce: Produce,
) -> Result<()> {
    let Proj::Dense { data, rows, cols } = proj else {
        // The dense loader never constructs the ternary variant; a hit here
        // is a posture bug — skip LOUD, never silently.
        println!("#   [skip] {gguf_name}: non-dense container on the dense lane (posture bug)");
        return Ok(());
    };
    if *rows == 0 {
        return Ok(()); // the unused layer-kind's empty placeholder
    }
    if !cols.is_multiple_of(128) {
        stats.skipped_cols += 1;
        println!("#   [skip] {gguf_name} [{rows}x{cols}]: cols {cols} not a multiple of 128");
        return Ok(());
    }
    let t0 = Instant::now();
    let src = std::mem::take(data);
    let (deq, packed) = produce(&src, *rows, *cols)?;
    *data = deq;
    drop(src);
    stats.tensors += 1;
    stats.elements += (*rows * *cols) as u64;
    stats.packed_bytes += packed;
    if let Some(c) = map.get(gguf_name) {
        stats.incumbent_bytes += c.bytes;
    }
    let secs = t0.elapsed().as_secs_f64();
    stats.wall_secs += secs;
    println!("#   [subst] {gguf_name} [{rows}x{cols}] {secs:.1}s");
    Ok(())
}

/// The bare-`Vec<f32>` global (wte) / extracted dense data (lm_head) through
/// the same gate. `census_key` is where the incumbent bytes come from;
/// `None` = tied/shared storage, NOT re-counted (disclosed).
#[allow(clippy::too_many_arguments)]
fn subst_dense_data(
    data: &mut Vec<f32>,
    rows: usize,
    cols: usize,
    label: &str,
    census_key: Option<&str>,
    map: &HashMap<String, CensusRow>,
    stats: &mut ApplyStats,
    produce: Produce,
) -> Result<()> {
    if rows == 0 || !cols.is_multiple_of(128) {
        stats.skipped_cols += 1;
        return Ok(());
    }
    let t0 = Instant::now();
    let src = std::mem::take(data);
    let (deq, packed) = produce(&src, rows, cols)?;
    *data = deq;
    drop(src);
    stats.tensors += 1;
    stats.elements += (rows * cols) as u64;
    stats.packed_bytes += packed;
    if let Some(key) = census_key
        && let Some(c) = map.get(key)
    {
        stats.incumbent_bytes += c.bytes;
    }
    let secs = t0.elapsed().as_secs_f64();
    stats.wall_secs += secs;
    println!("#   [subst] {label} [{rows}x{cols}] {secs:.1}s");
    Ok(())
}

/// The arm-specific produce closures. Each captures ONLY its own locals —
/// the shared `ApplyStats` is updated by the subst helpers from the
/// returned packed-byte total.
fn tcq8_produce<'a>(
    receipt_done: &'a mut bool,
    receipt_label: &'a str,
) -> impl FnMut(&[f32], usize, usize) -> Result<(Vec<f32>, u64)> + 'a {
    move |src: &[f32], rows: usize, cols: usize| {
        let packed =
            PackedTcq8Layer::quantize_had128(src, rows, cols).map_err(anyhow::Error::msg)?;
        let packed_bytes = (packed.packed_symbols.len()
            + packed.init_states.len()
            + packed.scales_bf16.len() * 2) as u64;
        if !*receipt_done {
            let again =
                PackedTcq8Layer::quantize_had128(src, rows, cols).map_err(anyhow::Error::msg)?;
            ensure!(
                again.packed_symbols == packed.packed_symbols
                    && again.init_states == packed.init_states
                    && again.scales_bf16 == packed.scales_bf16,
                "determinism receipt failed on {receipt_label}"
            );
            *receipt_done = true;
            println!("#   [det] {receipt_label}: two encodes byte-identical (receipt)");
        }
        Ok((tcq8_decode_to_dense(&packed), packed_bytes))
    }
}

fn km15_produce(n_calib: usize) -> impl FnMut(&[f32], usize, usize) -> Result<(Vec<f32>, u64)> {
    move |src: &[f32], rows: usize, cols: usize| {
        // Calibration source: deterministic synthetic Gaussian (seed-pinned,
        // regenerated per tensor at n_calib × cols) — NEVER eval-corpus rows.
        let calib = gaussian_vec(CALIB_SEED, n_calib * cols);
        let (deq, bpp) =
            km15_sub2bpp_1_65(src, rows, cols, &calib, n_calib).map_err(anyhow::Error::msg)?;
        let approx_bytes = (deq.len() as f64 * bpp / 8.0) as u64;
        Ok((deq, approx_bytes))
    }
}

/// Dense-lane TCQ8 arm.
fn apply_tcq8_dense(
    w: &mut QwenDeltaNetWeights,
    map: &HashMap<String, CensusRow>,
    stats: &mut ApplyStats,
) -> Result<()> {
    let mut receipt_done = false;
    let mut produce = tcq8_produce(&mut receipt_done, "first substituted tensor");
    for (i, layer) in w.layers.iter_mut().enumerate() {
        for (gguf_name, proj) in dense_field_list(i, layer) {
            subst_dense_proj(proj, &gguf_name, map, stats, &mut produce)?;
        }
    }
    // Globals — substitutable dense containers on this lane (disclosed).
    let (wte_rows, wte_cols) = match map.get("token_embd.weight") {
        Some(c) => (c.rows, c.cols),
        None => bail!("token_embd.weight missing from the census — wrong file?"),
    };
    subst_dense_data(
        &mut w.wte,
        wte_rows,
        wte_cols,
        "token_embd.weight",
        Some("token_embd.weight"),
        map,
        stats,
        &mut produce,
    )?;
    // lm_head: untied → its own census row; tied → shared storage, the bytes
    // ride token_embd and are NOT re-counted.
    let (lm_key, lm_label) = if map.contains_key("output.weight") {
        (Some("output.weight"), "output.weight")
    } else {
        (
            None,
            "output.weight (tied — storage shared with token_embd, not re-counted)",
        )
    };
    let Proj::Dense { data, rows, cols } = &mut w.lm_head else {
        bail!("lm_head is not a dense container on the dense lane (posture bug)");
    };
    subst_dense_data(
        data,
        *rows,
        *cols,
        lm_label,
        lm_key,
        map,
        stats,
        &mut produce,
    )?;
    Ok(())
}

/// Dense-lane KM-15 arm.
fn apply_km15_dense(
    w: &mut QwenDeltaNetWeights,
    map: &HashMap<String, CensusRow>,
    stats: &mut ApplyStats,
    n_calib: usize,
) -> Result<()> {
    for (i, layer) in w.layers.iter_mut().enumerate() {
        for (gguf_name, proj) in dense_field_list(i, layer) {
            let mut produce = km15_produce(n_calib);
            subst_dense_proj(proj, &gguf_name, map, stats, &mut produce)?;
        }
    }
    let (wte_rows, wte_cols) = match map.get("token_embd.weight") {
        Some(c) => (c.rows, c.cols),
        None => bail!("token_embd.weight missing from the census — wrong file?"),
    };
    let mut produce = km15_produce(n_calib);
    subst_dense_data(
        &mut w.wte,
        wte_rows,
        wte_cols,
        "token_embd.weight",
        Some("token_embd.weight"),
        map,
        stats,
        &mut produce,
    )?;
    let (lm_key, lm_label) = if map.contains_key("output.weight") {
        (Some("output.weight"), "output.weight")
    } else {
        (
            None,
            "output.weight (tied — storage shared with token_embd, not re-counted)",
        )
    };
    let Proj::Dense { data, rows, cols } = &mut w.lm_head else {
        bail!("lm_head is not a dense container on the dense lane (posture bug)");
    };
    let mut produce = km15_produce(n_calib);
    subst_dense_data(
        data,
        *rows,
        *cols,
        lm_label,
        lm_key,
        map,
        stats,
        &mut produce,
    )?;
    Ok(())
}

/// Field-fixed dense-lane walk order (layer-ascending; names follow the
/// loader's GGUF convention). Empty placeholders (the unused layer kind's
/// fields) gate out on rows == 0 inside [`subst_dense_proj`].
fn dense_field_list(
    i: usize,
    layer: &mut riir_infer_core::deltanet::weights::DeltaNetLayerWeights,
) -> Vec<(String, &mut Proj)> {
    vec![
        (format!("blk.{i}.attn_q.weight"), &mut layer.attn_wq),
        (format!("blk.{i}.attn_k.weight"), &mut layer.attn_wk),
        (format!("blk.{i}.attn_v.weight"), &mut layer.attn_wv),
        (format!("blk.{i}.attn_output.weight"), &mut layer.attn_wo),
        (format!("blk.{i}.attn_qkv.weight"), &mut layer.in_proj_qkv),
        (format!("blk.{i}.attn_gate.weight"), &mut layer.in_proj_z),
        (format!("blk.{i}.ssm_alpha.weight"), &mut layer.in_proj_a),
        (format!("blk.{i}.ssm_beta.weight"), &mut layer.in_proj_b),
        (format!("blk.{i}.ssm_out.weight"), &mut layer.out_proj),
        (format!("blk.{i}.ffn_gate.weight"), &mut layer.gate_proj),
        (format!("blk.{i}.ffn_up.weight"), &mut layer.up_proj),
        (format!("blk.{i}.ffn_down.weight"), &mut layer.down_proj),
    ]
}

// ── ternary-lane arms (the league rig posture) ──────────────────────────

/// The Issue-1188 seam: decoded dense re-stored quant-resident via
/// `from_dense_q8_0` — the composed degradation disclosed per row.
fn ternary_subst_proj(
    w: &mut ProjWeights,
    name: &str,
    stats: &mut ApplyStats,
    produce: Produce,
) -> Result<()> {
    if w.rows() == 0 {
        return Ok(());
    }
    let (r, c) = (w.rows(), w.cols());
    if !c.is_multiple_of(128) {
        stats.skipped_cols += 1;
        println!("#   [skip] {name} [{r}x{c}]: cols {c} not a multiple of 128");
        return Ok(());
    }
    let t0 = Instant::now();
    let src = w.dequant_to_dense();
    let (deq, packed) = produce(&src, r, c)?;
    drop(src);
    *w = ProjWeights::from_dense_q8_0(&deq, r, c);
    stats.tensors += 1;
    stats.elements += (r * c) as u64;
    stats.packed_bytes += packed;
    let secs = t0.elapsed().as_secs_f64();
    stats.wall_secs += secs;
    println!("#   [subst] {name} [{r}x{c}] {secs:.1}s");
    Ok(())
}

fn ternary_subst_gate(
    w: &mut GateProjWeights,
    name: &str,
    stats: &mut ApplyStats,
    produce: Produce,
) -> Result<()> {
    if w.rows() == 0 {
        return Ok(());
    }
    let (r, c) = (w.rows(), w.cols());
    if !c.is_multiple_of(128) {
        stats.skipped_cols += 1;
        println!("#   [skip] {name} [{r}x{c}]: cols {c} not a multiple of 128");
        return Ok(());
    }
    let t0 = Instant::now();
    let src = w.dequant_to_dense();
    let (deq, packed) = produce(&src, r, c)?;
    drop(src);
    *w = GateProjWeights::from_dense_q8_0(&deq, r, c);
    stats.tensors += 1;
    stats.elements += (r * c) as u64;
    stats.packed_bytes += packed;
    let secs = t0.elapsed().as_secs_f64();
    stats.wall_secs += secs;
    println!("#   [subst] {name} [{r}x{c}] {secs:.1}s");
    Ok(())
}

fn apply_tcq8_ternary(w: &mut QwenDeltaNetTernaryWeights, stats: &mut ApplyStats) -> Result<()> {
    let mut receipt_done = false;
    for (i, layer) in w.layers.iter_mut().enumerate() {
        let label = format!("blk.{i}");
        let mut produce = tcq8_produce(&mut receipt_done, &label);
        ternary_subst_proj(
            &mut layer.attn_wq,
            &format!("blk.{i}.attn_q"),
            stats,
            &mut produce,
        )?;
        ternary_subst_proj(
            &mut layer.attn_wk,
            &format!("blk.{i}.attn_k"),
            stats,
            &mut produce,
        )?;
        ternary_subst_proj(
            &mut layer.attn_wv,
            &format!("blk.{i}.attn_v"),
            stats,
            &mut produce,
        )?;
        ternary_subst_proj(
            &mut layer.attn_wo,
            &format!("blk.{i}.attn_output"),
            stats,
            &mut produce,
        )?;
        ternary_subst_proj(
            &mut layer.in_proj_qkv,
            &format!("blk.{i}.attn_qkv"),
            stats,
            &mut produce,
        )?;
        ternary_subst_proj(
            &mut layer.in_proj_z,
            &format!("blk.{i}.attn_gate"),
            stats,
            &mut produce,
        )?;
        ternary_subst_gate(
            &mut layer.in_proj_a,
            &format!("blk.{i}.ssm_alpha"),
            stats,
            &mut produce,
        )?;
        ternary_subst_gate(
            &mut layer.in_proj_b,
            &format!("blk.{i}.ssm_beta"),
            stats,
            &mut produce,
        )?;
        ternary_subst_proj(
            &mut layer.out_proj,
            &format!("blk.{i}.ssm_out"),
            stats,
            &mut produce,
        )?;
        ternary_subst_proj(
            &mut layer.gate_proj,
            &format!("blk.{i}.ffn_gate"),
            stats,
            &mut produce,
        )?;
        ternary_subst_proj(
            &mut layer.up_proj,
            &format!("blk.{i}.ffn_up"),
            stats,
            &mut produce,
        )?;
        ternary_subst_proj(
            &mut layer.down_proj,
            &format!("blk.{i}.ffn_down"),
            stats,
            &mut produce,
        )?;
    }
    println!(
        "#   [excluded] token_embd + output (globals): bare TernaryGroupWeights on the \
         ternary lane — the Issue-1188 v1 law; NOT in any arm's bytes"
    );
    Ok(())
}

fn apply_km15_ternary(
    w: &mut QwenDeltaNetTernaryWeights,
    stats: &mut ApplyStats,
    n_calib: usize,
) -> Result<()> {
    for (i, layer) in w.layers.iter_mut().enumerate() {
        let mut produce = km15_produce(n_calib);
        ternary_subst_proj(
            &mut layer.attn_wq,
            &format!("blk.{i}.attn_q"),
            stats,
            &mut produce,
        )?;
        ternary_subst_proj(
            &mut layer.attn_wk,
            &format!("blk.{i}.attn_k"),
            stats,
            &mut produce,
        )?;
        ternary_subst_proj(
            &mut layer.attn_wv,
            &format!("blk.{i}.attn_v"),
            stats,
            &mut produce,
        )?;
        ternary_subst_proj(
            &mut layer.attn_wo,
            &format!("blk.{i}.attn_output"),
            stats,
            &mut produce,
        )?;
        ternary_subst_proj(
            &mut layer.in_proj_qkv,
            &format!("blk.{i}.attn_qkv"),
            stats,
            &mut produce,
        )?;
        ternary_subst_proj(
            &mut layer.in_proj_z,
            &format!("blk.{i}.attn_gate"),
            stats,
            &mut produce,
        )?;
        ternary_subst_gate(
            &mut layer.in_proj_a,
            &format!("blk.{i}.ssm_alpha"),
            stats,
            &mut produce,
        )?;
        ternary_subst_gate(
            &mut layer.in_proj_b,
            &format!("blk.{i}.ssm_beta"),
            stats,
            &mut produce,
        )?;
        ternary_subst_proj(
            &mut layer.out_proj,
            &format!("blk.{i}.ssm_out"),
            stats,
            &mut produce,
        )?;
        ternary_subst_proj(
            &mut layer.gate_proj,
            &format!("blk.{i}.ffn_gate"),
            stats,
            &mut produce,
        )?;
        ternary_subst_proj(
            &mut layer.up_proj,
            &format!("blk.{i}.ffn_up"),
            stats,
            &mut produce,
        )?;
        ternary_subst_proj(
            &mut layer.down_proj,
            &format!("blk.{i}.ffn_down"),
            stats,
            &mut produce,
        )?;
    }
    println!(
        "#   [excluded] token_embd + output (globals): bare TernaryGroupWeights on the \
         ternary lane — the Issue-1188 v1 law; NOT in any arm's bytes"
    );
    Ok(())
}

// ── G2b — the matched-backend decode-latency arm ────────────────────────

/// Median of the reps (even count: the HIGHER middle — disclosed; the ratio
/// verdicts read the same statistic on both arms).
fn median_us(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).expect("finite durations"));
    v[v.len() / 2] * 1e6
}

fn box_state_line() -> String {
    if let Ok(s) = std::fs::read_to_string("/proc/loadavg") {
        let load = s.split_whitespace().next().unwrap_or("?").to_string();
        return format!("loadavg(1m)={load} (linux)");
    }
    if let Ok(out) = std::process::Command::new("sysctl")
        .args(["-n", "vm.loadavg"])
        .output()
        && out.status.success()
    {
        return format!("loadavg={}", String::from_utf8_lossy(&out.stdout).trim());
    }
    "loadavg unavailable — quote `uptime` beside any timing row".to_string()
}

fn run_g2b(args: &Args) -> Result<()> {
    println!(
        "# i1352 G2b — TCQ8 gemv_had128 vs incumbent CPU decode GEMVs (MATCHED BACKEND: CPU/CPU, the recorded decision; never CPU-vs-Metal)"
    );
    println!(
        "#   semantics: TCQ8 = deq(W) @ H128 @ x (its Had128 rides the decode cost); ternary PQ2_0-class = W_q @ x; q8_0 = W_q8 @ x"
    );
    println!(
        "#   interleaved (a,b,c) triples × {} reps, per-arm medians (never sequential arms) | REPORT-only, no bar run locally",
        args.g2b_reps
    );
    let mut checksum = 0.0f64;
    for &(rows, cols) in &args.g2b_shapes {
        println!("\n# shape [{rows}x{cols}] (rows=out, cols=in)");
        let w = gaussian_vec(
            G2B_W_SEED ^ ((rows as u64) << 32) ^ (cols as u64),
            rows * cols,
        );
        let x = gaussian_vec(G2B_X_SEED ^ (cols as u64), cols);

        let t_enc = Instant::now();
        let layer = PackedTcq8Layer::quantize_had128(&w, rows, cols).map_err(anyhow::Error::msg)?;
        let enc_tcq8 = t_enc.elapsed().as_secs_f64();
        let t_enc = Instant::now();
        let tproj = ProjWeights::Ternary(TernaryGroupWeights::quantize_from_f32(&w, rows, cols));
        let enc_tern = t_enc.elapsed().as_secs_f64();
        let t_enc = Instant::now();
        let qproj = ProjWeights::from_dense_q8_0(&w, rows, cols);
        let enc_q8 = t_enc.elapsed().as_secs_f64();

        // Decode sanity at cell scale: the GEMV vs this file's scalar walk
        // (the G1 posture, re-proven on the shape being timed).
        let mut y = vec![0.0f32; rows];
        layer.gemv_had128(&x, &mut y).map_err(anyhow::Error::msg)?;
        let mut x_rot = x.clone();
        fwht128_inplace(&mut x_rot);
        let y_walk = walk_dot(&layer, &x_rot);
        let parity = rel_l2(&y, &y_walk);
        ensure!(
            parity < 1e-3,
            "g2b decode parity broken at [{rows}x{cols}]: rel_l2 = {parity}"
        );
        let y_fp32 = fp32_matvec(&w, rows, cols, &x);
        let err = rel_l2(&y, &y_fp32);
        // The check the GEMV parity cannot see: decode-to-dense must land in
        // the ORIGINAL basis — rel_l2 vs the source matrix (the G1 fixture
        // bound class; a wrong-basis un-rotation reads ≫ 0.5 or variance-0).
        let deq = tcq8_decode_to_dense(&layer);
        let w_err = rel_l2(&deq, &w);
        ensure!(
            w_err < 0.6,
            "decode-to-dense basis broken at [{rows}x{cols}]: rel_l2 = {w_err}"
        );
        println!(
            "#   encode walls: tcq8 {enc_tcq8:.2}s | ternary {enc_tern:.3}s | q8_0 {enc_q8:.3}s | decode parity {parity:.2e} | rel_l2 vs fp32 {err:.4} | decode-to-dense vs source {w_err:.4}"
        );

        let mut y_t = vec![0.0f32; rows];
        let mut y_q = vec![0.0f32; rows];
        // Warmup: 3 untimed rounds each.
        for _ in 0..3 {
            layer.gemv_had128(&x, &mut y).map_err(anyhow::Error::msg)?;
            tproj.matvec_into(&mut y_t, &x);
            qproj.matvec_into(&mut y_q, &x);
        }
        let mut t_tcq8 = Vec::with_capacity(args.g2b_reps);
        let mut t_tern = Vec::with_capacity(args.g2b_reps);
        let mut t_q8 = Vec::with_capacity(args.g2b_reps);
        for _ in 0..args.g2b_reps {
            let t0 = Instant::now();
            layer.gemv_had128(&x, &mut y).map_err(anyhow::Error::msg)?;
            t_tcq8.push(t0.elapsed().as_secs_f64());
            let t1 = Instant::now();
            tproj.matvec_into(&mut y_t, &x);
            t_tern.push(t1.elapsed().as_secs_f64());
            let t2 = Instant::now();
            qproj.matvec_into(&mut y_q, &x);
            t_q8.push(t2.elapsed().as_secs_f64());
            // Anti-DCE: consume every arm's output (the timed-region lesson —
            // a vanished loop satisfies any bar).
            checksum +=
                f64::from(y[0]) + f64::from(y[rows / 2]) + f64::from(y_t[0]) + f64::from(y_q[0]);
        }
        let (m_tcq8, m_tern, m_q8) = (
            median_us(&mut t_tcq8),
            median_us(&mut t_tern),
            median_us(&mut t_q8),
        );
        println!(
            "#   medians/call: tcq8 {m_tcq8:.1} µs ({:.2} µs/row) | ternary {m_tern:.1} µs ({:.2} µs/row) | q8_0 {m_q8:.1} µs ({:.2} µs/row)",
            m_tcq8 / rows as f64,
            m_tern / rows as f64,
            m_q8 / rows as f64,
        );
        println!(
            "#   ratio tcq8/ternary {:.3} | tcq8/q8_0 {:.3} (<1 = tcq8 faster; the issue's ≥1.0×-to-advance bar adjudicates on the rig record)",
            m_tcq8 / m_tern,
            m_tcq8 / m_q8,
        );
    }
    println!("\n# anti-DCE checksum {checksum:.6e}");
    println!(
        "# box-state: {} | quote bench_preflight/`uptime` provenance beside any quoted row",
        box_state_line()
    );
    Ok(())
}

/// The G1 test's independent scalar walk, dot form (against the ROTATED x).
fn walk_dot(layer: &PackedTcq8Layer, x_rot: &[f32]) -> Vec<f32> {
    let groups_per_row = layer.cols / 64;
    let mut out = vec![0.0f32; layer.rows];
    for (r, dst) in out.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for g in 0..groups_per_row {
            let gi = r * groups_per_row + g;
            let scale = f32::from_bits((layer.scales_bf16[gi] as u32) << 16);
            let mut state = layer.init_states[gi] as usize;
            let mut group_dot = 0.0f32;
            for (bi, &byte) in layer.packed_symbols[gi * 16..gi * 16 + 16]
                .iter()
                .enumerate()
            {
                for (k, &xv) in x_rot[g * 64 + bi * 4..g * 64 + bi * 4 + 4]
                    .iter()
                    .enumerate()
                {
                    let sym = (byte >> (k * 2)) & 0b11;
                    group_dot += walk_next(&mut state, sym) * xv;
                }
            }
            acc += group_dot * scale;
        }
        *dst = acc;
    }
    out
}

fn fp32_matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    (0..rows)
        .map(|r| {
            let row = &w[r * cols..(r + 1) * cols];
            row.iter().zip(x.iter()).map(|(a, b)| a * b).sum::<f32>()
        })
        .collect()
}

// ── the quality cell ────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArmKind {
    Incumbent,
    Tcq8,
    Km15,
}

struct ArmResult {
    kind: ArmKind,
    bpp: Option<f64>,
    bpp_source: &'static str,
    scored: usize,
    pooled_nll: f64,
    pooled_ppl: f64,
    delta_nll: Option<f64>,
    ppl_ratio: Option<f64>,
    flips: Option<(usize, usize)>,
    read_wall: f64,
    apply: Option<ApplyStats>,
    disclosure: &'static str,
}

struct CellCtx<'a> {
    kind: LaneKind,
    gguf: &'a Path,
    map: &'a HashMap<String, CensusRow>,
    seq: &'a [usize],
    rungs: &'a [usize],
    score_window: usize,
    n_calib: usize,
    incumbent_bpp: f64,
}

fn run_arm(
    ctx: &CellCtx,
    kind: ArmKind,
    baseline: Option<&[PosRead]>,
) -> Result<(ArmResult, Vec<PosRead>)> {
    let t_load = Instant::now();
    let (config, mut lane) =
        load_lane(ctx.gguf, ctx.kind).with_context(|| format!("load for arm {kind:?}"))?;
    let layer_types: Vec<DeltaNetLayerType> = match &lane {
        Lane::Dense(w) => w.layer_types.clone(),
        Lane::Ternary(w) => w.layer_types.clone(),
    };
    println!(
        "#   loaded: layers={} n_embd={} vocab={} ({:.1}s)",
        config.n_layer,
        config.n_embd,
        config.vocab_size,
        t_load.elapsed().as_secs_f64()
    );
    let mut reader = Reader::new(&config, &layer_types);

    let apply_stats = match kind {
        ArmKind::Incumbent => None,
        ArmKind::Tcq8 => {
            let mut stats = ApplyStats::default();
            match &mut lane {
                Lane::Dense(w) => apply_tcq8_dense(w, ctx.map, &mut stats)?,
                Lane::Ternary(w) => apply_tcq8_ternary(w, &mut stats)?,
            }
            Some(stats)
        }
        ArmKind::Km15 => {
            let mut stats = ApplyStats::default();
            match &mut lane {
                Lane::Dense(w) => apply_km15_dense(w, ctx.map, &mut stats, ctx.n_calib)?,
                Lane::Ternary(w) => apply_km15_ternary(w, &mut stats, ctx.n_calib)?,
            }
            Some(stats)
        }
    };

    let t_read = Instant::now();
    let rows = reader.run_read(&mut lane, ctx.seq, ctx.rungs, ctx.score_window);
    let read_wall = t_read.elapsed().as_secs_f64();
    drop(reader);
    drop(lane);

    let scored = rows.len();
    ensure!(
        scored > 0,
        "arm {kind:?}: no scored positions — rung/window wiring bug"
    );
    let pooled_nll = rows.iter().map(|r| r.nll).sum::<f64>() / scored as f64;
    let pooled_ppl = pooled_nll.exp();
    let (delta_nll, ppl_ratio, flips) = match baseline {
        Some(base) => {
            ensure!(
                base.len() == rows.len(),
                "arm {kind:?}: scored {} positions vs baseline {} — wiring bug",
                rows.len(),
                base.len()
            );
            let base_nll = base.iter().map(|r| r.nll).sum::<f64>() / base.len() as f64;
            let flips = rows
                .iter()
                .zip(base.iter())
                .filter(|(a, b)| a.argmax != b.argmax)
                .count();
            (
                Some(pooled_nll - base_nll),
                Some(pooled_ppl / base_nll.exp()),
                Some((flips, rows.len())),
            )
        }
        None => (None, None, None),
    };

    let (bpp, bpp_source, disclosure) = match kind {
        ArmKind::Incumbent => (
            Some(ctx.incumbent_bpp),
            "census bytes over the substituted set",
            "G3: the GGUF's own quant, read as the harness reads it (unchanged)",
        ),
        ArmKind::Tcq8 => (
            Some(TCQ8_BPP),
            "packed rate",
            "composed: dequant(incumbent quant) → TCQ8 → decode-to-dense (own scalar walk + FWHT un-rotation); ternary lane adds the Q8_0 re-store (~8.5 bpw)",
        ),
        ArmKind::Km15 => (
            Some(KM15_BPP),
            "packed rate",
            "composed: dequant(incumbent quant) → KM-15 (calib = seeded synthetic gaussian, never eval rows) → dense; ternary lane adds the Q8_0 re-store (~8.5 bpw)",
        ),
    };

    Ok((
        ArmResult {
            kind,
            bpp,
            bpp_source,
            scored,
            pooled_nll,
            pooled_ppl,
            delta_nll,
            ppl_ratio,
            flips,
            read_wall,
            apply: apply_stats,
            disclosure,
        },
        rows,
    ))
}

fn print_census(rows: &[CensusRow], kind: LaneKind) {
    let eligible = rows
        .iter()
        .filter(|r| r.rows > 0 && r.cols > 0 && r.cols.is_multiple_of(128))
        .count();
    println!(
        "# census | tensors {} | 2D-eligible (cols % 128) {eligible} | lane {kind:?}",
        rows.len()
    );
    println!("# name\t[rows x cols]\ttype\tbytes\tnotes");
    for r in rows {
        let note = if r.rows == 0 || r.cols == 0 {
            "skip(1d/vector)"
        } else if !r.cols.is_multiple_of(128) {
            "skip(cols)"
        } else if kind == LaneKind::Ternary
            && (r.name == "token_embd.weight" || r.name == "output.weight")
        {
            "eligible-but-excluded (ternary globals, Issue-1188 v1 law)"
        } else {
            "ELIGIBLE"
        };
        println!(
            "# {}\t[{} x {}]\t{}\t{}\t{}",
            r.name, r.rows, r.cols, r.ty, r.bytes, note
        );
    }
}

fn run_quality_cell(args: &Args) -> Result<()> {
    let gguf =
        GgufFile::open(&args.gguf).with_context(|| format!("open {}", args.gguf.display()))?;
    let kind = detect_lane(&gguf)?;
    println!(
        "# i1352 T2 quality cell | {} | arch {:?} | lane {kind:?} | features: tcq8 + the ternary chain | backend CPU",
        args.gguf.display(),
        gguf.architecture(),
    );
    println!(
        "# disclosure: encode source = dequant(incumbent quant) (the issue's pre-registered composed degradation); \
         one frozen read per arm; RANK-ONLY — the issue adjudicates; soma PPL claims are hearsay-labeled, never quoted"
    );
    let (census_rows, census_map) = census_pass(&gguf);
    print_census(&census_rows, kind);
    let (set_elements, set_bytes) = substituted_set_sums(&census_map, kind);
    let incumbent_bpp = if set_elements > 0 {
        set_bytes as f64 * 8.0 / set_elements as f64
    } else {
        0.0
    };
    println!(
        "# substituted set: {} elements, {} incumbent bytes → effective incumbent bpp {:.4}",
        set_elements, set_bytes, incumbent_bpp
    );
    drop(gguf);

    // The frozen sequence (byte-identical for every arm).
    let text = load_corpus_text(&args.corpus)
        .with_context(|| format!("corpus {}", args.corpus.display()))?;
    let gguf = GgufFile::open(&args.gguf)?;
    let tok = BpeTokenizer::from_gguf(&gguf)
        .context("gpt2 BPE tokenizer from gguf (a league GGUF carries the vocab)")?;
    drop(gguf);
    let seq = tok.encode_with_bos(&text);
    let eff_max = args.max_length.min(seq.len().saturating_sub(2));
    if eff_max != args.max_length {
        println!(
            "# clamp: max-length {} -> {eff_max} (corpus carries {} tokens incl. BOS)",
            args.max_length,
            seq.len()
        );
    }
    ensure!(
        eff_max > args.min_length,
        "corpus too short: {} tokens < min-length {} + margin",
        seq.len(),
        args.min_length
    );
    let rungs: Vec<usize> = (0..args.rungs_n)
        .map(|k| {
            let l = args.min_length as f64
                * (eff_max as f64 / args.min_length as f64)
                    .powf(k as f64 / (args.rungs_n - 1) as f64);
            l.round() as usize
        })
        .collect();
    println!(
        "# corpus: {} | {} tokens (BOS incl.) | rungs {rungs:?} | scored span {} per rung | calib seed 0x{CALIB_SEED:016x} | n_calib {}",
        args.corpus.display(),
        seq.len(),
        args.score_window,
        args.n_calib
    );

    let ctx = CellCtx {
        kind,
        gguf: &args.gguf,
        map: &census_map,
        seq: &seq,
        rungs: &rungs,
        score_window: args.score_window,
        n_calib: args.n_calib,
        incumbent_bpp,
    };

    // Arms in fixed A→B→C order (the selection may name a subset; the
    // incumbent always rides first — it is the Δ baseline and the G3 re-run).
    let want = |k: ArmKind| args.arms.contains(&k);
    let mut row_a: Option<(ArmResult, Vec<PosRead>)> = None;
    let mut row_b: Option<(ArmResult, Vec<PosRead>)> = None;
    let mut row_c: Option<(ArmResult, Vec<PosRead>)> = None;

    if want(ArmKind::Incumbent) {
        println!("\n# arm A — incumbent (G3: the GGUF's own quant, unchanged)");
        row_a = Some(run_arm(&ctx, ArmKind::Incumbent, None)?);
        let r = &row_a.as_ref().unwrap().0;
        println!(
            "#   scored {} | pooled NLL {:.4} | ppl {:.4} | read {:.1}s",
            r.scored, r.pooled_nll, r.pooled_ppl, r.read_wall
        );
    }
    if want(ArmKind::Tcq8) {
        println!("\n# arm B — TCQ8 (encode -> scalar-walk decode-to-dense -> substitute)");
        let base = row_a.as_ref().map(|(_, rows)| rows.as_slice());
        row_b = Some(run_arm(&ctx, ArmKind::Tcq8, base)?);
        let r = &row_b.as_ref().unwrap().0;
        println!(
            "#   scored {} | pooled NLL {:.4} (Δ {:+.4}) | ppl {:.4} (ratio {:.4}) | flips {}/{} | encode+decode {:.1}s | read {:.1}s",
            r.scored,
            r.pooled_nll,
            r.delta_nll.unwrap_or(f64::NAN),
            r.pooled_ppl,
            r.ppl_ratio.unwrap_or(f64::NAN),
            r.flips.map_or(0, |f| f.0),
            r.flips.map_or(0, |f| f.1),
            r.apply.as_ref().map_or(0.0, |s| s.wall_secs),
            r.read_wall
        );
    }
    if want(ArmKind::Km15) {
        println!("\n# arm C — KM-15 (calibrated stride-2 dense arm)");
        let base = row_a.as_ref().map(|(_, rows)| rows.as_slice());
        row_c = Some(run_arm(&ctx, ArmKind::Km15, base)?);
        let r = &row_c.as_ref().unwrap().0;
        println!(
            "#   scored {} | pooled NLL {:.4} (Δ {:+.4}) | ppl {:.4} (ratio {:.4}) | flips {}/{} | encode {:.1}s | read {:.1}s",
            r.scored,
            r.pooled_nll,
            r.delta_nll.unwrap_or(f64::NAN),
            r.pooled_ppl,
            r.ppl_ratio.unwrap_or(f64::NAN),
            r.flips.map_or(0, |f| f.0),
            r.flips.map_or(0, |f| f.1),
            r.apply.as_ref().map_or(0.0, |s| s.wall_secs),
            r.read_wall
        );
    }

    // ── the rows table ──
    println!(
        "\n# i1352 T2 rows — arm | effective bpp | pooled NLL | Δ-NLL vs A | ppl ratio | argmax flips"
    );
    for row in [&row_a, &row_b, &row_c].into_iter().flatten() {
        let r = &row.0;
        let label = match r.kind {
            ArmKind::Incumbent => "A incumbent",
            ArmKind::Tcq8 => "B tcq8",
            ArmKind::Km15 => "C km15",
        };
        println!(
            "# {label} | bpp {:.6} ({}) | NLL {:.4} | Δ {:+.4} | ppl× {:.4} | flips {}/{}",
            r.bpp.unwrap_or(0.0),
            r.bpp_source,
            r.pooled_nll,
            r.delta_nll.unwrap_or(0.0),
            r.ppl_ratio.unwrap_or(1.0),
            r.flips.map_or(0, |f| f.0),
            r.flips.map_or(0, |f| f.1),
        );
        println!("#     disclosure: {}", r.disclosure);
    }

    // ── G2c — the encode-cost pin (REPORT-only, no bar locally) ──
    println!("\n# G2c encode-cost pin (REPORT-only; the 27B pass is the rig cell)");
    for (label, row) in [("B tcq8", &row_b), ("C km15", &row_c)] {
        if let Some(s) = row.as_ref().and_then(|(res, _)| res.apply.as_ref()) {
            println!(
                "#   {label}: {} tensor(s), {} elements, encode+decode wall {:.1}s, packed bytes {}, incumbent bytes over the set {}, skipped(cols) {}",
                s.tensors,
                s.elements,
                s.wall_secs,
                s.packed_bytes,
                s.incumbent_bytes,
                s.skipped_cols
            );
        }
    }
    println!(
        "#   peak-RSS: capture with `/usr/bin/time -l` around the run — the driver reports its own byte totals only"
    );

    // ── the pre-registered G2 bar, RANK-ONLY ──
    println!(
        "\n# G2 bar (pre-registered, RANK-ONLY): PPL(arm) <= PPL(A) × 1.01 × bpp-delta-adjusted; the bpp delta is disclosed per row above"
    );
    if let Some(r) = row_b.as_ref().and_then(|(res, _)| res.ppl_ratio) {
        println!(
            "#   B/A ppl ratio {r:.4} vs the unadjusted 1.01 bar: {}",
            if r <= 1.01 { "inside" } else { "outside" }
        );
    }
    if let Some(r) = row_c.as_ref().and_then(|(res, _)| res.ppl_ratio) {
        println!(
            "#   C/A ppl ratio {r:.4} vs the unadjusted 1.01 bar: {}",
            if r <= 1.01 { "inside" } else { "outside" }
        );
    }
    println!(
        "# verdict law: the issue's split-result pre-registration owns the outcome typing; this driver ranks only"
    );
    Ok(())
}

fn main() -> Result<()> {
    let args = parse_args()?;
    if args.g2b {
        run_g2b(&args)
    } else {
        run_quality_cell(&args)
    }
}
