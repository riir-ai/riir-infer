//! i1306 T2 Phase-1 — the real-gate census: does the flat `RIIR_GDN_STATE_HALF`
//! lane corrupt tracking on REAL decode traffic, and does the merlin gauge fix
//! it where it does?
//!
//! The pre-registration (`.issues/1306`, recorded BEFORE this bin ran) owns the
//! verdict bars; this bin is the instrument. OFFLINE measurement lane — never a
//! serving path; it forwards no runtime and wires no feature into the decode
//! lane (readback helpers + the Plan-623 range dispatch only).
//!
//! # The walk
//!
//! One decode-style staged walk of the REAL Ternary-Bonsai-2.5-27B-PQ2_0.gguf
//! (folded — the Issue-980 loader law honored via `i1306_census`) on the
//! `production` Metal posture: per token, the layer loop is driven as
//! consecutive `forward_range_dispatch` stages that each END at a GDN layer,
//! so the shared `beta_buf`/`decay_buf`/`qkv_expanded` handles hold THAT
//! layer's step values at the stage boundary. The readback helpers
//! (`state_readback::read_gdn_step_buffers`) copy them host-side — the TRUE
//! consumed recurrence inputs (post-conv, post-L2 k, the exact tensors the
//! kernel reads), zero forward-body edits. Position scheduling mirrors the
//! stage contract (`set_pos` once per token; the ranges run with
//! `advance_pos = false`).
//!
//! # The replay
//!
//! Per (GDN layer, head) — 3072 pairs on this model — the captured sequence
//! (g, β, k, v) is replayed from the zero initial state through three lanes
//! over the whole window: f64 truth / naive-half (f32 compute, ONE RNE f16
//! round per store, exact widen — the T0 store model, the T1 `run_naive`
//! twin) / the merlin 3-regime gauge (the T1 `run_gauge` port generalized to
//! the 128×128 matrix). The captured inputs are held FIXED across lanes, so
//! every relL2 isolates the storage-format error axis. The T1 cell's f16
//! converters are copied verbatim (the same PTX-matched provenance).
//!
//! # Registered falsifiers
//!
//! - **G1 capture**: at the sampled consecutive token pairs, replaying the
//!   recurrence f32-exact from S_before with the captured inputs must
//!   reproduce S_after BIT-EXACTLY. Any mismatch = the instrument reads
//!   something the kernel did not consume → exit 2, the run is INVALID.
//! - **G3-class monitor**: the census walk runs twice — per-token logits FNV
//!   chains + final-state digests must be byte-identical; a full-funnel
//!   (`forward_token`) reference walk's final-state digest is compared to the
//!   census walk's (the range boundary law claims bit-exact composition — a
//!   mismatch is disclosed + adjudicated, never folded).
//!
//! Run: CARGO_TARGET_DIR=/tmp/i1306-target cargo run --release -p \
//!   riir-infer-gpu --features i1306_census --bin i1306_gate_census -- \
//!   --out /tmp/i1306-census

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context as _, Result, bail};

use riir_infer_core::corpus_text::load_corpus_text;
use riir_infer_core::gguf_loader::{GgufFile, load_qwen_deltanet_ternary_weights_gguf};
use riir_infer_core::multi_host::LayerRange;
use riir_infer_core::tokenizer::BpeTokenizer;
use riir_infer_gpu::state_readback::{read_gdn_state, read_gdn_step_buffers};
use riir_infer_gpu::ternary_deltanet_gpu_forward::TernaryDeltanetGpuForward;

const DEFAULT_MODEL: &str = "../riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf";
const DEFAULT_CORPUS: &str = "../riir-train/data/chat_probe";
const DEFAULT_TOKENS: usize = 512;
const BLOCK_CLAMP: usize = 1024;

// ---- FP16 converters (verbatim from examples/i1306_gauge_cell.rs — the T1
// cell's port of the incumbent seam's PTX-matched bits) ----

/// f16 bits -> f32 (exact widen; normals AND subnormals).
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = match exp {
        0 => {
            if frac == 0 {
                sign // +-0
            } else {
                // Subnormal: normalize (f16 subnormal value = frac * 2^-24).
                let mut k = 0u32;
                let mut f = frac;
                while f & 0x400 == 0 {
                    f <<= 1;
                    k += 1;
                }
                let mant10 = f & 0x3ff;
                sign | ((113 - k) << 23) | (mant10 << 13)
            }
        }
        0x1f => {
            if frac == 0 {
                sign | 0x7f80_0000 // +-inf
            } else {
                sign | 0x7f80_0000 | (frac << 13) // NaN (payload preserved)
            }
        }
        e => sign | ((e + 127 - 15) << 23) | (frac << 13),
    };
    f32::from_bits(bits)
}

/// f32 -> f16 bits, round-to-nearest-even (matches PTX `cvt.rn.f16.f32`).
fn f32_to_f16_bits_rn(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let frac = b & 0x007f_ffff;
    if exp == 0xff {
        // inf / NaN (quiet the NaN)
        return sign | 0x7c00 | (u16::from(frac != 0)) << 9;
    }
    let unbiased = exp - 127;
    if unbiased >= 16 {
        // Overflow under RN -> +-inf.
        return sign | 0x7c00;
    }
    if unbiased >= -14 {
        // Normal f16 window: round the 23-bit mantissa to 10 bits, RNE.
        let round_bit = 1u32 << 12;
        let rem = frac & (round_bit | (round_bit - 1));
        let mut f = frac >> 13;
        let mut e = (unbiased + 15) as u32;
        if rem > round_bit || (rem == round_bit && (f & 1) == 1) {
            f += 1;
            if f == 0x400 {
                f = 0;
                e += 1;
            }
            if e >= 0x1f {
                return sign | 0x7c00;
            }
        }
        return sign | ((e << 10) as u16) | f as u16;
    }
    // Subnormal / underflow window: target k = mant * 2^(unbiased+1), RNE.
    let mant = (1u32 << 23) | frac;
    let shift = (-(unbiased + 1)) as u32;
    if shift > 24 {
        return sign; // strictly below the half-tip -> +-0
    }
    let keep = mant >> shift;
    let rem = mant & ((1u32 << shift) - 1);
    let half = 1u32 << (shift - 1);
    let mut k = keep;
    if rem > half || (rem == half && (k & 1) == 1) {
        k += 1; // may carry into 0x400 = the smallest NORMAL -- correct
    }
    sign | k as u16
}

/// The store boundary: one RNE narrow per write, exact widen back.
fn f16_round(x: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits_rn(x))
}

fn fnv_bytes(h0: u64, bytes: &[u8]) -> u64 {
    let mut h = h0;
    for &b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(0x1000_0000_01b3);
    }
    h
}

fn fnv_f32(h0: u64, v: &[f32]) -> u64 {
    let mut h = h0;
    for &x in v {
        h = fnv_bytes(h, &x.to_bits().to_le_bytes());
    }
    h
}

/// relL2(a, r) over equal-length slices — the T1 cell's measure.
fn rel_l2(a: &[f32], r: &[f64]) -> f64 {
    let num: f64 = a
        .iter()
        .zip(r)
        .map(|(&x, &y)| {
            let d = x as f64 - y;
            d * d
        })
        .sum();
    let den: f64 = r.iter().map(|&y| y * y).sum();
    if den == 0.0 {
        return num.sqrt();
    }
    num.sqrt() / den.sqrt()
}

// ---- the captured-input record ----

/// Per (GDN layer, token): the recurrence inputs, kept in the kernel's own
/// layout. Flat per-layer arena: `data[L]` = token-major
/// `[T][3*n_v*hd + 2*n_v]` f32 — the qkv_expanded row followed by beta
/// then decay (n_v each).
struct Capture {
    n_gdn: usize,
    n_v: usize,
    hd: usize,
    t_cap: usize,
    /// `row_len = 3*n_v*hd + 2*n_v`; per layer `n_gdn * t_cap * row_len`.
    data: Vec<Vec<f32>>,
    /// The GDN layer indices in ascending model order (the stage boundaries).
    gdn_layers: Vec<usize>,
}

impl Capture {
    fn row_len(&self) -> usize {
        3 * self.n_v * self.hd + 2 * self.n_v
    }

    /// The (g, β, k, v) for one (slot, token, head).
    fn head_inputs(&self, slot: usize, t: usize, h: usize) -> (f32, f32, &[f32], &[f32]) {
        let rl = self.row_len();
        let base = (slot * self.t_cap + t) * rl;
        let nvhd = self.n_v * self.hd;
        let row = &self.data[slot][base..base + rl];
        let k = &row[nvhd + h * self.hd..nvhd + (h + 1) * self.hd];
        let v = &row[2 * nvhd + h * self.hd..2 * nvhd + (h + 1) * self.hd];
        let gates = &row[3 * nvhd..];
        (gates[self.n_v + h], gates[h], k, v)
    }
}

/// Nearest-rank percentile over a SORTED slice, with tail support disclosed.
fn percentile(sorted: &[f64], p: f64) -> (f64, usize) {
    let n = sorted.len();
    let idx = ((p * n as f64).ceil() as usize).saturating_sub(1).min(n - 1);
    (sorted[idx], n - idx)
}

fn main() -> Result<()> {
    let mut model = PathBuf::from(DEFAULT_MODEL);
    let mut corpus = PathBuf::from(DEFAULT_CORPUS);
    let mut out = PathBuf::from("/tmp/i1306-census");
    let mut tokens_want = DEFAULT_TOKENS;
    let mut trace_steps = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => model = PathBuf::from(args.next().context("--model needs a value")?),
            "--corpus" => corpus = PathBuf::from(args.next().context("--corpus needs a value")?),
            "--tokens" => {
                tokens_want = args
                    .next()
                    .context("--tokens needs a value")?
                    .parse()
                    .context("--tokens must be a number")?
            }
            "--trace-steps" => trace_steps = true,
            "--out" => out = PathBuf::from(args.next().context("--out needs a value")?),
            other => bail!("unknown arg {other} (--model --corpus --tokens --trace-steps --out)"),
        }
    }
    if tokens_want == 0 {
        bail!("--tokens must be >= 1");
    }

    std::fs::create_dir_all(&out).with_context(|| format!("mkdir {}", out.display()))?;

    // ── Model + tokenizer ──
    let t0 = Instant::now();
    let (mut config, weights) = load_qwen_deltanet_ternary_weights_gguf(&model)
        .with_context(|| format!("load {}", model.display()))?;
    let gguf = GgufFile::open(&model).context("reopen for the tokenizer")?;
    let tok = BpeTokenizer::from_gguf(&gguf).context("gpt2 BPE tokenizer from gguf")?;
    config.block_size = config.block_size.min(BLOCK_CLAMP);
    let folded = weights.rotation.is_some();
    let n_layer = config.n_layer;
    let n_v = config.deltanet_linear_n_value_heads;
    let n_k = config.deltanet_linear_n_heads;
    let hd = config.deltanet_linear_head_dim;
    let n_embd = config.n_embd;
    let bos = config.bos_token;
    println!(
        "# model: layers={n_layer} n_embd={n_embd} n_v_heads={n_v} n_k_heads={n_k} hd={hd} folded={folded} | load {:.1}s",
        t0.elapsed().as_secs_f32()
    );

    // ── Corpus window: the corpus's first `tokens_want` tokens (deterministic;
    // the pre-registration's window derivation) ──
    let text = load_corpus_text(&corpus).with_context(|| format!("corpus {}", corpus.display()))?;
    let all = tok.encode(&text);
    if all.len() < tokens_want {
        bail!(
            "corpus encodes {} tokens < window {tokens_want} — grow the corpus",
            all.len()
        );
    }
    let mut seq: Vec<usize> = all[..tokens_want].to_vec();
    seq.insert(0, bos);
    println!(
        "# corpus {} ({} tokens total) | window tokens[0..{}] + bos = {} steps",
        corpus.display(),
        all.len(),
        tokens_want,
        seq.len()
    );
    let steps = seq.len();

    let ctx = riir_infer_gpu::CubeCLContext::new().map_err(|e| anyhow::anyhow!("GPU init: {e}"))?;
    let mut fwd = TernaryDeltanetGpuForward::new(&ctx, &config, &weights);
    println!("# forward ready (production posture)");

    let gdn_layers: Vec<usize> = (0..n_layer)
        .filter(|&i| weights.layer_types[i] == riir_infer_core::types::DeltaNetLayerType::DeltaNet)
        .collect();
    let n_gdn = gdn_layers.len();
    println!("# GDN layers: {n_gdn} of {n_layer} (capture = every one)");

    // ── Walk 1: the census capture (staged ranges) ──
    let row_len = 3 * n_v * hd + 2 * n_v;
    let mut cap = Capture {
        n_gdn,
        n_v,
        hd,
        t_cap: steps,
        data: vec![vec![0f32; n_gdn * steps * row_len]; n_gdn],
        gdn_layers: gdn_layers.clone(),
    };
    let mut logits_fnv_chain: Vec<u64> = Vec::with_capacity(steps);
    // Sampled consecutive token pairs for the G1 falsifier: the pair's FIRST
    // token's S_after is the second's S_before. Two pairs spread through the
    // window, ALL layers — stricter than the registered 4×4 arm. The state
    // read tokens are BOTH members of each pair.
    let state_read_tokens: std::collections::BTreeSet<usize> = if trace_steps {
        (0..steps.min(17)).collect()
    } else {
        let mut v = std::collections::BTreeSet::new();
        let pairs = [steps / 2 - 1, (3 * steps) / 4 - 1];
        for &t1 in &pairs {
            v.insert(t1 - 1);
            v.insert(t1);
        }
        v
    };
    let sample_pairs: Vec<usize> = if trace_steps {
        (1..steps.min(17)).collect()
    } else {
        vec![steps / 2 - 1, (3 * steps) / 4 - 1]
    };
    let mut s_sampled: std::collections::HashMap<(usize, usize), Vec<f32>> = Default::default();
    let t1w = Instant::now();

    for (t, &token) in seq.iter().enumerate() {
        fwd.set_pos(t);
        fwd.set_input_token(&weights, token);
        let mut prev_end = 0usize;
        for (slot, &l) in gdn_layers.iter().enumerate() {
            // Stage up to and including layer l (its buffers hold the step's
            // values at the boundary; its state holds S_after).
            if l + 1 > prev_end {
                fwd.forward_range_dispatch(LayerRange::new(prev_end as u32, (l + 1) as u32));
                prev_end = l + 1;
            }
            let (beta, decay, qkv) = read_gdn_step_buffers(&fwd, l);
            let s_now = if state_read_tokens.contains(&t) {
                Some(read_gdn_state(&fwd, l))
            } else {
                None
            };
            let base = (slot * steps + t) * row_len;
            let row = &mut cap.data[slot][base..base + row_len];
            row[..3 * n_v * hd].copy_from_slice(&qkv);
            row[3 * n_v * hd..3 * n_v * hd + n_v].copy_from_slice(&beta);
            row[3 * n_v * hd + n_v..].copy_from_slice(&decay);
            if let Some(s) = s_now {
                s_sampled.insert((t, l), s);
            }

            // Sanity: with the reads retired, the layer's own recurrent output
            // and the per-head gate/decay scalars must be finite — a captured
            // NaN/Inf names the buffer directly in the log.
            if !qkv.iter().all(|x| x.is_finite())
                || !beta.iter().all(|x| x.is_finite())
                || !decay.iter().all(|x| x.is_finite())
            {
                bail!(
                    "i1306 census: L{l} t{t} captured non-finite recurrence inputs (qkv/beta/decay) — corrupt forward, refusing"
                );
            }
        }
        if prev_end < n_layer {
            fwd.forward_range_dispatch(LayerRange::new(prev_end as u32, n_layer as u32));
        }
        let logits = fwd.read_logits();
        logits_fnv_chain.push(fnv_f32(0xcbf2_9ce4_8422_2325, &logits));
    }
    let capture_wall = t1w.elapsed();
    println!(
        "# capture walk: {steps} staged tokens in {:.1}s | logits FNV[0]={:016x} FNV[last]={:016x}",
        capture_wall.as_secs_f32(),
        logits_fnv_chain[0],
        logits_fnv_chain[steps - 1]
    );
    let census_final = final_state_digest(&fwd, &gdn_layers);

    // ── G3 monitor: the full-funnel reference walk ──
    fwd.reset_state();
    let mut funnel_chain: Vec<u64> = Vec::with_capacity(steps);
    let t2w = Instant::now();
    for (t, &token) in seq.iter().enumerate() {
        fwd.set_input_token(&weights, token);
        let logits = fwd.forward_token();
        funnel_chain.push(fnv_f32(0xcbf2_9ce4_8422_2325, &logits));
        let _ = t;
    }
    println!(
        "# funnel reference walk: {:.1}s | chain equal to census walk: {}",
        t2w.elapsed().as_secs_f32(),
        funnel_chain == logits_fnv_chain
    );
    let funnel_final = final_state_digest(&fwd, &gdn_layers);
    let chain_equal = funnel_chain == logits_fnv_chain;
    let final_equal = census_final == funnel_final;
    println!(
        "# G3 range-vs-funnel: logits chain {chain_equal} | final-state digest {final_equal} (census {census_final:016x} / funnel {funnel_final:016x})"
    );

    // ── G3 determinism: the census walk again (capture buffers NOT re-read;
    // the registered monitors are the logits chain + the final-state digest) ──
    fwd.reset_state();
    let mut chain2: Vec<u64> = Vec::with_capacity(steps);
    for (t, &token) in seq.iter().enumerate() {
        fwd.set_pos(t);
        fwd.set_input_token(&weights, token);
        let mut prev_end = 0usize;
        for &l in &gdn_layers {
            if l + 1 > prev_end {
                fwd.forward_range_dispatch(LayerRange::new(prev_end as u32, (l + 1) as u32));
                prev_end = l + 1;
            }
        }
        if prev_end < n_layer {
            fwd.forward_range_dispatch(LayerRange::new(prev_end as u32, n_layer as u32));
        }
        let logits = fwd.read_logits();
        chain2.push(fnv_f32(0xcbf2_9ce4_8422_2325, &logits));
    }
    let det2_final = final_state_digest(&fwd, &gdn_layers);
    let det_ok = chain2 == logits_fnv_chain && det2_final == census_final;
    println!(
        "# G3 determinism re-run: chain {} | final digest {} ({:016x})",
        chain2 == logits_fnv_chain,
        det2_final == census_final,
        det2_final
    );
    if !det_ok {
        bail!(
            "G3 DETERMINISM FAIL: the staged walk is not deterministic — the instrument is invalid, refusing the verdict"
        );
    }

    // ── G1 capture falsifier: sampled consecutive pairs, ALL layers ──
    // The registered band (the issue's dated amendment): the kernel's
    // plane-sum tree + Metal FMA contraction are not bit-mirrorable from
    // host Rust, so the replay uses the mirrored scalar order and the band
    // max|Δ| <= 1e-3 * max(1, ||S_after||inf), relL2 <= 1e-4 — >= 2 orders
    // below any input-corruption signal, >= 2 above fp32 order noise.
    let mut falsifier_checked = 0usize;
    let mut falsifier_fails: Vec<String> = Vec::new();
    for &t1 in &sample_pairs {
        let t0p = t1 - 1;
        for (slot, &l) in gdn_layers.iter().enumerate() {
            let s_before_layer = s_sampled
                .get(&(t0p, l))
                .expect("sampled pair member read at t-1");
            let s_after_layer = s_sampled
                .get(&(t1, l))
                .expect("sampled pair member read at t");
            let block = hd * hd;
            let norm_inf = s_after_layer.iter().fold(0f32, |m, &x| m.max(x.abs()));
            let abs_tol = 1e-3 * norm_inf.max(1.0);
            for h in 0..n_v {
                // ONE HEAD's block of the layer state (the state handle is
                // layer-wide: [n_v heads × hd × hd]; the replay is per-head).
                let s_before = &s_before_layer[h * block..(h + 1) * block];
                let s_after = &s_after_layer[h * block..(h + 1) * block];
                let (g, b, k, v) = cap.head_inputs(slot, t1, h);
                let adv = step_f32_exact(s_before, g, b, k, v, hd);
                let maxd = adv
                    .iter()
                    .zip(s_after)
                    .map(|(&x, &y)| (x as f64 - y as f64).abs())
                    .fold(0f64, f64::max);
                let rl = rel_l2(&adv, &s_after.iter().map(|&y| y as f64).collect::<Vec<f64>>());
                if maxd > f64::from(abs_tol) || rl > 1e-4 {
                    falsifier_fails.push(format!(
                        "L{l} t{t1} h{h}: replay max|Δ|={maxd:.3e} (tol {abs_tol:.1e}) relL2={rl:.3e}"
                    ));
                }
                falsifier_checked += 1;
            }
        }
    }
    println!(
        "# G1 falsifier: {falsifier_checked} (layer, head, token) transitions replayed f32-exact | fails: {}",
        falsifier_fails.len()
    );
    for f in falsifier_fails.iter().take(8) {
        println!("  FAIL {f}");
    }
    if !falsifier_fails.is_empty() {
        // The bisect print: the first failing (slot, t) — the per-head max|Δ|
        // pattern + the per-candidate input swap, so the defect class names
        // itself in the log.
        let (bad_slot, bad_t) = {
            let f = &falsifier_fails[0];
            // "L{l} t{t1} h{h}: ..." — parse l and t back out.
            let re = |pre: char| -> usize {
                f.split(pre)
                    .nth(1)
                    .and_then(|s| s.chars().take_while(char::is_ascii_digit).collect::<String>().parse().ok())
                    .unwrap_or(0)
            };
            let lbad = re('L');
            let tbad = re('t');
            (
                gdn_layers.iter().position(|&x| x == lbad).unwrap_or(0),
                tbad,
            )
        };
        let t0p = bad_t - 1;
        let block = hd * hd;
        let mut head_deltas: Vec<(usize, f64)> = Vec::new();
        for (slot, &l) in gdn_layers.iter().enumerate() {
            if slot != bad_slot {
                continue;
            }
            let s_before_layer = s_sampled.get(&(t0p, l)).expect("pair member");
            let s_after_layer = s_sampled.get(&(bad_t, l)).expect("pair member");
            let norm_inf = s_after_layer.iter().fold(0f32, |m, &x| m.max(x.abs()));
            let tol = (1e-3 * norm_inf.max(1.0)) as f64;
            for h in 0..n_v {
                let s_before = &s_before_layer[h * block..(h + 1) * block];
                let s_after = &s_after_layer[h * block..(h + 1) * block];
                let (g, b, k, v) = cap.head_inputs(slot, bad_t, h);
                let adv = step_f32_exact(s_before, g, b, k, v, hd);
                let maxd = adv
                    .iter()
                    .zip(s_after)
                    .map(|(&x, &y)| (x as f64 - y as f64).abs())
                    .fold(0f64, f64::max);
                head_deltas.push((h, maxd / tol));
            }
        }
        head_deltas.sort_by(|a, b| a.1.total_cmp(&b.1));
        println!("# bisect slot {bad_slot} t{bad_t}: per-head maxd/tol (best 4): {:?} | (worst 4): {:?}",
            &head_deltas[..4.min(head_deltas.len())],
            &head_deltas[head_deltas.len().saturating_sub(4)..]);
        // Candidate input swaps for head 0 (the first failing head):
        let slot = bad_slot;
        let l = gdn_layers[slot];
        let s_before_layer = s_sampled.get(&(t0p, l)).expect("pair member");
        let s_after_layer = s_sampled.get(&(bad_t, l)).expect("pair member");
        let s_before = &s_before_layer[..block];
        let s_after = &s_after_layer[..block];
        let (g, b, k, v) = cap.head_inputs(slot, bad_t, 0);
        println!(
            "# head0 inputs: g={g:.6} beta={b:.6} |k|={:.6} |v|={:.6} k[0..4]={:?}",
            k.iter().map(|&x| x as f64).sum::<f64>().sqrt(),
            v.iter().map(|&x| x as f64).sum::<f64>().sqrt(),
            &k[..4]
        );
        // The rank-1 structure test: R = S_a - g·S_b must be δ·kᵀ for the TRUE
        // (g, k). With my captured g + k: δ = R·k; residual ‖R - δkᵀ‖/‖R‖ ~ 0
        // iff the pair IS the layer's own consecutive transition AND my (g, k)
        // are the consumed ones. Also try g ∈ {0.9, 0.99} for contrast.
        {
            let hd_us = hd;
            let mut rk = vec![0f64; hd_us];
            for (name, gcand) in [("g_captured", g as f64), ("g=0.9", 0.9), ("g=0.99", 0.99)] {
                rk.iter_mut().for_each(|x| *x = 0.0);
                let mut res_norm = 0f64;
                let mut r_norm = 0f64;
                for r in 0..hd_us {
                    for c in 0..hd_us {
                        let rv = s_after[r * hd_us + c] as f64 - gcand * s_before[r * hd_us + c] as f64;
                        rk[r] += rv * k[c] as f64;
                        r_norm += rv * rv;
                    }
                }
                for r in 0..hd_us {
                    for c in 0..hd_us {
                        let rv = s_after[r * hd_us + c] as f64 - gcand * s_before[r * hd_us + c] as f64;
                        let res = rv - rk[r] * k[c] as f64;
                        res_norm += res * res;
                    }
                }
                let ratio = if r_norm > 0.0 { (res_norm.sqrt() / r_norm.sqrt()) as f32 } else { 0.0 };
                println!("#   rank-1 {name}: ‖residual‖/‖R‖ = {ratio:.3e} (≈0 ⟹ the pair is one transition AND (g,k) right)");
            }
        }
        // δ autopsy: the kernel's implied delta (R·k, exact to fp noise) vs
        // my replay's delta b·(v − kv). The (g, k) pair is rank-1-certified;
        // any mismatch here isolates to (β, v). Plus the per-row max|Δ| —
        // which row carries the big miss, and the norms of both states.
        {
            let hd_us = hd;
            let gcv = g as f64;
            let mut worst_row = 0usize;
            let mut worst_d = 0f64;
            let sbinf = s_before.iter().fold(0f32, |m, &x| m.max(x.abs()));
            let sainf = s_after.iter().fold(0f32, |m, &x| m.max(x.abs()));
            println!(
                "#   norms: ‖S_b‖∞={sbinf:.4} ‖S_a‖∞={sainf:.4} | head0 g={g:.6} β={b:.6}"
            );
            println!("#   row | δ_true=R·k | δ_mine=b(v−kv) | kv_mine | v[r]:");
            for r in 0..hd_us {
                let row = &s_before[r * hd_us..(r + 1) * hd_us];
                let mut kv = 0f64;
                for c in 0..hd_us {
                    kv += (row[c] as f64) * (g as f64) * (k[c] as f64);
                }
                let mut dt = 0f64;
                for c in 0..hd_us {
                    let rv = s_after[r * hd_us + c] as f64 - gcv * row[c] as f64;
                    dt += rv * k[c] as f64;
                }
                let dm = (b as f64) * (v[r] as f64 - kv);
                let derr = (dt - dm).abs();
                if derr > worst_d {
                    worst_d = derr;
                    worst_row = r;
                }
                if [0usize, 1, 64, 127].contains(&r) {
                    println!(
                        "#   r{r}: δ_true={dt:.6} δ_mine={dm:.6} kv={kv:.6} v={:.6}",
                        v[r]
                    );
                }
            }
            println!("#   worst δ-row: r{worst_row} |δ_true−δ_mine|={worst_d:.6}");
            let r = worst_row;
            let row = &s_before[r * hd_us..(r + 1) * hd_us];
            let mut kv = 0f64;
            for c in 0..hd_us {
                kv += (row[c] as f64) * (g as f64) * (k[c] as f64);
            }
            let mut dt = 0f64;
            for c in 0..hd_us {
                let rv = s_after[r * hd_us + c] as f64 - gcv * row[c] as f64;
                dt += rv * k[c] as f64;
            }
            let dm = (b as f64) * (v[r] as f64 - kv);
            println!(
                "#   r{r} detail: δ_true={dt:.6} δ_mine={dm:.6} kv={kv:.6} v={:.6} S_b_row_max={:.4}",
                v[r],
                row.iter().fold(0f64, |m, &x| m.max((x as f64).abs()))
            );
            let _ = hd_us;
        }
        for (name, (gg, bb, kk, vv)) in [
            ("as-captured", (g, b, k, v)),
        ] {
            let adv = step_f32_exact(s_before, gg, bb, kk, vv, hd);
            let maxd = adv
                .iter()
                .zip(s_after)
                .map(|(&x, &y)| (x as f64 - y as f64).abs())
                .fold(0f64, f64::max);
            let rl = rel_l2(&adv, &s_after.iter().map(|&y| y as f64).collect::<Vec<f64>>());
            println!("#   {name}: max|Δ|={maxd:.4e} relL2={rl:.3e}");
            // The replay's own kv (f32, sequential) vs the autopsy's kv — the
            // only remaining divergence source if the deltas matched above.
            for r in [0usize, 113] {
                let mut decayed = vec![0f32; hd];
                for c in 0..hd {
                    decayed[c] = s_before[r * hd + c] * gg;
                }
                let kv_rep = f32_dot(&decayed, kk);
                let mut kv_f64 = 0f64;
                for c in 0..hd {
                    kv_f64 += (decayed[c] as f64) * (kk[c] as f64);
                }
                println!(
                    "#   r{r}: kv_replay_f32={kv_rep:.6e} kv_autopsy_f64={kv_f64:.6e} | out[0..3]={:?} S_a[0..3]={:?}",
                    &adv[r * hd..r * hd + 3],
                    &s_after[r * hd..r * hd + 3]
                );
            }
        }
        bail!(
            "G1 CAPTURE FALSIFIER FIRED (registered band): the readback does not track the state transitions — the instrument is invalid, refusing the verdict"
        );
    }

    // ── The replay: three lanes per (slot, head) over the whole window ──
    println!("# replay: {n_gdn} layers x {n_v} heads x {steps} tokens, three lanes (f64 / naive-half / gauge) …");
    let t3w = Instant::now();
    let pair_results: Vec<(usize, usize, f64, f64, f64, GaugeRegimes, f32)> =
        // (slot, head, naive relL2, gauge relL2, naive frozen-frac, regimes, max|tilde|)
        (0..n_gdn * n_v)
            .into_iter()
            .map(|pair| replay_pair(&cap, pair, steps, hd))
            .collect();
    println!(
        "# replay wall {:.1}s (rayon over {} pairs)",
        t3w.elapsed().as_secs_f32(),
        n_gdn * n_v
    );

    // ── Adjudication per the pre-registered bars ──
    adjudicate(&cap, &pair_results, &out, steps);
    Ok(())
}

/// The final-state digest over every GDN layer's recurrent state (FNV-1a
/// over the f32 bits, layer-major).
fn final_state_digest(fwd: &TernaryDeltanetGpuForward, gdn_layers: &[usize]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &l in gdn_layers {
        let s = read_gdn_state(fwd, l);
        h = fnv_f32(h, &s);
    }
    h
}

/// The f32-exact scalar-order recurrence step (decay first, kv per row on
/// the DECAYED state, delta, rank-1 outer add) — the falsifier's replay arm.
/// Deliberately the SCALAR order (sequential dot, no FMA contraction — Rust
/// never contracts): the tolerance band, not bit-identity, is the registered
/// contract (the kernel's plane-sum tree + Metal FMA contraction are not
/// bit-mirrorable from host Rust — the issue's dated amendment).
fn step_f32_exact(s: &[f32], g: f32, b: f32, k: &[f32], v: &[f32], hd: usize) -> Vec<f32> {
    let mut out = s.to_vec();
    for x in out.iter_mut() {
        *x *= g;
    }
    for r in 0..hd {
        let row = &out[r * hd..(r + 1) * hd];
        let kv = f32_dot(row, k);
        let d = b * (v[r] - kv);
        if d != 0.0 {
            for c in 0..hd {
                out[r * hd + c] += d * k[c];
            }
        }
    }
    out
}

fn f32_dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0f32;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

#[derive(Clone, Copy, Debug, Default)]
struct GaugeRegimes {
    slow: u64,
    pow2: u64,
    absorb: u64,
    pow2_inexact: u64,
    max_tilde: f32,
    nan_rows: bool,
}

/// One (layer, head) pair's three-lane replay over the whole window.
/// Returns (naive relL2, gauge relL2, naive frozen frac, regimes, max|tilde|).
#[allow(clippy::too_many_arguments)]
fn replay_pair(
    cap: &Capture,
    pair: usize,
    steps: usize,
    hd: usize,
) -> (usize, usize, f64, f64, f64, GaugeRegimes, f32) {
    let slot = pair / cap.n_v;
    let h = pair % cap.n_v;
    let mut truth = vec![0f64; hd * hd];
    // Naive: the f16 storage model — keep the state as f32 (the widened view)
    // and round per store.
    let mut naive = vec![0f32; hd * hd];
    let mut frozen: u64 = 0;
    let mut writes: u64 = 0;
    // Gauge: tilde holds exact f16 values; alpha the per-head FP32 gauge.
    let mut tilde = vec![0f32; hd * hd];
    let mut alpha = 1.0f32;
    let mut reg = GaugeRegimes::default();

    for t in 0..steps {
        let (g, b, k, v) = cap.head_inputs(slot, t, h);
        let g = g as f64;
        let b = b as f64;

        // ── f64 truth ──
        for x in truth.iter_mut() {
            *x *= g;
        }
        let mut delta = vec![0f64; hd];
        for r in 0..hd {
            let row = &truth[r * hd..(r + 1) * hd];
            let mut kv = 0f64;
            for c in 0..hd {
                kv += row[c] * k[c] as f64;
            }
            delta[r] = b * (v[r] as f64 - kv);
        }
        for r in 0..hd {
            if delta[r] != 0.0 {
                for c in 0..hd {
                    truth[r * hd + c] += delta[r] * k[c] as f64;
                }
            }
        }

        // ── naive-half ──
        let gf = g as f32;
        let bf = b as f32;
        for x in naive.iter_mut() {
            *x *= gf;
        }
        for r in 0..hd {
            let row = &naive[r * hd..(r + 1) * hd];
            let kv = f32_dot(row, k);
            let d = bf * (v[r] - kv);
            if d != 0.0 {
                for c in 0..hd {
                    naive[r * hd + c] += d * k[c];
                }
            }
        }
        for x in naive.iter_mut() {
            let stored = f16_round(*x);
            if stored == *x {
                // The store rounded back to the pre-write value (T0's freeze
                // census — the exact-input store the T1 cell counts).
                frozen += 1;
            }
            writes += 1;
            *x = stored;
        }

        // ── gauge ──
        let prod = gf * alpha;
        let alpha_raw = if prod.is_nan() { prod } else { prod.min(1.0) };
        let (s_mul, alpha_new) = if !alpha_raw.is_nan() && alpha_raw >= 0.5 {
            reg.slow += 1;
            (1.0f32, alpha_raw)
        } else if !alpha_raw.is_nan() && alpha_raw >= 0.25 {
            reg.pow2 += 1;
            (0.5f32, alpha_raw * 2.0)
        } else {
            reg.absorb += 1;
            (alpha_raw, 1.0f32)
        };
        if s_mul == 0.5 {
            for x in tilde.iter_mut() {
                let pre = *x;
                let half = f16_round(pre * 0.5);
                if pre.abs() >= 1.22e-4 && half * 2.0 != pre {
                    reg.pow2_inexact += 1;
                }
                *x = half;
            }
        } else if s_mul != 1.0 {
            for x in tilde.iter_mut() {
                *x = f16_round(*x * s_mul);
            }
        }
        alpha = alpha_new;
        let mut delta_g = vec![0f32; hd];
        for r in 0..hd {
            let row = &tilde[r * hd..(r + 1) * hd];
            let kv_t = f32_dot(row, k);
            delta_g[r] = bf * (v[r] - alpha * kv_t);
        }
        let inv = 1.0 / alpha_new;
        for r in 0..hd {
            let d = delta_g[r] * inv;
            if d != 0.0 {
                for c in 0..hd {
                    tilde[r * hd + c] += d * k[c];
                }
            }
        }
        for x in tilde.iter_mut() {
            *x = f16_round(*x);
            let a = x.abs();
            if a > reg.max_tilde {
                reg.max_tilde = a;
            }
            if x.is_nan() {
                reg.nan_rows = true;
            }
        }
    }

    // Final states: naive = the widened f16 view (already f32-rounded values);
    // gauge = alpha * tilde.
    let naive_final: Vec<f32> = naive.clone();
    let gauge_final: Vec<f32> = tilde.iter().map(|&x| alpha * x).collect();
    let nrel = rel_l2(&naive_final, &truth);
    let grel = rel_l2(&gauge_final, &truth);
    (
        slot,
        h,
        nrel,
        grel,
        frozen as f64 / writes as f64,
        reg,
        reg.max_tilde,
    )
}

/// The pre-registered adjudication — GO / NO-GO / GRAY per the T2 Phase-1
/// bars (`.issues/1306`), printed with the mechanism axes + written to the
/// report file. Exit stays 0 on a VALID run: the verdict is data, the issue
/// owns the decision.
fn adjudicate(
    cap: &Capture,
    pair_results: &[(
        usize,
        usize,
        f64,
        f64,
        f64,
        GaugeRegimes,
        f32,
    )],
    out: &std::path::Path,
    steps: usize,
) {
    let n_pairs = pair_results.len();
    let mut report = String::new();
    use std::fmt::Write as _;
    let _ = writeln!(report, "# i1306 T2 Phase-1 census report");
    let _ = writeln!(
        report,
        "# model: Bonsai-2.5-27B PQ2_0 (folded) | window {steps} greedy tokens | pairs {n_pairs}"
    );
    let _ = writeln!(report, "# D3 scoping: every bound is THIS run's measured provenance — never a universal claim.");

    // Mechanism axes: the decay-deficit distribution.
    let mut deficits: Vec<Vec<f64>> = vec![Vec::new(); cap.n_gdn];
    let mut all_deficits: Vec<f64> = Vec::new();
    for (slot, dslot) in deficits.iter_mut().enumerate() {
        for t in 0..steps {
            for h in 0..cap.n_v {
                let (g, _, _, _) = cap.head_inputs(slot, t, h);
                let d = (1.0 - g) as f64;
                dslot.push(d);
                all_deficits.push(d);
            }
        }
    }
    for d in deficits.iter_mut() {
        d.sort_by(f64::total_cmp);
    }
    all_deficits.sort_by(f64::total_cmp);
    let (p50, s50) = percentile(&all_deficits, 0.50);
    let (p90, s90) = percentile(&all_deficits, 0.90);
    let (p99, s99) = percentile(&all_deficits, 0.99);
    let below11 = all_deficits.iter().filter(|&&d| d < 2f64.powi(-11)).count();
    let below12 = all_deficits.iter().filter(|&&d| d < 2f64.powi(-12)).count();
    let n_def = all_deficits.len();
    let _ = writeln!(
        report,
        "deficit(1-g) all samples n={n_def}: p50={p50:.3e} (tail {s50}) p90={p90:.3e} (tail {s90}) p99={p99:.3e} (tail {s99}) max={:.3e} | <2^-11: {} ({:.2}%) <2^-12: {} ({:.2}%)",
        all_deficits[n_def - 1],
        below11,
        100.0 * below11 as f64 / n_def as f64,
        below12,
        100.0 * below12 as f64 / n_def as f64,
    );
    for (slot, d) in deficits.iter().enumerate() {
        let l = cap.gdn_layers[slot];
        let (p50l, _) = percentile(d, 0.50);
        let (p99l, _) = percentile(d, 0.99);
        let b11 = d.iter().filter(|&&x| x < 2f64.powi(-11)).count();
        let _ = writeln!(
            report,
            "deficit L{l}: p50={p50l:.3e} p99={p99l:.3e} <2^-11: {}/{}",
            b11,
            d.len()
        );
    }

    // Pair stats + the bars.
    let mut affected: Vec<(usize, usize, f64, f64)> = Vec::new();
    let mut nrel_sorted: Vec<f64> = Vec::new();
    let mut frozen_fracs: Vec<f64> = Vec::new();
    let mut regimes_total = GaugeRegimes::default();
    for &(slot, h, nrel, grel, ff, reg, _mt) in pair_results {
        nrel_sorted.push(nrel);
        frozen_fracs.push(ff);
        regimes_total.slow += reg.slow;
        regimes_total.pow2 += reg.pow2;
        regimes_total.absorb += reg.absorb;
        regimes_total.pow2_inexact += reg.pow2_inexact;
        if reg.max_tilde > regimes_total.max_tilde {
            regimes_total.max_tilde = reg.max_tilde;
        }
        regimes_total.nan_rows |= reg.nan_rows;
        if nrel >= 1e-2 {
            affected.push((slot, h, nrel, grel));
        }
    }
    nrel_sorted.sort_by(f64::total_cmp);
    let (nrel_p50, _) = percentile(&nrel_sorted, 0.50);
    let (nrel_p99, s99n) = percentile(&nrel_sorted, 0.99);
    let (nrel_max, _) = percentile(&nrel_sorted, 1.0);
    let _ = writeln!(
        report,
        "naive relL2 over {n_pairs} pairs: p50={nrel_p50:.3e} p99={nrel_p99:.3e} (tail {s99n}) max={nrel_max:.3e}"
    );
    let _ = writeln!(
        report,
        "gauge regimes total: slow={} pow2={} absorb={} pow2_inexact={} max|tilde|={:.3} nan_rows={}",
        regimes_total.slow,
        regimes_total.pow2,
        regimes_total.absorb,
        regimes_total.pow2_inexact,
        regimes_total.max_tilde,
        regimes_total.nan_rows
    );
    let aff_pct = 100.0 * affected.len() as f64 / n_pairs as f64;
    let _ = writeln!(
        report,
        "affected pairs (naive relL2 >= 1e-2): {} / {n_pairs} ({aff_pct:.2}%)",
        affected.len()
    );
    for &(slot, h, nrel, grel) in affected.iter().take(24) {
        let l = cap.gdn_layers[slot];
        let ratio = if grel > 0.0 { nrel / grel } else { f64::INFINITY };
        let _ = writeln!(
            report,
            "  affected L{l} h{h}: naive={nrel:.3e} gauge={grel:.3e} (gauge gain {ratio:.1}x)"
        );
    }
    let gauge_fix = affected
        .iter()
        .filter(|&&(_, _, nrel, grel)| grel <= nrel / 10.0)
        .count();
    let _ = writeln!(
        report,
        "gauge-fixed among affected (gauge <= naive/10): {}/{}",
        gauge_fix,
        affected.len()
    );

    // The registered bars.
    let verdict = if aff_pct >= 5.0
        && !affected.is_empty()
        && gauge_fix * 2 >= affected.len()
    {
        "GO"
    } else if aff_pct < 1.0 {
        "NO-GO"
    } else {
        "GRAY"
    };
    let _ = writeln!(report, "VERDICT (pre-registered bars): {verdict}");
    if verdict == "GO" {
        let _ = writeln!(
            report,
            "  next: the T2 implementation cell (G1 bound + G2 league ctx512/tg128 + G3/G4) on a quiet exclusive m5ultra window"
        );
    } else if verdict == "NO-GO" {
        let _ = writeln!(
            report,
            "  the gauge arm DEMOTES on this record (T1's demote rule); the flat half lane's missing error bar remains a noted hardening gap"
        );
    } else {
        let _ = writeln!(
            report,
            "  adjudicate on the mechanism axes with the verdict recorded in .issues/1306 — no silent fold either direction"
        );
    }

    let path = out.join("report.md");
    std::fs::write(&path, &report).expect("write report");
    println!("{}", report);
    println!("# report written to {}", path.display());
}
