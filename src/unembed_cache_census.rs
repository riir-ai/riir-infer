//! The unembedding-cache census math (Issue 1320 T1 — katgpt-rs Research
//! 707 E1, the "In-Context Weights" Part-3 rule). HARNESS-ONLY: the cell's
//! scorer families over frozen states + logits; zero serving-path cost, no
//! model dep, no capture dep (the bin harvests states through
//! `PrefillContext::hidden_rows` — a core field, no feature graph).
//!
//! The rule (paper): per READ token append `(key = state − mean, value =
//! next token)`; at prediction one gated mix of the nearest cached values
//! is added to the logits; below the match threshold the gate falls to a
//! NUL arm and the prediction is byte-identical to the incumbent (typed
//! abstain, never a guess). Our gate is a SIGMOID of the per-key match
//! score with typed (θ, s) — never a softmax across the mix (the Issue's
//! gate-shape law; the comparison floors keep their published softmax
//! forms). Centering is STATIC doc-wide (the whole stream's states are in
//! hand in the teacher-forced cell); the streaming running-mean variant is
//! the T3 optional arm, not this cell.
//!
//! Floors (the floor law — judged against OUR implementations on the SAME
//! frozen read, never "the rule as described"):
//! - `knn_lm` — kNN-LM (arXiv:1911.00172): k nearest by L2 on RAW states,
//!   softmax(−d/T), probability-space mix p = λ·p_knn + (1−λ)·p_base.
//! - `cont_cache` — continuous cache (arXiv:1612.04426, Grave 2017):
//!   p_cache ∝ Σ_j exp(sim_j/T)·1[v_j] over all entries (sim = scaled dot
//!   on raw states), probability-space mix.
//! - `dyn_eval` — dynamic evaluation (arXiv:1709.07432), windowed
//!   last-layer form: one lazy gradient step on the unembedding over the
//!   last W read positions — logits'_t = base_t + lr·Σ_s (1[y_s=v] −
//!   p_s[v])·(h_s·x_t). The states are frozen (no re-forward), which is
//!   the disclosed narrowing vs full dynamic evaluation.
//!
//! Falsifiers (all must run; the issue's T1):
//! - F1 beyond-recency gain — the CPU hybrid body attends FULL causal (no
//!   sliding window: `prefill_attention_branch` scores `K[0..=p]`), so the
//!   paper's beyond-window split re-scopes to a beyond-RECENCY split at a
//!   pre-registered horizon D (`RECENCY_HORIZON`): gain must persist where
//!   the top gated entry sits FARTHER than D back — near-match-only gain is
//!   what the base model's own context access already carries, and reads as
//!   the memory-proof MISS.
//! - F2 shuffled-value control — a seeded (SplitMix64) permutation of the
//!   values among the keys must VANISH the gain (key→token binding, not
//!   "any cache helps").
//! - F3 random-key control — seeded random keys at the real keys' mean norm
//!   must show no gain.
//! - F4 echo gate — the fraction of gated mass contributed by entries whose
//!   value equals the true next token, split by the F1 horizon; the
//!   beyond-horizon contribution must carry the gain (grammar-not-answers
//!   doctrine: copies of easy local repeats are not memory).
//!
//! CAL/test discipline: the first `CAL_POSITIONS` eval positions (subsampled
//! by `CAL_STRIDE`) fit each arm's constants by a pre-registered grid
//! (argmax of mean ΔNLL over the cal subsample); the constants FREEZE and
//! the test read runs ONCE over the rest. Issue-940 fold order: every
//! reduction folds sequentially ascending (mix fold, log-sum-exp, means);
//! no platform-lane SIMD on the sync-crossing reductions. No RNG anywhere
//! except the two seeded controls (module-local SplitMix64).
//!
//! Report-only: the artifact is a canonical text payload + BLAKE3 digest
//! (`UNCACHE1`, the RDMAP class). No promotion claim; a miss demotes the
//! arm in the same commit that records it.

use blake3::Hasher;

/// The F1/F4 recency horizon (positions). Pre-registered at 1024 for the
/// CPU-body cell scope: the dense prefill's full-attention scoring is
/// quadratic (O(N²·heads)), which pins the first real cell at N=4096 —
/// the horizon takes a third of the stream, so the beyond-split has real
/// mass. The GPU long-stream cell (64k material, the issue's original
/// posture) re-registers its own horizon in its own lane — never a
/// retune of this one.
pub const RECENCY_HORIZON: usize = 1024;
/// CAL slice length (eval positions) and its subsample stride.
pub const CAL_POSITIONS: usize = 2048;
pub const CAL_STRIDE: usize = 8;
/// kNN-LM neighbour count (published-order k; small on purpose — the fit
/// grid covers λ/T, k stays pinned).
pub const KNN_K: usize = 64;
/// Floor read subsample stride (the floors are comparison bars, not the
/// arm — the rule reads the FULL test slice, the floors every 4th
/// position; each row's `n` carries its own count and the artifact
/// discloses the split).
pub const FLOOR_STRIDE: usize = 4;
/// Dynamic-eval window (read positions feeding the lazy gradient step).
/// 256 priced at ~4× the whole floor budget over V=248k exps; 64 is the
/// disclosed narrowing (the floor is a comparison bar, not the arm).
pub const DYN_WINDOW: usize = 64;

/// The scorer arms, in report order. `Base` is the shared baseline (no
/// cache); every other arm reads the same frozen base logits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Arm {
    Base,
    Rule,
    KnnLm,
    ContCache,
    DynEval,
    /// Issue 1320 T2 P-EVICT cell: rule + kNN retrieval composed — the
    /// paper's rule+retrieval arm (1.144). Not in `ALL` (the T1-class
    /// `test_read` stays byte-identical); the full read emits it.
    RuleRetrieval,
}

impl Arm {
    pub const ALL: [Arm; 4] = [Arm::Rule, Arm::KnnLm, Arm::ContCache, Arm::DynEval];
    /// The full-read row order (the P-EVICT cell's `test_read_full`).
    pub const ALL_FULL: [Arm; 5] = [
        Arm::Rule,
        Arm::KnnLm,
        Arm::ContCache,
        Arm::DynEval,
        Arm::RuleRetrieval,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Arm::Base => "base",
            Arm::Rule => "rule",
            Arm::KnnLm => "knn_lm",
            Arm::ContCache => "cont_cache",
            Arm::DynEval => "dyn_eval",
            Arm::RuleRetrieval => "rule_retrieval",
        }
    }
}

/// Per-arm fitted constants (the CAL grid's argmax; frozen before the test
/// read). Only the constants the arm consumes are meaningful.
#[derive(Clone, Copy, Debug)]
pub struct RuleConst {
    /// Match threshold on the cosine score.
    pub theta: f64,
    /// Sigmoid slope.
    pub slope: f64,
    /// Logit-space mix scale.
    pub alpha: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct MixConst {
    /// Probability-space interpolation weight.
    pub lambda: f64,
    /// Softmax temperature (kNN distance / cache similarity).
    pub temp: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct DynConst {
    /// Lazy gradient-step learning rate.
    pub lr: f64,
}

/// The pre-registered fit grids (small by design; the CAL subsample scores
/// every cell and takes the argmax — no adaptive search).
pub const RULE_GRID_THETA: [f64; 10] = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
pub const RULE_GRID_SLOPE: [f64; 4] = [4.0, 8.0, 16.0, 32.0];
pub const RULE_GRID_ALPHA: [f64; 6] = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0];
pub const MIX_GRID_LAMBDA: [f64; 4] = [0.1, 0.2, 0.3, 0.5];
pub const MIX_GRID_TEMP: [f64; 4] = [0.5, 1.0, 2.0, 4.0];
pub const DYN_GRID_LR: [f64; 4] = [1.0e-2, 3.0e-2, 1.0e-1, 3.0e-1];

/// A deterministic SplitMix64 (the census-family law: no global RNG; the
/// draw method is `next_u64`, never `next`).
pub struct SplitMix64(pub u64);

impl SplitMix64 {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// The frozen cell inputs: normalized last-layer states `[N × d]`, the
/// token stream `[N]`, and the STATIC doc-wide mean state `[d]`.
pub struct FrozenCell<'a> {
    pub states: &'a [f32],
    pub tokens: &'a [usize],
    pub mean: &'a [f32],
    pub d: usize,
    /// Base logits per eval position, `[E × V]` (frozen — every arm reads
    /// the same rows; E = the eval position count, N − 1).
    pub base_logits: &'a [f32],
    pub vocab: usize,
}

impl<'a> FrozenCell<'a> {
    /// Eval position count (positions 0..N−1 predict tokens 1..N).
    pub fn eval_len(&self) -> usize {
        self.tokens.len().saturating_sub(1)
    }
    pub fn state_at(&self, pos: usize) -> &'a [f32] {
        &self.states[pos * self.d..(pos + 1) * self.d]
    }
}

/// One centered, unit-normalized cache key row (built once per entry).
/// Fields are private — the consumers drive the module's functions, never
/// the rows directly.
pub struct CacheKey {
    /// Centered unit-norm key (the rule's cosine space).
    unit: Vec<f32>,
    /// Raw state row pointer offset (the floors' L2/sim space).
    raw_off: usize,
    /// The entry's value token.
    value: usize,
    /// The entry's read position.
    pos: usize,
}

/// Build the cache keys for entries `0..n` (ascending positions; values =
/// tokens[pos + 1]). Centering is the STATIC mean; unit-norm is the
/// rule's cosine space. No allocation beyond the key rows.
fn build_keys(cell: &FrozenCell<'_>, n: usize) -> Vec<CacheKey> {
    let mut keys = Vec::with_capacity(n);
    for pos in 0..n {
        let raw = cell.state_at(pos);
        let mut unit = vec![0.0f32; cell.d];
        for i in 0..cell.d {
            unit[i] = raw[i] - cell.mean[i];
        }
        let norm = f64::from(unit.iter().map(|&x| x * x).sum::<f32>().max(1.0e-12)).sqrt() as f32;
        for x in &mut unit {
            *x /= norm;
        }
        keys.push(CacheKey {
            unit,
            raw_off: pos * cell.d,
            value: cell.tokens[pos + 1],
            pos,
        });
    }
    keys
}

/// Sequential-ascending dot (Issue-940: no platform-lane SIMD fold on the
/// score/mix reductions).
fn dot_f32(a: &[f32], b: &[f32]) -> f64 {
    let mut s = 0.0f64;
    for i in 0..a.len() {
        s += f64::from(a[i]) * f64::from(b[i]);
    }
    s
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Log-sum-exp over a logit row (f64, ascending — the Issue-940 fold).
fn logsumexp(logits: &[f32]) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for &l in logits {
        let l = f64::from(l);
        if l > m {
            m = l;
        }
    }
    if !m.is_finite() {
        return m;
    }
    let mut s = 0.0f64;
    for &l in logits {
        s += (f64::from(l) - m).exp();
    }
    m + s.ln()
}

/// The rule's mix: `mix[v] += α · Σ_j gate_j · 1[v_j = v]` — ascending-j
/// sequential fold; gate = σ((cos − θ)·s). Returns (gate census, top-entry
/// distance, gated-hit mass): gated = the entry count with gate > 0 (0 =
/// the NUL abstain), top_dist = the top-gated entry's distance back (None
/// = nothing gated), hit_mass = the gated mass on the true next token
/// (the F4 input).
#[allow(clippy::too_many_arguments)]
fn rule_mix(
    cell: &FrozenCell<'_>,
    keys: &[CacheKey],
    c: RuleConst,
    query_pos: usize,
    true_next: usize,
    mix: &mut [f64],
) -> (usize, Option<usize>, f64) {
    for v in mix.iter_mut() {
        *v = 0.0;
    }
    let raw_q = cell.state_at(query_pos);
    let mut q_unit = vec![0.0f32; cell.d];
    for i in 0..cell.d {
        q_unit[i] = raw_q[i] - cell.mean[i];
    }
    let norm = f64::from(q_unit.iter().map(|&x| x * x).sum::<f32>().max(1.0e-12)).sqrt() as f32;
    for x in &mut q_unit {
        *x /= norm;
    }
    let mut gated = 0usize;
    let mut top_dist: Option<usize> = None;
    let mut top_gate = 0.0f64;
    let mut hit_mass = 0.0f64;
    // Ascending-j sequential fold (Issue-940). The typed threshold is the
    // ABSTAIN condition (the paper's NUL arm): a key is admitted only
    // above θ (no admitted key ⇒ the arm declines and the caller folds
    // the base logits in unchanged — byte-identical); the sigmoid shapes
    // the admitted mass, never the admission itself.
    for k in keys {
        let cos = dot_f32(&q_unit, &k.unit);
        if cos <= c.theta {
            continue;
        }
        let g = sigmoid((cos - c.theta) * c.slope);
        let vi = k.value;
        if vi < mix.len() {
            mix[vi] += g;
        }
        if g > top_gate {
            top_gate = g;
            top_dist = Some(query_pos - k.pos);
        }
        if k.value == true_next {
            hit_mass += g;
        }
        gated += 1;
    }
    for v in mix.iter_mut() {
        *v *= c.alpha;
    }
    (gated, top_dist, hit_mass)
}

/// Base NLL of one eval position (frozen logits row).
fn base_nll(cell: &FrozenCell<'_>, eval_idx: usize) -> f64 {
    let off = eval_idx * cell.vocab;
    let row = &cell.base_logits[off..off + cell.vocab];
    let target = cell.tokens[eval_idx + 1];
    logsumexp(row) - f64::from(row[target])
}

/// The RULE arm's NLL at one eval position; `None` = the NUL abstain
/// (no gated entries — byte-identical incumbent by construction, the
/// caller folds the base NLL in unchanged).
fn rule_nll(
    cell: &FrozenCell<'_>,
    keys: &[CacheKey],
    c: RuleConst,
    eval_idx: usize,
) -> Option<f64> {
    // Causal: the cache at position p holds entries 0..p (never the
    // future — entry j carries tokens[j+1], the answer at p IS j+1's
    // slot when j = p; scanning it would leak).
    let keys = &keys[..keys.len().min(eval_idx)];
    let off = eval_idx * cell.vocab;
    let row = &cell.base_logits[off..off + cell.vocab];
    let mut mix = vec![0.0f64; cell.vocab];
    let (gated, _top_dist, _hit) =
        rule_mix(cell, keys, c, eval_idx, cell.tokens[eval_idx + 1], &mut mix);
    if gated == 0 {
        return None;
    }
    let mut m = f64::NEG_INFINITY;
    for i in 0..cell.vocab {
        let l = f64::from(row[i]) + mix[i];
        if l > m {
            m = l;
        }
    }
    let mut s = 0.0f64;
    for i in 0..cell.vocab {
        s += (f64::from(row[i]) + mix[i] - m).exp();
    }
    let lse = m + s.ln();
    let target = cell.tokens[eval_idx + 1];
    Some(lse - f64::from(row[target]) - mix[target])
}

/// kNN-LM NLL at one eval position (probability-space mix, published form).
fn knn_nll(cell: &FrozenCell<'_>, keys: &[CacheKey], c: MixConst, eval_idx: usize) -> f64 {
    let keys = &keys[..keys.len().min(eval_idx)];
    let off = eval_idx * cell.vocab;
    let row = &cell.base_logits[off..off + cell.vocab];
    let q = cell.state_at(eval_idx);
    // k nearest by L2 over entries — a scan with a sorted bounded best-list
    // (binary insert, O(k) per candidate; deterministic ascending-j order,
    // ties keep the earlier entry — the Issue-940 first-index tie rule).
    let mut best: Vec<(f64, usize)> = Vec::with_capacity(KNN_K);
    for (j, k) in keys.iter().enumerate() {
        let r = &cell.states[k.raw_off..k.raw_off + cell.d];
        let mut d2 = 0.0f64;
        for i in 0..cell.d {
            let diff = f64::from(q[i]) - f64::from(r[i]);
            d2 += diff * diff;
        }
        let slot = best.partition_point(|(e, _)| *e <= d2);
        if slot < KNN_K {
            best.insert(slot, (d2, j));
            best.truncate(KNN_K);
        }
    }
    let mut p_knn = vec![0.0f64; cell.vocab];
    if !best.is_empty() {
        // −d / T over the k nearest (ascending fold); the softmax needs
        // only relative scores.
        let mut selected: Vec<(usize, f64)> = Vec::with_capacity(best.len());
        for &(_, j) in &best {
            let r = &cell.states[keys[j].raw_off..keys[j].raw_off + cell.d];
            let mut d2 = 0.0f64;
            for i in 0..cell.d {
                let diff = f64::from(q[i]) - f64::from(r[i]);
                d2 += diff * diff;
            }
            selected.push((j, -d2 / c.temp));
        }
        let mut m = f64::NEG_INFINITY;
        for &(_, s) in &selected {
            if s > m {
                m = s;
            }
        }
        let mut z = 0.0f64;
        for (j, s) in &selected {
            let e = (s - m).exp();
            z += e;
            p_knn[keys[*j].value] += e;
        }
        for v in p_knn.iter_mut() {
            *v /= z;
        }
    }
    // p = λ·p_knn + (1−λ)·p_base — the NLL is the TARGET's mixed
    // probability (the published form), not the mixed partition.
    let lse_base = logsumexp(row);
    let target = cell.tokens[eval_idx + 1];
    let p_base_t = (f64::from(row[target]) - lse_base).exp();
    -(c.lambda * p_knn[target] + (1.0 - c.lambda) * p_base_t).ln()
}

/// Continuous-cache NLL (Grave 2017): p = λ·p_cc + (1−λ)·p_base with
/// p_cc ∝ Σ_j exp(sim_j/T)·1[v_j] over ALL entries (sim = scaled dot on
/// RAW states).
fn cont_cache_nll(cell: &FrozenCell<'_>, keys: &[CacheKey], c: MixConst, eval_idx: usize) -> f64 {
    let keys = &keys[..keys.len().min(eval_idx)];
    let off = eval_idx * cell.vocab;
    let row = &cell.base_logits[off..off + cell.vocab];
    let q = cell.state_at(eval_idx);
    let scale = 1.0 / (cell.d as f64).sqrt();
    let mut p_cc = vec![0.0f64; cell.vocab];
    let mut m = f64::NEG_INFINITY;
    let mut scores: Vec<f64> = Vec::with_capacity(keys.len());
    for k in keys {
        let r = &cell.states[k.raw_off..k.raw_off + cell.d];
        let mut s = 0.0f64;
        for i in 0..cell.d {
            s += f64::from(q[i]) * f64::from(r[i]);
        }
        let s = s * scale / c.temp;
        scores.push(s);
        if s > m {
            m = s;
        }
    }
    let mut z = 0.0f64;
    for (j, s) in scores.iter().enumerate() {
        let e = (s - m).exp();
        z += e;
        p_cc[keys[j].value] += e;
    }
    for v in p_cc.iter_mut() {
        *v /= z;
    }
    let lse_base = logsumexp(row);
    let target = cell.tokens[eval_idx + 1];
    let p_base_t = (f64::from(row[target]) - lse_base).exp();
    -(c.lambda * p_cc[target] + (1.0 - c.lambda) * p_base_t).ln()
}

/// Windowed dynamic-evaluation NLL: one lazy unembedding gradient step over
/// the last W read positions (states frozen — the disclosed narrowing).
fn dyn_eval_nll(cell: &FrozenCell<'_>, c: DynConst, eval_idx: usize) -> f64 {
    let off = eval_idx * cell.vocab;
    let row = &cell.base_logits[off..off + cell.vocab];
    let x = cell.state_at(eval_idx);
    // ΔW·x over the window: [v] = lr · Σ_s (1[y_s=v] − p_s[v]) · (ĥ_s·x̂_t).
    // The states enter UNIT-NORMALIZED (ĥ, x̂): raw RMSNorm'd rows carry
    // norm ≈ √d, and unnormalized dots explode the logit delta (the first
    // real read measured −167 nats from scale alone — an instrumentation
    // defect, fixed before any floor verdict; disclosed on the lane).
    // p_s needs s's full softmax — recomputed from s's own frozen logits
    // row (s < eval_idx, its base row is in the frozen buffer).
    let mut x_norm = 0.0f64;
    for &xi in x.iter() {
        x_norm += f64::from(xi) * f64::from(xi);
    }
    let x_norm = x_norm.sqrt().max(1.0e-12);
    let w_start = eval_idx.saturating_sub(DYN_WINDOW);
    let mut delta = vec![0.0f64; cell.vocab];
    for s in w_start..eval_idx {
        let hs = cell.state_at(s);
        let mut h_norm = 0.0f64;
        for &hi in hs.iter() {
            h_norm += f64::from(hi) * f64::from(hi);
        }
        let h_norm = h_norm.sqrt().max(1.0e-12);
        let mut hsx = 0.0f64;
        for i in 0..cell.d {
            hsx += (f64::from(hs[i]) / h_norm) * (f64::from(x[i]) / x_norm);
        }
        if hsx.abs() < 1.0e-12 {
            continue;
        }
        let soff = s * cell.vocab;
        let srow = &cell.base_logits[soff..soff + cell.vocab];
        let slse = logsumexp(srow);
        let ys = cell.tokens[s + 1];
        // Fold ascending over v (Issue-940); p_s[v] = exp(row[v] − slse).
        for v in 0..cell.vocab {
            let p_sv = (f64::from(srow[v]) - slse).exp();
            let onehot = if v == ys { 1.0 } else { 0.0 };
            delta[v] += c.lr * (onehot - p_sv) * hsx;
        }
    }
    // NLL under base_logits + delta at the eval row.
    let mut m = f64::NEG_INFINITY;
    for v in 0..cell.vocab {
        let l = f64::from(row[v]) + delta[v];
        if l > m {
            m = l;
        }
    }
    let mut acc = 0.0f64;
    for v in 0..cell.vocab {
        acc += (f64::from(row[v]) + delta[v] - m).exp();
    }
    let target = cell.tokens[eval_idx + 1];
    (m + acc.ln()) - (f64::from(row[target]) + delta[target])
}

/// Mean ΔNLL (base − arm) over a position list; positive = the arm helps.
/// Sequential ascending fold (Issue-940).
fn mean_gain(cell: &FrozenCell<'_>, positions: &[usize], nll_of: impl Fn(usize) -> f64) -> f64 {
    if positions.is_empty() {
        return 0.0;
    }
    let mut acc = 0.0f64;
    for &p in positions {
        acc += base_nll(cell, p) - nll_of(p);
    }
    acc / positions.len() as f64
}

/// The F2/F3 control transforms, built once from one seeded SplitMix64.
pub enum Control {
    /// Values permuted among keys (F2).
    ShuffledValues { perm: Vec<usize> },
    /// Keys replaced by seeded random vectors at the real keys' mean norm
    /// (F3).
    RandomKeys { rows: Vec<Vec<f32>> },
}

pub fn shuffled_values(keys: &[CacheKey], seed: u64) -> Control {
    let mut rng = SplitMix64(seed);
    let n = keys.len();
    // Fisher–Yates, descending (deterministic, standard form).
    let mut perm: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        perm.swap(i, j);
    }
    Control::ShuffledValues { perm }
}

/// Mean gain of the RULE arm over `positions` under a control transform.
/// F2 applies the value permutation at read time (keys untouched); F3
/// swaps the key rows wholesale.
pub fn rule_gain_under_control(
    cell: &FrozenCell<'_>,
    keys: &[CacheKey],
    control: &Control,
    c: RuleConst,
    positions: &[usize],
) -> f64 {
    let deltas = rule_control_deltas(cell, keys, control, c, positions);
    if deltas.is_empty() {
        return 0.0;
    }
    deltas.iter().sum::<f64>() / deltas.len() as f64
}

/// Per-position paired deltas (base − controlled-rule) for one control —
/// the mean is `rule_gain_under_control`; the P-EVICT cell bootstraps the
/// CI over these (the frozen "CI covering 0" bar, which T1 read only as
/// point estimates).
#[allow(clippy::needless_pass_by_value)]
fn rule_control_deltas(
    cell: &FrozenCell<'_>,
    keys: &[CacheKey],
    control: &Control,
    c: RuleConst,
    positions: &[usize],
) -> Vec<f64> {
    match control {
        Control::ShuffledValues { perm } => {
            // Apply the permutation to a shadow copy of the values.
            let shadow: Vec<CacheKey> = keys
                .iter()
                .enumerate()
                .map(|(i, k)| CacheKey {
                    unit: k.unit.clone(),
                    raw_off: k.raw_off,
                    value: keys[perm[i]].value,
                    pos: k.pos,
                })
                .collect();
            deltas_mean(cell, positions, |p| {
                rule_nll(cell, &shadow, c, p).unwrap_or_else(|| base_nll(cell, p))
            })
        }
        Control::RandomKeys { rows } => {
            let shadow: Vec<CacheKey> = keys
                .iter()
                .enumerate()
                .map(|(i, k)| CacheKey {
                    unit: rows[i].clone(),
                    raw_off: k.raw_off,
                    value: k.value,
                    pos: k.pos,
                })
                .collect();
            // The rule arm reads only `unit` (never the raw rows), so the
            // random-key shadow is honest as built — raw_off stays a real
            // state index but is never dereferenced by this scorer.
            deltas_mean(cell, positions, |p| {
                rule_nll(cell, &shadow, c, p).unwrap_or_else(|| base_nll(cell, p))
            })
        }
    }
}

/// Per-position paired deltas (base − arm) over a position list, aligned
/// with the list (empty list → empty vec). Sequential ascending fold per
/// delta (Issue-940); the caller's mean/CI folds stay sequential too.
fn deltas_mean(cell: &FrozenCell<'_>, positions: &[usize], nll_of: impl Fn(usize) -> f64) -> Vec<f64> {
    positions
        .iter()
        .map(|&p| base_nll(cell, p) - nll_of(p))
        .collect()
}

/// The frozen-read CAL fit: grid-argmax per arm over the cal subsample.
/// Returns the frozen constants. (The bin drives this once, before the
/// test read.)
pub fn fit_cal(cell: &FrozenCell<'_>) -> (RuleConst, MixConst, MixConst, DynConst) {
    let cal: Vec<usize> = (0..CAL_POSITIONS.min(cell.eval_len()))
        .step_by(CAL_STRIDE)
        .collect();
    let keys = build_keys(cell, cell.eval_len().min(CAL_POSITIONS + 1));
    // RULE grid.
    let mut best_rule = RuleConst {
        theta: 0.0,
        slope: 8.0,
        alpha: 1.0,
    };
    let mut best_rule_gain = f64::NEG_INFINITY;
    for &theta in &RULE_GRID_THETA {
        for &slope in &RULE_GRID_SLOPE {
            for &alpha in &RULE_GRID_ALPHA {
                let c = RuleConst {
                    theta,
                    slope,
                    alpha,
                };
                let g = mean_gain(cell, &cal, |p| {
                    rule_nll(cell, &keys, c, p).unwrap_or_else(|| base_nll(cell, p))
                });
                if g > best_rule_gain {
                    best_rule_gain = g;
                    best_rule = c;
                }
            }
        }
    }
    // kNN grid.
    let mut best_knn = MixConst {
        lambda: 0.2,
        temp: 1.0,
    };
    let mut best_knn_gain = f64::NEG_INFINITY;
    for &lambda in &MIX_GRID_LAMBDA {
        for &temp in &MIX_GRID_TEMP {
            let c = MixConst { lambda, temp };
            let g = mean_gain(cell, &cal, |p| knn_nll(cell, &keys, c, p));
            if g > best_knn_gain {
                best_knn_gain = g;
                best_knn = c;
            }
        }
    }
    // Continuous-cache grid (same grid, different scorer).
    let mut best_cc = best_knn;
    let mut best_cc_gain = f64::NEG_INFINITY;
    for &lambda in &MIX_GRID_LAMBDA {
        for &temp in &MIX_GRID_TEMP {
            let c = MixConst { lambda, temp };
            let g = mean_gain(cell, &cal, |p| cont_cache_nll(cell, &keys, c, p));
            if g > best_cc_gain {
                best_cc_gain = g;
                best_cc = c;
            }
        }
    }
    // Dynamic-eval grid.
    let mut best_dyn = DynConst { lr: 3.0e-2 };
    let mut best_dyn_gain = f64::NEG_INFINITY;
    for &lr in &DYN_GRID_LR {
        let c = DynConst { lr };
        let g = mean_gain(cell, &cal, |p| dyn_eval_nll(cell, c, p));
        if g > best_dyn_gain {
            best_dyn_gain = g;
            best_dyn = c;
        }
    }
    (best_rule, best_knn, best_cc, best_dyn)
}

/// The report row for one arm over the test slice.
pub struct ArmRead {
    pub arm: Arm,
    /// Mean ΔNLL (base − arm) over the test slice. Positive = helps.
    pub gain: f64,
    /// Position count scored.
    pub n: usize,
    /// F1 near/beyond-horizon split (RULE only; NaN elsewhere).
    pub gain_near: f64,
    pub gain_beyond: f64,
    /// The F1 split sample counts (RULE only; 0 elsewhere).
    pub n_near: usize,
    pub n_beyond: usize,
    /// F4 gated-hit mass mean (RULE only; NaN elsewhere).
    pub echo_hit_mass: f64,
}

/// A deterministic percentile bootstrap CI over the per-position paired
/// deltas (the verdict condition: a mean without its CI is not a
/// measurement — +0.0004 over n=2047 must carry its interval). Seeded
/// SplitMix64 resampling, `boot` resamples of the same size, ascending
/// percentile fold; returns (lo, hi) of the 95% percentile interval.
pub fn bootstrap_ci(deltas: &[f64], seed: u64, boot: usize) -> (f64, f64) {
    if deltas.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let mut rng = SplitMix64(seed);
    let n = deltas.len();
    let mut means = vec![0.0f64; boot];
    for m in means.iter_mut() {
        let mut acc = 0.0f64;
        for _ in 0..n {
            acc += deltas[(rng.next_u64() % n as u64) as usize];
        }
        *m = acc / n as f64;
    }
    means.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let lo = means[(0.025 * (boot - 1) as f64) as usize];
    let hi = means[(0.975 * (boot - 1) as f64) as usize];
    (lo, hi)
}

/// The ONE frozen test read (cal_end..eval_len) — the T1-class posture.
/// Delegates to [`test_read_full`] with the composition and direct-read
/// arms absent and the T1 recency F1 split; the returned tuple is the
/// T1 record's shape, byte-identical.
#[allow(clippy::too_many_arguments)]
pub fn test_read(
    cell: &FrozenCell<'_>,
    rule: RuleConst,
    knn: MixConst,
    cc: MixConst,
    dyn_c: DynConst,
) -> (Vec<ArmRead>, f64, f64, (f64, f64)) {
    let out = test_read_full(ReadInputs {
        cell,
        rule,
        knn,
        cc,
        dyn_c,
        lambda_comp: f64::NAN,
        direct_read_nll: None,
        residency: None,
    });
    (out.reads, out.f2_gain, out.f3_gain, out.rule_ci)
}

/// The `UNCACHE1` canonical payload (fixed-precision text rows) + BLAKE3.
#[allow(clippy::too_many_arguments)]
pub fn artifact(
    cell_id: &str,
    reads: &[ArmRead],
    f2_gain: f64,
    f3_gain: f64,
    rule_ci: (f64, f64),
) -> (String, String) {
    let mut s = String::from("UNCACHE1\n");
    s.push_str(&format!("cell {cell_id}\n"));
    for r in reads {
        s.push_str(&format!(
            "arm {} gain {:.6} n {} near {:.6} ({}) beyond {:.6} ({}) echo_hit {:.6}\n",
            r.arm.name(),
            r.gain,
            r.n,
            r.gain_near,
            r.n_near,
            r.gain_beyond,
            r.n_beyond,
            r.echo_hit_mass
        ));
    }
    s.push_str(&format!("rule_ci95 [{:.6}, {:.6}]\n", rule_ci.0, rule_ci.1));
    s.push_str(&format!("f2_shuffled_gain {f2_gain:.6}\n"));
    s.push_str(&format!("f3_randomkey_gain {f3_gain:.6}\n"));
    let mut h = Hasher::new();
    h.update(s.as_bytes());
    let digest = h.finalize().to_hex().to_string();
    (s, digest)
}

/// A synthetic cell with a PLANTED repeat structure: positions 0..n/2
/// carry random tokens; positions n/2..n repeat the FIRST half's token
/// pattern with distinct states that match the first half's state
/// pattern. The rule must gain on the repeated half (the value binding
/// is real), the shuffled-value control must kill the gain.
fn synthetic_cell(n: usize, d: usize, vocab: usize) -> (Vec<f32>, Vec<usize>, Vec<f32>, Vec<f32>) {
    assert!(
        d >= vocab,
        "anchors are one-hot-ish: d must carry the vocab axis"
    );
    let mut rng = SplitMix64(0x5EED);
    // A bounded seeded gaussian-ish draw (sum of 3 uniforms − 1.5).
    let g = |rng: &mut SplitMix64| -> f32 {
        let s: f64 = (0..3)
            .map(|_| (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64)
            .sum();
        (s - 1.5) as f32
    };
    // Orthogonal anchors: e_v on dim v + small seeded noise — centered
    // cosine separates tokens (same ≈ 1, different ≈ noise level), which
    // is the shape the sigmoid gate must discriminate.
    let anchors: Vec<Vec<f32>> = (0..vocab)
        .map(|v| {
            let mut a = vec![0.0f32; d];
            a[v] = 1.0;
            for x in &mut a {
                *x += 0.05 * g(&mut rng);
            }
            a
        })
        .collect();
    let mut states = vec![0.0f32; n * d];
    let mut tokens = vec![0usize; n];
    // Deterministic bigram source: tok_{p+1} = (3·tok_p + 1) mod vocab
    // (3 coprime to 8 — a bijection). Same state ⇒ same next token, so
    // EVERY same-state cache key carries the CORRECT value — the minimal
    // honest shape of the cache's premise (repeated context binds the
    // same continuation). A source with free next-tokens would dilute the
    // mix with wrong values — that fixture shape is the ANTI-regime.
    let mut tok = (rng.next_u64() % vocab as u64) as usize;
    for p in 0..n {
        tokens[p] = tok;
        for i in 0..d {
            states[p * d + i] = anchors[tok][i] + 0.02 * g(&mut rng);
        }
        tok = (3 * tok + 1) % vocab;
    }
    // Second half REPEATS the first half's (state, token) pairs — the
    // cache's value proposition (same states recur with the same
    // next-token binding; the base logits below stay noisy).
    for p in n / 2..n {
        let src = p - n / 2;
        tokens[p] = tokens[src];
        for i in 0..d {
            states[p * d + i] = states[src * d + i];
        }
    }
    // Static mean.
    let mut mean = vec![0.0f32; d];
    for p in 0..n {
        for i in 0..d {
            mean[i] += states[p * d + i];
        }
    }
    for m in &mut mean {
        *m /= n as f32;
    }
    // Base logits: −0.5·‖s − a_v‖² + moderate seeded noise — the right
    // token scores best but IMPERFECTLY (anchor separation ≈ 1 and noise
    // σ ≈ 0.35 compete; the noise is what the cache corrects away on
    // repeats — without it the base is already perfect and no arm could
    // gain).
    let eval = n - 1;
    let mut logits = vec![0.0f32; eval * vocab];
    for p in 0..eval {
        let s = &states[p * d..(p + 1) * d];
        for (v, a) in anchors.iter().enumerate() {
            let mut d2 = 0.0f32;
            for i in 0..d {
                let diff = s[i] - a[i];
                d2 += diff * diff;
            }
            logits[p * vocab + v] = -0.5 * d2 + 0.35 * g(&mut rng);
        }
    }
    (states, tokens, mean, logits)
}

fn rule_gains_gate() {
    let (states, tokens, mean, logits) = synthetic_cell(64, 8, 8);
    let cell = FrozenCell {
        states: &states,
        tokens: &tokens,
        mean: &mean,
        d: 8,
        base_logits: &logits,
        vocab: 8,
    };
    let c = RuleConst {
        theta: 0.5,
        slope: 16.0,
        alpha: 4.0,
    };
    let keys = build_keys(&cell, cell.eval_len());
    // Test positions (the repeated half) must gain vs base.
    let test: Vec<usize> = (32..cell.eval_len()).collect();
    let g = mean_gain(&cell, &test, |p| {
        rule_nll(&cell, &keys, c, p).unwrap_or_else(|| base_nll(&cell, p))
    });
    assert!(g > 0.1, "the rule must gain on planted repeats, got {g}");
}

fn f2_shuffled_values_kills_the_gain() {
    let (states, tokens, mean, logits) = synthetic_cell(64, 8, 8);
    let cell = FrozenCell {
        states: &states,
        tokens: &tokens,
        mean: &mean,
        d: 8,
        base_logits: &logits,
        vocab: 8,
    };
    let c = RuleConst {
        theta: 0.5,
        slope: 16.0,
        alpha: 4.0,
    };
    let keys = build_keys(&cell, cell.eval_len());
    let test: Vec<usize> = (32..cell.eval_len()).collect();
    let mut rng = SplitMix64(7);
    let f2 = shuffled_values(&keys, rng.next_u64());
    let g2 = rule_gain_under_control(&cell, &keys, &f2, c, &test);
    let g1 = mean_gain(&cell, &test, |p| {
        rule_nll(&cell, &keys, c, p).unwrap_or_else(|| base_nll(&cell, p))
    });
    assert!(
        g2 < g1 * 0.25,
        "shuffled values must collapse the gain (real {g1}, shuffled {g2})"
    );
}

fn f3_random_keys_show_no_gain() {
    let (states, tokens, mean, logits) = synthetic_cell(64, 8, 8);
    let cell = FrozenCell {
        states: &states,
        tokens: &tokens,
        mean: &mean,
        d: 8,
        base_logits: &logits,
        vocab: 8,
    };
    let c = RuleConst {
        theta: 0.5,
        slope: 16.0,
        alpha: 4.0,
    };
    let keys = build_keys(&cell, cell.eval_len());
    let test: Vec<usize> = (32..cell.eval_len()).collect();
    let mut rng = SplitMix64(11);
    let mut rows = Vec::with_capacity(keys.len());
    for _ in 0..keys.len() {
        let mut r = vec![0.0f32; 8];
        let mut n2 = 0.0f64;
        for x in &mut r {
            let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
            *x = u as f32;
            n2 += f64::from(*x) * f64::from(*x);
        }
        let nrm = n2.sqrt().max(1e-12);
        for x in &mut r {
            *x /= nrm as f32;
        }
        rows.push(r);
    }
    let ctrl = Control::RandomKeys { rows };
    let g3 = rule_gain_under_control(&cell, &keys, &ctrl, c, &test);
    assert!(g3 <= 0.05, "random keys must show no gain, got {g3}");
}

fn nul_abstain_is_byte_identical_base() {
    // A threshold ABOVE every achievable cosine ⇒ gated == 0 ⇒ the arm
    // returns None and the caller folds base in unchanged.
    let (states, tokens, mean, logits) = synthetic_cell(32, 8, 8);
    let cell = FrozenCell {
        states: &states,
        tokens: &tokens,
        mean: &mean,
        d: 8,
        base_logits: &logits,
        vocab: 8,
    };
    let keys = build_keys(&cell, cell.eval_len());
    let c = RuleConst {
        theta: 10.0,
        slope: 1.0,
        alpha: 1.0,
    };
    for p in 0..cell.eval_len() {
        assert!(rule_nll(&cell, &keys, c, p).is_none(), "pos {p} gated");
    }
}

fn artifact_round_trips_digest_stable() {
    let reads = vec![ArmRead {
        arm: Arm::Rule,
        gain: 0.123456,
        n: 100,
        gain_near: 0.1,
        gain_beyond: 0.2,
        n_near: 40,
        n_beyond: 12,
        echo_hit_mass: 0.5,
    }];
    let (a1, d1) = artifact("t", &reads, 0.001, 0.002, (-0.001, 0.003));
    let (a2, d2) = artifact("t", &reads, 0.001, 0.002, (-0.001, 0.003));
    assert_eq!(a1, a2);
    assert_eq!(d1, d2);
    assert!(a1.starts_with("UNCACHE1\n"));
}

// ---------------------------------------------------------------------------
// Issue 1320 T2 — the P-EVICT cell's readout (pre-registered 030c3f25;
// delegated verdict round 2 REVISE applied). Additive: the T1-class
// `test_read` delegates here with the composition/direct-read arms absent
// and stays byte-identical.
// ---------------------------------------------------------------------------

/// The direct-read arm's per-position NLLs + the residency ledger come from
/// the cell's own decode walks (the bin); the scorer consumes them frozen.
#[derive(Clone, Copy)]
pub struct ReadInputs<'a> {
    pub cell: &'a FrozenCell<'a>,
    pub rule: RuleConst,
    pub knn: MixConst,
    pub cc: MixConst,
    pub dyn_c: DynConst,
    /// The composition's retrieval weight (fit by `fit_lambda_comp` on the
    /// cal slice over the rule-mixed distribution; the kNN temp is the
    /// fitted kNN's — never re-fitted).
    pub lambda_comp: f64,
    /// Per-eval-position NLL of the direct-read walk (the same stream at
    /// budget N/2 — the paper's "last 32k of 64k" analog). `None` = the
    /// arm is absent (the T1 posture).
    pub direct_read_nll: Option<&'a [f64]>,
    /// Residency ledger for the beyond-resident-set F1 split. `None` = the
    /// T1 recency split at `RECENCY_HORIZON`.
    pub residency: Option<&'a ResidencyLedger>,
}

/// The full read's outputs — every reported gain carries its paired
/// bootstrap CI (the CI discipline); the ordering chain carries the two
/// pairwise step CIs the demote clause adjudicates.
pub struct CensusRead {
    pub reads: Vec<ArmRead>,
    pub f2_gain: f64,
    pub f2_ci: (f64, f64),
    pub f3_gain: f64,
    pub f3_ci: (f64, f64),
    pub rule_ci: (f64, f64),
    pub comp_ci: (f64, f64),
    /// direct-read vs base (mean ΔNLL gain, + its CI). NaN when absent.
    pub directread_gain: f64,
    pub directread_ci: (f64, f64),
    /// Step A: CI on mean(nll_comp − nll_directread) — negative = comp
    /// better (the chain's direction). NaN when either arm is absent.
    pub order_comp_lt_directread: (f64, f64),
    /// Step B: CI on mean(nll_directread − nll_rule) — negative =
    /// direct-read better (the paper's 1.164 < 1.243).
    pub order_directread_lt_rule: (f64, f64),
}

/// The EXACT per-layer residency timeline for the P-EVICT cell (the
/// registration's "outside the resident set at that step" F1 split).
/// The bin snapshots every attention layer's resident-position set at
/// each eviction event (`LayerEvict::resident_positions` — read-only); a
/// query reads the last entry at or before step `p − 1` — the KV present
/// DURING step `p`'s attention is the post-`p−1` state, because the
/// step's own admission + eviction happen after its attention. Before
/// the first event the resident set is every position written so far
/// (nothing evicted yet).
///
/// Why a timeline and not a model: the registration originally sketched a
/// suffix-contiguity model ("max_recent evicts the oldest"), and the
/// cell's own spot check REFUTED it at pos 1024 — the λ=0 differential's
/// victim order is ascending SPECIFICITY (attention mass), not age; the
/// "max_recent" name covers the score correction, not the victim
/// selection. The refuted model never minted a read (the spot check
/// refused, exit non-zero); this timeline is the repaired instrumentation
/// (the T1 cell1 precedent: fixed before any floor verdict, disclosed on
/// the lane).
pub struct ResidencyLedger {
    /// `(step, per-attn-layer resident sets)` — ascending steps; each
    /// entry records the post-step state (post-admission, post-eviction)
    /// of EVERY attention layer at that step. Recorded only at steps where
    /// an eviction event fired on any layer.
    pub events: Vec<(usize, Vec<Vec<u64>>)>,
    pub n_sink: usize,
}

impl ResidencyLedger {
    /// Was `q` inside the resident KV during step `p`'s attention, in EVERY
    /// attention layer? (The strictest reading: a layer that already lost
    /// `q` means the model's own attention could not reach it there.)
    pub fn resident_at(&self, q: usize, p: usize) -> bool {
        // The during-p set per layer = the post-state of step p − 1.
        let bound = p.saturating_sub(1);
        let idx = self
            .events
            .partition_point(|(s, _)| *s <= bound);
        if idx == 0 {
            // No eviction event at or before p − 1: every position written
            // so far is resident (sinks are a subset).
            return true;
        }
        let (_, per_layer) = &self.events[idx - 1];
        per_layer
            .iter()
            .all(|set| set.binary_search(&(q as u64)).is_ok())
    }

    /// OUTSIDE the resident set at step `p` in EVERY attention layer.
    pub fn beyond_resident_set(&self, q: usize, p: usize) -> bool {
        !self.resident_at(q, p)
    }
}

/// The kNN retrieval's target probability at one eval position — the
/// mixed-form's p_knn component, factored so the composition reuses it
/// (the same top-k scan, the same arithmetic `knn_nll` folds).
fn knn_target_prob(cell: &FrozenCell<'_>, keys: &[CacheKey], c: MixConst, eval_idx: usize) -> f64 {
    let keys = &keys[..keys.len().min(eval_idx)];
    let q = cell.state_at(eval_idx);
    let mut best: Vec<(f64, usize)> = Vec::with_capacity(KNN_K);
    for (j, k) in keys.iter().enumerate() {
        let r = &cell.states[k.raw_off..k.raw_off + cell.d];
        let mut d2 = 0.0f64;
        for i in 0..cell.d {
            let diff = f64::from(q[i]) - f64::from(r[i]);
            d2 += diff * diff;
        }
        let slot = best.partition_point(|(e, _)| *e <= d2);
        if slot < KNN_K {
            best.insert(slot, (d2, j));
            best.truncate(KNN_K);
        }
    }
    if best.is_empty() {
        return 0.0;
    }
    let mut selected: Vec<(usize, f64)> = Vec::with_capacity(best.len());
    for &(_, j) in &best {
        let r = &cell.states[keys[j].raw_off..keys[j].raw_off + cell.d];
        let mut d2 = 0.0f64;
        for i in 0..cell.d {
            let diff = f64::from(q[i]) - f64::from(r[i]);
            d2 += diff * diff;
        }
        selected.push((j, -d2 / c.temp));
    }
    let mut m = f64::NEG_INFINITY;
    for &(_, s) in &selected {
        if s > m {
            m = s;
        }
    }
    let target = cell.tokens[eval_idx + 1];
    let mut num = 0.0f64;
    let mut z = 0.0f64;
    for (j, s) in &selected {
        let e = (s - m).exp();
        z += e;
        if keys[*j].value == target {
            num += e;
        }
    }
    if z <= 0.0 {
        0.0
    } else {
        num / z
    }
}

/// The composition's target probability at one eval position, from the
/// rule pass's OWN mix (no second key scan): p_comp = λ_comp·p_knn +
/// (1−λ_comp)·p_rule; with the NUL abstain (gated == 0) p_rule is the
/// base probability, so the composition reduces EXACTLY to the kNN floor
/// at that position. `p_rule_t = e_t / s` rides the mixed softmax the
/// rule loop already folded (m, s) — the fold order stays Issue-940
/// sequential ascending.
#[allow(clippy::too_many_arguments)]
fn comp_target_prob(
    cell: &FrozenCell<'_>,
    keys: &[CacheKey],
    knn_c: MixConst,
    lambda_comp: f64,
    eval_idx: usize,
    gated: usize,
    mix: &[f64],
    mixed_m: f64,
    mixed_s: f64,
) -> f64 {
    let p_knn = knn_target_prob(cell, keys, knn_c, eval_idx);
    let target = cell.tokens[eval_idx + 1];
    let p_rule = if gated == 0 {
        let off = eval_idx * cell.vocab;
        let row = &cell.base_logits[off..off + cell.vocab];
        let lse = logsumexp(row);
        (f64::from(row[target]) - lse).exp()
    } else {
        let off = eval_idx * cell.vocab;
        let row = &cell.base_logits[off..off + cell.vocab];
        let e_t = (f64::from(row[target]) + mix[target] - mixed_m).exp();
        if mixed_s <= 0.0 {
            0.0
        } else {
            e_t / mixed_s
        }
    };
    lambda_comp * p_knn + (1.0 - lambda_comp) * p_rule
}

/// λ_comp fit: grid-argmax over the FROZEN `MIX_GRID_LAMBDA` on the cal
/// subsample, over the rule-mixed distribution (verdict round 2: T1's
/// kNN λ was fitted against the bare base and its floor LOST — borrowing
/// it would handicap the composition by construction; the temp is the
/// fitted kNN's, frozen). Returns the chosen λ.
pub fn fit_lambda_comp(
    cell: &FrozenCell<'_>,
    rc: RuleConst,
    knn_c: MixConst,
) -> f64 {
    let cal: Vec<usize> = (0..CAL_POSITIONS.min(cell.eval_len()))
        .step_by(CAL_STRIDE)
        .collect();
    let keys = build_keys(cell, cell.eval_len().min(CAL_POSITIONS + 1));
    let mut best = MIX_GRID_LAMBDA[0];
    let mut best_gain = f64::NEG_INFINITY;
    for &lam in &MIX_GRID_LAMBDA {
        let g = mean_gain(cell, &cal, |p| {
            comp_nll(cell, &keys, rc, knn_c, lam, p)
        });
        if g > best_gain {
            best_gain = g;
            best = lam;
        }
    }
    best
}

/// The composition arm's NLL at one eval position (standalone scorer —
/// the test read uses `comp_target_prob` off the rule pass's own mix;
/// this twin exists for the λ fit and the fixture gate).
fn comp_nll(
    cell: &FrozenCell<'_>,
    keys: &[CacheKey],
    rc: RuleConst,
    knn_c: MixConst,
    lambda_comp: f64,
    eval_idx: usize,
) -> f64 {
    let causal = &keys[..keys.len().min(eval_idx)];
    let mut mix = vec![0.0f64; cell.vocab];
    let (gated, _top, _hit) =
        rule_mix(cell, causal, rc, eval_idx, cell.tokens[eval_idx + 1], &mut mix);
    let off = eval_idx * cell.vocab;
    let row = &cell.base_logits[off..off + cell.vocab];
    let (m, s) = if gated == 0 {
        (logsumexp(row), 1.0)
    } else {
        let mut m = f64::NEG_INFINITY;
        for i in 0..cell.vocab {
            let l = f64::from(row[i]) + mix[i];
            if l > m {
                m = l;
            }
        }
        let mut s = 0.0f64;
        for i in 0..cell.vocab {
            s += (f64::from(row[i]) + mix[i] - m).exp();
        }
        (m, s)
    };
    let p = comp_target_prob(cell, causal, knn_c, lambda_comp, eval_idx, gated, &mix, m, s);
    -p.max(1.0e-300).ln()
}

/// A pairwise ordering step's three-state verdict (the frozen
/// adjudication): the diff convention is (chain-stronger − chain-weaker)
/// per position — a NEGATIVE mean means the chain's direction holds. A CI
/// excluding 0 in the wrong direction = MISS (the demote clause fires);
/// a CI covering 0 = UNRESOLVED (recorded — not a pass, not a demote); a
/// correct-direction exclusion = Pass.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OrderStep {
    Pass,
    Unresolved,
    Miss,
}

pub fn adjudicate_step(ci: (f64, f64)) -> OrderStep {
    let (lo, hi) = ci;
    if lo.is_nan() || hi.is_nan() {
        OrderStep::Unresolved
    } else if lo > 0.0 {
        OrderStep::Miss
    } else if hi < 0.0 {
        OrderStep::Pass
    } else {
        OrderStep::Unresolved
    }
}

/// The full P-EVICT read (the registration's ONE frozen test read over
/// cal_end..eval_len). `test_read` delegates with the optional arms
/// absent — its numbers are byte-identical to the pre-T2 read.
pub fn test_read_full(inputs: ReadInputs<'_>) -> CensusRead {
    let cell = inputs.cell;
    let cal_end = CAL_POSITIONS.min(cell.eval_len());
    let test: Vec<usize> = (cal_end..cell.eval_len()).collect();
    let keys = build_keys(cell, cell.eval_len());
    let include_comp = inputs.lambda_comp >= 0.0 && inputs.lambda_comp <= 1.0;
    let mut reads = Vec::with_capacity(Arm::ALL_FULL.len());

    // RULE + F1/F4 (+ the composition off the SAME mix; the per-position
    // vectors feed the CIs and the ordering chain).
    let mut near: Vec<usize> = Vec::new();
    let mut beyond: Vec<usize> = Vec::new();
    let mut echo_sum = 0.0f64;
    let mut echo_n = 0usize;
    let mut rule_acc = 0.0f64;
    let mut rule_deltas: Vec<f64> = Vec::with_capacity(test.len());
    let mut comp_deltas: Vec<f64> = Vec::with_capacity(test.len());
    let mut base_vec: Vec<f64> = Vec::with_capacity(test.len());
    let mut rule_vec: Vec<f64> = Vec::with_capacity(test.len());
    let mut comp_vec: Vec<f64> = Vec::with_capacity(test.len());
    {
        let mut mix = vec![0.0f64; cell.vocab];
        for &p in &test {
            let b = base_nll(cell, p);
            let causal = &keys[..p.min(keys.len())];
            let (gated, top_dist, hit_mass) = rule_mix(
                cell,
                causal,
                inputs.rule,
                p,
                cell.tokens[p + 1],
                &mut mix,
            );
            let row_off = p * cell.vocab;
            let row = &cell.base_logits[row_off..row_off + cell.vocab];
            let target = cell.tokens[p + 1];
            let (m, s, nll_rule) = if gated == 0 {
                let lse = logsumexp(row);
                (lse, 1.0, lse - f64::from(row[target]))
            } else {
                let mut m = f64::NEG_INFINITY;
                for i in 0..cell.vocab {
                    let l = f64::from(row[i]) + mix[i];
                    if l > m {
                        m = l;
                    }
                }
                let mut s = 0.0f64;
                for i in 0..cell.vocab {
                    s += (f64::from(row[i]) + mix[i] - m).exp();
                }
                (m, s, m + s.ln() - f64::from(row[target]) - mix[target])
            };
            base_vec.push(b);
            rule_vec.push(nll_rule);
            rule_deltas.push(b - nll_rule);
            rule_acc += b - nll_rule;
            if gated > 0 {
                echo_sum += hit_mass;
                echo_n += 1;
                if let Some(d) = top_dist {
                    let is_beyond = match inputs.residency {
                        Some(ledger) => ledger.beyond_resident_set(p - d, p),
                        None => d > RECENCY_HORIZON,
                    };
                    if is_beyond {
                        beyond.push(p);
                    } else {
                        near.push(p);
                    }
                }
            }
            if include_comp {
                let p_comp = comp_target_prob(
                    cell,
                    causal,
                    inputs.knn,
                    inputs.lambda_comp,
                    p,
                    gated,
                    &mix,
                    m,
                    s,
                );
                let nll_comp = -p_comp.max(1.0e-300).ln();
                comp_vec.push(nll_comp);
                comp_deltas.push(b - nll_comp);
            }
        }
    }
    // The F1 split gains (recompute per split — positions are disjoint,
    // the folds stay sequential).
    let rule_near_gain = mean_gain(cell, &near, |p| {
        rule_nll(cell, &keys, inputs.rule, p).unwrap_or_else(|| base_nll(cell, p))
    });
    let rule_beyond_gain = mean_gain(cell, &beyond, |p| {
        rule_nll(cell, &keys, inputs.rule, p).unwrap_or_else(|| base_nll(cell, p))
    });
    reads.push(ArmRead {
        arm: Arm::Rule,
        gain: if test.is_empty() {
            0.0
        } else {
            rule_acc / test.len() as f64
        },
        n: test.len(),
        gain_near: rule_near_gain,
        gain_beyond: rule_beyond_gain,
        n_near: near.len(),
        n_beyond: beyond.len(),
        echo_hit_mass: if echo_n > 0 {
            echo_sum / echo_n as f64
        } else {
            f64::NAN
        },
    });

    // Floors (comparison bars — the FLOOR_STRIDE subsample; the rule read
    // the full slice above).
    let floor_pos: Vec<usize> = test.iter().copied().step_by(FLOOR_STRIDE).collect();
    let knn_gain = mean_gain(cell, &floor_pos, |p| knn_nll(cell, &keys, inputs.knn, p));
    reads.push(ArmRead {
        arm: Arm::KnnLm,
        gain: knn_gain,
        n: floor_pos.len(),
        gain_near: f64::NAN,
        gain_beyond: f64::NAN,
        n_near: 0,
        n_beyond: 0,
        echo_hit_mass: f64::NAN,
    });
    let cc_gain = mean_gain(cell, &floor_pos, |p| cont_cache_nll(cell, &keys, inputs.cc, p));
    reads.push(ArmRead {
        arm: Arm::ContCache,
        gain: cc_gain,
        n: floor_pos.len(),
        gain_near: f64::NAN,
        gain_beyond: f64::NAN,
        n_near: 0,
        n_beyond: 0,
        echo_hit_mass: f64::NAN,
    });
    let dyn_gain = mean_gain(cell, &floor_pos, |p| dyn_eval_nll(cell, inputs.dyn_c, p));
    reads.push(ArmRead {
        arm: Arm::DynEval,
        gain: dyn_gain,
        n: floor_pos.len(),
        gain_near: f64::NAN,
        gain_beyond: f64::NAN,
        n_near: 0,
        n_beyond: 0,
        echo_hit_mass: f64::NAN,
    });

    // The composition row (full slice — an arm, not a floor bar).
    let _comp_gain = if include_comp && !comp_deltas.is_empty() {
        let g = comp_deltas.iter().sum::<f64>() / comp_deltas.len() as f64;
        reads.push(ArmRead {
            arm: Arm::RuleRetrieval,
            gain: g,
            n: comp_deltas.len(),
            gain_near: f64::NAN,
            gain_beyond: f64::NAN,
            n_near: 0,
            n_beyond: 0,
            echo_hit_mass: f64::NAN,
        });
        g
    } else {
        f64::NAN
    };

    // F2/F3 controls over the test subsample (every 8th test position —
    // the controls are diagnostics, the full slice is the arms' read),
    // now with their paired-bootstrap CIs (the frozen "CI covering 0").
    let ctrl_pos: Vec<usize> = test.iter().copied().step_by(8).collect();
    let mut rng = SplitMix64(0x1320_2026_1210);
    let f2 = shuffled_values(&keys, rng.next_u64());
    let f2_deltas = rule_control_deltas(cell, &keys, &f2, inputs.rule, &ctrl_pos);
    let f2_gain = if f2_deltas.is_empty() {
        0.0
    } else {
        f2_deltas.iter().sum::<f64>() / f2_deltas.len() as f64
    };
    let f2_ci = bootstrap_ci(&f2_deltas, 0x0013_2000_0000_00C2, 2000);
    let mean_norm = {
        let mut acc = 0.0f64;
        for k in &keys {
            acc += f64::from(dot_f32(&k.unit, &k.unit).sqrt() as f32);
        }
        if keys.is_empty() {
            1.0
        } else {
            (acc / keys.len() as f64).max(1.0e-6)
        }
    };
    let d = cell.d;
    let mut rows = Vec::with_capacity(keys.len());
    {
        let mut rng3 = SplitMix64(rng.next_u64());
        for _ in 0..keys.len() {
            let mut r = vec![0.0f32; d];
            let mut norm2 = 0.0f64;
            for x in r.iter_mut() {
                // Box-ish draw: sum of two uniforms − 1 (bounded, seeded,
                // zero-dep; the control needs A random direction, not a
                // gaussian).
                let u1 = (rng3.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
                let u2 = (rng3.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
                *x = ((u1 + u2) * 0.5) as f32;
                norm2 += f64::from(*x) * f64::from(*x);
            }
            let nrm = norm2.sqrt().max(1.0e-12);
            for x in &mut r {
                *x = ((*x as f64 / nrm) * mean_norm) as f32;
            }
            rows.push(r);
        }
    }
    let f3_control = Control::RandomKeys { rows };
    let f3_deltas = rule_control_deltas(cell, &keys, &f3_control, inputs.rule, &ctrl_pos);
    let f3_gain = if f3_deltas.is_empty() {
        0.0
    } else {
        f3_deltas.iter().sum::<f64>() / f3_deltas.len() as f64
    };
    let f3_ci = bootstrap_ci(&f3_deltas, 0x0013_2000_0000_00C3, 2000);

    // The rule's paired 95% percentile bootstrap CI (the verdict
    // condition: a mean without its interval is not a measurement).
    let rule_ci = bootstrap_ci(&rule_deltas, 0x0013_2000_0000_00C1, 2000);
    let comp_ci = bootstrap_ci(&comp_deltas, 0x0013_2000_0000_00C4, 2000);

    // Direct-read + the ordering chain (absent arms read NaN, never 0).
    let (directread_gain, directread_ci, order_a, order_b) = match inputs.direct_read_nll {
        Some(dr) if dr.len() >= cell.eval_len() => {
            let mut dr_deltas: Vec<f64> = Vec::with_capacity(test.len());
            let mut a_deltas: Vec<f64> = Vec::with_capacity(test.len());
            let mut b_deltas: Vec<f64> = Vec::with_capacity(test.len());
            for (i, &p) in test.iter().enumerate() {
                dr_deltas.push(base_vec[i] - dr[p]);
                if include_comp {
                    a_deltas.push(comp_vec[i] - dr[p]);
                }
                b_deltas.push(dr[p] - rule_vec[i]);
            }
            let g = if dr_deltas.is_empty() {
                f64::NAN
            } else {
                dr_deltas.iter().sum::<f64>() / dr_deltas.len() as f64
            };
            let ci = bootstrap_ci(&dr_deltas, 0x0013_2000_0000_00C5, 2000);
            let a = if include_comp {
                bootstrap_ci(&a_deltas, 0x0013_2000_0000_00C6, 2000)
            } else {
                (f64::NAN, f64::NAN)
            };
            let b = bootstrap_ci(&b_deltas, 0x0013_2000_0000_00C7, 2000);
            (g, ci, a, b)
        }
        _ => (
            f64::NAN,
            (f64::NAN, f64::NAN),
            (f64::NAN, f64::NAN),
            (f64::NAN, f64::NAN),
        ),
    };

    CensusRead {
        reads,
        f2_gain,
        f2_ci,
        f3_gain,
        f3_ci,
        rule_ci,
        comp_ci,
        directread_gain,
        directread_ci,
        order_comp_lt_directread: order_a,
        order_directread_lt_rule: order_b,
    }
}

/// The canonical full-read payload (the UNCACHE1 class, the P-EVICT row
/// set + every CI + the ordering chain).
pub fn artifact_full(cell_id: &str, r: &CensusRead) -> (String, String) {
    let mut s = String::from("UNCACHE1\n");
    s.push_str(&format!("cell {cell_id}\n"));
    for row in &r.reads {
        s.push_str(&format!(
            "arm {} gain {:.6} n {} near {:.6} ({}) beyond {:.6} ({}) echo_hit {:.6}\n",
            row.arm.name(),
            row.gain,
            row.n,
            row.gain_near,
            row.n_near,
            row.gain_beyond,
            row.n_beyond,
            row.echo_hit_mass
        ));
    }
    s.push_str(&format!(
        "direct_read gain {:.6} ci95 [{:.6}, {:.6}]\n",
        r.directread_gain, r.directread_ci.0, r.directread_ci.1
    ));
    s.push_str(&format!("rule_ci95 [{:.6}, {:.6}]\n", r.rule_ci.0, r.rule_ci.1));
    s.push_str(&format!("comp_ci95 [{:.6}, {:.6}]\n", r.comp_ci.0, r.comp_ci.1));
    s.push_str(&format!("f2_shuffled_gain {:.6} ci95 [{:.6}, {:.6}]\n", r.f2_gain, r.f2_ci.0, r.f2_ci.1));
    s.push_str(&format!("f3_randomkey_gain {:.6} ci95 [{:.6}, {:.6}]\n", r.f3_gain, r.f3_ci.0, r.f3_ci.1));
    s.push_str(&format!(
        "order_comp_lt_directread ci95 [{:.6}, {:.6}]\n",
        r.order_comp_lt_directread.0, r.order_comp_lt_directread.1
    ));
    s.push_str(&format!(
        "order_directread_lt_rule ci95 [{:.6}, {:.6}]\n",
        r.order_directread_lt_rule.0, r.order_directread_lt_rule.1
    ));
    let mut h = Hasher::new();
    h.update(s.as_bytes());
    let digest = h.finalize().to_hex().to_string();
    (s, digest)
}

/// The T2 fixture gates: the composition must gain on planted repeats
/// (both components point mass at the true next token), and the ordering
/// machinery must adjudicate the frozen chain (comp < direct-read < rule)
/// in its PASS direction — the direct-read arm enters as its
/// per-position NLL vector, constructed as the comp/rule MIDPOINT so the
/// chain holds by construction wherever the composition beats the rule
/// alone. This exercises the dr input path, the paired CIs and the
/// adjudication convention; the direct-read arm's real semantics are the
/// cell's walks, not a census fixture's.
fn rule_retrieval_and_ordering_gates() {
    // CAL_POSITIONS (2048) must not swallow the eval slice — the fixture
    // carries > 2049 positions so the frozen cal/test split leaves a real
    // test read behind.
    let (mut states, tokens, mean, logits) = synthetic_cell(2304, 8, 8);
    // v3: perturb a seeded ~25% of the second-half states (extra noise on
    // the state row only — the token binding stays the twin's, so the
    // cache value is still CORRECT there). At those positions the typed
    // gate (θ = 0.9) abstains while the kNN retrieval (no threshold)
    // still lands the twin — exactly the composition's value shape: the
    // rule alone folds back to base, rule+retrieval keeps helping.
    {
        let mut rng = SplitMix64(0x1320_2026_1212);
        let d = 8;
        let n = tokens.len();
        for p in n / 2..n {
            if rng.next_u64().is_multiple_of(4) {
                for i in 0..d {
                    let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
                    states[p * d + i] += (0.6 * u) as f32;
                }
            }
        }
    }
    let cell = FrozenCell {
        states: &states,
        tokens: &tokens,
        mean: &mean,
        d: 8,
        base_logits: &logits,
        vocab: 8,
    };
    let rc = RuleConst {
        theta: 0.9,
        slope: 16.0,
        alpha: 1.0,
    };
    let knn_c = MixConst {
        lambda: 0.2,
        temp: 1.0,
    };
    let lambda_comp = 0.5;
    let keys = build_keys(&cell, cell.eval_len());
    let test: Vec<usize> = (CAL_POSITIONS..cell.eval_len()).collect();
    let comp_g = mean_gain(&cell, &test, |p| {
        comp_nll(&cell, &keys, rc, knn_c, lambda_comp, p)
    });
    assert!(
        comp_g > 0.05,
        "the composition must gain on planted repeats, got {comp_g}"
    );
    // Per-position arm NLLs over the test slice (the reads carry means
    // only; the dr construction needs the vectors).
    let mut comp_pp = Vec::with_capacity(test.len());
    let mut rule_pp = Vec::with_capacity(test.len());
    for &p in &test {
        comp_pp.push(comp_nll(&cell, &keys, rc, knn_c, lambda_comp, p));
        rule_pp.push(rule_nll(&cell, &keys, rc, p).unwrap_or_else(|| base_nll(&cell, p)));
    }
    // The direct-read vector: strictly between comp and rule where the
    // composition strictly beats the rule (the perturbed positions); a
    // hair better than rule where the two tie (the saturated exact
    // repeats). The chain's PASS direction is then a property of the
    // machinery's diff convention + CIs, exercised end to end.
    let mut dr_nll = vec![0.0f64; cell.eval_len()];
    let mut separated = 0usize;
    for (i, &p) in test.iter().enumerate() {
        dr_nll[p] = if comp_pp[i] < rule_pp[i] - 1.0e-9 {
            separated += 1;
            0.5 * (comp_pp[i] + rule_pp[i])
        } else {
            rule_pp[i] - 1.0e-7
        };
    }
    assert!(
        separated > test.len() / 10,
        "the composition must strictly beat the rule alone on the perturbed repeats (separated {separated}/{})",
        test.len()
    );
    let out = test_read_full(ReadInputs {
        cell: &cell,
        rule: rc,
        knn: knn_c,
        cc: knn_c,
        dyn_c: DynConst { lr: 3.0e-2 },
        lambda_comp,
        direct_read_nll: Some(&dr_nll),
        residency: None,
    });
    let a = adjudicate_step(out.order_comp_lt_directread);
    let b = adjudicate_step(out.order_directread_lt_rule);
    assert_eq!(
        a,
        OrderStep::Pass,
        "step A (comp < direct-read) must PASS on the fixture: {:?}",
        out.order_comp_lt_directread
    );
    assert_eq!(
        b,
        OrderStep::Pass,
        "step B (direct-read < rule) must PASS on the fixture: {:?}",
        out.order_directread_lt_rule
    );
    // The adjudication's three states on constructed CIs (the convention
    // itself, independent of any fixture magnitudes).
    assert_eq!(adjudicate_step((-1.0, -0.5)), OrderStep::Pass);
    assert_eq!(adjudicate_step((-0.2, 0.3)), OrderStep::Unresolved);
    assert_eq!(adjudicate_step((0.5, 2.0)), OrderStep::Miss);
}

/// The bin's `--self-test` vehicle AND the lib-test row's body: the
/// fixture gates in order, assert-based (a red is a panic naming the
/// gate); returns the gate count.
pub fn run_self_test() -> usize {
    rule_gains_gate();
    f2_shuffled_values_kills_the_gain();
    f3_random_keys_show_no_gain();
    nul_abstain_is_byte_identical_base();
    artifact_round_trips_digest_stable();
    rule_retrieval_and_ordering_gates();
    6
}

#[cfg(test)]
mod tests {
    #[test]
    fn self_test_gates_pass() {
        assert_eq!(super::run_self_test(), 6);
    }
}
