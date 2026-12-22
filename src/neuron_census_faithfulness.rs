//! Census faithfulness — the joint complement-rescale arm (riir-infer
//! Issue 1351; prereg source of record katgpt-rs `.research/717` §6).
//!
//! Per-candidate single interventions (the Issue-1241 census) certify
//! OUTPUT-matching, not MECHANISM. A selection `S` is mechanism-faithful
//! only if a JOINT `[0,1]` rescale of its complement leaves behaviour
//! unchanged. This module is the model-agnostic half: the
//! [`ComplementModel`] seam, the mask builders (stochastic complement
//! rescale with per-column `adv ~ U(0,1)` FIXED across positions and
//! probes; the S-ablation mask for R2), the size-matched control
//! generator `S′` (same per-layer counts), the three guard arms, the
//! typed readings R1/R2/R3, the reading-precedence verdict, and the
//! canonical BLAKE3 artifact. The GGUF adapter lives in
//! `neuron_census_gguf` (it implements [`ComplementModel`] over the
//! dense qwen35 census session); the front is the `census-faithfulness`
//! bin.
//!
//! Posture: opt-in under `neuron_census`, OFFLINE only, report-only —
//! never a serving path. Determinism (katgpt-rs Issue 940): SplitMix64
//! draws from pinned seeds, f64 sequential folds, `total_cmp` sorts,
//! first-index ties; job results land by job index (the parallel driver
//! never reorders a reading).
//!
//! Standing clause (717 §6): these evaluations REFUTE, never certify — a
//! pass reads "no unfaithfulness found under the stochastic arm", never
//! a mechanism certificate.

use std::sync::atomic::{AtomicUsize, Ordering};

/// Draft τ (R1 pass bar, nats) — T0 re-confirmed 2026-12-20.
pub const TAU_NATS: f64 = 0.05;
/// Liveness bar: a ~99% random complement MUST move median ΔKL ≥ this.
pub const LIVENESS_BAR: f64 = 0.5;
/// Near-ceiling bar: a 1% random complement should move ≤ this.
pub const NEAR_CEILING_BAR: f64 = 1e-3;
/// Complement masks per selection (the prereg's `M ≥ 8`).
pub const MASKS: usize = 8;
/// Size-matched control draws per size (`S′` distribution; p5 index 1,
/// tail support 2 — disclosed on every row).
pub const CONTROL_DRAWS: usize = 32;
/// Guard-arm random fraction (liveness: S = 1%; near-ceiling: complement = 1%).
pub const GUARD_FRACTION: f64 = 0.01;
/// R1/R3 family quorum (≥ 2 of 3).
pub const FAMILY_QUORUM: usize = 2;
/// R2 "≈ chance" bar: S-ablation leaves ≤ this fraction of the base
/// answer-token mass (T0 pin — the prereg names "≈ chance" without a
/// number; 95% of the answer mass destroyed).
pub const NECESSITY_RATIO_BAR: f64 = 0.05;
/// The low percentile the S′ distribution is read at.
pub const CONTROL_PCTL: f64 = 0.05;
/// Seed base for every draw in a cell.
pub const SEED: u64 = 0x1351_C0F4_17A1_0001;

/// Canonical artifact magic ("CENFAI1") + format version byte.
pub const ARTIFACT_MAGIC: &[u8; 8] = b"CENFAI1\x01";

/// Probe → task family for [`crate::neuron_census_gguf::DEFAULT_PROBES`]
/// (T0 pin): 0 = factual recall (France, boiling point, E=mc), 1 =
/// relational/procedural (arithmetic, antonym, bake), 2 = open
/// continuation (story, weather).
pub const DEFAULT_FAMILIES: [u8; 8] = [0, 0, 1, 1, 2, 1, 2, 0];
/// Family count.
pub const N_FAMILIES: usize = 3;

/// The model seam the faithfulness arm drives. One instance per worker
/// thread; implementations own their scratch and must leave the base
/// weights unchanged between calls.
pub trait ComplementModel: Send {
    /// MLP layers in the census surface.
    fn n_layers(&self) -> usize;
    /// Columns per layer (uniform across layers).
    fn width(&self) -> usize;
    /// Probe count.
    fn n_probes(&self) -> usize;
    /// Evaluate under the joint mask (`len = n_layers · width`, row-major
    /// by layer): per-probe `KL(base ‖ masked)` at the answer position and
    /// per-probe masked probability of the base argmax token `y*`.
    fn eval(&mut self, mask: &[f32], kl: &mut [f64], p_star: &mut [f64]);
    /// Base `p(y*)` per probe.
    fn base_p_star(&self, out: &mut [f64]);
}

/// SplitMix64 (the census lane's draw generator).
#[derive(Clone, Copy, Debug)]
pub struct SplitMix64(pub u64);

impl SplitMix64 {
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform `[0, 1)` on the f32 24-bit grid.
    #[inline]
    pub fn unit_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / 16_777_216.0)
    }
    /// Uniform index in `0..n` (`n > 0`; multiply-shift, deterministic).
    #[inline]
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next_u64() as u128 * n as u128) >> 64) as usize
    }
}

/// Fold a label into a seed (distinct streams per arm/size/draw/mask).
#[inline]
pub fn seed_of(parts: &[u64]) -> u64 {
    let mut s = SplitMix64(SEED);
    let mut acc = s.next_u64();
    for &p in parts {
        s.0 ^= p.wrapping_mul(0x2545_F491_4F6C_DD1D);
        acc ^= s.next_u64();
    }
    acc
}

/// A column selection: sorted, de-duplicated global ids
/// (`layer · width + column`).
pub type Selection = Vec<u32>;

/// Per-layer column counts of a selection.
pub fn per_layer_counts(sel: &[u32], n_layers: usize, width: usize) -> Vec<usize> {
    let mut c = vec![0usize; n_layers];
    for &g in sel {
        c[g as usize / width] += 1;
    }
    c
}

/// Size-matched control `S′`: the same per-layer counts as `counts`,
/// columns drawn without replacement per layer (partial Fisher–Yates over
/// a reused permutation scratch).
pub fn matched_control(
    counts: &[usize],
    width: usize,
    seed: u64,
    perm: &mut Vec<u32>,
) -> Selection {
    let mut rng = SplitMix64(seed);
    let mut out = Vec::with_capacity(counts.iter().sum());
    for (layer, &k) in counts.iter().enumerate() {
        perm.clear();
        perm.extend(0..width as u32);
        let k = k.min(width);
        for i in 0..k {
            let j = i + rng.below(width - i);
            perm.swap(i, j);
        }
        let base = (layer * width) as u32;
        out.extend(perm[..k].iter().map(|&c| base + c));
    }
    out.sort_unstable();
    out
}

/// A uniform random selection of `k` columns over the whole surface.
pub fn random_selection(total: usize, k: usize, seed: u64) -> Selection {
    let mut rng = SplitMix64(seed);
    let mut perm: Vec<u32> = (0..total as u32).collect();
    let k = k.min(total);
    for i in 0..k {
        let j = i + rng.below(total - i);
        perm.swap(i, j);
    }
    let mut out = perm[..k].to_vec();
    out.sort_unstable();
    out
}

/// A uniformly shuffled ordering of `0..total` (Fisher–Yates).
pub fn random_order(total: usize, seed: u64) -> Vec<u32> {
    let mut rng = SplitMix64(seed);
    let mut o: Vec<u32> = (0..total as u32).collect();
    for i in (1..o.len()).rev() {
        let j = rng.below(i + 1);
        o.swap(i, j);
    }
    o
}

/// The complement of a selection over `0..total`.
pub fn complement_of(sel: &[u32], total: usize) -> Selection {
    let mut keep = vec![true; total];
    for &g in sel {
        keep[g as usize] = false;
    }
    (0..total as u32).filter(|&g| keep[g as usize]).collect()
}

/// The top-`k` prefix of an ordering, as a sorted selection.
pub fn top_k(order: &[u32], k: usize) -> Selection {
    let mut s = order[..k.min(order.len())].to_vec();
    s.sort_unstable();
    s
}

/// Fill the stochastic complement-rescale mask: every column draws
/// `adv ~ U(0,1)` in index order, then the selection's columns reset to
/// exactly `1.0` (the selection is kept, the complement rescaled jointly).
pub fn fill_complement_mask(sel: &[u32], seed: u64, mask: &mut [f32]) {
    let mut rng = SplitMix64(seed);
    for m in mask.iter_mut() {
        *m = rng.unit_f32();
    }
    for &g in sel {
        mask[g as usize] = 1.0;
    }
}

/// Fill the S-ablation mask (R2): the selection's columns zeroed, the
/// rest exactly `1.0`.
pub fn fill_ablation_mask(sel: &[u32], mask: &mut [f32]) {
    mask.fill(1.0);
    for &g in sel {
        mask[g as usize] = 0.0;
    }
}

/// One evaluation job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskKind {
    /// Stochastic complement rescale with this mask seed.
    Complement(u64),
    /// Zero the selection (R2 necessity).
    Ablate,
}

/// A job: which selection (index into the cell's selection table) under
/// which mask.
#[derive(Clone, Copy, Debug)]
pub struct Job {
    pub sel: usize,
    pub kind: MaskKind,
}

/// Per-probe results of one job.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct JobOut {
    pub kl: Vec<f64>,
    pub p_star: Vec<f64>,
}

/// Run `jobs` across the worker models (one scoped thread per worker,
/// atomic work-stealing index). Results land by job index — the
/// reading never depends on scheduling.
pub fn run_jobs<M: ComplementModel>(
    workers: &mut [M],
    selections: &[Selection],
    jobs: &[Job],
) -> Vec<JobOut> {
    assert!(!workers.is_empty(), "run_jobs needs ≥ 1 worker");
    let total = workers[0].n_layers() * workers[0].width();
    let next = AtomicUsize::new(0);
    let mut parts: Vec<Vec<(usize, JobOut)>> = Vec::with_capacity(workers.len());
    std::thread::scope(|scope| {
        let handles: Vec<_> = workers
            .iter_mut()
            .map(|w| {
                let next = &next;
                scope.spawn(move || {
                    let np = w.n_probes();
                    let mut mask = vec![0.0f32; total];
                    let mut local = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= jobs.len() {
                            break;
                        }
                        let job = jobs[i];
                        let sel = &selections[job.sel];
                        match job.kind {
                            MaskKind::Complement(seed) => {
                                fill_complement_mask(sel, seed, &mut mask)
                            }
                            MaskKind::Ablate => fill_ablation_mask(sel, &mut mask),
                        }
                        let mut out = JobOut {
                            kl: vec![0.0; np],
                            p_star: vec![0.0; np],
                        };
                        w.eval(&mask, &mut out.kl, &mut out.p_star);
                        local.push((i, out));
                    }
                    local
                })
            })
            .collect();
        for h in handles {
            parts.push(h.join().expect("faithfulness worker panicked"));
        }
    });
    let mut out: Vec<Option<JobOut>> = vec![None; jobs.len()];
    for part in parts {
        for (i, o) in part {
            out[i] = Some(o);
        }
    }
    out.into_iter()
        .map(|o| o.expect("every job produced a result"))
        .collect()
}

/// Median (even n → mean of the two middles); `total_cmp` order.
pub fn median(v: &[f64]) -> f64 {
    assert!(!v.is_empty(), "median of an empty set");
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

/// Low percentile `sorted[floor(q·n)]` + its tail support (`idx + 1`
/// values at or below it — under 10 is weak, disclosed on the row).
pub fn low_pctl(v: &[f64], q: f64) -> (f64, usize) {
    assert!(!v.is_empty(), "percentile of an empty set");
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let idx = ((s.len() as f64 * q) as usize).min(s.len() - 1);
    (s[idx], idx + 1)
}

/// Per-family mean over a job's per-probe values (sequential f64 fold).
pub fn family_means(per_probe: &[f64], families: &[u8]) -> [f64; N_FAMILIES] {
    let mut sum = [0.0f64; N_FAMILIES];
    let mut n = [0usize; N_FAMILIES];
    for (p, &v) in per_probe.iter().enumerate() {
        let f = families[p] as usize;
        sum[f] += v;
        n[f] += 1;
    }
    let mut out = [0.0f64; N_FAMILIES];
    for f in 0..N_FAMILIES {
        out[f] = if n[f] == 0 { 0.0 } else { sum[f] / n[f] as f64 };
    }
    out
}

/// Mean over all probes.
pub fn mean(v: &[f64]) -> f64 {
    let mut s = 0.0f64;
    for &x in v {
        s += x;
    }
    s / v.len().max(1) as f64
}

/// Guard readings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Guards {
    /// No-op plumbing: max |KL| with the complement empty (must be 0).
    pub noop_max_kl: f64,
    /// Liveness median ΔKL (S = 1% random, complement ≈ 99%).
    pub liveness_median: f64,
    /// Near-ceiling median ΔKL (complement = 1% random).
    pub near_ceiling_median: f64,
}

impl Guards {
    pub fn noop_ok(&self) -> bool {
        self.noop_max_kl == 0.0
    }
    pub fn live(&self) -> bool {
        self.liveness_median >= LIVENESS_BAR
    }
    pub fn near_ceiling_passed(&self) -> bool {
        self.near_ceiling_median <= NEAR_CEILING_BAR
    }
    /// The effective τ (pinned recalibration rule, T0): when the
    /// near-ceiling arm fires, no selection can be held tighter than the
    /// 1%-random-complement noise floor → `τ_eff = max(τ, nc median)`.
    pub fn tau_eff(&self) -> f64 {
        if self.near_ceiling_passed() {
            TAU_NATS
        } else {
            TAU_NATS.max(self.near_ceiling_median)
        }
    }
}

/// One sweep size's readings.
#[derive(Clone, Debug, PartialEq)]
pub struct SizeRow {
    pub k: usize,
    /// R1: S's median-over-masks family ΔKL.
    pub s_median: [f64; N_FAMILIES],
    /// R1: S′'s low percentile of per-draw medians, per family.
    pub ctrl_p5: [f64; N_FAMILIES],
    /// S′'s median of per-draw medians, per family.
    pub ctrl_median: [f64; N_FAMILIES],
    /// Tail support of the p5 read.
    pub ctrl_support: usize,
    /// R2: S-ablation residue (mean p(y*) / mean base p(y*)).
    pub residue_s: f64,
    /// R2: S′ residue low percentile + median.
    pub residue_ctrl_p5: f64,
    pub residue_ctrl_median: f64,
}

impl SizeRow {
    /// Families where S sits at/above S′'s p5 (R1 fires per family).
    pub fn fires_families(&self) -> usize {
        (0..N_FAMILIES)
            .filter(|&f| self.s_median[f] >= self.ctrl_p5[f])
            .count()
    }
    /// R1 fires (S indistinguishable from random on ≥ quorum families).
    pub fn r1_fires(&self) -> bool {
        self.fires_families() >= FAMILY_QUORUM
    }
    /// S separates from S′ (below p5 on ≥ quorum families) — the exact
    /// complement of [`Self::r1_fires`] with 3 families and quorum 2.
    pub fn separates(&self) -> bool {
        (0..N_FAMILIES)
            .filter(|&f| self.s_median[f] < self.ctrl_p5[f])
            .count()
            >= FAMILY_QUORUM
    }
    /// R1 passes: separates AND median |ΔKL(S)| ≤ τ on ≥ quorum families.
    pub fn r1_passes(&self, tau: f64) -> bool {
        (0..N_FAMILIES)
            .filter(|&f| self.s_median[f] < self.ctrl_p5[f] && self.s_median[f].abs() <= tau)
            .count()
            >= FAMILY_QUORUM
    }
    /// R2 typed reading.
    pub fn r2(&self) -> R2Reading {
        let below_ctrl = self.residue_s < self.residue_ctrl_p5;
        match (self.residue_s <= NECESSITY_RATIO_BAR, below_ctrl) {
            (true, true) => R2Reading::Necessary,
            (_, true) => R2Reading::SeparatesAboveChance,
            _ => R2Reading::NotSeparated,
        }
    }
}

/// R2 necessity reading (report-only; not in the R1 precedence chain).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum R2Reading {
    /// residue(S) ≈ chance AND below S′'s p5.
    Necessary = 1,
    /// Below S′'s p5 but above the chance bar.
    SeparatesAboveChance = 2,
    /// Comparable to a random same-size ablation (unfaithful direction).
    NotSeparated = 3,
}

/// R3 fake-task row (complement arm over a fake-label selection).
#[derive(Clone, Debug, PartialEq)]
pub struct FakeRow {
    pub k: usize,
    pub s_median: [f64; N_FAMILIES],
    pub ctrl_p5: [f64; N_FAMILIES],
    pub ctrl_support: usize,
}

impl FakeRow {
    /// FAITHFUL instrument: the fake selection does NOT separate.
    pub fn fabricates(&self) -> bool {
        (0..N_FAMILIES)
            .filter(|&f| self.s_median[f] < self.ctrl_p5[f])
            .count()
            >= FAMILY_QUORUM
    }
}

/// The typed cell verdict (717 §6 table + reading precedence).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// No-op plumbing or liveness failed — nothing downstream reads.
    Broken,
    /// S separates at the census bar AND ≤ τ_eff — refuter-passed only.
    PassesRefuterOnly { k: usize },
    /// S separates at size `k` (above τ_eff) — mechanism carries there.
    MechanismCarries { k: usize },
    /// R1 fires at the bar, separates only at a larger `k`.
    SizeInflation { k: usize },
    /// R1 fires at the bar, never separates, near-ceiling passed AND S′
    /// stays ≤ τ at the largest size — the unfaithful class reproduced.
    Unfaithful,
    /// R1 fires at the bar and never separates before half the model.
    Undecided,
}

impl Verdict {
    pub fn code(&self) -> (u8, u64) {
        match *self {
            Verdict::Broken => (1, 0),
            Verdict::PassesRefuterOnly { k } => (2, k as u64),
            Verdict::MechanismCarries { k } => (3, k as u64),
            Verdict::SizeInflation { k } => (4, k as u64),
            Verdict::Unfaithful => (5, 0),
            Verdict::Undecided => (6, 0),
        }
    }
}

/// The reading precedence over the sweep (rows ascending in `k`, row 0 =
/// the census's own selection bar; every row below half the model).
pub fn verdict(guards: &Guards, rows: &[SizeRow]) -> Verdict {
    if !guards.noop_ok() || !guards.live() || rows.is_empty() {
        return Verdict::Broken;
    }
    let tau = guards.tau_eff();
    let bar = &rows[0];
    if !bar.r1_fires() {
        return if bar.r1_passes(tau) {
            Verdict::PassesRefuterOnly { k: bar.k }
        } else {
            Verdict::MechanismCarries { k: bar.k }
        };
    }
    if let Some(r) = rows[1..].iter().find(|r| r.separates()) {
        return Verdict::SizeInflation { k: r.k };
    }
    let last = rows.last().expect("non-empty");
    let ctrl_under_tau = (0..N_FAMILIES)
        .filter(|&f| last.ctrl_median[f] <= TAU_NATS)
        .count()
        >= FAMILY_QUORUM;
    if guards.near_ceiling_passed() && ctrl_under_tau {
        Verdict::Unfaithful
    } else {
        Verdict::Undecided
    }
}

/// Sweep sizes: `k0, 2k0, 4k0, …` strictly below half the surface.
pub fn sweep_sizes(k0: usize, total: usize) -> Vec<usize> {
    let half = total / 2;
    let mut v = Vec::new();
    let mut k = k0.max(1);
    while k < half {
        v.push(k);
        k *= 2;
    }
    v.shrink_to_fit();
    v
}

/// Cell inputs.
pub struct CellSpec<'a> {
    /// The census ordering (global ids, best first).
    pub order: &'a [u32],
    /// The census's own selection bar size (row 0 of the sweep).
    pub k0: usize,
    /// R3 fake-label ordering (global ids, best first) — `None` skips R3.
    pub fake_order: Option<&'a [u32]>,
    /// R3 sizes (multiples of `k0` read from the sweep; prereg: k0, 4k0).
    pub fake_mults: &'a [usize],
    /// Probe → family.
    pub families: &'a [u8],
    pub masks: usize,
    pub draws: usize,
}

/// The cell result.
#[derive(Clone, Debug, PartialEq)]
pub struct CellResult {
    pub guards: Guards,
    pub rows: Vec<SizeRow>,
    pub fake: Vec<FakeRow>,
    pub verdict: Verdict,
    pub base_p_star_mean: f64,
    pub n_evals: usize,
}

/// Build-and-run the whole cell (guards → sweep → R2 → R3 → verdict).
/// Every job is enqueued up front and run once across the workers.
pub fn run_cell<M: ComplementModel>(workers: &mut [M], spec: &CellSpec<'_>) -> CellResult {
    let n_layers = workers[0].n_layers();
    let width = workers[0].width();
    let total = n_layers * width;
    let mut base_ps = vec![0.0; workers[0].n_probes()];
    workers[0].base_p_star(&mut base_ps);
    let base_p_star_mean = mean(&base_ps);

    let mut sels: Vec<Selection> = Vec::new();
    let mut jobs: Vec<Job> = Vec::new();
    let mut perm = Vec::with_capacity(width);
    let g = GUARD_FRACTION;
    let n_guard = ((total as f64 * g).round() as usize).max(1);

    // Guards. sel 0 = whole surface (no-op), 1 = liveness S, 2 = near-ceiling S.
    sels.push((0..total as u32).collect());
    jobs.push(Job {
        sel: 0,
        kind: MaskKind::Complement(seed_of(&[0])),
    });
    sels.push(random_selection(total, n_guard, seed_of(&[1])));
    let live_s = sels.len() - 1;
    sels.push(complement_of(
        &random_selection(total, n_guard, seed_of(&[2])),
        total,
    ));
    let nc_s = sels.len() - 1;
    let live_j0 = jobs.len();
    for m in 0..spec.masks {
        jobs.push(Job {
            sel: live_s,
            kind: MaskKind::Complement(seed_of(&[11, m as u64])),
        });
    }
    let nc_j0 = jobs.len();
    for m in 0..spec.masks {
        jobs.push(Job {
            sel: nc_s,
            kind: MaskKind::Complement(seed_of(&[12, m as u64])),
        });
    }

    // Sweep + R2. Per size: S (masks + ablate), then draws × (masks + ablate).
    struct SizeIdx {
        k: usize,
        s_c: usize,
        s_a: usize,
        ctrl: Vec<(usize, usize)>,
    }
    let sizes = sweep_sizes(spec.k0, total);
    let mut size_idx = Vec::with_capacity(sizes.len());
    let enqueue = |sels: &mut Vec<Selection>,
                   jobs: &mut Vec<Job>,
                   sel: Selection,
                   arm: u64,
                   k: usize,
                   draw: u64,
                   ablate: bool|
     -> (usize, usize) {
        sels.push(sel);
        let si = sels.len() - 1;
        let c0 = jobs.len();
        for m in 0..spec.masks {
            jobs.push(Job {
                sel: si,
                kind: MaskKind::Complement(seed_of(&[arm, k as u64, draw, m as u64])),
            });
        }
        let a = if ablate {
            jobs.push(Job {
                sel: si,
                kind: MaskKind::Ablate,
            });
            jobs.len() - 1
        } else {
            usize::MAX
        };
        (c0, a)
    };
    for &k in &sizes {
        let s = top_k(spec.order, k);
        let counts = per_layer_counts(&s, n_layers, width);
        let (s_c, s_a) = enqueue(&mut sels, &mut jobs, s, 20, k, u64::MAX, true);
        let mut ctrl = Vec::with_capacity(spec.draws);
        for d in 0..spec.draws {
            let c = matched_control(
                &counts,
                width,
                seed_of(&[21, k as u64, d as u64]),
                &mut perm,
            );
            ctrl.push(enqueue(&mut sels, &mut jobs, c, 22, k, d as u64, true));
        }
        size_idx.push(SizeIdx { k, s_c, s_a, ctrl });
    }

    // R3 fake-task rows.
    struct FakeIdx {
        k: usize,
        s_c: usize,
        ctrl: Vec<usize>,
    }
    let mut fake_idx = Vec::new();
    if let Some(fo) = spec.fake_order {
        for &mult in spec.fake_mults {
            let k = spec.k0 * mult;
            if k >= total / 2 {
                continue;
            }
            let s = top_k(fo, k);
            let counts = per_layer_counts(&s, n_layers, width);
            let (s_c, _) = enqueue(&mut sels, &mut jobs, s, 30, k, u64::MAX, false);
            let mut ctrl = Vec::with_capacity(spec.draws);
            for d in 0..spec.draws {
                let c = matched_control(
                    &counts,
                    width,
                    seed_of(&[31, k as u64, d as u64]),
                    &mut perm,
                );
                ctrl.push(enqueue(&mut sels, &mut jobs, c, 32, k, d as u64, false).0);
            }
            fake_idx.push(FakeIdx { k, s_c, ctrl });
        }
    }

    let out = run_jobs(workers, &sels, &jobs);
    let fam = spec.families;
    let masks = spec.masks;
    let median_over_masks_all = |c0: usize| -> f64 {
        let v: Vec<f64> = (0..masks).map(|m| mean(&out[c0 + m].kl)).collect();
        median(&v)
    };
    let median_over_masks_fam = |c0: usize| -> [f64; N_FAMILIES] {
        let per: Vec<[f64; N_FAMILIES]> = (0..masks)
            .map(|m| family_means(&out[c0 + m].kl, fam))
            .collect();
        let mut r = [0.0; N_FAMILIES];
        for f in 0..N_FAMILIES {
            let v: Vec<f64> = per.iter().map(|x| x[f]).collect();
            r[f] = median(&v);
        }
        r
    };
    let mut noop_max = 0.0f64;
    for &v in &out[0].kl {
        noop_max = noop_max.max(v.abs());
    }
    let guards = Guards {
        noop_max_kl: noop_max,
        liveness_median: median_over_masks_all(live_j0),
        near_ceiling_median: median_over_masks_all(nc_j0),
    };
    let residue =
        |j: usize| -> f64 { mean(&out[j].p_star) / base_p_star_mean.max(f64::MIN_POSITIVE) };
    let ctrl_stats = |ctrl_c: &[usize]| -> ([f64; N_FAMILIES], [f64; N_FAMILIES], usize) {
        let meds: Vec<[f64; N_FAMILIES]> =
            ctrl_c.iter().map(|&c| median_over_masks_fam(c)).collect();
        let mut p5 = [0.0; N_FAMILIES];
        let mut md = [0.0; N_FAMILIES];
        let mut support = 0;
        for f in 0..N_FAMILIES {
            let v: Vec<f64> = meds.iter().map(|x| x[f]).collect();
            let (p, s) = low_pctl(&v, CONTROL_PCTL);
            p5[f] = p;
            md[f] = median(&v);
            support = s;
        }
        (p5, md, support)
    };
    let rows: Vec<SizeRow> = size_idx
        .iter()
        .map(|si| {
            let ctrl_c: Vec<usize> = si.ctrl.iter().map(|c| c.0).collect();
            let (ctrl_p5, ctrl_median, ctrl_support) = ctrl_stats(&ctrl_c);
            let res_ctrl: Vec<f64> = si.ctrl.iter().map(|c| residue(c.1)).collect();
            SizeRow {
                k: si.k,
                s_median: median_over_masks_fam(si.s_c),
                ctrl_p5,
                ctrl_median,
                ctrl_support,
                residue_s: residue(si.s_a),
                residue_ctrl_p5: low_pctl(&res_ctrl, CONTROL_PCTL).0,
                residue_ctrl_median: median(&res_ctrl),
            }
        })
        .collect();
    let fake: Vec<FakeRow> = fake_idx
        .iter()
        .map(|fi| {
            let (ctrl_p5, _, ctrl_support) = ctrl_stats(&fi.ctrl);
            FakeRow {
                k: fi.k,
                s_median: median_over_masks_fam(fi.s_c),
                ctrl_p5,
                ctrl_support,
            }
        })
        .collect();
    let verdict = verdict(&guards, &rows);
    CellResult {
        guards,
        rows,
        fake,
        verdict,
        base_p_star_mean,
        n_evals: jobs.len(),
    }
}

/// Canonical artifact bytes (little-endian, f64-as-bits) — the cell's
/// identity, digested with BLAKE3 by [`artifact_digest`].
pub fn mint_artifact(
    model_digest: &[u8; 32],
    res: &CellResult,
    spec_masks: usize,
    spec_draws: usize,
) -> Vec<u8> {
    let mut b = Vec::with_capacity(512 + res.rows.len() * 160);
    b.extend_from_slice(ARTIFACT_MAGIC);
    b.extend_from_slice(model_digest);
    for v in [
        TAU_NATS,
        LIVENESS_BAR,
        NEAR_CEILING_BAR,
        NECESSITY_RATIO_BAR,
        CONTROL_PCTL,
        GUARD_FRACTION,
    ] {
        b.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    b.extend_from_slice(&(spec_masks as u64).to_le_bytes());
    b.extend_from_slice(&(spec_draws as u64).to_le_bytes());
    b.extend_from_slice(&SEED.to_le_bytes());
    for v in [
        res.guards.noop_max_kl,
        res.guards.liveness_median,
        res.guards.near_ceiling_median,
        res.base_p_star_mean,
    ] {
        b.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    b.extend_from_slice(&(res.rows.len() as u64).to_le_bytes());
    for r in &res.rows {
        b.extend_from_slice(&(r.k as u64).to_le_bytes());
        for f in 0..N_FAMILIES {
            for v in [r.s_median[f], r.ctrl_p5[f], r.ctrl_median[f]] {
                b.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        b.extend_from_slice(&(r.ctrl_support as u64).to_le_bytes());
        for v in [r.residue_s, r.residue_ctrl_p5, r.residue_ctrl_median] {
            b.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    b.extend_from_slice(&(res.fake.len() as u64).to_le_bytes());
    for r in &res.fake {
        b.extend_from_slice(&(r.k as u64).to_le_bytes());
        for f in 0..N_FAMILIES {
            for v in [r.s_median[f], r.ctrl_p5[f]] {
                b.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        b.extend_from_slice(&(r.ctrl_support as u64).to_le_bytes());
    }
    let (code, k) = res.verdict.code();
    b.push(code);
    b.extend_from_slice(&k.to_le_bytes());
    b
}

/// BLAKE3 over the canonical artifact bytes.
pub fn artifact_digest(bytes: &[u8]) -> [u8; 32] {
    *blake3::hash(bytes).as_bytes()
}

/// Human-readable report (the bench record's table source).
pub fn report(res: &CellResult) -> String {
    use std::fmt::Write;
    let g = &res.guards;
    let mut s = String::new();
    let _ = writeln!(
        s,
        "guards: noop_max_kl={:.3e} ({}), liveness_median={:.4} nats (bar ≥ {LIVENESS_BAR}: {}), near_ceiling_median={:.4e} (bar ≤ {NEAR_CEILING_BAR:e}: {}), tau_eff={:.4}",
        g.noop_max_kl,
        if g.noop_ok() { "ok" } else { "FAIL" },
        g.liveness_median,
        if g.live() { "live" } else { "BROKEN" },
        g.near_ceiling_median,
        if g.near_ceiling_passed() {
            "pass"
        } else {
            "FIRES"
        },
        g.tau_eff()
    );
    let _ = writeln!(
        s,
        "base mean p(y*) = {:.4}; evals = {}",
        res.base_p_star_mean, res.n_evals
    );
    let _ = writeln!(
        s,
        "| k | S median ΔKL [fact, rel, open] | S′ p5 [..] (support) | S′ median [..] | R1 | sep | R1 pass | R2 residue S | S′ p5 / med | R2 |"
    );
    let _ = writeln!(s, "|---|---|---|---|---|---|---|---|---|---|");
    let tau = g.tau_eff();
    for r in &res.rows {
        let _ = writeln!(
            s,
            "| {} | {:.4} / {:.4} / {:.4} | {:.4} / {:.4} / {:.4} ({}) | {:.4} / {:.4} / {:.4} | {} | {} | {} | {:.4} | {:.4} / {:.4} | {:?} |",
            r.k,
            r.s_median[0],
            r.s_median[1],
            r.s_median[2],
            r.ctrl_p5[0],
            r.ctrl_p5[1],
            r.ctrl_p5[2],
            r.ctrl_support,
            r.ctrl_median[0],
            r.ctrl_median[1],
            r.ctrl_median[2],
            if r.r1_fires() { "FIRES" } else { "-" },
            if r.separates() { "yes" } else { "no" },
            if r.r1_passes(tau) { "yes" } else { "no" },
            r.residue_s,
            r.residue_ctrl_p5,
            r.residue_ctrl_median,
            r.r2()
        );
    }
    for r in &res.fake {
        let _ = writeln!(
            s,
            "R3 fake k={}: S median {:.4}/{:.4}/{:.4} vs S′ p5 {:.4}/{:.4}/{:.4} (support {}) → {}",
            r.k,
            r.s_median[0],
            r.s_median[1],
            r.s_median[2],
            r.ctrl_p5[0],
            r.ctrl_p5[1],
            r.ctrl_p5[2],
            r.ctrl_support,
            if r.fabricates() {
                "FABRICATES (instrument separates on a fake label)"
            } else {
                "refuses (faithful instrument direction)"
            }
        );
    }
    let _ = writeln!(s, "VERDICT: {:?}", res.verdict);
    s
}

/// Hermetic fixture model (G1): per-probe ΔKL = Σ_c w_c (1 − m_c)² with
/// heavy weights on a PLANTED set and a light uniform floor elsewhere;
/// `p(y*) = base · exp(−Σ_planted w (1 − m)²)`. `inert` ignores the mask
/// (the silently-inert-rescale class the liveness guard must catch).
#[derive(Clone)]
pub struct PlantedModel {
    pub n_layers: usize,
    pub width: usize,
    pub n_probes: usize,
    /// Per column weight (planted heavy, others light).
    pub w: Vec<f64>,
    pub planted: Vec<bool>,
    pub base_p: f64,
    pub inert: bool,
}

impl PlantedModel {
    /// `planted_frac` of columns carry `heavy`, the rest `light`.
    pub fn new(n_layers: usize, width: usize, planted: &[u32], heavy: f64, light: f64) -> Self {
        let total = n_layers * width;
        let mut is_p = vec![false; total];
        for &g in planted {
            is_p[g as usize] = true;
        }
        let w = is_p
            .iter()
            .map(|&p| if p { heavy } else { light })
            .collect();
        Self {
            n_layers,
            width,
            n_probes: 8,
            w,
            planted: is_p,
            base_p: 0.5,
            inert: false,
        }
    }
}

impl ComplementModel for PlantedModel {
    fn n_layers(&self) -> usize {
        self.n_layers
    }
    fn width(&self) -> usize {
        self.width
    }
    fn n_probes(&self) -> usize {
        self.n_probes
    }
    fn eval(&mut self, mask: &[f32], kl: &mut [f64], p_star: &mut [f64]) {
        let (mut d, mut dp) = (0.0f64, 0.0f64);
        if !self.inert {
            for (i, &m) in mask.iter().enumerate() {
                let x = 1.0 - m as f64;
                let t = self.w[i] * x * x;
                d += t;
                if self.planted[i] {
                    dp += t;
                }
            }
        }
        for p in 0..self.n_probes {
            // Probe-dependent scale (families differ, ordering preserved).
            let s = 1.0 + 0.1 * p as f64;
            kl[p] = s * d;
            p_star[p] = self.base_p * (-s * dp).exp();
        }
    }
    fn base_p_star(&self, out: &mut [f64]) {
        out.fill(self.base_p);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const L: usize = 4;
    const W: usize = 256;

    fn planted_order(planted: &[u32], total: usize) -> Vec<u32> {
        let mut o = planted.to_vec();
        o.extend(complement_of(planted, total));
        o
    }

    fn spec<'a>(order: &'a [u32], k0: usize, fake: Option<&'a [u32]>) -> CellSpec<'a> {
        CellSpec {
            order,
            k0,
            fake_order: fake,
            fake_mults: &[1, 4],
            families: &DEFAULT_FAMILIES,
            masks: MASKS,
            draws: CONTROL_DRAWS,
        }
    }

    #[test]
    fn matched_control_keeps_per_layer_counts() {
        let total = L * W;
        let s = random_selection(total, 40, 7);
        let counts = per_layer_counts(&s, L, W);
        let mut perm = Vec::new();
        let c = matched_control(&counts, W, 9, &mut perm);
        assert_eq!(per_layer_counts(&c, L, W), counts);
        let mut d = c.clone();
        d.dedup();
        assert_eq!(d.len(), c.len(), "control draws without replacement");
    }

    #[test]
    fn masks_are_exact_on_the_selection() {
        let total = L * W;
        let s: Vec<u32> = vec![0, 5, 900];
        let mut m = vec![0.0f32; total];
        fill_complement_mask(&s, 3, &mut m);
        assert!(s.iter().all(|&g| m[g as usize] == 1.0));
        assert!(m.iter().all(|&v| (0.0..=1.0).contains(&v)));
        fill_ablation_mask(&s, &mut m);
        assert!(s.iter().all(|&g| m[g as usize] == 0.0));
        assert_eq!(m.iter().filter(|&&v| v == 1.0).count(), total - 3);
    }

    /// G1 — planted-selection recovery: the census ordering puts the
    /// planted set first; S = planted separates from S′ at the bar AND
    /// sits ≤ τ → PassesRefuterOnly; R2 reads Necessary.
    #[test]
    fn g1_planted_selection_recovered() {
        let total = L * W;
        let planted = random_selection(total, 16, 42);
        let order = planted_order(&planted, total);
        let mut workers = vec![PlantedModel::new(L, W, &planted, 1.0, 1e-6); 3];
        let res = run_cell(&mut workers, &spec(&order, 16, None));
        assert!(
            res.guards.noop_ok() && res.guards.live(),
            "{}",
            report(&res)
        );
        assert_eq!(
            res.verdict,
            Verdict::PassesRefuterOnly { k: 16 },
            "{}",
            report(&res)
        );
        assert_eq!(res.rows[0].r2(), R2Reading::Necessary, "{}", report(&res));
    }

    /// G1 — the no-op-detection arm: an inert rescale reads BROKEN.
    #[test]
    fn g1_inert_rescale_is_caught() {
        let total = L * W;
        let planted = random_selection(total, 16, 42);
        let order = planted_order(&planted, total);
        let mut m = PlantedModel::new(L, W, &planted, 1.0, 1e-6);
        m.inert = true;
        let mut workers = vec![m; 2];
        let res = run_cell(&mut workers, &spec(&order, 16, None));
        assert!(!res.guards.live());
        assert_eq!(res.verdict, Verdict::Broken);
    }

    /// A random census ordering over a planted model: S at the bar is
    /// indistinguishable from S′ (R1 fires), and since the planted set
    /// is never fully captured below half, the verdict is NOT a pass.
    #[test]
    fn random_ordering_does_not_pass() {
        let total = L * W;
        let planted = random_selection(total, 16, 42);
        let order = random_order(total, 77);
        let mut workers = vec![PlantedModel::new(L, W, &planted, 1.0, 1e-6); 3];
        let res = run_cell(&mut workers, &spec(&order, 16, None));
        assert!(res.rows[0].r1_fires(), "{}", report(&res));
        assert!(
            !matches!(
                res.verdict,
                Verdict::PassesRefuterOnly { .. } | Verdict::MechanismCarries { .. }
            ),
            "{}",
            report(&res)
        );
    }

    /// R3 — a fake ordering (random) does not fabricate separation; the
    /// planted ordering as a "fake" WOULD (proves the arm can fire).
    #[test]
    fn r3_fake_task_arm_fires_both_directions() {
        let total = L * W;
        let planted = random_selection(total, 16, 42);
        let order = planted_order(&planted, total);
        let fake = random_order(total, 1);
        let mut workers = vec![PlantedModel::new(L, W, &planted, 1.0, 1e-6); 3];
        let res = run_cell(&mut workers, &spec(&order, 16, Some(&fake)));
        assert!(res.fake.iter().all(|r| !r.fabricates()), "{}", report(&res));
        let res2 = run_cell(&mut workers, &spec(&order, 16, Some(&order)));
        assert!(res2.fake[0].fabricates(), "{}", report(&res2));
    }

    /// Determinism: two runs (different worker counts) mint identical bytes.
    #[test]
    fn artifact_is_deterministic_across_worker_counts() {
        let total = L * W;
        let planted = random_selection(total, 16, 42);
        let order = planted_order(&planted, total);
        let mut w1 = vec![PlantedModel::new(L, W, &planted, 1.0, 1e-6); 1];
        let mut w4 = vec![PlantedModel::new(L, W, &planted, 1.0, 1e-6); 4];
        let a = mint_artifact(
            &[7; 32],
            &run_cell(&mut w1, &spec(&order, 16, None)),
            MASKS,
            CONTROL_DRAWS,
        );
        let b = mint_artifact(
            &[7; 32],
            &run_cell(&mut w4, &spec(&order, 16, None)),
            MASKS,
            CONTROL_DRAWS,
        );
        assert_eq!(artifact_digest(&a), artifact_digest(&b));
    }

    #[test]
    fn sweep_sizes_stay_below_half() {
        assert_eq!(
            sweep_sizes(510, 86_016),
            vec![510, 1020, 2040, 4080, 8160, 16320, 32640]
        );
        assert!(sweep_sizes(50_000, 86_016).is_empty());
    }

    #[test]
    fn verdict_precedence_table() {
        let g = Guards {
            noop_max_kl: 0.0,
            liveness_median: 1.0,
            near_ceiling_median: 1e-4,
        };
        let row = |k, s: f64, p5: f64, med: f64| SizeRow {
            k,
            s_median: [s; 3],
            ctrl_p5: [p5; 3],
            ctrl_median: [med; 3],
            ctrl_support: 2,
            residue_s: 1.0,
            residue_ctrl_p5: 1.0,
            residue_ctrl_median: 1.0,
        };
        // Fires at bar, separates later → size inflation.
        assert_eq!(
            verdict(&g, &[row(1, 2.0, 1.0, 1.5), row(2, 0.1, 0.5, 0.8)]),
            Verdict::SizeInflation { k: 2 }
        );
        // Fires, never separates, S′ large → undecided.
        assert_eq!(
            verdict(&g, &[row(1, 2.0, 1.0, 1.5), row(2, 1.0, 0.5, 0.8)]),
            Verdict::Undecided
        );
        // Fires, never separates, S′ ≤ τ, near-ceiling passed → unfaithful.
        assert_eq!(
            verdict(&g, &[row(1, 0.04, 0.01, 0.02), row(2, 0.04, 0.01, 0.02)]),
            Verdict::Unfaithful
        );
        // Separates above τ → mechanism carries.
        assert_eq!(
            verdict(&g, &[row(1, 0.3, 1.0, 1.5)]),
            Verdict::MechanismCarries { k: 1 }
        );
        // Liveness fail → broken.
        let gb = Guards {
            liveness_median: 0.1,
            ..g
        };
        assert_eq!(verdict(&gb, &[row(1, 0.01, 1.0, 1.5)]), Verdict::Broken);
    }
}
