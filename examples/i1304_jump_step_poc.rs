//! i1304 — POC: closed-form GDN jump-step (β_eff composition) vs the
//! sequential C-step scan ([`riir-infer/.issues/1304`]; research 053 §3;
//! nefon PHOTON `photon_adapter.cuh` pin `19af3c85d`).
//!
//! Correctness lane ONLY in the default run — it quotes no wall number
//! (the i1221_t4 precedent): envelope numbers are load-independent and
//! may run under sibling load, disclosed. The latency cell lives behind
//! `--latency` and must run on a quiet box; it refuses in-process when
//! the 1-minute load average exceeds 6.0 (the bench_preflight ceiling)
//! and still expects a PROVENANCE line in the published record.
//!
//! # The recurrence mirrored from our serving kernel
//!
//! `deltanet::forward::gated_deltanet_step_inplace` (per head; state
//! `[val_dim × key_dim]` row-major; k L2-normalized per head; per-head
//! scalars β = sigmoid(b) ∈ (0,1), a = exp(g) ∈ (0,1]):
//!
//! ```text
//! S ← a·S + β·(v − a·S·k)·kᵀ     // decay; read the DECAYED state; delta write
//! ```
//!
//! # The closed form (constant gates + unit-norm k; pinned bit-exactly by G1)
//!
//! The step is `S_i = a·S_{i−1}·(I − β·kkᵀ) + β·v·kᵀ` (right-side operator,
//! `M = a·(I − β·kkᵀ)`, `kkᵀ` idempotent because ‖k‖ = 1). Each accumulated
//! write satisfies `(vkᵀ)·(I − β_m·kkᵀ) = (1−β_m)·vkᵀ`, so with constant
//! `(k, v)` there is NO direction mixing — the C-step advance collapses to
//! one pass with a single SCALAR write weight:
//!
//! ```text
//! S_C = a^C·S₀·(I − β_eff·kkᵀ) + (β·u)·v·kᵀ
//! β_eff = 1 − (1−β)^C            // the composition PHOTON carries
//! u     = Σ_{m=0}^{C-1} (a(1−β))^m   // the write's geometric survival
//! ```
//!
//! The naive jump (PHOTON's `c_eff` form) forces ONE β for both composed
//! weights, so its error has TWO components (A3): the write-weight gap
//! `β_eff(c) − β·u` and, when c ≠ C, the projection gap
//! `β_eff(c) − β_eff(C)`. No single c zeroes both (except the degenerate
//! `β·u == β_eff(C)`). Both weights sit in (0,1) always (β·u ≤ 1−(1−β)^C
//! since a ≤ 1), so the exact jump is expressible — but only by carrying
//! the two weights SEPARATELY: A2's direct pass, modelless, log-free, no
//! new kernel. The source's TWO trained corrections (beta_bias, v_scale)
//! map onto the same two weights; against the constant-gate math they buy
//! nothing — their real burden is the VARYING-gate case (A5).
//!
//! # Gates (the issue's falsifier, made honest)
//!
//! Bit-identity of "decay-only parity" is untestable with random values —
//! float ASSOCIATION alone breaks it (`(s·a)·a` vs `s·fl(a·a)` differ in
//! ULPs for any correct implementation). The falsifier therefore runs in
//! EXACT arithmetic: every fixture input is a dyadic rational, so every
//! product/sum in BOTH arms is exact in f64 (mantissas ≤ 2^49 at C ≤ 8,
//! d = 4) — scan and jump both compute the exact real value and must
//! agree BIT-FOR-BIT. A miss = the algebra is wrong at the root → demote
//! (the issue's law: never "fix the tolerance"). k = [0.5; 4] is the
//! exact unit-norm dyadic key (‖k‖² = 1). A deliberately-wrong arm proves
//! the comparator can fire.
//!
//! G2 is the identity arm (C = 1): the naive jump IS one step — the
//! corpus rule's `c_eff = 1.0` bit-identity carve-out
//! (riir-refine entries_gpu_183 R1).
//!
//! # Arms
//!
//! - G1: dyadic bit-identity (decay-only AND the full closed-form write
//!   jump), C ∈ {2,4,8}, + the comparator canary.
//! - G2: the C = 1 identity arm, bit-identical.
//! - A1: f64 envelope — naive jump vs scan across (β, a, C).
//! - A1b: decay-only f64 RANDOM arm — ULP disclosure (rounding, not
//!   algebra; never claimed exact).
//! - A2: the closed-form write jump at f64 random inputs — expected at
//!   the f64 rounding floor (modelless-exact); asserted ≤ 1e-12.
//! - A3: the two-gap law — the folded step carries ONE β where the exact
//!   advance needs TWO (projection `β_eff(C)`, write `β·u`): c = C zeroes
//!   the projection gap and leaves the write gap; c* (β_eff = β·u) zeroes
//!   the write gap and leaves the projection gap; no single c zeroes
//!   both. A2's direct pass carries both weights separately → exact.
//! - A4: f32 serving class at the real shape (32 heads × 128 × 128) via
//!   the REAL kernel: scan and naive jump are `gated_deltanet_step_inplace`
//!   calls (serving shape = one call with folded gates); the closed-form
//!   jump is the direct pass. Errors vs the f64 oracle on f32-rounded
//!   inputs, beside the f32 scan's own drift floor.
//! - A5: varying-gates blocks (per-step random β/a/k/v — the serving
//!   reality): naive composition (last-write / mean-write) vs scan.
//! - `--latency`: scan(C=8) vs naive jump vs closed-form jump on the real
//!   shape (release, quiet box only), checksum-consumed outputs.

use riir_infer_core::deltanet::forward::gated_deltanet_step_inplace;

use std::ops::{Add, Mul, Sub};

// ---------------------------------------------------------------------------
// Deterministic fixture RNG (xorshift64*, integer math — platform-stable)
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in (0, 1).
    fn uni(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Uniform in [lo, hi).
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uni()
    }
    /// Standard-ish normal via the sum-of-12 CLT approx — plenty for a POC.
    fn norm(&mut self) -> f64 {
        let s: f64 = (0..12).map(|_| self.uni()).sum();
        s - 6.0
    }
    /// Unit-norm random vector, normalized in f64.
    fn unit_vec(&mut self, n: usize) -> Vec<f64> {
        let mut v: Vec<f64> = (0..n).map(|_| self.norm()).collect();
        let nrm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if nrm > 0.0 {
            for x in v.iter_mut() {
                *x /= nrm;
            }
        }
        v
    }
}

// ---------------------------------------------------------------------------
// Generic recurrence (f64 + f32; one head; state[row * key_dim + col])
// ---------------------------------------------------------------------------

trait F:
    Copy + Default + PartialEq + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self>
{
    const ONE: Self;
}

impl F for f64 {
    const ONE: Self = 1.0;
}
impl F for f32 {
    const ONE: Self = 1.0;
}

/// base^e by sequential multiplication — the scan's own decay association
/// (exact for dyadic inputs; no powf anywhere).
fn pow_seq<T: F>(base: T, e: usize) -> T {
    let mut acc = base;
    for _ in 1..e {
        acc = acc * base;
    }
    acc
}

/// One step, mirroring `gated_deltanet_step_inplace`'s math (decay first,
/// read the DECAYED state, delta write).
#[allow(clippy::too_many_arguments)]
fn gdn_step<T: F>(
    state: &mut [T],
    k: &[T],
    v: &[T],
    beta: T,
    decay: T,
    val_dim: usize,
    key_dim: usize,
) {
    for r in 0..val_dim {
        let row = &mut state[r * key_dim..(r + 1) * key_dim];
        for x in row.iter_mut() {
            *x = *x * decay;
        }
        let mut kv = T::default();
        for (&s, &kk) in row.iter().zip(k.iter()) {
            kv = kv + s * kk;
        }
        let d = beta * (v[r] - kv);
        for (x, &kk) in row.iter_mut().zip(k.iter()) {
            *x = *x + d * kk;
        }
    }
}

/// Sequential C-step scan with constant gates (the oracle).
#[allow(clippy::too_many_arguments)]
fn gdn_scan<T: F>(
    state: &mut [T],
    k: &[T],
    v: &[T],
    beta: T,
    decay: T,
    c_steps: usize,
    val_dim: usize,
    key_dim: usize,
) {
    for _ in 0..c_steps {
        gdn_step(state, k, v, beta, decay, val_dim, key_dim);
    }
}

/// Naive jump: one step with folded gates `(a^C, β_eff)` and the raw v.
/// With `v ≡ 0` this is the decay-only arm (write term vanishes).
#[allow(clippy::too_many_arguments)]
fn gdn_naive_jump<T: F>(
    state: &mut [T],
    k: &[T],
    v: &[T],
    beta: T,
    decay: T,
    c_steps: usize,
    val_dim: usize,
    key_dim: usize,
) {
    let a_eff = pow_seq(decay, c_steps);
    let beta_eff = T::ONE - pow_seq(T::ONE - beta, c_steps);
    gdn_step(state, k, v, beta_eff, a_eff, val_dim, key_dim);
}

/// Closed-form jump (the modelless exact composition, direct pass):
/// `S' = a^C·S₀ + ((β·u)·v[r] − a^C·β_eff·kv[r])·k[c]`, write weight
/// `β·u` with `u = Σ (a(1−β))^m`; kv on the UNDECAYED state; no division.
/// no division. Exact for dyadic inputs (G1 pins it bit-for-bit).
#[allow(clippy::too_many_arguments)]
fn gdn_jump_closed<T: F>(
    state: &mut [T],
    k: &[T],
    v: &[T],
    beta: T,
    decay: T,
    c_steps: usize,
    val_dim: usize,
    key_dim: usize,
) {
    let a_eff = pow_seq(decay, c_steps);
    let beta_eff = T::ONE - pow_seq(T::ONE - beta, c_steps);
    // u = Σ (a(1−β))^m — the write's geometric survival sum.
    let mut u = T::default();
    let mut tu = T::ONE;
    for _ in 0..c_steps {
        u = u + tu;
        tu = tu * decay * (T::ONE - beta);
    }
    let w_scalar = beta * u;
    // kv[r] on the UNDECAYED state (the composed decay consumes S₀ once).
    let mut kv = vec![T::default(); val_dim];
    for r in 0..val_dim {
        let row = &state[r * key_dim..(r + 1) * key_dim];
        let mut acc = T::default();
        for (&x, &kk) in row.iter().zip(k.iter()) {
            acc = acc + x * kk;
        }
        kv[r] = acc;
    }
    for r in 0..val_dim {
        let write_r = w_scalar * v[r];
        let proj = a_eff * beta_eff * kv[r];
        let row = &mut state[r * key_dim..(r + 1) * key_dim];
        for (c, x) in row.iter_mut().enumerate() {
            *x = a_eff * *x + (write_r - proj) * k[c];
        }
    }
}

/// Relative L2 error of `a` against `b`.
fn rel_err(a: &[f64], b: &[f64]) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f64 = b.iter().map(|y| y * y).sum::<f64>().sqrt();
    if den == 0.0 {
        return num.sqrt();
    }
    num.sqrt() / den
}

// ---------------------------------------------------------------------------
// Gates G1 + G2 — the dyadic-exact falsifier
// ---------------------------------------------------------------------------

fn gate_dyadic() {
    // d = 4, k = [0.5; 4] — exact unit-norm dyadic key. Every fixture value
    // dyadic; f64 arithmetic exact throughout (mantissas ≤ 2^49 at C ≤ 8).
    const D: usize = 4;
    let k: Vec<f64> = vec![0.5; D];
    let v: Vec<f64> = vec![0.75, -1.5, 2.0, -3.0];
    let beta = 0.25_f64;
    let decay = 0.5_f64;
    let mut s0 = vec![0.0_f64; D * D];
    for r in 0..D {
        for c in 0..D {
            s0[r * D + c] = 0.5 * ((r * D + c + 1) as f64);
        }
    }

    let mut failures = 0_usize;
    for &c_steps in &[2_usize, 4, 8] {
        // Decay-only (v = 0): naive jump must be bit-identical to the scan.
        let mut scan_state = s0.clone();
        let zero_v = vec![0.0_f64; D];
        gdn_scan(&mut scan_state, &k, &zero_v, beta, decay, c_steps, D, D);
        let mut jump_state = s0.clone();
        gdn_naive_jump(&mut jump_state, &k, &zero_v, beta, decay, c_steps, D, D);
        if scan_state
            .iter()
            .zip(&jump_state)
            .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            failures += 1;
            eprintln!("G1 FAIL decay-only C={c_steps}: composed decay parity is NOT bit-identical");
        }

        // Full write: the closed-form jump must be bit-identical to the scan.
        let mut scan_state = s0.clone();
        gdn_scan(&mut scan_state, &k, &v, beta, decay, c_steps, D, D);
        let mut jump_state = s0.clone();
        gdn_jump_closed(&mut jump_state, &k, &v, beta, decay, c_steps, D, D);
        if scan_state
            .iter()
            .zip(&jump_state)
            .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            failures += 1;
            eprintln!(
                "G1 FAIL closed-form C={c_steps}: the closed-form write composition is NOT bit-identical"
            );
        }

        // Comparator canary: the NAIVE write arm must differ (else the gate
        // above is blind). Exact arithmetic ⇒ the algebraic gap always shows.
        let mut jump_state = s0.clone();
        gdn_naive_jump(&mut jump_state, &k, &v, beta, decay, c_steps, D, D);
        if !scan_state
            .iter()
            .zip(&jump_state)
            .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            failures += 1;
            eprintln!("G1 CANARY FAIL C={c_steps}: naive arm indistinguishable — comparator blind");
        }
    }

    // G2: the identity arm — naive jump at C = 1 IS one step.
    let mut scan_state = s0.clone();
    gdn_scan(&mut scan_state, &k, &v, beta, decay, 1, D, D);
    let mut jump_state = s0.clone();
    gdn_naive_jump(&mut jump_state, &k, &v, beta, decay, 1, D, D);
    if scan_state
        .iter()
        .zip(&jump_state)
        .any(|(a, b)| a.to_bits() != b.to_bits())
    {
        failures += 1;
        eprintln!("G2 FAIL: the C=1 identity arm is not bit-identical");
    }

    if failures > 0 {
        eprintln!(
            "\ni1304: GATE FAILED ({failures} arm(s)) — the closed-form claim is wrong at \
             the root; demote per the issue's falsifier law, never fix a tolerance."
        );
        std::process::exit(1);
    }
    println!(
        "G1 PASS  dyadic bit-identity (decay-only + closed-form write), C ∈ {{2,4,8}} + canary"
    );
    println!("G2 PASS  identity arm C=1 bit-identical (the corpus rule's c_eff=1 carve-out)");
}

// ---------------------------------------------------------------------------
// A1/A1b/A2 — f64 envelopes
// ---------------------------------------------------------------------------

fn arm_a1_a2() {
    const D: usize = 16;
    let betas = [0.05_f64, 0.1, 0.25, 0.5, 0.75, 0.9];
    let decays = [0.9_f64, 0.99, 0.999, 0.9999];
    let cs = [2_usize, 4, 8];
    let seeds = 8_u64;

    println!(
        "\nA1  naive-jump f64 envelope (rel L2 vs scan; max over {seeds} seeds) — the naive gap is the scalar β_eff − β·u"
    );
    println!("    beta   decay     C=2        C=4        C=8      | A2 closed-form worst");
    let mut a2_worst = 0.0_f64;
    let mut a2_cell = (0.0_f64, 0.0_f64, 0_usize);
    for &beta in &betas {
        for &decay in &decays {
            let mut worst = [0.0_f64; 3];
            for seed in 0..seeds {
                let mut rng = Rng::new(0x1304_0000 + seed);
                let k = rng.unit_vec(D);
                let v: Vec<f64> = (0..D).map(|_| rng.norm()).collect();
                let s0: Vec<f64> = (0..D * D).map(|_| rng.norm() * 0.1).collect();
                for (ci, &c_steps) in cs.iter().enumerate() {
                    let mut sc = s0.clone();
                    gdn_scan(&mut sc, &k, &v, beta, decay, c_steps, D, D);
                    let mut na = s0.clone();
                    gdn_naive_jump(&mut na, &k, &v, beta, decay, c_steps, D, D);
                    let e = rel_err(&na, &sc);
                    if e > worst[ci] {
                        worst[ci] = e;
                    }
                    let mut cl = s0.clone();
                    gdn_jump_closed(&mut cl, &k, &v, beta, decay, c_steps, D, D);
                    let ce = rel_err(&cl, &sc);
                    if ce > a2_worst {
                        a2_worst = ce;
                        a2_cell = (beta, decay, c_steps);
                    }
                }
            }
            println!(
                "    {:.2}   {:.4}  {:>9.3e}  {:>9.3e}  {:>9.3e}",
                beta, decay, worst[0], worst[1], worst[2]
            );
        }
    }
    println!(
        "A2  closed-form jump worst rel err {a2_worst:.3e} at (β={:.2}, a={:.4}, C={}) \
         — modelless-exact (f64 rounding floor)",
        a2_cell.0, a2_cell.1, a2_cell.2
    );
    if a2_worst > 1e-12 {
        eprintln!(
            "A2 FAIL: closed-form error {a2_worst:.3e} > 1e-12 — composition bug, not rounding"
        );
        std::process::exit(1);
    }

    // A1b: decay-only f64 RANDOM arm — pure float-association rounding,
    // disclosed in ULP-relative terms; never claimed exact.
    let mut worst = 0.0_f64;
    for seed in 0..seeds {
        let mut rng = Rng::new(0x1304_b000 + seed);
        let k = rng.unit_vec(D);
        let zero_v = vec![0.0_f64; D];
        let beta = rng.range(0.05, 0.95);
        let decay = rng.range(0.9, 0.9999);
        let s0: Vec<f64> = (0..D * D).map(|_| rng.norm() * 0.1).collect();
        let mut sc = s0.clone();
        gdn_scan(&mut sc, &k, &zero_v, beta, decay, 8, D, D);
        let mut na = s0.clone();
        gdn_naive_jump(&mut na, &k, &zero_v, beta, decay, 8, D, D);
        worst = worst.max(rel_err(&na, &sc));
    }
    println!(
        "A1b decay-only f64 random arm: worst rel {worst:.3e} — float ASSOCIATION rounding \
         only (exact-arithmetic parity is G1's bit-identity; this arm is the disclosure row)"
    );
}

// ---------------------------------------------------------------------------
// A3 — the c_eff sweep + the two-gap decomposition
// ---------------------------------------------------------------------------

fn arm_a3() {
    const D: usize = 16;
    const C_STEPS: usize = 8;

    println!(
        "\nA3  the two-gap law at C={C_STEPS} — the folded step has ONE β where the exact advance needs TWO"
    );
    let cells = [
        ("fast-decay", 0.25_f64, 0.90_f64),
        ("mid", 0.10, 0.99),
        ("slow×strong", 0.90, 0.999),
        ("serving-class", 0.30, 0.995),
    ];
    for (name, beta, decay) in &cells {
        let mut u = 0.0_f64;
        let mut tu = 1.0_f64;
        for _ in 0..C_STEPS {
            u += tu;
            tu *= decay * (1.0 - beta);
        }
        let beta_u = beta * u;
        let beta_eff_c = 1.0 - (1.0 - beta).powf(C_STEPS as f64);
        let c_star = (1.0 - beta_u).ln() / (1.0 - beta).ln();

        let mut rng = Rng::new(0x1304_a300);
        let k = rng.unit_vec(D);
        let v: Vec<f64> = (0..D).map(|_| rng.norm()).collect();
        let s0: Vec<f64> = (0..D * D).map(|_| rng.norm() * 0.1).collect();
        let mut sc = s0.clone();
        gdn_scan(&mut sc, &k, &v, *beta, *decay, C_STEPS, D, D);

        // naive: c = C — projection gap zeroed, write gap remains.
        let mut na_c = s0.clone();
        gdn_step(
            &mut na_c,
            &k,
            &v,
            beta_eff_c,
            pow_seq(*decay, C_STEPS),
            D,
            D,
        );
        let naive_err = rel_err(&na_c, &sc);
        // c*: write gap zeroed (β_eff(c*) = β·u), projection gap remains.
        let beta_eff_star = beta_u;
        let mut na_star = s0.clone();
        gdn_step(
            &mut na_star,
            &k,
            &v,
            beta_eff_star,
            pow_seq(*decay, C_STEPS),
            D,
            D,
        );
        let star_err = rel_err(&na_star, &sc);
        // A2's direct pass: both weights separately — the exact jump.
        let mut cl = s0.clone();
        gdn_jump_closed(&mut cl, &k, &v, *beta, *decay, C_STEPS, D, D);
        let closed_err = rel_err(&cl, &sc);
        println!(
            "    {:<13} β·u={:.4} (β_eff(C)={:.4}) | at c=C {:.3e} (write gap)  at c*={:.2} {:.3e} (proj gap)  direct {:.3e}",
            name, beta_u, beta_eff_c, naive_err, c_star, star_err, closed_err
        );
    }
    println!(
        "    reading: c=C and c* each zero ONE gap; the residuals ARE the other gap. No \
         single c_eff is exact — the exact jump carries the two weights separately \
         (the direct pass, ≈1e-16 here). The source's two trained corrections \
         (beta_bias, v_scale) map onto the same two weights; their real burden is \
         the varying-(k,v) case (A5), not this constant-gate math."
    );
}

// ---------------------------------------------------------------------------
// A4 — f32 serving class via the REAL kernel (32 heads × 128 × 128)
// ---------------------------------------------------------------------------

fn arm_a4() {
    const H: usize = 32;
    const KD: usize = 128;
    const VD: usize = 128;
    const C: usize = 8;
    let beta = 0.3_f64;
    let decay = 0.995_f64;

    // Fixture in f64, cast to f32, cast BACK to f64 — the oracle runs on the
    // f32-rounded values so input rounding cancels from every comparison.
    let mut rng = Rng::new(0x1304_a400);
    let mut k64: Vec<f64> = Vec::with_capacity(H * KD);
    for _ in 0..H {
        k64.extend(rng.unit_vec(KD));
    }
    let v64: Vec<f64> = (0..H * VD).map(|_| rng.norm()).collect();
    let s64: Vec<f64> = (0..H * VD * KD).map(|_| rng.norm() * 0.1).collect();
    let cast = |x: &[f64]| -> Vec<f32> { x.iter().map(|&v| v as f32).collect() };
    let k32 = cast(&k64);
    let v32 = cast(&v64);
    let s32_0 = cast(&s64);
    // oracle inputs = f32-rounded values, arithmetic f64
    let k_o: Vec<f64> = k32.iter().map(|&x| x as f64).collect();
    let v_o: Vec<f64> = v32.iter().map(|&x| x as f64).collect();
    let s_o: Vec<f64> = s32_0.iter().map(|&x| x as f64).collect();

    let beta32 = beta as f32;
    let decay32 = decay as f32;
    // folded gates in f32, sequential multiplication (the scan's own
    // association; the serving lane folds these per head).
    let a_eff32 = {
        let mut acc = decay32;
        for _ in 1..C {
            acc *= decay32;
        }
        acc
    };
    let beta_eff32 = 1.0_f32 - {
        let mut acc = 1.0_f32 - beta32;
        for _ in 1..C {
            acc *= 1.0_f32 - beta32;
        }
        acc
    };

    // Oracle: f64 scan.
    let mut oracle = s_o.clone();
    for h in 0..H {
        let off_s = h * VD * KD;
        let off_kv = h * KD;
        let off_v = h * VD;
        gdn_scan(
            &mut oracle[off_s..off_s + VD * KD],
            &k_o[off_kv..off_kv + KD],
            &v_o[off_v..off_v + VD],
            beta,
            decay,
            C,
            VD,
            KD,
        );
    }

    // f32 arms via the REAL kernel: `steps` = C for the scan, 1 for the jump.
    let run_real = |init: &[f32], b: &[f32], g: &[f32], vv: &[f32], steps: usize| -> Vec<f32> {
        let mut state = init.to_vec();
        let mut output = vec![0.0_f32; H * VD];
        let mut kv_mem = vec![0.0_f32; VD];
        let mut delta = vec![0.0_f32; VD];
        let q = vec![0.0_f32; H * KD]; // output read is not under test
        for _ in 0..steps {
            gated_deltanet_step_inplace(
                &q,
                &k32,
                vv,
                &mut state,
                b,
                g,
                H,
                KD,
                VD,
                &mut output,
                &mut kv_mem,
                &mut delta,
            );
        }
        state
    };
    let scan32 = run_real(&s32_0, &[beta32; H], &[decay32; H], &v32, C);
    // f32 naive jump: ONE kernel call with folded gates.
    let naive32 = run_real(&s32_0, &[beta_eff32; H], &[a_eff32; H], &v32, 1);

    // f32 closed-form jump: the direct pass (generic fn at f32).
    let mut closed32 = s32_0.clone();
    for h in 0..H {
        let off_s = h * VD * KD;
        let off_kv = h * KD;
        let off_v = h * VD;
        gdn_jump_closed(
            &mut closed32[off_s..off_s + VD * KD],
            &k32[off_kv..off_kv + KD],
            &v32[off_v..off_v + VD],
            beta32,
            decay32,
            C,
            VD,
            KD,
        );
    }

    let oracle_ref = &oracle;
    let err = |st: &[f32]| -> f64 {
        let sum: f64 = st
            .iter()
            .zip(oracle_ref)
            .map(|(&x, &y)| {
                let d = x as f64 - y;
                d * d
            })
            .sum();
        let den: f64 = oracle_ref.iter().map(|y| y * y).sum::<f64>().sqrt();
        sum.sqrt() / den
    };
    let e_scan = err(&scan32);
    let e_naive = err(&naive32);
    let e_closed = err(&closed32);
    println!(
        "\nA4  f32 serving class (H={H}, d={KD}, C={C}, β={beta}, a={decay}) — vs f64 oracle on f32-rounded inputs"
    );
    println!(
        "    f32 scan (real kernel)   rel {:.3e}   ← the kernel's own drift floor",
        e_scan
    );
    println!(
        "    f32 naive jump (1 call)  rel {:.3e}   ← the β_eff(C) − β·u gap at this cell",
        e_naive
    );
    println!("    f32 closed-form (1 pass) rel {:.3e}", e_closed);
    // The closed form must sit at the scan's own floor (algebra adds nothing
    // beyond rounding); the naive arm must be clearly worse.
    let bar = (2.0 * e_scan).max(1e-5);
    if e_closed > bar {
        eprintln!(
            "A4 FAIL: closed-form f32 rel {e_closed:.3e} > bar {bar:.3e} (2× the scan floor)"
        );
        std::process::exit(1);
    }
    println!(
        "    verdict: closed-form ≈ scan floor (PASS, bar {bar:.3e}); naive {:.1}× worse than the floor",
        e_naive / e_scan.max(1e-30)
    );
}

// ---------------------------------------------------------------------------
// A5 — varying-gates blocks (the serving reality)
// ---------------------------------------------------------------------------

fn arm_a5() {
    const D: usize = 16;
    const BLOCKS: usize = 32;
    println!(
        "\nA5  varying-gates blocks (per-step random β/a/k/v; naive composition; f64; {BLOCKS} blocks)"
    );
    println!("    C    last-write (med / p95 / max)        mean-write (med / p95 / max)");
    for &c_steps in &[2_usize, 4, 8] {
        let mut errs_last = Vec::with_capacity(BLOCKS);
        let mut errs_mean = Vec::with_capacity(BLOCKS);
        for blk in 0..BLOCKS {
            let mut rng = Rng::new(0x1305_0000 + 1000 * c_steps as u64 + blk as u64);
            let s0: Vec<f64> = (0..D * D).map(|_| rng.norm() * 0.1).collect();
            let mut gates = Vec::with_capacity(c_steps);
            for _ in 0..c_steps {
                let k = rng.unit_vec(D);
                let v: Vec<f64> = (0..D).map(|_| rng.norm()).collect();
                gates.push((rng.range(0.05, 0.95), rng.range(0.9, 0.9999), k, v));
            }
            // scan
            let mut sc = s0.clone();
            for (b, g, k, v) in &gates {
                gdn_step(&mut sc, k, v, *b, *g, D, D);
            }
            // naive composition: a_eff = ∏ a_i; β_eff = 1 − ∏(1−β_i); write (k_w, v_w)
            let compose = |write: &[f64], kw: &[f64]| -> Vec<f64> {
                let mut a_eff = 1.0_f64;
                let mut om = 1.0_f64;
                for (b, g, _, _) in &gates {
                    a_eff *= *g;
                    om *= 1.0 - *b;
                }
                let beta_eff = 1.0 - om;
                let mut na = s0.clone();
                gdn_step(&mut na, kw, write, beta_eff, a_eff, D, D);
                na
            };
            let (_, _, kl, vl) = gates.last().unwrap();
            let na_last = compose(vl, kl);
            let mut v_mean = vec![0.0_f64; D];
            for (_, _, _, v) in &gates {
                for (m, x) in v_mean.iter_mut().zip(v) {
                    *m += x / gates.len() as f64;
                }
            }
            let km = {
                let mut acc = vec![0.0_f64; D];
                for (_, _, k, _) in &gates {
                    for (m, x) in acc.iter_mut().zip(k) {
                        *m += x / gates.len() as f64;
                    }
                }
                let nrm: f64 = acc.iter().map(|x| x * x).sum::<f64>().sqrt();
                for x in acc.iter_mut() {
                    *x /= nrm;
                }
                acc
            };
            let na_mean = compose(&v_mean, &km);
            errs_last.push(rel_err(&na_last, &sc));
            errs_mean.push(rel_err(&na_mean, &sc));
        }
        let show = |mut e: Vec<f64>| -> String {
            e.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = e[e.len() / 2];
            let p95 = e[(e.len() as f64 * 0.95) as usize];
            let max = *e.last().unwrap();
            format!("{:.3e} / {:.3e} / {:.3e}", med, p95, max)
        };
        println!(
            "    {:<2}   {}   {}",
            c_steps,
            show(errs_last),
            show(errs_mean)
        );
    }
    println!(
        "    reading: under varying gates the composition loses its exactness — the \
         residual is the trained-corrections' burden in the source; a modelless \
         serving lane must bound it (never claim the constant-gate exactness here)."
    );
}

// ---------------------------------------------------------------------------
// --latency — quiet box only
// ---------------------------------------------------------------------------

fn loadavg_1m() -> Option<f64> {
    let out = std::process::Command::new("uptime").output().ok()?;
    let s = String::from_utf8_lossy(&out.stdout);
    // "... load averages: 1.23 4.56 7.89 ..." (macOS) / "load average: 1.23," (Linux)
    let idx = s.find("load average")?;
    let tail = &s[idx..];
    let first = tail
        .split(':')
        .nth(1)?
        .split_whitespace()
        .next()?
        .trim_end_matches(',')
        .to_string();
    first.parse::<f64>().ok()
}

fn arm_latency() {
    const H: usize = 32;
    const KD: usize = 128;
    const VD: usize = 128;
    const C: usize = 8;
    const ITERS: usize = 400;

    if let Some(load) = loadavg_1m() {
        if load > 6.0 {
            eprintln!(
                "REFUSE — 1m load average {load:.2} > 6.0 (the bench_preflight ceiling); \
                 run --latency on a quiet box and quote a PROVENANCE line in the record."
            );
            std::process::exit(2);
        }
        println!("--latency box: 1m load average {load:.2}");
    } else {
        eprintln!(
            "--latency: could not read the load average — refusing (never quote a wall number blind)"
        );
        std::process::exit(2);
    }

    let mut rng = Rng::new(0x1304_1a7e);
    let mut k32: Vec<f32> = Vec::with_capacity(H * KD);
    for _ in 0..H {
        let k = rng.unit_vec(KD);
        k32.extend(k.iter().map(|&x| x as f32));
    }
    let v32: Vec<f32> = (0..H * VD).map(|_| rng.norm() as f32).collect();
    let s0: Vec<f32> = (0..H * VD * KD)
        .map(|_| (rng.norm() * 0.1) as f32)
        .collect();
    let q = vec![0.0_f32; H * KD];
    let beta32 = 0.3_f32;
    let decay32 = 0.995_f32;
    let c_steps = C;
    let a_eff = {
        let mut acc = decay32;
        for _ in 1..c_steps {
            acc *= decay32;
        }
        acc
    };
    let beta_eff = 1.0_f32 - {
        let mut acc = 1.0_f32 - beta32;
        for _ in 1..c_steps {
            acc *= 1.0_f32 - beta32;
        }
        acc
    };

    let mut checksum = 0.0_f64;
    let mut t_scan = f64::INFINITY;
    let mut t_naive = f64::INFINITY;
    let mut t_closed = f64::INFINITY;
    let mut kv_mem = vec![0.0_f32; VD];
    let mut delta = vec![0.0_f32; VD];
    let mut output = vec![0.0_f32; H * VD];
    let betas = vec![beta32; H];
    let decays = vec![decay32; H];
    let a_effs = vec![a_eff; H];
    let beta_effs = vec![beta_eff; H];

    for _ in 0..3 {
        // scan: C kernel calls
        let mut st = s0.clone();
        let t0 = std::time::Instant::now();
        for _ in 0..ITERS {
            for _ in 0..c_steps {
                gated_deltanet_step_inplace(
                    &q,
                    &k32,
                    &v32,
                    &mut st,
                    &betas,
                    &decays,
                    H,
                    KD,
                    VD,
                    &mut output,
                    &mut kv_mem,
                    &mut delta,
                );
            }
            checksum += output[0] as f64;
        }
        t_scan = t_scan.min(t0.elapsed().as_secs_f64());

        // naive jump: ONE kernel call with folded gates
        let mut st = s0.clone();
        let t0 = std::time::Instant::now();
        for _ in 0..ITERS {
            gated_deltanet_step_inplace(
                &q,
                &k32,
                &v32,
                &mut st,
                &beta_effs,
                &a_effs,
                H,
                KD,
                VD,
                &mut output,
                &mut kv_mem,
                &mut delta,
            );
            checksum += output[0] as f64;
        }
        t_naive = t_naive.min(t0.elapsed().as_secs_f64());

        // closed-form jump: one direct pass per head (generic fn at f32)
        let mut st = s0.clone();
        let t0 = std::time::Instant::now();
        for _ in 0..ITERS {
            for h in 0..H {
                let off_s = h * VD * KD;
                let off_kv = h * KD;
                let off_v = h * VD;
                gdn_jump_closed(
                    &mut st[off_s..off_s + VD * KD],
                    &k32[off_kv..off_kv + KD],
                    &v32[off_v..off_v + VD],
                    beta32,
                    decay32,
                    c_steps,
                    VD,
                    KD,
                );
            }
            checksum += st[0] as f64;
        }
        t_closed = t_closed.min(t0.elapsed().as_secs_f64());
    }

    println!(
        "--latency (H={H} d={KD} C={c_steps}, {ITERS} iters, best of 3; checksum {checksum:.3e} consumed):"
    );
    println!(
        "    scan  ({} kernel calls)  {:>8.2} ms/run   {:>6.1} µs/call-equiv",
        c_steps,
        t_scan * 1e3,
        t_scan / (ITERS as f64) * 1e6
    );
    println!(
        "    naive (1 kernel call)   {:>8.2} ms/run   speedup vs scan {:.2}×",
        t_naive * 1e3,
        t_scan / t_naive
    );
    println!(
        "    closed (1 direct pass)  {:>8.2} ms/run   speedup vs scan {:.2}×",
        t_closed * 1e3,
        t_scan / t_closed
    );
}

fn main() {
    let latency = std::env::args().any(|a| a == "--latency");
    println!("i1304 — GDN closed-form jump-step POC (riir-infer; nefon PHOTON pin 19af3c85d)");
    gate_dyadic();
    arm_a1_a2();
    arm_a3();
    arm_a4();
    arm_a5();
    if latency {
        arm_latency();
    } else {
        println!(
            "\n(no --latency: timing rows skipped — correctness lane only; run on a quiet box for the cell)"
        );
    }
    println!("\nDONE — gates green; envelope rows above feed the i1304 verdict record.");
}
