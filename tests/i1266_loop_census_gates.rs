//! i1266 — the census runner's measurement-math gates (the G1
//! runner-side fixtures over `dory::spectra`'s loop-census helpers).
//!
//! katgpt-core's `loop_acceptance_census` module carries its own G1
//! battery (hand-exact TV, the acceptance-simulation band, schedule
//! determinism — katgpt-rs `bb2d5f627`). This battery covers the
//! runner-side half the capture hands us: f64 mass vectors, not logits.
//!
//! - the `tv_masses` ≡ `tv_from_logits` identity over softmax inputs;
//! - `tv_masses` edge laws (identical = exactly 0; disjoint one-hot = 1;
//!   the NaN refusals);
//! - `kl_masses` hand case + the q=0/+inf and p=0/contributes-0 laws;
//! - the geometric run-length model hand cases + guards.

use katgpt_core::loop_acceptance_census::tv_from_logits;
use riir_infer_core::dory::self_spec::softmax_f64_into;
use riir_infer_core::dory::spectra::{geometric_run_len, kl_masses, tv_masses};

/// Deterministic pseudo-random f32 logits (an LCG, the examples' law —
/// never an unseeded draw).
fn lcg_logits(seed: u64, len: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = (s >> 11) as f64 / (1u64 << 53) as f64;
            (u * 12.0 - 6.0) as f32
        })
        .collect()
}

#[test]
fn tv_masses_matches_tv_from_logits_over_softmax_inputs() {
    for seed in 1u64..=8 {
        let lp = lcg_logits(seed, 64);
        let lq = lcg_logits(seed.wrapping_add(0x5EED), 64);
        let mut p = vec![0.0f64; 64];
        let mut q = vec![0.0f64; 64];
        softmax_f64_into(&lp, 1.0, &mut p);
        softmax_f64_into(&lq, 1.0, &mut q);
        let from_logits = tv_from_logits(&lp, &lq);
        let from_masses = tv_masses(&p, &q);
        assert!(
            (from_logits - from_masses).abs() < 1e-12,
            "seed {seed}: tv_from_logits {from_logits} vs tv_masses {from_masses}"
        );
    }
}

#[test]
fn tv_masses_edges_identical_zero_disjoint_one_and_nan_refusals() {
    let p = [0.25, 0.5, 0.25];
    assert_eq!(tv_masses(&p, &p), 0.0, "identical masses are exactly 0");
    let q = [1.0, 0.0, 0.0];
    assert_eq!(tv_masses(&p, &q), 0.75, "half the L1 mass, hand-computed");
    let one_hot_p = [1.0, 0.0];
    let one_hot_q = [0.0, 1.0];
    assert_eq!(tv_masses(&one_hot_p, &one_hot_q), 1.0, "disjoint one-hot saturates");
    assert!(tv_masses(&p, &[0.1, 0.2]).is_nan(), "length mismatch is NaN");
    assert!(tv_masses(&[], &[]).is_nan(), "empty is NaN");
    assert!(
        tv_masses(&[0.5, f64::NAN], &[0.5, 0.5]).is_nan(),
        "a non-finite mass is NaN (diverged reads diverged)"
    );
}

#[test]
fn kl_masses_hand_case_and_edge_laws() {
    let p = [0.5, 0.5];
    let q = [0.25, 0.75];
    let want = 0.5f64 * (0.5f64 / 0.25f64).ln() + 0.5f64 * (0.5f64 / 0.75f64).ln();
    let got = kl_masses(&p, &q);
    assert!(
        (got - want).abs() < 1e-12,
        "hand case: got {got}, want {want}"
    );
    // KL(p‖p) = 0 exactly (each ratio is 1, ln 1 = 0).
    assert_eq!(kl_masses(&p, &p), 0.0);
    // A zero-mass reference bucket contributes nothing.
    let pz = [1.0, 0.0];
    let qz = [0.5, 0.5];
    assert!(
        (kl_masses(&pz, &qz) - 2.0f64.ln()).abs() < 1e-12,
        "p=0 bucket contributes 0: got {}",
        kl_masses(&pz, &qz)
    );
    // A proposal that cannot cover a supported bucket is +inf.
    let qi = [0.0, 1.0];
    assert_eq!(kl_masses(&pz, &qi), f64::INFINITY);
    assert!(kl_masses(&p, &[0.5]).is_nan(), "length mismatch is NaN");
    assert!(
        kl_masses(&[0.5, f64::INFINITY], &[0.5, 0.5]).is_nan(),
        "a non-finite mass is NaN"
    );
}

#[test]
fn geometric_run_len_hand_cases_and_guards() {
    assert_eq!(geometric_run_len(0.5, 1), 0.5);
    assert!(
        (geometric_run_len(0.5, 4) - 15.0 / 16.0).abs() < 1e-12,
        "0.5·(1−1/16)/0.5 = 15/16, got {}",
        geometric_run_len(0.5, 4)
    );
    assert_eq!(geometric_run_len(1.0, 3), 3.0, "a == 1 reads exactly n");
    assert_eq!(geometric_run_len(0.0, 5), 0.0);
    assert_eq!(geometric_run_len(-1.0, 5), 0.0);
    assert!(geometric_run_len(f64::NAN, 4).is_nan());
    assert!(geometric_run_len(f64::INFINITY, 4).is_nan());
    // Monotone in n at a fixed a ∈ (0,1), and bounded by n.
    let mut prev = 0.0;
    for n in 1..=16usize {
        let v = geometric_run_len(0.3, n);
        assert!(v > prev, "run length must grow with n at fixed a");
        assert!(v <= n as f64, "run length is capped at n");
        prev = v;
    }
}
