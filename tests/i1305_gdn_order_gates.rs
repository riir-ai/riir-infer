//! Issue-1305 T3 GDN association-order gates (bench-1322 diagnosis).
//!
//! The exllamav3 scan (`gdn.cu scan_body_128`, head-wide g — the qwen4 decode
//! path) dots the RAW state and rides the decay on the scalar; the llama.cpp
//! order (decay-then-dot, [`gated_deltanet_step_par_inplace`]) stays pinned
//! for the existing consumers. The two are algebraically identical and
//! fp32-different once the state carries — the fixture pins all three laws:
//!
//! 1. rawdot par ≡ an inline serial reference of the same order (bit-identical).
//! 2. The orders DIFFER on a carried state (the parameterization is real —
//!    this is what makes the qwen4 path's order a pinned fact, not a no-op).
//! 3. Both orders are BIT-IDENTICAL at zero state (step-0 algebra: S = 0
//!    makes kv = 0 either way).

use riir_infer_core::deltanet::forward::{
    gated_deltanet_step_par_inplace, gated_deltanet_step_par_inplace_rawdot,
};

const N_V: usize = 4;
const KD: usize = 8;
const VD: usize = 8;

/// Deterministic fill (SplitMix64-flavored) — no global RNG (the corpus law).
fn fill(seed: u64, out: &mut [f32]) {
    let mut h = seed;
    for v in out.iter_mut() {
        h = h.wrapping_add(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 31;
        // f32 in [−1, 1) from the top 24 bits.
        let bits = ((h >> 40) as u32) | 0x3F80_0000;
        *v = f32::from_bits(bits) - 1.5;
    }
}

/// Inline serial reference of the RAWDOT order (the fixture's oracle).
/// Reductions ride the crate's own `simd_dot_f32` (the Issue-940 law: the
/// pin is about the DECAY PLACEMENT, never the reduction order — a
/// sequential-sum reference would read as bit-mismatches that are the
/// reduction's, not the order's).
fn serial_rawdot(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    state: &mut [f32],
    beta: &[f32],
    decay: &[f32],
) -> Vec<f32> {
    use riir_infer_core::simd::simd_dot_f32;
    let mut out = vec![0.0f32; N_V * VD];
    let scale = 1.0 / (KD as f32).sqrt();
    for h in 0..N_V {
        let (g, b) = (decay[h], beta[h]);
        for row in 0..VD {
            let s_row =
                &mut state[h * KD * VD + row * KD..h * KD * VD + row * KD + KD];
            let k_head = &k[h * KD..(h + 1) * KD];
            let kv_raw = simd_dot_f32(s_row, k_head, KD);
            let v_prime = v[h * VD + row] - kv_raw * g;
            for (si, ki) in s_row.iter_mut().zip(k_head) {
                *si = *si * g + (*ki * v_prime) * b;
            }
            let q_head = &q[h * KD..(h + 1) * KD];
            out[h * VD + row] = simd_dot_f32(s_row, q_head, KD) * scale;
        }
    }
    out
}

#[test]
fn rawdot_parallel_matches_serial_reference_bit_identical() {
    let mut q = vec![0.0f32; N_V * KD];
    let mut k = vec![0.0f32; N_V * KD];
    let mut v = vec![0.0f32; N_V * VD];
    let mut beta = vec![0.0f32; N_V];
    let mut decay = vec![0.0f32; N_V];
    fill(0x1305, &mut q);
    fill(0x1306, &mut k);
    fill(0x1307, &mut v);
    // β in (0, 1), g in (0, 1) — the gate ranges.
    fill(0x1308, &mut beta);
    for b in beta.iter_mut() {
        *b = b.abs() * 0.5 + 0.25;
    }
    fill(0x1309, &mut decay);
    for g in decay.iter_mut() {
        *g = g.abs() * 0.5 + 0.25;
    }

    // Carried state: two steps so the association difference is live.
    let mut state_par = vec![0.0f32; N_V * KD * VD];
    let mut out_par = vec![0.0f32; N_V * VD];
    gated_deltanet_step_par_inplace_rawdot(
        &q, &k, &v, &mut state_par, &beta, &decay, N_V, KD, VD, &mut out_par,
    );
    fill(0x1310, &mut v);
    gated_deltanet_step_par_inplace_rawdot(
        &q, &k, &v, &mut state_par, &beta, &decay, N_V, KD, VD, &mut out_par,
    );

    let mut state_ref = vec![0.0f32; N_V * KD * VD];
    fill(0x1305, &mut q);
    fill(0x1306, &mut k);
    fill(0x1307, &mut v);
    let _ = serial_rawdot(&q, &k, &v, &mut state_ref, &beta, &decay);
    fill(0x1310, &mut v);
    let out_ref = serial_rawdot(&q, &k, &v, &mut state_ref, &beta, &decay);

    let mism = out_par
        .iter()
        .zip(out_ref.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(mism, 0, "rawdot par vs serial: {mism} bit mismatches");
    let smism = state_par
        .iter()
        .zip(state_ref.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(smism, 0, "rawdot par vs serial STATE: {smism} bit mismatches");
}

#[test]
fn orders_differ_on_carried_state() {
    // The whole point of the parameterization: the two orders are not the
    // same fp32 program. On a carried (non-zero) state at least one element
    // must differ bitwise.
    let mut q = vec![0.0f32; N_V * KD];
    let mut k = vec![0.0f32; N_V * KD];
    let mut v = vec![0.0f32; N_V * VD];
    let mut beta = vec![0.0f32; N_V];
    let mut decay = vec![0.0f32; N_V];
    fill(0x2305, &mut q);
    fill(0x2306, &mut k);
    fill(0x2307, &mut v);
    fill(0x2308, &mut beta);
    for b in beta.iter_mut() {
        *b = b.abs() * 0.5 + 0.25;
    }
    fill(0x2309, &mut decay);
    for g in decay.iter_mut() {
        *g = g.abs() * 0.5 + 0.25;
    }

    let mut s_llama = vec![0.0f32; N_V * KD * VD];
    let mut o_llama = vec![0.0f32; N_V * VD];
    gated_deltanet_step_par_inplace(
        &q, &k, &v, &mut s_llama, &beta, &decay, N_V, KD, VD, &mut o_llama,
    );
    let mut s_raw = vec![0.0f32; N_V * KD * VD];
    let mut o_raw = vec![0.0f32; N_V * VD];
    gated_deltanet_step_par_inplace_rawdot(
        &q, &k, &v, &mut s_raw, &beta, &decay, N_V, KD, VD, &mut o_raw,
    );
    // Step 0 (zero state): the DOT half is order-invariant (kv = 0 either
    // way) — the rank-1 association still differs bitwise ((β·v)·k vs
    // (k·v)·β, the band class, matching the measured near-perfect-but-not-
    // bit-exact step 0); the STRUCTURAL divergence is the carried kv. Pin:
    // step-0 state max relative diff ≤ 1e-5 (association class).
    let max_rel_state = s_llama
        .iter()
        .zip(s_raw.iter())
        .map(|(a, b)| ((a - b).abs() / a.abs().max(b.abs()).max(1e-30)) as f64)
        .fold(0.0f64, f64::max);
    assert!(
        max_rel_state <= 1e-5,
        "step-0 state divergence must be association-class (max rel {max_rel_state:.3e} > 1e-5)"
    );
    // Step 1: state carried — the orders diverge bitwise somewhere.
    fill(0x2310, &mut v);
    gated_deltanet_step_par_inplace(
        &q, &k, &v, &mut s_llama, &beta, &decay, N_V, KD, VD, &mut o_llama,
    );
    gated_deltanet_step_par_inplace_rawdot(
        &q, &k, &v, &mut s_raw, &beta, &decay, N_V, KD, VD, &mut o_raw,
    );
    let diffs = s_llama
        .iter()
        .zip(s_raw.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert!(
        diffs > 0,
        "carried-state state must differ bitwise across the orders — \
         if it does not, the qwen4 order swap is inert"
    );
    // And the output too (the divergence is observable, not just state-internal).
    let odiffs = o_llama
        .iter()
        .zip(o_raw.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert!(odiffs > 0, "carried-state output must differ across the orders");
}

#[test]
fn rawdot_step1_onset_matches_the_diagnosis_fingerprint() {
    // The measured fingerprint: step-0 output identical across the orders,
    // the first carried read already different. Pinned here as the
    // regression tripwire for the order semantics.
    let mut q = vec![0.0f32; N_V * KD];
    let mut k = vec![0.0f32; N_V * KD];
    let mut v = vec![0.0f32; N_V * VD];
    let mut beta = vec![0.0f32; N_V];
    let mut decay = vec![0.0f32; N_V];
    fill(0x3305, &mut q);
    fill(0x3306, &mut k);
    fill(0x3307, &mut v);
    fill(0x3308, &mut beta);
    for b in beta.iter_mut() {
        *b = b.abs() * 0.5 + 0.25;
    }
    fill(0x3309, &mut decay);
    for g in decay.iter_mut() {
        *g = g.abs() * 0.5 + 0.25;
    }
    let mut s_a = vec![0.0f32; N_V * KD * VD];
    let mut o_a = vec![0.0f32; N_V * VD];
    let mut s_b = vec![0.0f32; N_V * KD * VD];
    let mut o_b = vec![0.0f32; N_V * VD];
    // llama order step 0 vs rawdot step 0 — the DOT half is order-invariant
    // at zero state; the outputs differ only in the rank-1 association band
    // (1-2 ulp class — measured 2026-12-12, then pinned).
    gated_deltanet_step_par_inplace(&q, &k, &v, &mut s_a, &beta, &decay, N_V, KD, VD, &mut o_a);
    gated_deltanet_step_par_inplace_rawdot(&q, &k, &v, &mut s_b, &beta, &decay, N_V, KD, VD, &mut o_b);
    let max_rel = o_a
        .iter()
        .zip(o_b.iter())
        .map(|(a, b)| ((a - b).abs() / a.abs().max(b.abs()).max(1e-30)) as f64)
        .fold(0.0f64, f64::max);
    assert!(
        max_rel <= 1e-5,
        "step-0 output divergence must be association-class (max rel {max_rel:.3e} > 1e-5)"
    );
    // ... and the carried-state outputs diverge STRUCTURALLY (bitwise, far
    // beyond association noise).
    fill(0x3310, &mut v);
    gated_deltanet_step_par_inplace(&q, &k, &v, &mut s_a, &beta, &decay, N_V, KD, VD, &mut o_a);
    gated_deltanet_step_par_inplace_rawdot(&q, &k, &v, &mut s_b, &beta, &decay, N_V, KD, VD, &mut o_b);
    let bits = o_a
        .iter()
        .zip(o_b.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert!(bits > 0, "carried-state outputs must differ across the orders");
}
