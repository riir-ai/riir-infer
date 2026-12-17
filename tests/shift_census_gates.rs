//! The shift-census fixture gates (Issue 1324 T1a, `shift_census`).
//!
//! Executes the hermetic battery (`run_all`) and asserts every gate passed.
//! Count floors: the battery currently carries 8 corpus-side gates; the
//! needle-builder gates ride the real-cell tokenizer posture (a fixture
//! build has no tokenizer) and are asserted in the bin cell, not here —
//! this file pins the corpus-side count so a silently-shrinking battery
//! reds (the green-zero law).

use riir_infer_core::deltanet::shift_census_fixture::{run_all, GateResult};

/// The pinned minimum gate count — the battery must never shrink silently.
const MIN_GATES: usize = 9;

fn assert_all_pass(gates: &[GateResult]) {
    let failed: Vec<&GateResult> = gates.iter().filter(|g| !g.ok).collect();
    for g in &failed {
        eprintln!("FAIL {} — {}", g.name, g.detail);
    }
    assert!(
        failed.is_empty(),
        "shift_census fixture battery: {} of {} gates FAILED",
        failed.len(),
        gates.len()
    );
}

#[test]
fn shift_census_swap_machinery_battery_all_pass() {
    let gates = run_all().expect("battery runs");
    assert!(
        gates.len() >= MIN_GATES,
        "shift_census battery shrank: {} gates < floor {MIN_GATES}",
        gates.len()
    );
    assert_all_pass(&gates);
}

#[test]
fn shift_census_gate_names_are_stable() {
    // The named gates the issue record cites — a rename here is a record
    // break (the names are the receipt).
    let gates = run_all().expect("battery runs");
    let names: Vec<&str> = gates.iter().map(|g| g.name).collect();
    for expected in [
        "determinism_double_run",
        "fresh_shift_invariance",
        "consumed_is_previous",
        "score_pass_recompute",
        "disarm_inert",
        "deltanet_arm_refuses",
        "shift_moves_logits",
        "nll_axis_live",
        "run_census_end_to_end",
    ] {
        assert!(
            names.contains(&expected),
            "shift_census gate '{expected}' missing from the battery (names: {names:?})"
        );
    }
}
