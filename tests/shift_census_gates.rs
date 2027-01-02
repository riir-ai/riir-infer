//! The shift-census fixture gates (Issue 1324 T1a, `shift_census`).
//!
//! Executes the hermetic batteries (`run_all` dense + `run_all_ternary`)
//! and asserts every gate passed. Count floors: the dense battery carries
//! 9 corpus-side gates and the ternary battery the same 9 over the packed
//! body (the ternary seam is T1a's completion half — its canaries must hold
//! hermetically too); the needle-builder gates ride the real-cell tokenizer
//! posture and are asserted in the bin cell, not here — this file pins the
//! counts so a silently-shrinking battery reds (the green-zero law).

use riir_infer_core::deltanet::shift_census_fixture::{GateResult, run_all, run_all_ternary};

/// The pinned minimum gate count per battery — neither may shrink silently.
const MIN_GATES: usize = 10;

fn assert_all_pass(gates: &[GateResult], label: &str) {
    let failed: Vec<&GateResult> = gates.iter().filter(|g| !g.ok).collect();
    for g in &failed {
        eprintln!("FAIL [{label}] {} — {}", g.name, g.detail);
    }
    assert!(
        failed.is_empty(),
        "shift_census {label} battery: {} of {} gates FAILED",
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
    assert_all_pass(&gates, "dense");
}

#[test]
fn shift_census_ternary_battery_all_pass() {
    let gates = run_all_ternary().expect("ternary battery runs");
    assert!(
        gates.len() >= MIN_GATES,
        "shift_census ternary battery shrank: {} gates < floor {MIN_GATES}",
        gates.len()
    );
    assert_all_pass(&gates, "ternary");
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
        "t1b_ladder_end_to_end",
        "t1c_needle_shift_engagement_canary",
        "t1c_unconverted_layers_bit_identical",
        "t1c_unshifted_tamper_refused",
        "t1c_armed_pass_moves_logits",
        "t1c_engine_consumed_matches_shifted",
    ] {
        assert!(
            names.contains(&expected),
            "shift_census gate '{expected}' missing from the battery (names: {names:?})"
        );
    }
}
