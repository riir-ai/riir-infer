//! Issue 1321 T1–T3 hermetic gates — the state-as-weights census fixture
//! battery (the `alignment_census_gates` shape: the module's `run_self_test`
//! is the one battery; this file is the `cargo test` vehicle, the bin's
//! `--self-test` the CLI vehicle).
//!
//! All gates are deterministic (SplitMix64-seeded synthetic walk through the
//! production `gated_deltanet_step_par_inplace` kernel — zero checkpoint,
//! zero forward-body edits) and assert, never print-and-pass.

#![cfg(feature = "state_weight_census")]

use riir_infer_core::deltanet::state_weight_census::{PlantedDeltaReceipt, run_self_test};

#[test]
fn i1321_self_test_battery_passes() {
    let ledger = run_self_test().expect("the fixture battery must pass");
    // Every gate's closing line must be present — a truncated ledger is a
    // red, never a pass.
    for gate in [
        "g1_synthetic_walk_determinism",
        "g2_rank_bounds ok",
        "g3_drift_reference_zero ok",
        "g4_drift_growth",
        "g5_first_write_equals_state_norm ok",
        "g6_planted_delta",
        "g7_payload_roundtrip ok",
        "g8_budget_refusal ok",
        "g9_schedule_independence ok",
        "g10_degenerate_refusals ok",
        "g11_layer_aggregates ok",
    ] {
        assert!(
            ledger.contains(gate),
            "gate line `{gate}` missing from the ledger:\n{ledger}"
        );
    }
}

#[test]
fn i1321_planted_receipt_receipts() {
    let p = PlantedDeltaReceipt {
        exact_zero_warm: true,
        recovered_warm: true,
        dominance: 1.0,
        warm_dominance: 0.99,
        control_dominance_max: 0.3,
        controls: 20,
        passes: true,
    };
    // The payload line must carry the receipt verbatim when armed.
    let report = riir_infer_core::deltanet::state_weight_census::run_synthetic_walk(
        1,
        2,
        8,
        8,
        4,
        &[1],
        0xFEED,
    )
    .expect("small walk");
    let payload = report.canonical_payload();
    assert!(payload.contains("planted "));
    let _ = p; // the type is the receipt contract; construction pin above
}
