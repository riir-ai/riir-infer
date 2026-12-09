//! Issue 1268 item 1 — the TERNARY capture posture's gate battery
//! (`alignment_census_ternary`; the fixture module is the single home —
//! this target EXECUTES it, the bin's `--self-test` prints it). Gates:
//! T1 the 594 hook is a pure observer; T2 capture determinism ×2;
//! T3 layer differentiation + the KL prefix harvest; T4 the census
//! self-pair through the ternary posture; T5 the rotated-copy falsifier.
//! The green-zero law: this file is `#![cfg]`-gated and its
//! required-features row ships in the same commit (the P30 law).

#![cfg(feature = "alignment_census_ternary")]

#[test]
fn ternary_capture_posture_gates() {
    let n = riir_infer_core::alignment_census_fixture::ternary::run_all()
        .expect("ternary fixture battery");
    assert_eq!(
        n, 4,
        "the ternary battery is four gates (T1 observer, T2 determinism, T3 layers+KL, T4/T5 census) — a count drift means a gate was added without bumping this pin"
    );
}
