//! The Issue-1270 target-geometry census gates: the planted-geometry
//! fixture battery (the same `run_all()` the `target-geometry-census
//! --self-test` bin posture drives). Zero forwards.
#![cfg(feature = "target_geometry_census")]

#[test]
fn fixture_battery_passes() {
    let n = riir_infer_core::target_geometry_census_fixture::run_all().expect("fixture battery");
    assert!(
        n >= 31,
        "the fixture battery must run its full arm set (F1-F10, 31 gates), ran {n}"
    );
}
