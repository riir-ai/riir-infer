//! Issue 1320 T1 gates — the unembedding-cache census fixture battery.
//! Whole-file cfg protects the count (the green-zero law: without the
//! feature this file compiles to an empty binary and exits 0 having run
//! nothing); the required-features Cargo row protects the reader.
//! `run_self_test()` is the SAME source the bin's `--self-test` posture
//! drives (the fixture-module pattern — one verdict, two media).

#![cfg(feature = "unembed_cache_census")]

#[test]
fn self_test_gates_pass() {
    let n = riir_infer_core::unembed_cache_census::run_self_test();
    assert_eq!(n, 6, "the fixture battery's gate count moved");
}
