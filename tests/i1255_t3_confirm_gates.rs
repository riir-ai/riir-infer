//! Issue 1255 T3 — the confirmation decision layer's fixture gates
//! (`src/snmf_confirm.rs`). Dependency-free by design: synthetic tables,
//! known confirmations, every bar + floor + dedupe + determinism rule
//! exercised at fixture scale (the real pinned floor is exercised via a
//! wide synthetic table — no scaled constant is introduced, the gate
//! plays at the real `MIN_CONFIRMATIONS`).

use riir_infer_core::snmf_confirm::{
    run_confirm, Nominee, T3Verdict, BAR_A_VS_B, BAR_A_VS_C, BOOTSTRAP_RESAMPLES,
    MIN_CONFIRMATIONS, SplitMix64,
};

/// A small oracle over a fixed SwitchFound set.
fn oracle_of(found: &[Nominee]) -> impl Fn(Nominee) -> bool + '_ {
    let set: std::collections::BTreeSet<Nominee> = found.iter().copied().collect();
    move |n| set.contains(&n)
}

fn n(layer: u8, column: u32) -> Nominee {
    Nominee { layer, column }
}

/// Build a 4×50 unit table (200 candidates); the oracle covers the
/// first `hit_count` entries (call with the LARGEST arm's hit count).
/// The returned closure OWNS its set ('static).
fn table_200(hit_count: usize) -> (Vec<Nominee>, impl Fn(Nominee) -> bool) {
    let mut found = Vec::new();
    for l in 0..4u8 {
        for c in 0..50u32 {
            found.push(n(l, c));
        }
    }
    let set: std::collections::BTreeSet<Nominee> =
        found[..hit_count].iter().copied().collect();
    (found, move |x| set.contains(&x))
}

/// An arm of `total` nominees: the first `hits` table entries (hits) +
/// tail fillers (non-hits when `hits + fillers_needed <= 200`).
fn arm(found: &[Nominee], hits: usize, total: usize) -> Vec<Nominee> {
    let fill = total - hits;
    found[..hits]
        .iter()
        .chain(found[200 - fill..].iter())
        .copied()
        .collect()
}

/// The bars read the module constants verbatim (a pin drift is a gate
/// red, never a silent re-bar).
#[test]
fn bars_and_floor_are_the_pinned_constants() {
    assert_eq!(BAR_A_VS_B, 2.0);
    assert_eq!(BAR_A_VS_C, 1.25);
    assert_eq!(MIN_CONFIRMATIONS, 30);
    assert_eq!(BOOTSTRAP_RESAMPLES, 10_000);
}

/// Join correctness: densities count the oracle hits over the DEDUPED
/// set; the (d) control arm joins but carries no floor and never
/// decides.
#[test]
fn join_reads_deduped_densities() {
    let found = vec![n(0, 0), n(1, 2), n(2, 5)];
    let o = oracle_of(&found);
    // Arm (a): 4 nominees, one duplicate (first occurrence kept).
    let a = vec![n(0, 0), n(1, 2), n(0, 0), n(3, 1)];
    let b = vec![n(0, 1), n(1, 3)];
    let c = vec![n(2, 5), n(2, 6)];
    let d = vec![n(0, 7)];
    let out = run_confirm(&a, &b, &c, &d, &o, 0xD3ED);
    assert_eq!(out.a.nominees, 3, "dedupe collapses the repeat");
    assert_eq!(out.a.nominated, 4);
    assert_eq!(out.a.confirmed, 2, "n(0,0) + n(1,2) hit");
    assert!((out.a.density - 2.0 / 3.0).abs() < 1e-12);
    assert_eq!(out.b.confirmed, 0);
    assert_eq!(out.c.confirmed, 1);
    assert_eq!(out.d.confirmed, 0);
}

/// The floor rule at the PINNED constant: a deciding arm below 30
/// confirmations forces UNDECIDED even when the ratios would read.
#[test]
fn floor_forces_undecided_at_the_pinned_constant() {
    // Arm (a) is the largest-hits arm → the oracle covers its 100 hits.
    let (found, o) = table_200(100);
    let a = arm(&found, 100, 100);
    assert_eq!(a.iter().filter(|c| o(**c)).count(), 100);
    // Arm (b): 100 nominees, 15 hits — under the floor.
    let b = arm(&found, 15, 100);
    assert_eq!(b.len(), 100);
    assert_eq!(b.iter().filter(|c| o(**c)).count(), 15);
    // Arm (c): 100 nominees, 29 hits — also under (29 < 30).
    let c = arm(&found, 29, 100);
    assert_eq!(c.iter().filter(|x| o(**x)).count(), 29);
    let d = arm(&found, 0, 4);
    let out = run_confirm(&a, &b, &c, &d, &o, 0xF100);
    match &out.verdict {
        T3Verdict::Undecided { short } => {
            assert_eq!(short.len(), 2, "both short arms named: {short:?}");
            assert!(short.contains(&"b") && short.contains(&"c"));
        }
        other => panic!("expected Undecided at the pinned floor, got {other:?}"),
    }
}

/// The NEGATIVE rule: one clear failing comparison decides; here BOTH
/// fail (1.5× < 2.0× and 1.2× < 1.25×) with floors met — a real FAIL is
/// never rescued by the arm that would have passed.
#[test]
fn failing_comparisons_close_negative() {
    let (found, o) = table_200(100);
    let a = arm(&found, 60, 100); // 0.6
    let b = arm(&found, 40, 100); // 0.4 → ratio 1.5 < 2.0 → FAIL
    let c = arm(&found, 50, 100); // 0.5 → ratio 1.2 < 1.25 → FAIL
    let d = arm(&found, 0, 4);
    let out = run_confirm(&a, &b, &c, &d, &o, 0x6E61);
    match &out.verdict {
        T3Verdict::Negative { failed } => {
            assert!(failed.contains(&"a_vs_b"), "got {failed:?}");
            assert!(failed.contains(&"a_vs_c"), "got {failed:?}");
        }
        other => panic!("expected Negative, got {other:?}"),
    }
    assert_eq!(out.a.confirmed, 60);
    assert_eq!(out.a.nominees, 100);
}

/// A PASS-shaped fixture: ratio bars + LCL bars + floors all met — the
/// verdict reads Pass (T4's gate).
#[test]
fn pass_shape_reads_pass() {
    let (found, o) = table_200(95);
    let a = arm(&found, 95, 100); // 0.95
    let b = arm(&found, 30, 100); // 0.30 → ratio 3.17 ≥ 2.0
    let c = arm(&found, 50, 100); // 0.50 → ratio 1.9 ≥ 1.25
    let d = arm(&found, 0, 4);
    let out = run_confirm(&a, &b, &c, &d, &o, 0x9917);
    assert_eq!(out.verdict, T3Verdict::Pass, "outcome: {:?}", out.verdict);
    assert!(out.vs_b.bar_met && out.vs_b.lcl_met);
    assert!(out.vs_c.bar_met && out.vs_c.lcl_met);
    assert!(out.vs_b.lcl95 > 1.0);
    assert!(out.vs_c.lcl95 > 1.0);
}

/// Bootstrap determinism + monotone sanity: the same seed reproduces the
/// same LCL bit-exactly; a strictly richer (a) density pushes the LCL
/// up at fixed (b); the LCL sits at or below its own point ratio.
#[test]
fn bootstrap_is_deterministic_and_monotone() {
    let (found, o) = table_200(60);
    // Mixed (b): 10 hits of 80 nominees so the ratio is finite and the
    // LCL is live (oracle covers ..60 ⊇ b's 10 hits).
    let b = arm(&found, 10, 80);
    assert_eq!(b.iter().filter(|x| o(**x)).count(), 10);
    let mk_a = |hits: usize| arm(&found, hits, 100);
    let a_lo = mk_a(40); // 0.4
    let a_hi = mk_a(60); // 0.6
    let out_lo = run_confirm(&a_lo, &b, &a_lo, &b, &o, 0xB007);
    let out_hi = run_confirm(&a_hi, &b, &a_hi, &b, &o, 0xB007);
    let out_lo2 = run_confirm(&a_lo, &b, &a_lo, &b, &o, 0xB007);
    assert_eq!(
        out_lo.vs_b.lcl95, out_lo2.vs_b.lcl95,
        "LCL must be seed-exact"
    );
    assert!(
        out_hi.vs_b.lcl95 > out_lo.vs_b.lcl95,
        "LCL must rise with (a) density ({} vs {})",
        out_hi.vs_b.lcl95,
        out_lo.vs_b.lcl95
    );
    assert!(out_lo.vs_b.lcl95 <= out_lo.vs_b.ratio);
}

/// The Wilson cross-check tracks the bootstrap LCL's side of 1.0 on
/// clearly-separated fixtures (a cross-check, not the bar).
#[test]
fn wilson_crosscheck_agrees_in_direction() {
    let (found, o) = table_200(95);
    let a = arm(&found, 95, 100); // 0.95
    let b = arm(&found, 20, 100); // 0.20
    let c = arm(&found, 50, 100); // 0.50
    let d: Vec<Nominee> = vec![];
    let out = run_confirm(&a, &b, &c, &d, &o, 0x1A5);
    assert_eq!(out.vs_b.lcl_met, out.vs_b.wilson_crosscheck > 1.0);
    assert_eq!(out.vs_c.lcl_met, out.vs_c.wilson_crosscheck > 1.0);
}

/// The stream is stateless-deterministic: SplitMix64 reproduces its
/// sequence (the bootstrap's determinism rides this).
#[test]
fn splitmix_sequence_is_stable() {
    let mut r = SplitMix64(42);
    let first: Vec<u64> = (0..8).map(|_| r.next_u64()).collect();
    let mut r2 = SplitMix64(42);
    let second: Vec<u64> = (0..8).map(|_| r2.next_u64()).collect();
    assert_eq!(first, second);
}
