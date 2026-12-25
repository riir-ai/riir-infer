//! Issue 1364 G4 — the drift-correct observe path is allocation-free.
//!
//! Its OWN test target, deliberately: the counting allocator is
//! process-global and `cargo test` runs a target's tests in parallel
//! threads in ONE process, so sibling tests' allocations leak into any
//! count taken beside them (the twt_g4_alloc lesson). One test per
//! binary.
//!
//! Runs: `cargo test -p riir-infer-gpu --features drift_correct --test
//! i1364_drift_correct_g4_alloc`.
#![cfg(feature = "drift_correct")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use riir_infer_gpu::drift_correct::{Corrector, Policy, WINDOW_PAIRS_CAP};
use riir_infer_gpu::drift_correct_fixture::{gen_sample, DriftShape, CORPUS_SEED};

static ALLOCS: AtomicUsize = AtomicUsize::new(0);

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

const N: usize = 4096; // pairs per sampled dispatch (MAX_SAMPLE_ELEMS)

#[test]
fn g4_steady_state_observe_is_alloc_free() {
    let c = Corrector::new();
    let fam = 0x1364_00f4;

    // Warmup: family birth (the ring's one reservation) + fill to the
    // cap + the fit's first refits — everything that may allocate once.
    for k in 0..5u64 {
        let pairs = gen_sample(DriftShape::Scale, N, CORPUS_SEED.wrapping_add(k));
        let _ = c.observe(fam, &pairs.lossy, &pairs.exact, Policy::CorrectedGrace);
    }
    assert_eq!(c.window_len_of(fam), WINDOW_PAIRS_CAP, "window at cap");

    // Measured section: steady-state observations (admissions at the
    // cap + refits + corrected-divergence scores) — ZERO allocations.
    // The pair streams are pre-built OUTSIDE the measured section (the
    // fixture generator allocates; only the observe path is measured).
    let streams: Vec<_> = (5..13u64)
        .map(|k| gen_sample(DriftShape::Scale, N, CORPUS_SEED.wrapping_add(k)))
        .collect();
    ALLOCS.store(0, Ordering::Relaxed);
    for pairs in &streams {
        let _ = c.observe(fam, &pairs.lossy, &pairs.exact, Policy::CorrectedGrace);
    }
    let measured = ALLOCS.load(Ordering::Relaxed);
    assert_eq!(
        measured, 0,
        "steady-state observe allocated {measured} times"
    );
}

/// The allocator liveness canary: the counter itself must be live — a
/// counting allocator that counts nothing proves nothing (the
/// green-zero law at the instrument layer).
#[test]
fn alloc_counter_is_live() {
    let before = ALLOCS.load(Ordering::Relaxed);
    let probe: Vec<u8> = vec![0u8; 1024];
    assert!(probe.len() == 1024);
    let after = ALLOCS.load(Ordering::Relaxed);
    assert!(after > before, "the counting allocator counted nothing");
}
