//! Issue 1374 — the bind-group clear-on-cleanup gating fixture.
//!
//! The verdict-scoped contract: the vendor static defaults FALSE, so an
//! ordinary `memory_cleanup` outside the dist session-release window never
//! clears the cache; only [`riir_infer_gpu::set_bind_group_cache_clear_on_cleanup`]
//! arms it (session_release sets true → cleanups → restores false). This
//! fixture pins the atomic's default + the setter round trip at the
//! `cubecl_runtime` posture; the behavioral half (the session-release census
//! naming the state, the demote env) is the cell's engagement check
//! (scripts/i1374_clear_throughput_cell.sh, bench 1404's lane).
#![cfg(feature = "cubecl_runtime")]

#[test]
fn clear_on_cleanup_defaults_false() {
    // The vendor static's default — an ordinary cleanup must see false.
    // (Direct static read: no setter has run in this process yet.)
    assert!(
        !cubecl::wgpu::BIND_GROUP_CACHE_CLEAR_ON_CLEANUP.load(std::sync::atomic::Ordering::Relaxed)
    );
}

#[test]
fn setter_round_trips_and_restores_false() {
    // session_release's window discipline: set true for the window, restore
    // false at the end — the default other cleaners must always observe.
    riir_infer_gpu::set_bind_group_cache_clear_on_cleanup(true);
    assert!(
        cubecl::wgpu::BIND_GROUP_CACHE_CLEAR_ON_CLEANUP.load(std::sync::atomic::Ordering::Relaxed)
    );
    riir_infer_gpu::set_bind_group_cache_clear_on_cleanup(false);
    assert!(
        !cubecl::wgpu::BIND_GROUP_CACHE_CLEAR_ON_CLEANUP.load(std::sync::atomic::Ordering::Relaxed)
    );
}
