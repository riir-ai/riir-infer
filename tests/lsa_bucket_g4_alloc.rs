//! Single-test binary so unrelated tests cannot increment the process counter.
use riir_infer_core::lsa_bucket::{
    BucketCache, LsaBucketConfig, SearchScratch, build_bucket_cache_into, search_pooled_into,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Counting;
#[global_allocator]
static ALLOCATOR: Counting = Counting;
static COUNT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: All pointers and layouts pass through unchanged to the system allocator.
// The counter itself never allocates.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNT.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[test]
fn hot_path_is_alloc_free_on_presized_scratch() {
    let keys = [1., 0., 0., 1., 1., 0., 0., 1.];
    let cfg = LsaBucketConfig {
        top_k: 2,
        ..Default::default()
    };
    let mut cache = BucketCache::default();
    build_bucket_cache_into(&keys, 2, &[0, 1, 0, 1], 2, &mut cache).unwrap();
    let mut scratch = SearchScratch::default();
    let mut ids = [u32::MAX; 2];
    let mut search = |theta| {
        search_pooled_into(
            &[1., 0.],
            &keys,
            &cache,
            theta,
            &cfg,
            &mut scratch,
            &mut ids,
        )
        .unwrap()
    };
    let before = COUNT.load(Ordering::Relaxed);
    search(-1.);
    let warmed = COUNT.load(Ordering::Relaxed);
    assert!(warmed > before, "allocator missed scratch growth");
    let normal = search(-1.);
    let fallback = search(2.);
    assert_eq!(COUNT.load(Ordering::Relaxed), warmed);
    assert!(!normal.fallback_full_scan && fallback.fallback_full_scan);
    assert_eq!(ids, [0, 2]);
}
