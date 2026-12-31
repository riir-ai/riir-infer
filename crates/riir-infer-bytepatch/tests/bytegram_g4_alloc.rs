//! The bytegram G4 gate (Issue 1349): the hot path allocates nothing.
//! OWN BINARY deliberately — the counting global allocator counts every
//! allocation in the process, and libtest's parallel threads in the shared
//! battery contaminate the count window (measured: this test passes alone
//! and reads +1 under the full battery). One test per binary = one clean
//! window.

use riir_infer_bytepatch::bytegram::{BytegramBuilder, RowEntry};

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

static ALLOCS: AtomicUsize = AtomicUsize::new(0);

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static A: Counting = Counting;

fn count<F: FnOnce() -> T, T>(f: F) -> usize {
    let before = ALLOCS.load(Ordering::SeqCst);
    f();
    ALLOCS.load(Ordering::SeqCst) - before
}

fn entry(class: u32, weight: f32) -> RowEntry {
    RowEntry { class, weight }
}

#[test]
fn g4_apply_and_lookup_allocate_zero() {
    let mut b = BytegramBuilder::new(4);
    b.insert(4, b"lo w", vec![entry(1, 2.0), entry(2, 0.5)])
        .unwrap();
    b.insert(3, b"rld", vec![entry(0, 1.0)]).unwrap();
    let t = b.finish(4).unwrap();

    let mut logits = [0f32; 4];
    // Warm the row paths once (any lazy state must settle before the count).
    let _ = t.apply(&mut logits, b"x lo w").unwrap();
    let _ = t.apply(&mut logits, b"zzzz").unwrap();

    let n_apply = count(|| {
        let _ = t.apply(&mut logits, b"x lo w").unwrap();
    });
    assert_eq!(n_apply, 0, "apply must be allocation-free");
    let n_lookup = count(|| {
        let _ = t.lookup_row(b"x lo w");
    });
    assert_eq!(n_lookup, 0, "lookup must be allocation-free");
    let n_decline = count(|| {
        let _ = t.apply(&mut logits, b"zzzz").unwrap();
    });
    assert_eq!(n_decline, 0, "the decline path must be allocation-free");
}
