//! A std-only `block_on` with a wall-clock deadline.
//!
//! The framework cancels a generation when its future is DROPPED, so the
//! deadline is enforced by dropping the future on expiry. That is a real
//! cancel, not a detached thread left running. No async runtime needed.

use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

struct Unpark(Thread);

impl Wake for Unpark {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

/// Poll `fut` on the current thread until it completes or `deadline`
/// elapses. `None` = the deadline passed and `fut` was dropped (which
/// cancels it, for futures that cancel on drop).
pub fn block_on_deadline<F: Future>(fut: F, deadline: Duration) -> Option<F::Output> {
    let end = Instant::now() + deadline;
    let waker = Waker::from(Arc::new(Unpark(thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = pin!(fut);
    loop {
        if let Poll::Ready(out) = fut.as_mut().poll(&mut cx) {
            return Some(out);
        }
        let now = Instant::now();
        if now >= end {
            return None;
        }
        // A wake between poll and park leaves the unpark token set, so
        // this returns at once; spurious wakeups just re-poll.
        thread::park_timeout(end - now);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn ready_future_completes() {
        assert_eq!(block_on_deadline(async { 7 }, Duration::ZERO), Some(7));
    }

    #[test]
    fn pending_future_times_out_and_is_dropped() {
        struct Never(Arc<AtomicBool>);
        impl Future for Never {
            type Output = ();
            fn poll(self: std::pin::Pin<&mut Self>, _: &mut Context<'_>) -> Poll<()> {
                Poll::Pending
            }
        }
        impl Drop for Never {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        let dropped = Arc::new(AtomicBool::new(false));
        let t = Instant::now();
        let out = block_on_deadline(Never(dropped.clone()), Duration::from_millis(30));
        assert_eq!(out, None);
        assert!(t.elapsed() >= Duration::from_millis(30));
        assert!(
            dropped.load(Ordering::SeqCst),
            "expiry must drop (cancel) the future"
        );
    }

    #[test]
    fn cross_thread_wake_completes_before_deadline() {
        struct Flag {
            done: Arc<AtomicBool>,
            spawned: bool,
        }
        impl Future for Flag {
            type Output = ();
            fn poll(mut self: std::pin::Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
                if self.done.load(Ordering::SeqCst) {
                    return Poll::Ready(());
                }
                if !self.spawned {
                    self.spawned = true;
                    let (done, waker) = (self.done.clone(), cx.waker().clone());
                    thread::spawn(move || {
                        thread::sleep(Duration::from_millis(10));
                        done.store(true, Ordering::SeqCst);
                        waker.wake();
                    });
                }
                Poll::Pending
            }
        }
        let t = Instant::now();
        let out = block_on_deadline(
            Flag {
                done: Arc::new(AtomicBool::new(false)),
                spawned: false,
            },
            Duration::from_secs(5),
        );
        assert_eq!(out, Some(()));
        assert!(
            t.elapsed() < Duration::from_secs(2),
            "the wake must end the park"
        );
    }
}
