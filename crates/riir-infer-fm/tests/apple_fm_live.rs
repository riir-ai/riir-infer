//! Live smoke test over the real on-device model (`.issues/1299` T2).
//! `#[ignore]`d: needs macOS 26+ with Apple Intelligence on. Run with
//! `cargo test -p riir-infer-fm --features apple-fm -- --ignored`.

use std::time::Duration;

use riir_infer_fm::{FmError, FmResponder, availability};

const INSTRUCTIONS: &str =
    "Reply with exactly one line: '#' followed by the index of the best candidate. Nothing else.";
const PROMPT: &str =
    "Goal: open the settings. Candidates: #0 Back, #1 Settings gear, #2 Close. Pick one.";

#[test]
#[ignore = "needs Apple Intelligence on this box"]
fn picks_the_obvious_index() {
    availability().expect("model available");
    let r = FmResponder::new(INSTRUCTIONS);
    let out = r
        .respond(PROMPT, 8, Duration::from_secs(30))
        .expect("answer");
    assert_eq!(out.trim(), "#1");
}

#[test]
#[ignore = "needs Apple Intelligence on this box"]
fn tiny_deadline_cancels_typed() {
    availability().expect("model available");
    let r = FmResponder::new(INSTRUCTIONS);
    let long = "Write a 400 word essay about the history of clocks.";
    match r.respond(long, 1024, Duration::from_millis(1)) {
        Err(FmError::DeadlineExceeded(d)) => assert_eq!(d, Duration::from_millis(1)),
        other => panic!("expected DeadlineExceeded, got {other:?}"),
    }
    // The responder is reusable straight after a cancelled call.
    let out = r
        .respond(PROMPT, 8, Duration::from_secs(30))
        .expect("answer");
    assert_eq!(out.trim(), "#1");
}
