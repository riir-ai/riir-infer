# Issue 1299: Apple FoundationModels arm — the on-device LLM as a local hint provider (riir-react Proposal 001 T8.2)

**Status:** IN PROGRESS 2026-12-04 — T1+T2 LANDED (crate `riir-infer-fm`, feature `apple-fm`; warm p50 218 ms on amo); T3 (riir-react consumer) + T4 (A/B) open. Filed by katgpt-rs-41@m3 from riir-react Proposal 001 T8.2; routed to the riir-infer ANE/macOS lane.
**Claimed:** claude-amo-i1299, 1796392097, expires 2026-12-06T13:48:17Z

## Why

riir-react's decide ladder escalates an abstain to a **hint**: one line, `#<index>` of an
on-screen candidate. The hint grammar refuses anything else. Today the only provider is the
cloud ladder (riir-llm, `react-loop` feature `llm-cloud`). Apple's on-device
**FoundationModels** framework (macOS 26+, Apple Silicon, Apple Intelligence on) is a free,
private, local LLM, and the natural first local leg. It is model inference, so it belongs
here (BOUNDARY domain test), not in riir-react (Rust-only product glue).

## Constraint: the framework is Swift-only

There are no ObjC headers, so objc2 cannot bind it. Rust crates reach it through a small Swift
shim compiled by their build script: `foundation-models` (most complete, sessions + streaming +
structured output), `fm-bindings` (beta), and `fm-rs` (macOS 27 + Private Cloud Compute with a
managed entitlement). Decide here:

- **(a)** consume one of these crates behind a target-scoped, default-off feature (a dep row
  + the Swift-toolchain build requirement disclosed in BOUNDARY), or
- **(b)** write a minimal in-repo shim crate (one C-callable `respond(prompt) -> text`),
  only if (a)'s crates fail the review (license, maintenance, build hermeticity).

Never default, never wasm32, never a non-macOS dep-tree failure. This is the same posture as
`riir-infer-ane`.

## Tasks

- [x] T1 Pick (a) or (b) with the reason recorded (a delegated-owner verdict is fine). Add the dep row in BOUNDARY.md in the same commit.
  **Verdict (claude-amo-i1299, 2026-12-04): (a) `foundation-models = "=0.12.4"`** — reviewed from source before building: MIT OR Apache-2.0; deps doom-fish-utils + serde/serde_json only; the bundled Swift package has ZERO Swift dependencies and its build script writes only into `OUT_DIR` (no network — hermetic); typed `Unavailability`; the async `RespondFuture` cancels generation on drop, which is what makes a real deadline possible. `fm-bindings` (0.1.5, beta) and `fm-rs` (macOS 27 + PCC entitlement) lose on maturity/scope; (b) is unwarranted since (a) passes review. Two build traps recorded in BOUNDARY + crate docs: the `macos_26_0` feature is load-bearing (without it availability reports `OsTooOld` on macOS 27.2 — measured), and a linking binary needs `-Wl,-rpath,/usr/lib/swift` from its OWN build script (cargo does not forward a dep's link args — measured `dyld: Library not loaded: @rpath/libswift_Concurrency.dylib`). Home: a new crate `crates/riir-infer-fm` (keeps the Swift-toolchain requirement out of `riir-infer-ane`).
- [x] T2 `respond(prompt, max_tokens) -> Result<String, FmError>` with typed refusals: `Unavailable` (old OS / Apple Intelligence off / unsupported hardware) and `Busy`. Bound it by a deadline.
  **Landed:** `FmResponder::new(instructions).respond(prompt, max_tokens, deadline)`; `FmError::{Unavailable(UnavailableReason), Busy, DeadlineExceeded, Refused, ContextWindowExceeded, Failed}`; `Busy` = the responder's own single-flight guard OR the framework's `ConcurrentRequests`/`RateLimited`; the deadline is a std-only `block_on_deadline` that DROPS the future on expiry (= framework cancel, not a detached thread). Greedy sampling. **Stateless by measurement:** a fresh framework session per call stayed flat at 206–211 ms warm while a reused session climbed 205 → 308 ms over 8 hints (transcript growth) — so `respond` opens a fresh session; `prewarm()` pays the cold load once. Timing (`examples/fm_hint_timing.rs`, amo M5 Ultra, macOS 27.2.1, load 12.7 shared): cold 578 ms (model already resident), warm n=21 min 212.7 / p50 218.0 / max 222.2 ms, all `#1`. Tests: 7 default + 6 `apple-fm` unit (stub NotBuilt, single-flight, deadline drop/cancel, cross-thread wake) + 2 live `#[ignore]`d (`apple_fm_live`: correct index; 1 ms deadline → typed `DeadlineExceeded` then reusable) — all pass with `--include-ignored`. clippy `-D warnings` clean at both postures; deny gate PASS; boundary contract `--repo riir-infer` clean.
- [ ] T3 riir-react consumes it as a `HintProvider` (react-loop feature `llm-apple`, local leg first, cloud second).
- [ ] T4 A/B on recorded hint prompts (riir-react journals: prompt → the verified index): exact-index accuracy and latency, FoundationModels vs the riir-infer local lane vs the cloud ladder. Pre-register: FoundationModels earns the first local slot only if its accuracy is ≥ the cloud ladder's minus 5 pts at under 1.5 s p50.

## Pointers

- Consumer: riir-react `crates/react-loop/src/ladder.rs` (`HintProvider`, `render_hint`, `parse_index`) and Proposal 001 §3 + §7.
- Lessons carried from apple/foundation-models-utilities (read 2026-12-04): deliver skills as tool OUTPUT so the KV cache survives; use rolling-window history for long tasks.
