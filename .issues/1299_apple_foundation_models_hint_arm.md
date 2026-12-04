# Issue 1299: Apple FoundationModels arm — the on-device LLM as a local hint provider (riir-react Proposal 001 T8.2)

**Status:** OPEN 2026-12-04 (filed by katgpt-rs-41@m3 from riir-react Proposal 001 T8.2). Unclaimed. Routed to the riir-infer ANE/macOS lane.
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

- [ ] T1 Pick (a) or (b) with the reason recorded (a delegated-owner verdict is fine). Add the dep row in BOUNDARY.md in the same commit.
- [ ] T2 `respond(prompt, max_tokens) -> Result<String, FmError>` with typed refusals: `Unavailable` (old OS / Apple Intelligence off / unsupported hardware) and `Busy`. Bound it by a deadline.
- [ ] T3 riir-react consumes it as a `HintProvider` (react-loop feature `llm-apple`, local leg first, cloud second).
- [ ] T4 A/B on recorded hint prompts (riir-react journals: prompt → the verified index): exact-index accuracy and latency, FoundationModels vs the riir-infer local lane vs the cloud ladder. Pre-register: FoundationModels earns the first local slot only if its accuracy is ≥ the cloud ladder's minus 5 pts at under 1.5 s p50.

## Pointers

- Consumer: riir-react `crates/react-loop/src/ladder.rs` (`HintProvider`, `render_hint`, `parse_index`) and Proposal 001 §3 + §7.
- Lessons carried from apple/foundation-models-utilities (read 2026-12-04): deliver skills as tool OUTPUT so the KV cache survives; use rolling-window history for long tasks.
