# Issue 1276: Windows/CUDA compile-detector lane — the mac-invisible non-macOS backend class

**Status:** PARTIAL — T1 (the check) proven + one live defect found and FIXED (see below); the lane build-out (trigger + canary) stays routed to a 4090-side session.
**Claimed:** zed-a5605e51@amo, 1796343000, expires 2026-12-06T09:30Z
(repair half only — the detector lane itself stays routed per the route line)

## The finding (specimen: E0004, fixed `159df032`)

Every mac-side gate in this repo (clippy at any feature posture, the test
gate, `--all-targets` runs) compiles on macOS — and macOS DROPS every
`#[cfg(not(target_os = "macos"))]` backend arm. The 2026-12-03 i666
calibration arc hit the class live: a non-exhaustive match (E0004) in the
Windows-only arm of the riir-infer-gpu build stalled THREE lanes (the i666
probe job, the i729 seed batch, and the co-driver's replay jobs) until the
fix landed upstream at `159df032`. Nothing on the mac could see the defect —
the same class riir-ai guards with its cfg(`not(target_os = "macos")`) CUDA
compile detector (riir-ai `.github/workflows/rust.yml`, Issue 857), and the
same class katgpt-rs Layer 2c covers with the x86_64 `--all-features` lint
lane. This repo has NO equivalent lane.

## Proposal

A standing Windows-posture compile lane, run 4090-side (the only rig that
compiles the class):

1. **The check** (cheap, compile-only, no GPU work):
   `cargo check --workspace --all-features` on the 4090 checkout — at
   minimum `-p riir-infer-gpu --all-features`. The specimen E0004 fires at
   plain check; no clippy needed for the class (typeck-level).
2. **The trigger**: after any riir-infer landing that touches
   `cfg(not(target_os = "macos"))` code or GPU-dispatch code (the mac
   lands it blind), and quarterly as a hygiene pass. The 4090-side session
   that picks this up owns wiring the trigger it can actually honor (a
   standing queue slot beats an aspirational per-landing hook).
3. **The floor**: the lane must prove it can SEE the class — a canary arm
   planting a non-exhaustive match behind a `not(target_os = "macos")` cfg
   must red the lane (the `--prove-fires` discipline; a green zero without
   the canary is unverified).
4. **The record**: failures file here (or a child issue) with the error
   signature; mac-side lanes are NOT woken for a red — the 4090 owns the
   class end to end.

**Route:** the 4090-side agent lane (Windows checkout `E:\git\riir-infer`;
mac sessions cannot compile this class — do not claim this issue from the
mac). Filing is not routing: the boss's re-fire plus this route line is the
finders' half; the claim should come from a 4090-side session.

**Cost note:** `cargo check --workspace --all-features` on the 4090 is a
minutes-class compile when warm, and rides the rig queue as a Shared job
(`agent-mail rig run 4090 --shared --est 30m`-class), not an exclusive lane.

## 2026-12-04 — first T1 run caught a live defect (fixed same day)

The mac-queued T1 job (`agent-mail rig run 4090 --shared`, key `i1276-t1`)
failed on the SECOND defect of exactly this class — a manifest one this
time, not typeck: `crates/riir-infer-dist/Cargo.toml` declared
`metal = { version = "0.31", optional = true }` in plain
`[dependencies]` (NOT target-scoped), so `--all-features` on Windows
pulled metal → core-graphics-types → core-foundation, whose `url.rs`
uses `libc::PATH_MAX` — E0432/E0433, Windows-MSVC-fatal, invisible to
every mac gate. The sibling rows (riir-infer-gpu's `metal_tensor_gemm`
dep leg, riir-infer-laya's `laya-riir-metal`) target-scope the same dep
carrying comments that say exactly why; dist's own `rdma_metal` feature
comment CLAIMED "macOS target-scoped by the BOUNDARY.md row" without the
manifest doing it. Fix: moved the row under
`[target.'cfg(target_os = "macos")'.dependencies]` — `dep:metal` still
resolves everywhere (the gpu pattern), inert off-macOS; `Cargo.lock`
unchanged; mac posture `cargo check -p riir-infer-dist --features
rdma_metal` green. The 4090 re-verify rides the same T1 job (key
`i1276-t1`, requeued after the gitsync lands this fix). Error signature
of record: `error[E0433]: cannot find unix in os` @ core-foundation-0.9.4
`src/filedescriptor.rs:19:14` + `error[E0432]: unresolved import
libc::PATH_MAX` @ `src/url.rs:22:28`.
