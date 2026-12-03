# Issue 1271 — release-profile bit-identity break: two inlined copies of the RoPE table construction folded `powf(θ, 0.5)` differently (all-ones rope_freqs.weight no longer bit-identical) + test_gate target-dir hardening

**Status:** Open — filed 2026-12-03 from the housekeeping gate run (zed-6aa0dae1@amo, post-i1269 verification pass). FIXED same session; landing commit carries the receipts.

## The measured incident

The standing count gate's `exl3 trellis lane (lib)` row reported a REAL runtime assertion failure — `transformer::llama::issue1254_llama_hook_g3::g3_rope_freq_weighted_table_laws` panicked on `all-ones factors must be the plain table` (bits `3ab95d21` vs `3ab95d23`). Debug-profile runs passed; the release-profile run failed DETERMINISTICALLY (reproduced standalone: `cargo test -p riir-infer-core --features exl3 --release --lib`). The profile was the discriminator — the classic "the profile is part of the claim" trap; the first (shared-target-contention) theory was REFUTED when the red reproduced in an isolated `CARGO_TARGET_DIR`.

## Root cause (instrument receipts, i1271 per-index print)

`RopeFreqTable::new`'s construction — `1.0 / theta.powf(2.0·i/hd)` — was inlined into two call sites (the test's `plain` binding and `new_weighted`'s internal `Self::new` call). At i=4, hd=16, the exponent is EXACTLY 0.5, and release LLVM applied its legal `pow(x, 0.5) → sqrt` transform at ONE site while the other kept a real libm `powf` call. On this box the two differ by 1 ULP on `powf(500000, 0.5)` (libm `...D5` vs sqrt `...D6`), so `1/powf` = `...D23` reads 2 ULP ABOVE `1/sqrt` = `...D21`. Same source expression, two codegen implementations, the all-ones identity FAILED. Standalone probes (opt-level 2/3, codegen-units 16, native/generic) did NOT reproduce — the divergence is a property of the crate's specific inlining decisions, which is exactly why the test (bit-identity across the two constructors) is the right tripwire.

**The hazard is not academic:** the GGUF loader routes an ABSENT or all-ones `rope_freqs.weight` to the plain table on the premise that all-ones factors build a bit-identical table (i1254's contract; `g3_build_rope_freq_table_routes_by_factors` pins the routing). A load-time bit divergence between the two constructors would silently fork checkpoint identity at ANY profile where the sites fold differently.

## Fix

`#[inline(never)]` on `RopeFreqTable::new` (the one construction home both constructors share) + the why-comment at the site. Both callers now share one runtime implementation and the identity holds STRUCTURALLY at every profile. `new` is a load-time cold path — the attribute is free. Verification: the release exl3 suite 332/0 green (was 331/1), the debug posture 310/0 green.

## Secondary hardening kept (T-gate, re-scoped honestly)

The first theory (shared `target/` contention) was wrong, but the gate runs with NO `CARGO_TARGET_DIR` and this box's concurrent sibling cargo sessions make mixed-link reads possible in principle; `run_row` now defaults a RUN-SCOPED target dir (`target/test-gate`, one dir per invocation, shared across the run's rows; explicit caller `CARGO_TARGET_DIR` wins) and the run header discloses the effective dir. Floors/rows/`--test-threads=2` unchanged.

## Tasks

- [x] T1 — root cause: `#[inline(never)]` construction home + the why-comment (rope.rs).
- [x] T2 — release exl3 row green (332/0) + debug posture green (310/0) + full test_gate PASS.
- [x] T3 — test_gate run-scoped target dir + header disclosure (the re-scoped secondary).
- [x] T4 — AGENTS.md build-commands note (one line: the gate runs its own target dir).

**Provenance:** standalone probe set in `/tmp/i1271_probe*.rs` (deleted at close — receipts are the bit patterns + the profile split in this file); the gate red's full signature in the filing session log.
