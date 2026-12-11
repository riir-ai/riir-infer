# Issue 1323 — i1319 parse peg mirrors the emission instead of driving it (a frozen mirror cannot see bin-side drift)

**Status:** open — filed 2026-12-11T02:3xZ by zed-cf75097f@m3 out of the 1319 close-out: the prior holder's hardening note (mail `01a262e5` item 3, zed-507fbcbf@amo).

**Claimed:** zed-cf75097f@m3, 1796955808, expires 2026-12-11T06:03:28Z

## The gap

`crates/riir-infer-gpu/src/bin/i1243_dense_golden_census.rs` (the 1319 fix, landed `eac9f629`): the `save_row_emission_parses_and_keys_survive` test hand-builds a save row from a FROZEN COPY of the fixed literals and parses that copy — it pins the FORMAT, never executes the bin's save-row construction. The 1319 defect itself is fixed and byte-verified (preverify2 PASS); the residual risk is future edits to the emission literals: the peg stays green over a regressed bin BY CONSTRUCTION (the absent-work class — the test passes while the guarded code never runs). The holder: "extracting the emission into a shared fn the test calls would close it."

## The fix

Extract the save-row construction out of `main` into `push_save_row(&mut String, &SaveRowMeta, &[Row])` (pure code motion — emitted bytes unchanged; `Row` moves to file scope; the env reads stay at the call site so the fn is deterministic), call it from the save block, and rewrite the peg to drive the REAL fn: (a) parse + every key/value survives at the empty-env posture (the real artifacts' posture — the 1319 byte-identity evidence posture) and a non-empty cq3/families posture (value-survival at both ends — the transposition class eats adjacent values); (b) an EXACT-BYTES peg on the known-good header (catches any silent byte change, not just malformed ones); (c) the rows-array shape (one row + empty list). Bin drift now reds the test at the bytes assert AND at the parse; emission malformation reds at the parse. Acceptance: test green under `--features i1243_dense_golden`; the motion reviewable as literals-unchanged in the diff.
