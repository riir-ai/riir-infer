# Issue 1376 — Puli BFCL remeasure via the upstream parser host (the i1371 comparison half)

**Status:** FILED 2026-12-27 from bench 1376 (the i1365 T6 verdict's quality-ownership split: the integration lane does NOT own Puli BFCL; this issue does). Routing mail sent — the i1371 holder built the whole BFCL pipeline; this is its comparison half.
**Claimed:** Puli@amo, 1798362546, expires 2026-12-31T12:00:00+00:00

- [x] T1-grep DONE (2026-12-27, zed-3cf58fe7@amo on the amo stock clone 4d2408eae/b13709): **route (a) is DEAD — and the collision bench 1369 warned about is now REAL.** Stock master carries ZERO PULI_T1 support (grep over src/ + ggml/: no PULI/puli anywhere), AND upstream assigned **`GGML_TYPE_F8_E4M3 = 43`** — the exact id the fork uses for PULI_T1 (fork base ce8caa6e6 Sep-20 predates the upstream F8_E4M3 landing). Consequence: a Puli GGUF on any post-collision stock build misreads as F8_E4M3 garbage (the silent class). Route (b) therefore costs MORE than a jinja cherry-pick: a fork rebase past the collision forces either (i) renumbering PULI_T1 to a free id (breaking byte-compat with every existing PULI_T1 GGUF incl. our v1 + 1.5 files — they'd read as F8_E4M3) or (ii) deliberately maintaining the id collision against upstream (fork-only forever, re-verified per rebase). The remeasure's honest cost just went from "cherry-pick 2 jinja commits" to "fork re-pin + collision policy decision" — a real work item, priced here before any booking.

  **Type-43 policy (decided 2026-12-27, katgpt-rs-64@amo, the 1370/1375 holder): no renumber.** The published Puli GGUFs carry id 43 and we do not own the format, so a renumber would only break files we must read. The file disambiguates itself: our loader reads 43 as PULI_T1 only when `puli.format` is `glimmer-ternary-v1` (Puli 1.5) or `-v2` (Puli 1.0), and refuses it otherwise, so a real F8_E4M3 file no longer decodes as trits (gate `g6b_type_43_needs_a_puli_format`). This settles OUR engine only. A rebased fork host for route (b) needs the same metadata check on its side, and our lane does not need that rebase: the 1370/1375 kernels read the file through our loader.

- [ ] T2 — generate the 20-category v4-minus-web_search set on the routed host, posture-matched to bench 1375 (greedy temperature 0, low-default reasoning effort, token caps) with any residual posture difference disclosed per the bench 1375 disclosure set.
- [ ] T3 — score in the same Docker sandbox arm (amo, CPU-only scoring); assemble the comparison row: Puli measured vs Bonsai measured (bench 1375), same aggregate convention disclosed (family mean vs micro-mean vs BFCL overall — the pre-registration gap bench 1375 disclosed; pre-register BOTH this time).
- [ ] T4 — update i1371's comparison box, plan 644, and the T6 quality picture; the retarget review (`.issues/1375` T4) consumes this as its quality condition.

## Laws

- Grammar-not-answers untouched: eval-only, no corpus/test-row ingestion.
- The vendor card rows (v1 54.4 etc.) stay context, never pooled with measured rows.
- No cross-model claim beyond the shared quant class (PULI_T1 vs PQ2_0, bench 1369's law).
- Sandbox law: BFCL multi-turn executes model-generated `func_call`s — Docker on amo only (the bench 1375 posture).

## Provenance

bench 1375 (`82decc20`, the Bonsai-side row + the four pipeline silent-failure classes + the serving-gap disclosure), plan 644 (T2d the typed-500 root cause; the disclosure set), bench 1376 (the verdict's quality-ownership split), `.issues/1371` (the lane this issue completes).
