# Issue 1376 — Puli BFCL remeasure via the upstream parser host (the i1371 comparison half)

**Status:** FILED 2026-12-27 from bench 1376 (the i1365 T6 verdict's quality-ownership split: the integration lane does NOT own Puli BFCL; this issue does). Routing mail sent — the i1371 holder built the whole BFCL pipeline; this is its comparison half.
**Claimed:** Puli@amo, 1798362546, expires 2026-12-31T12:00:00+00:00

- [ ] T1 — route: serve Puli 1.5 PULI_T1 from a host carrying upstream's `unique` filter (`0ce8cd114`+) that the muse-glimmer-1.5 template needs — the puli-fork pin `80478e053` predates it (typed 500 on every template use, plan 644 T2d / bench 1375). Options in order: (a) upstream llama.cpp at a pinned recent build (verify type-43 PULI_T1 support FIRST — the type is fork-only upstream as of T5; if absent, this route is dead and (b) is the path), (b) the fork cherry-picking the upstream parser/template fix (a fork re-pin + rebuild on the 4090), (c) our engine, once the integration lane (`.issues/1375`) lands — explicitly NOT a prerequisite for this issue.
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
