# Issue 1347 — i1305 the incumbent-law chain geometry reconciliation (the real layers.1.ple 8192-wide key)

**Status:** OPEN — filed 2026-12-18T14:4xZ by zed-3fc40dc3@amo (the i1305/plan-643 custody lane), split out of the grading-leg records per the full-coverage filing law: the unit was carried as "the named follow-up lane" in plan 643's renewal rows + issue 1326's verdict rows since 2026-12-16 without a claimable carrier.
**Claimed:** zed-3fc40dc3@amo, 1797590725, expires 2026-12-21T00:30:00Z
Claim-lease note: custody-filing lease — the filer holds it open for claims; the unit is executable by any lane with the amo-side anchors (see inputs below); claim by the base-line rewrite law.

## What it is

The amo oracle's INCUMBENT-LAW chain (armB's full-passthrough comparison — the pre-T-ple Rust arm's law replayed over the captured real tensors) crashes on the REAL vendor module geometry: the real `model.language_model.layers.1.ple` keys off the **8192-wide flattened stream stack** (`ple_w_key` shape [2048, 8192] — the H=4×D=2048 flatten), while the oracle's T-ple fixture chain assumed the narrower geometry (`nk` (2048,) vs `k_row` (1, 8192) → broadcast fail at the chain's first matmul). The crash is EXPECTED (recorded as a finding, not a bug in the grading); the arms-vs-KERNEL grading is geometry-free and GREEN (the deliverable that landed — push `03563c66`).

## Why it matters (the decision it informs)

The incumbent-law chain at the real geometry answers: **does the PRE-T-ple incumbent law already match the vendor kernel at the real module shape, or does the T-ple named change (the conv tap-order flip + the fp16/SFU/dot-structure classes, plan 643's re-entry-1) carry the residual?** If the incumbent matches at the real geometry, the census gap narrows (the T-ple stage may be over-scoped); if it diverges, the T-ple stage's premise STRENGTHENS with a measured witness. Either outcome updates plan 643's re-entry row.

## Inputs (all on amo, all in place)

- The captured real tensors: `.raw/qwen4-anchors-r5/` (59 files, flattened layout: `ple_anchor.json` + the PLE tensors + 11 signature anchors, 2026-12-16 capture, job `645f6a77`).
- The oracle: `.raw/i1305_ple_oracle.py` (already patched for the bf16 raw-byte dumps + the norm-weight bf16→fp16 vendor-cast conversion — the grading leg runs clean; only the INCUMBENT-CHAIN half crashes).
- The incumbent law: the pre-T-ple Rust arm (`forward_ple_step` unarmed path — the incumbent bytes), and the vendor law: the decode kernel chain (`ple_decode_fused_kernel` transcription in the oracle).
- The reference record: plan 643's re-entry rows + issue 1326's 2026-12-16 verdict block (the grading GREEN numbers + the geometry-mismatch finding verbatim).

## Success criterion

The incumbent-law chain runs at the real geometry WITHOUT the broadcast crash, grades the captured PLE tensors against both laws, and records the verdict in plan 643's re-entry row + this issue: incumbent-matches (the census gap narrows; the T-ple scope re-adjudicated) or incumbent-diverges (the T-ple premise strengthened, the divergence quantified per class). A third outcome (the geometry reconciliation reveals the captured tensors cannot feed the incumbent chain AT ALL — e.g. the flatten ordering is not recoverable from the capture) is itself a record: it names what the NEXT capture must dump.

## Non-goals

- No Rust-side changes (the incumbent arm is read as-is; this is an oracle-side reconciliation).
- No re-capture (the r5 tensors suffice unless the third outcome fires).
- The B2 re-score is a DIFFERENT unit (plan 643's deferred arm, quiet-window-gated) — not blocked by or blocking this issue.
