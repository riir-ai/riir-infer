# Issue 1347 — i1305 the incumbent-law chain geometry reconciliation (the real layers.1.ple 8192-wide key)

**Status:** VERDICT LANDED 2026-12-18T14:5xZ — **INCUMBENT-DIVERGES** (executed by the filer under the filing lease, ~15 min amo-side CPU, no booking needed). The geometry fix: BOTH the incumbent and reference chains computed the mm products from `emb[0]` (1,ple_dim) — the (1,hc) leading axis made the head slice `k_row[off:off+D]` clamp on AXIS 0 (size 1) instead of indexing the flat axis; the head-0 multiply then hit (1,8192)-vs-(2048,) (the recorded crash) and h>0 iterations would have sliced EMPTY rows. Fixed to `emb[0, 0]` (1-D products) in `chain_incumbent_law` + `chain_reference_law` (the kernel chain was already clean — `key_out[0]` squeeze); plus the SFU-sweep scalar-index fix (`f32([gate_scale])`). Self-test 6/6 PASS post-fix (the laws untouched — shape plumbing only).

**THE VERDICT NUMBERS (the oracle report, amo .raw/qwen4-anchors-r5/ple_oracle_report.json):**
- **armC incumbent vs KERNEL streams: byte-neq 8192/8192 (100%), relrms 2.595e-02, cos 0.9996675, maxrel 6.851e+01 — INCUMBENT-DIVERGES.** ~560× the armA/B rounding class (relrms 4.6e-05): a STRUCTURAL divergence at the real geometry, not rounding. The T-ple named change's premise (the conv tap-order flip + the f32-normed/f32-state rows) is STRENGTHENED with a measured witness; the census gap does NOT narrow; the T-ple stage stays scoped (plan 643's re-entry row updated same push).
- **NEW FINDING — the reference-law emulation is UNFAITHFUL: reference-law vs REF streams byte-neq 8192/8192 (100%), relrms 6.336e-01, cos 0.8450398, maxrel 1.547e+03.** The oracle's re-implementation of ple.py's torch law does NOT reproduce the captured reference output (`ple_streams_ref_out`, the REAL torch reference the capture harness ran on-box). Shapes are proven right (armA/B/mm all cos ≥0.9999999 vs kernel) — the LAW rows differ: the circular-oracle finding is now QUANTITATIVE (our best reading of the "reference" cannot reproduce the reference; any census conclusion keyed to reference-faithfulness must re-derive ple.py's law from source, never from the transcription).
- The SFU class is NOISE at this geometry: ±1/±2 ulp on the gate scalar moves streams |d|max 2.4e-07 vs the armA base residual 2.9e-04 — the divergence is NOT SFU-class.
- Grades re-confirmed unchanged for the landed arms (armA cos 1.0000000 / armB 0.9999999 / state byte-neq 73/73728) — the fix perturbed NOTHING that graded GREEN on 12-16 (those arms never ran the crashing lines to completion; they now complete and grade identically).

**ADDENDUM (same day, ~15:0xZ — the reference-witness thread closed):**

1. **The "reference-law unfaithful" finding is WITHDRAWN — the witness artifacts were polluted, not the law.** Re-derivation from the vendor source (ple.py scp'd from the 4090 venv `exllamav3/modules/ple.py`, the 1.7.2 bindings — amo `.raw/vendor_ple.py`, gitignored): the real `forward_streams_reference` law rows all MATCH the oracle's emulation (per-head RMSNorm f32-outs, the bmm gate, `ext.ple_gate` = sigmoid(signed_sqrt(dot·scale))·value, F.conv1d cross-correlation = current↔cw[K-1] (the kernel pairing), delta = gated + conv_out). The config negatives: layers.1.ple holds exactly 6 checkpoint tensors (conv1d, key_proj, norm_conv, norm_key, norm_query, value_proj) — `value_norm`/`head_norm`/`branch_scales` are all None for this module (no checkpoint tensors, no branch_scale_keys) — none of the "missing law rows" hypotheses fire.
2. **THE CAPTURE ANOMALY (root cause of the bogus 0.63/0.845 grade):** the manifest proves `ple_streams_ref_out.bin` sha256 == `ple_streams_in.bin` sha256 (c6fa3700…78d) — the reference OUTPUT file is byte-identical to the INPUT (dumped before mutation or the wrong buffer). The "reference-law vs REF streams" grade was therefore streams_in vs streams_in + emulation drift — meaningless. Additionally `ple_ref_delta.bin`'s |max| = 2.2694220542907715 — IDENTICAL to 7 digits with the KERNEL's kernel_dmax (2.2694201469421387 ≈ f32 of the same) — the delta file almost certainly holds the KERNEL's delta (a second wrong-buffer dump), and ple_anchor.json's ref_dmax 2.63315 matches neither artifact (an on-box in-memory read of a third state). The capture harness's reference-tensor bookkeeping needs the fix before the next capture arm.
3. **The honest witness GRADES WELL**: the oracle's emulated reference DELTA vs the captured `ple_ref_delta` (whatever buffer it actually holds): cos 0.9999983, relrms 2.097e-03, maxrel 0.187, byte-neq 100% — the fp16-pins + reduction-order class, ~45× the armA rounding class. Read as reference-law-vs-KERNEL (the polluted-delta interpretation): **the torch reference law AGREES with the decode kernel to 7 nines** — consistent with ple.py's own docstring ("Op-by-op form of forward_streams") and with the vendor design. The 0.364 kernel-vs-ref class from the 12-16 capture log is EXPLAINED as the polluted-file arithmetic, not a law gap.
4. Consequences: (a) the incumbent-vs-KERNEL verdict (INCUMBENT-DIVERGES) is UNAFFECTED — both its comparison sides are clean artifacts; (b) the census's "reference-faithfulness" instruments must re-dump the reference tensors (ref_out AFTER mutation + a labeled ref_delta) on the next capture arm (rides the planned `--classes t2,ple,t6,t5,grmix` window — a harness amendment, small); (c) the T-ple stage's premise rests on the armC verdict + the armA/B GREEN grades, both unaffected.

Success criterion: MET — the chain runs at the real geometry and adjudicates. Outcome: incumbent-diverges (the T-ple premise strengthened; divergence quantified). The third outcome (capture-insufficient) did NOT fire: the r5 tensors feed the incumbent chain fully once the leading-axis bug is fixed.

**Status-pre-fix (kept for the record):** OPEN — filed 2026-12-18T14:4xZ by zed-3fc40dc3@amo (the i1305/plan-643 custody lane), split out of the grading-leg records per the full-coverage filing law: the unit was carried as "the named follow-up lane" in plan 643's renewal rows + issue 1326's verdict rows since 2026-12-16 without a claimable carrier.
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
