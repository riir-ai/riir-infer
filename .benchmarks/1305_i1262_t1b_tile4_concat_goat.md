# Bench 1305 — i1262 T1b: the tile-4 concat twin's GOAT A/B at the scored posture

**Verdict: MEASURED-NEGATIVE — the arm is adjudicated OUT at the scored posture (2026-12-08T01:0xZ, zed-d463b176@amo).** The screened −10% per-launch kernel win (Bench 1304 ADDENDUM's arm instrument, screening_v2 logs) prices **+0.01% wall at the full decode posture — dead flat**. Per the demote law: NO code change; the arm stays promote-only default-OFF (`RIIR_GDN_CONCAT_TILE4`), the incumbent dispatch byte-identical; the tile-4/tile-2/wordpair-f16 twins remain in-tree as dormant screen assets (the Issue-650/764 A/B-variant precedent).

## Cell

- Harness: riir-ai `crates/riir-gpu/tests/i1262_concat_tile4_goat.rs` (pushed `b758c5867`), the C1 ABBA pattern: one process, one model load, `set_gdn_concat_tile4` toggled between legs, 4 ABBA pairs, ctx=512 prefill + 128 greedy tokens, Bonsai-2.5-27B-PQ2_0 at the fleet tip, resident-default lane.
- Booking: amo exclusive `01a2532a-dd15` (est 30m/timeout 1h), script `~/riir-bench/i1262-t1b/run_goat_tile4.sh`, log `goat_tile4_20261208T010150Z.log`.
- **PROVENANCE**: 2026-12-08T01:01:50Z host=amo, no thermal/perf warnings, load 10.91/10.18/7.34; **the rig flagged POISONED ×1** (editor-hot Zed pid 683, ~119% CPU sustained — the i1262 depth-0 poison class). Poison rule applied as pre-registered on this lease: a refusal under poison is SAFE (nothing promotes; the incumbent is untouched by a negative), only a WIN would have demanded a clean re-run. Supporting the flat read: the ON legs are TIGHTER than OFF (2.4786–2.4978 vs 2.4129–2.6065; pair-2's OFF 2.6065 is the outlier), consistent with the contaminator inflating both arms equally while the ABBA design cancels it.

## Guards (all green)

- **Engagement seam**: armed warm-up counter 0 → +6144; every ON leg +6144 exactly; every OFF leg +0. (6144 = 48/token over 128 tokens; the census Phase-G "concat 96/tok" groups the staging GEMV with its Split2 epilogue — the GEMV itself is 48/tok.)
- **G1 in-situ**: OFF walk == ON walk bit-identical; walk FNV `bf857f0207d83ef0` (ctx=512, n=128) — matches the fleet-standard walk at the same posture (the C1 GOAT's walk), the posture is the scored one.
- Continuity: 4 pairs, no state leaks (per-pair walk refs asserted).

## Numbers

| | wall/leg (4 pairs) | median | tok/s |
|---|---|---|---|
| OFF (tile-8 incumbent) | 2.4129 / 2.4810 / 2.6065 / 2.4843 s | ≈2.483 s | 51.52 |
| ON (tile-4 twin) | 2.4845 / 2.4978 / 2.4786 / 2.4799 s | ≈2.482 s | 51.52 |

Delta: **+0.01% wall (−0.01% tok/s)** — an order below the pair spread.

## The physics read (the finding that closes the family)

The isolated cell's 643→682 GB/s gap to the 1124 GB/s copy ceiling was **a pipelining artifact, not a wall-reachable target**: at the scored posture the forward's queue OVERLAPS launches (the census measured in-situ ~1030 GB/s effective and Bench 1304's R1 subtraction showed the leg streaming 1.6–1.75 TB/s marginal), so the concat leg's marginal wall is **overlap/dependency-bound, not kernel-bound**. A kernel that is 10% faster in isolation changes no dependency edge and prices ~0. This generalizes the Bench-1181 a2 lesson (dispatch-class changes price ~0) to the **per-launch kernel-efficiency class at this posture**.

## Family closure (T1b)

Every lever class on the gdn_proj+proj_concat family is now measured-refused at the scored posture:

- fused-split (launch-merge inside the region): Bench 1304 R4, −4.5% — REFUSED;
- ICB replay (dispatch batching): Bench 1303, 1.53×/dispatch — REFUSED;
- tile-4 (thread-count axis): **this cell** — REFUSED;
- wordpair ILP (load width): screen 2026-12-08, +32% — REFUSED;
- split-K: promotion-refused by design (regrouped summation cannot meet walk pins EXACT);
- C1-class read-pattern repack: refused on the gate_up family (the +5.8% ×2 GOAT).

The T0 ranking's #2 family (gdn_proj+proj_concat, 15.6% corrected share) is **at its structural floor** on this stack at the scored posture. Remaining untried families per the T0 ranking: ffn_down 15.6%, attention 11.7% — each, per the C1 lesson, owes an IN-POSTURE marginal-wall census (the R-subtraction method) BEFORE any arm design; today's finding sharpens that rule: isolated-bandwidth arguments are not admissible evidence on this posture.
