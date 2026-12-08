# Bench 1304 — Issue 1262 T1b: the gdn_proj family arm-design GEOMETRY census, the depth-0 axis (the T0-comparable twin) — floors, shares, and the leg-partition proof

**Status:** RECORD — the T1b census DEPTH-0 axis (pre-registered @ `34c14905`, the C1 lesson: geometry measured, never a transferred bandwidth argument). The RESIDENT PRIMARY axis (ctx≈2048 continuous stream, the scored league posture) is the companion cell `i1262_t1b_gdn_resident_census` (riir-infer `f9795be2`) — booked and awaiting a quiet exclusive window (the first admission attempt was starved by an editor-hot Zed); its numbers landed as the ADDENDUM below (00:06:50Z, exit 0, no rig poison flag, R0 bookend spread 2.2%). The arm-design facts close this census; the arm BUILD is a fresh claim.
**Date:** 2026-12-08 (run 00:03:37–00:04:33Z on amo, exclusive job `fa76be39` / booking `01a252f6-8195`, exit 0)
**Session:** zed-839946f1@amo (the i1262 T1b lease, renewed @ `34c14905`; cell `8dcdfd495` = riir-ai `crates/riir-gpu/tests/i1262_t1b_gdn_geometry_census.rs`, bench_763's proven driver verbatim)
**PROVENANCE (quoted, the box-state law):** `power=AC Power load=3.31 swap=22.88M canary=skipped powermode=0(auto)` — preflight PASSED; wait-for-quiet probe 1 at load 3.1.
**Scope:** TOKENS=24 × RUNS=5 (run 0 warm-up, median of runs 1..), the bench_763 cadence, RUN_TOKEN_STRIDE 997 freshness; the composed caches-ON posture; the league 2.5 pin `Ternary-Bonsai-2.5-27B-PQ2_0.gguf`.
**Poison adjudication:** the rig flagged POISON ×1 at 00:04:22Z (Zed pid 683 editor-hot) — the run ended 00:04:33Z, so the overlap is the final ~11 s. All measurement legs (Phase B + C + G) completed BEFORE the tail; the post-poison output is the static geometry printout. The walls pass the internal-consistency check (dense-leg 10.94 µs/launch < whole-proj 16.59 < concat-leg 19.30 tracks the 0.98 MB vs 22.28 MB per-launch bytes ratio — contamination would inflate, not re-order). Walls taken as VALID with this caveat recorded; the resident axis re-adjudicates independently.

## The ALL baseline reproduces T0 (the instrument-validity proof)

wall 14.51 + drain 0.81 = **15.32 ms/token (65.26 tok/s), 1127 launches/token** — vs the T0/Bench-1295 baseline 15.21 ms/token @ 1127 launches/tok (bmo, 12-02): the fresh 2.5 re-measure on amo reproduces the predecessor census within ~0.7% wall and EXACTLY on launch structure. The stage-subtraction instrument is valid on this box.

## Phase C — the fresh per-stage shares (amo, 2.5 pin; T0 comparison inline)

| stage | Δ ms/tok | share | T0 share | launches/tok |
|---|---|---|---|---|
| ffn (whole) | 7.09 | **46.3%** | 46.1% | 871 |
| deltanet (whole) | 5.30 | 32.5% | 32.7% | 551 |
| ffn_gate_up | 4.40 | 28.7% | 28.0% | 1063 |
| ffn_down | 2.62 | 16.1% | 15.6% | 1063 |
| **gdn_proj** | **2.39** | **15.6%** | 15.5% | **983** |
| attention (whole) | 1.84 | 11.3% | 11.7% | 967 |
| **gdn_proj_concat** | **1.97** | **12.9%** | 12.0% | **1031** |
| gdn_outproj | 1.58 | 10.3% | 9.5% | 887 |
| gdn_prerec | 0.90 | 5.8% | 6.1% | 983 |
| gdn_out_gemv | 0.69 | 4.5% | 4.7% | 1079 |
| **gdn_proj_dense** | **0.67** | **4.4%** | 3.5% | **1079** |
| gdn_pre_betal2 | 0.66 | 4.3% | 4.5% | 1031 |
| gdn_recurrence | 0.50 | 3.3% | 2.3% | 1079 |
| gdn_out_rot | 0.48 | 3.1% | 3.4% | 983 |
| ffn_swiglu | 0.58 | 3.5% | 1.0% | 1063 |
| ffn_rotate | 0.54 | 3.3% | 2.1% | 1063 |
| input_norm | 0.99 | 6.1% | 4.2% | 1062 |
| mid_norm | 0.95 | 5.8% | 3.7% | 1063 |
| gdn_pre_conv | 0.16 | 1.1% | 1.4% | 1079 |
| gdn_out_zgate | 0.14 | 0.9% | 1.1% | 1079 |
| tail_norm | 0.37 | 2.3% | 0.0% | 1126 |
| tail_lm_head | 0.54 | 3.3% | 2.6% | 1125 |

**The family share (CORRECTED — the original 32.9% "combined" double-counted):** the whole-proj row (144 launches × 16.59 µs = 2.389 ms/tok = **15.6%**) IS the family — concat and dense are its LEGS, already inside that share (the legs' standalone subtraction reads 12.9% and 4.4% with shared-resource overlap; the floor-derived decomposition is ~12.1% + ~3.4%). The resident R3Δ 2.400 ms/tok (14.8%) confirms the family at ~15%. The T0 "27.5% combined" figure carries the same double-count suspicion and needs the same correction pass when next cited.

## Phase G — the family floor table (the arm-design input)

The whole-proj bit (5) gates the two legs (concat 9 / dense 10); no-proj strips both, concat-off leaves dense-only, dense-off leaves concat-only. Per-launch floor µs = Δwall ÷ Δlaunches.

| row | Δwall ms/tok | Δlaunches/tok | floor µs/launch |
|---|---|---|---|
| whole-proj off (both legs stripped) | 2.389 | 144 | **16.59** |
| concat leg off (dense-only runs) | 1.853 | 96 | **19.30** |
| dense leg off (concat-only runs) | 0.525 | 48 | **10.94** |

**Leg partition: 0.525 + 1.853 = 2.378 vs whole-proj 2.389 ms/tok — overlap −0.5%** (near-perfect additivity at the registered scope; the mini-run's 15.3% was small-sample noise). The subtraction method is CLEAN for this family — per-leg floors are trustworthy without an overlap discount.

**The floor read (CORRECTED per verdict round `1b9341f3` — the original "bandwidth-dominated / already at streaming class" claim applied the whole-model rate to the leg):** the concat leg streams **2.15 GB/tok** (96 launches/tok × 22.28 MB — 2/layer, GEMV + Split2) and prices 2.352 ms/tok at depth ⇒ **~0.91 TB/s achieved on the leg** (the depth-0 floor reads ~1.15 TB/s) versus **~1.7 TB/s for the whole-model R0 stream** — the leg is NOT at the box's streaming class: a **kernel-efficiency residue of ~0.3–1.1 ms/tok (2–7% of ALL) is unexplained and untested** (tiling/packing/occupancy class). Of the leg's 2.352 ms, bytes at whole-model rate ≈ 1.26 ms + launch overhead 96 × 6–10 µs ≈ 0.6–1.0 ms, leaving 0.3–0.5 ms (up to 1.1 ms) unattributed — a delta read can understate the true rate via cache effects, so the residue is a MEASURED question (the isolated concat-GEMV microbench vs a streaming-copy ceiling decides it), not a closable one. The dense leg (0.98 MB/launch, 48/tok) prices 10.94 µs/launch — latency-dominated, near-noise at depth (0.440 ms/tok). The fused-split lever (already in-tree, `set_concat_split_fused`) removes exactly the Split2 class and was MEASURED-REFUSED at depth (R4 −4.5%).

## The family geometry (extracted formulas × the live config, cross-checked vs measured launches)

- **concat GEMV** (ternary, f16-scale arm): m=16384, n=5120, wg=128 threads (the m≥8192 occupancy rule), 32 rows/wg → **512 workgroups**, ~**22.28 MB/launch** (pos+neg planes 16·⌈n/64⌉·m + f16 scales 2·m·⌈n/128⌉ + x 4n + out 4m). Δlaunch whole-proj 144/tok (the family total across concat+dense).
- **dense pair** (fused `gemv_plane_f32_pair_mlp8`): m=96 (48×2), n=5120, wg=256 → **12 workgroups**, ~**0.983 MB/launch**.
- **Split2**: total=16384, **64 workgroups**, 128 KB/launch (the fused-split lever removes exactly this class).

## What this closes / what rides the resident axis

The depth-0 axis is COMPLETE: the fresh shares table (the Bench-1295 comparison), the family floor table, the leg-partition proof, and the geometry cross-check. What ONLY the resident axis can price: the family's wall share AT DEPTH (the census twin's subtraction is depth-0; the scored posture's KV-resident reads shift the cache-residency mix), the fused-split lever's in-posture saving, and the drift-controlled R0-R4 deltas. The resident cell (`f9795be2`) books when the box quiets; this record gains its addendum then.

## ADDENDUM — the RESIDENT PRIMARY axis (00:05:56–00:06:50Z, exclusive job `248861ea` / booking `01a252f6-81d0`, exit 0, riir-infer pin `a8f0586f`)

The scored league decode posture: ONE reset, ctx-warm 2048 dispatch-only (32.4 s), resident ring k=8 seeded from the warm-tail argmax (token 248046), continuous `resident_enqueue` bursts (24/lap × 3 laps per row, median), R0 bookends lead/mid/mid2/trail. Script WARN: Zed Dev editor live — but the rig raised NO poison flag and the R0 bookend spread is **2.2%** (15.960–16.319 ms/tok, well under the 15% drift discount): the window held.

| row | resident ms/tok | launches/tok | MB/launch | MB/tok | GB/s | fingerprint |
|---|---|---|---|---|---|---|
| R0 ALL (lead) | 15.960 | 1144 | 24.49 | 28007 | 1754.9 | 318a5c9c55264d85 |
| R1 −concat | 13.883 | 1048 | 2.12 | 2219 | 159.8 | 336a69f55e3cf627 |
| R0 ALL (mid) | 16.058 | 1144 | 24.49 | 28007 | 1744.1 | 8a7f8b7575135185 |
| R2 −dense | 15.795 | 1096 | 22.50 | 24656 | 1561.0 | 8a7f8b7575135185 |
| R0 ALL (mid2) | 16.235 | 1144 | 24.49 | 28006 | 1725.1 | 8a7f8b7575135185 |
| R3 −both | 13.834 | 1000 | 0.13 | 131 | 9.5 | b4111f40218c6225 |
| R4 +fused-split | 16.972 | 1096 | 24.36 | 26690 | 1572.6 | b4111f40218c6225 |
| R0 ALL (trail) | 16.319 | 1144 | 24.49 | 28007 | 1716.2 | b4111f40218c6225 |

**R0 median 16.235 ms/tok** — the resident ALL baseline at depth; the depth-0 twin read 15.32: KV-resident reads add ~0.9 ms/tok (~6%) — the census twin structurally UNDERPRICES the family at depth.

**The deltas (vs the R0 median):**
- **R1 −concat: 2.352 ms/tok (14.5% of ALL)** — the concat leg dominates the family at depth (its 2.15 GB/tok streams at ~1.6-1.75 TB/s achieved — ALREADY at the box's streaming class).
- **R2 −dense: 0.440 ms/tok (2.7%)** — the dense leg is near-noise at depth.
- **R3 −both: 2.400 ms/tok**; additivity R1Δ+R2Δ=2.792 vs R3Δ 2.400 → **14.0% overlap at depth** (the depth-0 twin read −0.5%: the legs share L2/DRAM paths once KV is resident — per-leg floors discount 14% at depth).
- **R4 +fused-split: −0.738 ms/tok (the lever LOSES 4.5% at depth) — a measured REFUSAL.** Removing Split2 (−48 launches/tok, 1096 vs 1144) does not pay for the fusion's re-read cost at depth; the fused-split row keeps the stream semantics (bit-identical outputs by construction — no fingerprint assert there).

**Mask-engagement proof:** R1/R3 fingerprints differ from the R0 lead (the asserts passed); the picks diverge exactly as the masks imply (R1's stream breaks from the ALL pattern immediately; R3's collapses to a degenerate `7850` repeat — the projection removed, the recurrence rides its residual). R0's own fingerprint evolves across bookends (the continuous stream's picks legitimately drift) — cross-row comparison is valid against the immediately-preceding state, which is how the assert is built.

**P2 sync twin: 14.428 ms/tok @ 1125 launches/tok** — agrees with the depth-0 cell's 15.32 @ 1127 within ~6% (the two instruments cross-validate; both T0-comparable).

## The arm-design facts (the census's deliverable, both axes)

1. **The family at the scored posture: ~2.4 ms/tok of 16.2 (~15%), dominated by the CONCAT leg (2.35 of 2.79 ms).** The dense leg is 0.44 ms — near-noise.
2. **The concat leg streams at ~1.6-1.75 TB/s achieved (2.15 GB/tok) — already at the box's streaming class.** The depth-0 read said it and the depth read confirms: the lever is FEWER LAUNCHES (the 96/tok = 2/layer concat launches amortized across tokens — a batched multi-token concat), NOT faster launches.
3. **The fused-split arm is OUT** (measured −4.5% at depth): Split2 removal does not pay at the scored posture. The `set_concat_split_fused` lever stays default-off; the incumbent stays byte-identical (the demote law — no code change).
4. **The dense leg (0.44 ms at depth) does not justify an arm.** The gdn_proj_dense sub-class is closed as a target.
5. **Additivity discount at depth: 14%** — any depth-posture A/B prices per-leg deltas with this overlap bound, never the raw subtraction.

## ADDENDUM 2 — the DECIDING MICROBENCH (00:21:48–00:24:53Z, exclusive jobs `7a39238e` v1 + `7344e9df` v2, exit 0 both, riir-infer @ the correction fold)

The pre-registered deciding cell (the issue's corrected arm-design row): the concat GEMV ISOLATED at the exact family shape (m=16384, n=5120, synthetic u64-invariant weights, rowtiled8 wg=128 — the incumbent launch the forward rides), no model load.

- **v1 (per-launch drain): VOID** — 237.7 µs/launch = the sync floor dominating (the `read_one` drain alone ran 165.9 µs for the volume); the kernel's streaming time was hidden inside the drain overhead. Audited in-cell; the amortized variant replaced it.
- **v2 (amortized drain, i1168 phase-(d) pattern — bursts of 64 back-to-back launches, one read per burst): 34.8 µs/launch median over 200 laps ⇒ 643 GB/s.**

**The decision (rule v2, isolated-vs-in-situ — the honest comparable): the KERNEL-EFFICIENCY ARM OPENS.**
- **Screening baseline: 34.8 µs/launch isolated (643 GB/s).** The in-situ leg runs 0.91 TB/s against the 1.7 TB/s whole-model stream (~54%) — a kernel-efficiency residue exists. (The cross-posture figures — "38% of class", "13.2 µs at the class" — were REMOVED per verdict round 2: they divide an isolated rate by an in-situ rate, and no same-harness ceiling was measured; a streaming-copy ceiling row rides the arm's first commit.)
- The in-situ leg read (~1030 GB/s midpoint, 24 µs/launch-equivalent) EXCEEDS the isolated kernel — the forward's pipelined queue overlaps launches; the depth census's leg rate was pipelining-confounded (the verdict round's cache-effect caveat, now measured directly).
- **The arm's target: lift the isolated kernel toward the streaming class.** Headroom ≈ (1 − 643/1700) × the leg's bytes-time — up to ~1.1 ms/tok if the kernel reaches the class; the honest first rung is the isolated-vs-in-situ gap itself. **This microbench is the arm's SCREENING instrument: 34.8 µs/launch is the baseline any tiling/packing/occupancy change must beat at the same harness** (a screening win is NOT evidence of an in-posture win — the GATE stays the league A/B at the scored posture: ctx2048 ≥ 1.00×, tg128 ≥ 1.00×, walk pins EXACT).
- The free levers the arm tries FIRST (zero new code): `RIIR_GDN_CONCAT_WG` pin {64,128,256} (the wg sweep), `set_dense_pair_wg`, the in-tree interleaved-2-bit layout twin (`launch_interleaved` — one coalesced stream instead of two bit-planes; credited to the EXISTING in-tree work, not to any verdict proposal).

Caveats recorded: the in-situ 1030 is pipelining-confounded (both directions of the comparison carry uncertainty); the D2H drain (120 GB/s) is a floor, not a ceiling; the burst-boundary drain cost ~2.9 µs/launch (64× amortized) is small but nonzero.

**Pre-registration disclosure (verdict round 2, non-blocking):** the v2 decision-rule commit `a1f0e9e9` was stamped 00:25:02Z — 9 s AFTER the v2 result window ended (00:24:53Z). The job was queued before the commit and the rule names no numeric threshold: a WEAK pre-registration. Disclosed rather than called clean; the direction (kernel-efficiency) was already mandated by verdict round 1 regardless.

## ADDENDUM 3 — the same-harness STREAMING CEILING (job `b9b857b5`, 00:31:42Z, exit 0, v3 @ `69aa67db`)

The verdict round 2's named cheap fix, landed: `CopyCubeCL` (the in-tree elementwise copy) over the same total traffic as the GEMV leg (n = bytes/8 f32: 4n read + 4n write = 22.37 MB moved — the GEMV's read-mostly accounting), amortized drains, same run.

| instrument | rate | reading |
|---|---|---|
| **GEMV isolated** | **643 GB/s** (34.8 µs/launch, burst=64, reproducible v2+v3) | the kernel itself |
| **CopyCubeCL ceiling** | **1124 GB/s** (19.9 µs/launch, same total traffic, same harness) | the achievable elementwise streaming rate |
| In-situ leg (depth) | ~1030 GB/s | pipelining-confounded (the forward's queue overlaps launches) |
| Whole-model R0 stream | ~1700 GB/s | bigger reads + deeper overlap; a different class |

**THE DECISION: the GEMV runs at 57% of the same-harness copy ceiling — the KERNEL-EFFICIENCY ARM OPENS with a measured target.** Headroom ≈ (1 − 643/1124) × the leg's 2.352 ms/tok ≈ **1.0 ms/tok (~6% of ALL)** at full closure; even partial closure (800-900 GB/s) is worth 0.4-0.7 ms/tok — above the bars' discrimination class (R4 resolved 4.5%, bookends 2.2%). Honest bound: the copy kernel is simpler than the GEMV (no trit decode, no scale application) — 1124 GB/s is the ELEMENTWISE ceiling and the arm's realistic target is partial closure; the microbench is the arm's screening instrument (34.8 µs/launch = the baseline any change must beat at the same harness), and the gate stays the league A/B at the scored posture.

**The arm's first rungs (screened, both REFUSED by the wg sweep + the interleaved twin — see the screening read):** wg is on a plateau (64/128/256 all 642-644 GB/s); the interleaved 2-bit layout is SLOWER (36.7 µs, 1.06×). The remaining lever classes for the arm: vectorized loads (128-bit), scale prefetch/layout, split-K across n, L2-friendly plane ordering — real kernel work, fresh claim, screened on this microbench, gated on the league A/B.

## Assets landed

- The census cell (riir-ai `8dcdfd495`) — a reusable T0-class instrument on amo (bench_763's driver, 2.5 default, tripwired).
- The resident cell (riir-infer `f9795be2`) — the depth-aware instrument, contract by zed-0140754c@amo (mails 01a252ec-a28b / 01a252ed-345d; the bytes formulas in this record are theirs).
- The durable scripts (`~/riir-bench/i1262-t1b/run_census.sh` + `run_resident.sh`) — the mirror-closure pattern (57 sibling symlinks) + the pin-guard cross-repo form + the end-notify-only poison-loop fix.
