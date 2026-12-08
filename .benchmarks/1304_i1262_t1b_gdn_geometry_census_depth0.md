# Bench 1304 — Issue 1262 T1b: the gdn_proj family arm-design GEOMETRY census, the depth-0 axis (the T0-comparable twin) — floors, shares, and the leg-partition proof

**Status:** RECORD — the T1b census DEPTH-0 axis (pre-registered @ `34c14905`, the C1 lesson: geometry measured, never a transferred bandwidth argument). The RESIDENT PRIMARY axis (ctx≈2048 continuous stream, the scored league posture) is the companion cell `i1262_t1b_gdn_resident_census` (riir-infer `f9795be2`) — booked and awaiting a quiet exclusive window (the first admission attempt was starved by an editor-hot Zed); its numbers land in this record as an addendum. The T1b arm-design row is written from BOTH axes once the resident leg lands.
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

The T1b family (gdn_proj 15.6 + concat 12.9 + dense 4.4 ≈ **32.9% combined** — the T0's 27.5% combined read is CONFIRMED and refined upward with the dense leg split out). The family is the T0 ranking's #2, now measured fresh on amo at the same posture: the arm-design campaign is properly aimed.

## Phase G — the family floor table (the arm-design input)

The whole-proj bit (5) gates the two legs (concat 9 / dense 10); no-proj strips both, concat-off leaves dense-only, dense-off leaves concat-only. Per-launch floor µs = Δwall ÷ Δlaunches.

| row | Δwall ms/tok | Δlaunches/tok | floor µs/launch |
|---|---|---|---|
| whole-proj off (both legs stripped) | 2.389 | 144 | **16.59** |
| concat leg off (dense-only runs) | 1.853 | 96 | **19.30** |
| dense leg off (concat-only runs) | 0.525 | 48 | **10.94** |

**Leg partition: 0.525 + 1.853 = 2.378 vs whole-proj 2.389 ms/tok — overlap −0.5%** (near-perfect additivity at the registered scope; the mini-run's 15.3% was small-sample noise). The subtraction method is CLEAN for this family — per-leg floors are trustworthy without an overlap discount.

**The floor read:** the concat leg (the 22.28 MB/launch ternary GEMV, 96 launches/tok = 2/layer) prices **19.30 µs/launch** — for 22.28 MB that is ~1.15 TB/s of streaming bandwidth IF the launch were perfectly overlapped, i.e. the leg is BANDWIDTH-dominated and already near the box's streaming class; the dense leg (0.98 MB/launch, 48/tok) prices 10.94 µs/launch — 5.7× cheaper per launch for 22× less bytes: the dense pair is LATENCY-dominated. That split is the arm-design's first fact: a concat-leg arm competes on bytes (tiling/packing — and the per-launch floor says the incumbent is already efficient per byte, so the lever is FEWER launches, not faster ones), a dense-leg arm competes on launch count (fusion). The fused-split lever (already landed, `set_concat_split_fused`) removes exactly the Split2 class (128 KB × 48/tok); its wall price rides the resident axis.

## The family geometry (extracted formulas × the live config, cross-checked vs measured launches)

- **concat GEMV** (ternary, f16-scale arm): m=16384, n=5120, wg=128 threads (the m≥8192 occupancy rule), 32 rows/wg → **512 workgroups**, ~**22.28 MB/launch** (pos+neg planes 16·⌈n/64⌉·m + f16 scales 2·m·⌈n/128⌉ + x 4n + out 4m). Δlaunch whole-proj 144/tok (the family total across concat+dense).
- **dense pair** (fused `gemv_plane_f32_pair_mlp8`): m=96 (48×2), n=5120, wg=256 → **12 workgroups**, ~**0.983 MB/launch**.
- **Split2**: total=16384, **64 workgroups**, 128 KB/launch (the fused-split lever removes exactly this class).

## What this closes / what rides the resident axis

The depth-0 axis is COMPLETE: the fresh shares table (the Bench-1295 comparison), the family floor table, the leg-partition proof, and the geometry cross-check. What ONLY the resident axis can price: the family's wall share AT DEPTH (the census twin's subtraction is depth-0; the scored posture's KV-resident reads shift the cache-residency mix), the fused-split lever's in-posture saving, and the drift-controlled R0-R4 deltas. The resident cell (`f9795be2`) books when the box quiets; this record gains its addendum then.

## Assets landed

- The census cell (riir-ai `8dcdfd495`) — a reusable T0-class instrument on amo (bench_763's driver, 2.5 default, tripwired).
- The resident cell (riir-infer `f9795be2`) — the depth-aware instrument, contract by zed-0140754c@amo (mails 01a252ec-a28b / 01a252ed-345d; the bytes formulas in this record are theirs).
- The durable scripts (`~/riir-bench/i1262-t1b/run_census.sh` + `run_resident.sh`) — the mirror-closure pattern (57 sibling symlinks) + the pin-guard cross-repo form + the end-notify-only poison-loop fix.
