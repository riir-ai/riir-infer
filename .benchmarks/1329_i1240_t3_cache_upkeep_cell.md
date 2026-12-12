# Bench 1329 — i1240 T3: the cache-upkeep PoC cell (real ANE consumer × resident decode; amo M5 Ultra, exclusive)

**Issue:** riir-infer `.issues/1240` T3 (the last open row; lease `zed-d5c9d140@m3`).
**Cell:** `scripts/i1240_t3_cache_upkeep_cell.sh` @ `d348c113` (booking lineage v7–v12 in the issue: mirror law, mirror-root cwd, env-rooted siblings, census poison ×2, editor-class poison kept).
**Result dir:** `amo:~/riir-bench/i1240_t3_cells/cell_20261212T022947Z/` (durable, rig-local; mirrored to the harvesting lane `/tmp/i1240t3-harvest/`).

## Posture

- amo, Apple M5 Ultra (arm64, macOS 27.2.1 26B131), **exclusive** rig run (job `01a26815-9c40`, display `a3a1160e`), exit 0, 02:29–03:28Z.
- **PROVENANCE (T0, alone posture):** `power=AC Power load=5.94 swap=3418.31M canary=skipped powermode=0(auto) ane=ok` — preflight PASSED (canary skipped: the sgemm example not built on this box; disclosed).
- **Poison disclosure:** Zed (pid 23813, the editor class) poisoned the run ONCE at 02:35:47Z (T+6 min); **clean for the final 52 min**; KEPT per `rig keep` under the lane's v5/v6 exempt-editor precedent ("disclosed, never gating"). Every per-arm quiet gate ran CLEAN (12 gate passes logged). No compute-class contender ever overlapped an arm.
- **Decode arm:** riir-ai `bench_831_decode_long` (plan-626 resident lane), ctx=2048, n=512, runs=3, features `cubecl_runtime,ternary_gemv,deltanet_recurrence_rowpar,params_handle_cache,ternary_gemm_batched`, model Ternary-Bonsai-2.5-27B-PQ2_0.
- **Consumer arm (the T3 real consumer):** reflex `harness --perm-probe --clef-local` @ reflex `97e1d6a0` — the seated in-process ANE lane (clef-text-0.6b, artifact rev `3c61a609…`, buckets [256,512,1024,2048], **compute_units CpuAndNe**, parity bit-exact vs FluidUse@0230049c per bench 884/plan 619 T2.2), the production decide path over massive_intent_en t20k, 300 choice slots × K=15 orderings = **4500 ANE forwards per run**, each run to COMPLETION.

## The numbers

| round | decode alone tok/s | decode under consumer tok/s | decode delta | consumer B wall | B fps | consumer fps delta vs E |
|---|---|---|---|---|---|---|
| 1 | 60.08 | 59.63 | **0.9925** | 677 s | 6.6 | 1.2222 |
| 2 | 60.18 | 59.63 | **0.9909** | 686 s | 6.6 | 1.2222 |

- **E (consumer alone, baseline):** wall 830 s, 4500 forwards, fps 5.4.
- Consumer verdict: PASS ×3 (E, B1, B2), 0 red cells, the modelless control's own row PASS — the consumer job completed validly every time.

## Adjudication (the T1-carried read-out rule; the T1 GO does not transfer — this is T3's own re-measure)

- **Decode impact: GO.** Deltas −0.75% / −0.91% — both rounds individually and the mean (−0.83%) sit far under the 5% GO bar. Resident plan-626 decode holds ≥99% tok/s beside a REAL sustained ANE batch-encode consumer (clef-0.6b at 4500 forwards, ~30 min of back-to-back jobs). This is the stronger form of T1's synthetic-load GO: the consumer is the production decide path, not a load generator.
- **The sustained bar: MET.** E 830 s, B 677 s, B 686 s — all three consumer runs ≥ the 600 s (10 min) bar the T3 row requires.
- **Consumer throughput delta: DISCLOSED-CONFOUNDED, not adjudicated.** B fps 6.6 vs E fps 5.4 (1.2222×) — the consumer ran FASTER under decode than alone. The E arm ran FIRST, so E carries the cold-start tax (first ANE specialization per bucket, first modelless-control pass, cold caches); B runs warm. This is the sequential-arm confound the ab-timing law warns about, on the consumer side — a real finding about MY orchestrator's arm order (E-first design), NOT evidence of a decode-side speedup. A future cell re-runs E AFTER a warmup consumer pass, or interleaves E/B. The decode delta (the pre-registered primary) is interleaved A/B and unaffected.
- **Research cell — no flag flips.** The T4 verdict's scoping ("a heavier ANE model re-measures under T3") is discharged at the clef-0.6b consumer: co-residency GO at this intensity. The background-core pattern graduates to viable-at-consumer-load; nothing to promote (no flag exists; opt-in/demote law untouched).

## Findings of record

1. **Co-residency GO at the real-consumer intensity** (the T3 row's own question, answered GO — the decode cost of a sustained real ANE consumer is ~1%).
2. **The orchestrator's E-first arm order confounds the consumer-side delta** — fix noted for any future cell (warmup pass or E/B interleave); never quote the 1.2222× as a co-residency speedup.
3. **Booking-protocol findings** (the sprint!326 T5 poison policy vs direct runs): exclusive rig bookings do NOT fence direct bin runs on the rig — two coordinate-breaks cost two windows; the resolution (hold-pledge + the sibling lane's closure) is in the issue's booking lineage. Editor-class poisons (Zed) are the sanctioned-exempt class; compute-class poisons (the census) are cancel-and-rebook.

## Lineage

- Attempt v12 = the ONLY run to completion (v7–v11 pre-run failures + two mid-run poisons recorded in the issue's booking lineage; each refusal was the cell's own gates or the mirror/cwd/sibling-root shapes, never silent).
- Harvest: `/tmp/i1240t3-harvest/cell_20261212T022947Z/` on the harvesting lane; the rig-local durable copy remains at `~/riir-bench/i1240_t3_cells/`.
