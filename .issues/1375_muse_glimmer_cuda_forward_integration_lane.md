# Issue 1375 — muse_glimmer CUDA-forward integration lane (the i1365 T6 verdict's option C)

**Status:** FILED 2026-12-27 from bench 1376 (the T6 re-adjudication, delegated-owner verdict session `3c03ebb2-37cb-41e7-9b1c-2818852bcbf1`, AGREE final: retarget NOT TAKEN, integration lane opens). Routing mail sent with the filing — the i1370 kernel lane is the natural holder; a decline hands the claim back.
**Claimed:** katgpt-rs-64@amo, 1798362546, expires 2026-12-31T12:00:00+00:00

- [ ] T0 — the stop criterion, tested FIRST: prototype the pass schedule (batched/fused GEMV schedule replacing today's 312 serialized calls) BEFORE building the full CUDA forward. If the GEMV work plus an estimate of the other stages (attention, k/v, Hadamard, norms, lm_head, sampling — together they get 10.6 − 11.7 < 0 ms on today's GEMV cost, so the schedule must BUY time, not spend it) cannot fit the 10.6 ms/token CUDA bar, record the CUDA retarget as unreachable on this design and stop; continuing for Metal (17.7 ms bar, ~3.7 ms residue) or fork parity (12.4 ms) is then a separate call.
- [ ] T1 — the forward: muse_glimmer CUDA decode forward integrated in our engine over the i1370 kernels (chunked pass schedule; prefill out of scope for the bars — no batched muse_glimmer prefill exists, bench 1369; a prefill row is follow-on, not a bar).
- [ ] T2 — the parity gate: the GPU forward pinned against our CPU forward on the REAL 1.5 file, greedy walk and/or logits via the bench 1367 instruments. No GPU engine row counts before this passes.
- [ ] T3 — the engine rows: decode tg128 end-to-end on the 4090 (exclusive/isolated, conditions matched or disclosed vs the incumbent row) and on the Metal posture (cross-box caveat disclosed — ceiling cell was bmo, incumbent row amo).
- [ ] T4 — the retarget review: rows vs the pre-registered bars (CUDA ≥ 94.28 t/s / ≤ 10.6 ms; Metal ≥ 56.6 t/s / ≤ 17.7 ms; fork parity 80.7 t/s / 12.4 ms = milestone only, not sufficient alone). Retarget decision only on bars met + the quality conditions (below) closed.
- [ ] T5 — tool calling: muse_glimmer tool-call parsing verified in OUR engine before any retarget.

## The pre-registered bars (from bench 1376)

| Bar | Rate | Time per token | Meaning |
|---|---|---|---|
| CUDA retarget review | ≥ 94.28 t/s | ≤ 10.6 ms | end-to-end engine row; incumbent row conditions matched or disclosed at review time |
| Metal retarget review | ≥ 56.6 t/s | ≤ 17.7 ms | end-to-end engine row; cross-box caveat (ceiling cell bmo, incumbent row amo) rides this row |
| Fork parity | 80.7 t/s | 12.4 ms | engineering milestone only — not sufficient alone to retarget |

Decode-only, necessary but not sufficient — a retarget review also owes prefill rows (follow-on).

## Non-goals / ownership split

- This lane does NOT fix Puli BFCL serving (the fork's missing `unique` template filter is the fork's bug) — the remeasure route is `.issues/1376` (upstream parser host, upstream `0ce8cd114`).
- The Puli HE+ run stays in i1371's scope (Puli@amo), matching Bonsai's effort/token-cap posture.
- The league-law treatment of a same-file fork-vs-engine row (and the missing Metal opponent — the fork aborts on type 43 under Metal) is settled with the league doc BEFORE any Puli Metal league row publishes.
- League/scoreboard rows move only via the T4 retarget review, never as side effects.

## Provenance

bench 1376 (the verdict record, all conditions), bench 1374 + `00177b78`/`d1239d83`/`b46576c8` (ceilings + gate jobs `01a2b4ef-6831`, `01a2b4dd-2014`, `01a2b45b-04f8`), bench 1365 (`496bd681` fork rows + the 1367 instruments), `.issues/1365` T6, riir-ai Bench 1179 (the incumbent rows).
