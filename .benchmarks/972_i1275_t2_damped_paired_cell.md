# Bench 972 — Issue 1275 T2: the damped-control proper cell (a vs b2, matched-load, deduped corpus)

**Status:** LANDED — **the pre-registered GOAT gate FAILS on the wall axis** (paired UB95 +4.9 s > 0); the token cut REPRODUCES (paired mean −98.4 tok = −24.8%, bootstrap CI [−164, −46], strictly < 0); quality is at ceiling on BOTH arms (36/36 = 100% exact-match — the dedupe fixed the duplicate-id defect but NOT the difficulty ceiling, so NI at δ is untestable at ceiling AGAIN, the same honest caveat the closed cell carried). Disposition per the issue's own rule ("promotion talk only on a pass"): **new_damped stays DEMOTED — no promotion**; the honest residue is narrower than the closed cell suggested: the token cut is real, the wall win is NOT (the closed cell's b2 wall win rode a −22% med artifact under per-row load spread 42.0/14.0 — matched load reverses it).
**Date:** 2026-12-09
**Session:** zed-8c75d475@amo (lease `.issues/1275`, exp 2026-12-09T17:30Z)
**Issue:** riir-infer 1275 (T2/T3); the closed cell: riir-infer 1260 T2.3 (HISTORY row)
**Venue:** bmo (the cell-of-record box; re-venued from amo per the head-of-line report — the venue-change disclosure and the poison incident + retry line are folded in `.issues/1275`)

## Posture (pinned before the run)

- **Model:** qwen3.8-27b-Q4_K_M (17.5 GB, packed Q4 posture, the 1260 leg-5 recipe: DENSE_MM2D=0, ATTN_TENSOR=0, MM2D_F16ACT=0), Metal (wgpu<msl>, 64 layers = 48 GDN / 16 attn, ctx 4096, chunk 64).
- **Arms:** `a` (T=1 stock) vs `b2` (the modelless damped control, K=2 — the closed cell's winning K). Adapter dir pinned but unused by these arms (the c-arms stay CLOSED-NEGATIVE per the issue's constraint).
- **Corpus:** quest = `riir-train data/i1275_quest_dedup.jsonl` (36 rows = ALL 36 unique ids, `--per-domain 100 --dedupe`, commit `9dc68962`; the generator's full domain inventory grid 16 / stone 12 / logic 8); clippy = `clippy_l4_rlvr.jsonl` first-80 (fresh ids, new state dir). 116 items/arm.
- **Pins:** i1260-t2 v2 verbatim (chat-template thinking-on, greedy, max_new 2048, answer after `</think>`); manifest binds corpus BLAKE3 `7e286ad0fbb23591…`.
- **Matched load:** bmo Exclusive job `f5971a68` (01a25879-31b7), the box's only job for the whole window (0 co-tenants), load 1.35 in the per-row PROVENANCE line, power=AC, ane=ok.

## The pre-registered gates (word-for-word from `.issues/1275` T2) → verdicts

| Gate | Pre-registration | Measured | Verdict |
|---|---|---|---|
| **Quality (NI at δ)** | paired NI at δ = max(1.0pp, 2.5·SE) on the 36-item exact-match delta | 36/36 vs 36/36 — paired delta 0.00pp (36 ties, 0 wins, 0 losses) | **UNTESTABLE at ceiling** (both arms 100%; the corpus dedupe did not break the ceiling) |
| **Wall (UB95 < 0)** | b2 wall vs a wall, paired, matched-load, per-row PROVENANCE | paired mean −996 ms, median +4596 ms, bootstrap 95% CI **[−8.6 s, +4.9 s]**; b2 faster on 13/36 rows, a faster on 23/36 | **FAIL** (UB95 > 0; b2 wins are idiosyncratic — grid:11 −95 s, grid:1 −39 s — not a systematic win) |
| **Token cut reproduces** | the closed cell's −46% claim beside the gate | paired mean −98.4 tok (−24.8% of a's 396), bootstrap CI [−164, −46] strictly < 0; medians 277 → 238 (−14%) | **REPRODUCES (smaller)**: direction confirmed, magnitude ~half the closed cell's claim (its −46% med was computed on the contended box) |
| **Per-token cost** | (implied by the wall gate) | tok/s 6.69 (a) vs 5.11 (b2) — b2 pays **−24% per-token throughput** for the −25% token count → near-exact wash on wall | the mechanism named: damped control saves tokens but pays per-step state work; wall-neutral at matched load |

## The honest read (why the closed cell's wall claim didn't survive)

The closed cell measured wall medians 53.8 s (b2) vs 68.9 s (a) under per-row load spread 42.0/14.0/2.8/1.4/1.5 — the b2 rows rode the QUIETER windows, and the issue's own wall caveat said exactly this: "the b2-beats-stock WALL claim needs a matched-load re-cell before any promotion talk." This cell is that re-cell, and the caveat's suspicion is CONFIRMED: at matched load the token cut (−25%) and the per-token cost (+24% latency) cancel — b2 is wall-NEUTRAL vs stock on the same box, with a wide CI (±4-9 s) that includes both a small win and a small loss.

## The arm-uniform clippy half (extraction coverage only)

Both arms extracted code on 80/80 clippy rows (the T1b extractor fix working as designed in the fresh state dir). The clippy rows are NOT scored here — T2's pre-registered gate is quest-focused (NI + wall); scoring the fresh 160 rows through the T2.3 verifier is a cheap follow-up (the texts are stored) but adds no signal to THIS gate and was not pre-registered.

## Disposition (T3)

**new_damped: DEMOTED — no promotion.** The gate's own rule was "promotion talk only on a pass"; the wall axis FAILED and the quality axis is ceiling-untestable. What survives honestly:
1. The **token cut is real and reproducible** (−25% matched-load vs −46% contended) — the damped control genuinely shortens generations.
2. The **wall neutrality mechanism is measured**: per-token throughput −24% cancels the token count −25%. Any future lane wanting the token cut must attack the per-step cost, not just K.
3. The **quest corpus ceiling is a corpus defect, not a model defect**: 36/36 on both arms means the CSP domains are saturated at this model scale. A harder quest corpus (outside the plan333 family — the generator's inventory is exhausted) is a prerequisite for ANY future NI gate in this lane.
4. The SMELT guard stands unchanged; the adapter arm stays CLOSED-NEGATIVE.

## Provenance

`PROVENANCE: power=AC Power load=1.35 swap=17882.56M canary=skipped powermode=0(auto) ane=ok` (per-row, bmo, AC, quiet exclusive). Durable evidence: `bmo:~/uzu27b/runs/i1275_t2_damped/` (rows.jsonl 232 rows = 2×116, manifest BLAKE3-bound). Log: bmo `~/.agent-mail/jobs/logs/01a25879-31b7-73ef-822b-0664f5971a68.log`. Retry lineage (4 cancelled/failed bookings: poison ×2, StateLock ×1, silent-loss ×1) folded in `.issues/1275`.
