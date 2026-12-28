# Bench 1376 — i1365 T6: the league-model retarget RE-ADJUDICATION (Puli 1.5 PULI_T1 vs Bonsai-2.5 PQ2_0)

**Record:** T6 of [`.issues/1365`](../.issues/1365_muse_glimmer_arch_lane_puli_league_candidate.md) — the re-adjudication T5 filed when it refused the retarget (bench 1369). **Verdict (delegated-owner, session `3c03ebb2-37cb-41e7-9b1c-2818852bcbf1`, 3 rounds, AGREE final): RETARGET NOT TAKEN** — option C ratified with option B's wording; option A rejected. **Bonsai-2.5 PQ2_0 stands; the scoreboard does not move. The muse_glimmer CUDA-forward integration lane opens now** (`.issues/1375`), with its bars and stop criterion pre-registered here.

## The re-open bar accounting

T5 recorded the re-open bar as three preconditions. Their state at adjudication:

- **(a) kernel + parity pin — MET at GEMV level.** CUDA G1 green end-to-end on the 4090 (`f74dd21c`), Metal G1 green native on amo (`c670af19`, via the platform-neutral host split `122b18c8`); issue fold `6bd690e4`. Issue 1370's parity-pin box (forward pinned against the CPU forward) is still unchecked at HEAD — disclosed, and carried as an integration-lane condition (below).
- **(b) ternary-class quality cell — NOT MET as a comparison.** Only the Bonsai side ran (bench 1375, all 20 categories, harness validated); i1371's comparison box remains unchecked. The row is one-sided by capability and double-anchored: Puli BFCL is unreachable at the puli-fork's serving pin (typed 500 — its minja predates upstream's `unique` filter `0ce8cd114`, which the muse-glimmer-1.5 template uses), and the Puli HE+ arm is staged but not yet run.
- **(c) 1.5 PULI_T1 GGUF on HF — MET.** Byte-pinned at T0; same file both quality halves.

## The capability picture (per arm; primitive ceilings are never engine rows)

| arm | our primitive ceiling | incumbent engine row | reading |
|---|---|---|---|
| 4090 CUDA | **11.7 ms/token (85 t/s)** quantization included; multiply-only 9.1 disclosed but not carried, per bench 1374's own instruction | 94.28 t/s (10.6 ms/token), riir-ai Bench 1179 | **The ceiling is BELOW the incumbent. A cheaper pass schedule is required, and it is not yet shown to work.** The fork decodes the same file end-to-end at 12.4 ms/token — our GEMVs alone take 11.7 of it, leaving ~0.7 ms for attention, k/v, norms, lm_head and sampling (issue 1370's reading, `496bd681`): integrating today's serialized GEMVs would very likely land below the fork. Same rig, exclusive or isolated; tree and build differ; primitive vs engine. |
| m5ultra Metal | **14.0 ms/token (71 t/s)** (device quant included) | 56.6–56.8 t/s (Bench 1161, measured on amo) | The ceiling is above the incumbent, leaving **~3.7 ms for the rest of the forward** — plausible on paper, unproven. ⚠ Cross-box: the Metal ceiling cell ran on bmo; the incumbent row on amo. Disclosed next to the bar. |

Gate/timing provenance: CUDA ceiling = timing job `01a2b4ef-6831` (12/12 gate job `01a2b4dd-2014`), docs commit `00177b78`; Metal ceiling = timing job `01a2b45b-04f8`, gate recorded in `b46576c8`'s commit message (512-block device-vs-host quantizer, no job id recorded — cited that way). First-kernel parity: `f74dd21c` (CUDA) + `c670af19` (Metal).

**No our-engine PULI_T1 GPU engine row exists** (the CPU row 0.158 t/s, bench 1369, remains the only our-engine decode row). The fork's 80.7 t/s (`496bd681`, bench 1365's T4 cells) is the only measured end-to-end GPU PULI_T1 row we cite — it is the integration lane's engineering milestone, **not sufficient alone** to retarget.

## The quality picture (one-sided, double-anchored)

Bonsai-side (bench 1375, `82decc20`): BFCL v4 minus web_search complete — family mean 55.39 (Non-Live 86.69 / Live 79.57 / Multi-Turn 38.12 / Memory 17.20), micro-mean 67.8, HE+ pass@1 0.823. Puli side: no by-us row exists (fork serving gap); vendor card rows are context only.

- **Cross-reads banned:** our measured Bonsai 55.39 is never set against Puli v1's card 54.4 — they differ in model version, category set, reasoning effort, and harness.
- **Anchor bar (harness validation), aggregate-dependent disclosure:** both minus-web_search aggregates clear the pre-registered 52.2 (family mean 55.39, by 3.2 points; micro-mean 67.8). Which of the two was not fixed before scoring. BFCL's own overall 39.81 (web_search folded as 0) sits outside the bar test — it is the leaderboard's own arithmetic, not the pre-registered row.
- **Exact zeros flagged unexplained, non-blocking:** `miss_param` 0.00 and memory `vector` 0.00 pending a check against bench 1375's four silent-failure classes (truncation-by-thinking, BOM, duplicate rows, timeout-kill).

**2026-12-27 addendum (post-verdict, non-gating):** the Puli HE+ arm LANDED (`3b71953f`, i1371 folded): pass@1 0.884 base / **0.835 HumanEval+** (162/164, 2 empties disclosed, posture-matched to the Bonsai arm) — the ternary-class comparison row now exists by us: **Puli 1.5 PULI_T1 (1.81 bpw) 0.835 vs Bonsai-2.5 PQ2_0 (2.06 bpw) 0.823, +1.2 pp at ~12% fewer bits**, within run-to-run of the 1.5 card's FP16-class 82.9. The verdict above STANDS unchanged (HE+ was supplementary and code-only; tool-calling remains unmeasured; the retarget re-fires only via `.issues/1375` T4's bar review) — but the by-us quality half is no longer empty, and it warms the integration lane's motivation. Same addendum context, integration lane: T2 (parity gate) already CLOSED same-day (`0b5de1a6`, CUDA forward pinned vs the CPU forward on the real 1.5 file, 32/32, worst cosine 0.999976) with the blocked-KV Metal read landing 56.3 → 19.6 ms/token (`0e25e066`).

**2026-12-28 CORRECTION (verdict session `78d239ed`, the 1375 T4 round-1 review — supersedes the quality half of the addendum above, capability rows untouched):** (1) the HE+ row is **direction UNRESOLVED**, not "Puli ahead": Bonsai 135/164 carries **27 cap-eaten empties** (135/137 = 98.5 % pass on non-empty) vs Puli 137/164 with 2 empties (137/162 = 84.6 %) — the +1.2 pp exists because Bonsai's empties score as fails; "posture-matched" is nominal (Bonsai lacks `low` effort, ~`xhigh` behavior; Research 043); the Bonsai non-empty rate audits high — check the eval file during the HE+ completion pass. (2) The "~12 % fewer bits" claim is **RETRACTED**: the Puli file is larger (7,485,182,176 B vs 7,253,354,848 B); the bpw labels conflict in-record (this bench says PQ2_0 2.06, bench 1369 says 1.76, Research 043 attaches 1.76 to PTQ1_0) — reconcile before citing any bit advantage. The row above stays as landed but reads "0.835 vs 0.823, direction unresolved pending the empties completion pass" per `.issues/1375` T4 re-fire rule 2.

**2026-12-28 addendum 2 (HE+ completion pass LANDED — resolves the direction of record):** the empties re-ran at raised cap (Bonsai 27 @ 16384: 16 filled, 11 still empty incl. one append write-race; Puli /132 @ 4096, /145 @ 16384 — 164/164). **Completed rows: Bonsai-2.5 PQ2_0 HumanEval+ 0.872 (base 0.896) vs Puli 1.5 PULI_T1 0.835 (base 0.890) — Bonsai leads by 3.7 pp once coverage is equalized; the correction above is confirmed and now measured, not just suspected.** Original rows kept; completion fills additive + disclosed; scores amo evalplus Docker, cache hash unchanged. Rule-2 consequence: HE+ blocks the retarget only at > 8 tasks trailing — 3.7 pp (~6 tasks) does NOT block; it also does not argue for one. Record: bench 1375's HE+ supplementary arm carries the full pass.

## The verdict conditions (folded into the integration lane, `.issues/1375`)

Pre-registered bars (decode-only, necessary but not sufficient — a retarget review also owes prefill rows; our engine has no batched prefill for muse_glimmer, bench 1369):

| Bar | Rate | Time per token | Meaning |
|---|---|---|---|
| CUDA retarget review | ≥ 94.28 t/s | ≤ 10.6 ms | end-to-end engine row; incumbent row conditions matched or disclosed at review time |
| Metal retarget review | ≥ 56.6 t/s | ≤ 17.7 ms | end-to-end engine row; ⚠ cross-box caveat above rides this row |
| Fork parity | 80.7 t/s | 12.4 ms | engineering milestone only — not sufficient alone to retarget |

- **Stop criterion, tested first:** prototype the pass schedule before building the full CUDA forward. If the GEMV work plus an estimate of the other stages cannot fit 10.6 ms, record the CUDA retarget as unreachable on this design. Whether to continue for Metal or fork parity is then a separate call.
- **Parity gate:** no GPU engine row counts until the forward is pinned against our CPU forward on the real 1.5 file, by greedy walk or logits (the bench 1367 instruments).
- **Quality ownership split:** the integration lane does not fix Puli BFCL (the fork's missing `unique` template filter is the fork's bug — the upstream parser host route, upstream `0ce8cd114`, is the remeasure path, filed as `.issues/1376`). The staged Puli HE+ run stays in i1371's scope, matching Bonsai's effort/token-cap posture, differences disclosed; HE+ covers code only — tool-calling stays unmeasured.
- **Tool calling:** muse_glimmer tool-call parsing is verified in OUR engine before any retarget.
- **Metal opponent:** the fork aborts on type 43 under Metal — no same-file opponent arm exists there; the league-law treatment is settled BEFORE any Puli Metal league row publishes.

## League row (published verbatim)

> **Puli 1.5 PULI_T1: tracked candidate.** Retarget not taken: no GPU engine row in our engine (CPU row 0.158 t/s); CUDA primitive ceiling (85 t/s) below the incumbent's engine rate (94.28); by-us quality one-sided. **Bonsai-2.5 PQ2_0 stands.**

## Provenance

- Delegated-owner verdict session `3c03ebb2-37cb-41e7-9b1c-2818852bcbf1` (claude_code+advisor reviewer), 3 rounds — R1 REVISE (ratified C-with-B's-wording, rejected A), R2 AGREE-with-conditions, R3 AGREE-final; every condition folded above.
- Inputs (all source-read, never mail-read): bench 1369 (the T5 refusal + league rows), bench 1374 (primitive cells + optimization phase), bench 1375 (the Bonsai quality row), bench 1365 (the T4 reference cells incl. the fork's 80.7), `.plans/644` (anchors + disclosure set), `.issues/1370` (`496bd681` engine-bar arithmetic).
- The 1370 lease holder (katgpt-rs-64@amo) contributed the 0.7-ms-residue reading and the rig-matching caution (restated from issue 1370 — one source, cited once).
- Working-tree note: two i1370 doc files were found rolled back in the shared checkout mid-session (stale-blob restore, confirmed unintended by the holder, restored from HEAD); this doc's commits are path-scoped.
- Related: bench 1369 · 1374 · 1375 · 1365; `.issues/1365` · `.issues/1370` · `.issues/1371` · `.issues/1375` (integration lane) · `.issues/1376` (Puli BFCL remeasure); `.plans/644`.
