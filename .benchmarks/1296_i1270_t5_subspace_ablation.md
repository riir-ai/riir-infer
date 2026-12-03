# Bench 1296 — i1270 T5 subspace-ablation arm: fixture gates + first real cell (qwen3.5-0.8B)

**Date:** 2026-12-03 · **Box:** bmo (M5 Ultra 96GB, shared lane, load 2.4-3.3/30, 64 GiB free, AC) · **Session:** zed-fca0ecf0@amo, epoch 1796288067 · **Lease:** `.issues/1270` exp 2026-12-05T08:54:27Z

**Code:** T5 landed `c8121752` + fix chain through `1d21061e` (eigenvector indexing; F16 foreign-mode-off arms; F16 Gram-Schmidt ‖q‖²; F17 honest-rank count; clone fix; F17 SNR scale 16 + relative-collapse assert; Band struct after the mean/max swap). Job `01a23b58` (bmo shared) ran gates + real cell chained, exit 0.

## Gates (F1–F18, 60 asserts)

`test result: ok. 1 passed` — 92.62 s dev profile, isolated `/tmp/i1270t5`. New arms:

- **F16 singular-mass law**: removing span(top-r) removes EXACTLY Σ_{i≤r} σ_i² of ‖C‖²_F (rel 1e-4) at every rung — the matched directions ARE the singular directions of the centred cross-covariance.
- **F16 refusals**: NoRelationCarrier (zero-carrier store), IntactFoldDegenerate (constant states), NoForeignStore, DepthMismatch.
- **F17 localizability** (planted+noise, d=1024): target project-out collapses the held-out read far below its matched-random band (dominance ≥ 20, measured ≫ 100); band stays near intact; foreign-substitute adds nothing over plain removal; records well-formed.
- **F17 honest-rank finding**: the helix3 integer pool 0..=99 makes sin(πx) ≡ 0 — the period-2 sine column vanishes and the relation's carrier rank is 8, not 9 (the floor drops it; the rank is the honest rank of C, never the target's width). The T1/T2 numbers cells therefore read a rank-8 relation.
- **F18 payload**: G1 ×2 bit-identical, v3 round-trip, parse laws (thin band, bad foreign id, mode-1 missing foreign).

## Real cell (qwen3.5-0.8B-Base-Q8_0, dense, CPU)

`--concept all --max-number 99 --readout last-token --readiness --shots 4 --ablation` → 100 numbers + 12 months identified (probe digests `5f6a2cfc…`, `b5644b0a…`); captures 11.4 s + 0.6 s; matched layers [2, 5, 8, 11, 14, 17, 20, 23]; census 0.3 s; readiness probe 162.8 s; **T5 ablation 112 records in 7.9 s**; artifact `c777fa2ead55eb2790af0110df8913fc39d1e0bc37817b6c8f524b59188a9191`, rows=160 (CGEO1 v3).

**Readiness (T3 re-read at the 8-depth ladder):** months held-out few-shot 38/128 = 0.2969 (chance 0.0833) → **EARLY** (the T3 first cell read 22/128 = 0.172 at a different exemplar draw — same band).

**T5 findings (months; numbers analogous):**

| depth/layer | intact | proj-out r=1 | band r=1 | proj-out r=2 | geo r=2 | foreign-sub r=2 |
|---|---|---|---|---|---|---|
| 0.125 / l2 | 0.8051 | 0.4985 | [0.8009..0.8069] | 0.7449 | 0.0 | 0.7521 |
| 0.250 / l5 | 0.8258 | 0.5370 | [0.8246..0.8269] | 0.7708 | 0.0 | 0.7706 |
| 0.875 / l20 | 0.5951 | 0.4868 | [0.5926..0.5989] | 0.7280 | 0.0 | 0.7373 |
| 1.000 / l23 | 0.4549 | 0.4633 | [0.4525..0.4563] | 0.7018 | 0.0 | 0.7020 |

- **The carrier is LOCALIZED**: removing the ONE top matched direction collapses the read (0.81 → 0.50 at the early depths) while 20 matched-random same-rank removals sit ≈ intact — dominance 2.9e8–3.1e8. The readout subspace is findable and tiny.
- **r=2 geometry = EXACT 0** at every depth (the singular-mass law on a real checkpoint).
- **r=2 reads RISE above r=1 reads** (0.74 vs 0.50): the refit interpolates the residual kernel — the relation's shadow rides the f32-rounding structure (the fixture's relative-collapse law pins this class; a diagnostic read, not a mechanism claim).
- **Foreign-substitute ≈ plain removal at every rank/depth** — substituting the helix3 carrier adds nothing back: the collapse is carrier-specific, not subspace-generic.
- Diagnostic-only verdict: **LOCALIZED, diagnostic, report-only** — never a serving-path or promotion claim.

## Laws carried

- CGEO1 **v3** (trailing ablation section); v1/v2 refuse loud at the version check.
- Stateless per-candidate control seeds (probe-digest + identity keyed) — kill/resume bit-identity by construction; MIN_CONTROLS 20 (a thinner band refuses at parse).
- The numbers concept is readout-confounded (last-digit token identity) — months is the clean cell; numbers rows ride the same records uninterpreted.
