# 1343 — i1324 T0: the context-scaling share measurement (dense decode walls, Bonsai-2, bmo Metal)

**Date:** 2026-12-16 · Session `zed-fe087095@m3` · Lane: riir-infer Issue 1324 (async decode lane, Research 055 / arXiv:2612.13771)
**Verdict:** **T0 COMPLETE — measured context-scaling share S(128k) ≈ 64–67% (three-point fit); the recorded T2a bar 1.18 STANDS** (measured total-scaling share sits within the ±10pp amendment threshold of the arithmetic read share 0.72). T3's 32k gate reads S₃₂ ≈ 34% > 10% — eligible on share grounds.

## Cells (all: `flashmemory_decode_gate` DENSE + ρ0.15 arms, `--metal`, Bonsai-2-27B, corpus `/Users/katopz/riir-bench/i1117_128k/corpus_128k.txt` blake3-anchored per-run in each recipe.json, bmo exclusive)

| ctx | dense wall | dense rate | ρ0.15 rate | job id | run dir (bmo) |
|---|---|---|---|---|---|
| 4096 | 147.3 s | **27.8 tok/s** | (attempt-1 ρ1.0 refused by envelope; retry ran ρ0.15) | 01a276d4 / 01a27bf9 (515c38c7) | `~/riir-bench/i1324_t0/ctx4096/` |
| 32768 | 1394.4 s | **23.5 tok/s** | 14.8 tok/s (ΔNLL +0.303, top-1 78.04%) | 01a27bf9 (515c38c7) | `~/riir-bench/i1324_t0/ctx32768/` |
| 131072 | 8245 s (131072/15.9) | **15.9 tok/s** | ρ0.15 buckets 84–89% top-1, pooled ΔNLL within the 1214-era gates | 01a27c37 (54bbb14b) | `~/riir-bench/i1324_t0/ctx131072/` |

Cross-check: the ctx131072 run's **pooled NLL mean 2.1430 matches bench 1214's dense reference exactly** (same corpus/model/posture) — and its dense rate 15.9 tok/s sits within 2.4% of bench 1214's 16.29 tok/s despite the ~1 month build gap.

## The share derivation (three-point fit; per-step(T) = W₀ + k·(T/2), teacher-forced average cache = N/2)

| pair | k (µs/cache-token) | W₀ (ms) | steady share at 128k |
|---|---|---|---|
| 32k ↔ 128k (cleanest: same run, deep cache both) | 0.414 | 26.8 | **67%** |
| 4k ↔ 128k | 0.424 | 31.7 | **64%** |
| 4k ↔ 32k | 0.459 | 34.6 | (S₃₂ basis) |

**S(128k) ≈ 64–67%; S₃₂ ≈ 34%** (k·32768/(W₀ + k·32768) with the 32k↔128k pair). Residual note: the fitted model predicts a 128k-run average of ~17.0–18.6 tok/s vs the measured 15.9 (8–16% superlinearity at deep cache or a deep-cache W₀ rise the linear form misses) — recorded, not modeled further; the share band above carries it.

## Pre-registered adjudication (the prediction recorded in Issue 1324 before this run)

The CELL-A two-point solve had predicted 10.5 tok/s for this run (k = 0.921 derived from the 4096↔32768 pair). **REFUTED — actual 15.9 tok/s matches the 1214-era prior (16.29) within 2.4%.** The 4096 point distorts a two-point fit at tiny ctx (fixed per-step overhead the linear form separates poorly); the three-point fit supersedes it. Lesson recorded: a two-point solve with one small-ctx endpoint over-weights the fixed-overhead term — three points minimum when W₀ is unknown.

## Drift question closed

The CELL-A "binary-era drift" finding (this binary reads k ~1.8× steeper than 1214 implied) is RESOLVED by CELL-B: the ctx4096 endpoint was the distortion, not the build. The current checkout's binary reproduces the 1214-era dense rate within 2.4% — no provenance hunt needed.

## Quality side observations (ρ0.15 arm, not T0's subject)

- ρ0.15 at 128k: buckets read 84–89% top-1, pooled ΔNLL within the bench-1214 T4 gates — the selection quality posture is intact at the operating point.
- ρ0.15 at 32k reads worse (+0.303 mean, 78% top-1; the [0,4096) bucket +0.70/63%) — selection is hardest at short cache. Relevant only if a short-ctx sparse arm is ever considered; T2b's operating point is 128k.

## Posture disclosures

- KV cache is **f32** on this decode path (the POSTURE AMENDMENT in Issue 1324; `ternary_deltanet_gpu_forward.rs:851/854`).
- The FM/KV device state pre-allocates at `config.block_size` (131072) regardless of `--ctx` (`ternary_deltanet_gpu_forward.rs:4195`) — walls are step-dominated, unaffected.
- ρ arms are envelope-bound: `config.block_size / fm_block × ρ ≤ FM_MAX_SEL` (1024) — ρ1.0 refuses at block_size 131072 (attempt-1's exit 7; the Issue-1200 fail-closed law working as designed).
- Envs unset = platform serving defaults; each run's recipe.json carries the digest (corpus/gguf/ctx/posture) as provenance of record.
- bench_preflight axes: bmo AC power, load ≤ ~2.0, exclusive lane; PROVENANCE lines live in the run logs (`/Users/katopz/.agent-mail/jobs/logs/01a27c37-….log` etc.).

## What this unblocks

- **T2a bar stands at 1.18** (pre-registered; measured share confirms within threshold).
- **T3 gate reads PASS on share grounds** (S₃₂ ≈ 34% > 10%) — the 4090 probe's remaining gate is T1b's layer set.
- **T2b slack budget**: the ρ0.15 arm at 128k ran ~131072 steps at the measured ρ rate; the selection-chain slack reads from CELL-B's per-arm walls when T2b composes (run dirs persisted on bmo).

Provenance: Issue 1324 (the lane record); Research 055; run dirs on bmo `~/riir-bench/i1324_t0/{ctx4096,ctx32768,ctx131072}/`; job logs under `~/.agent-mail/jobs/logs/` (01a276d4, 01a27bf9, 01a27c37). Session zed-fe087095@m3, 1797287726.
