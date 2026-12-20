# Issue 1354: query-mean-init pooled keys for `lsa_bucket` (the MFlashKV Softmax Pool modelless arm)
**Status:** DEFERRED under Plan 627. Synthetic screen failed in all six cells. POC from riir-infer `.research/065` (MFlashKV, arXiv:2612.09588, Path-0 row 6); the paper's own ablation is the evidence base.
**Lease closed:** codex-315fca73c257@m3, 1797783677, expires 2026-12-22T16:21:17+00:00

## Why

MFlashKV compresses its block-sparse index keys 4× by pooling each 4-token window with query-aligned weights `w_j ∝ q̂·k_jᵀ/√d` and storing the pooled keys FP4. Its ablation grid (paper Table 4, unadapted checkpoint) isolates the pooling operator from training:

| posture | RULER-32K MK | PPL | SWE-bench |
|---|---|---|---|
| baseline (unpooled FP16) | 81.8 | 1.19568 | 24.75 |
| 4× AvgPool (uniform) | **28.2** (collapse) | 1.19661 | 24.34 |
| 4× Softmax Pool, probe = **offline calibration query-mean** | **53.2** | 1.19594 | 22.92 |
| trained probe + window-KL (full MFlashKV) | recovers to parity | — | — |

The load-bearing fact: **a one-pass offline deterministic init (mean of index queries over a calibration corpus) carries more than half the trained arm's quality before any gradient descent** — and uniform pooling (the naive baseline) COLLAPSES retrieval. Query-aligned weights, not the training, are what matters.

## The consumer — exact, not adjacent

`lsa_bucket` (shipped substrate `78dc94e`) pools index keys through `pool_keys_into` — a **uniform window pool** transcribed from ward.py `pool_keys` (the paper's collapsing AvgPool posture, at our granularity). The pooled keys then feed **Ward-agglomerative clustering → unit-norm bucket centroids**, and `search_pooled_into` scores the CENTROIDS with an fp32 member rescore downstream (Ward/centroid/`search_pooled_into` seams coordinator-verified this session; the rescore detail per the verdict reviewer's read at `78dc94e`).

Two consequences the POC must respect:
1. **A query-weighted pool changes the CLUSTERING INPUT, not a directly-searched key** — the arm cannot be evaluated on pooled keys alone; it must be measured END TO END through `pool_keys_into` → Ward → centroids → `search_pooled_into` → fp32 rescore.
2. **G1's score-ordering agreement is measured AFTER the fp32 rescore**, not on the pooled keys.

## Gates (pre-registered)

- **G1 correctness:** probe = exact calibration mean of index queries (Issue-940 sequential ascending fold, determinism ×2, BLAKE3-sealed probe artifact); pooled-vs-unpooled **post-rescore** score-ordering agreement band on held-out windows, degradation DISCLOSED never folded.
- **G2 quality-per-cost (the falsifier, stated so it CAN fire):** the query-mean arm must **beat the uniform-pooling control** (the incumbent `pool_keys_into` posture) and **stay within a pre-registered band of the unpooled floor** (the band fixed BEFORE any run — pooled keys lose information by construction; the paper's own numbers show 53.2 vs 81.8, so a raw beat-the-unpooled bar would kill every pooled arm for the wrong reason). **Cost is reported beside recall at every cell** — the Bench-1214 lesson (FlashMemory selection measured slower than dense at 128K) binds: the claim is quality per unit of cost, never raw quality against unpooled.
- **G3 no-regression:** flag-off byte-identical (the env-switch law: DEMOTE-only literal).
- **Law check:** the paper's pooling weights are softmax-normalized — legal ONLY as third-party-recipe parity (the scoped DINOv2-style exception); a fleet-original arm re-derives the weights sigmoid-normalized (sigmoid, never softmax).

## Tasks

- [x] T1 calibration probe: build `q̂` = mean of index queries over a calibration corpus (sequential ascending fold per Issue 940; determinism ×2; BLAKE3-sealed probe artifact).
- [x] T2 flagged `pool_keys_into` variant: query-weighted window pooling beside the incumbent uniform SUM pool (flag-off path byte-identical; the control is AvgPool-equivalent if anything normalizes before Ward — T3 notes the scale difference if not).
- [x] T3 three-arm end-to-end comparison on the `lsa_bucket` harness: uniform SUM pool (control) vs query-mean pool vs unpooled floor — through Ward → centroids → `search_pooled_into` → fp32 rescore; cost beside recall at every cell.
- [x] T4 G3 run: flag off, byte-identical outputs asserted.
- [x] T5 fleet-original sigmoid-normalized weight arm (the softmax law's fleet posture) alongside the paper-parity softmax arm, both reported.

## Placement

- Posture gating rides plan 627's 020 crossover law (sparse class ≥256k) — the POC can run at any posture where pooled keys exist, but the SERVING claim stays ≥128K/256K-gated per the standing lanes.
- Consumer-gated: plan 627's lane (leases closed, re-claimable) owns the arm; this issue is the POC record, not a claim.

## Source

Paper Table 4 + §5.3/§5.5 (arXiv:2612.09588); full distill riir-infer `.research/065`; transport half riir-refine `.research/481`.

## Frozen synthetic screen under 49fcd376

Before execution, require each candidate to beat SUM on top-4 recall and
recall per query-stage dot in **each** of aligned, orthogonal and reversed
query families. Allow at most 10 percentage points below unpooled recall and
exact rank agreement in each family. Report build work separately. Use 64
calibration queries, 64 disjoint test queries per family, 128 keys, width 16,
windows of four, 16 buckets, threshold ordinal four and 16 raw candidates.
This small adversarial screen can reject an arm. Passing alone cannot
establish serving latency, transfer to model captures or justify promotion.


## Independent decision

Claude verdict DEFER. Both arms miss the unpooled band in every family.
Keep the POC open and both implementations test-only. No serving change.

- [-] Reopen promotion only for a new candidate clearing the frozen screen.

Issue 1354 implementation `b2a1c2cb` and [results](../.docs/013_lsa_query_pooling.md).
