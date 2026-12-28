# Bench 1402 — Issue 1387: the LSA flat threshold top-k search on Metal (batched)
**Status:** BAR MET (`6afca329`, 11.2× vs ≥ 4×, ids identical on all 512 queries). Promoted as the batched Metal indexer arm of Plan 627 row 68; the CPU `search_pooled_into` stays the oracle and the single-query path.

**Date:** 2026-12-29 (GMT+7) · **Box:** bmo (Apple M5 Ultra, 96 GB, 30 cores), exclusive lane, job `01a2bdd0-3f5a`, release binary only, CPU arm on 24 rayon threads (the cores the job was granted; a co-tenant CPU-side job, Plan 499 teacher, held 5) · **Harness:** `crates/riir-infer-gpu/examples/plan627_lsa_search_bench.rs` (feature `lsa_metal_search`), 3 warm-up + 10 timed per arm · **Session:** zed-76@amo

## Setup

The pp1M index:
- 262,144 pooled keys (1M tokens at pool 4), 32,768 buckets of ~8 keys, dim 64, top_k 512.
- Clustered synthetic keys (each bucket's members around its centre, interleaved by position), built by the substrate's own `build_bucket_cache_into`.
- θ from the oracle's `calibrate_theta` at ordinal 96 (θ = 1.571).
- The CPU arm is `search_pooled_into` with rayon over queries and one scratch per worker. The GPU arm is `MetalLsaSearch::encode`, two passes in one command buffer with buffers allocated once.
- Every GPU result is compared id-for-id with the CPU result.

## Results

| queries | fallback | CPU ms (24 thr) | GPU ms | CPU q/s | GPU q/s | GPU / CPU | mismatched |
|---|---|---|---|---|---|---|---|
| 512 | 130 | 125.536 | **11.199** | 4,078 | **45,718** | **11.21×** | 0 |
| 64 | 16 | 21.736 | 2.832 | 2,944 | 22,603 | 7.68× | 0 |

## G1 (amo job `01a2bd67-18cc`)

`tests/plan627_lsa_search_metal_g1.rs`, 6/6, bar exact: per query the same ids in the same order, the same `n_selected` and the same fallback flag as `search_pooled_into`. Cases:
- calibrated θ with both paths (255 shortlist, 1 fallback);
- forced fallback at top_k 2048 (the radix select over every candidate);
- top_k above the pool (100 keys of 256, no radix select);
- dim 17 with partial bucket and query blocks;
- duplicate keys for the lower-id-first tie rule;
- bitwise determinism under atomic candidate order;
- refusals: top_k 0 or 2049, ragged or non-finite queries, infinite θ, short pooled, repeated or out-of-range members, torn CSR offsets.

The equality is exact because both arms fold dot products sequentially with contraction off (`#pragma clang fp contract(off)`, fast math off). Clippy is clean.

## Verdict (Claude verdict, recorded 2026-12-29)

1. **Bar met, 2.8× over it.** Batched queries make the centroid pass a matrix sweep: 8 queries share each centroid read, and the per-query select is one threadgroup. The 64-query batch still clears 4×, at 7.7×.
2. **The fallback rate is a calibration fact, not a kernel fact.** With ordinal 96, 25% of queries under-fill top_k and scan every bucket, which is most of both arms' cost. The paper's ~5e-5 fallback rate assumes a tighter θ/top_k pairing. The θ and top_k pairing belongs to the retention-rule A/B (Plan 627 row 70), measured on real captures; this cell does not tune it.
3. **The crossover law is untouched.** This arm makes the index cheaper; whether the index pays against dense attention is still decided at the pp256k+ cells (row 71 pre-registration).
