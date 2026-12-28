# Issue 1387 — Plan 627 row 68: the LSA flat threshold top-k search on Metal (batched queries)
**Status:** CLAIMED, in progress. Bar pre-registered 2026-12-28, before any measurement.
**Claimed:** zed-76@amo, 1798473762, expires 2026-12-29T16:02:42Z
Scope: Metal arm of `search_pooled_into` for a batch of queries (centroid scores, θ−δ shortlist, member rescore, packed total-order top-k, counted fallback), G1 against the CPU oracle, bmo cell.

## Substrate (consumed, never forked)
- CPU oracle: riir-infer `src/lsa_bucket.rs` `search_pooled_into` + `BucketCache` (`78dc94e9`, App. F shape). The GPU arm reads the same `BucketCache` (unit centroids, CSR members) and the pooled matrix, and reproduces its semantics:
  - shortlist = buckets with centroid score ≥ θ − δ;
  - if the shortlist's member count is below top_k, scan every bucket and set the fallback flag;
  - packed key = ordered score bits ‖ (u32::MAX − id), best-first, so equal scores settle to the lower id.
- Host crate: riir-infer-gpu (metal-rs, raw MSL, the `moe_dispatch_metal` pattern), feature `lsa_metal_search` forwarding `riir-infer-core/lsa_bucket`.

## Tasks
- [ ] Kernels: batched centroid scores, per-query select (shortlist count + fallback, candidate rescore into a per-query device list, MSB radix select of the k-th packed key, gather + sort best-first).
- [ ] G1 (pre-registered): for every query of a batch, the GPU's selected ids equal `search_pooled_into`'s ids in order, and the fallback flag matches. Fixtures guard a > 1e-5 score gap at the rank-k boundary and the θ−δ edge, so f32 contraction differences cannot flip a choice. Cases cover the shortlist path and the fallback path, ragged buckets, top_k ≥ candidates (n_selected < k), determinism and refusals.
- [ ] Bar (pre-registered): bmo exclusive, pp1M index scale (256K pooled keys, 32,768 buckets of about 8, dim 64, top_k 512, θ calibrated by `calibrate_theta` so the shortlist path is the common one), batch of 512 queries. GPU batch throughput must be ≥ 4× the CPU oracle run across all cores (rayon over queries) on the same box, ids identical. A miss closes the arm negative with the measured cell (the CPU arm stays the indexer).
