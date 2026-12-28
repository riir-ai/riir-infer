# Bench 1399 — Issue 1385 slice A: glm5 MoE routing + expert dispatch on Metal (decode)
**Status:** BAR MET ~10× (one token 704 GB/s of expert weights vs the ≥ 67 GB/s bar). Slice A landed as the Metal MoE decode arm. Multi-token scaling is slice B's job.

**Date:** 2026-12-28 (GMT+7) · **Box:** bmo (Apple M5 Ultra, 96 GB), exclusive lane, job `01a2bce6-9981`, release binary only. The rig was core-lending from a co-tenant job (Plan 499 teacher, CPU-side); the one-token figure matches amo's run (1.313 ms, job `01a2bce5-be71`) · **Harness:** `crates/riir-infer-gpu/examples/plan627_moe_dispatch_bench.rs` (feature `moe_metal_dispatch`), 3 warm-up + 40 timed, 32 rotating input batches · **Session:** zed-76@amo (bench 1397 reserved by the i1379 CUDA cell)

## Setup

glm5 MoE geometry: hidden 4096, routed and shared intermediate 2048, top-8, routed scaling 2.5, SwiGLU limit 10, f32 weights. 64 routed experts are resident (~6.4 GB, so the working set is DRAM, not cache); a token reads only its 8 + 1 experts, the same per-token traffic as the 288-expert model. Steps cycle through 32 distinct input batches, so the routed experts change between steps as in decode. **one_token_weight_GBps** = (9 experts × gate + up + down + the router) bytes / median.

## Results (one MoE block, one step)

| tokens | median ms | p10 | p90 | tok/s | one-token GB/s |
|---|---|---|---|---|---|
| 1 | 1.289 | 1.276 | 1.351 | 776 | **703.7** |
| 2 | 1.807 | 1.704 | 1.958 | 1,107 | — |
| 4 | 3.121 | 2.928 | 3.289 | 1,282 | — |
| 8 | 5.602 | 5.400 | 5.864 | 1,428 | — |

## G1 (amo job `01a2bce6-23bf`)

`tests/plan627_moe_dispatch_metal_g1.rs`, 5/5, against an f64 reference written from the seat formula (`moe_forward_token`, glm5 posture), bar 1e-4. Every case uses 3–4 tokens per batch:
- small shapes: bias-driven and score-driven selection, no shared expert, and clamp-heavy (weight amplitude 40), max rel 2.2e-7;
- 288 experts, top-8, rel ≤ 2.2e-7;
- glm5 hidden 4096 / intermediate 2048 / shared 2048, rel 3.4e-7.

The routed expert set equals the reference set exactly for every token, and each fixture asserts a > 1e-3 key gap at the top-k boundary (one score-driven seed was retired for a 6.5e-4 gap). The kernel is bitwise deterministic and malformed calls are refused. Clippy -D is clean with the feature on and off. No new dependency.

## Verdict (Claude verdict, recorded 2026-12-28)

1. **Bar met by ~10×.** The decode MoE streams expert weights at ~85% of the box's DRAM bandwidth. A plain one-simdgroup-per-row GEMV is the right shape for a weight-streaming matvec, unlike the latency-bound attention kernels (Benches 1392–1398, 72–127 GB/s unique).
2. **Per-layer cost at decode:** ~1.3 ms per MoE block at f32. A 42-MoE-layer stack is ~54 ms/token from MoE alone at f32; bf16 (`WEIGHT_T`, one define) halves the bytes and the quantized Phase-2 weights shrink them further.
3. **Multi-token batches scale sub-linearly by design.** Tokens re-read their experts independently (8 tokens = 4.3× the one-token time), so prefill and batched decode need slice B: group tokens by expert, then one grouped GEMM per expert.
