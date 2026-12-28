# Bench 1401 — Issue 1385 slice B: glm5 MoE grouped prefill GEMM on Metal
**Status:** BAR MET (`daf7656a`). On a 512-token chunk the grouped path runs at 13,776 tok/s, 4.03× slice A on the same chunk (bar ≥ 4×) and 9.6× slice A's 8-token figure. Worst per-token gap to slice A is 2.9e-6 (bar 1e-5). Promoted as the Metal MoE path for chunks of ≥ 8 tokens; slice A stays the single-token decode path.

**Date:** 2026-12-28 (GMT+7) · **Box:** bmo (Apple M5 Ultra, 96 GB), exclusive lane, job `01a2bd61-794c`, release binary only. The rig was core-lending from a co-tenant CPU-side job (Plan 499 teacher); slice A's 8-token figure reproduces Bench 1399 (1,406 vs 1,428 tok/s) · **Harness:** `crates/riir-infer-gpu/examples/plan627_moe_dispatch_bench.rs --tokens 8,64,512 --experts 64 --paths decode,grouped --reps 7`, 3 warm-up, 16 rotating input batches · **Session:** zed-76@amo

## Setup

Same as Bench 1399: glm5 hidden 4096, routed and shared intermediate 2048, top-8, f32 weights, 64 routed experts resident (~6.4 GB). Both paths run on every token count, so the ratio compares like with like. **expert_GFLOPs** = tokens × 9 experts × 3 projections × 2 × 2048 × 4096 / median.

The grouped path (`MetalMoeDispatch::encode_grouped`) runs five passes in one compute encoder:
1. the slice A router;
2. `moe_group` (one threadgroup): per-expert histogram, prefix sum, the pair list and a 32-row tile list, plus the indirect-dispatch arguments, all on the GPU;
3. `moe_grouped_up`: 32 × 32 tiles of gate and up over K = hidden, simdgroup 8×8 matrices, clamped SwiGLU;
4. `moe_grouped_down`: 32 × 32 tiles of the down projection into a per-(token, slot) scratch;
5. `moe_combine`: the weighted sum in slice A's order, with no atomics.

The shared expert is one more group holding every token. Steps 3 and 4 use indirect dispatch, so there is no host round-trip.

## Results (one MoE block, one step)

| tokens | path | median ms | p10 | p90 | tok/s | expert GFLOP/s | grouped / decode | worst token rel |
|---|---|---|---|---|---|---|---|---|
| 8 | decode | 5.688 | 5.537 | 6.537 | 1,406 | 637 | | |
| 8 | grouped | 5.272 | 4.568 | 5.438 | 1,518 | 687 | 1.08× | 2.5e-6 |
| 64 | decode | 24.656 | 24.479 | 24.734 | 2,596 | 1,176 | | |
| 64 | grouped | 8.740 | 8.385 | 8.996 | 7,323 | 3,317 | 2.82× | 2.8e-6 |
| 512 | decode | 149.853 | 147.040 | 150.575 | 3,417 | 1,548 | | |
| 512 | grouped | **37.167** | 36.989 | 37.733 | **13,776** | **6,240** | **4.03×** | **2.9e-6** |

## G1 (amo job `01a2bd56-e595`)

`tests/plan627_moe_dispatch_metal_g1.rs`, 8/8. Every case runs both paths, checks each against the f64 reference (bar 1e-4), and checks grouped against decode (bar 1e-5) with an identical routing table. Slice A's five cases now also cover the grouped path. New cases:
- 96-token chunks with odd dimensions (80/40/24), no shared expert, and skewed routing (6 experts, top-5), so groups span several tiles and tile edges are padded;
- a 40-token chunk at glm5 hidden 4096 / intermediate 2048;
- a bitwise-determinism check under atomic pair ordering.

Grouped vs decode is at most 2.34e-6 (the full-geometry cases); against the reference it is at most 2.1e-6. Clippy is clean with the feature on and off.

**Slice A bug found and fixed in the same change:** with no shared expert, `moe_expert_up` and `moe_expert_down` indexed the activation scratch with a `top_k + 1` stride, but the host allocates `top_k` slots. Tokens past about 4/5 of the batch read and wrote past the buffer. Slice A's no-shared fixture had only 3 tokens. The grouped path's 96-token cross-check caught it (token 85, gap 2.7). Both kernels now index by the host's slot count. glm5 always has a shared expert, so the glm5 numbers in Bench 1399 are unaffected.

## Verdict (Claude verdict, recorded 2026-12-28)

1. **Bar met on both readings.** The grouped path is 4.03× slice A on the same 512-token chunk (the margin is thin) and 9.6× slice A's 8-token figure. Parity is 3.4× inside its bar. It ships.
2. **Promote by token count.** The grouped path wins from 8 tokens up (1.08× at 8, 2.82× at 64, 4.03× at 512). Slice A's GEMV stays the decode path for one token: it streams weights at 85% of DRAM bandwidth, and tiles cannot beat that with one row.
3. **Headroom.** 6.2 TFLOP/s f32 with 32 × 32 tiles. Each expert's weights are re-read once per 32 pairs, about 2 times per expert at this chunk and expert count. 64-row tiles or double-buffered loads, plus the bf16 `WEIGHT_T` arm (halving the bytes for both paths), are filed as Issue 1386 rather than assumed.
