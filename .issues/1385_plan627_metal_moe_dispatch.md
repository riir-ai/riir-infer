# Issue 1385 — Plan 627 row 44: MoE routing + expert dispatch on Metal (glm5)
**Status:** slice A LANDED 2026-12-28 (Bench 1399: one token 704 GB/s vs the ≥ 67 GB/s bar). Slice B (prefill grouped GEMM) open and unclaimed.
**Lease closed:** zed-76@amo, 1798465224, was expires 2026-12-29T13:40:24Z — slice A landed (Bench 1399); slice B is claimable.
(closed scope) slice A (decode router + routed/shared expert dispatch kernel, G1, bmo cell); slice B stays claimable after A lands.

## Substrate (consumed, never forked)
- CPU reference: katgpt-rs `katgpt-transformer::moe` (`moe_forward_token`, routed_scaling + clamped SwiGLU, `102302031`) seated by `src/glm5_moe.rs` `Glm5Moe::forward_token` (`eb880f51`).
- glm5 formula: fp32 router matmul → sigmoid scores (never softmax) → +e_score_correction_bias for SELECTION only → plain top-8 of 288 (n_group = topk_group = 1) → weights = unbiased scores of the chosen 8 / (Σ + 1e-20) → × routed_scaling_factor 2.5. Experts are separate gate/up/down, clamped SwiGLU (gate.clamp(max=10), up.clamp(±10), silu(gate)·up), at the full hidden dim. Out = shared expert (intermediate 2048 × 1) + Σ routed. The caller owns the residual.
- Geometry: hidden 4096, moe_intermediate 2048, 288 routed + 1 shared, top-8.

## Slice A — decode (one token) — LANDED (Bench 1399)
- [x] Feature `moe_metal_dispatch` in riir-infer-gpu (macOS, opt-in, `dep:metal`). Router kernel (logits, sigmoid, biased top-8 selection, renorm, scale) on GPU so no host round-trip sits between routing and experts. Expert kernel: per selected expert, gate/up GEMV + clamped SwiGLU, then down GEMV with the routing weight folded in. Shared expert in the same pass. f32 weights first; the weight element is a compile-time type (the `CACHE_T` pattern of `mla_metal_cache`) so bf16 is a one-line arm.
- [x] G1 (pre-registered): a test-local f64 reference written from the formula above. Relative error ≤ 1e-4 on synthetic weights at small shapes and the glm5 geometry. Routing is checked separately: the selected expert set must equal the reference set exactly, using fixtures with no near-ties at rank 8 and 9. Deterministic; malformed shapes are refused.
- [x] Bar (pre-registered): bmo exclusive, glm5 geometry, f32. One token's MoE must reach ≥ 60% of the decode attention kernel's best measured unique bandwidth in Bench 1398 (112 GB/s → ≥ 67 GB/s over the 9 experts' weight bytes). This is a weight-streaming GEMV; anything less means the dispatch, not DRAM, is the bottleneck.

## Slice B — prefill (a chunk of tokens)
- [ ] Group tokens by expert on GPU (histogram + prefix sum), a grouped GEMM per expert over its token block, then a weighted scatter-add. Matrix tiles are the expected win here (K = 4096 is compute-dense, unlike Benches 1393/1396), to be measured, not assumed.
- [ ] Bar (pre-registered 2026-12-28 from Bench 1399): bmo exclusive, glm5 geometry, f32, 64 resident experts, rotating inputs. A 512-token chunk through the grouped path must be ≥ 4× the token throughput of the slice-A kernel run on the same chunk (slice A at 8 tokens = 1,428 tok/s), and match slice A within 1e-5 relative per token.
