# Issue 1389 — Plan 627 row 52: the glm5 KDA layer chunked prefill on Metal
**Status:** CLAIMED, in progress. Bar pre-registered 2026-12-29, before any measurement.
**Claimed:** zed-76@amo, 1798496761, expires 2026-12-29T22:26:01Z
Scope: a T-token chunk through one KDA layer on Metal, on top of the Issue 1388 decode layer (`4a4e24e6`), leaving state and conv history ready for decode. G1 against the CPU seat, bmo cell against the Metal decode loop.

## Substrate (consumed, never forked)
- CPU oracle: riir-infer `Glm5KdaLayer::forward_token` run token by token (katgpt-attn has no chunked KDA form; the sequential recurrence is the reference semantics).
- Metal decode layer: `MetalKdaDecode` / `MetalKdaLayer` (Issue 1388, Bench 1405). The prefill reuses the layer's weights, state and conv-history buffers, so prefill then decode is one sequence.
- Tile GEMM shape: the Issue 1385 slice B `tile_matmul` pattern (32×32×32, 128 threads, simdgroup 8×8).

## Tasks
- [ ] Kernels: a tiled NT GEMM for the concatenated input projection (T × input_rows), the f_b GEMM over the f_a columns, a per-head sequential recurrence over the chunk (conv + SiLU, L2 norm, lower-bound gate, two-pass delta rule, gated RMSNorm per token), and the o_proj GEMM. All in one command buffer.
- [ ] G1 (pre-registered): rel ≤ 1e-4 per token against the CPU seat at small shapes and glm5 geometry, chunks longer than the conv kernel, a prefill → decode continuation (decode tokens after the chunk match the seat), a chunk split into two prefills matching one prefill, determinism, malformed calls refused.
- [ ] Bar (pre-registered): bmo exclusive, glm5 geometry, f32 weights, a 512-token chunk. Prefill tokens/s ≥ 8× the Metal decode loop over the same 512 tokens. Miss → close negative with the cell.
