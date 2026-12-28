# Issue 1390 — Plan 627 row 52: the glm5 mHC (hyper-connection) sites on Metal
**Status:** CLAIMED, in progress. Bar pre-registered 2026-12-29, before any measurement.
**Claimed:** zed-76@amo, 1798497402, expires 2026-12-29T22:36:42Z
Scope: the mHC project (norm, logits, pre/post/comb forms, sinkhorn, collapse), combine, stream expand and head mean on Metal for T tokens (decode T = 1, prefill chunks), G1 against the `Glm5Mhc` seat, bmo cell. Keeps the 4-wide residual stream on the device between the Metal KDA / MLA / MoE blocks.

## Substrate (consumed, never forked)
- CPU seat: riir-infer `src/glm5_mhc.rs` `Glm5Mhc::{project_attn, project_ffn, combine, head_mean_into, expand_streams}` over katgpt-attn `mhc::{mhc_project, mhc_combine, sinkhorn_normalize}`.
- Shapes at glm5: N = 4 streams, D = 4096, `fn` [24][16384], `base` [24], `scale` [3], sinkhorn 20 iterations, eps 1e-6.
- Host crate pattern: the Issue 1388/1389 KDA Metal layer (raw MSL via metal-rs, fast math off).

## Tasks
- [ ] Kernels: split-K logits (the 24 projection rows plus the sum of squares, partials per K slice), a per-token mix pass (fixed-order partial reduction, inv_rms, pre/post sigmoid forms, comb row softmax + eps, sinkhorn, collapse), combine, expand, head mean. Feature `mhc_metal`.
- [ ] G1 (pre-registered): rel ≤ 1e-4 against the seat on post, comb, collapsed, combine output and head mean, at small shapes (incl. N = 2, odd D) and glm5 dims, T = 1 and a multi-token chunk; deterministic; malformed calls refused.
- [ ] Bar (pre-registered): bmo exclusive, glm5 dims, one decode token, 90 sites (45 layers × 2) each project + combine encoded into one command buffer. Median ≤ 20 µs per site (≤ 1.8 ms of mHC per token, ≤ 6% of Bench 1405's 32.5 ms KDA stack). Miss → close negative with the cell.
