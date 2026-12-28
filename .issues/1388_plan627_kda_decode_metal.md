# Issue 1388 — Plan 627 row 52: the glm5 KDA layer decode on Metal
**Status:** CLAIMED, in progress. Bar pre-registered 2026-12-29, before any measurement.
**Claimed:** zed-76@amo, 1798481025, expires 2026-12-29T18:03:45Z
Scope: one KDA (linear_attention) layer's per-token decode on Metal (projections, short convs, lower-bound forget gate, delta-rule state, gated RMSNorm, o_proj), G1 against the `Glm5KdaLayer` seat, bmo cell. Chunked prefill is a later slice.

## Substrate (consumed, never forked)
- CPU seat: riir-infer `src/glm5_kda.rs` `Glm5KdaLayer::forward_token` → katgpt-attn `kda_forward_token_lower_bound_gate` (`fc844f8eb`). The weights are the seat's `to_kda_weights` output (the low-rank output gate is already composed into `g_proj`).
- Per token, per head, from the substrate:
  - **conv + norm:** q, k, v each pass a depthwise causal conv (tap k weights the sample k steps ago) and SiLU. q and k are L2-normalized with `/ (sqrt(Σx²) + 1e-6)`, and q is scaled by 1/sqrt(dk).
  - **decay:** α_i = max(exp(bound · sigmoid(exp(A_log_h) · (g_i + dt_bias_i))), alpha_eps), and β = sigmoid(b_h).
  - **state update:** S ← diag(α) S, r = Sᵀ(β k), S += k ⊗ (β v − r), o = Sᵀ q.
  - **output:** o ← RMSNorm(o) · γ · sigmoid(g_out), then the layer output is o_proj · concat(o).
- Host crate: riir-infer-gpu (metal-rs, raw MSL), feature `kda_metal_decode` forwarding `riir-infer-core/glm5_kda`.

## Tasks
- [ ] Kernels: one row-GEMV for the concatenated input projections (q, k, v, g_out, β, f_a), the f_b GEMV, one threadgroup per head for conv, gate, state update and gated norm (thread j owns state column j: two passes over S), and the o_proj GEMV. Recurrent state and conv history stay on the device across tokens; reset is explicit.
- [ ] G1 (pre-registered): multi-token sequences longer than the conv kernel (so the history wraps), state carried. Relative error ≤ 1e-4 per token against `Glm5KdaLayer::forward_token`, at small shapes and at glm5 geometry (hidden 4096, 64 heads × 128). Reset must reproduce the first tokens bitwise. Deterministic; malformed shapes are refused.
- [ ] Bar (pre-registered): bmo exclusive, glm5 geometry, f32 weights. One token through one layer must reach ≥ 420 GB/s over (weight bytes + 2 × state bytes), which is 60% of Bench 1399's 704 GB/s weight-streaming figure. Miss → close negative with the cell.
