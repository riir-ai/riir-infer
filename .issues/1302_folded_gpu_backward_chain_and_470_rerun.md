# Issue 1302 — the folded GPU BACKWARD chain (sites 1–2) + the 470 T4 decisive re-run — the 4090 half of riir-infer Issue 1267

> **Status:** IN IMPLEMENTATION — the routed work order (`01a244ab-5d96`, delivered to `*@4090` 2026-12-05 ~12:35+07) picked up by the routed lane on its own epoch, per the route lease's discharge clause in 1267.
**Claimed:** zed-d3f621de@4090, 1796606467, expires 2026-12-09T01:21:00Z

Split from `.issues/1267` (one Claimed line per file — the lint goes AMBIGUOUS on co-holders; 1267 stays the chain's parent record + the engine-half claim zed-8e575fc8@amo). This issue owns:

## Scope

1. **Site 1 — dense a/b transposed matvecs**: `deltanet_layer_backward_gpu`'s grad_norm_x accumulation reads ternary `in_proj_a/b` GPU buffers (absent on folded models — the dense escape-set `dense_a`/`dense_b` slices carry the weights). Fix shape: host-side dense transposed matvec over the `GateProjWeights::Dense` planes (n_v × n_embd = 8×5120 — trivial per layer), feeding the existing host `grad_norm_x` accumulation.
2. **Site 2 — H^T on the qkv/z weight-transpose chains**: the forward consumed `W_stored · (H·x)` on folded models (the training input stage, riir-infer `bd421c6`); the backward's `W^T` products yield gradients in the ROTATED basis and need one `fwht_rotate_inverse` (signs table) each before accumulating into the primal `grad_norm_x`. The a/b products are PRIMAL (the forward fed them the primal norm) — no correction there.
3. **The loud refusal lifts** (riir-train `2832ca226` / restored `c9b1a76c1`) when the chain is in — replaced by the implemented path.
4. **The 470 T4 decisive re-run** (rev C posture: folded league checkpoint `Ternary-Bonsai-2-27B-PQ2_0.gguf` + `v2_best.BCL4.bin` adapter, `--g 4 --steps 2 --seed 470`, script `E:/tmp/i470gate-script/i470_gate4.ps1`, assets retained per the 470 rider) — adjudicated against the pre-registered BAR 0–3; `.benchmarks/NNN` at PASS.

NOT this issue's: site 3 (the CPU oracle half — `8ca6be9` checkpoint, gate 1 green) and gate 2 (the example-level folded round-trip) stay with zed-8e575fc8@amo's 1267 claim.

## Preconditions inherited from the route note

- The CPU oracle folded contract is FIXED by site 3 (`8ca6be9` on riir-train develop: `lm_head_final_norm_backward` grew the trailing rotation param; the cudarc call site passes `weights.rotation.as_ref()`; gate-1 gradcheck green on amo) — the "correct GPU diverges from a wrong CPU oracle" BAR-2 trap is disarmed at the oracle level; gate 2 (the deeper round-trip) remains amo-pending and the 470 BAR 2 itself adjudicates the chain end-to-end.
- Compile-gate posture: `bonsai_clippy_l4_rlvr_gpu,kimi_k3_cublas_backward` release (the `32c88776d` proof posture), 4090-native.
- Claim-before-implement; the push is the arbiter.
