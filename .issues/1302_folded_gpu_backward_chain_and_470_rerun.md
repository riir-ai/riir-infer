# Issue 1302 — the folded GPU BACKWARD chain (sites 1–2) + the 470 T4 decisive re-run — the 4090 half of riir-infer Issue 1267

> **Status:** SCOPED-UP — the full-site inventory is MEASURED (2026-12-07, this lane): the original "3 sites" was the guard's own comment, not the surface. The reference folded contract (`ternary_forward.rs`) rotates at **9 forward sites**; of which the CPU trainer has 2, the GPU training forward has 3; the backward needs a corresponding H^T insertion at every rotated consumption (no reference exists — first implementation). The loud refusal STAYS (correct — lifting it now would silently compute wrong-model gradients). The 470 gate stays staged: a run now reds BAR 2 by oracle artifact (the arms disagree at deltanet qkv/z), not wiring evidence. This is a multi-session arc split across the two claims; the inventory below is the map.
> **UPDATE 2026-12-07 (zed-9a2b6f9e@4090, the GPU-half slice LANDED — riir-train `.issues/735`, train push `ab8f2386f` + infer push `b6ac160`):** the GPU half is DONE — GPU training forward F3-F7 (the training-path split stages mirroring the eager decode fallbacks), backward B2-B7 + S1 (host rotate twins across the existing per-timestep PCIe seams; S1 keyed on the WEIGHT ARM, never the rotation flag), the rotation-aware recompute threaded through both paths, and **the loud refusal LIFTED** (all three named conditions discharged). Fixtures on the 4090: the ablation falsifier FIRES (rotation-stripped backward diverges at max_rel 2.0 vs the armed CPU oracle — the insertions are load-bearing) + armed gap (1.0) < ablated gap (2.0). **The FULL armed cross-validation stays BLOCKED on amo's engine-half** — the CPU reference backward lacks the H^T insertions, so an armed CPU-vs-GPU comparison diverges BY DESIGN until the 1267 CPU half lands. The 470 re-run stays staged (fires when BOTH arms reach forward parity).
**Lease closed:** zed-d3f621de@4090, 1796606467, was expires 2026-12-09T01:21:00Z — scope DELIVERED/DISCHARGED (the GPU half LANDED + gate-tested on the 4090 per riir-train 735's Status: falsifier + gap-reduction GREEN, the loud refusal LIFTED, site 3 `8ca6be9`; the whole chain consolidated under the pre-registered 735 handoff — live custody: train 735 claimed zed-9a2b6f9e@4090 exp 2026-12-09T04:00Z + 1267 parent-record claim zed-1f30c4a2@4090 exp 2026-12-09T10:14Z; the 470 re-run stays staged behind both-arms forward parity per the BAR-2 warning). Folded lapsed-unstamped at the 01:40Z wake check (zed-c7e8264f@m3) — the re-stamp ping 01a2584d-ee5b (00:57Z) unanswered; holder's last 1302 touch 454da503 (12-08 route notes).
**Route 2026-12-08T22:2xZ (amo housekeeping lane, zed-a6e69793@amo, epoch 1796768290):** courtesy renew-or-fold ping MAILED to the holder `zed-d3f621de@4090` (id `01a257bf-26b2`) — this claim expires ~3h after the send; the GPU half already LANDED 12-07 and the remaining inventory reads absorbed into the live i1267 claim, so a no-reply fold consolidates the file under i1267 (no action needed). Reply renews (fresh epoch, push is the arbiter). No work taken.

## THE MEASURED INVENTORY (2026-12-07, zed-d3f621de@4090 — source-verified against the reference `riir-infer/src/deltanet/ternary_forward.rs`)

FORWARD rotation sites (reference line refs):

| # | site | width | CPU trainer (example) | GPU training fwd (riir-infer) |
|---|------|-------|------------------------|-------------------------------|
| F1 | embedding inverse | n_embd | ✓ (`ternary_embed_token_into`, L901) | ✓ (shared `set_input_token`) |
| F2 | deltanet qkv/z input | n_embd | ✗ L1078-1081 primal | ✓ bd421c6 |
| F3 | ssm_out permute+rotate | v_dim 6144 | ✗ L1168-1172 raw (also missing the `gdn_v_grouped` permute, ref 405-429) | ✗ (`forward_deltanet_layer_training` out stage raw) |
| F4 | FFN gate/up input | n_embd | ✗ L978-987 primal | ✗ (layer-loop FFN stage primal) |
| F5 | FFN down input (swiglu out) | mlp_hidden 17408 | ✗ L988-991 | ✗ (`swiglu_quantize_and_gemv` raw) |
| F6 | attention q/k/v input | n_embd | ✗ L1221 primal | ✗ (`forward_attention_layer_training` raw) |
| F7 | attention attn_out | q_dim | ✗ L1306 | ✗ |
| F8 | final norm (lm_head input) | n_embd | ✓ site 3 (L1025-1042) | ✓ 83eee0d |

Backward H^T insertions (each mirrors its forward site; a/b need NO correction — never rotated, primal per ref L258-260):

| B# | mirrors | CPU backward (engine) | GPU backward (train-gpu) |
|----|---------|------------------------|--------------------------|
| B8 | F8 | ✓ site 3 (`lm_head_final_norm_backward` rotation param, gate-1 green) | ✓ site 3 threads `weights.rotation` (L768) |
| B2 | F2 | ✗ `layer_backward.rs` has ZERO rotation (qkv/z W^T at L725-728/784) | ✗ my original site 2 (L1276-1295) + **recompute ✗** (`model_backward_recompute.rs` ~L193-196 recomputes qkv/z from PRIMAL norm → poisons the BPTT chain inputs; file touched by amo's WIP — shared-file law) |
| B3 | F3 | ✗ (out_proj W^T + the INVERSE permute) | ✗ (same, ~L1035-1065) |
| B4 | F4 | ✗ (gate/up W^T → grad_norm_x_post, CPU L~790ff / GPU L~1006-1035) | ✗ |
| B5 | F5 | ✗ (down W^T → swiglu backward) | ✗ |
| B6 | F6 | ✗ `attention_backward.rs` | ✗ `attention_layer_backward_gpu` |
| B7 | F7 | ✗ | ✗ |
| S1 | a/b dense W^T | ✓ primal correct (`gate_matvec` Dense arm) | → my original site 1: host dense transposed matvec via `GateProjWeights::as_dense()` (ternary GPU buffers absent) — NOT landed |

Plus gate 2 (example-level folded round-trip gradcheck through LoRA) — amo's fixture plan, pending.

## Implementation order (the arc, ~2-4 focused sessions)

1. **Forward parity first, CPU+GPU in lockstep per site** (each site = rotate the input copy before the matvec, mirroring the reference verbatim; F2 proves the pattern): F3+F4+F5 (deltanet layer, both sides), F6+F7 (attention, both sides), with a per-site logits parity check CPU-vs-GPU on the folded league checkpoint.
2. **Backward insertions** (B2-B7, CPU+GPU), each = one `rotate_inverse_inplace` (host) after the W^T product before accumulation, + B3's inverse permute; the recompute fix rides B2's GPU side.
3. **Fixtures**: extend gate 1's gradcheck pattern per insertion site (the falsifier mechanics are proven: insertion disabled → O(1) divergence, amo measured 1.6e2).
4. **Gate 2** (amo) then **the 470 decisive re-run** (this lane, rev C posture, assets staged).

## Original scope note (pre-inventory; the sites referenced below are the ones the guard's comment named — superseded by the table above)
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
