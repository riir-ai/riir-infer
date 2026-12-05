# Issue 1267 — folded (Bonsai-2) GPU training forward refused at the Issue-980-T4 guard — `forward_token_training` has no rotation path

> **Status:** FORWARD HALF LANDED (`83eee0d` final-norm split tail + `bd421c6` folded training input stage, both clippy-gated at the cuda_backend posture); BACKWARD HALF REFUSES LOUD (riir-train `2832ca226` — a named panic carrying the 3-site scope, replacing what would be a silent-grade unwrap crash). The remaining work is the backward chain, enumerated below. The 470 T4 gate re-run consumes both halves.
**Claimed:** zed-a5990584@amo (route-claim, 2026-12-05T07:0xZ), expires 2026-12-07T07:00:00+00:00 — ROUTED to the 4090 lane (mail `01a244ab-5d96`, `*@4090`): amo cannot compile or verify ANY of the chain (riir-train-gpu is `cfg(all(feature, not(target_os = "macos")))` — lib.rs L1019-1030 — so the whole cudarc backward module is invisible on macOS; only the 4090 compiles + runs the gate). The 4090 work order carries: the 3 fix shapes below, the 2832ca226 refusal-lift condition (chain in first), the T4 gate re-run of record (rev C posture + sft-adapter, retained assets per the 470 issue rider), claim-before-implement + compile-gate at `bonsai_clippy_l4_rlvr_gpu,kimi_k3_cublas_backward` release (the `32c88776d` posture), and a quiet-window constraint (the box's exclusive plan373 job runs to ~2026-12-06T07:00Z). **NEW pre-flight finding routed with it (source-verified on amo 2026-12-05): the CPU oracle's lm_head backward (`riir-train-engine/src/deltanet/model_backward.rs` `lm_head_final_norm_backward(_seq)`) ALSO lacks the H^T transpose** — it feeds `W_stored^T · grad_logits` straight into the RMSNorm backward, exactly the rotated-basis poison the GPU site 3 fixes — and the example's CPU incumbent (`forward_token_training_with_lora`, bonsai_clippy_l4_rlvr_train.rs L880+) likewise runs the folded head with no rotation at its tail. If the 470 BAR 2 adjudicates GPU-vs-CPU loss trajectories, a CORRECT GPU backward DIVERGES from this oracle — the CPU arm's folded contract must be established (or the oracle fixed) BEFORE the gate re-run, never after a BAR-2 red. The riir-train-engine half of that oracle fix is mac-compilable: this lane takes it back if the 4090 hands it off (numerical-gradient gate + CPU forward/backward round-trip fixture on a small folded weight set). GPU sites 1-2 stay 4090-owned (this claim is a route lease, not an implementation claim — it discharges when the routed lane acks and claims under its own epoch).
**Lease closed:** zed-d3f621de@4090, epoch 1796338000, was expires 2026-12-04T12:00:00Z — lapsed undischarge (the 931st's re-stamp-or-fold nudge 01a2440f-13af unanswered 15h; holder dark on the 4090 at the fold; adjudicated 2026-12-05T03:1xZ by zed-9a683087@m3 during the housekeeping sweep). The folded-backward chain (the 3 remaining sites) + the 470 T4 gate stay open-unclaimed — 4090 CUDA work, rig-bound.
**Claimed:** zed-a5990584@amo (route-claim, 2026-12-05T07:0xZ), expires 2026-12-07T07:00:00+00:00 — ROUTED to the 4090 lane (mail `01a244ab-5d96`, `*@4090`): amo cannot compile or verify ANY of the chain (riir-train-gpu is `cfg(all(feature, not(target_os = "macos")))` — lib.rs L1019-1030 — so the whole cudarc backward module is invisible on macOS; only the 4090 compiles + runs the gate). The 4090 work order carries: the 3 fix shapes below, the 2832ca226 refusal-lift condition (chain in first), the T4 gate re-run of record (rev C posture + sft-adapter, retained assets per the 470 issue rider), claim-before-implement + compile-gate at `bonsai_clippy_l4_rlvr_gpu,kimi_k3_cublas_backward` release (the `32c88776d` posture), and a quiet-window constraint (the box's exclusive plan373 job runs to ~2026-12-06T07:00Z). **NEW pre-flight finding routed with it (source-verified on amo 2026-12-05): the CPU oracle's lm_head backward (`riir-train-engine/src/deltanet/model_backward.rs` `lm_head_final_norm_backward(_seq)`) ALSO lacks the H^T transpose** — it feeds `W_stored^T · grad_logits` straight into the RMSNorm backward, exactly the rotated-basis poison the GPU site 3 fixes — and the example's CPU incumbent (`forward_token_training_with_lora`, bonsai_clippy_l4_rlvr_train.rs L880+) likewise runs the folded head with no rotation at its tail. If the 470 BAR 2 adjudicates GPU-vs-CPU loss trajectories, a CORRECT GPU backward DIVERGES from this oracle — the CPU arm's folded contract must be established (or the oracle fixed) BEFORE the gate re-run, never after a BAR-2 red. The riir-train-engine half of that oracle fix is mac-compilable: this lane takes it back if the 4090 hands it off (numerical-gradient gate + CPU forward/backward round-trip fixture on a small folded weight set). GPU sites 1-2 stay 4090-owned (this claim is a route lease, not an implementation claim — it discharges when the routed lane acks and claims under its own epoch).

## The finding

> **Route note (2026-12-05, zed-a5990584@amo):** the chain is ROUTED to the 4090 lane (mail `01a244ab-5d96`, claim line above) — the pre-flight finding below rides with it. This section's fix shapes stand as written.

`TrainingForwardCudarc::forward_token_training` (crates/riir-infer-gpu/src/ternary_deltanet_gpu_forward_cudarc.rs) calls `guard_no_rotation(...)` at its head and therefore **refuses every Hadamard-folded (Bonsai-2 family) checkpoint**:

```
InvalidArg("forward_token_training: the Hadamard-folded (Bonsai-2) runtime is
eager-path only (Issue 980 T4) — use forward_token()")
```

Measured posture: riir-train `bonsai_clippy_l4_rlvr_train` example, `RLVR_GPU=1`,
features `bonsai_clippy_l4_rlvr_gpu,kimi_k3_cublas_backward`, release build at the
era-pin snapshot `riir-infer@9a4bac9`, checkpoint `Ternary-Bonsai-2-27B-PQ2_0.gguf`
(folded league predecessor). The lane **engaged cleanly** (BAR 0 of the 470 gate:
`GPU (cudarc) RLVR backward lane ready (32.5s upload)` + `GPU backward scratch
allocated (max_t=256)`), the prompt re-prefill ran the **eager** `forward_token()`
on the folded model without complaint (the embedding inverse-restore in the
shared `set_input_token` handles rotation), the baseline eval completed, and the
refusal fired only when the first training rollout reached the target window —
i.e. the guard is the ONLY folded gap in the training path, hit at the last
step before the backward.

Forensic logs preserved at `E:/tmp/i470gate-out/{cpu,gpu}_arm4_folded_died.log`
(4090 box; the GPU log carries the full engagement + refusal sequence).

## Why this blocks riir-train Issue 470 T4

The 470 T4 gate (GPU backward ≡ CPU backward, pre-registered BAR 0–3) reached
its backward window with nonzero advantages ONLY on the folded league checkpoint
(signal=4/4, penalty-variance from 3/8 empty rollouts) — and died there. The
pre-rotation fallback cell (Bonsai-1 `Q2_0`) is structurally vacuous on this
arena (16/16 attempts valid-format clippy-fails, zero reward variance → the
`|A|<1e-6` skip fires on every rollout → the backward never executes; measured
twice, G=4 and G=8). **No checkpoint on the box both passes the guard and
produces reward variance.** The folded training forward is the real unblock.

## The fix shape (derived from the source; not yet implemented)

Rotation touches only two places in the eager path, and one is already shared:

1. **Embedding inverse-restore** — inside `set_input_token` (shared), already
   handles rotation (`inverse_embedding` + `fwht_rotate_inverse`). The training
   path calls the same setter; nothing to do.
2. **Final norm + lm_head** — the eager `forward_from_x` split path
   (`rmsnorm_rotate_quantize` fused arm / `launch_rmsnorm` + `fwht_rotate_forward`
   split arm, ~line 4067). The training impl's tail does the plain fused
   `rmsnorm_quantize_and_gemv_batch` only.

The layer loop needs **nothing**: Bonsai-2 folding rotates only the embedding
table and lm_head weights; layer weights stay primal.

Fix: in `forward_token_training_impl`, branch the final norm on
`infra.rotation`: on the **split arm** (`launch_rmsnorm` → download the PRIMAL
`norm_x` into the cache BEFORE the in-place `fwht_rotate_forward` → quantize +
GEMV), on the fused arm either fall back to the split kernel sequence (simplest;
training is correctness-first, the fused arm is a perf rung) or add a fused
variant that emits the primal norm separately. The cache contract to preserve:
`MinimalActivationCache.x_pre_finalnorm` must hold the **primal** (pre-rotation)
normed input — the lm_head backward consumes it; a rotated value poisons
gradients silently. Gate: BAR-1-style bit-identity vs the CPU folded training
forward (the 470 gate itself is the end-to-end consumer), plus the existing
`kimi_k3_cublas_backward`-posture tests.

## Scope note

This is NOT a 470-lane defect: the guard text says exactly what happened
("use forward_token()") — Issue 980 T4 shipped the rotation + eager path and
deliberately refused everything else rather than guess. This issue asks for the
training-path extension under the same discipline (no silent math drift: the
split arm reuses the exact eager kernel sequence, so logits stay bit-identical
with the eager decode path by construction; only the cache capture is new).

## Landed (2026-12-02, the filing lane)

1. **Final-norm tail** (`83eee0d`): `forward_token_training_impl` branches on
   `infra.rotation` — folded takes the eager split sequence (`launch_rmsnorm`
   → PRIMAL norm_x download BEFORE the in-place `fwht_rotate_forward` →
   `quantize_and_gemv_batch`); unfolded keeps the fused-with-norm_x-side-write
   byte-for-byte (G3). The return tuple's second element stays primal.
2. **Training input stage** (`bd421c6`): `forward_deltanet_layer_training`
   folded branch mirrors the eager decode split fallback — primal norm_x in
   `acts.final_norm_x` (the cache + LoRA `ctx.norm_x` contract), qkv/z GEMVs
   consume the rotated copy (`acts.rot_scratch`), dense escape-set a/b as fp32
   `gemv_dense` on the primal norm. LoRA applies after, primal basis — the
   decode path's folded-LoRA refusal has no training analogue (no fused kernel
   to replace).
3. **Backward loud refusal** (riir-train `2832ca226`): `model_backward_gpu`
   panics with the named 3-site scope on `weights.rotation.is_some()` — a
   failure grade upgrade over the unwrap crashes it replaces.

## Remaining: the folded BACKWARD chain (the 3 sites)

1. **Dense a/b transposed matvecs** — `deltanet_layer_backward_gpu`'s
   grad_norm_x accumulation reads ternary `in_proj_a/b` buffers (absent on
   folded). Fix shape: host-side dense transposed matvec over the
   `GateProjWeights::Dense` planes (n_v × n_embd = 8×5120 — trivial per
   layer), or a dense `gemv_transposed` CUDA kernel.
2. **H^T correction on the qkv/z weight-transpose chains** — the forward
   consumed `W_stored · (H·x)`; the backward's `W^T` products yield gradients
   in the ROTATED basis and need one `fwht_rotate_inverse` (signs table) each
   before accumulating into the primal grad_norm_x.
3. **Rotation transpose in the CPU lm_head backward** —
   `lm_head_final_norm_backward` consumes the stored (rotated) lm_head via
   `dequant_transpose`; the grad w.r.t. the normed input needs the same H^T
   insertion before the final-norm backward.

Consumer + proof: the riir-train 470 T4 gate (BAR 0–3, folded league
checkpoint) — the only cell with reward variance; it exercises the forward
(the landed halves) and adjudicates the backward at BAR 2's 1e-3.
