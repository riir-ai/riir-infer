# Issue 1267 — folded (Bonsai-2) GPU training forward refused at the Issue-980-T4 guard — `forward_token_training` has no rotation path

> **Status:** IN IMPLEMENTATION (claimed same-day by the filing lane — the 470 T4 re-run is its end-to-end consumer; lease below). The guard is doing its job; the capability behind it was never built.
**Claimed:** zed-d3f621de@4090, 1796338000, expires 2026-12-04T12:00:00Z

## The finding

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
