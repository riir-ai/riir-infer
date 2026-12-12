# 1325 — Dexter-1's MLX gated-delta Metal kernel: a third reference implementation for the GDN lanes (lane intel)

**Status:** OPEN — lane intel filed 2026-12-12 from the Dexter-1 distill (verdict line in `../riir-refine/.distill/001_mining_queue_snapshot.md`; the full note lives at `../riir-react/.research/001_Dexter1_VLA_Motor_Model.md`).
**Claimed:** katgpt-rs-9f@amo, 1797088633, expires 2026-12-14T15:17:13+00:00
**Routed-to:** the riir-infer deltanet/GDN lane (the lanes owning the wgpu/Metal deltanet decode scan, Issue 734 T4, and the qwen3.5 dense consumption, Benches 1270/1291 class). Unclaimed — first comer claims with a lease line (`**Claimed:** <session>, <epoch>, expires <ISO-UTC>`).

## What was found

`Steelman-Labs/dexter` @ `959f53a545d23359ad28ee374ba9b7fcd1718692` (Apache-2.0 — Dexter-1
0.8B, an open VLA computer-use motor model released 2026-12-10) ships
`server/src/dexter_mlx/gated_delta.py` + the embedded MSL in `dexter_mlx/config.py`: a Metal
decode kernel for the gated delta rule (`mx.fast.metal_kernel("dexter_gated_delta")`):

- **Layout:** value-column-parallel — threads along z = batch × value-head, y = dv output
  column, simdgroup x = 32 lanes (`SIMD_WIDTH = 32`), `VALUE_ROWS_PER_GROUP = 4`.
- **Numerics:** L2-normalized q and k (`rsqrt(sum + 1e-6)`), q scaled `1/sqrt(Dk)`, `log_decay`
  + `beta` inputs, `state_in`/`state_out` carried per head group.
- **Backbone context:** Qwen3.5-0.8B hybrid (`linear_attention` GDN + `full_attention`
  layers, 3-axis mrope, fp32 `A_log`/`dt_bias`/`q_norm`/`k_norm`) — the same GDN family as
  our deltanet lane; the checkpoint rename table names every GDN weight shape.

## Why it matters here

1. **Third independent implementation** of GDN decode beside (a) our wgpu/Metal deltanet
   (register-resident GDN scan, default-on) and (b) the llama.cpp CUDA fork kernels (chunked
   MMA prefill, L8 verify, decode fusion — the league lanes). A readable Metal reference for
   cross-checking numerics and layout choices — notably the value-column-parallel decode
   layout vs our current scan layout, and their per-group state carriage.
2. **The Dexter-1 forward-port question.** Qwen3.5-0.8B dense already runs in riir-infer;
   the missing pieces for serving Dexter-class models on OUR runtime are (a) the Qwen2-VL-style
   vision tower (`visual.patch_embed.proj`, qwen2_vl image processing — the big new surface),
   (b) 3-axis mrope, (c) the three action heads (pointer / step_expert / task_status) +
   `state_proj` for mouse-history tokens (small classifiers). Sized honestly: this is real
   work, and the profit axis is concrete — Dexter needs a 4090 today, while their own Mac/MLX
   path admits 700 ms+ per step with degraded quality; our Metal beating that admission is a
   league-shaped cell IF the desktop-body lane (riir-react issue 002 spike) passes and
   demands Mac-local serving.

## Scope law

NOT scheduled by this filing: the port opens only if the react spike passes and demands it.
This issue records the reference + the sizing so the GDN lane can cite it when that day comes.

## Dedup / grounding

- kernel_opt corpus GDN families already own the class patterns
  (`entries_gpu_65/96/185/51/152` grep, 2026-12-12) — this kernel yields at most a face in a
  future external-source batch; not a batch trigger.
- Refine verdict line: MARGINAL C corpus / lane-intel HIGH (2026-12-12).
