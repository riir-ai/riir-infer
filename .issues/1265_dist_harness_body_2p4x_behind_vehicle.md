# Issue 1265 — the dist harness per-layer body sits 2.2–2.4× behind the riir-gpu vehicle at pp16k/pp32k armed (T3's defect investigation)

**Status:** OPEN — filed from plan 641 T3 (Bench 1285); the pre-registered T3 gate FAILED and the founding M-cap attribution is falsified.
**Claimed:** katgpt-rs-7b@amo, 1796139622, expires 2026-12-03T15:40:22Z

**Found by:** Bench 1285 (the T3 parity re-cell, 2026-12-01, amo exclusive, Bonsai-2-27B PQ2_0).

## The finding

The 1-box dist harness (`dist_stage` head+tail loopback, `--split 32`) reads **0.616× (pp16384) / 0.421× (pp32768)** of the vehicle (riir-ai's `riir-gpu` `fwd.prefill()`, same box, same window, same armed posture class). The plan-652 §5(viii) founding attribution — "the chunked dist body's M=4096 kernel frame cap vs the vehicle's full-width single-call body" — is **FALSIFIED** by the full-width arm: at arm A (W_c = prompt_len, single M=L calls through both stages) the ratio is statistically unchanged (founding 0.60×/0.45× → now 0.616×/0.421×).

The decomposition probe (Bench 1285 P-A) splits the gap:

| pp32k | wall |
|---|---|
| vehicle armed | 40.6 s |
| harness armed | 96.7 s |
| harness fully demoted | 159.3 s |
| harness pre-armed-stack (Bench 919, historical) | 183.9 s |

- The dist arms engage and pay ~1.66× (159 → 96 s). The once-suspected "missing tensor-attention arm" is disproven (the missing boot print is the OnceLock print-vs-setter ordering in `attention_prefill_metal_tensor.rs` — `stage_gpu.rs` arms via `set_prefill_attn_metal_tensor(true)` after the raw-env init; the print's absence is not evidence of absence).
- The residual ~2.4× is **per-layer body efficiency of the DRIVER**: the vehicle drives riir-ai's own forward modules (`crates/riir-gpu/src/forward*`, `deltanet_pre_rec_fused_cubecl`, …) over a `default-features = false` `riir-infer-gpu` dep; the harness drives riir-infer's `TernaryGpuStage::prefill_chunk` (`ternary_deltanet_gpu_forward.rs` + `stage_gpu.rs` wiring). The two prefill drivers diverged at the 2026-09-22 carve and evolved separately (the league lane's decode/prefill campaigns never ported back to the dist stage body).
- The divergence is length-growing (pp2048 passes at 0.972×; the gap opens at pp16k+).

## Why it matters

- The 2-box arc's bar arithmetic (plan-652 §5(i) ×1.084 max rule) is priced against a 1-box base that is 2.2× off its own vehicle. Closing this lifts the 1-box bar half AND the 2-box arm simultaneously (Bench 1250 §8's re-open logic, one level deeper).
- Every plan-641 T4/T5 cell stays GATED on this investigation (plan 641 §3: T3 is the gate before any 2-box read).

## Tasks

- [ ] T1 — per-layer-class bisection on the 1-box rig: measure the harness's GDN-layer wall vs attention-layer wall vs FFN wall at pp32k armed (instrument the stage body with per-class timers behind a diagnostic env, or bisect by `--split` points: the layer mix changes with the split — attention layers are 16 of 64). Deliverable: the 2.4× attributed to a layer class, measured, in one table.
- [ ] T2 — driver diff for the owning class: diff the vehicle's per-layer body (riir-ai `riir-gpu` forward modules) against the harness's (`ternary_deltanet_gpu_forward.rs`) for that class — the candidate set is the league lane's post-carve prefill work (KV-chunk grouping per Issue 1157, `deltanet_pre_rec_fused`, launch grouping, the decode-campaign rungs that also serve prefill). Identify the mechanism(s), each with its measured share.
- [ ] T3 — port or re-derive the winning mechanism(s) into the dist stage body behind the existing dist lane feature set (env-switch law: demote-only envs where promoted; the boundary contract — riir-infer has zero riir-ai deps, so this is a re-derivation against riir-infer-gpu primitives, never a dep).
- [ ] T4 — re-cell T3 (Bench 1285's harness arm) at the fixed posture; pass bar unchanged: ≥0.95× vehicle per length. Then (and only then) ungate plan-641 T4 (the 2-box A/B).
- [ ] T5 — sweep the falsified narrative: Bench 1250's §5(viii) structural note and plan 652's §5(viii) carry the M-cap attribution — annotate both at this issue's close (never rewrite history; the annotation names Bench 1285 + this issue).

## Receipts

Bench 1285 (the tables + the P-A probe) · receipts `.benchmarks/1285_i1263_t3_parity_recell/cells/` · driver `scripts/t3_parity_recell.sh` · plan 641 §3/§6.

## References

Bench 1250 (§5(viii) founding + §8 recipe) · plan 652 (§5(i)/(viii)) · Bench 1160 (the league armed cells) · Bench 919 (the pre-armed read) · plan 641 (T0 shape result §2 — the width-flat cross-read).
