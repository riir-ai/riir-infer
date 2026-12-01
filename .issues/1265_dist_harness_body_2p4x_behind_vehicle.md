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

- [x] T1 — per-layer-class bisection on the 1-box rig: measure the harness's GDN-layer wall vs attention-layer wall vs FFN wall at pp32k armed (instrument the stage body with per-class timers behind a diagnostic env, or bisect by `--split` points: the layer mix changes with the split — attention layers are 16 of 64). Deliverable: the 2.4× attributed to a layer class, measured, in one table.
  **T1 DONE 2026-12-01 (Bench 1286, `3ae4e46a`) — the premise is FALSE, the owning class is ATTENTION.** There is no driver fork: riir-ai `riir-gpu/src/lib.rs:1225` re-exports `riir_infer_gpu::ternary_deltanet_gpu_forward`, so both sides run ONE body. The delta is posture: the vehicle pins `set_prefill_sparse(false)`, the harness rides the promoted sparse default (≥16384), and the attention body dispatched the tensor arm AND the sparse pipeline (the merge credited one, skipped neither). Dense vs shipped: 1.584× @pp16k (→ parity with the vehicle), 1.886× @pp32k; a **1.285× dense residual remains at pp32k** (52.2 s vs 40.6 s) — Bench 1287 phase 2 probes it.
- [x] T2 — driver diff for the owning class: diff the vehicle's per-layer body (riir-ai `riir-gpu` forward modules) against the harness's (`ternary_deltanet_gpu_forward.rs`) for that class — the candidate set is the league lane's post-carve prefill work (KV-chunk grouping per Issue 1157, `deltanet_pre_rec_fused`, launch grouping, the decode-campaign rungs that also serve prefill). Identify the mechanism(s), each with its measured share.
  **T2 DONE 2026-12-01 — answered by T1's read:** the mechanism is the tensor+sparse double dispatch (share: all of the pp16k gap, 1.89× of pp32k). The residual's candidates are feature-set deltas, not body code: harness-only `drift_guard` + `prefill_f16b` (riir-infer-gpu `production`), vehicle-only `deltanet_recurrence_smem_staged`.
- [ ] T3 — port or re-derive the winning mechanism(s) into the dist stage body behind the existing dist lane feature set (env-switch law: demote-only envs where promoted; the boundary contract — riir-infer has zero riir-ai deps, so this is a re-derivation against riir-infer-gpu primitives, never a dep).
  **T3 fix LANDED `3ae4e46a`**: the tensor arm yields to an engaged sparse layer (`sparse_layer_runs`), giving the same bytes as before (sparse was already the last writer; G1 = Bench 1287's P==F token check). The residual's fix waits on Bench 1287 phase 2.
  **Bench 1287 (job c313ae9e, amo exclusive; poison window build-only 15:57–16:01Z, cells clean):** fix G1 token P==F PASS at all three lengths; fix gain P/F 0.994× / 1.101× / 1.119× (pp2048/16k/32k). **But the sparse body itself LOSES to the dense tensor arm on this stack: F/D 1.428× @pp16k, 1.633× @pp32k.** Residual probes at pp32k (D minus drift_guard / minus f16b / plus staged recurrence): 0.994× / 0.983× / 1.013× — none is the residual.
  **Delegated verdict (katgpt-rs-7b@amo, 2026-12-01, the gating law: Claude verdict, recorded here) — DO: the tensor attention arm claims its chunks; sparse never engages on a claimed chunk.** Why: sparse was promoted (Issue 1165, Bench 1157) against the CubeCL m32 dense incumbent, never against the matmul2d tensor arm; on the tensor-armed stack it costs 1.43–1.63× and is the lossy-class arm, while the dense tensor output is the exact-class bytes the vehicle already ships. The scope is narrow: bytes move only on tensor-armed ≥16K chunks, and they move to the vehicle's dense posture. Every non-tensor posture keeps sparse's promoted default untouched. Landed as `tensor_attn_claims_prefill` (one predicate, read by the arm and by the sparse scratch gate).
- [ ] T4 — re-cell T3 (Bench 1285's harness arm) at the fixed posture; pass bar unchanged: ≥0.95× vehicle per length. Then (and only then) ungate plan-641 T4 (the 2-box A/B).
- [ ] T5 — sweep the falsified narrative: Bench 1250's §5(viii) structural note and plan 652's §5(viii) carry the M-cap attribution — annotate both at this issue's close (never rewrite history; the annotation names Bench 1285 + this issue).

## Receipts

Bench 1285 (the tables + the P-A probe) · receipts `.benchmarks/1285_i1263_t3_parity_recell/cells/` · driver `scripts/t3_parity_recell.sh` · plan 641 §3/§6.

## References

Bench 1250 (§5(viii) founding + §8 recipe) · plan 652 (§5(i)/(viii)) · Bench 1160 (the league armed cells) · Bench 919 (the pre-armed read) · plan 641 (T0 shape result §2 — the width-flat cross-read).
