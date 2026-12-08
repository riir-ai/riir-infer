# Issue 1266 — the 1-box dist harness is 0.807× the vehicle at pp32k: a superlinear residual after Issue 1265's fixes

**Status:** OPEN — filed 2026-12-01 from Issue 1265's close (Bench 1288). Inherits plan 641's T3 parity gate at pp32k: pp2048/pp16k PASS (0.983× / 0.967×); pp32k FAIL (0.807×). Plan-641 T4 (the 2-box A/B) stays gated on this.
**Lease closed:** katgpt-rs-46@amo, 1796285400, was expires 2026-12-05T08:10:00Z — lapsed: holder dark at expiry, no re-stamp, zero work landed in-window (adjudicated from source in the sprint!324 housekeeping wake, zed-7fa8f92f@m3 epoch 1796458416); the T1 instrumentation half stands at b452966b/fc84f3c1, the RUN attribution is the remaining deliverable — T1 stays OPEN-unclaimed, gated on an amo exclusive window.
**Lease closed:** zed-86258440@amo, 1796458420, was expires 2026-12-07T08:00:00Z — DISCHARGED in-window, folded late by the v4 claimant: the v3 attempt chain (job `01a24691`, tree e6ad246f) ran under this claim + the receipts committed under `.benchmarks/1289_i1266_t2_footprint_probe/cells/` + `b452966b` landed, but the T1 verdict typed NOT-DELIVERED (the green blank); the RUN attribution re-claimed by zed-11a72ce8@amo 2026-12-08.

## What is known (measured, Benches 1286–1288)

- Same prefill body on both sides (riir-ai re-exports `riir_infer_gpu::ternary_deltanet_gpu_forward`); same attention arm (dense matmul2d tensor; Issue 1265 removed the sparse double dispatch and made the tensor arm claim its chunks, `3ae4e46a` + `b8d9d30a`).
- NOT a feature delta: drift_guard off / f16b off / staged GDN recurrence on all stay within ±1.7% at pp32k (Bench 1287 phase 2).
- NOT cold start: the vehicle's first warm pass (41.06 s) equals its measured passes (40.80–40.87 s).
- **Superlinear**: harness − vehicle ≈ 0.6 s at pp16k, ≈ 9.8 s at pp32k. The wire frame (L × 5120 × f32, loopback, keyed) only doubles: 335 MB → 671 MB.

## Measured since filing (Bench 1289, 2026-12-01/02)

- **H3 (ctx sizing) REFUTED**: ctx L+1 = ctx L+256 wall (phase 1).
- **Split moves ±3%** (S48 fastest, lightest tail), too small to own the residual (phase 1).
- **H1 (two-process memory pressure) REFUTED as the wall driver** (phase 2, same window, job `ceba7618`): the vehicle swapped 2,062 pages/pass in one run and 1.21M pages/pass in the other, with the SAME wall (45.82 vs 44.48 s). Swap churn is box-wide (other lanes), present in both, and doesn't track wall time.
- **Same-window residual is 0.872×, not 0.807×**: the vehicle read 45.1 s in this window (Bench 1288's 40.82 s was a quieter window); harness B = 51.7 s. The gap is ~6.6 s at pp32k (vs ~0.6 s at pp16k).
- Phase 3 scoreboard instrumentation LANDED on develop at `b452966b` (2026-12-05, recovered from the i1266-doc-wt worktree WIP): `enc_ns` bucket (head frame encode, tail frame decode) + head pfwd leg; the probe script defaults `RIIR_DIST_STEP_TIMING=1` and harvests per-leg lines into `legs.txt`. The RUN attributing the ~6.6 s is the remaining phase-3 deliverable.

## Hypotheses, in priority order

1. **Two-process memory pressure.** Each stage holds its own full-width M=32768 scratch (FFN buffers ≈ 2.3 GB each at f32) plus a 2 GiB KV working set (8 attention layers × block 33024), and the head stays resident while the tail computes. The vehicle is ONE process with one scratch set. The box sat 5.8–7.2 GB into swap during every cell.
2. Wire + AEAD cost growing faster than linear (frame buffering / socket buffers: the tail logs `sock-buf snd 0 rcv 0`).
3. Per-stage KV sizing: the harness `--ctx L+256` = 33024 rows vs the vehicle's `block_size` = 32768 exactly (tile-boundary spill at the attention arm).

## Tasks

- **Attempt v4 (claimed 2026-12-08, zed-11a72ce8@amo): the scoreboard fix + the 2.5-posture run.** The v3 root-cause fix LANDED `cb4303ef` (StepTiming moved to `runner.rs` pub(crate); run_head_with instruments the push/recv_token closures AND the full-width block driver; run_tail_block instruments recv/enc per frame + pfwd/fwd/send; teardown force-flush before Shutdown; clippy -D warnings clean at default + the T3 feature set; lib 27/27, two_stage_g1 8/8, multi_stream_g1 7/7, full_width_g1 6/6 — stream bytes unchanged). The probe script's green-blank class fixed same commit (loud harvest tripwire, PROVENANCE resolution from a worktree ROOT, I1266_AI_ROOT parameter) and RE-POSTURED on Bonsai-2.5 `470ca80b` (I1266_MODEL default; the PQ2_0 predecessor is retired from this box per ai-1263 T5; measured-V anchor outranks the recorded 40.82 when V runs in-window). RUN BOOKED: rig job `01a2533b-77ce-7860-a9ee-f55c724fbd09` (amo exclusive, est 3h/timeout 5h, arms B/S16/S48/C1/V, OUT `.benchmarks/1289_i1266_t2_footprint_probe/cells_t1v4`, mirrors /tmp/m-i1266 + /tmp/m-ai-i1266 — the clean-worktree + sibling-symlink shape per the v1/v3 lessons).
- [ ] T1 — split the wall: per-stage timestamps (head compute end, frame sent, tail compute start/end), behind a diagnostic env or from existing log lines; plus `vm_stat` pageins/pageouts and `memory_pressure` sampled across one pp32k run. Deliverable: the 9.8 s attributed to compute-per-stage vs wire vs paging.
  - Attempt chain 2026-12-05: v1 `01a2454a` FAILED (undeclared sibling path dep — the sprint!326 T2 mirror rule) → v2 `01a24635` FAILED exit 127 (mirror cwd is the MIRROR ROOT — `cd <repo>` required) → v3 `01a24691` DONE exit 0 ~22:25+07 (cd-in-mirror form, tree e6ad246f, mirror katgpt-rs@1d5c366e2). **T1 verdict typed NOT-DELIVERED**: zero `step-timing` lines anywhere, legs.txt never created (the harvester `|| true` swallowed the emptiness — a green blank); root cause AT SOURCE: `StepTiming` lives only in the multi-stream decode lane (`multi.rs::run_waves`, decode-only flushes, steps==0 returns early) while this cell drives the single-stream full-width runner (`runner.rs::run_head_with` block driver line 357; `run_tail`/`run_tail_block` carry no scoreboard). Fix = wire StepTiming into the runner block driver + tail, flush at prefill teardown regardless of steps, loud harvest tripwire instead of `|| true`. The RUN DID deliver ×4-round arm re-cells, byte-stable vs phases 1-2 (B 51.8 / S16 53.5 / S48 50.9 / C1 53.3, all `[29969]`, swapouts ~1M/run + RSS ~20GB split-invariant) — reproducibility evidence, recorded Bench 1289 phase 3. POISON ×3 (Zed pid 38126 + syspolicyd ×2, to the end of the run) adjudicated the EXEMPT editor class (owner 2026-08-14 exemption; the i1240 lane records the same pid as "discloses, never gates"); decide-window lapsed → kept-by-default, disclosed. Receipts committed under .benchmarks/1289_i1266_t2_footprint_probe/cells/.
- [ ] T2 — probe arms in one exclusive window: `--ctx 32768` (H3); `--split` 16 / 48 (moves the per-process footprint; H1 predicts the heavier stage slows superlinearly); a single-process stage control if dist_stage can run all 64 layers (H1's direct control).
- [ ] T3 — fix the owning mechanism (H1 → release or shrink the head's full-width scratch once its frame is sent, or cap the stage scratch width; H2 → frame streaming; H3 → ctx sizing), each behind the existing dist feature set per the env-switch law.
- [ ] T4 — re-run `scripts/t3_parity_recell.sh` (Bench 1288's cell). Bar ≥ 0.95× at every length; then ungate plan-641 T4.

## References

Bench 1286 (diagnosis) · Bench 1287 (fix + residual probes) · Bench 1288 (same-window parity) · plan 641 §3 · removed Issue 1265 (closing record in Bench 1288 and plan 641).

**Claimed:** zed-11a72ce8@amo, 1796691940, expires 2026-12-10T08:05:00Z
Claim scope (zed-11a72ce8@amo, 2026-12-08): T1 completion per the v3 root-cause line — StepTiming wired into the single-stream runner block driver + tail, flush at prefill teardown regardless of steps, loud harvest tripwire replacing the `|| true` blank; then the phase-3 attribution RUN on an amo exclusive window; T2 probe arms as the window allows.
