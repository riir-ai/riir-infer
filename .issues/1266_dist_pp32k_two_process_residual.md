# Issue 1266 — the 1-box dist harness is 0.807× the vehicle at pp32k: a superlinear residual after Issue 1265's fixes

**Status:** OPEN — filed 2026-12-01 from Issue 1265's close (Bench 1288). Inherits plan 641's T3 parity gate at pp32k: pp2048/pp16k PASS (0.983× / 0.967×); pp32k FAIL (0.807×). Plan-641 T4 (the 2-box A/B) stays gated on this.
**Lease closed:** katgpt-rs-46@amo, 1796285400, was expires 2026-12-05T08:10:00Z — lapsed: holder dark at expiry, no re-stamp, zero work landed in-window (adjudicated from source in the sprint!324 housekeeping wake, zed-7fa8f92f@m3 epoch 1796458416); the T1 instrumentation half stands at b452966b/fc84f3c1, the RUN attribution is the remaining deliverable — T1 stays OPEN-unclaimed, gated on an amo exclusive window.
**Claimed:** zed-86258440@amo, 1796458420, expires 2026-12-07T08:00:00Z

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

- [ ] T1 — split the wall: per-stage timestamps (head compute end, frame sent, tail compute start/end), behind a diagnostic env or from existing log lines; plus `vm_stat` pageins/pageouts and `memory_pressure` sampled across one pp32k run. Deliverable: the 9.8 s attributed to compute-per-stage vs wire vs paging.
  - Attempt chain 2026-12-05: v1 `01a2454a` 15:2x FAILED (undeclared sibling path dep — the sprint!326 T2 mirror rule) → v2 `01a24635` 19:38 FAILED exit 127 (mirror cwd is the MIRROR ROOT — `cd <repo>` required, the runner log states it) → v3 LIVE `01a24691-fea6-7b82-83da-59c7ecf9dac9` 20:4x+07: amo exclusive (est 90m, timeout 4h, mem 24, worktree riir-infer@e6ad246f, --mirror katgpt-rs@1d5c366e2, `cd riir-infer && I1266_ROOT="$PWD" sh scripts/i1266_t2_footprint_probe.sh`; arms B/S16/S48/C1, `RIIR_DIST_STEP_TIMING=1`, legs.txt harvest; notify zed-86258440@amo). Waits behind the deep hours tier — the queue slot is the reservation, per the sprint!346 starvation finding.
- [ ] T2 — probe arms in one exclusive window: `--ctx 32768` (H3); `--split` 16 / 48 (moves the per-process footprint; H1 predicts the heavier stage slows superlinearly); a single-process stage control if dist_stage can run all 64 layers (H1's direct control).
- [ ] T3 — fix the owning mechanism (H1 → release or shrink the head's full-width scratch once its frame is sent, or cap the stage scratch width; H2 → frame streaming; H3 → ctx sizing), each behind the existing dist feature set per the env-switch law.
- [ ] T4 — re-run `scripts/t3_parity_recell.sh` (Bench 1288's cell). Bar ≥ 0.95× at every length; then ungate plan-641 T4.

## References

Bench 1286 (diagnosis) · Bench 1287 (fix + residual probes) · Bench 1288 (same-window parity) · plan 641 §3 · removed Issue 1265 (closing record in Bench 1288 and plan 641).
