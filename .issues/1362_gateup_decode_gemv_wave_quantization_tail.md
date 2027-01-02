# Issue 1362: the gate/up decode-GEMV wave-quantization tail — the 774→854 GB/s gap (4090)

**Status:** PARKED-ON-OWNER 2027-01-03T02:1xZ (zed-5aed7885@amo) — the census is fully instrumented (the driver + the script landed) and the instrument chain is PROVEN to the last step: the r11/r12 runs walked the league decode under ncu end to end (48 tokens, 64 layers, ahd 256, uncapped gate/up grids = ceil(rows/8)) and died ONLY on `ERR_NVGPUCTRPERM` — Windows gates the GPU performance counters to elevated users by default. The enable (NVIDIA Control Panel → Developer → "Allow access to the GPU performance counter to all users", or an elevated ncu) is a ONE-TIME machine setting = an owner act (the socketfilterfw/1414 class). The issue file folds into the WAITING registry per the 1414 law (recoverable via `git show`); the instrument stays landed. On enable, re-book: `agent-mail rig run 4090 --exclusive --needs cuda --gpu-mem 16 --est 60m -- powershell -NoProfile -ExecutionPolicy Bypass -File E:/git/riir-infer/scripts/i1362_ncu_census.ps1`.
**Lease closed:** zed-5aed7885@amo, 1798906876, was expires 2027-01-04T16:21:16+00:00 — folded at the owner-gated park (the T1 census is the only open unit; T2 never opens without the census).

## What landed this session (the instrument chain, all pushed)

- `scripts/i1362_ncu_census.ps1` (`63aeb8fc`..`1181bedc`): builds + profiles `i1362_census_decode`, counts-only (waves + warps_active + launch geometry; wall numbers are NOT evidence under ncu replay), ASCII-only + PS-5.1-native-stderr-safe, GPU-memory pre-flight (the r9 OOM lesson), quoted-CSV guard, counter-permission refusal naming the enable path (console AND log-file scan).
- `examples/i1362_census_decode.rs` (`63aeb8fc` + `0d01d3e0` + `e1a756dc`): the profiled app — ~8 warmup + 40 eager league decode tokens over `TernaryDeltanetGpuForwardCudarc::new_graph_ready` + `forward_token` at Bonsai-2.5-27B-PQ2_0 (`bonsai2_hadamard` required — the loader refuses the prism file without it), `block_size` clamped to 512 (the Bench-695 KV clamp — the train-length context is ~34 GB of KV and OOMs the 24 GB card), EAGER decode (r11: the graph lane replays CUDA graphs, invisible to ncu; `forward_token` launches the identical kernel stream un-graphed).
- The launch shapes under census (from the r11/r12 run logs): `SMs=128 blocks/SM=6 occupancy_grid=768` — gate/up multi uncapped at ceil(rows/8), the geometry the wave-tail read needs.
- NOT landed: the census READ itself (blocked on the counter permission) and T2 (gated on the census per the issue's own route).

## The r-series run ledger (the instrument's proof chain)

- r1/r2 (bench vehicle): PS parse failures — the BOM-less UTF-8 trap + `$args`/`1MB`-in-string (fixed `b0aa41cb`).
- r3/r4 (driver swap): the bench's Issue-834 gate refuses under its own profiler (the probe sees ncu as a co-tenant; `RIIR_GPU_EXCLUSIVE=0` never reaches `gpu_exclusivity_blocked`'s raw `probe()` call) → silent green-zero, 0 launches profiled → the dedicated driver replaced the bench vehicle (`63aeb8fc`).
- r5: ncu-missing → the locator now recurses (the exe nests under `target\windows-desktop-win7-x64\`).
- r6: the `profile` verb (nsys muscle memory) — ncu takes `[options] <app>` directly (`dbf8a711`).
- r7: PS 5.1 NativeCommandError — cargo's stderr progress under ErrorActionPreference=Stop kills the script (`dd51654f`).
- r8: ERR_NVGPUCTRPERM first observed (in the CSV; the console scan missed it — fixed `1181bedc`).
- r9: CUDA OOM — a shared co-tenant held 23.5/24 GB (the booking lacked `--gpu-mem`); the GPU-memory pre-flight added (`7ee3f539`).
- r10: CUDA OOM on a CLEAR card — the driver sized KV at the train-length context (262144 → ~34 GB); the Bench-695 clamp to 512 slots added (`0d01d3e0`).
- r11: zero profiled launches — the graph lane replays CUDA graphs, invisible to ncu; the driver flipped to the eager decode (`e1a756dc`).
- r12: the clean end-to-end walk, refused ONLY by ERR_NVGPUCTRPERM — the owner act above is the last step.

## The lever

The decode FFN gate/up GEMV (`gemv_ternary_dp4a_multi_persistent`, the league decode path) runs at **774 GB/s** while the same kernel family on lm_head reads **854 GB/s** (in-source nsys attribution, `crates/riir-infer-gpu/src/gemv_ternary_cuda_raw.rs:239-240`, Issue 697). The ~10% in-stage gap ≈ 3% of the token (gate/up ≈ 28% of decode) — the only ≥1.02×-class lever visible in the stage after 1355's premise-vacuous close confirmed the layout axis is dead (weights stream once per token, perfectly coalesced, near roofline).

The working hypothesis is **wave quantization / launch-shape**: the gate/up multi launch (m = 2×17408 rows per layer) vs the lm_head shape (m = vocab) leaves a different tail of under-filled SM waves; the gap is launch-geometry, not memory layout.

## Route

Census first, then a pre-registered arm — never a blind retune:

- **T1 — the census (ncu, one exclusive window, no code change):** `sm__warps_active.avg.pct_of_peak` + wave-tail counters on the gate/up multi launch vs the lm_head launch at the league decode posture (`bench_734_t5_decode` ARM 1 posture, Ternary-Bonsai-2.5-27B-PQ2_0). Deliverable: the measured wave-tail fraction and the launch-geometry diff (grid/warp shape, rows-per-CTA, occupancy) that explains the 774 vs 854 gap — or the refutation (gap is not wave-shaped; then this lane closes and the successor is re-read).
- **T2 — the arm (only if T1 confirms wave-shape):** launch-geometry variants — rows-per-block rebalance, persistent-CTA row batching, or a grid tuned for the gate/up aspect ratio — env-gated promote-only per the env-switch law (family spelling `RIIR_GEMV_*`), bit-identity G1 via the standing dp4a fixture shape (`test_fused_matches_split_bit_identical` class), G3 wall bar ≥1.02× decode tg128 interleaved A/B with box-state PROVENANCE, G4 prefill no-regression ±2%.

## Provenance

- Gap + roofline figures: `gemv_ternary_cuda_raw.rs:239-240` (Issue 697 nsys attribution).
- The stage's byte share and the census ranking: Bench 1295 (ffn_gate_up 28.0% of decode, the top single stage).
- The close that routed here: riir-infer issue 1355 (premise-vacuous close 2026-12-24, verdict session `ef6cc940`).
