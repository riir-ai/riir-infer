# Bench 1405 — Issue 1388: the glm5 KDA layer decode on Metal
**Status:** BAR MET (`4a4e24e6`, 718.2 GB/s vs ≥ 420 GB/s; G1 4/4, worst rel 5.5e-6 vs the 1e-4 bar). Promoted as the Metal decode arm of Plan 627 row 52; `Glm5KdaLayer::forward_token` stays the CPU oracle.

**Date:** 2026-12-29 (GMT+7) · **Box:** bmo (Apple M5 Ultra, 96 GB), exclusive lane, job `01a2bebd-e223`, release binary only · **Harness:** `crates/riir-infer-gpu/examples/plan627_kda_decode_bench.rs` (feature `kda_metal_decode`), 5 warm-up + 50 timed tokens, 16 rotating inputs · **Session:** zed-76@amo

## Setup

- glm5 linear-attention geometry: hidden 4096, 64 heads × 128, short conv 4, gate lower bound −5.0, f32 weights (random, zero-mean).
- `MetalKdaDecode::encode`, four passes in one command buffer: the concatenated input GEMV (q, k, v, g_out, β, f_a), the f_b GEMV, one threadgroup per head (conv + SiLU, L2 norm, lower-bound gate, two-pass delta-rule state update, gated RMSNorm), and the o_proj GEMV. State and conv history stay on the device.
- Bandwidth counts weight bytes + 2 × state bytes (state read and written once per token).

## Results

| weight MB | state MB | median ms | p10 ms | p90 ms | GB/s | 34 layers ms |
|---|---|---|---|---|---|---|
| 678.9 | 4.2 | **0.957** | 0.931 | 1.125 | **718.2** | 32.53 |

718.2 GB/s is 171% of the bar and slightly above Bench 1399's 704 GB/s MoE weight-streaming figure, so the decode layer runs at the box's streaming ceiling; the per-head recurrence pass is not the bottleneck. The 34 KDA layers of a glm5 token cost ~32.5 ms at f32 weights; quantized weights shrink that in proportion to bytes.

## G1 (amo job `01a2bea9-e0a3`)

`tests/plan627_kda_decode_metal_g1.rs`, 4/4, token by token against `Glm5KdaLayer::forward_token` with the state carried, bar rel ≤ 1e-4:

| case | shape | tokens | max rel |
|---|---|---|---|
| tiny | 64, 4 × 8, conv 4 | 12 | 7.4e-7 |
| odd-head-dim | 96, 3 × 40, conv 3 | 12 | 4.1e-7 |
| conv-1 | 64, 2 × 32, conv 1 | 8 | 5.5e-6 |
| glm-geometry | 4096, 64 × 128, conv 4 | 6 | 9.8e-7 |

Plus: reset replays the first tokens bitwise, twin layers are bitwise deterministic, malformed shapes and calls are refused.

Test-data note: the first G1 draw was one-signed (values in [−1, 0]), so every dot product grew with hidden size and the output gate's sigmoid underflowed to exactly 0 on the CPU side at hidden 4096. The generator is now zero-mean; the kernel was unchanged.

## Verdict

Promote: the Metal arm is the decode path for KDA layers on Mac. Remaining on row 52: the KDA chunked-prefill Metal arm and mHC; real-weight parity waits on captures.
