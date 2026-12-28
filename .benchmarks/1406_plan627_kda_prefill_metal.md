# Bench 1406 — Issue 1389: the glm5 KDA layer chunked prefill on Metal
**Status:** BAR MET (`7f9badb2`, 11.66× vs ≥ 8× over the Metal decode loop at 512 tokens; G1 worst rel 4.8e-6 vs the 1e-4 bar). Promoted as the KDA prefill path for chunks; the decode kernel stays the single-token path.

**Date:** 2026-12-29 (GMT+7) · **Box:** bmo (Apple M5 Ultra, 96 GB), exclusive lane, job `01a2beca-e698`, release binary only · **Harness:** `crates/riir-infer-gpu/examples/plan627_kda_decode_bench.rs --reps 50 --prefill 512` (feature `kda_metal_decode`), 1 warm-up + 10 timed per arm, each rep from a reset state · **Session:** zed-76@amo

## Setup

- glm5 linear-attention geometry: hidden 4096, 64 heads × 128, short conv 4, gate lower bound −5.0, f32 weights.
- **Prefill arm:** `MetalKdaDecode::encode_prefill`, one command buffer: the concatenated input projection as a 32×32×32 simdgroup tiled GEMM over the chunk, the f_b GEMM over the f_a columns, one threadgroup per head walking the 512 tokens in order (the decode kernel's per-token step, shared code), and the o_proj GEMM.
- **Decode-loop arm:** 512 `encode` calls recorded into one command buffer (the loop's best case, no per-token commit).
- The last token's outputs of both arms are cross-checked.

## Results

| arm | 512 tokens ms | tok/s |
|---|---|---|
| decode loop | 380.437 | 1,346 |
| prefill | **32.632** | **15,690** |

Speedup **11.66×**; last-token rel between the arms 4.7e-6. The decode row of the same run reproduced Bench 1405 (0.960 ms, 716.0 GB/s).

At ~15.7k tok/s per layer, 34 KDA layers prefill ~460 tok/s at f32. The remaining cost splits between the GEMMs (the same 32×32 tile as Issue 1385 slice B, not tuned) and the per-head sequential recurrence (512 dependent steps per head); a chunked WY-form recurrence and larger GEMM tiles are the next levers if the prefill lane needs them.

## G1 (amo job `01a2bec7-fcbe`)

`tests/plan627_kda_decode_metal_g1.rs`, 7/7 (4 decode, 3 prefill). Prefill cases, rel per token against `Glm5KdaLayer::forward_token` run sequentially:

| case | shape | chunks, then decode | max rel |
|---|---|---|---|
| tiny | 64, 4 × 8, conv 4 | [37] (partial tile), 3 | 1.3e-6 |
| odd-head-dim-split | 96, 3 × 40, conv 3 | [5, 20], 2 | 1.5e-6 |
| conv-1 | 64, 2 × 32, conv 1 | [1, 9], 1 | 9.0e-7 |
| glm-geometry | 4096, 64 × 128, conv 4 | [40], 2 | 4.8e-6 |

Plus: reset replays a chunk bitwise; empty, ragged and non-finite chunks, zero-capacity buffers, buffers of another shape, over-capacity chunks and short input buffers are refused.

## Verdict

Promote: chunks go through `encode_prefill`, single tokens through `encode`; both share the device state, so prefill → decode is one sequence. Remaining on Plan 627 row 52: mHC.
