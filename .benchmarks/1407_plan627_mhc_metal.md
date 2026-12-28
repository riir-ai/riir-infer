# Bench 1407 — Issue 1390: the glm5 mHC sites on Metal
**Status:** BAR MISSED (61.5 µs per site vs ≤ 20 µs). Issue closed negative on the perf bar. The `mhc_metal` arm lands opt-in (`45fd015d`): G1 passes (worst rel 1.4e-6), it is the only path that keeps the residual streams on the device, and no other GPU arm exists to demote. Redesign follow-up: Issue 1391.

**Date:** 2026-12-29 (GMT+7) · **Box:** bmo (Apple M5 Ultra, 96 GB), exclusive lane, release binary only · **Harness:** `crates/riir-infer-gpu/examples/plan627_mhc_bench.rs` (feature `mhc_metal`), 3 warm-up + 50 timed · **Session:** zed-76@amo

## Setup

- glm5 dims: N = 4 streams, D = 4096, `fn` [24][16384] per site, sinkhorn 20.
- One decode token through 90 distinct sites (45 layers × attn/ffn, 141.6 MB of `fn`), each site's project + combine encoded into one command buffer; the block is stood in by a fixed output buffer, the streams ping-pong between two buffers.
- `--parts project|combine` times one stage alone; `--iters` overrides the sinkhorn count.

## Results (per site, median)

| round | change | both µs | project µs | combine µs | job |
|---|---|---|---|---|---|
| r2 | first valid cell | 147.28 | — | — | `01a2bee6-3385` |
| r3 | softmax + sinkhorn over 16 threads, threadgroup barriers | 76.14 | 71.19 | 6.68 | `01a2bee7-c008` |
| r4 | sinkhorn in one simdgroup via `simd_shuffle` (stream cap 8 → 5) | 63.63 | 58.45 | 5.84 | `01a2bee8-a340` |
| r5 | logits pass staged in threadgroup memory, rows over simdgroups | 61.50 | 57.75 | 7.37 | `01a2bee9-9399` |
| diag | r5, project only, sinkhorn 20 vs 1 iteration | — | 58.27 / 53.22 | — | `01a2beea-6c53` |

The first cell (r1, job `01a2bee5-acc1`) aborted on non-finite streams: the bench fed the collapsed input back as the block output, which grows the streams up to 2·N per site. That was a harness fault, fixed before r2.

## Reading

- **combine** costs ~6 µs for a trivial 64 KB elementwise pass, so each serial dispatch costs about 6 µs on this device. The three-dispatch design (logits, mix, combine) therefore starts at ~18 µs, which leaves almost no headroom under the 20 µs bar.
- **sinkhorn** is ~5 µs of project (the diag row); the logits restructure moved nothing. So ~45 µs of project is still unattributed between the split-K logits pass and the mix pass. The next step needs per-kernel GPU timestamps, not another guess.
- Effective `fn` bandwidth is 27 GB/s against the ~700 GB/s the KDA layer reaches (Bench 1405): the sites are latency-bound, not bandwidth-bound.

## G1 (amo job `01a2bee9-5e8f`, final kernels)

`tests/plan627_mhc_metal_g1.rs`, 3/3, rel per token against `Glm5Mhc` (bar 1e-4):

| case | N, D | tokens | post | comb | collapsed | combine | head |
|---|---|---|---|---|---|---|---|
| tiny-decode | 4, 16 | 1 | 0 | 1.8e-7 | 2.0e-7 | 1.0e-7 | 0 |
| tiny-chunk | 4, 16 | 9 | 1.1e-7 | 2.0e-7 | 1.4e-7 | 1.8e-7 | 0 |
| two-streams | 2, 48 | 5 | 2.5e-7 | 2.3e-7 | 1.1e-7 | 2.6e-7 | 0 |
| odd-hidden | 3, 301 | 4 | 2.0e-7 | 2.5e-7 | 1.5e-7 | 3.4e-7 | 0 |
| glm-decode | 4, 4096 | 1 | 2.0e-7 | 2.4e-7 | 2.0e-7 | 3.1e-7 | 0 |
| glm-chunk | 4, 4096 | 24 | 7.0e-7 | 1.4e-6 | 4.0e-7 | 9.4e-7 | 0 |

Plus: twin sites are bitwise identical; empty, ragged and non-finite inputs, short weights, non-finite scales, more than 5 streams, zero-capacity buffers, over-capacity calls and an aliased combine output are refused.

## Verdict (Claude verdict, recorded per the gating law)

Close Issue 1390 negative on the pre-registered perf bar. Keep the code: it is correct, opt-in, and the only on-device mHC path; the alternative is a CPU round trip per site, which the bar did not measure and which would also break the on-device layer chain. Issue 1391 carries the redesign: per-kernel timestamps first, then fewer dispatches (combine fused into the mix pass, which already holds post and comb per token), re-measured against the same 20 µs bar.
