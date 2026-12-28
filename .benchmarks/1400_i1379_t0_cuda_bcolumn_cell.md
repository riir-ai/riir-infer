# Bench 1400 — i1379 T0: the B-column batched-prefill pricing probe, CUDA arm (the timing cell)

Issue: riir-infer `.issues/1379` (T0 feeds the 1375 T4 re-fire rule 3). Probe:
`examples/i1379_t0_bcolumn_probe.rs` @ `91981623`. Lane: riir-infer-1365@amo
(lease renewal 1, exp 2026-12-31T09:45Z).

## PROVENANCE

- **Box: 4090** (sm_89, 24 GB), Exclusive lane, ISO — job
  `01a2bd26-2547-75e1-adca-6ad0bb929c37`, exit 0, ~11 s wall. The staged binary
  `D:/tmp/i1379/probe.exe` built at `91981623` by job `01a2bd23` (Shared; the
  build compiles the full CUDA posture incl. the v6 slice+patch at sm_89).
- Worktree: riir-infer @ `91981623`, mirror katgpt-rs @ `41b72039d`;
  `CARGO_TARGET_DIR=D:/tmp/i1379-target` (isolated, reused across the lane's jobs).
- Posture: release, features `ternary_gemv_cuda_raw,prefill_mmq_v2`.
- Timing: device ms, median of 24 reps after 3 warmups; the baseline is the
  SHIPPED `PuliT1GemmCudaRaw::gemv_batch_via(Submit::Graph)` (B singles in ONE
  group — launch batching included; the delta is weight-traffic + decode-ALU
  amortization only).

## The two routes

- **R1** — the B-column decode kernel: per (row, chunk) thread pre-decodes all
  six words + tail into register tables once, then replays the exact shipped
  dp4a a-chain / fold sequence per activation row b (full unroll; B baked per
  variant). Activations b-major `q/ssum/d[(b·nblk + blk)]`; partials
  `((c·M + row)·B + b)`.
- **R2** — the TWO-PART ESTIMATE (holder 2026-12-27): the shipped
  `gemm_ternary_i8_mma_v6_src` v6tb mma kernel with its SWAR A stage REPLACED
  by a plain i8 load (the "A tile already in i8" ceiling — sliced + text-patched
  out of the in-tree const, BIT-parity-gated against the UNPATCHED twin on
  bitplane-derived data: `patch anchors OK, parity gate bits=OK`), plus the
  PULI_T1 → i8 expander timed alone. `est = ceiling + expander`; an ESTIMATE,
  never a route measurement. Disclosed gaps: the ceiling keeps the shipped
  per-128 fold, stages 32 B/slot where the real decode-in-stage kernel reads
  ~7.25 B, and the activation-quantize pass is not priced.

## Gates (all GREEN in this run)

- **R1 parity**: BIT-identical per (b, row) vs the shipped single — every
  (shape, B) row, plus the mirror 3-way spot checks (`mirror_gemv_row` at rows
  {0, mid} × b {first, last}) all mirror-OK.
- **Expander parity**: the i8 tile's bytes match the host mirror on the first
  4 rows × every block of every shape (6/6 OK) + the four per-block scales.
- **v6 patched-kernel parity**: bit-identical to the unpatched twin on
  equivalent ternary bitplane data (the patched module's own gate).
- Liveness guards refuse zero-written timed windows (baseline, est).

## Rows (4090, exclusive ISO, quiet)

| shape | B | baseline ms | R1 ms (×) | R2 est ms (×) |
|---|---|---|---|---|
| attn_q | 8 | 0.587 | 0.606 (0.97×) | 0.662 (0.89×) |
| attn_q | 32 | 0.699 | 0.779 (0.90×) | 0.663 (1.05×) |
| attn_q | 128 | 1.618 | 1.426 (1.13×) | 0.646 (2.50×) |
| attn_output | 8 | 0.587 | 0.606 (0.97×) | 0.674 (0.87×) |
| attn_output | 32 | 0.699 | 0.779 (0.90×) | 0.664 (1.05×) |
| attn_output | 128 | 1.618 | 1.444 (1.12×) | 0.648 (2.51×) |
| attn_gate | 8 | 0.586 | 0.605 (0.97×) | 0.674 (0.87×) |
| attn_gate | 32 | 0.700 | 0.774 (0.90×) | 0.660 (1.06×) |
| attn_gate | 128 | 1.640 | 1.430 (1.15×) | 0.633 (2.59×) |
| ffn_gate | 8 | 0.392 | 0.120 (**3.27×**) | 0.358 (1.10×) |
| ffn_gate | 32 | 1.096 | 1.049 (1.04×) | 0.885 (1.24×) |
| ffn_gate | 128 | 4.067 | 2.481 (1.64×) | 0.834 (**4.88×**) |
| ffn_up | 8 | 0.669 | 0.671 (1.00×) | 0.952 (0.70×) |
| ffn_up | 32 | 1.081 | 1.049 (1.03×) | 0.855 (1.26×) |
| ffn_up | 128 | 3.587 | 2.480 (1.45×) | 0.837 (4.29×) |
| ffn_down | 8 | 0.675 | 0.680 (0.99×) | 0.912 (0.74×) |
| ffn_down | 32 | 1.093 | 1.049 (1.04×) | 0.881 (1.24×) |
| ffn_down | 128 | 3.404 | 2.491 (1.37×) | 0.818 (4.16×) |

Expander (PULI_T1 → i8 tile) alone: 1.235–4.059 ms/shape (B-independent).

Rollup (six shapes per B tokens):

| B | baseline | R1 | R2 est |
|---|---|---|---|
| 8 | 3.496 ms → 2288 t/s | 3.288 ms → 2433 t/s | 4.233 ms → 1890 t/s |
| 32 | 5.368 ms → 5961 t/s | 5.480 ms → 5840 t/s | 4.608 ms → 6944 t/s |
| 128 | 15.935 ms → 8033 t/s | 11.710 ms → 10931 t/s | 4.409 ms → **29033 t/s** |

## Verdict (the issue's revised stop rule: best speedup < 3× closes THAT route)

- **R1 ALIVE on CUDA** — best 3.27× (ffn_gate B=8) ≥ 3×; the attention shapes
  sit at 0.90–1.15× (their weights fit the 72 MB L2, so the baseline's
  weight-traffic advantage there is small and the decode-ALU replay cost
  dominates), the FFN shapes 0.99–3.27×.
- **R2 est ALIVE on CUDA** — best 4.88× (ffn_gate B=128) ≥ 3×; per the
  pre-registered rule "ceiling + expansion clearing 3× builds the real kernel",
  the R2-CUDA real kernel (PULI_T1 decode-in-stage over the v6tb mma body) is
  now BUILDABLE.
- **Hard bar (1375 T4 rule 3)**: CUDA pp2048 ≥ 4033 t/s. The best primitive
  rollup is 29033 t/s (R2 est, B=128) — ~7× above the bar; end-to-end pp2048 is
  bounded ABOVE by the primitive read, so the bar is not the blocker — the rest
  of the forward (attention, norms, act-quantize, the head) is unpriced here
  (a primitive ceiling, never an engine row).

## The parity arc (recorded — three defects found by the probe's own gates)

1. **quantize-B x-offset** (MSL): read `w·32` (`window&3`) instead of
   `window·32` — every block past the first quantized the row's first 128
   floats; found by the host-oracle bisect (`quantize_activations_q8_1` +
   `mirror_gemv_row`) before any timing row.
2. **quantize-B flat-window q/ssum index (CUDA)**: `(b·nblk + w)·8` — right for
   row 0, wrong b-stride vs the reader's `(b·nblk + blk)·32`; plus the
   `patch_v6` double closing brace (nvrtc "expected a declaration") — found by
   the first 4090 build.
3. **the `d` scratch buffer ×4** (CUDA): allocated `b·nblk` f32 while the
   writer/reader index `(b·nblk + blk)·4 + ww` — rows past b =
   buffer/(4·nblk) wrote/read out of bounds (B=128 garbage from exactly b=32,
   B=32 from b=8). Found by the mirror 3-way diagnosis instrument (baseline
   mirror-OK everywhere, R1 mirror-OK at b=0 only); one-word fix `b·nblk·4`.

The Metal arm's record: `.benchmarks/1395` (R1 CLOSED 1.71× / R2 ALIVE 3.98× —
Metal immune to defect 3: its `d[4]` lives inside the 288-B ActBlock).

## T0's full verdict (both arms)

- **CUDA: R1 ALIVE (3.27×), R2 est ALIVE (4.88×)** — both routes survive the
  3× rule on CUDA.
- **Metal: R1 CLOSED (1.71×), R2 ALIVE (3.98×)**.
- The lane does NOT hit the stop branch: on CUDA both routes continue (the
  real-kernel builds are the next acts); on Metal R1 dies and R2 continues.
- The 1375 T4 re-fire rule 3 consumes this record: the hard bars are NOT the
  blocker (primitive ceilings ~7× above them on both arms); the routes' real
  kernels and the rest of the forward are the remaining work.
