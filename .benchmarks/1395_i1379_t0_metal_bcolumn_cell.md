# Bench 1395 — i1379 T0: the B-column batched-prefill pricing probe, Metal arm (the timing cell)

Issue: riir-infer `.issues/1379` (T0 feeds the 1375 T4 re-fire rule 3). Probe:
`examples/i1379_t0_bcolumn_probe.rs` @ `078aa54f`. Lane: riir-infer-1365@amo
(lease renewal 1, exp 2026-12-31T09:45Z).

## PROVENANCE

- **Box: bmo** (M5 Ultra, 96 GB, AC, quiet — `agent-mail rig status bmo`: cpu 4%,
  load 1.2/30, 0 jobs run/queued at booking; the Exclusive lane held the box for
  the whole run). Job `01a2bca1-262b-77b3-a7f6-283171cdda24`, exit 0, ~38 s wall.
- Worktree: riir-infer @ `078aa54f`, mirror katgpt-rs @ `41b72039d`;
  `CARGO_TARGET_DIR=/tmp/i1379-t0-target` (isolated).
- Posture: release, feature `ternary_gemv_metal` (implies `ternary_puli_host`).
- Timing: device ms, median of 24 reps after 3 warmups; the baseline is the
  SHIPPED `PuliT1GemmMetal::gemv_batch` (B singles in ONE batch, so launch
  batching is included and the delta is weight-traffic + decode-ALU
  amortization only).

## The two routes

- **R1** — the B-column decode kernel: per (row, chunk) thread pre-decodes all
  six words + tail into register tables once, then replays the exact shipped
  a-chain / fold sequence per activation row b. Activations b-major
  `q/ssum/d[(b·nblk + blk)]`; partials `((c·M + row)·B + b)`; B accumulators in
  registers (full unroll; MSL compiled clean at all three B).
- **R2** — the TWO-PART ESTIMATE (holder 2026-12-27): the dense-f16 matmul2d
  ceiling (`gemm_dense_f16_metal_tensor.metal` — the crate's shipped dense
  posture, A already f16, f32 activations, no staging) + the PULI_T1 → f16
  expander timed alone. `est = ceiling + expander`; an ESTIMATE, never a route
  measurement. The f16 weight rounding makes parity a cosine bar.

## Gates (all GREEN)

- **R1 parity**: every (b, row) output BIT-identical to the shipped single —
  18/18 rows across the six shapes × B ∈ {8, 32, 128} (same fold association by
  construction; no PARITY-FAIL flags in the run).
- **Expander parity**: the f16 tile's bits match the host mirror
  (`f32_to_f16_bits` of the same op chain) on the first 4 rows × every block of
  every shape — 6/6 shapes OK.
- **Dense ceiling sanity**: cos 1.0000 vs the baseline on every (b, row), top-1
  misses ≤ 2/128 per shape (the f16 weight rounding's cosine bar, as
  pre-registered — never a bit gate).
- A live liveness guard refuses a zero-written timed window (baseline + est).

## Rows (bmo, exclusive, quiet)

| shape | B | baseline ms | R1 ms (×) | R2 est ms (×) |
|---|---|---|---|---|
| attn_q | 8 | 0.497 | 0.304 (1.64×) | 1.420 (0.35×) |
| attn_q | 32 | 1.074 | 0.770 (1.39×) | 1.414 (0.76×) |
| attn_q | 128 | 3.699 | 2.243 (1.65×) | 1.258 (2.94×) |
| attn_output | 8 | 0.372 | 0.296 (1.25×) | 1.132 (0.33×) |
| attn_output | 32 | 1.061 | 0.767 (1.38×) | 1.130 (0.94×) |
| attn_output | 128 | 3.707 | 2.242 (1.65×) | 0.972 (3.81×) |
| attn_gate | 8 | 0.370 | 0.299 (1.24×) | 0.973 (0.38×) |
| attn_gate | 32 | 1.086 | 0.787 (1.38×) | 0.974 (1.11×) |
| attn_gate | 128 | 3.803 | 2.228 (1.71×) | 0.955 (3.98×) |
| ffn_gate | 8 | 0.562 | 0.637 (0.88×) | 2.683 (0.21×) |
| ffn_gate | 32 | 1.807 | 2.077 (0.87×) | 2.671 (0.68×) |
| ffn_gate | 128 | 6.665 | 6.492 (1.03×) | 2.699 (2.47×) |
| ffn_up | 8 | 0.642 | 0.658 (0.98×) | 2.783 (0.23×) |
| ffn_up | 32 | 1.841 | 2.087 (0.88×) | 2.770 (0.66×) |
| ffn_up | 128 | 6.667 | 6.486 (1.03×) | 2.772 (2.41×) |
| ffn_down | 8 | 0.643 | 0.658 (0.98×) | 3.540 (0.18×) |
| ffn_down | 32 | 1.899 | 2.249 (0.84×) | 3.542 (0.54×) |
| ffn_down | 128 | 6.979 | 6.566 (1.06×) | 3.329 (2.10×) |

Expander (PULI_T1 → f16 tile) alone: 0.321–1.039 ms/shape (B-independent).

Rollup (six shapes per B tokens):

| B | baseline | R1 | R2 est |
|---|---|---|---|
| 8 | 3.086 ms → 2592 t/s | 2.852 ms → 2805 t/s | 12.531 ms → 638 t/s |
| 32 | 8.769 ms → 3649 t/s | 8.738 ms → 3662 t/s | 12.501 ms → 2560 t/s |
| 128 | 31.521 ms → 4061 t/s | 26.257 ms → 4875 t/s | 11.985 ms → 10680 t/s |

## Verdict (the issue's revised stop rule: best speedup < 3× closes THAT route)

- **R1 CLOSED on Metal** — best 1.71× (attn_gate B=128); the FFN shapes sit at
  0.84–1.06× (the acc-register pressure the design notes predicted eats the
  weight-traffic win exactly where the shapes are biggest), the attention
  shapes reach only 1.65×.
- **R2 ALIVE on Metal** — best 3.98× (attn_gate B=128) ≥ 3×; per the pre-registered
  rule "ceiling + expansion clearing 3× builds the real kernel", the R2-Metal
  real kernel (PULI_T1 → f16 tile + dense matmul2d fused into a forward pass)
  is now BUILDABLE. The rollup best is 2.63× (B=128) — the per-shape best and
  the rollup disagree; the stop rule reads the route's best case, and the rollup
  number is what a whole-forward projection should carry.
- **Hard bar (1375 T4 rule 3)**: Metal pp2048 ≥ 1151.23 t/s. The best primitive
  rollup is 10680 t/s (R2 est, B=128) — the primitive read is ABOVE the bar
  with ~9× margin; end-to-end pp2048 is bounded ABOVE by the primitive read, so
  the bar itself is not the blocker — attention, norms, the head and the rest
  of the forward are unpriced here (a primitive ceiling, never an engine row).

## Notes of record

- The quantize-B x-offset defect the sanity bisect caught (the MSL read
  `w·32` = `window&3·32` instead of `window·32` — every block past the first
  quantized the row's first 128 floats) is FIXED in the landed probe; the fix
  was proven against the two host oracles (`quantize_activations_q8_1` +
  `PuliT1ActBlock::from_flat`, `mirror_gemv_row`) on a 2-row/3-block fixture
  before the re-run (bits everywhere).
- amo's earlier 1-rep contended sanity run (`--sanity`, 2026-12-28 ~12:0xZ)
  read the same verdict shape: R1 best 1.71×, R2 est best 2.92× — the quiet
  bmo row above is the record; the sanity row is disclosed, not pooled.
- The CUDA arm of T0 (the v6tb-SWAR→i8 ceiling + the i8 expander) is the other
  half of the probe; its record lands separately (the 4090 booking).
