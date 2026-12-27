# i1370 T0 — the PULI_T1 CUDA-arm port record (amo, 2026-12-25)

Holder: zed-192db931@amo (lease epoch 1798174800, expires 2026-12-26T05:00:00Z)

## T0.1 — the fork reference (read at the pin; `.raw/puli-fork` HEAD = 80478e053)

`ggml/src/ggml-cuda/puli_t1.cuh` (651 lines) is the complete CUDA reference:

- **SoA repack (lossless, +0 B VRAM)** — upload converts AoS `block_puli_t1` to SoA
  planes, element index `bm = blk * M + row`:
  `c0..c5` 6*N*u32 (transposed 20-trit chunks, MSB-first, q_map = (b*256+242)/243),
  `tail` N*u16 (elements 120..127 as two 4-trit base-3 words, q_map'd),
  `gain` N*u16 (eight 2-bit LUT indices), `scale` N*u8 (u8 log-scale code).
  Repack gate: ne[2]==ne[3]==1, ne[0] % 128 == 0, contiguous, n even.
- **Trit math** — `puli_t1_decode20_swar`/`_magic`: 5 base-3 trits per byte unpacked
  into even/odd 16-bit lanes (8 u8 each); `puli_t1_decode8_tail_swar` unpacks the
  8-trit tail from a u16; `puli_t1_gain_i(g)` = byte `(0x4A382B1F >> (g<<3)) & 0xFF`
  (the {31,43,56,74} int LUT); scale plane value = `0.02f * exp2f((s-128)/24f)`.
- **Decode GEMV (n_tokens == 1)** — per-row walk over 128-weight blocks; each
  16-weight gain group goes through `__dp4a` against q8_1 activation words with a
  per-group activation-sum correction (`ssum16`):
  `acc += gain_i * (dot_i - ssum_i) * (bscale * sd8_g)` over 8 groups;
  `out[row] = acc * ref_f16[row]` (ref folded ONLY in the token-1 epilogue;
  split-K atomics when sk > 1 with dst zeroed first; sk/threads/tile/magic are launch parameters set in code,
  puli_t1.cuh:610-624, not env knobs: corrected 2026-12-28).
  Shape heuristic at the pin: K=6656 & M>=16384 -> t256/tile52/sk1;
  K=19968 & M>=4096 -> t128/tile40/sk4; K in {6656,4096} -> t128/tile16/sk4;
  else t128/tile32/sk1. Activations quantized to block_q8_1 (32-wide, f16 ds)
  BEFORE dst zeroing (dst may alias src1).
- **Prefill (batch > 1)** — lossless tile expansion PULI_T1 -> Q8_0 scratch
  (<= ~24 MiB L2-resident; exact: {31,43,56,74}*(x-1) fits i8), then the stock
  Q8_0 MMQ; ref rides as a separate multiply (never folded into prefill).
- **Upload/download** — ggml-cuda.cu:793/807 repack on H2D, unpack on D2H
  (GPU-resident SoA is the storage format); ggml-cuda.cu:1850 dispatches mul_mat
  when can_repack; convert.cu carries the plain dequant fallback. The fork also
  carries a graph-level mul+FWHT fusion pass (ggml_cuda_try_fuse_puli, fwht.cu)
  — OUT of scope for T1, documented follow-up only.

## T0.2 — our substrate (what the port rides)

- CPU reference: `src/quant/puli_t1.rs` (`BlockPuliT1`, trit/gain/log-scale helpers,
  `dequantize_row_puli_t1`) + `src/transformer/muse_glimmer.rs` `QuantMat::PuliT1`
  (dequant-fused dot), `puli_matvec_into` = `ref ⊙ (mat @ H@(d⊙x))`,
  `hadamard_in_place` (512×512), `PuliAux { d, ref_ }`.
- CUDA pattern: `crates/riir-infer-gpu/src/gemv_ternary_cuda_raw.rs` — CUDA source
  as `const &str`, `cudarc::nvrtc::compile_ptx_with_opts`, `ctx.load_module`,
  `stream.launch_builder(...)`; feature `ternary_gemv_cuda_raw`,
  `not(target_os = "macos")`. NOTE: that file has no `__dp4a` today (its 16-bit
  codes use `__byte_perm`); the fork's u8-trit path needs `__dp4a` — nvrtc does
  expose it (PTX dp4a), compile-verified in T1 before anything else.
- Metal pattern (second checkbox, later): `gemv_ternary_msl_field.rs` + `.metal`
  (runtime MSL string + CPU-side pack struct + posture gates).
- Existing pins to keep green: `tests/i1365_puli_t1_gates.rs` G1–G8.

## T1 decision (this lane)

SoA GEMV port on cudarc (fork reference shape, dp4a int path) first; the Q8_0
expansion path later rides the same SoA planes. The muse GPU seat wires the
`puli_matvec_into` contract; the shared `puli.hadamard` plane uploads once
(already f16 in-file).
