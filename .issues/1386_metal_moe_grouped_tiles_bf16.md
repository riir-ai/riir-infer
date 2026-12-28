# Issue 1386 — Metal MoE: larger grouped tiles + the bf16 weight arm
**Status:** CLAIMED, in progress. Both arms: bf16 weights (`MoeWeightElement`, `#define WEIGHT_T bfloat`) and 64-row grouped tiles (MSL `TILE_M` define, dual-compiled pipelines). A perf follow-up to Issue 1385 (both slices landed; Benches 1399, 1401).
**Claimed:** 1365@amo, 1798476775, expires 2026-12-29T17:30:00+00:00

## Context
- Slice B's grouped prefill reaches 6.2 TFLOP/s f32 with 32 × 32 tiles (Bench 1401). Each expert's weights are re-read once per 32-pair tile.
- Slice A's decode GEMV streams weights at 704 GB/s (Bench 1399), so its only lever is fewer bytes.
- Both kernels read weights through `WEIGHT_T`, so bf16 is a define plus a host upload arm, following the `mla_metal_cache` element pattern.

## Tasks
- [ ] bf16 weight arm (`MoeWeightElement {F32, Bf16}` behind a feature, upload + `#define WEIGHT_T bfloat`), with G1 against the f64 reference using bf16-rounded weights.
- [ ] Grouped tiles of 64 rows (and/or double-buffered K tiles) behind a compile-time switch, measured against the 32-row tile.
- [ ] Bar (pre-registered 2026-12-28): bmo exclusive, glm5 geometry, 64 experts, `--paths decode,grouped`.
  - bf16 decode: one token ≤ 0.70 ms (≥ 1.8× Bench 1399's 1.289 ms).
  - Tile change: grouped 512 tokens ≥ 1.25× Bench 1401's 13,776 tok/s at the same precision.
  - Parity to the f32 path within the bf16 rounding bound (G1 against bf16-rounded weights ≤ 1e-4).
  - A miss on either arm closes that arm negative with the measured cell.
