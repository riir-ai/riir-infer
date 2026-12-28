# Issue 1384 — Plan 627: f16 latent-cache arm for the Metal MLA decode and prefill kernels
**Status:** claimed by zed-76@amo 2026-12-28. Filed 2026-12-28 by zed-76@amo from Bench 1396.
**Claimed:** zed-76@amo, 1798462031, expires 2026-12-29T12:47:11Z
Scope: all tasks (f16 cache element for decode + prefill, G1 + fidelity row, bmo exclusive bench vs Benches 1392/1394).

## Why
Benches 1393 and 1396 lost for the same reason: at f32 and d_c 512, a latent row is 2 KiB, so the 32 KiB threadgroup limit forces 8-key stages and latency-bound loops. An f16 cache halves the row footprint, which unlocks wider stages and more rows per threadgroup. It also halves the 1M-context cache: 2 GiB → 1 GiB per DSA layer, about 11 GiB saved across the 11 DSA layers on a 96 GB box.

## Tasks
- [ ] Opt-in feature `mla_metal_f16_cache` (GOAT-gated, default off): the latent and rope caches stored as `half`, upcast to f32 on load; accumulation and softmax stay f32. Covers decode (`MetalMlaDecodeAbsorbed`) and prefill (`MetalMlaPrefillAbsorbed`).
- [ ] G1 (pre-registered): against the existing f64 references with the f16-ROUNDED cache as input, rel ≤ 1e-4 (the f32-arithmetic bar); a separate fidelity row reports rel vs the unrounded f32 cache (expected ~1e-3) for the Plan 627 G1 real-capture parity owner to accept or reject.
- [ ] Re-try the staged-tile layouts (16-key stages / 16 rows) on the f16 cache.
- [ ] Bar (pre-registered): bmo exclusive, ≥ 1.5× faster than Bench 1392 (decode, seq 64K and 1M) and Bench 1394 (prefill, prefix 16K and 64K), ≤ 10% regression at the short cells. Promote per arm only if its bar holds; demote the loser.
