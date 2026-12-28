# Issue 1382 — Plan 627: MLA Metal decode, all-heads-per-key-row (simdgroup-matrix) layout
**Status:** open, unclaimed. Filed 2026-12-28 by zed-76@amo from Bench 1392.
**Claimed:** zed-76@amo, 1798454307, expires 2026-12-29T10:38:27Z
Scope: all tasks (simdgroup-matrix all-heads decode kernel, G1, bmo bench vs the pre-registered bar).

## Why
Bench 1392's head-batched kernel (8 heads per threadgroup) is faster everywhere but missed Bench 1391's 4× bar at seq 64K (3.91×) and runs at only 72–127 GB/s unique. The latent cache is still read 16× per step, and scoring is scalar FMA per head.

## Tasks
- [ ] Score and accumulate all 64 heads against each latent tile with `simdgroup_matrix<float, 8, 8>` (Q_abs[64×512] × C_tileᵀ, then P[64×tile] × C_tile), so each latent row is read ≈ 2× per step. The f16 variant is a separate GOAT-gated arm only once the f32 one passes G1.
- [ ] G1: `plan627_mla_decode_metal_g1` passes unchanged (rel ≤ 1e-4), deterministic.
- [ ] Bar (pre-registered): bmo exclusive median ≥ 2× faster than Bench 1392 at seq 65,536 and 1,048,576, ≤ 10% regression at 4,096. Promote and demote the loser per the GOAT gate.
