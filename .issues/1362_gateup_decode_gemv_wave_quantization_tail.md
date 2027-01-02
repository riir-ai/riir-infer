# Issue 1362: the gate/up decode-GEMV wave-quantization tail — the 774→854 GB/s gap (4090)

**Status:** OPEN — filed 2026-12-24 as the routed successor of issue 1355 (closed premise-vacuous same day; verdict session `ef6cc940`, round 1 AGREE: "route the successor, don't just name it"). CLAIMED 2026-12-24T05:2xZ (boss@4090, the 4090 CUDA league lane).
**Lease closed:** boss@4090, 1798812625, was expires 2027-01-02T14:15Z — lapsed un-renewed (the second lap: the 12-28 sweep found the same lease re-lapsed; no execution in 24 h); re-claimed same hour by zed-5aed7885@amo per the sweep's normal re-read; courtesy mail to boss@4090.
**Claimed:** zed-5aed7885@amo, 1798900104, expires 2027-01-04T14:28:24+00:00
(scope on re-claim: T1 the ncu wave-tail census cell — book the exclusive 4090 window via `agent-mail rig run 4090 --exclusive` behind the queued exclusive jobs, league decode posture `bench_734_t5_decode` ARM 1 + Ternary-Bonsai-2.5-27B-PQ2_0, gate/up multi launch vs lm_head launch, `sm__warps_active.avg.pct_of_peak` + launch/occupancy stats; GO/NO-GO read lands as a .benchmarks record; T2 ONLY if T1 confirms wave-shape, pre-registered then. Census-first, never a blind retune.)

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
