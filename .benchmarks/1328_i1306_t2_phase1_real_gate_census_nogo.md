# 1328 — i1306 T2 Phase-1: the real-gate census (the merlin log-gauge go/no-go) — **NO-GO, the gauge arm demotes**

**Posture:** riir-infer `develop` + this lane's commit (the `i1306_census` feature + the `i1306_gate_census` bin + the two `state_readback` helpers), release build, amo (M5 Ultra, Metal/CubeCL `production` kernel selection), Bonsai-2.5-27B PQ2_0 (folded, the league model), window 513 tokens (bos + chat_probe tokens[0..512], greedy argmax), all 48 GDN layers × 48 v-heads × 513 steps captured (1,181,952 gate samples; 2,304 (layer, head) pairs). Run 2026-12-12T02:2xZ, amo, load < 7/30, shared posture DISCLOSED — this is a values census, not a latency bar (the i1304 envelope-number precedent); the league LATENCY cells it would have booked next stay quiet-exclusive per the standing law. Pre-registration: `.issues/1306` (recorded `07ecb2f9` BEFORE the run, incl. the dated G1-band amendment).

## Instrument validity (the registered falsifiers — all PASS)

- **G1 capture** (registered band max|Δ| ≤ 1e-3·max(1,‖S‖∞), relL2 ≤ 1e-4): **4,608/4,608 sampled transitions replay clean, 0 fails**. The sampled reads were then widened to whole-token traces during the bug-hunt — **18,432/18,432 clean** at `--tokens 8 --trace-steps`. One instrument defect found and fixed en route (the falsifier initially stepped the WHOLE layer state with one head's inputs — the per-head block slice was missing; the per-row δ autopsy localizing it is in the git history of this file's neighborhood).
- **G3 determinism:** the census walk twice — per-token logits FNV chains + final-state digests **byte-identical** (`e68437413c4cc853`).
- **G3 range-vs-funnel:** the staged-range walk vs the 1-box `forward_token` funnel — logits chain **equal**, final-state digest **equal** (the Plan-623 range composition bit-exactness holds at this posture).

## The measurements (D3-scoped: THIS model, THIS posture, THIS window)

| axis | value |
|---|---|
| decay deficit 1−g, all 1.18M samples | p50 **1.24e-2**, p90 5.38e-1, p99 9.84e-1, max 1.0 |
| samples in the deep-freeze band | **21.4% below 2⁻¹¹**, 16.5% below 2⁻¹² |
| naive-half relL2 vs f64, 2,304 pairs | p50 **9.66e-4**, p99 6.03e-3, max 1.28e-2 |
| affected pairs (relL2 ≥ 1e-2) | **3 / 2,304 = 0.13%** (L12 h39 1.14e-2, L21 h5 1.28e-2, L42 h44 1.17e-2) |
| gauge gain on the affected pairs | **2.2–2.8×** (needs ≥ 10×) |
| gauge regimes | slow 951,425 · pow2 147,339 · absorb 83,188 · **pow2_inexact 156,633** · max\|tilde\| 66.1 · no NaN rows |

## The verdict: **NO-GO** (pre-registered bars, fired honestly)

The registered GO needed ≥ 5% of pairs at naive relL2 ≥ 1e-2 AND ≥ 10× gauge gain on half of them; NO-GO = < 1% affected. Measured: **0.13% affected → NO-GO**, and even on the 3 affected pairs the gauge gains only 2–3×.

**The mechanism (why the freeze regime is NOT live in the freeze band):** the deficit census answers T1's keying question directly — a material share of SAMPLES (21.4%) do sit at deficit < 2⁻¹¹, but the naive relL2 stays at parity class (p50 9.7e-4) because **live delta traffic refreshes the frozen rows**: the T1 "saturated" synthetic arm's parity mechanism dominates on real traffic. The rare big errors (the 3 affected pairs) ride absorb-heavy gate sequences where the GAUGE is at its own worst (T1's bimodal warning — confirmed on real data: the gauge wins only 2–3× there, and pays 156,633 inexact halvings + a 66× |tilde| amplification headroom globally).

**Consequence (per T1's own demote rule, restated in the pre-registration):** the merlin gauge arm **demotes on this record** — no Metal/cudarc gauge kernel, no m5ultra league cell (T2 G2/G3/G4 unreachable-by-premise). The flat `RIIR_GDN_STATE_HALF` lane's missing accumulated error bar remains a noted hardening gap (the lane still carries no per-store bar; any future lossy-state promotion owes the Issue-750-T3 lossy law its own census). The census machinery (bin + readback helpers) stays landed as the family's standing instrument — the first real-checkpoint per-head gate/decay/K/V capture harness; a re-open needs a NEW pre-registered line in `.issues/1306` (a different lossy form, a longer/prompt-mix window, or a checkpoint class with materially different gate geometry — never a τ/bar retune).

Receipts: full report `.benchmarks/i1306_t2_phase1_census_report.md` (this run's copy); instrument `crates/riir-infer-gpu/src/bin/i1306_gate_census.rs`; feature row `i1306_census` in `crates/riir-infer-gpu/Cargo.toml` (P30, same commit); readback helpers `crates/riir-infer-gpu/src/state_readback.rs`.
