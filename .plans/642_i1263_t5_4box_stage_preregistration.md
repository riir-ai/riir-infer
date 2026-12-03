# Plan 642 — Issue 1263 T5: the stages=4 pre-registered row (the Plan-623 prod posture's bar, committed before any 4-box cell)

**Status:** PREREGISTRATION COMMITTED 2026-12-03 (zed-e21fd62e@amo, lease on riir-infer `.issues/1263` exp 2026-12-05T11:20Z). No 4-stage cell has run; this plan commits the predicted bands + kill criterion so the future cell reads against a pre-written bar. The cell itself is DEPENDENCY-GATED (§5) — never scheduled here.

## §0 The model (generalized from plan 652 §4) + the S=2 calibration

Plan 652 §4's structural model at stages=2 was `T ≈ S·(1 + 1/N) + wire` with `S = armed-1-box/2`. Generalized to `k` stages:

```
T_k ≈ (V/k)·(1 + (k−1)/N) + W_k        ratio_k = V / T_k
```

`V` = the armed single-host vehicle time (same window, same checkpoint), `N = L/512` (the landed wire width; no width ladder — plan-641 §4), `W_k` = total inter-stage wire wall.

**The S=2 calibration facts (the anchor the issue names):**
- pp16384: measured 2-box 14.455 s (Bench 1250) vs structural 14.47 s (same-window oracle 28.004 s) — the machinery delivered **≈1.00× of structural** at big N. The model is trusted at N ≥ 32.
- pp2048: measured 1688.38 tok/s = 1.52× vs structural 1.59× — the fill/drain bubble measured WORSE than the model at N=4; the model is optimistic at small N (band widened accordingly).
- pp32768: the pre-fix 2-box cell (42.571 s) rode the since-fixed sparse double-dispatch poison (Benches 1286–1287); dense-equivalent ≈ 22–23 s ≈ structural + residual — consistent, but **unmeasured post-fix**; the T4 re-run (plan-641, gated on Issue 1266) is the clean calibration point (§4's re-anchor rule).
- V anchors used below = Bench 1288's post-fix same-window vehicle on Bonsai-2-27B (1.862 / 17.680 / 40.817 s). The scored cell re-anchors on **riir-ai Issue 1263's Bonsai-2.5 re-bout baseline** — predecessor rows do not transfer (the 1263 rule); the BAND SHAPE carries, the numbers re-derive (§4).

## §1 Committed bands (topology A: 4 stages over the amo⇄bmo pair, 2 stages per box)

Layer map: 4 × 16 layers (64 layers, 4 attention layers per stage — even split; the T1 stage-timing balance check carries: a measured stage imbalance > 15% voids the even-split premise and the band re-derives from the measured max-stage time, pre-declared). Wire: w512 stays; ONE TB5 hop (stage 2 → 3) + two loopback hops — `W_4 ≈ W_2` class, not 3×W_2 (the extra hops are loopback; disclosed ≈ noise at ≥16k).

| length | N | structural T_4 | structural ratio | expected band (eff. window) | committed floor |
|---|---:|---:|---:|---|---:|
| pp2048 | 4 | 0.865 s | 2.15× | 1.7×–2.15× (bubble class measured −5% at S=2; wider at S=4) | — (gates nothing, §2.2) |
| pp16384 | 32 | 4.864 s | 3.63× | 3.3×–3.65× (eff. 0.91–1.0, from the S=2 pp16k calibration) | **≥ 3.2×** |
| pp32768 (DECIDING) | 64 | 10.733 s | 3.80× | 3.0×–3.8× (eff. 0.79–1.0 — the Issue-1266 two-process class is DISCLOSED as the pp32k derate: 2 stages per box ⇒ ~6.6 GB/box full-width scratch + KV, vs the measured-residual posture's ~8.6 GB on one box; the residual should shrink, not grow, but it is unmeasured at 4 stages) | **≥ 2.8×** |

**Topology B (the prod projection, committed for Plan 623): 4 stages over 4 hosts (1 stage/box, 3 TB5-class hops).** `W = 3·W_2` ≈ 0.09–0.15 s: pp16k 3.59× (−1.2% vs topology A), pp32k 3.77× (−0.9%). The wire term stays negligible at the deciding length — the prod posture's band ≈ topology A's band at ≥16k; pp2048's −17% class gates nothing. This row is the FP8 posture's MODEL anchor only: the FP8 migration re-derives on its own re-bout (never quoted across quant classes).

## §2 The kill criterion + cell semantics (plan-652 §5 carried verbatim, adapted to k=4)

1. **pp32768 is the deciding cell.** Bar = `max(Bonsai-2.5 re-bout armed vehicle, the same-window dist 1-box harness)` (the §5(i) max rule — the fastest armed 1-box we have; a slow-side harness miss never lowers the bar, a fast-side miss raises it). **DEMOTE the multi-stage posture** (the lane closes at the best measured stage count; this plan becomes the closed-negative recipe) **if the 4-stage pp32k ratio < 1.084 × that bar.** The kill line NEVER moves post-hoc.
2. **pp2048 gates nothing** (carried): any result in [1.0×, 1.7×] reads EXPECTED (the (k−1)/N = 0.75 bubble at N=4); pp16k/pp32k carry the decision.
3. **In-between reading (1.084× ≤ ratio < committed floor at pp32k):** the cell PASSES the kill bar AND refutes the structural model — the miss is recorded honestly; PROMOTION still requires the full GOAT G2–G4 (this plan pre-registers G1 only; a pass in this band is a GO-candidate verdict, never an auto-promotion).
4. **G1 correctness — digit-exact, carried:** (a) the 4-stage stream MUST be bit-identical to the same-width 1-box armed stream at every length (the plan-623 T3.4 exact-f32 wire law; same comparator, unchanged); (b) argmax pins equal the 1-box armed pins at the same width; (c) KL (`issue1146_relaxed_kl`) at pp32k, 4-stage vs 1-box, max ≤ 1e-4 — extra check, never a substitute; (d) the full-width block posture is LOSSY-across-widths at ~1.9e-5 (plan-641 §7 pin) — the §7-class KL/retention treatment covers it, disclosed.
5. **Engagement proof ×4** (the Issue-1124 T1.5 law): the armed-stack log lines + per-stage attention-launch counters on ALL FOUR stage logs; any stage failing to engage VOIDS the cell (refusal, never a number).
6. **Box state both rigs in every row:** `agent-mail rig run --exclusive --est <dur>` on BOTH amo and bmo; `scripts/bench_preflight.sh` PROVENANCE on the measuring box; GPU exclusivity attested per Bench 649; foreground-chunked cells (the plan-623 law); the v3 wire-health probe + whole-cell retries (Bench 1250's three-firings lesson); one sha-verified binary both boxes, re-verified at every preflight; ABAB per length, 3 passes, medians.
7. **T1(f) LISTEN gate, extended for the 2+2 topology:** amo hosts a stage-2 listener on **127.0.0.1 ONLY**. The HARD gate reads: NO non-loopback LISTEN socket on amo during any cell (the lsof sampler extends its grep to flag non-127.0.0.1/::1 binds); the loopback binds are the expected posture. **A loopback-probe cell runs FIRST** (cheap: one handshake stage 1→2 on amo loopback): if an unsigned loopback listener is refused (the Application-Firewall class reaching loopback), the cell REFUSES and the topology re-derives in a recorded amendment — never a silent re-topology, never a signature wait.

## §3 The calibration re-anchor rule (pre-declared, never post-hoc)

The §1 bands commit NOW from the S=2 pre-fix/partial calibration. **Before any 4-stage cell runs**, plan-641 T4's measured S=2 rows (Bonsai-2.5, post-1266-fix) re-anchor the efficiency factor: `eff_L = measured_2_ratio_L / structural_2_ratio_L` at pp16384 and pp32768, clamped to [0.7, 1.05]. The expected band re-derives as `structural_k × eff_L` (topology-A wire terms unchanged); the **committed floors and the kill line do not move**. If T4 has not landed, the 4-stage cell does not run (§5) — the re-anchor is mechanical, not a judgment call.

## §4 What does NOT change (the refusal surface, carried from plan-641 §4)

The 1-box serving default (`prefill_chunk_max()` stays 4096; `RIIR_DIST_FULL_WIDTH` never arms a serving bin); protocol bytes / `MAX_BODY` / frame shapes / counters (G1's comparator unchanged is the proof); decode paths; the multi-stream refusal (the block posture stays single-stream, `run_head_multi` declines typed); the length-conditional w128/w512 wire default; f16-B + the armed stack inherit as-is (retention re-verified inside the re-bout, never assumed).

## §5 Dependencies (the cell is gated, in order)

1. **riir-ai Issue 1263's Bonsai-2.5 re-bout baseline** — V re-anchors; without it there is no bar (the predecessor checkpoint's rows do not transfer).
2. **riir-infer Issue 1266's T4** — the pp32k two-process residual must be understood (and ideally reduced) BEFORE the deciding cell: the 2+2 topology doubles the processes per box, so an unresolved memory mechanism would poison the deciding measurement with a known-unknown derate.
3. **plan-641 T4** — the 2-box ≥16k A/B lands first: it is the S=2 calibration row §3 re-anchors from, and the S=2 demote-or-confirm verdict gates whether a 4-stage cell is worth its exclusive windows at all.
4. **The stages=4 runner exists** — `dist_stage` today carries the 2-stage split; the 4-stage topology is Plan-623's T2 pipelined-prefill lane. This plan pre-registers the bar for that lane; implementation-time deviations from §2's topology are preregistration AMENDMENTS (recorded, verdict-laned for material changes), never silent.
5. **FP8 disclosure:** the owner posture is FP8 4-box; every band here commits for the PQ2_0/f16 class measurable on this fleet. The FP8 migration is its own lane with its own re-bout — nothing here transfers across quant classes.

## References

plan 652 (§4 the model, §5 kill bar + cell semantics, §6 cells, §7 posture gates, §8 closure) · Bench 1250 (the S=2 measured anchor + §8 recipe) · plan 641 (§3 arms, §4 refusals, §7 the measured width law; T3's re-cell history via Benches 1285–1288) · Benches 1286/1287/1288 (the sparse-poison fix + the post-fix same-window parity; Issue 1266 the pp32k residual) · riir-ai Issue 1263 (the Bonsai-2.5 re-bout posture; the no-transfer rule) · plan 623 (the prod multi-host lane + wire laws) · Bench 649 (GPU exclusivity) · Issue 1124 T1.5 (engagement-proof-first) · the env-switch law (promote-only opt-ins).
