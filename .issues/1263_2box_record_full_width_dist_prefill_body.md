# Issue 1263: the 2-box layer-split record — the full-width dist prefill body (feeder to Plan 623's 4-box prod posture)

**Status:** Open — filed 2026-12-01 from the owner directive: prod targets the FP8 4-box multi-host posture (the Plan 623 lane, named in riir-infer plan 627 line 29), so the 2-box layer split is the measurable record step toward it — a FEEDER to Plan 623's T2 pipelined-prefill stages, not a separate effort. Bench 1250 (`.benchmarks/1250_i1176_t4_2box_layer_split_ab.md`) DEMOTED at the preregistered pp32k bar (2-box 769.73 < 838.05 × 1.084) with the §4 structural model CONFIRMED on the wire (2.03×/1.94× over own-harness 1-box, inside the committed 1.9–2.0× band) and pp16k passing its bar at 1.154× vehicle — the DEMOTE is frame-width economics, not split failure. The lane closed at armed single-host per riir-ai plan 652 §5(i); this issue re-opens it along Bench 1250 §8's recorded recipe.
**Claimed:** amo-idle-i1263@amo, 1796128281, expires 2026-12-03T12:31:21Z
**Routing:** the scored re-run also rides riir-ai Issue 1263's Bonsai-2.5 re-bout posture (Bench 1250 scored the predecessor checkpoint, and under riir-ai Issue 1263's transfer rule earlier rows do not transfer, so the 2-box re-run scores on Bonsai-2.5).
**Repos:** [infer] [ai]

## The structural finding (Bench 1250 §5(viii))

The vehicle's bar comes from `fwd.prefill()` — a single-call FULL-width body (M=32768 GEMM); the dist path structurally runs the chunked body capped at M=4096 (`RIIR_PREFILL_CHUNK_MAX`, `ternary_deltanet_gpu_forward.rs:10805`; the tail's 671 MB frame fill refuses). Chunk boundaries are cheap (w512 ≈ w4096: 80.6 vs 82.6 s at pp32k) — frame WIDTH is the whole penalty. The wire was never the bottleneck (0.17–0.24% share, §3, W-P1 confirmed).

**⛔ Roads NOT taken, on purpose (Bench 1250's record):** raising `RIIR_PREFILL_CHUNK_MAX` is NOT the recipe — the frame cap is the kernel's own economics, not a knob. The recipe is a full-width BODY behind bounded-frame wire transport.

## The re-open recipe (Bench 1250 §8's named path, as tasks)

- [ ] **T1 — claim + design note**: bounded-frame wire transport + a `prefill()`-class body behind it (raise/bypass the M=4096 cap safely). The memory budget is the tail's 671 MB frame-fill refusal at 32k — design against it on 96 GB boxes; carry the §3 wire economics forward (they hold at every length).
- [ ] **T2 — the dist full-width body lands in Plan 623's lane** (the T2 pipelined-prefill family — this issue is its feeder record): 1-box parity first; the body must ALSO lift the 1-box dist harness to vehicle GEMM class (the §5(viii) harness-parity finding).
- [ ] **T3 — 1-box harness-parity re-cell**: the gate that FAILED at 0.60×/0.45× of vehicle (pp16k/pp32k) must reach ~1.0× of vehicle class BEFORE any 2-box arm counts — a 2-box cell over a chunk-capped body measures the cap again, not the split.
- [ ] **T4 — the 2-box ≥16k A/B re-run, on Bonsai-2.5**: pre-registered bars per riir-ai plan 652's discipline (commit predictions + kill criterion BEFORE the cell); the predecessor pp16k 1.154× bar-pass predicts the win but the band re-derives on 2.5 — predecessor rows do not transfer (riir-ai Issue 1263's rule).
- [ ] **T5 — the 4-box pre-registered row**: from the §4 pipelining model at stages=4 (the measured 2-box derate as the anchor), commit the expected 4-box band + kill criterion in a plan-652-class preregistration BEFORE any 4-box cell runs — the Plan-623 prod posture's bar waits ready. Scoring topology per Bench 1250: amo head ⇄ bmo tail class, `agent-mail rig run --exclusive --est <dur>` on BOTH boxes, `scripts/bench_preflight.sh` PROVENANCE beside every figure, the T1(f) LISTEN-probe HARD gate and the unsigned-`dist_stage` refusals stay (riir-ai plan 652 §7).
