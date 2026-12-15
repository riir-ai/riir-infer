# Issue 1329 — Serving-router lane trigger (Prism distill: Research 058)
**Status:** GATED — awaiting 1327 stage 1 or an independently verified multi-instance consumer.
**Lease closed:** codex-1329@m3, 1797316675, expires 2026-12-17T06:37:55Z. Trigger review only (claim `38de0f0e`).

## Trigger review · 2026-12-15

- [x] Checked 1327 at `38de0f0e`. Stage 1 remains unchecked. Without measured slowdown and decode-only noise, the near-zero closure rule cannot be evaluated. Sent the paired closure instructions to the 1327 lease holder on amo (mail `01a2786c-eca3-7330-b259-61d1220b5dca`).
- [x] Checked alternate consumers in riir-infer `38de0f0e` and riir-ai `f24a9d20b`. `riir-infer-dist/src/multi.rs` multiplexes one stage link. `riir-infer-gpu/src/flashstates_tracegen.rs` generates replay traffic. The riir-ai `riir-engine/src/cwm_runtime/llm_endpoint.rs` client targets an external endpoint. None exposes a choice of serving instances with reusable per-instance KV.
- [ ] Apply the trigger below when evidence lands. Material interference alone still requires actual pools before implementation.

> **Source:** riir-infer `.research/058_Prism_Unified_PD_Routing.md` (arXiv:2612.14893, Prism). This issue carries the actionable halves of that distillation; the note is the record.

## Trigger (the ONLY path to opening this lane)

`.issues/1327` (DistServe phase-split topology cell) measures its first premise — single-host prefill/decode interference. Exactly one of two outcomes:

- **Interference premise near-zero → replication wins → no instance pools exist → routing has no consumer → CLOSE this issue** `premise never fired` (one line, same commit as 1327's close).
- **Topology cell lands with real prefiller/decoder pools** → this lane opens with the pre-registered gate below. If a DIFFERENT multi-instance serving consumer appears first (e.g. a serving posture that runs multiple `riir-infer` instances behind one ingress with shared prefix-able traffic), the same gate applies — file the consumer evidence here before any implementation.

⛔ Do NOT implement any router primitive before the trigger fires. No runnable proof path exists today (no instance pools on this stack); a plan filed now is noise per the ungoat discipline.

**GATED-INTERIM 2026-12-15 (zed-590266e3@amo, read-only trigger verification — no lane opened):** 1327's probe stage 1 EXECUTED and the interference premise **FIRES, material** (decode TPOT −86% / 7.2x under one concurrent pp32k prefill on Metal unified memory; band ±0.15%, threshold <5% — see the 1327 stage-1 row). Per this issue's trigger forks: NEITHER outcome fired — the close-on-near-zero fork is dead, and the open-on-real-pools fork still awaits the window-gated topology cell (arms a–d, exclusive amo⇄bmo window + the ai-1263 baseline). The lane stays GATED; the payoff model (1327 stage 2) is the next gate input, not this lane.

## What opens when the trigger fires (from Research 058, in priority order)

1. **SPR-shaped gateway router** (the core): per-instance EMA semantic centroid (α≈0.05) + sliding-window token-load (S≈1000), score `‖v−c‖² + η·load/μ`, argmin dispatch; semantic vector from a shared lightweight prefill pass (mean-pool → PCA → 32-d, PCA fit offline). Replaces any per-prefix routing-index state; the per-instance cache stays with the engine (our `katgpt-kv` radix prefix cache is that per-instance state). The η dial is the affinity/load tradeoff (measured 2.13→1.02 skew from η=0→1 at a visible cache-hit cost).
2. **LDR-shaped decode placement**: length/demand estimate → KV demand `B̂ = p + ô` → capacity filter over heterogeneous pools → min predicted remaining workload. Modelless floor FIRST: prompt-stat length buckets (S3-class histograms); a trained head (2-layer MLP on last-token hidden states, log-space regression `log(1+o)`, supervision = **max observed length across models/configs**, 15K-prompt-class dataset, ~GPU-hours on the 4090) may file ONLY against the pre-registered gate AND only if it beats the modelless floor (the riir-train Plan 476 / Research 019 convention).
3. **A-SRLF aging scheduler** (portable half — may be adopted independently by ANY queue with starvation exposure, including non-serving ones like refine's fix/misses queues IF starvation is ever observed there): rank `r = max(0, ô−g) − β·w` (tunable starvation bound `(ô−g)/β`), protection threshold γ (non-evictable past γ of prediction), preemption cap K.

## Pre-registered gate (before any promotion; `--release`, bench_preflight PROVENANCE quoted)

Trace-replay through a simulated multi-instance gateway on a recorded workload with skewed prefix popularity (ToolBench-class; ShareGPT alone is too prefix-sparse):

- **G1** correctness: dispatch decisions deterministic under fixed seeds; state updates (EMA, windows) reproducible; bit-identical replay ×2.
- **G2** the Prism bars, translated: routing STATE stays O(M·d′ + Π) constant as requests scale (vs a per-prefix-index control that grows); decision latency ≤ 50 µs/req; **reuse arm (the polarity law's test, not an assumption): token-level KV-reuse rate under SPR vs round-robin AND prefix-hash controls — stickiness must buy reuse, not merely balance load; if SPR's hit rate trails prefix-hash by > 2 pp, the semantic-affinity premise fails on the workload and the arm records it**; load skew ≤ 1.25 at the tuned η.
- **G3** no-regression: end-to-end P99 proxy (queueing simulation) ≤ the round-robin and prefix-hash-sticky controls at low load; ≥ 2× better at the saturation point of the worst control.
- **G4** alloc-free steady-state dispatch path (counting allocator, the house convention).
- **Sensitivity arms**: η ∈ {0, 0.01, 0.1, 1} (skew vs hit-rate tradeoff curve); β ∈ {5, 50, 100} (tail vs mean); γ ∈ {0.5, 0.7, 0.9}; the trained-LPH arm additionally reports MAE/Acc-100 vs the modelless bucket floor.

Demote-on-fail: any G-bar miss closes the arm and records the negative in this issue; the lane closes if no arm passes G3.

## The polarity check (before ANY in-stack adoption of the SPR score)

Per Research 058 §2.3: stickiness pays only where stickiness creates reuse. riir-reflex Bench 176 measured the same score shape NEGATIVE in decision serving (no cache to colocate). Any application of an SPR-shaped score outside the serving gateway (adapter routing in riir-router's LoRA soup is the plausible in-stack candidate — loaded adapter state IS the reusable artifact) must first answer: *what does repeated same-kind routing create that is reusable?* No reusable artifact → do not file; churn is signal.

## Provenance

- Distilled 2026-12-13 from arXiv:2612.14893; internal sweep + web prior-art per Research 058 §6 (EMA-routing-centroid / load-window-router / length-predictor / capacity-filter / aging-scheduler / multi-instance-gateway all grep-zero this session; placement landscape's concurrent SOTA = Calibrate-then-Route arXiv:2609.16206 + DolphinRouting arXiv:2610.40292, both missing from Prism's own related work — cite when the lane cites Prism).
- Verdict: Claude reviewer session `68161bfb-2527-4744-b59d-c4a9c2a72cd6`, **AGREE round 1** — tier confirmed, novelty confirmed against the cousins in code, polarity law confirmed against riir-reflex Bench 176. Conditions (all discharged in the landing commit): rebase + re-gate + commit only the four named files + push with hash cited; the reviewer's non-blocking reuse-arm suggestion adopted into G2 above.
