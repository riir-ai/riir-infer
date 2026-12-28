# Research 57 — DistServe: Prefill/Decode Disaggregation for Goodput-Optimized Serving

> **Source:** Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, Hao Zhang — "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving", OSDI 2024, [arXiv:2401.09670](https://arxiv.org/abs/2401.09670) (v3, 2026-06-06 published v3 2024-06-06). Read in full from the arXiv HTML this session (paper source — no clone needed, no code repo read beyond the paper's own github.com/LLMServe/DistServe reference).
> **Date:** 2026-12-13
> **Status:** Active — note. **Measured 2026-12-28: the phase split LOSES to two plain replicas on amo + bmo (Bench 1387); Issue 1327 is closed DONE-NEGATIVE and its file removed.** Verdict round 1 REVISE addressed same session (motivation re-grounded on the live records; see Provenance).
> **Related Research (this repo):** 053 (PHOTON hierarchical KV serving — the KV-plane cousin), 055 (async attention), the multi-host/plan-623 lane rows in AGENTS.md
> **Cross-ref:** riir-refine `.distill/001_mining_queue_snapshot.md` (oMLX prefill-accelerator row 2026-11-04 + FastAFD row 2026-11-06 — both named-not-filed follow-ups now carried by `.issues/1327`); katgpt-rs `.research/193` (the disaggregation landscape row); riir-ai Benches 750/752/754 (single-host TTFT campaign)
> **Classification:** Public (riir-infer is the public substrate repo; the records cited here live in this repo's own issues/benchmarks/AGENTS or are repo-qualified pointers, per the lane's convention)

---

## TL;DR

DistServe (OSDI'24) is the founding system for **prefill/decode (PD) disaggregation**: run prefill and decode on SEPARATE GPU pools, each phase a whole-model replica with its own resource allocation and parallelism strategy, KV handed off once per request. The payoff is per-GPU **goodput** — the max request rate meeting BOTH the TTFT and TPOT SLOs at a target SLO-attainment (e.g. 90%) — up to 7.4× vs colocated serving, because colocation couples the two phases' latency requirements under concurrent load and forces over-provisioning.

**Distilled for this repo (modelless serving-algorithm class — zero training anywhere):** the phase-split topology is a candidate arm for the multi-host lane, but it chases a DIFFERENT goal than the layer-split we already measured — the layer-split pipelines ONE long prompt across hosts; the phase-split does nothing for a single request's prefill wall and pays only under MIXED concurrent load (prefill of one stream while another decodes). That interference premise is UNMEASURED on our fleet, and the honest competitor is not the layer-split at all — it is plain **replication** (the paper's own §3.2 point: when the model fits one device, replication competes; ours does). Filing: `.issues/1327` — the topology cell with a probe-first gate whose FIRST measurement is the single-host interference premise itself; a near-zero result closes the issue cheaply.

---

## 1. Paper Core Findings

1. **Prefill–decode interference** (§2.3): adding ONE prefill job to a decode batch slows both phases materially (Fig 2); chunked-prefill-with-piggyback (SARATHI/MII) mitigates but never eliminates it, AND chunked prefill re-reads prior chunks' KV — a split into N chunks loads O(N²) chunk-KV vs O(N) unchunked (§2.3).
2. **Resource + parallelism coupling** (§2.3): colocation forces ONE parallelism plan to satisfy whichever of TTFT/TPOT is more demanding — the paper's core resource-waste claim.
3. **Per-phase parallelism preference laws** (§3): prefill is compute-bound → intra-op (TP) wins at LOW arrival rates (execution-time term), inter-op (PP) wins at HIGH rates (queuing-delay term) — proven with the M/D/1 closed forms:
   - `Avg_TTFT = D + R·D²/(2(1−R·D))` (single device, Eq 1)
   - inter-op 2-way: `D + R·D²/(4(2−R·D))` (Eq 2)
   - intra-op with speedup K: `D/K + R·D²/(2K(K−R·D))` (Eq 3)
   - Decode is bandwidth-bound → batching is everything; intra-op reduces TPOT with diminishing returns, inter-op scales throughput ~linearly; when the decode batch approaches compute-bound, decode "resembles prefill".
4. **Replication is the null competitor** (§3.2): when the model fits one GPU's memory, replication scales rate capacity linearly and reduces queuing delay by splitting R across N replicas — for BOTH phases. Any disaggregation must beat this per-GPU, not just beat colocation. (Our fleet qualifies: each m-series host holds the full 27B ternary.)
5. **The planner** (§4): enumerate (TP, PP) per phase → simulate SLO attainment (analytic latency model, App A: `T_Prefill = C₁·(4th²+2thm) + C₂·3h·t₂/b + C₃`, `T_Decoding = C₄·(4h²+2hm) + C₅·3ht`, coefficients profiled) → binary-search max rate meeting the attainment target → replicate to traffic rate. Simulator error < 2% vs the real system (Tab 2). Complexity O(N·M²), runs in minutes, offline.
6. **Bandwidth-aware placement** (§4.2, low node-affinity): KV transfer only between corresponding pipeline stages → colocate prefill/decode SEGMENTS of the same stage within a node (instance segments) so the handoff rides NVLink. Even for OPT-175B the KV transmission is < 0.1% of total latency on their 25Gbps-cross-node testbed (§6.3) — consistent with OUR measured wire shares (§3 below).
7. **Pull-based KV transfer** (§4.3): decode instances PULL KV from prefill instances as needed, using prefill GPU memory as the queuing buffer — burstiness cannot overload decode memory, and prefill keeps admitting new jobs.
8. **Chunk-balance scheduling** (§4.3): batch prefill to total-sequence-length ≈ L_m (the GPU-saturation prompt length, profiled once) to kill pipeline bubbles under non-uniform prompts.
9. **Model-family sensitivity** (§6.1): the paper deliberately benchmarks OPT (MHA) to maximize handoff pressure — GQA/MQA families have much smaller KV and disaggregate even cheaper.

## 2. Distillation — Path 0 inventory (all rows serving-algorithm class; no training-loop component exists, so no riir-train involvement and no three-track panel)

| # | Paper component | Analog ships here? | Extraction | Disposition |
|---|---|---|---|---|
| 1 | PD phase-split topology (whole-model replicas per phase + one-shot handoff) | **No** — the multi-host lane is layer-split pipeline (`dist_stage` head/tail `LayerRange`, `multi.rs`; both phases flow through every stage). The layer-split's pp32k demotion decomposed into a FIXED harness bug + an OPEN per-stage compute residual (§3) — the phase-split addresses NEITHER; its target is the unmeasured interference premise | Yes — a runtime topology arm for MIXED concurrent load | **`.issues/1327`** (the cell, probe-first) |
| 2 | Goodput + SLO-attainment metric (rate meeting TTFT+TPOT at 90% attainment) | **No** — the league measures per-shape tok/s ratios; TTFT/TPOT never meet as a joint constraint | Yes — an eval axis computable from existing per-phase benches | folded into `.issues/1327`'s bars (first league use of the metric; SLOs pinned from existing rows before the run) |
| 3 | Per-phase parallelism preference laws + M/D/1 closed forms (Eq 1–3) | **No** — no arrival-rate-aware TTFT model anywhere | Yes — modelless closed forms; consumable later by a dist-lane admission/pace planner | recorded here (§1.3); no consumer yet — no plan |
| 4 | Analytic latency simulator + offline planner (Alg 1/2) | **Partial** — Bench 1250 §4 carries a structural model and issue 1266 the split-invariant-constant gate; topology choice today is hand-pinned | Yes — the FastAFD payoff-probe frame (refine row 2026-11-06: "profile colocated once, predict disaggregated payoff within 3%") is the same class and is the cheap gate BEFORE booking the exclusive window | folded into `.issues/1327` (probe stage 2, AFTER the interference probe) |
| 5 | Pull-based KV transfer | **No** — our transport is BLAKE3-MAC'd PUSH over UC SEND/RECV (plan 623 wire laws) | Yes — a transport alternative for burst absorption | recorded; no issue (no burst-consumption consumer) |
| 6 | Chunked-prefill O(N²) KV-reload cost | **Corroborated as a COST MODEL, not a measured win** — plan 641's full-width body is the one-pass fix the paper's cost model supports, but Bench 1285 measured that full width does NOT move the harness-vs-vehicle ratio (the residual decomposed into the Issue-1265 harness bug + the Issue-1266 per-stage compute overhead) | n/a (cost-model support for plan 641's design premise) | cited in §3 below, with the caveat |
| 7 | L_m batch-balance scheduling (bubble killing) | **Partial** — the GPU-backend `prefill_chunk` default already uses a WIRE_WIDE_MIN threshold heuristic | Yes | recorded; rides the same planner as row 4 |
| 8 | Replanning-on-drift, preemption, fault tolerance | **No** | n/a | deliberately NOT adopted (disclosed in §6) |

**Latent/raw note:** the handoff crosses the sync boundary as RAW state bytes — GDN recurrent states committed as-is and FA-layer KV verbatim (the Issue-940 fold-order law binds: the receiving host must replay the same accumulation order; the handoff carries the state, never a re-derivation).

## 3. Fleet fit — what our records actually say, and why the phase-split is filed the way it is

**The layer-split's pp32k demotion is NOT a wire story, and NOT a story the phase-split fixes.** The live records (re-read this session, including the 12-02 annotation):

1. **Bench 1250** (`.benchmarks/1250_i1176_t4_2box_layer_split_ab.md`) demoted the 2-box layer-split at pp32k (769.73 < 838.05×1.084). Its 12-02 annotation (Issue 1265 close) falsifies its OWN frame-width attribution twice over: Bench 1285 — full width doesn't move the ratio; Benches 1286–1288 — the penalty was the harness riding the promoted sparse default and dispatching tensor AND sparse attention at ≥16K, fixed `3ae4e46a` + `b8d9d30a` (post-fix 1-box harness 0.983×/0.967×/0.807× of the same-window vehicle).
2. **The wire was never the bottleneck**: 0.17–0.24% share at any length (Bench 1250 §3, W-P1 confirmed); post-fix ≈ 0.8% (issue 1266 T2, wire 0.38 s).
3. **The remaining pp32k residual is PER-STAGE COMPUTE OVERHEAD** — split compute 45.9–47.6 s vs the same-window 2.5 vehicle 38.85–40.85 s, each half-process ~15–19% slower per-layer; issue 1266 T3 is the open gate before plan-641 T4's 2-box A/B.

**Therefore the honest motivation for the phase-split arm is the paper's ORIGINAL premise, unmeasured on our fleet**: prefill–decode interference under CONCURRENT streams on colocated serving. The two topologies chase different goals and must be said plainly:

- **Layer-split** = make ONE long prompt faster by pipelining it across hosts (single-stream latency; the plan-641/1266 lane).
- **Phase-split** = nothing for a single request's prefill wall; it pays only under MIXED load (one stream prefills while another decodes) by removing mutual interference and decoupling the phases' queues.
- **Replication** (the paper's §3.2 competitor, and our natural null topology): two hosts each serving whole requests — interference eliminated BY SCHEDULING with zero new machinery. Any phase-split win must be measured against THIS, per box.

The GDN-hybrid handoff asymmetry stands (refine oMLX row, 2026-11-04: "our league model's cross-node handoff unit is the FIXED-SIZE GDN state … not a growing KV") and bounds the phase-split's handoff cost; both hosts hold the full PQ2_0 weights comfortably. The oMLX prefill-accelerator (#5065) remains the OTHER topology arm (prefill-only layer-sharding, decode-stays-host) — `.issues/1327` carries it as arm (c′).

## 4. Landscape (paper §8 + production 2026; §4 sweep)

- **Concurrent OSDI'24-era systems** (the paper's own related work): Splitwise (ISCA'24, phase splitting), TetriInfer, DéjàVu (KV-cache streaming). The idea is NOT novel to us — it is the paper; this note claims adoption intel only.
- **Production, 18 months later** (web-swept this session): disaggregated inference is now default-or-shipped in every major engine — vLLM (disaggregated prefill, incl. AMD MORI-IO single-node PD on MI300X), SGLang (NIXL + Mooncake transfer backends), NVIDIA Dynamo (prefill/decode worker roles), llm-d (PD well-lit path), TensorRT-LLM, LMDeploy; the DistServe authors' own retro ("Disaggregated Inference: 18 Months Later") documents the productionization arc. Reading: our lane is not early — it is catching up to the default posture, and the 2-box LAYER-split record above is the sibling topology's measured state, not a verdict on PD.
- **Workspace prior intel**: katgpt-rs Research 193's landscape table already rows the KV-cache-centric disaggregated class (arXiv:2512.18194 CXL; USENIX FAST'25 KVCache-centric) — as KV-sharding context, never routed to this lane; refine walk rows LoopDuet (phase-dependent loop budgets — the phase-BUDGET axis), PDScope (prefill-decode seesaw + phase-specific routing), FuTransformer (phase-split precision: FP8 prefill / INT4 decode). None filed an issue on the serving-topology axis. This note + issue are the first route.

## 5. Fusion map — per-family rows (the two-sided artifact requirement)

| Family | Grep actually run | Verdict |
|---|---|---|
| **riir-refine** | `goodput\|disaggregat\|prefill-decod\|phase.split\|PD.disagg` over `riir-refine/**/*.md` → mining-queue intel rows (oMLX prefill-accelerator 2026-11-04, FastAFD 2026-11-06, LoopDuet/PDScope walk rows) + unrelated loop-structure "phase-split" kernel rules | **Corroboration + handoff** — refine owns no serving topology; its two named-not-filed follow-ups are carried by `.issues/1327`. One route, three intel rows discharged. |
| **riir-rethink** | `goodput\|disaggregat\|prefill-decod\|TTFT.*SLO\|TPOT` over `riir-rethink/**/*.{md,rs}` → **0 hits** | **Not-transferable** — ESC/encoder serving is single-pass decision latency with its own budget planes; no autoregressive prefill/decode loop exists to disaggregate. |
| **riir-instinct** | same grep → **0 hits** | **Not-transferable** — lane seating/`EscalateSpec` grammar; no serving topology surface. |
| **riir-reflex** | same grep → **1 hit**: Research 001's "state/action disaggregation cache" — an unrelated cache-arena naming (VectorArena), not serving disaggregation | **Not-transferable** — modelless decision serving; no prefill/decode phases. |
| **riir-ai (game runtime)** | `goodput\|TTFT\|TPOT\|prefill-decod\|PD.disagg` over `riir-ai/**/*.md` → serving-latency rows only (Benches 750/752/753/754 prefix-cache campaign, 1174 pipelined-resident TTFT break-even, 760 baselines) — all SINGLE-host levers | **Not-transferable as a topology**; the single-host TTFT campaign rows are the incumbent side of `.issues/1327`'s A/B (prefix-cache + pipelined-resident levers compose with, not replace, phase-split). |
| **katgpt-rs (engine)** | the workspace TTFT sweep → PFlash speculative prefill (Plan 044), MUX-Latent (Plan 238, default-on), StillKV, CachePrune, Dynamo prefix-stability (Research 013/Plan 029) | **Complementary prefill-side levers** — work REDUCTION (compress/skip prefill tokens), a different mechanism from interference REMOVAL (topology). They compose: a compressed prompt shrinks the phase-split handoff too. No overlap. |

## 6. What we deliberately do NOT adopt

- **Replanning-on-drift / workload profiling** — no long-running serving consumer with shifting patterns exists; recorded in Path 0 row 8.
- **Preemption + fault tolerance** — the paper's own future work; our rig law (exclusive windows, single lease) makes fault propagation between phase replicas a non-issue at 2 hosts.
- **The full O(N·M²) planner** — the fleet is 2–4 hosts; direct enumeration + the structural model suffice (the FastAFD probe frame is the cheap version).
- **Alg 2's stage-segment colocation constraint** — that IS the layer-split topology we already measured; its record (the 12-02 falsified frame-width attribution + the open issue-1266 per-stage residual) is context for what 2-box machinery costs, not a recipe to re-run.

## 7. Verdict + routing

**Gain.** The mechanisms are modelless serving algorithms with a motivated, constructible consumer arm (the 2-box mixed-load cell), but no novelty claim is made or needed (production default elsewhere; the GDN-handoff insight is already recorded in the refine oMLX row). The disposition survives the round-1 verdict's central correction: the phase-split is NOT a fix for the layer-split's recorded demotion — it targets the unmeasured interference premise, against replication as the honest competitor, and closes cheaply if the probe shows the premise absent on Metal unified memory. Files:

- **This note** — the durable distillation (Path 0 table, closed forms, landscape, fleet fit, fusion map).
- **`.issues/1327_pd_disaggregation_topology_cell.md`** — the actionable unit: probe-first (interference measurement, then the payoff model), the mixed-load topology cell with pre-registered bars and falsifiers (G4 = phase-split goodput/box vs replication goodput/box), execution consumer-gated on the exclusive amo⇄bmo window + ai-1263 baseline.

**MOAT gate (§1.6):** riir-infer = public substrate moat — "serving topology lane" rows under the multi-host/plan-623 family fit squarely; no decision-serving (reflex/rethink) or game-runtime (riir-ai) surface is implicated. Fusion-priority ladder: priority #3 (inference-perf league). No katgpt-rs primitive consumed or forked (nothing to goat-audit — this is topology + measurement, not a new primitive).

## Provenance

- Paper read in full from `arxiv.org/html/2401.09670v3` this session (2026-12-13); the r.jina.ai proxy was rate-blocked on arxiv, the direct fetch was not. No clone (paper source; no code read).
- Internal-first sweep: `2401.09670` + title verbatim over every workspace `.research/` → **zero prior distillation**; the wider TTFT/goodput/disaggregation sweep (60+ hits read across katgpt-rs/riir-ai/riir-refine/riir-reflex/rethink/instinct) is classified in §5 — no cousin kills the disposition.
- `dual_allocation_gate` at allocation: **0 twin / 0 independent / 0 counter**; `.research/.highwater` 56 → 57, `.issues/.highwater` 1326 → 1327 in the same commits.
- Live-state checks this session: issue 1263 OPEN (T2/T3/T4 unclaimed, gated per plan 642 §5); issue 1266 OPEN (T1 not-delivered/T2 done, per-stage residual gate); Bench 1250's 12-02 annotation READ (the frame-width attribution falsified; wire 0.17–0.24%); Bench 908 READ (round-robin over one stage link, admission seam open, no TTFT/TPOT measurement); issue 028 CLOSED (record in AGENTS/HISTORY); issue 1326 claimed by the i1305 holder (exp 2026-12-15) — untouched here.
- **Verdict round 1 (Claude reviewer, session `fea51e92`, REVISE) addressed same session**: motivation re-grounded on the live records (the stale "frame-width economics" line from issue 1263's opening paragraph replaced by the 12-02 annotation + issue 1266 state); arm (d) replication added as G4's comparison; G1 re-pinned to same-stream-alone identity; G3 TTFT timing defined (prefill-host emission, DistServe convention) + handoff wall per token on the TPOT side; probe split into interference-first then payoff-model; citation fixes (Bench 1250 path is THIS repo's `.benchmarks/`; Bench 908 = "base to extend" with the missing pieces as named tasks; issue 028 cited at its record location).
