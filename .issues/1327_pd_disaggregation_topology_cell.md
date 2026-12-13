# Issue 1327: the PD-disaggregation (phase-split) topology cell for the 2-box rig

**Claimed:** zed-64ef8c6d@amo, 1797172364, expires 2026-12-15T14:32Z
**Status:** Open — filed 2026-12-13 from riir-infer `.research/057` (DistServe, arXiv:2401.09670, OSDI'24 distillation). Carries the two refine-side named-not-filed follow-ups: the oMLX prefill-accelerator A/B (refine `.distill/001_mining_queue_snapshot.md`, row 2026-11-04, "the OWNING LANE files any issue") and the FastAFD payoff-probe frame (row 2026-11-06, plan-623 lane-intel HIGH). Verdict round 1 REVISE addressed same session (motivation re-grounded, arm (d) added, G1/G3/G4 redefined). Unclaimed — probe stage 1 is standalone-claimable; the window-gated cell is consumer-gated (see Gate below).

## Why (the honest motivation)

**What this issue is NOT:** it is not a fix for the 2-box layer-split's pp32k demotion. That record (Bench 1250, `.benchmarks/1250_i1176_t4_2box_layer_split_ab.md`) decomposes otherwise: the 12-02 annotation (Issue 1265 close) falsified the frame-width attribution twice over — Bench 1285 showed full width does NOT move the ratio, and Benches 1286–1288 traced the penalty to the harness riding the promoted sparse default and dispatching tensor AND sparse attention at ≥16K (fixed `3ae4e46a` + `b8d9d30a`; post-fix 1-box harness 0.983×/0.967×/0.807× of the same-window vehicle). The wire was NEVER the bottleneck (0.17–0.24% share, Bench 1250 §3, W-P1 confirmed; ≈0.8% post-fix, issue 1266). The remaining pp32k residual is PER-STAGE COMPUTE OVERHEAD — issue 1266's open gate. Taking the phase-split's cross-wire to zero saves ~0.2–0.8% against that baseline: nothing.

**What it IS:** the paper's original premise, UNMEASURED on our fleet — **prefill–decode interference under concurrent streams** on colocated serving (DistServe §2.3: one prefill job in a decode batch slows both phases materially). The two topologies chase different goals and must not be conflated:

- **Layer-split** (incumbent, plan-641/1266 lane): make ONE long prompt faster by pipelining it across hosts. Single-stream latency.
- **Phase-split** (this issue): nothing for a single request's prefill wall; it pays only under MIXED load — one stream prefills while another decodes — by removing mutual interference and decoupling the phases' queues.
- **Replication** (the paper's §3.2 competitor, and the honest null topology for a 2-box fleet where the model fits each host): two hosts each serving whole requests — interference eliminated BY SCHEDULING with zero new machinery. **Any phase-split win must be measured against this, per box.** If the phase-split cannot beat two plain replicas per box, it adds nothing.

The GDN-hybrid handoff asymmetry bounds arm (c)'s cost (refine oMLX row: the cross-node handoff unit is the FIXED-SIZE GDN state, not a growing KV; both hosts hold the full PQ2_0 weights in unified memory). PD-disaggregation is production default elsewhere (vLLM/SGLang/Dynamo/TensorRT-LLM — Research 057 §4); this issue is the measured A/B on OUR fleet, bridge, and model, adoption intel not novelty.

## The cell

Mixed-workload topology A/B on the amo⇄bmo pair at the Bonsai-2.5 PQ2_0 posture. Workload: one stream PREFILLS (pp32k-class prompt) while another DECODES (ctx-2048-class continuation) — concurrent, with an arrival-rate driver. Arms:

- (a) **armed single-host colocated** — both streams on one host, batched (the incumbent league posture),
- (b) **2-box layer-split** — REFERENCE arm, re-run under the SAME mixed harness (never compared against Bench 1250's single-stream band: that band is prefill tok/s at one stream; this cell's metric is mixed-load goodput — different metric, different workload, not comparable). Note: arm (b) at pp32k carries issue 1266's open per-stage residual; the cell reports it as-is,
- (c) **2-box phase-split** — whole-model replicas, one-shot handoff (transport: the plan-623 UC wire; the handoff carries RAW state bytes verbatim per Issue-940),
- (c′) **oMLX-style prefill-accelerator** (secondary, only if (c)'s 2× weight-load or replica overhead is unacceptable): prefill-only layer-sharding with decode-stays-host — the oMLX #5065 design at our posture,
- (d) **two independent single-host replicas** — one stream per box, whole requests. **The primary comparison for G4.**

Metrics per arm: per-stream **TTFT**, per-stream **TPOT**, and **goodput** — the max request rate meeting BOTH a TTFT and a TPOT SLO at 90% attainment (DistServe's metric; first league-side use). SLO values pinned from existing serving-latency rows BEFORE the run (riir-ai Bench 1174's TTFT break-even row + the ctx-2048 decode rows, per workload class), never picked post-hoc.

**Timing definitions (so handoff cost cannot slip between bars):**
- **TTFT is emitted at the prefill host's first token** (the DistServe convention — the first token exists at the prefill instance; the handoff does not block it). Reported beside it: the handoff wall as its own line.
- **TPOT side reports the handoff wall per generated token** (the handoff lands between the first and second token; amortize + disclose).
- First token delivery to the caller is the prefill host's emission; the decode host's second token carries the handoff latency once.

## Harness base + the pieces to build

The base is Bench 908's multi-stream round-robin (`crates/riir-infer-dist/src/multi.rs`) — **a base TO EXTEND, not a ready harness**: its multiplexing is strict round-robin over ONE layer-split stage link, its admission seam is open, and it does NOT measure TTFT/TPOT. Named build tasks (each its own checkbox):

- [ ] **H1 — arrival-rate driver**: seeded arrival process (Poisson at R, seeded per run) over the mixed workload (one prefill stream + one decode stream, then N>2), so goodput is measured, not asserted.
- [ ] **H2 — per-stream TTFT/TPOT capture + SLO-attainment counting**: per-request TTFT/TPOT records at the timing definitions above + the 90%-attainment counter + the binary-search rate sweep. No TTFT/TPOT surface exists today (Bench 908 measures none).
- [ ] **H3 — the phase-split topology seam** (arm (c)): whole-model replica boot on both hosts + the one-shot handoff lane (GDN states + FA KV, RAW bytes, Issue-940 fold-order preserved) + the decode host's continuation entry.
- [ ] **H4 — the replication arm** (d): two whole-request replicas with stream-to-replica dispatch (trivial machinery; the honest null).

## Pre-registered bars + falsifiers

- **G1 bit-identity (the pin): phase-split stream output == single-host run of the SAME stream ALONE** — bit-identical tokens (the walk-pin discipline; the handoff transfers exact state/KV bytes and the receiving host replays the same accumulation order; a divergence is a handoff bug, not a perf result). **Arm (a)-batched vs solo is a SEPARATE REPORTED CHECK, never a G1 failure** — batching two streams into one host legitimately changes batch shape and kernel accumulation order; report any difference, blame nothing. Base instrument: issue 028's disaggregated handoff battery (issue CLOSED — record in AGENTS.md/HISTORY; re-run the `BONSAI_PQ2_0_GGUF` release arm as the G1 instrument base).
- **G2 TPOT parity**: phase-split decode stream TPOT within 2% of single-host decode-only, WITH the handoff wall per token disclosed beside (a passing G2 that hides a large handoff line is not a pass — the disclosure is part of the bar).
- **G3 TTFT**: phase-split TTFT (prefill-host emission) ≤ single-host colocated TTFT at the same mixed rate, and phase-split prefill wall within 5% of single-host prefill-only. Falsifier: prefill wall regression > 5% ⇒ demote.
- **G4 goodput per box — the decisive bar**: phase-split goodput/box > arm (d) replication goodput/box under the same mixed workload + arrival driver (STRICT — a tie goes to (d), which needs no new machinery). Falsifier: phase-split ≤ (d), tie included ⇒ the topology adds nothing over plain replication at this fleet scale ⇒ close DONE-NEGATIVE with the records (the M/D/1 queuing decoupling bought nothing measurable at 2 hosts / these rates).
- **Diagnostics, not gates**: per-request handoff bytes + handoff wall as a % of single-host prefill wall, disclosed at every ctx class tested (the bridge bandwidth measured and disclosed beside it — the oMLX row's "Thunderbolt or 5GbE is enough" claim gets its own measurement here); arm (b)'s mixed-harness row reported for the record.

## Probe first (two stages, cheapest first)

- [ ] **Probe stage 1 — the interference premise itself (standalone, any box with the model, zero cross-wire)**: measure prefill–decode interference on ONE host — the TPOT slowdown of a decode stream when one pp32k-class prefill joins it on Metal unified memory (the colocated arm (a) posture, one prefill + one decode). **The close threshold is PRE-REGISTERED before the run: "near zero" = TPOT slowdown < 5%, OR inside the decode-only TPOT's measured run-to-run noise band, whichever is LARGER** (the noise band measured from repeated decode-only runs in the same cell — never decided after seeing the interference data). **If the slowdown is under the threshold, this issue CLOSES as a no-op with that measurement** — the paper's premise does not bind at our posture/scale, and no 2-box topology is justified by it. Probe stage 1's figures carry a box-state PROVENANCE line (`scripts/bench_preflight.sh`) beside them — the Issue-021 latency-claim law.
- [ ] **Probe stage 2 — the payoff model (the FastAFD frame)**: only if stage 1 shows material interference — extend the structural model (Bench 1250 §4's wire model + issue 1266's split-invariant constant + the handoff term + a queuing term from the M/D/1 closed forms, Research 057 §1.3) and predict G2–G4 from single-host profiles alone. Book the exclusive window only if the probe predicts the bars can clear. A probe-refused prediction closes this issue cheaply with the model, no window burned.

## Gate (consumer)

Probe stage 1 is standalone-claimable on any box with the model (zero cross-wire, one exclusive-window-equivalent local run). The cell (arms a–d) rides the same binding constraint as issue 1263/plan-641-T4: the **exclusive amo⇄bmo window** + the **ai-1263 re-bout baseline** (riir-ai Issue 1263's Bonsai-2.5 transfer rule — earlier rows do not transfer, so scoreable rows run on Bonsai-2.5). Claim per the lease law when a window opens.

## Related

- `.research/057_DistServe_PD_Disaggregation_Goodput_Serving.md` — the distillation (Path 0 table, per-phase parallelism laws, M/D/1 closed forms, landscape, the corrected fleet-fit record).
- `.issues/1263_2box_record_full_width_dist_prefill_body.md` + `.issues/1266_dist_pp32k_two_process_residual.md` — the layer-split record (12-02 annotation: frame-width attribution falsified; wire never the bottleneck) + the open per-stage residual gate. This issue is the OTHER topology arm for a DIFFERENT goal (mixed-load interference), not a competitor to the full-width work.
- Bench 1250 / Bench 908 — the recorded band + the round-robin base (extended by H1–H4 above).
- refine `.distill/001` rows 2026-11-04 (oMLX) + 2026-11-06 (FastAFD) — the discharged follow-ups.
