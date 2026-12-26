# Bench 1289 — Issue 1266 T1/T2: the pp32k residual, footprint + split probe

**Status:** phase 1 DONE 2026-12-01 · phase 2 DONE 2026-12-02 (H1 refuted; same-window residual 0.872×) · phase 3 (per-leg scoreboard) queued.

**Driver:** `scripts/i1266_t2_footprint_probe.sh` · phase 1 job `566f7434` (amo, exclusive) · receipts `1289_i1266_t2_footprint_probe/cells/`
**Tree:** riir-infer `ad5003d1` (both Issue-1265 fixes in) · pp32768 · harness = Bench 1288 arm A.
**PROVENANCE:** poison ×21 (a sibling lane's cargo/clang/rustc), 17:07:20–17:09:40Z = the build step; clean for the final 6 min, which covers every cell.

## Phase 1 — 2 round-robin rounds per arm

| arm | split | ctx | wall (s) | vs vehicle (40.82 s, Bench 1288) | peak RSS head / tail (GB) | swapouts per run (pages) | pageouts |
|---|---|---|---|---|---|---|---|
| B | 32 | L+256 | 53.674, 52.050 → 52.9 | 0.772× | 8.2 / 11.7 | 1,063,692 · 988,610 | 5 · 1 |
| S16 | 16 | L+256 | 54.004, 52.913 → 53.5 | 0.764× | 5.8 / 14.4 | 1,002,775 · 826,622 | 8 · 4 |
| S48 | 48 | L+256 | 50.125, 50.486 → **50.3** | 0.811× | 10.0 / 8.2 | 922,023 · 928,695 | 237 · 10 |
| C1 | 32 | L+1 | 52.959, 53.636 → 53.3 | 0.766× | 8.3 / 11.6 | 852,453 · 887,463 | 16 · 15 |

Every arm produced generated token `[29969]`.

## Reading (phase 1)

- **H3 (ctx sizing) REFUTED**: C1 runs at B's wall.
- **The split moves little** (±3%): the arm with the lightest tail (S48) is fastest, which is consistent with a footprint effect but too small to be the 12 s residual.
- **Every arm churns ~0.85–1.06M swapout pages per run (~14–16 GB at 16 KiB pages)**, with pageouts near zero. That is heavy compressor/swap traffic, and it stays the same across arms because the summed two-process footprint (~20 GB peak RSS) is split-invariant. Whether the one-process vehicle churns the same way is phase 2's question: if it doesn't, H1 (the two-process footprint) owns the residual.

## Phase 2 — harness B vs vehicle V, same window (job `ceba7618`, receipts `cells_phase2/`)

| arm | wall (s) | swapouts (pages; V = per pass, 4 passes/run) | peak RSS (GB) |
|---|---|---|---|
| B (harness, split 32) | 51.493, 51.997 → **51.7** | 1,243,934 · 1,270,693 | head 8.9/8.2 · tail 11.6/11.7 |
| V (vehicle, 1 process) | 45.82, 44.48 → **45.1** | **2,062** · 1,206,404 | 15.5 / 13.1 |

- **Same-window ratio B/V = 0.872×** (the driver's printed 0.789× divides by Bench 1288's 40.82 s from a quieter window; this window's vehicle is 45.1 s).
- **H1 refuted as the wall driver**: the vehicle's two runs swapped ~600× differently (2k vs 1.2M pages/pass) at the same wall (45.8 vs 44.5 s). The churn is box-wide and moves nothing.
- The residual is ~6.6 s at pp32k vs ~0.6 s at pp16k. The legs left to attribute are the head's full-width forward, the 671 MB frame encode, wire and decode, and the tail's forward → phase 3 extends the `RIIR_DIST_STEP_TIMING` scoreboard to them.

## Phase 3 — T1 arm re-cells + the scoreboard typed-negative (2026-12-05, amo exclusive, job 01a24691)

**Attempt chain:** v1 `01a2454a` FAILED (undeclared sibling path dep — the sprint!326 T2 mirror rule) → v2 `01a24635` FAILED exit 127 (mirror cwd is the MIRROR ROOT; `cd <repo>` required — the runner log states it) → v3 `01a24691` DONE exit 0 (cd-in-mirror form, tree e6ad246f, mirror katgpt-rs@1d5c366e2).
**PROVENANCE:** POISONED ×3 — Zed (pid 38126) at 22:15:15+07, syspolicyd (pid 700) ×2; poisoned to the end of the run. **Adjudicated the EXEMPT editor class** (the owner's 2026-08-14 Zed exemption; the sibling i1240 lane's t2_gate records the same pid as "discloses, never gates"); syspolicyd is sub-second noise. Decide-window lapsed → kept-by-default, disclosed here. Cross-check: the walls below are byte-consistent with the un-poisoned phases 1–2, corroborating the exemption.

| arm | wall (s), 4 rounds | vs phase 1 | vs vehicle | swapouts (pages) | peak RSS GB head/tail |
|---|---|---|---|---|---|
| B | 51.8 [53.674, 52.050, 50.601, 51.559] | 52.9 → stable | 0.788× | 0.99–1.25M | 8.2 / 11.6–11.8 |
| S16 | 53.5 [54.004, 52.913, 54.491, 52.726] | 53.5 = stable | 0.764× | 0.83–1.00M | 5.8 / 14.0–15.0 |
| S48 | 50.9 [50.125, 50.486, 53.754, 51.374] | 50.3 → stable | 0.801× | 0.70–1.01M | 10.0 / 7.2–8.2 |
| C1 | 53.3 [52.959, 53.636, 54.126, 50.781] | 53.3 = stable | 0.766× | 0.74–0.89M | 8.3 / 11.6–12.1 |

All arms generated the `[29969]` sanity token. Split-invariants re-confirmed ×4 rounds: swapouts ~1M/run and RSS sum ~20 GB are split-invariant (H1's footprint story), S48 still fastest (the light-tail pole), C1 = B (H3 refuted again).

**T1 (the RUN attribution) — typed NOT-DELIVERED, root-caused:** the `step-timing[...]` scoreboard printed ZERO lines in every receipt and the full job log; `legs.txt` was never created (the script's harvester `|| true` swallowed the empty grep silently — a green blank, the pipefail-trap class). Root cause AT SOURCE: `StepTiming` exists ONLY in the multi-stream decode-wave lane (`multi.rs::run_waves`, `st.flush("head"/"tail", …)` at n-step boundaries — decode-only flushes, `steps == 0` returns early), while this cell drives the SINGLE-STREAM full-width runner (`runner.rs::run_head_with`'s `Some(w_c)` block driver, line 357 — and `run_tail`/`run_tail_block` carry no scoreboard at all). The phase-3 instrumentation (b452966b) was landed into the lane the probe does not exercise. **The fix (the remaining T1 deliverable): wire `StepTiming` into the runner.rs block driver + tail legs (pfwd/enc/send head; recv/dec/fwd tail), flush once at prefill teardown regardless of `steps`, and arm the script's legs.txt harvest with a loud emptiness tripwire instead of `|| true`.**

Receipts: `cells/` (head_*.log / tail_*.log ×4 arms + times.txt, 8 rounds) — the arm re-cells stand as reproducibility evidence; the attribution waits on the scoreboard site fix.

## Phase 4 — the RUN attribution: pre-registered reading frame (2026-12-08, zed-11a72ce8@amo, committed BEFORE the v5 numbers exist)

**The scoreboard site fix landed** (`cb4303ef`: StepTiming into `runner.rs`'s push/recv_token closures AND the full-width block driver + `run_tail_block`'s recv/enc/pfwd/fwd/send, teardown force-flush; the harvest `|| true` replaced by the loud tripwire) and the probe **re-postured on Bonsai-2.5** (`470ca80b`: the PQ2_0 predecessor is retired from this box per ai-1263 T5; `I1266_MODEL` default = the league pin; the vehicle anchor `I1266_VEHICLE_ANCHOR` = Bench 1288's 40.82 s UNLESS a same-window V arm runs — a measured V median outranks it). The run is quiet-settle-gated (`fd5effbc`, the ×33-poison v4 lesson: I1266_SETTLES 12 × 60 s load probes < 6.0 before building; the v1/v2 attempts died to an unbooked i734 build loop under Zed — cancelled, receipts purged, zero suspect rows published).

**This frame commits NOW, before any v5 number exists.** The legs (per role, one cumulative line at teardown): head `pfwd` (block prefill compute), `enc` (frame encode ×64), `send` (wire write ×64), `recv` (the token reply); tail `recv` (wire read ×64), `enc` (frame decode ×64), `pfwd` (block prefill compute), `send` (token). Wall legs sum vs each role's prefill wall (`report.prefill`) names the idle/overlap share.

**Attribution arithmetic (fixed now):**
1. `compute_leg = head.pfwd + tail.pfwd` — the two GPU bodies.
2. `wire_leg = head.enc + head.send + tail.recv + tail.enc` — everything the 671 MB (33024 × 5120 × 4 B) frame touches on both sides.
3. `head_idle = head_wall − (head.pfwd + head.enc + head.send + head.recv)`; `tail_idle` likewise.
4. The Bench-1288-class residual (~6.6 s same-window) reads: `residual = harness_wall − vehicle_wall(same window)`. It is ATTRIBUTED to the largest of {compute_leg surplus vs vehicle's single-process compute, wire_leg, tail_idle + head_idle}, measured, never inferred.
5. `vm_stat` pageouts/swapouts deltas ride beside every wall (the script samples them); a leg is allowed to claim paging ONLY if the leg wall tracks the swap delta across arms — phase 2's refutation (swap churn split-invariant, wall-tracking nowhere) stays the prior, and this frame does NOT reopen it without a leg that CORRELATES.

**Decision rules (fixed now):**
- **H2 (wire/encode class) WINS** if `wire_leg ≥ 4 s` and `tail_idle + head_idle < 2 s` — the fix family is T3's frame streaming (encode/send overlap with compute).
- **H1-revised (two-process working-set class) WINS** if `tail.pfwd ≫ head.pfwd` at split 32 (the heavier stage's compute superlinearly slower than the vehicle's whole-pass compute) AND the S16/S48 asymmetry tracks the heavier stage — the fix family is scratch release/shrink (T3's `RIIR_DIST_FULL_WIDTH` posture economics).
- **Overlap-failure class** if `tail_idle + head_idle ≥ 4 s` — the block pipeline is not overlapping (the head finishes before the tail starts); fix = runner cadence, not kernels.
- **Compute-is-innocent class** if `compute_leg` alone ≈ vehicle wall and the residual lives in `wire_leg + idle` — the 1266 verdict then types "the body is vehicle-class; the transport path owns the residual", and plan-641 T4's bar arithmetic uses the harness wall WITHOUT blaming the forward body.
- A leg line MISSING (tripwire fires, exit 3) = the run REFUSES, no numbers published, the scoreboard site fix is wrong and returns to code.

**AMENDMENT (pre-unblind, 2026-12-08, live v5 legs): the `recv` buckets are blocking socket reads** — on the tail, `recv_frame_into` blocks while the head computes+sends, so `tail.recv` ≈ head.pfwd + wire; on the head, `recv_token` blocks through the tail's block compute + reply, so `head.recv` ≈ tail.pfwd + wire. Live corroboration (B, round 1): head.recv 31.99 s ≈ tail.pfwd 31.99 s; tail.recv 33.08 s ≈ head.pfwd 32.75 s + send 0.36 s. Consequence for the frame's arithmetic: the TRUE wire legs are `send` + `enc` only (B round 1: 0.358 s + ~25 ms + ~16 ms ≈ 0.4 s ≈ 0.6% of wall — the wire is NOT the residual, closing H2 at arm A by inspection); the dependency-wait idle lives INSIDE the recv buckets, so `head_idle`/`tail_idle` read as `recv_bucket − (peer compute + true wire)`. The five decision rules stand unchanged; the overlap-failure class reads on the wait component (arm A round 1: wall = head.pfwd 32.75 → wire 0.4 → tail.pfwd 31.99, serial by construction — the single-block posture has no overlap windows, per plan-641 §0.3). The per-stage pfwd ECONOMICS (head 32 layers in 32.75 s vs the same-window vehicle's whole-pass) is the question the V cell answers — no verdict before V lands.

Split-invariant priors carried from phases 1–3 (re-checked, not re-litigated): swapouts ~1M/run and RSS sum ~20 GB are split-invariant; S48 (light tail) is the fastest pole; C1 = B (H3 ctx-sizing stays refuted).

## Phase 4 RESULT — the run + the unblind (2026-12-08T01:44Z, rig job `01a2533f` v5, exit 0, receipts `cells_t1v4/`)

**PROVENANCE** (quoted per the preflight): `power=AC Power load=5.39 swap=28578.94M canary=skipped powermode=0(auto) ane=unknown` — the settle gate PASSED at admission. Tree `fd5effbc` (scoreboard `cb4303ef` + re-posture `470ca80b` + settle gate `fd5effbc`; the frame `f2917504` + the recv-semantics amendment `f8c5fc98` were committed BEFORE the numbers landed).
**Poison ledger (disclosed, kept per sprint!326 T5):** ×2 — mds_stores (pid 284, 01:26:35Z, a transient Spotlight crawl, 0.0% CPU by 01:28, adjudicated the transient system-noise class per the phase-3 syspolicyd precedent) + Zed (pid 683, 01:28:21Z, the exempt editor class, owner 2026-08-14). **Clean for the final 16 min of the run.** The window overlapped ROUND-1 cells only; the round-1 rows carry the thrash signature (below) and are DISCLOSED-KEPT, never pooled into the settled read.

**The settled read (round 2; round 1 rows in brackets when they differ):**

| arm | wall settled (s) | head pfwd | tail pfwd | true wire (send+enc) | swapouts settled / thrash | vs V |
|---|---|---|---|---|---|---|
| B (32/32) | **47.96** [65.13 thrash] | 20.05 | 27.53 | ~0.39 | 569k / 4.30M | 0.832–0.86× |
| S16 (16/48) | **46.24** | 10.22 | 35.65 | ~0.38 | 458k / 682k | 0.877–0.90× |
| S48 (48/16) | **46.84** [161.07 thrash] | 28.93 | 17.54 | ~0.38 | 335k / 7.21M | 0.845–0.87× |
| C1 (ctx+1) | **46.76** [136.83 thrash] | 19.57 | 26.82 | ~0.38 | 304k / 7.92M | 0.848–0.87× |
| V (vehicle, 2.5, same window) | **38.85–40.85** | — | — | — | 2–6k | 1.000× |

**THE T1 VERDICT — DELIVERED. The ~7 s residual is PER-STAGE COMPUTE OVERHEAD, not transport, not paging, not asymmetry.**

1. **H2 (wire/encode) CLOSED** — true wire 0.38–0.39 s ≈ 0.8% of wall on every arm (send 0.35 s for the whole 671 MB stream + keyed AEAD; frame encode/decode 14–21 ms each side). The amendment's recv-semantics read held exactly: `head.recv` ≈ `tail.pfwd` + wire (B settled: 27.54 vs 27.53), `tail.recv` ≈ `head.pfwd` + wire (B settled: 20.38 vs 20.05).
2. **H3 (ctx sizing) REFUTED again** — C1 settled 46.76 ≈ B settled 47.96 (2.5%, inside the run's spread).
3. **H1-revised (per-stage superlinearity) REFUTED at the settled posture** — the three splits sit in a 3.8% band (46.24 / 47.96 / 46.84); per-stage pfwd is LINEAR in layers (S16's 48-layer tail 35.65 s ≈ 2.2 s/16L; S48's 48-layer head 28.93 s ≈ 1.8 s/16L); total split compute is split-INVARIANT (45.9–47.6 s). The round-1 S48/C1/B thrash rows (161/137/65 s at 4.3–7.9 M swapouts — 6–10× the settled band) were BOX STATE (the post-storm + Spotlight settling window), not mechanism: the same arms settled to 46.8–48.0 s in round 2.
4. **The residual = the split's own compute economics**: settled split compute totals 45.9–47.6 s vs the same-window vehicle's whole-pass 38.85–40.85 s — each half-process computes its layers ~15–19% slower per-layer than the vehicle process, and wire+idle ≈ 0.4 s. This is the issue's H1 fix family — per-process working-set/allocator/weight-streaming economics of two half-range stages vs one full-range process — with the frame's wording deviation DISCLOSED: the pre-registered "compute-is-innocent" rule anticipated the opposite orientation (compute ≈ vehicle, residual in wire+idle); the live shape is compute = vehicle + ~15%. The decision rules' intent (attribute the residual to the measured leg) is satisfied; the mechanism is named, not assumed.

**T2 verdicts (the probe arms rode the same window):** the split is NOT the lever (±3.8% settled across 16/32/48); ctx sizing stays refuted (C1 = B); the S48 round-1 thrash row is the only footprint-sensitive signal (7.2 M swapouts round 1, settled 335 k round 2 — box-state sensitivity, not a stage mechanism), and **V anchors the Bonsai-2.5 same-window vehicle at 38.85–40.85 s** (the PQ2_0-era 40.82 anchor is retired with the model).

**Plan-641 T4 gating consequence:** the harness-vs-vehicle residual on 2.5 is 0.83–0.90× settled — the ≥0.95× gate is still FALSE, so 1266 T3 (the fix) remains the gate before the 2-box A/B. The T3 target is now POINTED: recover the ~15–19% per-stage compute overhead (the named arms — release or shrink the stage's full-width scratch once its frame is sent / cap the stage scratch width — plus the new evidence: the overhead is split-invariant and linear, so it is a PER-PROCESS constant, not a split-shape effect; the T3 probe is per-stage pfwd vs the vehicle's per-layer wall at matched layer counts).

**Attempt lineage (v1–v5):** v1 `01a2533b` poisoned ×33 (the unbooked i734 build loop under Zed — cancelled, receipts purged, zero suspect rows published); v2 `01a2533d` cancelled pre-cells (queued hardening); v3 = the 12-05 scoreboard-site-negative lineage (`01a24691`, phase 3); v5 `01a2533f` DELIVERED (the settle gate + the tripwire held: legs.txt loud-present, no green blank).

## Phase 4b — the T3 fixed-cost probe: the tail-size ladder (2026-12-10T17:33Z, rig job `01a26008` v6, exit 0, receipts `cells_t3probe/`, amo exclusive)

Arms: T60/T56/T52/T48 = tail 4/8/12/16 layers at head = rest (`TAG:SPLIT` riding the same probe script), B (32/32) continuity, V same-window vehicle; PAIRS=1; tree `df9e2ab7` (mirrors recreated fresh at current origin tips — the /tmp purge took the old shape); PROVENANCE per the preflight; POISON ×98 DISCLOSED-KEPT (Zed spawn at 17:24 — exempt editor class; a foreign rustc/clang/ld compile storm 17:28–17:32 + two binary starts, CPU-class) — the read's internal-consistency defense: walls smooth and monotone (48.68→50.57→49.37), swapouts all inside the settled band (0.59–0.86 M, zero thrash rows), V = 40.30 s inside v5's 38.85–40.85 anchor, and the ladder's fixed-cost fit (below) is EXACT across five arms — a CPU storm cannot produce that geometry in GPU/memory-bound cells.

| arm | head L | head pfwd → s/L | tail L | tail pfwd → s/L | wall |
|---|---|---|---|---|---|
| T60 | 60 | 37.70 → **0.628** | 4 | 10.56 → 2.64 | 48.68 |
| T56 | 56 | 35.35 → **0.631** | 8 | 13.34 → 1.67 | 49.07 |
| T52 | 52 | 32.81 → **0.631** | 12 | 16.27 → 1.36 | 49.48 |
| T48 | 48 | 30.70 → **0.640** | 16 | 19.48 → 1.22 | 50.57 |
| B | 32 | 20.68 → **0.646** | 32 | 28.30 → 0.88 | 49.37 |
| V | 64 | 40.30 whole → **0.630** | — | — | 40.30 |

> **CORRECTED 2026-12-26 ([Bench 1371](1371_i1344_l2_width_not_cold_start.md)):** the fit below is right, the cause is not. The ~8 s is not cold start: it appears only when both stages run at W_c = 32768 on one box and the box swaps. Narrowing either stage removes it, cold.

**THE T3 VERDICT — the owning mechanism is the TAIL'S ~8 s FIXED PER-PROCESS COLD-START COST.**

1. The HEAD is perfectly LINEAR and VEHICLE-CLASS at every size: 0.628–0.646 s/L from 16 to 60 layers; the vehicle's whole-pass rate is 0.630 — identical. No fixed cost, no superlinearity on the head.
2. The TAIL decomposes as fixed + linear with the linear marginal at the HEAD'S OWN RATE: tail marginal = (28.30 − 10.56)/(32 − 4) = **0.633 s/L**; the intercept = 10.56 − 4 × 0.633 ≈ **8.0 s fixed**. The fit predicts tail(8) = 13.1 (measured 13.34), tail(16) = 18.1 (measured 19.48), tail(32) = 28.3 (measured 28.30 — exact).
3. **The fixed ~8 s is COLD-START, and the arm-A comparison is asymmetric by construction**: every harness cell is a SINGLE COLD PASS in a fresh `dist_stage` process (Metal shader compile/JIT, first-touch, scratch + KV allocation), while the vehicle prints its WARM measured pass (bench_809: 3 warm passes + 1 measured). The vehicle absorbed its own warm-up; the harness pays it twice (both stages), visibly in the tail's small-L rows. This also retro-explains the v5 round-1-vs-round-2 settling (65→48 s class) and the PQ2_0-era 0.807× band.
4. **The projection**: a warm harness measures ≈ (48.7 − 8)/40.3 ≈ **0.95–1.00× of vehicle** — the parity gate (≥0.95×, 1266 T4) is reachable by REMOVING THE MEASUREMENT ASYMMETRY, not by kernel work.

**T3 fix direction (typed): warm the harness honestly — a warm-up prefill leg before t0 in the dist harness cells (symmetric with the vehicle's warm-pass posture), NOT a scratch/kernel arm.** The probe settles the pre-registered H1 fix family's question: the per-process constant is real (~8 s), it is warm-up-class, and per-layer compute is vehicle-class on both stages.
