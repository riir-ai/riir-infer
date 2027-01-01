# Plan 641 — Issue 1263 T1 design note: the full-width dist prefill body (bounded frames, block-width compute)
**Status:** OPEN — Arm B uses width 8192. Bench 1372 resolves session parity at this width. The independent 32k comparison against a stable reference reads 1.049x, a PASS ([Bench 1373](../.benchmarks/1373_i1344_l4_drift_controlled_w8.md)). T3 accepted and T4 pre-registered 2026-12-27 (§8). T4a picked W2048 ([Bench 1380](../.benchmarks/1380_i1263_t4a_width_curve.md)). T4b PASSED as a candidate: W2048 on two boxes is 1.742x the best one-box arm ([Bench 1409](../.benchmarks/1409_i1263_t4b_two_box_cell.md)). W8192 and the full-width body are demoted for two-box use. Promotion is open. The §9 C512 confirmation RAN 2027-01-01 ([Bench 1420](../.benchmarks/1420_i1263_t4b_c512_confirmation.md)): correctness green, verdict **typed VOID** (spread rule — head-side send inflation under amo swap/daemon churn); no pass claimed, the one-box default stands; any re-run is a NEW registration (the named amendment: an explicit swap ceiling beside MIN_FREE_GB).
**Lease closed:** codex-d56681e1cd5c@amo, 1798522687, original expiry 2026-12-30T05:38:07Z (registration only, claim `c08216fd`).
**Lease closed:** riir-infer@m3, 1798356383, was expires 2026-12-29T07:26:23+00:00 — docs-only fold of the stale §3 checkboxes (Arm A RAN+REJECTED per Bench 1288, T3 re-cell ACCEPTED per §8); no cell work claimed — T4a stays with the bmo queue holder (katgpt-rs-61@amo).
**Lease closed:** codex-9b9423361c8a@amo, 1798283420, expires 2026-12-28T11:10:20Z — session parity review only (claim 8fcd2f53). Recomputed the ratios from the saved times and vehicle log.
**Lease closed:** codex-e50cddb8b664@m3, 1797585463, original expiry 2026-12-20T09:17:43Z
T0 scope closed with [Bench 1350](../.benchmarks/1350_i1263_bonsai25_width.md). No two-host run authorized by the width result alone.
**Issue:** `.issues/1263_2box_record_full_width_dist_prefill_body.md` (T1 deliverable) · Record of record: [Bench 1250](../.benchmarks/1250_i1176_t4_2box_layer_split_ab.md) (§5(viii) structural finding + §8 recipe) · Discipline: [plan 652](../../riir-ai/.plans/652_i1176_t4_layer_split_preregistration.md) §5/§6/§7 · Feeder to: plan 623 T2 (the pipelined-prefill family) · Founding stack findings: `.issues/1264_synth_gpu_tensor_segfault.md`.
**Lease closed:** amo-idle-i1263@amo, 1796131501, was expires 2026-12-04T00:00:00Z — unrenewed past expiry (T1's scope landed 80d585d8; execution T0 + T3–T5 stays re-bout-gated per the Status line); fold by the 12-05 hygiene sweep (zed-d5ee3230@m3).


## §0 The structural facts the design stands on

1. **The width effect is the whole penalty** (Bench 1250 §5(viii)): the vehicle's `fwd.prefill()` full-width body (M=32768 single-call GEMM) runs pp32k at 838.05 tok/s; the chunked dist body (M≤4096 per call) runs the same tokens at 378.76 tok/s — **2.2× worse per token**. Chunk *boundaries* are cheap (w512 ≈ w4096: 80.6 vs 82.6 s) — per-frame overhead is NOT the lever; frame WIDTH is.
2. **The two refusal sites** that make "raise `RIIR_PREFILL_CHUNK_MAX`" the wrong road (Bench 1250's roads-not-taken):
   - Compute: `prefill_range_chunk` asserts `p <= prefill_chunk_max()` (`ternary_deltanet_gpu_forward.rs:10807`; default 4096, the Bench-709 working-set bound; "0" = disable chunking — the escape hatch the VEHICLE cells ride).
   - Wire: a full-width frame is 32768 × 5120 × 4 B = **671 MB** — over `transport::MAX_BODY` (256 MB) and against the T2.1b preallocated-frame-buffer law. The record's "the tail's 671 MB frame fill refuses".
3. **Serialization kills the split's only win**: a serialized head→tail full-width pass does the same total work at vehicle per-layer cost with ZERO wave overlap — it converges to ≈ vehicle parity and can never clear plan-652 §5(i)'s ×1.084 kill bar alone. The chunk-wave overlap (head computes block k+1 while the tail computes block k) is what made the chunked 2-box pass pp16k at 1.154× vehicle. **The design must keep the overlap AND lift the GEMM width.**
4. **The protocol is already frame-bounded and pipelined**: `Prefill` frames carry chunk-width rows (w512 ≈ 11 MB), no round-trip until the last chunk, the tail pre-reserves `frame_bound(chunk, hidden)` (T2.1b), state (KV/GDN/conv) carries across ascending-`base_pos` calls bit-identically (the chunk driver's own law). §3's wire economics (0.17–0.24% share) hold at every length.

## §1 The design: decouple compute-block width W_c from wire-frame width w

Three seams, zero protocol bytes changed:

- **Kernel lane — the block-width range body.** `prefill_range_chunk` gains a full-width posture: when armed, the M-cap assert is replaced by an explicit working-set budget check (`p × n_embd × 4` vs a named budget — refuse LOUD above it, never silently attempt), and the body runs `prefill_tokens_chunk(.., Some(StageChunk))` at the caller's width — the SAME path the vehicle's full-width call takes, so the >4096 arm engaged at pp32k vehicle class is this arm by construction. Posture: **PROMOTE-ONLY** per the env-switch law — `RIIR_DIST_FULL_WIDTH` arms on the exact `1`/`true`/`on`; unset/off = the incumbent byte-identically (the shared 4096 serving default is untouched; feature-gate `dist_full_width` opt-in, never a default, never in serving bins' required-features).
- **Wire lane — nothing changes.** Frames stay w512 (≈11 MB, MAX_BODY untouched, no new `FrameKind`). The head flushes each completed compute block as its ordinary w512 frame sequence; frame counters, `Begin` semantics, the `Prefill`/`Activation` split and the stream-equality comparator are byte-identical.
- **Runner lane — the accumulation seam.** The tail's receive loop accumulates decoded rows into a per-stream row store of W_c × hidden f32, **reserved ONCE at `Begin`** from `prompt_len` (the T2.1b law extended; ≤ 671 MB at pp32k×5120), computes one block call per W_c rows (last block ragged), then resets the store. The head's driver runs per-W_c-block full-width compute locally (it owns the tokens — no wire constraint) and flushes rows per block. The wave overlap survives at block granularity: tail computes block k while the head computes block k+1.

**Memory budget (the named constraint):** tail row store W_c × 5120 × 4 = 167 MB (W_c=8192) / 335 MB (16384) / 671 MB (32768) + the vehicle-class GPU working set (proven on 96 GB M5 Ultra at pp32k). Scoring topology stays amo⇄bmo (both 96 GB); the 24 GB 4090 is OUT of scope for ≥16k cells. The budget check refuses a `prompt_len × n_embd × 4` above a named ceiling (default 1 GiB) before the first frame.

## §2 T0 — the width-curve probe (pre-registered, decides W_c)

- [x] **T0 — measure per-token prefill cost vs M on the armed stack**: the block-width range body at M ∈ {4096, 8192, 16384, 32768} on amo, Bonsai-2.5 once the re-bout baseline exists (predecessor rows do not transfer — riir-ai Issue 1263's rule; the curve MAY be measured on PQ2_0 for shape, but every scored W_c decision re-reads on 2.5). Engagement proof FIRST (the Issue-1124 T1.5 law): which GEMM arm engages at each M — a silent arm fallback at 8192 would fake the curve. `scripts/bench_preflight.sh` PROVENANCE + `agent-mail rig run --exclusive`. **Decision rule:** W_c = the smallest M whose per-token cost is within 5% of M=32768's; if the curve is flat by 8192, arm B rides W_c=8192 (maximum overlap checkpoints); if it is flat only at 16384+, W_c=16384 and the overlap window shrinks — recorded, never tuned silently.
  **Amendment after measurement** (Claude DO `7a299e52-eb45-4222-b32a-2470e88ac6a7`). Neither Arm B candidate fell within 5% of the slowest reference. Use 8192, the faster allowed candidate, for the experiment. Keep 4096 as the smaller follow-up. [Bench 1350](../.benchmarks/1350_i1263_bonsai25_width.md) records the complete dispatch evidence and limits.
  **SHAPE-half DISPATCHED 2026-12-01 (zed@amo, after the i1264 T2 fix unblocked the armed stack on synth):** amo exclusive rig job `01a231f0-b829-74a3-bfab-0c4c102ccc83` (est 60 m, notify this lane) — `scripts/t0_width_curve_probe.sh`: PQ2_0 (the predecessor, LOCAL-KEEP) on the loopback head⇄tail (the wire is 0.17–0.24% of the hop — Bench 1250 §3 — honest for a per-box compute curve), 32768-token prompt (the pin's generator widened, identical tokens every cell), W_c ∈ {4096, 8192, 16384, 32768}, release build with `gpu,dist_full_width,bonsai2_hadamard,prefill_f16b`, preflight PROVENANCE + the GPU-exclusivity census in the log, per-cell `prefill N tok in T s` lines + arm-engagement trace greps. Results land HERE when the mail wakes the lane; the scored W_c decision still waits on the Bonsai-2.5 baseline (riir-ai 1263 re-bout v12 in flight).
  **SHAPE-half RESULT 2026-12-01 (rig job `eefe6f23`, the retry after `01a231f0` died on the probe's own BIN-path bug — `CARGO_TARGET_DIR=/tmp/i1263` puts dist_stage at `/tmp/i1263/release/`, the script named `.../target/release/` and every spawn died 127 under `set -e`; probe fix `80f4a37d`):** per-cell prefill wall, 32768-token prompt, PQ2_0, amo exclusive, `PROVENANCE: power=AC Power load=0.71 swap=6804.25M canary=skipped powermode=0(auto) ane=ok` — **W_c=4096: 90.013 s · 8192: 90.565 s · 16384: 85.459 s (best) · 32768: 97.967 s (+14.7% over best)**. Shape read: shallow curve, 4096≈8192 inside run noise (0.5 s apart, single runs), 16384 the measured optimum, 32768 clearly WORSE — the tail's prompt-length row store + the head's block buffer grow with W_c (32768 rows × 5120 × 4 B ≈ 670 MB staging) and the working-set pressure eats the launch-count saving. Engagement PROVEN structurally: the head's block driver calls `prefill_chunk` with the WHOLE W_c block in one call, and `prefill_range_chunk_width_admission` panics at the incumbent chunk cap for any p above it — every cell completing at p = W_c proves the armed admission took the body. **The scored W_c decision STAYS GATED on the Bonsai-2.5 re-bout baseline** (predecessor rows do not transfer); the shape rule as pre-registered (smallest M within 5% of M=32768) is INVERTED by this curve — 32768 is the worst cell, so the rule's flat-toward-32768 premise does not hold on PQ2_0; the 2.5 curve re-reads it before any W_c is pinned.

## §3 The arms (T4's pre-registered ladder — commit BEFORE any cell)

- [x] **Arm A — serialized full-width (W_c = prompt_len), the parity baseline.** PREDICTION (commit): ≈ vehicle parity at pp16k/pp32k (same work, no overlap; wire ≈ 0.1–0.3 s at TB5). Its job is T3: the 1-box dist oracle runs arm-A width, closing the §5(viii) gate that failed at 0.60×/0.45×. **Arm A is never a promotion candidate** — it cannot exceed ×1.084 by construction (recorded as the honest structural bound).
  **RAN + REJECTED at 32768 — 0.807× ([Bench 1288](../.benchmarks/1288_i1265_t4_same_window_parity.md), the same-window re-cell after the Issue-1265 posture fixes). §8's T3 acceptance is the 8192-block arm, never arm A; arm A stays out of every two-box arm set.**
- [ ] **Arm B — block-pipelined at T0's W_c ∈ {8192, 16384}.** PREDICTION (commit): vehicle GEMM economics + the wave overlap ≥ the chunked 2-box's pp16k 1.154×-of-vehicle class, re-derived on Bonsai-2.5; pp32k must clear the §5(i) max-rule kill bar (×1.084 over the same-window full-width 1-box). Kill criterion: arm B below the chunked 2-box's own same-length median ⇒ the overlap loss ate the GEMM gain — record, demote the arm, keep W_c one step smaller as the follow-up (pre-declared, never re-tuned post-hoc).
- [x] **T3 re-cell — 1-box harness parity at arm-A width** (the gate before any 2-box read, plan-652 §5(viii) law): dist_stage 1-box armed at W_c = prompt_len vs the same-window vehicle cells; pass = ~1.0× of vehicle class (the 15%-penalty refusal line inherits — inverts: at full width the harness penalty must VANISH, a residual >5% is a defect investigation, not a band).
  **RAN 2026-12-01 — GATE FAIL ([Bench 1285](../.benchmarks/1285_i1263_t3_parity_recell.md), rig `01a2321a`, amo exclusive, driver `scripts/t3_parity_recell.sh` @ `18a5c2bb`):** pp2048 0.972× PASS · **pp16384 0.616× FAIL · pp32768 0.421× FAIL** — the founding §5(viii) ratio class (0.60×/0.45×) is statistically UNCHANGED at arm A; the M-cap attribution is FALSIFIED. The P-A decomposition probe (harness fully demoted pp32k = 159.3 s vs armed 96.7 s vs vehicle 40.6 s) shows the arms engage and pay ~1.66×; the residual ~2.4× is per-layer body efficiency of the DRIVER — riir-ai's `riir-gpu` forward vs riir-infer's `TernaryGpuStage` (fork divergence since the carve). **Investigation filed: Issue 1265 (T1 bisection → T2 driver diff → T3 port → T4 re-cell → then T4 of this plan ungates).** T4/T5 below stay gated on Issue 1265's T4.
  **Issue 1265 CLOSED 2026-12-02 — the "driver fork divergence" reading above is ALSO falsified:** there is ONE body (riir-ai re-exports `riir_infer_gpu::ternary_deltanet_gpu_forward`). The gap was posture: the harness rode the promoted sparse default (≥16384) and paid tensor AND sparse attention, and sparse loses to the dense tensor arm 1.43–1.63× on this stack ([Bench 1286](../.benchmarks/1286_i1265_t1_sparse_bisect.md), [Bench 1287](../.benchmarks/1287_i1265_t4_fix_recell.md)). Fixes `3ae4e46a` (no dead dispatch, bytes unchanged) + `b8d9d30a` (the tensor arm claims its chunks; delegated verdict DO). **Same-window T3 re-cell ([Bench 1288](../.benchmarks/1288_i1265_t4_same_window_parity.md)): pp2048 0.983× PASS · pp16384 0.967× PASS · pp32768 0.807× FAIL** — the pp32k residual is a separate superlinear mechanism (two-process footprint suspected), carried by **Issue 1266**; T4/T5 below stay gated on Issue 1266's T4.
    **Gate cleared per §8 (2026-12-27): T3 ACCEPTED at compute width 8192 — 32k 1.049× ([Bench 1373](../.benchmarks/1373_i1344_l4_drift_controlled_w8.md)), 16k in band ([Bench 1372](../.benchmarks/1372_i1335_t4_pool_rebuild_parity.md)); 2048 NOT accepted (its amendment rides §8, never blocks T4b). Arm-A width stays rejected at 32k (row above). T4a next.**
- [ ] **T4 — the 2-box ≥16k A/B on Bonsai-2.5** per plan-652 §5/§6 carried verbatim: max-rule bar ×1.084, G1 digit-exact stream equality (unchanged comparator), per-stage engagement lines, `T1(f)` LISTEN-probe HARD gate, unsigned-`dist_stage` refusals, exclusive rig jobs BOTH boxes, ABAB per length, 3 passes medians, the v3 wire-health probe discipline (Bench 1250's three-firings lesson), KL ≤ 1e-4 extra check (§5(iii)(d)).
- [ ] **T5 — the 4-box pre-registered row** (the Plan-623 prod posture's bar waits ready): from the §4 pipelining model at stages=4 with the measured 2-box derate as the anchor — same §7 gates; written BEFORE any 4-box cell.

## §4 What does NOT change (the refusal surface)

- The 1-box serving default: `prefill_chunk_max()` stays 4096; `RIIR_DIST_FULL_WIDTH` never arms a serving bin (feature-gated, promote-only).
- Protocol bytes, `MAX_BODY`, `Begin`/`Prefill`/`Activation`/`Token` shapes, frame counters — zero drift (G1's comparator unchanged is the proof).
- Decode paths, multi-stream lane (v1 declines the block posture for `run_head_multi` — single-stream only, refuse typed), ANE-split block-exact posture (out of scope — amo⇄bmo is pure GPU), the length-conditional w128/w512 wire default (the WIRE width stays as landed; only W_c is new).
- f16-B + the dist armed stack inherit as-is (dist-lane defaults; retention on 2.5 re-verified inside the re-bout, never assumed here).

## §5 Risks + pre-registered refusals

1. **Width curve flat only at 16384+** ⇒ arm B's overlap window shrinks to 2–4 checkpoints at pp16k/pp32k; if arm B then loses to the chunked 2-box, the kill criterion (§3) demotes it and the recorded curve stands as the negative — the lane's honest answer is "the split's win is the chunk-wave overlap, and full-width GEMM is a 1-box-only lever".
2. **Tail host memory** +167–671 MB row store: budget-guarded (§1); a 96 GB box passes with orders of magnitude of headroom; the refuse-loud ceiling keeps a smaller box from OOM-by-reallocation.
3. **Arm-selection drift across M**: the T0 engagement proof pins which arm each M takes; a posture that silently changes arm between the T0 probe and the cells voids the cell (the §5(iv) law).
4. **Contamination**: the T0 curve and every cell run exclusive; preflight PROVENANCE quoted beside every figure; never benchmark a BUSY rig (the boss referee; the bmo 1260 T2.3 arm queue holds hours-class exclusive slots — schedule around, never share the window).

## §6 Execution order

- [x] T0 measured on Bonsai 2.5. See the amendment in section 2.
- [x] T3 ran. [Bench 1285](../.benchmarks/1285_i1263_t3_parity_recell.md) failed and Bench 1288 still failed at 32k.
- [x] Kernel seam: the block-width range body + budget refusal + promote-only env (code home: `crates/riir-infer-gpu/src/ternary_deltanet_gpu_forward.rs` — `prefill_range_chunk_width_admission` + the four `dist_full_width_*` helpers, cfg `dist_full_width` = `[ternary_gemm_batched, multi_host]`; the pure env matchers live ONE home in `riir_infer_core::multi_host`). Pins: `tests/full_width_gpu_g1.rs` (GPU width law — see §7's measured refinement) + `tests/full_width_g1.rs` (CPU).
- [x] Runner seam: head block driver + tail accumulation store (code home: `crates/riir-infer-dist/src/runner.rs` — `HeadOptions::full_width_block` + `run_tail_block`/`TailBlock` + `full_width_head_admission`, the wire bytes IDENTICAL to the incumbent loop; admission BEFORE the handshake so a refusal never sends a frame; the multi-stream lane refuses typed; the bin arms from the promote-only envs and refuses LOUD when the feature is compiled out). Tests: `tests/full_width_g1.rs` 6 gates — block-vs-incumbent bit-identity every split (exact + ragged + arm-A), asymmetric head/tail widths, off-grid/sub-frame/budget refusals, the promote-only matchers, the multi-stream typed refusal. 8/8 CPU + 6/6 feature-posture regression green; GPU pin green at the demoted posture.
- [x] T3 session check at width 8192. [Bench 1372](../.benchmarks/1372_i1335_t4_pool_rebuild_parity.md) resolved the second-session penalty (`e9ae4aa6`, corrected in `01161668`). Warm throughput at 32k was 0.991× cold throughput. This evidence covers width 8192 only.
- [x] T3 accepted at width 8192 (section 8): 1.049x at 32k ([Bench 1373](../.benchmarks/1373_i1344_l4_drift_controlled_w8.md)).
- [x] T4a one-box width curve picks the two-box arm (section 8): **W2048**, from the registered rerun after a VOID first run ([Bench 1380](../.benchmarks/1380_i1263_t4a_width_curve.md)).
- [x] T4b two-box A/B on Bonsai 2.5 (section 8): **PASS, a candidate**. P is 1.742x at 32768 (bar 1.084x); the wire refusal was explained and lifted by an independent review ([Bench 1409](../.benchmarks/1409_i1263_t4b_two_box_cell.md)).
- [x] Register C512 as the two-box candidate (§9). Bench 1409 remains evidence for selecting it. Only W2048 was eligible to pass T4b.
- [ ] Promotion checks for the chosen arm: drift check against the vehicle, sustained load, feature gate (section 8).
- [x] T5 preregistration landed in Plan 642 (`602aca82`). Re-anchor against T4 before four-box scoring.
- [ ] Doc folds: issue 1263 status + HISTORY.md row at the close; the league doc row updates only through the T4 verdict.

## §8 T3 acceptance and the T4 pre-registration (2026-12-27, written before any T4 number)

### T3: ACCEPTED at 32768 and 16384, compute width 8192, prefill only

The gate asked whether the one-box harness reaches the vehicle's class before a two-box number counts (bar 0.95x, §3).

| length | harness / vehicle | source | reading |
|---|---|---|---|
| 32768 | **1.049x** | [Bench 1373](../.benchmarks/1373_i1344_l4_drift_controlled_w8.md): rested, vehicle spread 0.13% | PASS |
| 16384 | 0.964x to 0.990x | [Bench 1372](../.benchmarks/1372_i1335_t4_pool_rebuild_parity.md) cold runs, against either vehicle pass | PASS, but weak: three cold runs spread 17% (16.947 to 19.893 s) and vehicle drift was not controlled |
| 2048 | 0.848x cold, 0.959x warm | Bench 1372 | **NOT ACCEPTED** |

Three limits travel with the acceptance:

- **2048 is an open amendment to plan 652 §5.8**, which gates all three lengths at a 15% penalty. The cold read is 15.2%. Bench 1288 read 0.983x there, on the older Bonsai 2 model. T4b does not run 2048, so no claim rests on it; any two-box claim at 2048 must re-measure this first.
- **It is not the arm §3 named.** §3 asked for one block of the whole prompt (arm A). At 32k that arm read 0.807x ([Bench 1288](../.benchmarks/1288_i1265_t4_same_window_parity.md)) and stays rejected. The accepted harness computes in 8192-row blocks.
- It covers rested, cold runs on one box. Sustained load was not compared.

### Why T4 needs one more one-box read first

A two-stage pipeline finishes in about `S/2 x (1 + W/L)`: half the one-box wall `S`, plus one block of fill, for compute width `W` and prompt length `L`. At 32k:

| compute width | blocks | fill cost | one-box wall known? |
|---|---|---|---|
| 512 (the chunked path) | 64 | 1.6% | **no**, not since the double-dispatch fix |
| 4096 | 8 | 12.5% | 36.498 s, one run ([Bench 1350](../.benchmarks/1350_i1263_bonsai25_width.md)) |
| 8192 (arm B) | 4 | 25% | 37.006 s, four runs (Bench 1373) |

Arm B was chosen for one-box speed when narrow frames were thought to be the whole penalty (§0.1). Benches 1285 to 1288 then falsified that: most of the penalty was two attention passes per chunk, and the rest at 32k was memory held by two stage processes. So the chunked path beats arm B on two boxes unless its one-box wall is more than 1.23x arm B's, and nobody has measured it. If it does win, the full-width body has no two-box use at this length.

### T4a: the one-box width curve (picks the arm)

- **Cell:** bmo, isolated exclusive, pp32768, Bonsai 2.5, split 32, both stages on the one GPU, cold. Driver `scripts/i1263_t4a_width_curve_cell.py`. Rests, clock sampling and refusals are Bench 1373's. It drops every inherited `RIIR_*` variable, and refuses a prompt length other than 32768, a block computed at a width other than the arm's, or a block with no tensor attention launch on either stage.
- **Arms:** C512 (full-width body off), W2048, W4096, W8192. Four runs each, in four rounds: every arm takes each position once and, within rounds, follows each other arm once.
- **Rule:** project each arm with `median/2 x (1 + W/L)`. Take the arms within 2% of the best projection; the pick is the one with the lowest one-box median.
- **VOID** if any arm's slowest run exceeds its fastest by more than 5%, or any run has more than 10000 swapouts.
- **Predictions:** W4096 lands within 3% of W8192. W8192 is not the pick. No prediction for C512's wall.
- The projection assumes even stages and even blocks. The real fill is the LAST block, which costs more than the average one: about 30% for W8192, not 25%. The error favours arm B.
- It is least sure for C512: Bench 1250's two-box chunked run missed the same formula by 3%, more than the 2% tie band. That is why T4b still runs B and C beside the pick.

T4a is a projection, never a two-box result. It changes no default.

Review: an independent Claude agent read §8 and the driver before any run, returned REVISE with nine required changes, and all nine are applied here. It has not re-read the revised text.

### T4b: the two-box cell

- **Boxes:** amo head, bmo tail, exclusive on both, TB5 bridge. One binary, same sha256 on both. Any LISTEN socket on amo voids the cell. Both boxes on AC and idle, with a `bench_preflight.sh` PROVENANCE line from each, and a live wire-health probe before every two-box run.
- **Arms at 32768 and 16384:** P (T4a's pick, two boxes), B (W8192, two boxes), C (C512, two boxes), O (one box on amo, at the width with the lowest T4a median), V (the vehicle on amo). P, B and C collapse where they are the same arm. Three rested runs each, arms interleaved, medians.
- **Kill bar (32768 decides):** P must reach **1.084x** of max(O, V) in tok/s, same window. Only P can pass it. If P misses and B or C clears it, record that as evidence for a new registration, not a pass. If P misses, the split is demoted and the lane closes at one box. 16384 is reported against the same bar and does not decide. 2048 is not run.
- **Arm B's own kill rule (§3) stands:** if B is slower than C on two boxes, demote B and the full-width body for this use. The smaller follow-up §3 allowed is already in T4a, so no further width is tried.
- **Prediction at 32768:** P/O lands within 10% of the ratio T4a projects for P. Outside that the pipeline model is wrong; record it even if the kill bar passes.
- **Wire:** above 1% of the wall on either stage (`RIIR_DIST_STEP_TIMING`), the cell refuses until explained (plan 652 §3).
- **Correctness:** at each two-box width, 16 generated tokens identical to a one-box loopback run at the SAME width, outside the timed passes. `--full-check` cannot serve: its reference always computes in 512-row chunks. A mismatch refuses the cell. This replaces the logits fingerprint of plan 652 §5.3b, which `dist_stage` does not emit; the first token is recorded beside it.
- **KL (plan 652 §5.3d, unchanged):** two-box against one-box at 32768, max <= 1e-4, inside the cell.
- **VOID:** any arm's spread above 5%, any run above 10000 swapouts, a stage off the f16-B zero-copy route, or a block with no tensor attention launch.
- **A pass is a candidate, not a promotion.** Promotion still needs a drift check against the vehicle, a sustained-load read and the feature gate.
- T4b needs a paired window. The driver is `scripts/i1263_t4b_two_box_cell.py`; the tail writes its final logits row with `dist_stage --dump-logits`.

How the driver reads these rules (2026-12-27, written before any T4b number; no limit changes):

- **LISTEN** means the head stage process on amo. The one-box arm uses a loopback socket on amo, and unrelated services listen there; neither is the firewall case the rule guards.
- **Wire** is the time a stage spends in `send`, over its own wall. The tail's `recv` is not counted, because it includes waiting for the head to compute. A slow tail can push back into the head's `send`, so a refusal here means "explain it", not "the cable is slow".
- **Wire-health probe:** the route goes over `bridge0`, 50 of 50 pings of 1400 bytes return, and the average is under 1 ms.
- **Tokens and KL** are checked at 32768 only, once per two-box width, against a one-box loopback run on amo at the same width. KL is two-box against one-box, in nats, over the last prompt position.
- **VOID** covers both lengths: a wide spread at 16384 voids the cell too.

## §7 The measured width law (founding GPU pin, 2026-12-01 — refines the §1 premise)

The T1 pin measured the width-identity premise on the synth GPU fixture (`tests/full_width_gpu_g1.rs`; the pre-registered test decided it, per the plan law):

1. **DeltaNet-layer rows: BIT-IDENTICAL across block widths** (range [0,2) rows readback, 512-wide vs 2×256 vs 4×128) — the WIRE PAYLOAD is width-invariant. The load-bearing premise holds: the head's block compute produces the same wire bytes whatever W_c, and the tail's accumulation consumes them unchanged.
2. **Full-range logits: LOSSY across widths** (~1.9e-5 max drift through the attention layer, greedy top-1 agreeing at every width) — the block posture is a LOSSY-vs-vehicle surface at ULP-to-small scale, exactly the class §5's KL ≤ 1e-4 check and the T4 retention treatment pre-registered for. CONFIRMS (does not change) the pre-registered gates: the G1 comparator stays SAME-WIDTH (plan-652 §6 — unchanged), arm-B vs vehicle carries the KL + greedy-stream retention check.
3. **Stack findings the pin uncovered (issue 1264, pre-existing, not this seam):** the PROMOTED tensor-arm stack SEGFAULT on the synth shapes was ROOT-CAUSED + FIXED 2026-12-01 (the pin's fixture had mixed halves — unfolded metadata over the folded escape-set tensors → the loader's zero dummy ternary a/b reached the zero-copy arm → a zero-byte Metal buffer → NIL wrapped unchecked → UB; the sink refuses degenerate matrices + nil allocations typed, the fixture is the folded pair, and the pin now carries BOTH legs — demoted + promoted — green on debug and release; drift across widths reads 0.0 on the folded fixture, the founding ~1.9e-5 was an artifact of the illegal mix). STILL OPEN: the demoted posture's across-stages fresh-stage logit nondeterminism (T4 — re-measure on the folded fixture before chasing) + the sibling unchecked-`new_buffer` nil-wrap class (T2b). The engagement-proof law stays on every T0/T3/T4 cell.

## References

Bench 1250 (the DEMOTE record + §8 recipe) · plan 652 (§5 kill bar, §6 cells, §7 posture gates) · plan 623 (wire laws: recv rings ≤ 3 MB or runtime-probed — the row store is NOT a recv ring, the frame buffers stay w512; UC wire shape; signed `dist_stage`) · Bench 709 (why the 4096 cap exists) · Bench 934/946 (the W-frame/f16-B prefill rungs the full-width arm rides) · Bench 935 (the length-conditional wire width) · Issue 1124 T1.5 (engagement-proof-first) · the env-switch law (promote-only opt-in envs).

## 9. C512 confirmation registered 29 December 2026 ICT

- [x] Freeze the candidate before collecting new data. Bench 1409 observed
  faster C512 runs than W2048 at both lengths. Its observations cannot
  score this registration. The full-width body stays off for C512.
- [x] Repeat the §8 paired setup with the same Bonsai 2.5 27B PQ2_0,
  split 32 of 64 and authenticated bridge. Reserve concurrent exclusive
  windows on amo and bmo. Check both are quiet before timing. Verify the
  same stage binary on both and transfer only the packaged tail executable.
  **DONE 2027-01-01 (zed-d2e6d192@amo; [Bench 1420](../.benchmarks/1420_i1263_t4b_c512_confirmation.md)):**
  same-binary verification PASS — the SURVIVING Bench 1409 binaries reused
  (dist_stage 16c75319 + macmon f1d27531 both boxes, bench_809 781747cc on
  amo; the "rebuilt" clause satisfied by reuse, disclosed — a rebuild is
  not byte-reproducible); the frozen driver cd234cef diff-identical to the
  tree; only the packaged tail executable on bmo (never source).
- [x] Run `scripts/i1263_t4b_two_box_cell.py` with `T4B_PICK=C512`,
  `T4B_ONE_BOX=W4096` and `T4B_PROJECTED=1.908`. This prediction uses
  the valid [Bench 1380](../.benchmarks/1380_i1263_t4a_width_curve.md)
  rerun medians, 36.477 / 19.12, rounded to three decimals. The existing
  schedule collapses P and C. Two correctness checks precede three
  interleaved rounds of C512, W8192, O and V at each length (24 timed runs).
  **DONE 2027-01-01, both halves exit 0:** correctness GREEN both arms
  (16 tokens identical, KL 0, logits sha a53de17d… all four files); 24
  timed runs complete; bmo tail wire 0.0 every leg, 0 swapouts everywhere.
- [x] Apply §8 unchanged. Only C512 can pass. At 32768 require at least
  1.084 times the faster one-box throughput. Report 16384 separately.
  Preserve the prediction band, wire refusal, token and KL checks and all
  VOID rules. A miss keeps the one-box default. A pass still requires
  vehicle drift, sustained-load and feature-gate checks before promotion.
  **APPLIED — VOID fired, honestly:** four of the four two-box medians
  exceeded MAX_SPREAD 1.05 (C512@32768 1.130x, W8192@32768 1.098x,
  C512@16384 1.274x, W8192@16384 1.078x) while every one-box arm held
  1.001–1.006x; the driver printed the typed VOID before the kill-bar
  arithmetic. Root evidence in the head step-timing: the C512 legs' send
  legs cost 24–34x their 1409 cost (per-frame 149–469 ms vs 5.9–6.3 ms,
  same binary, same code path) with the tail clean — head-side CPU
  starvation of the checksum+write thread under amo's 6.78 GB swap + 384
  daemon blips (the preflight's own swap warning fired at launch).
  Nominal C512 median at 32768 would have read 1.087x ≥ 1.084 (evidence
  only, never a pass). **No pass claimed; the one-box default stands;
  promotion checks never reached; any re-run is a NEW registration**
  (rested window, the spread class controlled — an explicit swap ceiling
  beside MIN_FREE_GB is the named amendment for it).

Amendment, 2026-12-29, written before any C512 confirmation number:

- The 1% wire limit stays, and the driver will print REFUSED. Bench 1409
  read 1.9% for C512, so the refusal is certain in advance and would test
  nothing new. Bench 1409 explained the cause: a keyed BLAKE3 checksum of
  each frame, then the socket write.
- That explanation covers this run only if all three hold. In every
  two-box run the head's `send` is at most 7.0 ms per 512-row frame, and
  the tail's `send` is at most 1% of its wall. In every C512 run the tail
  also spends at least 80% of its wall in `recv`, so a slow tail cannot be
  hiding in the head's `send`. (Bench 1409: at most 6.3 ms, about 0%, and
  about 90% or more.)
- If any of them fails, the refusal stands until a fresh review.
- The binaries are rebuilt from the Bench 1409 commits, driver unchanged.
- State in the record whether amo was idle. Give the ratio from rounds with
  no foreign mark beside the median.
