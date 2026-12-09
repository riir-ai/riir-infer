# Bench 1313 — i1262 T1d attention-family resident census: the decode flash cluster is latency-bound (the arm campaign OPENS); four clusters close; bit-5 is structurally absent on the decode path

**Issue:** riir-infer Issue 1262 (the T1d campaign, claim zed-63f8e035@amo → zed-e470547d@amo, exp 2026-12-10T12:00Z) · **Lane:** `crates/riir-infer-gpu/tests/i1262_t1d_attention_resident_census.rs` · **Date:** 2026-12-09 · **Cell:** bmo exclusive job `01a258bb-dcd5-7361-874c-0b62d77f7aa2`, ran + completed 2026-12-09T04:48Z (307.5 s), adjudicated 2026-12-09T05:2xZ by zed-e470547d@amo · **Pre-read credited:** zed-2f427812@amo (the s341/i1262 continuation lane, mail `01a2593d`) — the vacuous-R7 read was theirs first; the structural root cause + the cluster verdicts are this adjudication.

## Question

The attention family (11.7% of ALL per the T0 census — the lane's last untried family): which attention clusters are kernel-bound (open an arm campaign) vs overlap-bound (close) at the scored resident posture, per the Bench-1312 third-form decision rule?

## Posture

- Bonsai-2.5-27B PQ2_0 (`/Users/katopz/git/riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf` on bmo), resident matched-depth rows: every row re-warms to ctx≈2048 before its 3 laps × 24 bursts (the pre-registered T1d divergence from the T1c stream — the decode cluster's KV read is depth-linear).
- Geometry: n_embd 5120, 24 heads (hd 256), n_kv 4 (kvd 1024), q_dim 6144, **16 attention layers / 64 total**. CubeCL wgpu<msl>.
- Row set: R0 ALL bookends (lead/trail), R1 −attn-region (DECODE bit 2, runtime-pinned vs `DECODE_STAGE_NAMES`), R2..R6 −ATTN_SUBSTAGE bits 0..4, R7 −bit 5.
- PROVENANCE: bmo, M5 Ultra 96 GB, exclusive (the box ran this cell alone — the queue's exclusive gate held; the foreign i1275 cell had ended). Wall 307.5 s, no crash, no rc≠0; the FAILED test result is the pre-registered vacuous-guard refusing R7 (below), not a posture fault.

## The guard event (why the test FAILED and why that is the correct behavior)

R7 (−bit 5 "outer_norm") printed **identical fingerprint AND launch count to R0** (`fp 318a5c9c55264d85`, 1144 launch/t) — the pre-registered engagement guard (`assert_ne` at the test's guard loop) refused the row loudly. Root cause **in source**: `attn_sub_on(5)` gates **zero decode-path launch sites** — its four sites (`ternary_deltanet_gpu_forward.rs` L8651 `prefill_attention_layer_batched`, L9245 sequential prefill, L12533/L12569 prefill loop) are all prefill-path. On the resident decode path the attention block's outer norm + residual are owned by the layer loop itself (input norm under DECODE bit 0 `input_norm`; the post-attention residual + mid norm under bit 3 `mid_norm`), and `forward_attention_layer_gpu` (L8078) carries no `attn_sub_on(5)` launch. Bit 5 is a **prefill-only substage misread as a decode cluster** in the T1d pre-registration's row list. The vacuous-guard did exactly its job: a fake row was refused, not published.

**Instrument note (for any future re-run):** drop R7 from the resident row set (or re-map it to a decode bit the posture actually dispatches — there isn't one for "outer norm inside the attention block"; the loop-owned norms belong to bits 0/3 shared with deltanet layers and cannot strip alone). The census is COMPLETE at R1 + R2..R6.

## Result (matched-depth rows, medians; the full table in the cell log `bmo:~/riir-bench/i1262-t1d/t1d_census_20261209T044805Z.log`)

| row | wall ms/tok | launch/t | Δwall | Δlaunch | per-launch | fingerprint | engagement |
|---|---|---|---|---|---|---|---|
| R0 ALL (lead) | 15.992 | 1144 | — | — | — | 318a5c9c55264d85 | — |
| R1 −region | 13.858 | 968 | 2.134 (13.3%) | 176 | 12.1 µs | f2aeb80065415ac0 | ✓ |
| R2 −proj | 15.318 | 1112 | 0.674 (4.2%) | 32 | 21.1 µs | 376834c76e85cee5 | ✓ |
| R3 −elementwise | 15.410 | 1080 | 0.582 (3.6%) | 64 | 9.1 µs | 02170ecf9e0847a5 | ✓ |
| R4 −kv_append | 15.616 | 1128 | 0.376 (2.4%) | 16 | 23.5 µs | 4f4f6e17cd4f210d | ✓ |
| R5 −attn_decode | 14.812 | 1112 | 1.180 (7.4%) | 32 | 36.9 µs | 288d3d23c8e03ced | ✓ |
| R6 −out_proj | 15.603 | 1112 | 0.389 (2.4%) | 32 | 12.2 µs | f2aeb80065415ac0 | ✓ |
| R7 −outer_norm | 15.976 | 1144 | 0.016 (~0) | **0** | — | 318a5c9c55264d85 | ✗ vacuous-by-structure |
| R0 ALL (trail) | 15.985 | 1144 | — | — | — | 318a5c9c55264d85 | — |

- **R0 bookend spread 0.0%** — the matched-depth rewarm worked; the window is clean, no discount applies.
- **Structural cross-check PASSES exactly**: region Δlaunches 176 = Σ clusters 32+64+16+32+32+**0** — the five real clusters fully explain the attention region; zero launches sit outside both instruments. 16 attention layers × 11 launches/tok (proj 2, elementwise 4, kv_append 1, attn_decode 2, out_proj 2).
- The R2/R6 fingerprint tie (`f2aeb80065415ac0`) is a harvest-picks collision at this seed posture (different launches, same final picks) — engagement is proven by the launch arithmetic alone for these rows; the guard accepted them.

## Decision rule reads (Bench-1312 third form: kernel-bound opens, overlap-bound closes; bytes classifier per the Bench-1306 family)

- **R5 attn_decode — KERNEL/LATENCY-BOUND → THE CLUSTER OPENS.** The flash decode reads the f16 KV cache: 8.39 MB/layer-tok (2·ctx·kvd·2 B at ctx 2048) × 16 layers = 134 MB/tok against the 1.180 ms marginal = **~114 GB/s effective, ~6.7% of the box's demonstrated in-posture streaming class (~1.7 TB/s)**. This is not a bandwidth shortfall — it is per-launch **real latency** (36.9 µs/launch, vs the predecessor read's 33.0 µs on the same single-workgroup kernel class): the marginal wall the subtraction reads is the kernel's own latency, queue overlap cannot hide it. The named arm class confirms on 2.5: **the single-workgroup flash kernel's per-head geometry** (24 heads × hd 256 into 4 KV lanes; the split+combine pair dispatches 2/layer). Predecessor ceiling note ("real latency; the per-head geometry is the bigger (harder) lever") transfers as the CONFIRMED residual, not as numbers. Per the lease law + the routing row: this opens a REAL KERNEL CAMPAIGN — claim it only with a fresh window, screen in-posture first (occupancy-class arms owe an in-posture toggle-priced screen before any exclusive GOAT window).
- **R2 proj — overlap-bound → CLOSED.** Apparent 3.5 TB/s (2.35 GB/tok packed-weight read against 0.674 ms) exceeds the streaming class — the queue overlaps the GEMV pair and the weights are L2-warm; a kernel-efficiency arm prices ~0 in-posture (the Bench 1305 lesson verbatim). Consistent with the predecessor ceiling read: the F9 fused K+V merged form already consumed the proj-class lever.
- **R6 out_proj — overlap-bound → CLOSED.** Apparent 2.6 TB/s (62.9 MB × 16 / 0.389 ms) — same pipelining class.
- **R3 elementwise — launch-floor-bound → CLOSED.** 9.1 µs/launch across 64 byte-light dispatches (split + QK-norm + RoPE) is the per-launch dispatch floor (the Bench 1303 class), not a bandwidth lever.
- **R4 kv_append — latency-floor → CLOSED.** ~4 KB/layer append at 23.5 µs/launch is pure launch latency; no cluster lever exists.
- **R7 — vacuous-by-structure (see above); no verdict, no re-booking owed.**

## Family state after T1d (the i1262 lane's census map, complete)

Every T0-ranked family is now measured at the scored posture: gate_up (C1 ×2 negative), projection chain (Bench 1305 closure), ffn_down (Bench 1312 closure), dispatch floor (Bench 1303 refusal), **attention — OPEN at exactly one cluster: the flash decode kernel's per-head geometry** (this bench). The league bars rest on that campaign + the ai-1263 re-bout outcome.

## Honest disclosures

- The cell's test result line reads FAILED (the R7 guard); the harness tail calls it `INCOMPLETE-OR-VACUOUS rc=0`. Both names describe the guard refusal, not data loss — every row's numbers printed before the guard loop ran, and this adjudication consumes them. The bench number (1313) is the adjudication record, per the census-family precedent (Bench 1304's adjudication pattern).
- One-run cell (no ABBA — a census, not an A/B); the matched-depth method + the 0.0% bookend spread + the exact structural cross-check carry the confidence. The ~3% delta uncertainty class (the T1c bookend-bracket arithmetic) applies to the sub-cluster Δwalls; R5's 7.4%-of-ALL read is far above that class.
- The 114 GB/s effective figure prices the MARGINAL wall against full KV bytes; the flash kernel also reads q/gate vectors and writes the gated output (byte-light vs the KV read) — the kernel-bound verdict does not rest on the exact GB/s, it rests on the per-launch latency (36.9 µs) being flat at one launch's worth of work no matter the queue depth.
- bmo ran exclusive but immediately after a foreign cell (i1272 re-fire booked the next slot) — no poison flag, load quiet at run time per the rig log.
