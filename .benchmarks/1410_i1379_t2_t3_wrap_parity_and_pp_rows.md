# Bench 1410 — i1379 T2/T3: real-file wrap parity + the pp512/pp2048 prefill rows (both rigs)

**Date:** 2026-12-29. **Lane:** Issue 1379 (batched prefill for the muse_glimmer GPU forward), lease `riir-infer-1365@amo` (renewal 2). **Feeds:** 1375 T4 re-fire rule 3 (the retarget review's prefill row).

## The cell

`crates/riir-infer-gpu/examples/i1379_puli_prefill_cell.rs` (`593d1041` CUDA, `720a71da` Metal — identical modulo one removed unused import), release, real file **Loyal-Puli-1.5-30B-PULI_T1.gguf** (sha256 `395d1796…108b650` — same-file comparability with bench 1390 and the i1371 quality cells; 4090 copy `D:/tmp/models/`, bmo copy `~/models/puli30b-1.5-t1/`).

1. **T2 — the wrap parity (forced-input bit gate):** the stepped reference consumes N=2304 tokens one `step` at a time and records its next two greedy tokens; the batched run ingests the same 2304 through `prefill` (18 clean 128-chunks — the chunk law never crosses the SWA-2048 wrap; positions 2048..2304 attend over the wrapped ring, their history slots written in the first pass) and must reproduce the same two tokens from the same forced inputs.
2. **T3 — the rows:** pp512 and pp2048 ingestion, batched `prefill` vs the stepped incumbent, best of 3 (wall around the ingest, upload included).

## T2 — PASS on both backends

| run | rig | result |
|---|---|---|
| CUDA | 4090 exclusive, job `01a2c120-5394` exit 0 | `wrap parity n=2304: stepped 32393 ms, batched 16287 ms — 220/220 and 29/29: PASS` |
| Metal | bmo exclusive, job `7238d31c` exit 0 | `wrap parity n=2304: stepped 56687 ms, batched 25994 ms — 220/220 and 29/29: PASS` |

The fixture gate leg was already green on both backends (Metal `0cf7ce67`, CUDA `ae14c319` — seam 26 past sliding_window 18). The real file at production shapes (52 L, d=6656, GQA 32/2, n_ff=19968, SWA 2048 pattern-4) exercises the B=128-chunk decomposition and the across-chunk ring handoff — bit-identical to stepping on both. **T2 COMPLETE.**

## T3 — the rows

| row | batched | stepped incumbent | speedup |
|---|---|---|---|
| CUDA pp512 | 2.941 ms/tok (**340.1 tok/s**) | 11.152 ms/tok (89.7 tok/s) | **3.79×** |
| CUDA pp2048 | 3.077 ms/tok (**324.9 tok/s**) | 13.730 ms/tok (72.8 tok/s) | **4.46×** |
| Metal pp512 | 10.882 ms/tok (**91.9 tok/s**) | 15.837 ms/tok (63.1 tok/s) | 1.46× |
| Metal pp2048 | 11.179 ms/tok (**89.5 tok/s**) | 21.567 ms/tok (46.4 tok/s) | **1.93×** |

**Box state:** CUDA = 4090 exclusive lane (the job's tolerated-blip discipline; release profile). Metal = bmo M5 Ultra, AC, 347 GB free — **with the shared GRPO pilot (`ed27d202`, p767 T3b) running concurrently** (the bmo exclusive lane overlaps shared jobs): the timing rows are **PROVISIONAL**, disclosed; the wrap parity is load-invariant and stands regardless. A quiet-window re-run upgrades the Metal rows; the 0.08×-of-bar adjudication below is insensitive to it.

## Adjudication — the routes close honest at driver-real, per the lane's own forecast

Against the 1375 T4 rule-3 HARD bars (CUDA pp2048 ≥ 4033 tok/s — riir-ai Bench 1179; Metal pp2048 ≥ 1151.23 tok/s — the league m5ultra 12-03 row):

- **CUDA: 324.9 = 0.08× of the bar.** **Metal: 89.5 = 0.078× of the bar.**
- This is exactly what the lane's T0 arithmetic forecast: *"the pp2048 arithmetic says R1-class reads alone land ~200 t/s vs the 4033 bar; the integer-exact mma dots are the only route to the bar."* The measured 324.9/89.5 confirm the class (the R1 b-column gemv reads amortize the WEIGHT-READ cost — the driver e2e is dominated by the per-window f32 fold epilogue the reads cannot remove).
- **The record for the review: prefill counts NOT MET on the R1 engine, both rigs — by the pre-registered forecast, not a surprise.** The batched-vs-stepped context is a real win (4.46× / 1.93×) and the stepped incumbent rows are now on record for the first time.
- **The route to the bar is unchanged: the v2 exact-mode mma engine** (CUDA: the shipped `gemm_ternary_i8_mma_v6_src` body with the PULI_T1 trits expanded losslessly to `gain·(x−1)` i8 straight into the smem tile + the decode-identical exact window-sum epilogue; integer sums are order-free, so bit-identity holds BY CONSTRUCTION). Its T0 ceiling estimate (~29k t/s primitive rollup at B=128) holds ~7× margin over the bar; the estimate rule cleared the real-kernel build. Metal R2 stays CLOSED (the f16 matmul2d route cannot meet the bit gate — the driver-level closure in the issue).

## What the review gets

1375 T4 rule 3 re-fires on this record with: T0 probe prices (R1 CUDA 3.27× / R2 est 4.88× kernel-level), T1 both backends landed with the shared gate green, T2 bit-identity proven at production shapes, T3 driver-real rows both rigs (0.08× of bar, per forecast), and the v2 mma engine as the buildable next lever with its estimate margin. The lane continues on the v2 phase under the renewed lease.
