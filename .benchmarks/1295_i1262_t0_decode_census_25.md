# Bench 1295 — Issue 1262 T0: the fresh per-stage decode census on Bonsai-2.5 (bmo) — the gate_up lever ranking and the read-side floor

**Status:** RECORD — T0 of [`.issues/1262_m5ultra_decode_focus_ctx2048_tg128.md`](../.issues/1262_m5ultra_decode_focus_ctx2048_tg128.md) EXECUTED + RECORDED (this file + the issue's Status line). The predecessor lever ranking is CONFIRMED with fresh 2.5 numbers; the T1 arm class is pinned: the ffn gate_up GEMV (28.0%, the top single stage), and the loop decomposition adds the read-side context the predecessor census did not carry.
**Date:** 2026-12-02 (run 06:22–06:24Z on bmo, job `d5c59401`, exclusive lane, exit 0)
**Session:** zed-d0979edf@amo (queued) → recorded zed-3ee5b1f2@amo, epoch 1796274820 (2026-12-03)
**Box:** bmo (M5 Ultra, the Apple league lane's silicon) — **PROVENANCE: power=AC Power load=1.42 swap=1299.94M canary=skipped powermode=0(auto) ane=ok** (bench_preflight PASSED at the census launch; the canary build was skipped — the swap warn line disclosed).
**Instruments:** `bench_763_decode_gpu_stage_decomposition` (the phase A/B/C/E subtraction census, `CARGO_TARGET_DIR=/tmp/i1262-t0`, release) + `issue1168_decode_loop_decomposition` (the P1/P2/P3 loop twins) — both tests `ok`, 57.55 s + 13.68 s.
**Model:** Ternary-Bonsai-2.5-27B-PQ2_0 (the league model; the re-bout baseline posture).

## The census (per-stage shares, dispatch-only + drain; ALL = 15.21 ms/token combined)

Phase A (synced baseline, per-token read, caches ON): **17.62 ms/token (56.74 tok/s)** — the incumbent sync-bound lane; bench_762's predecessor cross-check cell measured 31.58 ms/token (the 2.5 + 1146-stack + resident-era gains are visible in the instrument).
Phase B (dispatch-only floor): **wall 13.90 + drain 1.31 = 15.21 ms/token (65.73 tok/s)**, 1127 launches/token, effective swept bandwidth **310 GB/s** (the instrument's peak reference line is stale M3-Max text; on the M5 Ultra class this is ~39% of the box — the predecessor league row read 259 GB/s / 32%).
Phase C (stage subtraction; share = Δ vs ALL / ALL combined):

| rank | stage | combined ms | Δ ms | share | launches/tok |
|---|---|---|---|---|---|
| 1 | **ffn (whole)** | 8.20 | 7.01 | **46.1%** | 871 |
| 2 | **deltanet (whole)** | 10.23 | 4.98 | **32.7%** | 551 |
| — | **ffn_gate_up** (T1's stage) | 10.95 | 4.26 | **28.0%** | 1063 |
| 3 | **ffn_down** | 12.83 | 2.38 | **15.6%** | 1063 |
| 4 | **gdn_proj** | 12.85 | 2.36 | **15.5%** | 983 |
| 5 | gdn_proj_concat | 13.39 | 1.83 | 12.0% | 1031 |
| 6 | attention (whole) | 13.44 | 1.78 | 11.7% | 967 |
| 7 | gdn_outproj | 13.76 | 1.45 | 9.5% | 887 |
| 8 | gdn_prerec | 14.29 | 0.92 | 6.1% | 983 |
| 9 | gdn_out_gemv | 14.49 | 0.72 | 4.7% | 1079 |
| 10 | gdn_pre_betal2 | 14.52 | 0.69 | 4.5% | 1031 |
| 11 | input_norm | 14.58 | 0.63 | 4.2% | 1062 |
| 12 | mid_norm | 14.65 | 0.57 | 3.7% | 1063 |
| 13 | gdn_proj_dense | 14.68 | 0.54 | 3.5% | 1079 |
| 14 | gdn_out_rot | 14.70 | 0.51 | 3.4% | 983 |
| 15 | tail_lm_head | 14.82 | 0.39 | 2.6% | 1125 |
| 16 | gdn_recurrence | 14.87 | 0.34 | 2.3% | 1079 |
| 17 | ffn_rotate | 14.90 | 0.32 | 2.1% | 1063 |
| 18 | gdn_pre_conv | 15.01 | 0.21 | 1.4% | 1079 |
| 19 | ffn_swiglu | 15.06 | 0.16 | 1.0% | 1063 |
| 20 | gdn_out_zgate | 15.04 | 0.17 | 1.1% | 1079 |
| 21 | tail_norm | 15.21 | 0.01 | 0.0% | 1126 |

Additivity row: no-deltanet+ffn = 3.23 ms combined, Δ 11.98 ms = **78.8%** (the two whole stages own ~79% of the token — consistent with the predecessor's 77% class). Sum of individual deltas 32.22 ms/token (211.8% of ALL) — subtraction overlap, the instrument's disclosed residual class.

Phase E (attention substages, all small): proj 3.9% · attn_decode 3.7% · out_proj 2.1% · elementwise 1.4% · kv_append 0.4% · outer_norm −0.0%. The attention-chain census (T3's i1127 T1 arm) prices at ≤ 11.7% whole — NOT the next lever.

## The loop decomposition (issue 1168 T1b twins — the read-side context)

- **P1** (per-token sync twin): 17.662 ms/token total; split seams: set_input 0.001 + dispatch 2.281 + **read 15.359** — the read is **87% of the synced token**.
- **P2** (dispatch-only floor, one read per 20 tokens): wall 13.967 + drain 1.321 = **15.288 ms/token (65.41 tok/s)** — the enqueue-side dispatch is only 2.281 ms; the floor is NOT dispatch-bound.
- **P3** (sync every 2nd token): 16.408 ms/token ≈ floor + (P1−floor)/2 ⇒ **per-sync drain-refill** — the sync tax is the drain+read per sync, not a frequency curve.
- Box state line (DIAGNOSTIC, in-log): load 3.36.

## The lever ranking T0 pins (vs the issue's pre-registered expectation)

1. **ffn_gate_up 28.0% — CONFIRMED the top single stage** (predecessor triage read 28.1%). The T1 arm class stands: the gate_up GEMV. The arm must move the FULL token — the Bench-1181 a2 reading (field lane armed alone = parity at the scored posture) already prices a dispatch-class-only change at ~0; the win class is per-launch bandwidth (the 310 GB/s effective vs the box class), not launch count (the gate_up class owns ~64 launches/token = 2×32 layers, already minimal).
2. **ffn_down 15.6% + gdn_proj 15.5%** — the second-tier GEMV classes; any T1 arm mechanism that generalizes (the same kernel family) prices these as follow-on rungs in ONE lane rather than separate campaigns.
3. **The read-side mass (P1.read 15.36 ms of the 17.66 synced token)** — the resident decode lane (issue 1165, default-on macOS greedy) already reads past the per-token sync at the SCORED posture; this census instrument is the sync-bound twin by construction, so the 17.62/56.74 row is the incumbent comparison floor, not the scored posture's number. The scored-posture headroom is the P2 floor (65.4 tok/s) minus what resident still pays (drain-refill per its own read cadence).
4. attention (11.7% whole) — demoted from any near-term arm; substages all ≤ 3.9%.
5. Everything ≤ 6.1% — no arm class.

**T1 gate (pre-registered here, before any arm):** the arm's GOAT A/B runs at the SCORED league posture (bench_768 rows, resident default), never the sync-bound census twin; bit-identity G1 first; the pre-registered bars are the issue's (ctx2048 ≥ 1.00×, tg128 ≥ 1.00× vs the same-window opponent).
