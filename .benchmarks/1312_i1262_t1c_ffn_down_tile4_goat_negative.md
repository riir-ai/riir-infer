# Bench 1312 — i1262 T1c: the tile-4 ffn_down twin's GOAT A/B at the scored posture

**Verdict: MEASURED-NEGATIVE — the arm is adjudicated OUT at the scored posture (2026-12-09T02:4xZ adjudication, zed-63f8e035@amo, of the 2026-12-08T01:45Z cell).** The screened −16% per-launch isolated win (Bench 1306's census predicted transfer: the marginal read was kernel-bound, 494 GB/s = 29% of class) prices **+1.10% wall / −1.08% tok/s at the full decode posture — the arm LOSES**. Per the demote law: NO code change; the arm stays promote-only default-OFF (`RIIR_FFN_DOWN_TILE4`), the incumbent (residual-fused build at the staging site, tile-8 class) byte-identical; the tile-16/32/2 + wordpair-f16 twins stay in-tree as dormant screen assets (the Issue-650/764 precedent).

## Cell

- Harness: riir-ai `crates/riir-gpu/tests/i1262_ffn_down_tile4_goat.rs` (the C1 ABBA pattern: one process, one model load, `set_ffn_down_tile4` toggled between legs, 4 ABBA pairs, ctx=512 prefill + 128 greedy tokens, Bonsai-2.5-27B-PQ2_0, resident-default lane). The arm + seams: riir-infer `acb4f20b`.
- Booking: amo exclusive window (durable log `~/riir-bench/i1262-t1b/goat_ffn_down_20261208T014545Z.log`; a first booking same night SKIPPED vacuous on a missing model path and was refused by the script's COMPLETE-marker guard — the 6482a6ba lesson holding).
- **PROVENANCE (quoted from the log):** `2026-12-08T01:45:45Z host=amo … No thermal warning level … No performance warning level … load=: 0.82 1.91 4.43` — a quiet window, **no rig poison flag** (unlike the concat GOAT's ×1: this read needs no one-sided rule).

## Guards (all green)

- **Engagement seam**: armed warm-up counter 0 → +8192; every ON leg +8192 exactly (64 GEMVs/tok × 128 tokens — the census launch arithmetic, exact).
- **G1 in-situ**: OFF walk == ON walk bit-identical; walk FNV `bf857f0207d83ef0` (ctx=512, n=128) — the fleet-standard scored-posture pin, matching the C1 GOAT and the Bench-1305 cell.
- 4 ABBA pairs, one load, no state leaks.

## Numbers

| | wall/leg (4 pairs) | tok/s |
|---|---|---|
| OFF (incumbent) | 2.2452 / 2.3335 / 2.3859 / 2.3878 s | 53.65 |
| ON (tile-4 twin) | 2.3546 / 2.3696 / 2.4120 / 2.4122 s | 53.07 |

Delta: **+1.10% wall (−1.08% tok/s)** — the ON legs are tight (2.3546–2.4122) and consistently above every OFF leg but pair-0's low outlier; the direction is unambiguous at ~2.7× the census bookend spread class.

## The physics read — the transfer rule sharpens again

Bench 1306's census gate PASSED (kernel-bound marginal: 45.4 µs/launch floor, the removed stream at 29% of streaming class — exactly the shape that predicted isolated screen wins transfer, unlike concat's overlap-bound leg). The screen delivered −16% isolated (32.8 µs vs the shipping kernel's own 36.5 µs re-base, G1 bitwise ×8). At the scored posture the win INVERTED. The mechanism: tile-4 quadruples resident threads (65K → 262K); on an isolated instrument that is pure parallelism, but in the scored posture's pipelined queue the extra occupancy contends with the CONCURRENT neighbor dispatches — the same pipelining-confound class Bench 1305 named for concat, now measured on a leg the census called kernel-bound.

**Sharpened rule (third form):** the in-posture marginal census (Bench 1306's method) remains the admissible GATE, but a kernel-bound gate read does NOT certify transfer for occupancy-changing arms — the census removes the launches and reads the marginal wall; an arm that changes the launch's footprint (threads/registers) changes the overlap structure the marginal read holds fixed. The GOAT at the scored posture stays the only promotion authority; an occupancy-class arm additionally owes an in-posture A/B-priced screen before any exclusive window is spent on a full GOAT (the tile-4 GOAT cost ~30 min to learn what a 30-s in-posture toggle leg would have shown).

## Lane state after this record

Every T0-ranked family is now measured at the scored posture on this stack: gate_up (C1, negative ×2 cells), projection chain (T1b: fused-split −4.5% refusal, ICB replay 1.53× refusal, tile-4 +0.01% dead flat, wordpair +32%, split-K walk-pin-refused by design, census R2 dense leg 2.7% near-noise), ffn_down (T1c: tile-4 +1.10%, wordpair-ILP +32% screen, tile-16/32 refuted +76%/spill, split-K by design), dispatch floor (T2 ICB: 1.53×/dispatch, break-even infinite). **The remaining untried family is attention (11.7%: proj 3.9 + attn_decode 3.7 + out_proj 2.1 + kv_append 0.4)** — a new census-gated campaign per the sharpened rule (in-posture marginal census FIRST, occupancy-class arms screened in-posture before any GOAT booking). T4 scoring: the incumbent is byte-identical (every landed arm is promote-only default-OFF), so the scored posture is unchanged — the league hold gates (ctx2048 1.0035× / tg128 0.9254×) rest where the ai-1263 re-bout left them.
