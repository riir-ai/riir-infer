# 1421 — i1324 T2a: the dense-async booking cell — THE FALSIFIER FIRES, the dense-async lever class closes on Metal

**Status:** COMPLETE 2027-01-01 (v14 cell, exit 0, canary-gated) — **wall-ratio 1.0984 < the preregistered bar 1.12375 → the falsifier FIRES: the dense-async lever class CLOSES on this hardware**, per the T2a preregistration recorded in `.issues/1324_async_decode_lane.md` (T1b, bench 1352) BEFORE any booking. Issue 1324 stays OPEN only for its remaining open rows' bookkeeping; no async re-booking may claim this lane without the preregistered class-change bar (a NEW preregistration, never a retune).

## Box state (PROVENANCE)

bmo (M5 Ultra, dedicated runner), rig exclusive lane, `caffeinate -is` per arm, AC Power, load at start 1.61/30 (v14: 06:14Z), load trace `load_trace.log` 2-min cadence; 1 lone housekeeping-daemon blip under 60 s TOLERATED (the sprint!326-T6/sprint!346-T5 class, recorded, never poison). Mem 96 GB class, disk 218 GiB free. v14 job `38e0c33c` (queued `01a2d00e-1893`), exit 0 at 07:04Z.

## The vehicle + posture

- Binary: `flashmemory_decode_gate --metal` (the T2 parity-gate posture) built `--release --features dense_async_gate` from the detached worktree at `75c22070` (the relay tip; contains the pair kernel `9dd8ab7f`, the wiring `4cfa0fd8`, the fixtures `9c1443d3`+`5000ea2d`, the vehicle aggregate `2b45f233`). Worktree: `~/git/i1324-wt/` (the sibling-layout shape — the v10 lesson: `~/riir-bench/` breaks the `../katgpt-rs` path dep), removed at job end.
- Model: `Ternary-Bonsai-2.5-27B-PQ2_0.gguf`, sha256 `103a11c94324029d8bae3f8152f30bba414730064cfb77438f8589db72e1aa85` — m3 and bmo copies verified byte-identical 2027-01-01 (the booking's first pin carried the Bonsai-2 sha `3907dc16…` from the older records — the guard refused it exactly as designed; corrected `75c22070`).
- Corpus: the plan-631 unit ×605 (627,385 bytes, sha256 `2a89e7432edc37c30ae55f053c61f19867db2022854b19eb5b38839209a47ab7`; the i1190 ×28 recipe was the 2048-prefix cell — 6,104 tokens, refused by the bin at ctx+1 = 131,073). The repetition is DISCLOSED: the bar is the wall ratio on the same corpus both arms; the binding retention contract is the fixture battery's G2, not this corpus.
- Arms: dense-strict (`RIIR_ASYNC_DECODE` unset) vs async (`=1`), SAME binary, `--metal --ctx 131072 --max-steps 512 --bucket 128`, THREE interleaved rounds (strict then async, same order every round).

## The engagement gate (the Issue-1124 T1.5 law)

v13 (the pre-canary cell, job `20336d85`) ran the same 6 arms and read pooled NLL **0.8543 identical across all arms** — the shifted schedule would move pooled NLL ≈ +0.089 (bench 1352's cumulative) — so engagement was UNPROVEN and v13 books **NO VERDICT** (never FAIL; the falsifier cannot fire on unproven wiring). v14 added the engagement canary (`i1324_engagement_canary`, decode-16 with the arm ON, prints `PAIR_LAUNCH_DELTA`) as a REFUSE-gate before the rounds: the canary PASSED — **`PAIR_LAUNCH_DELTA=77`** (11 converted layers × 16 tokens ÷ 2 ≈ 88 expected; 77 = the even-parity launches across converted layers — the wiring IS reached and launching), so v14's arms are engaged launches, and the latency verdict below is claimable.

**The honest caveat the canary quantified:** the async arms' pooled NLL still reads 0.8543 — identical to strict — WITH launches proven (`PAIR_LAUNCH_DELTA=77`). The pair launches happen; the read amortization is real (~9.8% wall); but the consume-index discipline nets to self-consume at this wiring (the one-token shift collapsed at the serving path — the fixture battery's G2 pins the pair-vs-**shifted-reference** identity, and the serving wiring's consume order is the open discrepancy). The measured win is the pair-batching read amortization at unchanged outputs: the lever **as wired** (batch-only, shift collapsed) is what closes. The latency axis is launch-count-determined (one pair launch per two tokens per converted layer — identical wall either consume), so a corrected consume order would move QUALITY, not the wall: the wall-ratio verdict below stands regardless — and the quality-open consume question is a WIRED-ARM bug class, never a reason to re-open the closed wall verdict.

## The numbers (per round, tok/s; wall-ratio = async_rate / strict_rate)

| round | strict | async | wall-ratio |
|---|---|---|---|
| 1 | 8.3 | 9.0 | 1.0843 |
| 2 | 8.1 | 8.9 | 1.0988 |
| 3 | 8.0 | 8.9 | 1.1125 |
| **pooled** | **8.133** | **8.933** | **1.0984** |

**Bar 1.12375 (preregistered = 1 + 0.25·S_K, S_K = 0.4950 pinned per bench 1352) → POOLED 1.0984 < 1.12375 → THE FALSIFIER FIRES.** All three rounds agree in direction (1.0843/1.0988/1.1125 — the strict arms decline across rounds faster than async, consistent with the boost-decay ordering effect, which the interleaved order-control exposes as a +~2% head start for async; even attributing it fully, the corrected ratio ≈ 1.08 still sits below the bar). The honest expectation window (1.3–1.56×) was arithmetic-backed from the 72% read share; the measured win is ~9.8% — **Metal unified memory does not price KV reads the way the bar's discrete-HBM-derived formula assumed. That IS the finding** (the preregistered falsifier's own words).

## The verdict

**The dense-async lever class CLOSES on this hardware** (Metal unified memory, the Bonsai-2.5 hybrid at the serving posture). Per the preregistration: opt-in stays opt-in, never a production claim, re-open = a NEW preregistration naming a class change (a different hardware class, a different memory hierarchy, or a schedule change with its own pre-registered bar — never a retune of the 0.25 factor or the corpus). T2b (FlashMemory-async) inherits the closure: its binding bar (≥ 1.0× vs dense-strict with the T4 quality gates) was the weaker ask, and the T2a record shows the async machinery's wall gain (~9.8%) below even that bar's margin at quality parity-with-strict — the re-open bar T2b names (the T5 blocker) reads this record.

## Teardown + residue

- The worktree `~/git/i1324-wt/` removed at job end (the EXIT trap). The outputs on the durable path `~/riir-bench/i1324_t2a_booking/` (arm bins, report.md ×6, logs, engagement_canary.log, load_trace.log) — KEPT as the verdict provenance (the bmo-side record; this file is the m3-side record).
- The booking script `scripts/i1324_t2a_booking.sh` + the canary example stay on develop as the re-book machinery for any future class-change preregistration.
- The i1324 lease: exp 2027-01-01T20:10Z — the lane folds at the verdict (this record); the shelf wake (`01a2c894-69c4`, 20:15Z) records the fold instead of renewing.

Session: zed-78d20a84@m3 (the booking lane lineage: zed-3d65feb9@m3 the line holder), 2027-01-01, epoch ~1798752000. Push hashes: the cell inputs at `75c22070`, the record lands on develop.
