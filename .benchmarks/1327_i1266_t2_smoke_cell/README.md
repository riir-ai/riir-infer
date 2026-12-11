# Bench 1327 — i1266 T2 smoke cell (the census runner's first real-pin run)

- **Posture:** amo, release, --features loop_census, 1 prompt × seq-len 8 × steps 4 × γ1-4, NO provenance (bench_preflight REFUSED at load ~10-25 — the timing columns are null; the verdicts are acceptance statistics, load-insensitive)
- **Pin:** NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf blake3 f946e530236859ff…, sha256 96080be4…660e0 == the BASE_MODELS pin (T0c)
- **Receipts (both TRUE, bit-identical):** lens ≡ plain final logits; exit_4 ≡ full logits at every position
- **Census:** a_sampled=[0.555, 0.756, 0.784, 1.000] (depth-4 TV exactly 0 — the lens premise's own truth), greedy_agree=[0.500, 0.750, 0.750, 1.000], k-gate mean 2.75 max 4; schedule grids pick d<R (the d=R vacuous candidate is excluded runner-side)
- **Arms (the falsifier's first live read, 1 prompt — NOT a deciding cell):** greedy |Δ| 0.167/0.250/0.306/0.583 (REPORTED — the issue pre-registers no greedy bar); sampled γ=1 bar_mean|Δ|=0.1121 FAIL (verdict typed, disclosed), γ≥2 UNDECIDABLE — the long-stream capture's lazy judged set is not round-major (the smoke exposed this; the arm was redesigned to single-round runs with exact per-pair indicators, landed in the same commit)
- **Deciding cell:** booked bmo 01a262f0-916e (3 prompts × γ1-4 × 24 runs, steps 12) — the bars adjudicate THERE, never here

- Session: zed-21db7bc4@amo, 1796928826 · rows.jsonl = the raw run

## Addendum 2026-12-11 (the deciding-cell arc)

- **T3 r1 (bmo `01a26379-fae2`)** ran 3 prompts × γ1-4 × 24 single-round runs + greedy arms to completion on the restored GGUF, but its verdict lines are **SUPERSEDED — never fold them**: the bar was priced off the 8-position census mean while the single-round arm judges the LAST prompt position's readout (the population mismatch: p0's depth-1 TV hits 1.0 at the last position while the mean read 0.4455 → predicted 0.555 vs measured 0.000).
- Two runner fixes landed from r1's fold pass: the header format string's missing outer `}` (`29b2c605` — rows.jsonl line 1 was unparseable; the 23 data rows were always clean) and the last-position predictor (`2defaf74` sampled + `77e54fde` greedy; γ=1 smoke reconciles 0.0004-vs-0.000 / 0.9998-vs-~1.0).
- **T3 r2 = the deciding cell** (bmo `01a26479-13e1`, worktree `77e54fde`): same shape, corrected predictor. Its verdict lines are the record; this cell's own numbers above stay as the T2 receipts evidence.
- Raw r1 rows preserved: amo `/tmp/kr1266-decide-rows.jsonl`, bmo `/tmp/i1266-decide-cell/`.

## Addendum 2 — T3 r2 partial (2026-12-11, bmo `01a26479-13e1`)

r2 ran p0+p1 to full arms at the corrected predictor before the 4h timeout cut p2 (contended CPU — the s264/s377 exclusives own the box; decode ~5× slower; the est needs the quiet-window, not a bigger number). **What r2 DECIDES (2/3 prompts × full arms, plus p2's census + γ=1 greedy):**

- **The last-position predictor reconciles at depth 1 on EVERY prompt**: p0 0.0004 predicted vs 0.000 measured (24/24 single-round rejects), p1 bar|Δ|=0.0064 PASS, p2 γ=1 greedy 0.000-vs-0.000. The 12-10 population mismatch is closed — where the census and the arm price the SAME row, the instrument is exact.
- **Depth ≥ 2 bar verdicts are structurally degenerate in the single-round design, not evidential**: with accept@0 < 1 the ladder conditioning leaves positions 1+ unjudged (p0: judged=[24,0,0,0]; p1 d=2/3: [24,24], [24,24,24] with measured 1.0 vs pred 0.952/0.957 — FAILs by 0.048/0.043 against the 0.03 bar, honest near-misses), and p0's d=2..4 FAILs compare a depth-γ predictor against position-0 acceptance (cross-population by the run's own structure). Verdict: **the single-round instrument prices depth-1 acceptance exactly; γ-ladder pricing needs the long-stream conditioned design — a fresh pre-registration, never a retune.**
- **The discrimination arm**: `tv_beats=false` in every row — the Pinsker KL bound matched 1−TV per-pair everywhere (identical deltas); typed UNDECIDABLE-claimed per the two-arm law. The genuinely-new claim does not fire on this cell.
- r2's p1 rows are the bar's honest near-misses (0.0429/0.0481 vs 0.03) — real evidence, disclosed, never pooled with p0's structural rows.

**Net: REPORTED-NEGATIVE for the schedule-pricing claim as instrumented; the depth-1 exactness + the k-gate census stand as the trigger-(3) feed. Raw rows: amo `/tmp/kr1266-r2-rows.jsonl`, bmo `/tmp/i1266-decide-cell2/`. No r3 — the ladder design change is a future lane's pre-registration.**
