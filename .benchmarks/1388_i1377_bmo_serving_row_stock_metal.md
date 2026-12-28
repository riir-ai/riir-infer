# 1388 — i1377: the bmo serving latency row (stock-Metal arm) + the fork-Metal dense-load finding

**Status:** RECORD — the 1377 acceptance row ("a bmo-measured latency row exists
before any latency claim is quoted"). Companion to [1382](1382_i1377_icon_service_cell_smoke.md)
(the amo CPU honesty row) and [1365-T4](1365_i1365_t4_puli_reference_cells.md)
(the bmo reference cells this row reproduces). NON-SCORING for any league
purpose — the 1365-T4 law carries over verbatim. NAL attribution: Loyal Puli
30B by Loyal (paulccg's Q4_K_M conversion). Session: seal-tactics@amo, epoch
2026-12-28, job `01a2bbdc-dc67-75f3-a1a8-9de2b4e07201` (bmo, Exclusive lane,
notify ack `01a2bbdf`).

## Posture

- bmo (M5 Ultra, runner rig), Exclusive lane, exit 0, 2026-12-28T08:55:45Z.
  Load after: 3.55/4.13/4.34 (the runner's lane tail, not this job's). The rig
  referee TOLERATED 2 lone housekeeping-daemon blips < 60 s (the sprint!326
  T6 / sprint!346 T5 macOS spike class) — recorded, never poison. AC power,
  96 GB RAM, 321 GiB free at the work dir.
- Model: `Loyal-Puli-1.5-30B-Q4_K_M.gguf`, 19,246,222,336 B — **survived on
  bmo since the Dec-24 T4 cells** (done marker 2026-12-24T16:43Z), so no
  re-download; the digest question resolves by reproduction (the stock build
  loads it and reproduces T4 byte-class rows, below).
- Invocation: `llama-bench -m <gguf> -p 512,260 -n 128,2048 -t 8 -r 3`
  (llama-bench pairs into pp-only and tg-only rows), Metal `MTL,BLAS`,
  `recommendedMaxWorkingSetSize` 83,494 MB, residency sets on.

## Rows — stock build (`version: 1.2.0-dev (build 1, commit 5f85959)`, `ggml : add HGGC backend (#34899)`)

| test | t/s |
|---|---|
| pp512 | 1192.10 ± 3.21 |
| pp260 | 800.23 ± 0.94 |
| tg128 | 50.08 ± 0.01 |
| tg2048 | 44.91 ± 6.71 |

- **T4 reproduction:** pp512 1192.10 vs T4's 1189.65/1189.42 and tg128 50.08
  vs 49.51/49.56 — within noise four days later on a different build pin, so
  the file identity question is closed by reproduction (the Dec-24 file is
  the same one T4 measured).
- **tg2048 spread disclosure:** ± 6.71 (~15%) — long-decode rows are the
  blip-exposed class (the two tolerated daemon spikes land inside them);
  tg128's ± 0.01 is the quiet-window figure. Quote the 2K row with its band.

## The serving claim (honest form)

The icon cell's real shape is prefill ≈ 260 (the pinned style contract +
subject) then decode up to max_new_tokens (the SVG class, 1–2K):

- prefill: 260 / 800.23 ≈ **0.33 s**
- 1024 tokens: between the tg128 (50.08) and tg2048 (44.91) rates → ≈ **22 s**
- 2048 tokens: 2048 / 44.91 ≈ **45.6 s** → ≈ **46 s with the prefill**

So 1382's pin — "a 1–2K-token SVG ≈ 20–40 s class (a benchmark, not a
promise)" — resolves MEASURED: the 1K end is ~22 s (inside the estimate),
the 2K end is ~46 s (ABOVE it). The claim to quote anywhere (068's gate,
the service config, any user-facing copy) is **~22 s at 1K / ~46 s at 2K
m5-class Metal**, never the unqualified "20–40 s".

## Finding — the fork cannot serve the dense class

The planned fork arm (`i1365-t4/fork`, `version: 0.4.1-dev (build 11069,
commit 1737ee5ff)`) failed at model load on the same file:
`llama_bench: error: failed to load model '…/Loyal-Puli-1.5-30B-Q4_K_M.gguf'`.
The fork tree CARRIES the muse-glimmer arch (llama-arch.cpp:76 +
`src/models/muse-glimmer.cpp`) and its HEAD commit is conversion-side
("Converter: name the GGUF after the pack format") — so the gap is in the
fork lineage's dense loader path (it was built for the PULI_T1/type-43
line), not a transient. Consequences:

- **The v1 serving arm is stock llama.cpp Metal** (the build above), not the
  fork. The 1382 posture decision's "fork arm" wording is corrected by this
  record: the fork is the TERNARY arm only (v2's CPU/CUDA lane, T3/T5), and
  1365-T4's dense rows were already stock — this row keeps that division
  consistent.
- The 1377 acceptance is satisfied by the stock-Metal row above.
- Root-causing the fork's dense-load gap is v2-lane work (1370/1371), never
  v1's — filed here as a finding, not an issue.

## Box state (PROVENANCE)

bmo Exclusive, exit 0; job log
`/Users/katopz/.agent-mail/jobs/logs/01a2bbdc-dc67-75f3-a1a8-9de2b4e07201.log`;
row file `/Users/katopz/i1377-row/row.md` (build pins printed inline).
Blip tolerance per the rig referee (2 rows, recorded). Uptime 1d11h at
fetch. No GPU exclusivity claim owed (Metal shared with nothing — the box
was Exclusive).

## Reproduce

```
ssh bmo 'cd /Users/katopz/i1365-t4 && stock/build/bin/llama-bench \
  -m models/Loyal-Puli-1.5-30B-Q4_K_M.gguf -p 512,260 -n 128,2048 -t 8 -r 3'
```
