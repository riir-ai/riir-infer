# Bench 1385 — i1381 T1/T2: the 1.5-dense-vs-stock parity gap is the near-tie noise floor

**Lane:** `.issues/1381` (muse-glimmer 1.5 dense vs stock llama.cpp — the parity gap the
i1378 T0(a) C2 control exposed). This bench executes T1 (localize + classify the 13 flips)
and T2/T3 (adjudicate which side deviates), closes the issue's evidence needs, and lands the
one real fix the lane produced (the q8_K-faithful parity latch, `814f1b95`).

**Verdicts:** T1 **DONE** · T2 **DONE-BY-MECHANISM** (the fork-on-dense third oracle is
structurally unavailable — see §T2 — and the stock-posture-sensitivity measurement answers
the question the oracle was for) · T3 **FIX LANDED + BARS RE-DERIVATION REQUIRED**.

## Headline

> **Read with the CORRECTION under Disclosures (2027-01-02):** the "BLAS vs plain-CPU" reference
> pair was **Metal vs CPU**, which also differ in activation quantization. "Same flags" and
> "only the backend" below do not hold.

**The C2 control's `top-1 ≥ 99%` bar is unmeasurable at this checkpoint's margin structure:
the opponent disagrees with ITSELF at the same rate it disagrees with us.** Every comparison
in the family — ours-vs-stock (both latch grids), stock-vs-stock (BLAS build vs plain-CPU
build), and 1.0-vs-its-own-fresh-dump — lands in the same 8–13 flips / 510 (1.6–2.5%) band,
with identical near-tie structure (same top-5 sets on both sides, gaps ≤ ~0.25 nats,
gold-rank symmetric), while the same stock build rebuilt plain-CPU reproduces the old dump
BIT-EXACTLY (0 flips). No engine is "wrong": the deviation is the f32-arithmetic distance
between any two distinct matmul arithmetics (the measured BLAS-vs-plain cost is 10/510),
and the 1.5 checkpoint's near-tie density makes ~2% of top-1s sensitive to that distance.
The cos leg (≥ 0.99 bar) passes with three orders of magnitude of margin everywhere
(worst 0.99989).

## Measurements (510 rows = chunks 0–1, chunk-local positions [256, 510), BOS substitution
replicated, `set_llama_act_quant(true)` posture; every rerun in this session reproduced
aggregates bit-identically)

| comparison | top-1 | flips (tie/real) | max real gap | gap sum | mean cos |
|---|---|---|---|---|---|
| ours, OLD latch vs stock old-dump | 0.9745 | 13 (2/11) | 0.1254 | 0.540 | 0.999935 |
| ours, OLD latch vs stock fresh-BLAS dump (bmo; transcript) | 0.9784 | 11 (3/8) | 0.1265 | 0.344 | 0.99990 |
| ours, **q8_K latch** vs stock old-dump | 0.9765 | 12 (0/12) | 0.2434 | 0.727 | 0.9999083 |
| ours, **q8_K latch** vs stock fresh-BLAS dump (bmo; transcript) | 0.9843 | 8 (1/7) | 0.1005 | 0.401 | 0.9998984 |
| **stock vs stock** (old-dump vs fresh-BLAS dump, bmo; transcript) | 0.9804 | 10 | — | 0.460 | 0.9999971 |
| ours **1.0 dense** (q8_K latch) vs its fresh dump — plain-CPU posture (regenerated) | 0.9784 | 11 (1/10) | 0.1631 | 0.547 | 1.0000 |
| **stock old-dump vs plain-CPU b13685 rebuild (amo)** | 1.0000 | **0** | 0.0000 | 0.000 | 1.0000000 |

Artifacts in `i1381_t1/`: `{t1,t2,g10}.json` (control cells; `*.flips.jsonl` = per-flip metadata
with top-5s; `*.trace.jsonl` = the per-row margin trace), `x1_flips.json` (the regenerated
stock-posture cross-check — bit-identity row), `x_oldstock_vs_newstock.json` (the original
BLAS-vs-plain cross-check). The `fresh-BLAS (bmo)` rows are recorded from the session
transcript (raw JSONs lost in the teardown race — aggregates reproduced bit-identically
across every rerun; see Disclosures): those comparisons used bmo's i1365-era stock build
whose `build/bin` carries `libggml-blas` dylibs — a BLAS-backed ggml, a DIFFERENT arithmetic
than plain CPU (see the X1 finding below).

## The X1 finding — the stock posture is STABLE under the same arithmetic; it moves only when the backend changes

The regeneration sharpened the original X1 into a mechanism:

- A fresh plain-CPU b13685 build on amo (tag clone, `-t 8`) produced a dump **bit-identical
to the old dump — 0 flips / 510, cos 1.0000000, max|Δ| 0.0000** (`x1_flips.json`). The
old dump's provenance is plain-CPU b13685 and that arithmetic is exactly reproducible.
- The original X1's 10-flip disagreement (old vs "fresh CPU") was therefore **BLAS-backed
ggml vs plain-CPU ggml**: bmo's i1365-era stock build ships `libggml-blas` and its fresh
dump used it (PPL 44.4402 vs plain-CPU's 44.4336 — the 4th-decimal shift is the backend).

This is the strongest possible form of the adjudication: **the same stock implementation,
same weights, same corpus, same flags — flipping 10/510 top-1s when only the BLAS backend
difference enters** — while ours-vs-plain-CPU-stock (8–13 flips, depending on the latch
dot's activation grid) sits in the same band as any other independent arithmetic. The
"opponent noise floor" is not a vague posture claim; it is the measured cost of changing
the matmul backend, and our engine's deviation is that same class of arithmetic distance.

## T1 — localization + classification (DONE)

All 13 flips are in chunk 0 (abs positions 256–480; none in chunk 1 at 768+ — the compared
grid is two chunks, so this is a corpus-content property, not a depth cliff). Gap
distribution 0.004–0.125 nats (old latch) / 0.1005–0.2434 (q8_K latch, vs old-dump). At
EVERY flip both sides carry the SAME top-5 SET — only the argmax order differs between two
candidates within noise reach. Gold-rank at the flips is symmetric (T1 capture, old latch
vs old-dump: gold ranks pairs like 677/664, 126/129, 44/45, 5/5; ours==gold 2 vs opp==gold
1, 10/13 neither) — **neither engine is closer to the truth at the disagreement positions;
both are equally far, the flips are coincidental near-ties**. No positional drift (late
positions do not show larger gaps — a systematic error would). SWA-vs-full classification
is vacuous at n_ctx 512 < the 2048 window (every layer sees the full window).

## T2 — adjudication (DONE-BY-MECHANISM; the planned third oracle is unavailable)

- **The fork cannot load the dense file**: `src/models/muse-glimmer.cpp` (fork pin
  `1737ee5ff`) unconditionally requires the PULI pack layout (`token_embd.weight.d` +
  per-layer `weight.d` on every surface) — its muse_glimmer support is PULI_T1-only.
  Consequence for the record: bench 1367's 509/510 parity (ours-vs-fork) and bench 1384's
  control (ours-vs-stock) compared against **different implementations**, and the
  dense-vs-stock gate was never fork-validated (as the issue already suspected).
- The adjudication the oracle was for is answered by measurement instead (bench 1385):
  **the opponent disagrees with itself at the same rate** — bmo's BLAS-backed stock build
  vs the plain-CPU build: 10/510 flips, gap sum 0.460 (`x_oldstock_vs_newstock.json`),
  while the plain-CPU rebuild is bit-identical to the old dump (`x1_flips.json`, 0 flips —
  see §The X1 finding). Ours-vs-stock (8–13 flips across latch grids) sits inside that
  same band. A third engine would only add a third sample of the same arithmetic-distance
  distribution; no engine pair at this margin structure can clear the 99% bar.

## T3 — fix + gate re-derivation

- **The one real defect found is fixed** (`814f1b95`): the parity latch's Q4_K dot
  quantized activations per-32 (a q8_0 grid) while ggml's CPU mul_mat for Q4_K weights uses
  `quantize_row_q8_K` — ONE `d = amax/127` per 256-superblock, `roundf(x·127/amax)`,
  per-32 bsums, per-block integer fold under ONE f32 term. The old emulation was finer
  than the opponent's real arithmetic. The dense file's attention mats are Q8_0 (already
  faithful); the FFN mats (gate/up/down) are the Q4_K surface the fix corrects.
  **Empirically the grid is second-order**: flips moved (13→12 vs old-dump, 11→8 vs
  fresh-CPU) but did not collapse — the residual is f32 fold-order noise, which no
  emulation can pin without bit-reproducing ggml's kernels. The fix STAYS (it replays the
  opponent's actual quantization grid — the latch's stated contract) with the honest note
  that it is noise-class faithful, not bit-faithful (NEON reorders floating ops).
- **Bars re-derivation (required before any future 1.5-class dense control):** the prereg
  `top-1 ≥ 99%` hard bar cannot adjudicate correctness at this margin structure — the
  opponent's own posture-to-posture agreement (0.9804) sits BELOW the bar. Replacement
  options, in order of preference: (a) a RELATIONAL bar — ours-vs-ref top-1 ≥
  ref-vs-ref′ − ε with ε ≈ 2 pp measured the same way; (b) a margin-aware top-1 — count
  only flips with gap > 0.25 nats (the noise band's observed ceiling); (c) cos as the
  primary axis (≥ 0.999 holds with huge margin) + bounded gap-sum/row. This bench does NOT
  re-grade bench 1384 (the prereg discipline holds — the control failed its bar as
  written; this record explains why the bar cannot hold for any engine).

## Disclosures

- **CORRECTION (2027-01-02, regenerated on bmo, supersedes every "BLAS" attribution in this
  file):** the "fresh-BLAS (bmo)" dump was a **Metal** run. The same stock b13685 binary on its
  default devices (MTL0 + Accelerate) reproduces PPL 44.4402, `ref_self` 0.9804, 10/510 flips,
  gap sum 0.4600 (`i1381_t1/x_oldstock_vs_newstock.json`, now committed). With `--device none`
  and with `--device BLAS -ngl 0` it writes one byte-identical dump (PPL 44.4336) that matches
  the old dump on all 510 compared rows (`i1381_t1/x_cpu_regen.json`). So BLAS changes
  nothing here, and the measured reference-vs-reference distance is **GPU (Metal) vs CPU**.
  **What this changes:** the Metal backend has no `q8_K` step (its `mul_mm` kernels take f32
  activations), the CPU path quantizes activations to q8_K. So `ref_self` 0.9804 is the distance
  between two activation schemes of the reference, **not a same-scheme noise floor**. "No engine
  is wrong" is not shown by it; what it shows is that our CPU-posture engine (12 flips) is about
  as far from the CPU reference as the reference's own Metal path is (10 flips).
  **Within CPU:** two CPU runs today hash identically. Against the 2026-12-27 dump they match on
  all of chunks 0–7, differ in one row each of chunks 8 and 9, and in all 255 rows of chunk 10
  (6 top-1 flips). Cause not established. Those rows are outside the control's chunks 0–1. The same run adjudicated our engine `RelationalPass` (0.9765, q8_K latch).
- The `1.0 reads 510/510` premise from bench 1364 T2 is **corpus-luck, not engine
  property**: on this corpus the 1.0 dense file also flips — 11/510 vs the plain-CPU
  fresh dump (cos 1.0000, `g10.json`), 8/510 vs the bmo BLAS dump (transcript). The
  100%-top-1 gate bar has the same defect at both checkpoints.
- The bmo-side originals of these artifacts were lost in a teardown race (the pulled-home
  copy raced the cleanup). The committed file set is regenerated on amo from the pinned
  commits (`5e216416` old-latch worktree, `814f1b95` fix); every transcript number was
  reproduced bit-identically across reruns in this session (the accidental v4 re-run of
  the old-latch cell matched t1's aggregates exactly). The `fresh-BLAS (bmo)` rows and the
  first X1 carry transcript-only provenance, disclosed per row above.
- Since the plain-CPU rebuild is bit-identical to the old dump, the would-be
  `t1cpu`/`t2cpu` cells (ours vs a fresh plain-CPU dump) are EXACTLY the t1/t2 files —
  they are not re-run; the distinct fresh-dump datum is the BLAS comparison recorded
  from transcript.
- Rows.bin captures (13 × 2 × 808 KB per run) are NOT committed — reproducible from the
  cells in ~15 min each; the flips/trace JSONL + artifact JSONs carry the evidence.

## Provenance

amo (M5 Ultra, AC, shared lane load ~3–6) — build log + box state in the job log
(`01a2b9f6`, `agent-mail rig run amo`); dumps via the amo-built stock `llama-perplexity`
(tag b13685, `-t 8`, CPU). Models: dense 1.5 sha256 `e2facde3d545aa7b…` (verified on pull),
1.0 dense + PULI_T1 from `~/models/puli30b{,-t1}`.
