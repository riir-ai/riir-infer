# Issue 1381 — muse-glimmer 1.5 dense vs stock llama.cpp: the parity gap the T0(a) control exposed

**Status:** T1/T2/T3 EXECUTED 2026-12-28 — verdicts in `.benchmarks/1385_i1381_t1_t2_near_tie_noise_floor.md`; the gate-bar re-derivation is the one open follow-up (owner-visible act). Closing in the same commit as the bench record.
**Lease closed:** zed-fa72901b@amo, 1798439800, was expires 2026-12-29T20:00:00Z — folded 2026-12-29T2xZ (zed-1f245e65@amo, the same lane's overflow successor): the close LANDED with the work itself — T1/T2/T3 executed, verdicts in `.benchmarks/1385_i1381_t1_t2_near_tie_noise_floor.md`, commit `8f3852f3` — and the file stays inline as the receipt per the 1352 precedent; the claim line was left claim-shaped past expiry (the prior session's "harmless until expiry" reading), which the lease checker reads BLIND for this item, so the peer expiry notice (zed-e47cad97@amo, 01a2c38c) triggered this reshape. The gate-bar re-derivation stays the one open follow-up (owner-visible act, parked outside this file).

## The finding

Our-engine `muse_glimmer_text` dense forward vs stock llama.cpp b13685-2 CPU, Loyal-Puli-**1.5**-30B-Q4_K_M, matched parity posture (q8 activation quant + f16-KV-on-store — one latch carries both, `muse_glimmer.rs:71-79`), the quantized-dump gate's own comparison math (llama-perplexity `--save-all-logits` rows, chunk-local positions [256,510), BOS substitution replicated):

- **top-1 497/510 = 97.45%** (bar ≥ 99% — FAIL), **mean log-softmax cos 0.9999** (bar ≥ 0.99 — PASS).
- The 13 flips decompose (bench 1384's margin diagnostic, commit `1a81ac7e`): **2 tie (< 0.01 nats) / 11 real, max real gap 0.1254 nats, gap sum 0.5402 nats over 510 rows (~0.001 nats/row)** — genuine disagreement, not the accumulation-order tie class.
- **The 1.0 file reads 100% top-1 under the identical gate** (bench 1364 T2, matched posture, 510/510) — the gap is 1.5-file-specific, and the 1.5 dense file was never stock-gated before this control (bench 1364 gated 1.0; bench 1367 gated the 1.5 PULI_T1 codec vs the FORK's build, not dense-vs-stock).

Evidence: `.benchmarks/i1378_t0/c2_margins.json`, the dump `i1378_dump_logits.bin` (bmo, `~/i1365-t4/`), dense file `~/i1365-t4/models/Loyal-Puli-1.5-30B-Q4_K_M.gguf` (sha256 `e2facde3d545aa7b…`), reproducer = the i1378 cell's `--stages control` at commit `1a81ac7e`+ (the margin classification included).

## Why it matters

1. The 1.5 dense checkpoint is the QUALITY REFERENCE for every 1.5-class comparison (bench 1365 T4's reference cells; i1371's quality suite; i1378's T0 gate). A ~0.001 nats/row engine-vs-reference deviation on the reference checkpoint contaminates every absolute number measured against it — and nobody has root-caused which side is wrong.
2. If OUR forward is wrong on 1.5-specific paths, the same defect rides every 1.5 serving/eval claim (the arch arms: logit-scale × tanh-cap 20, per-layer q/k norms at head_dim 128, the SWA pattern-4 rope pairing — 1.0 vs 1.5 differ in depth/width but the T2 parity passed at 1.0, so the delta is file-content-class, not arch-class).
3. If the OPPONENT side is the deviator (e.g., a b13685-2 1.5-specific handling), the gate bars for 1.5-class controls need re-derivation against a second oracle.

## Tasks

- [x] T1 — localize the flips: BOTH engines' full rows captured at every compared row (the cell's
  `--flip-capture`, `5e216416`): all 13 flips sit in chunk 0 (abs 256–480), gaps 0.004–0.125 nats,
  top-5 SETS identical on both sides at every flip (argmax order swap only), gold-rank symmetric
  (677/664, 126/129, 44/45, 5/5…; ours==gold 2 vs opp==gold 1) — noise-class near-ties, no depth
  cliff, no positional drift; SWA-vs-full vacuous at n_ctx 512 < the 2048 window.
- [x] T2 — cross-oracle: the fork-on-dense oracle is STRUCTURALLY UNAVAILABLE — the fork's
  `src/models/muse-glimmer.cpp` (pin `1737ee5ff`) unconditionally requires the PULI pack layout
  (`token_embd.weight.d` on every surface; PULI_T1-only support), so bench 1367's parity (fork) and
  bench 1384's control (stock) compared against DIFFERENT implementations. The adjudication was
  answered by measurement instead (bench 1385): the opponent disagrees with ITSELF at the same rate
  (old-dump vs fresh-CPU dump: 10/510 flips, gap sum 0.460) as it disagrees with us (8–13/510
  across latch grids) — the gap is the f32 noise floor of the near-tie population, nobody's defect.
- [x] T3 — root-cause + fix-or-record: the one real defect found (the parity latch's Q4_K
  activation quant used a per-32 q8_0 grid where ggml uses per-256 q8_K + bsums) is FIXED
  (`814f1b95`, `q8k_quantize` + `q4k_dot_row_q8k`, noise-class faithful — disclosed). Empirically
  the grid is second-order (flips moved, did not collapse); the residual is fold-order noise.
  BARS RE-DERIVATION REQUIRED for any future 1.5-class dense control: the prereg `top-1 ≥ 99%`
  bar is unmeasurable (the opponent's own posture-to-posture agreement 0.9804 sits below it);
  replacement options ranked in bench 1385 (relational bar / margin-aware top-1 / cos-primary).
  Bench 1384's verdict is NOT re-graded (prereg discipline holds — this record explains the bar,
  it does not weaken it silently).

## Non-goals

- No serving-posture change — measurement parity lane.
- No re-adjudication of bench 1384's bars (the prereg discipline holds; this issue explains the failure, it does not re-grade it).
