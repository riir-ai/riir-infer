# Issue 1381 — muse-glimmer 1.5 dense vs stock llama.cpp: the parity gap the T0(a) control exposed

**Status:** OPEN — filed 2026-12-27 from bench 1384's C2 failure (the i1378 T0(a) machinery control). UNCLAIMED.
**Claimed:** zed-ba149c56@amo, 1798403691, expires 2026-12-29T20:00:00Z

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

- [ ] T1 — localize the flips: dump both engines' full logits at the 13 flip positions (the cell's P2 stage persists only rates; extend to raw-row capture), classify by position depth (chunk 0 vs 1), SWA vs full layers active, and margin distribution — is the 0.1254-nat max a smooth divergence or a cliff?
- [ ] T2 — cross-oracle: a THIRD read of the flip positions (e.g., the fork's own CPU build at its pin, or PyTorch/reference over the dequantized weights) adjudicates which engine the 11 real flips belong to.
- [ ] T3 — root-cause + fix-or-record: if ours, the fix rides the muse arm with a 1.5-specific parity gate (the G5 pattern at the 1.5 checkpoint, bars = the T2 gate's); if theirs, record the deviation + re-derive the control bars for 1.5-class gates (never weaken silently — a recorded deviation with provenance).

## Non-goals

- No serving-posture change — measurement parity lane.
- No re-adjudication of bench 1384's bars (the prereg discipline holds; this issue explains the failure, it does not re-grade it).
