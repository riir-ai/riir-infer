# Bench 1360 — Issue 1356 T5: the per-head role taxonomy cell (KVREAD5)

**Status:** LANDED 2026-12-24 — T5 taxonomy GREEN on the 0.8B dense control; the known-answer arm cleared (max induction lift 347.8 ≥ the 100 bar) and the natural-text matcher signature is visible at the top FA layer.

## What ran

```
cargo run --release --features kv_read_census --bin kv-read-census -- \
  Qwen3.5-0.8B-Base-Q8_0.gguf --corpus .benchmarks/i1356_t5/recipe_corpus.txt --n 512 \
  --heads --heads-out kvread5.txt
```

Lane: `src/kv_head_taxonomy.rs` (NEW module beside `kv_read_census.rs` — that file is at the 3200-line cap; same `kv_read_census` feature) + the bin's `--heads` cell. The taxonomy rides the T1 `attn_prob_row` reader alone — per FA layer × head it folds the per-query causal rows on demand (the O(N²·H) map never materializes): **previous-token mass** (mean p(t−1) over t=1..n−1), **first-token mass** (mean p(0), query 0 excluded), **induction lift** (pooled mass on the strictly-earlier bigram continuations ÷ pooled 1/(t+1) baseline — the Olsson definition). Roster per layer: sink = argmax first-mass, record = argmax prev-mass (ties → lowest head), matcher = lift ≥ 2.0 (pinned bar, disclosed beside the raw table).

Two corpora per cell: (a) the T1 recipe corpus (below — the SAME bytes as Benches 1356–1359), (b) the seeded repeated-random known-answer corpus (`splitmix64` seed `0x1356_0000_0005`, block 256 repeated ×2, ids in [1024, vocab−1024); 254/511 queries eligible).

## Corpus recipe reproduction (the session's KVREAD1 incident, resolved)

The first T5 run used the bin's DEFAULT corpus path (`../riir-train/data/chat_probe`, 2.71 M tokens) — NOT the lane's recipe. KVREAD1 read `488d8bc5…` ≠ the `91222310…` pin, and the layer-23 V-norm read 54.31 vs the recorded 52.5. The hunt:

1. **A pre-refactor HEAD worktree reproduced `488d8bc5…` byte-for-byte** — my `run_census_capture` refactor was exonerated at the artifact level (it is byte-identical: the factored census arm returns the same capture + series; T1–T4 module tests and the identity gate all unchanged).
2. The corpus files themselves were untouched (mtimes Nov 9); the DIFFERENCE was the corpus RECIPE. Bench 1356: "riir-infer AGENTS.md + katgpt-rs AGENTS.md concatenated, 148,699 bytes" — the lane's corpus is the two AGENTS.md files, not chat_probe.
3. Byte archaeology: 67,118 (riir-infer AGENTS.md @ `648e067a`, the T1 landing — BEFORE the T2/T3/T4 row additions) + 81,581 (katgpt-rs AGENTS.md @ `fc973c8c4`, unchanged since 12-23) = **148,699 exactly**. Rebuilt → **KVREAD1 = `91222310f324462e…845f8b` byte-exact** (plain_nll 4.222682908 == the record; L2 means match T1's table, layer-23 V spike 52.5).

**Standing hazard RESOLVED same landing:** the recipe corpus is two LIVING documents — the pin breaks whenever either file grows (it survived T2–T4 only because those sessions ran from worktree states where riir-infer AGENTS.md was still at its 67,118-byte T1-landing bytes). The bytes are now FROZEN at `.benchmarks/i1356_t5/recipe_corpus.txt` (148,699 B, sha256 `2f341aedcdcefaee…`) — **T6/T7 cells cite the frozen file**, never a live concat; the KVREAD1 pin chain stays closed.

## Results (0.8B dense control, n=512, 6 FA layers × 8 heads)

**Controls — ALL PASS:**
- identity gate EXACTLY zero (mean |Δnll| = 0.000000000 over 512) — KVREAD1 pin reproduced byte-exact (above).
- mass conservation: worst |Σp − 1| = **3.553e-15** (bar 1e-9).
- determinism ×2: **KVREAD5 `85720b15ee8fefa5ea974de3e06b8de1340bef660917389cf5cc7c83a8619dd4` byte-identical across two full runs**; KVREAD1 reproduced both runs.
- induction corpus non-degenerate: 254 eligible queries (refusal guard in place).
- fixture-exact known answer (module test + bin self-test): the constructed matcher reads the analytic pooled lift 0.9/(1/6+1/7+1/8) — hand-derived softmax values (pos 0 score 0, positions 1–3 score ln 3, positions 4–7 exp-underflow to exactly 0), tolerances at the f32-score-quantization floor 1e-6.

**Known-answer arm (repeated-random corpus): PASS — the issue's "lifts 100+ there".** Max lift **347.8** (layer 7 head 7: prev 0.0003, sink 0.087, induction mass 238.0 vs baseline 0.684 — a pure matcher profile). Leaderboard: L7H7 347.8 · L3H7 319.9 · L11H3 292.1 · L7H6 222.9 (dual sink+matcher, sink 0.146) · L7H2 141.5. 41 of 48 FA heads clear the bar on this corpus.

**Natural-text roster (the recipe corpus slice) — the head-grain targeting map:**

| layer | sink (head: first-mass) | record (head: prev-mass) | matchers |
|---|---|---|---|
| 3 | 4: 0.0299 | 0: 0.0760 | all 8 (natural-lift band) |
| 7 | 6: 0.1541 | 2: 0.0519 | all 8 |
| 11 | 1: 0.2491 | 4: 0.0513 | 0,1,2,3,4,5,6,7 |
| 15 | 5: 0.2247 | 1: 0.0497 | 1,2,3,4,5,7 |
| 19 | 2: 0.0671 | 4: 0.0477 | 0,2,3,4,5,6 |
| 23 | 3: 0.0392 | 7: 0.0303 | 0,1,2,3,5,6,7 |

- **Sink axis:** first-token mass peaks mid-stack (L11 0.249, L15 0.225 — head 1 / head 5) and collapses at the top (L23 0.039) — the sink concentration is NOT late on this hybrid, independently echoing T3's depth inversion (keep-first cheapness) and T4's write-side late concentration.
- **Record axis:** prev-token mass is modest everywhere (0.030–0.076) — no dedicated strong previous-token heads at this head_dim-256 / 2-kv-head geometry on this slice.
- **The natural-text matcher signature:** **layer 23 head 6 lifts 39.3× on NATURAL text** (prev 0.0028, first 0.0002 — negligible sink/record, pure induction), head 2 at 3.1 beside it. The copy circuitry the known-answer corpus measures at lift 100+ is demonstrably ACTIVE on ordinary text at the top FA layer — the head-grain KV/quant targeting map has a concrete first row: L23H6's KV rows are load-bearing beyond its sink/record profile.

Summary rows: text_matchers 44/48, ind_matchers 41/48, ind_max_lift 347.773627792.

## Payload

- KVREAD5 `85720b15ee8fefa5…8619dd4` (full: `85720b15ee8fefa5ea974de3e06b8de1340bef660917389cf5cc7c83a8619dd4`), byte-identical ×2; committed at `.benchmarks/i1356_t5/kvread5.txt`.
- KVREAD1 `91222310…845f8b` reproduced byte-exact both runs (== T1/T2/T3 records).

## Gates

- clippy clean at `--features kv_read_census` (lib + bins) AND the default posture (G3: the new module compiles to nothing; the bin refuses by name — the required-features row unchanged).
- Module tests: `kv_head_taxonomy` 7/7 + `kv_read_census` 22/22 (debug AND release); lib 496 passed total at the feature posture; bin `--self-test` 15/15 arms (10 prior + bigram, corpus, known-answer lift, roster+payload).
- numbering gate PASS (407 files), dual_allocation 0/0/0, claim lint clean.

## Provenance

amo (M5 Ultra, macOS 27.2.1) · AC · load ~5.7 1m at run start (sibling dory lane active on the box — disclosed; CPU-dense wall-bounded cell, not a latency claim) · model `Qwen3.5-0.8B-Base-Q8_0.gguf` (LOCAL-KEEP pin) · cell wall 86 s (identity pair 55 s + heads 30 s).

## Not claimed

- No T6/T7 arm is measured here. The T4 `twt_skip_amputation` delta arm stays parked (its own posture machinery).
- The Bonsai-2.5-27B ternary interleave cell needs an `--exclusive` bmo window — not run.
- Lifts/rosters are THIS checkpoint + slice + window; transportability claims are falsifier 3's territory (every fleet cell re-measures).
- The `known_answer=PASS` row is an expectation disclosure on THIS checkpoint, not a portable bar (falsifier 1).
