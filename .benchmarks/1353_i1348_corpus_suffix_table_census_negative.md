# 1353 — Issue 1348 T2: the corpus-fit suffix-table census (Research 716 F1 speed-side question) — NOT CLEARED, the lane closes NEGATIVE at T2

**Verdict:** NOT CLEARED — the corpus-fit suffix table reads **K=2 α = 0.0050**
(accepted 7 / drafted 1398) and **K=1 α = 0.0000** (0 / 706) against the family's
K=2 breakeven α ≥ 0.58 (`ngram_drafter.rs` module doc) — **116× below the bar at
K=2, and the K=1 row-native read is exactly zero**. The T2 early-exit clause fires:
close NEGATIVE citing [Bench 895](895_issue1122_history_drafter_alpha_probe.md) +
this census; no retune, no re-fit sweep (the class-change law). T3 is
unreachable-by-premise (the deciding bar only arms on a T2 clear).

## Posture

- Machine: amo (M5 Ultra, 30 cores), AC, load 17/30 (3 sibling shared-lane jobs
  running) — the census is match-counting, not clock-based; load-independent.
- Model: `riir-train/data/Ternary-Bonsai-2-27B-PQ2_0.gguf` (the league model),
  riir-infer-core CPU reference forward (`forward_qwen_deltanet_ternary`,
  64 layers / n_embd 5120 / vocab 248320), release build,
  `--features deltanet_ternary_inference,bonsai2_hadamard`.
- Table: `.raw/issue1348/table.bin` (72.9 MB), blake3
  `2377efd4c2e8e79b…`, 2,402,369 rows, orders 1–8 — fit OFFLINE from the static
  T5.4 chat corpus (11.1 MB docs.tsv) by the out-of-tree `../engramer-rs`
  checkout (`examples/fit_export.rs`, min=1 max=8 l1=0.05 min_count=1, league
  tokenizer). No cargo dep; lookup excludes in-context mixing by construction
  (the table is static and purely corpus-derived).
- Grid: the Bench 895 arithmetic grid verbatim (4 real word problems, plan-461
  template shape, qwen3 chat template), max_new 96, master seed `0x1122`,
  per-prompt sampled seeds `seed ^ (idx << 32)` at temp 0.7 — the SAME prompts,
  seeds and postures as the 895 driver (the shared-surface fairing the issue
  required). Two reads per target: greedy (the standing verify posture) and the
  seeded temp-0.7 sample (the 895 sampled posture). 8 targets total.
- Controls: greedy ×2 same prompt length-96 bit-identical OK (the forward
  determinism control, REFUSE otherwise).

## Per-target reads

| target | posture | len | K=1 α (d) | K=2 α (d) | tpf2 |
|---|---|---|---|---|---|
| 24x3 | greedy | 96 | 0.0000 (96) | 0.0053 (190) | 1.011 |
| 24x3 | temp0.7 | 96 | 0.0000 (96) | 0.0000 (192) | 1.000 |
| 12x5 | greedy | 96 | 0.0000 (96) | 0.0053 (190) | 1.011 |
| 12x5 | temp0.7 | 96 | 0.0000 (96) | 0.0161 (186) | 1.032 |
| 40x2 | greedy | 96 | 0.0000 (96) | 0.0053 (190) | 1.011 |
| 40x2 | temp0.7 | 96 | 0.0000 (96) | 0.0000 (192) | 1.000 |
| 18x7 | greedy | 96 | 0.0000 (96) | 0.0053 (190) | 1.011 |
| 18x7 | temp0.7 | 34 (EOS) | 0.0000 (34) | 0.0000 (68) | 1.000 |

Aggregate: **K=1 0.0000 (0/706)** · **K=2 0.0050 (7/1398)** — the K=2 chain
buys tpf 1.006 aggregate, i.e. the lane's ceiling is +0.6% tokens per verify
forward at 10⁻³ acceptance; wall-clock-negative twice over by the Bench
694/695 chain-seam economics (every drafted token costs a forward; sub-breakeven
acceptance loses on wall-clock before the draft cost).

## Reading (why the corpus fit does not change the 895 envelope)

The 895 lesson stands: the envelope is the signal-diff, not the lookup machinery.
The seven accepted drafts were all order-1 rows (single-token extend) — the
corpus's mass concentrates on generic chat continuations (` the`, `Answer:`,
punctuation), and an arithmetic-problem continuation shares none of it. The
table's 2.4 M rows over 248 K vocab is mass-thin exactly where the league
traffic lives. One disclosed posture note: the p3 temp0.7 sample ended at 34
tokens (EOS sampled at temp 0.7 — legitimate sampled behavior, the same posture
the 895 grid ran; its d rows scale down accordingly and its alphas are 0.0
either way).

## Honest note (the landed defect, fixed same day)

The T1 driver's first run panicked at the census loop (`Option::unwrap()` on
`None` at the prompt-tag lookup): the find compared the target tag against the
prompts' PROBLEM field (`|(t, _)| t == tag` on a `(problem, tag)` tuple) instead
of the tag field — a wrong-field defect, not a data or forward defect (the
determinism control + all four target generations had already passed). Fixed to
`|(_, t)| t == tag` + the data-rich refusal; the run above is the fixed binary.
The failed-run artifacts (prompts.tsv/run.log from the pre-fix binary) were
overwritten by the completed run.

## Artifacts

- `.raw/issue1348/samples.jsonl` (gitignored): the per-target K=1/K=2 read rows
  (header: table blake3, rows, seed 0x1122, max_new 96, breakeven 0.58).
- `.raw/issue1348/prompts.tsv` (gitignored): the prompt grid.
- Table + corpus (gitignored, rebuildable): `.raw/issue1348/table.bin` +
  `.raw/issue1348/docs.tsv`; fit via `../engramer-rs`
  `examples/fit_export.rs` (the issue's no-dep posture).
- Driver: `src/bin/i1348_corpus_census.rs` (required-features
  `deltanet_ternary_inference,bonsai2_hadamard`), machinery copied verbatim from
  the 895 driver (`rollout_history_probe.rs`) per the bins-cannot-cross-import
  note; the greedy control pins any drift loud.

## Re-open condition (the same class law as 895)

Re-opens only on the CLASS change: a consumer whose serving traffic genuinely
overlaps a static corpus's continuations (the Research-716 premise's own
boundary). A retune of the fit (order window, l1, min_count) is REFUSED by the
T2 clause. Session: katgpt-rs-73@amo, epoch 1797757903.
