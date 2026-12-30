# Bench 1413 — i1394 Lane B B-T1 base-accuracy admissibility battery

**Lane:** riir-infer Issue 1394 / plan 647 P-T1.1 (the prereg's FIRST STEP).
**Verdict: 1/5 accuracy axes SATISFIED — the B-T1 prereg proceeds on trivia ONLY; the other four axes are INADMISSIBLE and recorded honestly (the expected honest outcome).**

## PROVENANCE

- Box: amo (M5 Ultra, 96 GB, AC), single-process serial battery, no concurrent cargo. Battery wall 1h34m (gsm8k leg 36 s/item dominates).
- Engine: riir-infer-core dense hybrid forward, dequantized f32 over `../riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf` — model blake3 `70fd9c83d63454ae…` (the census control posture; the same forward B-T2's deltas will read — the prereg's pre-cell same-posture correction).
- Item files FROZEN BLAKE3 at build (`.benchmarks/i1394_b1_items/manifest.json`): all option/letter/digit tokens pre-encoded by the model's own tokenizer; the run consumes ids only.
- Cell commit: the harness landed `69774725` + `126c1f5a`; this battery ran from `126c1f5a`.
- Hermetic gates: `tests/i1394_task_accuracy_gates.rs` 12/12 (amo + bmo cross-box ×2 green at release).

## Ladder (the pre-registered order: INSTRUMENT-FAIL > INADMISSIBLE > SATISFIED)

| axis | n | acc | verdict | note |
|---|---|---|---|---|
| INADMISSIBLE-FLOOR | gsm8k | 150 | 0.020 | ####-parsed 142/150; unparsed 0 (counted wrong); max_new 384 |
| INADMISSIBLE-FLOOR | mmlu_reasoning | 120 | 0.125 | chance≈0.250 |
| INADMISSIBLE | direct_arith | 100 | 1.000 | saturated ceiling (chance≈0.100) |
| INADMISSIBLE | mmlu_knowledge | 120 | 0.242 | ≈ chance (0.008 below the window) |
| SATISFIED | trivia | 200 | 0.825 | chance≈0.250 |
| RECORDED | prose | 138 tok | mean_nll=2.5916 | no accuracy window; the B-T2 prose observable is a paired ΔNLL |

Overall: `verdict: 1/5 accuracy axes SATISFIED — prereg proceeds on [trivia]; inadmissible recorded honestly: [mmlu_knowledge, mmlu_reasoning, direct_arith, gsm8k] (floor effects: [mmlu_reasoning, gsm8k] — a required 15pp-over-control drop is arithmetically unreachable there, never a Lane B failure)`.

Raw report: `.benchmarks/i1394_b1_admissibility/b1_admissibility_report.json`.

## Readings of record

- **The 0.8B control carries exactly one admissible capability axis: fact/trivia retrieval (0.825).** B-T2's certificate scope narrows to that axis (plus the prose ΔNLL readout, which needs no window).
- **The floor/ceiling split is clean:** CoT math (0.020) and math-reasoning MC (0.125) are FLOOR (the guard fired — a 15pp-over-control drop is arithmetically unreachable); single-digit arithmetic (1.000) is the CEILING pole; 1-token MMLU-Knowledge sits at chance (0.242), i.e. the base cannot rank letter tokens on this surface at all.
- **The gsm8k gold-parse discipline held** (142/150 generations carried a parseable `####`; the 8 unparsed scored wrong — never skipped).
- **Letter form discovered at build:** the BPE folds `:`+`" A"` at this prompt surface, so the winning 1-token letter continuation is `"\nA"` (recorded per item set in the manifest's build notes; consistent across all 240 items, distinct ids verified).
- Trivia's NLL-SUM observable (the recipe's frozen form) carries the known length bias (shorter candidates sum less) — disclosed in the plan; it is the SAME observable for base and transform arms, so the paired delta remains meaningful.

## Determinism

- Fixed salts recorded in the manifest (`SALT = 0x0013_94B1`); dataset pages frozen on disk (reflex `mmlupro_jdi`/`gsm8k`, `.raw/i1394/trivia_qa/` fetched pages); f64 sequential folds everywhere; first-index strict tie rules pinned; the scorer consumed ids only (no re-tokenization).
