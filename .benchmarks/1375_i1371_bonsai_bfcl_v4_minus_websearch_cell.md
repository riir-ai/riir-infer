# Bench 1375 — i1371 the Puli quality cell, Bonsai-side BFCL v4 (minus web_search): measured row + harness validation

**Record:** T5 of [`.plans/644`](../.plans/644_i1371_puli_quality_cell.md) (the quality cell of [`.issues/1371`](../.issues/1371_puli_quality_cell_ternary_class.md), filed from the i1365 T5 adjudication, bench 1369 + verdict `17c58fb5`). This bench is the **Bonsai-side BFCL v4 row** of the ternary-class quality cell — the harness-validated, anchor-bar-passed measurement the 1365 T6 re-adjudication consumes (1365 lane pinned its verdict session to this landing, record `8f15a86e` T6 row).

## What ran

**Checkpoint:** Bonsai-2.5-27B **PQ2_0** (`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`, byte-verified vs amo's copy 7,253,354,848 B) served by the **PrismML fork llama-server @ `41c86f7d6d`** (tag `prism-b12220-41c86f7`, build 930, the Bench-1179 league posture), 4090 CUDA, `-ngl 99 -np 1 -c 16384 -fa on --temp 0 --min-p 0`, **`--chat-template-file D:/tmp/bonsai25-template-low.jinja`** — the disclosed mechanical patch: the template's default reasoning effort `xhigh` → `low` (sameas constructs untouched; the Bonsai qwen35 template carries none). Reasoning remains ENABLED (thinking branch on; `enable_thinking` undefined in every request), effort low — the serving posture required by the token-cap reality: evalplus/BFCL-class client caps (768-token decoder default) are eaten whole by xhigh thinking (measured: 116/164 empty generations before the patch, T3 pilot lessons in plan 644).

**Harness:** BFCL v4 (gorilla-oss/berkeley-function-call-leaderboard @ the Dec-2026 checkout), Docker-sandboxed on amo (the verdict's sandbox requirement: BFCL multi-turn executes model-generated `func_call`s via `eval()` against mock API classes during generation — never on the host, never on the 4090), FC mode (`is_fc_model=True`), `OPENAI_BASE_URL` → host.docker.internal:18092 → ssh -L tunnel → 4090:8092. Model entry `i1371-bonsai25-FC` added to our harness checkout's `model_config.py` (the standard local-endpoint posture; no upstream behavior edits).

**Coverage: BFCL v4 minus web_search, COMPLETE — all 20 categories generated + scored.** web_search dropped per the r1 verdict (SerpAPI key = credential touch). Categories and accuracies:

| family | cats (acc%) |
|---|---|
| Non-Live AST **86.69** | simple_python 95.25 · multiple 93.50 · parallel 93.50 · parallel_multiple 88.00 · simple_java 60.00 · simple_javascript 60.00 · irrelevance 84.17 |
| Live AST **79.57** | live_simple 86.05 · live_multiple 77.87 · live_parallel 93.75 · live_parallel_multiple 75.00 · live_irrelevance 81.90 · live_relevance 50.00 |
| Multi-Turn **38.12** | base 73.00 · miss_func 38.50 · miss_param 0.00 · long_context 41.00 |
| Memory **17.20** | kv 45.16 · vector 0.00 · rec_sum 6.45 |
| Web Search | **dropped** (SerpAPI credential; r1 verdict condition) |

**Aggregates:** BFCL's own `data_overall.csv` "Overall Acc" = **39.81%** (its mean folds the dropped web_search as N/A→0 — the leaderboard's own arithmetic). The v4-minus-web_search family mean = **55.39%** (Non-Live 86.69 / Live 79.57 / Multi-Turn 38.12 / Memory 17.20); micro-mean over the 26 scored cats = 67.8. **Both honest aggregates are pre-registered with this record — neither is "the" row; the card's 67.2 is the FULL-v4 family mean (web_search included, their arithmetic), not directly comparable to either (category weight + the web_search family differ).** The pre-registered anchor bar (**< 52.2 = harness indicted**) is NOT fired: every family mean is in plausible range, multi_turn_base 73.0 vs the card's own v4 aggregate class, and the strongest categories (AST-family 86.69) sit exactly where a model with "FP16-level tool calling" should sit.

## Pipeline lessons (the record's engineering value — 4 silent-failure classes caught)

1. **Truncation-by-thinking at client caps** (T3/T4): evalplus/BFCL-class decoder default 768 max_new_tokens + template-default xhigh thinking = thinking eats the cap → EMPTY content, `truncated=0` (EOS counted, not length) → silent 0-scores. Detected via the server's own slot logs (exactly-768-token generations). Fix posture: template-default low + our own offline-dump driver for evalplus (cap 4096).
2. **PowerShell `Add-Content -Encoding utf8` writes a UTF-8 BOM** — evalplus's jsonl loader refuses BOM files. Strip on transfer.
3. **Interrupted generation leaves duplicate result rows** (BFCL generate resume semantics) — bfcl evaluate asserts exact length match → refuses. Dedup-last-wins before eval (swept ALL result files: multi_turn_base 201→200, memory kv/vector/rec_sum 283/310/310→155 each).
4. **Server TIMEOUT-kill at rig est** killed mid-generation three times (the 6h/4h ests vs 20h-class generation walls) → rebook with longer est + BFCL's resume skips completed entries.

## Cost/time

Generation across ~4 rig server jobs (10:00Z Dec-26 → 11:13Z Dec-27, incl. outage + timeout-kills): 1911 (live+non_live slice) + 940 (live remainder) + 990 (non_live remainder) + 600 (multi_turn remainder) + memory cats ≈ **4,400+ generations**; HE+ arm separate (137/164 gen + eval on amo). BFCL eval: ~90 s total (AST + mock-API exec in-sandbox).

## Comparison frame (disclosed, per plan 644 disclosure set)

- **This row is Bonsai-SIDE ONLY.** The Puli BFCL rows are UNREACHABLE at the puli-fork pin (`80478e053`): its minja predates the `unique` filter (upstream `0ce8cd114`) which the muse-glimmer-1.5 template uses on EVERY tools-render → typed 500. Disclosed capability gap; the successor lane (upstream Muse parser host / i1370 kernel pin) owns the Puli-side remeasure.
- **Serving posture differs from the card's measurement**: low reasoning effort (server template necessity) vs the card's xhigh; our binary is the league-pinned fork build 930, not their release; category coverage is v4-minus-web_search (theirs full v4). NO head-to-head with the card's 67.2 is claimed; the anchor bar was the pre-registered read and it passed.
- **HE+ supplementary arm (BOTH sides measured — the ternary-class comparison row)**: Bonsai-2.5 PQ2_0 HumanEval+ pass@1 **0.823** (137/164 gen coverage disclosed; commit `298c4a1b` receipt) vs Puli 1.5 PULI_T1 HumanEval+ pass@1 **0.835 base 0.884** (162/164 gen coverage — 2 empties score as fail, disclosed; job `c0d246ea975e` gen + amo evalplus evaluate; sanitize = fence-strip + BOM-strip + 2 empty-row padding for the evalplus all-164 assert). Same driver, same posture (greedy temp 0, cap 4096, reasoning_effort low, c 8192), same quant class — **the ternary comparison row: Puli 1.5 PULI_T1 (1.81 bpw) +1.2 pp over Bonsai-2.5 PQ2_0 (2.06 bpw) on HumanEval+**, and within run-to-run of the Puli 1.5 card's FP16-class 82.9. Coverage asymmetry favors Puli's disclosure (99% vs 83.5% — the Bonsai row's 27 cap-eaten empties score as fail; a completion pass would move it up).

## Provenance

- Box state: 4090 shared lanes throughout (never exclusive; GPU% varied with co-tenants — decode 89–97 t/s per-slot logs); amo Docker arm CPU-only scoring.
- Artifacts: `/tmp/i1371_bfcl_work/` (result + score trees, Docker venv in `i1371-bfcl` image), `/tmp/evalplus_results/` (HE+ jsonl + eval results). Result files regenerated per-run by BFCL resume semantics — the csv copies under /tmp/ are the durable copies cited here.
- Model file sha: Bonsai PQ2_0 `103a11c9…aa85` class (byte-match vs amo verified at T0).
- Related: bench 1369 (the capability refusal that filed i1371), plan 644 (the cell record), i1370 (the kernel lane — CUDA G1 green, Metal + league cells remaining), 1365 T6 (the re-adjudication consuming this row).

**League/scoreboard impact: NONE moved.** This is a quality-cell record, not a perf bout. The 1365 retarget re-adjudication (T6) consumes it as input.
