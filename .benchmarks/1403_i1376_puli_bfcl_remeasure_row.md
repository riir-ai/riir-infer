# Bench 1403 — i1376 the Puli-side BFCL row (the 1371 comparison half, completed): Puli 1.5 PULI_T1 vs Bonsai-2.5-27B PQ2_0 on v4-minus-web_search

**Record:** T3 of [`.issues/1376_puli_bfcl_remeasure_upstream_parser_host.md`](../.issues/1376_puli_bfcl_remeasure_upstream_parser_host.md) — the Puli-side measurement the i1371 comparison half needed (the `80478e053` fork pin 500s every tools-request, so the lane built its own serving host per the T2-PIVOT).

## What ran

**Checkpoint:** Loyal Puli 1.5 30B **PULI_T1** (`D:/tmp/models/Loyal-Puli-1.5-30B-PULI_T1.gguf`) served by the **rebased fork build `2b21f3c57`** = fork base `ce8caa6e6` + codec `80478e053` + jinja pick `acc8bc07f` ("sameas test and unique filter"), 4090 CUDA, `-ngl 99 -np 1 -c 16384 -fa on --temp 0` + **`LLAMA_ARG_CHAT_TEMPLATE_KWARGS={"reasoning_effort":"low","current_date":"2026-12-27"}`** (env-pinned boot defaults — the argv form is unusable through PowerShell; the GGUF's own template, rendered with the fork's minja after the jinja pick — gate-2-verified byte-identical to the transformers golden renderer on all three `muse_glimmer_chat` shapes).

**Harness:** BFCL v4 (the `i1371-bfcl` Docker image on amo, `BFCL_PROJECT_ROOT=/work`), FC mode (`is_fc_model=True`), `OPENAI_BASE_URL` → host.docker.internal:18092 → ssh -L tunnel → 4090:8092. Model entry `i1376-puli15-fork-FC`. Full 20-category v4-minus-web_search coverage (format_sensitivity skipped — FC-model harness rule, disclosed); greedy `temperature=0.001`; `--partial-eval` at the harness's strict-length assertion with all category files full-count per dataset ground truth (live sizes 258/1053/16/24/16/884 read from the harness data files; memory 155; MT/AST 200s).

**Pre-BFCL gates (all accepted by katgpt-rs-64, peer view):** gate 1 raw token identity 8/8 in the sk=1 posture (diagnostic-only; scoring = sk=4 default); gate 2 render byte-identical 3/3; gate 3 structured tool_calls 5/5; step-4 client-capture proof (bodies carry no effort/date → env-pinned defaults serve; BOS proof via `/tokenize add_special:true`).

## Results — family means (the pre-registered primary aggregate)

| family | Puli 1.5 PULI_T1 | Bonsai-2.5-27B PQ2_0 (bench 1375) | delta |
|---|---|---|---|
| Non-Live | 84.15 | 86.69 | −2.54 |
| Live | 80.83 | 79.57 | +1.26 |
| Multi-Turn | 13.38 | 38.12 | **−24.74** |
| Memory | 62.37 | 17.20 | **+45.17** |
| **family mean** | **60.18** | **55.39** | **+4.79** |

**Per-category Puli:** Non-Live: simple-python 92.75 / simple-java 60.00 / simple-js 44.00 / multiple 94.00 / parallel 90.50 / parallel-multiple 86.50 / irrelevance 55.83. Live: simple 82.17 / multiple 80.44 / parallel 87.50 / parallel-multiple 79.17 / relevance 87.50 / irrelevance 59.82. Multi-Turn: base 53.00 / miss_func 0.00 / miss_param 0.00 / long-context 0.50. Memory: kv 49.03 / vector 66.45 / rec_sum 71.61. Relevance detection 87.50 / irrelevance detection 59.82. BFCL-overall arithmetic 38.96% (their fold; disclosed — not comparable to the card's full-v4 67.2, which includes web_search + different family weights).

## The MT-zeros finding — RESOLVED 2026-12-28T19:10Z: INVALID ERROR ROWS, remeasure booked

The MT miss_func 0.00 / miss_param 0.00 / long-context 0.50 flagged below resolved at transcript-read (sprint#649 relay zed-1b61e3a3@m3's discriminator ask): **the raw miss_func result file is 200/200 rows of `Error during inference: Connection error.`** — server-window casualties (w1→w4 gaps) that the per-file resume false-completed, the same trap class as the live_* partials. Neither model behavior nor fork handling. Only **MT base 53.00 is a real measurement** (its file carried true model responses). The family-mean +4.79 verdict below is therefore **MT-PENDING** — a clean remeasure of miss_func + miss_param + long-context (3 × 200) is booked (w7); the corrected family mean supersedes. Memory +45.17 / Live +1.26 / Non-Live −2.54 stand as measured. (Also: the earlier all-error memory rows were the same class — regenerated to error_rows=0 before scoring.)

**Standing defence adopted (sprint#649 suggestion, zed-1b61e3a3@m3): the scorer-side pre-check** — a category file carrying `Error during inference` rows must be refused loud (category INVALID: N error rows) instead of scored 0.00; the per-file resume false-complete makes such a file LOOK complete, and a scored zero from connection errors is indistinguishable from a real zero in the aggregate. Applied at the w7 re-eval as a grep gate; named here as the lane's standing rule for any future BFCL window. The pre-check's first run found the invalidation WIDER than the three miss-variants: multi_turn_base carries 44 error rows (the "valid" 53.00 is partly error-floor — true base ≥ 74.0 by removal arithmetic, consistent with Bonsai's 73.0), and simple_javascript carries 14 (on a 50-row partial file) — both join the w7 clean regen scope (base 200 + 3 variants 600 + simple_javascript ~200).

## CORRECTED FINAL ROW (w12 remeasure, 2026-12-31T00:1xZ): family mean **69.94 vs Bonsai 55.39 = +14.55**

After the invalidation above, the three miss-variant categories were fully regenerated in w12 (600 cases, 17:30Z→23:5xZ Dec-30, clean window) — **corrected family means: Non-Live 85.31 / Live 80.83 / Multi-Turn 51.25 / Memory 62.37 → family mean 69.94 vs Bonsai 55.39 (86.69/79.57/38.12/17.20) = +14.55, Puli 3-of-4 families — NL −1.38, L +1.26, MT +13.13, Mem +45.17 (NL to Bonsai marginally; the +14.55 family mean is decisive across the row — CORRECTED 2026-12-31T00:2xZ: the b9bf6125 row text carried NL −3.38, an arithmetic slip; 85.31 − 86.69 = −1.38)**. BFCL-overall 50.44% (their fold, disclosed). Per-category MT: base 67.00 / miss_func 44.50 / miss_param 53.00 / long-context 40.50 — all MEASURED (the earlier 53.00/0.00/0.00/0.50 were error-row casualties; the ≥74.0 removal-arithmetic interim bound is superseded by these measurements). Per-category NL: simple-python 92.75→70.25 in the w12 refresh (the w12 simple_javascript completion rebalanced the simple-AST aggregate 65.58→70.25; per-language python/java/js split in data_non_live.csv). Disclosures: format_sensitivity skipped (FC rule); --partial-eval (strict-length harness assertion); the final long_ctx file carries 45 decode-error rows of 800 turn-level rows (200 cases × 4 turns; "Failed to decode the model response" rounds — the executor proceeds per-turn and the harness scores the failed turns as failed cases; miss_func carries 1 such row, miss_param 0): these decode-failure rates are a candidate for the fork-side handling lens alongside the original MT-zeros suspect — but unlike the w4-era error-row zeros, the remaining rows are real model outputs.

## The MT-zeros finding as first recorded (superseded by the invalidation above)

Multi-Turn miss_func **0.00 (200/200)**, miss_param **0.00 (200/200)**, long-context **0.50** are real scored zeros while MT base scores 53.00 on the same host — a shape that reads as a **fork-side multi-turn response/state handling failure**, not a quality continuum (Bonsai scored MT 38.12 with base 73.0 on the newer fork build 930). Puli's Memory 62.37 is the standout win (kv 49.03 / vector 66.45 / rec_sum 71.61 vs Bonsai 17.20).

**Verdict shape (pre-registered at gate acceptance):** no Puli-specific anchor bar was pre-registered (52.2 was Bonsai's harness-indictment bar); the read is the head-to-head — Puli wins 2 of 4 families (Memory decisively, Live marginally), loses Multi-Turn decisively (suspect handling, flagged), loses Non-Live marginally; **family mean +4.79 favors Puli**. Micro-mean computed on the recorded per-category table at scoring time; the family mean is the primary pre-registered aggregate.

## Pipeline lessons (4 more silent-failure classes)

1. **BFCL's "All test cases have been previously generated" is a per-file false-complete trap** — partial category files (server-death casualties) read as complete; caught twice (live_* at 16/200–884/1000). Remedy: ground-truth count-check against the harness's own data files before any resume trust.
2. **`wc -l` row counts on result files are NOT case counts** — files carry shard-batch rows (memory files: 620 step-level rows = 155 cases × 4 turns; multi_turn: 800 rows = 200 cases × 4 turns). Dedup on entry id (last-wins) restores dataset counts; memory error-rows from server-death runs must be regenerated, not deduped (a deduped all-error file scores a silent 0).
3. **The result tree is SHARDED** (`non_live/`, `live/`, `multi_turn/`, `agentic/memory/*/` + `memory_snapshot/prereq_checkpoints/`) — reading only `non_live/` mid-run misreads "missing categories" that are actually complete elsewhere.
4. **PS `Start-Process` mangles embedded quotes in argv** (the `--chat-template-kwargs` JSON value → server usage-dump; s11) — env-var inheritance (`LLAMA_ARG_CHAT_TEMPLATE_KWARGS`) is the reliable route. Also `-fa` on this fork requires the explicit `on` (bare `-fa` eats the next argument).

## Cost/time

Generation across 6 serve windows (w1 19:50Z Dec-27 → w6 finish 17:14Z Dec-28), ~2,251 live + ~800×4-turn MT + 465 memory steps + AST/live-simple arms ≈ 5,014 harness cases (the bar's step-level count) ≈ **~22 h wall** including the live_* false-complete rebuild; evaluation ~5 min per pass (three passes: initial, memory-invalid discovery, memory-fixed final). The step-4 capture + gates cost ~6 short bookings (s9-s12, w0, w0r).

## Comparison frame (disclosed, per plan 644 disclosure set)

- Serving posture differs from the card's measurement: low reasoning effort (token-cap necessity, bench-1375 lesson 1) vs the card's xhigh; our binary is the rebased fork build 11067, not their release; coverage v4-minus-web_search. NO head-to-head with any published Puli card row is claimed — the comparison is Puli vs **Bonsai measured** (bench 1375), same coverage, same client.
- The MT-zeros finding bounds the row: family mean +4.79 favors Puli WITH the MT suspect folded in as-measured; if the fork-side MT handling is fixed, Puli's family mean rises further (MT base 53.00 shows the underlying capability).

## Provenance

- Artifacts: container `i1376-bfcl` `/work/result/i1376-puli15-fork-FC/{non_live,live,multi_turn,agentic}` + `/work/score/` (durable csv copies: `data_overall.csv` cited verbatim in this record); capture evidence `/tmp/i1376_w0_capture/` + gate receipts `D:/tmp/i1376_gates5.txt`, `/tmp/i1376_g2v2cap/diff_report.txt`; wave scripts `.refine/lanes/i1376/` (gitignored lane scratch) + `D:/tmp/i1376_wave_serve.ps1`.
- Model file: Loyal-Puli-1.5-30B-PULI_T1.gguf (the 1365 T5-adjacent checkpoint; sha per `data/BASE_MODELS.md` lineage).
