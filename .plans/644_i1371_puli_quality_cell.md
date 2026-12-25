# Plan 644 — i1371: the Puli quality cell (ternary class, BFCL v4 minus web_search + HumanEval+)

**Status:** OPEN — authored 2026-12-25T06:0xZ, zed-3cf58fe7@amo; verdict round 1 REVISE (session `1b32ae0d-fa8a-43e6-80ba-37f5da4a6af9`) folded into this design; round 2 pending. Claim lease: `.issues/1371` `**Claimed:**` line (exp 2026-12-27T05:45Z).

Origin: issue 1371, from the i1365 T5 adjudication (bench 1369, verdict `17c58fb5` AGREE r1) — the league retarget was refused on CAPABILITY; the QUALITY axis is measured here.

## Facts verified this session (evidence block)

- **The cards DO share suites** (correcting i1365/i1371): Bonsai-2.5 HF card (prism-ml/Ternary-Bonsai-2.5-27B-GGUF README, fetched 2026-12-25): τ²-Bench 82.0 · τ³-Bench 73.9 · BFCL v3 native 72.6 · BFCL v4 67.2 · AppWorld 90.5, measured **thinking mode, reasoning effort xhigh, temp 1.0 / top-p 0.95 / top-k 20** (Qwen3.8 card sampling). Puli v1 card: τ² 80.6 / τ³ 62.0 / BFCL v4 54.4. Vendor-reported, different harness runs → context, never a head-to-head; the by-us cell stands.
- **The 1.5 PULI_T1 GGUF landed on HF 2026-12-24T15:21Z** — `aliuider/Loyal-Puli-1.5-30B-GGUF` · `Loyal-Puli-1.5-30B-PULI_T1.gguf` (7,485,182,176 B, SHA256SUMS-pinned). The v1-only premise in i1365/bench-1369/i1370/i1371 is STALE. The cell runs on **1.5** (the issue's own upgrade rule: file swap + re-run) — the version confound dissolves. License NAL (no-anthropic-license-v1.0): local eval comparison fine, no redistribution.
- **One binary serves both checkpoints**: puli-fork (aliuider/llama.cpp @ `80478e053`, local `.raw/puli-fork`) carries PULI_T1 CUDA (`puli_t1.cuh`, dequant dispatch, SoA repack upload), stock Q2_0 (`ggml.c` GGML_TYPE_Q2_0), and the Hadamard-FWHT + per-channel-sign CUDA handling (`ggml-cuda.cu` ~3563–3674, incl. `reject("sign: hadamard")` — the PrismML blockwise-Hadamard op path). The fork branched from recent master (≥ b11556 by date — the card's garbage-warning threshold).
- **Bonsai-2.5 Q2_0 file exists**: `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` file list carries `Ternary-Bonsai-2.5-27B-Q2_0.gguf`. Card: "All three are the same ternary model" (PTQ1_0/PQ2_0/Q2_0); Q2_0 runs on stock llama.cpp ≥ b11556; **"Older stock builds load Q2_0 without any warning and produce garbage"** (the smoke gate's source); stock-vs-PrismML on Q2_0 H200: KL 3.6e-4, identical greedy text. Card recommends `--min-p 0` (llama.cpp default 0.05) and warns small token caps end generation mid-thought.
- **Our engine has no HTTP server** (verdict r1 finding; grep-confirmed posture): bench 1179 was a decode bout, not an endpoint → the one-binary fork posture replaces the mixed-engine proposal.
- **BFCL v4's web_search category needs a SerpAPI key** (credential touch, verdict r1) → dropped; rows labeled "BFCL v4 minus web_search, not comparable to published v4".
- 4090: python 3.10.11 + py 3.14.6 present (ssh probe); the rig runner executes via cmd.exe → jobs pass `.ps1` files to `powershell -File`. No puli-fork/Bonsai-Q2_0/PULI_T1 on the box yet → T0/T1 prep job `01a2abc2-61b7…` queued (fork clone at pin + both downloads).
- Local PULI_T1 v1 (`/Users/katopz/models/puli30b-t1/`) stays as provenance only — the cell uses 1.5.

## Cell design

- [ ] T0 — prep job green: fork at pin `80478e053` on the 4090 + both GGUFs staged (`01a2abc2-61b7…`, Shared lane). Record the file sizes in the receipt.
- [ ] T1 — fork CUDA build on the 4090 (rig job, est'd): `cmake -B build -DGGML_CUDA=ON` + `llama-server`/`llama-cli` targets; receipt records the build + `llama-cli --version` ≥ b11556.
- [ ] T2 — smoke gate BEFORE any eval: (a) Puli 1.5 PULI_T1 loads + one greedy generation (fixed prompt) — arch muse-glimmer, ctx 131072; (b) Bonsai Q2_0 loads + one greedy generation; (c) Bonsai Q2_0 sanity cross-check vs OUR engine's PQ2_0 read (same model, different packing — a small NLL/greedy probe; beyond the known quant-family band = refuse loud, the card's garbage failure mode made loud); (d) **tool-call parse gate**: one tool-call probe per checkpoint through `llama-server` — Puli's harmony/`<atem:function_calls>` template and Bonsai's qwen35 `<tool_call>` template must BOTH parse into OpenAI tool_calls; a parser failure is scored HARNESS-INVALID for that side, never a model failure.
- [ ] T3 — pilot ~50 items per side per suite (BFCL pilot slice + evalplus pilot slice): measures real Puli-CUDA throughput to size the full runs' `--est`, confirms template parsing at volume, and validates the harness plumbing end to end. No full-run before the pilot reads.
- [ ] T4 — full cell: BFCL v4 **minus web_search** + HumanEval+ (evalplus), both checkpoints, **greedy temperature 0** (disclosed: differs from both cards' sampling; fixed a-priori for determinism), `--min-p 0`, reasoning mode + effort pinned IDENTICALLY both sides, max tokens pinned identically and generous (card: small caps cut mid-thought), **truncation count per side reported**, `-np 1`. One checkpoint resident at a time (24 GB VRAM discipline).
- [ ] T5 — scoring: BFCL official harness (gorilla) + evalplus; code execution sandboxed **in Docker on amo** (never a bare macOS subprocess); generation runs inside bounded 4090 rig jobs (server + driver in one job — no cross-box serving tunnel); scoring artifacts (JSONL transcripts) scored on amo after the job lands.
- [ ] T6 — record: bench (next `.benchmarks` number), disclosure set (see below), harness-validation anchor, update i1371, verdict-lane close, teardown.
- [ ] T7 — τ²-bench telecom DEFERRED with the pre-registered trigger: fires ONLY if PULI_T1 **1.5** wins BFCL-v4-minus-web_search or HumanEval+ outright, or ties Bonsai-2.5 within ±2.0 pts on either (margin fixed here, before T4). Otherwise recorded not-run with this reason.
- [ ] T8 — teardown: rig artifacts per policy; the fork clone stays at the pin (T3 precedent); build dir removed at close.

## Harness-validation anchors (pre-registered)

- Our measured Bonsai-2.5 Q2_0 BFCL-v4-minus-web_search row vs the card's 67.2 (full v4 — directional only, category set differs): if our Bonsai row lands far below every published row, the harness/template fit is indicted BEFORE any Puli-vs-Bonsai reading is made.
- Puli's card rows (v1 54.4 / 1.5 published τ²·τ³·Underdog·ToolBench·IFEval·MuSR·HE+·MBPP+; no published 1.5 BFCL v4 row) are context anchors, never pooled with our measured rows.

## Disclosure set (rides every published row)

v1-vs-1.5 (the cell is **1.5**-vs-2.5), engine + build + commit pin (puli-fork `80478e053`, CUDA), quant file per side (PULI_T1 / Q2_0), greedy-vs-card sampling, `--min-p 0`, reasoning mode + effort, max tokens, truncation counts, BFCL/evalplus harness version pins, the web_search drop and its label, NAL licence note (eval-only, no redistribution). No latency claims (accuracy only); any future latency figure carries bench_preflight PROVENANCE.

## Non-goals

- No Q4_K_M proxy rows in this cell (a proxy row may be a separate labeled lane later).
- No training/corpus work (grammar-not-answers untouched: eval-only).
- No promotion/re-open adjudication here — that is the T5 verdict's successor lane if the trigger fires (i1370's kernel + this cell's read).

## Verdict record

- **R1 REVISE** (session `1b32ae0d-fa8a-43e6-80ba-37f5da4a6af9`, 2026-12-25T06:0xZ): (1) suite pick DO with record fixes — the cards DO share τ²/τ³/BFCL v4 as vendor rows (correct i1365 + i1371); drop web_search (SerpAPI credential); τ² trigger narrowed to Puli-win-or-tie-within-margin. (2) compute posture REVISED — no server in our engine; ONE binary (puli-fork) reads both checkpoints; Bonsai via its Q2_0 file (card: same ternary model; smoke-first per the b11556 garbage warning; fallback = PrismML fork server for PQ2_0, two binaries disclosed); server + generation in ONE bounded rig job; scoring in Docker on amo; pilot ~50/side with the template-parse gate. (3) disclosure DO with additions (greedy-vs-card, `--min-p 0`/reasoning/max-tokens pins, truncation counts, quant filenames). Unchanged: no Q4 proxy rows, no latency claims, sequential checkpoint residency.
- R2: pending — filed with the 1.5-discovery + record corrections landed.
