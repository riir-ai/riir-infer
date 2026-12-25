# Issue 1371 — the Puli quality cell (ternary class, shared eval suite) — the i1365 T5 quality axis

**Status:** OPEN — filed 2026-12-25 from the i1365 T5 adjudication (bench 1369; verdict session `17c58fb5` AGREE r1). The league retarget was refused on CAPABILITY (no GPU kernel — issue 1370); the QUALITY axis stayed unmeasured head-to-head: Puli's published evals and Bonsai-2.5's share no suite.
**Claimed:** zed-3cf58fe7@amo, 1798177423, expires 2026-12-27T05:45:00Z

## The ask (the verdict's constraints, verbatim-class)

- [ ] **Ternary-class comparison** — run the shared eval suite on PULI_T1 (the fork's CUDA build on the 4090 — the pin is `80478e053`, their `llama-server` carries the type — or the MLX pack), against Bonsai-2.5 PQ2_0 on OUR engine or the fork (same class). The league law: quant-class-compatible rows only.
- [ ] **A Q4_K_M run is a PROXY row** — stock llama-server on the dense 1.5 file is opponent-side convenience (the issue's serving note) and must be labeled proxy, never a class-compatible result (never-cross-quant law).
- [ ] **Model-version disclosure** — the published evals quoted in issue 1365 are Puli **1.5**'s; the only PULI_T1 GGUF on HF is **v1** (measured in T3/T4/T5). Any ternary-class quality cell on v1 is v1-vs-2.5; the 1.5 PULI_T1 file landing on HF upgrades the row (file swap + re-run, no lane change — the same precondition issue 1370 carries).
- [ ] Suite candidates (owner-call lane): the suites both cards publish are disjoint — the honest move is ONE suite run by us on both checkpoints (τ²-bench / Underdog / HumanEval+ class on the agentic-tool axis where Bonsai-2.5's AppWorld/SWE numbers live nearest), NOT a literature cross-read.

## Routing

The 4090 (fork CUDA `llama-server` + our Bonsai seat) is the runner; the eval-suite pick + spend is an owner-visible lane (eval compute) — file rig jobs with est, never unbounded. Consumer if the quality axis ever WINS: the i1365 T5 re-open adjudication (with 1370's kernel) and the decision-index lane (riir-rethink) for the serving-side read.

## Context

Bonsai-2.5 rows on record: tool avg 77.2 / AppWorld 90.5 / SWE-bench-V 75.6 / agentic coding 54.2 (issue 1365 facts block). Puli v1 card rows: τ² 80.6 · τ³ 62.0 · BFCL v4 54.4 · Underdog 78.3 · Tool Bench 64.0 · IFEval 84.3 · IFBench 44.7 · MuSR 61.8 · HumanEval+ 76.2 · MBPP+ 65.9. Puli 1.5 (published, NOT locally measurable in ternary until the file lands): τ² 82.4 · τ³ 66.3 · Underdog 87.5 · Tool Bench 91.0 · IFEval 88.2 · MuSR 65.5 · HumanEval+ 82.9. No overlap — the cell must run at least one shared suite both sides.
