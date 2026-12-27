# Issue 1371 — the Puli quality cell (ternary class, shared eval suite) — the i1365 T5 quality axis

**Status:** OPEN — filed 2026-12-25 from the i1365 T5 adjudication (bench 1369; verdict session `17c58fb5` AGREE r1). The league retarget was refused on CAPABILITY (no GPU kernel — issue 1370); the QUALITY axis stays unmeasured head-to-head. ⚠ 2026-12-25 correction: the two cards DO share τ²/τ³/BFCL v4 as VENDOR-REPORTED rows (see Context) — context, never a head-to-head; the by-us shared-suite cell below stands.
**Claimed:** Puli@amo, 1798330316, expires 2026-12-29T00:30:00Z
**Claim renewal 2 (BFCL memory cats + scoring legs):** Puli@amo, 1798354130, expires 2026-12-29T06:30:00Z

**2026-12-25T06:23Z takeover (Puli@amo):** lease re-pointed from zed-3cf58fe7@amo — continuation of the same lane per the watch-53 work order. The embedded-claim-line defect was already fixed in `cc7d98a4` and `claim_lease_check.py --item 1371` reads it LIVE; the remaining defect was the holder inbox (the previous thread instance). T1a v2 build job `34cb52ad` adopted — its completion is read via `rig log 4090 34cb52ad`, never the old inbox.

## The ask (the verdict's constraints, verbatim-class)

- [ ] **Ternary-class comparison** — run the shared eval suite on PULI_T1 (the fork's CUDA build on the 4090 — the pin is `80478e053`, their `llama-server` carries the type — or the MLX pack), against Bonsai-2.5 PQ2_0 on OUR engine or the fork (same class). The league law: quant-class-compatible rows only.
- [ ] **A Q4_K_M run is a PROXY row** — stock llama-server on the dense 1.5 file is opponent-side convenience (the issue's serving note) and must be labeled proxy, never a class-compatible result (never-cross-quant law).
- [ ] **Model-version disclosure** — the published evals quoted in issue 1365 are Puli **1.5**'s; the only PULI_T1 GGUF on HF is **v1** (measured in T3/T4/T5). Any ternary-class quality cell on v1 is v1-vs-2.5; the 1.5 PULI_T1 file landing on HF upgrades the row (file swap + re-run, no lane change — the same precondition issue 1370 carries).
- [ ] Suite candidates (owner-call lane): the suites both cards publish are disjoint — the honest move is ONE suite run by us on both checkpoints (τ²-bench / Underdog / HumanEval+ class on the agentic-tool axis where Bonsai-2.5's AppWorld/SWE numbers live nearest), NOT a literature cross-read.

## Routing

The 4090 (fork CUDA `llama-server` + our Bonsai seat) is the runner; the eval-suite pick + spend is an owner-visible lane (eval compute) — file rig jobs with est, never unbounded. Consumer if the quality axis ever WINS: the i1365 T5 re-open adjudication (with 1370's kernel) and the decision-index lane (riir-rethink) for the serving-side read.

## Context

**2026-12-25 CORRECTION (claim-time sweep, zed-3cf58fe7@amo):** this issue's founding premise — "the suites both cards publish are disjoint" — is FALSE as written. The Bonsai-2.5 HF card (prism-ml/Ternary-Bonsai-2.5-27B-GGUF README, fetched 2026-12-25) publishes τ²-Bench **82.0**, τ³-Bench **73.9**, BFCL v3 native 72.6, BFCL v4 **67.2**, AppWorld **90.5** — it shares τ²/τ³/BFCL v4 with the Puli v1 card (τ² 80.6 / τ³ 62.0 / BFCL v4 54.4). These are VENDOR-REPORTED rows on different harness runs: context, never a head-to-head; the by-us shared-suite cell below stands (that is the honest read this issue exists for). Issue 1365's "no shared suite on record" line carries the same correction.

**2026-12-25 UPGRADE DISCOVERED AT CLAIM TIME:** the **1.5 PULI_T1 GGUF has landed on HF** — `aliuider/Loyal-Puli-1.5-30B-GGUF` carries `Loyal-Puli-1.5-30B-PULI_T1.gguf` (7,485,182,176 B, SHA256SUMS-pinned, repo lastModified 2026-12-24T15:21:41Z). The v1-only premise carried by issues 1365/1369/1370/1371 (and bench 1369's "version-confounded" note) went stale hours after the T5 cell measured v1. Per this issue's own rule the cell runs on **1.5**: file swap + re-run, no lane change — the version confound dissolves for the ternary row. The 1.5 chat template is the Meta-harmony-style format (`to=self/commentary/user`, `<atem:function_calls>`) — the pilot's template-parse gate decides whether the fork's llama-server parses it; a parser failure is scored as harness invalid, never a model failure.

Bonsai-2.5 rows on record: tool avg 77.2 / AppWorld 90.5 / SWE-bench-V 75.6 / agentic coding 54.2 (issue 1365 facts block; per-suite tool rows now on the card — see the correction above). Puli v1 card rows: τ² 80.6 · τ³ 62.0 · BFCL v4 54.4 · Underdog 78.3 · Tool Bench 64.0 · IFEval 84.3 · IFBench 44.7 · MuSR 61.8 · HumanEval+ 76.2 · MBPP+ 65.9. Puli 1.5 (published; **ternary now locally measurable** — see the upgrade above): τ² 82.4 · τ³ 66.3 · Underdog 87.5 · Tool Bench 91.0 · IFEval 88.2 · MuSR 65.5 · HumanEval+ 82.9.
