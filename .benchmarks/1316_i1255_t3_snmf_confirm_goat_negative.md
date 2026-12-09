# Bench 1316 — i1255 T3: the SNMF group-candidate confirmation GOAT — CLOSED NEGATIVE (a_vs_c), with the FastICA finding of record

**Cell:** riir-infer Issue 1255 T3, executed on amo by the pre-registered posture (`.issues/1255` prereg block, commit `583c23bc`, committed BEFORE the run). Run: started 2026-12-08T20:48Z, finished ~23:56Z (wall ≈ 3.1 h; SNMF pass ≈ 75 min + ICA pass 10,069 s ≈ 2.8 h). Verdict read 2026-12-09T15:5xZ at the hot-swap resume (the cell outlived the Zed restart — nohup).

## Provenance

- Oracle: the completed 1241 base table (pulled to `~/riir-bench/i1255/base/neuron_census.canonical`), weights digest `bebb4377…` (cursor + T4-consume base pin), 86,016 rows, 510 SwitchFound, overall rate 0.593% — the Bench-1309 execution-identity law (deterministic per-candidate verdicts; the base table IS the interventional measurement).
- Capture identity: BOTH T0 pins reproduced at load — layer 0 `dbab1042…` ✓, layer 3 `e33cd18d…` ✓ (refused loud otherwise; neither drifted).
- Window class census (arm (b)'s labels): [0, 0, 36, 732] positions — classes 2 (Business) + 3 (Sci/Tech) present, one-vs-rest screens on both.
- ICA status: 23/24 layers Converged (m_eff 64), layer 20 Failed (4 unstable components, best-effort directions per the module contract — disclosed); unstable counts 0–4 elsewhere.
- Receipt: `~/riir-bench/i1255/t3_cell/receipt.md`; log `run.log` (kept as cell provenance). Decision layer: `src/snmf_confirm.rs` (8 fixture gates); orchestration `examples/snmf_t3_confirm_cell.rs`.

## The read (verbatim from the receipt)

```
- arm (a): nominated 5861 deduped 4403 confirmed 90 density 0.02044
- arm (b): nominated 6000 deduped 6000 confirmed 33 density 0.00550
- arm (c): nominated 1536 deduped 698 confirmed 43 density 0.06160
- arm (d): nominated 6000 deduped 6000 confirmed 37 density 0.00617
- a_vs_b: ratio 3.716 lcl95 2.546 wilson 3.712
- a_vs_c: ratio 0.332 lcl95 0.236 wilson 0.331
verdict: Negative { failed: ["a_vs_c"] }
```

Floors: ALL THREE deciding arms ≥ 30 confirmations (a 90, b 33, c 43) — a real NEGATIVE, not UNDECIDED. Arm (d) random control 0.617% vs the base rate 0.593% ✓ (the oracle join is consistent with the sweep's own population statistics).

## Verdict: NEGATIVE per the pre-registered bars

- **(a) vs (b) — PASS on its own bar:** SNMF group delegates confirm at **3.72×** the shipped activation screen's density (2.04% vs 0.55%), LCL95 2.55 > 1.0, Wilson crosscheck 3.71 agreeing. The group tier decisively beats census_screen as a candidate generator.
- **(a) vs (c) — FAIL, decisively:** FastICA kurtosis-ranked components confirm at **3.0× the SNMF density** (6.16% vs 2.04%; the ratio 0.332 vs the ≥1.25 bar; LCL95 0.236). The classical decomposition's top components are the strongest candidate generator measured on this checkpoint — 10.4× the random rate.
- Per the pinned rule ("failing EITHER deciding comparison closes NEGATIVE — one clear failure decides"), **T3 closes NEGATIVE and the SNMF group lane demotes with the census** (the shared kill bar, `census_screen` docstring discipline). **T4 (the katgpt-spectral `snmf_features` primitive home) does NOT open** — its gate was "only if T3 passes both deciding bars".

## The finding of record

The 1255 question ("do SNMF groups beat the per-unit tiers at the same budget?") resolves: the group tier DOES beat the per-unit activation screen (3.7×) — but the §3-mandated classical arm it was supposed to dominate instead dominates IT (3×). On the dense qwen35 hybrid fixture, the concentration ordering of true interventional down_proj effects is: **FastICA top-kurtosis components (6.2%) > SNMF group delegates (2.0%) > census_screen AUROC (0.55%) ≈ random (0.62%)**. Two honest disclosures: (i) arm (c) ran supply-short (1,536 nominees, 698 after dedupe — the prereg's disclosed posture) — its density is measured on its kurtosis-ranked front, which is exactly the arm's claim; (ii) one ICA layer (20) returned best-effort directions (Failed, 4 unstable) — no per-layer split was pre-registered, so the pooled read stands. The ICA-primed candidate tier is a REAL lead for any future census-priming lane — but it is a NEW pre-registration (arm change), never a retune of this closed cell (the i1241 re-open-bar law). The census lane's standing posture (report/diagnosis instrument, offline only) is unchanged.

Provenance: amo, nohup, box shared with sibling lanes (disclosed — correctness-class cell, no latency claim); session zed-0e5eab1e@amo, epoch 1796831372. Teardown: `/tmp/i1255-t`, `/tmp/i1255-smoke`, `/tmp/i1255-probe` removed at close; the cell state dir (`~/riir-bench/i1255/t3_cell/`) KEPT as verdict provenance.
