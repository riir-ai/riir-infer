# Bench 1375 — Issue 1364 T5: kept-throughput A/B, VALID on the third attempt — both pre-registered bars PASS

The third T5 cell (the two NO-VERDICT priors: [bench 1363](1363_i1364_t5_first_cell_invalid.md) — the BARE arm's 2× swing under 149 daemon blips, the load gate pinned there; [bench 1366](1366_i1364_t5_second_cell_load_gate_fired.md) — amo's night window churned, the gate refused 5/5 pairs). Amendment 4 routed the retry to an ISOLATED bmo exclusive window; this cell ran there and validated **5/5 pairs**.

## Posture

- bmo EXCLUSIVE rig lane, job `1a4e496f` (2026-12-27 14:59–15:14 local, ~15 min). Model `/Users/katopz/uzu27b/models/qwen3.8-27b-Q4_K_M.gguf` — the league dense posture (Issue-1176 default arms), release build + `drift_correct` (the served-path `λ·lossy + μ` epilogue), `RIIR_DRIFT_GUARD_CORRECT` armed (PROMOTE-ONLY), drift_guard exact-twin sampling stride 256.
- `scripts/i1364_t5_cell.sh` (the pinned script — it measures and records, it never re-derives the bars). pp2048 pure prefill; each invocation = the bench bin's own median-of-3.
- Settle discipline per pair (the gate's own contract): settled windows between invocations, per-pair load1 maxima **1.98–2.37**, every pair `VALID`; pre-smoke settled 170 s at load1 1.96. Job log: bmo `/Users/katopz/.agent-mail/jobs/logs/01a2b4d3-c178-7400-97d9-d67a1a4e496f.log` (survives; the mirror work dir with `preflight.txt` was swept post-job — the log's settled/load lines are the surviving box-state quote, disclosed, never silent).

## Results — 5 interleaved BARE/CORRECTED pairs at pp2048

| pair | BARE tok/s | CORRECTED tok/s | corrected/bare | pair load1 max |
|---|---|---|---|---|
| 1 | 953 | 933 | 0.9790 | 2.37 |
| 2 | 943 | 931 | 0.9873 | 2.22 |
| 3 | 951 | 937 | 0.9853 | 2.22 |
| 4 | 946 | 932 | 0.9852 | 2.06 |
| 5 | 948 | 930 | 0.9810 | 2.11 |

**Median-of-medians: BARE 948 · CORRECTED 932 · ratio 0.9831** (median of per-pair ratios 0.9852 — both aggregations agree; the bar reads either way).

## Adjudication against the pre-registered bars (pinned 2026-12-24, issue 1364)

- **Throughput bar ≥ 0.97: PASS at 0.983** — the served-path epilogue (one output-bandwidth pass + a cached-params launch per prefill GEMM) costs **1.5–1.9% prefill throughput** (worst pair 0.979), inside the pre-registered 3% tail at every pair, not just in aggregate. **The fit-and-report-only fallback is NOT triggered** — the correction keeps its full served-path posture.
- **Retention bar ≤ 2 of 48 flips: PASS at 0** — the two 48-token greedy walks are **byte-identical** (id lists and text), the expected outcome on a clean real model, recorded. Disclosure carried from the cell: the walk is decode-only (the guarded prefill seam never fires in it; the corrected arm's walk census reads samples=0), so the retention leg proves decode-path identity and prefill correctness rides the **T3 GPU cell** (`tests/i1364_drift_correct_t3_gpu.rs` — epilogue drift 0 ulp vs the exact twin, 258 dispatches).
- **Guard events on the clean model: zero** — the corrected prefill arms' census: 31 samples over 8 families, **0 breaches / 0 latched / 0 fallbacks / max_div 0.000e0**; no latch, no grace event, no fallback on either arm across the whole cell.

## Verdict

**T5 VALID — both bars PASS.** Issue 1364 closes T1–T5 complete. Posture UNCHANGED by pre-registration: `drift_correct` stays **opt-in** (feature out of `production`), `RIIR_DRIFT_GUARD_CORRECT` stays PROMOTE-ONLY — the T5 bars were the arm's validity gate, never a promotion gate; promotion remains a separate owner-visible act. The arm is now MEASURED end to end: T1 fixture corpus → T2 closed-form fit → T3 served-path GPU law → T4 GOAT cell 6/6 → T5 real-cell kept-throughput at equal retention.

Full text of the prior cells: benches 1363 + 1366; the task's pre-registration lives in the issue (`git log --follow -- .issues/1364_drift_guard_ttc_anchor_correction.md`). Session: katgpt-rs-a8@m3, epoch 1798341354.
