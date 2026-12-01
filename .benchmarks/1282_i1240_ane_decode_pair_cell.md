# Bench 1282 — Issue 1240 T1/T4: the ANE↔decode contention pair cell (co-residency GO at this encode intensity)

**Verdict: T4 GO — delegated-verdict AGREE round 1 (session `956eff84-71a5-4480-98b7-61ad108d7158`, 2026-12-01).** Resident decode keeps **≥99% tok/s** beside a background ANE batch-encode stream at ~3.5k tps. Research cell — **no production flag flips**; the background-core idea graduates from open question to viable-pattern-at-this-load, T3 (the real cache-upkeep PoC) is its consumer-gated next step.

**PROVENANCE (T0 preflight, amo M5 Ultra, alone posture):** `power=AC Power load=2.36 swap=4865.19M canary=skipped powermode=0(auto) ane=ok` — preflight PASSED; **swap 4.87 GB disclosed** (same for both arms — no comparison bias, recorded per the box-state law). Model `Ternary-Bonsai-2.5-27B-PQ2_0.gguf`; artifacts `~/riir-bench/i1240_ane_artifacts`; corpus reflex `.raw/datasets_t20k/massive_intent_en`. Orchestration: `scripts/i1240_ane_decode_pair_cell.sh` (in-repo, verbatim), rig job `01a22fee-a027` Exclusive, exit 0.

## Results (3 interleaved rounds, ctx-2048, 512 tokens, median-of-3 per arm)

| round | decode alone tok/s | decode under ANE tok/s | decode delta | ane alone (E) | ane under decode (B) |
|---|---|---|---|---|---|
| 1 | 60.25 | 60.15 | 0.9983 | tps=3578.9 | tps=3489.9 |
| 2 | 60.48 | 59.88 | 0.9901 | tps=3594.6 | tps=3455.6 |
| 3 | 60.50 | 59.34 | 0.9808 | tps=3493.7 | tps=3403.4 |

- **Decode delta mean 0.9897 (−1.03%)**; worst single round −1.9% — every round passes the pre-registered <5% GO bar **individually** (the GO does not depend on averaging).
- **ANE encoder own-cost (E→B): mean −3.0%** (−2.5/−3.9/−2.6%) — the arms genuinely overlapped and competed (a near-zero decode delta alone could have meant the load never ran; the ANE-side cost proves it did).

## The five verdict amendments (all folded)

1. **GO is scoped to this encode intensity** — a small English encoder at ~3.5k tps beside a bandwidth-bound 27B PQ2_0 decode; anemll's contention mechanism is shared DRAM bandwidth, so a heavier ANE model could cost decode more. **T3 must re-measure decode impact with its own workload — this cell's GO does not transfer.**
2. **Downward trend recorded**: decode-under-ANE falls round over round (−0.17% → −1.0% → −1.9%) and the ANE-alone baseline dipped in round 3 (3493 vs ~3590) — consistent with thermal build-up (T5's own note: ANE loses 30–45% after ~4 min continuous). n=3 cannot separate trend from noise; **T3 must be a sustained run ≥10 min** to expose whether the delta grows toward 5%.
3. **The asymmetry inversion is a DIRECTION, not a finding**: ANE-side hit > GPU-side hit in all 3 paired rounds (vs anemll's opposite ordering), but the ANE-alone baseline itself varies ~3% round-to-round and 3-of-3 is only p = 0.125 on a sign test — **directionally inverted, not significant at n = 3**. **T2 (attribution telemetry: bandwidth/clock/power) stays OPEN** — this cell collected no telemetry; the inverted direction is its input, never its answer.
4. **Attempt history disclosed** (only the successful attempt produced numbers — nothing cherry-picked): v1 `d9b69caf` failed fast on the /tmp warm-build purge (load bin missing — the pre-registered stale-precondition class); v2 rc=4 (build leg: `sentencepiece-sys` cmake absent from the rig-runner's non-login PATH); v3 exit 1 (T0 preflight load 6.64 > 6.0 — the build-tail decay of my own compile legs); v4 exit 1 (quiet-gate contender refusal — a foreign compile wave landed mid-T0); v5 attempt 1 hit a contender wave (the retry ladder's cooldown absorbed it), attempt 2 ran clean to completion.
5. **reflex Issue-123 reconciliation**: the 3–45% ANE→GPU skew band was measured on heavier or unattributed ANE loads; this cell's −1% at a measured ~3.5k tps encode sits far below it — the two results are complementary (load-intensity-dependent), not contradictory.

## Disposition

- **T1 ticked** (the pair cell ran to its bars) + **T4 ticked** (this adjudication).
- **T2 open** (attribution telemetry — bandwidth/clock/power on amo, exclusive rig run once the tool exists); **T3 open** (the cache-upkeep PoC — consumer-gated: riir-refine `index_cache` embedding lane or reflex corpus embeddings; sustained ≥10 min, own decode-impact measurement); **T5 open** (lane-intel write-back to the ANE lane doc — lands with the close note).
- Task IDs: `01a221c0-04d3`-class cells stay train-lane property (the 719 closure's cell — unrelated arc, same rig); this cell's job = `01a22fee-a027`.
- Records: `~/riir-bench/i1240_cells/` (durable, amo-side: cell.log + 12 per-arm logs + summary.md + preflight.txt) + this file. Issue fold rides the same commit (lease closed; the commit hash lands on the issue status line).
