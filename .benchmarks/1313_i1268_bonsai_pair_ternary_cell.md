# Bench 1313 — i1268 item 1: the Bonsai-2 vs Bonsai-2.5 ternary same-lineage pair cell (the alignment census's ternary posture, first REAL ternary cell)

**Verdict: PASS — the cell's pre-registered gates all green, and the pair's numbered distance is the lane's product: the Bonsai-2→2.5 successor drift reads state 0.127 / koopman 0.234 / haar 0.070–0.099 / kl_mean 0.233 — 3.5–6× ABOVE the dense same-family drift band (0.0226–0.0360) and ~4× BELOW the cross-lineage band (0.496–0.792): the agentic retrain moved the geometry well past quantization-drift, far short of foreign.**

## Cell facts

- **Where/when**: bmo, exclusive managed job `01a25881-8697-770a-aba9-36fd21107bd4` (queued 2026-12-09T02:2xZ, started 02:46:36Z, DONE 02:48:50Z exit 0 — the whole cell incl. builds ran in ~2 min). Artifacts durable at `bmo:~/riir-bench/i1268_cells/cell_20261209T024645Z/{pair,pair_r2,rotate}` + the three logs.
- **Posture**: riir-infer `e8b8ba22`, feature `alignment_census_ternary,bonsai2_hadamard`, release; window 256 (dyadic), k_max 32, matched depths 8, KL positions 8; corpus `~/git/riir-reflex/.raw/datasets/ag_news` (digest recorded in the artifact).
- **Models**: `Ternary-Bonsai-2-27B-PQ2_0.gguf` (digest `b4f6ab953ef6d145…`) vs `Ternary-Bonsai-2.5-27B-PQ2_0.gguf` (`fae96327c296d5fa…`) — BOTH report `qwen35 hybrid | body=ternary (folded) | layers=64 n_embd=5120` (the 64-layer ternary body; same geometry both sides, loads 5.9/6.0 s).
- **Capture cost**: 0.054 s/pos (256 positions = 13.7 s per pass per model) — the decode posture's per-token capture is cheap; the estimated 1–5 s/pos floor was ~20× pessimistic.

## Gates (the pre-registered order, 1268 §Gates)

| Gate | Result |
|---|---|
| G1 determinism ×2 | **PASS** — pair runs 1/2 byte-identical artifacts, digest `3559c109d1296b85…` both (the runner asserted the digest equality; the capture pass itself is arithmetic-stable decode) |
| Rotated-copy falsifier (the coordinate-frame invariance on REAL states) | **PASS EXACT** — all four geometry means + KL read 0.000000 (digest `b365a161b8b85f47…`) |
| Body dispatch | both sides detected ternary BEFORE load; folded posture armed (`bonsai2_hadamard`); the i1269 GPU dense posture was not needed (CPU decode capture is minutes-cheap) |
| Fixture battery (T1–T5) | PASS pre-cell (the gates test + bin `--self-test` 13 gates; the diag run caught the disconnected wv→wo mutation — the fixture pins the connected signal path) |

## The pair's numbers (the lane's first numbered same-lineage ternary distance)

```
means: state 0.126937 | koopman 0.233997 | haar_c 0.069719 | haar_d 0.099085 | kl_mean 0.233164 | kl_max 0.656377
```

- The **state distance grows with depth**: 0.084 (fraction 0.125) → 0.110–0.115 (middle) → 0.186/0.197 (fractions 0.875/1.000) — the retrain diverges most in the LATE blocks. The Koopman ΔH term (0.164–0.281 per fraction) carries the same gradient. This depth gradient is a real, consumer-readable finding: a future re-pin that regresses the late blocks moves THIS term first.
- **Band placement** (informative, not adjudicating — the 1310/1311 bands were measured on dense qwen-family 0.8B pairs at their own regime; this pair is a 64-layer/5120 ternary body at k=32/256): same-family drift 0.0226–0.0360, cross-lineage 0.4964–0.7920. The pair sits between — closer to the middle than to either wall. The honest reading: the 2→2.5 retrain is a geometry event well beyond a format/quantizer drift, and the successor-pair tripwire baseline is now NUMBERED for every future Bonsai re-pin (the lane's stated purpose).

## Provenance

- amocyte: amo zed-58296336@amo, AC plugged, load ~4 (no timing claims in the verdict — the gates are determinism/exactness, not latency); the capture-rate cell (0.054 s/pos) ran on bmo exclusive (the job's own T0 posture, load 2.3 at booking).
- The instrument landed at `e6b39984` (the ternary capture posture + fixture battery + dispatch); the claim lease `zed-58296336@amo, 1796780086, expires 2026-12-11T01:35:00Z` folds with this record.
- Issue 1268 item 1 of the pre-registered remaining order: DONE. Item (3) — the i1254 layer-pair pre-selector — stays gated behind the i1254 claimant's fold (never re-captures under a live claim).

Session: zed-58296336@amo, 1796787000
