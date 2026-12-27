# Bench 1378 — Issue 1356 T7: replication over two new context samples (KVREAD7)

**Status:** LANDED 2026-12-27 (katgpt-rs-d5@amo). Four of five pre-registered shape claims hold on both new samples. **P2 (layer 19 is the costliest KV-write lesion) is WITHDRAWN.** All controls PASS in all 14 cells.

Pre-registration: `bb958dda`, pushed before S2 or S3 was scored. Classifier: `src/kv_read_replication.rs` (`a69ce68e`).

## What ran

Qwen3.5-0.8B-Base-Q8_0, n = 512, arm defaults of T2–T6.

- **S1:** the frozen recipe corpus. T2–T5 were re-run and reproduced all recorded pins (KVREAD1 `91222310…`, 2 `ec52d888…`, 3 `11ff606e…`, 4 `0b14b3ca…`, 5 `85720b15…`). KVREAD6 is T6's committed file, not a re-run.
- **S2:** the disjoint second half of that corpus (same genre).
- **S3:** a Rust source file (different genre).

```bash
kv-read-census <model> --corpus <sample> --n 512 --reach --reach-out kvread2.txt   # likewise the other arms
kv-read-census --replicate A.txt B.txt --out kvread7.txt
```

## Shape claims

| claim | S1 | S2 | S3 | verdict |
|---|---|---|---|---|
| P1 first/last at k = 1 is < 1 | 0.223 | 0.226 | 0.218 | **HOLDS** |
| P2 layer 19 is the costliest zero lesion | 19 (0.205) | 23 (0.216; layer 19 0.107) | 23 (0.239; layer 19 0.193) | **WITHDRAWN** |
| P3 reach-16 mask cost, band 3 > band 0 | 2.26 / 0.69 | 2.47 / 0.64 | 2.94 / 0.67 | **HOLDS** |
| P4 NIAH exact > passkey exact | 24 / 0 | 24 / 0 | 24 / 0 | **HOLDS** |
| P5 L23H6 tops layer-23 lift | 39.3 | 59.3 | 38.1 | **HOLDS** |

## Row classes against S1 (1.5× bar)

| arm | rows | S2 replicates / varying / not | S3 replicates / varying / not |
|---|---|---|---|
| T2 reach | 8 | 4 / 4 / 0 | 6 / 2 / 0 |
| T3 depth | 15 | 14 / 0 / 1 | 13 / 1 / 1 |
| T4 lesion | 12 | 6 / 5 / 1 | 9 / 3 / 0 |
| T5 heads | 144 | 115 / 29 / 0 | 120 / 24 / 0 |
| T6 classes + retrieval | 20 | 18 / 2 / 0 | 19 / 1 / 0 |

The tallies are not a score: T2 includes two exact-zero null rows, T6 twelve saturated or near-saturated retrieval rows.

## Corrections to earlier records

1. **T4 (bench 1359), costliest layer.** Layer 19 leads on S1 only. Per-layer lesion sizes are the least stable numbers in the census (S2: 6 of 12 replicate).
2. **T6 (bench 1361), "induction carries the highest reach-64 Δ".** Wrong on T6's own table: first-occurrence was higher (0.964 vs 0.887). Induction leads on S3 (2.057 vs 0.796) and trails on S2 (0.552 vs 0.953), so there is no stable class order.
3. **T3 (bench 1358), "the paper's direction appears only at k ≥ 4".** The k = 3 ratio is 0.747 / 1.016 / 1.114, so the crossover sits at k = 3–4 and depends on the sample. k = 1, 2 (inverted) and k = 4, 5 (paper's direction) agree on all three.
4. **T2 (bench 1357), nearest-256 is nearly free.** The mask cost is 0.011 / 0.046 / 0.152. On code it is 14× the S1 figure: do not size a 256-row window from S1.

## Observed after the fact (not pre-registered)

- Layer 11 is the cheapest zero lesion on all three samples (0.037 / 0.006 / 0.041).
- Previous-token mass is the most stable head measure: 48 of 48 heads replicate on both samples.
- Passkey bits/byte reads exactly 2.906687083 in 6 of 9 cells across unrelated filler. The passkey arm looks saturated at this window, so P4 shows that the gap repeats, not how large it is.

## Provenance

amo (M5 Ultra, macOS 27.2.1), AC power, shared rig jobs, 1m load 8–11 with sibling builds running. One core per cell; S1 7 min, S2 and S3 9 min each. No latency claim. Payloads: `.benchmarks/i1356_t7/`.

## Not claimed

- One checkpoint, 512 tokens, three samples. Two of the samples are the same genre.
- The untrained-init control (optional in the issue) was not run.
- Bonsai-2.5-27B (the issue's second cell) and the T4 `twt_skip_amputation` delta arm are unmeasured.
- These price what the trained model depends on. They do not certify a KV retention or precision policy.
