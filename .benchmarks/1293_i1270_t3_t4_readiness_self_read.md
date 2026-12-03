# Bench 1293: i1270 T3+T4 — held-out self-read arm + months readiness verdict (qwen3.5-0.8B dense)

**Status:** recorded 2026-12-03 — T4 + T3 first real cell; report-only (the readiness bands are PAPER-PINNED constants, falsified on the first consumer cell, never retuned).
**Code:** see Issue 1270 T3/T4 landing note (feature `target_geometry_census`, bin `target-geometry-census --readiness`, payload CGEO1 **v2**).
**Box:** m3 (Apple M-series laptop), ON BATTERY (79%→75%, discharging), load 4–10/16 (a sibling katgpt-rs agent busy), 32 GB free. Measurement cell, NOT a latency claim — timings indicative only.

## Setup

- Model `riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf` (digest `70fd9c83d63454ae…`), 24 layers, n_embd 1024, matched layers `[2,5,8,11,14,17,20,23]` (Bench 1292 setup unchanged).
- **T4 self-read:** per depth, a balanced 2-fold cross-fit closed-form (dual/kernel) ridge least-squares read-out F̂ of the target from the states (`λ = 1e-3·tr(K)/n_fit`, pinned); fit on one fold, predict the other, swap; CKA(F̂, F) over all n held-out predictions. Folds on their own SplitMix64 stream keyed on the probe digest — the T1/T2 rows are **bit-identical to Bench 1292** (verified row by row, both concepts). Control: the same factorization fitted to the 4 shuffled-target permutations, CKA vs those targets (mean).
- **T3 readiness:** months-offset arithmetic (`"3 months after October is"` → ` January`), 4 fixed exemplars (SplitMix64 on the months probe digest), the 128 OTHER (start, offset∈1..11) pairs as held-out queries, restricted argmax over the 12 month tokens (each verified single-token after its own prompt; first-index ties), chance 1/12.

## Cell A — months-circle (n = 12, df = 2), `--readiness`

Artifact `e0ac65f3847363e3cad4651a00a48583310b88d340ac9fb3719a3d0f859a86eb`, 80 rows — **G1 byte-identical ×2** (incl. the readiness record). Capture 0.7 s; readiness probe 128 prefills ≤ 38 tokens in 159 s / 207 s (battery + load).

| depth | layer | n_fit | interp | held-out self-read | self-shuffled control |
|---|---|---|---|---|---|
| 0.125 | 2 | 6 | true | 0.400798 | 0.190579 |
| 0.250 | 5 | 6 | true | **0.437985** | 0.219817 |
| 0.375 | 8 | 6 | true | 0.374866 | 0.220492 |
| 0.500 | 11 | 6 | true | 0.367932 | 0.214730 |
| 0.625 | 14 | 6 | true | 0.363871 | 0.216012 |
| 0.750 | 17 | 6 | true | 0.227901 | 0.213188 |
| 0.875 | 20 | 6 | true | 0.138175 | 0.180838 |
| 1.000 | 23 | 6 | true | 0.093715 | 0.176714 |

**Readiness record:** accuracy **22/128 = 0.1719** (chance 0.0833, ~2×) → **EARLY**; no negative-gain warning. Geometry at the T4-peak depth 0.250 (layer 5): clean CKA 0.649586 vs shuffled floor 0.348744; held-out self-read 0.437985 vs control 0.219817. Query-set digest `bb796c96…b3adcb3f`.

## Cell B — numbers-helix_N 0..999, `--readout last-token` (n = 1000, df = 11)

Artifact `055eddfb8740666d144b43ab5d757e4cfdf9f2cc224cb696c6a3d0f04dbb4772`, 80 rows (single run; G1 rests on the fixture battery + Cell A ×2). Capture 1000 prefills 413.5 s (battery/load; 180.7 s in Bench 1292), census arithmetic 11.9 s.

| depth | layer | n_fit | interp | held-out self-read | self-shuffled control |
|---|---|---|---|---|---|
| 0.125 | 2 | 500 | true | 0.989639 | 0.009270 |
| 0.250 | 5 | 500 | true | 0.985684 | 0.007742 |
| 0.375 | 8 | 500 | true | 0.985835 | 0.008219 |
| 0.500 | 11 | 500 | true | 0.982911 | 0.008044 |
| 0.625 | 14 | 500 | true | **0.991563** | 0.006847 |
| 0.750 | 17 | 500 | true | 0.984200 | 0.007636 |
| 0.875 | 20 | 500 | true | 0.982461 | 0.007859 |
| 1.000 | 23 | 500 | true | 0.975071 | 0.006987 |

No readiness record: the numbers concept is REFUSED typed (`MultiTokenAnswer` — qwen35 splits digits, a first-token argmax is not the concept's accuracy).

## Readings

1. **The degeneracy law is handled, not hidden:** every self row carries `interp = true` (n_fit−1 ≤ k): the IN-SAMPLE read-out would fit any target (fixture F12 measures 0.999999 on a SHUFFLED target over random states), so only the held-out read is reported. The held-out read is asked in the df-wide read-out space, so the substrate's shape-degeneracy flag is clear on every self row (`F̂-degen false`) — unlike the 1024-wide clean rows of Bench 1292.
2. **Months:** the held-out self-read beats its control ~2× at depths 0.125–0.625 and falls to/below control at 0.875–1.0 — the same mid-band-peak / late-collapse profile as the clean CKA. With 6-item folds this is a small-n read; quote against its control only.
3. **Numbers: the held-out read-out is near-perfect (0.975–0.992 vs control ~0.008) — inflated by the last-token confound** (Bench 1292 reading 5): the readout token IS the last digit, so the period-2/5/10 blocks are linearly decodable from token identity alone. This is NOT evidence of a helix; the honest numbers self-read needs a 3-digit-chunk tokenizer family (the cross-family second cell).
4. **Readiness:** months 0.17 accuracy → EARLY (below the pinned 0.50 edge): by the paper's inverted-U the prior's gain is still rising here, peak expected in 50–75%. The months self-read (0.438) sits below the paper-endpoint line's zero-gain CKA 0.5335 (PROVENANCE interpolation between two published points — not a verdict input): a self-read months target would, by that line, not be worth training toward at this checkpoint.

## PROVENANCE (paper, NOT measured here)

- arXiv:2611.38504 via riir-train Research 509: inverted-U in capability, peak +11.7 pts at 50–75%, negative above ~80% (TL;DR; the §1 row says ~90% — the conservative 0.80 edge is pinned per the issue's pre-registration); self-read targets work 75–85% as well as the clean helix; noise law CKA 0.95→0.29 maps +11.8→−6.9 pts.
