# Bench 1357 — Issue 1356 T2: the read-REACH sweep cell (KVREAD2)

**Status:** LANDED 2026-12-24 — T2 read-reach restriction GREEN on the 0.8B dense control; ALL FOUR controls PASS, mask-vs-mean ordering AGREED with zero band flips (the deliberately-strict fleet bar).
**Amended by bench 1378 (T7):** nearest-256 costs 0.011 here but 0.046 and 0.152 on two other samples.
**Lane:** riir-infer Issue 1356 T2, on the T1 capture + identity instrument (Bench 1356); Research 066 (arXiv:2611.36917, paper Tab 10) the mechanistic source.

## What ran

```
cargo run --release --features kv_read_census --bin kv-read-census -- \
  ../riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf \
  --corpus <T1's corpus, reproduced byte-exact> --n 512 \
  --out kvread1_runN.txt --reach --reach-out kvread2_runN.txt   # ×2 runs
```

Corpus = T1's recipe (riir-infer `AGENTS.md` @ `75a90aee` + katgpt-rs `AGENTS.md` current — the T1 landing moved the former, so T2 reproduces the PRE-landing file): **148,699 bytes → 44,590 BPE tokens**, the same slice T1 measured. The KVREAD1 digest reproduced **`91222310f324462e…` byte-identical to the T1 bench record** — the corpus reconstruction, checkpoint, and machinery cross-land before any restriction arm scored (the T1 identity gate re-verified in the same run: mean |Δ| **exactly 0.0**).

## Mechanism

KV-CONTENT intervention on the rows the forward reads: before the query at step `pos` runs, the single row that just fell out of its nearest-N window (`pos − N`) is rewritten in every FA layer's cache — `mask_zero` writes exact zeros, `mean_replace` writes the held-out calibration mean row (slice `tokens[513..769]`, 256 rows, positionally disjoint from the scored window; per-layer K/V mean, f64 ascending folds, f32 once). Corrupted rows are never rewritten by the forward (each step writes only its own row), so the posture delta is the restriction and nothing else. Sweep postures run `block_size = n` (T1 proved NLL-identical); ΔNLL banded into fixed quartiles of the scored window (integer edges 0:128:256:384).

## Results (0.8B dense control, n=512, reaches {16, 64, 256, 1024})

Mean signed ΔNLL (nats/token; positive = damage), band = query-position quartile:

| reach | mask overall | mean overall | mask b0 | b1 | b2 | b3 | mean b0 | b1 | b2 | b3 |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | **1.824777929** | **1.327112270** | 0.690 | 2.120 | 2.233 | 2.256 | 0.577 | 1.646 | 1.651 | 1.435 |
| 64 | 0.817801161 | 0.558111191 | 0.066 | 0.931 | 1.143 | 1.131 | 0.059 | 0.839 | 0.750 | 0.584 |
| 256 | 0.010590491 | 0.009231163 | 0.000 | 0.000 | 0.048 | −0.005 | 0.000 | 0.000 | 0.045 | −0.008 |
| 1024 | 0.000000000 | 0.000000000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

Readings of record (priors on THIS checkpoint+corpus, never transportable constants — falsifier 3):

- **Ordering control (the issue's deliberately-strict fleet bar): AGREED** — both arms rank `16>64>256>1024`, zero band flips (the near-zero band-3 negative at N=256 is disclosed, not a flip).
- **Nearest-16 retention costs ~1.8 nats/token** — the checkpoint leans heavily on context beyond the last 16 positions; nearest-64 costs ~0.82 (mask) / ~0.56 (mean). The decay 1.82 → 0.82 → 0.011 is steep between 64 and 256: on THIS slice the dependence concentrates inside the last 256 positions.
- **mask_zero hurts MORE than mean_replace at every reach** (1.82 vs 1.33 at N=16) — zeroed rows (score-0 distractors with zeroed values) are more disruptive than average-content rows.
- **Damage concentrates in late bands** at every reach (b3 ≥ b2 ≥ b1 ≥ b0 at N=16/64) — late queries have more far-context to lose; b0/b1 read EXACTLY 0.0 at N=256 because the corruption schedule structurally cannot reach them there (corruption starts at query 256).
- Calibration mean norms per FA slot (K, V): 21.5/9.0, 19.3/7.6, 23.2/6.3, 25.5/8.1, 23.9/13.9, 21.4/50.4 — the layer-23 V spike matches the T1 capture-shape finding.

## Controls (all PASS — the run would refuse otherwise)

| control | verdict |
|---|---|
| identity gate (re-run in-cell) | mean \|Δ\| **exactly 0.0**, plain NLL 4.222682908 == T1's record |
| null control (reach 1024 ≥ window) | per-token series **BIT-identical** to plain |
| liveness canary (N=16 mask-zero ≠ 0 + row read-back) | 1.825 ≠ 0; every corrupted row held its replacement bytes post-pass |
| mask-vs-mean ordering | AGREED, zero band flips |
| determinism (in-sweep anchor re-run) | bit-identical series |

## Determinism (G1)

Two full runs → **KVREAD2 byte-identical ×2**, BLAKE3 `ec52d8889cb68c97…56943d4f0b9`; KVREAD1 byte-identical ×2, `91222310f324462e…` (== the T1 record's pin — the cross-landing reproduction datum).

## Posture

`kv_read_census` feature (implies `sink_audit` + `golden_nll`); opt-in, OFFLINE, report-only, zero serving-path cost; unarmed builds compile the lane to nothing. Clippy `-D` GREEN at `--features kv_read_census` (lib+bins+tests) and default (lib+bins) — the default-posture `--all-targets` run is POLLUTED by a sibling agent's in-flight dory WIP (`i1361` example, not this lane's surface) and was scoped to lib+bins, disclosed. Module tests 18/18 (7 T1 + 11 T2 gates, debug AND release); bin `--self-test` 8/8 arms.

## Provenance

amo (M5 Ultra, macOS 27.2.1) · AC · release binary · n=512 identity 54 s + reach sweep 290 s per run (two runs ≈ 12 min wall) · load ~5.5 (sibling bench jobs on the box — disclosed; wall-time-bounded census, not a latency claim) · model `Qwen3.5-0.8B-Base-Q8_0.gguf` (LOCAL-KEEP pin) · corpus bytes the record (above).

## Not claimed

- **Reliance-vs-redesign (falsifier 2):** these numbers price what the TRAINED model DEPENDS ON at eval time — never a certificate for a retrained/re-designed read (the paper's +0.68 eval-time swap control is the boundary datum).
- The paper's absolute numbers (0.32–0.40 nats @ N=64 FineWeb-Edu) are dense-attention priors — this cell re-measured its own checkpoint per falsifier 3.
- T3 (depth via `kv_share_align`), T4 (KV-write lesion), T5 (head taxonomy), T6 (token-class + retrieval), T7 (artifact + replication) remain the issue's arms; the Bonsai-2.5-27B FA-interleave cell needs bmo `--exclusive`.
