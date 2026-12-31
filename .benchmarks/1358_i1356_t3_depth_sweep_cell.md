# Bench 1358 — Issue 1356 T3: the read-DEPTH sweep cell (KVREAD3)

**Status:** LANDED 2026-12-24 — depth restriction GREEN on the 0.8B dense control; ALL FIVE controls PASS (self-map EXACT + null EXACT + engagement + liveness + determinism); the paper's depth shape is **INVERTED on the GDN-heavy hybrid** — the falsifier's disclosed concentration shift, measured, not a refusal.
**Amended by bench 1378 (T7):** the k = 1 inversion holds on two other samples; the k = 3 ratio crosses 1 on both.
**Lane:** riir-infer Issue 1356 T3, on the T1 capture + identity instrument (Bench 1356) and the T2 reach sweep (Bench 1357); Research 066 (arXiv:2611.36917, paper §3 read-depth arm) the mechanistic source.

## What ran

```
cargo run --release --features kv_read_census --bin kv-read-census -- \
  ../riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf \
  --corpus <T1/T2's corpus, reproduced byte-exact> --n 512 \
  --depth --depth-out kvread3_runN.txt   # ×2 runs, 430 s each on amo
```

Corpus = the T1/T2 recipe (riir-infer `AGENTS.md` @ `75a90aee` + katgpt-rs `AGENTS.md` current, concatenated): **148,699 bytes** reproduced byte-exact this session. The KVREAD1 digest reproduced **`91222310f324462e…` byte-identical to the T1/T2 records** — corpus, checkpoint, and machinery cross-land before any restriction arm scored (the T1 identity gate re-verified in the same run: mean |Δ| **exactly 0.0**, plain_nll 4.222682908 == the T1 record).

## Mechanism

READ-DEPTH substitution, plan-wide: the census arms `HybridForwardScratch.read_depth` (a new cfg-gated plan field — the `shift_census` hook shape) and the dense forward's ONE attention site dispatches through `kv_read_census::maybe_substituted_attention_layer`: a mapped layer's **own K/V path runs verbatim** (own W_q/W_k/W_v → own QK-norm → own RoPE → store to its own cache) and **only the attention READ differs**, consuming the mapped kept level's cached rows. `KeepLast(k)` keeps the last k FA levels (dropped early levels read the earliest kept — the nearest kept above them); `KeepFirst(k)` keeps the first k (dropped late levels read the latest kept below them). The `kv_share_align` share-step's cross-level read semantics (`forward_attention_layer_ternary_share` reads the producer cache read-only) mirrored for the dense body, plan-wide — the seam's own ternary forward covers a single (consumer, producer) pair only, not a map; disclosed as the seam note vs the filing.

**Keeping the own write is what buys the SELF-MAP control:** every FA level mapped to ITSELF through the substituted path must reproduce plain BIT-identically — the substituted step's arithmetic is the incumbent's (this catches rope-phase/norm/fold-order drift, the class the no-op null cannot see). The grid runs EQUAL-budget pairs (`keep_first(k)` vs `keep_last(k)`, matched kept count — the fleet's matched-comparison law) and derives the paper's off-by-one pairing from the same rows. No calibration slice: substitution reads real kept rows, never synthetic replacement bytes.

## Results (0.8B dense control, n=512, FA {3,7,11,15,19,23}, kept {1,2,3,4,5})

Mean signed ΔNLL (nats/token; positive = damage); band = query-position quartile:

| k | keep_last overall | keep_first overall | first/last | last bands b0:b1:b2:b3 | first bands b0:b1:b2:b3 |
|---|---|---|---|---|---|
| 1 | **8.802220098** | **1.965684347** | **0.223** | 8.57:9.64:8.08:8.92 | 2.36:2.28:1.49:1.73 |
| 2 | 3.225438531 | 1.505822863 | 0.467 | 3.25:3.38:2.69:3.58 | 1.55:1.77:1.43:1.28 |
| 3 | 1.464028088 | 1.092963343 | 0.747 | 2.20:1.71:0.94:1.00 | 1.15:1.26:0.88:1.09 |
| 4 | 0.635757225 | 0.806298768 | 1.268 | 0.74:0.57:0.50:0.73 | 1.01:1.02:0.65:0.54 |
| 5 | 0.170173957 | 0.644682232 | **3.788** | 0.33:0.10:0.07:0.18 | 0.62:0.74:0.63:0.58 |

Derived paper pairing — `first(m+1)/last(m)` (the paper's unequal-budget shape): m=1 → **0.171**, m=2 → **0.339**, m=3 → **0.551**, m=4 → **1.014**. The paper's 2.5–5.4× LATE>EARLY prior (dense-attention models, FineWeb-Edu) appears **nowhere** on this checkpoint.

## Findings

1. **The depth shape is INVERTED at the low-k end.** Keeping ONLY the last FA level (layer 23) costs **8.80 nats/token** — collapse-class (plain 4.22 → ~13 nats); keeping ONLY the first FA level (layer 3) costs **1.97 nats** — severe but not collapse. At k=1 the first level is worth **~4.5× more** than the last (ratio 0.223). The crossover sits at k≈4: only near the keep-almost-everything end does the paper's direction appear (3.79 at k=5 — the last level, layer 23, is worth more than layer 3 only once layers 3/7/11/15/19 are all already kept).
2. **The falsifier's disclosure is the reading:** "a hybrid/ternary checkpoint may concentrate differently (e.g., GDN-heavy models)" — this 24-layer GDN-dominant hybrid (6 FA layers) concentrates its KV read-dependence **EARLY**. A dense-attention retention prior (PyramidKV's keep-late pyramid) would mis-serve exactly this architecture class — the depth-axis table is the consultation the issue pre-registered.
3. **Cross-instrument echo (hypothesis, disclosed as such):** T1 recorded layer 23's V-row L2 norm at 52.5 — the massive-activation sink class. A sink layer's KV carries outlier mass rather than information-bearing rows, consistent with keep_last(1)'s collapse (nothing readable anywhere) AND with layer 23's marginal value appearing only at k=5 (its own rows are the last thing kept, and by then the rest is gone). The T4 KV-write lesion (layer-grain, with the layer-1 positive control) is the instrument that adjudicates this properly.
4. **Damage is broad, not banded** — keep_last bands are near-uniform (8.1–9.6), unlike T2's reach arm where damage concentrated in late query bands. Level damage and position damage distribute differently; the two axes do not collapse into one.

## Controls (all PASS)

| control | verdict | what it proves |
|---|---|---|
| self-map | **EXACT** | every FA level mapped to itself through the substituted path reproduced plain bit-identically (events 3072 = 6×512) — the substituted step's arithmetic IS the incumbent's |
| null | **EXACT** | the identity map (hook armed, all entries None) reproduced plain bit-identically — the dispatch is a no-op when idle |
| engagement | **PASS** | every restricted pass counted exactly `dropped × window` substituted layer-steps (2560/2048/1536/1024/512) — the hook fired everywhere the plan mapped |
| liveness | **PASS** | at k=1 both arms moved far off exact zero |
| determinism | **PASS** | the anchor arm (keep_last, k=1) re-run reproduced its per-token series bit-identically |

**Payloads:** KVREAD3 `11ff606e4b3878f7…cb154b8a` byte-identical ×2; KVREAD1 `91222310f324462e…` byte-exact (== the T1/T2 records). Payloads pinned in this record; scratch removed.

## Falsifier status (pre-registered, Issue 1356)

- **Shape falsifier:** FIRED AS DISCLOSED — the LATE>EARLY expectation is refuted on this checkpoint; the census reports what it measures and REFUSES only on control failures (all passed). The finding is the product.
- **Reliance-vs-redesign:** these are eval-time restriction prices on the TRAINED model — never a certificate for a retrained read. A retrained hybrid could (and the paper's architecture arm suggests should) re-wire its reads; this table prices only what the current checkpoint depends on.
- **Absolute numbers are priors, not transportable constants:** the paper's 2.5–5.4× and 0.32–0.40 nats are dense-attention measurements; this cell re-measured its own checkpoint, as required.

## Fleet notes

- Scope: the dense qwen3.5-hybrid body. The Bonsai-2.5-27B FA-interleave cell (ternary) needs the same map-driven substitution on the ternary body + a bmo `--exclusive` window — its own lane, gated on this dense control's shape being recorded first (done here).
- The forward hook is compile-gated (`kv_read_census`); the default posture compiles the field and dispatch to nothing — the default-posture clippy ran clean (G3), the feature-posture clippy (lib+bins, `-D warnings`) ran clean, module tests 21 green (18 T1/T2 + 3 T3) debug AND release at one count, bin self-test 10/10.
- The rulewright lane was BLOCKED this session (cargo refine baseline check fails on the sibling's in-flight dory WIP — `baseline_broken`, nothing written); the one mechanical finding in the touched file (T2's pre-existing `needless_range_loop` in the calibration loop, present at `ddb3542b`) was fixed manually and disclosed here.
- Box: amo (M5 Ultra), AC, quiet, release binaries; the measurement is deterministic (byte-identical ×2), so load state does not enter the numbers.

## Records

- Issue 1356 (removed 2026-12-31; parked row in `.research/WAITING.md`) — the controlling record at the time; T3 row updated, lease renewal 2 (expires 2026-12-31T18:30Z, epoch 1798741800).
- Riir-infer `AGENTS.md` lane row updated (T3 landed; T4–T7 remaining).
- Machinery: `src/kv_read_census.rs` (T3 section), `src/deltanet/forward.rs` (`read_depth` plan field + `maybe_substituted_attention_layer` dispatch + `forward_attention_layer_substituted`), `src/bin/kv-read-census.rs` (`--depth`).
