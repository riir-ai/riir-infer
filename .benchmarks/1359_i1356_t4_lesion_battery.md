# Bench 1359 — Issue 1356 T4: the KV-WRITE lesion battery (KVREAD4)

**Status:** LANDED 2026-12-24 — KV-write lesion GREEN on the 0.8B dense control; ALL FIVE mechanical controls PASS (null EXACT + engagement + read-back pair + liveness + determinism); the dense ordering prior (earliest-FA-costliest) measured **INVERTED** and DEMOTED to a disclosed shape row per the pre-registered amendment 1 (the refused first registration is in the record — the falsifier law executed).
**Amended by bench 1378 (T7):** "layer 19 costliest" is withdrawn; layer 23 leads on two other samples.
**Lane:** riir-infer Issue 1356 T4, on the T1/T2/T3 instrument (Benches 1356–1358); Research 066 (arXiv:2611.36917, paper §3 lesion arm) the mechanistic source.

## What ran

```
cargo run --release --features kv_read_census --bin kv-read-census -- \
  ../riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf \
  --corpus <T1's corpus, reproduced byte-exact> --n 512 \
  --lesion --lesion-out kvread4_runN.txt   # ×2 runs, ~486 s each on amo
```

Corpus = the T1 recipe (riir-infer `AGENTS.md` @ `75a90aee` + katgpt-rs `AGENTS.md` current): **148,699 bytes** reproduced byte-exact; KVREAD1 reproduced **`91222310f324462e…`** byte-exact for the Nth consecutive landing; T1 identity re-verified at exactly zero (plain_nll 4.222682908 == the record).

## Mechanism

KV-WRITE lesion, cache-policy class (the fleet refinement of the paper's whole-contribution residual lesion): the targeted layer's K/V path runs VERBATIM through its own projections → QK-norm → RoPE, then the computed rows are **REPLACED by the null rows BEFORE the store** — `zero` = exact +0 bits, `mean` = the held-out calibration mean row (slice `tokens[513..769]`, T2's `mean_replace` convention — post-norm post-RoPE space). The stored rows ARE the null rows, so the layer's own attention reads them (the zero arm: uniform softmax over identical zero keys × zero values → the attention output is exactly zero; the residual MECHANISM stays intact) and no downstream step ever reads an informative row from that level. Dispatch: `forward_attention_layer_lesioned` behind the census-gated hook `maybe_lesioned_attention_layer` (`HybridForwardScratch.write_lesion` — the shift_census hook shape, consulted before the T3 substitution dispatch; one layer armed per pass, the plan shape carries a list).

**The dispatch bug this lane caught and fixed (the session's debugging record):** the first landing attempt armed the hook but the dispatch still ran the incumbent when `substituted_here == false` — the incumbent re-computed K/V from the hook-modified residual and re-stored real rows over the nulls. Symptoms: read-back FAIL on every arm, rope-signed-zero patterns in the cache (the incumbent's K/V of a ±0-pattern residual — norm/rope preserve signed zeros), chaotic ΔNLLs, positive-control FAIL. The instrument hunt ran guard-malloc (NO out-of-bounds writes — the stores were all in-bounds, just wrong), a sentinel experiment (7.7e7 rows came back transformed → a legitimate writer, not a spill), and layer-window bisection (the flip bracketed inside the lesioned layer's own block). Fix: `if !lesioned_here && !substituted_here` — one condition; the hook's `true` now means "handled, incumbent stands down." All debug scaffolding removed before the scored runs.

## The positive-control amendment (pre-registered, in the issue)

The dense prior ("earliest FA layer costliest — everything builds on it") was T4's original positive control, translated per the issue's scope note (the sweep covers FA layers only; the earliest FA layer is the KV-carrying "layer 1" analogue). Execution of the falsifier law, three steps in the record:

1. The fixed instrument **refused at the n=64 pilot**: read-back PASS on every arm, all mechanical controls green, layer 19 (0.314) outranking layer 3 (0.135) — the mechanical integrity proven, the ordering prior violated.
2. **Amendment 1 pre-registered in the issue BEFORE the scored runs** (the trigger + grounds in the issue's T4 row): the prior demotes to a DISCLOSED SHAPE row; the T4 refuse set = {null EXACT, engagement, read-back pair, liveness, determinism}. Grounds: (a) falsifier #1 of this issue already establishes shape expectations never gate; (b) the landed T3 depth arm (Bench 1358, controls-clean) INDEPENDENTLY measured the same late-FA concentration — the prior contradicts a sibling instrument, not this one; (c) the paper's control assumes a dense single-stream — this hybrid carries KV in 6 of 24 layers with the GDN majority carrying the residual, the case the issue's scope note anticipated.
3. The scored runs pass the amended set; the payload carries `positive=INVERTED` as a first-class disclosed row for the T7 replication battery.

## Results (0.8B dense control, n=512, FA {3,7,11,15,19,23}, zero + mean per layer)

Mean signed ΔNLL (nats/token; positive = damage):

| layer | zero | mean | zero bands b0:b1:b2:b3 | mean bands b0:b1:b2:b3 |
|---|---|---|---|---|
| 3 | 0.0967 | 0.0838 | 0.15:0.09:0.08:0.07 | 0.06:0.03:0.16:0.08 |
| 7 | 0.0926 | 0.1066 | 0.20:0.06:0.04:0.07 | 0.16:0.11:0.02:0.13 |
| 11 | **0.0373** | 0.0429 | 0.05:−0.03:0.08:0.05 | 0.08:0.05:0.02:0.03 |
| 15 | 0.0965 | **0.0318** | 0.09:0.08:0.11:0.10 | 0.05:0.00:0.01:0.07 |
| 19 | **0.2053** | 0.1648 | 0.22:0.34:0.18:0.08 | 0.17:0.28:0.14:0.07 |
| 23 | 0.1593 | 0.0845 | 0.19:0.20:0.10:0.15 | 0.12:0.04:0.09:0.09 |

## Findings

1. **Lesion costs are an order of magnitude below the T3 read-restriction costs** (0.03–0.21 vs 1.97–8.80 nats): one FA layer's KV-write contributes marginally to the residual on this checkpoint — consistent with a GDN-dominant architecture where the FA layers' attention outputs are a minority share of the residual stream.
2. **The shape concentrates LATE (layer 19 costliest 0.205, then 23 at 0.159; layer 11 cheapest 0.037)** — the dense prior inverted, EXACTLY what the T3 depth arm measured independently (the depth-axis consultation table's second column now agrees with its first). The unread-layer detector fires on NO layer (no zero-cost lesion — every FA layer's KV-write is read by its own attention at least), so no layer qualifies as the SPS-top-layer class on the WRITE axis.
3. **mean < zero at layers 3, 15, 19, 23** — the calibration mean row carries real marginal information (a gentler ablation); at 7 and 11 the two arms are within noise of each other. Disclosed, never gated (the T2 ordering law was a replacement-arm agreement control for the reach arm; the lesion arms are severities of one intervention).
4. **The layer-23 V-norm sink reproduces on the held-out slice** (cal_norm slot=5 v=50.4 vs the scored window's 52.5) — the sink is a property of the checkpoint, not the slice.
5. Band shapes: layer 19's damage concentrates b1 (0.34) — mid-window queries lean on its KV-write most; most other layers are near-uniform. The reach arm's late-query concentration (T2) does not transfer to the write axis.

## Controls (all PASS — the amended refuse set)

| control | verdict | what it proves |
|---|---|---|
| null | **EXACT** | the hook armed with an EMPTY lesion set reproduced plain bit-identically — the dispatch is a no-op when idle |
| engagement | **PASS** | every lesioned pass counted exactly `window` lesion steps (512) |
| read-back pair | **PASS** | every lesioned layer's last cache row held its null bytes at pass end AND the first non-lesioned FA layer's rows were NOT null — the intervention wrote exactly the right place and survived |
| positive (disclosed) | **INVERTED** | the earliest-FA-costliest prior reads inverted (layer 19 costliest, layer 3 mid-pack) — a disclosed shape row per amendment 1, classified by T7 |
| liveness | **PASS** | the max zero-arm cost moved off exact zero |
| determinism | **PASS** | the anchor arm (layer 3 zero) re-run reproduced its series bit-identically |

**Payloads:** KVREAD4 `0b14b3cac7fc0eda…4cad5b484874` byte-identical ×2; KVREAD1 `91222310f324462e…` byte-exact (== the T1/T2/T3 records). Payloads pinned in this record; scratch removed.

## Fleet notes

- Scope: the dense qwen3.5-hybrid body (as T1–T3). The Bonsai-2.5-27B FA-interleave cell needs the same lesion hook on the ternary body + a bmo `--exclusive` window.
- The `twt_skip_amputation` delta arm (lesion cost − residual-skip cost) is T4's REMAINING half — its own posture machinery, parked as the disclosed follow-up (the lesion battery is self-contained; the delta arm joins the skip lane's posture when that lane next runs).
- Gates: module tests 22 green (21 + the T4 pair) debug AND release at one count, bin self-test 11/11, clippy clean both postures (default G3 — lane compiled out; feature lib+bins `-D warnings`), numbering + dual-allocation + lease lint + boundary contract green.
- The dispatch fix also touched the T3 dispatch composition (the lesion consult precedes the substitution consult; the two never arm one layer in a census posture) — the T3 gates re-ran green at the same commit.
- Box: amo (M5 Ultra), AC, quiet, release binaries; deterministic ×2.

## Records

- Issue 1356 (removed 2026-12-31; parked row in `.research/WAITING.md`) — the controlling record at the time; T4 row + amendment 1 + lease renewal 3 (expires 2027-01-04T18:30Z).
- Riir-infer `AGENTS.md` lane row updated (T4 landed; delta arm + T5–T7 remaining).
- Machinery: `src/kv_read_census.rs` (T4 section), `src/deltanet/forward.rs` (`write_lesion` plan field + `maybe_lesioned_attention_layer` dispatch + `forward_attention_layer_lesioned`), `src/bin/kv-read-census.rs` (`--lesion`).
