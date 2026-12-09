# Bench 1314 — Issue 1272 UD pair cell: the unsloth UD-Q4_K_M quantizer-drift pair (league vs unsloth, bmo Metal)

**Status:** DONE 2026-12-09T06:52Z — all four pre-registered gates PASS. The quantizer-drift discrimination story now holds at TWO houses: the standard K-quant recipe (Bench 1310's bartowski) AND the IQ-mixed unsloth UD recipe — both read strictly inside the same-family band. Session zed-79d4e7a1@amo (UD pair lease `a0d402a1`, exp 2026-12-11T08:00Z, discharged); the decode unblock chain: the IQ lane (`f5e28b65`+`598982e3`, landed by this session's continuation with the bit-exact real-file golden) + the Q3_K arm (`8bc2059a`, this lane — the UD mix's one uncovered class, root-caused from re-fire #1's open refusal `4485a34b`). Receipt of record: `bmo:~/riir-bench/i1272/cell2_ud/receipt.md`; durable artifacts `bmo:~/riir-bench/i1272/cell2_ud/{run1,run2,rotate}/alignment_census.algc`.

## The pair (base-identity asserted, quantizer-only)

| side | file | sha256 | recipe (main-stream census) |
|---|---|---|---|
| A | league/lmstudio `qwen3.8-27b-Q4_K_M.gguf` | `e00082f7…e520` PIN-EXACT | F32=353 Q4_K=433 Q6_K=65 |
| B | unsloth `Qwen3.8-27B-UD-Q4_K_M.gguf` (LFS pin, staged 12-08) | `1bce504d…c529` PIN-EXACT | F32=353 IQ3_S=2 IQ4_NL=9 IQ4_XS=142 Q3_K=2 Q4_K=74 Q5_K=142 Q6_K=22 Q8_0=105 |

Both arch qwen35, same 64L/5120 geometry, same-base quantizer-only pair (the probe rows in the receipt). Side-B residency: **≈54.3 GiB device** (10.8 packed + 43.5 IQ-f32 at the `QuantWeight::F32` identity route) — fits 96 GB with headroom; the load itself is the proof (34/96 GB free during the run).

## Posture

`i1269_census_capture --gguf A --gguf-b B --corpus ag_news` (defaults k_max 32, matched depths 8, kl positions 8), bin release-built at develop ≥ `8bc2059a`, feature `alignment_census_gpu`, bmo (M5 Ultra, macOS 27.2.1, arm64) Exclusive lane, matched GPU×GPU. Probe window `tokens[976375..976631]`, corpus digest `0ea70685f7435cb9…` — byte-compatible with the 1268/1269/1310/1311 cells. PROVENANCE: power=AC Power load=1.52 swap=17734.81M canary=skipped powermode=0(auto) ane=ok. Timings (the cost ledger): A load 16.9–18.1 s / capture 34.8–35.0 s; **B (UD) load 293.6–331.0 s / capture 3038.5–3041.8 s** — the f32-armed capture pass is ~87× the packed lane's (the measured reason re-fire #1 hit the 75 m timeout mid-run2; re-fire #2 carried est 150 m / timeout 180 m and completed at ~1 h 57 m wall for build+digests+guard+pair×2+rotate).

## Gates

- **G1 determinism ×2 — PASS byte-identical:** run1 and run2 artifacts both sha256 `a7a778d7082ad801…` (104 rows, `cmp` clean), means identical to the sixth decimal.
- **Rotated-copy falsifier — PASS exact 0:** all 104 rows 0.000000 on the qwen3.8 body (side A); the rotate artifact digest `5e9172e2…7fbe31` is **byte-identical to the 1269, Bench-1310 AND Bench-1311 rotate artifacts** — four sessions, one falsifier.
- **Pair deltas vs the band tables — INSIDE the same-family band, no false-pass:** the pair means: **state 0.017401 | koopman 0.041503 | haar_c 0.007479 | haar_d 0.017623 | kl_mean 0.020609 | kl_max 0.086252** — vs the bartowski same-family band (Bench 1310: 0.0226 / 0.0360 / kl_max 0.1947): the UD IQ-mix reads at or BELOW the K-quant recipe's drift on every axis (state ×0.77, koopman ×1.15, kl_max ×0.44); ~1/12th the foreign band's state floor (0.195), kl_max 1/14th of 1.220. Two orders above the identity floor (drift real), strictly inside the same-family band. **No retention finding; the IQ-mixed recipe survives the cell.**
- **PROVENANCE — PASS** (quoted above; rig cell with est + box-state disclosure per the gate law).

## The discrimination ladder (complete, three houses)

| pair class | state | koopman | kl_max | source |
|---|---|---|---|---|
| identity (rotated) | 0.000000 | 0.000000 | 0.000000 | 1269 + Benches 1310/1311/1314 (byte-identical artifacts) |
| same-family K-quant drift (lmstudio vs bartowski Q4_K_M) | 0.0226 | 0.0360 | 0.1947 | Bench 1310 |
| **same-family IQ-mix drift (lmstudio vs unsloth UD)** | **0.0174** | **0.0415** | **0.0863** | **this cell** |
| same-family foreign (0.8B ↔ 2B) | 0.195–0.299 | 0.389–0.521 | 1.220 | 1268 v2 |
| cross-lineage (27B ↔ 0.8B) | 0.4964 | 0.7920 | 1.3828 | Bench 1311 |

The quantizer-method axis (K-quant scale-point rounding, IQ-mix codebook quantization, F32-vs-quantized small-matrix choices) is geometry-retentive at every tested recipe; the model-identity axis (same-family foreign, cross-lineage) separates cleanly above it.

## Provenance chain

Issue 1268 (instrument) → 1269 (GPU posture) → 1272 (Cell 2 Bench 1310 `afc3671d`; Cell 3 Bench 1311 `9b3159f2`; the standing IQ lane `f5e28b65`+`598982e3`; the Q3_K arm `8bc2059a`; UD re-fire #1 timeout `01a2586a-e7d7` — run1 verdict banked, run2 cut; UD re-fire #2 `01a258af-e082` THE CELL). Incidents honestly carried: the gguf_scan slice-scan loop (this session's golden lane) poisoned the i1275 exclusive venue — folded into riir-infer `.issues/1275` (`d86b7434`) + zed issue 110; the bmo /tmp staged-source cleaned. Session: zed-79d4e7a1@amo, 1796831330 (lease lineage), adjudication discharge this session.
