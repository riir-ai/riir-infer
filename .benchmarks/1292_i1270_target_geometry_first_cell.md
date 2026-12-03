# Bench 1292: i1270 — the target-geometry census first real cell (qwen3.5-0.8B dense, months-circle + numbers-helix_N)

**Status:** recorded 2026-12-03 — T1+T2 receipts; bands NOT pinned (first cell, the regime law).
**Code:** `a4b9ac72` (feature `target_geometry_census`, bin `target-geometry-census`, payload CGEO1 v1).
**Box:** m3 (Apple M-series laptop), ON BATTERY (84%, discharging), load ~2/16, 30 GB free — a measurement cell, not a latency claim; timings below are indicative only.

## Model + probe

- Model: `riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf` (the 1268 standing dense fixture; digest `70fd9c83d63454ae…`), 24 layers, n_embd 1024. Matched depths 8 → layers `[2, 5, 8, 11, 14, 17, 20, 23]` (the 1268 `layer_at_fraction`, consumed).
- Prefix: empty (each item prompt is the item alone). One whole-prompt capture prefill per item via the `closed_form_write::CaptureSink` seam; readout = the residual at the item's final token. Shuffles 4 (regime floor = their mean). Ladder ε ∈ {0.25, 0.5, 1, 2, 4, 8} × σ_F, off-manifold noise.

## The identification finding (strict posture)

`tokenizer.ggml.pre = qwen35` splits every digit: `" 0"` → 2 tokens (`" "`, `"0"`), `" 123"` → 4. The issue's premise ("every number ≤ 999 is single-token in the qwen3.5-family vocabulary") is FALSE — the strict `single-token` posture refuses loud typed, as pre-registered:

```
Error: numbers-helixN: item " 0" is 2 tokens under the strict single-token readout — unidentifiable for this checkpoint family
```

The months are all single-token (`ĠJanuary` … `ĠDecember` in-vocab). The numbers cell below runs the explicit opt-in `--readout last-token` posture (carried per row; never pooled with single-token rows).

## Cell A — months-circle, single-token (n = 12, df = 2)

Artifact digest `4f86545d86b4bd3da947109dbd187a0eed1355f5fd46b09c1952c644cc0f1d1b`, 64 rows — **G1 byte-identical ×3** (two bounded-cache runs + one unbounded-cache run: the cache sizing does not perturb the states). Capture 12 prefills 2.7 s (bounded KV; 63.9 s unbounded).

| depth | layer | k | degen | clean CKA | shuffled floor | ladder ε=0.25…8 | monotone |
|---|---|---|---|---|---|---|---|
| 0.125 | 2 | 11 | true | 0.615188 | 0.359040 | 0.5746 0.5174 0.4154 0.3316 0.3041 0.3014 | yes |
| 0.250 | 5 | 11 | true | 0.649586 | 0.348744 | 0.6048 0.5386 0.4187 0.3189 0.2850 0.2806 | yes |
| 0.375 | 8 | 11 | true | 0.626075 | 0.349790 | 0.5854 0.5255 0.4166 0.3254 0.2942 0.2901 | yes |
| 0.500 | 11 | 11 | true | 0.631311 | 0.350659 | 0.5910 0.5307 0.4201 0.3265 0.2939 0.2893 | yes |
| 0.625 | 14 | 11 | true | 0.622908 | 0.345846 | 0.5820 0.5216 0.4120 0.3202 0.2888 0.2847 | yes |
| 0.750 | 17 | 11 | true | 0.508697 | 0.309637 | 0.4683 0.4214 0.3483 0.2969 0.2861 0.2896 | NO |
| 0.875 | 20 | 11 | true | 0.505149 | 0.290647 | 0.4528 0.3933 0.3048 0.2474 0.2386 0.2449 | NO |
| 1.000 | 23 | 11 | true | 0.413797 | 0.231704 | 0.3518 0.2893 0.2084 0.1692 0.1739 0.1869 | NO |

## Cell B — numbers-helix_N 0..999, last-token (n = 1000, df = 11)

Artifact digest `347a212261fa4f85b90248d528e3e42967b1887deef1b115a1176bd21aa127c2`, 64 rows — **G1 byte-identical ×2**. Capture 1000 prefills 180.7 s; census arithmetic 6.3 s. Max item tokens 4.

| depth | layer | k | degen | clean CKA | shuffled floor | ladder ε=0.25…8 | monotone |
|---|---|---|---|---|---|---|---|
| 0.125 | 2 | 999 | true | 0.537808 | 0.013478 | 0.5125 0.4496 0.2983 0.1278 0.0444 0.0189 | yes |
| 0.250 | 5 | 999 | true | 0.532736 | 0.012041 | 0.5077 0.4451 0.2948 0.1255 0.0426 0.0173 | yes |
| 0.375 | 8 | 999 | true | 0.572258 | 0.011724 | 0.5452 0.4778 0.3158 0.1334 0.0442 0.0170 | yes |
| 0.500 | 11 | 999 | true | 0.569797 | 0.011049 | 0.5426 0.4752 0.3137 0.1321 0.0435 0.0165 | yes |
| 0.625 | 14 | 999 | true | 0.600665 | 0.011949 | 0.5725 0.5019 0.3320 0.1403 0.0464 0.0176 | yes |
| 0.750 | 17 | 999 | true | 0.570967 | 0.011399 | 0.5448 0.4781 0.3166 0.1339 0.0441 0.0164 | yes |
| 0.875 | 20 | 999 | true | 0.560956 | 0.011675 | 0.5356 0.4703 0.3120 0.1326 0.0441 0.0168 | yes |
| 1.000 | 23 | 999 | true | 0.360363 | 0.009216 | 0.3434 0.3013 0.2002 0.0862 0.0305 0.0135 | yes |

## Readings (no verdict — the regime law)

1. **Both concepts read well above their own regime floor at every depth**: numbers ~45–50× the shuffled floor (0.53–0.60 vs ~0.012) mid-band; months ~1.8× (0.62–0.65 vs ~0.35). The floors differ by 30× between the two k/n regimes — exactly why rows are never pooled across (n, k, df).
2. **Depth profile**: both concepts peak mid-band (months at layer 5, numbers at layer 14) and drop at the final layer (numbers 0.36, months 0.41) — the read-out layer re-shapes away from the designed manifold.
3. **shape_degenerate = true on EVERY row** (k = n−1: n_embd 1024 ≥ n−1 for both n = 12 and n = 1000). By the substrate's Appendix-B law a high value here does not certify relation MATCHING on its own; the shuffled floor is the discriminating baseline in this regime. A non-degenerate read needs n > n_embd + 1 items (or a projected/reduced state basis) — T3 inherits this.
4. **The real-state ladder is monotone for numbers (8/8 depths) but NOT for months at the three deepest layers** — at n = 12 the noised-target CKA falls to the small-n chance level and wanders at ε ≥ 4. The T2 property is fixture-proven on the planted battery (CKA(F, F+sN) provably strictly decreasing via the off-manifold noise construction); on real states it is a measured row, never a gate.
5. **Readout confound (numbers)**: the last-token readout's final token IS the last digit, so the period-10 (and period-2/5) blocks of the helix are partly answered by token identity alone. The months cell (single-token, no confound) is the cleaner T1 reading for this family; a numbers reading free of the confound needs a 3-digit-chunk tokenizer family (llama-bpe `\p{N}{1,3}`) — the cross-scale/cross-family second cell.

## PROVENANCE (paper, NOT measured here)

arXiv:2611.38504: CKA 0.95 → +11.8 pts gain; CKA 0.29 → −6.9 pts. Quoted beside the ladder only (the Research-509 weakest-point law); nothing above is a gain claim.

## Reproduce

```bash
CARGO_TARGET_DIR=/tmp/i1270 cargo build --release -p riir-infer-core --features target_geometry_census --bin target-geometry-census
B=/tmp/i1270/release/target-geometry-census; G=../riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf
$B --self-test                                                    # 31 fixture gates
$B --gguf $G --out /tmp/cgeo/months --concept months              # Cell A (strict)
$B --gguf $G --out /tmp/cgeo/num --concept numbers --readout last-token   # Cell B
$B --gguf $G --out /tmp/cgeo/strict --concept numbers             # the typed strict refusal
```
