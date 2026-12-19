# Bench 1347 — i1324 T1b: the cumulative multi-layer census on Bonsai-2.5-27B (ternary body, amo)

**Lane:** riir-infer `.issues/1324_async_decode_lane.md` T1b (the T2a licence: single-layer retention ≠ multi-layer retention). Instrument commit: riir-infer `fe7f9868` (`run_census_cumulative` + the T1BC1 artifact + the bin's `--t1b` posture).
**Session:** zed-3d65feb9@m3, 2026-12-19.

## What ran

The T1b ladder over the T1a artifact's damage-ascending order (bench 1346's
rows: exact-drop ascending, then ΔNLL, then layer index), the
**pre-registered band = 3.0pp cumulative needle-exact-drop** (the paper's
training-free per-layer evidence size — recorded before the run, never a
retune), needle + ΔNLL re-read after each addition, one frozen read per
ladder step. The order consumed: the on-box T1a artifact
`/tmp/i1324-census/shiftc1_bonsai25.bin` (payload `a440497d64019f84`, bench
1346's frozen read — consumed, not re-run).

Command (booked amo job `01a28dec`, runner `b1fe5615`, exit 0):

```
cargo run --release --features shift_census,bonsai2_hadamard --bin shift-census \
  -- --gguf .../Ternary-Bonsai-2.5-27B-PQ2_0.gguf \
  --corpus /Users/katopz/riir-bench/i1117_128k/corpus_128k.txt \
  --out /tmp/i1324-census/shiftc1_bonsai25_t1b.bin \
  --window 384 --needles-per-family 12 --body ternary \
  --t1b --t1a-artifact /tmp/i1324-census/shiftc1_bonsai25.bin
```

## Result

Base: corpus pooled NLL **2.956492**, needle exact **1.0000** (bench
1346's base, reproduced bit-consistently through the same posture).

The ladder (|K| = the set size after the addition):

| \|K\| | added | corpus-NLL | ΔNLL | exact | cum-drop | verdict |
|---|---|---|---|---|---|---|
| 1 | 31 | 2.951971 | −0.004522 | 1.0000 | 0.0000 | Pass |
| 2 | 7 | 2.949247 | −0.007245 | 1.0000 | 0.0000 | Pass |
| 3 | 15 | 2.951971 | −0.004521 | 1.0000 | 0.0000 | Pass |
| 4 | 27 | 2.966635 | +0.010142 | 1.0000 | 0.0000 | Pass |
| 5 | 19 | 2.967430 | +0.010938 | 1.0000 | 0.0000 | Pass |
| 6 | 55 | 2.969141 | +0.012648 | 1.0000 | 0.0000 | Pass |
| 7 | 35 | 2.985766 | +0.029273 | 1.0000 | 0.0000 | Pass |
| 8 | 47 | 3.001612 | +0.045120 | 1.0000 | 0.0000 | Pass |
| 9 | 39 | 3.017550 | +0.061058 | 1.0000 | 0.0000 | Pass |
| 10 | 3 | 3.031272 | +0.074780 | 1.0000 | 0.0000 | Pass |
| 11 | 23 | 3.045185 | +0.088693 | 1.0000 | 0.0000 | Pass |
| 12 | 43 | 3.113411 | +0.156919 | 0.9167 | **0.0833** | **RefusedCatastrophic** |

(Values transcribed verbatim from the run's stdout; the run log is the
authority.)

**|𝒦| = 11 of 16 FA layers · S_K = 0.4950** (11/16 × the 0.72 f32 read
share per the POSTURE AMENDMENT — the formula's share term disclosed beside
the number). `stopped_at_band = true`.

## The finding of record

**The stack crossed the band at layer 43 — a layer whose SINGLE-layer
exact-drop is 0.0000** (bench 1346's row). The cumulative damage is not the
sum of the single-layer damages: the ΔNLL compounding is visible in the
ladder (+0.089 at 11 layers vs the single-layer reads' ±0.065 max), and the
12-layer stack crossed the needle band at 8.33pp with layer 43 in the set.
This is the T1b premise measured: **single-layer licence ≠ multi-layer
licence** — the paper's h-hop compounding law applies at our scale, and the
T2a converted set is the 11-layer prefix, not the 16-layer full set. (Layer
59 — the single-layer 8.33pp outlier — would have crossed the band
immediately at its addition; the stack broke EARLIER than the outlier's
position.)

## The T2a preregistration (recorded BEFORE any booking — the issue's law)

**Bar: wall-ratio ≥ 1 + 0.25 × S_K = 1 + 0.25 × 0.4950 = 1.12375** vs
dense-strict at 128K on the converted set 𝒦 = {31, 7, 15, 27, 19, 55, 35,
47, 39, 3, 23} (the 11-layer prefix, in damage-ascending addition order).
Retention: per-family needle + ΔNLL within the lossy-surface promotion
bands — the shifted-reference walk pins re-pinned per-posture (bit-exactness
claims only vs the SHIFTED reference, never the incumbent).
**Falsifier: below the formula-bar closes the dense-async lever class on
this hardware with the record** (Metal unified-memory bandwidth may simply
not price KV reads the way discrete HBM does — that IS the finding).
The T2a implementation (the async schedule over the converted set on the
serving forward) is the next unit; the booking follows this preregistration.

## Provenance pins

- model: `Ternary-Bonsai-2.5-27B-PQ2_0.gguf` (amo, the models-cache symlink)
- corpus: `/Users/katopz/riir-bench/i1117_128k/corpus_128k.txt` (sha256
  `4c6a342b…`, shipped m3→amo in the bench-1346 cell)
- T1a input artifact: `/tmp/i1324-census/shiftc1_bonsai25.bin` (payload
  `a440497d64019f84`, bench 1346's frozen read)
- artifact: `~/riir-bench/i1324_t1a/shiftc1_bonsai25_t1b.t1bc1` (durable
  home on m3; the run wrote amo's `/tmp/…/shiftc1_bonsai25_t1b.t1bc1`)
  sha256 `3030b6a26ba033897315855395556905b9033d5a4f60821ed4fe175a3902c1f7`
  (T1BC1 payload digest `0b4f59ae166ad1d9…`)
- ladder wall 954.0 s (12 shifted runs + 1 base ≈ 73 s/pass on the warm
  target); feature posture `shift_census,bonsai2_hadamard`
- band 0.030 / read-share 0.72 — both echoed by the run (the numbers the
  verdict rode)
