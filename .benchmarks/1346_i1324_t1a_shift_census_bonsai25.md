# Bench 1346 — i1324 T1a: the shift-census instrument's Bonsai-2.5-27B real read (ternary body, amo)

**Lane:** riir-infer `.issues/1324_async_decode_lane.md` T1a (the per-layer one-token-shift conversion census; arXiv:2612.13771 distill) — the TERNARY half.
**Session:** zed-3d65feb9@m3, 2026-12-19. Instrument commits: riir-infer `9552796b` (the ternary shift seam) + `c9ab59ea` (`--body ternary`) + `dbdf7d8a` (the issue record).

## What ran

The opt-in `shift_census` instrument over the TERNARY decode body
(`forward_attention_layer_shifted_ternary`, the packed-body twin of the dense
seam — the identical register-swap contract, the identical five-leg canary
set, the si/HiSA-combining loud refusals). `CensusBody` parameterizes ONE
census driver over both bodies, so this read and bench 1345 share every
canary helper. One frozen read per suite: the SHIFTC1 artifact IS the read.

Command (booked amo job `01a28dd0`, runner `a58208cb`, exit 0):

```
cargo run --release --features shift_census,bonsai2_hadamard --bin shift-census \
  -- --gguf /Users/katopz/git/riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf \
  --corpus /Users/katopz/riir-bench/i1117_128k/corpus_128k.txt \
  --out /tmp/i1324-census/shiftc1_bonsai25.bin \
  --window 384 --needles-per-family 12 --body ternary
```

Booking lineage: bmo `01a28889` (undeclared sibling mirror — the sprint!326
T2 refusal), bmo `01a28c17` (cancelled never-started, queue-starved behind
the i1332 14h arms — the 4090 orchestrator's move suggestion), amo
`01a28dce` (CORPUS-MISSING typed precheck), amo `01a28dcf` (mirror-root cwd
— the log's own `cd <repo>` note), amo `01a28dd0` GREEN. The corpus shipped
m3→amo for this cell: 813,129 B, sha256 prefix `4c6a342b7e3002a6` verified
on both boxes (the digest-pinned bench-1345 copy).

## Box state

amo (M5 Ultra class), shared lane (5c thread caps; the runner caps
CARGO_BUILD_JOBS=5 / RAYON_NUM_THREADS=5), idle box at booking (the
orchestrator's queue read). Census wall 1431.3 s (~9 passes ≈ 159 s/pass,
cold release build included in the job wall). Not a latency claim — a
census wall for repro planning.

## Result

Base posture (unshifted): corpus pooled NLL **2.956492** (384-token
teacher-forced window, 383 scored positions), needle exact **1.0000**
(24/24 instances), needle pooled NLL 0.077413.

Per-layer one-token-shift rows (ΔNLL = shift − base; needle-NLL = Δ pooled
answer-token NLL; exact-drop = base − shift instance-exact):

| layer | ΔNLL | needle-NLL Δ | exact | exact-drop | verdict |
|---|---|---|---|---|---|
| 3  | +0.008891 | −0.003641 | 1.0000 | 0.0000 | Pass |
| 7  | −0.003088 | −0.000367 | 1.0000 | 0.0000 | Pass |
| 11 | +0.024697 | −0.005940 | 1.0000 | 0.0000 | Pass |
| 15 | +0.001424 | −0.009708 | 1.0000 | 0.0000 | Pass |
| 19 | +0.003630 | −0.010137 | 1.0000 | 0.0000 | Pass |
| 23 | +0.011830 | −0.000569 | 1.0000 | 0.0000 | Pass |
| 27 | +0.003432 | −0.005249 | 1.0000 | 0.0000 | Pass |
| 31 | −0.004522 | −0.010222 | 1.0000 | 0.0000 | Pass |
| 35 | +0.006030 | −0.007865 | 1.0000 | 0.0000 | Pass |
| 39 | +0.007159 | −0.007721 | 1.0000 | 0.0000 | Pass |
| 43 | +0.021803 | +0.012616 | 1.0000 | 0.0000 | Pass |
| 47 | +0.006316 | +0.000214 | 1.0000 | 0.0000 | Pass |
| 51 | +0.023214 | +0.019986 | 1.0000 | 0.0000 | Pass |
| 55 | +0.004203 | +0.004610 | 1.0000 | 0.0000 | Pass |
| 59 | +0.046517 | +0.131552 | 0.9167 | **0.0833** | Pass |
| 63 | +0.064826 | +0.049912 | 1.0000 | 0.0000 | Pass |

(Values transcribed verbatim from the run's stdout; the run log is the
authority. The stdout wall-line's "body dense" is a cosmetic print bug —
the ARTIFACT's meta records `body = "ternary"` correctly; the print is
fixed in the T1b unit.)

**16 FA layers** (interval 4 over 64 blocks — the Bonsai-2.5 pin) — **15/16
Pass**, ΔNLL −0.005…+0.065, needle exact 1.0000 across the board except:

**Layer 59 is the concentrated-damage layer**: needle exact 1.0000 → 0.9167
(−8.33pp, the largest in the set, BELOW the 15pp `CATASTROPHIC_DROP`
tripwire → Pass) with ΔNLL +0.0465 and needle-NLL +0.1316 — the
layer-19-of-0.8B / layer-35-of-the-paper analog on this checkpoint. Layer
63 carries the largest ΔNLL (+0.0648) at zero exact damage.

The ternary 27B absorbs the shift ~an order of magnitude better than the
dense 0.8B (bench 1345: ΔNLL +0.048…+0.152 with a −95.8pp catastrophic
layer; this read: ΔNLL ±0.065 with an −8.3pp worst layer) — scale +
ternary redundancy, exactly the direction the eligibility table wants.

## Canary floors — ALL TRUE (exit 0 proves the floors held)

determinism_x2 / score_pass / fresh_bit_identity / consumed_is_previous /
disarm_inert — the same five-leg contract as the dense read (bench 1345),
executed through the SAME driver (`CensusBody::Ternary`).

## Provenance pins

- model: `Ternary-Bonsai-2.5-27B-PQ2_0.gguf` (amo: the models-cache symlink
  via riir-train/data, `test -f` verified) — whole-file digest pinned in
  the artifact
- corpus: `/Users/katopz/riir-bench/i1117_128k/corpus_128k.txt` (shipped
  m3→amo this cell; sha256 `4c6a342b…` the bench-1345 copy)
- artifact: `~/riir-bench/i1324_t1a/shiftc1_bonsai25.bin` (durable home on
  m3; the run wrote amo's `/tmp/i1324-census/shiftc1_bonsai25.bin`) sha256
  `8f9a39b4f6a966ab014325de2f463094c65ba793adb0c1e75ba2cc20036cf9a5`
  (SHIFTC1 payload digest `a440497d64019f84…`, 1808 B, round-trip verified)
- needle builder: seeded LCG seed 0x1324, digest-pinned in the artifact
- feature posture: `shift_census,bonsai2_hadamard` (the folded file's
  run-time feature, the sink_audit posture)

## Reading + what stays open

- The T1a eligibility table for Bonsai-2.5-27B: 15 layers with ~zero
  exact damage; layer 59 the concentrated-damage outlier at 8.33pp
  (passing). **T1b next**: the cumulative census in ascending
  retention-damage order (the 15 zero-drop layers by ΔNLL ascending, then
  59 last), the retention band = the paper's ≤3.0pp cumulative
  needle-exact-drop edge, re-reading after each addition — output the
  largest retention-passing set 𝒦 + its pinned KV share
  S_K = (|𝒦|/16) × 0.72 (the POSTURE AMENDMENT's f32 read share), then the
  T2a preregistration with the measured bar.
- The stdout "body dense" print bug: cosmetic, fixed with the T1b unit.
