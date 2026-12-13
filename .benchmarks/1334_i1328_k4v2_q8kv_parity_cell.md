# Bench 1334 — Issue 1328 task 2: the k4v2 KVarN challenger vs the Q8KV-class incumbent on the REAL folded fixture (the Q8KV-parity cell)

**Status:** COMPLETE — the pre-registered G-K1 falsifier FIRED (honest FAIL, recorded per the
failure clause); G-K0/G-K2/G-K3 PASS; determinism byte-identical ×2. The fixture-level verdict
stays OPT-IN evidence; tasks 3–4 stay league-gated (the ctx ≥ 16K decode-row trigger).

- **Claim lane:** zed-i1328q8kv@amo, epoch 1797176380 (claim `7edc6ea8`, pins pre-registered
  `a0a04988` BEFORE any run, implementation `dfee563e`).
- **Box:** amo (M5 Ultra 96 GB), CPU-only cell (no GPU arm — the lane's forward is the CPU
  ternary path), AC power, load 38–51/30 during the runs (the i666 T3 harvest shards sharing the
  box) — the numbers are LOAD-INVARIANT by construction (per-head parallel sums are independent,
  matvecs sequential; rayon thread count does not enter any reduction order) and the determinism
  leg proves it: two full runs under different instantaneous load produced byte-identical tables.
  NO timing claims ride this cell. Disk 49 Gi avail disclosed (the <100 GB tripwire is owned by
  riir-refine `.issues/241`'s live watch).
- **Binary:** release, features `spike_census_t3_ternary,kvarn_kvq_ternary,deltanet_ternary_inference`,
  `dfee563e`; `CARGO_TARGET_DIR=/tmp/i1328-cell` (torn down at close).
- **Model:** `Ternary-Bonsai-2.5-27B-PQ2_0.gguf` (the league checkpoint = the real folded fixture;
  64 layers, 48 GDN + 16 full-attention, kv_dim 1024, hadamard=true, vocab 248320).
- **Protocol:** the 919-T3 harness verbatim (4 passage families × REPEATS 3, cal/eval halves,
  seq_len 512, seed 919) + ONE new env-armed arm `T3_KV_K4V2=1` (k4v2: K@4 varn per-channel +
  V@2 UNGROUPED per census finding 2, tile 128, per-stream caches per the Issue-907 law) through
  the ternary mirror with the tile-flush refresh; q8 (Q8Absmax — the Q8KV-class incumbent arm) +
  f16 (RawF32 ceiling) re-run in the SAME process — all parity bars are paired same-run.

## The posture line (byte pins, live)

```
# arm k4v2 posture: K@4 612 + V@2-ungrouped 264 = 876 B/FA-layer-token vs q8 2304 (2.63x)
```

## Arms (ppl | Δppl vs f16 | mean |Δnll| vs f16 | early-pos ppl)

| arm | ppl | Δppl | MAD | early ppl |
|---|---|---|---|---|
| plain | 4.8774 | +0.0000 | 0.00000 | 224.4044 |
| f16 (RawF32) | 4.8774 | +0.0000 | 0.00000 | 224.4044 |
| q8 (Q8Absmax, 8.5 bpw) | 4.8804 | +0.0030 | 0.01022 | 224.6984 |
| exempt (9.5 bpw) | 4.8798 | +0.0025 | 0.01079 | 225.1002 |
| exempt_rand (9.5 bpw) | 4.8792 | +0.0018 | 0.01066 | 224.0749 |
| **k4v2 (876 B/FA-layer-token, 2.63×)** | **4.9670** | **+0.0896** | **0.07282** | **224.4044** |

Per-family mean NLL nats (plain | f16 | q8 | k4v2): p1 1.7372 | 1.7372 | 1.7353 | **1.7637** ·
p2 1.4569 | 1.4569 | 1.4593 | **1.4824** · p3 1.5838 | 1.5838 | 1.5859 | **1.5967** ·
p4 1.5584 | 1.5584 | 1.5584 | **1.5674**.

## The pre-registered gates vs measured

| gate | pre-registered bar | measured | verdict |
|---|---|---|---|
| G-K0 paired ceiling | G0 = mean \|Δnll(f16−plain)\| ≤ 1e-4 in the same run | **0.000e0** | **PASS** |
| G-K1 aggregate parity | Δppl(k4v2) ≤ 10×max(Δppl(q8), 0.001) + 0.05 = **0.0803** | **+0.0896** | **FAIL — the falsifier fired** |
| G-K2 per-family | every family ΔNLL(k4v2−f16) ≤ 0.10 nats | max **+0.0265** (p1), +0.0255/+0.0129/+0.0090 | **PASS** |
| G-K3 early-pos sink band | Δearly-ppl(k4v2−f16) ≤ 0.15 | **+0.0000** exactly | **PASS** (structural — see below) |
| determinism | same binary + model + seed → byte-identical tables ×2 | every scored line identical (only the pass-1 wall-clock line differs) | **PASS** |

**G-K1 FAILED honestly, per its own failure clause.** The challenger's aggregate accuracy bill is
+0.0896 ppl ≈ **30×** the q8 incumbent's +0.0030 — over the pre-registered 10×-class bound by
0.0093 (12%). Decision content, three findings:

1. **The bill is the V@2-UNGROUPED floor class, on schedule.** The codec bite's second finding
   (katgpt-kv `765a95c64`) measured ungrouped-2-bit V cosine 0.9869 plain / 0.9183 outlier —
   per-token scales are the wrong shape for per-channel outliers. This cell is the natural-text
   version of that measurement: the checkpoint's V streams at ctx 512 carry enough per-channel
   outlier structure that the RTN-floor-class V drifts the signed mean ΔNLL to ≈ +0.018 nats/token
   (ln of the ppl ratio) on a per-token MAD of 0.073 — a small net drift on a wide noise band, the
   classic floor-class signature. The K@4 varn half is NOT the suspect at this fixture (the
   per-family spread is small and even — no family collapses).
2. **The g128 middle posture is the named next arm, priced but NOT run here** (the group-size
   curve, katgpt-kv `9d176f7e2`: g128 V = 320 B recovers outlier cosine 0.918 → 0.981 for 1/41 of
   g4's scale bytes). A k4v2+V-g128 arm would sit between this cell's 876 B (2.63×) and the
   codec-default g4's 2916 B (heavier than q8) — the serving-kernel step (task 3) should price
   `k4-v@2-g128` ≈ (612+320) = 932 B/FA-layer-token (2.47× vs q8) as its primary accuracy arm.
   NOT measured here — out of this claim's scope (one arm, the census-pinned serving posture).
3. **The early band is structurally exact — a tile-geometry artifact, disclosed:** EARLY_POS = 8
   sits inside the first 128-token tile, whose rows serve RAW until the tile closes at pos 127 —
   every early-position read in a ctx-512 cell is pre-close. The +0.0000 is the Issue-896
   open-tile exactness, not sink robustness. Any future cell wanting a REAL sink-band read needs
   tile < 8 or the early band re-defined past the first tile close.

Same-run disclosure (the 919 lane's gate, not this lane's): **G-MAIN re-measured NEGATIVE** on
this box — exempt 4.8798 vs exempt_rand 4.8792 (MAD 0.01079 vs 0.01066): the measured diagonal
shows no advantage over the seeded-random control at equal budget on this cell/proto-checkpoint
pair. The 919-T3 lane owns that verdict; recorded here only because the log carries it.

## Where this leaves the lane

- Task 2's fixture-level G1: **DONE — the parity answer is a measured NO at the ungrouped
  serving posture** (the accuracy bill exceeds the pre-registered bound on the real folded
  fixture). The byte lever (2.63×) is real; its accuracy bill is population-dependent and on
  this checkpoint's natural text it is 30× the incumbent's.
- Task 3 (Metal kernels + the league GOAT cell) stays **league-gated** (the census trigger: a
  ctx ≥ 16K decode league row or a 262K-class use case; at ctx 512/2048 the KV share of the
  decode stream is 0.26–1.04% and any win is under the Bench-1212 noise floor regardless of
  this accuracy verdict).
- Task 4 stays downstream of task 3. The g128-V arm (finding 2 above) is the first arm any
  future claimant prices.
- The backend + flush machinery stay OPT-IN under `kvarn_kvq_ternary` (measurement lane;
  test-gate row added; lib 425/0 at the combined posture; clippy -D clean at default /
  no-default / kvarn / kvarn+ternary / bin both postures; rustfmt clean).

Raw logs: `/tmp/i1328-k4v2-cell/run{1,2}.log` (torn down at close; the tables above are the
record). Sidecar: `/tmp/i1328-k4v2-cell/Ternary-Bonsai-2.5-27B-PQ2_0.kvdiag.json` (+ .blake3,
the 919-harness convention).
