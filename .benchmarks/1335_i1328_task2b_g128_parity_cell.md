# Bench 1335 — Issue 1328 task-2b: the k4v2-g128 middle posture vs the Q8KV-class incumbent on the REAL folded fixture (the named next arm Bench-1334 finding 2 priced)

**Status:** COMPLETE — ALL pre-registered bars PASS (G-K0/G-K1/G-K2/G-K3 + determinism ×2
byte-identical). The g128-V challenger's aggregate accuracy bill is +0.0225 ppl — 7.5× the q8
incumbent's +0.0030 but WELL under the 0.0803 bar the ungrouped posture missed (+0.0896 FAIL,
Bench 1334). The codec-bite outlier mechanism transferred to natural text: task 3's primary
accuracy arm is VIABLE at k4-v@2-g128 (932 B/FA-layer-token, 2.47× vs q8). The league gate is
UNTOUCHED — task 3 (Metal kernels) still opens only per census finding 1's ctx ≥ 16K decode-row
trigger; this cell prices the accuracy posture it would carry.

- **Claim lane:** zed-bc068d25@amo, epoch 1797219409 (claim + PRE-REGISTERED bars
  `af597e9c` BEFORE any run → implementation `66799940` → this cell).
- **Box:** amo (M5 Ultra 96 GB), CPU-only cell (the CPU ternary path; no GPU arm), AC power.
  Load 9.6–14.8/30 (other sessions' cargo lanes; one shared managed job) — the numbers are
  LOAD-INVARIANT by construction (per-head parallel sums independent, matvecs sequential;
  proven again by the determinism leg: two full runs under different instantaneous load,
  byte-identical scored tables). NO timing claims ride this cell. Disk 63 GiB avail disclosed.
- **Binary:** release, features `spike_census_t3_ternary,kvarn_kvq_ternary,deltanet_ternary_inference`,
  `66799940`; `CARGO_TARGET_DIR=/tmp/i1328g128` (torn down at close).
- **Model:** `Ternary-Bonsai-2.5-27B-PQ2_0.gguf` (the league checkpoint = the real folded
  fixture; 64 layers, 48 GDN + 16 full-attention, kv_dim 1024, hadamard=true, vocab 248320).
- **Protocol:** the 919-T3 harness verbatim (4 passage families × REPEATS 3, cal/eval halves,
  seq_len 512, seed 919) + ONE new env-armed arm `T3_KV_K4V2_G128=1`: K@4 varn unchanged (612
  B) + V@2 GROUPED g128 (`group_size = Some(128)`, the codec-bite group-size curve's middle
  posture; f32 scale+zp per (token, group) → 320 B) = 932 B/FA-layer-token — through the SAME
  ternary mirror + tile-flush refresh as Bench 1334's k4v2 arm. q8 + f16 re-run in the SAME
  process; all parity bars paired same-run.

## The posture line (byte pins, live + test-pinned)

```
# arm k4v2g128 posture: K@4 612 + V@2-g128 320 = 932 B/FA-layer-token vs q8 2304 (2.47x)
```

Standing tests: `quant::kvarn_kvq::tests::league_geometry_byte_pins_g128` ((612, 320), the
932 numerator) + `v_stream_g128_view_shape` (kvd 256 → 2 groups/row view shape, group_size 128
spelled, skip_varn). The census's 288 B f16-scale estimate is superseded by the codec's actual
f32 scale+zp packing (320 B) — Bench-1334 finding 2's 932 pricing was already correct.

## Arms (ppl | Δppl vs f16 | mean |Δnll| vs f16 | early-pos ppl)

| arm | ppl | Δppl | MAD | early ppl |
|---|---|---|---|---|
| plain | 4.8774 | +0.0000 | 0.00000 | 224.4044 |
| f16 (RawF32) | 4.8774 | +0.0000 | 0.00000 | 224.4044 |
| q8 (Q8Absmax, 8.5 bpw) | 4.8804 | +0.0030 | 0.01022 | 224.6984 |
| exempt (9.5 bpw) | 4.8798 | +0.0025 | 0.01079 | 225.1002 |
| exempt_rand (9.5 bpw) | 4.8792 | +0.0018 | 0.01066 | 224.0749 |
| **k4v2g128 (932 B/FA-layer-token, 2.47×)** | **4.8999** | **+0.0225** | **0.02475** | **224.4044** |

Per-family mean NLL nats (plain | f16 | q8 | k4v2g128): p1 1.7372 | 1.7372 | 1.7353 | **1.7416** ·
p2 1.4569 | 1.4569 | 1.4593 | **1.4683** · p3 1.5838 | 1.5838 | 1.5859 | **1.5826** ·
p4 1.5584 | 1.5584 | 1.5584 | **1.5625**.

## The pre-registered gates vs measured

| gate | pre-registered bar | measured | verdict |
|---|---|---|---|
| G-K0 paired ceiling | G0 = mean \|Δnll(f16−plain)\| ≤ 1e-4 in the same run | **0.000e0** | **PASS** |
| G-K1 aggregate parity | Δppl(k4v2g128) ≤ 10×max(\|Δppl(q8)\|, 0.001) + 0.05 = **0.0803** | **+0.0225** | **PASS** |
| G-K2 per-family | every family ΔNLL(k4v2g128−f16) ≤ 0.10 nats | max **+0.0114** (p2), +0.0044/−0.0012/+0.0041 | **PASS** |
| G-K3 early-pos band | Δearly-ppl(k4v2g128−f16) ≤ 0.15 | **+0.0000** exactly | **PASS** (structural — same disclosed tile-geometry artifact as Bench 1334: EARLY_POS 8 < tile 128, pre-close reads raw-exact) |
| determinism | same binary + model + seed → byte-identical tables ×2 | every scored line identical; sidecar BLAKE3 identical `8155d4a5…` (only wall-clock/progress lines differ) | **PASS** |

## Findings (decision content)

1. **The g128 middle posture clears the challenger family's bound.** The group-size curve at
   this fixture now reads: ungrouped **FAIL** (+0.0896, 876 B) → **g128 PASS** (+0.0225, 932 B)
   — 4× the accuracy recovered for 56 B/FA-layer-token of group scales (the codec-bite outlier
   cosine 0.918 → 0.981 mechanism, measured on natural text). The bill stays ~7.5× the q8
   incumbent's (+0.0225 vs +0.0030) — a real cost, inside the pre-registered tolerance.
2. **Task 3's primary accuracy arm is k4-v@2-g128 (932 B, 2.47×).** IF the league trigger fires
   (census finding 1: a ctx ≥ 16K decode row or a 262K-class use case), the kernel lane carries
   THIS posture — never the ungrouped census posture. Task 4's conditional retention walk
   inherits the same posture choice.
3. **Capacity lever re-priced (census finding 3, updated with g128):** at 100 seats × ctx2048,
   Q8KV residency is 7.03 GiB (the census) vs k4v2-g128 932 × 16 = 14 912 B/token → 2048 ×
   100 × 14 912 ≈ **2.8 GiB** (−4.2 GiB per 100 seats; ungrouped was 2.67 GiB) — the
   CCU/container lanes price this independently of the decode league rows.
4. **Family ordering (disclosed, never gated):** k4v2g128 vs q8 per family — p1 +0.0063, p2
   +0.0090, p3 **−0.0033**, p4 +0.0041 nats — the challenger wins p3 outright and loses p2 most
   (passage 2 carries the widest outlier structure; the same family the ungrouped arm lost
   hardest). No family collapses.
5. **G-MAIN re-run measured NEGATIVE again** (exempt 4.8798 vs exempt_rand 4.8792) — the 919
   lane's standing verdict, disclosed because the log carries it.

## Verdict

**PASS — the task-2b question is answered YES at the pre-registered bars.** The lane records:
task-2b scope discharged (backend variant + bin arm + byte-pin tests + the CPU cell ×2);
tasks 3–4 stay open-unclaimed, league-gated (task 3's kernel work needs the ctx ≥ 16K decode-row
trigger + an exclusive amo/bmo window + bench_preflight PROVENANCE + GOAT bars vs the Q8KV
incumbent; task 4's retention walk rides task 3's posture = g128).

## Logs

Torn down with the target dir at close (`/tmp/i1328g128/run{1,2}.log`, stripped-scored-line
diff empty); the tables above are the record.
