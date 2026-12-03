# Bench 1294 — Issue 1240 T2: the ANE↔GPU attribution cell (T2a ANE-side asymmetry ticked; T2b GPU side + decode attribution OPEN)

**Verdict: delegated-verdict REVISE round 1 (agent `af80c64f8f46304fc`, 2026-12-03), all 10 amendments folded below.**
**T2a TICKED:** the ANE slows beside DRAM/fabric-bound GPU work and not beside compute-bound GPU work (3/3 rounds,
absolute rates). **T2b OPEN:** GPU-side contention is UNDETERMINED (the stream-alone baseline is invalid on this box)
and decode's −2.7% is NOT attributed. Research cell — no flag flips.

**PROVENANCE (T0 preflight, amo M5 Ultra / Metal, alone posture):** `power=AC Power load=2.21 swap=5109.12M
canary=skipped powermode=0(auto) ane=ok` — preflight PASSED. Exclusive rig job `01a23158-0b79` (`f6c1ff2a`),
2026-12-01 11:42–13:01Z. ⚠ The Zed editor (resident builder-rig UI, 60–100% CPU) was present throughout and the rig
watchdog flagged it (poison window 12:04–12:54Z); owner rule: Zed is not gated — disclosed, never excluded. The arm
gate (the sourced perf_rematch classifier) found no other contender at any arm. Five earlier attempts refused or were
poisoned by out-of-queue builds / a purged `/tmp` / a resident-app gate refusal — only this attempt produced rows.

**Instrument** (riir-infer `736096a4` + `4aa4367a`): `scripts/i1240_t2_attribution_cell.sh` (sources the T1 pair
cell as a library — same refusals, provenance, helpers) + `crates/riir-infer-gpu/examples/i1240_gpu_load.rs`
(raw-MSL `stream` = DRAM-bound float4 reads over a 1 GiB private buffer; `alu` = register FMA chain, 16.5 TFLOP/s).
Per round, interleaved: E (ANE alone) · Gstream · Pstream (ANE + stream; the stream rate is the median of its
per-second RATE lines stamped inside the ANE window) · Galu · Palu · A (decode alone, bench_831 DECODE_LONG,
Ternary-Bonsai-2.5-27B-PQ2_0, ctx 2048, 512 tok, median of 3) · B (decode beside the ANE). Arm order was FIXED, not
counterbalanced (amendment 8). Telemetry: `macmon pipe -i 250` (sudo-free IOReport) per arm — GPU clock, active
ratio, GPU / ANE / CPU / system power. ⚠ DRAM power/bandwidth channels read **0.0** on this machine: no direct DRAM
telemetry exists, so "DRAM" below means the memory/fabric path (SLC + fabric arbitration are indistinguishable from
DRAM here — amendment 3). Raw: `~/riir-bench/i1240_t2_cells/cell_20261201T114236Z/` (t2_rows.csv, per-arm
logs + tele JSONL, t2_summary.md).

## Results (3 rounds, 30 s windows)

| round | ANE E (alone) | ANE Pstream | ANE Palu | stream alone GB/s | stream beside ANE | alu alone GFLOP/s | alu beside ANE | decode A tok/s | decode B tok/s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 3506.9 | 3296.5 | 3545.3 | 330.5 | 684.7 | 16502 | 16536 | 60.50 | 58.55 |
| 2 | 3504.7 | 3298.4 | 3529.3 | 326.9 | 704.6 | 16524 | 16533 | 60.35 | 59.68 |
| 3 | 3360.5 | 3287.6 | 3536.2 | 327.7 | 690.4 | 16526 | 16537 | 60.46 | 58.23 |

Telemetry means (from t2_summary.md): Galu/Palu GPU power **92.7–94.9 W** at 1620 MHz both; Gstream GPU clock
353–368 MHz / 1.7 W vs Pstream 566–606 MHz / 3.4–3.9 W; ANE power 2.9–3.1 W in every ANE arm; the ANE load's host
thread ~27 W CPU. Decode A→B GPU clock 1459→1452, **1541→1407 (−8.7%)**, 1484→1462 MHz; GPU active ratio
0.854→0.829, 0.928→0.792, 0.877→0.839; system power 85→83, 87→83, 83→84 W.

## Claims, as amended

1. **T2a (ticked) — the ANE-side asymmetry, on ABSOLUTE rates (amendment 1):** Pstream holds ~3290 tps in every
   round while Palu holds ~3535 — **Pstream is ~7% below Palu, 3/3 rounds**. Ratios vs E (0.940 / 0.941 / 0.978
   beside stream) are noisier because E itself dipped ~4% in round 3 (the ANE thermal note) — the absolute statement
   is the honest one. The ANE's cost rides the **memory/fabric path**: 92.7–94.9 W of GPU ALU power leaves it
   untouched.
2. **Compute-bound GPU work: no loss, and Palu sits 1–5% ABOVE E — unexplained (amendment 2).** A speed-up is itself a
   shared fabric/clock-state effect, so the claim is "not a power cap", NOT "power/clock play no role".
3. **GPU side — UNDETERMINED (amendments 4, 5).** Stream-alone is bistable on this box: 330 GB/s here (DVFS-starved
   at ~360 MHz), 808–873 GB/s in one smoke, 325–590 in another. Against an ~808–873 ceiling, the 690 GB/s beside the
   ANE would be a 15–20% GPU-side loss — inside anemll's range in direction. Nothing here says "not reproduced". The
   "doubling" beside the ANE is confounded with the ~27 W host CPU running alongside it.
4. **Decode — −2.7% mean (0.968 / 0.989 / 0.963; worst −3.7%), still under T1's 5% GO bar, but the margin is
   shrinking vs T1's −1.03% (amendment 8). Attribution OPEN (amendments 6, 7):** system power was flat (no power
   cap); the GPU clock held in 2/3 rounds with a −8.7% drop in round 2 (clock NOT excluded there); the GPU active
   ratio fell in 3/3. Since GPU-busy time usually counts memory-latency stalls as active, a FALLING active ratio
   reads as the GPU sitting idle — **host-side dispatch starvation (the ANE feeder's ~27 W CPU + resident Zed) is the
   leading hypothesis, not memory latency**; macmon's active-ratio semantics are unverified.
5. **No flag flips** (research cell; nothing to flip).

## T2b — the re-measure that closes the GPU side and the decode attribution

Same exclusive, interleaved format, ≥3 rounds, **counterbalanced arm order**, new arms:
- stream + a CPU-only load matched to the ANE host's ~27 W (no ANE);
- decode + the same matched CPU load (no ANE);
- a clock-lifted stream-alone (warm-up, or a light ALU keep-alive on a separate queue — disclose that the keep-alive
  also contends) for a valid bandwidth ceiling.

Read-out: decode-beside-CPU-load ≈ decode-beside-ANE ⇒ dispatch/host-CPU, not the ANE's memory traffic. Clock-lifted
stream-alone ≥ ~800 GB/s and ~690 beside the ANE ⇒ GPU-side memory contention is real.
