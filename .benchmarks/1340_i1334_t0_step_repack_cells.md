# Bench 1340 — i1334 T0 step-repack isolated wall cells (cpd + megabyte)
**Status:** DONE — POSITIVE on both decoders, both runs agree. Isolated hot GEMM opportunities confirmed; a full-step measurement remains the gate before any pack work. No production weights or execution paths changed.

Probes the 1333 lever's remaining arms (issue 1334): the per-call `pack_nt16` tax on
`cpd.rs` step paths and `megabyte.rs` `forward_cached` step GEMMs, via the
`step_repack` example landed at `a4581460` (`.docs/009_step_repack_measurement.md`
is the protocol). AArch64 CPU kernels only — the only backend with a separate
pack operation. Bit-identity is enforced by the example itself (output `to_bits`
checked before any timing row; a parity failure aborts, so a completed run is a
parity PASS).

## Execution

amo (M-series Apple Silicon, AC), exclusive rig job
`01a278a1-7725-7a21-a945-37744e097692` (retry 3 — attempt 1 refused pre-spawn at
load 18.53; attempt 2 f462fbbb hit a mirror-cwd git bug, `cd riir-infer` fix;
attempt 2b 40ae5896 preflight-refused on a load spike 10.83 > 6.0; this run
started only after the box drained). Mirror-pinned: riir-infer `a4581460` +
katgpt-rs `42a8ae01`, rustc 1.99.0 (repo toolchain pin), release profile,
`cargo run --release -p riir-infer-bytepatch --example step_repack`, two
independent invocations, preflight recorded before each.

Preflight provenance (both runs PASS, quoted per `.docs/009`):

```
run 1: PROVENANCE: power=AC Power load=3.18 swap=3348.25M canary=skipped powermode=0(auto) ane=ok
run 2: PROVENANCE: power=AC Power load=3.01 swap=3348.25M canary=skipped powermode=0(auto) ane=ok
```

Disclosed: swap 3.3 GB resident (warn only); the reflex `sgemm_shape_timing`
canary was not built on the mirror (skipped, warn only); 15 rounds × 128 calls
per arm, rotation across plain / prepacked / pack-drop order.

## Per-decoder verdict (`.docs/009` arithmetic)

`saving/patch = Σ calls_per_patch·(plain−reused)` · `one-time = Σ additional_matrices·pack_drop` · `resident = Σ additional_bytes` · `break-even = one-time / saving-per-patch`.

| decoder | run 1 saving/patch | run 2 saving/patch | one-time (r1 / r2) | resident | break-even (r1 / r2) |
|---|---|---|---|---|---|
| cpd | 35 871.0 ns | 36 229.8 ns | 23 965.3 / 24 289.5 ns | 527 360 B (515.0 KiB) | 0.668 / 0.670 patches |
| mega | 21 949.5 ns | 20 206.1 ns | 16 255.5 / 15 476.9 ns | 387 456 B (378.4 KiB) | 0.741 / 0.766 patches |

- **Sign agreement:** all 17 rows positive in both runs (paired saved 21.0–55.3%); no disagreement to report.
- **Break-even ≈ 0.7–0.8 patches** on both decoders — the one-time pack/drop cost is recovered inside the first patch a session generates with the pack resident.
- Resident cost is moderate and per-decoder-session (a session runs one decoder): 515 KiB (cpd, 13 packed matrices) / 378 KiB (mega, 52 packed entries). The CSV already encodes the sharing notes: cpd `later.*` rows add 0 matrices/bytes (the two advance widths share the first-advance pack), mega `block.qkv` books 10 matrices for 20 calls (the QKV matrix serves two calls per block).

## Raw tables (medians, ns)

<details><summary>1.csv (run 1)</summary>

```
site,m,k,n,calls_per_patch,additional_matrices,additional_bytes,plain_ns,reused_ns,pack_drop_ns,paired_saved_pct
cpd.r,1,64,256,1,1,65536,6078.8,2708.3,3204.4,55.30
cpd.gb,1,64,256,2,2,131072,6261.4,2835.3,3356.4,54.70
cpd.slot,1,64,64,3,3,49152,1773.1,966.8,802.7,45.48
cpd.first.qkv,2,64,192,2,2,98304,6382.2,4114.9,2296.2,36.43
cpd.first.proj,2,64,64,2,2,32768,1998.0,1426.4,611.0,30.95
cpd.first.gate_up,2,64,102,4,4,98304,3530.3,2618.2,957.7,26.57
cpd.first.down,2,102,64,2,2,52224,3335.3,2281.2,997.4,30.92
cpd.later.qkv,1,64,192,2,0,0,4394.2,2056.0,2274.1,52.96
cpd.later.proj,1,64,64,2,0,0,1354.2,721.7,611.0,45.97
cpd.later.gate_up,1,64,102,4,0,0,2211.6,1273.4,909.8,42.67
cpd.later.down,1,102,64,2,0,0,2268.2,1217.8,1056.3,46.57
mega.slot,3,21,32,1,1,2688,436.2,309.2,122.7,29.00
mega.block.qkv,3,32,96,20,10,122880,1918.6,1393.2,500.3,27.59
mega.block.proj,3,32,32,10,10,40960,690.8,512.4,175.1,26.02
mega.block.gate_up,3,32,51,20,20,122880,1258.8,993.8,261.7,21.01
mega.block.down,3,51,32,10,10,65280,1142.3,861.7,274.7,24.52
mega.logits,3,32,256,1,1,32768,5046.9,3622.4,1397.8,28.30
```
</details>

<details><summary>2.csv (run 2)</summary>

```
site,m,k,n,calls_per_patch,additional_matrices,additional_bytes,plain_ns,reused_ns,pack_drop_ns,paired_saved_pct
cpd.r,1,64,256,1,1,65536,6999.4,3197.9,3750.0,54.36
cpd.gb,1,64,256,2,2,131072,6537.4,2965.8,3504.2,54.63
cpd.slot,1,64,64,3,3,49152,1410.2,769.5,642.9,45.49
cpd.first.qkv,2,64,192,2,2,98304,6654.6,4205.4,2422.2,36.76
cpd.first.proj,2,64,64,2,2,32768,1990.9,1376.0,610.7,30.68
cpd.first.gate_up,2,64,102,4,4,98304,3362.6,2454.4,891.0,26.82
cpd.first.down,2,102,64,2,2,52224,3300.8,2278.3,986.3,31.63
cpd.later.qkv,1,64,192,2,0,0,4353.8,2020.5,2293.9,53.59
cpd.later.proj,1,64,64,2,0,0,1329.4,714.2,609.0,45.82
cpd.later.gate_up,1,64,102,4,0,0,2175.1,1264.0,905.9,41.92
cpd.later.down,1,102,64,2,0,0,2192.7,1184.9,994.5,46.01
mega.slot,3,21,32,1,1,2688,406.9,289.7,115.6,28.80
mega.block.qkv,3,32,96,20,10,122880,1788.4,1318.4,468.4,26.47
mega.block.proj,3,32,32,10,10,40960,654.3,485.4,165.7,25.89
mega.block.gate_up,3,32,51,20,20,122880,1189.5,939.8,256.5,21.39
mega.block.down,3,51,32,10,10,65280,1083.7,818.4,256.8,25.23
mega.logits,3,32,256,1,1,32768,4795.9,3443.0,1322.3,28.03
```
</details>

## Honest caveats

These are **isolated hot GEMMs** — the walls this cell prices are the repack tax
per call, not the step. No full-step (end-to-end patch generation) evidence
exists yet, and the resident bytes are a budget line, not a measured footprint
under concurrent session pressure. Per `.docs/009` and issue 1334: **a full-step
measurement remains necessary before promotion**; no pack work, no cache change,
no production path touched in T0.
