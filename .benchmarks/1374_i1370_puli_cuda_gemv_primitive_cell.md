# Bench 1374 — the PULI_T1 CUDA GEMV primitive cell (the i1365 T5 capability half, primitive level)

**Verdict: MEASURED — the GPU capability unlock is real and the unoptimized-kernel gap is named.** The cell ran exit 0 on the 4090 (Exclusive lane, job `01a2b2ab-02b9`, rig HEAD `1a1b0b9d`, exclusive-quiet per the league law; one housekeeping-daemon blip under 60 s tolerated by the rig's noise gate — the sprint!326 T6 class, recorded, never poison). The correction of record: the refile job id is `01a2b2ab-02b9`, NOT `01a2b2a3` (commit `1a1b0b9d`'s message pre-wrote the id before filing — carried in the adjudication package via this row, never amended).

## The row

Loyal Puli **1.5** geometry (the byte-exact file at `D:\tmp\models\Loyal-Puli-1.5-30B-PULI_T1.gguf`, i1371's quality-cell file — same-file comparability), synthetic SoA weights (the GEMV is data-independent — a fixed dp4a chain, no data-dependent branches — so synthetic weights measure true throughput at real shapes):

| tensor | rows × k | median (b1) | SoA-read | MAC rate |
|---|---|---|---|---|
| attn_q | 4096 × 6656 | 0.741 ms | 9.2 GB/s | 37 GMAC/s |
| attn_output | 4096 × 6656 | 0.699 ms | 9.7 GB/s | 39 GMAC/s |
| attn_gate | 6656 × 4096 | 0.687 ms | 9.9 GB/s | 40 GMAC/s |
| ffn_gate | 19968 × 6656 | 1.438 ms | 23.1 GB/s | 92 GMAC/s |
| ffn_up | 19968 × 6656 | 1.427 ms | 23.3 GB/s | 93 GMAC/s |
| ffn_down | 6656 × 19968 | 1.052 ms | 31.6 GB/s | 126 GMAC/s |

**Per token: 314.3 ms over 52 layers (25.0 GMACs) → PROJECTED decode 3.2 t/s** — the primitive ceiling, disclosed PRIMITIVE-LEVEL (excludes attn k/v Q4_1/Q8_0, norms, lm_head, sampling, e2e overheads): an optimistic ceiling on engine decode t/s, never an engine row, scoreboard untouched (the 1365 lane's pre-registered consumption framing, T6 on their controlling record `2e55965d`).

## The read

- **The capability unlock is real**: 3.2 t/s primitive vs **0.158 t/s** CPU (bench 1369) — 20× — with correctness PROVEN (the device G1 gate, bench-class two-comparison shape, cell v5 green at `0f8a85dd`).
- **The gap to competitive is named, not hand-waved**: 9–32 GB/s SoA-read vs the ~900 GB/s the 4090 delivers. Three named causes, all in the v1 correctness-first kernel:
  1. **Occupancy**: one thread per row at 256 threads/CTA — attn_q launches 16 CTAs on 128 SMs (12% SM-slot occupancy); ffn shapes 78/128.
  2. **No split-K engaged**: the sk>1 atomicAdd path is LANDED and G1-ungated (sk=1 in the gate) — the block loop is sequential per thread.
  3. **Local-memory spill**: the per-thread `sx4[TILE_BLK*32]` + `ssum[TILE_BLK*8]` staging = 2.5 KB/thread of byte-RMW local traffic per tile — the dominant wall-clock term (the arithmetic estimate is ~10 µs/shape; measured 700–1400 µs).
- The bytes/token math (~120 MB SoA planes/token → ~6.9 ms/token → ~145 t/s at 900 GB/s-class) stays METHODOLOGY, never a measured row (the 1365 lane's framing) — it bounds what the optimization phase can reach before the e2e row.
- The e2e engine row needs the **muse_glimmer CUDA forward integration** (no GPU body exists — the 1365 record) — the successor lane if the verdict commits to integration.

## What this satisfies

The i1365 T5 refusal premise's first half — "no PULI_T1 GPU kernel exists" — is now FALSE with receipts: kernel exists (`825c1d7d`→`d5d6e1f1`), parity pin GREEN (cell v5, verdict-4af90242 two-comparison shape), primitive ceiling MEASURED. The capability objection downgrades to "engine integration pending" per the 1365 lane's pre-registered framing; the retarget verdict (with 1371's quality half, ETA 16:00–18:00Z 2026-12-26) becomes commit-to-integration or conservative-wait — either way this row stands as the premise-update evidence.

## The m5ultra Metal row (2026-12-26, `f920c216`)

The Metal arm's primitive cell (`i1370_puli_metal_cell`, the CUDA cell translated 1:1 onto `PuliT1GemmMetal`) measured on amo/m5ultra: **per-token 694.7 ms → projected decode 1.4 t/s primitive ceiling** (per-shape 3.4–16.3 GB/s SoA-read) — 9× our CPU (0.158), ~2.2× behind the 4090's 3.2 t/s row. The same unoptimized-kernel class (the m5ultra handles the local-memory spill worse); the optimization path is shared and named. Non-gating for the adjudication per the 1365 framing; the row rides the record.

## The optimization phase (2026-12-27, `9c5f846c` + `b46576c8`): Metal 376 → 9.7 ms/token

**Record: job `01a2b444-c823`, bmo (m5ultra, 64-core GPU), ISOLATED, `quiet_at_start: true`, G1 11/11 in the same job, old and new kernels alternated.** The new cell gives every layer its own weight copy (6.2 GB), so no cache reuse flatters it.

| kernel | per call (one command buffer per GEMV) | whole token, one command buffer |
|---|---|---|
| first kernel `c670af19` | 376.0 / 375.9 ms | not supported by its driver |
| redesign `9c5f846c`, chunk 8 | 89.6 / 81.0 ms | **9.68 / 9.69 ms (103 t/s ceiling, 645 GB/s weight-read)** |

- Like for like (per call) the redesign is **4.2-4.6x**. The rest of 376 → 9.7 is batching: a per-call GEMV is mostly submission latency (about 0.26 ms whatever the shape).
- The 694.7 ms row above was taken on shared amo; the same kernel reads 376 ms on a quiet box. Use 376.
- Chunk sweep, isolated (2/4/6/8/12/16/32/156): 10.97 / 9.92 / 9.76 / **9.70** / 10.41 / 10.49 / 12.63 / 22.70 ms. Chunk 8 stands.

**Device quantization (`b46576c8`) makes the honest token 14.0 ms (71 t/s ceiling).** Job `01a2b45b-04f8`, isolated: 14.01 / 14.01 ms with quantization inside the timer, against 9.7 ms with ~2.6 ms of host quantization outside it. It is slower than the host here and still the right shape for a forward: activations that already live on the GPU would otherwise pay a sync per GEMV. 9.7 ms is the multiply-only number, 14.0 ms the one to carry into a forward estimate.

**Half of that token is pass ordering, not arithmetic.** Dispatch floor = the same 312-GEMV sequence over 1-row, 1-block matrices: 7.27 / 7.33 / 7.35 ms, beside 15.0 ms for the real token (amo, shared box, indicative): ~7.8 us for each of 936 serialized passes. Splitting the quantizer from one thread per block to one per window moved the token by about 1% in 3 alternations, which is what a fixed cost predicts. The next lever is therefore fewer serialized passes (run independent GEMVs together, e.g. ffn_gate + ffn_up on their shared input; fuse the fold into its consumer), and it belongs to the forward's schedule, not to this kernel.

Exploratory sweeps (bmo, Exclusive, before the record run):

**What the sweeps say** (jobs `01a2b438-0648` + `01a2b439-f80d`, ms/token at width 64):

| variant | chunk 4 | chunk 8 | chunk 16 | chunk 156 (no split) |
|---|---|---|---|---|
| 1 row/thread, q as bytes | 12.79 | 12.60 | 13.64 | 28.67 |
| 2 rows/thread | 20.14 | 21.81 | 28.17 | 102.23 |
| 4 rows/thread | 22.54 | 24.20 | 38.83 | 145.91 |
| 8 rows/thread | 30.47 | 37.88 | 69.97 | 284.79 |
| **1 row/thread, q pre-widened to i16 (shipped)** | 10.84 | **10.49** | - | - |

- REFUTED: sharing one activation load across several rows per thread. It loses at every chunk size; register pressure costs more occupancy than the loads cost bandwidth. The knob is deleted.
- REFUTED: 16-bit swar decode (10.92 vs 10.49 at chunk 8).
- Split-K is worth 2.3x (28.67 → 12.60), and is deterministic: ordered fold of chunk partials, no atomics.

**G1:** device vs mirror `to_bits()` equal at chunk 1/4/5/8/21/64 and on six shapes, with and without ref, plus the f64 oracle bound. Mutations that reverse the fold, swap the tail lanes or drop the row index all turn it red; replacing the explicit `fma()` by `x*y+acc` does not, because MSL contracts it to the same op.

**Still a primitive ceiling.** Attention, k/v, Hadamard, norms, lm_head and sampling are absent.

**CUDA arm, first read: device G1 GREEN, timing CONTENDED (superseded by the isolated record below).** Job `01a2b450-b915` (4090, `9c5f846c` with katgpt-rs `9e05b91f`): 10/10 tests, device vs mirror `to_bits()` equal on six shapes and at chunk 1/4/5/8/21/64, plus the oracle bound. (The first booking, `01a2b449-24f0`, died in worktree setup: `--worktree riir-infer@sha` needs `--mirror katgpt-rs@sha`.)

| CUDA read, same job | value |
|---|---|
| whole token, one synchronize, chunk 8 | 9.68 ms (103 t/s ceiling, 645 GB/s weight-read) |
| chunk 2 / 4 / 6 / 8 / 12 / 16 / 32 / 156 | 9.40 / 8.91 / 9.40 / 9.70 / 10.41 / 11.20 / 15.85 / 27.78 ms |
| per call (one synchronize per GEMV) | 367.2 ms/token, vs 314.3 for the first kernel |
| host quant + readback, beside the token read | 62.8 ms |

⚠ **Indicative only, not a record row.** The Exclusive job started with `quiet_at_start: false` while the i1371 `llama-server` held the GPU (97% before and after), and sibling cargo builds ran throughout; the runner filed 61 of these as tolerated housekeeping blips, which they were not. So: no speedup ratio, no chunk change (4 leads 8 by 8%, inside what contention can produce), and the per-call regression is unattributed (contention, or the per-call device allocations the new driver makes). The isolated record below settles both.

**CUDA device quantization + buffer reuse (`d1239d83`): device gates GREEN.** Job `01a2b4c1-3af4` (4090, Shared; correctness only): 12/12, including the device quantizer bit-equal to the host over 2048 windows (rounding ties, sub-f16 scales, zero windows, a lone spike) and reused call buffers bit-invisible across growing and shrinking shapes. Isolated timing is one compile-free job, `01a2b4ef-6831`, alternating two staged binaries: `cell_old.exe` (`9c5f846c`, host quant, buffers allocated per call; built and device-gated 10/10 in `01a2b4dd-18cb`) and `cell_new.exe` (`d1239d83`; 12/12 again in `01a2b4dd-2014`). Two earlier isolated bookings died in rustc crashes (0xc0000005 / 0xc0000374) before measuring anything, so builds now run Shared with bounded retries and the isolated window only times. Their whole-token numbers have different contents (the second includes quantization), so compare them with that stated.

### CUDA record (isolated, job `01a2b4ef-6831`)

4090, ISOLATED, `quiet_at_start: true`, no poison and no blips; the two binaries alternated, both reads shown.

| ms/token | `9c5f846c` (host quant) | `d1239d83` (device quant, reused buffers) |
|---|---|---|
| whole token, one synchronize, chunk 8 | 9.13 / 9.12 (multiply only) | **11.76 / 11.68** (quantization included; 85 t/s ceiling) |
| host work beside it | 19.4 / 21.1 (quant + readback) | 6.5 / 6.4 (copies) |
| per call, one synchronize per GEMV | 27.2 / 27.5 | 14.6 / 15.7 |
| dispatch floor, 312 GEMVs | not in that binary | 7.2 / 7.9 / 7.7 / 8.1 |

| chunk sweep | 2 | 4 | 6 | 8 | 12 | 16 | 32 | 156 |
|---|---|---|---|---|---|---|---|---|
| `d1239d83`, 1st | 12.13 | 12.09 | 11.66 | 11.79 | 12.43 | 13.09 | 17.67 | 29.60 |
| `d1239d83`, 2nd | 11.99 | 11.85 | 11.57 | 11.80 | 12.42 | 13.09 | 17.67 | 29.59 |
| `9c5f846c` | 8.90 | 8.93 | 8.86 | 9.16 | 9.82 | 10.67 | 15.35 | 27.19 |

- **Chunk stays 8.** 6 wins all three sweeps, by 1.1%, 1.9% and 3.3%. The chunk size is part of the f32 fold association and Metal ships 8, so both arms are bit-equal to the same mirror today; that is worth more than 1-3%. The contended sweep's "4 leads by 8%" was contention.
- **The per-call regression was contention.** The same commit reads 27 ms isolated against 367 ms contended.
- Device quantization costs about 2.6 ms of device time and removes about 14 ms of host work. Carry 11.7 ms into a forward estimate, not 9.1.
- No controlled ratio against the first kernel's 314.3 ms: it was not in this job.
- The dispatch floor is again a large part of the token (7.2-8.1 of 11.7 ms). It is read first in each process, so it may include GPU clock ramp-up: treat it as an upper bound. The next lever is the forward's pass schedule.
- Primitive ceiling only, never an engine row.

## Two defects this phase found

1. **The CUDA module did not compile at develop** since `122b18c8` (it re-exported the `cfg(test)` `block_absum_f64`). macOS cannot see it: the module is empty there. Fixed in `9c5f846c`.
2. **`f32_to_f16_bits` mapped every subnormal input to 2^-24**, so any 32-window with absmax below ~7.75e-3 saturated its quants and lost its contribution. Fixtures used |x| up to 10 and never reached it. Now IEEE RNE, pinned over every finite f16.

## Instrument

`crates/riir-infer-gpu/examples/i1370_puli_cuda_cell.rs` (`fbf546b6` + compile fixes `1a1b0b9d`) — SKIP-stub posture (the probe's pattern), runs only at `ternary_gemv_cuda_raw` + non-macos; the example body compiles to nothing on mac (the green-zero trap, disclosed twice now — the rig is the only place the body compiles).
