# Bench 1289 — Issue 1266 T1/T2: the pp32k residual, footprint + split probe

**Status:** phase 1 DONE 2026-12-01 · phase 2 DONE 2026-12-02 (H1 refuted; same-window residual 0.872×) · phase 3 (per-leg scoreboard) queued.

**Driver:** `scripts/i1266_t2_footprint_probe.sh` · phase 1 job `566f7434` (amo, exclusive) · receipts `1289_i1266_t2_footprint_probe/cells/`
**Tree:** riir-infer `ad5003d1` (both Issue-1265 fixes in) · pp32768 · harness = Bench 1288 arm A.
**PROVENANCE:** poison ×21 (a sibling lane's cargo/clang/rustc), 17:07:20–17:09:40Z = the build step; clean for the final 6 min, which covers every cell.

## Phase 1 — 2 round-robin rounds per arm

| arm | split | ctx | wall (s) | vs vehicle (40.82 s, Bench 1288) | peak RSS head / tail (GB) | swapouts per run (pages) | pageouts |
|---|---|---|---|---|---|---|---|
| B | 32 | L+256 | 53.674, 52.050 → 52.9 | 0.772× | 8.2 / 11.7 | 1,063,692 · 988,610 | 5 · 1 |
| S16 | 16 | L+256 | 54.004, 52.913 → 53.5 | 0.764× | 5.8 / 14.4 | 1,002,775 · 826,622 | 8 · 4 |
| S48 | 48 | L+256 | 50.125, 50.486 → **50.3** | 0.811× | 10.0 / 8.2 | 922,023 · 928,695 | 237 · 10 |
| C1 | 32 | L+1 | 52.959, 53.636 → 53.3 | 0.766× | 8.3 / 11.6 | 852,453 · 887,463 | 16 · 15 |

Every arm produced generated token `[29969]`.

## Reading (phase 1)

- **H3 (ctx sizing) REFUTED**: C1 runs at B's wall.
- **The split moves little** (±3%): the arm with the lightest tail (S48) is fastest, which is consistent with a footprint effect but too small to be the 12 s residual.
- **Every arm churns ~0.85–1.06M swapout pages per run (~14–16 GB at 16 KiB pages)**, with pageouts near zero. That is heavy compressor/swap traffic, and it stays the same across arms because the summed two-process footprint (~20 GB peak RSS) is split-invariant. Whether the one-process vehicle churns the same way is phase 2's question: if it doesn't, H1 (the two-process footprint) owns the residual.

## Phase 2 — harness B vs vehicle V, same window (job `ceba7618`, receipts `cells_phase2/`)

| arm | wall (s) | swapouts (pages; V = per pass, 4 passes/run) | peak RSS (GB) |
|---|---|---|---|
| B (harness, split 32) | 51.493, 51.997 → **51.7** | 1,243,934 · 1,270,693 | head 8.9/8.2 · tail 11.6/11.7 |
| V (vehicle, 1 process) | 45.82, 44.48 → **45.1** | **2,062** · 1,206,404 | 15.5 / 13.1 |

- **Same-window ratio B/V = 0.872×** (the driver's printed 0.789× divides by Bench 1288's 40.82 s from a quieter window; this window's vehicle is 45.1 s).
- **H1 refuted as the wall driver**: the vehicle's two runs swapped ~600× differently (2k vs 1.2M pages/pass) at the same wall (45.8 vs 44.5 s). The churn is box-wide and moves nothing.
- The residual is ~6.6 s at pp32k vs ~0.6 s at pp16k. The legs left to attribute are the head's full-width forward, the 671 MB frame encode, wire and decode, and the tail's forward → phase 3 extends the `RIIR_DIST_STEP_TIMING` scoreboard to them.
