# Bench 1315 — i1247 T4: CELL J dispatch-weight (the per-dispatch execution cost cell, m3)

**Date:** 2026-12-09T07:16Z → 07:2xZ (probe run; the cell is ~30 s of the battery)
**Box:** m3 (M3 Max 16-core, macOS 27.2.1), wgpu<msl> / vendored cubecl-wgpu 0.11.0-pre.2 / wgpu 30.0.1
**Claim:** riir-infer `.issues/1247` T4 — zed-9ad661cf@m3, exp 2026-12-11T02:50Z (folded in this landing's issue update)
**Authoring:** `476bfdea` (CELL J in `crates/riir-infer-gpu/src/bin/i1247_driver_interaction_probe.rs`); limit-clamp follow-up in this landing's commit (the first run's 256 MiB point panicked at wgpu's default `max_storage_buffer_binding_size` — REFUSED loud now, never a silent shrink; raw first run `/tmp/i1247/t4_cell_j.out` preserved in git history of this file's workdir only)
**Binary:** `/tmp/i1247/release/i1247_driver_interaction_probe` (rebuilt post-clamp; `strings | grep -c 'CELL J'` ≥ 1 verified pre-run; build tree torn down at lane close — raw outputs preserved at `/tmp/i1247_t4_provenance_outs/`)

## Verdict

**NEGATIVE — per-dispatch execution is NOT the wall at probe shapes.** Across J1's 256× dispatch-weight range (wg 1→4096, 64→262144 threads) and J2's 32768× resource-size range (4 KiB→128 MiB at CONSTANT work), every per-point wall stays at the cadence floor (~1.2-1.3 ms/pass) except the single extreme J1 point (wg=4096: 4117 µs, 3.2× — where execution finally overflows the cadence's slack, and it scales HEALTHILY: wall/kthread falls monotonically 20.2 ms → 15.7 µs, the GPU parallelizing). J2 is FLAT within ±2.3% end to end — no 1203 bucket law, no size-dependent per-CB resource-handling cost, no fixed per-dispatch overhead surfaces at the public-wgpu API level. **T1 candidate (b) (Metal per-CB resource handling) is REFUTED at this layer for size; candidate (a)/(c) residuals do not reproduce at probe cadence either.** The m3 absolute-layer wall (ms-class interactions) does NOT reproduce in this instrument at ANY dispatch weight or resource size. The hunt narrows to the real-forward's CB-volume shape (1.5–4.2k CBs/pass — the F2 record's named lever, bench 1279's next-step) or the vendored fork's layer below the public API — neither reachable by this probe's cadence.

## Arms (CELL I cadence held constant: 32 dispatches → commit + 64 writes w/ poll@64 + REGULATE@512-tasks; 32 passes/point)

### J1 — dispatch weight (work ∝ workgroups; buffer sized wg×64 f32 so every thread runs the full 256-iter FMA loop)

| wg | n | buf | wall/pass µs | flush µs | write+poll µs | REGULATE µs | threads | wall/kthread µs |
|---|---|---|---|---|---|---|---|---|
| 1 | 64 | 256 B | 1291.1 | 218.8 | 805.7 | 56.8 | 64 | 20173.71 |
| 16 | 1024 | 4.0 KiB | 1271.4 | 217.7 | 779.4 | 67.5 | 1024 | 1241.62 |
| 512 | 32768 | 128.0 KiB | 1310.3 | 225.3 | 807.7 | 65.2 | 32768 | 39.99 |
| 4096 | 262144 | 1.0 MiB | **4117.4** | 274.0 | 3369.0 | 230.2 | 262144 | 15.71 |

### J2 — resource size (work CONSTANT: 16 wg × n=1024; bound storage buffer 4 KiB → device limit)

| buf | wall/pass µs | flush µs | write+poll µs | REGULATE µs |
|---|---|---|---|---|
| 4.0 KiB | 1195.0 | 213.4 | 716.8 | 55.6 |
| 4.0 MiB | 1186.9 | 211.5 | 722.2 | 46.4 |
| 64.0 MiB | 1221.3 | 215.3 | 749.3 | 47.5 |
| 128.0 MiB | 1217.7 | 213.3 | 750.1 | 47.5 |
| 256.0 MiB | REFUSED — above device `max_storage_buffer_binding_size` (134217728 B); skipped loud |

## The pre-registered read (from the CELL J doc comment, `476bfdea`)

- J1 healthy read = per-thread cost flat. Measured: per-thread cost falls monotonically with weight (parallelism working); execution surfaces only at wg=4096 where total work (262144 threads × 256 FMA iters × 32 dispatches/pass) finally exceeds the cadence's ~1.3 ms slack — and even there wall scales 3.2× for 256× work, i.e. execution is work-proportional and CHEAP per thread.
- J2 healthy read = flat wall at constant work. Measured: FLAT (±2.3%). The 1203 allocation-size bucket law does NOT reproduce at the API/execution level for bound-resource size.
- Fail-mode fired: "flat-everything = per-dispatch execution is NOT the wall at probe shapes and the hunt narrows to the real-forward CB-volume class."

## PROVENANCE

- Preflight (07:16:26Z, before the first run): `PROVENANCE: power=AC Power load=4.18 swap=9034.62M canary=skipped powermode=2(high) ane=ok` — PASSED (ceiling 6.0)
- Run 2 (the landing data, 07:19Z): load 4.19/4.94/7.83 at start; EXIT=0, full battery (`done.`), the 256 MiB point refused loud against the device limit mid-run.
- Run 1 (07:17Z, same window, discarded-for-landing only): identical J1/J2 numbers within noise, panicked at the 256 MiB bind (wgpu Validation Error) — the panic is the limit-clamp's founding evidence; the seven pre-panic points matched run 2's (J1 wg=4096: 4098.5 vs 4117.4 µs, ±0.5%).
- GPU exclusivity: no seal-viewer/qwen38 process at preflight or run time (`ps` checked both).
- The three prior gate-window refuses this morning (04:12Z load 22.3; 05:14Z load 72.4; 06:15Z load 23.2 — sibling build storms) are the quiet-window law working as designed; the window opened 07:16Z.
- canary=skipped: sgemm_shape_timing example not built on this box (preflight warn; wall-clock cell, no FLOP claim).

## What this cell does NOT claim

- No claim about the REAL forward's dispatch shape (1.5–4.2k CBs/pass, mixed kernels, per-layer resource churn) — the probe's 32-dispatch cadence is orders of magnitude below CB volume; the F2 record (bench 1279) remains the real-forward instrument.
- No claim about the vendored fork's internals below the public wgpu API (the fork's Write/flush paths were exonerated at T2b/T3; the fork-vs-public-API delta at high CB volume is the open seam).
- No upstream-report implication: a NEGATIVE that fails to reproduce the pathology in a clean instrument caps the hypothesis space, it does not exonerate the stack.
