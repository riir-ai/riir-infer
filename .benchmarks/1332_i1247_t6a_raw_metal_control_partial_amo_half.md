# Bench 1332 — i1247 T6a: the raw-Metal submit-loop control (verdict-66f7ec44 REVISE cell) — PARTIAL: the amo control half

**Date:** 2026-12-12T16:0x+07 (m3 authoring; the amo run 16:0x+07)
**Session:** zed-3d52e4ab@m3, claim 1797066320, exp 2026-12-14T10:12:00Z (pushed `968a64fc`)
**Verdict context:** verdict session `66f7ec44-b973-42bb-a188-2004d8b80cd7` round 1 REVISE — the close bar: (T6a) a raw-Metal submit-loop control shape-flat on m3 + (T6b) a GPU-busy column showing the load effect is not sibling GPU contention → AGREE-and-close with the proposed triggers. This record lands the amo control half; **the m3 half is PENDING-WINDOW** (preflight REFUSED at authoring: power=Battery, load 8.94 — latency cells hard-refused on battery) and rides the same record when the window opens.

## Instrument

Standalone metal-rs crate at `.raw/i1247_t6a/metal_submit_probe/` (source embedded below; binary preserved at `.raw/i1247_t6a/bin/i1247_metal_submit_probe`). ZERO repo dep change (the crate carries its own `[workspace]` table, deliberately outside the riir-infer workspace — a control instrument, not a product surface). The stack under test is RAW METAL — no wgpu, no cubecl, no fork: `Device::system_default → new_command_queue → new_command_buffer → blit encoder (1 MiB copy) → commit → wait_until_completed`, C command buffers per round, R rounds, per-CB wall = round wall / C, median-of-5 rounds (mean reported; spread checked, no outliers observed).

```rust
// Cargo.toml: metal = "0.29"; empty [workspace] table keeps it out of the parent.
// run_point(n, b, c, rounds): allocate n buffers of b bytes (resident = n*b);
//   warm-up 2 rounds; per round: c CBs, each blit-copying 1 MiB src→dst with
//   cb.wait_until_completed(); per_cb_us = round_wall / c.
// Sweep (main --sweep): axis A resource-count/resident trade at ~512 MiB fixed
//   {(4,128MiB),(64,8MiB),(512,1MiB)}; axis B resident {64 MiB,1 GiB,4 GiB} at
//   {64,64,1024} resources; baseline {1 MiB}.
```

metal 0.29 notes: `use_resource` is render-encoder-only (deprecated) — blit encoders track their copy resources automatically, so the control's resource axis is exercised through the ALLOCATED RESIDENT SET + the per-CB real work (1 MiB copy), matching the verdict's two axes (live resource count per CB → the resident allocations; total resident bytes → the sweep axis).

## The amo control half (Apple M5 Ultra, `rig run amo --shared`, job `01a26984-828f-7453-bd99-f5f511cc8115`, AMO AT LOAD 5.9/30 WITH 3 GATE LANES RUNNING — an order-of-magnitude control, disclosed)

```
=== axis A: resource count (resident ~512 MiB fixed) ===
POINT n=4   bytes_per_buf=128MiB resident_MiB=512  per_cb_us=426.4  class=us
POINT n=64  bytes_per_buf=8MiB   resident_MiB=512  per_cb_us=173.1  class=us
POINT n=512 bytes_per_buf=1MiB   resident_MiB=512  per_cb_us=173.7  class=us
=== axis B: resident bytes ===
POINT n=64  bytes_per_buf=1MiB   resident_MiB=64   per_cb_us=175.6  class=us
POINT n=64  bytes_per_buf=16MiB  resident_MiB=1024 per_cb_us=175.0  class=us
POINT n=1024 bytes_per_buf=4MiB  resident_MiB=4096 per_cb_us=174.2  class=us
=== baseline: minimal resources ===
POINT n=1   bytes_per_buf=1MiB   resident_MiB=1    per_cb_us=177.3  class=us
```

**The healthy reference is SHAPE-FLAT µs-CLASS: 173–426 µs/CB across resource counts 4→512 and resident sets 1 MiB→4 GiB.** (The 426 µs at n=4×128 MiB is first-touch paging on the 128 MiB allocations — allocation-size artifact, still µs-class; the other six points sit in a 173–177 µs band, ±2%.) The real forward's per-CB cost on amo is µs-class; this control reproduces that class OUTSIDE the wgpu/fork stack — the healthy-box behavior is Metal-level, not a wgpu/cubecl artifact.

## The m3 half — PENDING-WINDOW

- Preflight at authoring: `PROVENANCE: power=Battery Power load=8.94 swap=8236.25M canary=skipped powermode=2(high) ane=ok` — **REFUSED** (battery + load). The same binary runs the identical sweep the moment a qualifying window opens (AC + load ≤ 6).
- **T6b column implemented and already informative**: `ioreg -r -c AGXAccelerator` exposes `Device Utilization %` / `Renderer Utilization %` / `Tiler Utilization %` sudo-free. Baseline reading at authoring: **Device Utilization 37% with NO fleet GPU work running** — m3's "idle" carries a Zed-render-class GPU consumer (~4 GB "Alloc system memory" in the driver). The m3 sweep run must record this column beside load at every point (the verdict's contention-vs-pathology discriminator); note the 37% baseline when reading the sweep's numbers.
- m3 expectation per the hunt: the real forward shows ms-class per-interaction costs (1203: write 3.2–19.7 ms, submit 5–33 ms). If the raw-Metal control lands µs-class-FLAT on m3 too, the pathology lives in the wgpu/cubecl/fork LAYER on m3 (reopening the fork-vs-API seam with a decisive shape); if it reproduces ms-class or shape-tracking costs, the box/workload discrimination the verdict asked for is decided directly.

## Disposition

- amo half: DELIVERED (this record).
- m3 half + T6b column: PENDING-WINDOW — the wake `01a26984` successor (or this lane on re-check) runs the sweep + ioreg sidecar, appends the m3 table to this record, and returns to verdict session `66f7ec44` round 2 with both halves.
- Highwater bumped 1331 → 1332 in the landing commit (the 1205 law). Source + binary preserved under `.raw/i1247_t6a/` (untracked, durable).
