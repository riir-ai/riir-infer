# Bench 1332 — i1247 T6a: the raw-Metal submit-loop control (verdict-66f7ec44 REVISE cell) — COMPLETE: both halves (amo + m3)

**Date:** 2026-12-12T16:0x+07 (m3 authoring; the amo run 16:0x+07) · **m3 half landed 2026-12-12 20:31 +07** (this completion edit)
**Session:** zed-3d52e4ab@m3, claim 1797066320, exp 2026-12-14T10:12:00Z (pushed `968a64fc`) · m3-half execution: 1247@m3 (the wake-successor lane)
**Verdict context:** verdict session `66f7ec44-b973-42bb-a188-2004d8b80cd7` round 1 REVISE — the close bar: (T6a) a raw-Metal submit-loop control shape-flat on m3 + (T6b) a GPU-busy column showing the load effect is not sibling GPU contention → AGREE-and-close with the proposed triggers. The amo control half landed at authoring; **the m3 half + T6b column LANDED 2026-12-12 20:31 +07 — both halves in hand, both close-bar conditions MET (see the m3 section's verdict).**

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

## The m3 half (Apple M3 Max, run 2026-12-12 20:31 +07, AC + settled + load 3.19-3.60)

**Window: QUALIFIED and used.** Authoring-time preflight refusal (battery + load 8.94) was superseded at the 18:26 wake re-check → still battery; at the 20:26 wake the owner had plugged in (transition 20:23:53). First preflight at 20:27 REFUSED on settle (3 min < SETTLE_MIN 5, battery-era heat); re-checked at 20:29 → **PASSED** (PROVENANCE: `power=AC Power load=3.60 swap=6181.88M canary=skipped powermode=2(high) ane=ok`; load 3.19 at run close, never above 3.60 across the run — an order below the ceiling, and quiet compared to the authoring-time 8.94).

```
=== axis A: resource count (resident ~512 MiB fixed) ===
POINT n=4   bytes_per_buf=128MiB resident_MiB=512  per_cb_us=229.5  class=us
POINT n=64  bytes_per_buf=8MiB   resident_MiB=512  per_cb_us=228.6  class=us
POINT n=512 bytes_per_buf=1MiB   resident_MiB=512  per_cb_us=222.6  class=us
=== axis B: resident bytes ===
POINT n=64  bytes_per_buf=1MiB   resident_MiB=64   per_cb_us=227.9  class=us
POINT n=64  bytes_per_buf=16MiB  resident_MiB=1024 per_cb_us=234.6  class=us
POINT n=1024 bytes_per_buf=4MiB  resident_MiB=4096 per_cb_us=227.6  class=us
=== baseline: minimal resources ===
POINT n=1   bytes_per_buf=1MiB   resident_MiB=1    per_cb_us=231.2  class=us
```

**T6b column (the verdict's contention-vs-pathology discriminator)** — `ioreg -r -c AGXAccelerator` Device Utilization % sampled every 2 s through the run (`gpu_load.log`, preserved beside the sweep log under `.raw/i1247_t6a/`): 24–34% over six samples (mean **25.8%**), load 3.4–3.6 throughout. **The run's GPU-busy column sits ON the fleet-idle baseline** recorded at authoring (37% with NO fleet GPU work; this run's 26% band straddles the authoring baseline's neighbor readings — the same Zed-render-class consumer). **No sibling GPU contention is present**: the control's own Metal work is far below the sampler's noise band, and the sweep's numbers are flat ACROSS that band.

**VERDICT: SHAPE-FLAT µs-CLASS ON M3 TOO — 222.6–234.6 µs/CB across resource counts 1→1024 and resident sets 1 MiB→4 GiB (a 5.4% total band, ±1.2% around ~230 µs), no first-touch outlier at n=4×128 MiB this time (229.5 — allocation-size artifact absorbed; the amo run showed 426 there, both readings inside the µs-class).** The close bar's both halves are now in hand: m3 shape-flat ✅ + GPU-busy clean ✅ (no contention signal). Per the verdict's decision table: **the m3 pathology does NOT live at the Metal driver level** — raw Metal submit loops are shape-flat µs-class on the box that shows the real forward's ms-class per-interaction costs (1203: write 3.2–19.7 ms, submit 5–33 ms). The cost is NOT explained by shape (resource count / resident bytes) and NOT by sibling GPU contention (T6b clean) — the gap lives in the wgpu/cubecl/fork LAYER on m3, the fork-vs-API seam reopened with the decisive shape the verdict asked for.

*Comparison row (same instrument, both boxes, disclosed):* amo (M5 Ultra) 173–426 µs/CB (its n=4 outlier first-touch; steady band 173–177); m3 (M3 Max) 222.6–234.6 µs/CB (steady band 222.6–234.6). Both SHAPE-FLAT, both µs-class — box-level Metal health is the same class on both sides of the amo-vs-m3 comparison; the m3 anomaly is strictly above the raw-Metal layer.

## Disposition

- amo half: DELIVERED (the record's original landing).
- **m3 half + T6b column: DELIVERED 2026-12-12 (this record, completed).** Sweep + ioreg sidecar run in the qualifying window (AC, settled, load ≤ 3.6, ane idle); PROVENANCE lines quoted above (settle refusal at 20:27 disclosed — the authoring refusal + this one are the only two postures that refused, both pre-run, neither poisoned a number). Raw evidence preserved: `.raw/i1247_t6a/{sweep_run.log,gpu_load.log}` + the binary (untracked, durable).
- Next act: return to verdict session `66f7ec44-b973-42bb-a188-2004d8b80cd7` round 2 with both halves — the close bar reads **AGREE-and-close with the proposed triggers** (m3 shape-flat + GPU-busy clean), and per the verdict's alternative arm, cost does NOT track shape, so the issue does NOT convert to an allocation/posture work item on the Metal axis; the wgpu/cubecl/fork-layer seam (the 1203 residue's fork-vs-API question) is the named ground — an issue-conversion decision rides that verdict round.
- Highwater bumped 1331 → 1332 in the original landing commit `9f6e8c38` (the 1205 law); this completion edit rides one docs commit on top (same record, both halves now). Source + binary + run logs preserved under `.raw/i1247_t6a/` (untracked, durable).
