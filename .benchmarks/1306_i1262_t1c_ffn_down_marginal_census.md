# Bench 1306 — i1262 T1c: the ffn_down family's IN-POSTURE marginal-wall census

**Verdict: KERNEL-BOUND — the ffn_down family OPENS an arm campaign** (the pre-registered decision rule fired, claim `a7f5b4cf`). The leg's marginal stream runs at **494 GB/s** — 29% of the box's demonstrated in-posture streaming class (~1.7 TB/s, the concat family's own marginal read) — i.e. the down-projection launches sit ON the critical path, unlike the concat family whose pipelined overlaps priced kernel wins at ~0 (Bench 1305).

## Cell

- Instrument: `crates/riir-infer-gpu/tests/i1262_t1c_ffn_down_resident_census.rs` (claim `a7f5b4cf`, path fix `6482a6ba`) — the T1b resident-census method verbatim, stage-bit 14 (ffn_down): continuous resident stream at the scored posture (ctx≈2048 KV depth), rows R0 bookends + R5 −ffn_down, per-row wall ms/tok (median of 3 laps × 24-token bursts), measured launches/tok (cubecl_wgpu LAUNCH_COUNT), the mask-engagement fingerprint proof.
- Booking: amo exclusive `01a25333-d04a` (est 15m/timeout 40m), script `~/riir-bench/i1262-t1b/run_t1c_census.sh`, log `t1c_census_20261208T011034Z.log`. (The first booking `01a25332-71d1` was consumed by a vacuous SKIPPED pass — the model-path incident, fixed + guarded; audit log kept.)
- **PROVENANCE**: 2026-12-08T01:10:34Z host=amo, no thermal/perf warnings, load 6.35/7.27/6.97. **POISONED ×13** (Zed pid 683 + rustc/cargo bursts — another lane's builds on the box). Disclosure + robustness: the read rides the R0-bookend bracket (lead 16.463 / trail 16.280 ms/tok, **spread 1.1%**, far under the 15% discount bar), R5 sits 2.7–2.9 ms below BOTH bookends, and the launch counts + fingerprints are poison-immune; the delta carries ~3% uncertainty ⇒ the GB/s read is ~494±15 — nowhere near the 1700 class under any sign of error. The guard script's exit 17 (FAIL: "did not print COMPLETE") is a SCRIPT bug (the inner tee captured stdout; the test prints to stderr) — fixed in the script post-run; the cell itself completed green (`test result: ok`, 66.70 s, the COMPLETE marker in the job log).

## Numbers

| row | wall ms/tok | launches/tok | fingerprint | picks |
|---|---|---|---|---|
| R0 ALL (lead) | 16.463 | 1144 | 318a5c9c55264d85 | alternating 248046/198 |
| R5 −ffn_down | 13.551 | 1080 | 02170ecf9e0847a5 | degenerate 248046 (the stream collapses as the projection removal implies) |
| R0 ALL (trail) | 16.280 | 1144 | 8a7f8b7575135185 | alternating (mirror) |

- Mask engagement: R5's fingerprint differs from BOTH R0s ✓; R5Δ = **2.911 ms/tok (17.7% of ALL)** over **exactly 64 launches/tok removed** (1 GEMV/layer × 64 layers ✓).
- **Per-launch marginal floor: 45.4 µs** — 2.3× the concat family's 19.3–23.7 µs class (Bench 1304 Phase G).
- Removed stream: 1440 MB/tok = **22.5 MB/launch** (the extracted f16-scale formula at the live geometry: m=n_embd=5120 out rows, n=mlp=16480) at **494 GB/s marginal**.

## The geometry read (why this family is kernel-bound when concat was not)

The down GEMV is the small-m shape: m=5120 → 640 planes → **20,480 threads** (the smallest machine-fill of any per-layer GEMV; concat: 65K), at the Issue-1114 occupancy rule's wg=64 (320 wgs — the rule already won its 1.45× there). And each plane re-reads the full 66 KB input row (ffn_hidden) → **~42 MB of L2 input traffic per launch, ~2× the weight bytes** — the input re-read DOMINATES this shape, the exact opposite of the concat family (where MORE threads were free because the input was small relative to weights).

## The arm pre-registration (written FROM this census — the C1-law order)

- **Lever: the tile-width axis, the OPPOSITE direction from T1b** — tile-16/tile-32 f16scale twins HALVE/QUARTER the plane count (640→320/160), cutting the input re-read traffic to 21/10.5 MB per launch, at a bit-identical per-row fold (the lane-word walk + plane_sum tree are per-row properties; any tile width preserves them). tile-4/tile-2 (MORE planes) are screened too — they test the opposing pressure (parallelism vs input traffic); the screen decides which side dominates at m=5120.
- **Screen→gate transfer is legitimate HERE** (unlike T1b): the leg is kernel-bound in-posture — the kernel time IS the critical-path time — so isolated screen wins are expected to transfer; the GOAT A/B at the scored posture remains the promotion gate regardless.
- Bar inheritance: ctx2048 ≥ 1.00×, tg128 ≥ 1.00×, walk pins EXACT, demote = exact-literal law. The prize: R5Δ 2.911 ms/tok; a marginal-rate lift 494→~990 GB/s prices ~1.45 ms/tok (~9% of ALL) — far above the bars' discrimination class (bookends 1.1–2.2%).

## ADDENDUM (2026-12-08T01:3xZ): the screen REFUTES the tile-16/32 hypothesis — the winner is tile-4

The screen (`screening_t1c_*.log`, ~2 min, relative instrument, G1 bitwise ×8, box quiet + t726-clear) at the down geometry (m=5120, n=16480, 22.54 MB/launch):

| row | µs/launch | GB/s | vs shipping |
|---|---|---|---|
| tile8 wg=64 (shipping) | 48.0 | 470 | baseline |
| tile8 wg=128 | 50.9 | 443 | +6% |
| tile16 wg=64/128 | 84.5 / 89.1 | 267 / 253 | +76% / +86% — REFUSED |
| tile32 wg=32/64 | 1287 / 1405 | 18 / 16 | catastrophic (32-accumulator register spill) |
| **tile4 wg=64** | **40.5** | **556** | **−16% — WINNER (~8× noise)** |
| tile2 wg=64 | 40.6 | 555 | −16% (plateau — tile-2 adds nothing) |

**The Bench-1306 geometry read was WRONG at the screen level, honestly recorded**: the input-re-read theory (bigger tiles cut the ~42 MB/launch L2 input traffic) predicted tile-16/32 wins; the screen says the parallelism pressure dominates this shape exactly as it dominated concat — halving threads (tile-16) costs +76%, quadrupling input traffic (tile-2) costs ~0. The lever law stands corrected: on this stack, for GEMV shapes from m=5120 to m=16384, MORE threads per launch wins until the input traffic hits ~4× amplification (tile-2 = the plateau edge).

**Instrument cross-validation**: the isolated baseline (48.0 µs = 470 GB/s) ≈ the census's in-posture marginal anchor (45.4 µs) — the kernel-bound transfer thesis holds empirically: this family's isolated screen SHOULD transfer to the scored posture.

**The arm: tile-4 f16scale at wg=64** — the SAME kernel T1b landed dormant (`7d0d9593`'s `launch_f16scale_tile4_wg`; the down site rides the occupancy-rule wg=64 for m=5120, unchanged). Next: the down-site promote-only wire (`RIIR_FFN_DOWN_TILE4` exact-literal + counter + seams) + the GOAT A/B at the scored posture (the pre-registered bar inherits; the projected prize at the screen rate: 45.4→~38 µs marginal ≈ 0.47 ms/tok ≈ 2.9% of ALL — above the 1.1-2.2% bookend class).
