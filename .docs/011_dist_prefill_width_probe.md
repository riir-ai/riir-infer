# Distributed prefill width probe

[Plan 641 §2](../.plans/641_i1263_t1_full_width_dist_prefill_design.md) compares four compute widths on one Metal host over the same 32,768 tokens. Run `scripts/t0_width_curve_probe.sh` only in an exclusive slot. Set `T0_MODEL` to the Bonsai 2.5 PQ2_0 file for scoring. The default predecessor only measures curve shape. Use a private `CARGO_TARGET_DIR` and fresh `T0_OUT`. For isolated worktrees `T0_PREFLIGHT` selects the sibling preflight script.

Driver `1a0e9f5b` verifies the signature, requires preflight success, and waits for the tail PID to listen on loopback without consuming the connection. A failed tail or missing prompt count invalidates the run. Inspect both logs at every width for the actual GEMM arm and check the job contamination record before applying the registered 5% rule. Trace counts alone cannot establish parity.

See [the 32k comparison](#the-32k-comparison) before scheduling two-host timing.

## Dispatch evidence

The isolated Bonsai 2.5 run `9b52eabf` finished all four widths. Its logs
showed initialization of both Metal paths and compilation of the f16-B
kernel. They could not establish which path executed. Exclude that run
from width selection and from any scratch-memory inference.

Issue 1346 added per-block dispatch checks in `e91fc158`. The script
sets `RIIR_DIST_TRACE_WIDTH=1` for both processes. Each `[width-dispatch]`
line gives the starting position, row count, f32 count and f16-B count.
Since 2026-12-27 a fifth number gives the tensor attention launches in the block.
The tail counts input hidden rows because it receives no token IDs.
The driver requires contiguous full coverage, the requested block size,
positive f16-B counts and zero f32 counts for the zero-copy path. It also
rejects cache or dispatch failure warnings. Keep the logs with preflight
and compare counts across widths before applying the decision rule.

[Bench 1350](../.benchmarks/1350_i1263_bonsai25_width.md) records the successful repeat at `e91fc158` and closes Issue 1346. Both stages passed all four widths.

## The 32k comparison

[Bench 1372](../.benchmarks/1372_i1335_t4_pool_rebuild_parity.md) measured two
different effects at width 8192. The saved 32k medians were 42.763 seconds
cold and 43.131 seconds warm. Dividing cold time by warm time gives a
warm/cold throughput ratio of 0.991. The drop-first release was sufficient
for session parity. The optional pool rebuild never fired in three attempts.

The reference slowed from 810.68 to 691.98 tokens per second. Dividing the
same cold throughput of 766.27 by those values gives 0.945 and 1.107.
They fall on opposite sides of the 0.95 threshold. As recorded in
`01161668`, Plan 641 needs a stable reference before two-host scoring.
[Bench 1373](../.benchmarks/1373_i1344_l4_drift_controlled_w8.md) supplies it:
1.049x with every pass rested and the reference steady within 0.13%.

## Choosing the two-box width

[Bench 1380](../.benchmarks/1380_i1263_t4a_width_curve.md) measured both
stages on one GPU at 32k and projected the two-box time. Its registered
rerun is valid and picks width 2048. The first run was void.

| Width | Median wall (s) | Projected two-box (s) |
| --- | ---: | ---: |
| 512 | 37.662 | 19.12 |
| 2048 | 36.490 | 19.39 |
| 4096 | 36.477 | 20.52 |
| 8192 | 37.055 | 23.16 |

The widest block is not the best one for two boxes: a wider block makes the
tail wait longer for its first input. The projected gain over the best
one-box width is 1.882x. It is a projection only.

## The two-box measurement

[Bench 1409](../.benchmarks/1409_i1263_t4b_two_box_cell.md) ran the split on
amo and bmo over Thunderbolt 5 (Plan 641 T4b). Medians of three:

| Arm | 32k wall (s) | Against the best one-box arm |
| --- | ---: | ---: |
| Two boxes, width 512 | 20.866 | 1.769x |
| Two boxes, width 2048 (the pick) | 21.193 | 1.742x |
| Two boxes, width 8192 | 25.510 | 1.447x |
| One box, width 4096 | 36.916 | 1.000x |
| Vehicle, one box | 40.340 | 0.915x |

Width 2048 passed its 1.084x bar and is a candidate, not a default. Width
8192 and the full-width body are demoted for two-box use. Width 512 was
fastest but was not the registered pick, so it needs its own registration.

The head spends 1.5 to 2.2% of the run in `send`. About 70% of that is the
single-threaded keyed BLAKE3 checksum of each frame, not the cable.

## Allocation accounting at width 8192

Issue 1372 resolved the CubeCL ownership question for Issue 1344 L1.
The sample below comes from amo Metal job `01a2b22e-6328-7b42-991b-68f2cff45544`
on 2026-12-26. The executable was built at `465e476e` before the rebase
that published the identical stage probe as `f54407d5`. This is an
allocation diagnostic only. The latency preflight failed under load.

Use the warm arm of `scripts/i1335_t4_pool_rebuild_cell.sh` with Bonsai
2.5 PQ2_0, split 32, context 33024, one warmup and two sessions.
Set `RIIR_DIST_SESSION_RELEASE=1`, `RIIR_DIST_ALLOCATOR_CENSUS=1`,
`RIIR_DIST_FULL_WIDTH=1`, `RIIR_DIST_FULL_WIDTH_BLOCK=8192` and
`RIIR_DIST_TRACE_WIDTH=1`. Both processes recorded offsets 0, 8192,
16384 and 24576 in both sessions. Omit the allocator probe during
timing runs because the query synchronizes with the server.

CubeCL totals across streams, in bytes. The last column counts allocations.
The baseline precedes forward construction. Cleanup precedes pool rebuild
and construction of the next forward.

| Stage | Phase | Live | Padding | Reserved | Count |
| --- | --- | ---: | ---: | ---: | ---: |
| head | baseline | 0 | 0 | 0 | 0 |
| head | before_drop | 9049155584 | 0 | 17163091712 | 3235 |
| head | after_cleanup | 6400 | 0 | 16777216 | 25 |
| tail | baseline | 0 | 0 | 0 | 0 |
| tail | before_drop | 9049175808 | 0 | 17163091712 | 3235 |
| tail | after_cleanup | 6400 | 0 | 33554432 | 25 |

Idle reservation equals reserved minus live and padding. After cleanup
that leaves 16,770,816 bytes for the head and 33,548,032 for the tail.
Each stage still has 25 live allocations totaling 6,400 bytes.

The Metal probe reports recommended working set minus current allocated
size. With a stable budget, subtracting post-cleanup headroom from the
79,625.2 MiB baseline estimates the increase in process allocations.
The post-cleanup readings were 68,534.4 and 68,695.0 MiB. Even counting
the entire CubeCL reservation once (16 and 32 MiB), approximately
11,074.8 and 10,898.2 MiB remain unexplained. Neither tracked live slices
nor idle CubeCL pages account for the gap. These counters cannot
distinguish backend caches, pending driver releases or other allocations.
The later post-rebuild reading includes the new forward and cannot
measure this gap.

### Issue 1373 — Metal buffer retention at width 8192

The bind-group cache explains most of the gap above. Probe `e6e014a7`
counts requested Metal buffer lengths on creation/import and subtracts
them on destruction. Enable `wgpu/counters` with the allocator census and
session release. Reject an all-zero series or inconsistent buffer counts.
CubeCL reservations overlap the HAL totals. Do not add them together.

On amo, baseline job `0c51acb5` and the control of job `6010c3ed` agreed.
The latter ran one release binary sequentially with clearing off and on
(Bonsai 2.5 PQ2_0, 32k, split 32, one warmup, two sessions). The only
experimental change was calling `stream.clear_bind_group_cache()` before
each stream's `mem_manage.memory_cleanup(true)` in explicit WgpuServer
cleanup. All three cleanup markers per stage confirmed the selected arm.
Exclude overlapping jobs `dab58168` and `6d3d7add`.

| Stage and phase | HAL buffers | Requested bytes | CubeCL reserved MiB | Metal headroom MiB |
|---|---:|---:|---:|---:|
| Each baseline | 4 | 524728 | 0 | 79625.2 |
| Head before drop | 5834 | 17334047864 | 16368 | 61238.2 |
| Tail before drop | 1843 | 17165739384 | 16368 | 61398.7 |
| Head after cleanup, control | 4125 | 11629757416 | 16 | 68534.4 |
| Tail after cleanup, control | 134 | 11461448936 | 32 | 68695.0 |
| Head after cleanup, clear | 4103 | 187696360 | 16 | 79446.4 |
| Tail after cleanup, clear | 113 | 36165096 | 32 | 79591.0 |

Clearing released another 10,912 MiB of requested buffers on the head
and 10,896 MiB on the tail, matching the headroom gains. Both arms left
6,400 live CubeCL bytes per stage. The remaining 178.8 and 34.2 MiB of
headroom loss are unattributed. Requested lengths do not establish
physical residency. Both arms generated token 254. This single token
cannot establish full output parity or throughput, so the experimental
cache clear remains unshipped. This result does not score Plan 641.

### Issue 1374 — the bind-group clear LANDED (CLOSED 2026-12-28)

The 1373 paragraph's last sentence is superseded: the clear shipped. The
repeated-session parity passed first (job `5a1248c0`, exact 16 ids per arm,
warmup ids logged at `bbb7e269`/`0f6955f8`), then the ABBA throughput cell
passed (bench 1404, bmo exclusive, tree `3a465cb9`): control 465 s / clear
400 s wall-ratio 1.1625 raw, ~1.05x excluding the first-run cold control;
both ABBA pairs agree in direction; all 8 runs TOKENS-EXACT; 16 preflight
legs PASS. With 1373's memory row (control tail requested bytes grew
~17.2 → ~34.3 GB across two cleanups; the clear stayed near ~70 MB/stage),
the clear dominates on memory and is never slower on throughput.

The delegated verdict (session `629e294c-bd48-4644-89d6-e760bf0b37e4`, r1)
scoped the promotion: the vendored arm is the `BIND_GROUP_CACHE_CLEAR_ON_CLEANUP`
static (default FALSE — an ordinary `memory_cleanup` never clears; the
forward's `CUBECL_MEMORY_CLEANUP_INTERVAL` cadence and sibling crates on the
fork keep the incumbent), and `session_release` arms it for ITS window only
(set before the drop, restored false after the cleanup retries), DEMOTE-ONLY
`RIIR_DIST_SESSION_RELEASE_CLEAR_BG` (exact `0` = the incumbent no-clear;
unset = clear). The engagement state is named by the armed
`[session-release]` census line. Landing `6f43cbcb7a1a` (vendor static +
server read + the dist scoping + the gating fixture
`tests/i1374_clear_gating.rs` + the cell script's demote-literal control
arm). The cell: `scripts/i1374_clear_throughput_cell.sh`; the record:
`.benchmarks/1404_i1374_bind_group_clear_throughput_cell.md`. This result
still does not score Plan 641.
