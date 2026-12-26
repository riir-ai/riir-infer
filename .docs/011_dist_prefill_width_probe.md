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
Issue 1344 L4 covers that measurement. L1 separately investigates the
10.8–10.9 GiB retained after release.
