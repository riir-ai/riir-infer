# Distributed prefill width probe

[Plan 641 §2](../.plans/641_i1263_t1_full_width_dist_prefill_design.md) compares four compute widths on one Metal host over the same 32,768 tokens. Run `scripts/t0_width_curve_probe.sh` only in an exclusive slot. Set `T0_MODEL` to the Bonsai 2.5 PQ2_0 file for scoring. The default predecessor only measures curve shape. Use a private `CARGO_TARGET_DIR` and fresh `T0_OUT`. For isolated worktrees `T0_PREFLIGHT` selects the sibling preflight script.

Driver `1a0e9f5b` verifies the signature, requires preflight success, and waits for the tail PID to listen on loopback without consuming the connection. A failed tail or missing prompt count invalidates the run. Inspect both logs at every width for the actual GEMM arm and check the job contamination record before applying the registered 5% rule. Trace counts alone cannot establish parity.

A width choice does not resolve the 32k session penalty or authorize two-host timing. See Bench 1344 and Plan 641 §6.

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


## The 32k session penalty: closed (2026-12-26)

The second-session penalty this doc's caveat points at is RESOLVED — [Bench 1372](../.benchmarks/1372_i1335_t4_pool_rebuild_parity.md) closed [Issue 1335](../../riir-infer/HISTORY.md): warm == cold within noise at every length (1.130x / 1.083x / 0.991x) at the production width, clean exclusive window. The session-boundary release (`RIIR_DIST_SESSION_RELEASE`, the drop-first arm + the fresh forward rebuild) is what buys it; the arm ladder ended at v4 as a mechanism NO-GO (the vendored pool-rebuild cannot fire at the boundary — rebuilt=false at all retries), so the drop-first release is the shipping posture and the arm stays promote-only. The residual is the release-irreducible post-drop ~10.8-10.9 GiB at W_c=8192, owned by the i1344/L1 check — a footprint term, not a timing one.
