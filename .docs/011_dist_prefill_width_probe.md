# Distributed prefill width probe

[Plan 641 §2](../.plans/641_i1263_t1_full_width_dist_prefill_design.md) compares four compute widths on one Metal host over the same 32,768 tokens. Run `scripts/t0_width_curve_probe.sh` only in an exclusive slot. Set `T0_MODEL` to the Bonsai 2.5 PQ2_0 file for scoring. The default predecessor only measures curve shape. Use a private `CARGO_TARGET_DIR` and fresh `T0_OUT`. For isolated worktrees `T0_PREFLIGHT` selects the sibling preflight script.

Driver `1a0e9f5b` verifies the signature, requires preflight success, and waits for the tail PID to listen on loopback without consuming the connection. A failed tail or missing prompt count invalidates the run. Inspect both logs at every width for the actual GEMM arm and check the job contamination record before applying the registered 5% rule. Trace counts alone cannot establish parity.

A width choice does not resolve the 32k session penalty or authorize two-host timing. See Bench 1344 and Plan 641 §6.
