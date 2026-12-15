# Measuring per-step weight repacking
**Status:** Probe landed in `a4581460`. Timing and cache decisions remain open.

The [step_repack example](../crates/riir-infer-bytepatch/examples/step_repack.rs) compares the existing AArch64 kernels on the default CPD and MegaByte decode shapes. It uses deterministic inputs, checks output bits before timing each shape and rotates the order of plain multiplication, prepacked multiplication and pack/drop. Each row has 15 rounds of 128 calls per arm.

Run twice on a quiet Apple Silicon runner with preflight recorded separately before each invocation.

```sh
cargo run --release -p riir-infer-bytepatch --example step_repack
```

Analyze the two decoders separately. For each run, sum the following columns within each decoder.

| Quantity | Per-row contribution |
|---|---|
| Isolated saving per patch in ns | `calls_per_patch * (plain_ns - reused_ns)` |
| One-time cost in ns | `additional_matrices * pack_drop_ns` |
| Resident bytes | `additional_bytes` |

The two CPD advance widths share matrices. The later row therefore contributes calls but no additional resident allocation. MegaByte uses a QKV matrix twice per block. Counting one new matrix per call overstates the cost for both decoders.

For positive savings, divide the one-time cost by savings per patch to estimate break-even. If the runs disagree in sign, report the disagreement. These are isolated hot operations. A production decision requires whole-step evidence and a separate memory budget.
