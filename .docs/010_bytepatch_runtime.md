# Byte-patch runtime
**Status:** Issue 1330 closed. Runtime extraction landed in `11ed3a3d`.

[riir-infer-bytepatch](../crates/riir-infer-bytepatch/src/lib.rs) provides the shared forward kernels, UTF-8 constrained generation, slot checking and digest-checked checkpoint intake. It depends only on the standard library. The trainer in riir-train consumes these kernels (`4f1445cd5`). In riir-ai, the optional consumers are `vibe_fallback` and `quest_realizer`. Consumer quality gates stay in that repository.

| Runtime change | Evidence |
|---|---|
| Pixel and Omni forward compatibility | [Frozen port fixtures](../crates/riir-infer-bytepatch/tests/parity_goldens.rs) |
| Omni incremental generation | [Bench 1337](../.benchmarks/1337_i1330_omni_true_kv_decode_lane.md) at `c0dae92d` |
| Pixel incremental generation with full encode on window slides | [Bench 1338](../.benchmarks/1338_i1330_pixel_lm_true_kv_decode_lane.md) at `453fa778` |
| CPD and MegaByte forward implementations | `64fe2c09` and `3682ba88`. The C7 training comparison belongs to riir-ai Issue 1332. |
| Session packing for Omni and Pixel | [Bench 1339](../.benchmarks/1339_i1333_packed_weight_cache_cells.md) at `08f3836c`. Set `RIIR_BYTEPATCH_PACKED_DECODE=0` to restore per-call packing. |

The Pixel parity test compares against the original generation path. That path omitted the optional depthwise stem. Track the artifact-specific generation check in riir-ai Issue 1329, row 3.

Issue 1334 closed in `9c28f4a65`. Enable `step_pack` and call
`packed_steps(budget_bytes)` to reuse CPD or Mega weights. See the
[session API and budgets](009_step_repack_measurement.md) and
[Bench 1349](../.benchmarks/1349_i1334_step_session.md). This opt-in
path is independent of the Pixel and Omni switch.

## RGB alignment and contextual scoring feasibility

Issue 1341 closed with tests in `09921fe9` (katgpt-rs Research 710 follow-up).
The default processor and runtime remain unchanged.

Omni marks a prefix of each text patch active. Prepending zeros to shift
alignment makes them real NUL bytes. Instead, the test packs one, two or
three valid bytes into the first patch, then resumes full triples. For a
limit of N patches, first width f admits at most f + 3(N − 1) bytes.
Exclude infeasible phases before selection and keep the full-width fallback.
Never truncate to make a phase fit.

The processor tests cover 294 length/phase cases (0 through 97 bytes,
32 patches), plus a UTF-8 fixture containing embedded and trailing NULs.
The seeded encoder recovered the exact active bytes. Changing inactive
bytes to 255 left keys and values equal. These checks apply to Omni source
encoding only. They establish no alignment quality gain for a causal LM.

In `chained_head_gates::contextual_lift_must_precede_greedy_conditioning`,
a synthetic log lift of ln(2) switches the first pick from 0 to 1 and
the next from 2 to 3. Apply a contextual byte prior before each greedy
pick and gather the next row using that pick. A final correction after
all gathers can leave stale conditioning. A subword score needs a defined
byte-level projection before this test can support a quality comparison.

Reproduce with `cargo test -p riir-infer-bytepatch --lib --test chained_head_gates --test parity_goldens`.
On m3, 42 library, 8 head and 7 parity tests passed in the debug profile.

## NEON register blocking

Issue 1342 closed with probe `a5f8b389` and scoring sweep `5691b049`.
Keep the existing 4×16 NT kernel. Two 2×2 layouts, four-position lanes
and 4×4 all preserved output bits but took longer on M3 Max.
[Bench 1346](../.benchmarks/1346_bytepatch_neon_tiles.md) records the
paired measurements and the distinction from RGB table fusion.

## Repeated RGB scoring

Issue 1343 landed in `d2bb9a6f`. On AArch64 with `projection_probe`,
build `chained_head::PreparedChainedHead` once for an immutable RGB model.
Call `score` with hidden rows, red and green selections and a thread
count. The scorer retains its own tables and packed weights. Rebuild
after a model swap. Keep the ordinary scorer for a single cold call.
[Bench 1347](../.benchmarks/1347_rgb_pack.md) reports timing and memory.
