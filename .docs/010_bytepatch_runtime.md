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

CPD and MegaByte packing remain separate from the two promoted paths. [Issue 1334 measurement procedure](009_step_repack_measurement.md) requires independent results for each decoder.
