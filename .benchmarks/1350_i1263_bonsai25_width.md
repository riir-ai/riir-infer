# Bench 1350 — Bonsai 2.5 distributed prefill width
**Status** — T0 measured. Use 8192 for experimental Arm B under the amendment below. Single-host loopback only.

On amo, both Metal stages processed the same 32,768-token prompt at each width.
The 4096 run took the least time. The two Arm B candidates both beat the
full-width reference by much more than 5%.

| Rows per block | Blocks per stage | Prefill seconds | ms/token | Time saved vs 32768 |
|---:|---:|---:|---:|---:|
| 4096 | 8 | 36.498 | 1.114 | 22.88% |
| 8192 | 4 | 37.000 | 1.129 | 21.82% |
| 16384 | 2 | 37.887 | 1.156 | 19.94% |
| 32768 | 1 | 47.326 | 1.444 | reference |

## Width decision

[Plan 641 §2](../.plans/641_i1263_t1_full_width_dist_prefill_design.md)
assumed a plateau near 32768. Neither width allowed by §3 falls within
±5% of that reference (44.960–49.692 s). The original rule yields no
eligible Arm B width. Treating the rule as an upper ceiling alone would
admit every width, including 4096 outside the primary pair.

**Post-measurement amendment** — Claude delegated verdict DO,
`7a299e52-eb45-4222-b32a-2470e88ac6a7`, 2026-12-18. Choose 8192 for
the next Arm B experiment. It was faster than 16384 and 1.38% above
the observed minimum. Keep 4096 as the smaller follow-up if Arm B fails.
The 1.38% comparison uses the observed minimum, a different denominator
from the registered rule. One pass in ascending order per width leaves
order effects and run variance unresolved. No production default changes.

## Verification and limits

Isolated release job `01a28951-6834-7cb2-b96e-6388173a15c7` on amo,
2026-12-18 20:28–20:32 ICT. Driver `e91fc158`, katgpt-rs `45450fab`,
riir-reflex `3835081c`. Logs under `~/.local/state/riir-infer/641r4.3bFFo4hf`
verified by read-only receipt `8bc86116`. No contamination report.
At launch the 96 GiB host had 3,893,932 free 16 KiB pages (59.4 GiB).
Largest recorded resident processes were Zed (980288 KiB), mds (316000 KiB)
and workerd (294480 KiB). No commit-limit measurement was recorded.
Swap was in use and the canary was skipped.

`PROVENANCE: power=AC Power load=4.65 swap=3997.19M canary=skipped powermode=0(auto) ane=ok`

Use the [probe protocol](../.docs/011_dist_prefill_width_probe.md) with
`Ternary-Bonsai-2.5-27B-PQ2_0.gguf`, split 32 of 64 layers, context
40960, wire frames of 512 tokens and the driver's fixed prompt.
All 30 blocks had contiguous coverage and each reported 192 f16-B and
zero f32 zero-copy dispatches. Every width generated token 254.
This checks route engagement and one token of agreement. It cannot
establish logit parity, scratch ownership, session recovery or two-host
speedup. Issue 1344 L1 still needs its own fixed-width memory observation.
