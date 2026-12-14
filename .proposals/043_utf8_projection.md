# Proposal 043 — Project only legal UTF-8 rows in Omni generation

**Status** Proposed experiment · 2026-12-14 · [Issue 1332](../.issues/1332_utf8_projection.md)

## TL;DR

Move the existing generation constraint ahead of the single-stream output projection.
Keep dense scoring as the oracle. A smaller dot-product count is useful only if it
reduces measured cost without changing sampled bytes.

## The problem this solves

In riir-infer-bytepatch, Omni::generate_text calls score_channel for all 256 bytes
and EOS before consulting Transitions::row. In contrast to katgpt-rs Research 710
and Plan 644 (decode demoted in katgpt-rs Benches 1002 and 1003), this change can
remove arithmetic. It leaves the conditional R → G → B order intact.

## The proposed design

At batch one, visit legal classes in index order. Compute their biased scores with
the same ascending hidden-coordinate fold as the single-row gemm_nt path. Keep
negative infinity elsewhere in a fixed 257-element buffer so tie order, top-k and
RNG consumption stay unchanged. Use the distinct stop weights only at boundaries.
Use the existing transition table as the sole validity oracle. Retain dense batches
because the four-row NEON path uses fused operations. Keep training and evaluation dense.

| Input | Rows evaluated by state | Dense | Reduction |
|---|---|---:|---:|
| A | 180 | 257 | 30.0% |
| ก | 180 + 32 + 64 | 771 | 64.2% |
| 日 | 180 + 64 + 64 | 771 | 60.1% |
| 😀 | 180 + 48 + 64 + 64 | 1028 | 65.4% |

## Honest caveats and risks

These counts exclude a subsequent stop decision. They predict no wall time.
Skipping packing may explain a win even without pruning, so time a full-row direct
control too. A compiler or backend that changes reduction order can flip near ties.
A new backend must repeat parity checks. Keep the default unchanged.

## Fusion lineage and references

The runtime split in riir-ai Proposal 067 C4 put the UTF-8 mask and forward pass
together here. Combine src/utf8.rs with src/omni/omni.rs in the bytepatch crate.
[VocabTrim](https://arxiv.org/abs/2506.22694) reduces a draft vocabulary using
frequency. [VocabTailor](https://arxiv.org/abs/2508.15229) explores dynamic selection.
Here legality follows exactly from decoder state. No novelty claim.

## GOAT gate

Require bitwise masked scores, greedy and seeded sampling parity for all eight
states and three channels, and zero illegal picks. Measure interleaved release
medians at h=384, batch one, on the four traces above. Require ≥1.25× versus
dense plus mask on each trace. Report direct dense separately. A miss keeps
the experiment opt-in. No end-to-end speed claim from head timings.

## Phased rollout and scope

1. Ship the guarded single-stream experiment and comparison harness here.
2. Separately evaluate reusable decode_step scratch with allocation counts and
   byte parity. Measure the katgpt-rs chained-head scoring crossover independently
   at batches 1 through 128 by powers of two without reopening the decode verdict.
3. Extend to grammar masks only with exact legal-set fixtures and a real caller.
   Evaluate bounded episodic corrections separately against frozen, n-gram and
   shuffled-memory controls. They change probabilities and require quality tests.
4. Adaptive patch width changes the input contract. Compare entropy-driven and
   fixed patches at matched compute and held-out bits per byte in a training study.
   No checkpoint, adaptive state or training change is included here.
