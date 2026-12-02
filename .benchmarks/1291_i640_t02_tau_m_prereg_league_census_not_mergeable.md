# Bench 1291 — i640 T0.2: the τ_m pre-registration + the league census reads (NOT-MERGEABLE on the league hybrid)

**Date:** 2026-12-02 · **Lane:** riir-infer plan 640 (post-hoc KV depth pool) T0.2 · **Session:** zed-035cecd4@amo, epoch 1796179852, claim `7aedb447`
**Instrument:** `kv-depth-census` (feature `kv_depth_census`, landed 2026-12-02 by zed-s283-backup@amo — T0.1), warm binary `/tmp/i640-t01/release/kv-depth-census` at the T0.1 landing tree (docs-only delta since: `b00c10a6`, `7aedb447`).
**Pre-registration:** plan 640's T0.2 block (binding, committed with this record's parent commit): τ_m = 0.5 on the ≥0.9-cosine fraction, recent+middle classes, K and V separately; candidate range = the mid-to-deep half of the FA-pair list; n ≥ 2048 posture with a paired control read; self-copy ≈ 0 required; one-pass lane-opening rule; NOT-MERGEABLE else.

## Reads (both at the registered posture, corpus = the default `chat_probe`, amo)

| cell | model | n | census pass | self-copy drift | pairs | ≥0.9 fractions (K sink/rec/mid · V sink/rec/mid) | payload blake3 |
|---|---|---|---|---|---|---|---|
| control | Qwen3.5-0.8B-Base-Q8_0 (dense) | 2048 | 114.4 s | **2.220e-16 SOUND** | 5 (interval 4) | **0.0000 × 6 classes × 5 pairs** (means ±0.10) | `4f29ffcb42f9b82b…` (`/tmp/i640-t02-control-n2048.json`) |
| league hybrid | Ternary-Bonsai-2.5-27B-PQ2_0 (ternary/folded) | 2048 | 205.1 s | **2.220e-16 SOUND** | 15 (interval 4) | **0.0000 × 6 classes × 15 pairs** (means ±0.09) | `48995fab2ad0d0d0…` (`/tmp/i640-t02-bonsai-n2048.json`) |

Load disclosure (structural cells — no timing rows; counts deterministic, load-invariant): amo 1-min 3.26–9.4 under sibling lanes (box-slot clippy gate, rig sync, s111/292/wp3 sessions) through both reads. T0.1's prior reads (n=512, same instrument, landed 2026-12-02) showed the same shape: pair cosines ≈ 0, ≥0.9 fractions 0.0000 — the 2048 posture was pre-registered as the informative-window test and did NOT change the signal.

## Verdict

**`NOT-MERGEABLE` at the registered posture — the lane refuses at T0.2 on the league hybrid checkpoint.**

- Candidate range = pairs 8..15 of 15 (`39->43` through `59->63`): **zero pairs pass τ_m = 0.5 on either side** — every ≥0.9 fraction is 0.0000; the pre-registered falsifier (a) fired.
- The K/V separation rule never engaged (nothing passed one side, let alone both).
- The qwen3.8-27B dense arm (the true-adjacency corroboration checkpoint) is **staged, not fired** — no local copy; acquisition rides the next 4090 window. Per the registered rule 6 the one-pass rule already refuses the lane on the hybrid alone; the dense arm's cell, when it eventually runs, completes the record's census table but cannot open a refused lane. **The arm is PARKED, not owed by an open lane** (the lane refuses regardless; running it would be record-keeping, not gating).
- The control's paired n=2048 read stayed at the 0.0000 noise floor (falsifier (c) never fired — the posture is valid).

## Reading (what this decides)

The folded ternary Bonsai does **not** carry adjacent-FA-slot KV similarity at raw-cached-row cosine — no position class, no pair, both sides. Combined with the dense control's identical zero, the post-hoc merge premise (WhiteMatter/MiniCache: adjacent-layer KV angular similarity makes 2→1 channel merging lossless-ish) has **no purchase on this model family at the census posture**. MiniCache's founding observation (adjacent-layer KV states highly similar in angular space) does not transfer to the qwen35 hybrid family checkpoints we serve. Any future re-open needs the premise re-established FIRST (e.g. post-norm / post-Procrustes similarity rather than raw-row cosine — rung 1's transforms exist precisely to construct it — or a checkpoint family that measures similar at capture) — never a τ_m retune (the Issue-1208-class law: re-open = a CLASS change in the premise, never a threshold nudge).

**Re-open triggers (pre-registered here):** (1) a capture-space change with evidence that the raw-row zero is an artifact of the capture posture (post-norm reads, PCA-aligned reads) — a NEW pre-registration, never this one's τ_m; (2) a checkpoint family that measures non-zero at the registered posture (any new league model re-runs the two reads first).

## Artifacts

- Control payload: `/tmp/i640-t02-control-n2048.json` (blake3 `4f29ffcb42f9b82b…`) — /tmp-class, regenerable byte-identically from the pinned instrument + corpus + window (the T0.1 determinism receipt carries the class; the league ternary payload reproduced byte-identical ×2 at T0.1).
- League payload: `/tmp/i640-t02-bonsai-n2048.json` (blake3 `48995fab2ad0d0d0…`).
- Full per-pair tables: this file + the plan 640 T0.2 block carry the printed rows (the instrument prints the complete table; the payloads carry the canonical histogram form).

## Lane consequence

- Plan 640: T0.2 flips DONE (decided negative); Phase 1/2/3 (T1.x/T2.x/T3.x + the GPU arm) are **UNREACHABLE** — their gating census never passes. T0.3 (the sink cross-ref) is likewise unreachable-by-premise (no selected pairs to cross-reference).
- The `kv_depth_census` instrument stays (report-only, zero serving cost) as the family's standing mergeability probe — any future checkpoint runs the two reads before any pool work, per the re-open triggers.
- No consumer code was touched; nothing to demote (the `kv_depth_pool` feature never existed).
