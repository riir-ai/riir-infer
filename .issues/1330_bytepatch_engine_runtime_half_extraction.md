# Issue 1330 — Byte-patch engine extraction, RUNTIME half (riir-ai Proposal 067 Part C C4)

**Status:** OPEN — claimed; runtime-half implementation in flight.
**Claimed:** zed-i1330@amo, 1797201740, expires 2026-12-15T22:30:00+00:00
The trainer half is the sibling issue [riir-train Issue 742](../riir-train/.issues/742_bytepatch_engine_trainer_half_extraction.md)
(backward, optimizers, checkpoints, resident-buffer Metal arm) — IT consumes this crate's shared
forward kernels; this crate never deps the trainer (PD8: consumers dep riir-infer ONLY).
Source record: riir-ai [Issue 1329](../riir-ai/.issues/1329_byte_patch_engine_optimization_lanes.md)
+ [Proposal 067](../riir-ai/.proposals/067_companion_mind_role_census_byte_patch_engine.md) §C.2/PD8.
Both public ports are FROZEN (C2 landed 2026-12-13): pixel-rs @ `6a8ae41`
(banner `6d4ed8c`), pixel-omni-rs @ `842a650` (banner `9c5a786`) — extraction reads them, never
edits them.

## Why this repo (boundary verdict)

PD8's home table: runtime (forward, KV decode, UTF-8 mask, constrained decode, slot-copy check)
→ **riir-infer** (inference-substrate BOUNDARY row). Domain test fit: model-based inference
substrate BELOW the engine — a byte-patch LM forward + constrained decoding is exactly the
weights/forward/loader class this repo owns. NOT training (the trainer half routes to
riir-train), NOT game vocabulary (the CommandVerb/slot mapping lives in the riir-ai game
consumers behind features), NO cognition.

## Scope (extract from the frozen ports, hand-rolled technique port — never a dep, never copied
code with license headers stripped)

- [ ] **New leaf crate** `crates/riir-infer-bytepatch` (workspace member; the own-crate pattern:
      CPU-only consumers never resolve any GPU dep tree). **ZERO deps beyond std** — the ports
      are zero-dep by design and the runtime keeps that law (wasm32-class portability stays
      open, unmeasured; Proposal 067 §C.3).
- [ ] **Forward**: the byte-patch transformer forward (the ports' fixed 3-byte-patch input path,
      the trunk, the output head). This crate hosts the SHARED numeric kernel core (GEMM/GEMV
      arms, layernorm, GELU, masked softmax, rope-class ops) — the trainer (riir-train 742)
      consumes these; nothing numeric is duplicated across the two halves.
- [ ] **Pixel chain-rule head + the PixelOmni decoder** (both frozen-port heads; the CPD head is
      the later C7 addition, never bundled now).
- [ ] **KV decode**: the decode-side KV path (grow/incremental forward — the ports'
      growing-context re-forward is the reference; a true KV cache is an optimization arm gated
      on parity vs the re-forward path, never a silent swap).
- [ ] **UTF-8 mask + constrained decode**: the 256-symbol vocabulary mask — every decode step
      emits only continuations that keep the byte stream valid UTF-8 (the ports' mask ported +
      its test battery: Thai/Japanese/emoji/typo paths).
- [ ] **Slot-copy check**: the C.4 cell-2 gate surface (100% slot copy) as a runnable check the
      consumer harness drives — the check lives here, the consumer (questgram realizer) calls it.
- [ ] **Artifact intake contract**: load a BLAKE3-pinned checkpoint artifact (the trainer's
      minting, riir-train 742) — digest + exact-size verified BEFORE use, typed refusal on
      mismatch, byte-identical demote when the artifact is absent (the env-switch law's unarmed
      shape; PD8).

## Gates

- [ ] **Forward parity**: logits/bpb bit-identical to the frozen ports' reference paths
      (pixel-rs `6a8ae41` Byte/BPE — the cross-box bit-identity record, Bench 1314/1315, is the
      context; the bar is bit-identity on one box at fixed seed/weights). RGB inside the
      disclosed band (chaotic conditional head — never bit-claimed).
- [ ] **UTF-8 mask**: the mask battery green (every accepted continuation keeps valid UTF-8;
      invalid continuations refused, never truncated).
- [ ] **Determinism**: two runs byte-identical on the seeded decode path.
- [ ] **Zero-dep fence**: `cargo tree` shows only std (the fence-gated zero-dep law this repo
      already enforces for its own leaf crates; any future dep needs a BOUNDARY row in the same
      commit).
- [ ] **Clippy + fmt** clean; `required-features`/count floors for any new `#![cfg]`-gated test
      target in the SAME commit (the green-zero rule).

## BOUNDARY.md rows (this commit)

- Owns: the byte-patch runtime crate paragraph (this issue is the record).
- Consumed by: the riir-ai game consumers (cell 1 vibe intent fallback first, Proposal 067 C5)
  and the riir-train trainer half (forward-kernel consumption) — both ONE-WAY, this repo never
  deps either.

## Route

Unclaimed. Heavy-lane pickup: this crate FIRST (the trainer's dep row activates on it), then the
C5 cell-1 chain (miss corpus → intent fallback → gates) files in the consumer repo. First real
model artifact = cell 1's 150k–1M classifier, minted by riir-train 742 into the artifact lane.
