# Issue 1330 — Byte-patch engine extraction, RUNTIME half (riir-ai Proposal 067 Part C C4)

**Status:** IN PROGRESS — verify follow-ups for closure.
**Claimed:** codex-1330@m3, 1797316561, expires 2026-12-17T06:36:01Z

Original status — RUNTIME HALF LANDED 2026-12-14 (the landing record lives at the end of this
file; the issue stays OPEN carrying the named future lanes: trainer half, C5 consumers, true-KV
arm, CPD head).
**Lease closed:** zed-99b0b705@amo, 1797300171, was expires 2026-12-17T02:30Z — the claimed scope (the true-KV lane, BOTH surfaces) LANDED same session: omni half `c0dae92d` (Bench 1337) + pixel-LM unit `453fa778` (Bench 1338); the 1329 row-3 stem finding routed `177b6d058`. The named next lever (the pack_nt16 weight-repack cache) is an UNCLAIMED work order — its own lane, never a lease re-open.
**Lease scope:** the named future lane "a TRUE KV cache beyond the ports' incremental arm" — the omni decoder generation loop first (`generate_impl`'s per-pixel full `decode()` re-forward → incremental K/V step over the trunk), the Rgb-LM `draw_pixel` surface as the follow-up unit in the same lane; parity bar = the committed omni goldens replay UNCHANGED.
**Lease closed:** zed-i1330@amo, epoch 1797201740, was expires 2026-12-15T22:30:00+00:00 —
the runtime-half unit discharged at the landing (`11ed3a3d`); the future lanes above are
unclaimed work orders for their own lanes' claims.
The trainer half was the sibling work order [riir-train Issue 742] — LANDED + CLOSED 2026-12-14
(landing `4f1445cd5`: backward, optimizers, checkpoints, the resident-buffer MPS Metal arm, all 7 gate
layers green; lease folded; the issue file removed by the teardown `eb61bf6e1` per the noise-reduction
rule — the life record lives in riir-train HISTORY under Issue 742, incl. the runtime-codec follow-up
`adb7cf6f5`/`d4587cbaa`: the pixel-checkpoint header (kind/v/stem) round-trips both sides). It consumed
this crate's shared forward kernels; this crate never deps the trainer (PD8: consumers dep riir-infer ONLY).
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

LANDED 2026-12-14 (zed-i1330@amo): every scope row + every gate below is GREEN — the record
lives at the end of this file. Unchecked items are the named FUTURE lanes, not gaps.

- [x] **New leaf crate** `crates/riir-infer-bytepatch` (workspace member; the own-crate pattern:
      CPU-only consumers never resolve any GPU dep tree). **ZERO deps beyond std** — the ports
      are zero-dep by design and the runtime keeps that law; the wasm32 check runs clean on the
      scalar paths (the NEON arms are `cfg(target_arch = "aarch64")`, exactly the ports'
      posture). `cargo tree` shows only the crate itself; the fence test pins the manifest.
- [x] **Forward**: the byte-patch transformer forward (the ports' fixed 3-byte-patch input path,
      the trunk, the output head). This crate hosts the SHARED numeric kernel core (GEMM/GEMV
      arms, layernorm, GELU, masked softmax, rope-class ops) — the trainer half LANDED (riir-train
      742, `4f1445cd5`)
      consumes these; nothing numeric is duplicated across the two halves. Port-fidelity note:
      the two frozen ports carry DIFFERENT softmax reductions (pixel-rs: scalar under 16 rows
      + scalar std-exp remainders; omni: always vectorized, ragged tail through the vector
      exp) — the runtime carries BOTH spellings and each surface calls its port's
      (`kernels::softmax_row` / `kernels::softmax_row_omni`); `trunk::stack_forward` takes the
      spelling as a parameter so one trunk serves both bit-faithfully.
- [x] **Pixel chain-rule head + the PixelOmni decoder** (both frozen-port heads; the CPD head is
      the later C7 addition, never bundled now).
- [x] **KV decode**: the decode-side KV path — the ports' own KvCache incremental arm
      (`eval::{KvCache, decode_step, greedy_incremental}` — "same math as the last row of a
      full forward at t = pos + 1") + the growing-context re-forward reference
      (`forward_eval` per step, `PIXEL_EVAL=full`; `Omni::decode` last_only). A true-cache arm
      BEYOND the ports' is a future parity-gated optimization, never a silent swap.
- [x] **UTF-8 mask + constrained decode**: the 256-symbol vocabulary mask — every decode step
      emits only continuations that keep the byte stream valid UTF-8 (the ports' mask ported +
      its test battery: surrogate/overlong/out-of-range refusals, valid-sequence acceptance,
      incomplete-tail drop; Thai/emoji verified in the slot-copy battery too).
- [x] **Slot-copy check**: the C.4 cell-2 gate surface (100% slot copy) as a runnable check the
      consumer harness drives — `slot_check::{check_slot_copy, find_verbatim, SlotSpan,
      SlotFault}` with typed faults (bounds/index/not-verbatim/overlap); the consumer
      (questgram realizer) calls it, counts faults, and falls back to the template.
- [x] **Artifact intake contract**: load a BLAKE3-pinned checkpoint artifact (the trainer's
      minting; riir-train 742 LANDED it — digest + exact-size verified BEFORE use, typed refusal on
      mismatch (`artifact::ArtifactError`), byte-identical demote when the artifact is absent
      (the env-switch law's unarmed shape; PD8 — the env seam is the consumer's wiring).
      BLAKE3 itself is an IN-CRATE portable implementation (`blake3.rs`, the spec's portable
      reference shape) because the zero-dep law forbids the crate — verified against the
      official blake3 crate on 2500 differential vectors + `b3sum` CLI vectors (single/multi
      block, chunk, tree, piecewise updates, XOF render).

## Gates

- [x] **Forward parity**: logits/bpb bit-identical to the frozen ports' reference paths —
      COMMITTED GOLDENS (`tests/fixtures/golden_pixel.bin`, `golden_omni.bin`) recorded from
      the ports at their pins on amo (seeds 0x5EED5EED corpus/BPE + 7 weights, THREADS=2,
      PIXEL_GEMM/PIXEL_STEM unset), replayed bit-exactly (`to_bits` equality, never a
      tolerance) by `tests/parity_goldens.rs`: Byte (v=256, 150644 params — the port's own
      structural gate holds) + BPE + RGB logits, step-0 bpb per spec, the 6-step greedy
      decode, the omni channel scores + greedy generation strings + checkpoint bookends.
      The RGB chaotic-head caveat stands as the issue wrote it — the recorded fixture pins
      THIS box's port run.
- [x] **UTF-8 mask**: the mask battery green (every accepted continuation keeps valid UTF-8;
      invalid continuations refused, never truncated).
- [x] **Determinism**: two runs byte-identical on the seeded decode path.
- [x] **Zero-dep fence**: `cargo tree` shows only std (the fence-gated zero-dep law this repo
      already enforces for its own leaf crates; any future dep needs a BOUNDARY row in the same
      commit) + `tests/zero_dep_fence.rs` pins the manifest.
- [x] **Clippy + fmt** clean (`-D warnings --all-targets`; release build clean); no
      `#![cfg]`-gated test targets (every test target is ungated — the green-zero rule has
      nothing to pin).

## BOUNDARY.md rows (this commit)

- Owns: the byte-patch runtime crate paragraph (this issue is the record).
- Consumed by: the riir-ai game consumers (cell 1 vibe intent fallback first, Proposal 067 C5)
  and the riir-train trainer half (forward-kernel consumption) — both ONE-WAY, this repo never
  deps either.

## Route

Unclaimed. Heavy-lane pickup: this crate FIRST (the trainer's dep row activates on it), then the
C5 cell-1 chain (miss corpus → intent fallback → gates) files in the consumer repo. First real
model artifact = cell 1's 150k–1M classifier — riir-train 742's minting LANDED (`4f1445cd5`).

## Landing record — 2026-12-14 (zed-i1330@amo)

The runtime half LANDED on develop (this issue stays OPEN carrying the named future lanes; the
runtime surface itself is COMPLETE and gate-green):

- **Crate** (37 lib tests + 7 parity-goldens tests + 2 fence tests, all green; clippy `-D
  warnings --all-targets` clean; release + wasm32 builds clean): the shared numeric core
  (`gemm`/`kernels` — the ports' NEON tiles + vector exp/erf, training-only grads dropped),
  the shared trunk (`trunk::stack_forward` — one causal block stack, the softmax spelling a
  per-surface parameter), the pixel surface (`pixel::forward` + `layout` with the stem arm +
  `eval` — forward_eval, KvCache/decode_step/greedy_incremental, build_targets, nats_only,
  evaluate/bpb), the Omni surface (`omni` — config/layout/init, encode_source, cross-attention
  decode, generate_text with the UTF-8 transition mask, processor + media ports, the POMNI1
  checkpoint codec), `encoding`/`utf8` verbatim, the NEW surfaces (`slot_check`, `artifact` +
  `blake3`).
- **Gates** (all green, details in the checklist above): forward parity via committed goldens
  replayed bit-exactly; UTF-8 battery; determinism; zero-dep fence (manifest test + cargo
  tree); clippy/fmt. Fixture regeneration recipe: `tests/parity_goldens.rs` module docs.
- **Finds carried on the way**: the BLAKE3 block_len semantics (state[14] is the block BYTE
  length, never a block count — caught by the empty-vector-passes/everything-else-fails
  signature); the two ports' softmax reductions genuinely differ (the per-surface spelling
  parameter); the decode_step f1-GEMM reads n2 (teacher-forced pass divergence at step 7 of
  the greedy decode caught it — the fixture IS the oracle).
- **Remaining (named, not owed by this issue's gates)**:
  - trainer half → riir-train 742 — LANDED + CLOSED 12-14 (`4f1445cd5`; file removed at teardown, HISTORY carries the record).
  - C5 consumer chain (miss corpus → intent fallback → gates) → the riir-ai lane, after a
    real classifier artifact exists (742's minting — LANDED).
  - a TRUE KV cache beyond the ports' incremental arm — **LANDED 2026-12-15, BOTH surfaces**
    (zed-99b0b705@amo, [Bench 1337](.benchmarks/1337_i1330_omni_true_kv_decode_lane.md) omni +
    [Bench 1338](.benchmarks/1338_i1330_pixel_lm_true_kv_decode_lane.md) pixel LM):
    - **omni half**: `generate_impl`'s per-pixel full `decode()` re-forward (O(T³) cumulative,
      block caches discarded) → the incremental K/V step — `eval::decode_step_spelled` (ln_eps
      + final_eps + softmax params; `decode_step` the pixel wrapper, signature intact) at the
      omni spelling + `Omni::decode_step_row` (embed → step → cross-attn tq=1, unchanged).
      Measured: 1.79× e2e @ 32 px, 2.42× @ 64 px.
    - **pixel-LM unit**: `draw_pixel`'s per-draw full `encode_pixels` re-forward →
      `PixelModel::draw_hidden_kv` (pub parity seam; seed = one full forward with blocks KEPT,
      then one position per draw at this surface's own spellings — `softmax_row_omni`, 1e-5
      LNs) + the entry-point loops rewired (signatures intact; the incumbent draw deleted,
      its loop shape preserved in the parity test + the A/B example). Window law: incremental
      within `max_pos`, the incumbent's own full encode at every slide (byte-identical
      fallback, never slower). Measured (h384/L4/mp64): 2.34× e2e @ 48 px in-window, 1.74×
      @ 90 px past-window.
    - Parity (both surfaces): hidden deltas ≤ 1e-4 (measured ~5e-7; slide fallback exact),
      greedy byte identity incl. the COMMITTED omni golden UNCHANGED, sampled streams
      identical or near-tie-only (per-pick gap census), 69/69 tests, clippy -D ×2 postures,
      wasm32 clean, rustfmt.
    - FINDING routed: `Layout::encode_pixels` (the pixel-LM GENERATION encode) has NO stem
      arm — a stem-carrying artifact generates stem-less (pixel.rs::forward HAS the stem;
      Bench 1317's dw4 generation quality question rides it). Routed to riir-ai Issue 1329
      row 3's owner lane; the true-KV arm matches the incumbent generation behavior exactly,
      so parity holds.
    - Named next lever: the per-call `pack_nt16` weight repack (~5 ms/step omni, ~1.5
      ms/draw pixel — both arms pay it) — a packed-weight cache, its own lane.
  - CPD head (Proposal 067 C7) — never bundled now, per this issue's own scope.
