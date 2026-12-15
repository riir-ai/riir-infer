# Issue 1334 — packed-weight session cache for the cpd/megabyte step paths (the 1333 lever's remaining arms)
**Status:** IN PROGRESS — T0 probe a4581460 queued on amo. No cache change or timing verdict.
**Claimed:** codex-1334@m3, 1797309753, expires 2026-12-17T04:42:33Z

Filed 2026-12-15 (zed-05dd6a40@amo) at the
delegated verdict's note on the i1333 landing (Bench 1339 / commit `08f3836c`):
"there is no filed issue for the cpd/megabyte follow-on. File one so it is a tracked
item and not just prose in the bench record."

## The lever (unchanged from 1333)

`gemm_nt` re-packs per call; the step paths in `cpd.rs` (`block_step`, `advance`,
`step_generate`, `gb_decide`) and `megabyte.rs` (`forward_cached`'s step GEMMs) pay
the same per-call `pack_nt16` tax per decode step. Issue 1333 covered the two named
bytepatch decode arms (omni true-KV + pixel draw) with `DecoderPack` /
`gemm_nt_packed`; the mechanism generalizes directly.

## Scope

- `cpd.rs`: the step-path GEMM set (qkv/proj/f1/f2 per block + the head tables) —
  a `CpdStepPack` beside the session state, same bit-identity-by-construction bar.
- `megabyte.rs`: the `forward_cached` decode-shaped GEMMs (proj + byte-emb logits)
  where m is step-sized.
- Trunk/full-pass shapes (`block_forward`, the t-row amortized paths) stay plain —
  the 1333 rule.
- Same gates: bit-identity per step (`to_bits`), armed-vs-plain strings, G3
  full-forward unmoved, G4 census; the cells re-run the cpd/mega bench posture
  verbatim pre/post.

## Measurement note

These arms' walls are NOT measured yet (no bench names them as the dominant term —
1333's filing came from the omni/pixel benches' engine notes). T0 before any pack
work: a per-call wall breakdown confirming the repack share is worth the session
resident cost. If the share is small, close as measured-not-worth (the honest
negative).

## T0 measurement

Exclusive amo job `01a27806-91c7-7a73-9021-51c7d9b47adc` reports to codex-514@m3. Retrieve run.log, 1.csv and 2.csv in the job’s `~/i1334-t0.*` directory. Use the [per-decoder calculation](../.docs/009_step_repack_measurement.md) and verify both preflight records first.

- [x] Isolate batch-one GEMMs for the default CPD and Mega configs in
  `crates/riir-infer-bytepatch/examples/step_repack.rs`. Use the existing
  `PackedNt16` comparison and require bitwise parity before timing each row.
- [ ] On a quiet Apple Silicon runner, run
  `cargo run --release -p riir-infer-bytepatch --example step_repack`.
  Capture preflight provenance and two independent runs. The AArch64
  CPU kernel is the only backend with a separate pack operation.
- [ ] Assess CPD and Mega separately. Multiply each row's median plain
  and reused costs by calls per patch, sum within a decoder, and compare
  the difference against the one-time pack/drop cost times additional
  matrices and the sum of additional bytes. Report hot isolated GEMM
  opportunities only. A full-step measurement remains necessary before
  promotion. No production weights or execution paths change in T0.
