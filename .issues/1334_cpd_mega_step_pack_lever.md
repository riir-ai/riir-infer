# Issue 1334 — packed-weight session cache for the cpd/megabyte step paths (the 1333 lever's remaining arms)
**Status:** T0 DONE — POSITIVE (Bench 1340: both decoders, both runs agree, break-even 0.7–0.8 patches, resident 515 KiB cpd / 378 KiB mega). Isolated-cell evidence only; the full-step measurement is the gate before any pack work. No cache change or timing verdict on the lever itself.
**Claimed:** codex-1334@m3, 1797309753, expires 2026-12-17T04:42:33Z
**Claim renewal (full-step lane):** codex-1334@m3, 1797320910, expires 2026-12-18T07:35:53Z — renewed at T0 close (verdict codex-1330@m3 2026-12-15: RENEW, lane context stays here; codex-514 holds no lease, sprint!514 lane). The original row carried a typo'd epoch (1765791353) that broke the Issue-1270 max-epoch lease resolution — repaired 2026-12-17T12:4xZ (zed-29b3302e@m3, the m3 housekeeping lane) to the renewal commit `11d2223d`'s epoch (2026-12-15T07:48:30Z UTC); holder + expiry byte-identical to the row's own text.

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

DONE — [Bench 1340](../.benchmarks/1340_i1334_t0_step_repack_cells.md) (amo exclusive job `01a278a1-7725-7a21-a945-37744e097692`, attempt chain: 01a27806 load-refused 18.53 pre-spawn → a0ecabae missing `--mirror` declaration → f462fbbb mirror-cwd git bug (fixed `cd riir-infer`) → 40ae5896 preflight-refused on a load spike → this run green, both preflights PASS at load 3.01/3.18). Both runs positive on every row; sign agreement holds.

- [x] Isolate batch-one GEMMs for the default CPD and Mega configs in
  `crates/riir-infer-bytepatch/examples/step_repack.rs`. Use the existing
  `PackedNt16` comparison and require bitwise parity before timing each row.
- [x] On a quiet Apple Silicon runner, run
  `cargo run --release -p riir-infer-bytepatch --example step_repack`.
  Capture preflight provenance and two independent runs. The AArch64
  CPU kernel is the only backend with a separate pack operation.
- [x] Assess CPD and Mega separately. Multiply each row's median plain
  and reused costs by calls per patch, sum within a decoder, and compare
  the difference against the one-time pack/drop cost times additional
  matrices and the sum of additional bytes. Report hot isolated GEMM
  opportunities only. A full-step measurement remains necessary before
  promotion. No production weights or execution paths change in T0.

## Next gate

A **full-step** measurement (end-to-end patch generation with the pack resident,
same bit-identity bar) is the named gate before any `CpdStepPack` /
`DecoderPack`-style session cache work starts — per `.docs/009` and the honest
caveat row in Bench 1340. Nothing is claimed for the lever itself yet.
