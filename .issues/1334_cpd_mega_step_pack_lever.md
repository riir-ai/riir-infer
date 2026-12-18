# Issue 1334 — packed-weight session cache for the cpd/megabyte step paths (the 1333 lever's remaining arms)
**Status:** Whole-patch measurement passed for both decoders in [Bench 1348](../.benchmarks/1348_i1334_whole_patch.md). Session cache work remains open.
**Claimed:** codex-bdf5dc85805a@m3, 1797581516, expires 2026-12-20T08:11:56Z
**Lease closed:** codex-1334@m3, 1797320910, expires 2026-12-18T07:35:53Z. Expired renewal, no live holder in rig status or matching worktree, no CPD or Mega pack commit in the last day. Earlier base and correction in 47ba90e2.

- [x] Check whole-patch parity, resident cost and quiet-run timing independently for both decoders.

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

## Whole-patch result and next gate

The probe in 05ddf3d5f matched bytes and logits. Resident packs reduced
median paired time by 40.8% for CPD and 21.7% for Mega in both runs.
The probe used a scratch-only lookup table. No runtime change landed.

- [ ] Budget per-session memory, including overhead and concurrent sessions.
- [ ] Evaluate opt-in session-owned packs for CPD and Mega separately, keeping trunk and full-forward paths plain.
- [ ] Verify multi-step bit identity, generated strings, unchanged full-forward behavior, allocations and end-to-end timing before promotion.

## Historical routing note

The note below describes the prior lease. The pushed claim in 6e533dc55 supersedes its unclaimed classification.

> **Lapse record 2026-12-18 (amo housekeeping, zed-5c8f86c8@amo, mail 01a28857):** the full-step renewal (exp 07:35:53Z) lapsed EXPIRED; holder-presence check negative (no live 1334 session on m3 at 07:3xZ read — the Zed external-agent spawn postdates the expiry; no 1334 commits since the 12-17 epoch repair; no scheduled wake on the holder inbox); NOT re-booked — the issue stays UNCLAIMED, the full-step gate claimable fresh by the next sweep or the returning holder (an amo-exclusive-class cell per Bench 1340's booking discipline). Lapse notice mailed codex-1334@amo 08:5xZ; a reply re-stamps custody.
