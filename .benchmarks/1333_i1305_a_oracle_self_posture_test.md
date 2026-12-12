# 1333 — i1305 (A) oracle-self-posture test: the decode path is posture-INVARIANT; the parity bars are posture-robust; the gap is ours

Issue: `.issues/1305_qwen4_35b_a3b_architecture_support.md` (T3). Reviewer verdicts
`e2153b15` r1 + `deb116d0` r2 (claude_code advisor) pre-registered the (A) design
(A1–A6) at commit `66825824` before the booking. Session: zed-da3fa3ef@amo,
2026-12-12, custody endorsement 12:47Z (round-3 insert pattern; RESUME f had
hung — the insert piggybacked the executor's kill at ~40 min slide).

## Captures (4090, E:/qwen4-venv exllamav3 1.7.1+cu128, 32 steps, fixed LCG
ids, logits only; all scp'd to /tmp/qwen4-captures/)

| capture | posture | fingerprint | job |
|---|---|---|---|
| postA | default | `902aeb2316c5c0f8` | `01a26a4a-771a` run 1 |
| postB | `EXL3_GR_MIX_TILED=0` | `902aeb2316c5c0f8` | `01a26a4a-771a` run 2 |
| postC | `EXL3_GR_MIX_FAST=0` | `902aeb2316c5c0f8` | `01a26a7a-8577` |
| oracle32 | default (2026-12-10) | `902aeb2316c5c0f8` | bench 1322 |

## Verdicts per the pre-registered forms

- **(A2) same-posture noise floor: PASS** — postA ≡ oracle32 bit-for-bit
  (cross-day determinism; 32/32 argmax, 256/256 top-8, max|Δ| 0.0).
- **(A3) engage assertion**: postA ≡ postB byte-identical (max|Δ| 0.0) and
  postC ≡ postA byte-identical. The TILED switch is a DECODE NO-OP by
  construction (`self.tiled` gates only the prefill mix `R > FUSED_MAX_R`
  and `can_defer_prefill`; at R=1 the mix always takes fused
  `ext.gr_mix`). The FAST switch genuinely ENGAGES (it disarms
  `can_defer_decode` → applies become immediate `ext.hc_apply` launches
  instead of deferred-folded-into-the-next-site's-mix) but is
  **output-INVARIANT**: the fold preserves the exact per-element FMA
  sequence (`fmaf(ph, y, s)` inline ≡ the separate apply's FMA), so both
  spellings are bit-identical by construction. Strictly the pre-registered
  UNSEEN letter ("bit-identical = the flag never engaged"), but the
  mechanism is engaged-and-invariant, not never-armed — the distinction is
  recorded because it changes the conclusion's shape.
- **(A4) oracle-vs-oracle on the pre-registered bars**: UNFAILABLE across
  the engine's exposed decode-posture surface (3 switches: TILED, FAST,
  and the MMA gate which is R-gated off at R=1). **The bar is
  posture-robust; our 19/32 gap is OUR numerics.** Per the round-2
  pre-registered branch: "(B) the gemv-numerics lane opens with its real
  price tag." Asymmetry disclosure per condition 4: the invariance claim
  is scoped to what the engine EXPOSES for the decode path (the GDN scan
  and the EXL3 gemv expose no env switches); three switches tested, all
  in the mix/apply surface.
- **(A5)**: collapsed — all postures identical, no identifying signal.
- **(A6)**: this record + the issue update, same commit.

## The sharpening falsifier (fp16 width class)

The round-2 falsifier rounded our linear outputs through **bf16** (the
scan-input class). The oracle's LINEAR-OUTPUT class is **fp16** (the gemv
writes fp16 y). The fp16 arm (`RIIR_QWEN4_FP16_ROUND=1`,
`26aa10f1`-lineage code in `src/qwen4_moe/forward.rs`):

| self-perturbation | mean per-step cos | argmax | top-8 |
|---|---|---|---|
| fp16 (the oracle's output width) | 0.9664 | 25/32 | 0.754 |
| bf16 (the scan-input width) | 0.9478 | 23/32 | 0.668 |
| ours-vs-oracle (unrounded) | 0.9041 | 19/32 | 0.5625 |

**Even the gentlest width class fails the bars** (25/32 < 31/32): the
network amplifies ANY per-step width perturbation to bar-failure. Our gap
sits BELOW the pure-fp16-noise floor — the gap is width noise PLUS
accumulation-order differences (the gemv's internal accumulation, the
scan's rsqrtf/warp-reduction, the int8 paths). Matching the bars demands
replicating the vendor's exact accumulation sequences: (B), days-scale,
its own pre-registered plan.

## PROVENANCE

amo, AC power, load ~2-4 (the capture runs are sequential single-process);
4090 runs exclusive-of-other-shared-work per the custody choreography;
all fingerprints from local byte reads (sha256 over the scp'd logits), not
log-line quotes. Comparison binary:
`/tmp/i1305t3-target/release/qwen4_parity compare --vocab 248320`.
