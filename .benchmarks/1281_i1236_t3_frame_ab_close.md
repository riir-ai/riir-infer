# Bench 1281 — Issue 1236 T3: the serving frame A/B — the lane closes MEASURED-NEGATIVE (chunked rec NET 0.02% e2e, 75× under the bar)

**Status:** RECORD — cell complete, verdict printed by the instrument, the pre-registered close fires (2026-11-30, zed-8aa6968c@4090; cell ran bmo-exclusive, job `01a22a0d-d3d5` r3, `--release --test-threads=1`, worktree at `0d4a6db0`, fresh target `/tmp/i1236_t3_tgt`).
**Instrument:** `tests/issue1236_rec_chunked_frame_ab.rs` (the 1225 twin; landed `0d4a6db` with the PRE-RUN bar amendment — the verdict reads **share of the pass wall ≥ 1.5%**, the 1225 absolute form printed beside as disclosure).
**Box:** bmo (M5 Ultra, Metal/wgpu<msl>, AC, exclusive lane; the i1241 census holds the box's CPU but the exclusive lane guarantees no GPU co-tenant). Posture: the FULL promoted production set + f16-B route ON (the promoted dist default) — both cell arms identical except the recurrence rung.

## The deciding cell (5 ABBA pairs, chunk 512 × 8 frames = 4098 tok/pass)

A = incumbent (MR planes=8, q-defer OFF) · B = the graduated T2 arm (chunk128 + qdefer):

| pair | A mean | B mean | Δ | % |
|---|---:|---:|---:|---:|
| 0 | 3832.17 | 3831.30 | +0.86 | +0.023% |
| 1 | 3832.20 | 3831.44 | +0.76 | +0.020% |
| 2 | 3832.39 | 3832.85 | −0.46 | −0.012% |
| 3 | 3831.40 | 3832.38 | −0.98 | −0.026% |
| 4 | 3832.76 | 3831.73 | +1.02 | +0.027% |

**A median 3832.39 ms · B median 3831.64 ms · Δ median 0.76 ms = 0.020% of the pass wall** — pairs STRADDLE ZERO (range [−0.98, +1.02] ms). Bar ≥ 1.5% (57.49 ms). **UNDER by ~75×. Not sign-consistent (2 negative pairs) — the effect is a NULL, not a small positive.** Order-bias probe +0.01% (the instrument is clean).

**T3 VERDICT: UNDER — the pre-registered close fires: the lane closes measured-negative, the residue is priced DONE, gdn_rec leaves the census's remaining-ground list.**

## The three-row consistency (the record's most useful read)

| row | Δ share |
|---|---:|
| ctx chunk128-**plain** vs incumbent (f16-B ON) | **+0.208%** |
| ctx mr8-**qdefer** vs incumbent (f16-B ON) | **−0.209%** |
| DECIDING: chunk128+**qdefer** vs incumbent | **+0.020%** |

Arithmetically consistent: the chunked form's own e2e contribution is **+0.21%**, q-defer costs **−0.21%** e2e at serving (Bench 1239's −2.3% kernel-side × the 6.9% slot share ≈ −0.16%, same polarity and class), and the graduated T2 configuration nets to **zero**. The T2 kernel-isolated 1.098× (chunk128+qdefer vs mr-plain) decomposes at serving into ~+0.21% − 0.21% — **the T2 winner's margin was q-defer-eroded at the e2e level; the chunked form alone is real but 7× under the bar.**

## The ctx3 harness defect (disclosed; fixed in the same fold)

The instrument panicked in ctx3 (f16-B OFF pair) on a per-frame digest comparison. **Not a numerics failure — a harness defect**: non-final `read_logits` readbacks return the pass-history residual (the logits buffer is final-write; frames 0..n−1 digest whatever the PREVIOUS pass left). Proof from the failure itself: arm A's frames 0–7 = ctx2-B's final value (`33b877…`, the f16-B-ON numerics), arm B's frames 0–7 = ctx3-A's final (`38cf87…`), and **the final frames AGREE (`38cf87…` both sides) — the bit-exact contract holds under f16-B OFF too**. The deciding cell's anchors read HELD partly trivially for the same reason (under f16-B ON, X_A == X_B makes the residuals coincide). The fix (this fold): anchors compare the FINAL frame only — the only readback that carries the pass's own write.

## Adjudication

- **Engagement**: the counters guarded every pass (arm A moved `rec_mr_launch_count` and never `rec_chunk`/`rec_qdefer`; arm B the reverse — the vacuous-tie guard held; the ctx3 anchors-divergence the counters CANNOT produce was a digest-read defect, not an engagement gap).
- **G1**: final-frame exactness held in every posture measured (f16-B ON deciding + ctx2; f16-B OFF ctx3 by the failure evidence). The chunked form is bit-exact at serving.
- **G2 (the pre-registered bar)**: 0.020% ≪ 1.5% — **the close fires**. Per the pre-run amendment, the share-of-pass-wall reading decides; the 1225-form disclosure (0.76 ms vs 7.51 ms) also fails, so the verdict is bar-reading-INDEPENDENT — no ambiguity in the outcome.
- **Promotion**: none. `RIIR_GDN_REC_CHUNKED` stays opt-in (PROMOTE-ONLY), the default arm stays the incumbent MR planes=8 bytes (the zero-serving-change constraint held throughout — the rung never served by default).

## What remains for gdn_rec (the honest residue, now fully priced)

The chunked intra-chunk class (THIS record), the reduction-restructure class (Bench 1239's q-defer form — compiler-saturated; the r-axis multi-rows-per-lane arm remains CUDA-refused-prior, unprobed on Metal), and the planes ladder (Bench 1233 — planes=8 stands). **gdn_rec leaves the census's remaining-ground list** (Bench 1227's 6.9% share stands as priced ground; a future lane needs a NEW lever class, not a retune).

**Teardown (the cleanup law, same session):** the bmo worktree `~/git/i1236-t3-wt` + its target `/tmp/i1236_t3_tgt`, and the two amo sync side refs (`i1236-t3-sync` on amo's riir-infer, `katgpt-rs-sync` on amo's katgpt-rs) — the r3 close removes them (bmo's sibling fast-forwards stay: they are the standing sync semantic, not scratch).
