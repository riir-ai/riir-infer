# Bench 1345 — i1324 T1a: the shift-census instrument's first real read (qwen3.5-0.8B dense, m3 CPU)

**Lane:** riir-infer `.issues/1324_async_decode_lane.md` T1a (the per-layer one-token-shift conversion census; arXiv:2612.13771 distill).
**Session:** zed-61d8deb2@m3, 2026-12-17. Instrument commit: this record's sibling commit on riir-infer develop.

## What ran

The opt-in `shift_census` instrument (implies `sink_audit` + `golden_nll`):
`forward_attention_layer_shifted` — the sanctioned near-copy of
`forward_attention_layer` (steps 1–5 + gate multiply verbatim; the register
swap between gate multiply and o_proj consumes the PREVIOUS step's post-gate
output, position 0 / register-empty consumes its own) — driven through the
decode body's cfg'd dispatch (ONE incumbent call site kept; unarmed = None =
the incumbent, byte-identical). One frozen read per suite: the SHIFTC1
artifact IS the read.

Command:

```
/tmp/i1324-t1a/release/shift-census \
  --gguf /Users/kat/git/riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf \
  --corpus /Users/kat/riir-bench/i1117_128k_metal/corpus_128k.txt \
  --out /tmp/i1324-t1a/shiftc1_qwen35_08b.bin \
  --window 384 --needles-per-family 12
```

## Box state (bench_preflight PROVENANCE, m3)

`PROVENANCE: power=AC Power load=4.11 swap=516.19M canary=skipped powermode=2(high) ane=ok`
(preflight PASSED; load 4.11/16 at capture, quiet-box posture; the run is a
CPU census wall, not a latency claim — the wall is quoted for repro planning
only.)

## Result

Base posture (unshifted): corpus pooled NLL **3.965112** (384-token
teacher-forced window, 383 scored positions), needle exact **1.0000**
(24/24 instances — 12 tight + 12 deep; answer-token argmax exact at every
scored position), needle pooled NLL 0.267206.

Per-layer one-token-shift rows (ΔNLL = shift − base, corpus; needle-NLL =
Δ pooled answer-token NLL; exact-drop = base − shift instance-exact):

| layer | ΔNLL | needle-NLL Δ | exact | exact-drop | verdict |
|---|---|---|---|---|---|
| 3  | +0.107622 | +0.073155 | 1.0000 | 0.0000 | Pass |
| 7  | +0.048159 | −0.018658 | 1.0000 | 0.0000 | Pass |
| 11 | +0.053365 | +0.049192 | 1.0000 | 0.0000 | Pass |
| 15 | +0.060986 | +0.168956 | 1.0000 | 0.0000 | Pass |
| 19 | +0.126463 | +0.799092 | 0.0417 | **0.9583** | **RefusedCatastrophic** |
| 23 | +0.151987 | −0.059375 | 1.0000 | 0.0000 | Pass |

(The run's own stdout is the authority; the values above are transcribed
from it verbatim.)

**Layer 19 is the catastrophic layer** — the paper's layer-35 class
(long-context 84.2→44.8): needle exact 1.0000 → 0.0417 (−95.8pp, far past
the 15pp `CATASTROPHIC_DROP` tripwire) with ΔNLL +0.126 and needle-NLL
+0.799. The tripwire FIRES exactly as designed. Layers 3/7/11/15/23 pass
with small ΔNLL damage (+0.048…+0.152) and zero needle-exact loss at this
window.

## Canary floors — ALL TRUE on the real model

1. **determinism_x2** — the capture repeat's records + step-logits blake3
   digest byte-identical to the first capture run.
2. **score_pass** — attention re-scored from the captured post-RoPE Q rows
   (`SinkAuditQCapture`, consumed not forked) against the run's own K/V cache
   through the incumbent kernel reproduces the recorded pre-gate `fresh`
   bit-exactly, every armed layer, every step.
3. **fresh_bit_identity** — the shift-invariance law held: every armed
   layer's fresh rows bit-identical capture-vs-shift.
4. **consumed_is_previous** — `shift.consumed[t] == capture.consumed[t−1]`
   (register law; position 0 consumes own), one shared helper home.
5. **disarm_inert** — armed-unshifted ≡ unarmed (bit-identical step-logit
   digests + NLL bits); the dispatch falls through to ONE incumbent call site.
6. DeltaNet-arm refuses typed (recurrent-state shift is a different
   mechanism — never this lane).

## Fixture battery

9 gates all PASS (`--self-test`, no checkpoint): determinism ×2,
fresh_shift_invariance, consumed_is_previous (the shared helper),
score_pass_recompute, disarm_inert, deltanet_arm_refuses,
shift_moves_logits, nll_axis_live, **run_census_end_to_end** (the census
driver's own hermetic coverage). The battery caught one real driver bug
pre-real-cell-class: `run_census`'s leg-2 check derived the row stride as
`fresh.len()/consumed.len()` (= 1 — both buffers are the same size) instead
of `n_head·head_dim`, comparing flat element indices; the first smoke run
refused on `consumed=false` exactly as designed and the fix landed at the
ONE helper home (`consumed_matches_shifted_of`) consumed by both the driver
and the fixture — the fixture/driver split that hid the class is closed by
the new `run_census_end_to_end` gate.

## Provenance pins

- model: `Qwen3.5-0.8B-Base-Q8_0.gguf` sha256
  `fb22c7a8b76fc8ca6f5b219c88e999031c443f70a5335b5aa1d611ad59b455d1`
- corpus: `/Users/kat/riir-bench/i1117_128k_metal/corpus_128k.txt` (the i1117
  metal lane's corpus, 813,129 B) sha256
  `4c6a342b7e3002a602d8a6950807e12167d3a898e4a521e2b77c041b287f0289`
- artifact: `~/riir-bench/i1324_t1a/shiftc1_qwen35_08b.bin` (durable home; the
  run wrote `/tmp/i1324-t1a/shiftc1_qwen35_08b.bin` first) sha256
  `e6ad3144f2abc229ceb8c95e7a546455f96dd6f5d4189f426a8e1104d7ea7208`
  (SHIFTC1 payload digest `59e6c00a1fa09014…`, 947 B, round-trip verified)
- census wall 653.9 s (release, 9 posture passes: base + repeat + 6 shift +
  1 unarmed)
- needle builder: seeded LCG seed 0x1324, digest-pinned in the artifact

## Reading + what stays open

- The needle exact floor at 1.0000 base means the tight/deep retrieval is
  EASY for the base model at this window — the census's discriminating axis
  here is the catastrophic tripwire (which fired on layer 19); the ΔNLL
  column carries the fine damage. Longer contexts / harder retrieval are the
  stress axes for the eligibility table — the Bonsai-2.5-27B census (bmo,
  the 16 FA layers) is the named next unit and needs the ternary-body shift
  seam (the follow-up slice, never this dense seam).
- The per-layer eligibility table becomes committed DATA when the Bonsai
  census lands; this record + the artifact are the instrument's proof cell.
- Ternary-body disclosure: the `shift_census` seam instruments the DENSE
  decode body only (`forward_qwen_deltanet_body`); the ternary decode body
  (`forward_qwen_deltanet_ternary*`) is untouched — the Bonsai census's
  seam is its own slice.
