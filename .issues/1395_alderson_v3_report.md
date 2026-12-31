# Issue 1395 — Alderson v3 re-port: parity with today's published model (the 1368 v1 port refuses it)

**Status:** IN PROGRESS — owner go to build 2026-12-31. Not blocked on anything technical.
**Claimed:** katgpt-rs-fb-56d8@m3, 1798710540, expires 2027-01-02T08:49:00Z
Date: 2026-12-31
Predecessor: Issue 1368 (v1 port, CLOSED, `3c63edb7`) · `.research/072_alderson_v1_port_premise.md` · `.benchmarks/1370_i1368_t4_g2_samebox_ab.md`
Upstream: https://huggingface.co/divergentlabs/alderson (Apache-2.0) · target pin `131183b4703f5b39b4af7fc8013c91186cda61fd` (v3.0.0, 2026-12-29)

## Problem

`alderson_port` is correct for the v1 snapshot (HF `e33531f5`) and refuses the bundle upstream publishes now:
`manifest schema_version != alderson.v1`. The refusal is right. v3 is a different encoder, so relaxing the
schema check would NOT produce a working port.

v1 re-verified on real weights 2026-12-31 (amo, `2e1edc68`): G1 PASS — encoder emb 2.122e-5 / base 9.656e-6
(bar 1e-3), worst state output 3.338e-6 (`entity_logit`, bar 1e-4), tier identity 1.000000.

## Measured delta (safetensors headers + manifests, read at the pin; no weights downloaded)

| | v1 `e33531f5` | v2 `e61213d3` | v3 `131183b4` |
|---|---|---|---|
| manifest schema / version | `alderson.v1` | `alderson.v2` / 2.0.0 | `alderson.v2` / 3.0.0 |
| tensors / elements | 106 / 17,435,298 | 106 / 17,435,298 | 93 / 15,775,250 |
| tensor names + shapes | — | identical to v1 | encoder replaced |
| fixed buckets | 3 | 32,48,64,80,96,128,192,256 | same 8 |
| `encoder.onnx` sha256 | `f99a313d` | `33977ee0` | `fc412f90` |
| `state_step.onnx` sha256 | `2d261631` | `d0b5d60b` | `a51aaee6` |
| `tokenizer.json` sha256 | `6c8aaa9a` | same | same |

Schema `alderson.v2` covers BOTH v2 and v3, so **the schema string cannot select the architecture**: dispatch
on `version` or on the tensor set, and refuse anything unrecognised.

v3 encoder, from tensor names (the semantics below are INFERRED; the graph is the authority):

- 4 blocks (`encoder.l0_*` + `encoder.upper.0..2`), down from 7; `l0` has its own naming and no `attn_norm`.
- New: `layer_fuse_weights [3]`, `max_mix [1,1,256]`, `span_score_a` / `span_score_h`, `head_delta` MLP (256→64→1).
- State step: the only name change in `core.*` is `log_tau_base [4]` → `onnx::Add_578 [1,4]`. That suggests a
  folded constant (values not compared); the graph sha changed, so it still needs its own parity run.

New manifest fields: `inline_neural_block_threshold`, `inline_neural_solo_threshold`, `stage1_prefilter`,
`prefilter_safe_threshold`, `prefilter_concordance_threshold`, `default_encoder`, `int8_encoder`.

## Tasks

- [ ] T0 Premise: read the v3 `encoder.onnx` + `state_step.onnx` graphs and write the recipe down before coding.
      1368's guesses from names were wrong several times (Research 072).
- [ ] T1 Loader: version-dispatched config, variable bucket count, new fields. v1 stays loadable. An unknown
      version, an unexpected tensor set, or a sha mismatch refuses before any weight is read.
- [ ] T2 v3 encoder forward, reusing the v1 block kernels where the graph matches.
- [ ] T3 v3 state step: re-verify; reuse the v1 code if the graph is equivalent.
- [ ] T4 G1: new committed ORT fixture from the pinned v3 bundle, all 8 buckets + batched cases. v1's fixture stays.
- [ ] T5 G2: same-box interleaved A/B vs ORT-CPU on a quiet rig, box state recorded.
- [ ] T6 `alderson-cell`: implement `--self-test`. It is documented in the header and usage string but has no
      handler; `self_test()` sits behind `--trace`, which leaves the real `--trace` branch below it unreachable.
- [-] T7 Deferred, needs a consumer: `stage1_prefilter.bin`, `encoder_int8.onnx`, and the decision layer
      (calibration, thresholds → tier/block).

## Gates (pre-registered; same bars as 1368)

- **G1** encoder emb/base max-abs ≤ 1e-3 · all five state outputs ≤ 1e-4 · tier identity ≥ 0.999.
- **G2** batch-1 bucket-128 `ours p50 ≤ ORT p50`; slower = NEGATIVE, recorded, no retune.
- **G3** v1 G1 stays green; default build unchanged with the feature off.

## Caveats

- **A pass means parity, not a usable classifier.** Without T7 it emits logits, not an allow/block decision.
- **The v1 encoder lost to ORT by 6.0–11.8×** (Bench 1370); only the state step won (2.07×). Expect the
  encoder half of G2 to fail again unless the kernels change. Fewer blocks help both sides.
- **No live consumer.** The candidate is riir-sec's firewall arm, which has not asked for learned scoring.
- Upstream shipped three versions in six days and calls itself a preview. Pin the revision; never track `main`.
- Weights stay in gitignored `.raw/`, never committed.

## Ref

Fixed by: (pending)
