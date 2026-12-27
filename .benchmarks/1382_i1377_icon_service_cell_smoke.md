# 1382 — i1377 icon-service swap cell: the consumer-side smoke (mechanics + the CPU honesty row)

**Status:** RECORD — measurement cell, not a gate. The 1377 consumer-side
slice landed in `7be2393e` (src/bin/i1377_icon_service_cell.rs, feature-gated
`muse_glimmer_inference`). This record carries the amo smoke rows that prove
the mechanics end-to-end and the CPU-rate honesty that pins the v1 posture
decision. Session: seal-tactics@amo, epoch 2026-12-27/28.

## What ran

- File: `~/models/puli30b/Loyal-Puli-30B-Q4_K_M.gguf` (18 GB, the 1.0-era
  dense Q4_K_M — the parity-proven dense loader path; the 1.5 dense Q4_K_M
  is not on this box yet, the 1.5 PULI_T1 ternary file is — the v2 lane's).
- Posture: greedy decode (argmax), chat-shaped prompt around the pinned style
  contract (BLAKE3 `75be37f7…` asserted vs the policy digest), 8 threads,
  m5ultra CPU forward (our engine, the 1365 T1 arm), 260 prompt tokens.
- Honest label note: the first smoke's artifact carried the default
  `model_id = puli-1.5-dense-q4km` while running the 1.0-era file —
  mislabeled default, fixed post-run (the label now derives from the GGUF
  file stem unless `--model-id` names it).

## Rows

| metric | value |
|---|---|
| load (cold / warm cache) | 33.7 s / 2.5 s |
| prefill (260 tokens) | 494.6 s (~0.53 t/s) |
| gen | 0.5 t/s (96-token and 24-token walks agree) |
| turn scaffold | parsed correctly (Markers: reasoning vs content, eot stop) |
| self-check | honest REFUSE at 24 tokens (no SVG yet — correct, not a gate failure) |

## The posture decision this record pins

Our CPU forward at 0.5 t/s (and 1365 T5's 0.158 t/s PULI_T1 CPU row) confirm
R2's v1 posture: **the llama.cpp fork on bmo Metal is the serving arm**
(T4 measured tg128 ≈ 49.5 t/s class → a 1–2K-token SVG ≈ 20–40 s). Our
forward is the parity/audit arm. The bmo-measured latency row (fork arm, the
1.5 dense Q4_K_M when downloaded) is 1377's remaining acceptance gate before
any latency claim is quoted.

## Reproduce

```
cargo run --release -p riir-infer --bin i1377-icon-service-cell \
  --features muse_glimmer_inference -- \
  --gguf <dense-q4km-gguf> --class potion \
  --subject "a red health potion in a round flask" \
  --max-new-tokens 96 --max-positions 2048 --threads 8 --no-strict-gate \
  --out i1377_smoke.json --svg-out i1377_smoke.svg
```
