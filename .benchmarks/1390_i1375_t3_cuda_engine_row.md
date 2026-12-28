# Bench 1390 — i1375 T3: the CUDA engine row (muse_glimmer PULI_T1 decode tg128, 4090 exclusive) — BARS MET

**Lane:** riir-infer Issue 1375 T3 — the engine rows task (the i1365 T6 verdict's pre-registered CUDA bar: ≥ 94.28 t/s / ≤ 10.6 ms per token, end to end). Executor: katgpt-rs-64@amo; cell on the 4090 (RTX 4090 24 GB), **Exclusive lane, job `01a2bbf6-4f84-7622-b2a0-6b8a1a6d2b1c`, exit 0**, tree `55cdaf26` (rig fast-forwarded to the tip through the scheduled gitsync before the build; build job `01a2bbe5`, `Finished release profile in 4m 41s`, BUILD_OK — the two earlier bookings the amo referee reported as "never queued" (exit-None client-ack timeouts) HAD landed and re-ran as harmless no-op rebuilds; recorded as a runner lesson, not a defect).

**Verdict: BARS MET.** tg128 ×5 **96.55 / 99.29 / 99.34 / 99.01 / 99.26 tok/s** (10.357 / 10.072 / 10.067 / 10.100 / 10.074 ms/token — rep 0 carries the first-rep warmup). Worst rep clears the pre-registered bar (96.55 ≥ 94.28); steady state ~99 t/s **exceeds the incumbent's own engine row** (Bonsai-2.5 PQ2_0, 94.28 tok/s, riir-ai Bench 1179, same box, verified-idle exclusive) and beats the fork's end-to-end 80.7 tok/s (bench 1365, milestone) by ~23 %. Parity rode the same run: **top-1 32/32, worst cosine 0.999976** (device-Q8-activation forward vs the CPU-f32 forward on the real 1.5 file — the T2 pin posture, re-proven at the landing tree).

## Posture

- File: `D:/tmp/models/Loyal-Puli-1.5-30B-PULI_T1.gguf` (sha256 `395d1796…108b650`, the i1371 quality-cell file — same-file comparability with the HE+ row and the fork cells). Load 8.2 s, upload 24.9 s. Geometry as pinned: 52 L, n_embd 6656, 32 Q / 2 KV, head_dim 128, n_ff 19968, vocab 202048, SWA 2048 pattern-4, softcap 20.
- Cell: `i1375_puli_forward_cell <gguf> 32 5` — the ten-launch replayed-graph forward (`puli_forward_cuda`, opt-in), embedding + uploads + greedy read-back included in the per-token wall time. Prompt token ids `[200000, 954, 7963, 323, 81292, 373, 74232, 26, 589, 7963, 323, 11698, 373]`; the greedy walk is coherent (Paris / Rome / Berlin / … Abu Dhabi).
- Parity leg: 32 prompt+greedy positions, GPU vs CPU forward; every position's top-1 agrees, worst cosine 0.999976, per-position margins printed (min 0.044 at pos 24 — above the tie class).
- Thread caps: the runner's `CARGO_BUILD_JOBS=5`-class shared-lane caps were set in the environment; irrelevant to the CUDA decode row (host side is upload/argmax only).

## The row (job `01a2bbf6-4f84`, exclusive, exit 0)

| read | ms/token | tok/s |
|---|---|---|
| tg128 rep 0 (warmup) | 10.357 | 96.55 |
| tg128 rep 1 | 10.072 | 99.29 |
| tg128 rep 2 | 10.067 | 99.34 |
| tg128 rep 3 | 10.100 | 99.01 |
| tg128 rep 4 | 10.074 | 99.26 |
| last 128 of 2048 | 16.283 | 61.42 |

- Steady-state spread 10.067–10.100 (0.33 %) — tight.
- Long-context row: the blocked-KV-reads fix (`0e25e066`) carried to CUDA as designed — attention 7.125 ms/token at pos 2047 (was 41.6 in the pre-fix shared run `01a2b7a5`); the residual 2048-tail cost is attention reading the full SWA window, disclosed. The bar is tg128 (short context); the 2048-tail row is the follow-on lever (fold KV reads into the same launch blocks as the weight reads, or the SWA-tiled schedule).
- Profile at pos 100: weight reads 8.085 ms (86 % of the token), enter 0.568, attention 0.755, glu 0.391, exit sums 0.200, logits+argmax 0.066, host inputs 0.032. At pos 2047 the weight reads hold 8.101 — flat, as designed.

## Conditions vs the incumbent row (disclosure)

- Incumbent: riir-ai Bench 1179, tg128 **94.28 tok/s** (B976-r2 steady, MAD 0.82 %), 4090, verified-idle exclusive window, tree `61af021b4`. This row: 4090, exclusive lane (the rig's quiet-empty gate), tree `55cdaf26` — conditions matched; the fork's 80.7 row (bench 1365) is opponent-side and stays a milestone.
- **Noise disclosure:** the runner tolerated **35 lone housekeeping-daemon blips under 60 s** (`cargo`, `llama-server.jinja`, `riir_train_engine` processes — the sprint!326 T6 / sprint!346 T5 class, recorded, never poison). Load can only slow a run, never flatter it; the bar margin holds in the safe direction. The spread (0.33 %) is well under the incumbent's own MAD band (0.82 %).
- Device quantization: the forward multiplies Q4_1/Q8 device weights by Q8 activations (the CPU forward uses f32) — the parity bound allows for it (worst cosine 0.999976). Device gates for the underlying GEMVs are the i1370 record (12/12, `01a2b4dd-2014`; timing `01a2b4ef-6831`).

## What this row means

- The pre-registered T4 review inputs are now COMPLETE on the capability axis: CUDA row MET (this bench), Metal row MET (13.785–13.806 ms/token, 72.4–72.5 t/s vs the ≤ 17.7 bar, job `01a2b7b4-b0eb`, amo M5 Ultra isolated, cross-box caveat disclosed there), fork parity BEATEN (99 vs 80.7). The retarget review fires via `.issues/1375` T4 (the verdict lane) with the quality picture: HE+ both-sided (`3b71953f`: Puli 0.835 vs Bonsai 0.823), engine-native tool-calling format-green (T5, 5/5), **BFCL remeasure still OPEN** (`.issues/1376`, Puli@amo, gates 1–3 + step-4 PASS, w3 in flight) — disclosed to the review, not pre-gated.
- Prefill rows remain owed as the follow-on (`.issues/1379`, claimed) — necessary for a complete league row, not for the decode bar.

## Provenance

Jobs `01a2bbf6-4f84` (exclusive row) + `01a2bbe5` (build) at `55cdaf26`; bench 1374 (the primitive ceilings + the optimization record), bench 1376 (the T6 bars pre-registration + quality picture), bench 1365 (the fork rows), riir-ai Bench 1179 (the incumbent rows + the verified-idle conditions class), `.issues/1375` T0–T5 progress, `.issues/1370` (the kernel record), `.issues/1371` (folded, the HE+ row).
