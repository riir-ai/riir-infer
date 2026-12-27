# Bench 1365 — i1365 T4: Puli opponent-side reference cells (llama-bench, both quant classes, NON-SCORING)

**Record:** the T4 cells of [`.issues/1367`](../.issues/1367_i1365_t4_puli_reference_cells.md) (child of 1365-the-issue, T4 row) — llama-bench decode/prefill for the two Puli GGUF quant classes on bmo (M5 Ultra class, runner rig). **NON-SCORING by the 1365 law** — opponent-side reference only, never a league row; no league-model retarget/demote may cite these (the T5 law). NAL attribution rides every derived row.

## Runs

Two runs, same script (`scripts/i1365_t4_reference_cells.sh`): retry2 (`01a2a8cd-fc3b`) died at the ternary bench (the nil-Metal-pipeline abort, below — its DENSE half is recorded and agrees with retry3); retry3 (`01a2a908-8b13`, job `4817e902`) completed both classes, exit 0 at 2026-12-24T17:43Z.

## Artifacts (downloaded, digest-recorded)

| file | size | sha256 (first16) |
|---|---|---|
| `Loyal-Puli-1.5-30B-Q4_K_M.gguf` (paulccg) | 19.25 GB | `e2facde3d545aa7b` |
| `Loyal-Puli-30B-PULI_T1.gguf` (aliuider, v1) | 7.50 GB | `6a28292e22e044ed` — **matches the digest recorded in 1365-the-issue** (full `6a28292e…dc43a9`) |

Builds: stock llama.cpp tag `b13685` = `5f85959287ca` (Metal ON); fork `aliuider/llama.cpp` = `1737ee5ff539` (build 11069, **CPU-only** — `GGML_METAL=OFF`).

## Dense class — Puli 1.5 Q4_K_M, stock b13685 + Metal (backend `MTL,BLAS`, `-t 8`, `-r 3`)

| test | retry2 t/s | retry3 t/s |
|---|---|---|
| pp512 | 1189.65 ± 2.96 | 1189.42 ± 1.63 |
| pp2048 | 1167.66 ± 0.72 | 1166.81 ± 1.62 |
| tg128 | 49.51 ± 0.12 | 49.56 ± 0.26 |

Model line: `muse-glimmer 30B Q4_K - Medium`, 17.91 GiB, **27.85 B params**. Two independent runs agree within noise. **Metal carry for `muse_glimmer_text` in stock b13685: CONFIRMED** (the bench's own backend column reads MTL,BLAS — the first carry-check grepped the llama-cli REPL boot log, which never names Metal; false alarm, check fixed to read the bench table).

## Ternary class — PULI_T1 v1, aliuider fork, CPU-only (`BLAS`, `-t 8`, `-r 3`, `-ngl 0`)

| test | t/s |
|---|---|
| pp512 | 46.53 ± 0.08 |
| pp2048 | 35.08 ± 0.30 |
| tg128 | **0.25 ± 0.00** |

Model line: `muse-glimmer 30B (guessed) F16`, 6.97 GiB, 27.86 B params — the fork reports the type-43 GGUF's ftype as "guessed" (the display doesn't map type 43; size/params match the PULI_T1 file).

**The nil-Metal-pipeline finding (measured, retry2's abort):** the fork's default macOS build carries Metal, and device init succeeds — but `ggml_metal_op_mul_mat` on a PULI_T1 tensor hits `ggml_metal_encoder_set_pipeline: nil Metal pipeline (missing kernel)` → abort trap 6. **Type 43 has no Metal mul_mat kernel in the fork**; the CPU-only build is the honest posture (paulccg tested CPU-Linux). The decode row (tg128 0.25 t/s) makes the CPU decode kernel ~200× slower than the dense Metal path on the same box — the ternary class's opponent-side performance story lives or dies on the CUDA leg (4090, deferred — its queue was days-deep at filing; `.issues/1367` carries the re-route).

## Box state (the Issue-021 law)

bmo runner rig, AC Power, uptime 8d17h; load 2.88/3.11/3.11 at the retry2 start (retry3 ran under the same shared posture: the i1332 Muon+WSD training pair, 2×8c, ran throughout — disclosed; both retries' dense rows agree within noise, so the contention class is priced into the ±). 96 GB RAM, 326 GB disk free at the work dir. Threads capped at 8 (`-t 8`, the rig's shared-lane cap).

## What this feeds

- T5's precondition "T4 cells exist" is **met** — the league adjudication may now be scheduled (the quant-class law applies: PULI_T1 1.81 bpw vs Bonsai PQ2_0 1.76 bpw are the comparable rows; never Q4_K_M-vs-PQ2_0).
- The dense Metal rows are the first opponent-side decode/prefill numbers for the Puli 1.5 checkpoint from our fleet (previously only the vendor's claims and paulccg's CPU-Linux smoke existed).
- The ternary CPU row quantifies WHY the fork needs the CUDA leg before any performance comparison against Bonsai-2.5's Metal decode rows: 0.25 t/s CPU is a reference floor, not a competitive posture.

## Reproduce

```sh
# on bmo (downloads cached at /Users/katopz/i1365-t4/models with done markers):
bash /Users/katopz/i1365_t4_run.sh   # script = riir-infer @ ee37a96f scripts/i1365_t4_reference_cells.sh
# or from a riir-infer checkout: scripts/i1365_t4_reference_cells.sh
```

## Ternary class — PULI_T1 1.5, aliuider fork CUDA build (4090, LANDED 2026-12-27 — the deferred leg above, now closed)

The deferred CUDA leg landed. Posture: puli-fork at pin `80478e053` (its own `llama-bench` reports `build: 80478e053 (11066)` — the i1371 T1a CUDA 13.3 / MSVC 19.41 build, the SAME binary family the quality cell uses), `Loyal-Puli-1.5-30B-PULI_T1.gguf` (7,485,182,176 B, byte-exact vs HF per plan 644 T0 — the 1.5 file this time, NOT the v1 file of the CPU row; the pre-registration disclosed the asymmetry and the re-target), ngl 999 — all layers offloaded, **type 43 IS GPU-served by the fork's CUDA path** (`puli_t1.cuh`); the "(guessed) F16" display label is the same type-43 metadata gap the CPU row disclosed, not the payload. Two invocations, r=3 each:

| invocation | pp512 | pp2048 | tg128 |
|---|---|---|---|
| run 1 | 2693.09 ± 315.87 | 2755.75 ± 56.51 | **80.75 ± 0.66** |
| run 2 | 2705.97 ± 288.77 | 2751.45 ± 63.99 | **80.64 ± 0.71** |

`BENCH_EXIT=0` ×2, `I1367_DONE` sentinel. Job `4171aa7f` on the 4090 EXCLUSIVE rig lane; log `C:\Users\katop\.agent-mail\jobs\logs\01a2b4ef-0dec-77b2-a0c0-7cbe4171aa7f.log` (runner-side; `agent-mail rig log` purges completed jobs' logs — the WORK dir copy is the durable one).

**Box state (Issue-021 law):** RTX 4090 24 GB (compute 8.9), driver 610.88, exclusive lane (no other GPU work by the queue's contract); GPU_AFTER at each invocation's end: 651 MiB / 23492 MiB, 0% util, 450.00 W, 2790 MHz (idle-at-capture — the card cooled between runs, the ± bands are the bench's own repeats). `bench_preflight` is a macOS instrument; on the 4090 the job harness's BENCH_EXIT/GPU_AFTER lines ARE the box-state record — disclosed, not silent.

**Reading (non-scoring law stands — never a league row; no league-model retarget/demote claim may cite these cells):**

- Decode **tg128 ~80.7 t/s** is ~323× the fork's own CPU row (0.25, above) and ~511× our-engine CPU (Bench 1369's 0.158). The T5 capability refusal's CPU-floor premise is answered on the fork side: type 43 on CUDA is a competitive posture, the class's performance story did NOT die with the nil-Metal-pipeline finding — the GPU story lives on CUDA (Metal stays absent in the fork; our Metal arm is the 1370 lane's).
- vs the league incumbent Bonsai-2.5 PQ2_0 4090-CUDA decode (**94.28 t/s**, riir-ai Bench 1179): the PULI_T1 CUDA reference reads **0.86×** — same order of magnitude, quant-class comparable rows (1.8125 vs 1.76 bpw). This is the OPPONENT BAR the 1370 kernel lane pins against; it prices the lane's headroom honestly (our GPU arm must reach ~80 t/s-class on the 4090 to match the fork's posture).
- Prefill: pp2048 ~2751-2756 t/s, pp512 ~2693-2706 (run-1's ±316 is warmup jitter; run 2 tightens to ±289). No Bonsai pp row is quoted beside them — none exists at the same shapes in the records cited here; cross-engine prefill comparisons stay out of this non-scoring cell.

NAL attribution rides (the 1365 law): Puli artifacts are eval/measurement-only, no redistribution.
