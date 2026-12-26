# Issue 1370 — the PULI_T1 GPU kernel lane (the i1365 T5 re-open trigger, lever #1)

**Status:** CLAIMED 2026-12-25 zed-192db931@amo (CUDA arm start: the aliuider fork CUDA build queued on 4090 as reference+parity oracle, kernel port on amo)
**Claimed:** zed-192db931@amo, 1798174800, expires 2026-12-27T06:00:00Z

**Lease note.** (renewed 2026-12-26 for the port phase)
(filed OPEN 2026-12-25 from the i1365 T5 adjudication; bench 1369; verdict session `17c58fb5` AGREE r1: league retarget REFUSED on capability; this kernel is the NECESSARY re-open trigger — no retarget or league bout posture exists without it. Work notes live in the holder's session: T0 fork reference distilled, T1 nvrtc probe written, 4090 rig jobs: `01a2ab93`/`01a2aba9`/`01a2abd1-4bc6` died INSTANTLY — runner lesson: the 4090 job shell is cmd.exe, NOT PowerShell (`Set-Location`/`$LASTEXITCODE`/`;` all fail, zero compute wasted); cmd-syntax retries `01a2ac02-d7f4` (probe = the dp4a-under-nvrtc gate) + `01a2ac03-03f1` (fork CUDA build at the pin), self-wake 08:33Z.)

## The ask

A `mul_mat` kernel for the PULI_T1 ternary block (GGML type 43, `src/quant/puli_t1.rs` — 29 B / 128 weights: 26 B base-3 trits at 5/byte LINEAR div/mod, 2 B packed 2-bit gains LUT {0.62,0.86,1.12,1.48}, 1 B u8 log scale 2^((s−128)/24); per-matrix `.ref` F16 per-row scale + `.d` F16 per-input-channel signs; shared `puli.hadamard` F16 512×512), in BOTH GPU arms:

- [ ] **CUDA arm first (4090)** — the fork's kernel is the reference: `aliuider/llama.cpp` at pin `80478e053` (branch puli-ternary; clone `.raw/puli-fork` in riir-infer carries it). Their ops: `ggml/src/ggml-cuda/` PULI_T1 mul_mat + the dequant path. Our twin: `crates/riir-infer-gpu` qwen38_dense_cudarc-class lane or a muse_glimmer GPU seat (the muse_glimmer forward currently has NO GPU body — the CPU blocked-quant path is the only one; decide during T1 whether the kernel rides the existing dense-cudarc dispatch or a new muse seat).
- [ ] **Metal arm** — the 512-pt Hadamard is per-matmul in the forward (H-then-d order, fixture-pinned G3 in `tests/i1365_puli_t1_gates.rs`); the bonsai2_hadamard g128 Metal family (the hadamard-rotation kernels + the ternary GEMV lanes) is the pattern source.
- [ ] **Parity pin required** — the re-open bar is a kernel with a G1 parity pin (FNV/walk-class) against the CPU reference at the landing commit, not just a fast kernel: the league apparatus (bouts, pins) consumes the parity, and the i1365 T5 re-open adjudication cites it.
- [ ] **Cell** — after both arms: our-engine PULI_T1 decode/prefill cells (llama-bench-class) on 4090 + an m5ultra Metal row, quant-class-compatible with the Bonsai-2.5 PQ2_0 rows (the league law), THEN the i1365 T5 re-open adjudication can re-run.

## Routing

4090 CUDA arm: the fork's CUDA kernel compiles at the pin — start there (reference + parity oracle in one). Metal arm: m5ultra/amo. NOT this box's CPU lane (done — bench 1367/1369). The 4090 queue is the right runner for the CUDA cells; file rig jobs, never ad-hoc ssh.

## Context

- v1 file measured (sha `6a28292e22e044ed…dc43a9`, KEEP at `/Users/katopz/models/puli30b-t1/`); **the 1.5 PULI_T1 GGUF HAS landed on HF 2026-12-24T15:21Z** (`aliuider/Loyal-Puli-1.5-30B-GGUF` → `Loyal-Puli-1.5-30B-PULI_T1.gguf`, 7,485,182,176 B, byte-exact verified by the i1371 holder's T0 prep job 60ff7d6f; corrections 90731ddc/b1f6981d in this repo) — the kernel is layout-identical per the fork's converter, so the cells + parity pin target **1.5** (the i1371 holder's coordination note: the successor row pins 1.5, or both, disclosed; the v1 pin in bench 1367 stays T3's record). A 1.5 file is a swap + gate re-run, not kernel work.
- Our CPU numbers for reference: 0.158 t/s decode exclusive-quiet (bench 1369), the fork's own CPU 0.25 t/s tg128 + 46.5 t/s pp512 batched (bench 1365, opponent-side). The fork's RTX 5050 claim (~23.5 t/s tg64) is THEIR datum, unmeasured here.
