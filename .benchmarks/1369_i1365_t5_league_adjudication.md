# Bench 1369 — i1365 T5: the PULI_T1 league adjudication cell (our-engine CPU posture vs the Bonsai-2.5 league rows)

**Record:** T5 of [`.issues/1365`](../.issues/1365_muse_glimmer_arch_lane_puli_league_candidate.md) — the league-model retarget question answered on the measured cell. **Verdict: RETARGET REFUSED** (evidence below; the delegated-owner verdict session records the call). Puli stays a tracked candidate with a named re-open trigger (the GPU-kernel lane), never a scoreboard row today.

## The quant-class law (the 1365 T5 law, applied)

Cross-model Bonsai-vs-Puli claims cite the shared quant class — **PULI_T1 (1.8125 bpw, 512-pt Hadamard, base-3 trits, per-16 gains, per-channel signs) vs PQ2_0 (1.76 bpw, g128 blockwise Hadamard)** — same genus, different constants. The Puli DENSE class (1.5 Q4_K_M) is NEVER comparable to PQ2_0 rows (the never-cross-quant law); its T4 cells are opponent-side reference only.

## The cell (our engine, the only our-side PULI_T1 posture that exists)

amo (M5 Ultra, 30 cores), AC, **exclusive rig job `01a2ab00-9ef0`** (queued behind the seal-land land attempt, ran alone), release build at this lane's landing commit (`8b06f9d9`), greedy, prompt "The capital of France is" (6 tok) + **128 gen** at max-positions 160:

- **134 passes (6 prefill + 128 decode) in 848.9 s = 0.158 tok/s end-to-end** — 6.3 s/pass average over the whole walk (the artifact carries per-pass top-5 traces, no per-pass timings; the Bench-1367 parity probe measured 3.4 s/pass on a different walk — not comparable, quoted for scale only).
- Greedy walk coherent (" Paris. It is located in the north…" then the expected greedy loop — no degeneration).
- Load 0.84 s (7.5 GB resident; the blocked-quant loader law — no dequantized copy).
- Our engine has **NO batched prefill** for the muse_glimmer ternary path: pp ≈ tg by construction. The fork's own CPU build shows batched pp IS respectable for this codec (their pp512 46.5 / pp2048 35.1 t/s vs their tg128 0.25) — a batched-prefill lane is a named accelerator below (it does NOT re-open the league alone: decode stays 0.16 t/s without the kernel).

## The comparison rows (per-model, quant-class-compatible where marked)

| row | engine | posture | quant | rate |
|---|---|---|---|---|
| **PULI_T1 ours** | riir-infer muse_glimmer | amo CPU, exclusive-quiet | PULI_T1 1.81 bpw | **0.158 t/s** (this cell) |
| PULI_T1 opp | aliuider fork b13685-class | bmo CPU (T4 bench 1365) | PULI_T1 | tg128 0.25 t/s |
| PULI_T1 opp | aliuider fork | bmo CPU (T4) | PULI_T1 | pp512 46.5 / pp2048 35.1 t/s (batched pp only) |
| **Bonsai-2.5 ours** | riir-infer + riir-gpu | 4090 CUDA tuned stack (riir-ai Bench 1179 retarget bout) | PQ2_0 1.76 bpw | decode tg128 **94.28 t/s** (0.9720× vs fork 97.00) |
| Bonsai-2.5 ours | riir-infer + riir-gpu | m5ultra Metal resident lane | PQ2_0 | tg128 56.6–56.8 t/s (riir-ai league m5ultra rows) |
| Puli dense 1.5 opp | stock llama.cpp b13685 | bmo Metal (T4 bench 1365) | **Q4_K_M — non-comparable class, PROXY only** | pp512 1189 / tg128 49.5 t/s |

The CPU pair ours 0.158 (amo) vs fork 0.25 (bmo) is **INDICATIVE ONLY** — cross-box, no controlled attribution; the suspected shape (their dedicated PULI_T1 GEMV + split-K vs our generic blocked-quant matvec + per-matmul Hadamard) is a guess, unmeasured. The decisive fact is posture, not the 1.6×: **no PULI_T1 GPU kernel exists in OUR engine** — and the type is fork-only upstream: stock llama.cpp does not carry type 43 at all, and the FORK's own Metal build refuses it (the T4 retry2 nil-pipeline abort is the recorded finding); only their CUDA fork runs it. Every league scored lane (4090 CUDA bouts, m5ultra Metal bouts, FNV/walk-pin apparatus) has no PULI_T1 consumer.

## The adjudication (delegated-owner verdict session recorded on the issue)

Retargeting the league checkpoint from `Ternary-Bonsai-2.5-27B-PQ2_0.gguf` to PULI_T1 today would: (a) make every scored bout a 0.16 t/s CPU walk in OUR engine (a single 128-token verdict walk = 13+ min, vs the incumbent 94.28 t/s CUDA posture — **a ~600× our-engine gap, NOT a codec claim**: the codec itself carries a fork CUDA path we have not measured, and their RTX 5050 laptop datum ~23.5 t/s tg64 is their unverified claim), (b) strand the FNV/walk-pin parity apparatus (no GPU consumer to pin), (c) trade a settled 1.76-bpw league ecosystem (stock llama.cpp Q2_0 MERGED upstream + our tuned Metal/CUDA stack) for a fork-only codec. **REFUSED** — on capability, not quality. Version note: this cell measured Puli **v1** (the only PULI_T1 GGUF on HF); the strong published evals (τ² 82.4, Underdog 87.5, HumanEval+ 82.9) are Puli **1.5**'s — the quality axis is additionally version-confounded until the 1.5 PULI_T1 file lands (a re-open precondition, shared with issue 1370).

**Re-open triggers (the verdict's tightening):**
1. **PULI_T1 GPU kernel WITH a parity pin** — the NECESSARY trigger: a Metal/CUDA mul_mat for the 512-pt-Hadamard ternary GEMV with a G1 parity pin (the bonsai2_hadamard g128 family's second GPU instance), giving the league apparatus a consumer. Filed: **`.issues/1370_puli_t1_gpu_kernel_lane.md`** (4090 CUDA arm first, the fork's kernel as reference).
2. **Batched prefill for the muse_glimmer ternary path** — an ACCELERATOR, not sufficient alone (decode stays 0.16 t/s without trigger 1); the fork's own pp numbers (46.5 t/s at pp512 CPU) show the codec's prefill is respectable where the lane batches.
3. **The quality axis** — a shared eval suite run in the TERNARY class (PULI_T1 via the fork CUDA or the MLX pack, vs Bonsai-2.5 PQ2_0); Q4_K_M results are labeled proxy, never class-compatible. Filed: **`.issues/1371_puli_quality_cell_ternary_class.md`**. A quality win alone does NOT re-open the league (speed is the scored axis) — it re-ranks the candidate for the day trigger 1 lands.
4. The deferred **4090 CUDA leg** of the T4 fork-CUDA cells stays routed in the T4 child issue (`1367_i1365_t4_puli_reference_cells.md`, holder zed-4e3849b1@m3 lease exp 2026-12-27T00:00Z) — it measures the OPPONENT's CUDA posture, the reference the kernel lane (1370) parity-pins against.

## Provenance

amo exclusive-quiet (the box-state law: exclusive rig lane, AC, load ≤ 6 at cell start), release binary at `8b06f9d9`, model sha256 `6a28292e22e044ed…` (the issue pin). Artifact `/tmp/i1365-t5-tg-cell.json` (the full per-pass top-5 trace; regenerable via `i1365-puli-parity --gen 128 --max-positions 160`). Non-scoring rows from T4 (bench 1365) cited opponent-side per its law. No league scoreboard row moved — the Bonsai-2.5 rows stand untouched. Verdict session `17c58fb5` (AGREE r1) — recorded on the issue; its 8 record fixes are this file's content.

**2026-12-25 PREMISE UPDATE (i1371 claim-time sweep, zed-3cf58fe7@amo):** the re-open precondition named above — "the 1.5 PULI_T1 GGUF landing" — is ALREADY SATISFIED: `aliuider/Loyal-Puli-1.5-30B-GGUF` carries `Loyal-Puli-1.5-30B-PULI_T1.gguf` (7,485,182,176 B, SHA256SUMS-pinned, repo lastModified 2026-12-24T15:21:41Z), landed hours after this cell measured v1. The version confound dissolves for the successor lane (i1371's quality cell runs on 1.5). The capability refusal itself stands unchanged.
