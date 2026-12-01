# Bench 1286 — Issue 1265 T1: the dist harness pays tensor AND sparse attention at ≥16K

**Status:** DONE 2026-12-01 — diagnosis MEASURED; fix + re-cell = Bench 1287.

**Driver:** `scripts/i1265_t1_sparse_bisect.sh` · job `94473ad6` (amo, exclusive) · receipts `1286_i1265_t1_sparse_bisect/cells/`
**Tree:** riir-infer `d79d304b` (pre-fix) · model `Ternary-Bonsai-2-27B-PQ2_0.gguf` · harness = Bench 1285's arm A verbatim (`dist_stage` 1-box loopback, `--split 32`, `RIIR_DIST_FULL_WIDTH=1`, W_c = L, features `gpu,dist_full_width,bonsai2_hadamard,prefill_f16b`).
**PROVENANCE:** `power=AC Power load=3.84 swap=6512.62M canary=skipped powermode=0(auto) ane=ok` · poison flag ×1 (Zed pid 30097, up 9h44m — an existing process waking, not a launch; 15:43–15:47Z, during the build + first pp16k pair; ABAB pairing spreads it over both arms, and the arms differ by 1.6–1.9× against a ~1% within-arm spread).

## The code read (what the issue's premise missed)

- The vehicle and the harness run the **same** prefill body: riir-ai `crates/riir-gpu/src/lib.rs:1225` is `pub use riir_infer_gpu::ternary_deltanet_gpu_forward;`. There is no driver fork; the "per-layer body divergence since the 09-22 carve" premise is FALSE.
- The live difference: the vehicle (`bench_809`) pins `set_prefill_sparse(false)`; the harness rides the promoted block-sparse default (Issue 1165: unset = ON at `PREFILL_SPARSE_MIN_P` = **16384** — exactly where the gap opens; the posture verify passed, no refusal line in the Bench 1285 logs).
- In `prefill_tokens_chunk_once`'s attention body the matmul2d tensor arm dispatched first, then the sparse pipeline (pool → score → select → m32) ran **too** — the `sparse_done / tensor_attn_done` merge only credited one branch, it never skipped the other. The sparse body writes all of `attn_out_b` and never reads it, so its output always won and the tensor dispatch was dead work.

## The cell (ABAB, 2 pairs per length)

A = env unset (the shipped posture: tensor + sparse) · B = `RIIR_PREFILL_SPARSE=0` (dense; the vehicle's pinned posture).

| length | A (s) | B (s) | A/B | B vs vehicle |
|---|---|---|---|---|
| pp16384 | 29.134, 28.902 → **29.0** | 18.374, 18.254 → **18.3** | **1.584×** | ≈0.98× (vehicle ≈17.9 s, from Bench 1285's 0.616× ratio) |
| pp32768 | 95.450, 101.259 → **98.4** | 51.099, 53.214 → **52.2** | **1.886×** | **1.285× slower** (vehicle 40.6 s, Bench 1285 P-A) |

Generated token (argmax after the prompt): pp16384 A = B = `[13]`.

## Verdict

1. **The double dispatch is the dominant mechanism**: it accounts for 1.58× at pp16k and 1.89× at pp32k, and the pp16k gap closes to parity once it's gone.
2. **A second residual remains at pp32k**: dense B still takes 1.29× the vehicle's wall and grows with length. Candidate deltas from the resolved-feature diff (harness vs vehicle `riir-infer-gpu` features): harness-only `drift_guard` + `prefill_f16b` (the `production` aggregate), vehicle-only `deltanet_recurrence_smem_staged`. Bench 1287 phase 2 probes each of them.
3. Fix shape: the tensor arm yields to an engaged sparse layer. The output bytes stay the same (sparse was already the last writer), and the dead dispatch goes away. Whether sparse or dense should be the long-prompt default is a separate question, read from Bench 1287's F/D column.
