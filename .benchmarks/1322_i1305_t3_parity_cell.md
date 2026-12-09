# Bench 1322 — i1305 T3 real-parity cell: amo f32 CPU reference vs exllamav3-1.7.1 CUDA oracle

**Status:** PRE-REGISTERED (bars pinned 2026-12-09T23:40Z, BEFORE any oracle fetch or compare run — the measurements section is filled in a follow-up commit and adjudicated against exactly these bars)

## Posture

| Arm | Engine | Hardware | Precision |
|---|---|---|---|
| Ours | riir-infer `qwen4_moe` CPU reference f32 (`capture`, batch-1 sequential, eos-init PLE ring), commit `464d2bb6` (parallel-dequant, bit-identical to the Issue-001 scalar reference) | amo (M5 Ultra, AC) | f32 throughout; EXL3 routed experts dequantized per the verified CPU reference |
| Oracle | exllamav3 1.7.1+cu128.torch2.9.0 (`E:\qwen4-oracle_capture.py`), the pack author's own engine | 4090 (CUDA, Windows, `agent-mail rig run` Shared lane) | fp16 compute, fp32 accumulation (exllamav3 default CUDA posture) |
| Pack | catonooka `Qwen4-35B-A3B` EXL3 stock pack, 24 files, 31,504,776,986 bytes | both sides byte-identical download | EXL3 routed experts; trunk BF16; dense leftovers converted |

- 32 steps, batch-1 decode from position 0, **identical input ids** (the shared LCG `build_ids`/`default_ids` — verified equal by replaying the Python formula against `amo32.json`'s `ids` on 2026-12-09T23:38Z: `match: True`).
- Capture format: f32 LE, `steps × vocab` = 32 × 248,320 × 4 B = **31,784,960 bytes** both sides.
- Era disclosure carried: the pack was written by exllamav3 1.6.9 (outside the Issue-001 known-good list); both readers open it deliberately — the parity gate itself is the check.
- Oracle validity gate (must PASS before any parity read): the oracle's own `--self-test` — 2 full runs bit-identical (fingerprint equality). A non-deterministic reference would make every divergence attribution meaningless.

## Pre-registered bars (the falsifier law — issue 1305 line 72: the reference capture defines the tolerance; changing these later is a re-pin, never a drift)

1. **argmax agreement ≥ 31/32 steps** (≤ 1 flip tolerated — cross-hardware fp16-vs-f32 accumulation over a quantized 35B; the T0 expectation pinned at cell design).
2. **mean top-8 agreement ≥ 0.90** (per-step top-8 token-id set overlap, averaged over the 32 steps).
3. **max|Δ| per step disclosed** (report-only, no bar — it is the quant-band + reduction-order disclosure per the lossy-surface law; per-family note: EXL3 routed experts quantized, trunk BF16, embeddings/lm_head BF16-converted-f32 on our arm).
4. **Falsifier:** argmax < 31/32 OR top-8 mean < 0.90 ⇒ the cell is **FAIL**, filed as a finding with the near-tie margin analysis — never resolved by re-tuning the band (a band change is a deliberate re-pin recorded as such).

## Measurements

(filled in the follow-up commit after the oracle capture lands and `qwen4_parity compare` runs)

## Verdict

(pending)
