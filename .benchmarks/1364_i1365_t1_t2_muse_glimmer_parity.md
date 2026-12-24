# Bench 1364 — i1365 T1+T2: the muse_glimmer_text arch arm vs stock llama.cpp (Loyal Puli 30B Q4_K_M)

**Status:** T1+T2 LANDED 2026-12-24 (zed-amo-i1365-t1@amo). Owner GO 2026-12-24
(riir-infer issue 1365: "maybe pivot GOAT model … any goat is welcome").

## What ran

The opt-in `muse_glimmer_inference` arch arm (dense `muse-glimmer_text`,
llama.cpp `src/models/muse-glimmer.cpp` reference graph, verified at the
b13685-2 clone — no forward-math change vs the b13638 opponent the
converter repo used): blocked-quant loader (Q4_K/Q8_0/F32 on-the-fly
matvec, ~19.25 GB resident vs ~111 GB dequantized), CPU single-token
decode forward, chunk-local posture matching llama.cpp's perplexity
dump.

- Model: `paulccg/Loyal-Puli-30B-Q4_K_M.gguf`, sha256
  `4bcd1814593ed03f02246c11462d9ab690b297b81ec052760779e97e6ae05ea4`
  (matches the issue pin), local copy `/Users/katopz/models/puli30b/`.
- Opponent: stock llama.cpp b13685-2, CPU backend (GGML_METAL=OFF,
  NATIVE=ON), 16 threads, f16 KV cache (default), q8 activation quant
  (the CPU mul_mat default) — posture parity flags `--llama-acts` +
  f16-KV-on-store in the arm (measured to make <1e-5 difference; the
  exact-f32 posture is the arm default).

## The bug the parity gate caught (the lane's load-bearing finding)

First T2 cell FAILED: raw-logits probe cos 0.99999 at pos 0 decaying
monotone to 0.995 at pos 16; quantized-dump gate cos 0.953, top-1
204/255. Root cause: **the muse RoPE pairing**. `llama_model_rope_type`
puts `LLM_ARCH_MUSE_GLIMMER` in the `LLAMA_ROPE_TYPE_NORM` group —
ggml's NORMAL rope rotates **consecutive pairs (2i, 2i+1)** with angle
pos·freq[i]; the arm had used the shared gemma-family
`apply_partial_rope` (NEOX rotate-half pairing (i, i+half)). Pos-0 is
the rope identity so the short probes looked near-correct; every SWA
layer at every pos > 0 was corrupted. Fix: `apply_interleaved_rope`
(lane-local; the shared helper keeps its NEOX contract).

Non-causes measured and excluded on the way: Q4_K/Q8_0 dequant
(byte-verified vs a C reference compiled from llama.cpp's own decode
math — the numpy cross-check that flagged it was itself buggy), f32-vs-
q8 activation posture (cos moved 0.953255 → 0.953315, noise), f16 KV
store rounding (no move), norm accumulator width (f64 ggml_float parity
swap landed; cos moved <1e-6 — the shared `simd_sum_sq` NEON lane was
already order-equivalent at this width).

## T2 verdict (post-fix)

Three instruments, same binary:

1. **Raw-logits probe** (`llama-logits-probe` throwaway harness, throwaway
   clone, deleted with the lane; format u32 nv + u32 ntok + i32 tokens +
   ntok × nv f32): 17-position natural sentence — **mean cos 0.999991,
   min 0.999988, top-1 16/17** (pos 13: a 0.002-nat tie flip, ours 1901
   at −1.596 vs llama 26 at −1.598 — inside accumulation-order noise).
   France prompt (8 positions): **mean cos 0.999993, top-1 8/8**.
2. **Quantized-dump gate** (llama-perplexity `--save-all-logits`,
   chunk-local positions 256–510, 2 chunks × 255 rows, log-softmax
   quantized at ~6e-4 absolute): **top-1 510/510 (100%)**, top-5 249/510
   (rank-4/5 flips on quantization margins), **mean cos 0.998781, min
   0.984293** — the G5 top-1 bar passes at 100%; the cosine floor is the
   dump's own quantization, not the forward.
3. **Greedy walk** (llama-completion `-no-cnv --temp 0 --top-k 1`, the
   ATEM chat template bypassed): "The capital of France is" →
   **8/8 token-exact** (` Paris. It is located in the north`).

Wall: ~0.6 s/pass (52 layers, blocked-quant matvec, 30-core release).

## Artifacts

- `/tmp/i1365_probe_logits.bin`, `/tmp/i1365_probe_france.bin` (raw
  probes), `/tmp/i1365_llama_logits.bin` (perplexity dump),
  `/tmp/i1365_gate_final.json` (the 510-row verdict), the walk artifacts
  `/tmp/i1365_france_fixed2.json`. /tmp — regenerable via the committed
  bins (`i1365-puli-parity`, `i1365-puli-gate`) + the opponent build.

## Fixture gates

`tests/i1365_muse_glimmer_gates.rs` 7/7 (SWA pattern dense-last + rope
split, full-layer-skips-rope, finite logits, logit-scale/softcap, thread
determinism, sliding window + two-slice ring gather, loader refusal
battery with the real-GGUF tensor spellings incl. the pattern ARRAY).

## Provenance

amo (M5 Ultra, 30 cores), AC power, load ≤ 6.7/30, llama.cpp CPU
backend 16 threads. The opponent binary is a throwaway /tmp build of the
shared b13685-2 clone plus a one-file probe harness (cloned, patched,
built, and discarded outside the repo — zero edits to the real clone).
