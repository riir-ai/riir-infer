# Issue 1365 — muse_glimmer arch lane: Loyal Puli 30B as league/GOAT candidate (owner GO)

**Status:** T1+T2 LANDED 2026-12-24 (zed-amo-i1365-t1@amo; bench 1364 is the record — `.benchmarks/1364_i1365_t1_t2_muse_glimmer_parity.md`): the dense `muse_glimmer_text` arch arm (opt-in `muse_glimmer_inference`, blocked-quant loader Q4_K/Q8_0/F32, CPU decode forward) + the T2 parity gate — **raw-logits probe cos 0.999991 (top-1 16/17, the one miss a 0.002-nat tie), perplexity-dump gate top-1 510/510 with mean cos 0.998781 (the dump's own ~6e-4 quantization is the floor), greedy walk 8/8 token-exact vs stock llama.cpp b13685-2**. The gate caught one real arch bug (muse RoPE = LLAMA_ROPE_TYPE_NORM interleaved pairs, not the gemma rotate-half — `apply_interleaved_rope` is the fix; pos-0 looked perfect because rope at pos 0 is the identity); three candidate causes were measured and excluded (dequant byte-verified vs a C reference, activation-quant posture, f16 KV, norm accumulator width). Fixture gates 7/7. **T3/T4/T5 stay unclaimed** (PULI_T1 codec, reference cells, league adjudication). T3 note: read the fork's `docs/puli.md` + ggml source at a pinned `.raw/` clone — never guess the bit layout.
**Claimed:** zed-amo-i1365-t3@amo, 1798121662, expires 2026-12-26T14:14:00Z
**Lease closed:** zed-amo-i1365-t1@amo, epoch 1798110344, expires 2026-12-26T11:05:00Z (T1+T2 landed; the lease closes with them)

- [x] T1 — dense `muse_glimmer_text` forward in riir-infer (GGUF arch arm; Q4_K_M path first — LANDED `muse_glimmer_inference`; bench 1364)
- [x] T2 — parity gate vs stock llama.cpp on the same Q4_K_M file (greedy walk 8/8 + logits cos 0.99999/0.9988 — LANDED, bench 1364)
- [ ] T3 — PULI_T1 ternary codec reader (GGML type 43; the `bonsai2_hadamard` family's second instance — read the fork source AT THE PIN, never guess the bit layout)
- [ ] T4 — companion reference cells (opponent-side, non-scoring): llama-bench decode/prefill on both GGUF classes, box-routed
- [ ] T5 — league adjudication: Puli rows vs Bonsai-2.5 rows under the quant-class law; league-model retarget/demote call only after T1+T2 green + T4 cells exist

## What triggered this (owner call, 2026-12-24)

Owner directive on the Loyal Puli 30B find (loyal.ai/puli): "maybe pivot GOAT model … any goat is welcome i dont care" — GGUF: find/build it (community landed both classes within 24 h); new arch: "impl it"; mid-training checkpoints acceptable; NAL fine ("we not anthropic"). This supersedes the model-scope note's "other models are obsolete/low priority" FOR THIS LANE (the gemma-2-2b retirement law is untouched — muse_glimmer is a different Meta arch).

## The facts (verified 2026-12-24)

Model: `LoyalAI/Loyal-Puli-30B` (repo sha `4050012f`, released 2026-12-22, first checkpoint `sustain_0072`, STILL TRAINING — pass 72 of an open run) — 27.85B ternary @ 6.9 GB. License: **NAL v1.0** (Anthropic-restricting only; `LICENSE-NCL.txt` also ships) — owner cleared; **attribution required on any conversion we make**: "Based on Loyal Puli 30B by Loyal". Base: Muse Glimmer 1.5 30B by Meta (Apache-2.0). Official formats: `glimmer-ternary-v2` packed (`.st` + `codec.py`), MLX pack (`LoyalAI/Loyal-Puli-30B-MLX`), `unpack.py` → 55.7 GB bf16.

**GGUF classes (community, both < 48 h old):**

1. `paulccg/Loyal-Puli-30B-GGUF` — mixed Q4_K_M, 19.25 GB (sha256 `4bcd1814…e05ea4`; of 731 tensors: 156 Q4_K + 262 Q8_0 + 313 F32; conversion restores the packed input basis then requants; weight RMSE 7.20% Q4_K / 0.55% Q8_0 vs reconstructed bf16) — **runs in an UNMODIFIED stock llama.cpp b13638** (their CPU-verified cells: llama-cli/llama-server, `-fa on`, chat-template kwargs). ⇒ the `muse_glimmer` arch IS supported upstream.
2. `aliuider/Loyal-Puli-30B-GGUF` — `PULI_T1` ternary, 7.5 GB, 1462 tensors (sha256 `6a28292e…dc43a9`). `GGML_TYPE_PULI_T1` (type id **43** — collision caveat with future upstream types), 29 bytes per 128 weights = **1.8125 bpw**: 26 B base-3 trits (5/byte) + 2 B packed 2-bit gains + 1 B u8 log scale; per-matrix `.ref` F16 per-row scale + `.d` F16 per-input-channel sign; shared `puli.hadamard` F16 512×512. **Fork-only**: `github.com/aliuider/llama.cpp` (docs/puli.md). Validated vs the packed Python reference: logits cosine 0.99993–0.99996, argmax + top-5 identical; split-K atomics = last-bit nondeterminism (1-ULP class, disclosed). **Same quant class as our league Bonsai PQ2_0 (1.76 bpw)** — ternary + Hadamard + block scales + per-channel signs: same genus as `bonsai2_hadamard`, different constants (512-pt vs g128, per-16 gains, base-3 packing).

**Arch (`config.json`, `muse_glimmer_text` — Gemma-3-shaped dense):**
52 layers · hidden 6656 · intermediate 19968 · 32 Q / 2 KV heads (GQA 16) · head_dim 128 · vocab 202048 · layer pattern 3×sliding_attention + 1×full_attention repeating · sliding_window 2048 · RoPE theta 500k on LOCAL layers ONLY (theta = 0 on every 4th layer = the FA layers — the Gemma-3 local-rope shape) · post-RMS (rms eps 1e-5, post_norm_eps 1e-8) · `final_logit_softcapping` 20.0 · NOVEL scalars: `qk_scale_factor` 3.87, `output_multiplier` 0.19611613513818404 (= 1/√26) · no tied embeddings · silu MLP. Every kernel class exists in-engine (SWA / GQA / softcap / RMS — the gemma2 seams are the nearest kin); dense decoder, no GDN.

**Published quality** (vs its own FP16 base): τ²-bench 80.6 (92%) · τ³-bench 62.0 (86%) · BFCL v4 54.4 (85%) · Underdog Bench 78.3 (116%) · Underdog Tool Bench 64.0 (149%) · IFEval 84.3 (91%) · IFBench 44.7 (68%) · MuSR 61.8 (90%) · HumanEval+ 76.2 (84%) · MBPP+ 65.9 (82%). Cross-suite vs Bonsai-2.5 (tool avg 77.2 / AppWorld 90.5 / SWE-bench-V 75.6 / agentic coding 54.2): **no shared suite on record** — the honest head-to-head needs T4 + eval cells.
**Published speed**: M5 Max 45 tok/s plain / 66 w/ DFlash draft (27/21 after a 6K prompt); RTX 5050 8 GB (PULI_T1 fork): tg64 ~23.5 / pp128 ~280–300 (throttling laptop, ±10–20%).

## Scope notes

- **T1 bring-up class = Q4_K_M** (the stock-llama.cpp opponent makes parity cheap). T2 = greedy walk + logits cosine vs llama.cpp b13638, same file — the G5 pattern (riir-reflex laya precedent).
- **T3**: PULI_T1 is the league's ternary-class file (1.81 vs 1.76 bpw — quant-class-compatible with Bonsai rows under the league's never-cross-quant law); the codec joins the `bonsai2_hadamard` family. Read the fork's `docs/puli.md` + ggml source at a pinned clone (`.raw/` discipline, distill skill) — never guess the bit layout. NAL attribution rides every artifact we derive.
- **T4 box routing**: 4090 queue is days-deep at filing (1 running exclusive + 2 queued days-class) — these are non-scoring reference cells: amo/bmo Metal first is acceptable IF stock llama.cpp muse_glimmer carries Metal (verify at build; paulccg tested CPU-Linux only), 4090 CUDA cells ride when the queue frees. 26.75 GB total download — never on m3.
- **T5 law**: league rows are per-model (same file both arms). Cross-model Bonsai-vs-Puli claims cite the shared quant class (PULI_T1 vs PQ2_0), never Q4_K_M-vs-PQ2_0. The league-model retarget/demote is an owner-visible league act (the 2026-11-25 Research-043 precedent) — only after T1+T2 green and T4 cells exist. League doc row (riir-ai, updated same session) points here.
- Serving note: stock llama.cpp `llama-server` on the Q4_K_M makes Puli scorable on any eval suite immediately (opponent-side) — the decision-index lane (riir-rethink) can consume that without waiting for T1.
