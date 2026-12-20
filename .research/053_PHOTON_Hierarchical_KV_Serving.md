# 053 — PHOTON Hierarchical KV Serving + the HyperFold/NEFON Adapterization

**Status:** DISTILLED — pending owner decision
**Related:** riir-infer `.research/065` (MFlashKV — the KV-offload serving cousin: trained 2-layer lookahead indexer making selection exact-early + Softmax Pool FP4 index compression + HBM–SSD hierarchy; PHOTON compresses the CONTEXT, MFlashKV compresses the INDEX and moves the KV to SSD — adjacent co-design halves of the same serving pressure)
**Date:** 2026-12-09 · Session zed (m3, interactive lane) · Verdict session `8157487a-d3bb-43ea-879f-eb5da8e5128c` round-1 AGREE (4 conditions folded; closing `final_round` call expired — session lifecycle, round-1 AGREE is the verdict of record per the cap-round-AGREE precedent)

## TL;DR

PHOTON (arXiv:2512.20687v2, Ichikawa et al., Fujitsu/RIKEN; ACL 2026 long.1778) replaces horizontal token-by-token scanning with **vertical multi-resolution context scanning**: a bottom-up encoder compresses tokens into low-rate latent streams, top-down chunk-local decoders reconstruct fine detail with attention bounded by `R_l + C_l` (independent of T), and **recursive generation (RecGen)** keeps only the TOP-level KV during decode — advancing it from decoder-side bottleneck summaries — provably distribution-equivalent to exact re-encoding under bottleneck recursive consistency (Thm A.6). Reported: up to ~10³× throughput-per-memory (TPM), 4.5× TPM gain of RecGen over HierGen at 600M, moderate quality cost (WikiText PPL 19.68→23.79 at 1.2B).

The community artifact set (catonooka / formerly Dspine-senorita) **adapterizes the idea as a sidecar over a frozen quantized model** — the transferable shape for us, since our league checkpoints are frozen: `nefon` (MIT, pin `19af3c85d5f08f947cd199f681b07b8c4fd79408`) ships a C++20/CUDA serving engine for Qwen4-35B-A3B EXL3 4.0bpw with two optional sidecar adapters (~230 MiB): PHOTON v3 (112 MiB, 8× prefill compression) + DFly2 (116 MiB, zero-KV-overhead specdec drafter). Full distill verdict on the repo: `riir-refine/.research/492`.

**EXL3 answer (the owner ask):** the EXL3 format is SUPPORTED in riir-infer — CPU reference `src/quant/exl3.rs` (trellis ring, WHT-128 incoherence, `mul1` `0x83DCD12D` + `mcg` `0xCBAC1FED` markers verified; the catonooka packs use `mul1` — covered) + `src/quant/exl3_pack.rs` + GPU dequant `crates/riir-infer-gpu/src/exl3_dequant_cubecl.rs` (dequant-only; issue 001 lane, closed). **What does NOT exist: the Qwen4 architecture.** Grep `qwen4|Qwen4` over riir-infer src+crates = zero hits; `Qwen4MoeForConditionalGeneration` (10×(3×GDN→MoE) + 1×QSA→MoE, n-gram embeddings 10M @ layer 2, gated-residual 4 branches, MTP, MoE 256/8+1, vocab 248320) is an entirely new forward family. Supporting the FORMAT ≠ supporting this MODEL.

## The paper (what is actually claimed)

- **Hierarchy**: L levels, chunk lengths `C_l`; encoder per level = chunker (concat + linear) → autoregressive context encoder over chunk embeddings. Decoder per level = context converter (1D conv expanding one vector into `R_l` conditioning vectors) → chunk-local causal decoder with causal mask over `[U; within-chunk prefix]`; attention span `R_l + C_l`, chunks decode in parallel.
- **Training**: next-token loss + auxiliary recursive reconstruction loss (cosine distance between encoder states and top-down reconstructions at EVERY level), weight α. Ablation: α=0.3 best downstream; α=0.4 hurts PPL. Even α=0 decreases the recursive loss — the architecture itself encourages self-consistent summaries.
- **RecGen**: one-time hierarchical prefill; retain ONLY the top-level KV `KV^(L)`; per meta-context step: top-down decoders sample the next C≤L tokens AND produce the bottleneck reconstruction `X̂^(L−1)`; summarize with the SAME chunker `Â^(L)_{g+1} = C^(L)(X̂)`; advance the top-level stream. **Theorem A.6**: under bottleneck recursive consistency (`X̂^(L−1) = X^(L−1)`) + deterministic streaming updates, RecGen ≡ HierGen in distribution. Exactness needs equality ONLY at the bottleneck interface — no assumptions about lower levels.
- **Results** (600M/900M/1.2B LLaMA-base, Pile, matched FLOPs): PF regime TPM 3.24→1262.58 K tok/s/GiB (600M); DE 7.35→3062; RecGen over HierGen: PF 2.2×, DE 4.5× TPM (DE memory 0.023→0.012 GiB). Quality: PPL +5–8 pts vs vanilla; dominates Block Transformer on the TPM-quality Pareto frontier. Honest limitations section: small models only, no large-scale characterization, chunk-size ablation shallow.

## The adapterization (HyperFold / nefon Track 1 — the transferable shape)

The nefon engine applies the idea to a FROZEN Qwen4-35B-A3B EXL3 pack as a post-hoc sidecar (`.hfp`, magic `HFP4`/`HFP5`, strict header, versioned — the A2/A6 artifact shape):

1. **Exact trunk**: layers L0→L1.ple→L1→L2 run at exact 1× (never compressed — the quality anchor).
2. **Post-L2 Context Chunker (C=8)**: 4-stream collapse + content-gated attention pool (gate MLP [256→4 per stream] with positional bias) + per-stream SwiGLU/SiLU bottleneck refinement (2048→512→2048). A zero-MLP variant is detected at load and fuses into a 1-kernel RMS-preserving pool.
3. **30× GDN Coarse Jump-Step Gates**: per-layer, per-head `(log_decay_mult, beta_bias, v_scale, c_eff)` — **`beta_eff = 1 − (1 − β)^c_eff`, the closed-form multi-step Delta-rule decay composition** — so each GDN layer advances C=8 positions in ONE recurrent step instead of scanning (decay_mult ≈ 8.0 observed for C=8).
4. **10× QSA Layer-2 Skip-KV MLPs**: RMSNorm(coarse h̄²) → MLP → `[dK_raw(512) | dV(512) | dIdxK_raw(128)]` added onto the coarse (K_c, V_c, idx_k_c) BEFORE exact k_norm + exact position-t NEOX RoPE — reconstructing fine-detail KV at the sparse-attention layers from the coarse stream.
- Measured (their card, single-source, unverified): 8× prefill, 8.7–14K tok/s on 1×3090; tail_cos 0.87–0.90, KL 0.11–0.17; 128K prefill 4.2× vs exact with 6/6 passkey recall. Honest "what was not measured" section (no quant-parity KL vs bf16 source).

**DFly2** (`dfly2_qwen4_130m.hfd`): 3-layer Cross-QSA drafter (130M) reading the TARGET's QSA KV at layers L15/L27/L39 DIRECTLY — zero own-KV-overhead speculative decoding; group-32 symmetric INT4 weights; FlashHead-48K Q4 output head; `--draft-k` ≤ 5.

## Path 0 inventory (training-target decomposition)

| # | Component | Trained? | Modelless analog | Disposition |
|---|---|---|---|---|
| 1 | Hierarchy weights (chunker/encoders/decoders) | yes | none; adapter DISTILLATION is the extraction route (HyperFold = existence proof) | → riir-train Plan 735 (STAGED, Path 0.5) |
| 2 | RecGen decode schedule | no (serving logic) | needs #1's hierarchy; consumer half of Plan 735 | named in 735, not built |
| 3 | **Jump-step closed form** `β_eff = 1−(1−β)^c_eff` | formula closed-form; QUALITY carried by trained per-head corrections | **YES — deterministic composition over a frozen engine is modelless-side**; the correction gates are trained | → POC `riir-infer/.issues/1304` (parity fixture + latency cell) |
| 4 | Recursive-consistency cosine gate | measurement | measurement (drift gate for any distilled adapter) | rides Plan 735's GOAT gate |
| 5 | TPM = throughput/memory | n/a | derived league column | disclosure-level only |
| 6 | From-scratch PHOTON training | — | — | audited DISCARD: profit axis requires profit for game repositories/rethink/refine/infer; league prefill rows already WON (pp2048 1.27×, pp4096 1.21×) so a from-scratch prefill hierarchy buys no league row; the decode-side lever is the ADAPTER route (735), speculative |

## Prior art (condition (a) — the C1 narrowing)

- **DeltaProduct** (arXiv:2502.10297, Siems et al., NeurIPS 2025) + **Gated DeltaProduct** own "multiple delta-rule steps per token" as TRAINED architectures — the math ancestry of composing delta-rule steps is published. **The C1 claim therefore narrows to the SERVING-PRIMITIVE shape**: closed-form gate composition (`β_eff`) applied over a FROZEN serving engine as an approximate C-token state jump, quality carried by trained per-head corrections + the post-L2 truncation pattern — not the composition math itself.
- Block Transformer (Ho et al., NeurIPS 2024): single-level, no persistent multi-level decode state, no RecGen — the paper's own baseline; PHOTON's delta = multi-level + RecGen + the exactness theorem.
- MEGABYTE / Hourglass / Funnel: global-local hierarchies, token-level decode persists. Cited in-paper.

## Fusion map (× our stack)

- **× Bonsai-2.5-27B (our league checkpoint)**: same shape as the adapter's target — a GDN hybrid (16 full-attention layers, GDN rest). The post-L2 coarse-stream sidecar is the one route to a PHOTON-class prefill/decode lever on a model we cannot retrain. Plan 735 stages this; serving half needs a sidecar-adapter consumer in riir-infer (none exists).
- **× q8kv (DEFAULT-ON FOSCAR lane, Issue 1211)**: nefon independently adopted K8V8 8-bit KV (+11–14% per class at equal VRAM, context 90k→164k) — third-party corroboration of our Q8KV decode-attention default.
- **× specdec lanes 1179/1183 (PAUSED)**: nefon Track 2 IS a DSpine-on-Qwen3.8-27B-EXL3 campaign — the same model family as our paused lane. Its honest-ceiling close-out — **committed-tokens-per-round is the wall: 6.2 (code) / 2.7 (prose) per 42–46 ms round** — and the DraftModel block-size lever (`set_block_size` 2..16; z-lab #151: block 5–6 beat 16 by 24–29% e2e on memory-bound hardware) are consumable intel for 1183's re-open trigger (3) "a NEW draft-head objective/architecture proposal that pre-registers its own stop line" — DFly2 is such an architecture, but frozen-artifact-only (no training code in the repo) and for Qwen4, not our checkpoints; naming it here does NOT re-open the lane.
- **× verify-graph blueprint**: their RESEARCH.md blocker-1 (verify pass 26 ms fixed cost; padded-uniform-decode CUDA-graph capture; vLLM PR #61528 Mamba2 + #61952 GDN core branch-free-with-null-state-rows; exllamav3 issue #501 warmup/capture divergence + upstream BC-graph replay path "fastest mode measured") is the standing reference for any hybrid-recurrent verify-graph lane in riir-infer-gpu.
- **× acceptance wall, now triple-sourced**: (i) nefon 6.2/2.7 committed-per-round close-out; (ii) riir-infer 1183 mean_j 2.565 (untrained, fixed-forward) → 2.740 (best trained, riir-train plan 492 T3 stop); (iii) riir-ai plan 614's M5-verify gate recomputes to L_eff ≥ 4.70–10.26 vs best measured 2.83. **"Class change, not a retune" is the correct reading of every specdec re-open.**
- **× league threat row (2026-11-25, verbatim)**: "Q2_0 ternary is now MERGED in stock llama.cpp (PR #29600 + FWHT kernels per backend)"; "the `-mtp` GGUF variants carry a PrismML draft head (1.5–1.8× NVIDIA decode, RTX 4090 204 tok/s = 1.83×) — specdec-lane intake, riir-infer Issue 1253" (1253 closed 2026-12-09, leg-B negative — the MTP-class free-run drafter agreement did not transfer). The opponent owns specdec; our side's measured walls say the gap is acceptance, not kernels. Absolute tok/s numbers (nefon 147 code / 96 prose on a 3090) are cross-card/cross-quant — never transfer.

## EXL3 state (live, this session)

| Piece | State |
|---|---|
| Format CPU reference | `src/quant/exl3.rs` — trellis ring dequant, MSB-first bitstream, tensor-core element order, WHT-128 Sylvester Hadamard, suh/svh scales, mul1+mcg markers VERIFIED (issue 001, closed; `.docs/001_exl3_trellis_format_support.md`) |
| Pack lane | `src/quant/exl3_pack.rs` (opt-in `exl3`) |
| GPU | `crates/riir-infer-gpu/src/exl3_dequant_cubecl.rs` — DEQUANT-ONLY (no fused trellis GEMM; the `exl3_gpu` feature exists for the CPU-reference-vs-fast-arm oracle posture) |
| catonooka packs | `mul1` codebook → covered by the verified marker path |
| **Missing** | **Qwen4 architecture forward** (zero `qwen4` hits); a fused in-kernel trellis GEMM (nefon's sm86 kernels are a reference if ever wanted); n-gram-embedding lane (10.56 GB hashed table, K=4 — an associative-memory structure no lane reads today) |

## Priorities

- **P0**: POC 1304 (jump-step parity fixture + jump-vs-scan latency cell) — cheap, runnable proof path, modelless.
- **P1**: Plan 735 execution decision (owner): train a Bonsai-2.5 post-L2 coarse-stream sidecar; gate = decode tg128 vs the 0.970× incumbent + long-context prefill parity + KL bar + the recursive-consistency drift gate. Serving half (sidecar consumer in riir-infer) only if the training leg passes its bar.
- **P2**: Qwen4 architecture support (new forward family: GDN + QSA + indexer + n-gram embeddings + MTP + 256-expert MoE) — only on an owner need; the EXL3 lane would then serve these packs directly.
- **P3**: TPM column in league tables; verify-graph blueprint absorption when a specdec re-open fires.

## Provenance

Paper: https://arxiv.org/abs/2512.20687v2 (v1 2025-12-22, v2 2026-01-08; ACL 2026). Adapters: `catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold` (sha256-pinned on-card); base: `catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw` (Heretic ARA trial 43, layers 15–38, KL 0.074, 0/30 hard refusals, 30/30 stock). Code: `github.com/catonooka/nefon` @ `19af3c85d5f08f947cd199f681b07b8c4fd79408`, MIT (clone `.raw/nefon`, rm'd at filing; T0 mine-time re-clone re-verifies pin + LICENSE). Engine naming: HF cards reference `Dspine-senorita/hyperfold`; repo README carries "(Formerly `Dspine-senorita`)" — same-org rename, half-landed upstream (README layout block still says `hyperfold/` — read the tree, never the README layout block, at mine time). All repo performance claims (142 TFLOPS, 8.7–14K tok/s, DFly2 acceptance) are the source's own numbers under its ±15–20% noise-band disclosure — provenance only, never quoted as our measurements.
