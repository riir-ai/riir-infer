# Issue 1305 — Qwen4-35B-A3B architecture support (GDN+QSA hybrid, n-gram embeddings, gated residual, 256-expert MoE, MTP)

**Status:** OPEN — unclaimed
**Claimed:** zed-55378f18@amo, 1796847626, expires 2026-12-11T20:20:26Z

## What it is

`Qwen4MoeForConditionalGeneration` — the December 2026 Qwen4 open series; zero `qwen4` hits across riir-infer src+crates (grep 2026-12-09). The EXL3 **format** is already supported (`quant/exl3.rs` CPU reference, mul1/mcg markers verified, issue 001 closed; `exl3_dequant_cubecl.rs` GPU dequant) — **the architecture forward is the gap** (research `../.research/053` §EXL3-state; owner need given 2026-12-09).

Architecture (model card `Qwen/Qwen4-35B-A3B`, cross-check against config.json at T0 — identity reads from metadata, never the filename):

| Piece | Shape | Substrate state |
|---|---|---|
| Layout | 10 × (3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE)) = 40 layers, hidden 2048 | NEW interleaved 3:1 plan (qwen35-hybrid has GDN but a different plan) |
| Gated DeltaNet | 32 V heads / 16 QK heads, head dim 128 | EXISTS (`deltanet/` lane — geometry re-pin owed) |
| Qwen Sparse Attention (QSA) | 16 Q / 2 KV heads, head dim 256, RoPE dim 64; **MQA indexer: 4 query heads + 1 shared key head, head dim 128**; budget 512 blocks / 2048 tokens | **NEW attention family** (block-sparse + learned indexer + budget) |
| MoE | 256 experts, 8 routed + 1 shared, expert intermediate 512 | EXISTS (`glm5_moe.rs` family — 256-way re-pin owed) |
| Gated Residual | 4 branches, bottleneck rank 256 | **NEW residual element** (not in qwen35/qwen38) |
| N-gram embeddings | 10,000,000 bigrams/trigrams injected at layer 2; ~20B params; hashed table K=4 (10.56 GB in the catonooka EXL3 pack) | **NEW conditioning path** — mmap, never eager; RAM posture matters (their `-ngr` trick holds it host-side) |
| MTP | 1 layer, trained multi-steps | EXISTS as lane (`mtp_draft_block`, plan 639 record) — consumption optional |
| Vision encoder | image-text-to-text pipeline; vision + token embedding stay BF16 in the EXL3 packs | DEFER unless a consumer asks |
| Vocab | 248,320 padded; context 1,048,576 native | large-vocab head path (sampler_248k-class) |

## Why it matters

- Community serving packs exist and are proven on a single 24 GB card (nefon campaign: 19.8 GB VRAM @ 8k ctx, MTP on, n-gram table in RAM; research 053 + riir-refine 492) — the EXL3 lane would serve these packs directly once the forward exists.
- Lane adjacency: the perence serving evidence (issue 1303) measured spec-dec acceptance economics ON this exact model (Qwen4-35B-A3B-NVFP4 + DFlash2) — a Qwen4 forward makes that intel executable here; the MTP/DFly2 draft artifacts become consumable.
- Qwen4 builds on the qwen3.8-NEXT design (per the card's own techreport citation) — NOT the same family as our `qwen38` dense-27B lanes; don't conflate configs.

## Tasks

- [ ] T0 census: enumerate weight sources — GGUF (llama.cpp supports Qwen4 per the card; unsloth/official conversions) vs EXL3 safetensors (catonooka packs: experts 4.0 / trunk 6 / head 6 / MTP 4 / vision+embedding BF16, mul1 codebook). Probe headers (`scripts/plan402_gguf_probe.py` pattern / config.json), pin tensor names + shapes for BOTH the n-gram table and the QSA indexer; record the first-lane choice (GGUF loader path vs EXL3 safetensors path) with a one-paragraph reason.
- [ ] T1 loader/config: `Qwen4MoeForConditionalGeneration` config decode + the 10×(3×GDN→MoE)+1×(QSA→MoE) layer-plan derivation; n-gram table mmap load path (K=4 hashed; never eager); `required-features` rows + test-gate row in the same commit.
- [ ] T2 CPU reference forward: GDN layers (reuse deltanet substrate), QSA module (block-sparse attention + MQA indexer scoring + budget-512-block selection — the NEW half), MoE (256/8+1), gated residual, n-gram injection at layer 2. CPU reference = the oracle (the EXL3-lane pattern).
- [ ] T3 quality gates: G1 parity pins vs an upstream capture (bit-exact at the reference posture; quant-band tolerance only for quantized-only fixtures, disclosed per-family); long-context sanity at the budget boundary (2048-token indexer budget).
- [ ] T4 GPU arms (Metal + CUDA): after the CPU reference pins; reuse q8kv/GDN/MoE kernels where geometry matches; new QSA kernels are their own cells.
- [ ] T5 optional: MTP head consumption (plan-639 machinery exists); vision encoder — DEFER (file separately if a consumer appears).

## Falsifiers / gates

- T0 fails loud if neither a GGUF nor a safetensors source carries the n-gram table + indexer tensors (a text-only forward without them is NOT Qwen4 parity — the embeddings inject at layer 2).
- Parity bar pre-registered at T0 capture time: the reference capture defines the tolerance; changing it later is a re-pin, never a drift.
- BOUNDARY: squarely in-domain (weights/quant/architectures/loaders). No game/chain coupling.

## Provenance

Model card `Qwen/Qwen4-35B-A3B` (Apache-2.0); catonooka EXL3 packs + nefon engine (research 053 / riir-refine 492, pins there); perence Qwen4-NVFP4 serving evidence (issue 1303); nefon single-card VRAM/RAM posture (19.8 GB @ 8k, `-ngr` host-side n-gram). Filed from research 053's P2 row on the owner's 2026-12-09 ask. Session: zed@m3.
