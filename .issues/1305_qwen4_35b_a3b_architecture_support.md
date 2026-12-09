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

## T0 census record (2026-12-09, zed-55378f18@amo — lease `7f08960f`, expires 2026-12-11T20:20:26Z)

**Method:** HF API + `raw` fetches only (config.json, safetensors index, READMEs) — no weight download; every fact below pinned at source this session. Local caches: `/tmp/qwen4_config.json` (official `Qwen/Qwen4-35B-A3B` @ sha `c93e56b88723`, Apache-2.0), `/tmp/q4_exl3_index.json` (catonooka stock pack's `model.safetensors.index.json`), `/tmp/q4_gguf_readme.md`.

**Weight sources enumerated:**

| Source | Repo | Shape | Notes |
|---|---|---|---|
| Official BF16 | `Qwen/Qwen4-35B-A3B` @ `c93e56b88723` | 33 safetensors shards, config.json + tokenizer-compat/ | Apache-2.0; the parity reference for T3 |
| EXL3 stock | `catonooka/Qwen4-35B-A3B-EXL3-4.0bpw` | 3 shards 20.9 GB + **`ngram_embedding.safetensors` 10.56 GB (SEPARATE file)** + `quantization_config.json` 40.5 MB | `mul1` codebook (covered by the verified `exl3.rs` marker path); `lm_head` EXL3-quantized here |
| EXL3 Heretic | `catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw` (+ `-HyperFold` adapter twin) | same shape | the nefon campaign's packs (research 053 §EXL3 state) |
| GGUF | `unsloth/Qwen4-35B-A3B-GGUF` | BF16 3-shard ~112 GB + full UD ladder (IQ1_S → Q8_0) + **`MTP/` dir**: `mtp-*.gguf` 5 quants + `dflash-*` Q4_K_M/Q8_0 draft heads | K-quant family (not trellis); MTP optional — "every quant already has an MTP layer built in"; n-gram = "Engram", swappable + SSD-offloadable upstream |

**Config decode (official text_config, every issue-table row confirmed + corrections):** 40 layers, `layer_types` = 3×`linear_attention`+1×`full_attention` repeating (interval 4) = the 10×(3 GDN→MoE)+1×(QSA→MoE) plan; GDN 32V/16QK×128, conv 4 (matches the deltanet substrate geometry); QSA 16Q/2KV×256, partial RoPE 0.25 (64/256 dims), mrope interleaved sections [11,11,10], theta 1e7; **QSA indexer: `indexer_n_heads 4`, `indexer_kv_heads 1`, `indexer_head_dim 128`, `indexer_budget 2048` tokens, `indexer_compress_ratio 4`** (= 512 selected tokens — the issue's "budget 512 blocks" restated in the config's own units); MoE 256/8+1 shared, expert intermediate 512, `router_aux_loss_coef 1e-3`; **gated residual: `hc_count 4`, `hc_lowrank 256`** (issue table confirmed); **n-gram: `ngram_size 3` = TRI-grams (issue said bigrams/trigrams — the config is explicit), base vocab 10,000,000, `heads_per_ngram 8`, `split_ngram_parts 128`, `make_ngram_vocab_size_divisible_by 512`, injection at `ple_layer_ids [2]`** with `ple_embed_dim 2048`, `ple_conv_kernel_size 4`; MTP `mtp.num_hidden_layers 1`, `hybrid true`, `mtp_use_dedicated_embeddings false`, rope_theta 1e7; **`output_gate_type: sigmoid`**; **`mamba_ssm_dtype: float32`** (the state-canonical f32 law matches our substrate); `rms_norm_eps 1e-6`; vocab 248,320; context 1,048,576; `tie_word_embeddings false`. Vision: `vision_config` present (BF16 in packs) — DEFER per the issue.

**Tensor names pinned (EXL3 pack, 128,018 tensors, `model.language_model.layers.{0..39}.*`):**
- GDN (`linear_attn.*`, ×30): `in_proj_qkv` + `in_proj_z` + `out_proj` each as the EXL3 4-file group (`mul1`/`suh`/`svh`/`trellis`), plus plain `.weight` for `in_proj_a`/`in_proj_b` (small gate projections), `A_log`, `dt_bias`, `conv1d.weight`, `norm.weight`
- QSA (`self_attn.*`, ×10): `q_proj`/`k_proj`/`v_proj`/`o_proj` (EXL3 group) + `q_norm`/`k_norm` + **indexer: `indexer.index_qk_proj` (EXL3 group) + `indexer.q_layernorm`/`k_layernorm`** — the new module
- MoE (×40): `mlp.gate.weight`, `mlp.shared_expert_gate.weight`, `shared_expert.{gate,up,down}_proj` (EXL3 group), 256 × `experts.{i}.{gate,up,down}_proj` (EXL3 group)
- Gated residual: root `hyper_connection_mixer.{hc_norm, input_mix_weight_down, input_mix_weight_up}` + per-layer `attn_hyper_connection.*` and `mlp_hyper_connection.*` (×40 each, 4 tensors: `block_inject_weight`, `hc_norm`, `input_mix_weight_{down,up}`) — the hc_count 4 / hc_lowrank 256 machinery
- **PLE / n-gram injection (×1, layer 2 only): `ple.{conv1d, key_proj, value_proj, norm_conv, norm_key, norm_query}`** — the hashed-table read path + keyed projections live in ONE module
- Vision `model.visual.*` (BF16, ~1.4 GB across 28 blocks) — defer; `lm_head` EXL3 group; `model.language_model.embed_tokens.weight` BF16

**N-gram table shape:** the SEPARATE `ngram_embedding.safetensors` 10.56 GB file — its internal tensor names/shapes are the one residual probe (safetensors header = first ~64 KB via HTTP Range; recipe recorded, not yet run — the 10.56 GB download is T1's loader work, not T0's).

**First-lane choice: EXL3 safetensors first.** Reason: (1) the format substrate is ALREADY verified in-tree — `src/quant/exl3.rs` CPU reference + `exl3_pack.rs` + `exl3_dequant_cubecl.rs` GPU dequant with the `mul1`/`mcg` markers verified and the catonooka packs confirmed `mul1` (research 053 §EXL3 state, this session re-read) — so the marginal format work over a GGUF lane is zero-to-negative, while the GGUF lane adds the full K-quant dequant mapping on top of the SAME new forward; (2) the proven serving packs and the issue-1303 specdec intel were measured ON EXL3 — lane adjacency makes that intel executable directly; (3) the n-gram table ships as its own file, giving the clean mmap-never-eager split our RAM posture law wants without GGUF-header surgery. Counterweights recorded honestly: llama.cpp/unsloth GGUF support is battle-tested upstream with a wider quant ladder + separately-shipped MTP draft heads (measured acceptance 0.85/0.68/0.54, mean 3.07, 1.63× on B200 — upstream provenance) — the GGUF lane stays the named fallback, and T1's loader work above the dequant layer is format-agnostic.

**T0 falsifier check:** PASSED — both a GGUF and a safetensors source carry the n-gram table (10.56 GB EXL3 sidecar file; GGUF "Engram" embedded/offloadable per unsloth README) + the indexer tensors (`indexer.index_qk_proj` in every full_attention layer). A text-only forward without them would NOT be parity — both halves confirmed present.


- [x] T0 census: enumerate weight sources — GGUF (llama.cpp supports Qwen4 per the card; unsloth/official conversions) vs EXL3 safetensors (catonooka packs: experts 4.0 / trunk 6 / head 6 / MTP 4 / vision+embedding BF16, mul1 codebook). Probe headers (`scripts/plan402_gguf_probe.py` pattern / config.json), pin tensor names + shapes for BOTH the n-gram table and the QSA indexer; record the first-lane choice (GGUF loader path vs EXL3 safetensors path) with a one-paragraph reason.
- [x] T1 loader/config (2026-12-10, zed-55378f18@amo): `src/qwen4_moe/{mod,ngram}.rs` behind the opt-in `qwen4_moe` feature (implies `exl3`) — (1) the strict config.json decode (`Qwen4MoeConfig`, every field typed, refusals name the key; the interval↔layer_types consistency law, the mrope section-sum law, the 1-based PLE law, `attention_bias true`/non-sigmoid/non-f32-ssm refused until a pack asks); (2) the layer plan derived from the config's OWN `layer_types` (30 GDN + 10 QSA asserted); (3) the n-gram table reader `NgramTable` — mmap-never-eager over the `exl3_ngram_trellis` sidecar, format law (version/K/codebook), suffix-resolved small tensors, contiguous-shard layout check, the pinned row codec (LSB-first symbols → 16-bit state stack → the in-tree `Cb2Mul1` codebook × f16 scale + per-head f16 bias) and the pinned eos-segmented hash (u64 wrap mul/xor, `rem_euclid` per-head prime sizes + offsets — consumed from the pack author's own engine exllamav3 @ dev, verified numerically against BOTH their torch codec and their CUDA kernel transcription pre-landing). **REAL-FILE probe** (throwaway example over a layout-faithful stub of the actual 10.56 GB sidecar: real header + real small tensors): PASS — and it caught two loader laws the synth fixture missed (model-prefixed tensor names → the suffix-resolution fix; per-head sizes are the next PRIME after base + 37·h summing to 160,003,086 < 160,003,584 rows — the 498-row tail is shard padding, head ranges disjoint-not-tiling, folded into the docs). Gates: lib 7 (`qwen4` filter) + `tests/i1305_qwen4_config_gates` 13 (the verbatim official config.json golden + the refusal battery + the config↔table geometry handshake); clippy `-D warnings` at the qwen4_moe all-targets posture AND default-off; required-features row + test-gate row (floor 13) in the same commit.
- [x] T2 CPU reference forward (2026-12-10, zed-55378f18@amo lease continuation): `src/qwen4_moe/{forward,qsa,ple}.rs` behind the same `qwen4_moe` feature (now implies `deltanet_inference` — the GDN body composes the deltanet lane's PUBLIC kernels `causal_conv1d_update` + `gated_deltanet_step_par_inplace`). Transcription authority HF `modeling_qwen4_moe.py` (fetched 2026-12-10), cross-checked at every family-scoped divergence against the pack author's engine (exllamav3): (1) the model decode loop — embed → hc-4 stream stack → 40 layers (PLE ahead of the attention site on its block; gated-residual mix + 2σ re-injection against the RAW streams at both sites; combine-less final mixer) → lm_head; (2) the GDN flavor's TWO deltas vs the qwen35 substrate — SIGMOID output gate (`output_gate_type=sigmoid` → HF `ACT2FN["sigmoid"]`; the substrate hard-codes silu) and REPEAT-INTERLEAVE head expansion (HF `repeat_interleave`, confirmed in exllamav3 `gdn.cu:553 k_head = head/group` — the substrate's tiled `expand_l2_normalized_heads_into` is Issue-594/llama.cpp law and stays untouched) + the eps'd FLA-form QK l2norm; (3) QSA — fused per-head `[q|gate]`, 1-centered q/k norms, partial rope (mrope collapses text-only), the indexer (raw keys cached un-normed/un-roped; complete blocks pooled fp32-mean → 1-centered norm → group-start rope; relu(q·k) summed over heads / √128; top budget/ratio groups + the always-selected incomplete tail), GQA over the selected window; (4) MoE — f32 softmax router, lowest-index tie law, `norm_topk_prob` renorm (the transformers class default `true`, absent from the saved config), ascending-expert accumulation, sigmoid-gated shared expert; (5) PLE — T1's hash + mmap reader consumed, key/value projections, group norms, the sign·sqrt clamp gate, the dilated depthwise conv (kernel 4 × dilation ngram_size, silu, 9-per-channel window). Bounded decode state (Issue-929), steps alloc-free after construction. Gates: `tests/i1305_qwen4_forward_gates` 8/8 (validate + 4 refusal arms, bit determinism, reset identity, bounded refusal, PLE ring, selection identity + budget cap) over a fixture decoded through the STRICT T1 decoder + a synthetic trellis side table; in-module laws 9 (interleave-vs-tile, tie law, 1-centered norm, hc hand case, MoE renorm/routing, rope convention, block pooling, conv hand case ×2); lib 424; clippy `-D warnings` both postures; test-gate row floor 8 canary-proven. En-route catch: an o_proj matvec folded the wrong cols (q_dim not hidden) — fixtures made it loud pre-landing. Scope: batch-1 sequential decode; prefill chunk + the GPU arms are T4's legs.
- [ ] T3 quality gates: G1 parity pins vs an upstream capture (bit-exact at the reference posture; quant-band tolerance only for quantized-only fixtures, disclosed per-family); long-context sanity at the budget boundary (2048-token indexer budget).
- [ ] T4 GPU arms (Metal + CUDA): after the CPU reference pins; reuse q8kv/GDN/MoE kernels where geometry matches; new QSA kernels are their own cells.
- [ ] T5 optional: MTP head consumption (plan-639 machinery exists); vision encoder — DEFER (file separately if a consumer appears).

## Falsifiers / gates

- T0 fails loud if neither a GGUF nor a safetensors source carries the n-gram table + indexer tensors (a text-only forward without them is NOT Qwen4 parity — the embeddings inject at layer 2).
- Parity bar pre-registered at T0 capture time: the reference capture defines the tolerance; changing it later is a re-pin, never a drift.
- BOUNDARY: squarely in-domain (weights/quant/architectures/loaders). No game/chain coupling.

## Provenance

Model card `Qwen/Qwen4-35B-A3B` (Apache-2.0); catonooka EXL3 packs + nefon engine (research 053 / riir-refine 492, pins there); perence Qwen4-NVFP4 serving evidence (issue 1303); nefon single-card VRAM/RAM posture (19.8 GB @ 8k, `-ngr` host-side n-gram). Filed from research 053's P2 row on the owner's 2026-12-09 ask. Session: zed@m3.
