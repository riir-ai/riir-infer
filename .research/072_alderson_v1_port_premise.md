# Research 072 — Alderson v1 port premise: the ONNX graph facts (Issue 1368 T0)

**Status:** RECORD — T0 premise work for the 1368 port lane (claimed zed-7396aa60@m3, exp 2026-12-26T04:30Z). The bundle: `.raw/alderson/` on m3 (72 MB; alderson-v1.safetensors + onnx/{encoder,state_step}.onnx + tokenizer.json + manifest.json with per-file sha256). Numbering note: 069/070/071 were already allocated (069 twice — the Racine note holds the dir slot by first-allocation; 071 landed while this T0 ran) — this note takes 072.

## Encoder graph (encoder.onnx, 599 nodes)

- **Backbone:** 7 pre-LN transformer blocks, hidden 256, 4 heads (head_dim 64). Per layer: `attn_norm` LN → fused `Wqkv` [768,256] → split q/k/v [B,S,4,64] → **NeoX-style rotate-half rotary over the FULL 64 head dims** (inv_freq = 400^(−i/16), i in 0..31 — measured from the graph's rotary constant: `inv_freq[1] = 0.68765604 = 400^(−1/16)` exactly; NOT the 10000 default) → masked softmax attention (scale 1/8) → `Wo` → residual → `mlp_norm` LN → `Wi` [768,256] → **GELU-erf** (8× Erf in-graph) → `Wo(mlp)` [256,384] → residual. LN eps 1e-5, axis −1, weight-only (no bias).
- **Embeddings:** `tok_embeddings` [50368,256] F16 → LN(`embeddings.norm`) → backbone (positional = the in-graph rotary only; the Sin/Cos are the rotary tables, no additive positional embedding).
- **Pool (after `final_norm`):** Bahdanau additive attention — `attn_u` [256→128] F16 (upcast in-graph) → tanh → `attn_v` [128→1] F32 → mask-aware softmax over positions → the weights multiply hidden → **pool = concat[attention-weighted mean (Div-normalized), masked ReduceMax, masked ReduceSum]** → [768] → `pool_proj` [768→256] → GELU-erf → LN(`/norm`) → **event_emb** [256]; `binary_head` [1×256] Gemm → **base_logit**.
- **Heads:** `binary_head` [1,256]+bias; `taxonomy_head` [17,256]+bias (17-class taxonomy; the F32 `core.*` tensors belong to state_step, not the encoder).
- Outputs: `event_emb [batch,256] f32`, `base_logit [batch] f32`. Inputs: `input_ids [b,s] int64`, `attention_mask [b,s] int64`.

## State step graph (state_step.onnx, 453 nodes)

- Inputs: `u_t [b,256] f32` (the event emb), `f_t [b,28] f32` (context features), `dt_t [b] f32`, `state_prev [b,4,256] f32`, `z_base_t [b] f32`.
- Outputs: `event_logit`, `entity_logit`, `stage_logits [8]`, `surprise_norm [4]`, `next_state [4,256]`.
- Ops census: 19 Gemm, 9 Sigmoid, 4 Tanh, 5 ReduceL2, 2 ScatterND (the per-head state write-back), 3 LayerNorm, FiLM (`film.net` over f_t 28→128→512 + norm), `fuse` [533→224→128] (533 = 256 u + 28 f + dt + head slice joins), `q_proj`/`k_proj` [64,285], 4 heads × 256 state, gates (`chain_gate_head`/`chain_delta_head`/`event_refine_head`/`out_gate_proj`/`reg2_*`), `log_tau_base [4]`, `mdyn_scale`, Clip-bounded updates, Softplus, Erf (×4 — gelu again).

## Goldens (the G1 oracle, on disk)

ONNX CPU EP, seed 1368 synthetic inputs, byte-deterministic (re-run max-abs-diff 0.0):
- `/tmp/alderson_g_ids.npy` + `_mask.npy` [1,64] → `event_emb` [256] (`_emb.npy`, ‖·‖=15.99), `base_logit` 4.1546445.
- `/tmp/alderson_g_state_in.npy` [1,4,256] + `_u.npy` + `_f.npy` (dt 0.5, z_base 0.7) → `event_logit` 2.0153, `entity_logit` 2.5549, `stage_logits` [8], `surprise_norm` [4], `next_state` [4,256].
- ⚠ /tmp is session-scoped — the goldens re-capture with the same seed + the recipe above (the capture code is the 1368 issue's premise block + this note); a durable copy rides the port's fixture commit.

## Port facts settled by T0

1. **GGUF conversion buys nothing** — confirmed: no alderson arch in the loader dispatch; the forward is the work (the issue's premise stands).
2. **The safetensors reader is in-repo** (`src/trigger_vote_safetensors.rs` StShardSet/StFile — F16 exact upcast, zero new deps) — consumed, never forked; the module sits behind `readout_screen` at `pub mod`, so the port either rides that feature or lifts the reader to a shared spot — the plan-time choice (the P43 required-features row rides the landing either way).
3. **`tokenizers` is a NEW dep** (the crate tree does not carry it) — the tokenizer-port decision waits for the vocab shape (the bytepatch/lm tokenizer precedent); the encoder's ids are the only tokenizer-consumer surface.
4. **Rotary base = 400, full head-dim (64) rotate-half** — measured from the graph constant, not assumed (the muse rope finding's lesson: verify the pairing at source).
5. **No int8 arm in scope** (the manifest lists `encoder_int8.onnx` sha but the file is absent from the bundle; G2 = FP16-weights/FP32-compute posture only).
6. **m3 box-legal**: encoder ≈17M params F16 ≈ 34 MB + core 0.4M — the G2 same-box bench is an m3 cell (sub-second per forward expected), no rig needed; the G1 parity gate re-runs the saved goldens.
