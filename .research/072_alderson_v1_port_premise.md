# Research 072 — Alderson v1 port premise: the ONNX graph facts (Issue 1368 T0)

**Status:** RECORD — the 1368 port lane CLOSED (T1–T5, zed-514a3289@amo, 2026-12-25; issue 1368 kept inline with the lease closed). This note was the T0 premise work (claimed zed-7396aa60@m3, YIELDED to the owner-directed takeover — the rotary-θ correction below is the lane's correction of MY two-point fit, recorded here so no future lane inherits it). The bundle: `.raw/alderson/` on m3 (72 MB; alderson-v1.safetensors + onnx/{encoder,state_step}.onnx + tokenizer.json + manifest.json with per-file sha256). Numbering note: 069/070/071 were already allocated (069 twice — the Racine note holds the dir slot by first-allocation; 071 landed while this T0 ran) — this note takes 072.

## Encoder graph (encoder.onnx, 599 nodes)

- **Backbone:** 7 pre-LN transformer blocks, hidden 256, 4 heads (head_dim 64). Per layer: `attn_norm` LN → fused `Wqkv` [768,256] → split q/k/v [B,S,4,64] → **NeoX-style rotate-half rotary over the FULL 64 head dims** (θ = 160000, inv_freq[i] = θ^(−i/32) — CORRECTED by the port lane's 32-point formula gate `rope_table_matches_theta_formula`, all 32 constants within 1e-5; this note's ORIGINAL fit said base 400 from a TWO-POINT fit (inv_freq[1] = 0.68766 = 400^(−1/16) = 160000^(−1/32) coincide at i=1, diverge at i≥2) — the under-constrained-fit lesson, the committed gate is the authority) → masked softmax attention (scale 1/8) → `Wo` → residual → `mlp_norm` LN → `Wi` [768,256] → **GELU-erf** (8× Erf in-graph) → `Wo(mlp)` [256,384] → residual. LN eps 1e-5, axis −1, weight-only (no bias). LANE ADDITIONS (the T1–T5 close, issue 1368): `layer_weights` is PRE-softmax in safetensors (the graph bakes softmax); layers {0,3,6} carry pad-only bidirectional masks vs {1,2,4,5} the ±64 window (additive masks); `embeddings.norm` IS layer 0's attn norm (a second LN measured 4.2 maxabs = wrong); the state write reads UN-normed tanh(v) while the surprise cos reads the normed copy.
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

## Port facts settled by T0 — RESOLVED BY THE LANDED PORT (zed-514a3289@amo, T1–T5 CLOSED 2026-12-25)

1. **GGUF conversion buys nothing** — confirmed: no alderson arch in the loader dispatch; the forward is the work (the issue's premise stands; landed as the flat f32 CPU forward `src/alderson.rs`, feature `alderson_port`).
2. **The safetensors reader is in-repo** (`src/trigger_vote_safetensors.rs` StShardSet/StFile — F16 exact upcast, zero new deps) — CONSUMED via `alderson_port` implying `readout_screen` (reader consumed never forked, nothing lifted — the landed choice).
3. **`tokenizers` was NOT a new dep** — already in the tree at 0.22 via the clef lane (the landed choice; my "new dep" read was stale).
4. **Rotary θ = 160000** (my 400 was a two-point-fit error, corrected above).
5. **No int8 arm in scope** — confirmed (the manifest lists `encoder_int8.onnx` sha but the file is absent; G2 = FP16-weights/FP32-compute posture only).
6. **Verdict of record (Bench 1370, bmo quiet)**: G1 parity PASS ~50× margin (encoder 2.12e-5, state 2.4e-6 vs bars 1e-3/1e-4, committed fixture `tests/fixtures/alderson_g1_fixture.bin`); G2 MIXED — state step 2.07× FASTER than ORT (0.0343 vs 0.0709 ms p50), encoder 5.95–11.77× SLOWER at every shape (MLAS SGEMM vs generic gemm on wide MatMuls) — recorded honestly, no retune. Full record: `.issues/1368_alderson_port_bench.md` (kept inline, the 1183/1352 precedent) + HISTORY 2026-12-25 row.
