# Research 076 — Alderson v3.0.0: the graph recipe (Issue 1395 T0)

**Status:** RECORD — read from the graphs before any Rust was written, then confirmed by a numpy mirror
against ONNX Runtime 1.32.0 and by G1 on the port (`1b449516`).
Source: HF `divergentlabs/alderson` at `131183b4703f5b39b4af7fc8013c91186cda61fd` (Apache-2.0).
Port: `src/alderson/encoder_v3.rs`, `src/alderson/onnx_weights.rs`. Predecessor: [Research 072](072_alderson_v1_port_premise.md) (v1).

## Two traps that fail silently

1. **The published safetensors is not the graph's weights.** `alderson-v3.safetensors` holds the encoder in f16;
   `encoder.onnx` holds the same tensors in f32 (only the embedding table is f16 in both). A forward that is
   otherwise exact gives, against ORT over 480 random events:

   | encoder weights from | event_emb max-abs | base_logit max-abs | bar |
   |---|---|---|---|
   | `encoder.onnx` | 3.4e-5 | 5.8e-5 | 1e-3 |
   | `alderson-v3.safetensors` | 3.6e-2 | 6.3e-2 | 1e-3 |

   v1 did not have this: its graph upcasts f16 weights. The port reads v3 from the `.onnx` files, which are also
   the ones the manifest pins by sha256 (the safetensors is not in the manifest at all).
2. **The state step has trained scalars that look like constants.** The v3 graph is v1's graph node for node
   (0 structural differences walking back from all five outputs). The values are not: `base_scale_raw`
   0.28204826 → 0.54132485, `base_bias` −0.2260463 → 0, `mdyn_scale` 0.24132654 → 0.2502649. The v1 port had all
   three hard-coded, plus `log_tau_base` (unchanged). They are read from the bundle now.

## Encoder graph (163 nodes, hand-optimised export)

Inputs `input_ids`, `attention_mask` `[b, s]`; outputs `event_emb [b, 256]`, `base_logit [b]`. Sequences are
zero-padded to a multiple of 4. `pad(x)` below adds −10000 where the mask is 0.

1. **Embed**: gather from the f16 table. No norm, no scaling.
2. **Block 0 attention** on the raw embeddings, no norm: fused `Wqkv`, 4 heads × 64, rotary θ = 160000 over the
   full head (first half pairs with the second; the graph ships 2048-row sin/cos caches), scale 1/8,
   bidirectional, `pad` on keys. Call the un-projected context `a`.
3. **Span merge**, 4 tokens → 1 row. `w = softmax4(h·span_h + b + a·span_a + pad)`. With `mean = Σ w·h` and
   `max = max(h + pad)`: `row = mean + max_mix·(max − mean) + Wo(Σ w·a)`. A span with no real token is zeroed.
4. **Block 0 MLP** on the spans: `x += Wo(gelu(act)·gate)` over `RMSNorm(x)`; `Wi` is `[act 384 ‖ gate 384]`.
5. **Three pre-norm blocks** over the spans, same shapes, rotary position = the span's first token (0, 4, 8, …).
6. **Fuse**: `0.172·out(upper0) + 0.148·out(upper1) + 0.680·RMSNorm(out(upper2))`. The weights are already
   softmaxed in the graph; safetensors holds the pre-softmax row.
7. **Pool** over real spans: mean, max, and `softmax(tanh(x·U + b)·v + b)` attention; concat → `pool_proj` → GELU
   → `+ mean` → LayerNorm with bias → `event_emb`.
8. **Score**: `binary_head(e) + W₂·silu(W₀·e + b₀) + b₂`.

Unlike v1: norms are RMSNorm (no mean subtraction, eps 1e-5) except the final one; GELU is the tanh form; the pad
value is −10000 rather than `f32::MIN`; no ±64 window; no embedding norm; no taxonomy head.

The issue inferred from tensor names that block 0 was an ordinary block with odd naming. It is the span merge.

## What the port does differently from the graph, with the same output

- **Trailing pads are dropped before block 0.** A masked key gets weight `e^−10000`, exactly 0 in f32, and an
  all-pad span is zeroed and masked. The gate test asserts bit-identical outputs across buckets 32–256.
- GELU is computed as `x / (1 + e^(−2y))`, which equals `0.5·x·(1 + tanh y)`.

## Bundle notes

- Schema `alderson.v2` covers 2.0.0 and 3.0.0. Dispatch is on schema + version + both graph shas.
- 2.0.0 has v1's tensor names and shapes with retrained values. It would probably load through the v1 path now
  that the scalars come from the bundle, but nobody has checked its graph or its parity, so it is refused.
- Fixture: `scripts/alderson_v3_fixture.py` rebuilds `tests/fixtures/alderson_v3_g1_fixture.bin` byte for byte
  (sha256 `ee8c0694…`, two runs, ORT 1.32.0, arm64 macOS).
