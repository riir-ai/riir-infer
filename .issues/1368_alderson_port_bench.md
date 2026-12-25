# Issue 1368 — Alderson port + same-box benchmark (encoder + state step, safetensors → Rust)

**Status:** T1–T4 COMPLETE — G1 PASS (T3) + G2 MIXED (T4, Bench 1370, bmo quiet,
preflight PASSED): state step PASS 2.07× FASTER than ORT (0.0343 vs 0.0709 ms p50,
ratio 0.484 ≤ 1 bar), encoder NEGATIVE 6.0–11.8× slower at every shape (falsifier
fired, recorded honestly — MLAS SGEMM beats the generic gemm crate on wide MatMuls;
the laya-tier takeaway: do NOT adopt the Rust encoder on CPU, keep ORT/laya; the
state step COULD serve modellessly). T5 (HISTORY row + teardown) is the residue.
Bench: `.benchmarks/1370_i1368_t4_g2_samebox_ab.md` (committed).
**Claimed:** zed-514a3289@amo, 1798247600, expires 2026-12-26T07:15:00Z
(takeover: owner-directed 2026-12-25 "claim and do this"; original holder zed-7396aa60@m3
stale — bundle pulled m3→amo via tailscale, all three manifest sha256 pins verified
(encoder f99a313d… / state_step 2d261631… / tokenizer 6c8aaa9a…), manifest 378d9586….
Executing box is AMO (builder rig): the port is CPU-only box-agnostic, and the G2 bar is
same-box interleaved (our p50 ≤ ORT-CPU p50) — amo cell, disclosed per bench_preflight.
m3 stays a no-jobs rig per fleet policy.)

**PREMISE CHECK (2026-12-25, first-hand):** the bundle lives at `.raw/alderson/` on m3 (72 MB: `alderson-v1.safetensors` 106 tensors — 57 F16 encoder + 49 F32 core — plus `onnx/{encoder,state_step}.onnx`, `tokenizer.json`, `manifest.json` with sha256 rows). ONNX graph census: encoder 599 nodes / 44 MatMul / 16 LayerNorm / 8 Erf / 8 Softmax, inputs `input_ids[batch,seq] int64` + `attention_mask`, outputs `event_emb[batch,256]` + `base_logit[batch]`; state_step 453 nodes / 19 Gemm / 9 Sigmoid / 5 ReduceL2 / 2 ScatterND, inputs `u_t[256] f_t[28] dt_t state_prev[4,256] z_base_t`, outputs `event_logit entity_logit stage_logits[8] surprise_norm[4] next_state[4,256]`. GOLDEN CAPTURES saved `/tmp/alderson_g_*.npy` (ONNX CPU EP, seed 1368: synthetic ids[1,64] + mask → event_emb[256]/base_logit 4.1546; synthetic state inputs → the five outputs) — the Rust port's G1 oracle is on disk. The safetensors reader substrate EXISTS in-repo (`src/trigger_vote_safetensors.rs` StShardSet/StFile, F16/BF16/F32 exact upcast, zero new deps) — consumed, never forked; `tokenizers` is a NEW dep (the crate tree does not carry it) — the manifest's `vocab`/special tokens and the pre-tokenizer shape decide whether it's needed at all for a Rust tokenizer port (the bytepatch/lm tokenizer precedent).

## Why the GGUF premise is corrected (decision content)

GGUF is a CONTAINER, not a runner. Converting alderson to GGUF buys nothing: riir-infer's GGUF loaders dispatch by arch to LLM forward implementations (Bonsai/ternary/qwen3.8/gemma2/muse_glimmer) — there is no alderson arch, so a converted GGUF would not run anywhere. The real work is authoring the FORWARD, and the safetensors path is strictly simpler than GGUF (direct F16 tensor load, no invented arch keys, the trigger_vote/laya safetensors precedent). The graphs + safetensors were inspected 2026-12-25; the port is fully scoped below.

## What the model is (verified from the bundle at `.raw/alderson/`, working dir for this lane)

- **encoder** (`encoder.onnx` == safetensors `encoder.*`, 17.03M params): 7 pre-LN transformer blocks, hidden 256, 4 heads (fused `Wqkv` [256,768], `Wo` [256,256]), MLP `Wi` [256,768] + `Wo` [768→256], GELU-erf (8× Erf in-graph), max_length 256, fixed buckets [64,128,256], `layer_weights` [7] weighted layer-sum, pool = concat[mean;max;last] → `pool_proj` [256,768] → 256, heads: `binary_head` (base_logit), `taxonomy_head`; embeddings [50368,256] dominate (12.9M).
- **state step** (`state_step.onnx` == safetensors `core.*`, 0.40M params, FP32): gated recurrent step over state `[4,256]` f16 (the 2 KB/entity claim); inputs u_t (event emb 256) + f_t (context features 28) + dt_t + z_base_t; outputs event_logit, entity_logit, stage_logits [8], surprise_norm, next_state; ops = Gemm/Sigmoid/Tanh/Clip/Softplus/ReduceL2/ScatterND — all std.
- **tokenizer**: HF `tokenizer.json` (loads via the `tokenizers` crate — their own dep choice).
- FP16 weights / FP32 compute (their default posture); int8 graph = stretch goal, NOT in scope for G2.
- Manifest thresholds: `default_threshold` −2.9219605922698975, `inline_threshold` −0.06298828125 (logit domain, before calibration).

## Scope of the port

1. `safetensors` loader (F16→F32 dequant at load) + `tokenizers` glue.
2. Encoder forward: embeddings + sinusoidal/fixed pos (Sin/Cos built once in-graph — exact recipe pinned from weights at port time) + 7 blocks + bucketed padding + 3-way pool + heads. ~300–500 LOC.
3. State step forward (FP32, ~150 LOC) + threshold/calibration rows from manifest.
4. Parity harness (python, uv + onnxruntime CPU) dumping ORT reference over a fixture event set.
5. Same-box A/B bench: our Rust forward vs the ORT sessions (batch-1 + batched, all three buckets), optionally aldersond `--bench` (their Rust+ORT binary, built from source, default precision) as a third arm.

## Pre-registered bars (calibration-gate discipline — set BEFORE the port is written)

- **G1 parity**: ≥256 fixture events × buckets {64,128,256}; encoder `event_emb` max-abs ≤ 1e-3 vs ORT; state-step FP32 outputs (event_logit/entity_logit/stage_logits/next_state) ≤ 1e-4 abs; tier argmax identity ≥ 99.9% of fixtures. A miss refuses the bench LOUD (the instrument is indicted, never the model).
- **G2 speed (the actual benchmark)**: same-box interleaved A/B on m3 (bench_preflight PROVENANCE line quoted on every number; quiet window), batch-1 bucket-128: **our p50 ≤ ORT-CPU p50** — falsifier: our port slower ⇒ record NEGATIVE honestly, no spin, no retune. Secondary arms: bucket 64/256, batch 8/32 throughput (ev/s), full-pipeline vs `aldersond --bench` (default precision only).
- **G3**: lane ships as an example/bin behind an opt-in feature or standalone bin — unarmed builds compile to nothing (the G3 house law); no serving-path claim.
- **G4**: alloc census if/when it graduates to a lane crate; example-only first, census optional.
- **What the numbers prove**: Rust-vs-ORT same-box for a 17M-param encoder + 0.4M recurrent step at decision-serving shapes — direct intel for the laya/reflex encoder-serving tier. **What they do NOT prove**: alderson's marketing numbers (1.61 ms / 2,189 ev/s — their box, int8 arm, their harness = provenance only, never headroom), and nothing about LLM league rows.

## Tasks

- [x] T1 port: safetensors loader + tokenizer glue + encoder forward + state step + manifest thresholds (~800–1,000 LOC total, std + `tokenizers` + `safetensors` crate or hand-rolled header parse).
- [x] T2 ORT reference dump: uv onnxruntime harness, fixture events (synthetic + their eval cases), all buckets, outputs + SHA-256 pinned fixture files.
- [x] T3 G1 parity cell (bars above; miss = fix the port, iterate).
- [x] T4 G2 bench cells: interleaved A/B, bench_preflight box state, p50/p99/ev/s tables → `.benchmarks/1370_i1368_t4_g2_samebox_ab.md`.
- [ ] T5 verdict row: PASS/NEGATIVE per bar, honest caveats (FP16-weight tolerance, redaction/syntax-verifier NOT ported — model-forward-only scope), teardown `.raw/alderson` at lane close, bench record + `HISTORY.md` row.
- [ ] Note: bundle lives at `riir-infer/.raw/alderson/` (gitignored; re-downloadable from HF divergentlabs/alderson — Apache-2.0).

## Caveats

Research-preview weights: "manifest schemas and thresholds may change between preview releases" — pin the SHA-256s from `manifest.json` at T1 (encoder `f99a313d…`, state_step `2d261631…`, tokenizer `6c8aaa9a…`).

**T3 recipe corrections (the graph is the truth — the issue's guesses above were wrong and
the port follows the graph):** RoPE is **rotate-half** (θ=160000 table, duplicated
halves) not additive sinusoidal; the MLP is a **GELU-erf gated GLU** (Wi [768,256]:
gate=rows 0..384, up=384..768, Wo [256,384]); `embeddings.norm` IS layer 0's attn norm
(the residual base for block 0 is the LN'd embedding — a second LN there measured 4.2
maxabs on layer-0 attention); attention masks are ADDITIVE: layers {0,3,6} = pad-only
**bidirectional**, layers {1,2,4,5} = pad + symmetric ±64 window (both confirmed
empirically from the graph's mask tensors); `layer_weights` is **pre-softmax** in
safetensors (the graph bakes softmax(lw)); pools = [masked-mean; masked-max;
additive-attention-pool] → pool_proj → GELU → **+ mean residual** → final LN; state
step: scatter-built `M = [1,1,1,keep]`, `S = [1.8,1.8,1.8,1]`, write term is `β·S·M`
(not β·S²), gate = relu(1−|1−βSM|), we = min(w·M, gate), the memory write reads
**un-normed tanh(v)** while the surprise cos reads the L2-normed copy, and next_state is
**per-head interleaved** [208 mem | 48 aux] × 4.
- Their ONNX graph carries fp16-cast plumbing (599 nodes); our port goes safetensors→F32 directly — simpler than the graph, which is exactly why ORT parity is the gate, not graph fidelity.
- The redaction + syntax-verifier pre-model stages are NOT ported (out of model-forward scope; they own no benchmark value for G2's question).
