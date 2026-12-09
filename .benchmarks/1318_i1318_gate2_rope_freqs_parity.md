# Bench 1318 — i1318 gate 2: the `rope_freqs.weight` loader arm vs llama.cpp on the REAL llama-3.2 checkpoint

**Status:** GATE 2 PASS (2026-12-09, zed-glm-m3@m3, m3 laptop) — the armed loader arm is llama.cpp-parity on a real rope-scaled llama3 checkpoint; the discriminator arms prove the factors engage the forward, and the labeled counterfactual refutes the pre-fix inverted op by two orders of magnitude.

## Premise (re-derived from source before the cell)

- The checkpoint: `bartowski/Llama-3.2-1B-Instruct-GGUF` `Llama-3.2-1B-Instruct-Q8_0.gguf`
  (1,321,083,008 bytes, sha256 `432f310a77f4650a88d0fd59ecdd7cebed8d684bafea53cbff0473542964f0c3`,
  staged `~/.raw/i1318_parity/` — m3 only, not a repo file). GGUF v3, 147 tensors,
  arch llama, ctx 131072, n_embd 2048, 32q/8kv heads, head_dim 64 (key_length),
  rope_theta 500000, **`rope_freqs.weight` F32[32] present as a GLOBAL tensor
  (data offset 0)**, no `llama.rope.scaling.*` KVs — the scaling rides ONLY on
  the tensor. Values: 1.0 ×15, then 1.651329, 3.292263, 9.666731, …, 32.0, 32.0
  — the llama3 scaling divisor table (factor 32, low/high freq 1/4, orig 8192).
- The reference semantics, read from the pinned llama.cpp source BEFORE any run:
  - load: `src/models/llama.cpp:66` requests `tn(LLM_TENSOR_ROPE_FREQS, "weight", i)`
    per layer, `TENSOR_NOT_REQUIRED | TENSOR_DUPLICATED`; the name template
    (llama-arch.cpp:538 → gguf-py constants 1816) is the GLOBAL `"rope_freqs"`
    (no `{bid}` placeholder) → the file's global tensor loads once and is
    shared across all 16 layers.
  - kernel: `ggml-cpu/ops.cpp` `ggml_rope_cache_init` — `theta_effective = theta_i / ff[i]`.
  - stored values: all 32 reproduce HF's llama3-scaled `inv_freq` under `theta/ff`
    (unchanged dims 1.0; fully-scaled dims 32.0; interpolation band the reciprocal
    of the blend: 1/0.6056 = 1.6513 = stored). This is the finding that corrected
    the landed arm (`a11b12c7`): the tensor is a DIVISOR, not a multiplier.
- The reference binary: llama.cpp @ b12552 (m3 clone `~/git/llama.cpp`, CPU-only
  build, `llama-debug --save-logits` — saves the LAST position's logits
  (`llama_get_logits_ith(ctx, n-1)`, f32 LE, n_vocab) + the token ids in
  `-prompt.txt`. The ids are fed to my side verbatim — no tokenizer on my side,
  identical tokens by construction. BOS included by the reference tokenizer.
- My side: `examples/i1318_parity_cell.rs` — `load_llama_weights_gguf` (the
  i1318 arm reads the tensor; `build_rope_freq_table` routes to the
  divisor-weighted table), `forward_llama` token-by-token, capture last-position
  logits. Cache `block_size` shrunk to the prompt length (allocation bound only).
  Q/K weights unpermuted at load (`rope::unpermute_interleaved_rows`) → the
  rotate-half rope pairs match HF semantics; the reference (llama.cpp adjacent
  pairs on its own layout) is equivalent by construction.
- Postures: ARMED (checkpoint table) · DISARM (`--disarm`: the plain
  `ForwardContext::new` default — byte-identical to a tensor-less checkpoint) ·
  MULTIPLY (`--multiply`: the labeled PRE-FIX counterfactual, multiply instead
  of divide — never a production posture).

## The cell

Prompts: ASCII-only wikitext2_test prefixes (`p1k` 6000 chars → 1401 tokens,
`p2k` 12000 chars → 2681 tokens; depths pos 1400 / 2680). Reference runs:
`llama-debug -m <gguf> -f <p>.txt --save-logits -c 8192 -b 4096 -ub 2048
--no-warmup -t 8` (the `-b` flags are required ≥ 2681-token prompts — the
default single-batch eval dies in `get_sub_batch` at the 2048 batch cap).

Pre-registered bars (before any comparison ran):
- Parity (ARMED vs ref, both depths): argmax token EQUAL + top-8 overlap ≥ 7/8;
  max|Δ| over the ref top-8 and relative L2 REPORTED (no numeric floor — first
  read on this implementation pair; the drift class is recorded for future
  cells).
- Discriminator (DISARM vs ref at the deep position): deviation clearly above
  the armed row (the scaling's own geometry says the effect concentrates in
  dims 15–17, whose plain-vs-scaled angles differ by several radians at pos
  ≥ 1024; the wrong-world angles are 0.26–11 rad at pos 2680).
- Counterfactual (MULTIPLY vs ref): expected to FAIL the parity bars loudly.

PROVENANCE: correctness cell (parity bars are argmax/overlap — contention- and
timing-immune); m3 under sibling-agent compile load (~4 contenders, CPU ~100%);
GPU untouched; llama.cpp CPU `-t 8`, my side rayon default.

## Results

p1k (1401 tokens, last position 1400):

| arm | argmax | top-8 | max\|Δ\| top-8 | rel L2 |
|---|---|---|---|---|
| ARMED vs ref | 811 = 811 ✓ | 8/8 | 0.194 | 1.41e-2 |

p2k (2681 tokens, last position 2680):

| arm | argmax | top-8 | max\|Δ\| top-8 | rel L2 |
|---|---|---|---|---|
| ARMED vs ref | 2692 = 2692 ✓ | 8/8 | 0.160 | 2.06e-2 |
| DISARM vs ref | 2692 = 2692 ✓ | 7/8 | 0.822 | 1.50e-1 |
| ARMED vs DISARM | = ✓ | 7/8 | 0.834 | 1.47e-1 |
| MULTIPLY vs ref (counterfactual) | **662 ≠ 2692 ✗** | **0/8** | **11.86** | **1.26** |

Reads:
1. **Parity PASS** — the armed arm matches the reference at the argmax/top-8
   level at both depths, drift at the implementation-noise floor (0.16–0.19
   max|Δ| on logits of scale ~16; the two rows agree with each other, which is
   the drift being implementation-order noise, not rope error).
2. **Discriminator PASS** — disarming moves the logits 5.2× (max|Δ| 0.82 vs
   0.16) and 7.3× in rel L2, drops one top-8 member: the tensor's factors
   measurably engage the forward. Engagement in the REFERENCE is implied
   behaviorally: a reference that ignored the tensor would equal my DISARM
   row (it does not — the deltas differ 5×).
3. **Counterfactual REFUTED** — the pre-fix multiply op diverges totally
   (argmax flip, 0/8 top-8, max|Δ| 11.9, rel L2 1.26): the landed `365ca2f3`
   arm would have failed this cell by ~74× the armed drift. The direction
   finding is measured, not just read.

## Cost

Checkpoint fetch 1.25 GB; llama.cpp CPU build (~4 min first build);
4 reference runs + 4 my-side forwards (~72 s + 3×143 s); adjudication inline.
`.raw/i1318_parity/` holds the checkpoint + reference dumps (~2.6 GB — the
checkpoint is re-downloadable at the pinned sha; the reference dumps are
regenerable from the pinned binary + prompt files; both deletable after the
issue closes).

## Gate 2 verdict

- [x] **GATE 2 PASS** — the armed loader arm runs llama.cpp-equal next-token
  logits on a real rope-scaled llama3 checkpoint; the factors engage; the
  pre-fix inverted op is measured-refuted.
- Gate 3 (absent-tensor byte-identity + wrong-length refusal) was already
  covered by the integration fixture; the DISARM row here adds the e2e
  version of the same identity at the parity level.

Residual drift (rel L2 ~1.4–2.1e-2) is the two-implementation f32 noise class
(different matmul orders, Q8_0 dequant both sides) — recorded, not gated; a
tighter bar would need a kernel-level oracle, not a loader-arm gate.
