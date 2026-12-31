# riir-infer — boundary contract

> The single source of truth for what may live in and depend on this repo.
> Audited by the workspace boundary tooling (it reads this file; findings
> are contract violations or contract rot). Cross-repo rules LINK to their
> one canonical home — never copied.
>
> Drift ledger — Disposition: `fixable` | `owner-call` | `by-design`.
> `fixable`/`owner-call` rows REQUIRE an open issue (row ⟺ open issue); a
> `by-design` row cites the decision record instead. Issue closes → row removed
> in the same commit.

## Owns

**The LLM inference substrate** — everything a model-based inference engine
needs BELOW the engine:

- `riir-infer-core` (crate, repo root): GGUF + safetensors weight loading,
  the quantization zoo (q2k → q8kv, q2_0 ternary, PTQ/TurboQuant, EXL3
  trellis — multi-shard zero-copy pack reader + CPU reference + bit-identical
  fast arm, opt-in `exl3`, Issue 001), model
  architectures (gemma / llama / ternary / wall layers, deltanet,
  transformer, rope, dflash speculative types), SIMD helpers, CPU reference
  paths, and the flat LSA bucket-indexer substrate (opt-in `lsa_bucket`,
  Plan 627 Phase 4 — the pinned Prefrontal-AI oracle transcription @
  `906be195…` Apache-2.0: index space, 4:1 pooling, Gram-Ward buckets,
  centroid cache, flat threshold top-k; zero production call sites —
  seat wiring is weights-gated; zero new deps). NO cognition, NO training,
  NO game/chain semantics.
- `riir-infer-gpu` (crate, `crates/riir-infer-gpu`): the GPU runtime +
  kernel layer — device context, buffer helpers, the pool-poison
  detector, the CubeCL runtime, the persistent weight-buffer cache, the
  CubeCL transpose kernel (`transpose_cubecl.rs`; the former raw-wgpu
  `gpu_transpose` was deleted 2026-09-28, Issue 017 / owner-gate D7),
  the adapter VRAM probe, and the
  EXL3 trellis GPU dequant kernels (feature `exl3_gpu`; decode bit-exact
  vs the CPU reference, block-Hadamard gated in the FMA-contraction
  class — Issue 001 T7b). The crate also owns the **promoted serving
  posture contract** (Issue 1151): the `production` aggregate feature is
  the ONE home of the GOAT-passed serving rungs — joining it is the
  promotion act, consumers forward one name, `production_posture.rs`
  mirrors it as data and a consumer-side floor test reds on drift.
  The
  kernel-set migration from the engine's GPU layer is ongoing (tracked
  in the private workspace campaign that carved this repo).
- `riir-infer-laya` (crate, `crates/riir-infer-laya`): the pinned-checkpoint
  encoder lane — the Python-JSON byte writer (ungated, one DRY home), the
  tokenizer / config / weights (locate → verify → download) substrate, the
  answer envelopes, the temperature law + script detector, and the
  flat-`Vec<f32>` forward with its three backends: CPU (`gemm`), the macOS
  Metal MSL family (target-scoped, feature `laya-riir-metal`), and the
  CUDA family (target-scoped non-macOS, feature `laya-riir-cuda`, `.issues/002`).
  Everything except the writer sits behind `laya-riir`. The lane is a faithful port
  of a pinned reference; the consumer-side parity gate is its correctness
  authority.
- `riir-infer-ane` (crate, `crates/riir-infer-ane`): the SHARED Core ML /
  Apple Neural Engine host (plan 619 T1.0) — artifact digest + verify +
  staging (blake3-dir-v1, the count/byte/digest walls), the
  content-addressed `.mlmodelc` compile cache (per-lane env + default
  subtree, existing bundles stay hit), `MLModel` load with compute units +
  `functionName` (multi-function packages) + the load-time compute-plan
  walk, and the zero-copy `MLMultiArray` predict helpers. macOS-only by
  contract — off-macOS a documented stub resolving zero deps (never a
  dep-tree failure). Zero Core ML machinery outside this crate:
  `riir-infer-laya`'s `laya-riir-ane` feature consumes it (path dep, the
  lane keeps the manifest schema + table postures + gather math), and
  plan 619's `riir-infer-clef` consumes the same host (its `clef-ane`
  feature — one home, never a second copy).
- `riir-infer-audio` also owns opt-in `tts` system speech serving through macOS AVSpeech, with OS playback and no model training or DSP.
- `riir-infer-audio` (crate, `crates/riir-infer-audio`): AUDIO (lane-widening,
  `.issues/015` T0 / owner-gate D8) — audio model LOADERS + streaming serving
  state for published CoreML bundles (silero-vad first) ON the shared
  `riir-infer-ane` host (one home, never a second copy of the CoreML
  machinery; feature `vad-ane`, opt-in, never a default, never wasm32 —
  default build compiles EMPTY, the clef-ane posture; off-macOS the lane
  cfg's out). The domain test already fits (audio loaders are loaders; the
  ANE substrate to run them ships here). Loader/serving-scoped only: no
  audio DSP algorithm work, no ASR/TTS model TRAINING, no
  cognition/perception wiring — those stay fenced.
- `riir-infer-dist` (crate, `crates/riir-infer-dist`): the multi-host
  pipeline lane (lane-widening, Proposal 042 D1-a / Plan 623 Phase 2) — the
  std-only authenticated frame transport (TCP now, RDMA via `extern "C"`
  dlopen after D2), the layer-range stage runtime over the core
  `multi_host` substrate, and the stage planner. Collective/transport for
  INFERENCE only (the ggml-rpc-inside-ggml / mlx.distributed-inside-mlx
  precedent): no async runtime, no RPC surface, no game/chain networking
  (riir-ai `riir-net` keeps that), zero foreign `riir-*` deps, new deps
  limited to `blake3` (already a core dep). Opt-in as a whole crate, never
  a default of any consumer.
- `riir-infer-clef` (crate, `crates/riir-infer-clef`): the clef-text
  decision lane (plan 619) — seat clef-text-0.6b (Apache-2.0) as an
  in-process ANE lane ON the shared `riir-infer-ane` host (multi-
  function `functionName("L{bucket}")` packages + the decoder→head
  two-graph pipeline). Feature `clef-ane`, opt-in, never a default,
  never wasm32; default build compiles EMPTY; off-macOS the lane
  cfg's out (the host stub resolves nothing). The fidelity authority
  is the frozen-capture parity gate (plan 619 T2.2); every promotion
  beyond opt-in is owner-gated.
- `riir-infer-fm` (crate, `crates/riir-infer-fm`): Apple's on-device
  FoundationModels LLM as a local one-shot responder (`.issues/1299`,
  riir-react Proposal 001 T8.2): `availability()` + `FmResponder::respond(
  prompt, max_tokens, deadline)` with typed refusals (`Unavailable`,
  `Busy`, `DeadlineExceeded`, ...). Model INFERENCE through the OS model,
  no weights shipped. Feature `apple-fm`, opt-in, never a default, never
  wasm32; default and non-macOS builds compile the same typed API over a
  stub answering `Unavailable(NotBuilt)`. Hint grammar, ladder policy and
  the `HintProvider` impl stay in the consumer (riir-react).
- `riir-infer-bytepatch` (crate, `crates/riir-infer-bytepatch`, issue 1330, Proposal
  067 Part C C4, LANDED 2026-12-14): the byte-patch LM RUNTIME half — fixed 3-byte-patch forward,
  the shared numeric kernel core (GEMM/GEMV arms, layernorm, GELU, masked softmax), both
  frozen-port heads (Pixel chain-rule head + the PixelOmni decoder), CPD and MegaByte
  forward paths, incremental KV generation for Omni and Pixel with session packing
  and the full-forward reference, the UTF-8
  constrained-decode mask, the slot-copy check, and the BLAKE3-pinned checkpoint-artifact intake
  (typed refusal on mismatch, byte-identical demote when absent). **Zero deps beyond std** — the
  frozen ports' law, kept (wasm32 check clean on the scalar paths). The TRAINER half is NOT here
  (riir-train Issue 742 owns backward/optimizers/checkpoints and consumes this crate's forward
  kernels one-way). Provenance: pixel-rs @ `6a8ae41` + pixel-omni-rs @ `842a650` (frozen
  reference reproductions, never edited post-freeze); bit-parity goldens committed under
  `tests/fixtures/` (recorded from the ports at their pins, `tests/parity_goldens.rs` replays
  bit-exactly — logits, bpb, greedy decodes, omni scores/generation/checkpoint bytes). The two
  ports carry different softmax reductions; the runtime carries BOTH spellings and each surface
  calls its port's (`kernels::softmax_row` pixel/shared-eval, `kernels::softmax_row_omni` Omni).
- Planned (owner-directed, tracked in the private workspace): the
  remaining SEAM residues of the GPU kernel migration re-homing with their
  consumers.

**Domain test:** is this **model-based inference substrate** (weights,
quant, architectures, kernels, loaders — upstream of every engine and game
concern)? NO → it belongs in another repo; file there.

**Hard fences (never move here):** cognition/emotion/perception code,
game logic or vocabulary, chain/consensus, routing policy, trained weights
or checkpoints (this repo ships LOADERS, not weights).

## Does not own

| Concern | Correct home |
|---|---|
| Cognition runtimes / engine orchestration | the engine layer (private workspace repo) |
| Training (LoRA SFT, GRPO, optimizers, backprop) | the training repo (private workspace repo) |
| Engine-consumed game substrate (KV cache policy beyond loader types, routing) | the engine layer (private workspace repo) |
| Modelless decision engine / arena | the decision-engine repo (private workspace repo) |
| Trained checkpoints (.gguf artifacts) | the training repo's data tree (private) |

## May depend on

| Crate | Location | Condition |
|---|---|---|
| katgpt-core | `../katgpt-rs/crates/katgpt-core` | non-optional (public upstream) |
| katgpt-types | `../katgpt-rs/crates/katgpt-types` | non-optional (public upstream; the `act_aware_fit` enum home — katgpt-core forwards the feature, not the type) |
| katgpt-transformer / katgpt-speculative / katgpt-forward | `../katgpt-rs/crates/*` | non-optional (public upstream; transformer `default-features = false`) |
| katgpt-quant / katgpt-attn | `../katgpt-rs/crates/*` | optional (`turboquant` / `flashmemory_gqa` / `glm5_forward` / `glm5_kda` / `glm5_mhc` — `glm5_forward` unlocks `katgpt-attn/mla_attention` for the plan-627 glm5 DSA CPU-reference lane; `glm5_kda` unlocks `katgpt-attn/gdn2_attention` for the plan-627 T4a glm5 KDA seat; `glm5_mhc` unlocks `katgpt-attn/mhc` for the plan-627 T4b glm5 hyper-connection seat — the KDA/mHC vocabulary is consumed, never forked) |
| katgpt-transformer | `../katgpt-rs/crates/katgpt-transformer` | non-optional, default-features OFF (`glm5_moe` forwards `transformer_moe` for the plan-627 T5 glm5 MoE seat — the router/expert vocabulary is consumed, never forked; the default build never resolves the feature's module code paths) |
| katgpt-kv | `../katgpt-rs/crates/katgpt-kv` | optional, default-features = false: the KVarN quantized KV cache — Issue 013 T1's designated backend (both consumers — `fitted_v_tables` + `gemma2_qkv` — select `kvarn` by name; the Research-159 tile quantizer whose 2-bit caveat Bench 895 records). Measurement-lane capability, never a default-feature dep |
| katgpt-pruners | `../katgpt-rs/crates/katgpt-pruners` | optional, default-features = false: the bias-delta vocabulary (Issue 920 T1's `BiasDeltaBuilder`/`BiasDeltaTable`) — the `hyperthink_t1` capture lane accumulates through the shipped substrate instead of duplicating it. Measurement-lane capability, never a default-feature dep (the katgpt-kv precedent) |
| katgpt-spectral | `../katgpt-rs/crates/katgpt-spectral` | optional, dep row carries `features = ["orthogonal_procrustes"]` (the procrustes MODULE is gated behind it upstream): the closed-form alignment family — `orthogonal_procrustes` + `rope_commuting_procrustes_paired` (the RoPE-commuting-constrained solve, katgpt-rs Issue 1251) — consumed by the `kv_share_align` cross-layer KV-sharing init harness (Issue 1250 arm B T5), never forked. Measurement-lane capability, never a default-feature dep (the katgpt-kv precedent) |
| crates.io: half, rayon, anyhow, memmap2, fastrand, bytemuck, serde, serde_json, thiserror, log, blake3 | crates.io | as pinned in `Cargo.toml` |
| crates.io: unicode-normalization | crates.io | optional (`text_norm` only — Issue 1360's offline measurement lane): NFKC/NFKD for the retrieval normalization ladder's surface rung; already in the tree transitively, so zero lock bytes beyond the dep edge. Measurement lane only, never a serving-forward parity path (the Research-565 scoping law) |
| crates.io: regex | crates.io | optional (`alderson_decision` only, Issue 1396): the ported Alderson lexers, SQL guard and redaction are regex tables; already in the tree under `tokenizers`. Never a default-feature dep |
| crates.io: sha2 | crates.io | optional (`kv_share_align`, `weave8b`): the Issue-1250 arm-B T5 pre-registration pins the eval corpus' SHA-256, and rethink plan 024 / plan 645's weave8b lane pins the HF LFS sha256 checkpoint identity — the cell bins + the loader verify the pins fail-closed and record the digests (blake3 remains the house digest; sha2 is the EXTERNAL fact's own alphabet, the laya-lane sha2 precedent) |
| riir-infer-gpu deps: wgpu, cubecl (`=0.11.0-pre.2`), cubecl-environment (`=0.11.0-pre.2` — the umbrella shadows `environment` with its own module, so the graph lane names `StreamId` directly; same lockfile entry the umbrella already pulls), bytemuck, pollster, rayon, half, papaya, blake3, serde_json (S4b: dflash2 header parsing), log + fastrand (S5: gemma2 KV-cache alloc reports + the d2f sampler RNG), metal (macOS, opt-in), cudarc (non-macOS, opt-in) | crates.io | GPU crate only (`crates/riir-infer-gpu/Cargo.toml`); wgpu-msl shader backend on macOS, wgpu-spirv elsewhere; zero `riir-*` deps (fence-gated) |
| vendored crates.io forks: `vendor/cubecl-runtime-0.11.0-pre.2` (drop-queue policy fix — upstream tracel-ai/cubecl#1359), `vendor/cubecl-common-0.11.0-pre.2` (idle device-server park fix — upstream tracel-ai/cubecl#1806 @ `6bba5fdf0`, applied verbatim over the published pre.2 source; Issue 042; drop on the first cubecl release past 0.11.0), `vendor/wgpu-hal-30.0.0` (`total_video_memory_bytes()`/`raw_handle()` adapter accessors), `vendor/cubecl-wgpu-0.11.0-pre.2` (riir-ai's fork, canonical home moved here by Issue 1141 — raw Metal handle accessors, bind-group cache, fallible non-vk buffer creation, the DEFAULT-ON uniform-content cache; adds a `blake3` dep; riir-ai consumes it by `../riir-infer/vendor` path, the wgpu-hal/cubecl-common precedent) | in-repo `vendor/` | `[patch.crates-io]` in the workspace root; byte-identical copies (cubecl-common carries exactly the one upstream commit; cubecl-wgpu carries the riir fork commits) — remove when upstream lands |
| lane crate deps: serde (+derive), serde_json (`preserve_order` — JSON object insertion order IS the label order), tokenizers (**0.22, pinned on a measured negative** — the 1.0.0-rc line refuses the pinned BPE files; reopen at 1.0.0 stable), sha2 (the weight pins are SHA-256, an external fact), blake3 (small-file pins), gemm (0.18; any bump re-runs the parity gate), libm (0.2, **numerics pin** — bit-identical erf so the drift budget is spent on op order) | crates.io | `riir-infer-laya` and `riir-infer-clef` (plan 619's clef lane; serde/tokenizers/sha2/blake3 + half/memmap2/bytemuck (the fp16 embeddings table: `half` widens rows for the head's lexical mean, `memmap2` mmaps the tied matrix zero-copy, `bytemuck` casts the mmap to `u16` — all optional behind `clef-ane`; the clef lane never needs gemm/libm — its forward IS the ANE artifact); the laya optionals sit behind `laya-riir` |
| macOS target-scoped: metal (**0.31 — one workspace version**, shared with `riir-infer-gpu`; the parity gate is the acceptance for any bump), objc2 (0.6) | crates.io | `riir-infer-laya` `laya-riir-metal` feature, `cfg(target_os = "macos")` only — enabling it on Linux/Windows is inert, never a dep-tree failure |
| macOS half 2.7 | crates.io | riir-infer-audio optional tts-ane numeric conversion for pinned Core ML inputs and PCM |
| macOS target-scoped objc2 (0.6), objc2-foundation and objc2-avf-audio (0.3) | crates.io | `riir-infer-audio` system speech only, optional under `tts` |
| macOS target-scoped: objc2-core-ml (0.3, `block2` feature on), objc2-foundation (0.3), objc2 (0.6, shared with the metal lane), block2 (0.6 — the ObjC block runtime the no-copy input arrays, the output reader and the async `MLComputePlan` loader need), blake3 (the bundle digests) | crates.io | **`riir-infer-ane` only** (the shared ANE host, plan 619 T1.0 — one home, never a second copy; `cfg(target_os = "macos")` target-scoped in ITS Cargo.toml, off-macOS the crate is a stub resolving nothing). `riir-infer-laya` reaches it via the `laya-riir-ane` feature → the optional IN-REPO path dep `crates/riir-infer-ane` (a workspace member, not a sibling route) — enabling the feature on Linux/Windows resolves the stub, never a dep-tree failure. Never wasm32, never default. Any bump re-runs the consumer-side G5-ANE gate (the ANE lane's parity authority). REUSED by the audio lane (`.issues/015` / owner-gate D8): external published bundles (silero-vad first) load through the SAME row — no new dep; `riir-infer-audio` reaches the host the same way (optional in-repo path dep behind `vad-ane`), per the boundary rule |
| macOS target-scoped: foundation-models (`=0.12.4`, MIT OR Apache-2.0; features `async` + `macos_26_0` — the latter is load-bearing, without it the Swift side is stubbed and reports `OsTooOld` on every OS; pulls doom-fish-utils + serde/serde_json). Its build script compiles a bundled dependency-free Swift package with the local `swift` toolchain into `OUT_DIR` (the Swift-toolchain build requirement; no network) | crates.io | **`riir-infer-fm` only**, behind `apple-fm`, `cfg(target_os = "macos")` target-scoped in ITS Cargo.toml — enabling the feature off-macOS resolves nothing, never a dep-tree failure (its build script would panic off-macOS, which is why the scope is mandatory). Never wasm32, never default. A binary that links it needs `-Wl,-rpath,/usr/lib/swift` from its OWN build script (cargo does not forward a dependency's link args). Any bump re-runs `tests/apple_fm_live.rs` with `--include-ignored` (`.issues/1299`, T1 verdict) |
| non-macOS target-scoped: cudarc (0.19 — `std`, `driver`, `nvrtc`, `cuda-13030`, `fallback-dynamic-loading`; one workspace version, shared with `riir-infer-gpu`'s raw-CUDA lane) | crates.io | `riir-infer-laya` `laya-riir-cuda` feature, `cfg(not(target_os = "macos"))` only — inert on macOS (no dep pulled); the lane compiles its own CUDA C source to PTX at construction (arch sm_89). Any bump re-runs the consumer-side G5 gate at the cuda posture (`.issues/002`) |

Explicitly NOT allowed from any feature combination: any `riir-*` crate
outside this repo (this repo is upstream of the engine by design —
`cargo tree` must show zero foreign `riir-*` packages), any game/chain/
cognition crate, any trained-weight artifact, any Python dependency.

## Consumed by

| Repo | Edge | Condition |
|---|---|---|
| the public decision-engine serving repo (`riir-ai/riir-reflex`) | path-deps `riir-infer-laya` behind its own `laya-riir` / `laya-riir-metal` feature names (a `pub use` shim keeps its public API); the parity fixtures + consumer-side gate stay THERE | ONE-WAY — this repo never depends on it, from any feature combination (zero back-edge, fence-gated) |
| riir-ai game consumers | `riir-infer-bytepatch` via `vibe_fallback` and `quest_realizer` | ONE-WAY. Command verbs and slot mapping stay in the consumer. |
| riir-train (Issue 742) | `riir-train-bytepatch` uses the runtime forward kernels with default features disabled | ONE-WAY. The runtime never depends on the trainer. |

## Inherited boundaries (links)

- Dep-direction matrix + CANONICAL rows: the engine repo's BOUNDARY.md
  (private workspace sibling)
- Modelless-first mandate: the `katgpt-rs` AGENTS.md (public upstream)

## Drift ledger (target vs actual)

None at birth — seeded empty (the ledger fills only with a row + its open
issue, never with silence).
