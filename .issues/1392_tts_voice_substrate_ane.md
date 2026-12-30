# 1392 — TTS voice substrate — the `tts` lane in `riir-infer-audio` (AVSpeech tier-0 + CoreML/ANE neural tier over `riir-infer-ane`); consumed by riir-react `speak` (react 004) and the zed fork (zed 162)
**Status:** OPEN — T0 census + T1 implemented; T2 diagnosis + streaming DONE (verdict 2aa35077 r2 AGREE; streaming byte-identical to offline — G1b carries over); T3 GOAT cells DONE (G1c PASS, G2 PASS ×2, G3 PASS, G4 PASS — bench 1412); T5 playback wiring DONE (text front-end + AVAudioEngine `Speaker` — bench 1413, all gates green debug + release). REMAINING: the default-flip promotion call (all gates pass; resolved through the delegated verdict lane per the gating law — the r2 opt-in decree stands until a verdict flips it). Filed 2026-12-30 (m3, owner ask: "`riir-react speak 'Hello world'`" + a zed speak UI). Consumers: riir-react `.issues/004_speak_voice_lane_cli.md` (the body verb) and the zed fork (katopz/zed) `.issues/162_speak_rendered_markdown_preview_threads.md` (the UI). This issue IS the substrate — nothing blocks it.
**Claimed:** zed-b234b9a0@m3, 1798663613, expires 2027-01-01T13:30:00Z
**Claim renewal (T2 streaming landed; T3 GOAT cells next):** zed-b234b9a0@m3, 1798665411, expires 2027-01-02T14:00:00Z
**Claim renewal 2 (T5 playback landed; default-flip verdict next):** zed-b234b9a0@m3, 1798766870, expires 2027-01-03T21:30:00Z
**Claim renewal (T3 GOAT cells PASSED — G1c/G2/G3/G4, bench 1412; issue closes on the promotion call):** zed-b234b9a0@m3, 1798665903, expires 2027-01-02T14:00:00Z
**Lease closed:** codex-id@amo, 1798621291, expires 2027-01-01T08:00:00Z
**Lease closed:** codex-trace@amo, 1798620996, expires 2027-01-01T08:00:00Z
**Lease closed:** codex-wave@amo, 1798620636, expires 2027-01-01T08:00:00Z
**Lease closed:** codex-real@amo, 1798620245, expires 2027-01-01T08:00:00Z
**Lease closed:** codex-ops@amo, 1798619895, expires 2027-01-01T08:00:00Z
**Lease closed:** codex-moss@amo, 1798619508, expires 2027-01-01T08:00:00Z
**Lease closed:** codex-census@amo, 1798619102, expires 2027-01-01T08:00:00Z
**Lease closed:** codex-tts@amo, 1798618834, expires 2027-01-01T08:00:00Z (T1 only).


## Ask

On-device text-to-speech as an inference-substrate lane. One trait, two tiers, macOS-first:

| Tier | Backend | Model bytes | Posture |
|---|---|---|---|
| 0 | AVSpeechSynthesizer (objc2 family — no new binding crate) | none — Apple system voices | feature `tts`; zero download; always available on macOS |
| 1 | CoreML/ANE static-shape neural TTS over **`riir-infer-ane`** | catalog below | opt-in `tts-ane`; feature-off compiles to nothing |

Home (boundary-fit): the **`riir-infer-audio`** crate — the audio lane that already hosts silero-vad loaders + streaming serving on the shared ane host (feature `vad-ane`) — gains a `tts` module with features `tts` (tier-0) and `tts-ane` (tier-1). A NEW `riir-infer-tts` crate is REFUSED without a stated reason: one audio home beats crate proliferation, and the lane is exactly that row's "audio model LOADERS + streaming serving" scope — the vocoder runs INSIDE the published CoreML bundle (our code adds no DSP algorithm work, no training; playback is OS output plumbing, serving-scoped). The BOUNDARY `riir-infer-audio` row is amended at landing to name the TTS lane. API sketch:

- `Speaker` trait: `speak(&self, text: &str, opts: &SpeakOpts) -> Result<SpeakHandle, TtsError>`; `SpeakHandle { cancel(&self), wait(&self) }`. Sentence-chunked streaming under the hood — long text starts fast, never after full synthesis.
- `SpeakOpts { voice: Option<String>, rate: Option<f32> }` — plain text in; no SSML in v1.
- Minimal `tts-say` example bin (GOAT cells + the consumer-independent smoke: `tts-say "hello"`). Bins/tests carry their `required-features` rows in the same commit (the P30 law).
- macOS-only by contract; off-macOS a documented stub; never wasm32, never default (the `riir-infer-ane` posture verbatim). Landing adds the lane-table row to AGENTS.md.

## Why here (boundary)

riir-react's BOUNDARY "Does not own" row routes on-device inference (ANE/CoreML) to riir-infer; precedent `riir-infer-fm` (feature `apple-fm`) — the Apple Foundation Models TEXT arm react-loop already consumes. This is its voice sibling. Apple's FoundationModels framework itself is text-only (no public TTS surface, no ANE pin) — the lane is AVSpeech + our own CoreML model, never FM.

## Consume, never DIY

- The CoreML host is **`riir-infer-ane`** — `load_model` / `load_model_precompiled`, `predict_f16` / `predict_f32` / `predict_f32_multi`, the blake3 bundle digest/verify/stage, the content-addressed `.mlmodelc` compile cache, and the load-time Placement walk (the no-silent-fallback gate). The `tts` lane consumes it; zero new CoreML bindings in this lane.
- Prior art, NOT a dep: `[robertelee78/coreml-native](https://github.com/robertelee78/coreml-native/tree/9de72e8440555950b922731ff63bea77dd3aa2b2)` (Apache-2.0 OR MIT; objc2-core-ml). Mine it for what `riir-infer-ane` lacks before writing: `MLState` stateful prediction (macOS 15+) for TTS decoder state, batch predict, async + runtime-compile ergonomics. Ported mechanics go into `riir-infer-ane` (the generic home), never lane-local.
- `rustane` (the private-ANE-API crate from the same research pointer) is REFUSED for anything shippable — private API surface, breaks silently across macOS versions.
- The `tts` crate (crates.io, AVFoundation wrapper — the research pointer's "system voices" fallback) is NOTED, not adopted for v1: dep weight + a license check owed before any public-repo dep row; the objc2 family is already in-tree, so tier-0 costs no new dep. Revisit only if it saves real work.

## Model catalog (T0 verifies; DATA rows, the refab law)

One row per checkpoint: license + blake3 + source; pickle-family formats refused by name; `.mlpackage` → compile through the ane host's cache.

### T0 decision, 2026-12-30

Select [MOSS ANE](https://huggingface.co/itsmechico/moss-tts-nano-coreml-ane/tree/abd6964f01c4f024460a93ea9a095d30f557696f) for T2 evaluation only. The export and both pinned parents declare Apache-2.0 in their cards ([model](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M/tree/44502f80dbf9743528fa921cc544d662c685ebec), [codec](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano/tree/6aa02b01e445cc585582cf0ba480bc3ea6c8dd68)). Preserve license and attribution with any distribution. The Ava metadata attributes the sample to the upstream repository and does not identify the speaker. Keep this evaluation fixture out of shipped defaults.

Measured on amo from the pinned export via the audio_bundle_digest example (three files per package, blake3-dir-v1). Single files use raw BLAKE3. Fetch only these paths from the pinned revision, compile packages locally through the host cache. Skip iOS-compiled bundles.

| Path | Bytes for packages | BLAKE3 |
|---|---:|---|
| GlobalDecoder.mlpackage | 222272622 | 2c850a49245a3c3acf25036bee6e65354e60e671c853f948363d780b8b8c61a9 |
| LocalDecoder.mlpackage | 63579560 | daa93c8675bbe2c65df3aef62e4ecfacf2e72a7c3027e8c4384124961b2961a0 |
| CodecDecoder.mlpackage | 25933363 | 8f12bc4958ad63ed197d7849fcc2e96cdfb2922e64818daea6b88425d06de7af |
| config.json | | 57c22147236d8cd3f9dcae736714e1de77a8eede85af9926cce29e7f834c9357 |
| tokenizer.model | | 40880670738c74580a057026c905c41bd07e9b73bbf4c5cea5bf1bb2bee03e30 |
| tokenizer.json | | 2a1048b067bc7d1c964aa8bba327d3aa7cb82ac0ad8232add46c9451396653a6 |
| voices/ava.json | | 452ba736f495264d1ce39d0beaa4df86a46b5243f42c90f5ce8523ed901e8cb8 |

- SentencePiece consumes text directly without an eSpeak runtime. The JSON has pieces and a precompiled character map. Check prompt token IDs against tokenizer.model before synthesis, including Thai, combining marks and byte fallback.
- [Export contract](https://huggingface.co/itsmechico/moss-tts-nano-coreml-ane/blob/abd6964f01c4f024460a93ea9a095d30f557696f/README.md) uses static stateless functions with host KV and RoPE. Reuse model.rs functionName and Placement. The host currently exposes homogeneous float predictions. T2 needs mixed Int32/float inputs and multiple outputs. No MLState or batch port required. Start with prefill_128, step_256, frame_16 and chunk_12 (12 frames, 48 kHz stereo). Pin identical host noise for parity. Publisher placement claims await local verification.
- [FluidInference MOSS](https://huggingface.co/FluidInference/moss-tts-nano-coreml/blob/408475d01c46c9290b6546edf31e9cc5cbb202cd/README.md) Apache-2.0 declined because prefill, step and codec decoder report ANE compile failures.
- [Kokoro](https://huggingface.co/FluidInference/kokoro-82m-coreml/tree/2a6fab11d9a58509115c37b56a82a1b3357893b9) Apache-2.0 alternate. Fixed ANE-v3 buckets and G2P assets exist. Lexicon and fallback provenance need separate review before inclusion. Avoid GPL eSpeak fallback.
- [Archived Piper](https://github.com/rhasspy/piper) MIT does not establish licensing for [current Piper](https://github.com/OHF-Voice/piper1-gpl) (GPL-3.0) or individual voices. No ONNX fallback selected. No rejected artifacts admitted or hashed.

## Gates

- **G1 correctness:** duration scales with text length; waveform non-silent; tier-1 vs the same model on CPU = duration parity + waveform correlation ≥ a bar PRE-REGISTERED at T2, PLUS a pre-registered spectral measure (log-mel L2 / mean spectral distance on duration-aligned pairs) — correlation alone is fragile to phase/duration shift (ANE numerics are lossy — conditional retention per family, never bit-identity).
- **In-house risk precedent — riir-infer Plan 633** (`.plans/633_ane_audio_lane_openthai_asr_bench.md`, ADJUDICATED-NEGATIVE): the ANE ASR lane's fp16 full pipeline FAILED G1/G2/G3 on both eval families and the palettized arm was parity-REFUSED. ASR ≠ TTS, but this is the closest in-house evidence on the fp16-on-ANE quality-risk class — tier-1's pre-registration must budget for it, and 633's licence-gate practice (GigaSpeech2 non-commercial FAIL / TVSpeech CLEAR) is the T0 template.
- **G2 latency** (quiet box; `scripts/bench_preflight.sh` PROVENANCE quoted with every number): tier-0 time-to-first-audio ≤ 300 ms; tier-1 ≤ 800 ms cold / ≤ 300 ms warm on a 3-sentence input.
- **G3 no-regression:** feature-off builds byte-identical; off-macOS stub compiles clean at `-D warnings`.
- **G4 alloc:** the PCM/chunk path is alloc-bounded per chunk — no per-sample allocation.

## Tasks

- [x] T0 model census — verify candidates + licenses + the CoreML export story + the TEXT-FRONT-END story (Kokoro consumes phonemes: a model needing espeak-ng imports a GPL-3 runtime that poisons an Apache-2.0 lane — verify a per-model phonemizer that clears, or prefer a model with a self-contained/Rust front-end); pin the coreml-native sha into this issue; write catalog rows (633's licence-gate template). If tier-1 has NO viable model+front-end, record it loud and ship tier-0 alone (tier-0 is useful the day it lands).
- [x] T1 `Speaker` trait + `AvSpeechBackend` + sentence chunking/streaming/`cancel` + `tts-say` bin + gates (+ required-features rows same commit) — all inside `riir-infer-audio`'s `tts` module.
- [x] T2 `tts-ane` backend in `riir-infer-audio` over `riir-infer-ane` (+ port `MLState`/batch into the ane host if the chosen decoder needs them; pre-register the G1 bars before any cell). — streaming synthesis landed (T2 record below); the backend closed as the synthesis surface
- [x] T3 GOAT cells G1–G4 + `.benchmarks/NNN` record with box-state PROVENANCE. — bench 1412, ALL PASS
- [x] T5 playback wiring — the product seam (2026-12-31, bench 1413): `tts/moss_prompt.rs` (SentencePiece front-end via the in-tree `sentencepiece` crate + pinned scaffolding, G1c-fixture byte oracle 24/24), `tts/pcm.rs` (AVAudioEngine scheduled-buffer playback, poll-completion), `tts/moss_speaker.rs` (`MossBackend` `Speaker` impl — chunk-streamed scheduling, `!Send` one-thread handle), `SpeakHandle` per-backend enum (tier-0 paths byte-identical), `tts-say --moss` (RIIR_MOSS_ROOT, placement-printing). All gates green debug + release on m3 (parity 24/24, packing 24→7 utterances, real playback drained 122,880 frames, speaker e2e, cancel <1 µs; T2 stream gate re-run green; G3 postures + aarch64-linux + workspace + clippy `-D` clean).
- [x] T4 unblock handoffs: riir-react 004 dep row (`voice` feature → `riir-infer-audio/tts`) + zed 162 note; AGENTS lane-table row + the BOUNDARY `riir-infer-audio` row amendment ride the T1 landing. VERIFIED LANDED 2026-12-31: `riir-react/crates/react-loop/Cargo.toml` carries `voice = ["dep:riir-infer-audio", ...]` (features `tts`); the AGENTS lane row carries T1+T2+T3.

## T1 verification on amo

- Run `cargo test -p riir-infer-audio --features tts --test speech_smoke -- --ignored` with macOS audio access. Voice enumeration, invalid voice refusal, repeated cancellation and two sequential completion callbacks passed. System cancellation returned Interrupted under sandbox restrictions. Wait pumps the main run loop and times out after 180 seconds per chunk.
- Unit tests passed for bounded Unicode splitting and input validation. Clippy passed with warnings denied on macOS (off/on) and aarch64 Linux (on). T3 still owns waveform, timing, feature-off binary comparison and allocation measurements.
- T4 dependency available for riir-react 004 via `riir-infer-audio/tts`. The AGENTS and BOUNDARY rows landed with T1.

### T2 preregistration (before model execution, amo)

- [x] Placement on prefill_128, step_256, frame_16 and chunk_12 via CpuAndNe. Require Placement::passes() for every stage for full ANE eligibility. Report mixed placement separately, never silently switch to GPU.
- [x] G1 evaluated and FAILED. Per utterance vs CpuOnly on the same packages, fixed prompt IDs, same noise stream and preset. Fixtures "Hello world.", "The quick brown fox jumps over the lazy dog.", and "One. Two. Three." Require finite 48 kHz stereo, RMS above 0.0001, increasing duration for fox vs hello, duration error at most one codec frame (80 ms), each channel Pearson correlation >= 0.95 and mean absolute spectral difference <= 3 dB. Align by common start and truncate the longer tail only after duration passes. Use Hann 2048, hop 480, 20 log10 magnitude floored at -80 dBFS, mean over all bins and frames. These are proposed acceptance bars, no results implied.

### T2 placement verdict on amo, 2026-12-30

Host and probe f3cb9202, bars b91f0354. Reproduce via `cargo run -p riir-infer-audio --features tts-ane --example moss_placement -- ROOT` with the three pinned packages directly under ROOT. Core ML preferred-device counts on M5 Ultra macOS 27.2.1 with CPUAndNeuralEngine, zero GPU operations. Counts are per function. The four preregistered stages were checked first, then all nine functions in a second pass.

| Function suffixes | ANE / device operations | CPU | transitions |
|---|---:|---:|---:|
| prefill 128, 256, 512 | 376 / 381 | 5 | 1 |
| step 256, 512, 1024 | 484 / 489 | 5 | 1 |
| frame 12 | 891 / 891 | 0 | 0 |
| frame 16 | 1179 / 1179 | 0 | 0 |
| chunk 12 | 840 / 840 | 0 | 0 |

Full ANE placement FAILED (exit 1). No bucket changes that verdict. No waveform, latency or power claim. The opt-in probe does not select a playback backend. Six host tests and two audio tests passed. Array round trips cover int32 precision, half bits, strided output and shape/type refusal. End-to-end mixed prediction is unverified.
- [x] Identify the five CPU ops from the global plan and evaluate splitting the export at the device boundary. Keep mixed CPU+ANE results separate from full placement.
- [x] Exercise predict_mixed with real prompt and cache fixtures.
- [x] Implement streaming (the preregistered waveform gates were RETIRED as a class by verdict 2aa35077; the binding condition is the round-2 streaming-identity law — see the landing record below).

### T2 streaming landing (zed-b234b9a0@m3, m3, 2026-12-31)

The synthesis loop moved into the library: `tts/moss_synth.rs` — `MossSynth::load` (the four serving stages, placements returned), `MossSynth::guard_frames` (the r2 guard formula as code), `MossSynth::synthesize_codes` (offline reference) and `MossSynth::stream` (`MossStream` iterator: one `StreamChunk` per completed 12-frame codec group, interleaved stereo f16-bit LE, 48 kHz, 3840 samples/channel/frame). Typed refusals (`SynthesisError`): `BadPrompt` (valid outside 1..=256 — the example panicked there), `BadAudioCode`, `UnexpectedEndFlag`, `GuardTripped { cap }`. The generation range is clamped to the 512-frame context (the caches physically hold 512 frames; the example panicked on `valid + guard > 512`). Stream guard-trip semantics: chunks already yielded are real audio, the sub-chunk tail is discarded, the refusal is terminal.

**Design: streaming = incremental codec decode over the SAME generation** — not sentence chunking (that would change the codes and make the round-2 identity condition unsatisfiable against the G1b-validated path). Decode-timing invariance is structural: codec chunk k's inputs are chunks 0..k's outputs (carried caches + `past_frames`), so decode-at-completion is bit-identical to decode-at-end.

**Parity of record (moss_diag cell 6, NE arm, guard 375, 2 seeds × 3 fixtures = 6 pairs): `codes_match=true` and `pcm_match=true` on 6/6** — the library stream is byte-identical to the example's buffered generate+decode oracle (kept untouched as the independent oracle). **Cross-box: all 6 m3 streamed outputs are BYTE-IDENTICAL to the landed amo c4 NE files** (same seeds/prompts; cell 4's guard 512 and cell 6's 375 both above natural termination) — m3 NE ≡ amo NE bit for bit, so this box is a valid generation rig for the lane. G1b therefore CARRIES OVER to the streaming path per the round-2 condition.

**Informal TTFA (m3, load ~3, AC): 86–124 ms** to the first 12-frame chunk (prefill + 12 generation steps + one codec chunk) — the G2 bar is tier-1 ≤ 800 ms cold / ≤ 300 ms warm on a 3-sentence input; formal G2 measurement is T3's on a quiet box with bench_preflight PROVENANCE. Full-utterance stream wall time 312–889 ms.

Standing gate: `tests/moss_stream_gates.rs` (required-features `tts-ane`, same commit) — `stream_matches_deferred_decode` (`#[ignore]`d real-model material: stream vs a test-local whole-file decode of the same codes, byte-equal, plus stream determinism; skip loud without `RIIR_MOSS_1392_ROOT`/`RIIR_MOSS_1392_PROMPTS`), `typed_refusals`, and hermetic guard/context math. Port bug found by the parity cell en route: the RoPE angles were passed RAW where the example passes `bits(angle.cos())`/`bits(angle.sin())` — frame 0 matched (the frame model reads no rope) and frame 1 diverged; the oracle's first-divergence-frame print localized it.

Bring-up evidence: `MOSS_DIAG_ONLY=6 cargo run --release -p riir-infer-audio --features tts-ane --example moss_diag -- .raw/moss-1392 .raw/moss-1392-prompts <out>` (writes `<stem>.f16`/`.codes` provenance artifacts; cell 6 compares outcomes on refusal pairs too). Clippy `-D warnings` clean at default / no-default / tts / tts-ane postures.

### T2 global split experiment (ace3aae9, amo 2026-12-30)

RIIR_ANE_TRACE_PLACEMENT=1 traced add (per-column offsets), greater_equal (zero), add (32784), select (negative index normalization), gather, then ANE reduce_sum in all six functions. The experiment rejects invalid per-column IDs. Text uses 0..16384, each of sixteen audio partitions uses 0..1025 including pad. Rust gathers fp16 bits for [N,17,768] from the pinned weights. Reduction stays in the graph. At N=512 this expands the input to 13,369,344 bytes. Host work and transfer still count toward end-to-end costs.

Reproduce with the pinned GlobalDecoder.mlpackage under ROOT and a fresh destination.

```sh
uv run --no-project --python 3.12 --with coremltools==9.0 --with blake3 scripts/moss_split.py ROOT NEW_ROOT
cargo run -p riir-infer-audio --features tts-ane --example moss_split -- ROOT NEW_ROOT
```

- [x] All three prefill buckets had 376/376 ANE preferred operations and all three step buckets had 484/484, each with zero transitions in the derived graph. The original graph still fails full placement. Host gather remains CPU work.
- [x] Actual predict_mixed calls on both packages matched every fp16 bit of hidden, key and value outputs for each bucket. Synthetic rows only, zero step caches, identity rotation. The probe rejects silent and nonfinite outputs. No speech quality, latency or promotion verdict.
- [x] Compare real SentencePiece prompt prefill and recurrent step fixtures with populated caches, masks and RoPE.
- [ ] Measure host gather plus transfer against the untouched mixed graph before any selection.

### T2 recurrent comparison (1c086841, amo, 2026-12-30)

Use the original and split roots above. ROOT also needs the pinned config.json, tokenizer.model and voices/ava.json. PROMPTS must be a fresh directory.

```sh
uv run --no-project --python 3.12 --with sentencepiece --with blake3 scripts/moss_prompts.py ROOT PROMPTS
cargo run -p riir-infer-audio --features tts-ane --example moss_split -- ROOT NEW_ROOT PROMPTS
```

Five SentencePiece inputs (three G1 sentences, Thai byte fallback and a decomposed accent) with 98 reference frames, valid lengths 179/190/183/204/179. Pinned fixture directory checked before replay. Original vs split prefill_256 and step_256 on CpuAndNe matched every hidden, key and value bit across five prefills and 60 cached steps. Each graph fed its own outputs back using the valid prefix, per-position mask and rotary inputs. All 20 controls changed the hidden state (zero prompt KV at step one, zero only appended KV at step twelve, five cases on both graphs).

Teacher forcing replayed twelve reference frames as the next audio rows. This tests split equivalence under the same prompt construction, not independent prompt-template conformance, generated frames, waveform parity or latency. No backend selection.

### Generated audio G1 failed (3a00875e, amo 2026-12-30)

Use the pinned original three packages and prompts above. OUTPUT must be new. Local evaluation only. The probe writes interleaved stereo fp16 little-endian at 48 kHz and int32 code rows. It collects generated frames before decoding in 12-frame blocks with codec cache feedback. Final block zero-padded and trimmed to actual frame count.

```sh
cargo run -p riir-infer-audio --features tts-ane --example moss_wave -- ROOT PROMPTS OUTPUT
uv run --with numpy scripts/moss_wave_gate.py OUTPUT
```

Fixed seed 1392, identical host Gumbel samples, Ava reference, default sampling settings, no retries. CpuOnly vs CpuAndNe with prefill_256, step_512, frame_16 and chunk_12. Mixed global placement as above. Three runs produced byte-identical code and audio files within each arm. Both arms met signal and duration ordering checks. Scorer exit 1. Correlation is the lower channel and dB the worse channel.

| Fixture | CPU / NE frames | Correlation | Spectral dB | Verdict |
|---|---|---|---|---|
| Hello | 16 / 17 | 0.0741 | 2.317 | correlation fail |
| Fox | 42 / 37 | unscored | unscored | duration fail by five frames vs one allowed |
| Counting | 32 / 32 | 0.0532 | 2.169 | correlation fail |

Fixed NE code replay through both codecs passed 3/3 (minimum correlation 0.99976, maximum spectral difference 0.170 dB). Divergence starts at frame zero. With the NE prefill held fixed, CPU vs NE samplers first differed at zero-based codebooks 1, 0, 0 respectively. With CPU sampling held fixed, switching prefill changed the first frame at codebooks 1, 2, 0. Both stages influence sampled IDs. These comparisons do not identify an arithmetic bug or measure intelligibility.

No promotion. Keep AVSpeech for playback. The offline experiment does not implement interactive streaming.
- [x] Inspect pre-sampling logits and candidate ordering under identical hidden states to localize the first code divergence before reconsidering waveform parity. Keep the original bars.

### First divergent code (69859180, amo, 2026-12-30)

Run `uv run --no-project --python 3.12 --with coremltools==9.0 --with blake3 scripts/moss_trace.py ROOT PROMPTS` with the same pinned global and local packages and generated prompt directory. The offline probe stages verified files in temporary storage. All six instrumented results matched the corresponding original graph on the end flag and all sixteen codes. Same CPUAndNe prefill hidden state and seed-1392 noise for both sampler paths. Zero-based indices. Max absolute logit delta across 1024 candidates after temperature scaling.

| Case | First book | Max delta | Changed top-32 ranks | CPU ID | NE ID | NE paired noise | NE top-p=1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hello | 1 | 0.15625 | 15 | 879 | 913 | 913 | 879 |
| Fox | 0 | 0.12109375 | 15 | 34 | 250 | 34 | 250 |
| Counting | 0 | 0.1171875 | 6 | 40 | 175 | 40 | 175 |

At Hello rank 19, token 879 received identical noise 6.27734375. Its final score changed from 16.0625 to -29984. Raising only top-p from 0.95 to 1 recovered it on the unmodified NE graph. Fox and Counting both selected rank 13 with different IDs. Permuting the same noise values to follow shared token IDs recovered the CPU choice in both. The two interventions ran separately and preserved earlier codes. These are first-difference controls only. Paired noise requires the reference order and top-p=1 changes the sampling policy. Neither is a serving fix. G1 stays failed.

- [x] Evaluate a device-independent code-ID noise mapping across all 16 books and a full utterance with the original top-p cutoff. Track mask membership separately and reapply the unchanged G1 thresholds.

### Code-ID noise rejected for promotion (1d1ee40f, amo 2026-12-30)

Use ROOT and PROMPTS above. Id.mlpackage and OUTPUT must be new paths.

```sh
uv run --no-project --python 3.12 --with coremltools==9.0 --with blake3 scripts/moss_id_noise.py ROOT Id.mlpackage
uv run --no-project --python 3.12 --with coremltools==9.0 --with blake3 scripts/moss_id_noise.py --trace ROOT PROMPTS
cargo run -p riir-infer-audio --features tts-ane --example moss_wave -- ROOT PROMPTS OUTPUT Id.mlpackage
uv run --with numpy scripts/moss_wave_gate.py OUTPUT
```

The pinned variant uses 16 independent fp16 inputs, one 1024-entry noise vector per codebook. Candidate IDs gather their own noise. Original 32 draws per book and text stream preserved, remaining IDs use an independent fixed seed. Top-k 25 and top-p 0.95 unchanged. A preliminary shared input with slices was discarded after the active-score check measured residuals over 3 on book 1. With separate inputs, max absolute residual vs rounded logit plus ID noise was 0.0078125 across traced active candidates. Sampler placement 1179/1179 ANE preferred. Original rank-noise outputs matched byte-for-byte before and after the input refactor.

With NE prefill held fixed, all 16 first-frame codes matched for Hello and Fox despite differences in retained candidate sets. Counting diverged at book 10 (zero-based). CPU picked 443, masked on NE, which picked 199. The trace checks code and end identity against the untapped graph and stops comparing masks after a divergent prefix.

Full generation with independent prefills failed G1 on 3/3. Hello 15/16 frames CPU/NE, lower correlation 0.1278 and worse spectral difference 1.728 dB. Fox 40/37 and Counting 31/35 failed duration. First differing frames 0, 1, 0 respectively. Fixed-code codec replays passed 3/3. No playback change. Code-ID noise alone does not establish waveform parity.

### T2 verdict: waveform-parity G1 DONE-NEGATIVE (structural); tier-1 re-scoped to quality gates (zed-b234b9a0@m3, m3 2026-12-31; CORRECTED per verdict session 2aa35077 REVISE)

Instruments: `examples/moss_diag.rs` (5 cells) + `scripts/moss_asr_probe.py` (whisper-cli, ggml-base.en, sha256 `a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002` verified IN CODE; windowed-sinc 7 kHz low-pass BEFORE 48k→16k decimation — the first probe draft's plain ::3 decimation aliased above-8 kHz content into the speech band and produced a PHANTOM CPU garble, caught by the reviewer's independent re-score and by the probe's own tone self-test: 12 kHz killed at 0.2% leakage, 2 kHz passes 99.999%) on m3 (M3 Max, macOS 27.2.1, AC). Packages blake3-verified against the pinned rows; prompts dir digest `60ee74ec` reproduced byte-identical; placement counts match the amo records exactly. Reproduced the failure class first (same shape: NE 17/42/32 frames vs CPU 15/43/27, first differing code frame 0, codec replay 3/3 PASS at 0.9998). Cell results (numbers below are the POST-FIX reads):

1. **Hidden-state cross-device delta (prefill_256)** — hidden[valid-1] max_abs 3.7–4.7e-2 / mean_abs ~9e-3; keys/values max_abs 0.43–0.80 / mean_abs ~1.0–1.3e-2, ~100% of elements ≥1 ULP, all finite. fp16 lossy-accumulation class (the Bench 649 precedent), not bug scale.
2. **Sampler-internal delta (frame_16, SAME NE hidden, zero noise, greedy)** — argmax flips 3/16 books (case 1 book 9: 873 vs 969; case 2 book 11: 831 vs 339; case 0 all 16 identical): top-2 gaps sit below the sampler graph's own cross-device noise floor.
3. **Greedy end-to-end** — NON-TERMINATES with an ARM ASYMMETRY: CPU 2/3 (cases 0, 1 terminate; case 2 runs to the 512 cap), NE 1/3 (case 0 only). Greedy is non-viable as a product posture on both arms; the asymmetry itself is consistent with cell 2's razor-edge end-flag decision but is not further localized. Where greedy terminates (case 0) NE/CPU codes are near-identical (bit-identical first frame, 19 vs 20 frames).
4. **Intelligibility (whisper round-trip, 3 fixtures × 3 seeds × 2 arms = 18 utterances, post-fix probe)** — CPU garble **0/9**, NE garble **1/9** ("Hello, whirl." on seed 570; persistent under the fixed filter). N is far too small to rank the arms — it establishes NE speech is MOSTLY INTELLIGIBLE, not that NE equals CPU. The pre-fix "1/9 each / sampling property" claim is RETRACTED (it was the aliasing artifact). Case-2 numeral forms ("1, 2, 3.") are correct speech in both arms after numeral normalization.
5. **Codec parity re-confirmed on m3** — fixed codes through both codec postures: correlation 0.99978–0.99984, spectral ≤ 0.17 dB.

**Verdict (corrected):** waveform parity is the WRONG GATE CLASS for sampled generation on this model family — sampled generation converts device-divergent fp16 logits (cell 1) into different valid samples through razor-edge top-k/top-p masks (cell 2). The preregistered cross-device waveform-parity bars are retired as a class. NOT claimed: an arithmetic bug (none found — host wiring verified: the CPU reference arm transcribes 9/9 post-fix on the diagnostic set), and NOT claimed: NE quality parity with CPU (not yet established — that is G1-v2's job, at N ≥ 96). Tier-1 stays OPT-IN pending the standing G1-v2 read; if it fails, tier-1 closes DONE-NEGATIVE and tier-0 ships alone — no third re-scope (verdict 2aa35077).

**G1-v2 standing preregistration (verdict 2aa35077's six required changes; ⚠ the bars were committed AFTER the run launched — see the sequencing disclosure below):**
- **G1a codec parity:** fixed-code replay through both codec postures — per-channel Pearson ≥ 0.95 + mean abs spectral difference ≤ 3 dB (Hann 2048, hop 480, −80 dBFS floor — the original spectral protocol). Standing read = the existing 3-fixture fixed-code cell.
- **G1b intelligibility:** whisper-cli ggml-base.en (sha256 pinned + verified in code) round-trip on **N ≥ 96 paired utterances per arm — 24 fresh English fixtures × 4 fresh seeds** (fixtures from `scripts/moss_fixtures.py`, distinct from the three diagnostic fixtures; seeds distinct from {1392, 0xBEEF, 0xC0FFEE}); SAME fixed-filter converter for both arms. **Garble is mechanical:** normalize case/punctuation/numerals, WER (word Levenshtein / ref len) > 0 = garble; non-termination and generation errors count as garbles (manifest rows, never skips). **Bars (pre-fixed):** one-sided 95% bootstrap upper bound on (NE − CPU garble rate), resampled BY FIXTURE, < 10pp; AND NE absolute garble rate ≤ 15%. Bootstrap seed 1392, 10k resamples. Multilingual fixtures are OUT of the ASR gate's scope — disclosed, whisper base.en is English-only.
- **G1c duration:** the publisher's [1.8, 4.2] frames/token band FAILED on the diagnostic data (all short "Hello" utterances at 4.67–5.67 — small token counts make the ratio noisy, and the publisher's token definition is unconfirmed). G1c = a CPU-ONLY calibration rule: generate the 24-fixture CPU arm, derive the empirical duration band (p1–p99 frames per SentencePiece token of the raw text), fix it, then read NE against it. The CPU calibration leg is not the NE read.
- **Retry policy:** the publisher's `quality.normal` retries=1 is NOT applied (zero retries on both arms, disclosed): a retry would mask exactly the non-termination class the gate measures. The product posture may adopt retries later — a G2 cost row then.
- G2/G3/G4 unchanged.

**Order of work (verdict 2aa35077):** commit the bars, run G1-v2 BEFORE streaming. If NE fails on quality, the streaming work is wasted; if G1-v2 fails, tier-1 closes DONE-NEGATIVE and tier-0 ships alone.

### G1-v2 standing read (zed-b234b9a0@m3, m3 2026-12-31; RATIFIED verdict 2aa35077 round 2, AGREE, with the corrections below)

**Sequencing disclosure:** the gate run launched BEFORE the bars were committed (the verdict's order was commit-then-run). The round-2 verdict holds this does NOT invalidate G1b: the G1b bars were implemented VERBATIM from round-1 requirements — nothing tuned on data — and the fresh fixtures (24 new texts) and fresh seeds (a1392/5eed1/d00d2/31337, all ≠ the diagnostic set) were fixed before generation. Recorded, not hidden.

**Run:** 24 fixtures × 4 seeds × 2 arms = 192 generations; **192/192 terminated — zero non-terminations on both arms** (the greedy non-termination of the diagnostic set does not appear under publisher sampling on the fresh fixtures). Probe: fixed-filter converter (self-test PASS), whisper sha256 verified in code, all 192 transcribed in one pass.

- **G1a codec parity: PASS** (standing 3-fixture fixed-code cell, m3 re-read: correlation 0.99978–0.99984, spectral ≤ 0.17 dB — bars ≥ 0.95 / ≤ 3 dB).
- **G1b intelligibility: PASS (ratified round 2)** — paired 96/96 (zero unpaired); CPU garble 2/96 (2.08%), NE garble 3/96 (3.12%); delta UB95 = **4.17pp** (bar < 10pp; the first draft's 2.08pp came from a bootstrap multiplicity bug — `set(pick)` deduplicated repeated fixtures while keeping the 96-pair denominator, overstating tightness — fixed in the scorer with a multiplicity self-test arm; corrected margin ≈ **2.4×**, not 5×); NE rate **3.12%** (abs cap 15%); bootstrap seed 1392, 10k resamples by fixture. **Claim scope (round 2): NE is within 10pp of CPU on short English sentences with one voice — NOT equality; says nothing about long text or other languages.** The five garbles: NE "toffee" (for coffee), "treat" (street), one hallucinated tail (the run-away below); CPU "The inner" (Dinner), "taste" (tastes) — the mechanical WER>0 rule counts transcriber-adjacent mishearings symmetrically on both arms.
- **NE run-away finding:** fixture 16 (8 sp tokens) seed a1392 generated **229 frames (~18 s)** vs CPU ~30–40 for the same sentence — ratio 28.6 frames/token (the other 191 runs all ≤ 6.0), transcript grew a hallucinated tail ("Like. Ward."); CPU: 0/96 runs > 130 frames, NE: 1/96. Counted in the garble totals. **Round 2: the max-frames guard is MANDATORY for tier-1** — `min(375, max(24, 8 × text tokens))` frames (the publisher's 375 cap alone would not have caught this run); a trip is a typed refusal and counts as a garble; 1/96 is consistent with a true rate up to ~5% and with CPU at 0/96 does NOT show an NE-specific fault. The trip path is gate-validated (see below) and ships with a test at T3; a retry, if adopted, counts its cost in G2.
- **G1c duration: MEASURED, NOT ADJUDICATED (round 2)** — the publisher's [1.8, 4.2] band does not describe even the CPU arm (CPU mean 3.84, p99 5.01 — token definition differs). CPU-calibrated per the committed rule: SentencePiece tokens of raw text, CPU p1–p99 band **[2.756, 5.014]**, CPU envelope [2.500, 5.286]; NE inside p1–p99: **87/96 (90.6%)**, inside envelope 90/96; **fixture MEDIANS outside 2/24** (fixture 17 short-side 2.42 vs floor 2.756, AND fixture 0 at 5.17 vs ceiling 5.014 — the round-2 correction; my first count of 1/24 missed fixture 0); the 229-frame run-away caught by every band variant. No general duration shift: paired NE/CPU geometric-mean ratio **1.013** (0.990 without the run-away). **G1c standing bar (committed round 2, read at T3 on 24 NEW fixtures × 4 NEW seeds with the guard on in both arms, multi-sentence inputs included): (1) the 90% CI of the paired NE/CPU geometric-mean duration ratio, bootstrapped by fixture, within [0.90, 1.10]; (2) at most 3/96 NE guard trips (each trip also a garble).** If G1c fails at T3, tier-1 closes DONE-NEGATIVE, no third re-scope.

**Tier-1 posture (round 2): opt-in; AVSpeech (tier-0) stays the default until G1c + G2 + G3 + G4 pass.** Streaming (T2's open half) must produce codes and PCM IDENTICAL to the offline path for the same seed and guard setting — if identical, G1b carries over; if not, G1b re-runs on the streaming path.

**Guard validation re-run (m3, same day, gate2 dir):** the serving guard armed on both arms over the same fixtures/seeds: CPU 96/96 ok (zero trips), NE 95/96 + **exactly one typed trip — the fixture-16/a1392 run-away** (was 229 frames; now refused at its 64-frame guard, `"no end flag before the 64-frame guard cap"`, manifest ok:false → counted as garble). **All 191 common outputs byte-identical to the guard-less run** (cmp per file; the trip is the only difference) — determinism receipt for the streaming-identity condition's mechanics. G1b re-scored on the guard-armed data: identical numbers (2/96 vs 3/96, UB95 4.17pp, PASS). An implementation note of record: the first guard attempt bound the loop as `valid..max(valid, guard)` — with prompt length ~118 vs guards 48–104 that range is EMPTY and every run trips without generating a frame (192/192 instant trips, caught by the all-trip census before any conclusion was drawn); the guard caps GENERATED frames (`valid..valid+guard`), never absolute positions.

G2/G3/G4 are T3's (unchanged).

### T3 GOAT cells (zed-b234b9a0@m3, m3, 2026-12-31 — bench 1412, ALL PASS)

Full cells + bars + reproduce blocks: `.benchmarks/1412_i1392_t2_streaming_t3_goat_cells.md` (the record of record). Summary:

- **G1c duration: PASS** — 24 fresh multi-sentence-inclusive fixtures × 4 fresh seeds (0x6A11F/0x2C7E9/0x9F03B/0xB4D57) × 2 arms, guard on BOTH arms: **192/192 terminated, zero guard trips** (no run-away repeat). 96/96 pairs: geo-mean NE/CPU duration ratio **1.0090**, 90% CI **[0.9907, 1.0281]** (bootstrap by fixture, seed 1392, 10k) — inside [0.90, 1.10]. The multi-sentence class (26–34 tokens, guards 208–272) reads clean. Fixture texts `scripts/moss_g1c_texts.json`; scorer `scripts/moss_g1c_score.py`; cell 5 gained the `MOSS_GATE_SEEDS` override (csv hex, loud parse refusal).
- **G2 latency: PASS both bars** — cold TTFA p50 **105.2 ms** (bar ≤ 800), warm p50 **86.7 ms** (bar ≤ 300) over 5 interleaved rounds on the 3-sentence fixture 16; PROVENANCE `power=AC Power load=2.71 swap=6001.38M canary=skipped powermode=2(high) ane=ok`; full utterance ≈ 520–545 ms (79 frames ≈ 6.3 s audio, ~12× realtime); model load ≈ 1.13 s excluded (TTFA bounds synthesis start → first audio).
- **G3: PASS** — clean at `-D warnings` on default / no-default / tts / tts-ane + workspace; tier-0 surface untouched; off-macOS the established empty-resolve cfg posture.
- **G4: PASS (source census)** — chunk path alloc-bounded (one exact-capacity Vec per chunk ≤ 184 KB; buffers once per stream; stack temporaries per frame; no per-sample allocation).

**Tier-1 posture after T3: all four gates PASS.** The r2 decree holds: tier-1 stays OPT-IN and AVSpeech stays the default until the promotion verdict flips it (the verdict lane resolves it per the gating law — only a credential/secret deploy touch waits for the owner). Playback wiring: T5, landed (below).

### T5 playback wiring — the text front-end + the AVAudioEngine `Speaker` (zed-b234b9a0@m3, m3, 2026-12-31 — bench 1413, ALL GREEN)

Full cells + reproduce blocks: `.benchmarks/1413_i1392_t5_playback_gates.md` (the record of record). Summary:

- **Text front-end (`tts/moss_prompt.rs`)** — SentencePiece encode through the in-tree `sentencepiece` crate 0.13 (the root crate's GGUF tokenizer backend — zero new lockfile packages) + the exported prompt scaffolding, assembled verbatim as the pinned fixture generators build them; config.json / tokenizer.model / voices/ava.json raw BLAKE3 pins at load. Sentence chunks pack greedily into the pinned window (128 < rows ≤ 244). **Byte oracle: 24/24 G1c fixtures identical** (rows + valid + guard) debug AND release; packing 24 sentences → 7 window-fitting utterances.
- **Playback (`tts/pcm.rs`)** — AVAudioEngine + AVAudioPlayerNode, one float32 non-interleaved `AVAudioPCMBuffer` per synthesis chunk; completion polled (rendered ≥ scheduled; nil completion handler, no run-loop pumping — AVAudioEngine has no main-thread requirement).
- **`Speaker` (`tts/moss_speaker.rs`)** — `MossBackend::load(root, units, voice)` returns the four placements (inspect before claiming posture); `speak` plans utterances (no synthesis), `wait` streams chunk-by-chunk into the player (audio after the first chunk's decode, never after the whole utterance) and drains under a 180 s no-progress ceiling. Handle `!Send` via `Rc<MossSynth>` (ownership transfer, one-thread lane contract). `rate` validated but inert (no MOSS rate surface); `voice` names the loaded voice, other names refuse `NotFound`.
- **`tts.rs` surface** — `SpeakHandle` became the per-backend enum (`AvSpeech` / `Moss`) behind the same wait/cancel surface; tier-0 paths byte-identical (rename only). `tts-say --moss TEXT` (env `RIIR_MOSS_ROOT`) prints stage placements and speaks.
- **Gates** — playback_chunk_gate drained 122,880 frames (2.56 s) through the real output; speaker_wait_gate completed e2e (the riir-react call shape); cancel-before-wait < 1 µs; T2 stream gate re-run green (no regression); G3 postures (default / tts / tts-ane / no-default / aarch64-linux / workspace) + clippy `-D` clean. En-route catches of record: a doubled `+ 1` in the valid-row formula (the build-time debug assert fired) and a byte-vs-element fixture slice in the gate reader (lengths printed, never silent zeros).
- **Deliberate divergence of record:** the tier-1 path does NOT require the main thread (tier-0's AVSpeech check was not carried over) — speak+wait on any ONE thread.

Open after T5: the default-flip promotion call (delegated verdict lane).
