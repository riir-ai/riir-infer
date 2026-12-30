# 1392 — TTS voice substrate — the `tts` lane in `riir-infer-audio` (AVSpeech tier-0 + CoreML/ANE neural tier over `riir-infer-ane`); consumed by riir-react `speak` (react 004) and the zed fork (zed 162)
**Status:** OPEN — T1 implemented, T0/T2/T3 and consumer handoffs remain. Filed 2026-12-30 (m3, owner ask: "`riir-react speak 'Hello world'`" + a zed speak UI). Consumers: riir-react `.issues/004_speak_voice_lane_cli.md` (the body verb) and the zed fork (katopz/zed) `.issues/162_speak_rendered_markdown_preview_threads.md` (the UI). This issue IS the substrate — nothing blocks it.
**Claimed:** codex-census@amo, 1798619102, expires 2027-01-01T08:00:00Z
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
- Prior art, NOT a dep: `robertelee78/coreml-native` (Apache-2.0 OR MIT; objc2-core-ml; ~18 commits @ main; PIN the exact sha at T0 before citing anything from it). Mine it for what `riir-infer-ane` lacks before writing: `MLState` stateful prediction (macOS 15+) for TTS decoder state, batch predict, async + runtime-compile ergonomics. Ported mechanics go into `riir-infer-ane` (the generic home), never lane-local.
- `rustane` (the private-ANE-API crate from the same research pointer) is REFUSED for anything shippable — private API surface, breaks silently across macOS versions.
- The `tts` crate (crates.io, AVFoundation wrapper — the research pointer's "system voices" fallback) is NOTED, not adopted for v1: dep weight + a license check owed before any public-repo dep row; the objc2 family is already in-tree, so tier-0 costs no new dep. Revisit only if it saves real work.

## Model catalog (T0 verifies; DATA rows, the refab law)

One row per checkpoint: license + blake3 + source; pickle-family formats refused by name; `.mlpackage` → compile through the ane host's cache.

- Kokoro-82M (Apache-2.0) — community CoreML exports exist; verify a static-shape `cpuAndNeuralEngine` bundle or re-export one.
- MOSS-TTS-Nano (~100M, static-shape CoreML, `cpuAndNeuralEngine`) — named in the owner's research pointer; verify existence + license FIRST; if absent, the row records the miss and tier-1 waits on Kokoro.
- Piper (ONNX, MIT) — CPU tier-0.5 only if tier-1 stalls; optional, never a dependency of tier-0.

## Gates

- **G1 correctness:** duration scales with text length; waveform non-silent; tier-1 vs the same model on CPU = duration parity + waveform correlation ≥ a bar PRE-REGISTERED at T2, PLUS a pre-registered spectral measure (log-mel L2 / mean spectral distance on duration-aligned pairs) — correlation alone is fragile to phase/duration shift (ANE numerics are lossy — conditional retention per family, never bit-identity).
- **In-house risk precedent — riir-infer Plan 633** (`.plans/633_ane_audio_lane_openthai_asr_bench.md`, ADJUDICATED-NEGATIVE): the ANE ASR lane's fp16 full pipeline FAILED G1/G2/G3 on both eval families and the palettized arm was parity-REFUSED. ASR ≠ TTS, but this is the closest in-house evidence on the fp16-on-ANE quality-risk class — tier-1's pre-registration must budget for it, and 633's licence-gate practice (GigaSpeech2 non-commercial FAIL / TVSpeech CLEAR) is the T0 template.
- **G2 latency** (quiet box; `scripts/bench_preflight.sh` PROVENANCE quoted with every number): tier-0 time-to-first-audio ≤ 300 ms; tier-1 ≤ 800 ms cold / ≤ 300 ms warm on a 3-sentence input.
- **G3 no-regression:** feature-off builds byte-identical; off-macOS stub compiles clean at `-D warnings`.
- **G4 alloc:** the PCM/chunk path is alloc-bounded per chunk — no per-sample allocation.

## Tasks

- [ ] T0 model census — verify candidates + licenses + the CoreML export story + the TEXT-FRONT-END story (Kokoro consumes phonemes: a model needing espeak-ng imports a GPL-3 runtime that poisons an Apache-2.0 lane — verify a per-model phonemizer that clears, or prefer a model with a self-contained/Rust front-end); pin the coreml-native sha into this issue; write catalog rows (633's licence-gate template). If tier-1 has NO viable model+front-end, record it loud and ship tier-0 alone (tier-0 is useful the day it lands).
- [x] T1 `Speaker` trait + `AvSpeechBackend` + sentence chunking/streaming/`cancel` + `tts-say` bin + gates (+ required-features rows same commit) — all inside `riir-infer-audio`'s `tts` module.
- [ ] T2 `tts-ane` backend in `riir-infer-audio` over `riir-infer-ane` (+ port `MLState`/batch into the ane host if the chosen decoder needs them; pre-register the G1 bars before any cell).
- [ ] T3 GOAT cells G1–G4 + `.benchmarks/NNN` record with box-state PROVENANCE.
- [ ] T4 unblock handoffs: riir-react 004 dep row (`voice` feature → `riir-infer-audio/tts`) + zed 162 note; AGENTS lane-table row + the BOUNDARY `riir-infer-audio` row amendment ride the T1 landing.

## T1 verification on amo

- Run `cargo test -p riir-infer-audio --features tts --test speech_smoke -- --ignored` with macOS audio access. Voice enumeration, invalid voice refusal, repeated cancellation and two sequential completion callbacks passed. System cancellation returned Interrupted under sandbox restrictions. Wait pumps the main run loop and times out after 180 seconds per chunk.
- Unit tests passed for bounded Unicode splitting and input validation. Clippy passed with warnings denied on macOS (off/on) and aarch64 Linux (on). T3 still owns waveform, timing, feature-off binary comparison and allocation measurements.
- T4 dependency available for riir-react 004 via `riir-infer-audio/tts`. The AGENTS and BOUNDARY rows landed with T1.
