# 1414 — issue 1392 T5: playback wiring — the text front-end + AVAudioEngine Speaker (m3, 2026-12-31)

> Renumbered 1413 → 1414 same day: a dual allocation — this record was pushed after the
> i1394 lane had already taken 1413 on origin (their renumber landed first on the shared
> branch; this one was allocated locally from a stale highwater read and pushed without a
> re-fetch — the push is the arbiter, and the in-flight i1394 plan cites its own 1413
> by name in four places, so theirs keeps the number and this record moves).

The product seam for the tier-1 lane: text → speech end to end. Three new pieces in
`riir-infer-audio`'s `tts` module (all gated `all(feature = "tts-ane", target_os = "macos")`,
feature-off compiles to nothing — the G3 posture):

- **`tts/moss_prompt.rs`** — the text front-end: SentencePiece encode (the `sentencepiece`
  crate 0.13, already the root crate's GGUF tokenizer backend — zero new lockfile packages)
  + the exported prompt scaffolding, assembled exactly as the pinned fixture generators
  (`scripts/moss_prompts.py` / `moss_fixtures.py`) build them. Pins: config.json /
  tokenizer.model / voices/ava.json carry raw single-file BLAKE3 pins (the T0 catalog rows).
  Sentence chunks (the tier-0 chunker) pack greedily into the pinned prompt window
  (128 < rows <= 244); a sentence that cannot fit alone refuses typed.
- **`tts/pcm.rs`** — AVAudioEngine streaming playback: one float32 `AVAudioPCMBuffer`
  scheduled per synthesis chunk (non-interleaved, config rate/channels), completion detected
  by polling rendered frames vs scheduled (nil completion handler; no run-loop pumping —
  AVAudioEngine has no main-thread requirement, unlike AVSpeech).
- **`tts/moss_speaker.rs`** — `MossBackend`, the tier-1 `Speaker`: `speak` plans utterances
  (prompt assembly only); `wait` synthesizes chunk-by-chunk and schedules each chunk as it
  lands (audio starts after the first chunk's decode, never after the whole utterance), then
  drains to the scheduled total under a 180 s no-progress ceiling. The handle is `!Send`
  (`Rc<MossSynth>` — ownership transfer, not thread sharing; the `LoadedModel` contract is
  single-threaded), which pins speak+wait to one thread. `tts.rs`'s `SpeakHandle` became a
  per-backend enum (`AvSpeech` / `Moss`) behind the same wait/cancel surface; tier-0 paths
  byte-identical (rename only). `tts-say --moss TEXT` (env `RIIR_MOSS_ROOT`) prints the four
  stage placements (the no-silent-fallback visibility) and speaks.

## Gates (debug AND release profile, same verdicts)

| Cell | Result |
|---|---|
| **prompt_parity_g1c** | 24/24 G1c fixtures byte-identical — rows (256×17 i32), valid counts, and guard token counts all equal the pinned Python generator's output (the Rust SentencePiece + scaffolding construction is exact) |
| **packing_window** | 24 fixture sentences → 7 utterances, every one inside the window with well-formed shapes (padded width, guard floor ≥ 24) |
| **playback_chunk_gate** | fixture-0 utterance: 3 chunks, 122,880 frames (2.56 s @ 48 kHz stereo) scheduled, drained to 123,169 rendered frames through the real AVAudioEngine output |
| **speaker_wait_gate** | `speak(...).wait()` end to end through the `Speaker` trait — the call shape riir-react's `speak` verb makes |
| **cancel_before_wait_gate** | cancel ⇒ wait returns in <1 µs (no synthesis, no engine) |
| **T2 stream gate re-run** | `moss_stream_gates` still green — stream ≡ offline oracle, 261,120 bytes over 2 chunks (no regression from the tts.rs restructure) |
| **G3 postures** | `cargo check --all-targets` clean at default / `tts` / `tts-ane` / `--no-default-features`; `--target aarch64-unknown-linux-gnu --features tts-ane` clean (the new deps are target-scoped to macOS, mirroring the objc2 family); `cargo check --workspace` green |
| **Clippy** | `-D warnings` clean at the `tts-ane --all-targets` posture |

Box state: m3 (Apple M3 Max, macOS 27.2.1), AC power, interactive load ~10–21% CPU; no
latency claims are made in this record (the playback cells are functional gates; TTFA and
latency bars remain bench 1412's T3 numbers).

## Notes of record

- The tier-1 path does NOT require the main thread (the tier-0 AVSpeech check was
  deliberately not carried over): `speak` + `wait` on any ONE thread.
- `rate` is accepted and validated (0..=1) like tier-0 but has no effect — MOSS v1 carries
  no rate surface; `voice` names the loaded voice (`ava` default), any other name refuses
  `NotFound` (one pinned voice per load).
- Two en-route bugs the parity gate caught: a doubled `+ 1` in the valid-row formula
  (debug_assert fired before any fixture comparison), and a byte-vs-element slice in the
  gate's fixture reader (the gate printed lengths, not silent zeros — the fixture oracle
  architecture did its job).
- Layer placement stays mixed (frame stage 1179 ANE ops, `passes() == false`) — the landed
  T2 posture; the Speaker prints placements instead of claiming ANE end-to-end.

Commits: the T5 landing (this record rides it). Issue: `.issues/1392` §T5.
