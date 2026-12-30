# 1412 — i1392 T2 streaming + T3 GOAT cells (MOSS tier-1 TTS)

**Status:** LANDED — T2 streaming byte-identity + G1c standing read PASS + G2 latency PASS ×2 bars. Lease zed-b234b9a0@m3 (issue 1392), verdict 2aa35077 round 2 AGREE governs the bars. Probe commits: T2 landing + this cell's landing (this commit).

**Bars (pre-registered before any read — issue 1392, verdict 2aa35077 round 2):**

- **G1c duration:** paired NE/CPU geometric-mean duration ratio, 90% CI bootstrapped by fixture within [0.90, 1.10]; at most 3/96 NE guard trips. Read on 24 FRESH fixtures × 4 FRESH seeds (distinct from the G1-v2 set {0xA1392, 0x5EED1, 0xD00D2, 0x31337} and the diagnostic seeds {1392, 0xBEEF, 0xC0FFEE}), guard armed on BOTH arms, multi-sentence inputs included (8 single / 8 two-sentence / 8 three-sentence texts, `scripts/moss_g1c_texts.json` — the fixture script gained an optional texts-file arg).
- **G2 latency:** tier-1 TTFA on a 3-sentence input ≤ 800 ms cold / ≤ 300 ms warm, quiet box, preflight PROVENANCE quoted.
- **Streaming identity (the round-2 T2 condition):** the streaming path must produce codes and PCM IDENTICAL to the offline path for the same seed and guard — if identical, G1b carries over.

**Results:**

- **Streaming identity: PASS (structural + measured).** `tts/moss_synth.rs` streams one `StreamChunk` per completed 12-frame codec group over the SAME generation loop as the offline `synthesize_codes`; codec chunk k's inputs are chunks 0..k's outputs (carried caches + `past_frames`), so decode-at-completion is bit-identical to decode-at-end. Measured: moss_diag cell 6, NE arm, guard 375, 2 seeds × 3 fixtures — `codes_match=true` AND `pcm_match=true` on 6/6 vs the buffered example oracle; **all 6 m3 streamed outputs byte-identical to the landed amo c4 NE files** (cross-box: m3 NE ≡ amo NE bit for bit — this box is a valid generation rig for the lane). Standing gate `tests/moss_stream_gates.rs` (stream vs test-local deferred decode, byte-equal + determinism). **G1b (UB95 4.17pp) carries over to the streaming path per the round-2 condition.**
- **G1c: PASS.** 24 fresh fixtures × 4 fresh seeds {0x6A11F, 0x2C7E9, 0x9F03B, 0xB4D57} × 2 arms = **192/192 terminated, ZERO guard trips on both arms** (the G1-v2 read had 1/96 NE run-away on short fixtures; the fresh multi-sentence set has none). 96/96 pairs: geo-mean ratio **1.0090**, 90% CI **[0.9907, 1.0281]** (bootstrap by fixture, seed 1392, 10k resamples; scorer `scripts/moss_g1c_score.py`) — inside [0.90, 1.10] with ~9× margin on the CI width bar. Multi-sentence fixtures (26–34 sp tokens, guards 208–272) show no duration shift and no run-aways — the class G1b's claim scope did not cover now reads clean on the duration axis.
- **G2: PASS both bars.** `examples/moss_g2.rs` (fixture 16: three sentences, 26 tokens, guard 208; 5 interleaved rounds × [fresh load → cold synthesis → 2 warm syntheses], NE arm): **cold TTFA p50 = 105.2 ms** (bar ≤ 800 ms, 7.6×), **warm TTFA p50 = 86.7 ms** (bar ≤ 300 ms, 3.5×). Full 3-sentence utterance ≈ 520–545 ms total (79 frames ≈ 6.3 s of audio, ~12× realtime). Model load ≈ 1.13 s per round (excluded from TTFA; the bar bounds time-to-first-AUDIO from synthesis start).
- **G3: PASS.** `tts-ane` compiles clean at `-D warnings` on default / no-default / tts / tts-ane postures + the whole workspace; the tier-0 AVSpeech surface is untouched by the landing (its two tests still pass under `tts`); off-macOS the lane is the established `#![cfg(all(feature, target_os))]` empty-resolve posture (vad-ane/clef-ane shape — compiles to nothing, never a dep failure).
- **G4: PASS (source census).** The PCM/chunk path allocates BOUNDED, never per-sample: one `Vec::with_capacity(n * 7680)` per yielded chunk (≤ 184 KB, exact-capacity), the codec PCM buffer + the two 12.7 MB cache sets are allocated once per stream, per-frame temporaries (`g` 512×u16, `tg`, `dk`/`dv`, `cos`/`sin`, `row`) are stack arrays, and the codec call's tensor tuples are two fixed-capacity Vecs per chunk. Generation state (caches/state/seen/mask) is allocated once at prefill. No per-sample allocation anywhere on the yield path.

**PROVENANCE (bench_preflight, quoted verbatim):** `power=AC Power load=2.71 swap=6001.38M canary=skipped powermode=2(high) ane=ok` — m3 (M3 Max, 16 cores), 2026-12-31 04:2x local (GMT+7), macOS 27.2.1. The G1c generation leg ran at load ~2.4–3.1 on the same box (functional counts + ratios, not a latency cell); the G2 cell ran under the quoted PROVENANCE.

**Reproduce:**

```sh
# fixtures (fresh texts) + the standing read, fresh seeds via MOSS_GATE_SEEDS:
uv run --no-project --with sentencepiece --with blake3 \
  scripts/moss_fixtures.py .raw/moss-1392 .raw/moss-1392-fixtures-g1c scripts/moss_g1c_texts.json
MOSS_GATE_SEEDS=0x6A11F,0x2C7E9,0x9F03B,0xB4D57 \
  cargo run --release -p riir-infer-audio --features tts-ane --example moss_diag -- \
  .raw/moss-1392 .raw/moss-1392-prompts .raw/moss-1392-g1c .raw/moss-1392-fixtures-g1c
python3 scripts/moss_g1c_score.py .raw/moss-1392-g1c/gate_manifest.jsonl

# G2 (quote bench_preflight PROVENANCE beside the RESULT line):
../riir-reflex/scripts/bench_preflight.sh
MOSS_G2_FIXTURES=$PWD/.raw/moss-1392-fixtures-g1c \
  cargo run --release -p riir-infer-audio --features tts-ane --example moss_g2 -- .raw/moss-1392

# streaming identity (cell 6 + the standing gate):
MOSS_DIAG_ONLY=6 cargo run --release -p riir-infer-audio --features tts-ane --example moss_diag -- \
  .raw/moss-1392 .raw/moss-1392-prompts <out>
RIIR_MOSS_1392_ROOT=$PWD/.raw/moss-1392 RIIR_MOSS_1392_PROMPTS=$PWD/.raw/moss-1392-prompts \
  cargo test -p riir-infer-audio --features tts-ane --test moss_stream_gates -- --ignored --nocapture
```

**Claim scope:** tier-1 MOSS streaming synthesis, ONE voice (Ava), English, ≤ 34-token utterances measured, NE posture on Apple silicon (M3 ≡ M5 bit-identical on the 6-pair cross-box check). NOT claimed: other voices/languages, >512-frame-context utterances (typed `GuardTripped`), playback wiring (the PCM chunks are the seam; a Speaker-trait playback impl is future work), promotion to default (tier-1 stays opt-in per the round-2 decree — the remaining promotion input is the owner call recorded in the issue).

**Addendum 2026-12-31 (the default-flip verdict, session `c3441de4` r1 AGREE, option A):** the promotion question is CLOSED — tier-1 stays opt-in (record + reopen conditions in issue 1392's verdict section, then HISTORY.md at the file removal). Playback wiring landed after this record (bench 1414, renumbered from 1413 after a dual allocation with the i1394 lane), closing the seam named above. Two record corrections folded: quality evidence is NOT duration parity alone — G1b's Whisper round-trip (96 pairs, garble NE 3.12% vs CPU 2.08%, delta UB 4.17pp vs the 10pp bar) is the broader intelligibility read; and "keep the evaluation fixture out of shipped defaults" is OUR T0 decision text, never upstream model-card language.
