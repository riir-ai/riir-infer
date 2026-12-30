//! MOSS tier-1 streaming synthesis (issue 1392 T2): the product seam over
//! the pinned static export — `prefill_256` → per-frame `frame_16` +
//! `step_512` code generation → incremental codec `chunk_12` decode. Each
//! 12-frame codec group decodes the moment it completes, so
//! time-to-first-audio is bounded by prefill + 12 generation steps + one
//! codec chunk instead of the whole utterance.
//!
//! Decode-timing invariance (the T2 byte-identity gate): codec chunk k's
//! inputs are chunks 0..k's outputs (the carried key/value caches plus
//! `past_frames`), so decoding a chunk as soon as it completes is
//! bit-identical to decoding it after the whole utterance. Pinned by
//! `tests/moss_stream_gates.rs` against a test-local deferred decode and
//! validated against the buffered example oracle (`moss_diag` cell 6).
//!
//! Serving guard (verdict 2aa35077 r2): generation is capped at
//! [`MossSynth::guard_frames`] = min(375, max(24, 8 × text tokens)) frames.
//! A cap that runs past the model's 512-frame context is clamped to the
//! context (the caches physically hold 512 frames); exhausting either bound
//! without an end flag is a typed [`SynthesisError::GuardTripped`] — chunks
//! already yielded are real audio, the sub-chunk tail is discarded, the
//! refusal is terminal for the stream.
use crate::tts::moss::Stage;
use half::f16;
use riir_infer_ane::{ComputeUnits, LoadedModel, Placement, TensorInput as I, TensorOutput as O};
use std::fmt;
use std::path::Path;

/// Serving guard ceiling (verdict 2aa35077 r2).
pub const GUARD_CAP_FRAMES: usize = 375;
/// Serving guard floor (verdict 2aa35077 r2).
pub const GUARD_MIN_FRAMES: usize = 24;
/// Serving guard scaling: frames per text token.
pub const GUARD_TOKENS_PER_FRAME: usize = 8;
/// The model's generation context: prompt rows + generated frames share the
/// 512-frame KV caches, mask and RoPE positions.
pub const CONTEXT_FRAMES: usize = 512;
/// Codec frames per `chunk_12` decode group.
const CHUNK_FRAMES: usize = 12;
/// PCM samples per channel per codec frame (48 kHz stereo).
const SAMPLES_PER_FRAME: usize = 3840;
/// Codec audio output: two channels of a full 12-frame chunk.
const PCM_LEN: usize = 2 * CHUNK_FRAMES * SAMPLES_PER_FRAME;
/// Prompt grid rows (the prefill_256 input).
const PROMPT_ROWS: usize = 256;

fn bits(x: f64) -> u16 {
    f16::from_f64(x).to_bits()
}

fn f(x: u16) -> f32 {
    f16::from_bits(x).to_f32()
}

/// The Gumbel noise draw from the serving seed stream — byte-exact twin of
/// the diagnostic lanes' `noise` (one LCG step per u16).
fn noise(seed: &mut u64) -> u16 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let u = ((*seed >> 32) as f64 + 0.5) / 4294967296.;
    bits(-(-u.ln()).ln())
}

/// Typed synthesis refusals. Every variant is a loud, named outcome — never
/// a silent stop or a substitute output.
#[derive(Debug)]
pub enum SynthesisError {
    /// A stage call failed at the Core ML host.
    Model(riir_infer_ane::Error),
    /// `valid` (prompt rows consumed) must be 1..=[`PROMPT_ROWS`].
    BadPrompt { valid: usize },
    /// The sampled code row left the 0..1024 codebook at `pos`.
    BadAudioCode { pos: usize },
    /// The end flag was neither 0.0 nor a legal post-first-frame 1.0.
    UnexpectedEndFlag { pos: usize, flag: f32 },
    /// The guard cap (context-clamped) ran out before the end flag — the
    /// serving guard's typed trip; counted as a garble at scoring.
    GuardTripped { cap: usize },
}

impl From<riir_infer_ane::Error> for SynthesisError {
    fn from(e: riir_infer_ane::Error) -> Self {
        Self::Model(e)
    }
}

impl fmt::Display for SynthesisError {
    fn fmt(&self, w: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Model(e) => write!(w, "moss stage: {e}"),
            Self::BadPrompt { valid } => write!(
                w,
                "prompt rows {valid} outside 1..={PROMPT_ROWS} (prefill_256 grid)"
            ),
            Self::BadAudioCode { pos } => write!(w, "bad audio code at frame {pos}"),
            Self::UnexpectedEndFlag { pos, flag } => {
                write!(w, "unexpected end flag {flag} at frame {pos}")
            }
            Self::GuardTripped { cap } => write!(w, "no end flag before the {cap}-frame guard cap"),
        }
    }
}

impl std::error::Error for SynthesisError {}

/// One streamed piece of audio: interleaved stereo f16-bit words at 48 kHz
/// (`3840` samples per channel per frame), plus the codec frames it carries.
/// Concatenating every chunk's `pcm` byte-for-byte equals the offline
/// whole-file decode of the same codes (decode-timing invariance).
pub struct StreamChunk {
    pub pcm: Vec<u16>,
    pub frames: usize,
}

/// The four pinned MOSS stages of the serving posture, loaded and
/// digest-verified together. Constructed only through [`MossSynth::load`] —
/// consumers must inspect the returned placements before claiming an
/// end-to-end posture (`Stage::load` reports mixed placement, never silently
/// switches devices).
pub struct MossSynth {
    prefill: LoadedModel,
    step: LoadedModel,
    frame: LoadedModel,
    codec: LoadedModel,
}

impl MossSynth {
    /// Load `prefill_256`, `step_512`, `frame_16` and `chunk_12` under
    /// `units`, returning the four load placements in that order.
    pub fn load(
        root: &Path,
        units: ComputeUnits,
    ) -> Result<(Self, [Placement; 4]), SynthesisError> {
        let (prefill, p0) = Stage::Prefill256.load(root, units)?;
        let (step, p1) = Stage::Step512.load(root, units)?;
        let (frame, p2) = Stage::Frame16.load(root, units)?;
        let (codec, p3) = Stage::Chunk.load(root, units)?;
        Ok((
            Self {
                prefill,
                step,
                frame,
                codec,
            },
            [p0, p1, p2, p3],
        ))
    }

    /// A loaded stage handle for diagnostics and parity oracles. The synth
    /// itself stays constructible only through the pin-verified load.
    pub fn stage(&self, stage: Stage) -> &LoadedModel {
        match stage {
            Stage::Prefill256 => &self.prefill,
            Stage::Step512 => &self.step,
            Stage::Frame16 => &self.frame,
            Stage::Chunk => &self.codec,
            other => unreachable!("MossSynth loads no {other:?} stage"),
        }
    }

    /// The serving guard for a text of `text_tokens` tokens:
    /// min(375, max(24, 8 × tokens)) frames (verdict 2aa35077 r2).
    #[must_use]
    pub fn guard_frames(text_tokens: usize) -> usize {
        GUARD_CAP_FRAMES.min(
            text_tokens
                .saturating_mul(GUARD_TOKENS_PER_FRAME)
                .max(GUARD_MIN_FRAMES),
        )
    }

    /// Offline reference: all codes first, no codec decode. The stream must
    /// produce exactly these codes for the same seed and guard.
    pub fn synthesize_codes(
        &self,
        rows: &[i32],
        valid: usize,
        seed: u64,
        guard_frames: usize,
    ) -> Result<Vec<[i32; 16]>, SynthesisError> {
        let mut engine = GenState::new(rows, valid, seed, guard_frames)?;
        engine.prefill(self)?;
        while engine.pos < engine.limit {
            if engine.advance_frame(self)? {
                return Ok(std::mem::take(&mut engine.codes));
            }
        }
        Err(SynthesisError::GuardTripped { cap: guard_frames })
    }

    /// Streaming synthesis: the same generation as
    /// [`MossSynth::synthesize_codes`], with each completed 12-frame codec
    /// group decoded and yielded immediately. A terminal [`SynthesisError`]
    /// item ends the stream.
    pub fn stream<'a>(
        &'a self,
        rows: &'a [i32],
        valid: usize,
        seed: u64,
        guard_frames: usize,
    ) -> MossStream<'a> {
        MossStream {
            boot: Some(GenState::new(rows, valid, seed, guard_frames)),
            engine: None,
            synth: self,
            cache: cache_dims().map(|d| vec![0u16; d.iter().product()]),
            target: cache_dims().map(|d| vec![0u16; d.iter().product()]),
            pcm: vec![0u16; PCM_LEN],
            pending: Vec::with_capacity(CHUNK_FRAMES),
            frames_decoded: 0,
            done: false,
        }
    }
}

/// The codec cache names, shapes and their post-call outputs — the
/// `chunk_12` state chain (carried between chunks, in order).
const CACHE_NAMES: [&str; 8] = [
    "keys_0", "values_0", "keys_1", "values_1", "keys_2", "values_2", "keys_3", "values_3",
];
const NEXT_NAMES: [&str; 8] = [
    "new_keys_0",
    "new_values_0",
    "new_keys_1",
    "new_values_1",
    "new_keys_2",
    "new_values_2",
    "new_keys_3",
    "new_values_3",
];

fn cache_dims() -> [[usize; 4]; 8] {
    [
        [4, 4, 499, 64],
        [4, 4, 499, 64],
        [2, 4, 799, 64],
        [2, 4, 799, 64],
        [2, 4, 1199, 64],
        [2, 4, 1199, 64],
        [4, 4, 1599, 64],
        [4, 4, 1599, 64],
    ]
}

/// The generation state machine shared by the offline and streaming
/// surfaces: one prefill, then one frame per [`GenState::advance_frame`].
struct GenState<'a> {
    rows: &'a [i32],
    valid: usize,
    /// First position the guard refuses at (guard cap clamped to the
    /// 512-frame context).
    limit: usize,
    guard: usize,
    pos: usize,
    seed: u64,
    settings: [u16; 6],
    state: Vec<u16>,
    keys: Vec<u16>,
    values: Vec<u16>,
    seen: Vec<u16>,
    mask: [u16; CONTEXT_FRAMES],
    codes: Vec<[i32; 16]>,
}

impl<'a> GenState<'a> {
    fn new(
        rows: &'a [i32],
        valid: usize,
        seed: u64,
        guard_frames: usize,
    ) -> Result<Self, SynthesisError> {
        if valid == 0 || valid > PROMPT_ROWS {
            return Err(SynthesisError::BadPrompt { valid });
        }
        Ok(Self {
            rows,
            valid,
            limit: valid.saturating_add(guard_frames).min(CONTEXT_FRAMES),
            guard: guard_frames,
            pos: valid,
            seed,
            settings: [1., 1.25, 25., 0.95, 1.2, 1. / 1.2].map(bits),
            state: Vec::new(),
            keys: Vec::new(),
            values: Vec::new(),
            seen: Vec::new(),
            mask: [bits(-30000.); CONTEXT_FRAMES],
            codes: Vec::new(),
        })
    }

    fn prefill(&mut self, synth: &MossSynth) -> Result<(), SynthesisError> {
        let mut hidden = vec![0u16; PROMPT_ROWS * 768];
        let mut k = vec![0u16; 144 * PROMPT_ROWS * 64];
        let mut v = vec![0u16; k.len()];
        let rows = self.rows;
        let valid = self.valid;
        synth.prefill.predict_mixed(
            &[("rows", &[PROMPT_ROWS, 17], I::I32(rows))],
            &mut [
                ("hidden", &[PROMPT_ROWS, 768], O::F16(&mut hidden)),
                ("keys", &[12, 12, PROMPT_ROWS, 64], O::F16(&mut k)),
                ("values", &[12, 12, PROMPT_ROWS, 64], O::F16(&mut v)),
            ],
        )?;
        self.state = hidden[(valid - 1) * 768..valid * 768].to_vec();
        self.keys = vec![0u16; 144 * CONTEXT_FRAMES * 64];
        self.values = vec![0u16; self.keys.len()];
        for (dst, src) in [(&mut self.keys, &k), (&mut self.values, &v)] {
            for (a, b) in dst
                .as_chunks_mut::<32768>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<16384>().0)
            {
                a[..valid * 64].copy_from_slice(&b[..valid * 64]);
            }
        }
        self.seen = vec![0u16; 16 * 1024];
        self.mask[..valid].fill(0);
        Ok(())
    }

    /// Generate one frame. Assumes `pos < limit` (the callers check the
    /// guard). Returns `true` when the end flag finished the utterance
    /// cleanly.
    fn advance_frame(&mut self, synth: &MossSynth) -> Result<bool, SynthesisError> {
        debug_assert!(self.pos < self.limit);
        let pos = self.pos;
        let mut g = [0u16; 16 * 32];
        for book in g.as_chunks_mut::<32>().0 {
            book.fill_with(|| noise(&mut self.seed));
        }
        let tg: [u16; 2] = std::array::from_fn(|_| noise(&mut self.seed));
        let mut end = [0u16; 1];
        let mut sampled = [0u16; 16];
        let (state, seen, settings) = (&self.state, &self.seen, &self.settings);
        synth.frame.predict_mixed(
            &[
                ("hidden", &[1, 768], I::F16(state)),
                ("seen", &[16, 1024], I::F16(seen)),
                ("text_gumbel", &[1, 2], I::F16(&tg)),
                ("settings", &[1, 6], I::F16(settings)),
                ("gumbel", &[16, 32], I::F16(&g)),
            ],
            &mut [
                ("end", &[1, 1], O::F16(&mut end)),
                ("codes", &[1, 16], O::F16(&mut sampled)),
            ],
        )?;
        match f(end[0]) {
            1. if !self.codes.is_empty() => return Ok(true),
            0. => {}
            x => {
                return Err(SynthesisError::UnexpectedEndFlag { pos, flag: x });
            }
        }
        let mut row = [9i32; 17];
        for (i, id) in sampled.iter().enumerate() {
            let x = f(*id);
            if !(0.0..1024.).contains(&x) || x.fract() != 0. {
                return Err(SynthesisError::BadAudioCode { pos });
            }
            row[i + 1] = x as i32;
            self.seen[i * 1024 + x as usize] = bits(1.);
        }
        let code_row: [i32; 16] = row[1..]
            .try_into()
            .expect("row tail is exactly 16 codebooks");
        self.codes.push(code_row);
        let angles: [f64; 64] =
            std::array::from_fn(|j| pos as f64 * 10000f64.powf(-((j % 32) as f64) / 32.));
        let cos = angles.map(|x| bits(x.cos()));
        let sin = angles.map(|x| bits(x.sin()));
        let mut dk = [0u16; 144 * 64];
        let mut dv = [0u16; 144 * 64];
        let (keys, values, mask) = (&self.keys, &self.values, &self.mask);
        synth.step.predict_mixed(
            &[
                ("row", &[1, 17], I::I32(&row)),
                ("key_cache", &[12, 12, CONTEXT_FRAMES, 64], I::F16(keys)),
                ("value_cache", &[12, 12, CONTEXT_FRAMES, 64], I::F16(values)),
                ("mask", &[1, CONTEXT_FRAMES], I::F16(mask)),
                ("cos", &[1, 64], I::F16(&cos)),
                ("sin", &[1, 64], I::F16(&sin)),
            ],
            &mut [
                ("hidden", &[1, 768], O::F16(&mut self.state)),
                ("key", &[12, 12, 1, 64], O::F16(&mut dk)),
                ("value", &[12, 12, 1, 64], O::F16(&mut dv)),
            ],
        )?;
        for (dst, src) in [(&mut self.keys, &dk), (&mut self.values, &dv)] {
            for (a, b) in dst
                .as_chunks_mut::<32768>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<64>().0)
            {
                a[pos * 64..pos * 64 + 64].copy_from_slice(b);
            }
        }
        self.mask[pos] = 0;
        self.pos += 1;
        Ok(false)
    }
}

/// The streaming synthesis iterator: one item per completed codec group
/// (normally 12 frames; the final chunk carries the 1..=11 frame tail). A
/// terminal `Err` item is the last item the stream yields.
pub struct MossStream<'a> {
    boot: Option<Result<GenState<'a>, SynthesisError>>,
    engine: Option<GenState<'a>>,
    synth: &'a MossSynth,
    cache: [Vec<u16>; 8],
    target: [Vec<u16>; 8],
    pcm: Vec<u16>,
    pending: Vec<[i32; 16]>,
    frames_decoded: usize,
    done: bool,
}

impl MossStream<'_> {
    /// Decode the pending 1..=12 frames as one codec group. `past_frames`
    /// is the exact frame count decoded before this chunk, so a partial
    /// tail chunk and a deferred whole-file decode agree bit for bit.
    fn decode_pending(&mut self) -> Result<StreamChunk, SynthesisError> {
        let n = self.pending.len();
        debug_assert!((1..=CHUNK_FRAMES).contains(&n));
        let mut input = [0u16; CHUNK_FRAMES * 16];
        for (a, b) in input.iter_mut().zip(self.pending.as_flattened()) {
            *a = bits(*b as f64);
        }
        let past = [bits(self.frames_decoded as f64)];
        let mut ins: Vec<(&str, &[usize], I)> = Vec::with_capacity(2 + CACHE_NAMES.len());
        ins.push(("codes", &[CHUNK_FRAMES, 16], I::F16(&input)));
        ins.push(("past_frames", &[1, 1], I::F16(&past)));
        let mut outs: Vec<(&str, &[usize], O)> = Vec::with_capacity(1 + CACHE_NAMES.len());
        outs.push(("audio", &[2, PCM_LEN / 2], O::F16(&mut self.pcm)));
        let dims = cache_dims();
        let mut next = std::mem::take(&mut self.target);
        for (j, buf) in next.iter_mut().enumerate() {
            ins.push((CACHE_NAMES[j], &dims[j], I::F16(&self.cache[j])));
            outs.push((NEXT_NAMES[j], &dims[j], O::F16(buf)));
        }
        self.synth.codec.predict_mixed(&ins, &mut outs)?;
        std::mem::swap(&mut self.cache, &mut next);
        self.target = next;
        let mut out = Vec::with_capacity(n * SAMPLES_PER_FRAME * 2);
        for t in 0..n * SAMPLES_PER_FRAME {
            out.push(self.pcm[t]);
            out.push(self.pcm[t + PCM_LEN / 2]);
        }
        self.frames_decoded += n;
        self.pending.clear();
        Ok(StreamChunk {
            pcm: out,
            frames: n,
        })
    }
}

impl Iterator for MossStream<'_> {
    type Item = Result<StreamChunk, SynthesisError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        if self.engine.is_none() {
            match self.boot.take() {
                Some(Ok(mut state_machine)) => {
                    if let Err(e) = state_machine.prefill(self.synth) {
                        self.done = true;
                        return Some(Err(e));
                    }
                    self.engine = Some(state_machine);
                }
                Some(Err(e)) => {
                    self.done = true;
                    return Some(Err(e));
                }
                None => {
                    self.done = true;
                    return None;
                }
            }
        }
        let engine = self.engine.as_mut().expect("booted above");
        loop {
            if engine.pos >= engine.limit {
                self.done = true;
                return Some(Err(SynthesisError::GuardTripped { cap: engine.guard }));
            }
            match engine.advance_frame(self.synth) {
                Err(e) => {
                    self.done = true;
                    return Some(Err(e));
                }
                Ok(true) => {
                    self.done = true;
                    if !self.pending.is_empty() {
                        return Some(self.decode_pending());
                    }
                    return None;
                }
                Ok(false) => {
                    self.pending.push(
                        *engine
                            .codes
                            .last()
                            .expect("advance_frame pushed one code row"),
                    );
                    if self.pending.len() == CHUNK_FRAMES {
                        return Some(self.decode_pending());
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_math() {
        assert_eq!(MossSynth::guard_frames(0), 24);
        assert_eq!(MossSynth::guard_frames(3), 24);
        assert_eq!(MossSynth::guard_frames(10), 80);
        assert_eq!(MossSynth::guard_frames(100), GUARD_CAP_FRAMES);
        assert_eq!(MossSynth::guard_frames(1000), GUARD_CAP_FRAMES);
    }

    /// The context clamp: a long prompt's guard is limited to the frames
    /// that physically fit after the prompt rows.
    #[test]
    fn prompt_refusals() {
        for valid in [0, PROMPT_ROWS + 1] {
            assert!(matches!(
                GenState::new(&[0; PROMPT_ROWS * 17], valid, 1, 100),
                Err(SynthesisError::BadPrompt { .. })
            ));
        }
        let engine =
            GenState::new(&[0; PROMPT_ROWS * 17], PROMPT_ROWS, 1, GUARD_CAP_FRAMES).expect("legal");
        assert_eq!(engine.limit, CONTEXT_FRAMES);
    }

    /// The seed stream is a pure function of the seed — pinning the exact
    /// noise draws the diagnostic lanes replay.
    #[test]
    fn noise_stream_deterministic() {
        let mut a = 0x1392u64;
        let mut b = 0x1392u64;
        for _ in 0..64 {
            assert_eq!(noise(&mut a), noise(&mut b));
        }
        let mut s = 0x1392u64;
        let first: [u16; 4] = std::array::from_fn(|_| noise(&mut s));
        assert_ne!(first[0], first[1]);
    }
}
