//! The tier-1 [`Speaker`]: MOSS synthesis streamed into AVAudioEngine
//! playback (issue 1392 T5). `speak` plans utterances — prompt assembly
//! only, no synthesis; `wait` synthesizes chunk-by-chunk and schedules each
//! chunk's PCM as it lands, so audio starts after the first chunk's decode,
//! never after the whole utterance (the ~12× realtime synthesis margin
//! keeps the engine's queue ahead). Unlike AVSpeech (which needs the main
//! thread and its run loop), the tier-1 path is caller-thread: `speak` and
//! `wait` must run on ONE thread (the handle is `!Send`, which pins it;
//! the `LoadedModel` contract is single-threaded and AVAudioEngine has no
//! main-thread requirement), and dropping or cancelling the handle before
//! `wait` means nothing was played. `rate` is accepted and validated like
//! tier-0 but has no effect — MOSS v1 carries no rate surface.

use riir_infer_ane::{ComputeUnits, Placement};
use std::cell::Cell;
use std::io::{Error, ErrorKind, Result};
use std::marker::PhantomData;
use std::path::Path;
use std::rc::Rc;
use std::time::{Duration, Instant};

use super::moss_prompt::MossPrompt;
use super::moss_synth::MossSynth;
use super::pcm::PcmPlayer;
use super::{SpeakHandle, SpeakOpts, Speaker};

/// The lane's standing seed — the G1c/G2 posture. Same-seed synthesis is the
/// landed reproducibility contract; the Speaker does not re-roll.
const LANE_SEED: u64 = 0x1392;

/// The drain poll's no-progress ceiling: a stalled render is an engine
/// fault, not a long utterance (playback progress advances at realtime).
const STALL: Duration = Duration::from_secs(180);
const POLL: Duration = Duration::from_millis(10);

pub struct MossBackend {
    synth: Rc<MossSynth>,
    prompt: MossPrompt,
}

impl MossBackend {
    /// Load the pinned MOSS stages plus the text front-end from `root`
    /// (the packages + `config.json` + `tokenizer.model` + `voices/`).
    /// Returns the four stage placements — inspect them before claiming an
    /// end-to-end ANE posture (the no-silent-fallback law).
    pub fn load(
        root: &Path,
        units: ComputeUnits,
        voice: Option<&str>,
    ) -> Result<(Self, [Placement; 4])> {
        let (synth, placements) =
            MossSynth::load(root, units).map_err(|e| Error::other(e.to_string()))?;
        let prompt = MossPrompt::load(root, voice)?;
        Ok((
            Self {
                synth: Rc::new(synth),
                prompt,
            },
            placements,
        ))
    }

    /// The loaded voice name (the front-end's pinned reference speaker).
    pub fn voice(&self) -> &str {
        self.prompt.voice()
    }
}

impl Speaker for MossBackend {
    fn speak<'a>(&self, text: &'a str, opts: &SpeakOpts) -> Result<SpeakHandle<'a>> {
        if text.trim().is_empty() || opts.rate.is_some_and(|r| !(0.0..=1.0).contains(&r)) {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "expected text and a finite rate in 0..=1",
            ));
        }
        if opts.voice.as_deref().is_some_and(|v| v != self.voice()) {
            let v = opts.voice.as_deref().unwrap_or_default();
            return Err(Error::new(
                ErrorKind::NotFound,
                format!(
                    "unknown MOSS voice {v:?}; this backend loaded {:?} (one pinned voice per load)",
                    self.voice()
                ),
            ));
        }
        let utts = self.prompt.plan(text)?;
        Ok(SpeakHandle::Moss(MossHandle {
            synth: Rc::clone(&self.synth),
            utts,
            sample_rate: self.prompt.sample_rate(),
            cancelled: Cell::new(false),
            _text: PhantomData,
        }))
    }
}

/// The tier-1 playback handle: owns the planned utterances and the shared
/// synth; `wait` builds the player, streams every utterance into it and
/// drains until the scheduled audio has rendered.
pub struct MossHandle<'a> {
    /// Ownership transfer from the backend, not thread sharing — the lane
    /// is single-threaded (the `LoadedModel` contract), so `Rc` is exact.
    synth: Rc<MossSynth>,
    utts: Vec<super::moss_prompt::Utterance>,
    sample_rate: f64,
    cancelled: Cell<bool>,
    /// The trait pins the handle to the text borrow; MOSS materializes its
    /// prompts at `speak` time, so this is the contract marker only.
    _text: PhantomData<&'a str>,
}

impl MossHandle<'_> {
    /// Cancel a not-yet-waited handle: nothing has played, so `wait` will
    /// answer `Ok` immediately. Without `wait` MOSS never plays, so this is
    /// the whole cancel surface.
    pub fn cancel(&self) {
        self.cancelled.set(true);
    }

    pub fn wait(self) -> Result<()> {
        let MossHandle {
            synth,
            utts,
            sample_rate,
            cancelled,
            _text,
        } = self;
        if cancelled.get() {
            return Ok(());
        }
        let player = PcmPlayer::new(sample_rate)?;
        player.play();
        {
            let synth: &MossSynth = &synth;
            for utt in &utts {
                for chunk in synth.stream(&utt.rows, utt.valid, LANE_SEED, utt.guard) {
                    match chunk {
                        Ok(c) => player.schedule_f16_stereo(&c.pcm)?,
                        Err(e) => return Err(Error::other(format!("moss synthesis refused: {e}"))),
                    }
                }
            }
        }
        // Drain: rendered frames catch up with the scheduled total. Bounded
        // by the no-progress ceiling, not by the utterance count.
        let mut last = 0u64;
        let mut since = Instant::now();
        loop {
            let played = player.played_frames();
            if played >= player.scheduled_frames() {
                break;
            }
            if played > last {
                last = played;
                since = Instant::now();
            } else if since.elapsed() > STALL {
                return Err(Error::new(ErrorKind::TimedOut, "tier-1 playback stalled"));
            }
            std::thread::sleep(POLL);
        }
        player.stop();
        Ok(())
    }
}
