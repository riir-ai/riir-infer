//! Call speak and wait on the macOS main thread. The first utterance starts
//! immediately. Wait drives the run loop and submits subsequent chunks.
//! Dropping the handle cancels playback. Rate uses Apple's 0..=1 scale.
use std::io::{Error, ErrorKind, Result};

pub type TtsError = Error;
#[derive(Default, Debug)]
pub struct SpeakOpts {
    /// Installed identifier or exact display name.
    pub voice: Option<String>,
    pub rate: Option<f32>,
}
pub trait Speaker {
    fn speak<'a>(&self, text: &'a str, opts: &SpeakOpts) -> Result<SpeakHandle<'a>>;
}
pub struct AvSpeechBackend;
pub use platform::AvHandle;
#[cfg(target_os = "macos")]
pub use platform::AvSession;
pub use platform::voices;

/// What a [`Speaker`] returns: one playback handle per backend behind a
/// single `wait`/`cancel` surface. `wait` consumes the handle and drives
/// playback to the end; `cancel` stops a not-yet-waited handle; dropping a
/// handle cancels (each variant owns its own `Drop`).
pub enum SpeakHandle<'a> {
    AvSpeech(AvHandle<'a>),
    #[cfg(all(feature = "tts-ane", target_os = "macos"))]
    Moss(moss_speaker::MossHandle<'a>),
}

impl SpeakHandle<'_> {
    pub fn cancel(&self) {
        match self {
            Self::AvSpeech(h) => h.cancel(),
            #[cfg(all(feature = "tts-ane", target_os = "macos"))]
            Self::Moss(h) => h.cancel(),
        }
    }
    pub fn wait(self) -> Result<()> {
        match self {
            Self::AvSpeech(h) => h.wait(),
            #[cfg(all(feature = "tts-ane", target_os = "macos"))]
            Self::Moss(h) => h.wait(),
        }
    }
}

#[cfg(any(target_os = "macos", test))]
fn chunks(mut text: &str) -> impl Iterator<Item = &str> {
    std::iter::from_fn(move || {
        text = text.trim_start();
        if text.is_empty() {
            return None;
        }
        let mut end = text.len();
        let mut space = 0;
        for (n, (i, c)) in text.char_indices().enumerate() {
            if n == 512 {
                end = if space > 0 { space } else { i };
                break;
            }
            if matches!(c, '.' | '?' | '!' | '。' | '？' | '！' | '\n') {
                end = i + c.len_utf8();
                break;
            }
            if c.is_whitespace() {
                space = i
            }
        }
        let (part, rest) = text.split_at(end);
        text = rest;
        Some(part.trim_end())
    })
}

impl Speaker for AvSpeechBackend {
    fn speak<'a>(&self, text: &'a str, opts: &SpeakOpts) -> Result<SpeakHandle<'a>> {
        if text.trim().is_empty() || opts.rate.is_some_and(|r| !(0.0..=1.0).contains(&r)) {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "expected text and a finite rate in 0..=1",
            ));
        }
        platform::start(text, opts).map(SpeakHandle::AvSpeech)
    }
}

#[cfg(not(target_os = "macos"))]
mod platform {
    use super::*;
    pub struct AvHandle<'a>(&'a std::convert::Infallible);
    impl AvHandle<'_> {
        pub fn wait(self) -> Result<()> {
            match *self.0 {}
        }
        pub fn cancel(&self) {
            match *self.0 {}
        }
    }
    pub fn voices() -> Result<Vec<(String, String)>> {
        Err(unsupported())
    }
    pub(super) fn start<'a>(_: &'a str, _: &SpeakOpts) -> Result<AvHandle<'a>> {
        Err(unsupported())
    }
    fn unsupported() -> Error {
        Error::new(ErrorKind::Unsupported, "AVSpeech requires macOS")
    }
}

#[cfg(target_os = "macos")]
mod platform {
    use super::*;
    use objc2::{
        MainThreadMarker,
        rc::{Retained, autoreleasepool},
    };
    use objc2_avf_audio::{
        AVSpeechBoundary, AVSpeechSynthesisVoice as Voice, AVSpeechSynthesizer, AVSpeechUtterance,
    };
    use objc2_foundation::{NSDate, NSRunLoop, NSString};

    use objc2::{
        AnyThread, DefinedClass, define_class, msg_send,
        runtime::{NSObject, NSObjectProtocol, ProtocolObject},
    };
    use objc2_avf_audio::AVSpeechSynthesizerDelegate;
    use std::{
        cell::Cell,
        sync::atomic::{AtomicU8, Ordering},
        time::{Duration, Instant},
    };

    const PENDING: u8 = 0;
    const FINISHED: u8 = 1;
    const CANCELLED: u8 = 2;
    define_class!(
        // SAFETY: NSObject subclass with thread-safe atomic state only.
        #[unsafe(super(NSObject))]
        #[name = "RiirAudioSpeechDelegate"]
        #[ivars=AtomicU8]
        struct Delegate;
        unsafe impl NSObjectProtocol for Delegate {}
        unsafe impl AVSpeechSynthesizerDelegate for Delegate {
            #[unsafe(method(speechSynthesizer:didFinishSpeechUtterance:))]
            fn finished(&self, _s: &AVSpeechSynthesizer, _u: &AVSpeechUtterance) {
                self.ivars().store(FINISHED, Ordering::Release);
            }
            #[unsafe(method(speechSynthesizer:didCancelSpeechUtterance:))]
            fn cancelled(&self, _s: &AVSpeechSynthesizer, _u: &AVSpeechUtterance) {
                self.ivars().store(CANCELLED, Ordering::Release);
            }
        }
    );

    pub fn voices() -> Result<Vec<(String, String)>> {
        // SAFETY: read-only enumeration of retained system objects.
        unsafe {
            Ok(Voice::speechVoices()
                .iter()
                .map(|v| (v.identifier().to_string(), v.name().to_string()))
                .collect())
        }
    }
    pub struct AvHandle<'a> {
        session: AvSession,
        remaining: Box<dyn Iterator<Item = &'a str> + 'a>,
    }
    /// Main-thread system voice retained across sequential requests.
    pub struct AvSession {
        synth: Retained<AVSpeechSynthesizer>,
        delegate: Retained<Delegate>,
        voice: Option<Retained<Voice>>,
        rate: Option<f32>,
        cancelled: Cell<bool>,
        _main: MainThreadMarker,
    }
    pub(super) fn start<'a>(text: &'a str, opts: &SpeakOpts) -> Result<AvHandle<'a>> {
        let mut h = AvHandle {
            session: AvSession::new(opts)?,
            remaining: Box::new(chunks(text)),
        };
        h.next_chunk();
        Ok(h)
    }
    impl AvHandle<'_> {
        fn next_chunk(&mut self) -> bool {
            let Some(text) = self.remaining.next() else {
                return false;
            };
            self.session.submit(text);
            true
        }
        pub fn cancel(&self) {
            self.session.cancel()
        }
        pub fn wait(mut self) -> Result<()> {
            while !self.session.cancelled.get() {
                self.session.wait_chunk(&mut || false)?;
                if !self.next_chunk() {
                    break;
                }
            }
            Ok(())
        }
    }
    impl AvSession {
        pub fn new(opts: &SpeakOpts) -> Result<Self> {
            if opts.rate.is_some_and(|r| !(0.0..=1.0).contains(&r)) {
                return Err(Error::new(ErrorKind::InvalidInput, "invalid speech rate"));
            }
            let main = MainThreadMarker::new()
                .ok_or_else(|| Error::other("speech requires the main thread"))?;
            // SAFETY: create on main thread and retain the selected voice across utterances.
            let (synth, voice) = unsafe {
                let voice = if let Some(key) = &opts.voice {
                    Some(
                        Voice::speechVoices()
                            .iter()
                            .find(|v| {
                                v.identifier().to_string() == *key || v.name().to_string() == *key
                            })
                            .ok_or_else(|| {
                                Error::new(ErrorKind::NotFound, "unknown system voice")
                            })?,
                    )
                } else {
                    None
                };
                (AVSpeechSynthesizer::new(), voice)
            };
            // SAFETY: initialize NSObject after ivars and retain the weak delegate in the handle.
            let delegate: Retained<Delegate> = unsafe {
                let obj = Delegate::alloc().set_ivars(AtomicU8::new(PENDING));
                msg_send![super(obj), init]
            };
            unsafe { synth.setDelegate(Some(ProtocolObject::from_ref(&*delegate))) }
            Ok(Self {
                delegate,
                synth,
                voice,
                rate: opts.rate,
                cancelled: Cell::new(false),
                _main: main,
            })
        }
        /// Stop requests are polled on the main run loop. Discard this session
        /// after interruption or failure to isolate late delegate callbacks.
        pub fn play(&mut self, text: &str, mut stop: impl FnMut() -> bool) -> Result<()> {
            if self.cancelled.get() || text.trim().is_empty() {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "closed session or empty speech",
                ));
            }
            for part in chunks(text) {
                self.submit(part);
                if let Err(error) = self.wait_chunk(&mut stop) {
                    self.cancel();
                    return Err(error);
                }
            }
            Ok(())
        }
        fn submit(&self, text: &str) {
            // SAFETY: a fresh utterance, configured before enqueue, with validated rate.
            // AVSpeech retains the utterance until playback ends.
            autoreleasepool(|_| unsafe {
                let u = AVSpeechUtterance::speechUtteranceWithString(&NSString::from_str(text));
                u.setVoice(self.voice.as_deref());
                if let Some(rate) = self.rate {
                    u.setRate(rate)
                }
                self.delegate.ivars().store(PENDING, Ordering::Release);
                self.synth.speakUtterance(&u);
            });
        }
        pub fn cancel(&self) {
            if !self.cancelled.replace(true) {
                // SAFETY: the retained synthesizer stays on its creating thread.
                unsafe {
                    self.synth
                        .stopSpeakingAtBoundary(AVSpeechBoundary::Immediate);
                }
            }
        }
        fn wait_chunk(&self, stop: &mut impl FnMut() -> bool) -> Result<()> {
            let run = NSRunLoop::currentRunLoop();
            let started = Instant::now();
            loop {
                if stop() {
                    return Err(Error::new(ErrorKind::Interrupted, "speech interrupted"));
                }
                match self.delegate.ivars().load(Ordering::Acquire) {
                    FINISHED => break,
                    CANCELLED => {
                        return Err(Error::new(
                            ErrorKind::Interrupted,
                            "speech cancelled by system",
                        ));
                    }
                    _ if started.elapsed() > Duration::from_secs(180) => {
                        return Err(Error::new(
                            ErrorKind::TimedOut,
                            "AVSpeech completion missing",
                        ));
                    }
                    _ => autoreleasepool(|_| {
                        run.runUntilDate(&NSDate::dateWithTimeIntervalSinceNow(0.01))
                    }),
                }
            }
            Ok(())
        }
    }
    impl Drop for AvSession {
        fn drop(&mut self) {
            self.cancel()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_unicode() {
        assert_eq!(
            chunks(" Hello!\n你好。 Next").collect::<Vec<_>>(),
            ["Hello!", "你好。", "Next"]
        );
        let long = "ผ".repeat(1300);
        let parts = chunks(&long).collect::<Vec<_>>();
        assert_eq!(parts.concat(), long);
        assert!(parts.iter().all(|s| s.chars().count() <= 512));
    }
    #[test]
    fn invalid_inputs() {
        assert!(AvSpeechBackend.speak("  ", &SpeakOpts::default()).is_err());
        for rate in [f32::NAN, -1., 1.1] {
            assert!(
                AvSpeechBackend
                    .speak(
                        "x",
                        &SpeakOpts {
                            rate: Some(rate),
                            voice: None
                        }
                    )
                    .is_err()
            );
        }
    }
}

/// Pinned MOSS stage loader for placement qualification. No playback fallback.
#[cfg(all(feature = "tts-ane", target_os = "macos"))]
pub mod moss;

/// MOSS tier-1 streaming synthesis over the pinned stages (issue 1392 T2).
#[cfg(all(feature = "tts-ane", target_os = "macos"))]
pub mod moss_synth;

/// AVAudioEngine streaming playback — the tier-1 PCM half (issue 1392 T5).
#[cfg(all(feature = "tts-ane", target_os = "macos"))]
pub mod pcm;

/// The MOSS text front-end: SentencePiece encoding + the exported prompt
/// scaffolding, assembled as the pinned fixture generator builds them
/// (issue 1392 T5).
#[cfg(all(feature = "tts-ane", target_os = "macos"))]
pub mod moss_prompt;

/// The tier-1 `Speaker`: MOSS synthesis streamed into AVAudioEngine playback
/// (issue 1392 T5).
#[cfg(all(feature = "tts-ane", target_os = "macos"))]
pub mod moss_speaker;
