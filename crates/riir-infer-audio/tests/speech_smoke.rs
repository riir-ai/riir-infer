//! Run with --test speech_smoke -- --ignored on a Mac with audio access.
use riir_infer_audio::tts::{voices, AvSpeechBackend, SpeakOpts, Speaker};

fn main() {
    let backend = AvSpeechBackend;
    let opts = SpeakOpts::default();
    assert!(backend.speak(" ", &opts).is_err());
    #[cfg(not(target_os = "macos"))]
    assert_eq!(
        voices().unwrap_err().kind(),
        std::io::ErrorKind::Unsupported
    );
    #[cfg(target_os = "macos")]
    if std::env::args().any(|a| a == "--ignored") {
        assert!(!voices().unwrap().is_empty());
        let bad = SpeakOpts {
            voice: Some("riir.invalid.voice".into()),
            rate: None,
        };
        assert!(backend.speak("Test", &bad).is_err());
        let h = backend
            .speak("Cancel. This sentence should never play.", &opts)
            .unwrap();
        h.cancel();
        h.cancel();
        h.wait().unwrap();
        backend
            .speak("Hello. Speech test.", &opts)
            .unwrap()
            .wait()
            .unwrap();
        println!("AVSpeech cancellation and two finish callbacks passed");
    }
}
