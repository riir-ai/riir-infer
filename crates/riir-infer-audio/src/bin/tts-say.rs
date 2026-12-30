use riir_infer_audio::tts::{AvSpeechBackend, SpeakOpts, Speaker, voices};
fn main() -> std::io::Result<()> {
    let mut args = std::env::args().skip(1);
    match (args.next(), args.next()) {
        (Some(flag), None) if flag == "--voices" => {
            for (id, name) in voices()? {
                println!("{id}\t{name}");
            }
            Ok(())
        }
        (Some(flag), Some(text)) if flag == "--moss" => {
            #[cfg(all(feature = "tts-ane", target_os = "macos"))]
            {
                moss_say(&text)
            }
            #[cfg(not(all(feature = "tts-ane", target_os = "macos")))]
            {
                let _ = text;
                Err(std::io::Error::other(
                    "tts-say --moss needs a macOS build with --features tts-ane",
                ))
            }
        }
        (Some(text), None) => AvSpeechBackend.speak(&text, &SpeakOpts::default())?.wait(),
        _ => Err(std::io::Error::other(
            "usage: tts-say TEXT | --voices | --moss TEXT",
        )),
    }
}

/// The tier-1 arm: load the pinned MOSS root (RIIR_MOSS_ROOT — packages +
/// config + tokenizer + voices), print the stage placements (the
/// no-silent-fallback visibility), speak.
#[cfg(all(feature = "tts-ane", target_os = "macos"))]
fn moss_say(text: &str) -> std::io::Result<()> {
    use riir_infer_ane::ComputeUnits;
    use riir_infer_audio::tts::moss_speaker::MossBackend;

    let root = std::env::var("RIIR_MOSS_ROOT").map_err(|_| {
        std::io::Error::other("set RIIR_MOSS_ROOT (the pinned MOSS root, issue 1392)")
    })?;
    let (backend, placements) =
        MossBackend::load(std::path::Path::new(&root), ComputeUnits::CpuAndNe, None)?;
    println!(
        "moss placements: ane_ops = {} / {} / {} / {} (full ANE: {})",
        placements[0].ane_ops,
        placements[1].ane_ops,
        placements[2].ane_ops,
        placements[3].ane_ops,
        placements.iter().all(|p| p.passes()),
    );
    backend.speak(text, &SpeakOpts::default())?.wait()
}
