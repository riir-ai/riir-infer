use riir_infer_audio::tts::{voices, AvSpeechBackend, SpeakOpts, Speaker};
fn main() -> std::io::Result<()> {
    let mut args = std::env::args().skip(1);
    match (args.next(), args.next()) {
        (Some(text), None) if text == "--voices" => {
            for (id, name) in voices()? {
                println!("{id}\t{name}");
            }
            Ok(())
        }
        (Some(text), None) => AvSpeechBackend.speak(&text, &SpeakOpts::default())?.wait(),
        _ => Err(std::io::Error::other("usage: tts-say TEXT | --voices")),
    }
}
