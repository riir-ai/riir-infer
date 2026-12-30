//! cargo run -p riir-infer-audio --features tts-ane --example moss_placement -- ROOT
#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use riir_infer_audio::tts::moss::Stage;
    let root = std::env::args_os().nth(1).ok_or("expected package root")?;
    let mut passed = true;
    for stage in Stage::ALL {
        match stage.probe(std::path::Path::new(&root)) {
            Ok(p) => {
                println!("{stage:?} {p:?} passes={}", p.passes());
                passed &= p.passes();
            }
            Err(e) => {
                eprintln!("{stage:?}: {e}");
                passed = false;
            }
        }
    }
    if !passed {
        return Err("full ANE placement refused".into());
    }
    Ok(())
}
#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("MOSS placement requires macOS");
    std::process::exit(2)
}
