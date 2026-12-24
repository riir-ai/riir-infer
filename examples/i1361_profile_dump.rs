//! One-off: dump the per-block rope profile the loader derived (the
//! torch mirror's authority for the dual-profile rope).
use riir_infer_core::dory::load_dory_weights;

fn main() {
    let path = std::env::args().nth(1).expect("gguf path");
    let w = load_dory_weights(std::path::Path::new(&path)).expect("load");
    let flags: Vec<&str> = w
        .blocks
        .iter()
        .map(|b| if b.rope_profile == 2 { "F" } else { "S" })
        .collect();
    let fcount = flags.iter().filter(|x| **x == "F").count();
    let scount = flags.iter().filter(|x| **x == "S").count();
    println!("blocks: {}", w.blocks.len());
    println!("profile: {}", flags.concat());
    println!("F(1e7): {fcount}  S(1e4): {scount}");
}
