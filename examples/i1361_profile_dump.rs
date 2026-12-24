//! One-off: dump the per-block rope profile the loader derived (the
//! torch mirror's authority for the dual-profile rope).
//!
//! Letter law (fixed 2026-12-25 — the earlier letters were INVERTED and
//! misled the T1 bisect for a day): the loader maps profile 1 ->
//! freq_base (1e7, full attention, rope_primary=true) and profile 2 ->
//! freq_base_2 (1e4, sliding window, rope_primary=false). "F" is
//! printed for profile 1 and "S" for profile 2 — F(1e7)/S(1e4).
use riir_infer_core::dory::load_dory_weights;

fn main() {
    let path = std::env::args().nth(1).expect("gguf path");
    let w = load_dory_weights(std::path::Path::new(&path)).expect("load");
    let flags: Vec<&str> = w
        .blocks
        .iter()
        .map(|b| if b.rope_profile == 1 { "F" } else { "S" })
        .collect();
    let fcount = flags.iter().filter(|x| **x == "F").count();
    let scount = flags.iter().filter(|x| **x == "S").count();
    println!("blocks: {}", w.blocks.len());
    println!("profile: {}", flags.concat());
    println!("F(1e7): {fcount}  S(1e4): {scount}");
}
