// dequant cross-check: print the first 16 values of blk.0.attn_q row 0
// through OUR loader path (dory whole()).
use riir_infer_core::gguf_loader::GgufFile;
fn main() {
    let gguf = GgufFile::open(std::path::Path::new(
        "../riir-train/data/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf",
    ))
    .unwrap();
    let v = gguf.dequant_f16_to_f32("blk.0.attn_q.weight").unwrap();
    for i in 0..16 {
        println!("RUST {i}: {:.6e}", v[i]);
    }
    println!("RUST row0 max: {:.6}", v[..4096].iter().cloned().fold(f32::MIN, f32::max));
    println!("RUST row0 min: {:.6}", v[..4096].iter().cloned().fold(f32::MAX, f32::min));
}
