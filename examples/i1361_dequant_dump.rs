//! throwaway: dump dequanted rows for the numpy graph sim
use riir_infer_core::gguf_loader::GgufFile;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let name = args[1].clone();
    let out = args[2].clone();
    let rows: usize = args[3].parse().unwrap();
    let gguf = GgufFile::open(std::path::Path::new(
        "../riir-train/data/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf",
    ))
    .unwrap();
    let v = gguf.dequant_f16_to_f32(&name).unwrap();
    let total = v.len();
    let cols = total / rows;
    let mut f = std::fs::File::create(&out).unwrap();
    use std::io::Write;
    for r in 0..rows {
        let row = &v[r * cols..(r + 1) * cols];
        for x in row {
            write!(f, "{:.9e}\n", x).unwrap();
        }
    }
    println!("dumped {rows}x{cols} -> {}", out);
}
