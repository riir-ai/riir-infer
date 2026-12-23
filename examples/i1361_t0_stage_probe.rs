//! throwaway stage probe 2
use std::path::PathBuf;
use riir_infer_core::dory::{load_dory_weights, DoryForward, DoryKvCache};
use riir_infer_core::gguf_loader::GgufFile;
use riir_infer_core::tokenizer::BpeTokenizer;

fn norm(row: &[f32]) -> f32 {
    row.iter().map(|x| x * x).sum::<f32>().sqrt()
}

fn main() {
    let gguf = PathBuf::from("../riir-train/data/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf");
    let weights = load_dory_weights(&gguf).expect("load");
    let gguf_file = GgufFile::open(&gguf).unwrap();
    let tok = BpeTokenizer::from_gguf(&gguf_file).unwrap();
    let text = "The capital of France is Paris. The capital of Germany is";
    let toks: Vec<u32> = tok.encode(text).into_iter().map(|t| t as u32).collect();
    let fwd = DoryForward::new(&weights);
    let mut cache = DoryKvCache::new(&weights, 4);
    let mut snaps: Vec<Vec<f32>> = Vec::new();
    let logits = riir_infer_core::dory::spectra::run_lens_seam(&fwd, &toks, &mut cache, &mut snaps, &mut Vec::new()).unwrap();
    println!("snaps (loop exits): {}", snaps.len());
    for (i, s) in snaps.iter().enumerate() {
        let row = &s[5 * weights.dims.n_embd..][..weights.dims.n_embd];
        println!("exit {} state norm at pos5: {:.4}", i + 1, norm(row));
    }
    // logits stats at pos 5
    let row = &logits[5];
    let mx = row.iter().cloned().fold(f32::MIN, f32::max);
    let mn = row.iter().cloned().fold(f32::MAX, f32::min);
    println!("logits[5] min {mn:.3} max {mx:.3}");
}
