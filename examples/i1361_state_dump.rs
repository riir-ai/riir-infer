//! throwaway: our final-state first-values vs the llama.cpp receipt
use riir_infer_core::dory::spectra;
use riir_infer_core::dory::{DoryForward, DoryKvCache, load_dory_weights};
use riir_infer_core::gguf_loader::GgufFile;
use riir_infer_core::tokenizer::BpeTokenizer;
use std::path::PathBuf;

fn main() {
    let gguf = PathBuf::from("../riir-train/data/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf");
    let weights = load_dory_weights(&gguf).unwrap();
    let gguf_file = GgufFile::open(&gguf).unwrap();
    let tok = BpeTokenizer::from_gguf(&gguf_file).unwrap();
    let text = "The capital of France is Paris. The capital of Germany is";
    let toks: Vec<u32> = tok.encode(text).into_iter().map(|t| t as u32).collect();
    let fwd = DoryForward::new(&weights);
    let mut cache = DoryKvCache::new(&weights, 4);
    let mut snaps: Vec<Vec<f32>> = Vec::new();
    let _ = spectra::run_lens(&fwd, &toks, &mut cache, &mut snaps).unwrap();
    // final pass state:
    let mut s = snaps.last().unwrap().clone();
    let t = toks.len();
    let mut scratch = DoryKvCache::new(&weights, 1);
    fwd.readout_rows(&mut s, t, &mut scratch).unwrap();
    let n_embd = weights.dims.n_embd;
    for (i, idx) in [0usize, 1, 6, 7, 11].iter().enumerate() {
        let row = &s[idx * n_embd..(idx + 1) * n_embd];
        println!(
            "OURS embedding {}: {:.6} {:.6} {:.6} | norm {:.4}",
            idx,
            row[0],
            row[1],
            row[2],
            row.iter().map(|x| x * x).sum::<f32>().sqrt()
        );
    }
}
