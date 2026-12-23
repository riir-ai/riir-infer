//! throwaway NLL probe (not a cell): mean NLL of the first N tokens
//! of a corpus file at a given k — the oracle-comparable reading.
use riir_infer_core::dory::mixture_capture::target_logit_and_lse;
use riir_infer_core::dory::{DoryForward, DoryKvCache, load_dory_weights};
use riir_infer_core::gguf_loader::GgufFile;
use riir_infer_core::tokenizer::BpeTokenizer;
use std::path::PathBuf;

fn main() {
    let mut gguf = PathBuf::from("../riir-train/data/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf");
    let mut corpus = PathBuf::from("../riir-train/data/corpus/tinystories_heldout_163k.txt");
    let mut k = 4usize;
    let mut n_tok = 2048usize;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--gguf" => gguf = PathBuf::from(args.next().unwrap()),
            "--corpus" => corpus = PathBuf::from(args.next().unwrap()),
            "--k" => k = args.next().unwrap().parse().unwrap(),
            "--n" => n_tok = args.next().unwrap().parse().unwrap(),
            o => panic!("unknown {o}"),
        }
    }
    let text = std::fs::read_to_string(&corpus).unwrap();
    let weights = load_dory_weights(&gguf).unwrap();
    let gguf_file = GgufFile::open(&gguf).unwrap();
    let tok = BpeTokenizer::from_gguf(&gguf_file).unwrap();
    let stream: Vec<u32> = tok.encode(&text).into_iter().map(|t| t as u32).collect();
    let toks = &stream[..n_tok.min(stream.len() - 1)];
    let fwd = DoryForward::new(&weights);
    let mut cache = DoryKvCache::new(&weights, k);
    let t0 = std::time::Instant::now();
    let logits = fwd.prefill(toks, &mut cache).unwrap();
    let mut acc = 0.0f64;
    let mut worst = f64::NEG_INFINITY;
    for p in 0..toks.len() - 1 {
        let (lt, lse) = target_logit_and_lse(&logits[p], toks[p + 1]);
        let nll = lse - lt as f64;
        acc += nll;
        if nll > worst {
            worst = nll;
        }
    }
    let n = (toks.len() - 1) as f64;
    let mean = acc / n;
    println!(
        "[nll-probe] k={k} n={} mean_nll={mean:.4} ppl={:.4} worst={worst:.2} wall={:.1}s",
        toks.len() - 1,
        mean.exp(),
        t0.elapsed().as_secs_f32()
    );
}
