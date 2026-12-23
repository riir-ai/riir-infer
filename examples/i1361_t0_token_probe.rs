//! i1361 T0 diagnostic probe (not a cell) - reads a tiny real-text
//! window through the Dory forward at the pinned k and prints, for a
//! few positions: the top-5 predicted tokens (detokenized), their raw
//! logits, the target token + its logit, and the lse. Distinguishes a
//! collapsed forward (same top token everywhere) from vocab
//! misalignment (varying junk) from a working forward (coherent text
//! => the NLL fold itself is wrong). Throwaway diagnostic; report-only.

use std::path::PathBuf;

use riir_infer_core::dory::mixture_capture::target_logit_and_lse;
use riir_infer_core::dory::{DoryForward, DoryKvCache, load_dory_weights};
use riir_infer_core::gguf_loader::GgufFile;
use riir_infer_core::tokenizer::BpeTokenizer;

fn main() {
    let mut gguf = PathBuf::from("../riir-train/data/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf");
    let mut k = 4usize;
    let mut prompt = String::from("Once upon a time there was a little girl named Lucy. She liked");
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--gguf" => gguf = PathBuf::from(args.next().expect("--gguf PATH")),
            "--k" => k = args.next().expect("--k N").parse().expect("N"),
            "--prompt" => prompt = args.next().expect("--prompt TEXT"),
            other => panic!("unknown arg {other}"),
        }
    }

    let weights = load_dory_weights(&gguf).expect("load dory weights");
    let gguf_file = GgufFile::open(&gguf).expect("open gguf");
    let tokenizer = BpeTokenizer::from_gguf(&gguf_file).expect("load tokenizer");
    let toks: Vec<u32> = tokenizer
        .encode(&prompt)
        .into_iter()
        .map(|t| t as u32)
        .collect();
    println!(
        "[probe] prompt {} chars -> {} tokens: {:?}",
        prompt.len(),
        toks.len(),
        toks
    );
    let toks_usize: Vec<usize> = toks.iter().map(|&t| t as usize).collect();
    println!(
        "[probe] detok round-trip: {:?}",
        tokenizer.decode(&toks_usize)
    );

    let fwd = DoryForward::new(&weights);
    let mut cache = DoryKvCache::new(&weights, k);
    let logits = fwd.prefill(&toks, &mut cache).expect("prefill");
    println!("[probe] k={k} logits rows={}", logits.len());

    // Logit magnitude census over the last position.
    let last = logits.last().expect("logits");
    let mut lmin = f32::INFINITY;
    let mut lmax = f32::NEG_INFINITY;
    for &v in last {
        if v < lmin {
            lmin = v;
        }
        if v > lmax {
            lmax = v;
        }
    }
    println!("[probe] last-row logits min={lmin} max={lmax}");

    for p in [0usize, toks.len() / 2, toks.len() - 1] {
        if p >= logits.len() {
            continue;
        }
        let row = &logits[p];
        let mut idx: Vec<usize> = (0..row.len()).collect();
        idx.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap());
        let target = toks.get(p + 1).copied().unwrap_or(0);
        let (lt, lse) = target_logit_and_lse(row, target);
        let top5: Vec<String> = idx
            .iter()
            .take(5)
            .map(|&i| {
                let tok_text = tokenizer.decode(&[i]);
                format!("{}({i}):{:.3}", tok_text.replace('\n', "\\n"), row[i])
            })
            .collect();
        let target_text = tokenizer.decode(&[target as usize]).replace('\n', "\\n");
        println!(
            "[probe] pos {p}: top5 {} | target {target}({target_text:?}) logit={lt:.3} lse={lse:.3}",
            top5.join(" ")
        );
    }
}
