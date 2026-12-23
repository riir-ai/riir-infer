//! i1361 T1 Stage A runner — the mixture-mint capture (Issue 1361;
//! katgpt-rs Research 722; the core is `dory::mixture_capture`).
//!
//! Tokenizes a corpus with the GGUF's own BPE vocabulary (the served
//! vocab), walks the token stream through the Dory forward at the
//! PINNED loop count, and writes per-slice payloads + the BLAKE3
//! manifest the mint lane binds against (the served-bytes law: the
//! manifest carries the GGUF's byte length + digest; the mount
//! refuses on mismatch).
//!
//! # Usage
//!
//! ```text
//! cargo run --release --features dory --example i1361_mixture_capture -- \
//!   --gguf ../riir-train/data/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf \
//!   --corpus <text-file> \
//!   --k-pin 4 \
//!   [--slice-len 2048] [--max-slices 200] \
//!   [--out .benchmarks/i1361_mixture_capture]
//! ```
//!
//! `--k-pin` is REQUIRED (the manifest law — capture without a pinned
//! loop count is refused; the checkpoint's `num_loops` default is the
//! provisional pin, readable via the gguf header).
//!
//! Report-only / offline: a measurement lane, never a serving path.

use std::path::PathBuf;

use riir_infer_core::dory::mixture_capture::capture_stream;
use riir_infer_core::dory::{load_dory_weights, DoryForward};
use riir_infer_core::gguf_loader::GgufFile;
use riir_infer_core::tokenizer::BpeTokenizer;

fn main() {
    let mut gguf = PathBuf::from("../riir-train/data/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf");
    let mut corpus = PathBuf::from("");
    let mut out = PathBuf::from(".benchmarks/i1361_mixture_capture");
    let mut k_pin: Option<usize> = None;
    let mut slice_len = 2048usize;
    let mut max_slices: Option<usize> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--gguf" => gguf = PathBuf::from(args.next().expect("--gguf PATH")),
            "--corpus" => corpus = PathBuf::from(args.next().expect("--corpus FILE")),
            "--out" => out = PathBuf::from(args.next().expect("--out DIR")),
            "--k-pin" => k_pin = Some(args.next().expect("--k-pin N").parse().expect("N")),
            "--slice-len" => slice_len = args.next().expect("--slice-len N").parse().expect("N"),
            "--max-slices" => {
                max_slices = Some(args.next().expect("--max-slices N").parse().expect("N"))
            }
            other => panic!(
                "unknown arg {other}; --gguf/--corpus/--out/--k-pin/--slice-len/--max-slices"
            ),
        }
    }
    let corpus_text =
        std::fs::read(&corpus).unwrap_or_else(|e| panic!("--corpus {}: {e}", corpus.display()));
    let k_pin = k_pin.unwrap_or_else(|| panic!("--k-pin is REQUIRED (the manifest law)"));
    let corpus_blake3 = {
        use blake3::Hasher;
        Hasher::new()
            .update(&corpus_text)
            .finalize()
            .to_hex()
            .to_string()
    };

    // GGUF identity: length + BLAKE3 over the file bytes (the
    // served-bytes bind; streamed, bounded memory).
    let gguf_bytes_len = std::fs::metadata(&gguf)
        .unwrap_or_else(|e| panic!("--gguf {}: {e}", gguf.display()))
        .len();
    let gguf_blake3 = {
        use blake3::Hasher;
        let mut f = std::fs::File::open(&gguf).expect("open gguf");
        let mut h = Hasher::new();
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = std::io::Read::read(&mut f, &mut buf).expect("read gguf");
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
        }
        h.finalize().to_hex().to_string()
    };
    println!(
        "[i1361-capture] gguf {} bytes blake3 {gguf_blake3}",
        gguf_bytes_len
    );

    let weights = load_dory_weights(&gguf).expect("load dory weights");
    let gguf_file = GgufFile::open(&gguf).expect("open gguf for vocab");
    let tokenizer = BpeTokenizer::from_gguf(&gguf_file).expect("load bpe tokenizer");
    let text = String::from_utf8_lossy(&corpus_text).into_owned();
    let stream: Vec<u32> = tokenizer
        .encode(&text)
        .into_iter()
        .map(|t| t as u32)
        .collect();
    println!(
        "[i1361-capture] corpus {} bytes -> {} tokens (vocab {})",
        corpus_text.len(),
        stream.len(),
        tokenizer.vocab_size()
    );
    let vocab_size = tokenizer.vocab_size();
    drop(tokenizer);

    let fwd = DoryForward::new(&weights);
    let started = std::time::Instant::now();
    let manifest = capture_stream(
        &fwd,
        &weights,
        k_pin,
        &stream,
        slice_len,
        max_slices,
        &out,
        gguf_bytes_len,
        gguf_blake3,
        vocab_size,
        corpus_blake3,
        |row| {
            println!(
                "[i1361-capture] slice {} offset {} positions {} rms_mean {:.4} lse_mean {:.4}",
                row.slice, row.token_offset, row.positions, row.seam_rms_mean, row.lse_mean
            );
        },
    )
    .expect("capture");
    let manifest_path = out.join("manifest.json");
    std::fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest).expect("manifest json"),
    )
    .expect("write manifest");
    // The packed token stream beside the manifest: the mint's token
    // authority (the python side reads THIS, never re-implements the
    // BPE; the digest law covers it via manifest.stream_blake3).
    let tokens_path = out.join("tokens.bin");
    let mut packed = Vec::with_capacity(stream.len() * 4);
    for v in &stream {
        packed.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(&tokens_path, &packed).expect("write tokens.bin");
    println!(
        "[i1361-capture] DONE {} slices in {:.1}s -> {} (tokens.bin at {}; stream blake3 {})",
        manifest.slices.len(),
        started.elapsed().as_secs_f64(),
        manifest_path.display(),
        tokens_path.display(),
        manifest.stream_blake3.get(..16).unwrap_or("short"),
    );
}
