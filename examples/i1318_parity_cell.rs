//! Issue 1318 gate 2 — the llama.cpp parity cell (my side).
//!
//! Loads a REAL rope-scaled llama3 GGUF (the fixture: Llama-3.2-1B-Instruct
//! Q8_0, which carries `rope_freqs.weight` — the llama3 rope-scaling divisor
//! table), forwards a token-id sequence taken from the llama.cpp
//! `llama-debug --save-logits` reference run, and writes this side's
//! last-position logits as little-endian f32 for the adjudicator.
//!
//! Postures:
//!   default            — the checkpoint's own table (`build_rope_freq_table`:
//!                        the divisor-weighted table when `rope_freqs.weight`
//!                        is present, plain otherwise)
//!   `--disarm`         — the pre-field plain table (`ForwardContext::new`'s
//!                        default), byte-identical to a checkpoint without
//!                        the tensor — the discriminator posture
//!   `--multiply`       — the PRE-FIX (inverted) semantics as a labeled
//!                        counterfactual demonstrator: multiplies the factors
//!                        instead of dividing (the landed `a11b12c7` bug).
//!                        Expected to FAIL the parity bars loudly; never a
//!                        production posture.
//!
//! Reference shape (one `llama-debug` invocation):
//!   llama-debug -m <gguf> -f <text> --save-logits --logits-output-dir <dir> \
//!     -c 8192 -b 4096 -ub 2048 --no-warmup
//! which saves `<dir>/llamacpp-<stem>-prompt.txt` ("token ids: ...") and
//! `<dir>/llamacpp-<stem>.bin` (n_vocab f32 LE logits of the LAST position).
//! The ids are fed VERBATIM so both sides tokenize identically by
//! construction (no tokenizer on this side at all).
//!
//! Run:
//!   cargo run --release --example i1318_parity_cell -- \
//!     --gguf <path> --ids-file <prompt.txt> --out <logits.bin> [--disarm]

use std::path::PathBuf;

fn main() {
    let mut gguf = None;
    let mut ids_file = None;
    let mut out = None;
    let mut disarm = false;
    let mut multiply_bug = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--gguf" => gguf = Some(PathBuf::from(args.next().expect("--gguf needs a path"))),
            "--ids-file" => {
                ids_file = Some(PathBuf::from(args.next().expect("--ids-file needs a path")))
            }
            "--out" => out = Some(PathBuf::from(args.next().expect("--out needs a path"))),
            "--disarm" => disarm = true,
            "--multiply" => multiply_bug = true,
            other => panic!("unknown arg {other}"),
        }
    }
    let gguf = gguf.expect("--gguf required");
    let ids_file = ids_file.expect("--ids-file required");
    let out = out.expect("--out required");

    // The ids come from the reference run's own prompt.txt — line
    // "token ids: 128000, 791, 4080, ..." (BOS included by the reference
    // tokenizer). Parsed here, never re-tokenized.
    let prompt_txt = std::fs::read_to_string(&ids_file).expect("read ids file");
    let ids_line = prompt_txt
        .lines()
        .find(|l| l.starts_with("token ids: "))
        .expect("prompt.txt must carry a 'token ids:' line");
    let tokens: Vec<usize> = ids_line["token ids: ".len()..]
        .split(", ")
        .map(|s| s.trim().parse().expect("token id"))
        .collect();
    assert!(!tokens.is_empty(), "empty id list");

    let t0 = std::time::Instant::now();
    let (mut config, weights) =
        riir_infer_core::gguf_loader::load_llama_weights_gguf(&gguf).expect("load gguf");
    let armed = weights.rope_freq_weights.is_some();
    println!(
        "loaded {:?} in {:?}: n_layer={} n_embd={} n_head={} n_kv={} head_dim={} theta={} vocab={} rope_freqs={}",
        gguf.file_name().unwrap(),
        t0.elapsed(),
        config.n_layer,
        config.n_embd,
        config.n_head,
        config.n_kv_head,
        config.head_dim,
        config.rope_theta,
        config.vocab_size,
        armed,
    );

    // The cache is sized to the FULL training context from the GGUF
    // (131072 -> ~8.6 GB); the cell never exceeds the prompt length, so
    // shrink the allocation bound to it. The rope table and the forward
    // never read context_length.
    config.block_size = tokens.len() + 8;
    let mut cache = riir_infer_core::transformer::MultiLayerKVCache::new(&config);
    let mut ctx = riir_infer_core::transformer::ForwardContext::new(&config);
    if !disarm {
        if multiply_bug {
            // The counterfactual demonstrator: the PRE-FIX inverted op
            // (multiply), clearly labeled — never a production posture.
            let mut table = riir_infer_core::rope::RopeFreqTable::new(config.rope_theta, config.head_dim);
            let w = weights.rope_freq_weights.as_ref().expect("--multiply needs the tensor");
            let slice = table.as_mut_slice();
            for (f, w) in slice.iter_mut().zip(w) {
                *f *= w;
            }
            ctx.rope_freq_table = table;
        } else {
            // The armed posture: route through the weights' ONE constructor
            // (the checkpoint carries the tensor -> the divisor-weighted table).
            ctx.rope_freq_table = weights.build_rope_freq_table(&config);
        }
    }
    println!(
        "posture: {} table ({} entries)",
        if multiply_bug {
            "MULTIPLY (pre-fix counterfactual)"
        } else if disarm {
            "PLAIN (disarmed)"
        } else if armed {
            "checkpoint (divisor-weighted)"
        } else {
            "plain (checkpoint carries none)"
        },
        ctx.rope_freq_table.as_slice().len(),
    );

    let last = tokens.len() - 1;
    let mut logits: Vec<f32> = Vec::new();
    for (pos, &token) in tokens.iter().enumerate() {
        let l = riir_infer_core::transformer::forward_llama(
            &mut ctx,
            &weights,
            &mut cache,
            token,
            pos,
            &config,
        );
        if pos == last {
            logits = l.to_vec();
        }
    }
    assert_eq!(logits.len(), config.vocab_size, "last-position logits width");

    std::fs::write(&out, {
        let mut bytes = Vec::with_capacity(logits.len() * 4);
        for v in &logits {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes
    })
    .expect("write logits");
    println!(
        "forwarded {} tokens in {:?} -> {} ({} f32 logits)",
        tokens.len(),
        t0.elapsed(),
        out.display(),
        logits.len(),
    );
    // Argmax of record (the adjudicator recomputes from the file; this line
    // is the run-log witness).
    let (am, av) = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    println!("argmax: token {am} logit {av}");
}
