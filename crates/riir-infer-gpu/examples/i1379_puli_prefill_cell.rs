//! i1379 T2/T3 — the batched prefill on the real file: the sliding-window
//! wrap parity and the pp512/pp2048 rows (1375 T4 rule 3's inputs).
//!
//! 1. Parity: the stepped reference consumes N tokens one `step` at a time
//!    and records the next two greedy tokens; the batched run ingests the
//!    same N through `prefill` (chunk law: no chunk crosses the SWA wrap —
//!    the wrap happens between chunks, and positions past it read history
//!    slots) and must produce the same two tokens from the same forced
//!    inputs. The fixture gate pins this bit-identity; the real file is the
//!    same kernels at production shapes.
//! 2. Rows: pp512 and pp2048 ingestion, batched against the stepped
//!    incumbent, best of `reps` — ms/token and tokens/s each.
//!
//!   cargo run --release -p riir-infer-gpu --features puli_forward_cuda \  (or puli_forward_metal)
//!     --example i1379_puli_prefill_cell -- <gguf> [wrap-n] [reps]

#[cfg(any(
    all(feature = "puli_forward_cuda", not(target_os = "macos")),
    all(feature = "puli_forward_metal", target_os = "macos")
))]
mod cell {
    use riir_infer_core::gguf_loader::GgufFile;
    use riir_infer_core::transformer::muse_glimmer::load_muse_glimmer_gguf;
    #[cfg(not(target_os = "macos"))]
    use riir_infer_gpu::puli_forward_cuda::PuliForwardCuda as Gpu;
    use riir_infer_gpu::puli_forward_host::PuliForward;
    #[cfg(target_os = "macos")]
    use riir_infer_gpu::puli_forward_metal::PuliForwardMetal as Gpu;
    use std::error::Error;
    use std::path::Path;
    use std::time::Instant;

    /// Default wrap run: 2304 = 18 clean 128-chunks; positions 2048..2304
    /// attend over the wrapped ring (their history slots were written in the
    /// first pass).
    const WRAP: usize = 2304;
    const ROWS: [usize; 2] = [512, 2048];

    fn tokens(n: usize, vocab: usize) -> Vec<usize> {
        (0..n)
            .map(|i| (i.wrapping_mul(2654435761) ^ 0x9E37_79B9) % vocab)
            .collect()
    }

    /// One stepped ingestion of `toks`, returning (wall ms, the greedy token
    /// at the next position).
    fn stepped(gpu: &mut Gpu, toks: &[usize]) -> Result<(f64, usize), Box<dyn Error>> {
        gpu.reset();
        let start = Instant::now();
        let mut next = 0;
        for &t in toks {
            next = gpu.step(t)?;
        }
        Ok((start.elapsed().as_secs_f64() * 1e3, next))
    }

    pub fn run() -> Result<(), Box<dyn Error>> {
        let mut args = std::env::args().skip(1);
        let path = args.next().ok_or("usage: <gguf> [wrap-n] [reps]")?;
        let wrap: usize = args
            .next()
            .map_or(Ok(WRAP), |v| v.parse::<usize>().map_err(|e| e.to_string()))?;
        let reps: usize = args
            .next()
            .map_or(Ok(3), |v| v.parse::<usize>().map_err(|e| e.to_string()))?;

        let (params, weights) = load_muse_glimmer_gguf(Path::new(&path))?;
        let vocab = params.vocab_size;
        println!("loaded {params:?}");
        // The wrap run's tail needs two positions past `wrap`.
        let max_positions = wrap.max(ROWS[1]) + 4;
        let mut gpu = Gpu::new(&params, &weights, max_positions)?;
        drop(weights);

        // -- T2: the wrap parity (same forced inputs, same greedy outs) --
        let toks = tokens(wrap, vocab);
        let (step_ms, next) = stepped(&mut gpu, &toks)?;
        let ref1 = gpu.step(next)?;
        let ref2 = gpu.step(ref1)?;

        gpu.reset();
        let start = Instant::now();
        gpu.prefill(&toks)?;
        let batched_ms = start.elapsed().as_secs_f64() * 1e3;
        let got1 = gpu.step(next)?;
        let got2 = gpu.step(ref1)?;
        let ok = got1 == ref1 && got2 == ref2;
        println!(
            "wrap parity n={wrap}: stepped {step_ms:.0} ms, batched {batched_ms:.0} ms — \
             {ref1}/{got1} and {ref2}/{got2}: {}",
            if ok { "PASS" } else { "FAIL" }
        );
        if !ok {
            return Err(format!("wrap parity FAILED: {ref1} vs {got1}, {ref2} vs {got2}").into());
        }

        // -- T3 rows --
        for &n in &ROWS {
            let toks = tokens(n, vocab);
            let (step_ms, _) = stepped(&mut gpu, &toks)?;
            let step_mt = step_ms / n as f64;
            let mut best = f64::INFINITY;
            for _ in 0..reps {
                gpu.reset();
                let start = Instant::now();
                gpu.prefill(&toks)?;
                best = best.min(start.elapsed().as_secs_f64() * 1e3 / n as f64);
            }
            println!(
                "pp{n}: batched {best:.3} ms/tok ({:.1} tok/s) vs stepped {step_mt:.3} ms/tok \
                 ({:.1} tok/s) — {:.2}x",
                1e3 / best,
                1e3 / step_mt,
                step_mt / best
            );
        }
        Ok(())
    }
}

#[cfg(any(
    all(feature = "puli_forward_cuda", not(target_os = "macos")),
    all(feature = "puli_forward_metal", target_os = "macos")
))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    cell::run()
}

#[cfg(not(any(
    all(feature = "puli_forward_cuda", not(target_os = "macos")),
    all(feature = "puli_forward_metal", target_os = "macos")
)))]
fn main() {
    println!("build with --features puli_forward_cuda (non-macOS) or puli_forward_metal (macOS)");
}
