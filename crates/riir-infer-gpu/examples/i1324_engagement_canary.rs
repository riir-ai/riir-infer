//! Issue 1324 T2a — the ENGAGEMENT CANARY (the Issue-1124 T1.5 law:
//! wiring proof BEFORE any latency claim).
//!
//! Loads the Bonsai-2.5 ternary weights (the same pin the booking script
//! verifies), prefill-free decode of a handful of tokens with the async
//! arm ON (`RIIR_ASYNC_DECODE=1` must be set by the caller — the booking
//! script's canary step does), then prints `PAIR_LAUNCH_DELTA=<n>` — the
//! `pair_launch_count` delta over the decode. Delta 0 = the wiring is not
//! reached (env, route, or layer-index mismatch); delta > 0 = the pair
//! schedule launched (the consume-index correctness is the fixture
//! battery's G2, green at `tests/dense_async_gates.rs`).
//!
//! The model path comes from `BONSAI_PQ2_0_GGUF` (the booking script
//! exports it? — no: the script passes `--gguf`; this example reads
//! `BONSAI_PQ2_0_GGUF` or the default relative path, and the booking
//! wrapper sets the env var).

use anyhow::{bail, Context, Result};
use std::path::Path;
use riir_infer_core::gguf_loader::load_qwen_deltanet_ternary_weights_gguf;
use riir_infer_gpu::dense_async::{async_armed, pair_launch_count};
use riir_infer_gpu::ternary_deltanet_gpu_forward::TernaryDeltanetGpuForward;

fn main() -> Result<()> {
    let gguf = std::env::var("BONSAI_PQ2_0_GGUF")
        .unwrap_or_else(|_| "../riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf".into());
    println!("# engagement canary — model {gguf}");
    println!("# async_armed() = {}", async_armed());
    if !async_armed() {
        bail!("RIIR_ASYNC_DECODE=1 must be set for the canary");
    }

    let (config, weights) = load_qwen_deltanet_ternary_weights_gguf(Path::new(&gguf))
        .context("load gguf")?;
    println!(
        "# layers={} attn={} embd={}",
        config.n_layer,
        config.n_head,
        config.n_embd
    );

    let ctx = riir_infer_gpu::cubecl_runtime::CubeCLContext::new()?;
    let mut gpu_config = config.clone();
    gpu_config.block_size = gpu_config.block_size.min(131_072).max(16);
    let mut gpu = TernaryDeltanetGpuForward::new(&ctx, &gpu_config, &weights);

    let before = pair_launch_count();
    // Decode 16 tokens with the arm ON. Converted layers launch pairs on
    // their even parities — the expected delta is
    // |𝒦|-converted × floor(tokens/2)-ish; the load-bearing assert is > 0.
    for tok in 0..16usize {
        gpu.set_input_token(&weights, 100 + tok);
        let _ = gpu.forward_token();
    }
    let after = pair_launch_count();
    let delta = after - before;
    println!("PAIR_LAUNCH_DELTA={delta}");
    println!(
        "# expected shape: 11 converted layers × 16 tokens — engaged launches > 0"
    );
    Ok(())
}
