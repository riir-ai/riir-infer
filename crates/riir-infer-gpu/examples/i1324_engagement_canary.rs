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

use anyhow::{Context, Result, bail};
use riir_infer_core::gguf_loader::load_qwen_deltanet_ternary_weights_gguf;
use riir_infer_gpu::dense_async::{CONVERTED_LAYERS, async_armed, pair_launch_count};
use riir_infer_gpu::ternary_deltanet_gpu_forward::TernaryDeltanetGpuForward;
use std::path::Path;

fn main() -> Result<()> {
    let gguf = std::env::var("BONSAI_PQ2_0_GGUF")
        .unwrap_or_else(|_| "../riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf".into());
    println!("# engagement canary — model {gguf}");
    println!("# async_armed() = {}", async_armed());
    if !async_armed() {
        bail!("RIIR_ASYNC_DECODE=1 must be set for the canary");
    }

    let (config, weights) =
        load_qwen_deltanet_ternary_weights_gguf(Path::new(&gguf)).context("load gguf")?;
    println!(
        "# layers={} attn={} embd={}",
        config.n_layer, config.n_head, config.n_embd
    );

    let ctx = riir_infer_gpu::cubecl_runtime::CubeCLContext::new()?;
    let mut gpu_config = config.clone();
    gpu_config.block_size = gpu_config.block_size.clamp(16, 131_072);
    let mut gpu = TernaryDeltanetGpuForward::new(&ctx, &gpu_config, &weights);

    let n_converted = CONVERTED_LAYERS
        .iter()
        .filter(|&&l| l < config.n_layer)
        .count();

    let before = pair_launch_count();
    // Decode 16 tokens with the arm ON. Under the fixed G2-aligned schedule
    // (step 0 = incumbent + seed; odd steps 1, 3, ..., 15 = pair launch), the
    // exact expected count is |K| * floor(16 / 2) = 11 * 8 = 88 (the pre-fix
    // parity inversion skipped steps 0 and 1 and read 77).
    const TOKENS: usize = 16;
    let mut first_logits = Vec::new();
    let mut any_diff = false;
    for tok in 0..TOKENS {
        gpu.set_input_token(&weights, 100 + tok);
        let logits = gpu.forward_token();
        anyhow::ensure!(
            logits.iter().all(|v| v.is_finite()),
            "non-finite logits at decode token {tok}"
        );
        if tok == 0 {
            first_logits = logits;
        } else if !any_diff && logits != first_logits {
            any_diff = true;
        }
    }
    anyhow::ensure!(
        any_diff,
        "logits stayed identical across all {TOKENS} tokens"
    );
    let after = pair_launch_count();
    let delta = after - before;
    let expected = (n_converted * (TOKENS / 2)) as u64;
    println!("PAIR_LAUNCH_DELTA={delta}");
    println!("PAIR_LAUNCH_EXPECTED={expected} (converted_layers={n_converted}, tokens={TOKENS})");
    anyhow::ensure!(
        delta == expected,
        "PAIR_LAUNCH_DELTA={delta} != expected {expected} (schedule parity mismatch)"
    );

    // Verify reset_state() resets every converted layer's schedule parity so
    // a reused forward produces the exact expected count on a second pass.
    gpu.reset_state();
    let before_r2 = pair_launch_count();
    const TOKENS_R2: usize = 4;
    for tok in 0..TOKENS_R2 {
        gpu.set_input_token(&weights, 200 + tok);
        let logits = gpu.forward_token();
        anyhow::ensure!(
            logits.iter().all(|v| v.is_finite()),
            "non-finite logits on post-reset token {tok}"
        );
    }
    let delta_r2 = pair_launch_count() - before_r2;
    let expected_r2 = (n_converted * (TOKENS_R2 / 2)) as u64;
    println!("PAIR_LAUNCH_POST_RESET={delta_r2} (expected={expected_r2})");
    anyhow::ensure!(
        delta_r2 == expected_r2,
        "post-reset PAIR_LAUNCH_DELTA={delta_r2} != expected {expected_r2} (reset_state parity bug)"
    );
    Ok(())
}
