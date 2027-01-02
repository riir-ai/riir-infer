//! i1362 T1 — the ncu census decode driver (the 4090 census window's app).
//!
//! Drives ~40 tokens of the league decode posture
//! (`TernaryDeltanetGpuForwardCudarc::new_graph_ready` +
//! `forward_token_graph_argmax`, graphs ON, Ternary-Bonsai-2.5-PQ2_0) so
//! ncu can profile the gemv_ternary_dp4a{,_multi_persistent} launch stream.
//! The launch shapes are identical to the scored bench ARM 1's (the same
//! kernels, the same per-layer geometry) — the census reads COUNTS (waves +
//! occupancy + grid/block), never wall numbers, so the scored harness's
//! Issue-834 exclusivity gate is not needed here: this binary IS the
//! profiled app, run inside the rig's exclusive window with nothing else on
//! the GPU. no models beyond the GGUF; refuses loud on any leg.
//!
//! Env: BONSAI_GGUF (default the sibling riir-train data path).
//! Runs ONLY on non-macOS CUDA (cfg below).

#![cfg(all(
    feature = "ternary_gemv_cuda_raw",
    feature = "ternary_gemm_batched",
    feature = "cuda_graphs_forward",
    not(target_os = "macos")
))]

use riir_infer_core::gguf_loader::load_qwen_deltanet_ternary_weights_gguf;
use riir_infer_gpu::ternary_deltanet_gpu_forward_cudarc::TernaryDeltanetGpuForwardCudarc;

const N_WARMUP: usize = 8;
const N_DECODE: usize = 40;

fn main() {
    let model = std::env::var("BONSAI_GGUF")
        .unwrap_or_else(|_| "../../riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf".into());
    eprintln!("[i1362-driver] model: {model}");
    let (mut config, weights) =
        load_qwen_deltanet_ternary_weights_gguf(std::path::Path::new(&model))
            .expect("load league gguf");
    // The Bench-695 KV clamp (bench_734's CTX_SLOTS): the league file
    // declares the train-length context (262144); KV at that size is ~34 GB
    // and OOMs the 24 GB card. 512 slots covers the census walk.
    config.block_size = 512;
    eprintln!(
        "[i1362-driver] n_layer={} n_head={} ahd={} block_size={}",
        config.n_layer, config.n_head, config.head_dim, config.block_size
    );
    let mut fwd = TernaryDeltanetGpuForwardCudarc::new_graph_ready(&config, &weights)
        .expect("graph-ready forward");

    // A deterministic in-vocab token stream (no RNG — the census is
    // shape-statistics, the token ids only feed the embedding lookup).
    let tokens: Vec<usize> = (0..N_WARMUP + N_DECODE)
        .map(|i| (i * 37 + 11) % config.vocab_size)
        .collect();

    for (i, &tok) in tokens.iter().enumerate() {
        // EAGER decode: the graph lane replays a CUDA graph, and ncu cannot
        // see graph-node kernels without graph-node profiling (the r11
        // lesson — zero profiled launches, rc=1). `forward_token` launches
        // the IDENTICAL kernel stream un-graphed; the census reads launch
        // shapes, which are capture-independent.
        fwd.set_input_token(tok)
            .unwrap_or_else(|e| panic!("stage token {i} failed: {e:?}"));
        let logits = fwd
            .forward_token()
            .unwrap_or_else(|e| panic!("decode step {i} failed: {e:?}"));
        if i == N_WARMUP - 1 {
            eprintln!("[i1362-driver] warmup done ({N_WARMUP} tokens) - profiled region starts");
        }
        if i >= N_WARMUP && (i - N_WARMUP).is_multiple_of(10) {
            let arg = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0);
            eprintln!("[i1362-driver] decoded {} (argmax {arg})", i - N_WARMUP + 1);
        }
    }
    eprintln!("[i1362-driver] DONE: {N_DECODE} profiled decode tokens");
}
