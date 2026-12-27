//! Issue 1327 — the GPU phase-split handoff smoke (Metal, real forwarder
//! state): GPU stage A prefills the synthetic prompt, snapshots through
//! the `SpecStage` codec seat, GPU stage B restores and continues — the
//! composed stream must equal the CPU 1-box oracle (the forwarder's
//! T1.5 G1: GPU-GPU bit-identical to the 1-box GPU forward, which the
//! league pins against CPU). The upload path (`upload_state_from_hybrid_cache`)
//! is the risky half this smoke exists to prove: pos, the KV prefix, the
//! GDN rec/conv state and the fresh-input latch all ride it.
//!
//! Runs only with `--features gpu` (Metal; the required-features row
//! makes a plain `cargo test` skip it loud, never green-zero).

#![cfg(feature = "gpu")]

#[path = "../../../tests/common/synth_bonsai2.rs"]
mod synth;

use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::thread;

use riir_infer_core::deltanet::{QwenDeltaNetTernaryWeights, WeightScope};
use riir_infer_core::multi_host::LayerRange;
use riir_infer_core::types::Config;

use riir_infer_dist::pd_cell::{PhaseSplitOpts, run_phase_decode_host, run_phase_prefill};
use riir_infer_dist::runner::{HeadOptions, run_local_with};
use riir_infer_dist::stage::{ArtifactIdentity, StageCompute, TernaryCpuStage};
use riir_infer_dist::stage_gpu::TernaryGpuStage;
use riir_infer_dist::transport::{Direction, FrameKind, PeerKey, TcpTransport, Transport};

const PROMPT: [u32; 8] = [7, 13, 42, 100, 5, 11, 2, 9];
const MAX_NEW: usize = 6;

fn load(name: &str) -> (Config, Arc<QwenDeltaNetTernaryWeights>, ArtifactIdentity) {
    let bytes = synth::build_gguf(
        &synth::synth_metadata(false),
        &synth::synth_tensors_bonsai2(),
    );
    let path = synth::write_tmp(name, &bytes);
    let (c, w) =
        riir_infer_core::gguf_loader::load_qwen_deltanet_ternary_weights_gguf_scoped(&path, |c| {
            WeightScope::full(c.n_layer)
        })
        .expect("load synth");
    let id = ArtifactIdentity::of_gguf(&path).expect("identity");
    let _ = std::fs::remove_file(&path);
    (c, Arc::new(w), id)
}

fn gpu_stage(
    config: &Config,
    w: &Arc<QwenDeltaNetTernaryWeights>,
    id: ArtifactIdentity,
) -> TernaryGpuStage {
    let n = config.n_layer as u32;
    TernaryGpuStage::new(config, w.clone(), LayerRange::full(n), id).expect("gpu stage")
}

fn cpu_oracle(
    config: &Config,
    w: &Arc<QwenDeltaNetTernaryWeights>,
    id: ArtifactIdentity,
    prompt: &[u32],
) -> Vec<u32> {
    let n = config.n_layer as u32;
    let mut s = TernaryCpuStage::new(config.clone(), w.clone(), LayerRange::full(n), id)
        .expect("cpu stage");
    run_local_with(&mut s, prompt, MAX_NEW, HeadOptions::default())
}

#[test]
fn gpu_phase_split_handoff_matches_the_cpu_oracle() {
    let (config, w, id) = load("pd-gpu-smoke.gguf");
    // Two different prompts through ONE decode stage: the second also proves
    // that a reused GPU stage keeps nothing from the first.
    let second: Vec<u32> = PROMPT.iter().rev().take(5).copied().collect();
    let prompts = [PROMPT.to_vec(), second];

    let key = [3u8; 32];
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (tc, tw) = (config.clone(), w.clone());
    let decode = thread::spawn(move || {
        let mut stages = vec![gpu_stage(&tc, &tw, id)];
        let (sock, _) = listener.accept().unwrap();
        let link = TcpTransport::new(sock, PeerKey(key), Direction::Upstream).unwrap();
        run_phase_decode_host(&mut stages, link)
    });

    let sock = TcpStream::connect(addr).unwrap();
    let mut link = TcpTransport::new(sock, PeerKey(key), Direction::Downstream).unwrap();
    let mut prefill_stage = gpu_stage(&config, &w, id);
    let mut reports = Vec::new();
    for (seq, prompt) in prompts.iter().enumerate() {
        prefill_stage.reset_state();
        reports.push(
            run_phase_prefill(
                &mut prefill_stage,
                &mut link,
                seq,
                prompt,
                MAX_NEW,
                HeadOptions::default(),
                PhaseSplitOpts {
                    handoff_chunk_bytes: 4096,
                },
            )
            .expect("gpu prefill role"),
        );
    }
    link.send_frame(FrameKind::Shutdown, &[]).unwrap();

    let records = decode.join().unwrap().expect("gpu decode host");
    assert_eq!(records.len(), prompts.len());
    for ((rec, report), prompt) in records.iter().zip(&reports).zip(&prompts) {
        assert_eq!(rec.generated.first().copied(), Some(report.first_token));
        assert_eq!(
            rec.generated,
            cpu_oracle(&config, &w, id, prompt),
            "GPU phase-split stream (download → MHS1 → chunked wire → restore → upload) \
         diverged from the CPU oracle"
        );
        assert!(report.state_bytes > 0);
    }
}
