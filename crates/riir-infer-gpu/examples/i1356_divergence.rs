//! Issue 1356 diagnosis: where the CPU and GPU ternary decoders part ways.
//! `<model.gguf> <corpus> <rows>`; prints per-layer stored-row gaps, then
//! per-token NLL gaps for the plain and keep-last-2 passes.
use riir_infer_core::corpus_text::load_corpus_text;
use riir_infer_core::gguf_loader::{GgufFile, load_qwen_deltanet_ternary_weights_gguf};
use riir_infer_core::kv_read_census::{DepthArm, ReadCensusBody, depth_read_map, fa_layers};
use riir_infer_core::kv_read_engine::{CensusEngine, CpuCensusEngine, PassPlan};
use riir_infer_core::rope::RopeFreqTable;
use riir_infer_core::tokenizer::BpeTokenizer;
use riir_infer_gpu::cubecl_runtime::CubeCLContext;
use riir_infer_gpu::kv_read_census_gpu::GpuCensusEngine;

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut n) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        d += (*x as f64 - *y as f64).powi(2);
        n += (*x as f64).powi(2);
    }
    (d / n.max(1e-30)).sqrt()
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let rows: usize = a[2].parse().unwrap();
    let gguf = GgufFile::open(a[0].as_ref()).unwrap();
    let tokens = BpeTokenizer::from_gguf(&gguf)
        .unwrap()
        .encode(&load_corpus_text(a[1].as_ref()).unwrap());
    drop(gguf);
    let (mut config, weights) = load_qwen_deltanet_ternary_weights_gguf(a[0].as_ref()).unwrap();
    config.block_size = 512;
    let rope = RopeFreqTable::new(
        config.rope_theta,
        riir_infer_core::deltanet::forward::effective_rotary_dim(&config),
    );
    if std::env::var_os("DIV_CPU_F32").is_some() {
        riir_infer_core::deltanet::ternary_weights::set_ternary_q8_act(false);
        println!("CPU activations: f32");
    }
    let fa = fa_layers(&weights.layer_types);
    let ctx = CubeCLContext::new().unwrap();
    let mut gpu = GpuCensusEngine::new(&ctx, &config, &weights, 512);
    let mut cpu = CpuCensusEngine {
        body: ReadCensusBody::Ternary(&weights),
        config: &config,
        rope_freq: &rope,
    };
    let (c, g) = (
        cpu.capture_rows(&tokens[..rows]).unwrap(),
        gpu.capture_rows(&tokens[..rows]).unwrap(),
    );
    let k = c.kv_dim;
    println!("layer: relative K gap at positions 0,1,2,4,8.. | V gap");
    for (s, layer) in fa.iter().enumerate() {
        let mut ps = vec![0usize];
        let mut p = 1;
        while p < rows {
            ps.push(p);
            p *= 2;
        }
        let line = |x: &[f32], y: &[f32]| {
            ps.iter()
                .map(|&p| format!("{:.1e}", rel(&x[p * k..(p + 1) * k], &y[p * k..(p + 1) * k])))
                .collect::<Vec<_>>()
                .join(" ")
        };
        println!(
            "{layer:>2}: {} | {}",
            line(&c.key_rows[s], &g.key_rows[s]),
            line(&c.value_rows[s], &g.value_rows[s])
        );
    }
    let n = 512.min(tokens.len() - 1);
    for name in ["plain", "keep_last2"] {
        let plan = || match name {
            "plain" => PassPlan::Plain,
            _ => PassPlan::Depth(
                depth_read_map(DepthArm::KeepLast, 2, &fa, weights.layer_types.len()).unwrap(),
            ),
        };
        let x = cpu.pass(&tokens, n, plan()).unwrap().nlls;
        let y = gpu.pass(&tokens, n, plan()).unwrap().nlls;
        let mut d: Vec<(usize, f64)> = x.iter().zip(&y).map(|(a, b)| b - a).enumerate().collect();
        println!(
            "{name}: mean gap {:+.5}",
            d.iter().map(|x| x.1).sum::<f64>() / n as f64
        );
        print!("  |gap| by 32 tokens:");
        for w in d.chunks(32) {
            print!(" {:.4}", w.iter().map(|x| x.1.abs()).sum::<f64>() / w.len() as f64);
        }
        d.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
        println!("\n  largest: {:?}", &d[..8]);
    }
}
