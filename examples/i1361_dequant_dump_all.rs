//! throwaway: dump ALL dory tensors dequanted as .npy-able raw f32
//! files (one per tensor, little-endian), for the numpy graph sim.
use riir_infer_core::gguf_loader::GgufFile;
use std::io::Write;

fn main() {
    let gguf = GgufFile::open(std::path::Path::new(
        "../riir-train/data/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf",
    ))
    .unwrap();
    let out_dir = "/tmp/dory_sim_dump";
    // the 8 weight tensors per attn block + 5 per ffn block + 2 vocab +
    // scales, for blocks 0..71 as needed by the sim (input 0..15,
    // recurrent 16..55, output 56..71)
    let mut manifest = String::new();
    for b in 0..72usize {
        let stems: Vec<String> = if b % 2 == 0 {
            vec![
                format!("blk.{b}.attn_q.weight"),
                format!("blk.{b}.attn_k.weight"),
                format!("blk.{b}.attn_v.weight"),
                format!("blk.{b}.attn_output.weight"),
                format!("blk.{b}.attn_gate.weight"),
                format!("blk.{b}.attn_qk_scale.weight"),
                format!("blk.{b}.attn_gate_scale.weight"),
                format!("blk.{b}.residual_alpha.weight"),
            ]
        } else {
            vec![
                format!("blk.{b}.ffn_gate.weight"),
                format!("blk.{b}.ffn_up.weight"),
                format!("blk.{b}.ffn_down.weight"),
                format!("blk.{b}.ffn_gate_scale.weight"),
                format!("blk.{b}.ffn_up_scale.weight"),
                format!("blk.{b}.residual_alpha.weight"),
            ]
        };
        for name in &stems {
            let v = gguf.dequant_f16_to_f32(name).unwrap_or_default();
            if v.is_empty() {
                continue;
            }
            let fname = format!("{out_dir}/{}.f32", name.replace('.', "_"));
            let mut f = std::fs::File::create(&fname).unwrap();
            for x in &v {
                f.write_all(&x.to_le_bytes()).unwrap();
            }
            manifest.push_str(&format!("{} {} {}\n", name, v.len(), fname));
        }
        if b % 8 == 0 {
            println!("block {b} dumped");
        }
    }
    // vocab tensors + output_scale
    for name in ["token_embd.weight", "output.weight", "output_scale.weight"] {
        let v = gguf.dequant_f16_to_f32(name).unwrap_or_default();
        let fname = format!("{out_dir}/{}.f32", name.replace('.', "_"));
        let mut f = std::fs::File::create(&fname).unwrap();
        for x in &v {
            f.write_all(&x.to_le_bytes()).unwrap();
        }
        manifest.push_str(&format!("{} {} {}\n", name, v.len(), fname));
    }
    std::fs::write(format!("{out_dir}/manifest.txt"), manifest).unwrap();
    println!("ALL DONE");
}
