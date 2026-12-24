// i1365 probe — dequantize the first rows of blk.0.ffn_down (Q4_K) and
// token_embd (Q8_0) and print them, for the numpy-dequant cross-check.
#![cfg(feature = "muse_glimmer_inference")]

fn main() -> anyhow::Result<()> {
    let path = std::env::args().nth(1).expect("gguf path");
    let gguf = riir_infer_core::gguf_loader::GgufFile::open(std::path::Path::new(&path))?;
    // Q4_K: ffn_down rows 6656 cols 19968 → row 0 = blocks 0..78
    let slice = gguf.tensor_slice("blk.0.ffn_down.weight").unwrap();
    let blocks: &[riir_infer_core::quant::q4k::BlockQ4K] = bytemuck::cast_slice(slice);
    let mut out = vec![0.0f32; 19968];
    riir_infer_core::quant::q4k::dequantize_row_q4_k(&blocks[..78], &mut out);
    println!("q4k row0[0..8] = {:?}", &out[..8]);
    println!("q4k row0[256..264] = {:?}", &out[256..264]);
    // raw bytes of block 0 for the byte-level check
    let b0 = &blocks[0];
    println!("q4k blk0 d bits = {} dmin bits = {}", b0.d, b0.dmin);
    println!("q4k blk0 scales = {:?}", b0.scales);
    // Q8_0: token_embd row 954
    let slice = gguf.tensor_slice("token_embd.weight").unwrap();
    let blocks: &[riir_infer_core::quant::q8kv::BlockQ8_0] = bytemuck::cast_slice(slice);
    let mut out = vec![0.0f32; 6656];
    riir_infer_core::quant::q8kv::dequantize_row_q8_0(&blocks[954 * 208..955 * 208], &mut out);
    println!("q8 emb row954[0..8] = {:?}", &out[..8]);
    Ok(())
}
