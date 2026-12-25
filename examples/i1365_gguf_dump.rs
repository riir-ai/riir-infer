// Quick GGUF metadata dump for the muse-glimmer parity lane (i1365).
// Not a gate — a lane-side reading tool; deleted with the lane.
#![cfg(feature = "muse_glimmer_inference")]

fn main() -> anyhow::Result<()> {
    let path = std::env::args().nth(1).expect("usage: gguf_dump <path>");
    let gguf = riir_infer_core::gguf_loader::GgufFile::open(std::path::Path::new(&path))?;
    let arch = gguf.architecture().unwrap_or("unknown");
    println!("arch: {arch}");
    for (k, v) in &gguf.metadata_order {
        if k.contains("vocab") || k.contains("tokenizer.ggml") {
            println!("{k} = {v:?}");
        }
    }
    // Tensor-type census for the blocked loader.
    let mut census: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
    for t in &gguf.tensor_infos {
        let e = census.entry(format!("{:?}", t.ggml_type)).or_default();
        e.0 += 1;
        e.1 += t.byte_len as usize;
    }
    for (t, (n, bytes)) in &census {
        println!("type {t}: {n} tensors, {:.2} GB", *bytes as f64 / 1e9);
    }
    for t in &gguf.tensor_infos {
        if t.name.starts_with("blk.51.") { println!("{}: {:?} {:?}", t.name, t.ggml_type, t.shape); }
    }
    for t in &gguf.tensor_infos {
        if t.name.starts_with("blk.0.") { println!("{}: {:?} {:?}", t.name, t.ggml_type, t.shape); }
    }
    // Per-layer tensor names (blk.0 and blk.51) for the loader cross-check.
    for t in &gguf.tensor_infos {
        if t.name.starts_with("blk.0.") || t.name.starts_with("blk.51.") {
            println!("{}: {:?} shape {:?}", t.name, t.ggml_type, t.shape);
        }
    }
    Ok(())
}
