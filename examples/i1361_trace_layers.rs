//! One-off (plan-770 T1 parity bisect): the per-physical-layer state
//! trace over the INPUT block (layers 0..16) on 8 fixed tokens —
//! pos-0 first-3 per layer, printed for the torch-mirror diff.
use riir_infer_core::dory::{DoryForward, DoryKvCache, load_dory_weights};

fn main() {
    let path = std::env::args().nth(1).expect("gguf path");
    let w = load_dory_weights(std::path::Path::new(&path)).expect("load");
    let tokens: Vec<u32> = [1u32, 2, 3, 5, 7, 11, 13, 17].to_vec();
    let fwd = DoryForward::new(&w);
    let mut cache = DoryKvCache::new(&w, 4);
    let trace = fwd
        .trace_block_range(&tokens, &mut cache, 0, 16)
        .expect("trace");
    for (i, layer_state) in trace.iter().enumerate() {
        println!(
            "layer {} pos0 first3: {:.6} {:.6} {:.6}",
            i,
            layer_state[0],
            layer_state[1],
            layer_state[2]
        );
    }
}
