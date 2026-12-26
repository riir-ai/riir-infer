//! i1370 — the PULI_T1 CUDA GEMV primitive cell (the league capability row's
//! primitive-level half; the e2e engine row needs the muse_glimmer CUDA
//! forward, which does not exist yet).
//!
//! What it measures: `PuliT1GemmCudaRaw::gemv` at the REAL 1.5 model's
//! per-tensor decode shapes (b1: x = one token's hidden vector), on synthetic
//! SoA weights — the GEMV is data-independent (a fixed dp4a chain per block,
//! no data-dependent branches), so synthetic weights measure the true
//! throughput at the real geometry. Per-token time = 52 layers × the six
//! shapes each; the projection (1/per-token) is PRIMITIVE-LEVEL — it excludes
//! attention, k/v projections (Q4_1/Q8_0 — not PULI_T1), norms, the lm_head,
//! sampling and any e2e overhead, so it is an optimistic ceiling on engine
//! decode t/s, never an engine row.
//!
//! Shapes from `D:\tmp\models\Loyal-Puli-1.5-30B-PULI_T1.gguf` (the byte-exact
//! 1.5 file, i1371's quality-cell file — same-file comparability with the
//! adjudication's other half): per layer attn_q/attn_output [4096, 6656],
//! attn_gate [6656, 4096], ffn_gate/ffn_up [19968, 6656], ffn_down
//! [6656, 19968] (GGUF [k, rows], .ref = rows; k = the input dim).
//!
//! Run (4090, exclusive-quiet — the league law):
//!   cargo run --release -p riir-infer-gpu --features ternary_gemv_cuda_raw \
//!     --example i1370_puli_cuda_cell

#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
mod cell {
    use riir_infer_gpu::puli_t1_cuda_raw::{
        PULI_T1_BLOCK_SIZE, PuliT1GemmCudaRaw, TestRng, quantize_activations_q8_1,
        repack_puli_t1_blocks,
    };
    use std::time::Instant;

    /// (name, rows, k) — the six PULI_T1 tensors per layer, GGUF dims.
    const SHAPES: [(&str, usize, usize); 6] = [
        ("attn_q", 4096, 6656),
        ("attn_output", 4096, 6656),
        ("attn_gate", 6656, 4096),
        ("ffn_gate", 19968, 6656),
        ("ffn_up", 19968, 6656),
        ("ffn_down", 6656, 19968),
    ];
    const LAYERS: usize = 52;
    const ITERS: usize = 30;

    pub fn run() {
        println!(
            "[i1370-cell] PULI_T1 GEMV primitive cell — Loyal Puli 1.5 geometry, synthetic weights (data-independent GEMV)"
        );
        println!(
            "[i1370-cell] per layer: 6 PULI_T1 tensors, {:.1} MB SoA planes; {} layers",
            SHAPES
                .iter()
                .map(|(_, rows, k)| (rows * (k / 128) * 32) as f64 / 1e6)
                .sum::<f64>(),
            LAYERS
        );

        let mut gemm = PuliT1GemmCudaRaw::new().expect("cuda init (sm_89)");
        let mut rng = TestRng::new(0x1370_CELL_0001);

        // one upload per DISTINCT shape (52 layers share the geometry); the
        // synthetic blocks are valid codec bytes (qs <= 242 / 26) — the
        // repack's byte domain
        let mut handles = Vec::new();
        let mut xs: Vec<Vec<f32>> = Vec::new();
        for (name, rows, k) in SHAPES {
            let nblk = k / PULI_T1_BLOCK_SIZE;
            assert_eq!(
                nblk * PULI_T1_BLOCK_SIZE,
                k,
                "{name}: k must be 128-aligned"
            );
            let mut raw = Vec::with_capacity(rows * nblk * 29);
            for _ in 0..rows * nblk {
                for bi in 0..26 {
                    raw.push(rng.next_qs_byte(bi));
                }
                raw.push(rng.next_u32() as u8);
                raw.push((rng.next_u32() >> 8) as u8);
                raw.push(rng.next_u32() as u8);
            }
            let soa = repack_puli_t1_blocks(&raw, rows, nblk).expect("repack");
            let idx = gemm.upload(&soa).expect("upload");
            handles.push(idx);
            // the decode activation: one token's hidden vector, sized k
            let x: Vec<f32> = (0..k)
                .map(|_| ((rng.next_u32() % 2000) as f32 / 100.0 - 10.0).clamp(-9.999, 9.999))
                .collect();
            xs.push(x);
        }

        // warmup + timing: median of ITERS gemv calls per shape (each call =
        // quantize + htod x/out + kernel + dtoh + sync — the honest per-call
        // primitive cost at b1)
        let mut medians = Vec::new();
        for ((name, rows, k), &idx) in SHAPES.iter().zip(&handles) {
            let x = &xs[handles.iter().position(|&h| h == idx).unwrap()];
            let mut out = vec![0f32; rows];
            for _ in 0..5 {
                gemm.gemv(idx, x, &mut out, None).expect("warmup gemv");
            }
            let mut times: Vec<f64> = Vec::with_capacity(ITERS);
            for _ in 0..ITERS {
                let t = Instant::now();
                gemm.gemv(idx, x, &mut out, None).expect("gemv");
                times.push(t.elapsed().as_secs_f64());
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = times[times.len() / 2];
            medians.push(med);
            let bytes = (rows * (k / 128) * 32) as f64;
            println!(
                "[i1370-cell] {name:12} rows={rows:5} k={k:5}: median {med*1e3:8.3} ms  ({:.1} GB/s SoA-read, {:.0} GMAC/s)",
                bytes / 1e9 / med,
                (rows * k) as f64 / 1e9 / med
            );
        }

        let per_token = medians.iter().sum::<f64>() * LAYERS as f64;
        let gmacs_token: f64 = SHAPES
            .iter()
            .map(|(_, rows, k)| (rows * k) as f64)
            .sum::<f64>()
            * LAYERS as f64
            / 1e9;
        println!(
            "[i1370-cell] per token: {:.3} ms over {} layers ({} GMACs) -> PROJECTED decode {:.1} t/s (primitive ceiling; excludes attn k/v (Q4_1/Q8_0), norms, lm_head, sampling, e2e overheads)",
            per_token * 1e3,
            LAYERS,
            gmacs_token,
            1.0 / per_token
        );
        println!(
            "[i1370-cell] reference row: Bonsai-2.5 PQ2_0 94.28 t/s engine decode (riir-ai Bench 1179, 4090 CUDA) — same-file comparability: the 1.5 GGUF (i1371's file)"
        );
        println!(
            "[i1370-cell] vs our CPU: 0.158 t/s (bench 1369, v1 file) — the primitive row is the GPU capability datum the i1365 T5 refusal asked for"
        );
    }
}

#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
fn main() {
    cell::run();
}

#[cfg(not(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos"))))]
fn main() {
    eprintln!(
        "SKIP: i1370_puli_cuda_cell needs --features ternary_gemv_cuda_raw on a CUDA box (non-macos)"
    );
}
