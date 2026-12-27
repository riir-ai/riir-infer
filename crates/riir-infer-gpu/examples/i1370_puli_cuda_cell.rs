//! i1370 / i1375 — the weight-read half of one Loyal Puli 1.5 decode token on
//! CUDA, on synthetic weights: the GEMVs are data-independent, so synthetic
//! weights measure true throughput.
//!
//! One token is every weight matrix of the model, each layer its own copy so
//! no cache reuse flatters it: 52 × (q, k, v, gate | output | ffn_gate, ffn_up
//! | ffn_down) and the lm_head. `|` separates groups; the GEMVs of a group are
//! independent and share launches. Activation quantization is inside the timer,
//! host copies are timed beside it.
//!
//! A primitive ceiling, never an engine row: Hadamard transforms, norms, RoPE,
//! attention and sampling are absent.
//!
//! Run on a quiet box (`--sweep` ranks chunk sizes):
//!   cargo run --release -p riir-infer-gpu --features ternary_gemv_cuda_raw \
//!     --example i1370_puli_cuda_cell [-- --sweep]

#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
mod cell {
    use riir_infer_gpu::puli_q4_1_host::{
        Q4_1_BLOCK_BYTES, Q4_1_PER_BLOCK, Q41SoaHost, repack_q4_1_blocks, synthetic_q4_1,
    };
    use riir_infer_gpu::puli_t1_cuda_raw::{CHUNK_BLOCKS, GemvCall, PuliT1GemmCudaRaw, Submit};
    use riir_infer_gpu::puli_t1_host::{
        PULI_T1_BLOCK_BYTES, PULI_T1_BLOCK_SIZE, PuliT1SoaHost, TestRng, repack_puli_t1_blocks,
    };
    use std::time::Instant;

    const LAYERS: usize = 52;
    const EMBD: usize = 6656;
    const FF: usize = 19968;
    const Q: usize = 4096;
    const KV: usize = 256;
    const VOCAB: usize = 202_048;

    enum Weights {
        Ternary(PuliT1SoaHost),
        Q41(Q41SoaHost),
    }

    struct Fixture {
        weights: Weights,
        rows: usize,
        bytes: usize,
        x: Vec<f32>,
    }

    impl Fixture {
        fn new(rng: &mut TestRng, ternary: bool, rows: usize, k: usize) -> Self {
            let nblk = k / PULI_T1_BLOCK_SIZE;
            assert_eq!(nblk * PULI_T1_BLOCK_SIZE, k, "k must be 128-aligned");
            let blocks = rows * nblk;
            let (weights, bytes) = if ternary {
                let mut raw = Vec::with_capacity(blocks * PULI_T1_BLOCK_BYTES);
                for _ in 0..blocks {
                    raw.extend((0..26).map(|bi| rng.next_qs_byte(bi)));
                    raw.extend((0..3).map(|_| rng.next_u32() as u8));
                }
                let soa = repack_puli_t1_blocks(&raw, rows, nblk).expect("repack");
                (Weights::Ternary(soa), raw.len())
            } else {
                let raw = synthetic_q4_1(rng, blocks * Q4_1_PER_BLOCK);
                let soa = repack_q4_1_blocks(&raw, rows, nblk).expect("repack");
                (
                    Weights::Q41(soa),
                    blocks * Q4_1_PER_BLOCK * Q4_1_BLOCK_BYTES,
                )
            };
            Self {
                weights,
                rows,
                bytes,
                x: (0..k)
                    .map(|_| (rng.next_u32() % 2000) as f32 / 100.0 - 10.0)
                    .collect(),
            }
        }
    }

    /// Fixtures plus the call sequence of one token over them.
    struct Token {
        fixtures: Vec<Fixture>,
        /// Index into `fixtures`, one per call.
        calls: Vec<usize>,
        groups: Vec<usize>,
    }

    impl Token {
        fn bytes(&self) -> usize {
            self.calls.iter().map(|&f| self.fixtures[f].bytes).sum()
        }
    }

    /// (ternary, rows, k) per group of one layer.
    const LAYER: [&[(bool, usize, usize)]; 4] = [
        &[
            (true, Q, EMBD),
            (false, KV, EMBD),
            (false, KV, EMBD),
            (true, Q, EMBD),
        ],
        &[(true, EMBD, Q)],
        &[(true, FF, EMBD), (true, FF, EMBD)],
        &[(true, EMBD, FF)],
    ];

    /// The whole token, or only its ternary matrices.
    fn token(all: bool) -> Token {
        let mut rng = TestRng::new(0x1370_00CE_1101);
        let layer: Vec<Vec<_>> = LAYER
            .iter()
            .map(|g| g.iter().filter(|m| all || m.0).copied().collect())
            .collect();
        let mut fixtures: Vec<Fixture> = layer
            .iter()
            .flatten()
            .map(|&(ternary, rows, k)| Fixture::new(&mut rng, ternary, rows, k))
            .collect();
        let mut calls: Vec<usize> = (0..fixtures.len()).collect::<Vec<_>>().repeat(LAYERS);
        let mut groups: Vec<usize> = layer
            .iter()
            .map(Vec::len)
            .collect::<Vec<_>>()
            .repeat(LAYERS);
        if all {
            calls.push(fixtures.len());
            groups.push(1);
            fixtures.push(Fixture::new(&mut rng, false, VOCAB, EMBD));
        }
        Token {
            fixtures,
            calls,
            groups,
        }
    }

    /// The same launch sequence over 1-row, 1-block matrices: what the token
    /// costs before any weight is read.
    fn floor_token() -> Token {
        let mut rng = TestRng::new(1);
        let groups: Vec<usize> = LAYER
            .iter()
            .map(|g| g.len())
            .collect::<Vec<_>>()
            .repeat(LAYERS);
        Token {
            fixtures: vec![Fixture::new(&mut rng, true, 1, PULI_T1_BLOCK_SIZE)],
            calls: vec![0; groups.iter().sum()],
            groups,
        }
    }

    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    }

    /// (median device ms, median host copy ms) for one token.
    fn token_ms(token: &Token, chunk_blocks: usize, iters: usize) -> (f64, f64) {
        let mut gemm = PuliT1GemmCudaRaw::with_chunk_blocks(chunk_blocks).expect("cuda init");
        let ids: Vec<usize> = token
            .calls
            .iter()
            .map(|&f| match &token.fixtures[f].weights {
                Weights::Ternary(w) => gemm.upload(w).expect("upload"),
                Weights::Q41(w) => gemm.upload_q4_1(w).expect("upload"),
            })
            .collect();
        let fx = |i: usize| &token.fixtures[token.calls[i]];
        let mut outs: Vec<Vec<f32>> = (0..ids.len()).map(|i| vec![0f32; fx(i).rows]).collect();
        let (mut device, mut host) = (Vec::new(), Vec::new());
        for i in 0..iters + 2 {
            let mut calls: Vec<GemvCall<'_>> = outs
                .iter_mut()
                .enumerate()
                .map(|(i, out)| GemvCall {
                    weight: ids[i],
                    x: &fx(i).x,
                    out,
                    ref_aux: None,
                })
                .collect();
            let start = Instant::now();
            let wall = gemm
                .gemv_batch_via(Submit::Graph, &token.groups, &mut calls)
                .expect("token batch");
            let total = start.elapsed();
            if i >= 2 {
                device.push(wall.as_secs_f64() * 1e3);
                host.push((total - wall).as_secs_f64() * 1e3);
            }
        }
        assert!(
            outs.iter().all(|o| o.iter().any(|v| *v != 0.0)),
            "a GEMV wrote nothing: the timing would be of absent work"
        );
        (median(device), median(host))
    }

    pub fn run() {
        if std::env::args().any(|a| a == "--sweep") {
            let token = token(true);
            for chunk_blocks in [2, 4, 6, 8, 12, 16] {
                let (ms, _) = token_ms(&token, chunk_blocks, 20);
                println!("[i1375-sweep] chunk={chunk_blocks:3}: {ms:7.3} ms/token");
            }
            return;
        }
        for (name, token) in [
            ("floor", floor_token()),
            ("ternary only", token(false)),
            ("all weights", token(true)),
        ] {
            for _ in 0..2 {
                let (ms, host) = token_ms(&token, CHUNK_BLOCKS, 30);
                println!(
                    "[i1375-cell] {name:12} chunk {CHUNK_BLOCKS}: {ms:7.3} ms/token, {} GEMVs in {} groups, {:.2} GB ({:.0} GB/s); host copies {host:.3} ms beside it",
                    token.calls.len(),
                    token.groups.len(),
                    token.bytes() as f64 / 1e9,
                    token.bytes() as f64 / 1e6 / ms,
                );
            }
        }
    }
}

#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
fn main() {
    cell::run();
}

#[cfg(not(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos"))))]
fn main() {
    eprintln!(
        "SKIP: i1370_puli_cuda_cell needs --features ternary_gemv_cuda_raw on a CUDA box (non-macOS)"
    );
}
