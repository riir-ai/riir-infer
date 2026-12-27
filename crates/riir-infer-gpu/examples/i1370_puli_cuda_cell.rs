//! i1370 — the PULI_T1 CUDA GEMV primitive cell at the Loyal Puli 1.5
//! decode shapes (b1), on synthetic SoA weights: the GEMV is
//! data-independent, so synthetic weights measure true throughput.
//!
//! Two reads per run:
//! - **per call**: one GEMV per synchronize, host copies inside
//!   the timer (the bench-1374 definition, comparable with its rows);
//! - **per token**: all 312 GEMVs (52 layers × 6 tensors, every layer its own
//!   6-matrix copy, so no cache reuse flatters it) behind ONE synchronize, as
//!   separate launches and as one replayed CUDA graph, the
//!   shape a real forward has. Activation quantization runs on the device,
//!   inside the timer; the host copies in and out are timed beside it.
//!
//! Both are PRIMITIVE-LEVEL ceilings: attention, the k/v projections
//! (Q4_1/Q8_0), Hadamard transforms, norms, lm_head and sampling are absent.
//! Never an engine row.
//!
//! Run on a quiet box (`--sweep` ranks chunk sizes on the token read):
//!   cargo run --release -p riir-infer-gpu --features ternary_gemv_cuda_raw \
//!     --example i1370_puli_cuda_cell [-- --sweep]

#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
mod cell {
    use riir_infer_gpu::puli_t1_cuda_raw::{GemvCall, Layout, PuliT1GemmCudaRaw, Submit};
    use riir_infer_gpu::puli_t1_host::{
        PULI_T1_BLOCK_SIZE, PuliT1Record, PuliT1SoaHost, TestRng, repack_puli_t1_blocks,
    };
    use std::time::Instant;

    /// (name, rows, k) — the six PULI_T1 tensors per layer, from the 1.5 GGUF.
    const SHAPES: [(&str, usize, usize); 6] = [
        ("attn_q", 4096, 6656),
        ("attn_gate", 4096, 6656),
        ("attn_output", 6656, 4096),
        ("ffn_gate", 19968, 6656),
        ("ffn_up", 19968, 6656),
        ("ffn_down", 6656, 19968),
    ];
    const LAYERS: usize = 52;
    /// Per layer, the tensors with no dependency between them: q + gate,
    /// output, ffn_gate + ffn_up, ffn_down.
    const GROUPS: [usize; 4] = [2, 1, 2, 1];

    struct Fixture {
        soa: PuliT1SoaHost,
        x: Vec<f32>,
    }

    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    }

    fn fixtures() -> Vec<Fixture> {
        let mut rng = TestRng::new(0x1370_00CE_1101);
        SHAPES
            .iter()
            .map(|&(_, rows, k)| {
                let nblk = k / PULI_T1_BLOCK_SIZE;
                assert_eq!(nblk * PULI_T1_BLOCK_SIZE, k, "k must be 128-aligned");
                let mut raw = Vec::with_capacity(rows * nblk * 29);
                for _ in 0..rows * nblk {
                    raw.extend((0..26).map(|bi| rng.next_qs_byte(bi)));
                    raw.extend((0..3).map(|_| rng.next_u32() as u8));
                }
                Fixture {
                    soa: repack_puli_t1_blocks(&raw, rows, nblk).expect("repack"),
                    x: (0..k)
                        .map(|_| (rng.next_u32() % 2000) as f32 / 100.0 - 10.0)
                        .collect(),
                }
            })
            .collect()
    }

    /// Upload every layer's own copy; `[layer * 6 + tensor]` handles.
    fn upload(gemm: &mut PuliT1GemmCudaRaw, fx: &[Fixture]) -> Vec<usize> {
        (0..LAYERS)
            .flat_map(|_| 0..fx.len())
            .map(|t| gemm.upload(&fx[t].soa).expect("upload"))
            .collect()
    }

    /// (median device ms, median host copy ms) for one whole token.
    fn token_ms(
        gemm: &mut PuliT1GemmCudaRaw,
        submit: Submit,
        groups: &[usize],
        ids: &[usize],
        fx: &[Fixture],
        iters: usize,
    ) -> (f64, f64) {
        let mut outs: Vec<Vec<f32>> = (0..ids.len())
            .map(|i| vec![0f32; fx[i % fx.len()].soa.rows])
            .collect();
        let groups = groups.repeat(ids.len() / groups.iter().sum::<usize>());
        let (mut device, mut host) = (Vec::new(), Vec::new());
        for i in 0..iters + 2 {
            let mut calls: Vec<GemvCall<'_>> = outs
                .iter_mut()
                .enumerate()
                .map(|(i, out)| GemvCall {
                    weight: ids[i],
                    x: &fx[i % fx.len()].x,
                    out,
                    ref_aux: None,
                })
                .collect();
            let start = Instant::now();
            let wall = gemm
                .gemv_batch_via(submit, &groups, &mut calls)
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

    fn sweep(fx: &[Fixture]) {
        for chunk_blocks in [2, 4, 6, 8, 12, 16, 32, 156] {
            let mut gemm = PuliT1GemmCudaRaw::with_chunk_blocks(chunk_blocks).expect("cuda init");
            let ids = upload(&mut gemm, fx);
            let (ms, _) = token_ms(&mut gemm, Submit::Graph, &[1], &ids, fx, 15);
            println!("[i1370-sweep] chunk={chunk_blocks:3}: {ms:8.3} ms/token");
        }
    }

    /// Weight layout × chunk size, one GEMV per launch against the layer's
    /// independent GEMVs sharing launches.
    fn compare(fx: &[Fixture]) {
        for layout in [Layout::Planes, Layout::Packed, Layout::Record] {
            for chunk_blocks in [4, 8] {
                let mut gemm =
                    PuliT1GemmCudaRaw::with_layout(chunk_blocks, layout).expect("cuda init");
                let ids = upload(&mut gemm, fx);
                for groups in [&[1][..], &GROUPS, &[1], &GROUPS] {
                    let (ms, _) = token_ms(&mut gemm, Submit::Graph, groups, &ids, fx, 20);
                    println!(
                        "[i1375] {layout:?} chunk={chunk_blocks} groups={groups:?}: {ms:7.3} ms/token"
                    );
                }
            }
        }
    }

    /// The same dispatch sequence over 1-row, 1-block matrices: what the
    /// token costs before any weight is read.
    fn floor() {
        let fx: Vec<Fixture> = (0..SHAPES.len())
            .map(|_| Fixture {
                soa: repack_puli_t1_blocks(&[1u8; 29], 1, 1).expect("repack"),
                x: vec![1.0; PULI_T1_BLOCK_SIZE],
            })
            .collect();
        let mut gemm = PuliT1GemmCudaRaw::new().expect("cuda init");
        let ids = upload(&mut gemm, &fx);
        for submit in [Submit::Launches, Submit::Graph] {
            let (ms, _) = token_ms(&mut gemm, submit, &[1], &ids, &fx, 30);
            println!(
                "[i1370-cell] dispatch floor, {submit:?}: {ms:.3} ms for {} GEMVs = {:.1} us each",
                ids.len(),
                ms * 1e3 / ids.len() as f64
            );
        }
    }

    pub fn run() {
        floor();
        let fx = fixtures();
        if std::env::args().any(|a| a == "--sweep") {
            return sweep(&fx);
        }
        if std::env::args().any(|a| a == "--compare") {
            return compare(&fx);
        }
        let mut gemm = PuliT1GemmCudaRaw::new().expect("cuda init");
        println!(
            "[i1370-cell] PULI_T1 GEMV primitive cell, Loyal Puli 1.5 shapes, synthetic weights, chunk {}",
            gemm.chunk_blocks()
        );
        let ids = upload(&mut gemm, &fx);

        let record = size_of::<PuliT1Record>();
        let mut per_token = 0f64;
        for (t, (name, rows, k)) in SHAPES.into_iter().enumerate() {
            let mut out = vec![0f32; rows];
            let times: Vec<f64> = (0..35)
                .map(|_| {
                    let start = Instant::now();
                    gemm.gemv(ids[t], &fx[t].x, &mut out, None).expect("gemv");
                    start.elapsed().as_secs_f64()
                })
                .skip(5)
                .collect();
            let med = median(times);
            per_token += med * LAYERS as f64;
            println!(
                "[i1370-cell] {name:12} rows={rows} k={k}: median {:8.3} ms ({:.1} GB/s weight-read, {:.0} GMAC/s)",
                med * 1e3,
                (rows * (k / PULI_T1_BLOCK_SIZE) * record) as f64 / 1e9 / med,
                (rows * k) as f64 / 1e9 / med,
            );
        }
        println!(
            "[i1370-cell] per call (bench-1374 definition): {:.3} ms/token -> {:.1} t/s primitive ceiling",
            per_token * 1e3,
            1.0 / per_token
        );

        let bytes: usize = SHAPES
            .iter()
            .map(|(_, rows, k)| rows * (k / PULI_T1_BLOCK_SIZE) * record)
            .sum::<usize>()
            * LAYERS;
        for submit in [
            Submit::Launches,
            Submit::Graph,
            Submit::Launches,
            Submit::Graph,
        ] {
            let (device, host) = token_ms(&mut gemm, submit, &[1], &ids, &fx, 30);
            println!(
                "[i1370-cell] per token, {submit:?}: {device:.3} ms device ({:.0} GB/s weight-read) -> {:.1} t/s primitive ceiling; host copies {host:.3} ms beside it",
                bytes as f64 / 1e6 / device,
                1e3 / device
            );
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
