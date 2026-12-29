//! Issue 1379 T0 — the B-column batched-prefill pricing probe (the 1365 lane).
//!
//! Prices batched prefill for the muse_glimmer PULI_T1 forward against the
//! shipped per-token GEMV, BOTH routes, on the six real-1.5 ternary shapes
//! (bench-1374 geometry), B = 8/32/128:
//!
//! - **R1** — the B-column decode kernel: per (row, chunk) thread pre-decodes
//!   all six words + tail into register tables once, then replays the exact
//!   shipped a-chain / fold sequence per activation row b (the issue's design
//!   notes). Activations b-major `q/ssum/d[(b·nblk + blk)]`; partials
//!   `((c·M + row)·B + b)`; B accumulators live in registers where the
//!   compiler manages it (full unroll; nvrtc refusal falls back to
//!   `#pragma unroll 1` — spills included, disclosed when it fires).
//! - **R2** — the TWO-PART ESTIMATE (holder 2026-12-27, katgpt-rs-64@amo):
//!   the shipped `gemm_ternary_i8_mma_v6_src` v6tb mma kernel with its SWAR A
//!   stage REPLACED by a plain i8 load (the "A tile already in i8" ceiling,
//!   sliced + text-patched out of the in-tree const, bit-parity-gated against
//!   the UNPATCHED twin on equivalent bitplane-derived data), plus the
//!   PULI_T1 → i8 expander timed alone. `est = ceiling + expander` is an
//!   ESTIMATE, never a route measurement. Disclosed gaps: the ceiling keeps
//!   the shipped per-128 fold (the real kernel needs per-32 weight scales),
//!   stages 32 B/slot where the real decode-in-stage kernel reads ~7.25 B, and
//!   the activation-quantize pass is not priced (bandwidth class).
//! - **T0-of-v2** — the in-stage decode pricing arm (2026-12-29, the issue's
//!   corrected design): the v6tb A stage text-patched to decode the PACKED
//!   PULI words in-register straight into the smem tile (no materialized
//!   tile, no expander pass), parity-gated vs the i8-load kernel over the
//!   expander's tile, then priced per shape at B=128 and projected onto the
//!   whole-model chunk wall (the 52L × 8-GEMM multiplicity + k/v exclusion
//!   disclosed at the projection) against bench 1410's measured 393.96
//!   ms/chunk driver wall and the 4033 t/s bar. Still an estimate of the
//!   engine swap — the v2 build measures the real thing.
//! - **Metal R2** — the dense-f16 matmul2d ceiling
//!   (`gemm_dense_f16_metal_tensor.metal`, A already f16, f32 activations —
//!   the crate's shipped dense posture) + the PULI_T1 → f16 expander timed
//!   alone; the f16 weight rounding makes parity a cosine bar, never a bit
//!   gate.
//!
//! Baseline = B singles through the SHIPPED drivers (`gemv_batch_via(Graph)`
//! CUDA / `gemv_batch` Metal), so the measured delta is weight-traffic +
//! decode-ALU amortization, never launch batching. Parity: every B-column row
//! must be BIT-identical to its shipped single (same fold association by
//! construction) — asserted, not claimed; a route with a broken parity row
//! prints INVALID and never reads ALIVE.
//!
//! Posture: SKIP-stub on a build without the backend features (autodiscovered
//! example, no Cargo.toml row). CUDA needs `ternary_gemv_cuda_raw` (+ the v6
//! source's `prefill_mmq_v2` for the R2 ceiling) on the 4090; Metal needs
//! `ternary_gemv_metal` on amo/bmo. `--sanity` = parity gates + one rep, no
//! timing medians.
//!
//! Timing: device ms, median of 24 reps after 3 warmups (1 rep at `--sanity`).
//! Verdict per the issue's revised stop rule: a route whose best speedup < 3×
//! closes THAT route; only both under 3× stops the lane. The probe also prints
//! the per-B primitive t/s rollup against the 1375 T4 hard prefill bars
//! (CUDA pp2048 ≥ 4033, Metal pp2048 ≥ 1151.23) — end-to-end is bounded ABOVE
//! by the primitive read, so a primitive read under the bar closes prefill for
//! that route; above it, the margin must still cover attention, norms and the
//! rest of the forward.
//!
//! Lane: riir-infer-1365@amo (lease on `.issues/1379`, renewal 1, exp
//! 2026-12-31T09:45Z). Ownership: T0 + this probe file = the 1365 lane;
//! `puli_forward_*` = katgpt-rs-64.

// -- fixtures (platform-neutral: puli_t1_host only; the feature implies the
//    host module on both backend postures, and the SKIP-stub main never
//    references this mod) -----------------------------------------------

#[cfg(feature = "ternary_puli_host")]
mod fixtures {
    use riir_infer_gpu::puli_t1_host::{
        PULI_T1_BLOCK_BYTES, PULI_T1_BLOCK_SIZE, PuliT1SoaHost, TestRng, decode8_tail,
        decode20_swar, f32_to_f16_bits, gain_i, repack_puli_t1_blocks,
    };

    /// (name, rows = out_dim, k = in_dim) — bench-1374's six real-1.5 shapes.
    pub struct ShapeDef {
        pub name: &'static str,
        pub rows: usize,
        pub k: usize,
    }

    pub const SHAPES: [ShapeDef; 6] = [
        ShapeDef {
            name: "attn_q",
            rows: 4096,
            k: 6656,
        },
        ShapeDef {
            name: "attn_output",
            rows: 4096,
            k: 6656,
        },
        ShapeDef {
            name: "attn_gate",
            rows: 6656,
            k: 4096,
        },
        ShapeDef {
            name: "ffn_gate",
            rows: 19968,
            k: 6656,
        },
        ShapeDef {
            name: "ffn_up",
            rows: 19968,
            k: 6656,
        },
        ShapeDef {
            name: "ffn_down",
            rows: 6656,
            k: 19968,
        },
    ];

    pub const BS: [usize; 3] = [8, 32, 128];
    pub const REPS: usize = 24;
    pub const WARMUP: usize = 3;

    /// Synthetic SoA weights (the GEMV is data-independent — a fixed chain, no
    /// data-dependent branches — so synthetic weights measure true throughput
    /// at real shapes; bench-1374's posture).
    pub fn soa_for(shape: &ShapeDef, seed: u64) -> PuliT1SoaHost {
        let nblk = shape.k / PULI_T1_BLOCK_SIZE;
        assert_eq!(nblk * PULI_T1_BLOCK_SIZE, shape.k, "k must be 128-aligned");
        let blocks = shape.rows * nblk;
        let mut rng = TestRng::new(seed);
        let mut raw = Vec::with_capacity(blocks * PULI_T1_BLOCK_BYTES);
        for _ in 0..blocks {
            raw.extend((0..26).map(|bi| rng.next_qs_byte(bi)));
            raw.extend((0..3).map(|_| rng.next_u32() as u8));
        }
        repack_puli_t1_blocks(&raw, shape.rows, nblk).expect("repack")
    }

    /// B activation rows (b-major `[B × k]`) + the per-row ref aux.
    pub fn acts_for(shape: &ShapeDef, b: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
        let mut rng = TestRng::new(seed);
        let x = (0..b * shape.k)
            .map(|_| (rng.next_u32() % 2000) as f32 / 100.0 - 10.0)
            .collect();
        let ref_aux = (0..shape.rows)
            .map(|_| {
                let v = (rng.next_u32() % 4000) as f32 / 1000.0 - 2.0;
                // a near-zero aux makes relative bounds degenerate
                if v.abs() < 0.25 { v + 1.0 } else { v }
            })
            .collect();
        (x, ref_aux)
    }

    pub fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        v[v.len() / 2]
    }

    /// Device ms, median of `run()` invocations (sync-to-sync wall). CUDA-only
    /// (the Metal arm times commit→completed via `metal_median`).
    #[cfg(feature = "ternary_gemv_cuda_raw")]
    pub fn median_ms(
        reps: usize,
        warmup: usize,
        mut run: impl FnMut() -> Result<(), String>,
    ) -> Result<f64, String> {
        use std::time::Instant;
        for _ in 0..warmup {
            run()?;
        }
        let mut v = Vec::with_capacity(reps);
        for _ in 0..reps {
            let t = Instant::now();
            run()?;
            v.push(t.elapsed().as_secs_f64() * 1e3);
        }
        Ok(median(v))
    }

    pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
        for i in 0..a.len().min(b.len()) {
            dot += f64::from(a[i]) * f64::from(b[i]);
            na += f64::from(a[i]) * f64::from(a[i]);
            nb += f64::from(b[i]) * f64::from(b[i]);
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-30)
    }

    /// The host mirror of the f16 expander over sampled rows: every half's
    /// bits of the sampled rows' every block (the Metal R2 parity oracle —
    /// the same ops the kernel runs: int decode, one float multiply, RNE to
    /// half, fast-math off both sides).
    pub fn expander_mirror_f16(soa: &PuliT1SoaHost, row: usize, blk: usize) -> [u16; 128] {
        let bm = blk * soa.rows + row;
        let mut t: [[u32; 5]; 6] = [[0; 5]; 6];
        for (c, tc) in t.iter_mut().enumerate() {
            *tc = decode20_swar(soa.c[c][bm]);
        }
        let (t0, t1) = decode8_tail(soa.tail[bm]);
        let g16 = u32::from(soa.gain[bm]);
        let g: [i32; 8] = std::array::from_fn(|k| gain_i((g16 >> (2 * k)) & 3));
        let mut out = [0u16; 128];
        for (e, slot) in out.iter_mut().enumerate() {
            let trit: u32 = if e < 120 {
                let (c, r) = (e / 20, e % 20);
                (t[c][r / 4] >> (8 * (r % 4))) & 0xFF
            } else if e < 124 {
                (t0 >> (8 * (e - 120))) & 0xFF
            } else {
                (t1 >> (8 * (e - 124))) & 0xFF
            };
            let v = (g[e / 16] * (trit as i32 - 1)) as f32 * soa.bscale[bm];
            *slot = f32_to_f16_bits(v);
        }
        out
    }
}

// -- the CUDA arm ---------------------------------------------------------

#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
mod cuda_arm {
    use super::fixtures::{
        BS, REPS, SHAPES, ShapeDef, WARMUP, acts_for, median, median_ms, soa_for,
    };
    use cudarc::driver::PushKernelArg;
    use cudarc::driver::safe::{
        CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig,
    };
    use riir_infer_gpu::puli_t1_cuda_raw::{GemvCall, PuliT1GemmCudaRaw, Submit};
    use riir_infer_gpu::puli_t1_host::{
        PULI_T1_BLOCK_SIZE, PuliT1SoaHost, TestRng, chunk_blocks_for, decode8_tail, decode20_swar,
        gain_i, mirror_gemv_row, puli_t1_log_scale, quantize_activations_q8_1,
    };
    use std::sync::Arc;

    const CTA: u32 = 64;
    /// The v6t/v6tb smem stage (the Rust-side launch constant verbatim).
    #[cfg(feature = "prefill_mmq_v2")]
    const V6_SMEM: u32 = (128 * 32 * 4 + 2 * 128 * 36 * 4) as u32;

    fn compile(stream: &Arc<CudaStream>, src: &str) -> Result<Arc<CudaModule>, String> {
        let options = cudarc::nvrtc::CompileOptions {
            arch: Some("sm_89"),
            ..Default::default()
        };
        let ptx = cudarc::nvrtc::compile_ptx_with_opts(src, options)
            .map_err(|e| format!("nvrtc: {e:?}"))?;
        stream
            .context()
            .load_module(ptx)
            .map_err(|e| format!("load_module: {e}"))
    }

    fn load(module: &Arc<CudaModule>, name: &str) -> Result<CudaFunction, String> {
        module
            .load_function(name)
            .map_err(|e| format!("{name}: {e}"))
    }

    // -- the B-column kernels (the shipped math verbatim, b-replayed) ------

    const P9_COMMON: &str = r#"
__device__ __forceinline__ int p9_gain_i(const int g)
{
    return (int)((0x4A382B1Fu >> (g << 3)) & 0xFFu);
}

__device__ __forceinline__ void p9_decode20(const unsigned int w, unsigned int t[5])
{
    unsigned int q_even =  w       & 0x00FF00FFu;
    unsigned int q_odd  = (w >> 8) & 0x00FF00FFu;
    for (int l = 0; l < 5; ++l) {
        const unsigned int p0 = q_even * 3u;
        const unsigned int p1 = q_odd  * 3u;
        t[l] = ((p0 >> 8) & 0x00030003u) | (p1 & 0x03000300u);
        if (l < 4) {
            q_even = p0 & 0x00FF00FFu;
            q_odd  = p1 & 0x00FF00FFu;
        }
    }
}

__device__ __forceinline__ void p9_decode8_tail(const unsigned int tail, unsigned int& t0, unsigned int& t1)
{
    unsigned int q0 =  tail       & 0xFFu;
    unsigned int q1 = (tail >> 8) & 0xFFu;
    unsigned int p0 = q0 * 3u;
    unsigned int p1 = q1 * 3u;
    const unsigned int d0 = p0 >> 8;
    const unsigned int d1 = p1 >> 8;
    q0 = p0 & 0xFFu;
    q1 = p1 & 0xFFu;
    p0 = q0 * 3u;
    p1 = q1 * 3u;
    const unsigned int d2 = p0 >> 8;
    const unsigned int d3 = p1 >> 8;
    t0 = d0 | (d1 << 8) | (d2 << 16) | (d3 << 24);
    q0 = p0 & 0xFFu;
    q1 = p1 & 0xFFu;
    p0 = q0 * 3u;
    p1 = q1 * 3u;
    const unsigned int d4 = p0 >> 8;
    const unsigned int d5 = p1 >> 8;
    q0 = p0 & 0xFFu;
    q1 = p1 & 0xFFu;
    p0 = q0 * 3u;
    p1 = q1 * 3u;
    const unsigned int d6 = p0 >> 8;
    const unsigned int d7 = p1 >> 8;
    t1 = d4 | (d5 << 8) | (d6 << 16) | (d7 << 24);
}

__device__ __forceinline__ float p9_through_f16(const float f)
{
    unsigned short h;
    float back;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    asm("cvt.f32.f16 %0, %1;" : "=f"(back) : "h"(h));
    return back;
}
"#;

    /// Pass 0 (quantize-B: one thread per window, the b-loop inside, b-major
    /// activations), pass 1 (per (row, chunk): pre-decode once, replay per b),
    /// pass 2 (fold per row). The dp4a / fmaf sequences are the shipped
    /// `puli_t1_dot_block_swar` chain transcribed with pre-decoded tables —
    /// bit-identical per (row, b) by construction, asserted by the parity gate.
    fn bcol_src(b: usize, unroll: &str) -> String {
        let pragma = format!("#pragma {unroll}");
        let mut s = String::from(P9_COMMON);
        s.push_str(
            r#"
extern "C" __global__ void p9_quantize_b(
    const float* __restrict__ x, unsigned int* __restrict__ q,
    short* __restrict__ ssum, float* __restrict__ d,
    const int K, const int nblk, const int bcount)
{
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= 4 * nblk) return;
    for (int b = 0; b < bcount; ++b) {
        const float* __restrict__ xw = x + (size_t)b * K + (size_t)w * 32;
        // window w of row b lands in block (b*nblk + w/4) at word (w&3)*8 —
        // the partial's reader strides (b*nblk + blk)*32; a linear w here
        // aliases every row past the first 4-ways (the 4090 sanity's
        // PARITY-FAIL class, the Metal act[] bug's flat-array twin).
        unsigned int* __restrict__ qout =
            q + ((size_t)b * nblk + (size_t)(w >> 2)) * 32 + (size_t)(w & 3) * 8;
        short* __restrict__ sout =
            ssum + ((size_t)b * nblk + (size_t)(w >> 2)) * 8 + (size_t)(w & 3) * 2;
        float* dout = d + ((size_t)b * nblk + (size_t)(w >> 2)) * 4 + (size_t)(w & 3);
        float absmax = 0.0f;
        for (int i = 0; i < 32; ++i) absmax = fmaxf(absmax, fabsf(xw[i]));
        float dw = p9_through_f16(absmax / 127.0f);
        if (dw == 0.0f) dw = 1.0f; // a zero (or sub-f16) window
        *dout = dw;
        for (int g = 0; g < 2; ++g) {
            int sum = 0;
            for (int i = 0; i < 4; ++i) {
                unsigned int word = 0;
                for (int j = 0; j < 4; ++j) {
                    const float r = roundf(xw[g * 16 + i * 4 + j] / dw);
                    const int v = (int)fminf(fmaxf(r, -127.0f), 127.0f);
                    word |= ((unsigned int)v & 0xFFu) << (8 * j);
                    sum += v;
                }
                qout[g * 4 + i] = word;
            }
            sout[g] = (short)sum;
        }
    }
}

extern "C" __global__ void p9_bcol_partial(
    const uint4* __restrict__ c03, const uint2* __restrict__ c45,
    const unsigned int* __restrict__ tail_gain, const unsigned char* __restrict__ code,
    const float* __restrict__ scale_table,
    const unsigned int* __restrict__ q, const short* __restrict__ ssum,
    const float* __restrict__ d, float* __restrict__ partial,
    const int M, const int nblk, const int chunk)
{
    const int row_ctas = (M + blockDim.x - 1) / blockDim.x;
    const int cta = blockIdx.x;
    const int row = (cta % row_ctas) * blockDim.x + threadIdx.x;
    if (row >= M) return;
    const int c = cta / row_ctas;
    const int b0 = c * chunk;
    const int b1 = min(b0 + chunk, nblk);

    float acc[@B@];
#pragma unroll
    for (int b = 0; b < @B@; ++b) acc[b] = 0.0f;

    for (int blk = b0; blk < b1; ++blk) {
        const size_t bm = (size_t)blk * (size_t)M + (size_t)row;
        const uint4 lo = c03[bm];
        const uint2 hi = c45[bm];
        const unsigned int tg = tail_gain[bm];
        const unsigned int g16 = tg >> 16;
        const float bs = scale_table[code[bm]];
        unsigned int tt[6][5];
        p9_decode20(lo.x, tt[0]);
        p9_decode20(lo.y, tt[1]);
        p9_decode20(lo.z, tt[2]);
        p9_decode20(lo.w, tt[3]);
        p9_decode20(hi.x, tt[4]);
        p9_decode20(hi.y, tt[5]);
        unsigned int t0, t1;
        p9_decode8_tail(tg & 0xFFFFu, t0, t1);
        int g[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) g[k] = p9_gain_i((int)((g16 >> (2 * k)) & 3u));

@UNROLL@
        for (int b = 0; b < @B@; ++b) {
            const unsigned int* __restrict__ qb = q + ((size_t)b * nblk + blk) * 32;
            const short* __restrict__ sb = ssum + ((size_t)b * nblk + blk) * 8;
            const float* __restrict__ db = d + ((size_t)b * nblk + blk) * 4;
            int a0, a1, a2, a3, a4, a5, a6, a7;
            float ba = 0.0f;
            a0 = __dp4a((int)tt[0][0], (int)qb[0], 0);
            a0 = __dp4a((int)tt[0][1], (int)qb[1], a0);
            a0 = __dp4a((int)tt[0][2], (int)qb[2], a0);
            a0 = __dp4a((int)tt[0][3], (int)qb[3], a0);
            a1 = __dp4a((int)tt[0][4], (int)qb[4], 0);
            a1 = __dp4a((int)tt[1][0], (int)qb[5], a1);
            a1 = __dp4a((int)tt[1][1], (int)qb[6], a1);
            a1 = __dp4a((int)tt[1][2], (int)qb[7], a1);
            ba = fmaf((float)(g[0] * (a0 - sb[0]) + g[1] * (a1 - sb[1])), bs * db[0], ba);
            a2 = __dp4a((int)tt[1][3], (int)qb[8], 0);
            a2 = __dp4a((int)tt[1][4], (int)qb[9], a2);
            a2 = __dp4a((int)tt[2][0], (int)qb[10], a2);
            a2 = __dp4a((int)tt[2][1], (int)qb[11], a2);
            a3 = __dp4a((int)tt[2][2], (int)qb[12], 0);
            a3 = __dp4a((int)tt[2][3], (int)qb[13], a3);
            a3 = __dp4a((int)tt[2][4], (int)qb[14], a3);
            a3 = __dp4a((int)tt[3][0], (int)qb[15], a3);
            ba = fmaf((float)(g[2] * (a2 - sb[2]) + g[3] * (a3 - sb[3])), bs * db[1], ba);
            a4 = __dp4a((int)tt[3][1], (int)qb[16], 0);
            a4 = __dp4a((int)tt[3][2], (int)qb[17], a4);
            a4 = __dp4a((int)tt[3][3], (int)qb[18], a4);
            a4 = __dp4a((int)tt[3][4], (int)qb[19], a4);
            a5 = __dp4a((int)tt[4][0], (int)qb[20], 0);
            a5 = __dp4a((int)tt[4][1], (int)qb[21], a5);
            a5 = __dp4a((int)tt[4][2], (int)qb[22], a5);
            a5 = __dp4a((int)tt[4][3], (int)qb[23], a5);
            ba = fmaf((float)(g[4] * (a4 - sb[4]) + g[5] * (a5 - sb[5])), bs * db[2], ba);
            a6 = __dp4a((int)tt[4][4], (int)qb[24], 0);
            a6 = __dp4a((int)tt[5][0], (int)qb[25], a6);
            a6 = __dp4a((int)tt[5][1], (int)qb[26], a6);
            a6 = __dp4a((int)tt[5][2], (int)qb[27], a6);
            a7 = __dp4a((int)tt[5][3], (int)qb[28], 0);
            a7 = __dp4a((int)tt[5][4], (int)qb[29], a7);
            a7 = __dp4a((int)t0, (int)qb[30], a7);
            a7 = __dp4a((int)t1, (int)qb[31], a7);
            ba = fmaf((float)(g[6] * (a6 - sb[6]) + g[7] * (a7 - sb[7])), bs * db[3], ba);
            acc[b] += ba;
        }
    }
    float* dst = partial + ((size_t)c * (size_t)M + (size_t)row) * (size_t)@B@;
#pragma unroll
    for (int b = 0; b < @B@; ++b) dst[b] = acc[b];
}

extern "C" __global__ void p9_bcol_fold(
    const float* __restrict__ partial, const float* __restrict__ ref_aux,
    float* __restrict__ dst, const int M, const int nblk, const int chunk)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    const int chunks = (nblk + chunk - 1) / chunk;
    float acc[@B@];
#pragma unroll
    for (int b = 0; b < @B@; ++b) acc[b] = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const float* __restrict__ src =
            partial + ((size_t)c * (size_t)M + (size_t)row) * (size_t)@B@;
@UNROLL@
        for (int b = 0; b < @B@; ++b) acc[b] += src[b];
    }
#pragma unroll
    for (int b = 0; b < @B@; ++b)
        dst[(size_t)b * (size_t)M + (size_t)row] = acc[b] * ref_aux[row];
}
"#,
        );
        s.replace("@B@", &b.to_string())
            .replace("@UNROLL@", &pragma)
    }

    /// The PULI_T1 → i8 expander (timed alone — the R2 estimate's second
    /// term): per (row, blk), decode once and write 128 exact bytes
    /// `gain·(trit−1)` + the block's folded bscale into the per-32 scale
    /// plane. The same tile the real fused kernel would decode in-stage.
    const P9_EXPAND_SRC: &str = concat!(
        r#"
__device__ __forceinline__ int p9_gain_i(const int g)
{
    return (int)((0x4A382B1Fu >> (g << 3)) & 0xFFu);
}

__device__ __forceinline__ void p9_decode20(const unsigned int w, unsigned int t[5])
{
    unsigned int q_even =  w       & 0x00FF00FFu;
    unsigned int q_odd  = (w >> 8) & 0x00FF00FFu;
    for (int l = 0; l < 5; ++l) {
        const unsigned int p0 = q_even * 3u;
        const unsigned int p1 = q_odd  * 3u;
        t[l] = ((p0 >> 8) & 0x00030003u) | (p1 & 0x03000300u);
        if (l < 4) {
            q_even = p0 & 0x00FF00FFu;
            q_odd  = p1 & 0x00FF00FFu;
        }
    }
}

__device__ __forceinline__ void p9_decode8_tail(const unsigned int tail, unsigned int& t0, unsigned int& t1)
{
    unsigned int q0 =  tail       & 0xFFu;
    unsigned int q1 = (tail >> 8) & 0xFFu;
    unsigned int p0 = q0 * 3u;
    unsigned int p1 = q1 * 3u;
    const unsigned int d0 = p0 >> 8;
    const unsigned int d1 = p1 >> 8;
    q0 = p0 & 0xFFu;
    q1 = p1 & 0xFFu;
    p0 = q0 * 3u;
    p1 = q1 * 3u;
    const unsigned int d2 = p0 >> 8;
    const unsigned int d3 = p1 >> 8;
    t0 = d0 | (d1 << 8) | (d2 << 16) | (d3 << 24);
    q0 = p0 & 0xFFu;
    q1 = p1 & 0xFFu;
    p0 = q0 * 3u;
    p1 = q1 * 3u;
    const unsigned int d4 = p0 >> 8;
    const unsigned int d5 = p1 >> 8;
    q0 = p0 & 0xFFu;
    q1 = p1 & 0xFFu;
    p0 = q0 * 3u;
    p1 = q1 * 3u;
    const unsigned int d6 = p0 >> 8;
    const unsigned int d7 = p1 >> 8;
    t1 = d4 | (d5 << 8) | (d6 << 16) | (d7 << 24);
}

extern "C" __global__ void p9_expand(
    const uint4* __restrict__ c03, const uint2* __restrict__ c45,
    const unsigned int* __restrict__ tail_gain, const unsigned char* __restrict__ code,
    const float* __restrict__ scale_table,
    const int M, const int nblk,
    signed char* __restrict__ out_i8, float* __restrict__ scale32)
{
    const int row_ctas = (M + blockDim.x - 1) / blockDim.x;
    const int cta = blockIdx.x;
    const int row = (cta % row_ctas) * blockDim.x + threadIdx.x;
    if (row >= M) return;
    const int blk = cta / row_ctas;
    const size_t bm = (size_t)blk * (size_t)M + (size_t)row;
    const uint4 lo = c03[bm];
    const uint2 hi = c45[bm];
    const unsigned int tg = tail_gain[bm];
    const unsigned int g16 = tg >> 16;
    unsigned int tt[6][5];
    p9_decode20(lo.x, tt[0]);
    p9_decode20(lo.y, tt[1]);
    p9_decode20(lo.z, tt[2]);
    p9_decode20(lo.w, tt[3]);
    p9_decode20(hi.x, tt[4]);
    p9_decode20(hi.y, tt[5]);
    unsigned int t0, t1;
    p9_decode8_tail(tg & 0xFFFFu, t0, t1);
    int g[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) g[k] = p9_gain_i((int)((g16 >> (2 * k)) & 3u));
    signed char* dst = out_i8 + (size_t)row * ((size_t)nblk * 128) + (size_t)blk * 128;
#pragma unroll
    for (int e = 0; e < 128; ++e) {
        int trit;
        if (e < 120) {
            const int c = e / 20, r = e % 20;
            trit = (int)((tt[c][r / 4] >> (8 * (r % 4))) & 0xFFu);
        } else if (e < 124) {
            trit = (int)((t0 >> (8 * (e - 120))) & 0xFFu);
        } else {
            trit = (int)((t1 >> (8 * (e - 124))) & 0xFFu);
        }
        dst[e] = (signed char)(g[e / 16] * (trit - 1));
    }
    const float s = scale_table[code[bm]];
    float* sdst = scale32 + (size_t)row * ((size_t)nblk * 4) + (size_t)blk * 4;
#pragma unroll
    for (int w = 0; w < 4; ++w) sdst[w] = s;
}
"#
    );

    // -- the v6 ceiling: slice + patch the in-tree source -------------------
    // (cfg'd prefill_mmq_v2 — the source const's own gate; without the
    // feature the R2 estimate prints SKIP and R1 still runs)

    /// The v6_q8 macro region only: everything through the v6tb strict
    /// instantiation, with the non-v6tb instantiations dropped (helpers +
    /// macro def + the two v6tb kernels; later families never compile).
    #[cfg(feature = "prefill_mmq_v2")]
    fn slice_v6(full: &str) -> Result<String, String> {
        const LAST: &str = "GEMM_BODY_V6_Q8(gemm_i8_mma_tm128v6tb_q8_strict, 0, 128, 16, 1, 0, 2)";
        const FIRST_INST: &str = "GEMM_BODY_V6_Q8(gemm_i8_mma_tm128v6_q8_fused";
        let end = full
            .find(LAST)
            .ok_or("v6tb strict instantiation not found")?
            + LAST.len();
        let sliced = &full[..end];
        let first = sliced
            .find(FIRST_INST)
            .ok_or("first v6_q8 instantiation not found")?;
        let mut out = String::from(&sliced[..first]);
        out.push_str("GEMM_BODY_V6_Q8(gemm_i8_mma_tm128v6tb_q8_fused, 1, 128, 16, 1, 0, 2)\n");
        out.push_str("GEMM_BODY_V6_Q8(gemm_i8_mma_tm128v6tb_q8_strict, 0, 128, 16, 1, 0, 2)\n");
        Ok(out)
    }

    /// The SWAR A stage → plain i8 load, EXACTLY the R2 shape: signature
    /// types swapped (neg_bits kept as an unused slot so the arg count holds),
    /// the register prefetch reads retargeted at the i8 tile (byte offset
    /// `(row·wpr + w4 + 4g)·32` = `row·n + (w4 + 4g)·32` — the same
    /// words_per_row / +4-per-group addressing, ×32), the store macro reads
    /// the prefetched words. Every anchor is count-verified; a miss refuses
    /// loud (never a silently half-patched kernel).
    #[cfg(feature = "prefill_mmq_v2")]
    fn patch_v6(sliced: &str) -> Result<String, String> {
        let mut s = sliced.to_string();
        let reps: &[(&str, &str, usize)] = &[
            (
                "const unsigned int* __restrict__ pos_bits",
                "const unsigned char* __restrict__ a_i8",
                1,
            ),
            (
                "const unsigned int* __restrict__ neg_bits",
                "const unsigned char* __restrict__ neg_unused",
                1,
            ),
            (
                "unsigned int pw[16 / (NWARP)];",
                "unsigned int pw[8 * (16 / (NWARP))];",
                1,
            ),
            ("unsigned int nw[16 / (NWARP)];", "unsigned int nw[1];", 1),
            (
                "pw[si] = pos_bits[a_off];",
                "v6_i8_load8(&pw[si * 8], a_i8 + (a_off * 32));",
                1,
            ),
            ("nw[si] = neg_bits[a_off];", "", 1),
            (
                "pw[si] = pos_bits[a_off + 4];",
                "v6_i8_load8(&pw[si * 8], a_i8 + ((a_off + 4) * 32));",
                1,
            ),
            ("nw[si] = neg_bits[a_off + 4];", "", 1),
            (
                "pw[si] = pos_bits[a_off + g4];",
                "v6_i8_load8(&pw[si * 8], a_i8 + ((a_off + g4) * 32));",
                1,
            ),
            ("nw[si] = neg_bits[a_off + g4];", "", 1),
            ("pw[si] & ~nw[si],", "pw + si * 8,", 3),
            ("nw[si] & ~pw[si]);", "0);", 3),
        ];
        for (from, to, want) in reps {
            let got = s.matches(from).count();
            if got != *want {
                return Err(format!("patch anchor {from:?}: {got} hits, want {want}"));
            }
            s = s.replace(from, to);
        }
        // the store macro: SWAR expansion → the prefetched i8 words verbatim
        const STORE_DEF: &str = "#define V6_A_STORE(buf, r, w4, tn, un)";
        let at = s.find(STORE_DEF).ok_or("V6_A_STORE def not found")?;
        let rest = &s[at..];
        let end_rel = rest
            .find("\n    }")
            .ok_or("V6_A_STORE body end not found")?;
        // new_macro ends at the body's last backslash-terminated line; the
        // closing "    }" comes from rest (which starts at "\n    }") — one
        // closing brace, never two (the nvrtc double-brace class the 4090
        // sanity caught).
        let new_macro = concat!(
            "#define V6_A_STORE(buf, r, w4, tn, un)                                         \\\n",
            "    _Pragma(\"unroll\")                                                          \\\n",
            "    for (int q = 0; q < 8; ++q) {                                              \\\n",
            "        (buf)[V6_A_WORD((r), (w4) * 8 + q)] = ((const unsigned int*)(tn))[q];  \\",
        );
        let mut out = String::with_capacity(s.len());
        out.push_str(&s[..at]);
        out.push_str(new_macro);
        out.push_str(&rest[end_rel..]);
        // the i8 loader, before its first use
        const WORD: &str = "#define V6_A_WORD(row, cw)";
        let wat = out.find(WORD).ok_or("V6_A_WORD not found")?;
        let helper = concat!(
            "__device__ __forceinline__ void v6_i8_load8(unsigned int dst[8], const unsigned char* base)\n",
            "{\n",
            "    const uint4 lo = *(const uint4*)(base);\n",
            "    const uint4 hi = *(const uint4*)(base + 16);\n",
            "    dst[0] = lo.x; dst[1] = lo.y; dst[2] = lo.z; dst[3] = lo.w;\n",
            "    dst[4] = hi.x; dst[5] = hi.y; dst[6] = hi.z; dst[7] = hi.w;\n",
            "}\n\n",
        );
        out.insert_str(wat, helper);
        Ok(out)
    }

    /// Both v6tb variants, patched + unpatched (the unpatched twin is the
    /// parity gate's oracle: same bitplanes in, the SWAR-expanded smem tile
    /// must equal the i8 tile's bytes, so the outputs must match bitwise).
    #[cfg(feature = "prefill_mmq_v2")]
    struct V6Variants {
        patched_fused: CudaFunction,
        patched_strict: CudaFunction,
        twin_fused: CudaFunction,
        twin_strict: CudaFunction,
    }

    #[cfg(feature = "prefill_mmq_v2")]
    fn build_v6(stream: &Arc<CudaStream>, full: &str) -> Result<V6Variants, String> {
        let sliced = slice_v6(full)?;
        let patched = patch_v6(&sliced)?;
        let mp = compile(stream, &patched)?;
        let mu = compile(stream, &sliced)?;
        Ok(V6Variants {
            patched_fused: load(&mp, "gemm_i8_mma_tm128v6tb_q8_fused")?,
            patched_strict: load(&mp, "gemm_i8_mma_tm128v6tb_q8_strict")?,
            twin_fused: load(&mu, "gemm_i8_mma_tm128v6tb_q8_fused")?,
            twin_strict: load(&mu, "gemm_i8_mma_tm128v6tb_q8_strict")?,
        })
    }

    #[cfg(feature = "prefill_mmq_v2")]
    fn v6_attr(f: &CudaFunction) -> Result<(), String> {
        f.set_attribute(
            cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            V6_SMEM as i32,
        )
        .map_err(|e| format!("v6 smem opt-in: {e}"))
    }

    /// Patched vs unpatched on equivalent data: random ternary bitplanes, the
    /// i8 tile = the SWAR expansion's exact bytes ({0, +1, −1} per column).
    /// BIT-identical outputs, or the ceiling kernel is invalid.
    #[cfg(feature = "prefill_mmq_v2")]
    fn v6_parity_gate(stream: &Arc<CudaStream>, v6: &V6Variants) -> Result<bool, String> {
        let (m, n, p) = (128usize, 256usize, 8usize);
        let wpr = n / 32;
        let groups = n / 128;
        let mut rng = TestRng::new(0x1379_00A7);
        let pos: Vec<u32> = (0..m * wpr).map(|_| rng.next_u32()).collect();
        let neg: Vec<u32> = (0..m * wpr).map(|_| rng.next_u32()).collect();
        let mut tile = vec![0i8; m * n];
        for row in 0..m {
            for w in 0..wpr {
                let (pw, nw) = (pos[row * wpr + w], neg[row * wpr + w]);
                for bit in 0..32 {
                    let v = match ((pw >> bit) & 1, (nw >> bit) & 1) {
                        (1, 0) => 1i8,
                        (0, 1) => -1,
                        _ => 0,
                    };
                    tile[row * n + w * 32 + bit] = v;
                }
            }
        }
        let gs: Vec<f32> = (0..m * groups)
            .map(|_| (rng.next_u32() % 2000) as f32 / 1000.0 + 0.1)
            .collect();
        let q_w: Vec<u32> = (0..p * (n / 4)).map(|_| rng.next_u32()).collect();
        let s_t: Vec<f32> = (0..p)
            .map(|_| (rng.next_u32() % 2000) as f32 / 1000.0 + 0.1)
            .collect();
        let d_pos = stream.clone_htod(&pos).map_err(|e| e.to_string())?;
        let d_neg = stream.clone_htod(&neg).map_err(|e| e.to_string())?;
        let d_tile = stream.clone_htod(&tile).map_err(|e| e.to_string())?;
        let d_dummy = stream.alloc_zeros::<u8>(1).map_err(|e| e.to_string())?;
        let d_gs = stream.clone_htod(&gs).map_err(|e| e.to_string())?;
        let d_qw = stream.clone_htod(&q_w).map_err(|e| e.to_string())?;
        let d_st = stream.clone_htod(&s_t).map_err(|e| e.to_string())?;
        let mut out_a = stream
            .alloc_zeros::<f32>(p * m)
            .map_err(|e| e.to_string())?;
        let mut out_b = stream
            .alloc_zeros::<f32>(p * m)
            .map_err(|e| e.to_string())?;
        let (m_i, n_i, p_i, wpr_i, groups_i) =
            (m as i32, n as i32, p as i32, wpr as i32, groups as i32);
        let cfg = LaunchConfig {
            grid_dim: ((m as u32).div_ceil(128), (p as u32).div_ceil(128), 1),
            block_dim: (512, 1, 1),
            shared_mem_bytes: V6_SMEM,
        };
        stream.synchronize().map_err(|e| e.to_string())?;
        unsafe {
            stream
                .launch_builder(&v6.twin_strict)
                .arg(&d_pos)
                .arg(&d_neg)
                .arg(&d_gs)
                .arg(&d_qw)
                .arg(&d_st)
                .arg(&mut out_a)
                .arg(&m_i)
                .arg(&n_i)
                .arg(&p_i)
                .arg(&wpr_i)
                .arg(&groups_i)
                .launch(cfg)
                .map_err(|e| e.to_string())?;
            stream
                .launch_builder(&v6.patched_strict)
                .arg(&d_tile)
                .arg(&d_dummy)
                .arg(&d_gs)
                .arg(&d_qw)
                .arg(&d_st)
                .arg(&mut out_b)
                .arg(&m_i)
                .arg(&n_i)
                .arg(&p_i)
                .arg(&wpr_i)
                .arg(&groups_i)
                .launch(cfg)
                .map_err(|e| e.to_string())?;
        }
        stream.synchronize().map_err(|e| e.to_string())?;
        let mut ha = vec![0f32; p * m];
        let mut hb = vec![0f32; p * m];
        stream
            .memcpy_dtoh(&out_a, &mut ha)
            .map_err(|e| e.to_string())?;
        stream
            .memcpy_dtoh(&out_b, &mut hb)
            .map_err(|e| e.to_string())?;
        for (a, b) in ha.iter().zip(&hb) {
            if a.to_bits() != b.to_bits() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The R2 ceiling half: the patched v6tb kernel at p = b against the
    /// expander's i8 tile (synthetic per-128 scales + q8 activations — the
    /// estimate's disclosed gaps: per-32 weight scales, ~7.25 B/slot staged
    /// bytes and the act-quantize pass are the real kernel's deltas).
    /// Device ms, median; a liveness check guards the timed window.
    #[cfg(feature = "prefill_mmq_v2")]
    #[allow(clippy::too_many_arguments)]
    fn v6_ceiling(
        stream: &Arc<CudaStream>,
        v: &V6Variants,
        d_tile: &CudaSlice<i8>,
        rows: usize,
        n: usize,
        b: usize,
        reps: usize,
        warmup: usize,
    ) -> Result<f64, String> {
        let mut rng = TestRng::new(0x1379_00C0_0000u64);
        let groups = n / 128;
        let gs: Vec<f32> = (0..rows * groups)
            .map(|_| (rng.next_u32() % 2000) as f32 / 1000.0 + 0.1)
            .collect();
        let q_w: Vec<u32> = (0..b * (n / 4)).map(|_| rng.next_u32()).collect();
        let s_t: Vec<f32> = (0..b)
            .map(|_| (rng.next_u32() % 2000) as f32 / 1000.0 + 0.1)
            .collect();
        let d_gs = stream.clone_htod(&gs).map_err(|e| e.to_string())?;
        let d_qw = stream.clone_htod(&q_w).map_err(|e| e.to_string())?;
        let d_st = stream.clone_htod(&s_t).map_err(|e| e.to_string())?;
        let d_dummy = stream.alloc_zeros::<u8>(1).map_err(|e| e.to_string())?;
        let d_o2 = stream
            .alloc_zeros::<f32>(b * rows)
            .map_err(|e| e.to_string())?;
        let (mm, nn, pp, wpr_i, groups_i) = (
            rows as i32,
            n as i32,
            b as i32,
            (n / 32) as i32,
            groups as i32,
        );
        let cfg = LaunchConfig {
            grid_dim: ((rows as u32).div_ceil(128), (b as u32).div_ceil(128), 1),
            block_dim: (512, 1, 1),
            shared_mem_bytes: V6_SMEM,
        };
        let ms = median_ms(reps, warmup, || {
            stream.synchronize().map_err(|e| e.to_string())?;
            // SAFETY: args match the patched v6tb signature (a_i8, unused neg
            // slot, per-128 scales, q_w, s_t, out, dims).
            unsafe {
                stream
                    .launch_builder(&v.patched_fused)
                    .arg(d_tile)
                    .arg(&d_dummy)
                    .arg(&d_gs)
                    .arg(&d_qw)
                    .arg(&d_st)
                    .arg(&d_o2)
                    .arg(&mm)
                    .arg(&nn)
                    .arg(&pp)
                    .arg(&wpr_i)
                    .arg(&groups_i)
                    .launch(cfg)
                    .map_err(|e| e.to_string())?;
            }
            stream.synchronize().map_err(|e| e.to_string())?;
            Ok(())
        })?;
        let head_len = b * rows.min(8);
        let mut head = vec![0f32; head_len];
        stream
            .memcpy_dtoh(&d_o2.slice(0..head_len), &mut head)
            .map_err(|e| e.to_string())?;
        if head.iter().all(|v| *v == 0.0) {
            return Err("ceiling wrote nothing — timing of absent work".to_string());
        }
        Ok(ms)
    }

    // -- per-shape device state ---------------------------------------------

    struct Planes {
        c03: CudaSlice<u32>,
        c45: CudaSlice<u32>,
        tg: CudaSlice<u32>,
        code: CudaSlice<u8>,
        scale_table: CudaSlice<f32>,
    }

    /// The driver's upload packing verbatim (uint4/uint2/tail|gain/code).
    fn upload_planes(stream: &Arc<CudaStream>, soa: &PuliT1SoaHost) -> Result<Planes, String> {
        let n = soa.rows * soa.nblk;
        let p03: Vec<u32> = (0..n * 4).map(|i| soa.c[i % 4][i / 4]).collect();
        let p45: Vec<u32> = (0..n * 2).map(|i| soa.c[4 + i % 2][i / 2]).collect();
        let ptg: Vec<u32> = (0..n)
            .map(|i| u32::from(soa.tail[i]) | u32::from(soa.gain[i]) << 16)
            .collect();
        let table: Vec<f32> = (0..=u8::MAX).map(|s| 0.02 * puli_t1_log_scale(s)).collect();
        Ok(Planes {
            c03: stream.clone_htod(&p03).map_err(|e| e.to_string())?,
            c45: stream.clone_htod(&p45).map_err(|e| e.to_string())?,
            tg: stream.clone_htod(&ptg).map_err(|e| e.to_string())?,
            code: stream
                .clone_htod(&soa.scale_code)
                .map_err(|e| e.to_string())?,
            scale_table: stream.clone_htod(&table).map_err(|e| e.to_string())?,
        })
    }

    // -- the v2 in-stage variant (T0-of-v2: the A-stage priced before the
    //    engine build, per the issue-1379 design record) -------------------

    /// The in-stage decode patch: the A-stage's SWAR bitplane loads become
    /// PULI_T1 SoA loads decoded IN-REGISTER straight into the swizzled smem
    /// tile — no materialized tile, no expander pass; the packed words stream
    /// once per chunk (the bandwidth floor). Staging reassignment: 8 units
    /// per row (6 digit planes × 5 words + 2 tail words), each thread stages
    /// unit (tid & 7) of rows (tid >> 3) + si·(NWARP·4), si < P9W_SI(NWARP).
    /// The stored bytes are the expander's exact law: byte =
    /// gain_i(seg)·(trit − 1) — so the parity gate is patched-i8 (over the
    /// expander's tile) vs this kernel, two independent byte-materialization
    /// paths over the same PULI words.
    ///
    /// Signature: the pos_bits/neg_bits slots become c03/c45; the
    /// words_per_row scalar slot becomes the tail|gain pointer (the dead
    /// a_off compiles against a local stand-in). Bare-token anchors,
    /// count-verified; a miss refuses loud (never a half-patched kernel).
    /// The stale comments stay — replacing them would need whitespace-exact
    /// multi-line anchors (the rustfmt-fragility class patch_v6 avoided).
    #[cfg(feature = "prefill_mmq_v2")]
    fn patch_v6_puli(sliced: &str) -> Result<String, String> {
        let mut s = sliced.to_string();

        // the in-register decoder + stager + the prefetch macro, inserted
        // after V6_A_WORD's def (p9w_stage_word references it)
        const HELPERS: &str = r#"
__device__ __forceinline__ void p9w_stage_word(unsigned int* buf, int row, int cw,
    unsigned int tword, unsigned int g16, int el0)
{
    unsigned int o = 0;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int el = el0 + s;
        const unsigned int gi =
            (g16 >> (8u * (unsigned)(el >> 6) + 2u * (unsigned)((el >> 4) & 3))) & 3u;
        const unsigned int gb = (0x4A382B1Fu >> (gi << 3)) & 0xFFu;
        const unsigned int digit = (tword >> (8u * (unsigned)s)) & 0xFFu;
        o |= ((((digit + 0xFFu) * gb) & 0xFFu) << (8u * (unsigned)s));
    }
    buf[V6_A_WORD(row, cw)] = o;
}

__device__ __forceinline__ void p9w_stage_unit(unsigned int* buf, int row, int unit,
    unsigned int pc, unsigned int pt, unsigned int g16)
{
    if (unit < 6) {
        unsigned int qe = pc & 0x00FF00FFu;
        unsigned int qo = (pc >> 8) & 0x00FF00FFu;
        unsigned int t[5];
#pragma unroll
        for (int l = 0; l < 5; ++l) {
            const unsigned int p0 = qe * 3u;
            const unsigned int p1 = qo * 3u;
            t[l] = ((p0 >> 8) & 0x00030003u) | (p1 & 0x03000300u);
            if (l < 4) { qe = p0 & 0x00FF00FFu; qo = p1 & 0x00FF00FFu; }
        }
#pragma unroll
        for (int j = 0; j < 5; ++j)
            p9w_stage_word(buf, row, 5 * unit + j, t[j], g16, 20 * unit + 4 * j);
    } else {
        unsigned int q0 = pt & 0xFFu;
        unsigned int q1 = (pt >> 8) & 0xFFu;
        unsigned int t0 = 0u, t1 = 0u;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const unsigned int p0 = q0 * 3u;
            const unsigned int p1 = q1 * 3u;
            const unsigned int d0 = p0 >> 8;
            const unsigned int d1 = p1 >> 8;
            if (r < 2) {
                t0 |= (d0 << (8u * (unsigned)(2 * r))) | (d1 << (8u * (unsigned)(2 * r + 1)));
            } else {
                const int r2 = r - 2;
                t1 |= (d0 << (8u * (unsigned)(2 * r2))) | (d1 << (8u * (unsigned)(2 * r2 + 1)));
            }
            q0 = p0 & 0xFFu;
            q1 = p1 & 0xFFu;
        }
        if (unit == 6) p9w_stage_word(buf, row, 30, t0, g16, 120);
        else p9w_stage_word(buf, row, 31, t1, g16, 124);
    }
}

// staging-slot count per thread (rows 0..127 covered over the si passes) and
// the PULI staging prefetch for group (G): tail, gain and this thread's unit
// plane word. NW is the caller's NWARP passed as an ARGUMENT — a nested
// macro's body cannot reference the OUTER macro's parameter (its expansion
// happens after the outer substitution, the nvrtc "identifier NWARP is
// undefined" x6 trap this patch's first rig run caught); the call sites
// spell P9W_PREFETCH(NWARP, G) so the outer expansion substitutes the token
// before the nested one expands. Expands at the call site inside the kernel
// body (tid / si / m / blk_rows / pc / pt / pg / c03 / c45 / tg in scope).
#define P9W_SI(nw) (1024 / ((nw) * 32))
#define P9W_PREFETCH(NW, G)                                                    \
    do {                                                                       \
        const int prow = (tid >> 3) + si * ((NW) * 4);                         \
        const int prow_eff = (blk_rows + prow < m) ? blk_rows + prow : m - 1;  \
        const long pbm = (long)(G) * m + prow_eff;                             \
        const unsigned int ptw = tg[pbm];                                      \
        pt[si] = ptw & 0xFFFFu;                                                \
        pg[si] = ptw >> 16;                                                    \
        const int pu = tid & 7;                                                \
        pc[si] = (pu < 4) ? c03[pbm * 4 + pu]                                  \
                          : ((pu < 6) ? c45[pbm * 2 + (pu - 4)] : 0u);         \
    } while (0)
"#;
        const WORD_BODY: &str =
            "    ((row) * 32 + (((cw) & 3) | (((((cw) >> 2) + (row)) & 7) << 2)))";
        {
            let got = s.matches(WORD_BODY).count();
            if got != 1 {
                return Err(format!("patch anchor V6_A_WORD body: {got} hits, want 1"));
            }
        }
        let reps: &[(&str, &str, usize)] = &[
            // signature: the two bitplane slots become the SoA planes; the
            // words_per_row scalar slot becomes the tail|gain pointer
            (
                "const unsigned int* __restrict__ pos_bits",
                "const unsigned int* __restrict__ c03",
                1,
            ),
            (
                "const unsigned int* __restrict__ neg_bits",
                "const unsigned int* __restrict__ c45",
                1,
            ),
            (
                "int words_per_row, int groups_per_row)",
                "const unsigned int* __restrict__ tg, int groups_per_row)",
                1,
            ),
            // register file: one (plane | tail | gain) triple per slot; the
            // dead a_off keeps compiling against a local stand-in
            (
                "unsigned int pw[16 / (NWARP)];",
                concat!(
                    "unsigned int pc[P9W_SI(NWARP)];                              \\\n",
                    "    unsigned int pt[P9W_SI(NWARP)];                              \\\n",
                    "    unsigned int pg[P9W_SI(NWARP)];                              \\\n",
                    "    const int words_per_row = 0;"
                ),
                1,
            ),
            ("unsigned int nw[16 / (NWARP)];", "", 1),
            // staging geometry: the unit/row slot mapping (6 A-stage loops)
            (
                "for (int si = 0; si < (16 / (NWARP)); ++si) {",
                "for (int si = 0; si < P9W_SI(NWARP); ++si) {",
                6,
            ),
            (
                "const int row = a_r0 + si * ((NWARP) * 8);",
                "const int row = (tid >> 3) + si * ((NWARP) * 4);",
                6,
            ),
            // prefetch loads → the PULI loads (grp 0 / grp 1 / grp+2); NWARP
            // rides as P9W_PREFETCH's own argument (the nested-macro
            // parameter-capture trap: a nested macro's body cannot reference
            // the outer macro's parameter)
            ("pw[si] = pos_bits[a_off];", "P9W_PREFETCH(NWARP, 0);", 1),
            ("nw[si] = neg_bits[a_off];", "", 1),
            (
                "pw[si] = pos_bits[a_off + 4];",
                "P9W_PREFETCH(NWARP, 1);",
                1,
            ),
            ("nw[si] = neg_bits[a_off + 4];", "", 1),
            (
                "pw[si] = pos_bits[a_off + g4];",
                "P9W_PREFETCH(NWARP, (grp + 2));",
                1,
            ),
            ("nw[si] = neg_bits[a_off + g4];", "", 1),
            // store sites, order matters: the prologue's single-line text
            // first (its wrapped a_buf0 prefix would double-match), then the
            // two wrapped first-lines, then the two shared continuations
            (
                "V6_A_STORE(a_buf0, row, a_w4, pw[si] & ~nw[si], nw[si] & ~pw[si]);",
                "p9w_stage_unit(a_buf0, row, (tid & 7), pc[si], pt[si], pg[si]);",
                1,
            ),
            (
                "V6_A_STORE(nabuf, row, a_w4, pw[si] & ~nw[si],",
                "p9w_stage_unit(nabuf, row, (tid & 7), pc[si], pt[si],",
                1,
            ),
            (
                "V6_A_STORE(a_buf0, row, a_w4, pw[si] & ~nw[si],",
                "p9w_stage_unit(a_buf0, row, (tid & 7), pc[si], pt[si],",
                1,
            ),
            ("nw[si] & ~pw[si]);", "pg[si]);", 2),
        ];
        for (from, to, want) in reps {
            let got = s.matches(from).count();
            if got != *want {
                return Err(format!("patch anchor {from:?}: {got} hits, want {want}"));
            }
            s = s.replace(from, to);
        }
        // the helpers ride in after V6_A_WORD's def
        s = s.replacen(WORD_BODY, &format!("{WORD_BODY}\n{HELPERS}"), 1);
        Ok(s)
    }

    /// The puli variant: sliced source, puli-patched, nvrtc'd; the fused
    /// instantiation is the timing arm (strict compiles in the same module
    /// but is not loaded — the probe's gates run fused).
    #[cfg(feature = "prefill_mmq_v2")]
    fn build_puli_variants(stream: &Arc<CudaStream>, full: &str) -> Result<CudaFunction, String> {
        let sliced = slice_v6(full)?;
        let patched = patch_v6_puli(&sliced)?;
        let module = compile(stream, &patched)?;
        load(&module, "gemm_i8_mma_tm128v6tb_q8_fused")
    }

    /// In-stage vs i8-load over the SAME PULI words: the expander
    /// materializes the i8 tile the i8-load kernel reads; the puli kernel
    /// decodes the packed words in-register — both must write the same smem
    /// bytes, so the outputs must match bitwise. Liveness guarded.
    #[cfg(feature = "prefill_mmq_v2")]
    fn puli_parity_gate(
        stream: &Arc<CudaStream>,
        puli_fused: &CudaFunction,
        i8_fused: &CudaFunction,
    ) -> Result<bool, String> {
        let shape = ShapeDef {
            name: "puli_gate_tiny",
            rows: 128,
            k: 256,
        };
        let nblk = shape.k / PULI_T1_BLOCK_SIZE;
        let soa = soa_for(&shape, 0x1379_00E0);
        let planes = upload_planes(stream, &soa)?;
        let exp_fn = compile(stream, P9_EXPAND_SRC).and_then(|m| load(&m, "p9_expand"))?;
        let mut d_tile = stream
            .alloc_zeros::<i8>(shape.rows * shape.k)
            .map_err(|e| e.to_string())?;
        let mut d_s32 = stream
            .alloc_zeros::<f32>(shape.rows * nblk * 4)
            .map_err(|e| e.to_string())?;
        let (m, n, p) = (shape.rows, shape.k, 8usize);
        let groups = n / 128;
        let mut rng = TestRng::new(0x1379_00E1);
        let gs: Vec<f32> = (0..m * groups)
            .map(|_| (rng.next_u32() % 2000) as f32 / 1000.0 + 0.1)
            .collect();
        let q_w: Vec<u32> = (0..p * (n / 4)).map(|_| rng.next_u32()).collect();
        let s_t: Vec<f32> = (0..p)
            .map(|_| (rng.next_u32() % 2000) as f32 / 1000.0 + 0.1)
            .collect();
        let d_gs = stream.clone_htod(&gs).map_err(|e| e.to_string())?;
        let d_qw = stream.clone_htod(&q_w).map_err(|e| e.to_string())?;
        let d_st = stream.clone_htod(&s_t).map_err(|e| e.to_string())?;
        let d_dummy = stream.alloc_zeros::<u8>(1).map_err(|e| e.to_string())?;
        let mut out_a = stream
            .alloc_zeros::<f32>(p * m)
            .map_err(|e| e.to_string())?;
        let mut out_b = stream
            .alloc_zeros::<f32>(p * m)
            .map_err(|e| e.to_string())?;
        let (m_i, n_i, p_i, wpr_i, groups_i, nblk_i) = (
            m as i32,
            n as i32,
            p as i32,
            (n / 32) as i32,
            groups as i32,
            nblk as i32,
        );
        let exp_grid = LaunchConfig {
            grid_dim: ((m as u32).div_ceil(CTA) * nblk as u32, 1, 1),
            block_dim: (CTA, 1, 1),
            shared_mem_bytes: 0,
        };
        let cfg = LaunchConfig {
            grid_dim: ((m as u32).div_ceil(128), (p as u32).div_ceil(128), 1),
            block_dim: (512, 1, 1),
            shared_mem_bytes: V6_SMEM,
        };
        stream.synchronize().map_err(|e| e.to_string())?;
        // SAFETY: each launch's args match its kernel's signature; the
        // buffers hold the uploaded inputs and the outputs.
        unsafe {
            stream
                .launch_builder(&exp_fn)
                .arg(&planes.c03)
                .arg(&planes.c45)
                .arg(&planes.tg)
                .arg(&planes.code)
                .arg(&planes.scale_table)
                .arg(&m_i)
                .arg(&nblk_i)
                .arg(&mut d_tile)
                .arg(&mut d_s32)
                .launch(exp_grid)
                .map_err(|e| e.to_string())?;
            stream
                .launch_builder(i8_fused)
                .arg(&d_tile)
                .arg(&d_dummy)
                .arg(&d_gs)
                .arg(&d_qw)
                .arg(&d_st)
                .arg(&mut out_a)
                .arg(&m_i)
                .arg(&n_i)
                .arg(&p_i)
                .arg(&wpr_i)
                .arg(&groups_i)
                .launch(cfg)
                .map_err(|e| e.to_string())?;
            stream
                .launch_builder(puli_fused)
                .arg(&planes.c03)
                .arg(&planes.c45)
                .arg(&d_gs)
                .arg(&d_qw)
                .arg(&d_st)
                .arg(&mut out_b)
                .arg(&m_i)
                .arg(&n_i)
                .arg(&p_i)
                .arg(&planes.tg)
                .arg(&groups_i)
                .launch(cfg)
                .map_err(|e| e.to_string())?;
        }
        stream.synchronize().map_err(|e| e.to_string())?;
        let mut ha = vec![0f32; p * m];
        let mut hb = vec![0f32; p * m];
        stream
            .memcpy_dtoh(&out_a, &mut ha)
            .map_err(|e| e.to_string())?;
        stream
            .memcpy_dtoh(&out_b, &mut hb)
            .map_err(|e| e.to_string())?;
        if ha.iter().all(|v| *v == 0.0) && hb.iter().all(|v| *v == 0.0) {
            return Err("puli gate wrote nothing — both outputs zero".to_string());
        }
        for (a, b) in ha.iter().zip(&hb) {
            if a.to_bits() != b.to_bits() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The puli variant's device ms at p = b (the v2 A-stage priced end to
    /// end: packed streams + in-register decode + the v6 fold). Liveness
    /// guarded.
    #[cfg(feature = "prefill_mmq_v2")]
    #[allow(clippy::too_many_arguments)]
    fn puli_time(
        stream: &Arc<CudaStream>,
        f: &CudaFunction,
        planes: &Planes,
        rows: usize,
        n: usize,
        b: usize,
        reps: usize,
        warmup: usize,
    ) -> Result<f64, String> {
        let mut rng = TestRng::new(0x1379_00C0_0000u64);
        let groups = n / 128;
        let gs: Vec<f32> = (0..rows * groups)
            .map(|_| (rng.next_u32() % 2000) as f32 / 1000.0 + 0.1)
            .collect();
        let q_w: Vec<u32> = (0..b * (n / 4)).map(|_| rng.next_u32()).collect();
        let s_t: Vec<f32> = (0..b)
            .map(|_| (rng.next_u32() % 2000) as f32 / 1000.0 + 0.1)
            .collect();
        let d_gs = stream.clone_htod(&gs).map_err(|e| e.to_string())?;
        let d_qw = stream.clone_htod(&q_w).map_err(|e| e.to_string())?;
        let d_st = stream.clone_htod(&s_t).map_err(|e| e.to_string())?;
        let mut d_o = stream
            .alloc_zeros::<f32>(b * rows)
            .map_err(|e| e.to_string())?;
        let (mm, nn, pp, groups_i) = (rows as i32, n as i32, b as i32, groups as i32);
        let cfg = LaunchConfig {
            grid_dim: ((rows as u32).div_ceil(128), (b as u32).div_ceil(128), 1),
            block_dim: (512, 1, 1),
            shared_mem_bytes: V6_SMEM,
        };
        let ms = median_ms(reps, warmup, || {
            stream.synchronize().map_err(|e| e.to_string())?;
            // SAFETY: args match the puli-patched v6tb signature (c03, c45,
            // tg, per-128 scales, q_w, s_t, out, dims).
            unsafe {
                stream
                    .launch_builder(f)
                    .arg(&planes.c03)
                    .arg(&planes.c45)
                    .arg(&d_gs)
                    .arg(&d_qw)
                    .arg(&d_st)
                    .arg(&mut d_o)
                    .arg(&mm)
                    .arg(&nn)
                    .arg(&pp)
                    .arg(&planes.tg)
                    .arg(&groups_i)
                    .launch(cfg)
                    .map_err(|e| e.to_string())?;
            }
            stream.synchronize().map_err(|e| e.to_string())?;
            Ok(())
        })?;
        let head_len = b * rows.min(8);
        let mut head = vec![0f32; head_len];
        stream
            .memcpy_dtoh(&d_o.slice(0..head_len), &mut head)
            .map_err(|e| e.to_string())?;
        if head.iter().all(|v| *v == 0.0) {
            return Err("puli wrote nothing — timing of absent work".to_string());
        }
        Ok(ms)
    }

    struct Bcol {
        quantize: CudaFunction,
        partial: CudaFunction,
        fold: CudaFunction,
        register_accs: bool,
    }

    fn compile_bcol(stream: &Arc<CudaStream>, b: usize) -> Result<Bcol, String> {
        let full = bcol_src(b, "unroll");
        match compile(stream, &full) {
            Ok(m) => Ok(Bcol {
                quantize: load(&m, "p9_quantize_b")?,
                partial: load(&m, "p9_bcol_partial")?,
                fold: load(&m, "p9_bcol_fold")?,
                register_accs: true,
            }),
            Err(e) => {
                let narrow = compile(stream, &bcol_src(b, "unroll 1"))
                    .map_err(|e2| format!("bcol B={b}: full [{e}] / unroll1 [{e2}]"))?;
                Ok(Bcol {
                    quantize: load(&narrow, "p9_quantize_b")?,
                    partial: load(&narrow, "p9_bcol_partial")?,
                    fold: load(&narrow, "p9_bcol_fold")?,
                    register_accs: false,
                })
            }
        }
    }

    /// The host mirror of the expander over sampled rows: every byte of the
    /// sampled rows' every block, plus the four scales per block.
    fn expander_mirror(
        soa: &PuliT1SoaHost,
        row: usize,
        blk: usize,
    ) -> Result<([i8; 128], [f32; 4]), String> {
        let bm = blk * soa.rows + row;
        let mut t: [[u32; 5]; 6] = [[0; 5]; 6];
        for (c, tc) in t.iter_mut().enumerate() {
            *tc = decode20_swar(soa.c[c][bm]);
        }
        let (t0, t1) = decode8_tail(soa.tail[bm]);
        let g16 = u32::from(soa.gain[bm]);
        let g: [i32; 8] = std::array::from_fn(|k| gain_i((g16 >> (2 * k)) & 3));
        let mut bytes = [0i8; 128];
        for (e, slot) in bytes.iter_mut().enumerate() {
            let trit: u32 = if e < 120 {
                let (c, r) = (e / 20, e % 20);
                (t[c][r / 4] >> (8 * (r % 4))) & 0xFF
            } else if e < 124 {
                (t0 >> (8 * (e - 120))) & 0xFF
            } else {
                (t1 >> (8 * (e - 124))) & 0xFF
            };
            *slot = (g[e / 16] * (trit as i32 - 1)) as i8;
        }
        Ok((bytes, [soa.bscale[bm]; 4]))
    }

    pub fn run(sanity: bool) {
        let (reps, warmup) = if sanity { (1, 0) } else { (REPS, WARMUP) };
        let tag = if sanity { "sanity" } else { "timing" };
        println!("[i1379-t0] box: CUDA arm, posture {tag}, reps {reps} (+{warmup} warmup), median");

        // host-only preflight: the patches' anchors are count-verified
        // against the source const BEFORE any CUDA work — fails fast off the
        // rig too, never a half-patched kernel on the device
        #[cfg(feature = "prefill_mmq_v2")]
        {
            let sliced =
                match slice_v6(riir_infer_gpu::gemm_ternary_i8_mma_v6_src::GEMM_MMQ_V2_CUDA_SRC) {
                    Ok(sl) => sl,
                    Err(e) => {
                        println!("[i1379-t0] v6 slice preflight FAILED: {e}");
                        return;
                    }
                };
            if let Err(e) = patch_v6(&sliced) {
                println!("[i1379-t0] v6 patch preflight FAILED: {e}");
                return;
            }
            if let Err(e) = patch_v6_puli(&sliced) {
                println!("[i1379-t0] v2 patch preflight FAILED: {e}");
                return;
            }
            println!("[i1379-t0] patch preflight: v6 + v2 anchors OK");
        }

        let ctx = CudaContext::new(0).expect("cuda init");
        // SAFETY: the probe's buffers all live on this one stream, which
        // orders every use (the shipped driver's posture, verbatim rationale).
        unsafe { ctx.disable_event_tracking() };
        let stream = Arc::new(ctx.new_stream().expect("stream"));

        // the R2 ceiling needs the v6 source: preflight the patch + parity ONCE.
        // A gate failure or missing feature degrades to SKIP — R1 still runs.
        #[cfg(feature = "prefill_mmq_v2")]
        let v6: Option<V6Variants> = match build_v6(
            &stream,
            riir_infer_gpu::gemm_ternary_i8_mma_v6_src::GEMM_MMQ_V2_CUDA_SRC,
        ) {
            Ok(v) => {
                let mut ok = true;
                for f in [
                    &v.patched_fused,
                    &v.patched_strict,
                    &v.twin_fused,
                    &v.twin_strict,
                ] {
                    if let Err(e) = v6_attr(f) {
                        println!("[i1379-t0] v6 ceiling SKIP: {e}");
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    None
                } else {
                    match v6_parity_gate(&stream, &v) {
                        Ok(true) => {
                            println!(
                                "[i1379-t0] v6 ceiling: patch anchors OK, parity gate bits=OK"
                            );
                            Some(v)
                        }
                        Ok(false) => {
                            println!(
                                "[i1379-t0] v6 ceiling: parity gate FAILED (patched != twin) — R2 estimate INVALID"
                            );
                            None
                        }
                        Err(e) => {
                            println!("[i1379-t0] v6 ceiling: parity gate error: {e}");
                            None
                        }
                    }
                }
            }
            Err(e) => {
                println!("[i1379-t0] v6 ceiling SKIP: {e}");
                None
            }
        };

        // the v2 in-stage variant: slice + puli patch + parity gate vs the
        // i8-load kernel over the expander's tile (T0-of-v2: priced before
        // the engine build; a gate failure degrades to SKIP — R1 still runs)
        #[cfg(feature = "prefill_mmq_v2")]
        let puli_fused: Option<CudaFunction> = match build_puli_variants(
            &stream,
            riir_infer_gpu::gemm_ternary_i8_mma_v6_src::GEMM_MMQ_V2_CUDA_SRC,
        ) {
            Ok(pf) => {
                if let Err(e) = v6_attr(&pf) {
                    println!("[i1379-t0] v2 in-stage SKIP: {e}");
                    None
                } else {
                    Some(pf)
                }
            }
            Err(e) => {
                println!("[i1379-t0] v2 in-stage SKIP: {e}");
                None
            }
        };
        // the gate needs the i8-load twin (v6.patched_fused): two independent
        // byte-materialization paths over the same PULI words must agree
        // bitwise, or the in-stage pricing is invalid
        #[cfg(feature = "prefill_mmq_v2")]
        let puli_gate_ok: bool = match (&puli_fused, &v6) {
            (Some(pf), Some(v)) => match puli_parity_gate(&stream, pf, &v.patched_fused) {
                Ok(true) => {
                    println!("[i1379-t0] v2 in-stage: patch anchors OK, parity gate bits=OK");
                    true
                }
                Ok(false) => {
                    println!(
                        "[i1379-t0] v2 in-stage: parity gate FAILED (in-stage != i8-load) — v2 pricing INVALID"
                    );
                    false
                }
                Err(e) => {
                    println!("[i1379-t0] v2 in-stage: parity gate error: {e}");
                    false
                }
            },
            _ => {
                println!(
                    "[i1379-t0] v2 in-stage: parity gate unavailable ({}) — pricing SKIP",
                    if v6.is_none() {
                        "no v6 i8 twin"
                    } else {
                        "no puli kernel"
                    }
                );
                false
            }
        };
        #[cfg(feature = "prefill_mmq_v2")]
        let puli_fused: Option<CudaFunction> = if puli_gate_ok { puli_fused } else { None };

        // the PULI_T1 → i8 expander: compiled once, shape args runtime
        let exp_fn = match compile(&stream, P9_EXPAND_SRC).and_then(|m| load(&m, "p9_expand")) {
            Ok(f) => f,
            Err(e) => {
                println!("[i1379-t0] expander compile FAILED: {e}");
                return;
            }
        };

        // the B-column kernels: compiled once per B (shape args runtime), so
        // the spill disclosure prints once, never per shape
        let mut bcols: Vec<Bcol> = Vec::new();
        for &b in BS.iter() {
            match compile_bcol(&stream, b) {
                Ok(bc) => bcols.push(bc),
                Err(e) => {
                    println!("[i1379-t0] R1 compile FAILED (B={b}): {e}");
                    return;
                }
            }
        }
        for (bi, bc) in bcols.iter().enumerate() {
            if !bc.register_accs {
                println!(
                    "[i1379-t0] note: B={} acc registers spilled to local memory (full-unroll compile refused) — the honest spill cost",
                    BS[bi]
                );
            }
        }

        let mut roll_base = vec![0f64; BS.len()];
        let mut roll_r1 = vec![0f64; BS.len()];
        let mut roll_est = vec![0f64; BS.len()];
        let mut roll_est_n = vec![0usize; BS.len()];
        let mut r1_best: Option<(f64, String, usize)> = None;
        let mut r1_valid = true;
        let mut r2_best: Option<(f64, String, usize)> = None;
        let mut r2_valid = true;
        #[cfg(feature = "prefill_mmq_v2")]
        let mut roll_v2 = vec![0f64; BS.len()];
        #[cfg(feature = "prefill_mmq_v2")]
        let mut roll_v2_n = vec![0usize; BS.len()];
        #[cfg(feature = "prefill_mmq_v2")]
        let mut r1_shape128 = vec![0f64; SHAPES.len()];
        #[cfg(feature = "prefill_mmq_v2")]
        let mut v2_shape128 = vec![0f64; SHAPES.len()];

        for (si, shape) in SHAPES.iter().enumerate() {
            let nblk = shape.k / PULI_T1_BLOCK_SIZE;
            let chunk = chunk_blocks_for(shape.rows, nblk);
            let soa = soa_for(shape, 0x1379_00A0_0000u64 + si as u64);
            let chunks = nblk.div_ceil(chunk);
            println!(
                "[i1379-t0] === {} rows={} k={} nblk={} chunk={} ===",
                shape.name, shape.rows, shape.k, nblk, chunk
            );

            let mut gemm = match PuliT1GemmCudaRaw::new() {
                Ok(g) => g,
                Err(e) => {
                    println!("[i1379-t0] baseline driver init FAILED: {e}");
                    return;
                }
            };
            let idx = match gemm.upload(&soa) {
                Ok(i) => i,
                Err(e) => {
                    println!("[i1379-t0] baseline upload FAILED: {e}");
                    return;
                }
            };
            let planes = match upload_planes(&stream, &soa) {
                Ok(p) => p,
                Err(e) => {
                    println!("[i1379-t0] plane upload FAILED: {e}");
                    return;
                }
            };

            // the expander: B-independent, once per shape
            let m_i = shape.rows as i32;
            let nblk_i = nblk as i32;
            let tile_len = shape.rows * shape.k;
            let mut d_tile = match stream.alloc_zeros::<i8>(tile_len) {
                Ok(t) => t,
                Err(e) => {
                    println!("[i1379-t0] tile alloc FAILED: {e}");
                    return;
                }
            };
            let mut d_s32 = match stream.alloc_zeros::<f32>(shape.rows * nblk * 4) {
                Ok(s) => s,
                Err(e) => {
                    println!("[i1379-t0] scale32 alloc FAILED: {e}");
                    return;
                }
            };
            let row_ctas = (shape.rows as u32).div_ceil(CTA);
            let exp_grid = LaunchConfig {
                grid_dim: (row_ctas * nblk as u32, 1, 1),
                block_dim: (CTA, 1, 1),
                shared_mem_bytes: 0,
            };
            let expand_ms = match median_ms(reps, warmup, || {
                stream.synchronize().map_err(|e| e.to_string())?;
                // SAFETY: args match p9_expand's signature; the buffers hold
                // the planes (upload_planes) and the outputs.
                unsafe {
                    stream
                        .launch_builder(&exp_fn)
                        .arg(&planes.c03)
                        .arg(&planes.c45)
                        .arg(&planes.tg)
                        .arg(&planes.code)
                        .arg(&planes.scale_table)
                        .arg(&m_i)
                        .arg(&nblk_i)
                        .arg(&mut d_tile)
                        .arg(&mut d_s32)
                        .launch(exp_grid)
                        .map_err(|e| e.to_string())?;
                }
                stream.synchronize().map_err(|e| e.to_string())?;
                Ok(())
            }) {
                Ok(ms) => ms,
                Err(e) => {
                    println!("[i1379-t0] expander FAILED: {e}");
                    return;
                }
            };

            // expander parity: the first min(rows, 4) rows, every block
            let sample_rows = shape.rows.min(4);
            let mut tile_host = vec![0i8; sample_rows * shape.k];
            let mut s32_host = vec![0f32; sample_rows * nblk * 4];
            let tile_bytes = sample_rows * shape.k;
            let tile_head = d_tile.slice(0..tile_bytes);
            let s32_head = d_s32.slice(0..sample_rows * nblk * 4);
            let exp_parity = (|| -> Result<bool, String> {
                stream
                    .memcpy_dtoh(&tile_head, &mut tile_host)
                    .map_err(|e| e.to_string())?;
                stream
                    .memcpy_dtoh(&s32_head, &mut s32_host)
                    .map_err(|e| e.to_string())?;
                for row in 0..sample_rows {
                    for blk in 0..nblk {
                        let (want, scales) = expander_mirror(&soa, row, blk)?;
                        let at = row * shape.k + blk * 128;
                        if tile_host[at..at + 128] != want {
                            return Ok(false);
                        }
                        for w in 0..4 {
                            let got = s32_host[row * nblk * 4 + blk * 4 + w];
                            if got.to_bits() != scales[w].to_bits() {
                                return Ok(false);
                            }
                        }
                    }
                }
                Ok(true)
            })()
            .unwrap_or_else(|e| {
                println!("[i1379-t0] expander parity error: {e}");
                false
            });
            println!(
                "[i1379-t0]   expand {:7.3} ms (parity {})",
                expand_ms,
                if exp_parity {
                    "OK"
                } else {
                    "FAIL — R2 INVALID"
                }
            );
            if !exp_parity {
                r2_valid = false;
            }

            for (bi, &b) in BS.iter().enumerate() {
                let (x, ref_aux) = acts_for(
                    shape,
                    b,
                    0x1379_00B0_0000u64 + (si as u64) * 256 + bi as u64,
                );
                let k = shape.k;
                let x_rows: Vec<&[f32]> = (0..b).map(|i| &x[i * k..(i + 1) * k]).collect();

                // -- baseline: B singles through the SHIPPED driver (Graph) --
                let mut outs: Vec<Vec<f32>> = (0..b).map(|_| vec![0f32; shape.rows]).collect();
                let mut walls = Vec::new();
                for _ in 0..warmup + reps {
                    let mut calls: Vec<GemvCall> = x_rows
                        .iter()
                        .zip(outs.iter_mut())
                        .map(|(xb, out)| GemvCall {
                            weight: idx,
                            x: xb,
                            out,
                            ref_aux: Some(&ref_aux),
                        })
                        .collect();
                    match gemm.gemv_batch_via(Submit::Graph, &[b], &mut calls) {
                        Ok(d) => walls.push(d.as_secs_f64() * 1e3),
                        Err(e) => {
                            println!("[i1379-t0] baseline batch FAILED: {e}");
                            return;
                        }
                    }
                }
                let base_ms = median(walls[warmup..].to_vec());
                if outs.iter().all(|o| o.iter().all(|v| *v == 0.0)) {
                    println!("[i1379-t0] baseline wrote nothing — timing of absent work");
                    return;
                }

                // -- R1: the B-column kernel (compiled once per B) --
                let bcol = &bcols[bi];
                let mut d_x = stream.clone_htod(&x).map_err(|e| e.to_string()).expect("x");
                let mut d_q = stream
                    .alloc_zeros::<u32>(b * nblk * 32)
                    .map_err(|e| e.to_string())
                    .expect("q");
                let mut d_ssum = stream
                    .alloc_zeros::<i16>(b * nblk * 8)
                    .map_err(|e| e.to_string())
                    .expect("ssum");
                // one f32 per WINDOW: 4 windows per block × b·nblk blocks —
                // the writer/reader index (b·nblk + blk)·4 + ww; the earlier
                // b*nblk alloc made rows past b = buffer/(4·nblk) write and
                // read out of bounds (the B=128 boundary at b=32, B=32 at b=8
                // — the parity-diagnosis job's decisive signature).
                let mut d_d = stream
                    .alloc_zeros::<f32>(b * nblk * 4)
                    .map_err(|e| e.to_string())
                    .expect("d");
                let mut d_partial = stream
                    .alloc_zeros::<f32>(chunks * shape.rows * b)
                    .map_err(|e| e.to_string())
                    .expect("partial");
                let mut d_out = stream
                    .alloc_zeros::<f32>(b * shape.rows)
                    .map_err(|e| e.to_string())
                    .expect("out");
                let mut d_ref = stream
                    .clone_htod(&ref_aux)
                    .map_err(|e| e.to_string())
                    .expect("ref");
                let qz_grid = LaunchConfig {
                    grid_dim: ((4 * nblk as u32).div_ceil(CTA), 1, 1),
                    block_dim: (CTA, 1, 1),
                    shared_mem_bytes: 0,
                };
                let part_grid = LaunchConfig {
                    grid_dim: (row_ctas * chunks as u32, 1, 1),
                    block_dim: (CTA, 1, 1),
                    shared_mem_bytes: 0,
                };
                let fold_grid = LaunchConfig {
                    grid_dim: ((shape.rows as u32).div_ceil(CTA), 1, 1),
                    block_dim: (CTA, 1, 1),
                    shared_mem_bytes: 0,
                };
                let (b_i, k_i) = (b as i32, k as i32);
                let r1_ms = match median_ms(reps, warmup, || {
                    stream.synchronize().map_err(|e| e.to_string())?;
                    // SAFETY: args match the p9 kernels' signatures; the
                    // buffers hold the uploaded inputs and the outputs.
                    unsafe {
                        stream
                            .launch_builder(&bcol.quantize)
                            .arg(&d_x)
                            .arg(&mut d_q)
                            .arg(&mut d_ssum)
                            .arg(&mut d_d)
                            .arg(&k_i)
                            .arg(&nblk_i)
                            .arg(&b_i)
                            .launch(qz_grid)
                            .map_err(|e| e.to_string())?;
                        stream
                            .launch_builder(&bcol.partial)
                            .arg(&planes.c03)
                            .arg(&planes.c45)
                            .arg(&planes.tg)
                            .arg(&planes.code)
                            .arg(&planes.scale_table)
                            .arg(&d_q)
                            .arg(&d_ssum)
                            .arg(&d_d)
                            .arg(&mut d_partial)
                            .arg(&m_i)
                            .arg(&nblk_i)
                            .arg(&(chunk as i32))
                            .launch(part_grid)
                            .map_err(|e| e.to_string())?;
                        stream
                            .launch_builder(&bcol.fold)
                            .arg(&d_partial)
                            .arg(&d_ref)
                            .arg(&mut d_out)
                            .arg(&m_i)
                            .arg(&nblk_i)
                            .arg(&(chunk as i32))
                            .launch(fold_grid)
                            .map_err(|e| e.to_string())?;
                    }
                    stream.synchronize().map_err(|e| e.to_string())?;
                    Ok(())
                }) {
                    Ok(ms) => ms,
                    Err(e) => {
                        println!("[i1379-t0] R1 run FAILED: {e}");
                        return;
                    }
                };

                // R1 parity: bit-identical per (b, row); on failure print the
                // first mismatches + a 3-way host-mirror check (baseline vs
                // mirror, R1 vs mirror) so the divergence names its own side
                let mut got = vec![0f32; b * shape.rows];
                stream.memcpy_dtoh(&d_out, &mut got).expect("R1 readback");
                let mut fails = 0usize;
                let mut first_fail: Option<(usize, usize, u32, u32)> = None;
                for i in 0..b {
                    for row in 0..shape.rows {
                        if got[i * shape.rows + row].to_bits() != outs[i][row].to_bits() {
                            fails += 1;
                            if first_fail.is_none() {
                                first_fail = Some((
                                    i,
                                    row,
                                    got[i * shape.rows + row].to_bits(),
                                    outs[i][row].to_bits(),
                                ));
                            }
                        }
                    }
                }
                let r1_parity = fails == 0;
                if !r1_parity {
                    r1_valid = false;
                    let (fb, frow, gb, wb) = first_fail.unwrap();
                    println!(
                        "[i1379-t0]   R1 PARITY: {fails}/{} mismatched; first (b={fb}, row={frow}): got {gb:#x} = {} | want {wb:#x} = {}",
                        shape.rows,
                        f32::from_bits(gb),
                        f32::from_bits(wb)
                    );
                }
                for &(bi2, row) in &[
                    (0usize, 0usize),
                    (0, shape.rows / 2),
                    (b - 1, shape.rows / 2),
                ] {
                    let (q, d_bits) = quantize_activations_q8_1(&x[bi2 * k..(bi2 + 1) * k]);
                    let want = mirror_gemv_row(&soa, row, &q, &d_bits, chunk) * ref_aux[row];
                    let bl = outs[bi2][row];
                    let r1 = got[bi2 * shape.rows + row];
                    println!(
                        "[i1379-t0]   mirror b={bi2} row={row}: baseline {} ({}) | R1 {} ({})",
                        bl,
                        if bl.to_bits() == want.to_bits() {
                            "mirror-OK"
                        } else {
                            "mirror-DIFF"
                        },
                        r1,
                        if r1.to_bits() == want.to_bits() {
                            "mirror-OK"
                        } else {
                            "mirror-DIFF"
                        },
                    );
                }

                // -- R2 estimate: ceiling (p = b) + the shape's expander --
                #[cfg(feature = "prefill_mmq_v2")]
                let est_ms: Option<f64> = match &v6 {
                    Some(v) => {
                        match v6_ceiling(&stream, v, &d_tile, shape.rows, shape.k, b, reps, warmup)
                        {
                            Ok(ms) => Some(ms),
                            Err(e) => {
                                println!("[i1379-t0]   ceiling FAILED: {e}");
                                None
                            }
                        }
                    }
                    None => None,
                };
                #[cfg(not(feature = "prefill_mmq_v2"))]
                let est_ms: Option<f64> = None;

                let r1_speed = base_ms / r1_ms;
                let row_est = est_ms.map(|ms| (ms, base_ms / ms));
                match row_est {
                    Some((ms, sp)) => println!(
                        "[i1379-t0]   B={b:<3} | baseline {base_ms:7.3} ms | R1 {r1_ms:7.3} ms ({r1_speed:5.2}x{}) | est {ms:7.3} ms ({sp:5.2}x)",
                        if r1_parity { "" } else { " PARITY-FAIL" }
                    ),
                    None => println!(
                        "[i1379-t0]   B={b:<3} | baseline {base_ms:7.3} ms | R1 {r1_ms:7.3} ms ({r1_speed:5.2}x{}) | est n/a",
                        if r1_parity { "" } else { " PARITY-FAIL" }
                    ),
                }

                roll_base[bi] += base_ms;
                roll_r1[bi] += r1_ms;
                if r1_parity && r1_best.as_ref().is_none_or(|best| r1_speed > best.0) {
                    r1_best = Some((r1_speed, shape.name.to_string(), b));
                }
                if let Some((ms, sp)) = row_est {
                    roll_est[bi] += ms;
                    roll_est_n[bi] += 1;
                    if exp_parity && r2_best.as_ref().map_or(true, |best| sp > best.0) {
                        r2_best = Some((sp, shape.name.to_string(), b));
                    }
                }

                // -- v2 in-stage: the same posture, packed words decoded
                //    in-register (the T0-of-v2 pricing arm) --
                #[cfg(feature = "prefill_mmq_v2")]
                let puli_ms: Option<f64> = match &puli_fused {
                    Some(pf) => {
                        match puli_time(&stream, pf, &planes, shape.rows, shape.k, b, reps, warmup)
                        {
                            Ok(ms) => Some(ms),
                            Err(e) => {
                                println!("[i1379-t0]   puli FAILED: {e}");
                                None
                            }
                        }
                    }
                    None => None,
                };
                #[cfg(not(feature = "prefill_mmq_v2"))]
                let puli_ms: Option<f64> = None;
                if let Some(ms) = puli_ms {
                    println!(
                        "[i1379-t0]   B={b:<3} | v2 in-stage {ms:7.3} ms ({:5.2}x vs R1, {:5.2}x vs stepped baseline)",
                        r1_ms / ms,
                        base_ms / ms
                    );
                    #[cfg(feature = "prefill_mmq_v2")]
                    {
                        roll_v2[bi] += ms;
                        roll_v2_n[bi] += 1;
                        if b == BS[BS.len() - 1] {
                            v2_shape128[si] = ms;
                            r1_shape128[si] = r1_ms;
                        }
                    }
                }
            }
        }

        // rollup + verdict
        println!("[i1379-t0] === rollup (6 shapes, {tag}) ===");
        let mut best_prim_ts = 0f64;
        for (bi, &b) in BS.iter().enumerate() {
            let base = roll_base[bi];
            let r1 = roll_r1[bi];
            let base_ts = b as f64 / (base / 1e3);
            let r1_ts = b as f64 / (r1 / 1e3);
            if roll_est_n[bi] == SHAPES.len() {
                let ts = b as f64 / (roll_est[bi] / 1e3);
                best_prim_ts = best_prim_ts.max(ts);
                println!(
                    "[i1379-t0]   B={b:<3} | baseline {base:8.3} ms -> {base_ts:7.0} t/s | R1 {r1:8.3} ms -> {r1_ts:7.0} t/s | R2 est {:8.3} ms -> {ts:7.0} t/s",
                    roll_est[bi]
                );
            } else {
                println!(
                    "[i1379-t0]   B={b:<3} | baseline {base:8.3} ms -> {base_ts:7.0} t/s | R1 {r1:8.3} ms -> {r1_ts:7.0} t/s | R2 est n/a"
                );
            }
        }

        // the T0-of-v2 whole-model projection: the driver's measured chunk
        // wall (bench 1410: 2048 tok @ 324.9 t/s = 393.96 ms per 128-chunk,
        // R1 engine, 4090 exclusive) minus this run's R1 gemm portion plus
        // this run's v2 gemm portion. Multiplicity over the six probe shapes
        // per layer (the muse_glimmer loader's 52L × 8 GEMMs, attn_wq/wk/wv/
        // wo/gate + ffn gate/up/down): q + gate = shape0 ×2, attn_output
        // (true (6656, 4096) — shape2's exact geometry) ×1, ffn gate/up/down
        // = shapes 3, 4, 5; the k/v projections (256×6656 ×2 per layer, 0.7%
        // of layer weights) are EXCLUDED from both engines' sums (bounded
        // error, disclosed). The probe's fold is the v6 single-scale fold,
        // not the exact-mode per-window fma — the delta is 3 fma per 128
        // columns, throughput-noise; the exact-mode epilogue is the v2
        // build's work, gated by the fixture pin. This is an ESTIMATE of the
        // engine swap, never a route measurement — the v2 build measures the
        // real thing.
        #[cfg(feature = "prefill_mmq_v2")]
        {
            const LAYERS: f64 = 52.0;
            const MULT: [f64; 6] = [2.0, 0.0, 1.0, 1.0, 1.0, 1.0];
            const DRIVER_WALL_MS: f64 = 393.96;
            const BAR_TS: f64 = 4033.0;
            const PEAK_GBS: f64 = 1008.0;
            let bi128 = BS.len() - 1;
            if roll_v2_n[bi128] == SHAPES.len() {
                let layer_r1: f64 = MULT.iter().zip(&r1_shape128).map(|(m, t)| m * t).sum();
                let layer_v2: f64 = MULT.iter().zip(&v2_shape128).map(|(m, t)| m * t).sum();
                // bytes/chunk: rows·k is orientation-free, so the six
                // shapes' products carry the layer's weight bytes under MULT
                let layer_bytes: f64 = MULT
                    .iter()
                    .zip(SHAPES.iter())
                    .map(|(m, s)| m * (s.rows * s.k) as f64 * 29.0 / 128.0)
                    .sum();
                let whole_r1 = layer_r1 * LAYERS;
                let whole_v2 = layer_v2 * LAYERS;
                let chunk_gb = layer_bytes * LAYERS / 1e9;
                let floor_ms = chunk_gb / PEAK_GBS * 1e3;
                let wall_v2 = DRIVER_WALL_MS - whole_r1 + whole_v2;
                let ts = 128.0 * 1000.0 / wall_v2;
                let bar_ms = 128.0 * 1000.0 / BAR_TS;
                println!(
                    "[i1379-t0]   v2 whole-model: gemm R1 {whole_r1:7.1} ms | gemm v2 {whole_v2:7.1} ms | weights {chunk_gb:.2} GB/chunk → floor {floor_ms:.2} ms @ {PEAK_GBS} GB/s"
                );
                println!(
                    "[i1379-t0]   v2 projection: {DRIVER_WALL_MS:.2} − {whole_r1:.1} + {whole_v2:.1} = {wall_v2:.1} ms/chunk → {ts:.0} t/s | bar {BAR_TS} ({bar_ms:.1} ms) → {}",
                    if ts >= BAR_TS { "PASS" } else { "FAIL" }
                );
            } else {
                println!(
                    "[i1379-t0]   v2 whole-model: n/a (B=128 v2 rows missing: {}/{} shapes)",
                    roll_v2_n[bi128],
                    SHAPES.len()
                );
            }
        }
        println!("[i1379-t0] === verdict ({tag}) ===");
        match (r1_best, r1_valid) {
            (Some((sp, name, b)), true) if sp >= 3.0 => {
                println!("[i1379-t0]   R1 best {sp:5.2}x ({name} B={b}) -> ALIVE (>=3x)");
            }
            (Some((sp, name, b)), true) => {
                println!("[i1379-t0]   R1 best {sp:5.2}x ({name} B={b}) -> CLOSED (<3x)");
            }
            _ => println!("[i1379-t0]   R1 INVALID (parity) — no verdict"),
        }
        match (r2_best, r2_valid) {
            (Some((sp, name, b)), true) if sp >= 3.0 => {
                println!("[i1379-t0]   R2 est best {sp:5.2}x ({name} B={b}) -> ALIVE (>=3x)");
            }
            (Some((sp, name, b)), true) => {
                println!("[i1379-t0]   R2 est best {sp:5.2}x ({name} B={b}) -> CLOSED (<3x)");
            }
            (_, false) => println!("[i1379-t0]   R2 est INVALID (parity) — no verdict"),
            (None, true) => println!("[i1379-t0]   R2 est unavailable (no v6 ceiling)"),
        }
        println!(
            "[i1379-t0]   hard bar (1375 T4 rule 3): CUDA pp2048 >= 4033 t/s | best primitive rollup {best_prim_ts:7.0} t/s — end-to-end is bounded ABOVE by the primitive read; attention/norms/act-quantize unpriced"
        );
    }
}
// -- the Metal arm --------------------------------------------------------

#[cfg(all(feature = "ternary_gemv_metal", target_os = "macos"))]
mod metal_arm {
    use super::fixtures::{
        BS, REPS, SHAPES, WARMUP, acts_for, cosine, expander_mirror_f16, median, soa_for,
    };
    use metal::{
        Buffer, CompileOptions, ComputePipelineState, Device, MTLCommandBufferStatus,
        MTLResourceOptions, MTLResourceUsage, MTLSize,
    };
    use riir_infer_gpu::puli_t1_host::{PULI_T1_BLOCK_SIZE, PuliT1ActBlock, PuliT1Record};
    use riir_infer_gpu::puli_t1_metal::PuliT1GemmMetal;
    use std::time::Instant;

    /// The dense-f16 matmul2d ceiling source — the crate's shipped dense
    /// posture (A already f16, f32 activations, no staging, no dequant).
    const DENSE_MSL: &str = include_str!("../src/gemm_dense_f16_metal_tensor.metal");

    fn compile(device: &Device, src: &str) -> Result<metal::Library, String> {
        let options = CompileOptions::new();
        // the fold order IS the parity contract: no reassociation
        options.set_fast_math_enabled(false);
        device
            .new_library_with_source(src, &options)
            .map_err(|e| format!("MSL compile: {e}"))
    }

    fn compile_default(device: &Device, src: &str) -> Result<metal::Library, String> {
        let options = CompileOptions::new();
        device
            .new_library_with_source(src, &options)
            .map_err(|e| format!("MSL compile: {e}"))
    }

    fn pipeline(
        device: &Device,
        lib: &metal::Library,
        name: &str,
    ) -> Result<ComputePipelineState, String> {
        let f = lib
            .get_function(name, None)
            .map_err(|e| format!("function {name}: {e}"))?;
        device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| format!("pipeline {name}: {e}"))
    }

    fn gw(p: &ComputePipelineState) -> u64 {
        64.min(p.max_total_threads_per_threadgroup())
    }

    /// The kernels' P9ShapeB, field for field.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct P9ShapeHost {
        rows: u32,
        nblk: u32,
        b_count: u32,
    }

    /// Device ms, median: encode outside the timer (the shipped driver's
    /// posture), commit to completed inside it.
    fn metal_median(
        reps: usize,
        warmup: usize,
        encode: impl Fn() -> Result<metal::CommandBuffer, String>,
    ) -> Result<f64, String> {
        for _ in 0..warmup {
            let cb = encode()?;
            cb.commit();
            cb.wait_until_completed();
            if cb.status() != MTLCommandBufferStatus::Completed {
                return Err(format!("warmup command buffer {:?}", cb.status()));
            }
        }
        let mut v = Vec::with_capacity(reps);
        for _ in 0..reps {
            let cb = encode()?;
            let t0 = Instant::now();
            cb.commit();
            cb.wait_until_completed();
            if cb.status() != MTLCommandBufferStatus::Completed {
                return Err(format!("command buffer {:?}", cb.status()));
            }
            v.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok(median(v))
    }

    /// SAFETY (both readers): the buffer holds >= len elements and the GPU
    /// work that wrote them has completed (wait_until_completed).
    fn read_f32(buf: &Buffer, len: usize) -> Vec<f32> {
        unsafe { core::slice::from_raw_parts(buf.contents().cast::<f32>(), len) }.to_vec()
    }

    fn read_u16(buf: &Buffer, len: usize) -> Vec<u16> {
        unsafe { core::slice::from_raw_parts(buf.contents().cast::<u16>(), len) }.to_vec()
    }

    fn zeroed(device: &Device, bytes: usize) -> Buffer {
        device.new_buffer(bytes.max(4) as u64, MTLResourceOptions::StorageModeShared)
    }

    fn from_slice<T>(device: &Device, data: &[T]) -> Buffer {
        device.new_buffer_with_data(
            data.as_ptr().cast(),
            size_of_val(data) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    /// The B-column kernels (quantize-B / partial-B / fold-B) — the CUDA
    /// arm's twins with the shipped MSL chain verbatim: the digit chain
    /// pre-decoded once per block (digE/digO/digT), the a-chain + close-group
    /// sequence replayed per activation row b. @B@ bakes the batch (register
    /// accumulators); P9_CHUNK is the Metal driver's pinned CHUNK_BLOCKS = 8.
    const P9_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct P9Record {
    uint   c[6];
    ushort tail;
    ushort gain;
    float  bscale;
};

struct P9ActBlock {
    short4 q[32];
    short  ssum[8];
    float  d[4];
};

struct P9ShapeB {
    uint rows;
    uint nblk;
    uint b_count;
};

#define P9_CHUNK 8u

inline int p9_gain_i(const uint g16, const int g)
{
    return (int)((0x4A382B1Fu >> (((g16 >> (2 * g)) & 3u) << 3)) & 0xFFu);
}

kernel void p9_quantize_b(
    device const float*   x     [[buffer(0)]],
    device P9ActBlock*    act   [[buffer(1)]],
    constant P9ShapeB&    shape [[buffer(2)]],
    const uint window [[thread_position_in_grid]])
{
    const uint w = window & 3u;
    const uint K = shape.nblk * 128u;
    for (uint b = 0; b < shape.b_count; ++b) {
        device P9ActBlock& out = act[(size_t)b * shape.nblk + (window >> 2)];
        device const float4* xb = (device const float4*)(x + (size_t)b * K + (size_t)window * 32);
        float4 v[8];
        float4 m = float4(0.0f);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = xb[i];
            m = max(m, fabs(v[i]));
        }
        float d = (float)half(max(max(m.x, m.y), max(m.z, m.w)) / 127.0f);
        if (d == 0.0f) d = 1.0f;
        out.d[w] = d;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            short4 sum = short4(0);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int wi = g * 4 + i;
                const short4 q = short4(clamp(round(v[wi] / d), -127.0f, 127.0f));
                out.q[w * 8 + wi] = q.xzyw;
                sum += q;
            }
            out.ssum[w * 2 + g] = sum.x + sum.y + sum.z + sum.w;
        }
    }
}

kernel void p9_partial_b(
    device const P9Record*   w       [[buffer(0)]],
    device const P9ActBlock* act     [[buffer(1)]],
    device float*            partial [[buffer(2)]],
    constant P9ShapeB&       shape   [[buffer(3)]],
    const uint2 gid [[thread_position_in_grid]])
{
    const uint b0 = gid.y * P9_CHUNK;
    const uint b1 = min(b0 + P9_CHUNK, shape.nblk);

    float acc[@B@];
    #pragma unroll
    for (uint b = 0; b < @B@; ++b) acc[b] = 0.0f;

    for (uint blk = b0; blk < b1; ++blk) {
        const P9Record rec = w[(size_t)blk * shape.rows + gid.x];
        uint digE[30], digO[30], digT[4];
        {
            int idx = 0;
            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                uint qe =  rec.c[c]       & 0x00FF00FFu;
                uint qo = (rec.c[c] >> 8) & 0x00FF00FFu;
                #pragma unroll
                for (int l = 0; l < 5; ++l) {
                    const uint p0 = qe * 3u;
                    const uint p1 = qo * 3u;
                    digE[idx] = (p0 >> 8) & 0x00030003u;
                    digO[idx] = (p1 >> 8) & 0x00030003u;
                    qe = p0 & 0x00FF00FFu;
                    qo = p1 & 0x00FF00FFu;
                    ++idx;
                }
            }
            uint qt = ((uint)rec.tail | ((uint)rec.tail << 8)) & 0x00FF00FFu;
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint p = qt * 3u;
                digT[l] = (p >> 8) & 0x00030003u;
                qt = p & 0x00FF00FFu;
            }
        }
        int g[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) g[k] = p9_gain_i(rec.gain, k);

        #pragma unroll
        for (uint b = 0; b < @B@; ++b) {
            device const P9ActBlock& ab = act[(size_t)b * shape.nblk + blk];
            short2 a = short2(0);
            int    pair = 0;
            float  ba = 0.0f;
            int idx = 0;
            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                #pragma unroll
                for (int l = 0; l < 5; ++l) {
                    const int wi = 5 * c + l;
                    const short2 xe = ab.q[wi].xy;
                    const short2 xo = ab.q[wi].zw;
                    a += as_type<short2>(digE[idx]) * xe
                       + as_type<short2>(digO[idx]) * xo;
                    ++idx;
                    if ((wi & 3) == 3) {
                        const int gg = wi >> 2;
                        const int v = g[gg] * ((int)a.x + (int)a.y - (int)ab.ssum[gg]);
                        if ((gg & 1) == 0) {
                            pair = v;
                        } else {
                            ba = fma((float)(pair + v), rec.bscale * ab.d[gg >> 1], ba);
                        }
                        a = short2(0);
                    }
                }
            }
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const short4 xq = ab.q[30 + (l >> 1)];
                const short2 xs = ((l & 1) == 0) ? xq.xz : xq.yw;
                a += as_type<short2>(digT[l]) * xs;
            }
            const int v7 = g[7] * ((int)a.x + (int)a.y - (int)ab.ssum[7]);
            ba = fma((float)(pair + v7), rec.bscale * ab.d[3], ba);
            acc[b] += ba;
        }
    }
    device float* dstp = partial + (((size_t)gid.y * shape.rows + gid.x) * (size_t)@B@);
    #pragma unroll
    for (uint b = 0; b < @B@; ++b) dstp[b] = acc[b];
}

kernel void p9_fold_b(
    device const float* partial [[buffer(0)]],
    device const float* ref_aux [[buffer(1)]],
    device float*       dst     [[buffer(2)]],
    constant P9ShapeB&  shape   [[buffer(3)]],
    const uint row [[thread_position_in_grid]])
{
    const uint chunks = (shape.nblk + P9_CHUNK - 1) / P9_CHUNK;
    float acc[@B@];
    #pragma unroll
    for (uint b = 0; b < @B@; ++b) acc[b] = 0.0f;
    for (uint c = 0; c < chunks; ++c) {
        device const float* src = partial + (((size_t)c * shape.rows + row) * (size_t)@B@);
        #pragma unroll
        for (uint b = 0; b < @B@; ++b) acc[b] += src[b];
    }
    #pragma unroll
    for (uint b = 0; b < @B@; ++b)
        dst[(size_t)b * shape.rows + row] = acc[b] * ref_aux[row];
}
"#;

    /// The PULI_T1 to f16 expander (the R2-Metal estimate's second term):
    /// per (row, blk), decode once and write 128 halfs
    /// half((float)(gain*(trit-1)) * bscale) — the lossy f16 weight tile the
    /// dense matmul2d consumes; parity is a cosine bar, never a bit gate.
    const P9_EXPAND_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct P9Record {
    uint   c[6];
    ushort tail;
    ushort gain;
    float  bscale;
};

struct P9ShapeB {
    uint rows;
    uint nblk;
    uint b_count;
};

inline int p9_gain_i(const uint g16, const int g)
{
    return (int)((0x4A382B1Fu >> (((g16 >> (2 * g)) & 3u) << 3)) & 0xFFu);
}

kernel void p9_expand16(
    device const P9Record* w      [[buffer(0)]],
    device half*           out16  [[buffer(1)]],
    constant P9ShapeB&     shape  [[buffer(2)]],
    const uint2 gid [[thread_position_in_grid]])
{
    const uint row = gid.x;
    const uint blk = gid.y;
    if (row >= shape.rows || blk >= shape.nblk) { return; }
    const P9Record rec = w[(size_t)blk * shape.rows + row];
    uint digE[30], digO[30], digT[4];
    {
        int idx = 0;
        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            uint qe =  rec.c[c]       & 0x00FF00FFu;
            uint qo = (rec.c[c] >> 8) & 0x00FF00FFu;
            #pragma unroll
            for (int l = 0; l < 5; ++l) {
                const uint p0 = qe * 3u;
                const uint p1 = qo * 3u;
                digE[idx] = (p0 >> 8) & 0x00030003u;
                digO[idx] = (p1 >> 8) & 0x00030003u;
                qe = p0 & 0x00FF00FFu;
                qo = p1 & 0x00FF00FFu;
                ++idx;
            }
        }
        uint qt = ((uint)rec.tail | ((uint)rec.tail << 8)) & 0x00FF00FFu;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint p = qt * 3u;
            digT[l] = (p >> 8) & 0x00030003u;
            qt = p & 0x00FF00FFu;
        }
    }
    int g[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) g[k] = p9_gain_i(rec.gain, k);
    device half* dst = out16 + ((size_t)row * shape.nblk + blk) * 128;
    #pragma unroll
    for (int e = 0; e < 128; ++e) {
        int trit;
        if (e < 120) {
            const int c = e / 20, r = e % 20;
            const uint de = digE[5 * c + (r / 4)];
            const uint dgo = digO[5 * c + (r / 4)];
            const int k = r % 4;
            trit = (k == 0) ? (int)(de & 3u)
                 : (k == 1) ? (int)(dgo & 3u)
                 : (k == 2) ? (int)((de >> 16) & 3u)
                 : (int)((dgo >> 16) & 3u);
        } else if (e < 124) {
            const int l = e - 120;
            trit = ((l & 1) == 0) ? (int)(digT[l >> 1] & 3u)
                                  : (int)((digT[l >> 1] >> 16) & 3u);
        } else {
            const int l = e - 124;
            trit = ((l & 1) == 0) ? (int)(digT[2 + (l >> 1)] & 3u)
                                  : (int)((digT[2 + (l >> 1)] >> 16) & 3u);
        }
        dst[e] = half((float)(g[e / 16] * (trit - 1)) * rec.bscale);
    }
}
"#;

    fn msl_src(b: usize) -> String {
        P9_MSL.replace("@B@", &b.to_string())
    }

    pub fn run(sanity: bool) {
        let (reps, warmup) = if sanity { (1, 0) } else { (REPS, WARMUP) };
        let tag = if sanity { "sanity" } else { "timing" };
        println!(
            "[i1379-t0] box: Metal arm (m5ultra), posture {tag}, reps {reps} (+{warmup} warmup), median of device ms"
        );

        let device = Device::system_default().expect("metal device");
        let queue = device.new_command_queue();

        // the R1 pipelines, once per B
        let mut r1: Vec<(
            ComputePipelineState,
            ComputePipelineState,
            ComputePipelineState,
        )> = Vec::new();
        for &b in BS.iter() {
            let lib = match compile(&device, &msl_src(b)) {
                Ok(l) => l,
                Err(e) => {
                    println!("[i1379-t0] R1 MSL compile FAILED (B={b}): {e}");
                    return;
                }
            };
            let built = (|| -> Result<_, String> {
                Ok((
                    pipeline(&device, &lib, "p9_quantize_b")?,
                    pipeline(&device, &lib, "p9_partial_b")?,
                    pipeline(&device, &lib, "p9_fold_b")?,
                ))
            })();
            match built {
                Ok(v) => r1.push(v),
                Err(e) => {
                    println!("[i1379-t0] R1 pipeline FAILED (B={b}): {e}");
                    return;
                }
            }
        }
        let exp_pipe = match compile(&device, P9_EXPAND_MSL)
            .and_then(|l| pipeline(&device, &l, "p9_expand16"))
        {
            Ok(p) => p,
            Err(e) => {
                println!("[i1379-t0] expander compile FAILED: {e}");
                return;
            }
        };
        let dense_pipe = match compile_default(&device, DENSE_MSL)
            .and_then(|l| pipeline(&device, &l, "gemm_dense_f16_tensor"))
        {
            Ok(p) => p,
            Err(e) => {
                println!("[i1379-t0] dense MSL compile FAILED: {e}");
                return;
            }
        };

        let mut roll_base = vec![0f64; BS.len()];
        let mut roll_r1 = vec![0f64; BS.len()];
        let mut roll_est = vec![0f64; BS.len()];
        let mut roll_est_n = vec![0usize; BS.len()];
        let mut r1_best: Option<(f64, String, usize)> = None;
        let mut r1_valid = true;
        let mut r2_best: Option<(f64, String, usize)> = None;
        let mut r2_valid = true;

        for (si, shape) in SHAPES.iter().enumerate() {
            let nblk = shape.k / PULI_T1_BLOCK_SIZE;
            let chunks = nblk.div_ceil(8);
            let soa = soa_for(shape, 0x1379_00D0_0000u64 + si as u64);
            println!(
                "[i1379-t0] === {} rows={} k={} nblk={} chunk=8 ===",
                shape.name, shape.rows, shape.k, nblk
            );

            let mut gemm = match PuliT1GemmMetal::new() {
                Ok(g) => g,
                Err(e) => {
                    println!("[i1379-t0] baseline driver init FAILED: {e}");
                    return;
                }
            };
            let idx = match gemm.upload(&soa) {
                Ok(i) => i,
                Err(e) => {
                    println!("[i1379-t0] baseline upload FAILED: {e}");
                    return;
                }
            };

            // the weight records buffer (the shipped upload pattern)
            let n = soa.rows * soa.nblk;
            let records = zeroed(&device, n * size_of::<PuliT1Record>());
            {
                let dst = records.contents().cast::<PuliT1Record>();
                for bm in 0..n {
                    // SAFETY: the buffer holds n records and no GPU work reads
                    // it yet.
                    unsafe { dst.add(bm).write(soa.record(bm)) };
                }
            }

            // the expander: B-independent, once per shape
            let out16 = zeroed(&device, shape.rows * shape.k * 2);
            let exp_shape = P9ShapeHost {
                rows: shape.rows as u32,
                nblk: nblk as u32,
                b_count: 0,
            };
            let exp_shape_ptr = (&raw const exp_shape).cast();
            let expand_ms = match metal_median(reps, warmup, || {
                let cmd = queue.new_command_buffer();
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&exp_pipe);
                enc.set_buffer(0, Some(&records), 0);
                enc.set_buffer(1, Some(&out16), 0);
                enc.set_bytes(2, size_of::<P9ShapeHost>() as u64, exp_shape_ptr);
                enc.dispatch_threads(
                    MTLSize::new(shape.rows as u64, nblk as u64, 1),
                    MTLSize::new(64, 1, 1),
                );
                enc.end_encoding();
                Ok(cmd.to_owned())
            }) {
                Ok(ms) => ms,
                Err(e) => {
                    println!("[i1379-t0] expander FAILED: {e}");
                    return;
                }
            };

            // expander parity: the first min(rows, 4) rows' every block, bits
            let sample_rows = shape.rows.min(4);
            let got16 = read_u16(&out16, sample_rows * shape.k);
            let exp_parity = (0..sample_rows).all(|row| {
                (0..nblk).all(|blk| {
                    let want = expander_mirror_f16(&soa, row, blk);
                    let at = row * shape.k + blk * 128;
                    got16[at..at + 128] == want
                })
            });
            if !exp_parity {
                r2_valid = false;
            }
            println!(
                "[i1379-t0]   expand {expand_ms:7.3} ms (parity {})",
                if exp_parity {
                    "OK"
                } else {
                    "FAIL — R2 INVALID"
                }
            );

            for (bi, &b) in BS.iter().enumerate() {
                let (x, ref_aux) = acts_for(
                    shape,
                    b,
                    0x1379_00E0_0000u64 + (si as u64) * 256 + bi as u64,
                );
                let k = shape.k;
                let rows = shape.rows;
                let x_rows: Vec<&[f32]> = (0..b).map(|i| &x[i * k..(i + 1) * k]).collect();

                // -- baseline: B singles through the SHIPPED driver --
                let mut outs: Vec<Vec<f32>> = (0..b).map(|_| vec![0f32; rows]).collect();
                let mut walls = Vec::new();
                for _ in 0..warmup + reps {
                    let mut calls: Vec<riir_infer_gpu::puli_t1_host::GemvCall> = x_rows
                        .iter()
                        .zip(outs.iter_mut())
                        .map(|(xb, out)| riir_infer_gpu::puli_t1_host::GemvCall {
                            weight: idx,
                            x: xb,
                            out,
                            ref_aux: Some(&ref_aux),
                        })
                        .collect();
                    match gemm.gemv_batch(&mut calls) {
                        Ok(d) => walls.push(d.as_secs_f64() * 1e3),
                        Err(e) => {
                            println!("[i1379-t0] baseline batch FAILED: {e}");
                            return;
                        }
                    }
                }
                let base_ms = median(walls[warmup..].to_vec());
                if outs.iter().flatten().all(|v| *v == 0.0) {
                    println!("[i1379-t0] baseline wrote nothing — timing of absent work");
                    return;
                }

                // -- R1: the B-column kernel --
                let (qz, pt, fd) = &r1[bi];
                let d_x = from_slice(&device, &x);
                let d_act = zeroed(&device, b * nblk * size_of::<PuliT1ActBlock>());
                let d_partial = zeroed(&device, chunks * rows * b * 4);
                let d_out = zeroed(&device, b * rows * 4);
                let d_ref = from_slice(&device, &ref_aux);
                let shape_host = P9ShapeHost {
                    rows: rows as u32,
                    nblk: nblk as u32,
                    b_count: b as u32,
                };
                let shape_ptr = (&raw const shape_host).cast();
                let shape_len = size_of::<P9ShapeHost>() as u64;
                let (gw_qz, gw_pt, gw_fd) = (gw(qz), gw(pt), gw(fd));
                let r1_ms = match metal_median(reps, warmup, || {
                    let cmd = queue.new_command_buffer();
                    let enc = cmd.new_compute_command_encoder();
                    enc.set_compute_pipeline_state(qz);
                    enc.set_buffer(0, Some(&d_x), 0);
                    enc.set_buffer(1, Some(&d_act), 0);
                    enc.set_bytes(2, shape_len, shape_ptr);
                    enc.dispatch_threads(
                        MTLSize::new((4 * nblk) as u64, 1, 1),
                        MTLSize::new(gw_qz, 1, 1),
                    );
                    enc.set_compute_pipeline_state(pt);
                    enc.set_buffer(0, Some(&records), 0);
                    enc.set_buffer(1, Some(&d_act), 0);
                    enc.set_buffer(2, Some(&d_partial), 0);
                    enc.set_bytes(3, shape_len, shape_ptr);
                    enc.dispatch_threads(
                        MTLSize::new(rows as u64, chunks as u64, 1),
                        MTLSize::new(gw_pt, 1, 1),
                    );
                    enc.set_compute_pipeline_state(fd);
                    enc.set_buffer(0, Some(&d_partial), 0);
                    enc.set_buffer(1, Some(&d_ref), 0);
                    enc.set_buffer(2, Some(&d_out), 0);
                    enc.set_bytes(3, shape_len, shape_ptr);
                    enc.dispatch_threads(
                        MTLSize::new(rows as u64, 1, 1),
                        MTLSize::new(gw_fd, 1, 1),
                    );
                    enc.end_encoding();
                    Ok(cmd.to_owned())
                }) {
                    Ok(ms) => ms,
                    Err(e) => {
                        println!("[i1379-t0] R1 run FAILED: {e}");
                        return;
                    }
                };

                // R1 parity: bit-identical per (b, row)
                let got = read_f32(&d_out, b * rows);
                let r1_parity = (0..b).all(|i| {
                    (0..rows).all(|row| got[i * rows + row].to_bits() == outs[i][row].to_bits())
                });
                if !r1_parity {
                    r1_valid = false;
                }

                // -- R2 estimate: the dense-f16 matmul2d ceiling + expander --
                let d_y = zeroed(&device, b * rows * 4);
                let (k_u, m_u, p_u) = (k as u32, rows as u32, b as u32);
                let dense_ms = match metal_median(reps, warmup, || {
                    let cmd = queue.new_command_buffer();
                    let enc = cmd.new_compute_command_encoder();
                    enc.set_compute_pipeline_state(&dense_pipe);
                    enc.set_buffer(0, Some(&out16), 0);
                    enc.set_buffer(1, Some(&d_x), 0);
                    enc.set_buffer(2, Some(&d_y), 0);
                    enc.set_bytes(3, 4, (&k_u as *const u32).cast());
                    enc.set_bytes(4, 4, (&m_u as *const u32).cast());
                    enc.set_bytes(5, 4, (&p_u as *const u32).cast());
                    enc.use_resource(&out16, MTLResourceUsage::Read);
                    enc.use_resource(&d_x, MTLResourceUsage::Read);
                    enc.use_resource(&d_y, MTLResourceUsage::Write);
                    enc.dispatch_thread_groups(
                        MTLSize::new(p_u.div_ceil(128) as u64, m_u.div_ceil(64) as u64, 1),
                        MTLSize::new(128, 1, 1),
                    );
                    enc.end_encoding();
                    Ok(cmd.to_owned())
                }) {
                    Ok(ms) => ms,
                    Err(e) => {
                        println!("[i1379-t0] dense FAILED: {e}");
                        return;
                    }
                };
                let y_host = read_f32(&d_y, b * rows);
                let est_ms = dense_ms + expand_ms;

                // the cosine bar (f16 weight rounding — never a bit gate)
                let argmax = |v: &[f32]| {
                    v.iter()
                        .enumerate()
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                        .map(|p| p.0)
                };
                let mut worst_cos = 1.0f64;
                let mut top1_miss = 0usize;
                for i in 0..b {
                    let scaled: Vec<f32> = (0..rows)
                        .map(|r| y_host[i * rows + r] * ref_aux[r])
                        .collect();
                    worst_cos = worst_cos.min(cosine(&scaled, &outs[i]));
                    if argmax(&scaled) != argmax(&outs[i]) {
                        top1_miss += 1;
                    }
                }

                let r1_speed = base_ms / r1_ms;
                let r2_speed = base_ms / est_ms;
                println!(
                    "[i1379-t0]   B={b:<3} | baseline {base_ms:7.3} ms | R1 {r1_ms:7.3} ms ({r1_speed:5.2}x{}) | est {est_ms:7.3} ms ({r2_speed:5.2}x, cos {worst_cos:.4}, top1-miss {top1_miss}/{b})",
                    if r1_parity { "" } else { " PARITY-FAIL" }
                );

                roll_base[bi] += base_ms;
                roll_r1[bi] += r1_ms;
                if r1_parity && r1_best.as_ref().is_none_or(|best| r1_speed > best.0) {
                    r1_best = Some((r1_speed, shape.name.to_string(), b));
                }
                roll_est[bi] += est_ms;
                roll_est_n[bi] += 1;
                if exp_parity && r2_best.as_ref().is_none_or(|best| r2_speed > best.0) {
                    r2_best = Some((r2_speed, shape.name.to_string(), b));
                }
            }
        }

        println!("[i1379-t0] === rollup (6 shapes, {tag}) ===");
        let mut best_prim_ts = 0f64;
        for (bi, &b) in BS.iter().enumerate() {
            let base = roll_base[bi];
            let r1 = roll_r1[bi];
            let base_ts = b as f64 / (base / 1e3);
            let r1_ts = b as f64 / (r1 / 1e3);
            if roll_est_n[bi] == SHAPES.len() {
                let ts = b as f64 / (roll_est[bi] / 1e3);
                best_prim_ts = best_prim_ts.max(ts);
                println!(
                    "[i1379-t0]   B={b:<3} | baseline {base:8.3} ms -> {base_ts:7.0} t/s | R1 {r1:8.3} ms -> {r1_ts:7.0} t/s | R2 est {:8.3} ms -> {ts:7.0} t/s",
                    roll_est[bi]
                );
            } else {
                println!(
                    "[i1379-t0]   B={b:<3} | baseline {base:8.3} ms -> {base_ts:7.0} t/s | R1 {r1:8.3} ms -> {r1_ts:7.0} t/s | R2 est n/a"
                );
            }
        }
        println!("[i1379-t0] === verdict ({tag}) ===");
        match (r1_best, r1_valid) {
            (Some((sp, name, b)), true) if sp >= 3.0 => {
                println!("[i1379-t0]   R1 best {sp:5.2}x ({name} B={b}) -> ALIVE (>=3x)");
            }
            (Some((sp, name, b)), true) => {
                println!("[i1379-t0]   R1 best {sp:5.2}x ({name} B={b}) -> CLOSED (<3x)");
            }
            _ => println!("[i1379-t0]   R1 INVALID (parity) — no verdict"),
        }
        match (r2_best, r2_valid) {
            (Some((sp, name, b)), true) if sp >= 3.0 => {
                println!("[i1379-t0]   R2 est best {sp:5.2}x ({name} B={b}) -> ALIVE (>=3x)");
            }
            (Some((sp, name, b)), true) => {
                println!("[i1379-t0]   R2 est best {sp:5.2}x ({name} B={b}) -> CLOSED (<3x)");
            }
            (_, false) => println!("[i1379-t0]   R2 est INVALID (parity) — no verdict"),
            (None, true) => println!("[i1379-t0]   R2 est unavailable"),
        }
        println!(
            "[i1379-t0]   hard bar (1375 T4 rule 3): Metal pp2048 >= 1151.23 t/s | best primitive rollup {best_prim_ts:7.0} t/s — end-to-end is bounded ABOVE by the primitive read; attention/norms unpriced"
        );
    }
}

#[cfg(all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")))]
fn main() {
    cuda_arm::run(std::env::args().any(|a| a == "--sanity"));
}

#[cfg(all(feature = "ternary_gemv_metal", target_os = "macos"))]
fn main() {
    metal_arm::run(std::env::args().any(|a| a == "--sanity"));
}

#[cfg(not(any(
    all(feature = "ternary_gemv_cuda_raw", not(target_os = "macos")),
    all(feature = "ternary_gemv_metal", target_os = "macos"),
)))]
fn main() {
    eprintln!(
        "SKIP: i1379_t0_bcolumn_probe needs --features ternary_gemv_cuda_raw (CUDA box) or ternary_gemv_metal (macOS)"
    );
}
