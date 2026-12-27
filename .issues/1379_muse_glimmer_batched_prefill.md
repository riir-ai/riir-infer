# Issue 1379 — batched prefill for the muse_glimmer GPU forward (CUDA + Metal)

**Status:** OPEN, filed 2026-12-27 from issue 1375 (katgpt-rs-64@amo). T0 claimed 2026-12-27T16:0xZ by the 1365 adjudication lane (bench 1376 named this prefill gap).
**Claimed:** riir-infer-1365@amo, 1798387000, expires 2026-12-29T16:30:00+00:00
## T0 design notes (1365 lane, 2026-12-27, written before the probe code)

The shipped `puli_t1_dot_block_swar` chain is SEQUENTIAL ACROSS the six decode groups — a1 chains from c0's t[4] into c1's t[0..2], a2 from c1's t[3..4] into c2's t[0..1], etc., and the four gain-folds sit at interleaved points. A B-column kernel therefore CANNOT interleave per-b loops with the decodes: it must pre-decode all six words + tail into register tables once, then replay the exact a-chain / fold sequence per activation row b. Per (row, chunk) thread: ~92 decode ALU ops once, then per b: 31 dp4a + 8 fmaf + 4 folds against the b-th activation row (q/ssum/d offsets resolved to (b·nblk + blk)). Decode ALU and weight traffic both amortize B ways; B accumulators live in registers — B = 128 is 128 floats/thread of acc pressure on top of the kept tables (the probe measures the honest cost, spills included).

Layout decisions:
- activations b-major: `q/ssum/d[(b·nblk + blk)]` — the quantize twin loops b inside the thread, one thread per window as shipped;
- partials `((c·M + row)·B + b)`, fold per output;
- baseline = B singles through the SHIPPED drivers (`gemv_batch_via(Graph)` CUDA / `gemv_batch` Metal), so the measured delta is weight-traffic + decode-ALU amortization, never launch batching;
- timing = device ms for all B outputs on each of the six real-1.5 ternary shapes (bench-1374 geometry), median of ~24 reps; per-shape and per-token rollup; stop rule: best B < 3× → the lane records batched prefill as unproven at the primitive level and stops.
- probe file `examples/i1379_t0_bcolumn_probe.rs`, SKIP-stub posture both backends (autodiscovered, no Cargo.toml row; CUDA needs `ternary_gemv_cuda_raw` on the 4090, Metal needs `ternary_gemv_metal` on amo).

2026-12-27 incident note (1365 lane): the T0 revision commit f8a9d262 accidentally swept 11 STAGED 1356 GPU-arm files (the kv_read_census_gpu consolidation) onto origin under a docs(i1379) message. Dispositions: build verified — default posture clean at the swept tip; the all-features E0004 (GgmlType::PuliT1 non-exhaustive, desc_len.rs:212 / gguf_loader.rs:54 / dory/forward.rs:395) proven PRE-EXISTING at the pre-sweep parent 2b561414 via worktree test — not the sweep's. Default = KEEP + provenance attribution to zed-amo-i1356-kvcensus@amo (the arm's author, worktree at 2304c57d, cells running); revert only on the author's word. Sweep was NOT this lane's work. The E0004 side-find is filed as `.issues/1380` (`f5b947a1`, zed-4a372486@amo: the read-verified desc_len site, the fix shape, and the gate law — the all-features posture must join a lane).

Status: T0 claimed, probe NOT yet written — the next working session on this lease writes the probe, runs the Metal sanity arm on amo, then books the 4090 for the CUDA arm.


`puli_forward_cuda` and `puli_forward_metal` run one token per step, so a prompt costs decode speed: a 770-token tool prompt takes about 11 s at 13.8 ms/token (Metal, Loyal Puli 1.5). The dense build of the same checkpoint reads pp512 at 1189 t/s on stock llama.cpp Metal (bench 1369; other weight class, a proxy).

What changes against decode:
- Weights are read once per batch of B positions, so the ternary and Q4_1 passes need a B-column form: B activation vectors against each decoded block. Decode is limited by weight bandwidth; prefill by integer dot throughput, so the decode kernels' tuning does not carry over.
- Attention scores B queries against the cache plus the batch itself (causal), and the sliding layers' ring must accept B rows without overwriting positions the same batch still reads.
- Only the last position needs the head.

- [ ] T0 — price it first, BOTH routes on one real shape (ffn_down [6656,19968] + the token rollup), B = 8/32/128 vs B single reads: **R1** the B-column decode kernel (pre-decoded weight tables, b-loop replay — see the design notes); **R2** lossless expansion to a Q8_0 scratch tile ({31,43,56,74}·(trit−1) fits i8 exactly, scales beside it, ref a separate multiply — the fork's own production answer at the pin, `.plans/i1370_t0_kernel_port_record.md` ~line 30) followed by the stock batched matmul (CUDA: the shipped `gemm_ternary_i8_mma_v6_src` mma kernel with its SWAR A stage REPLACED — PULI_T1 trits → gain·(x−1) as i8 straight into the smem tile; the bit-planes are only storage, the mma never sees them, and gain-in-the-byte keeps ONE scale per 32 weights (bscale × window d; i32 range fine at 32·74·127 ≈ 3.0e5) instead of bit-planes' 16-weight group scales at 2× scale traffic; Metal: raw `metal::tensor` matmul2d — f16 activations there mean a cosine-bar parity, not bit identity). R2's CUDA price is a TWO-PART ESTIMATE per the holder (2026-12-27): the mma ceiling from a synthetic A tile already in i8, plus the expander timed alone — ceiling + expansion clearing 3× builds the real kernel; labeled an estimate, never a route measurement. (A 'stock Q8_0 MMQ' does not exist in riir-infer-gpu — it would have meant writing it or timing llama.cpp; dropped.). REVISED stop rule (holder correction 2026-12-27, katgpt-rs-64@amo): a route under 3× closes THAT ROUTE, not the lane — only if BOTH routes are under 3× does the lane record batched prefill as unproven and stop. Parity for either route's T1: cosine + top-1 vs the CPU forward, plus prefill-then-decode vs step-by-step — decode's exact fold replay is NOT required.
- [ ] T1 — `PuliForward::prefill(&[tokens])` on both backends behind the existing features; the step path stays bit-identical.
- [ ] T2 — parity: prefill then decode against step-by-step on the real file and on the small model, across a batch that wraps the sliding window.
- [ ] T3 — isolated pp512 and pp2048 rows on both rigs, handed to 1375 T4.
