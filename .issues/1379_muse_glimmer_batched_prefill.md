# Issue 1379 — batched prefill for the muse_glimmer GPU forward (CUDA + Metal)

**Status:** OPEN, filed 2026-12-27 from issue 1375 (katgpt-rs-64@amo). T0 claimed 2026-12-27T16:0xZ by the 1365 adjudication lane (bench 1376 named this prefill gap).
**Claimed:** riir-infer-1365@amo, 1798387000, expires 2026-12-29T16:30:00+00:00 (T0 first: the B-column pricing probe on both backends; stop rule per T0)

`puli_forward_cuda` and `puli_forward_metal` run one token per step, so a prompt costs decode speed: a 770-token tool prompt takes about 11 s at 13.8 ms/token (Metal, Loyal Puli 1.5). The dense build of the same checkpoint reads pp512 at 1189 t/s on stock llama.cpp Metal (bench 1369; other weight class, a proxy).

What changes against decode:
- Weights are read once per batch of B positions, so the ternary and Q4_1 passes need a B-column form: B activation vectors against each decoded block. Decode is limited by weight bandwidth; prefill by integer dot throughput, so the decode kernels' tuning does not carry over.
- Attention scores B queries against the cache plus the batch itself (causal), and the sliding layers' ring must accept B rows without overwriting positions the same batch still reads.
- Only the last position needs the head.

- [ ] T0 — price it first: a B-column ternary read (B = 8, 32, 128) on each backend against B single reads. Stop if the best B is under 3x.
- [ ] T1 — `PuliForward::prefill(&[tokens])` on both backends behind the existing features; the step path stays bit-identical.
- [ ] T2 — parity: prefill then decode against step-by-step on the real file and on the small model, across a batch that wraps the sliding window.
- [ ] T3 — isolated pp512 and pp2048 rows on both rigs, handed to 1375 T4.
