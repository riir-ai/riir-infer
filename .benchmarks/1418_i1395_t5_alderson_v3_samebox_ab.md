# Bench 1418 — Issue 1395 T5: Alderson v3.0.0, the Rust port vs ONNX Runtime CPU, same box

**Verdict: MIXED.** On the pre-registered primary cell (encoder, batch 1, bucket 128, `ours p50 ≤ ORT p50`) the
port is **2.06× slower: NEGATIVE**, recorded without a retune. The state step is **2.09× faster**. G1 parity
passed first (emb 2.825e-5, base 5.162e-5, worst state output 5.722e-6, tier identity 1.0).

## Results (bmo, ms, median of 6 round p50s; ratio = ours / ORT)

| cell | ours | ORT | ratio | ratio, 1 thread each | ratio, 5 threads each |
|---|---|---|---|---|---|
| **encoder b1 s128 (primary)** | 1.7015 | 0.8245 | **2.06** | 3.88 | 2.71 |
| encoder b1 s32 | 0.5654 | 0.4493 | 1.26 | 2.16 | 1.61 |
| encoder b1 s64 | 1.0029 | 0.5981 | 1.68 | 3.11 | 2.20 |
| encoder b1 s256 | 3.3798 | 1.2859 | 2.63 | 4.25 | 3.17 |
| encoder b8 s128 | 13.6902 | 2.4826 | 5.51 | 4.97 | 5.66 |
| **state step b1** | 0.0334 | 0.0697 | **0.48** | 0.51 | 0.49 |

## Reading

- **The encoder gap is kernel speed, not thread count.** With one thread each it widens. At batch 1 ORT is itself
  faster on 1 thread than on its default pool (0.558 vs 0.825 ms at s128), so the default-pool column flatters us.
- **Batch 8 is a loop over events in the port**, so it gains nothing from batching; ORT does.
- **v3 is much cheaper than v1 on both sides.** Against Bench 1370 on the same box, encoder b1 s128 went from
  23.136 to 1.702 ms (ours) and 3.003 to 0.825 ms (ORT). Different dates and ORT sessions: a rough comparison.
- Inputs here are fully unpadded. The port drops trailing pads, so a short event in a large bucket costs what the
  short event costs; ORT pays for the bucket. That advantage is not in the table.
- Unchanged advice: keep ORT for the encoder on CPU. The state step is the half worth using natively.

## Method and box state

- `scripts/alderson_g2_driver.py`: the Rust arm is a subprocess (`alderson-cell --bench-subprocess`), the ORT arm a
  loop in the driver, order flipped every round, 5 warmup calls per arm per round, 30–400 timed calls.
- Primary: exclusive job `01a2cb8e-0035-70a0-8028-69646415a045`. Equal-thread arms: `01a2cb8f-28d6-73e1-a177-66dfda45a8a1`.
  Binary sha256 `af68d71b…` (built on m3 at the tree of `1b449516`), ORT 1.32.0, 2026-12-31.
- Box: AC power, low-power mode off, load 1.7–2.2 of 30 cores.
- **Not a clean box:** both jobs ran on cores lent by a GPU training job (`03664b6c`) that kept running. CPU load was
  low and the rounds agree within about 5% (ours) and 12% (ORT), but memory bandwidth was shared.
- **The primary cell's pools were unequal:** the job runner set `RAYON_NUM_THREADS=5`, which binds the port and not
  ORT. The last two columns exist for that reason; the verdict is the same in all three.
- `bench_preflight.sh` was not run. The figures above are from `uptime` and `pmset`.
