# Bench 1370 — Issue 1368 T4: the Alderson-port G2 same-box A/B (Rust forward vs ORT-CPU)

**Verdict:** **MIXED — recorded honestly per the pre-registered bars.** The
gated-recurrent **state step WINS 2.07×** (ours 0.0343 ms vs ORT 0.0709 ms p50,
ratio 0.484 — the pre-registered `ours p50 ≤ ORT p50` PASS). The transformer
**encoder LOSES 6.0–11.8×** across every shape (the falsifier fired: "our port
slower ⇒ record NEGATIVE honestly, no spin, no retune"). G1 parity was a
precondition and PASSED first (Bench record: the issue T3 receipt; amo, worst
emb 2.12e-5 / state 2.4e-6, tier identity 1.000000).

**The bars (pre-registered in the issue before the port):** G2 primary =
batch-1 bucket-128 interleaved A/B, `our p50 ≤ ORT-CPU p50`; falsifier = ours
slower ⇒ NEGATIVE, no retune. Secondary arms: buckets 64/256, batch 8.

## Box state

Both arms on **bmo** (M5 Ultra 30-core, quiet runner), interleaved chunk pairs
(rust subprocess ⇄ python ORT loop, alternating rounds, 4–5 rounds × 30–60
timed iters per arm per round, 3 iters warmup per round; per-arm medians of
round p50s). Bundle sha256s verified on bmo against the manifest pins before
any load (safetensors `920caaa4…`, encoder `f99a313d…`, state_step
`2d261631…`, tokenizer `6c8aaa9a…` — byte-identical to the amo bundle).

- PROVENANCE (pre-launch): `power=AC Power load=5.06 swap=870.06M canary=skipped powermode=0(auto) ane=ok` — preflight PASSED.
- PROVENANCE (post-cells): `power=AC Power load=5.19 swap=870.06M canary=skipped powermode=0(auto) ane=ok` — preflight PASSED.
- amo REFUSED the same cell earlier the same evening: `REFUSE — load average 7.03/7.12/8.12 exceeds MAX_LOAD=6.0 — a sibling session is on the box` (two sibling exclusive jobs: a seal-land gate and a riir-ai mirror gate) — the refusal is the box-state record; bmo took the cell.

## Results (median of round p50s, ms; ratio = ours / ORT)

| cell | ours | ORT-CPU | ratio | verdict vs bar |
|---|---|---|---|---|
| encoder b1 s128 (**primary**) | 23.136 | 3.003 | **7.70×** | **NEGATIVE** (falsifier fired) |
| encoder b1 s64 | 17.758 | 2.053 | 8.65× | NEGATIVE |
| encoder b1 s256 | 58.155 | 4.942 | 11.77× | NEGATIVE |
| encoder b8 s128 | 73.955 | 12.428 | 5.95× | NEGATIVE |
| **state step b1** | **0.0343** | **0.0709** | **0.484** | **PASS — ours 2.07× faster** |

Round-level stability: rust encoder p50 22.84–23.22 ms across 5 rounds
(spread < 2%); ORT 2.95–3.12 ms (< 6%); rust state p50 0.0340–0.0348 ms;
ORT 0.0677–0.0718 ms. Both arms warm (3-iter warmup per round), both
multi-threaded (gemm rayon pool vs ORT intra-op), same box, interleaved.

## Reading (honest, no spin)

1. **The state-step win is real and structural**: the cell is 0.4M params of
   small-Gemm chains (64/52-wide projections, 16×13 per-head memory) where
   MLAS thread-pool dispatch + graph-execution overhead dominates ORT's
   per-`run` cost; our single-process flat f32 path with 8-MFLOP
   single-thread cuts wins 2× at batch-1. This is the decision-serving shape
   (one entity stepped per tick) — the cell that actually runs per event.
2. **The encoder loss is equally structural**: 17M params of wide MatMuls
   (768/384-wide projections at S=128) — exactly the regime where ORT's
   MLAS SGEMM (blocking + micro-kernels) beats the generic `gemm` crate
   ~6–12×. The laya lane's lesson (Bench-649 class) applies: a competitive
   encoder CPU forward needs the tuned-kernel lane (Metal BNNS/MLAS-shaped
   GEMM, or the fused ktile path), not a re-port.
3. **What this means for the laya/reflex encoder tier (the cell's stated
   purpose)**: do NOT adopt the Rust encoder forward for CPU serving; the
   ORT/laya path stays. The state step COULD serve modellessly (2× under
   bar, G4 alloc census not yet run — example-only first per the issue's
   G4 caveat). The alderson thresholds/manifest vocabulary are portable
   regardless of forward owner.

## What the numbers do NOT prove

- alderson's marketing numbers (1.61 ms / 2,189 ev/s — their box, int8 arm,
  their harness = provenance only, never headroom; we ran the fp32 default
  posture).
- anything about LLM league rows.
- int8/quantized arms (out of scope per the issue).
- the `aldersond --bench` third arm (their Rust+ORT binary) was NOT built —
  the source lives outside the bundle and the two-arm question (ours vs
  ORT) is the pre-registered primary; disclosed as a skipped arm, not a
  missing bar.

## Machinery

- Driver: `.raw/alderson/i1368_g2_driver.py` on each box (gitignored lane
  working dir; the fixture + harness committed side is
  `tests/fixtures/alderson_g1_fixture.bin` + `src/bin/alderson-cell.rs`
  `--bench-subprocess`).
- Teardown at lane close: `.raw/alderson` (73 MB, re-downloadable from HF
  divergentlabs/alderson — Apache-2.0; pins re-verify on re-fetch).
- Full-pipeline throughput: not taken — batch-1 p50 IS the serving shape for
  the state step; the encoder is NEGATIVE at every shape so ev/s tables
  would decorate a loss.
