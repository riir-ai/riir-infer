# Bench 1356 — Issue 1356 T1: the kv-read-census identity cell (KVREAD1)

**Status:** LANDED 2026-12-23 — T1 capture + identity control GREEN on the 0.8B dense control (the issue's first-cell class).
**Lane:** riir-infer Issue 1356 T1 (`kv_read_census` feature — implies `sink_audit` + `golden_nll`); Research 066 (arXiv:2611.36917) the mechanistic source; correlational cousin `kv_depth_census` (plan 640 T0.2, NOT-MERGEABLE) untouched.

## What ran

`cargo run --release --features kv_read_census --bin kv-read-census -- <Qwen3.5-0.8B-Base-Q8_0.gguf> --corpus <text> --n 512 --out kvread1_08b_n512.txt`

Two teacher-forced passes over the SAME corpus slice (riir-infer `AGENTS.md` + katgpt-rs `AGENTS.md` concatenated, 148,699 bytes → 44,590 BPE tokens; the corpus recipe is the record — `chat_probe` is not present on this box):

- **plain arm**: the checkpoint's own posture (`HybridCache::with_layer_types_bounded` at the window, original `block_size`, no capture).
- **census arm**: the sink_audit census posture (`block_size = N` + the armed `SinkAuditQCapture`), then `SinkAuditKVCapture::extract` from the window cache.

Both arms score f64 golden NLLs (`GoldenNllScratch`, the Issue-959-T6 oracle — consumed, never forked) on positions 0..N−1 → targets tokens[1..N]; the identity gate judges mean |Δnll| ≤ 1e-4 (the `spike_census_t3_kv_ab` f16-arm G0 pattern). A miss refuses the run LOUD (the instrument is indicted, never the checkpoint).

## Results (0.8B dense control, n=512)

| arm | mean NLL |
|---|---|
| plain | 4.222682908 |
| census posture | 4.222682908 |
| **identity** | **mean_abs_delta 0.000000000, max_abs_delta 0.000000000 → PASS** |

- The EXACT-zero read is the honest expectation: the capture is a pure side-band (dedicated scratch fields; the cache sizing does not change arithmetic) — the gate exists to catch any posture perturbation and read none.
- Body: qwen35-hybrid dense, 24 layers / **6 full-attention layers** (3, 7, 11, 15, 19, 23), 8 heads / 2 kv heads, head_dim 256.
- Per-layer capture sanity (K/V row L2 means, n=512): K 32.7 / 34.0 / 35.9 / 37.2 / 33.7 / 32.7 — V 14.0 / 11.5 / 11.5 / 15.4 / 22.1 / **52.5** — the top-FA-layer V-norm spike is the shape T4's "unread layer" detector prices later (recorded, not verdict-bearing at T1).
- Smoke arm n=64: PASS identically (mean |Δ| 0.0), 10.1 s.

## Determinism (G1)

Two full n=512 runs → byte-identical canonical payload, BLAKE3 `91222310f324462ee22e7b13d448e8b477543b7fa2a8f1669d90a4b7cb845f8b` ×2.

## Gates

- clippy `-D warnings` at `--features kv_read_census` (lib + tests + the bin) — GREEN; default posture GREEN (the lane compiles to nothing; the bin refuses by name — the reader-protection row working).
- Module tests 7/7 (debug AND release), bin `--self-test` 5/5 arms (debug AND release).
- Canonical KVREAD1 payload + BLAKE3 pin; `kvread1` magic; determinism ×2 byte-identical (above).
- numbering + dual_allocation GREEN after the landing (the MALFORMED claim line this lane's steal commit introduced was reshaped in the same landing — the Issue-1226 blind class).

## Provenance

amo (M5 Ultra, macOS 27.2.1) · AC Power · mem free 55% · load 8.4 1m / 25.7 5m / 21.2 15m (sibling sessions' build load on the box — disclosed; the census is CPU-dense and wall-time-bounded, not a latency claim) · model `Qwen3.5-0.8B-Base-Q8_0.gguf` (LOCAL-KEEP pin) · n=512 identity pair wall 56 s.

## Not claimed

- No T2–T7 arm is measured here — T1 is the capture + identity instrument only; the reach/depth/lesion sweeps (and the retrieval arm's standing law) remain the issue's remaining tasks.
- The Bonsai-2.5-27B ternary interleave cell (the issue's second cell) needs an `--exclusive` window on bmo — not run here.
- Reliance-vs-redesign disclosure (the issue's falsifier 2) rides every future arm's artifact, not T1's.
