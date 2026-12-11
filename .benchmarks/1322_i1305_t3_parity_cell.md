# Bench 1322 — i1305 T3 real-parity cell: amo f32 CPU reference vs exllamav3-1.7.1 CUDA oracle

**Status:** PRE-REGISTERED (bars pinned 2026-12-09T23:40Z, BEFORE any oracle fetch or compare run — the measurements section is filled in a follow-up commit and adjudicated against exactly these bars)

## Posture

| Arm | Engine | Hardware | Precision |
|---|---|---|---|
| Ours | riir-infer `qwen4_moe` CPU reference f32 (`capture`, batch-1 sequential, eos-init PLE ring), commit `464d2bb6` (parallel-dequant, bit-identical to the Issue-001 scalar reference) | amo (M5 Ultra, AC) | f32 throughout; EXL3 routed experts dequantized per the verified CPU reference |
| Oracle | exllamav3 1.7.1+cu128.torch2.9.0 (`E:\qwen4-oracle_capture.py`), the pack author's own engine | 4090 (CUDA, Windows, `agent-mail rig run` Shared lane) | fp16 compute, fp32 accumulation (exllamav3 default CUDA posture) |
| Pack | catonooka `Qwen4-35B-A3B` EXL3 stock pack, 24 files, 31,504,776,986 bytes | both sides byte-identical download | EXL3 routed experts; trunk BF16; dense leftovers converted |

- 32 steps, batch-1 decode from position 0, **identical input ids** (the shared LCG `build_ids`/`default_ids` — verified equal by replaying the Python formula against `amo32.json`'s `ids` on 2026-12-09T23:38Z: `match: True`).
- Capture format: f32 LE, `steps × vocab` = 32 × 248,320 × 4 B = **31,784,960 bytes** both sides.
- Era disclosure carried: the pack was written by exllamav3 1.6.9 (outside the Issue-001 known-good list); both readers open it deliberately — the parity gate itself is the check.
- Oracle validity gate (must PASS before any parity read): the oracle's own `--self-test` — 2 full runs bit-identical (fingerprint equality). A non-deterministic reference would make every divergence attribution meaningless.

## Pre-registered bars (the falsifier law — issue 1305 line 72: the reference capture defines the tolerance; changing these later is a re-pin, never a drift)

1. **argmax agreement ≥ 31/32 steps** (≤ 1 flip tolerated — cross-hardware fp16-vs-f32 accumulation over a quantized 35B; the T0 expectation pinned at cell design).
2. **mean top-8 agreement ≥ 0.90** (per-step top-8 token-id set overlap, averaged over the 32 steps).
3. **max|Δ| per step disclosed** (report-only, no bar — it is the quant-band + reduction-order disclosure per the lossy-surface law; per-family note: EXL3 routed experts quantized, trunk BF16, embeddings/lm_head BF16-converted-f32 on our arm).
4. **Falsifier:** argmax < 31/32 OR top-8 mean < 0.90 ⇒ the cell is **FAIL**, filed as a finding with the near-tie margin analysis — never resolved by re-tuning the band (a band change is a deliberate re-pin recorded as such).

## Measurements (2026-12-10T00:05Z, zed-2ee83ca5@amo — captures landed, compare run)

- Oracle capture: `E:\qwen4-oracle.logits` + `.json`, fingerprint `902aeb2316c5c0f8c128e3fbd3ea6e4640743967c23a21cab5a550c12027d7f2`; oracle `--self-test` **PASS** (two full runs bit-identical, same fingerprint) — the validity gate holds.
- Ours: `/tmp/qwen4-captures/amo32.logits` + `.json` (32 steps, 729.5 s ≈ 23 s/step; pack open+validate 36.4 s), fingerprint `645ea16c5f1d5fcc246346114bb7f3b3234637ab49f07d9b0622101138725aa4`; our `--self-test` **PASS** (8 steps × 2 runs bit-identical, fingerprint `bc88f5999be8887b51313cd9efd03a47a2929964dc32c77cb9ee001eaff977f8`). Ids verified equal (both metas byte-equal id lists).
- Compare tool sanity: amo-vs-amo self-compare exact 0 (|Δ| = 0, argmax 32/32) — the reader is sound.
- Cross-invocation determinism receipt (2026-12-10T00:25Z, zed-7edb6ec9@amo): a FRESH process invocation of the oracle script (rig job `01a25d53-a1db`, the staged alloc-fix variant — recurrent states + QSA planes host-alloc'd, cache-after-load posture) reproduced the pinned oracle capture **byte-identically** — full SHA-256 `902aeb2316c5c0f8c128e3fbd3ea6e4640743967c23a21cab5a550c12027d7f2` over `E:\qwen4-oracle.logits`, plus in-run `--self-test` PASS (bit-identical run 2, same fingerprint). The recorded self-test was within one process; this receipt extends determinism across invocations — the FAIL attribution below is measured on a stable reference, not a nondeterminism artifact.
- Oracle env iterations (script vs exllamav3 1.7.1 API, all fixed on-box, record in git + this lane's history): `Config.from_directory` (registry factory; raw `Config(dir, model_classes)` is the arch-class ctor), `Model.from_config(config)` (base `Model(dir)` builds zero modules), `Cache(max_num_tokens)` + `batch_shape[1]` must be PAGE_SIZE=256 multiples, **recurrent state layers + QSA indexer planes are host-side allocs** — `Cache.alloc_state()` drops the device arg (calls `.alloc()` bare while every state class requires it; package inconsistency) so the script calls `cache.recurrent_layers[li].alloc(dev)` directly (31 layers: 30 GDN + 1 PLE; PLE keeps id_state on CPU by design) and materializes QSA `raw_k`/`pooled` planes via `layer.alloc(dev)` when `raw_k is None` (10 planes). Without these the first decode dies on meta tensors / `NoneType.shape`.

| Bar | Pre-registered | Measured | Verdict |
|---|---|---|---|
| argmax agreement | ≥ 31/32 | **0/32** | **FAIL** |
| mean top-8 agreement | ≥ 0.90 | **16/256 = 0.0625** | **FAIL** |
| max\|Δ\| disclosure | report-only | max 2.012e1 (mean 2.18 per-row abs Δ) | disclosed |

Per-step discrimination (numpy over the captures): per-step cosine(amo, oracle) = **0.42 / 0.24 / 0.45 / 0.51 / 0.57 / 0.25 / −0.05** at steps 0/1/2/3/7/15/31 — distributions essentially UNRELATED, and **step 0 (the very first token, fresh PLE ring + empty states) already diverges at cos 0.42**. Top-1 logit magnitudes match closely on both sides (≈ 11–13 typical, both arms) — the embed → hc-stream stack → lm_head SCALE machinery is right; the content diverges.

## Verdict: **FAIL** (both pre-registered bars 1 + 2) — structural, not precision-level

## Re-run (2026-12-11, post-`4a2934d8` PLE fix) — SAME bars, no re-pin

amo32_rerun (fingerprint `1ca04b98…`, fresh build at `4a2934d8` in `/tmp/i1305t3-target` — the compile line in job `53b13f20` confirms riir-infer-core rebuilt) vs oracle_rerun (fingerprint `902aeb2316c5c0f8`, bit-identical self-test, `E:\qwen4-oracle_rerun.*`): **argmax 19/32 (bar ≥ 31/32, FAIL), mean top-8 0.5508 (bar ≥ 0.90, FAIL)** — verdict **FAIL** again, but the STRUCTURE changed: per-step cosine starts **0.9954 at step 1** (near-parity, vs 0.42 pre-fix at step 0) and decays to 0.76–0.93 mid/late — the single-token path is fixed, the residual **accumulates over recurrence**. Suspects ranked: GDN recurrent state update fold order (our sequential fold vs their update — the Issue-940 surface), PLE ring advance, hc 4-branch state carry, QSA plane advance. Per-step max|Δ| grows 1.1 → ~5–10 (logits-scale noise ~fp16-class, but cos decay is structural). Artifacts: `/tmp/qwen4-captures/{amo32_rerun,oracle_rerun}.{logits,json}` + `rerun_compare.json` (per-step cos/max arrays + argmax lists). Next: per-layer hidden-state trace alignment at step 1→2→3 on both engines (the exllamav3 modules are python-callable; our side has `forward_token_trace_into`) — the first divergent layer at the SECOND step names the accumulating site (step 1 is clean; step 2 is the first state-carry read).

Attribution (recorded, not resolved): fp16-compute-vs-f32 accumulation CANNOT produce cos ≤ 0.57 — a precision-only divergence sits at cos ≥ 0.99 class. The first-token divergence localizes the defect to the SINGLE-TOKEN forward path itself (hc expand/mix, GDN block transcription — repeat-interleave heads + sigmoid output gate, QSA block — indexer/rope/norms, MoE router/renorm/shared, gated-residual re-injection), not state accumulation. **(RESOLVED by `4a2934d8` + the re-run above: the single-token defect WAS the PLE normalized-gated injection; what remains is the recurrence-accumulation class.)** Rank-order: (1) per-layer hidden-state trace both sides at 1 step — exllamav3 modules are python-callable (`module.forward(x, params)` in `model_ls.run_section`), monkeypatch-recording per-module output norms; our side adds a trace arm to the `qwen4_parity` capture — the first divergent layer names the module; (2) targeted fix; (3) re-run this cell against the SAME pre-registered bars (re-run, not re-pin — the bars stand). Artifacts kept until teardown: `/tmp/qwen4-captures/{amo32,oracle32}.{logits,json}` (fingerprints pinned above).
