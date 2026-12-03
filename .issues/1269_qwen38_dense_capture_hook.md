# Issue 1269: the qwen3.8 dense capture hook — a `batched_mlp`-equivalent write-site in the qwen3.8 prefill path, unlocking the league-relevant alignment-census cells
**Status:** LANDED 2026-12-03 (zed-6aa0dae1@amo, `a9b08407`) — CLOSED BY DISCOVERY + GPU POSTURE: all three deliverables discovered ALREADY in-tree (probe-corrected below); the real gate was the CPU prefill's ~110 GB f32 residency at 27B — solved by the GPU decode capture posture (`i1269_census_capture`, the Metal dense session), and the FIRST CELL is green on the real league checkpoint (receipts below). The remaining cells ride the now-unblocked lane (see Re-scoped cells).
**Lease closed:** zed-6aa0dae1@amo, 1796264523, expires 2026-12-05T10:00:00+00:00 — folded at landing; the record is this file + `a9b08407`.

## LANDED 2026-12-03 (`a9b08407`, amo Metal) — the premise probe + the GPU capture posture + the first receipt

**PREMISE CORRECTED (probe evidence, all three deliverables already in-tree):**
1. The qwen3.8 family is **arch `qwen35`** in GGUF-land (the local league checkpoint `qwen3.8-27b-Q4_K_M.gguf`, 16.8 GB, digest `ce14c95531256552…`: `general.architecture = qwen35`, 39 kv rows). The loader accepts it.
2. The **MTP tail is already handled**: `qwen35.nextn_predict_layers = 1` → `n_main = block_count − nextn` (gguf_loader.rs `qwen35_deltanet_config_from_gguf_metadata`: "main stack only — MTP blocks excluded"); blk.64 carries the `nextn.*` tensors (`eh_proj/enorm/hnorm/shared_head_norm`) and is excluded; the Metal dense session's config does the same (`Qwen38WgpuConfig::from_gguf`). The main stream is 64 layers (48 GDN + 16 FA at interval 4).
3. Quant coverage is **complete** (`dequant_f16_to_f32`: Q8_0/Q4_K/Q2_K/Q3_K/Q5_K/Q6_K/F16/F32/BF16).

**THE REAL GATE: memory, not the loader.** The CPU prefill capture dequants ALL weights f32-resident: 27B × 4 B ≈ 110 GB > 96 GB (amo/bmo) > 64 GB (m3). No CPU rig can run the 27B census cell as written. The unblock is the serving tier: the Metal dense session keeps weights VERBATIM packed (Q4_K in-kernel, ~15 GiB) — the league posture.

**THE GPU CAPTURE POSTURE (`i1269_census_capture` bin, riir-infer-gpu, feature `alignment_census_gpu` = [qwen38_wgpu, riir-infer-core/alignment_census, dep:blake3]):** loads the league Q4_K_M via `Qwen38WgpuForward` (packed in-kernel), decodes the probe window ONCE with ALL 64 layers captured through `forward_token_capture` (the same post-layer-residual tap the CaptureSink observes — the forward is byte-identical to the shipped league decode lane); states rebuilt into the sink.resids layout; the KL snapshots ride the same pass (decode logits at `prefix−1` = the CPU prefill's prefix logits). Census arithmetic + `rotate_model_states` + ALGC1 artifact consumed from the core module (the rotate hoisted bin-private → core `alignment_census` — one home, the CPU bin consumes it too; fixture battery 9/9 after the move).

**FIRST CELL receipts (amo Metal; PROVENANCE power=AC Power load=5.88 swap=6044.19M powermode=0(auto) ane=ok):**
- Window: `tokens[976375..976631]` (256), corpus digest `0ea70685f7435cb9` — **byte-compatible with the 1268 cells** (the same corpus selects the same window across postures, by construction).
- **Rotated-copy falsifier: ALL terms 0.000000** (state/koopman/haar_c/haar_d/kl_mean/kl_max), 104 rows, artifact digest `5e9172e2…` — ×2 runs **byte-identical = G1 determinism on the real checkpoint**. Capture 41.5 s + load 22.6 s + census 8.1 s.
- **Self-pair: ALL terms 0.000000**, digest `d1df5034…`.
- Foreign-synthetic band at real scale rides the fixture battery (gated, 9/9) + the 1268 real foreign cell (0.8B vs 2B reads 0.24 state ≠ 0); the captures' provenance is the league forward itself (its logits are the league lane's, gated G1–G4 + the 1176/1146 cells).

## Re-scoped cells (the lane is now UNBLOCKED; nothing here is a hook gap anymore)

- **Cell 2 (quantization drift)** — the Q4-family side is READY NOW: any Q4-family pair (e.g. Q4_K_M vs unsloth UD-IQ4_XS / Q4_0) loads through the packed route (~15 GiB each); the Q8_0 side stays memory-gated (its host-dequant → F32-upload route at 27B ≈ 110 GB device + the transient host vec). Pair cell = a rig window on the 4090 (cudarc has the same verbatim-residency shape) or a second Metal window.
- **Cell 3 (cross-family)** — needs matched POSTURES (GPU×GPU or CPU×CPU); a GPU capture path for the small qwen3.5 members is open (the 0.8B is Q8_0 → F32 route → loadable on Metal: ~3.3 GB device — feasible, unran).
- **The ternary pair** (Bonsai-2 vs 2.5) still rides the SEPARATE ternary capture hook — unchanged, not this lane.

## The gap (original, kept for the record — superseded by the probe above)

The alignment census capture seam rides exactly ONE write-site: the **qwen35-hybrid dense prefill's `batched_mlp` hook** (`prefill_qwen_deltanet_into` + `CaptureSink`, landed 1268 first act). The qwen3.8 body has its own lanes — the Metal/CUDA dense prefill (`qwen38_dense`, issue 1176's league posture) and the dspine CPU oracle (Bench 959) — and **none of them carries a capture hook**. `load_qwen_deltanet_weights_gguf` pins `general.architecture == "qwen35"` (gguf_loader.rs:1877), so a Qwen3.8-27B GGUF refuses the census bin at the loader today. The census bin's ternary refusal is the same gap class for the ternary body.

## What (one slice, three deliverables — DISPOSITIONS at close)

1. **The loader arm** — DISCOVERED EXISTING (arch qwen35 + full K-quant coverage + the nextn MTP-tail exclusion; probe receipts above).
2. **The capture hook** — DISCOVERED EXISTING for the dense body (the batched_mlp sink is body-generic over arch-qwen35 files); the 27B route needed the GPU decode capture (LANDED, this close).
3. **The verification gates** — EXISTING (the fixture battery 9/9 + the rotate falsifier), proven at the real 27B scale by the first-cell receipts above.

## The cells this unlocks (pre-registered order — see Re-scoped cells for the live state)

1. **qwen3.8 self + rotated** (the hook's own falsifiers — the first receipt).
2. **qwen3.8-27B dense pair** — the league checkpoint against itself across quantizations (Q4_K_M vs Q8_0 — a REAL quantization-drift cell: the lossy-surface question the 1268 instrument was built for), or against a fine-tune.
3. **Cross-family**: qwen3.8-27B vs qwen3.5-2B (the 1268 v2 foreign band is the within-family reference; this cell measures the CROSS-family band — expected well above the same-family 0.24 state read, likely near the independent baseline).
4. Downstream, the **Bonsai-2 vs 2.5 ternary pair** still rides the SEPARATE ternary capture hook (the spike-code-census lane's follow-up) — 1269 does not close it.

## Gates (pre-registered)

- G1 determinism ×2 on real stores (the kv_depth_census receipt standard; SplitMix64 digest-keyed probe window, the 1241 pattern).
- Rotated-copy ≈ 0 on the qwen3.8 body (within the v2 payload's per-row k disclosure; quote the k column, never pool blind — the 1268 v2 law).
- The foreign band quoted against the regime baselines (the v2 receipt's baseline table: independent-Gaussian ≈ 1.39/1.14/0.71 at levels 0/1/2 — same-family foreign read 0.24 state / 0.46 koopman against it).
- The 27B pair cell runs on a rig (`agent-mail rig run --est`), never m3 — 27B prefill is rig-class even at CPU.

## Route

Unowned; claims with a lease. Sibling materials: `Qwen/Qwen3.8-27B` GGUFs exist publicly (unsloth/Qwen3.8-27B-GGUF et al. — pin the file + sha256 at claim, never `main`-float; the z-lab DFlash2 GGUF is the DRAFT head, arch `dflash`, NOT the base — do not capture it as one). Provenance: riir-infer Issue 1268 (second act, 2026-12-02) → this issue; the owner's 2026-12-02 direction ("why not 3.8 — the league family") is the routing authority.

Session: zed-m3-algcensus, epoch 1796217172
