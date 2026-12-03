# Issue 1269: the qwen3.8 dense capture hook — a `batched_mlp`-equivalent write-site in the qwen3.8 prefill path, unlocking the league-relevant alignment-census cells
**Status:** open — claimed 2026-12-03 (zed-6aa0dae1@amo): PREMISE CORRECTED by probe (see below) — the loader arm, the capture hook AND the MTP-tail handling all already exist in-tree; the real remaining work is the GPU-side capture posture + the first receipt cell (the 27B CPU capture is f32-residency-infeasible). Scope re-cut to the Metal dense-session capture lane.
**Claimed:** zed-6aa0dae1@amo, 1796264523, expires 2026-12-05T10:00:00+00:00

## The gap

The alignment census capture seam rides exactly ONE write-site: the **qwen35-hybrid dense prefill's `batched_mlp` hook** (`prefill_qwen_deltanet_into` + `CaptureSink`, landed 1268 first act). The qwen3.8 body has its own lanes — the Metal/CUDA dense prefill (`qwen38_dense`, issue 1176's league posture) and the dspine CPU oracle (Bench 959) — and **none of them carries a capture hook**. `load_qwen_deltanet_weights_gguf` pins `general.architecture == "qwen35"` (gguf_loader.rs:1877), so a Qwen3.8-27B GGUF refuses the census bin at the loader today. The census bin's ternary refusal is the same gap class for the ternary body.

## What (one slice, three deliverables)

1. **The loader arm**: a `load_qwen38_*` (or the existing dspine CPU-oracle loader promoted) accepting arch `qwen38` into the same config/weights vocabulary the prefill consumes. Refuse loud on shapes the forward does not implement — never a silent fallback (the census-family law).
2. **The capture hook**: a `CaptureSink`-equivalent write-site in the qwen3.8 prefill path (CPU first — the dspine oracle posture — GPU arms later; the capture rides ONE whole-prompt prefill harvesting ALL layers, the 1268 seam shape; chunking breaks the row bookkeeping, never chunk).
3. **The verification gates** (the dense hook's bar, verbatim): fixture arms proving capture-then-rotate invariance on the qwen3.8 body (a seeded Givens chain over the captures must read d_Proc ≈ 0), self-pair ≈ 0, foreign-synthetic ≥ band; the bin dispatch extended (body detect BEFORE any weight load — the sink_audit lesson); `--rotate-copy` working on the qwen3.8 posture.

## The cells this unlocks (pre-registered order)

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
