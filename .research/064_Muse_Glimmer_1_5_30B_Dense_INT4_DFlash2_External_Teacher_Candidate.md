# Research 064: Muse-Glimmer-1.5-30B — Dense Multimodal at INT4, the DFlash-2 Drafter, and the External Teacher/Serving Candidate Record

> **Status:** RECORD — intake lane intel, filed regardless of gate outcomes (`../riir-rethink/.issues/074` task 1). G1 (harness read) / G2 (wall-clock) are RIG cells owned by the teacher-pointer lane (`../riir-rethink/.issues/066`) / decision-index-beat on activation; nothing here opens a kernel lane.
> **Sources:**
> - HF model card `meta-models/Muse-Glimmer-1.5-30B` (published 2026-12-18, Apache-2.0, knowledge cutoff 2026-02-28) — read live over the wire 2026-12-19 by the riir-rethink 074 lane; every card fact below is VENDOR-REPORTED, never a bar.
> - `../riir-rethink/.issues/074` — the pre-registered gates (G1–G3), the delegated verdict (claude_code reviewer session `fd1f0b2d`, round 1 REVISE → round 2 AGREE → round 3 confirmed, 2026-12-19), and the fleet-priority law.
> **Date:** 2026-12-20 (intake authored on m3)
> **Related Research:** 038 (Inkling 2 Mini — the demoted incumbent this candidate ranks above in the external class only), 014/018 (Locals + Qwenputer — the Apple-Silicon agent-serving cluster), 004 (DQ disaggregated quantization — the per-group-scale family), 031/032/037 (specdec family — the drafter-seat laws); `../riir-rethink/.issues/074` + `066` (the gate owners); `../katgpt-rs` model-scope law 2026-10-26 (Bonsai/ternary lineage stays first — unchanged).
> **Classification:** Public

## TL;DR

Meta's Muse-Glimmer-1.5-30B (2026-12-18, Apache-2.0) is a **29.6B dense** causal transformer + ~1.8B ViT-G/14 perception encoder whose vendor benchmarks target exactly the three models the owner named for demotion — and whose QAD INT4 artifact targets exactly our silicon (Apple M5+ Neural Accelerators, pre-Blackwell NVIDIA, CPUs). It is the top candidate in the **EXTERNAL teacher/decision-serving class only, UNPROVEN until G1–G3 pass** (rethink 074); it never ranks above the Bonsai-2.5-27B ternary lineage in fleet priority. For riir-infer this note records: (1) the **QAD INT4 scheme as quant-lane intel** — group-256 FP16 scales and a per-class KV quant split that lands adjacent to our own depth-banded findings; (2) the **DFlash-2 drafter seat** (~2.8B, 5 layers, QAT W4A16) read against our specdec laws — the acceptance-transfer lesson (Bench 924) and the free-run trap are the named risks; (3) the **serving-cluster read** — dense INT4 ≈ 15 GB resident fits the M5-class boxes; the 1M-context KV at local BF16/FP16 is the residency budget class; stock `llama-server` on the published ggml-org GGUF is the whole G1 posture (zero new kernels). Board standing is **UNKNOWN** — not on any JDI snapshot we hold (freshest read 274 entrants, 2026-11-06; the model released 2026-12-18); the JDI entrance check rides the next board re-pin.

## 1. The model (card facts, compressed)

- **Architecture:** 29.6B dense causal transformer + ~1.8B ViT-G/14 perception encoder (image+video in, text out). 52 layers, hidden 6656, GQA 32Q/2KV (16:1), head dim 128, SwiGLU FFN 19,968, vocab 202,048, 1M+ context.
- **Attention pattern:** [Local×3, Global] repeating blocks, SWA 2048, **gated attention** (a learned gate mixing local-window and global passes — same family as Inkling's attention residuals + message gate, R038 §1), RoPE θ=500k **local-layers-only** (global blocks position-free or differently-rotated — the card's phrasing; the GGUF header census is the T0 read when a serving lane opens).
- **Artifacts:** QAD-quantized INT4 (INT4 weights / INT8 activations — targets "Apple M5+ Neural Accelerators, pre-Blackwell NVIDIA, AMD/Intel, CPUs" — our boxes exactly) and NVFP4 variants; KV quantized per-class (**global** layers NVFP4/INT4, **local** layers BF16/FP16); **DFlash-2 drafter** (~2.8B, 5 layers, QAT W4A16) for speculative decoding; muse-inference engine (PyTorch/ExecuTorch/Helion — vendor stack, never our lane); **ggml-org GGUF already published** (the G1 posture needs no arch-support work).
- **Text-only serving skips the ViT-G tower** (the TensorFold bare-text-checkpoint precedent) — the decision-serving class never loads the encoder.

## 2. Quality record (vendor AA index v5.0.2 — provenance, never bars)

| Axis | Muse-Glimmer | Inkling 2 Mini | Qwen3.8-27B | Qwen4-35B-A3B |
|---|---|---|---|---|
| AA index | **34** | 20 | 20 | 25 |
| Output tokens/task | **66.2K** | 151.8K | 110.0K | 205.1K |
| DeepSWE | **74.1** | 48.2 | 49.1 | 63.0 |
| Terminal-Bench 4.1 | **34.9** | 5.6 | 5.6 | 21.2 |
| OSWorld | **32.1** | — | — | — (only multimodal model in this class) |
| AA-Briefcase Elo | **1547** | 1263 | 1391 | 1485 |
| **MBCT (multi-turn instruction)** | 52.3 | — | **52.9** | — |
| AA-Omniscience | −5.9 | — | — | **+2.0** |

**NOT uniform:** Qwen3.8-27B wins the multi-turn axis (52.9 vs 52.3) — the decision-serving axis itself — and Qwen4-35B-A3B wins AA-Omniscience. The demotions recorded in rethink 074 rows 2–4 (Inkling confirmed; Qwen3.8 league NOT demoted, only its board framing; Qwen4-35B parked at its natural checkpoint) are UNCHANGED by this candidate until G1/G2 pass. Savings attribution stays honest: the realized savings come from the demotions; adopting Muse-Glimmer ADDS a lane and saves nothing until it serves.

## 3. QAD INT4 as quant-lane intel

- **Group-256 FP16 scales** (the card's QAD scheme): a coarser group than NVFP4's 16-element E4M3 blocks, with FP16 per-group scale — the per-group-scale family (R004's DQ rows); the dequant cost per matvec falls with group size, the scale storage with it. LANE VERDICT: **INTEL — record-only.** No corpus routing; if a serving lane ever opens, the T0 is the ggml-org GGUF header census (`scripts/plan402_gguf_probe.py` class — read the arch keys before building against it).
- **Per-class KV quant** (global NVFP4/INT4, local BF16/FP16) is the card's own depth-banded precision posture — adjacent to OUR measured reads: the kv_depth_census T0.2 pre-registered league read closed `NOT-MERGEABLE` for τ_m = 0.5 (`.plans/640`), and the sink-window policy already splits local/global classes. The card's split corroborates the class split being load-bearing in vendor stacks; it does not re-open our τ_m read (re-open = a capture-space change, never a retune).
- INT8 activations on CPU/NV targets — the W8A8-class calibration surface; nothing ours moves until a lane exists.

## 4. The DFlash-2 drafter seat — read against our specdec laws

- ~2.8B, 5 layers, QAT W4A16 drafter for a 29.6B dense target: the vendor's own MTP-class twin. Our gates, should a serving lane ever form, are the specdec-verify discipline (parity, rejection, rollback, tree, measurement) — the pre-registered bars, never vendor-reported acceptance.
- **The named risks (ours, from the league record):** (a) **TF-acceptance does not transfer to free-run** — Bench 924's lesson, re-measured on the MTP leg-B cell (0/256 drafts accepted free-run); the DFlash-2 card claim carries exactly that exposure until a free-run cell. (b) The wall-clock estimate stands at **1.6–3.2× WORSE per task** (5–10× bytes/token for dense vs 3.1× fewer tokens/task ÷ the drafter's own cost) — G2's labeled drafter-on/drafter-off cells replace the estimate; "GOAT cannot mean higher-quality-but-slower-e2e" (rethink 074 gate G2).

## 5. Serving-cluster read

- Dense INT4 ≈ **15 GB resident** (2 files of record: amo/bmo 32 GB-class boxes fit; the M3-Max 36 GB class fits text-only). KV at local BF16/FP16 with 1M context is the residency budget class — our FlashMemory/1117 lanes read the same axis; no cell owed from this note.
- muse-inference (PyTorch/ExecuTorch/Helion) is the vendor stack — never our lane. **G1 = stock `llama-server` on the ggml-org GGUF** (`agent-mail rig run --est` on amo/bmo, too heavy for m3), incumbent = mammoth-1 via its loopback lane, the multi-turn MBCT-class axis MUST-PASS, ONE frozen read per the doctrine.
- Opponent-watch catches vendor-stack support organically (oMLX / Rapid-MLX / splash / TensorFold / vLLM / llama.cpp class); the JDI entrance check rides the next board re-pin — board standing UNKNOWN until then.

## 6. Lane verdicts

| Surface | Verdict |
|---|---|
| External teacher / decision-serving | UNPROVEN candidate — gates G1–G3 pre-registered in rethink 074; execution routes through the teacher-pointer lane (066) / decision-index-beat |
| Fleet priority | NEVER above the Bonsai-2.5-27B ternary lineage (model-scope law 2026-10-26, unchanged) |
| Arch-support issue | **G1-GATED** — do not file before the harness read passes (dense 29.6B, [L,L,L,G] SWA-2048, gated attention, local-only RoPE, 202k vocab, QAD INT4, DFlash-2 seat) |
| Corpus / mining | NONE this intake — card facts, no code read. The GGUF loader + muse-inference engine are FUTURE distill surfaces only if a serving lane opens |
| Quant lane | INTEL (§3) — the per-class KV split and group-256 FP16 scales recorded against our census reads |

*Intake authored by the rethink-074 claim lease (zed-b515ec8c@m3, exp 2026-12-21); facts provenance = the 074 lane's 2026-12-19 live card read.*
