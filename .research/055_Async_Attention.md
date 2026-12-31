# Research 055: Async Attention — Causality-Preserving Output Delay for Decode

> **Source:** "Async Attention" — arXiv:2612.13771, Jonas Knupp, Sohir Maskey, Philipp Scholl, Kristian Kersting (Aleph Alpha Research + TU Darmstadt), submitted 2026-12-03. <https://arxiv.org/abs/2612.13771> (CC BY-SA 4.0)
> **Date:** 2026-12-11 · Session `zed-fe087095@m3`
> **Status:** Active — Gain verdict; lane filed at riir-infer Issue 1324
> **Related Research:** riir-infer 053 (PHOTON hierarchical KV serving — the architectural cousin: async is *scheduling over whatever KV exists*, PHOTON changes what KV exists; orthogonal), 048 (WhiteMatter cross-layer KV mixing — closed negative, unrelated mechanism)
> **Related Plans/Issues:** riir-infer Issue 1324 (async-decode lane: census-first + FlashMemory/dense-async 128K arm)
> **Classification:** Public (riir-infer is the public inference substrate; this note carries no private IP)

---

## TL;DR

Async attention delays the *use* of an attention output by a causality-preserving shift (`ĥt = xt + yt−n`; the paper studies n = 1 token, no layer shift), taking attention off the decode critical path. The delayed consumption buys scheduling freedom: CUDA side streams (with KV-split capping so attention does not starve concurrent layers), token-batched decode (one KV read shared by n+1 adjacent tokens → up to (n+1)× read reduction), deferred launches, and sparse attention on CPU over an offloaded KV cache (HNSW) with the one-token slack hiding the PCIe + CPU roundtrip. Priced at scale (~12B MoE, ~3.5T tokens, CPT-trained-in): −0.3pp average accuracy for 1.9–4.9× (dense GPU), 3.3–7.5× (sparse GPU), ≥52–124× (sparse CPU, constant 1.1 MB attention GPU memory to 10M context). **Crucially for us: the paper's own inference-time ablation shows a training-free single-layer conversion costs ≤3.0pp at every layer except one catastrophic choice (their layer 35: long-context 84.2→44.8)** — training merely sharpens the trade.

**Distilled for riir-infer (modelless, inference-time):** the whole mechanism is a *schedule*, not a model change — the shifted execution is mathematically equivalent to standard-with-shift, requires no training to *execute*, and schedules are swappable post-training. The transferable primitives: (1) the shifted-residual async op as a per-layer decode config; (2) the four decode schedules; (3) KV-split capping for SM sharing; (4) the CUDA-graph workarounds (deferred launch into the next token's graph is the graphs-compatible spelling); (5) the training-free per-layer conversion census as an eligibility instrument; (6) the general "slack-rider" pattern — one token × ~50 layers of slack absorbs any auxiliary work (drift-guard exact-twin sampling, KV requant, eviction scoring) off the critical path.

**Honest scope at our shapes:** the win regime is 128k–10M context. Our league decode rows are weight-read-dominated at ctx512 (~0.25% KV share — ~nothing) and marginal at ctx32k (~13% read share at the Q8 KV posture → ~1.1× ceiling); the paper's own dense-async gain converges to 2× *on attention latency only*. The concentrated value: the paused **128K FlashMemory lane** (bench 1214: quality PASS, wall 0.38×/0.22× vs dense, NOT promoted), where attention is the MAJORITY of the step (measured ≈72% context-scaling share — bench 907's 17.04–17.57 ms/token short-ctx vs bench 1214's 61.45 ms/token at 128K; corrected reads arithmetic agrees) — async execution is a *third re-open lever class* that postdates the T5 record, and plain dense-async (no selection machinery at all) is the simplest first arm.

---

## 1. Paper Core Findings

- **Async ops** (§3.1): `ŷt = op(xt−s)`, a causality-preserving shift `s = (n tokens, m layers)` in a D-dimensional time lattice. Any op (attention, FFN, MoE) admits an async version; delaying consumption grants scheduling freedom (overlap, batching, reordering) with zero new math.
- **Async attention** (§3.2): `ĥt = xt + yt−n` vs standard `ht = xt + yt` (`yi = 0` for i ≤ 0). K/V for token t are appended normally; token t's attention runs concurrently with everything after it; its output lands at token t+n.
- **Decode schedules** (§3.3–3.4), all mathematically equivalent, swappable without retraining:
  1. **Parallel on side streams** — attention(t) on stream `S_{t mod n}`; **cap KV splits** (~32–74) so the attention kernel leaves SMs for concurrent main-stream layers.
  2. **Token-batched** — every (n+1)-th token runs ONE attention call with queries t−n..t; one KV read serves n+1 tokens (2× at n=1); dense-async converges to 2× at long context, "governed by sharing KV reads of batched adjacent tokens".
  3. **Sparse async on CPU** — HNSW top-k=64 over fp16 KV in host DRAM; GPU keeps dense prefix + sliding window 512; slack hides GPU–CPU roundtrip + CPU search. Attention GPU memory constant 1.1 MB at 10M context; latency below the 12.5 µs measurement floor.
  4. **Deferred launch** — attention(t) as the first op of token t+1; the graphs-compatible spelling.
- **CUDA-graph constraint**: graphs forbid cross-graph stream async. Workarounds: multi-token full-graph capture; separate attention graph; deferred launch into the next token's graph; token-batching.
- **Results**: attention decode latency −48% to −99% across 128k–10M; model-level gains compound with sparsity; −0.3pp average accuracy after CPT (mixed per category); best schedule varies per (context, layer, hardware) — auto-tuned.
- **Training-free evidence** (Fig 8/11): converting any single full-attention layer to async *without training* loses ≤3.0pp per category at every layer except layer 35 (long-context 84.2→44.8, math&code 65.5→47.6). Layer choice is the dominant risk; the census is load-bearing, not decoration.
- **Attention-pattern signature**: async heads shift their needle focus +1→+2 (the delayed output arrives at the step producing that token); h-hop attention over h async layers needs h decode steps. Doubles as a wiring/engagement canary.
- **Limits**: token shifting alone does not speed prefill or sequence-parallel training (a *layer* shift would — future work, unmeasured); parallel schedules need spare throughput; the CPU arm inherits the search algorithm's accuracy/complexity; experiments limited to ~12B language models.
- **Prior art position** (§2 + our web verification, below): StagFormer (COLM 2025, arXiv:2501.15665) is the family's founding move — one-step sequence-axis staleness at fixed two-stack boundaries, whole-*input* staleness, trained-in architecture. Ladder-Residual (ICML 2025) uses stale *inputs* for TP-comm overlap. ScoutAttention/SparDA/InfiniGen *predict* next-layer queries/blocks to prefetch, consuming results in-time. The CPU-offload line (FastDecode, RetrievalAttention, HGCA, AsyncTLS, OmniServe arXiv:2603.12831) blocks on CPU attention or hides *transfer* latency, not consumption. **Nothing pre-2026-12-03 delays the consumption of the attention output itself as a reconfigurable per-layer decode schedule** (web sweep 2026-12-11, session `dd2fd426`, ~17 searches: headline verbatim, components, framing, ecosystem llama.cpp/vLLM/SGLang/MLX — no engine ships causal delayed attention).

---

## 2. Distillation

### 2.1 The modelless inventory (No-GD advocate, session `89d5651b`)

| # | Primitive | Stack surface | Gate class |
|---|---|---|---|
| 1 | Shifted-residual async op (one-slot per-layer output ring) | `transformer/attention.rs`/`attend.rs` batch-1 decode loop; per-layer `async_s ∈ {0,1}` config | bit-exact vs a *shifted-run* golden (equivalence is definitional); lossy-with-retention vs the incumbent |
| 2 | Side-stream parallel (CUDA) | cudarc decode lanes, 4090 | G2 tg128 ratio vs incumbent; walk pin vs the *shifted* reference |
| 3 | KV-split capping (SM sharing) | CUDA decode attention kernels; Metal analog = the `RIIR_GEMV_WG_OCCUPANCY` precedent | combined cell: unstarved main-stream latency + attention completion in slack; split-fold order pinned per Issue 940 |
| 4 | Token-batched shared KV read | `attend.rs` + Metal batched-attention kernels (prefill lane already batch queries) | per-row fold order must match the single-query kernel (determinism law); **marginal below 32k, material at 32k+ (~13% read share, Q8 posture), decisive at 128k** (§2.2) |
| 5 | CPU HNSW sparse attention over offloaded KV | CPU simd lanes + offload state (CPU sibling of `flashmemory_budget_metal`) | recall + ΔNLL retention; tg128 e2e; HNSW walk order pinned. **Unified-memory caveat: on Metal the offload motivation largely dies** (no PCIe; unified memory demand-pages fp16 KV); survives on the discrete 4090 |
| 6 | Deferred launch | decode-loop reorder; captured inside token t+1's graph | bit-exact vs shifted golden; near-zero risk; its real job is enabling graphs |
| 7 | CUDA-graph workarounds (a–d) | existing cudarc graph posture (`RIIR_PREFILL_CUDA_GRAPHS`) | capture validity, walk bit-pins, capture-arena memory census |
| 8 | Training-free per-layer conversion census | new `async_layer_census` bin beside `needle_eviction_gate`/`si_zero_shot_ppl`; frozen eligibility table as committed data | one frozen read per suite; determinism ×2 byte-identical; catastrophic-layer tripwire (>15pp category drop refuses the layer) |
| 9 | +1→+2 needle-shift diagnostic | `sink_audit`'s cfg-gated Q capture (`deltanet/forward.rs:1341` `sink_audit_q`) — add the async arm | engagement-proof-first (house law); bit-identity pin on unconverted layers; doubles as the wiring canary for 1–7 |
| 10 | **Slack-rider pattern** | decode-loop hook seam (the `multi_host` stage-seam shape); first rider = drift-guard exact-twin sampling (fixed-stride 1/256 readback currently ON the critical path) | latency-neutral (added p50 ≤ bar), outputs unchanged; pays only where aux work < slack |
| 11 | FlashMemory re-open via slack-hiding | `flashmemory_budget_metal` + async schedule arm | standing falsifier = the measured 0.38×/0.22× wall-ratio; bar pre-registered before re-run |

### 2.2 The honest arithmetic at our shapes (corrected per verdict round 1, session `6c3a1a76`; pinned from the checkpoint header — an earlier draft's config guess and its ~13% share premise are RETRACTED)

The Bonsai-2.5-27B config is pinned from its GGUF header (`plan402_gguf_probe.py`) + bench 1291: 64 blocks, full-attention **interval 4 → 16 full-attention layers** (blocks 3, 7, …, 63 — the 15 adjacent-in-subsequence FA pairs bench 1291 censused, candidate range "39->43 through 59->63"), **4 KV heads × head_size 256** — NOT the paper's 2 KV × 128 GQA. KV bytes per decode step = 2·L·4·256·bytes·16:

| KV posture | per ctx token | ctx512 | ctx32k | ctx128k | read share of step at 128k |
|---|---|---|---|---|---|
| **f32 KV — ⚠ ERRATUM 2026-12-14: this IS the serving posture** (`ternary_deltanet_gpu_forward.rs:851/854` — the hybrid decode cache prefixes are f32; the 1211 fold is gemma2-path, the qwen35 Q8KV prefill arm is default-OFF) | **128 KB** | 67 MB | 4.3 GB | **17.2 GB** | **~72%** — matching the empirical prior |
| ~~Q8 KV~~ (the 12-11 draft's assumed posture — WRONG for this lane) | ~~32 KB~~ | ~~16.8 MB~~ | ~~1.07 GB~~ | ~~4.3 GB~~ | ~39% |
| bf16 KV | 64 KB | 33.6 MB | 2.15 GB | 8.6 GB | ~56% |

**ERRATUM (Issue 1324 POSTURE AMENDMENT, the round-2 ±10pp rule fired):** the 12-11 draft read the Issue-1211 fold as the hybrid's serving dtype — wrong lane. The serving decode cache is f32; S_K re-derives (|𝒦|/16 × 0.72) and the T2a bar re-derives to **≈ 1.18** recorded in-issue before booking. The league-shape conclusions stand (ctx512 ~0.5%, ctx32k ~39% now); the 128K window strengthens (17.2 GB reads/step IS the majority cost).

**Empirical anchor (the load-bearing number):** bmo Bonsai-27B decodes **17.04–17.57 ms/token at short context** (56.7–58.7 tok/s — bench 907: "1-box decode on idle bmo 17.57 → 17.04 ms/token (58.7 tok/s)"); dense at 128K = **16.29 tok/s = 61.45 ms/token** (bench 1214). The context-scaling share of the 128K step is therefore ≈ **72%** ((61.45 − ~17.3)/61.45) — KV reads plus attention compute plus everything else that scales with L. The corrected reads arithmetic (~39–56%) and the empirical ~72% AGREE: **attention is the MAJORITY of the 128K step, not a minority.** The earlier draft's "~13% of the 128K step" premise — which had driven a too-lenient 1.05× bar — was wrong ~5×; the lane's T2a bar is derived from T1b's PINNED arithmetic read share (S_K = |𝒦|/16 × 0.39 at the Q8 posture; recorded bar ≈ 1.10 for the full set), with T0's serving-path measurement SANITY-CHECKING that share, gating T3, and setting T2b's slack budget — never the bar's source (round-3 wording nit, fixed).

Consequences: (a) league ctx512 rows gain ~nothing (0.25% share); ctx32k is a ~13% read share at the Q8 posture → a ~1.1× ceiling — marginal but above noise, gated on T0's measurement; (b) at 128K the ceiling is the paper's honest one — token-batching halves the read share (~20% step saving at Q8) and async overlap hides more → a **~1.3–1.6× model-level window**, which is what makes the paused FlashMemory lane's re-open worth a pre-registered cell; (c) the interval-4 hybrid pattern is why census and bars are per-converted-set (T1b): converting k of the 16 FA layers captures k/16 of the read share.

### 2.3 Fusion map (per-family rows — the §1.6 artifact requirement)

| Family | Surface grep run | Verdict |
|---|---|---|
| **refine** | `grep -rln "decode\|attention" riir-refine/src` → eval fixtures + payload codec only; the opt-in `ternary_inference` arm is a short-ctx quality-first clippy-prompt generator | **Not-transferable** — no LLM decode on any default rulewright path; scheduling gain has no consumer |
| **rethink** | `grep -rn "ESC_OVERLAP" riir-rethink/src` → the private decision-engine surface, ESC plane (`RIIR_RETHINK_ESC_OVERLAP`, think-leg dispatch overlaps the cheap leg) | **Adjacent, not-transferable** — overlap-without-delay of a hosted think leg; no decode; the async-op genus (latency hiding by dependency relaxation) is the same physics one layer up |
| **instinct** | `EscalateSpec`/arena/serve-edge tree — modelless, no decode | **Not-transferable** |
| **reflex** | `grep -rln "pick_latch" riir-reflex/src` → `serve.rs`, harness runner | **Corroboration** — pick_latch IS stale consumption of a pick (one-step selection hysteresis); G3 measured NEGATIVE (Bench 176: hold costs accuracy, banking77 −8.0pp, "the stream's churn is SIGNAL"). Same physics as the paper's accuracy cost, larger magnitude on decision-critical paths — the cross-domain confirmation that staleness cost scales with path criticality |
| **game (riir-ai / mmorpg-render)** | glossary + ambient/limelight rules | **Corroboration** — `riir-simloop` already ships the async-op shape by design (tick → snapshot → consumed next tick); mmorpg-render's ambient staggering budgets work by attention (limelight rings = sparsity, the paper's schedule 3 cousin at frame cadence) |

### 2.4 Path 0 — training-target decomposition (model-based advocate, session `62ad0669`)

| Component | Modelless analog? | Notes |
|---|---|---|
| Async output shift `ĥt = xt+y_{t−n}` | **YES** — pure runtime schedule change; executable today, mathematically equivalent to standard-with-shift | The paper's own Fig 8/11 is the training-free existence proof |
| CPT to recover accuracy (168B continuation + 80B mid + 18.5B SFT from a 3.19T checkpoint) | **Partial** — training-free conversion already ≤3pp except bad layer choices; CPT sharpens to −0.3pp | Arithmetic-closed at our scale: 27B CPT ≈ 6·N·D ≈ 4.3e22 FLOPs ≈ **456 GPU-years on a 4090**; bf16 weights alone (54 GB) exceed 24 GB VRAM. NOT affordable; also NOT wanted per the paper's own residual-cost evidence |
| Layer selection {10,20,30,40} | **YES** — the paper's inference-time sensitivity ablation IS the selection instrument | Census-first (item 8); their layer-35 collapse proves the census is load-bearing |
| Decode schedules (parallel/batched/deferred/CPU-sparse) | **YES** — pure scheduling, swappable post-training | — |
| HNSW-on-CPU sparse attention | **YES** — standard modelless retrieval library | Metal unified-memory caveat above |

**Path 0.5 verdict: training REDIRECT with justification.** The recipe is not applicable at stack scale (arithmetic above; no owned-model CPT loop exists; the league checkpoints are frozen inference artifacts), and the paper's own data says training recovers only a residual the training-free path mostly avoids. Conditional micro-experiment (filed as a gated row in Issue 1324, NOT run): 0.4–0.8B model, training-free single-layer probe, ~23 GPU-h CPT (~1B tokens, requires building a small full-CPT loop — a build, not an existing lane); trigger = (async path ships in riir-infer) AND (128K lane revived with a serving consumer) AND (census ≤3pp on our evals). Recipe scraps worth recording: checkpoint-averaging (mean of last 4) is adoptable in twinarm/LoRA adapter freezing at ~zero cost — recorded, not filed (marginal vs the winner law's existing gate); "convert architecture mid-pretraining on ~8% of token budget" is a proven cheap-adoption pattern for any future from-scratch draft/decision model.

### 2.5 Coverage defenses (§3.6 — negative-coverage claims carry the evidence bar)

- **"No async decode lane ships in riir-infer"** — grep evidence: `side.?stream|async_atten|defer.*launch|overlap` over `src/` + `crates/riir-infer-{gpu,dist}/src` → all hits are unrelated (cache-overlap metrics, `copy_nonoverlapping`, exemption-set overlap census); `batch.*decode|shared.*read|adjacent.*token` → GQA shared-KV reads across *heads* (`transformer/attention.rs:449`), not across *adjacent tokens*; `offload|cpu_atten|host_memory|hnsw` → zero decode-offload lane. Decode is batch-1 sequential (`qwen4_moe/forward.rs:14`).
- **Closest internal cousins, read not title-judged**: 053 PHOTON (changes *what KV exists* — vertical compression; orthogonal to *when it is consumed*), flashmemory_budget_metal (KV *selection* — async makes selection affordable or obviates it), multi_host (pipeline-parallel across *hosts* — the stage-seam shape is the slack-rider hook), kv_share_align / kv_depth_census (KV sharing/merging censuses — closed lanes, different axis).
- **Internal-first grep**: `2612.13771` + `"Async Attention"` over every workspace `.research/.plans/.docs/.issues` = zero hits (control string `2610.42147` hit → instrument live). First distillation.

### 2.6 Stationary-surface check

N/A — this is a scheduling/latency paper, not a dynamics-signal paper; no churn/slope signal is being wired onto any exact gate. (The census, if landed, is a frozen-read instrument, not a monitor.)

---

## 3. Verdict

**Tier: GAIN.**

- Q1 (no prior art): the *paper's* mechanism is prior-art-clean per the web sweep — but that is the paper's novelty, not ours; we claim application, not mechanism novelty.
- Q2 (new behavior class): no — a scheduling/latency improvement, not a capability class.
- Q3 (product selling point): no serving product of ours advertises decode latency as a capability.
- Q4 (force multiplier): connects to ≥2 surfaces (FlashMemory 128K lane, CUDA decode lanes, slack-riding aux work) — GOAT-tier framing per the house ladder (KV/scheduling class), not Super-GOAT (no latent-to-latent insight; systems scheduling).

Per the ungoat discipline, the gain is filed with its proof paths: **riir-infer Issue 1324** (census-first + dense-async/FlashMemory 128K arms + the gated 4090 probe + the conditional CPT row), pre-registered bars in the issue. Feature flag discipline: any implementation is opt-in promote-only until a GOAT cell passes; async outputs differ from the incumbent by design → **lossy-vs-incumbent posture, retention-gated promotion** (per-family needle + ΔNLL, the f16B precedent), bit-exactness claims only ever vs the *shifted reference*.

**MOAT gate (riir-infer, public substrate):** decode scheduling/kernels are squarely the substrate moat ("kernels, serving posture, shipped public"); this note is public-safe (no private IP; the paper is CC BY-SA and our mapping carries no moat content).

**Watch items (not filed):** a *layer*-shifted async op would reach prefill (our pp512–32k rows are the big league rows) — unproven in the paper (future work, accuracy of layer shifts unstudied, h-hop compounding); re-examine if a follow-up paper measures layer shifts. StagFormer's citation graph + OmniServe's lineage are the convergence watches. Paper accuracy number is single-source (their own pipeline) — the −0.3pp and the 1.9–4.9×/3.3–7.5×/52–124× claims are their reported cells, never ours.

---

## Provenance

- Paper fetched full-text (PDF via r.jina.ai) 2026-12-11; abstract page cross-checked.
- Subagents (one spawn round, parallel): No-GD advocate `89d5651b`, Model-based advocate `62ad0669`, Web prior-art search `dd2fd426` (~17 searches; StagFormer mechanism verified at source; venues corrected: StagFormer COLM 2025, Ladder-Residual ICML 2025, ScoutAttention DAC 2026, SparDA NeurIPS 2026, NOSA EMNLP 2026, RetroInfer VLDB 2026, RetrievalAttention NeurIPS 2025; **OmniServe arXiv:2603.12831** surfaced as the paper-map-missed closest "late aggregation" precedent). Advocate code-facts spot-checked by the coordinator: bench 1214 T5 quote read at `.benchmarks/1214_i1117_metal_trio_128k_t4.md:43`; `sink_audit_q` seam at `deltanet/forward.rs:1341`; `RIIR_RETHINK_ESC_OVERLAP` in the private ESC plane; pick_latch files listed above.
- Verdict: `request_verdict` round 1 session `6c3a1a76` = **REVISE** (five revisions: §2.2 arithmetic off — config guessed 2 KV×128 vs the pinned 4 KV×256 and the 128k KV figure 4× low; the ~13% share premise contradicted by bench 907 vs 1214; single-layer census insufficient for a multi-layer arm; canary wording; bars to be share-derived). All five applied; **round 2 same session = AGREE** (revisions verified against source; one pre-booking condition — S_K pinned to the arithmetic-read-share definition, T2a bar value ≈ 1.10 recorded in Issue 1324 before any booking — discharged in the same session with the reviewer's prescribed sentence); **round 3 final AGREE** (two wording nits fixed in the landing commit). **Post-verdict erratum 2026-12-14 (within the round-2 S_K pin's own posture-agnostic terms):** the serving posture is f32 not Q8 — §2.2 table amended, Issue 1324 POSTURE AMENDMENT records the re-derivation (bar 1.10 → 1.18) before any booking; the verdict's arithmetic-form conclusions are unchanged (the ±10pp amendment rule anticipated exactly this class).
