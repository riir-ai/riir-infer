# Research 050: Lumine 2 — Hybrid-Backbone Context Serving (SASH), MTP-on-GDN Laws, and the Two-Timescale Memory Frontier

> **Source:** "Lumine 2: An Open Generalist Agent for Completing Full-Length AAA Games" — arXiv:2612.02332 (Tan, Hu, Yi, Zheng et al.; NTU/NUS/SJTU; 2026-12-01). Open weights + 8,788 h gameplay data + training recipe + serving engine, Apache-2.0 / CC-BY-4.0.
> **Date:** 2026-12-02
> **Status:** Active — lane-intel + one Path-0.5 plan filed
> **Related Research:** riir-infer 048 (WhiteMatter cross-layer KV mixing — the census lane this corroborates), riir-infer 026 (FOSCAR Q8KV fold)
> **Related Plans:** riir-infer 639 (MTP draft-block lane, closed), **riir-train Plan 727 (the MTP class-change pilot filed by this note)**
> **Classification:** Public (riir-infer note; no rethink-class content)

---

## TL;DR

Lumine 2 is an open 9B VLM game agent (Qwen3.5-9B hybrid: 24 Gated DeltaNet + 8 full-attention layers) that completes full AAA storylines in real time. Its serving-side content is directly in our lane: **SASH** two-timescale context management (sawtooth recent-history + sliding episodic history over hybrid GDN state), a **measured tree-vs-chain speculation law on hybrid backbones** (GDN state copy cost dominates: 51.5 MB/branch → 1.11× slower/token at T=8–16 vs chain), an FP8 serving ladder, and **joint-trained MTP** hitting 95.9% hop-1 free-run acceptance — against our vendor-twin record of 0/256. Verdict: **corroboration-heavy Gain**. The hybrid-state checkpoint/restore substrate SASH needs already ships here (`SpecStage::snapshot_state`/`restore_state`, the 1179 verify checkpoint, `verify_snapshot_gdn` + prefix snapshots, 734-arm8 `StateMirrors`); what does not ship is the online context-management **policy** on top (no consumer lane today — lane-intel only). The one actionable item — the closed issue-1253 lane's free-run zero-acceptance mystery (0.54 teacher-forced beside **0/256 free-run**, Bench 1278) — files as **riir-train Plan 727**: a zero-GPU wiring replay first (leg-B's greedy trajectory through leg-A's TF harness), then — only if the class question survives — a deployed-engine head refit via the existing BMTH fit lane (~10–30 GPU-h). No new-primitive claim: FlashStates/dasc/STree/Bole cover the serving class in published literature.

**Distilled for riir-infer (inference substrate):**
Three closed-form/derived laws any hybrid-GDN serving stack can evaluate offline, plus the coverage map:

1. **Tree-vs-chain crossover (hybrid):** `tree_overhead ≈ edges × state_bytes / copy_BW`. Lumine 2 measured 51.5 MB of 24-layer GDN state → 89.1–186.4 ms/pass at T=8–15 edges → fused tree decoding **1.11× slower per token** than linear T=4 chaining. Scaling: Bonsai-27B ternary GDN state ≈ 100–150 MB/branch → tree width 8 ≈ 1 GB copied per step. Chain strictly dominates for naive trees; **STree (NeurIPS 2025) / Bole (arXiv:2608.01651) make structured trees viable** — so the negative is naive-branching, not tree-in-general. Our lane rationale (639 chains-only) is corroborated and now carries a quantified cost model.
2. **Restore-vs-recompute crossover:** restore wins while `state_bytes/copy_BW < retained_tokens × prefill_per_token` — at 51.5 MB state vs a 100K-token prefill this is true by ~3 orders of magnitude (the paper's 24.4 ms/step-class saving at matched steps). Flips only at tiny retained contexts.
3. **Sawtooth context-footprint law:** `mean_ctx ≈ upper_sash_budget + sawtooth_ceiling/2` — their 41.4K measured vs 124K pinned-FIFO validates it; SASH's resets are also a **latency** lever (32.7 ms saved at matched step counts), not just memory.

---

## 1. Paper Core Findings (serving-relevant slice)

- **SASH context management:** 128K window = protected system prompt + **upper sash** (sliding window of ≤15 episodes: observation+thought+action reasoning turns) + **lower sash** (dense execution turns growing at 5 Hz, reset to zero at boundaries: new thought OR 120 turns). Promotion moves each new reasoning turn up before the reset. Upper-sash eviction edits KV **in place** (compact survivors + spin M-RoPE positions back, ~5.15 ms at 124.7K tokens, 57.9% of pin-bandwidth SOL). GDN state cannot have evicted episodes removed → offline replay audit: 84.1% of transitional history discarded with cos=0.99998 vs full retention; optional periodic state refresh every 10 episodes suppresses multi-slide drift (KL 2.78e-4 → 4.9e-5).
- **Hybrid-state checkpointing:** at each episode promotion the engine snapshots **all 24 GDN recurrent matrices + causal-conv buffers + 8-layer KV cursors + M-RoPE offsets**; a sawtooth reset restores it in one device-to-device copy with zero recomputation. This is exactly our `SpecStage`/1179-verify primitive applied to online context policy.
- **Serving ladder (RTX 5090 / H100):** R0 graphed-BF16 T=1 → R1 MTP chained T=4 (3.14 accepted/step; 95.9%/81.1%/57.1% per-hop) + CUDA graphs → R2 FP8 weights + phase-specific draft shortlists (64K reasoning → 4K action vocab; action vocab is a small closed set) → R3 FP8 KV (8×E4M3) + fused kernels + AOT → **156 ms** 20-token turn at 123K ctx (71.7% speed-of-light) / 100 ms H100 / 73 ms TP=2. Grammar-constrained sparse action projection (473-token closed grammar) trims action decode 0.81 ms/step.
- **Tree speculation negative on hybrid:** T=8/16 trees branch 51.5 MB × 7–15 edges = 89.1–186.4 ms/pass; 1.11× slower/token than linear T=4. "We draft a single chain rather than a tree… every branch would require its own copy of the 24 GDN recurrent states."
- **Training recipe:** two-stage CPT (399.2B tokens, 86.1% gameplay from 10K h/134 games, MTP auxiliary loss 0.1) → reasoning SFT with **inference-aligned sequence construction** (samples replicate the SASH serving layout; episodic history loss-masked). 256×H100 × 250h+21h. Multi-game generalist beats single-game specialists decisively (a Wukong specialist on 118 h fails to balance attack/defense; a Forza specialist on 19 h cannot drive; the generalist on the same data learns both). Reasoning training helps sustained tasks (navigation 67→83% arrival, melee 68→84% wins) but **actively hurts in unfamiliar rule regimes** (fixed-booth shooting: model reasons "walk forward", wastes runs, concludes the game is bugged).
- **§9 failure taxonomy:** control is no longer the bottleneck; multimodal memory + in-context learning at two timescales is the frontier (goal maintenance, memory span, failure reflection, resource planning, guidance-free goal setting, new mechanics, 3D navigation, unfamiliar combat rhythms).

## 2. Path 0 Inventory — merged panel + coverage greps

Advocates: no-GD (17 items, 15 feasible-modelless) + model-based (6 actionable, grounded). Coverage greps this session: `reset_deltanet_range|band_prefix|checkpoint.*gdn|snapshot.*state` over `riir-infer/**/*.rs` (20+ hits, read); §4 web sweeps (3).

| # | Paper component | Shipped analog (file) | Signal-diff (§3.6) | Row verdict |
|---|---|---|---|---|
| 1 | Hybrid-state checkpoint/restore (GDN+conv+KV+RoPE, dtod, zero-recompute) | **SHIPS**: `crates/riir-infer-dist/src/spec_fill.rs` `SpecStage::snapshot_state/restore_state` (+`restore_checkpoint`, bit-exact round-trip `tests/spec_fill_g1.rs::spec_checkpoint_restore_matches_codec_restore_bit_exact`); `qwen38_dense_cubecl.rs` L2823 (Issue 1179 T1 verify-loop checkpoint: GDN S + conv + KV, restore on partial draft mismatch); `qwen38_dense_cudarc.rs` `verify_snapshot_gdn` + `snapshot_prefix`; `prefill_cuda_full.rs` `wb_snapshot`/`StateMirrors` (734-arm8); `elementwise_cubecl.rs` GPU-side DeltaNet snapshot kernels | Ours: specdec draft rollback + offline rewind wire. SASH: the SAME primitive driving an ONLINE context policy (sawtooth restore at 5 Hz play). Primitive shipped; policy consumer absent | Coverage: PRIMITIVE ✅ / POLICY ❌ |
| 2 | Sawtooth + episodic-promotion policy (upper/lower sash, 120-turn ceiling, ≤15 episodes) | none | Pure context policy; no long-session serving lane exists here (league/bench posture is fixed-ctx) | **Extracted → lane-intel** (this note pins the law + the substrate it would consume). No issue: no runnable proof path, no consumer |
| 3 | In-place KV compaction + M-RoPE spin-back (online eviction) | partial: `kv_depth_census` + `sink_audit` are OFFLINE decision censuses; no online evict-and-reposition in serving | Census decides τ offline; SASH executes eviction online with drift audits (KL ≤ 0.047 over 30 slides; refresh rung optional) | Corroborates the census lane's purpose; online execution = lane-intel |
| 4 | Tree-vs-chain law on hybrid | `mtp_draft_block` (639) is chain-only; vendor twin record 0/256 free-run | Corroborates + QUANTIFIES (51.5 MB×edges arithmetic; 1.11×/token measured). Prior art STree/Bole contest the universal negative → the law is naive-tree-specific | **Extracted** (closed-form law, recorded above; pins 639's rationale) |
| 5 | Draft shortlists (64K→4K by phase) + grammar-constrained 473-token projection | none in decode paths; grammar-as-data ships adjacent (riir-grams / seal interaction vocab) | Closed-vocabulary action spaces enable shortlist projection; our serving is general text | Lane-intel (fires only if a closed-grammar decode consumer ever opens) |
| 6 | MTP **joint** auxiliary training (loss 0.1) | the league twin's drafter IS the checkpoint's **embedded `blk.64.nextn.*` block** (plan 639 L21-27; `qwen35.nextn_predict_layers = 1`; gguf_loader: "llama.cpp folds the model's MTP head into the GGUF as `blk.N.nextn.*` tensors") — a producer artifact, the joint class BY CONSTRUCTION (the producer's exact training procedure is not verifiable from our side; recorded as producer-artifact provenance). The separate `bonsai_mtp_head` (BMTH, riir-train 654+655) is the POST-HOC fit machinery. So "post-hoc vs joint" is NOT the unadjudicated variable behind 0/256 (round-1 verdict correction, adopted). The open variables: (a) free-run verify-path wiring — never replayed through the TF harness (639 chased the wiring suspects at TF only: double-norm + head-leg norm REFUTED, synthetic-seed fixed); (b) head-vs-OUR-engine numerics (folds, quant paths, hidden hand-off) | **→ Path 0.5: riir-train Plan 727** (T0 zero-GPU wiring replay → BMTH deployed-engine refit; the full-precision 0.8B joint-CPT arm DEMOTED — cannot speak to the ternary 27B deployment) |
| 7 | Inference-aligned sequence construction (train samples = serving layout, context loss-masked) | none — grammar QLoRA lanes slice context-free samples | Teaches using context without predicting it; near-zero-cost slicing change | Extracted recipe row (claim when a lane re-trains) |
| 8 | Single-session resident engine (history resident, no multi-tenant batching) | `RIIR_DECODE_RESIDENT` default-on macOS (issue 1165, plan 626) | Same posture, independent derivation | **Direct corroboration** |
| 9 | FP8 weights + FP8 KV ladder | `RIIR_Q8KV_FOLD` (Q8 KV, Metal, default-on); f16-B prefill twin (B-side bandwidth-bound, Bench 1223) | Same bandwidth-bound decode law, different arm; FP8 not portable to our Metal lane; Ada lane possible but no bar pinned | Corroboration |
| 10 | Adaptive thinking (trained first-token think/act gate) | model-bound as published; our analog family: ESC rate guard (rethink), kalman-est/hybrid-depth lanes; the "flawed thoughts hurt actions" finding matches ESC's demotion law | Corroboration only — the modelless analog's quality rests on its own calibration gates | Corroboration (rethink/instinct record-only) |
| 11 | Two-timescale multimodal memory taxonomy (§9) | modelless NPC memory ships: `episodic_sighting` (decay), `SpatialBelief` (sigmoid confidence decay on stale last_known_pos), `kin_tombstone` (death-site episodic), HLA 5-scalar sync | Thematic match; no mechanism transfer (9B VLM agent vs modelless cognition) | Corroboration (riir-ai record-only) |
| 12 | BC data laws (95% idle discard, action quantization, chunk-at-cadence) + multi-game>specialist | no active BC lane; NPC brains are program-synthesized (`wsp-author`) | Observation rows; mixture-vs-specialist A/B proposals cheap but unclaimed | Record-only (note + plan-727's corpus notes) |

## 3. Prior-Art Map (§4 — what the paper does NOT get novelty for)

- **Hybrid state checkpointing / online context management:** FlashStates (arXiv 2611, Arbitrary State Checkpointing decoupled from KV block boundaries), dasc (arXiv:2608.30386, decay-aware recurrent-state compression for hybrid serving), SGLang hybrid support (Mamba-state eviction + prefix caching, pytorch blog), WEAVE (state-change compression, OpenReview), vllm-project/router #436 (hybrid state lifecycle). → SASH's serving mechanism is an application of a known class.
- **Tree speculation on hybrid:** **STree** (NeurIPS 2025, speculative tree decoding for hybrid SSMs) and **Bole** (arXiv:2608.01651, tree speculation for hybrid-attention LMs) make trees viable via structured approaches → Lumine 2's negative is the NAIVE branching cost, not the class. Cite both sides when quoting the law.
- **Joint MTP training:** established — DeepSeek-V3 MTP, Gloeckle et al. 2024 (multi-token prediction), Megatron Bridge MTP docs, EMNLP 2026 findings (MTP training-regime decomposition). → Plan 727 is an adjudication at our scale, not a novelty claim.

## 4. Verdict

**Pinned claim (§1.5 precondition):** no new-primitive claim is made. The workspace claims are coverage-shaped: (i) the hybrid-state checkpoint/restore primitive SHIPS (`SpecStage`, 1179, 734) while SASH's online policy does NOT (no consumer); (ii) tree-vs-chain and restore-vs-recompute crossover laws are now recorded with quantified constants; (iii) the post-hoc-vs-joint MTP class question is unadjudicated and files as a plan. Distinguished from FlashStates/dasc by claiming nothing — citing them.

| Track | Verdict | Reason |
|---|---|---|
| (a) Modelless inference | **PASS** | Nothing modelless to build; the serving primitives SASH needs already ship; the crossover laws are recorded in this note (they are arithmetic, not mechanisms) |
| (b) Self-adaptive runtime | **PASS** | Corroboration only — ESC's demotion law already owns "reasoning can hurt"; episodic-decay memory lanes own the two-timescale shape |
| (c) Model-based | **GAIN** | This note (lane-intel + prior-art map + corroboration rows) + **riir-train Plan 727** (T0 zero-GPU wiring replay → deployed-engine refit, ~10–30 GPU-h, world 2 only). The 9B VLM-gameplay recipe itself is NOT applicable: 64k H100-h scale, no pipeline trains VLM game policies here; transferable recipe items inventoried as rows 6/7/12 |

**MOAT gate (riir-infer):** fits — public-substrate lane-intel for the GDN league + MTP + KV-census lanes, zero new deps, zero code. **Fusion priority:** priority #3 (inference-perf league) — correctly below the self-evolve stack; no higher-priority surface carries this mechanism (the decision family has no GDN serving).

**Proof-path discipline:** no GOAT+ claim is filed, so no fixture is owed. Plan 727 carries its own pre-registered gates (the 639 lane's legs) + falsifiers.

## 5. Corroboration rows for sibling lanes (record-only, no files there)

- **riir-infer plan 639 / Issue 1253 (MTP draft-block, closed):** chain-only posture corroborated with a cost model (Bonsai-27B: ~100–150 MB GDN state/branch → width-8 tree ≈ 1 GB/step copied). The re-open trigger is untouched — and the provenance reads sharper after round-1: our twin's drafter is ALSO a jointly-produced (embedded nextn) head, so Lumine's joint-class free-run success (95.9% hop-1) against our twin's 0/256 free-run is a deployment-delta contrast (engine numerics / free-run wiring), not a training-class contrast. Plan 727's T0 replay disambiguates.
- **riir-infer issue 1165 / plan 626 (resident decode):** independent corroboration of the single-session resident posture from a production VLA engine.
- **riir-infer plan 640 (KV depth-pool census):** SASH demonstrates online eviction with drift audits; the census's T0.2 pre-registration (τ_m) is untouched — SASH is segment-positional eviction, not similarity-based.
- **riir-ai NPC cognition:** §9's two-timescale-memory frontier is the same shape our modelless lanes already implement (episodic + decayed beliefs); no action.
- **rethink ESC:** "flawed reasoning actively hinders action execution in unfamiliar regimes" is the paper-side statement of the ESC demotion law. Record-only.

## 6. What is deliberately NOT filed

- SASH online context policy → no issue: no consumer lane, no runnable proof path (Ungoat law). The substrate (`SpecStage` family) + the footprint/crossover laws above are the pinned starting point if a long-session serving lane ever opens.
- Draft shortlists / grammar projection → no issue: no closed-grammar decode consumer in serving.
- Mixture-vs-specialist A/Bs, BC data laws, inference-aligned slicing → inventoried (rows 7/12); they route when a lane claims them, not filed speculatively.
- Lumine-as-local-teacher (9B on a 4090 manufacturing gameplay corpora) → owner-adjacent engineering call recorded in Plan 727's notes; not scoped by this note.
