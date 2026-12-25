# Research 067 — DoSA++ Query Folding for Sparse-Attention Indexing (family record + routing)

**Status:** DISTILLED — pending owner decision (record posture; no serving lane opened; owner decision DISCHARGED — see P2). Verdict provenance: gate session `d5d72257-12d4-4e9f-afc9-d618d5dff1b3` r1 AGREE 2026-12-22 (one negotiation covering both verdicts — this routing + the riir-refine 596 distill) + fresh re-adjudication session `5848a437-7133-43b2-a84c-d6d8f0fc417b` r1 AGREE after reviewer-session expiry on the first closing call (lifecycle event, not a failed round — the OptBench `20b19112` precedent); both final closing calls expired after the AGREE landed — the AGREE round is the verdict of record (the cap-round-AGREE precedent), conditions executed before this recording.

**Corpus half LANDED 2026-12-26:** riir-refine Batch 615 (Plan 590). Two code findings matter here: votes are not pooled across TP ranks (published ids are gathered, then every rank votes on the same rows), and sharing candidates across queries is valid only inside the intersection of their visible intervals.

## Source

- Paper: **DoSA++: One Query, One Scan for Sparse Attention** — Taosong Fang, Zhixin Pan, Fanxu Meng (Dots Studio, Xiaohongshu + BIT), 2026-12-22. Published alphaXiv-only (`https://www.alphaxiv.org/abs/2612.dosa-plus-plus-sparse-attention`, alphaXiv non-exclusive) — **no arXiv ID exists for DoSA++**; the predecessor **DoSA** is [arXiv:2610.13990]. Technical report PDF carried in the artifact repo (`dosapp_report.pdf`, 16 pp, read in full via the artifact).
- Artifact: `llm-sys/flash-indexer` (README + 2 PDFs only) → implementation repos **`llm-sys/dosapp-artifact`** (clone @ `48494e3a8e658eeb6ced1e7fc8fb2d5f9a15fc18`, 2026-12-22, no explicit LICENSE at artifact root — the implementation tree is an SGLang-derived `python/sglang/` tree; the SGLang fork `llm-sys/dosa-sglang` @ `582a8a151d5b14bd3b9d79e932a6390638d11e5a` carries Apache-2.0 in-tree; treat the artifact kernels as Apache-2.0-class provenance via the fork) and `llm-sys/dosa-vllm`.
- Upstream integration posture: **SGLang PR #44439 OPEN** (unmerged, 2026-10-15, GLM-5.2 TTFT 133.65 s → 70.40 s = 1.90× on 8× GB200; DoSA = certified-upper-bound predecessor); **vLLM PR #63381** referenced from the artifact README (state not re-verified this session — T0 duty if a lane opens).

## Mechanism distillation (modelless throughout)

DSA (DeepSeek Sparse Attention) pays a learned "lightning indexer": H gated signed heads `s_i = a_i·Σ_h w_h·A_hi·x_hi` (ReLU gates, Eq 1) score every visible key per query; at 1M tokens indexing = 73.0% (GLM-5.2) / 90.8% (DeepSeek-V3.2) of prefill GPU time. DoSA++ is a **training-free** approximate indexer with two ideas:

1. **Query folding** (Eq 4 + Prop 1): sample `ma=512` probe keys, score with the original H heads, take the top `⌈0.02·m⌉` as the calibration tail T, compute per-head empirical activation frequencies `p̂_h`, and fold `q̃ = Σ_h w_h·p̂_h·q_h` — ONE dot product per key screens instead of H. Prop 1 proves `q̃` is the mean direction of the upper tail (minimizes mean squared distance to the active directions). This fixes the LISA flaw (fused linear assumes every gate active → spurious reward when `w_h<0` and `x_hi<0`) by *estimating* gate activity instead of ignoring it.
2. **Group sharing + exact rerank**: 4 adjacent queries (2 global-folding + 2 local-folding over L=4 segments) each propose `≤C_max=16384` keys past a histogram-estimated cutoff `θ_r`; proposals OR-union over the common visible prefix (bitmask), ONE shared gather loads each key once for the group, and every query reranks the shared set with its ORIGINAL multi-head scores (Eq 7: `O_r = TopK(S ∪ C_r)` — the seed threshold τ_r gates writes, not the result). Recall certificate: a key is missed only if NO group member proposed it. At 1M/DeepSeek-V3.2, 2-global+2-local at 12K proposals recovers 98.91% of native top-K vs 90.31% global-only.

Numbers (their boxes, provenance): full indexer 14.17×–17.50× at 1M; end-to-end prefill 2.72×–6.04×; TTFT 471→78 s on DeepSeek-V3.2 1M; set recall >99.5% on RULER/LongBench v2/SWE-bench Verified. Served via SGLang, 8 GPUs / 2 nodes, FP8 KV. Kernel layer (artifact): FP8 E4M3 folded-query tile (γ = ‖v‖∞/448 per-direction scale, folded into the cutoff so the scan carries one scale per key), TMA producer + tensor-core scan + consumer compare producing keep bits, bitwise-OR union, shared-gather refinement `X_U = Q_group·K_U^T ∈ R^{4H×|U|}` (per-key saving: c−1 gathers for c proposing queries, +4−c exact score evaluations). Host: seed selection by cross-request vote pooling (≤1536 published Top-2048 rows vote; 12288 most-voted ids, ties to smaller id; canonical pair-swap permutation makes the hot set contiguous), five-byte selection records (monotone 20-bit score code + exact 20-bit key id, `Base=0xC00000` / `Invalid=0xFFFFF` sentinels), recovery via a device-scalar logical extent ordered before every recovery launch.

## Path 0 inventory (all modelless — no riir-train deferral)

| Component | Math or systems | Modelless-extractable | Analog in stack |
|---|---|---|---|
| Query folding Eq 4 / Prop 1 | math (mean direction of upper tail — closed-form average) | YES | no consumer (no gated multi-head indexer in any served model); formulation recorded here |
| Global/local segment folding | math | YES | none |
| Proposal union Eq 6 + exact rerank Eq 7 | systems pattern (cheap screen → exact rerank; recall certificate) | YES | two-stage screen→exact-rerank ALREADY ships in decision serving (see fusion map) — different domain |
| Shared gather refinement | kernel law (cross-query load amortization) | YES | corpus candidates (distill lane 596); our top-K emit family (gpu_187/20/149) composes |
| Histogram cutoff / thinning / vote-pooled seeds | host systems | YES | corpus candidates (distill lane 596) |
| Training extension ("Learning to Retrieve Efficiently", frozen-indexer targets for folded directions) | training | n/a | explicitly future work in the paper; **no DSA checkpoint in the serving set → no riir-train plan filed** (ungoat discipline: no consumer, no runnable proof path) |

## Routing verdict + per-family fusion map

Routing: inference-substrate family record → **riir-infer** (this note). The serving reality: **no DSA model is servable on any fleet box** — the evaluated models are DeepSeek-V3.2/GLM-5.2-class (671B+, FP8, 8×GB200/H100 nodes); the fleet serves Bonsai (ternary GDN hybrid) + qwen3.8 (dense), neither trained with a lightning indexer, so DoSA-style approximate *indexer* selection has no consumer. The paper is therefore recorded as (a) the DSA-indexing reference design for any future DSA-class model lane and (b) a kernel-pattern source mined corpus-side (riir-refine Research 596 + Plan 590).

Fusion map (per-family rows; every row names the surface + the grep actually run this session):

- **refine** (surface: draft fan-out `AstChunker → ModellessEmbedder → RuleIndex fan-out → RerankMode::Structural`, + topk/emit corpus families): **corroboration** — the corpus retrieval lane is already the same cheap-screen→exact-rerank cascade; cross-QUERY proposal sharing is not transferable (spans are independent, the corpus is static per lease epoch, there is no gather to amortize). The kernel/host LAWS (shared gather, write gating, pair-swap hot set, record codec) route to the corpus instead — mined in riir-refine Research 596.
- **rethink** (grep `EscRateGuard|escalat|cheap_leg|think_leg` over `riir-rethink/src/*.rs`: hits `serve.rs` ESC route "the cheap→think wrapper over this row's own posture", `escalating_backend`, `esc_audit`): **corroboration** — ESC is the same two-stage screen→exact shape (cheap leg screens, think leg answers exactly); gate-activity estimation ≈ the shipped gate-rho calibration axis (`EscalateSpec.worthiness_margin`, the Bench-0057 fit); neighborhood sharing ≈ the ESC scheduling levers (overlap + think-fanout) which already batch the think leg. No new axis for the decision family.
- **instinct** (grep `EscalateSpec|seat|abstain` over `riir-instinct/src/arsenal*.rs`: hits `EscalateSpec` grammar + `VesselRow` seats + the rate-bounds guard): **not-transferable** — arena seating/escalation has no per-query key universe to screen; its selection axis is suite/suite-row seating, not key-space top-K.
- **reflex** (grep `pick_domain|RerankMode|CorpusDistanceGate|rerank` over `riir-reflex/src/**/*.rs`: hits `engine.rs` module doc "route — pick_domain argmax over per-domain unit centroids" + `DomainExpert { drafter: Lz4FlexDrafter, gate: CorpusDistanceGate }` + the fused abstain): **corroboration** — routing+scoring is the screen→exact cascade with first-class abstention; sharing not transferable (consecutive decisions share the corpus, not a gather; scoring cost is the axis and the p99 ≤ 1 ms GOAT bar already holds).
- **game** (grep `limelight|threat_scan|hunt_admits|sigmoid.*drive` over `riir-ai/crates/riir-engine/src/`: hits `limelight/mod.rs` "ONE salience seam" — a 5-term weighted scalar fold over sanitised units + the MindState FSM, and the sigmoid-drive conjunctions in cgsp/cwm): **not-transferable** — per-NPC candidate scoring is CPU-side small-N scalar/sigmoid folding over a handful of inputs; DoSA++ pays off at GPU-scale N·H screening (N=2^20 keys, H=32–64 heads). Regime mismatch, recorded.

## Internal prior art (grepped this session)

- **No DoSA/2610.13990/flash-indexer prior art anywhere in workspace `.research/`** (grep `dosa|DoSA|2610\.13990` over `**/.research/**` = zero) — first visit.
- **riir-infer `flashmemory_budget_metal`** (Issue 1191 lineage; `flashmemory_gqa::sparse_attention_accumulate` CPU twin; Bench 1214): our own sparse-KV selection arm — device-resident centroids → selection → sparse accumulate. Same FAMILY (sparse attention selection), different mechanism (centroid distance, no learned indexer; DSA-class models only). It was measured SLOWER than dense at 128K and NOT-promoted with THREE named re-open levers (amortized centroid refresh; a dense-side regression; another hardware class). **DoSA++ contributes a FOURTH candidate lever (the third mechanism lever): amortize the selection/gather across a query group** — recorded as a lane-intel note on the parked arm, never a plan (the arm is parked; no active consumer). Naming caution: alphaXiv's related-papers list also names "FlashMemory-DeepSeek-V4: Lightning Index Ultra-Long Context via Lookahead Sparse Attention" (Jul 2026) — a DIFFERENT paper from the lineage this arm descends from; do not conflate the two when reading either.
- **kernel_opt corpus top-K family** (radix-select `entries_gpu_20`, deterministic scan-tie rank `gpu_187`, chunked-argmax ties `gpu_149`, topk-merge-bitonic `gpu_192`, grammar-mask-before-topk `gpu_182`): the *selection emit* half of DoSA++'s indexer is corpus-covered territory; the corpus candidates mined from this source compose with those (never re-own the tie/emit laws). **Indexer-screen + proposal-share + hot-seed axes: zero owners** (dedup evidence in riir-refine Research 596).
- MFlashKV was distilled 2026-12-07 (B468) — that source is sparse-attention STORAGE/transport, disjoint from the indexer-screen surface this family seeds.

## External prior-art census (§4)

No `web_search` tool in this session; discharged via (a) the arXiv API query `"sparse attention" AND "indexer"` sorted by recency (15 newest, fetched 2026-12-22) and (b) the paper's own §6 + alphaXiv similar-papers list. The census (all Dec-2026): **LISA** (head-fused linear screen + rerank — DoSA++'s direct baseline, its delta is gate ESTIMATION), **LIGER** (arXiv:2612.17562 — low-bit grouped scoring + per-query native refinement), **MSA2** (arXiv:2612.07395 — index branch as max over multi-head logits + 2-layer lookahead), **SCALE** (arXiv:2612.09048 — training-free dispersion-adaptive hierarchical indexing), **DSparse** (arXiv:2612.19852 — block diffusion drafter with block-SHARED sparse attention beating DFlash2), **Sieve** (arXiv:2612.11674 — late FP8 materialization; measures ~11 queries reading each selected entry), **CertK** (arXiv:2612.31652 — distributed certified bound screening), plus the serving/storage plane (FolioKV, SparseHBF, Rhapsody, XPool, CanonSparse, Tree-MSA). **Conclusion: the "cheap screen + exact rerank" class is published prior art (LISA/LIGER/MSA2/SCALE); the sharing class is published (DSparse shares one selection across draft positions; DoSA++ shares across adjacent queries; CertK across GPUs).** No stack-level novelty is claimed on the mechanism — this note records the family, and the mining claims are mechanism-level corpus patterns (where only in-corpus ownership matters).

## Lane intel

1. **League**: opponents' serving stacks are adopting DoSA via open PRs (sglang #44439, vLLM #63381). No scored-row impact — league checkpoints are Bonsai-2.5-27B / qwen3.8-27B, neither DSA. Watch-only.
2. **Specdec lane (1179/1183, PAUSED)**: DSparse (arXiv:2612.19852) publishes a block diffusion drafter with block-shared sparse attention that beats DFlash2 on acceptance length + decode throughput (4B–27B models; +17.6% single-request, +43.9% at 32 concurrent). This is a **dated reference-design pointer for re-open trigger (3)** ("a new draft-head objective/architecture with its own pre-registered stop line") on the paused lane — a pointer only, never a challenge to the pause or a claim.
3. **FlashMemory budget arm** (parked, NOT-promoted): the shared-gather-per-group lever joins the named re-open levers. Recorded on the arm's lane, no action taken.

## Caveats

- DoSA++ has no arXiv ID (alphaXiv-only); cite by the alphaXiv handle.
- Artifact repo carries no LICENSE at its root; the implementation is an SGLang-derived tree (dosa-sglang fork is Apache-2.0 in-tree) — transcription-only posture for any corpus use.
- All kernels are sm_100-class (Blackwell; TMA/TMEM/warpgroups); the fleet's CUDA die is sm_89 (Ada) + Metal — nothing here is runnable on any fleet box. Reported numbers are their hardware, provenance never a bar.
- The authors disclose AI-assisted kernel tuning ("AI Use" section).
- Report figures used in this note are quoted from the report PDF; kernel-level quotes are verified at the pins in riir-refine Research 596.

## Priority

- P0 — none (no serving consumer).
- P1 — none.
- P2 — the corpus mining lane (riir-refine Plan 590, staged UNCLAIMED): kernel_opt family seed + the two rust_perf-gradable host laws. **Queued per the delegated-verdict AGREE 2026-12-22 (session `d5d72257-12d4-4e9f-afc9-d618d5dff1b3`, r1 — no owner gate required under the 2026-11-11 decree; the batch number allocates at claim).**
- P3 — the lane-intel pointers above (specdec DSparse, FlashMemory lever, league watch); they ride the lanes' own records when those lanes wake.

## Follow-ups

- riir-refine Research 596 + Plan 590 (staged): the mining verdict + batch.
- If a DSA-class checkpoint enters the serving set (dots3-note-Preview-class or smaller — an owner model-scope act): this note + the upstream PRs are the adoption recipe (fold + share + exact rerank; `SGLANG_DOSA_MODE=few` posture).
- FlashMemory re-open review (whenever that lane wakes): evaluate the group-shared gather lever against the two named levers.
