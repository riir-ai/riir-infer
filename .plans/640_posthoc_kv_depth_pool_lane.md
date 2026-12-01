# Plan 640: Post-hoc KV Depth-Pool Lane (census-gated full-attention-pair merging)

**Status:** Active — Phase 0 unstarted
**Claimed:** zed-s283-backup@amo, 1796161698, expires 2026-12-03T22:00:00Z

**Date:** 2026-11-29
**Research:** [riir-infer/.research/048_WhiteMatter_CrossLayer_KV_Mixing.md](../.research/048_WhiteMatter_CrossLayer_KV_Mixing.md)
**Source paper:** [arXiv:2608.18486](https://arxiv.org/abs/2608.18486) — WhiteMatter: All-to-All Cross-Layer Connections via KV Mixing (Zhang & Ren, 2026-08-19)
**Target:** `riir-infer/src/bin/kv_depth_census.rs` (new bin) + `riir-infer/src/kv_depth_pool.rs` (new module) + riir-infer-gpu decode arm; Cargo features `kv_depth_census` (report-only) and `kv_depth_pool` (opt-in serving lane); env `RIIR_KV_DEPTH_POOL` DEMOTE-ONLY (exact literal `0` restores the incumbent byte-identically per the env-switch law)
**Runs route off this box:** every census/cell executes on amo/4090 via `agent-mail rig run --shared/--exclusive` — never a BUSY laptop (the note's verdict round observed load 21.8 on m3); `scripts/bench_preflight.sh` (home: `riir-reflex/scripts/`, twin `riir-ai/scripts/`) PROVENANCE line quoted on every timing claim.
**GOAT gate (the lossy-surface quartet):** byte-counted stored KV (exact k/L× on merged blocks — retained un-merged rows and any gate scalars COUNTED, never a phantom figure) · per-family retention census with conditional retention (sinks pinned unmerged, K and V adjudicated SEPARATELY, demote families that drop, never pooled aggregates) · decode tok/s ≥ 0.98× vs honest comparator at the armed 128K posture (interleaved A/B, quiet rig, PROVENANCE quoted) · byte-identity with the lane disarmed below the KV-bytes watermark. G4: zero-alloc merge eval. **Any red → lane demotes; incumbent stands.**

---

## Goal

Add the **depth axis** to the fleet's KV-compression family: training-free merging of **full-attention-layer** cached K/V into pooled channels on served GGUF checkpoints (league hybrid + dense), per Research 048. **Adjacency definition:** on hybrids (Ternary-Bonsai-2.5-27B-PQ2_0 is a qwen35 GDN hybrid — `full_attention_interval` in `riir-infer/src/hisa_plan.rs`; only every interval-th layer holds KV) a pair is two CONSECUTIVE full-attention layers in the profile's `attn_layers` slot order (gap-4 on the league checkpoint — disclosed confound, inherited from katgpt-rs Bench 997's (3,7) convention); on dense checkpoints (qwen3.8-27B, header `full_attention_interval = None` — verified per checkpoint from the GGUF header before any run) a pair is (ℓ, ℓ+1). The lane dies loud in Phase 0 if the census refuses; Bench 997's substantive reading (weak-positive depth substitutability, f32 confound disclosed) makes the expected shape OPEN, leaning passable — the refuse gate stays armed regardless. All rungs are independent, monotone-gated, and demotable.

## Phase 0 — Census gate (die-loud pre-flight; NO pooling code before this passes)

### Tasks

- [ ] **T0.1** Feature `kv_depth_census` + bin `kv-depth-census` (offline, report-only, exit 0 on every successful read — the sink_audit/weight_audit/readout_screen instrument shape, never a serving path): per **full-attention pair** (adjacency per the Goal paragraph; `full_attention_interval` read from each checkpoint's GGUF header first), per token bucket, compute angular similarity of the pair's cached K rows and cached V rows separately over a calibration corpus (64–256 packed sequences); per position class (sink / recent-W / middle — `SinkWindowPolicy`'s classes, `katgpt-rs/crates/katgpt-core/src/kv_sink_window/policy.rs`, consumed today via `riir-infer/src/tokengate.rs`); emit a per-pair mergeability table (similar-pair fraction per class, K and V as separate columns) + BLAKE3 digest pin. Capture seam: `SinkAuditKVCapture::extract` (`riir-infer/src/deltanet/sink_audit.rs` — verified: ALL full-attention layers, the first `n_positions` rows, pure copies, deterministic; no new forward hooks).
- [ ] **T0.2** **Pre-register BEFORE any league read:** τ_m (similar-pair-fraction threshold) and the candidate block range derive from the 0.8B calibration control (Qwen3.5-0.8B-Base-Q8_0) + the published prior (MiniCache: mergeability rises from middle depth through deep layers — the candidate range is mid-to-deep, not "a middle block"); the pre-registration names τ_m, the range, and the K/V separation rule, then the league checkpoints run. Checkpoints: Ternary-Bonsai-2.5-27B-PQ2_0 (league hybrid, FA-pair adjacency) + qwen3.8-27B dense (true adjacency arm). **Required control per pair: the self-copy f32 identity arm** (the layer's OWN KV through the same capture/read path) — katgpt-rs Bench 997 disclosed an f32-precision confound (naive copy −0.0300 nats with affected tensors on the f32 path vs the quantized backbone); the census separates precision from similarity by requiring the self-copy drift ≈ 0 before any pair similarity is credited. Verdict rule: the lane proceeds only if ≥ 1 candidate-range FA block passes τ_m on **both K and V** (one passing never arms the other); else LOUD `NOT-MERGEABLE`, lane refused. Record `.benchmarks/NNN_census.md`.
- [ ] **T0.3** Cross-reference the sink-audit census (riir-infer benches 947/948): sink positions excluded from merging unconditionally (retention pin); record which pairs the census selects, their block boundaries, and the exact FA-layer KV byte figure at 128K from the header (the capacity denominator — the hybrid's GDN layers hold NO per-token KV and are outside this lane's scope).

## Phase 1 — Pool rung 0 (static, census-armed, CPU parity first)

### Tasks

- [ ] **T1.1** Module `riir-infer/src/kv_depth_pool.rs` behind feature `kv_depth_pool`: merge census-selected FA pairs (k = L_fa/2 on merged blocks; non-mergeable blocks keep own KV — per-block arming is the retention law). **Storage contract: the merged channel is ONE stored tensor per pair per token — the mixing weights α are PER PAIR on the storage side (consumer-independent); every consumer-specific correction lives in the consumer's read path (W^Q fold), never in storage.** Rung-0 α: static angular-distance-weighted interpolation per pair (MiniCache shape; from cached-K statistics, closed form). Merge order follows the paper's norm contract: merge, then re-apply per-channel RMSNorm scale (the two-RMSNorm sandwich, Research 048 §5.1).
- [ ] **T1.2** Lagged-merge prefill posture: newest W tokens keep vanilla KV; merge-on-age past the window (default W = 512, pinned const); decode reads merged channels only where blocks are merged. Arm-aware read path in the serving forward (`HybridCache` / `MultiLayerKVCache` consumers in `deltanet/forward.rs` + `ternary_forward.rs`); **read path = layer→channel integer map (merged page replaces two pages; no indirection, no per-step gate)**; the pool evaluation is zero-alloc, fixed-shape (G4 census + paired alloc test).
- [ ] **T1.3** CPU retention gates on the 0.8B control fixture (planted corpus, golden): per-family retention census (sinks exact-preserved / recent window / per-block; K and V separate), logits-drift budget pinned at T0.2; feature-off byte-identity proven bit-for-bit on the same fixture; DEMOTE-ONLY env verified (exact `0` literal → incumbent bytes).
- [ ] **T1.4** Monotone-rung falsifier pre-registered here: rung 1 must beat rung 0's retention census on the SAME fixture or rung 1 demotes (the "closed-form recovers the router" claim dies loud).

## Phase 2 — Closed-form + dynamic rungs (only if Phase 1 census holds)

### Tasks

- [ ] **T2.1** Rung 1: per-pair RoPE-commuting Procrustes rotation consumed from `katgpt_spectral::rope_commuting_procrustes_paired` (fit at load/calibration on the pair's cached-K cross-covariance), folded into EACH consumer's W^Q at load (zero runtime cost, per-consumer — storage never carries it) + **pair-level storage α**: a joint least-squares over BOTH consumers' reads on the calibration corpus (α_pair = argmin Σ_{ℓ,ℓ′ read the pair} ‖Q_ℓ(M(α)) − Q_ℓ(K_ℓ)‖² + ‖Q_{ℓ′}(M(α)) − Q_{ℓ′}(K_{ℓ′})‖²; ridge normal equations; V-side objective in the consumers' W^O-output space). Calibration artifacts in a BLAKE3-bound checkpoint sidecar (the fleet's calibration-sidecar pattern).
- [ ] **T2.2** Rung 2 (dynamic): the gate is computed at MERGE time from the cache itself — per token, angular similarity between the pair's two cached rows (the data IS present at merge-on-age; the paper's hidden-state router is the co-trained form and is unavailable post-hoc — this cached-KV similarity is the modelless surrogate, and it is the same signal the census measures, so no new capture is needed). Form: continuous interpolation-weight gating α_eff(token) = σ(β·(sim − τ))-modulated α — **NO variable occupancy: every token in a merged block stores exactly one row per pair, so the byte gate stays exact k/L×**; β/τ frozen at calibration (stationary-surface law: pure function of inputs, no runtime state mutation), BLAKE3-bound sidecar. MiniCache-style retention tokens (variable occupancy for wild-dissimilar tokens) are a FALLBACK rung only if continuous gating fails retention — and then the byte gate counts retained rows + gate scalars explicitly (never a phantom k/L×).
- [ ] **T2.3** Rung ladder verdict row: if rung 1 and rung 2 both fail their monotone gates, rung 0 stands or the lane demotes per Phase 3; record which rung serves.

## Phase 3 — GOAT cell (league, Metal/GPU rig, long context)

### Tasks

- [ ] **T3.1** GPU arm (riir-infer-gpu): pooled decode reads merged channels on the served posture; interleaved A/B vs un-pooled at 128K on the league checkpoint; decode tok/s ≥ 0.98× vs the honest comparator (the largest feasible un-pooled posture at the same memory budget — never a phantom same-budget vanilla). **Cost model stated (so a pass is never noise):** merge-time compute = one weighted K/V sum per aged token per pair (O(kv_dim)), batched at page-ageing, OFF the decode critical path; read path = integer layer→channel map, no indirection, no per-step gate; decode FLOPs ≈ vanilla (the paper's own Table 2). Byte-counted KV stored (exact k/L× on merged blocks; retained rows and gate scalars counted if any) + capacity-headroom row over the FA remainder only (the hybrid's GDN layers are outside this lane).
- [ ] **T3.2** Prefill wall ≤ 1.35× vanilla at the armed posture (lagged merge amortized; the paper's 3.1–3.3× is a trained-model number, not our prior); PROVENANCE line quoted; GPU-exclusive quiet rig (amo/4090 via `agent-mail rig run --exclusive`).
- [ ] **T3.3** Composition cell: depth-pool × Q8KV-folded measured in both orders (bytes and tok/s compose multiplicatively on paper; measure, never assume, on ternary+Hadamard).
- [ ] **T3.4** Verdict: the lossy-surface quartet + G4; any red → lane demotes (feature stays opt-in, incumbent stands); `.benchmarks/` GOAT row records the outcome either way. **Promotion NOT claimed unless all gates PASS and a real long-context consumer lane exists** (the FlashMemory precedent: quality PASS, NOT promoted, stays opt-in).

## Standing constraints (bind every phase)

- Lossy-surface promotion law: per-family conditional retention, K and V adjudicated separately, never bit-identity or pooled perplexity alone (owner law).
- Sigmoid, never softmax, on every gate (constraint #2).
- Env-switch law: `RIIR_KV_DEPTH_POOL=0` exact literal demotes byte-identically; watermark arming means short contexts (< KV-bytes watermark) are byte-identical by construction.
- Falsifiers: T0 refuse (loud NOT-MERGEABLE) · rung monotonicity (T1.4) · tok/s < 0.98× (T3.1) → demote. Each dies loud and recorded, never silently narrowed.
- Scope: decode-path serving lane only; NO feedback architecture, NO fixed-point training, NO router training anywhere in this plan (Research 048 §7 track-c defer stands).
- Box law: census/cell runs on amo/4090 via `agent-mail rig run` (never a BUSY laptop); heavy lanes take `--est`.
