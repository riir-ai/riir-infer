# Issue 1321: GDN state-as-weights census instrument (In-Context Weights E2)

**Status:** Open — distilled from katgpt-rs Research 707 (source: "In-Context Weights", dangxingyu.github.io/in-context-weights/, 2026-12-08). OFFLINE census lane — zero serving-path cost by construction (the `sink_audit`/`weight_audit` posture: cfg-gated capture + a bin, never a serving claim).
**Claimed:** zed-i1321-census@amo, 1796918021, expires 2026-12-12T15:55Z

**The insight:** a GDN/linear-attention recurrent state IS an accumulated rank-one weight matrix — the production delta rule (`S_t = α·S_{t-1} + β·v·kᵀ`, katgpt-rs Research 116 verbatim; `deltanet_cubecl.rs`: "[128 × 128] recurrent state matrix (64 KB per head)") is the same shape as this paper's "gradient step = one attention position". Everything one does to a weight matrix is therefore a modelless read on production state — no training, existing checkpoints only.

**Class provenance:** the LEAD readout (state-rank dynamics) is PUBLISHED — arXiv:2602.02195 "State Rank Dynamics in Linear Attention LLMs" (Sun 2026: state-rank stratification, heads bifurcate into persistently low-rank / high-rank). This issue is an instrument IMPLEMENTATION on league checkpoints (riir-infer has no `state_rank|rank_census` today — sweep-verified zero); drift/write-strength/planted-delta/introspection are the extensions. If a read of 02195 shows it already covers those at our depth, this issue downgrades to a league-checkpoint replication cell — say so in the closing note.

## Readouts

1. **Rank census** — effective rank of `S_t` per layer per decode depth (spectrum or tolerance-counted rank): how LoRA-like the memory actually is; compare against arXiv:2602.02195's stratification taxonomy.
2. **Drift-vs-init** — `‖S_t − S_0‖_F / ‖S_0‖_F` per layer per depth: how far the state wanders from initialization — a health/forgetting curve with zero training.
3. **Write-strength map** — per-token `γ·‖v‖·‖k‖` vs the decay factor: a memory-horizon prediction readout (which tokens the state can still remember).
4. **State-response introspection** — for a probe `q`, decompose `S·q` over the accumulated keys: WHICH past tokens the state answers to. A retrieval-introspection probe for GDN layers — the read our `gdn_delta_roll` rank-1-unwind lane already has the inverse machinery for.

## Tasks

- [ ] **T1 — capture seam.** cfg-gated state snapshots during one decode walk on a league checkpoint (Bonsai ternary GDN decode path + a qwen3.8 hybrid dense arm) — the sink-audit Q-capture pattern; unarmed builds compile the lane to nothing.
- [ ] **T2 — the census bin** + canonical payload (fixed-precision, BLAKE3 digest) + `--self-test` fixture battery.
- [ ] **T3 — G1 planted-delta recovery (the instrument's falsifier):** inject a known rank-one `(k₀, v₀)` mid-walk; `ΔS = S_t − S_{t-1}` must recover the exact outer product with dominance ≥ a pre-registered bar over matched-random control deltas (the control-band floor pattern); unarmed-walk bit-identity pinned; Issue-940 sequential fold order on every norm/dominance reduction (sync-crossing law).
- [ ] **T4 — real cells** on bmo/amo exclusive (`agent-mail rig run --exclusive --est`), one Bonsai-class + one qwen3.8-class checkpoint; report the stratification read against 02195's taxonomy and the drift curve per depth.

**Honesty row:** all readouts are REPORT-ONLY diagnostics; no promotion, no serving-path claim, no checkpoint claim rides on them.
