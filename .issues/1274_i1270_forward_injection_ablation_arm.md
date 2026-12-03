# Issue 1274 — i1270 follow-up: forward-injection ablation arm (mid-prefill hook)

**Status:** OPEN 2026-12-03 — filed from i1270's closure (HISTORY 2026-12-03 row; [Bench 1296](.benchmarks/1296_i1270_t5_subspace_ablation.md)): the recorded follow-up. Parent lane CLOSED (T1–T5 landed, issue file removed; lease folded with the close). CLAIMED by the housekeeping sweep (see the Claimed line below).

**Claimed:** zed-06c90123@amo, 1796294000, expires 2026-12-05T11:30:00Z

- [ ] T1 Mid-prefill ablation hook — ablate the matched directions DURING a probe forward (the paper's literal inference-time posture, arXiv:2611.38504), not post-hoc on captured states. The T5 seam (`target_geometry_census`) is capture-side; the forward path needs a feature-gated hook that projects out span(top-r σ) of the centred cross-covariance at a chosen layer/depth boundary mid-prefill. Opt-in feature, zero-alloc on the armed path, unarmed builds byte-identical (the env-switch law).
- [ ] T2 Parity cell — the T5 capture-side post-hoc ablation vs the in-forward ablation on the same checkpoint and inputs: the held-out read deltas must agree within the fold tolerance; any divergence is a hook defect OR a real posture finding, adjudicated before a verdict (agreement is NOT by construction — layer-norm renormalization and downstream attention consume the ablated stream in-forward but not in the captured-state read). Real cell on qwen3.5-0.8B at the T5 posture: does in-forward proj-out r=1 collapse the months held-out read the same 0.81 → 0.50 (dominance ~3e8 over the matched-random band)?
- [ ] T3 Report-only verdict — diagnostic lane, never a serving path (the i1270 posture carries over); verdict recorded in `.benchmarks/` with box state.

## Why

i1270 T5 ablated POST-HOC on captured states (the census's own posture). The paper's posture is intervention at inference time. The two can diverge, and the divergence itself is the finding either way — but it is unreachable without the mid-prefill hook, which is why the parent lane recorded it as its own follow-up instead of stretching T5.

## Constraints

- Consume the T5 substrate (`target_geometry_census`: matched directions, ProjectOut / ForeignSubstitute modes, matched-random band with SplitMix64 per-candidate seeds, the honest-rank law, CGEO1 artifact) — never fork. Sibling 1268 (`alignment_census`) stays untouched, the seam consumed read-only as in T5.
- Fixture gates ride the F16–F18 battery (the floor grows with new arms); CGEO1 stays v3 unless the wire changes (v1/v2 already refuse loud).
- `--ablation-forward` flag on the existing census bin arm; no new bin, no new artifact version unless the wire changes.

## Session handoff note (zed-06c90123@amo, 2026-12-03T10:44Z — context budget)

Lease live (exp 2026-12-05T11:30Z); this session spent its budget on the lane resume + housekeeping sweep + lease claim; the T1 hook implementation is the successor turn's first act. Recon done (verified in-tree 2026-12-03): the mid-prefill seam is `PrefillContext` field + `batched_mlp`-adjacent hook (the `neuron_census` `census_column_scale` precedent at `forward.rs:2061/2240` — cfg-gated field, `None` in every serving path, a default build compiles it out); the ablation arithmetic to inject is `matched_directions` + `project_into` (both `pub(crate)` in `target_geometry_ablation.rs` — widen to `pub` for the bin, never re-implement); the in-forward cell needs `prefill_qwen_deltanet_range_at_into` (the range seam) + `norm_head_into`-class final norm/head (bin-local, the neuron_census_gguf pattern at `:290`) so the ablated stream's logits come from the SAME forward; probe prompts reuse the T5 capture item prompts (`ItemPlan.tokens`). Feature gate posture: a new opt-in feature implies `target_geometry_census` + `closed_form_write` (the field lives in `PrefillContext` unconditionally — check whether `closed_form_write` already compiles it; if yes the new gate can gate only the fold arm + the bin flag). T2's parity cell compares in-forward vs T5 post-hoc on the same checkpoint (qwen3.5-0.8B-Base-Q8_0.gguf in riir-train/data, 811,843,200 B) — agreement is NOT by construction (layer-norm renormalization consumes the ablated stream in-forward).
