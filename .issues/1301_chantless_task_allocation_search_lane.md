# Issue 1301: Chantless-class task allocation search lane (mask discovery under a byte budget)

**Status:** open - unclaimed

**Claimed:** zed-5652526a@amo, 1796570695, expires 2026-12-08T15:24:55Z

**Filed from:** riir-infer `.research/052_Chantless_Capability_Extraction.md` (Chantless distill, 2026-12-06).

## What

A `mask_search` bin beside the `i1208_*` family: budgeted allocation search over a frozen checkpoint — group precision tiers + group drops + MLP width cuts (+ MoE expert selection, PARKED until a MoE league checkpoint exists) — objective = teacher-match (cut vs frozen source on task probes) under an explicit byte budget. Output: a declarative mask (RIMSK-class binding — base BLAKE3 + version + refusal battery — extended with tier/cut/switch rows) + the built GGUF via the existing apply lanes. Two modes:

1. **Greedy stepwise with failure-feedback** — log failed probe episodes, revert culprit groups (the neuron_census ledger shape: BLAKE3 trailer artifact, resumable cursor, foreign-digest + torn-tail refuse loud, kill/resume bit-identity).
2. **One-shot additive surrogate** over measured per-block marginals (Bench-991 law: raw-slope MEASURED marginal, re-measured after each acceptance — never a fitted parametric gain).

## Why not already shipped (signal-diff)

`adapter/wanda.rs` + `adapter/mint.rs` solve a GIVEN deletion rate; `twt_skip_amputation` + katgpt-pruners `hydra_budget` rank single-axis skip arms; `deletion_mask` (Issue 1208, open) applies upstream-provided masks. No grep hit searches an allocation across cut axes under a byte budget (full grep record in Research 052 §3; instrument proven live).

## The cell (falsifier-first — pre-registered HERE, before any run)

- **T0 (gate tests, no model):** synthetic small GGUF fixture — mask determinism (same corpus+seed → byte-identical mask ×2); **empty-switch-set arm ≡ unpatched base** (identity arm for the apply path); flipped-label / shuffled-objective arms do NOT beat base (anti-leak arms); version/tamper refusals.
- **T1 (real cell):** Qwen3.5-0.8B (LOCAL-KEEP) first; the qwen3.8-27B dense league posture second. **Bonsai-2.5-27B is deliberately NOT a T1 target:** a ternary-trained base has no precision tiers to cut (it is already ~2.x bpw ternary — the tier axis is mostly vacuous there); group drops + width cuts still apply to it and ride a later cell if the 0.8B / 27B-dense cells green. Arm A = allocation-search mask; Arm B = uniform-quant control AT MATCHED BYTES (the ab-isolate law: copy every non-under-test tensor verbatim from the baseline artifact, replace only the under-test set). Metrics: teacher-match on task probes + the league bench row; retention margin = golden-NLL (`si_zero_shot_ppl --golden-nll`) on a non-task corpus.
- **G3 bar (the gate — margins PRE-REGISTERED here, not adjustable after the cell runs):** PASS iff search-mask teacher-match ≥ uniform-at-matched-bytes control **+ 2.0 pp** AND the league bench row is not worse AND relative golden-NLL retention Δ on the non-task corpus ≤ **max(1.0%, 2.5·SE)** — ΔNLL is a loss in nats, so the bound is RELATIVE (post-apply vs pre-apply read of the same corpus), never percentage-points; the paired non-inferiority form is riir-train Issue 734's. A tie or a loss = lane CLOSED NEGATIVE (the kv_depth_census precedent — the instrument stays as the family's probe, the lane dies loud).
- **G1:** determinism + identity arms. **G2:** probe budget quoted with `scripts/bench_preflight.sh` PROVENANCE + rig `--est`; probes run at the census posture (the activation-scale push ≡ the weight edit — `PrefillContext.census_column_scale`, band-prefix cache, `--chunk 1` corrected sweep posture) so a candidate costs a forward pass, NOT a re-quantization; re-quantize only the accepted mask. **G4:** alloc-free scoring loop.

## Cost / routing

Probes at the census posture: the 0.8B cell is an m3/bmo afternoon; the 27B cell is an amo/bmo exclusive window (`agent-mail rig run --exclusive --est <dur>`). Public-substrate lane (riir-infer). **Clean-room implementation** — chantless is Apache-2.0 (pinned branch `e34fc82a`) and is cited as inspiration; zero code reuse. Lease law: claim before implementing (`py ../katgpt-rs/scripts/claim_lease_check.py --item 1301` after appending a lease line).
