# Issue 1268: alignment census — closed-form cross-checkpoint geometry instrument (Procrustes nuclear-norm + Koopman ΔH + Haar at matched depths) + the i1254 layer-pair pre-selector
**Status:** open — claimed; modelless measurement lane, census-family pattern (opt-in feature + offline bin + BLAKE3 canonical payload, the `sink_audit`/`weight_audit`/`neuron_census`/`kv_depth_census` precedent). From riir-train Research 508 (the measurement half of the geometric-imprinting distill). **Coordinates with, never edits, the i1254 claimant's lane** (live claim zed-16f9afad@4090 — the pre-selector consumes their captured stores when present, never re-captures under a live claim).
**Claimed:** zed-m3-algcensus, 1796217172, expires 2026-12-04T13:12Z

## What

Two arms, one lane:

1. **Alignment census** — a new offline bin (`alignment-census`), opt-in feature `alignment_census`: given TWO checkpoints (GGUFs, or one checkpoint + one frozen teacher-blueprint sidecar), capture hidden states on a pinned probe pool (a few MB of league-corpus tokens, one forward each — the `HybridForwardScratch` seam the census family already harvests through), then emit per matched relative depth pair: **d_Proc** = 2 − 2‖Ũ^TṼ‖_* (nuclear norm over token-centered, unit-Frobenius batch states), **d_Koopman** (same metric on ΔH between consecutive depths), **d_Haar** (dyadic wavelet pooling along the sequence, coarse+detail bands), and sparse top-32 logit KL. Canonical fixed-precision payload v1 + BLAKE3 digest; depth-fingerprint sidecars (Koopman/Haar) ride the same payload — no extra forwards.
2. **Layer-pair pre-selector** (the consume site: riir-infer Issue 1254's grid) — d_Proc ranks (ℓA, ℓB) candidate pairs from captured states ALONE (O(SVD) over probe states), replacing the current forward-pass-per-cell validation grid as a **candidate-narrowing pre-pass**: top-decile pairs → the existing validation grid adjudicates the survivors.

## Where

- Bin + feature in this repo's census family layout (root package bins, feature-gated; unarmed builds compile the lane to nothing).
- Consumes `katgpt-spectral::procrustes` (Bench 562 GOAT — the fit kernel already computes Ũ^TṼ; the distance is a wrapper + nuclear-norm fold). ⛔ **TEST-LOCAL FIRST** (the i1254 boundary note verbatim): `katgpt-spectral` is not in this repo's dep allowlist — the census is test-local until its first passing cell, and any production promotion adds the allowlist row + BOUNDARY.md edit in the SAME commit as the dep.
- First cell: **Ternary-Bonsai-2-27B vs Ternary-Bonsai-2.5-27B** — the pair that already carries predecessor-pinned parity tests (the Research-043 retarget lineage); the census turns "pinned ancestor" into a numbered geometric distance per matched depth per term — a drift tripwire for every future re-pin.

## Gates (pre-registered)

- **G1 determinism:** bit-identical ×2 on the same stores (the kv_depth_census receipt standard); deterministic capture (SplitMix64 keyed on the probe-pool digest, the 1241 pattern).
- **Falsifiers:** a ROTATED COPY of the same checkpoint must read ≈ 0 (within the pre-registered band); a foreign/random checkpoint must read high. Bands come from the FIRST real cell (floor from the pilot, never a default — the 1241 law). **First-cell ordering (verdict round 1 suggestion, folded): the FOREIGN-pair control runs FIRST**, before the Bonsai-2 vs 2.5 same-lineage pair — the instrument's dynamic range is measured on the pair least likely to be ambiguous, so a near-zero same-lineage read cannot be mistaken for a pass.
- **Pre-selector bar:** the distance-selected (ℓA, ℓB) cell must land ≥ grid-best − 1 pp transfer accuracy at ≥ 10× fewer validation forward passes; if the distance-selected cell loses > 1 pp vs grid-best ⇒ demote to advisory-only, never deleted (the instrument keeps its census role).

## Route

Unowned; claims with a lease. CPU-class work (states from a probe pool are small captures; the 27B ternary forward rides an existing walk lane on a rig window, `agent-mail rig run --est` — m3 never executes it). Provenance: riir-train Research 508 → this issue.

Session: zed-m3-research-lane, epoch 1796215369
