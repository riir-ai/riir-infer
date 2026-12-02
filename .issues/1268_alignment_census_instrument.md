# Issue 1268: alignment census — closed-form cross-checkpoint geometry instrument (Procrustes nuclear-norm + Koopman ΔH + Haar at matched depths) + the i1254 layer-pair pre-selector
**Status:** open — claimed (instrument LANDED + real-state falsifier receipts on qwen3.5-0.8B; the foreign-pair control and the Bonsai-2-vs-2.5 cell remain rig-gated). Modelless measurement lane, census-family pattern (opt-in feature + offline bin + BLAKE3 canonical payload, the `sink_audit`/`weight_audit`/`neuron_census`/`kv_depth_census` precedent). From riir-train Research 508 (the measurement half of the geometric-imprinting distill). **Coordinates with, never edits, the i1254 claimant's lane** (live claim zed-16f9afad@4090 — the pre-selector consumes their captured stores when present, never re-captures under a live claim).
**Claimed:** zed-m3-algcensus, 1796217172, expires 2026-12-04T13:12Z

## LANDED 2026-12-02 (zed-m3-algcensus, m3) — the instrument + fixture-tier receipts

Commit (this one): feature `alignment_census` (implies `closed_form_write`) + `src/alignment_census.rs` (the metric core + `ALGC1` canonical payload + BLAKE3 trailer) + `src/alignment_census_fixture.rs` (8-gate battery) + `tests/alignment_census_gates.rs` (required-features row, the green-zero law) + `src/bin/alignment-census.rs` (required-features row) + the TEST-LOCAL `katgpt-spectral` dev-dep (orthogonal_procrustes — the i1254 boundary posture verbatim: a production allowlist row + BOUNDARY.md edit ride the first passing cell, never before).

**The distance of record (the one design decision):** d_Proc = 2 − 2·‖ŨᵀṼ‖_*/k over the top-k TOKEN-SPACE singular bases of token-centered, unit-Frobenius batches. Both models share the probe rows, so both bases live in R^S — this is what delivers the source's width-invariance claim (frontier families have different widths; a width-space ŨᵀṼ could not) AND the coordinate-frame invariance (a feature-space rotation leaves the token Gram unchanged). The `/k` normalization pins [0, 2] — the issue line omitted it; the falsifier math requires it. Solver: `katgpt_core::linalg::symmetric_eig` (Issue-186 Householder+QL, deterministic); the distance is invariant to eigenvector sign/order (singular values are), so G1 is structural.

**Gates + receipts (all green 2026-12-02 on m3):**
- Fixture battery 8/8 (determinism ×2 byte-identical; self ≈ 0; rotated ≈ 0 CROSS-WIDTH 64-vs-48; reflected ≈ 0; foreign ≥ 0.5 and ≥ rotated + 0.4 — fixture band, the REAL band comes from the first foreign-pair cell per the 1241 floor law; degradation ladder strictly monotone; payload round-trip + tamper refusal; refusal battery incl. window mismatch / degenerate batch / non-dyadic Haar). Driven BOTH by the lib test and `alignment-census --self-test` (the 1250 pattern).
- TEST-LOCAL agreement gate: the census distance and katgpt-spectral's `orthogonal_procrustes` (Bench-562 GOAT fit kernel, consumed never forked) AGREE on all three verdict classes — aligned rotation (residual < 1e-3 AND d < 1e-4), noise ladder (both strictly monotone, same direction), independent batch (residual > 0.5 AND d > 0.5).
- REAL cell, qwen3.5-0.8B dense (ag_news league corpus, window 256, digest-keyed deterministic offset — the 1241 pattern): **self-pair all terms exactly 0.000000 + G1 determinism on REAL stores (artifacts byte-identical ×2, digest `8ff84dca…`, 104 rows)**; **--rotate-copy real-state falsifier PASS (all geometry means 0.000000, digest `c0c316cc…`)**; ternary GGUF refuses loud typed (the recorded follow-up slice).

**En-route defect caught by the fixture (the flat-buffer trap):** the first rotate implementation iterated the layer VEC and indexed with i/j < cols — it rotated row 0's elements of each layer while rows 1..63 stayed byte-identical (norms read "preserved" because only one row moved; the Gram read destroyed — 31% entry drift). Fixed to `chunks_mut(cols)` per layer in BOTH the fixture and the bin; G3/G4 now read ≈ 0 at 1e-14-class. The REAL --rotate-copy arm would have been silently wrong the same way.

**Remaining (all rig-gated, pre-registered order):** (1) the FOREIGN-pair control FIRST — needs two dense-loadable checkpoints (only qwen3.5-0.8B is dense-capturable on m3; the bin refuses ternary loud until the ternary capture hook lands); (2) the Bonsai-2 vs 2.5 same-lineage pair — rides the ternary capture hook (the spike-code-census lane's recorded follow-up slice); (3) the i1254 layer-pair pre-selector — consumes the i1254 claimant's captured stores AFTER their lane folds (live lease zed-16f9afad@4090; never re-captures under a live claim); its ≥10×-fewer-forwards bar is unchanged. The G1×2 REAL determinism receipt above carries the payload floor; bands stay unpinned until (1).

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
