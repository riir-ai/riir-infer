# Issue 1339: SCoL modelless consolidation PoC — importance-rank write-site selection + sequential retention ledger for the closed_form_write cell

**Status:** open
**Claimed:** zed-753c21d9@m3, 1797733157, expires 2026-12-22T04:20:00+00:00
**Research:** `../riir-infer/.research/060_SCoL_Test_Time_Consolidation.md` (arXiv:2605.07076, SCoL — the SEAL follow-up)
**Claim note (dead-proof for the lapsed predecessor, 2026-12-20T02:05Z):** the prior lease (`zed @ m3 (GLM 5.3 Flash)`, epoch 1797559497) ran out un-renewed. Dead-proof: the generic holder spelling matches NO live m3 thread (list_threads census 01:44Z — 20 threads, none named for this lane, none carrying that address shape); ZERO commits touching this scope since the 12-18 claim (the window's landings are the i1243/i1327/i1351/i1352/i1348 lanes); zero file activity on this issue since the claim line itself. This is the generic-name dark-inbox class (3rd+ instance — boss note 01a29116, 2026-12-19); the unparsable holder address makes a courtesy renew-or-fold mail undeliverable, so this row is the record. Plan of record: Phase 1 (T1.1–T1.4) this session on m3 (CPU-authorable), Phase 2 (T2.1–T2.4) same lane if the integration holds, Phase 3 (the real-cell arms on the 0.8B checkpoint) the recorded remainder.
**Scope:** `src/closed_form_write.rs` + `examples/closed_form_write_cell.rs` + a new `src/consolidation_sites.rs` (all under the existing `closed_form_write` feature; no new feature key — the POC posture rides the write lane's own flag).

## Why

The closed-form fact-write cell (Issue 1189) takes its write sites from explicit `--layers` (plan 637's authored battle positions). SCoL (arXiv:2605.07076) shows a meta-RL-learned "where to adapt" policy beats fixed late-layer selection on acquisition (+6.6 pp immediate over fixed last-10 at equal retention), and its own diagnostic shows the learned selections track **layerwise Fisher information** (recall@k 45.1% vs 35.7% random). The policy is trained; the signal it chases is closed-form. This PoC tests the workspace-level gap: can a **training-free importance rank** replace authored site selection for the write lane, and does a **sequential retention ledger** (the paper's per-step forgetting term) catch inter-fact interference that the current post-write fixed-set check misses?

## Non-goals

- No GD anywhere (the paper's inner LoRA-CLM is the training-side track; riir-train Research 401 holds that posture).
- No claim of acquisition parity with GD-LoRA consolidation — only selection + verification machinery.
- No serving-path change: flag-off stays byte-identical (env-switch law), the cell is an offline harness.

## Phase 1 — importance-probe module (CORE)

### Tasks

- [ ] **T1.1** `src/consolidation_sites.rs` behind `closed_form_write`: `LayerImportance` — per-layer score vector over the model's L layers, computed from a teacher-forced prefill over the fact's implication/ask lines. Two arms, ordered by the claim they test:
  - **Arm A (PRIMARY — the paper's premise)**: FD-Fisher proxy — per-layer loss-sensitivity score estimating diagonal Fisher E[g²] forward-only: for each layer ℓ, sample R=4 fixed probe directions from SplitMix64 keyed on (weights digest, layer index) (stateless — the census seed law), apply ±ε overlay perturbations along each, and score ℓ by the mean of (ΔL/ε)² over directions — where ΔL := (L(+ε·v) − L(−ε·v))/2, the SYMMETRIC form (sign-robust; even-order contamination cancels; the determinism bar names this form); ε pinned in the manifest echo. This is a squared-difference estimator, NOT a one-sided derivative (a lone g·v·ε is sign-arbitrary and first-order). Documented alternative estimator: central second difference [L(+ε)+L(−ε)−2L]/ε² along the candidate write direction (curvature ≈ Fisher near the optimum). Cost bound: 2·R·L cheap prefills per fact — feasible on the 0.8B Cell A posture only; refuse the arm on larger checkpoints loud.
  - **Arm B (cheap CONTROL — claim-scope test, not the premise)**: WANDA-layer proxy — the `WandaGateCapture` posture (`src/adapter/wanda.rs`) armed on ALL layers; per-layer score = Σ |W_ij|·‖x_j‖ over the layer's matrices. This is a forward, fact-agnostic magnitude score — it tests whether any EXISTING forward scorer suffices, and an Arm B win claims nothing about loss-sensitivity selection (the claim wording in the research note says exactly this).
- [ ] **T1.2** `select_sites(&LayerImportance, k) -> Vec<usize>` — deterministic top-k with first-index ties (the Issue-940 tie law); ascending output order; refuses k > L loud; no allocations beyond the returned Vec.
- [ ] **T1.3** Hermetic fixture: synthetic 4-layer toy weights → known-answer importance ordering + tie pin + k>L refusal. Negative arm: a selector that reads weights it was not armed with must refuse.
- [ ] **T1.4** `--select-sites` flag on the cell (mutually exclusive with explicit `--layers`; refuses the combination loud). Flag-off = byte-identical to today (G3-style posture check in the fixture).

## Phase 2 — sequential retention ledger

### Tasks

- [ ] **T2.1** In the cell: after installing fact i's overlay pair(s), re-measure earlier facts j<i at their recorded battle positions (the `battle_of` map, plan 637 posture); emit the M[i][j] margin matrix (SCoL's accuracy-matrix shape, in nats). **Cost law (O(N²) probes)**: full matrix for N ≤ 8; beyond that each write re-measures a seeded sample of J=8 earlier facts (SplitMix64 keyed on the facts digest — stateless, replay-stable), disclosed in the manifest as `sampled_j`.
- [ ] **T2.2** Retention metrics in the manifest echo: (a) final-row retention = mean over j<N of M[N-1][j]; (b) the fractional variant — per-fact drop normalized by max(|M[j][j]|, ε) so a large-margin fact cannot dominate the retention signal (the paper's fractional-degradation law adapted from LL units to margin units; the adaptation is stated in the manifest comment).
- [ ] **T2.4** **Phase 2 gates INDEPENDENTLY of Phase 3**: the red/green pair of T2.3 is this phase's acceptance; a Phase 3 selector falsification demotes ONLY the selector arms (T1/T3), never the ledger. The ledger is the primary deliverable — it closes the per-step-retention gap whether or not any selector wins.

## Phase 3 — selector adjudication (the GOAT-shaped cell)

### Tasks

- [ ] **T3.1** Arms on the real Cell A harness (Qwen3.5-0.8B-Base-Q8_0 dense, the standing closed_form_write posture): {authored `--layers` default (incumbent), uniform last-k (the paper's fixed-late baseline), **random-k (seeded control — mirrors the paper's 35.7% random reference; must LOSE)**, FD-Fisher top-k (Arm A), WANDA-layer top-k (Arm B)}.
- [ ] **T3.2** Pre-registered bars (before any run):
  - **Non-inferiority vs authored**: retention fractional ≥ authored − 0.01; acquisition ≥ authored − 0.05 nats/fact.
  - **STRICT bar (the Gain claim)**: the PRIMARY arm (FD-Fisher) must beat **uniform last-k** on acquisition by ≥ 0.10 nats/fact with a paired 95% CI excluding zero over the fact set — non-inferiority alone earns nothing (uniform last-k clearing it would mean the selector adds nothing over the paper's own fixed baseline).
  - **Control sanity**: random-k must lose to both uniform last-k and the primary arm (the random reference).
  - **Ties recorded honestly**: a selector that merely ties authored is recorded as "removes authoring", never as an acquisition gain.
  - **Determinism**: two runs bit-identical (same seed, same facts — the FD direction seed and the J-sample seed make this checkable).
- [ ] **T3.3** Optional deterministic K-set commit: score top-3 candidate site-sets by (acquisition − λ·retention) on a held probe, commit argmax (no policy, plain search). Only if T3.2 bars leave headroom.
- [ ] **T3.4** Verdict record under `.benchmarks/` (next free number); demote the LOSING SELECTOR ARMS in the same commit (the ungoat law) — Phase 2's ledger is never demoted by this record; file the fractional-normalization measurement-law note (P2 in the research note) only if the ledger earns it.

## Pre-registered falsifier

If NO training-free arm reaches the authored arm's acquisition within δ (T3.2), the extraction is refuted for this lane: record the negative in the research note §5, demote the selector module to report-only, and do NOT loosen authored sites. **Expected-negative branch, pre-registered**: the paper's Fisher alignment is WEAK (recall@k 45.1% vs 35.7% random — Fisher explains a minority of the learned policy's choices), so a Fisher-top-k selector may recover only part of the learned policy's +6.6 pp over fixed last-10, and a ≤ 0 gain vs authored is an expected outcome, not a surprise; the Phase 2 ledger's independent gate (T2.4) is what survives regardless. Re-open bar: a new signal family (e.g., interventional dose-proxy at layer granularity with measured separation), never a threshold retune.

**Lease closed:**
