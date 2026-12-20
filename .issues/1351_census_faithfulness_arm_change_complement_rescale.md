# Issue 1351: Census faithfulness arm-change — complement-rescale prereg execution (R717 §6)

**Status:** Open — executing this issue IS the Issue-1241 re-open act (its re-open bar: "a NEW prereg naming an arm change + a fresh frozen read — never a retune"): this file carries the new prereg; T2/T3 are the fresh frozen reads. Prereg source of record: katgpt-rs `.research/717_Adversarial_Ablation_Circuit_Faithfulness.md` §6 (filed at the owner's direction 2026-12-19; constants re-pinned by the claimer BEFORE any run, per 717).
**Claimed:** katgpt-rs-61@amo, 1797730346, expires 2026-12-22T01:30Z

**What this is:** the joint-complement faithfulness probe for the per-candidate census. The R717 distill (Asher's adversarial-ablation result, SPD lineage arXiv:2506.20790) shows per-candidate single interventions certify OUTPUT-matching, not MECHANISM; a selection is mechanism-faithful only if ANY joint [0,1] rescaling of its complement leaves behavior unchanged. This issue adds that arm to the census machinery, runs the pre-registered guard arms + size sweep + readings on a dense control first and the ternary league checkpoint second, and produces a TYPED verdict. It is offline, report-only, zero serving-path cost — the census-lane law (1241 closed REPORT-ONLY; its machinery stays opt-in).

**Checkpoint choice (per 717 §6):** first cell = the dense control `riir-train/data/Qwen3.5-0.8B-Base-Q8_0` (on disk; the census-family precedent control — Issues 1268/1321 dense cells ran it), because the guard arms are about DENSITY; second cell = `riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf` (league checkpoint). Per the two-cell law: one frozen read each, never pooled.

## Tasks

- [ ] **T0 — re-pin constants at claim time.** Read 717 §6 and re-confirm the draft bars in THIS file before any run (the 717 law: "re-confirmed in the re-opening lane's own prereg"): τ = 0.05 nats draft (R1 pass), liveness ≥ 0.5 nats draft, near-ceiling ≤ 1e-3 nats draft, M ≥ 8 complement masks, masks FIXED across batch + token positions (superposition-noise guard), sweep sizes k / 2k / 4k / … capped below half the model's columns. Any re-pin is recorded here with a reason BEFORE the run — never after.
- [ ] **T1 — harness (riir-infer, feature-gated, offline).** New `src/neuron_census_faithfulness.rs` beside the Issue-1241 census machinery (`src/neuron_census.rs`) + a bin arm (or sibling `census-faithfulness` bin) behind the census feature family; `required-features` Cargo.toml row in the SAME commit (the P30 law — a gated bin without its row compiles to nothing). Contents: (a) the stochastic complement-rescale evaluator — given a selection S, draw M ≥ 8 per-column masks `adv ~ U(0,1)` over S's complement, rescale complement columns jointly, measure ΔKL at answer positions; (b) the size-matched control generator S′ (same column count, same per-layer distribution); (c) the three guard arms — no-op check (complement empty → ΔKL ≡ 0, plumbing only), liveness (S = ~1% random → complement ≈ 99% → median ΔKL ≥ liveness bar, else BROKEN-harness), near-ceiling (S = model minus 1% random → complement 1% → ≤ near-ceiling bar, firing recalibrates τ); (d) fixture gates on a synthetic checkpoint: planted-selection recovery + a no-op-detection arm (the harness must CATCH a silently-inert rescale — the 1241 fixture pattern). BLAKE3 canonical artifact + digest per cell (the census lane convention). OFFLINE only — never a serving path.
- [ ] **T2 — dense-control cell (frozen read #1).** Guards → size sweep → readings R1/R2/R3 per 717 §6 (R1 fires = S's median joint ΔKL ≥ S′'s p5 on ≥ 2/3 task families — S indistinguishable from size-matched random; R1 passes = |ΔKL(S)| ≤ τ AND below S′ p5, refuter-passed only; R2: faithful = residue(S) ≈ chance AND < residue(S′); R3: faithful = the fake-task selection does NOT separate from its own S′). Typed verdict table + the reading-precedence rule (717 §6: fires-at-bar + sweep separates at larger k = size inflation; fires + never separates before half the model = UNDECIDED wins; bare-unfaithful legal only if near-ceiling passed AND S′ stays under τ at the largest size swept). `bench_preflight` PROVENANCE line + box-state disclosure on the record.
- [ ] **T3 — ternary league cell (frozen read #2).** Same protocol on Bonsai-2.5-27B-PQ2_0. Never pooled with T2. Hours-class on amo/bmo — runner cost estimate BEFORE rig booking (`agent-mail rig run --est`); m3 takes no cell (box law: jobs > 30 min route off m3).
- [ ] **T4 — record + route.** `.benchmarks/` record (next free number, `.highwater` bump in the same commit) carrying both cells' typed verdicts. Routing per outcome: **R1 fires (bare-unfaithful, guards passed)** → this IS the re-open evidence; the census ordering certified output-matching — file the adjudication input for katgpt-pruners `census_screen`'s shared kill bar (katgpt-rs Issue 1237's clause: "if its census cell closes NEGATIVE, this module demotes with it" — 1241 closed REPORT-ONLY so the clause never fired; THIS outcome is what a verdict round adjudicates against it) and re-open the census lane's successor posture. **NEGATIVE / UNDECIDED / BROKEN** → record honestly, the lane stays closed, no demotion claim (717 §7: these evaluations refute, never certify — and an UNDECIDED is the dense-model breakdown, never evidence against the census).

## Bars + falsifiers (pre-registered; source of record 717 §6)

- Guards decide whether any reading is evidence: liveness ≈ 0 ⇒ **BROKEN (harness)**, nothing downstream reads; near-ceiling firing ⇒ recalibrate τ before any pass reading.
- Verdict table: BROKEN / size-inflation / fires-unfaithful / passes-refuter-only / UNDECIDED-density-breakdown — every outcome typed, never pooled, in both cells.
- Standing clause: these evaluations refute, never certify — even a pass is "no unfaithfulness found under the stochastic arm", never a mechanism certificate.

## Cross-refs

- katgpt-rs `.research/717_Adversarial_Ablation_Circuit_Faithfulness.md` — the prereg source of record + the R717 distill (3-round AGREE verdict session 98ac6fcf).
- Issue 1241 (this repo) — the closed census lane whose re-open bar this issue executes; HISTORY row 2026-12-09 carries its closure arc.
- katgpt-pruners `mech_attribution::census_screen` (katgpt-rs Issue 1237) — the landed modelless scoring halves; the shared kill bar this issue's outcome feeds.
- `riir-train/data/Qwen3.5-0.8B-Base-Q8_0` + `Ternary-Bonsai-2.5-27B-PQ2_0.gguf` — the two cell checkpoints.

## Non-goals

- No serving-path change of any kind; the census feature family stays opt-in + report-only.
- No graded-promotion claim from this issue alone: a fires-verdict opens a VERDICT round (the gating law — the only owner gate is a credential touch), it does not auto-demote `census_screen` or auto-promote anything.
- No gradient adversary in T1/T2/T3 (Arm 3 of 717 §6 stays optional and substrate-gated — riir-train side only if a later round wants it).
