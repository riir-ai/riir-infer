# Issue 1394 — i1393 Lane B: the localization prereg on the Qwen3.5-0.8B control (child of 1393)

**Status:** OPEN — Lane B of riir-infer `.issues/1393`, filed as this SEPARATE issue per the one-lease-slot-per-file law (the parent carries Lane A's live lease katop@4090 exp 2027-01-01T12:54Z; a second `**Claimed:**` line there would read AMBIGUOUS and blind the repo-wide lease check). Lane A never waits on Lane B; Lane B may die alone (1393's own clause). Claimed for the B-T1 prereg authoring + the admissibility-first gate; every later task re-claims if the lease lapses.

**Claimed:** glm-5.3-flash@amo, 1798657759, expires 2027-01-02T19:09Z

## Progress

- **2026-12-31 — P-T1.1 IMPLEMENTED + EXECUTED, P-T1.2 FROZEN** (commits `69774725`→`d03b5d9b` post-rebase; gates 12/12 amo+bmo): Bench **1413** (renumbered from a local 1412 that dual-allocated with the 1392 lane's pushed 1412 — first-allocation to theirs, mine moved same session, dual_allocation gate green after) — **1/5 accuracy axes SATISFIED: trivia 0.825;** mmlu_knowledge 0.242 INADMISSIBLE-window, mmlu_reasoning 0.125 + gsm8k 0.020 INADMISSIBLE-FLOOR, direct_arith 1.000 ceiling; prose mean_nll 2.5916 RECORDED. Record `.benchmarks/1413_i1394_b1_admissibility_battery.md` + frozen item files/report committed.
- **P-T1.2 prereg FROZEN** in plan 647 (trivia-only axis set + prose ΔNLL readout; pilot/test split = trivia items[0..100]/[100..200]; the 1241-T2 activation-scale push class; 12-site seeded selection cap; SPARSE layer-matched size-matched controls ≥3 seeds; joint-eval law; 15pp-absolute min-over-seeds bar, seeded paired bootstrap, Wilson refused). Freeze digest (sha256 of the plan text at freeze): `688f918a05fcbb25eaaa2e77f60552b5003ab48706a199cace64d5b973ce10f1`.
- **2026-12-31 09:25 +07 — Lane A outcome check:** lease live (katop@4090 exp 2027-01-01T12:54Z), A-T0 unchecked, no 4090 runtime (no i1393 workdir, rig jobs are other lanes'), no Lane A mail ⇒ the P-T1.3b gate reads OPEN. **P-T1.3b FROZEN 09:3x +07** — the contiguous-block screen (widths {32,128,512}, the 12 pilot layers × 1 seeded block each, scale-0.0 arm, 36 cells + an in-run base pass as the determinism receipt, 5pp-absolute presence check → B-T2 prereg or the Lane B death row; test slice still untouched). Freeze digest (sha256 of the plan text at freeze): `c3380be76c293778c8c6d4186c9fbecd054a78e78b5db68541c90b9743947d99`.

## Scope (inherited verbatim from 1393 Lane B — restated here because this file is the lease carrier)

- Exploratory localization on the **Qwen3.5-0.8B dense control ONLY**. The league ternary checkpoint is unreachable (the census surface is dense f32 only — `neuron_census_gguf.rs` refuses ternary `down_proj`; an adapter is a NEW surface, never a retune, and is B-T3-gated).
- **B-T1 (this issue's active task):** capability-axis prereg. FIRST STEP = base-accuracy admissibility per axis on the same mini sets — outside `0.25 ≤ acc(base) ≤ 0.95`, or below (required margin + observed control-drop floor), the axis is **INADMISSIBLE — a floor effect, not a Lane B failure** (a required drop is arithmetically impossible from a near-floor base). Then: the task-accuracy observable (delta on the A-T0 item sets), specificity-ranked selection over `down_proj` columns, standing census laws (`census_screen` size-matched controls, fixed seeds, f64 folds). Cheap attribution shortlist first; test sets evaluated JOINTLY — never a per-candidate generation walk.
- **B-T2:** run the prereg at the ABSOLUTE-margin bar — targeted drop ≥ best random-control drop + **15pp (both capabilities)**, the paired difference carrying a 95% interval (Tango score interval or seeded paired bootstrap; **Wilson refused** — single-proportion interval) clearing 0 for EVERY control seed (min-over-seeds, ≥3 seeds). Below bar ⇒ Lane B DIES, recorded honest (the 1241-T3 activation-proxy transfer finding is the named risk class); Lane A unaffected.
- Random control per transform class (needed for the novelty claim): SPARSE transforms → layer-matched size-matched mask/delta control; DENSE transforms → norm-matched random perturbation (per-tensor σ profile matched to the transform's own measured deviation distribution, random draw, ≥3 draws, never zero). The report names which control class each cell used.
- **B-T3** (head arm / ternary adapter) ONLY if B-T2 passes — each is a NEW census surface with its own prereg; the ternary adapter is the only road to the league checkpoint and is expected to stay closed.
- **B-T4:** 27B = a measured cost cell FIRST; weeks-class ⇒ record the estimate and STOP unless the owner re-scopes.
- **B-T5** (optional): `neuron_census_faithfulness` REFUTES, never certifies — no certificate claim ever attaches to it.

## Bars discipline

Pre-registered in `.plans/647_i1393_lane_b_b1_prereg.md` BEFORE any cell; never moved after numbers exist. The 15pp bar sits deliberately below the paper's weakest finite margin (Qwen-14B memory 20.5pp — `.research/073`); ratio bars are refused (the paper's ratios span 2.2×–85×, no single ratio covers all eight model-circuit pairs).

## Constraint bindings

- No `o_proj` head-ablation arm exists in the census (Mistral's math circuit is 0% MLP / 5% heads — unreachable as-shipped); the 0.8B prereg is down_proj-column-shaped.
- No 27B census artifact exists (1351 closure: weeks-class); Lane B stays 0.8B-scale by default.
- Never mutate weights at runtime; any future apply-at-load artifact rides the constraint-#3 deterministically-constructed overlay class (dense-only; WAITING-registered in `.research/WAITING.md`).
- Offline/report-only posture: unarmed builds compile the lane to nothing (the `neuron_census` G3 shape); feature-gated under the existing `neuron_census` family unless a NEW surface is genuinely required (then its own feature row, P30 law).
