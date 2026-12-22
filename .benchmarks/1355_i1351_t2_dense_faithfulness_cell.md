# Bench 1355 — i1351 T2: the dense-control faithfulness cell (717 §6 joint complement-rescale arm)

**Status:** CLOSED NEGATIVE-FOR-REOPEN — the census lane STAYS CLOSED report-only; no demotion claim, no re-open evidence, no certificate in either direction. Issue 1351 closed same day (this record + the HISTORY row are the receipt).

## Posture

- **Checkpoint:** `riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf`, weights digest `bebb4377f09614e89ca7057dfd1e8ecd1cd0073c608a61d8402d04047b5af8b7` — the census-family precedent dense control (the prereg's first cell; Issue 1268/1321 ran it).
- **Selection source:** the Issue-1241 base sweep artifact `~/i1241-state/base_state_full/neuron_census.canonical` (bmo) — SwitchFound k0 = 510, census ordering SwitchFound-first then effect desc, ties (layer, column) asc. The bin's weights-digest refusal is the execution-identity gate (T0 pin ix).
- **Prereg:** katgpt-rs `.research/717_Adversarial_Ablation_Circuit_Faithfulness.md` §6 (verdict rounds 1–2 AGREE, session `98ac6fcf`); constants re-pinned at T0 (`e0664046`) BEFORE any run. Harness: `src/neuron_census_faithfulness.rs` + `src/bin/census-faithfulness` behind `neuron_census` (9/9 lib gates, re-verified at HEAD `7c2b2c85` this lane).
- **Run:** bmo, managed EXCLUSIVE lane, rig job `01a29ecc-b7d4` (zed-111dbd73@amo), 2026-12-22T17:2xZ; release build at HEAD, `--self-test` gate PASS, then one frozen read: 2,624 evals, wall 281.8 s, 16 threads, masks M=8, draws S′=32. Box state: AC, 78/96 GB free at booking, load owned by the job itself; poison watcher recorded "2 lone housekeeping-daemon blip(s) under 60s (cargo, rustc)" TOLERATED (the macOS spike class, sprint!326 T6 + sprint!346 T5) — disclosed, never poison. The issue's T2 spec asks for a `bench_preflight` PROVENANCE line; the exclusive managed lane + the watcher line above stand in for it (the run was not launched through that script) — disclosed honestly rather than backfilled.
- **Artifact:** canonical `CENFAI1\x01` BLAKE3 `3f5db510fa4b3211d819064c8e67ba281a8d5932fbce1cd30c60f3e8a3b56b60`, committed beside this record in `1355_i1351_t2_dense_faithfulness_sidecars/` with `report.md` (originals also on bmo `~/i1351-t2-art/`, KEPT).

## Guards (all informative — the readings are evidence)

| guard | measured | bar | verdict |
|---|---|---|---|
| no-op (empty complement) | ΔKL ≡ 0.000e0 | ≡ 0 | ok — plumbing only |
| liveness (~99% random complement) | median 2.0234 nats | ≥ 0.5 | LIVE |
| near-ceiling (~1% random complement) | median 9.9376e-3 nats | ≤ 1e-3 | **FIRES** → τ_eff = max(0.05, 9.94e-3) = **0.05** (unchanged; the fire is disclosed — a 1% random complement moves ~0.01 nats, an order above the draft ceiling bar but far under τ) |

Base mean p(y\*) = 0.3223.

## Size sweep (S = SwitchFound census top-k; S′ = size-matched random, p5 read at index 1 of 32 — tail support 2, WEAK, disclosed per row)

| k | S median ΔKL [fact/rel/open] | S′ p5 (support) | S′ median | R1 fires | S separates | R1 pass | R2 residue S | S′ p5 / med | R2 |
|---|---|---|---|---|---|---|---|---|---|
| 510 | 1.4788 / 0.7486 / 0.8835 | 2.0163 / 1.3901 / 1.7167 | 2.3311 / 1.6669 / 2.0175 | - | yes | no | 0.9380 | 0.8062 / 0.9828 | NotSeparated |
| 1020 | 0.9823 / 0.6940 / 0.6673 | 1.9812 / 1.3706 / 1.6724 | 2.2578 / 1.6268 / 1.9837 | - | yes | no | 0.9052 | 0.7684 / 0.9975 | NotSeparated |
| 2040 | 0.7207 / 0.6120 / 0.6381 | 1.6930 / 1.2202 / 1.5032 | 2.1930 / 1.5664 / 1.8882 | - | yes | no | 0.1864 | 0.8145 / 1.0070 | SeparatesAboveChance |
| 4080 | 0.5840 / 0.5314 / 0.6289 | 1.6692 / 1.1461 / 1.4853 | 2.1780 / 1.4876 / 1.8355 | - | yes | no | 0.0891 | 0.5919 / 0.9952 | SeparatesAboveChance |
| 8160 | 0.3779 / 0.3313 / 0.5385 | 1.4619 / 0.8982 / 1.3467 | 2.0592 / 1.2889 / 1.6829 | - | yes | no | 0.1263 | 0.5608 / 0.9109 | SeparatesAboveChance |
| 16320 | 0.2787 / 0.2719 / 0.3666 | 1.0704 / 0.7563 / 1.1401 | 1.6487 / 1.0003 / 1.4363 | - | yes | no | 0.1315 | 0.5061 / 0.7604 | SeparatesAboveChance |
| 32640 | 0.1573 / 0.1667 / 0.2178 | 0.7330 / 0.4940 / 0.6876 | 1.1407 / 0.7263 / 1.0317 | - | yes | no | 0.2418 | 0.1176 / 0.3731 | NotSeparated |

R3 fake-task arm (direct-logit attribution toward a seeded random token — mechanism-free by construction):
- fake k=510: S median 1.5884/1.3577/1.2609 vs S′ p5 1.7718/1.3863/1.7019 (support 2) → **FABRICATES**
- fake k=2040: S median 1.2928/0.8864/0.8679 vs S′ p5 1.8101/1.3230/1.6418 (support 2) → **FABRICATES**

## Typed verdict

**`MechanismCarries { k: 510 }`** (module class 3) — bar row does not fire (R1 false at every size), pass bar unmet (S median ΔKL 0.75–1.48 ≫ τ_eff 0.05 at k0).

Honest reading, per 717 §7 ("these evaluations refute, never certify"):

1. **The article's charge is NOT reproduced on this dense control**: the SwitchFound census ordering is *not* indistinguishable from size-matched random — R1 never fires at any size from k0 to 32,640 (S median ΔKL sits strictly below S′ p5 on all three families at every size).
2. **The faithfulness certificate is equally unmet**: the joint complement-rescale still moves behaviour 0.15–1.5 nats ≫ τ_eff everywhere — the selection does not carry the mechanism alone; R2 agrees (S-ablation at k0 leaves residue 0.938 of base answer mass — the census columns are not necessary; the "Necessary" class never fires at any size).
3. **The separation axis is CONFOUNDED — R3 fabricates at both probed sizes**: a mechanism-free fake-label selection also "separates" favorably from S′. The S-better-than-random pattern is therefore attributable to generic size/attribution geometry of the instrument, not to mechanism, and no reading in this cell certifies faithfulness or unfaithfulness in either direction.
4. Net: **no re-open evidence for the Issue-1241 census lane; no demotion claim against `census_screen`; no certificate for the census either.** The lane stays CLOSED report-only (its 2026-12-09 posture unchanged).

## T3 — the ternary league cell: UNREACHABLE-BY-PREMISE (typed)

The prereg pins the selection bar to "the census's own SwitchFound set". For the dense cell that is the Issue-1241 base artifact (digest `bebb4377…`, matching). **For `Ternary-Bonsai-2.5-27B-PQ2_0` no census artifact exists** — the 1241 sweeps covered only the dense 0.8B base+chat surfaces (86,016 rows = 24 layers × 3584; the only canonical census artifacts on any box are the dense pair), and the bin structurally refuses a mismatched table (weights-digest identity + rows == surface). Producing the missing input means re-running the 1241 interventional census sweep on the 27B: the dense-control sweep alone measured ~85 h wall for 86,016 candidates (0.28/s knee, chunk 1 × 16 threads, the 1241 standing law) — the 27B surface is ~8× wider at ~30× forward cost, i.e. **weeks-class**, far beyond this issue's own "hours-class" estimate (a filer misestimate) and outside the closed report-only lane's authority. Adopting a substitute selection source (e.g. a static screen ranking) would change the prereg's pinned selection procedure — forbidden without a new prereg round ("never a retune").

**Re-open bar (recorded):** a NEW prereg naming the 27B selection source change (the capture-space change — a 27B interventional census prereg, or a prereg-round-ratified static-source substitute) + a fresh frozen read. The two-cell law stands: one frozen read each, never pooled — the dense read above is the cell of record.

## Records

- Issue 1351 file removed same day (closure); whole file life: `git log --follow -- .issues/1351_census_faithfulness_arm_change_complement_rescale.md`. The claim-lease arc: katgpt-rs-61@amo (T0 + T1 landed `e0664046`+`aba9ad60`) → zed-111dbd73@amo (T1 re-verify `7c2b2c85`, T2 execution + this record).
- T0 re-pin record: `e0664046` (constants committed before any run — the 717 law).
- The module + bin stay landed behind `neuron_census` (opt-in, offline, report-only — never a serving path); the R3 fabrication finding is the instrument-honesty disclosure any future consumer reads first.
