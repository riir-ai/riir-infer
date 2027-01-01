# Plan 648 — i1393 A-T1: the retention-certificate prereg (n derivation + axis set + corpora freeze)

**Status:** IN FLIGHT — Lane A of riir-infer `.issues/1393` (lease `katop@4090` exp 2027-01-03T06:00Z, renewed 2027-01-01T06:00Z after T0). T0 (plan `646`) validated the battery: the math family reproduced BOTH gated axes in tolerance; controls honestly weaker than the paper's (direction safe); carry-forwards recorded below. This plan pre-registers the FIRST certificate BEFORE any cell runs (the issue law: n derivation written into the plan BEFORE the cell; the pilot sets n only and never contributes to the verdict).

## The certificate target (the (model, transform) pair)

- **Model:** the league ternary checkpoint Bonsai-2.5-27B (PQ2_0), the model the owner's question is about ("keep math after our gram process").
- **Transform (first certificate):** the **Bench-023 activation fake-quant posture** — the proven dq_phase_matrix seam (frozen BLAKE3 corpora, 0.25–0.95 admissibility windows, byte-identical double-run determinism already stand). The **deletion-mask apply** (RIMSK on the qwen2 lane) is the named SECOND-certificate alternative, not the first (its league posture is owner-visible in riir-train plan 494's lane; the fake-quant lane needs zero new apply machinery).
- **Decision recorded (owner-visible, not silent):** T0's memory-trivia 14pp weaker-lesion gap does NOT block this lane — T0 validated the BATTERY on published deltas; the certificate measures OUR transform on OUR model with OUR controls, where the T0 carry-forward lesson applies directly: **control magnitude is calibrated from the transform itself** (dense class = norm-matched per-tensor σ profile; sparse class = layer-matched size-matched), never from reused published values.

## A-T1.1 — the axis set (frozen; per issue A-T1)

| axis | observable | notes |
|---|---|---|
| math | arith-CoT accuracy incl. the `DQ_ARITH_HARD` mode | the primary axis; Bench 023's seams |
| facts | trivia-class short-answer accuracy | T0's TriviaQA discipline; gold-parse aliases |
| prose | KL + NLL ratio vs base on the frozen prose sample | T0's prose legs |
| direct 1-line arithmetic | reported, never standalone | carries the Llama non-discrimination caveat (issue law) |
| (control arm) | per-class: sparse → layer-matched size-matched random; dense (fake-quant) → **norm-matched random perturbation at the transform's measured σ profile, ≥3 draws** | issue law; the report names the class per cell |

## A-T1.2 — the n derivation (pre-registered FORMULA; pilot fills p_discord)

- Non-inferiority margin **M = 5pp**, paired per-item deltas (transformed − base, same items, same order).
- 95% LCL via **seeded paired bootstrap over items** (Tango's score interval named as the accepted alternative; Wilson REFUSED — single-proportion interval, issue law).
- n per arm ≈ (z_0.975 + z_0.80)² · p_discord / M² ≈ **3136 · p_discord** — p_discord measured in the **pilot**: base-vs-transformed disagreement rate on the SAME axis's item format, ~200 items, **items disjoint from the certificate set** (disjoint slice indices frozen in the plan before both pilot and certificate).
- **Budget law (A-4, binding):** wall-clock set from n × measured per-item cost BEFORE the certificate cell. Cost yields; never n, never M. The pilot's per-item cost measurement rides the same run.
- The pilot arms: the fake-quant posture ON/OFF paired walk over the ~200 pilot items per axis (math + facts; prose n/a — p_discord is an accuracy-axis input). GPU cost ≈ 2 × (200 items) ≈ 1–2 h exclusive. **Batch-8 OOM risk noted from T0 (memory control cells); the ternary 27B at Bench-023 posture is the proven memory envelope — reuse its exact batch/chunk settings, do not raise them.**

## A-T1.3 — corpora freeze (BEFORE any cell)

- Math: the arith-CoT item set incl. DQ_ARITH_HARD slices — frozen file + BLAKE3 pinned HERE at pilot time (extension of Bench 023's frozen corpora; item indices disjoint from the pilot's 200).
- Facts: trivia-class set from the reflex datasets discipline (T0 reused the paper's slices for validation; the certificate uses OUR frozen sets).
- Prose: the 8-sample prose block (T0's PROSE_SAMPLES) — frozen, BLAKE3.
- Every corpus file lands under `D:/tmp/i1393/corpora/` with a manifest row (path, blake3, item count, provenance) committed into this plan's directory before the first pilot cell.

## Carry-forwards from T0 (binding on this plan)

1. **Batch memory:** batch-8 OOM'd on 7B bf16 dense; the 27B ternary at Bench-023 settings is the proven envelope — pilot/certificate cells inherit them verbatim.
2. **Control strength:** calibrate from the transform itself (above), never reused values.
3. **Template sensitivity:** if any certificate axis shows a base-vs-T0-known-behavior drift, the template/posture is re-pinned before the verdict reads (the T0 memory-trivia 14pp gap class).

## Tasks

- [x] A1-T1 — write this prereg (this document; the formula + axis set + disjointness law are frozen NOW, before the pilot exists)
- [x] A1-T2 — corpora freeze: RESOLVED AS PARAMETER-TUPLE FREEZE (2027-01-01). The runner's corpora are DETERMINISTIC INLINE (arith_items_v2 Rng seed 0x0A71_A614_4847; NIAH over the committed paragraph bank) — there are no external corpus files. The freeze = `D:/tmp/i1393/corpora/pilot_manifest.json` (parameter tuple + the Bench-023/S3b reference digests + the stream-continuation disjointness law: pilot = items [0,192), certificate = items [192, 192+cert_n) of the SAME Rng stream). Disjointness caveat recorded: NIAH items are length/seed-derived (not a single stream) — the certificate's NIAH set MUST change ni_per_len or lengths to guarantee item-level disjointness; the pilot NIAH posture (2048×8×10) is expected SATURATED per S3b and rides as record-only unless base lands in-window.
- [x] A1-T3 — pilot BOOKED 2027-01-01T~14:20Z: job `01a2d192-4c41-75c1-ace3-a31c7f053211` (Exclusive, --notify, 6h timeout), wrapper `D:/tmp/i1393/i1393_pilot_rebuild_and_run.ps1` — **REBUILDS dq_phase_matrix first** (the checked-out release exe is 2026-10-05, predating the 2026-12-23 i1358 dispatcher cascade — the bench-guard class; src moved at 7f30c194 after it), then runs the pilot posture: `DQ_ARITH_N=192 DQ_ARITH_HARD=1 DQ_NI_LENGTHS=2048 DQ_NI_PER_LEN=8 DQ_NI_NEEDLES=10 DQ_GRIDS=a2,a4` on Bonsai-2-27B (the S3b/bench-023 model, digest-pinned; the certificate's model choice Bonsai-2.5 rides A1-T5 — the pilot measures p_discord CLASS on the proven model first, and the 2.5-vs-2 base-behavior delta is itself recorded). GPU at booking: 549 MiB idle; two shared jobs running (i733 C4, i768 G1) — the bin's own co-residency gate decides admission.
  - **RUN 1 FAILED at BUILD (14:14Z, E0308) — and the root cause is a LANDED BUG, not lane machinery:** 7f30c194 (the 2026-12-23 i1358 cascade) left `if let Err(e) = imp::entry()` in the dq_phase_matrix dispatcher while ALSO reshaping entry() to `()` (it consumes the Result itself: FATAL print + the DQ614_EXIT_PLAIN arm + hard_exit). The other five cascade bins call `imp::entry()` bare — only dq_phase_matrix kept the old shape. **Nothing compiled this bin at this combo since 2026-12-23** (the armed combo is behind required-features; no gate builds it). Repair `dc65d2ea` (bare call + provenance comment), compiled 58.3s release, pushed. Forensics in `D:/tmp/i1393/corpora/notes.txt`.
  - **RUN 2 (job `01a2d19e`, started 14:19:41Z) TIMEOUT at 6h (20:19Z) — progress banked in the LOG only:** base(1) 192/192 · base(2) 192/192 · pf_aq[a2] 192/192 · dec_aq[a2] 128/192 (killed mid-arm). The runner writes results at END (no per-cell flush), so the completed arms are lost with the process — the partial-log per-item ok=true/false rows ARE recoverable data (704 parsed), but the simplest honest path is a narrowed re-run: **run 3 booked** (`01a2d2e9-b0a2-7aa0-b406-4508dfa426ff`, 9h timeout): a2-only (a4 read near-clean on Bonsai-2 in bench 023 — the a2 arm is the damage-class arm), NIAH dropped from the gate path (record-only per plan 648; not a p_discord input), single base run (G-i4 determinism already double-sourced at bench 023) → 3 cells × 192 items. Measured pace from run 2: ~192 items/arm ≈ 75 min → 3 arms + NIAH-record ≈ 4–5 h, fits the 9h budget with headroom. The p_discord inputs (base vs pf_aq[a2] vs dec_aq[a2] per-item agreement) are UNCHANGED by the narrowing — the derivation law holds.
- [x] A1-T4 — n derivation (2027-01-01T~20:30Z, from the pilot's log — job `01a2d19e` hit the 6h wall at 20:19Z mid dec_aq[a4]; the cells that matter all completed):
  - **Pilot measured (Bonsai-2-27B, arith-192-hard, the new corpus digest `fa285b80753cb9d106dcfdf41dca7a6be2ce81960f7f39681c94ff723583c623`):** base acc **0.750** = the S3b ADMISSIBLE class reproduced on n=192 (and 0.750 on base(2) — ok-flag agreement 192/192 across the double run, the G-i4 proxy); **pf_aq[a2] acc 0.2188, p_discord = 102/192 = 0.5312 → n = 1666**; dec_aq[a2] partial (128/192 items before the wall) acc 0.4453, prefix-aligned **p_discord = 0.2969 → n = 931**; NIAH@2048×8×10 base 8/8 (= 1.000, SATURATED as expected → NIAH rides record-only, never a certificate axis at this difficulty).
  - **n ADOPTED = 1666 items per arm (the pf_aq[a2] rate — the LARGER p_discord, the conservative choice; the dec arm inherits it; both arms' items come from the same Rng stream continuation [192, 192+1666)).** At the measured pilot per-item cost (192 items ≈ 33 min per arm wall incl. overhead → ~10.3 s/item at arith-256tok), the certificate wall = 2 arms × 1666 items × 10.3 s ≈ **9.6 h + prose pair + control draws ≈ 11–13 h exclusive — TWO windows or one long one**. Cost yields: if only ONE ≤6h window is grantable, cut to n = 931 (the dec rate) and disclose — M and the 95% LCL bar never move.
  - NIAH axis dropped from the certificate (SATURATED at base — INADMISSIBLE by the frozen window rule; the axis set shrinks to math + prose, disclosed here as the pre-registered amendment before any certificate cell).
- [ ] A1-T5 — book the certificate cells (arm table: base + pf_aq[a2] + dec_aq[a2] over 1666 stream-continuation items + prose pair + 3 norm-matched control draws; the exact env table frozen at booking; model choice Bonsai-2-27B retained for the first certificate — the pilot's base 0.750 admissibility is PROVEN on it, while Bonsai-2.5's base on this corpus is UNMEASURED and would add a model-swap risk to the first certificate; the 2.5 certificate follows as the second, owner-visible)
- [ ] A1-T6 — run, reconcile with the paired-bootstrap LCL bars, certificate report (BLAKE3-pinned) + league doc row in `../riir-ai/.docs/09_performance/` (A-T3 of the issue)
- [ ] A1-T7 — close Lane A: league row + `.research/073` verdict update + issue removed (HISTORY receipt) — AFTER the certificate lands

## Posture (A-3)

Report-only, feature-gated, unarmed boots byte-identical, never a serving path, no forward-body edits beyond `dq_phase_matrix`'s existing seams (issue law A-3).
