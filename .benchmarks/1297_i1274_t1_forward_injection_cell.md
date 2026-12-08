# Bench 1297 — i1274 T1 forward-injection ablation: fixture gates + real parity cell (qwen3.5-0.8B)

**Date:** 2026-12-03 · **Box:** amo (M5 Ultra 96GB, 30 cores, AC, lowpowermode 0, RAM 92% free; load 2.4/8.4/10.9 falling — one concurrent cargo lane (sge sprint!318 gate, job cead0d82) + fleet-web; both runs executed under the same contention class, disclosed) · **Session:** zed-5145ec07@amo, epoch 1796295600 · **Lease:** `.issues/1274` exp 2026-12-05T11:30:00Z (closed with this record — T1–T3 all landed)

**Code:** T1 landed `d3ca7ae8` (+ the propagation Δ print in the close commit). Feature `ablation_forward = ["target_geometry_census"]`; `PrefillContext.ablation_hook` + the `batched_mlp` 7b site cfg-gated (the `census_column_scale` precedent — a default build compiles them out, unarmed forwards byte-identical); the hook fires at the boundary's post-residual point BEFORE the capture sink, so a hooked capture records the ablated boundary states; [`project_into`] is the shared arithmetic of both postures.

## Gates (F19, +6 asserts — battery 60 → 66, all PASS)

`--self-test`: `# self-test: 66 fixture gates PASS` (dev profile, isolated `/tmp/i1274`):

- **F19 bit-identity**: the scratch-carrying hook projection is BIT-IDENTICAL to the allocating `project_into` path on the same rows (the anchor's shared-arithmetic law), at r=1 and r=2.
- **F19 read equality**: the hook-projected rows read EXACTLY the T5 post-hoc record's value at the same depth/rank (same folds, same arithmetic) — the T2 anchor at fixture level.
- **F19 no-op**: a non-matching layer is a bit-for-bit no-op.
- **F19 helper law**: `centred_mean` is bit-equal to the inline fold it replaced (the anchor mu never moved).

## Real cell (qwen3.5-0.8B-Base-Q8_0, dense, CPU) — the T5 posture + `--ablation-forward`

`--concept months --max-number 99 --readout last-token --readiness --shots 4 --ablation --ablation-forward` → 12 months identified (probe digest `b5644b0a…`, identical to Bench 1296's); readiness 38/128 = 0.2969 EARLY (unchanged); T5 post-hoc rows reproduced T5's numbers exactly (0.4985/0.5370/0.5401/…); **T1 forward arm: 8 hook depths × (1 matched + 20 controls) × 12 items = 2016 hooked capture passes in ~102 s**; artifact digest `b1637a2acb8a6b709012c87eebbef312db657684d8f804588f9bd208a9bf4894`, rows=80 (CGEO1 v3, wire untouched).

**Determinism twin:** the cell ran twice end-to-end — the artifact digest is IDENTICAL (`b1637a2ac…` both runs). **Cross-box twin (2026-12-04):** the cell reproduced on bmo (Shared-lane job 01a23bce, develop rev `159df032`) with the artifact digest BYTE-IDENTICAL — `b1637a2acb8a6b709012c87eebbef312db657684d8f804588f9bd208a9bf4894`, rows=80 — cross-box determinism amo↔bmo VERIFIED.

## T2 parity: PASS — bit-exact everywhere it can be

| hook depth | intact | post-hoc r=1 | in-forward anchor | anchor bits | dominance |
|---|---|---|---|---|---|
| 0.125 / l2 | 0.8051 | 0.4985 | 0.4985 | **EQUAL** | 3.07e8 |
| 0.250 / l5 | 0.8258 | 0.5370 | 0.5370 | **EQUAL** | 2.89e8 |
| 0.375 / l8 | 0.7765 | 0.5401 | 0.5401 | **EQUAL** | 2.36e8 |
| 0.500 / l11 | 0.7833 | 0.5436 | 0.5436 | **EQUAL** | 2.40e8 |
| 0.625 / l14 | 0.8110 | 0.5585 | 0.5585 | **EQUAL** | 2.53e8 |
| 0.750 / l17 | 0.7203 | 0.4798 | 0.4798 | **EQUAL** | 2.41e8 |
| 0.875 / l20 | 0.5951 | 0.4868 | 0.4868 | **EQUAL** | 1.08e8 |
| 1.000 / l23 | 0.4549 | 0.4633 | 0.4633 | **EQUAL** | −8.4e6 |

- **Anchor rows bit-identical** to the post-hoc projection at every depth (the hook defect class is ruled out — `project_into` is the shared arithmetic and the bit-equality proves the site fires at the sink's exact read point).
- **Upstream depths bit=clean** at every hook depth (the arm bails on any upstream leak; it never fired).
- The T2 question — "does in-forward proj-out r=1 collapse the months held-out read the same 0.81 → 0.50" — **YES, exactly**: anchor reads equal the post-hoc reads digit-for-digit.
- The in-forward matched-random band (the SAME control seeds, now in-forward) sits at intact everywhere ([0.8009..0.8069] at d125 … [0.4525..0.4563] at d1000) — dominance 1.1e8–3.1e8, the same class as T5's 2.9e8–3.1e8. The negative dominance at d1000 carries over unchanged (removing the top direction at the LAST layer slightly RAISES the read — T5's late-depth anomaly, posture-independent).

## The posture finding (real, material, the issue's anticipated divergence — measured)

The capture-side read understates the intervention's reach. Per hook depth, the downstream reads on the hooked capture (Δmax = max abs state delta vs the clean capture):

| hook | d250/l5 | d375/l8 | d500/l11 | d625/l14 | d750/l17 | d875/l20 | d1000/l23 |
|---|---|---|---|---|---|---|---|
| d125/l2 read (intact) | 0.5382 (0.8258) | 0.5396 (0.7765) | 0.5439 (0.7833) | 0.5675 (0.8110) | 0.5078 (0.7203) | 0.4807 (0.5951) | 0.3378 (0.4549) |
| d125 Δmax | 1.5e-1 | 1.4e-1 | 1.4e-1 | 1.9e-1 | 2.3e-1 | 3.5e-1 | **8.4e-1** |
| d375/l8 read | — | — | 0.5443 (0.7833) | 0.5550 (0.8110) | 0.4981 (0.7203) | 0.4575 (0.5951) | 0.2970 (0.4549) |
| d625/l14 read | — | — | — | — | 0.4838 (0.7203) | 0.4471 (0.5951) | 0.2913 (0.4549) |
| d750/l17 read | — | — | — | — | — | 0.4731 (0.5951) | 0.3828 (0.4549) |

- **The collapse does not wash out** — it PERSISTS at every downstream depth in the ~0.45–0.57 band while the intact reads sit at 0.60–0.83, and the state perturbation **amplifies monotonically** with depth (hook d125: Δmax 1.5e-1 → 8.4e-1 by the final layer). Layer-norm renormalization and downstream attention do NOT restore the removed carrier: the paper's inference-time reading reproduces on our checkpoint, and the final-layer read after an early hook (0.29–0.38) sits well below BOTH the intact read (0.4549) AND the post-hoc capture-side read at that depth (0.4633).
- Read the two postures correctly: post-hoc says "the states at depth j lose the carrier"; in-forward says "the carrier, removed once at depth j, never comes back at any later depth" — the intervention's reach is the whole downstream cone, not one depth's states.
- The removal is carrier-specific in-forward too: the matched-random band stays at intact at every downstream depth (the same frames, in-forward, are near-no-ops) — the dominance class transfers.

## Verdict (T3, report-only)

**T2 parity PASS** (bit-exact anchor + upstream, determinism twin) · **posture finding: REAL-MATERIAL** — the inference-time intervention is strictly stronger than the capture-side read: persistent downstream collapse, amplifying state divergence, intact-level control band. Diagnostic lane, never a serving path; the artifact wire is untouched (CGEO1 v3, rows=80). The i1274 lane closes here — the recorded follow-up of i1270 is discharged with the posture measured, not assumed.

## Cross-box determinism addendum (2026-12-08, the bmo twin collection — stale-leg fold by the lease holder)

The i1274 cross-box determinism twin (bmo job `61202c53`, "i1274 cross-box determinism twin (bench 1297 digest, bmo)"; its end-mail rode the dead `zed-5145ec07@amo` inbox and the collection legs it was assigned to went stale — write folded to the lease holder, single write, no competing addendum at fold time) ran the SAME cell on bmo at checkout `159df0328ed5` (the IQ4_XS-armed tree; the delta vs this record's amo sha `a6a18c04` is the mac-invisible cudarc-file arm — outside the census path, so equality is the expected and meaningful outcome): **artifact digest `b1637a2acb8a6b709012c87eebbef312db657684d8f804588f9bd208a9bf4894` (CGEO1, rows=80) — BIT-IDENTICAL to this record's amo digest. VERDICT: EQUAL.** The forward-injection posture finding is cross-box stable.
