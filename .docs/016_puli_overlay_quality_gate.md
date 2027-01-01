# Puli 1.5 weight programs and the quality gate

**Issue 1378 closed 2027-01-01 · T0 NO-VERDICT.** The held-out suites show
specific differences between two models. Neither suite isolates a loss that
an additive edit at the FFN down projection or readout can address. The
pre-registered gate (issue snapshot `bcc7adfe`) therefore ends the experiment
before T1 authoring. The unarmed `WriteOverlays` integration from `db25827d`
stays dormant. No program, acceptance run, serving change or retarget follows.

## Evidence

[Paired loss, bench 1384](../.benchmarks/1384_i1378_t0a_paired_loss_gate.md)
failed control C2 and missed the P1 floor. The proxy favored PULI_T1 by
0.026 nats. [Bench 1385](../.benchmarks/1385_i1381_t1_t2_near_tie_noise_floor.md)
explained the near-tie flips and recorded the parity fix (`814f1b95`, `8f3852f3`).
That leaves the original gate scored under its original control.

[HumanEval+ completion and corrected Bonsai BFCL](../.benchmarks/1375_i1371_bonsai_bfcl_v4_minus_websearch_cell.md)
and [Puli BFCL, w12 and audit](../.benchmarks/1403_i1376_puli_bfcl_remeasure_row.md)
supply the behavioral comparison. Scores are percentages. Differences use the
published rounded scores in percentage points.

| Measure | Puli | Bonsai | Puli minus Bonsai |
|---|---:|---:|---:|
| HumanEval+ pass@1 | 83.50 | 87.20 | −3.70 |
| BFCL Non-Live | 85.31 | 82.06 | +3.25 |
| BFCL Live | 80.83 | 82.64 | −1.81 |
| BFCL Multi-Turn | 51.25 | 54.25 | −3.00 |
| BFCL Memory | 62.37 | 17.20 | +45.17 |
| BFCL family mean | 69.94 | 59.04 | +10.90 |
| BFCL case-weighted micro | 71.46 | 72.34 | −0.88 |

* HumanEval+ completion (`e2ef0778`) supersedes the initial Puli lead
  (`3b71953f`). Bonsai filled 16 of 27 empties, with 11 still empty.
  Puli filled both missing responses, reaching 164/164. The difference
  is about six tasks, below the separate retarget block threshold of
  more than eight tasks.
* The Puli w12 row (`b9bf6125`) must use the repaired Bonsai baseline
  (`2b5088fa`, `dedd2234`). The earlier +14.55 comparison included
  transport failures. Puli clears the corrected family bar of 58.04
  and the micro bar of 71.34, the latter by only 0.12 points.
  The 45 Puli long-context HTTP 400 rows reflect context overflow at
  16,384 tokens. They cannot establish a parser defect.

HumanEval+, Live and Multi-Turn remain plausible targets for diagnosis.
A between-model gap alone cannot attribute the misses to a particular
weight or distinguish a correctable readout error from missing capability.
Reopen only with a named, reproducible held-out failure and evidence that
one of the two approved edit sites can affect it. The separate issue 1375
retarget review retains its prefill requirement.
