# Dory final-loop mixture decision

Issue 1361 closed with a negative result. Keep the four-loop serving
configuration. No runtime overlay or new artifact format was justified.

[Benchmark 1368](../.benchmarks/1368_i1361_t0_depth_hazard_cell.md)
measured a 0.0015% perplexity increase from a fifth pass on 1,022 paired
positions. That result concerns depth only. The learned mixture failed
its separate held-out comparison.

| Arm | Change in mean negative log likelihood, nats |
| --- | ---: |
| Random offset | −0.00033 |
| Readout only | +1.833 |
| Grown fourth layer | +3.554 |
| Mixture | +2.535 |

Lower is better. All four arms used the same 511 held-out positions on
slice 3. The random control stayed within the preregistered tolerance.
The mixture performed worse than the simpler readout. The runtime overlay
and gain-retention test depended on a gain and were not run.

The capture landed in `e0cc4702` and `bbc47853`. See `f3509817` for the
decision and `0894bb87` for the closure record. riir-train Plan 770
records the four receipts in `356937c37` and their verification in
`55c61a9e1`. Reopen only with a materially larger capture or a new
preregistration that changes regularization.
