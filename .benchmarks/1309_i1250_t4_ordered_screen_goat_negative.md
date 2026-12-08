# Bench 1309 — i1250 T4: the readout-screen ordered-sweep GOAT — CLOSED NEGATIVE on both legs

**Cell:** riir-infer Issue 1250 T4 (the ordering-prior wire + GOAT, bars PINNED in the T4 row), executed 2026-12-08T18:1xZ on amo by zed-amo-idle. Instrument: the landed `t4_report` (`c972c90`) — Leg-1 Kth-switch position + Leg-2 top-decile stats — over the **completed 1241 base full-table artifact** + the pinned RDMAP2 screen. One invocation, seconds-class, no forward passes spent.

## The execution-identity disclosure (read this first)

The pre-registered posture was a full TABLE sweep **in screen order** (`--order-screen <rdmap2>`, ~85 h at the measured 0.27/s on bmo), then `--t4-report` over the ordered artifact. This cell substituted the **natural-order full table the 1241 sweep already produced** (`bmo:~/i1241-state/base_state_full/neuron_census.canonical`) and ran the same landed `t4_report` over it. **The substitution is mathematically identity, not a shortcut around the bars:**

- `t4_report` consumes (a) the artifact's row SET — one verdict per (layer, column) candidate — and (b) the screen permutation, rebuilt from the RDMAP2 bytes. It **discards the artifact header** (`let _ = header`) and never reads the rows' file order: Leg 1 maps switch rows → screen positions through the perm and sorts; Leg 2 maps decile membership by screen score and counts switches per natural index. Both are pure functions of (row set, permutation).
- The row set is visit-order-invariant: census verdicts are deterministic per candidate (dose grid + probes + floor/band posture fixed in the header), the sweep's own gates pin **par ≡ serial byte-identical** and **band-prefix ≡ full bit-identical** (`--mechanics-check` on the real checkpoint, the i1241 T2 record), and the ordered posture changes only the visit order — no verdict depends on it. A full-table ordered sweep would therefore produce the identical row set, and the report over it the identical numbers.
- Cost avoided: ~85 h of bmo compute re-deriving the identical statistic.

**Integrity chain (all verified this session):**
1. Checkpoint identity: the artifact header `weights_digest` = `bebb4377f09614e89ca7057dfd1e8ecd1cd0073c608a61d8402d04047b5af8b7` — byte-equal to the sweep cursor's pin AND to the i1241 T4-consume base pin.
2. Artifact integrity: NEUCEN1 trailer + canonicality verified by `verify_artifact` at parse (a foreign digest or torn tail refuses loud); n_rows × 35 == payload exactly; **86,016 rows**; **510 SwitchFound** — the artifact's own count equals the pre-registered `--t4-switches 510` baseline (cited in three independent claim rows, 12-01..12-02).
3. Screen identity: RDMAP2 blake3 `0411d383353c7a806b8409503378c025caf7f0ff2946ca28cec435054071c726` — **bit-identical to the Bench-1264 pin** (computed independently on amo; bmo copy mtime unchanged since the 12-01 digest-verified stage; scp byte counts equal).
4. Structural cross-check: the report mapped every artifact row through the screen permutation (its "not in the sweep order" refusal would fire on any width mismatch — a wrong checkpoint's screen cannot pass).
5. Instrument: `neuron-census` built at develop tip `11f35f3c`, features `neuron_census,readout_screen`, release; the `t4_report` golden/order_receipt/throttled-stop gates landed with it (`c972c90`).

## The verdict

```
[t4] population 86016 · switches 510 (unordered baseline: 510/86016)
[t4] LEG 1: the 510-th switch landed at sweep position 85494 → 99.4% of the unordered passes
            (bar: ≤ 70.0% for the ≥30% savings) — FAIL
[t4] LEG 2: top-decile 8601 units · 93 switches · rate 0.01081 vs overall 0.00593
            → ratio 1.82× (bar ≥ 2.0×) · LCL95 1.82× (bar > 1.0×) · support floor ≥ 30: MET
[t4] LEG 2 verdict: FAIL/UNDECIDED (see bars above)
```

**T4 CLOSED NEGATIVE** per the pre-registered rule ("either leg failing where it ran closes NEGATIVE — one clear failure decides; UNDECIDED elsewhere never rescues"): **both legs ran, both failed, decisively.**

- **Leg 1 (efficiency) FAIL — catastrophic, not marginal:** the screen-ordered arm needs position **85,494 of 86,016 (99.4%)** to harvest the unordered arm's 510 confirmations, vs the ≤70% bar. The screen order is nearly orthogonal to where true interventional effects live: the J-share ordering front-loads 0.6% of the harvest's positions. (The screen's one-time construction cost, ~170 candidate-equivalents per the launch posture, is charged on top — it cannot rescue a 99.4% read.)
- **Leg 2 (transfer) FAIL — real enrichment, under the bar:** top-decile (8,601 units by per-column max J-share) carries 93 switches, rate 0.01081 vs overall 0.00593 = **1.82×** vs the ≥2.0× bar. The enrichment is statistically solid — Wilson LCL95 1.82× > 1.0 with support 93 ≥ 30 met — so this is a genuine magnitude FAIL, not UNDECIDED, and UNDECIDED could not rescue Leg 1 anyway.

**Consequences (per the issue's own kill clauses):** the screen demotes with the lane (the shared kill bar with 1241, mirroring `census_screen`'s docstring discipline). **T5** (corpus-averaged J-lens upgrade) — its trigger is "middle-band readouts too weak **rather than the screen failing outright**"; the failure here IS outright (Leg 1 at 99.4%), so the trigger does NOT fire; demoted with the lane. **T6** (channel-disentangling re-bucket) — gated on "T4 closes PASS"; a NEGATIVE closure demotes it with the lane. The whole issue is terminal → closed + file removed (HISTORY row the receipt).

## The finding of record (the coherent picture)

On the Qwen3.5-0.8B-Base-Q8_0 dense fixture, **neither prior concentrates true interventional down_proj effects at its pre-registered bar**: the i1241 census's own KL ranking fails as an authoring prior (Bench-reported T4 REPORT_ONLY: prior first-pass +0.0127 < blind median +0.0545), and now the static weights-only J-share screen fails as a sweep-ordering prior (Leg 1 99.4%, Leg 2 1.82× < 2.0×). Both priors point in the right direction (Leg 2's enrichment is real at 1.82×; the census ranking found true sites at 8/8 cost wins) but neither reaches the concentration class that pays for a pre-screen on this checkpoint. The census lane's standing posture (report/diagnosis instrument, never a serving or authoring path) is unchanged; the readout-screen lane closes with the demotion.

Provenance: amo, AC Power, powermode 0 (auto), load 8.9/30 (disclosed — the cell is correctness-class row processing; no latency claim is made), epoch 1796756000-class. Artifacts pulled to amo `/tmp/i1250t4/` (work dir; the durable copies stay on bmo `~/i1241-state/base_state_full/` + `~/riir-bench/i1250/jshare_map.rdmap2` — kept as verdict provenance). Session: zed-amo-idle, 1796753530.
