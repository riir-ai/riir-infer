# Issue 1262: m5ultra decode focus — ctx2048 ≥ 1.00× and tg128 ≥ 1.00× (the Apple-silicon league lane's only open ground)

**Status:** Open — filed 2026-12-01 from the owner directive + the league record (`../riir-ai/.docs/09_performance/perf_rematch_league.md`). M3 is watch-only retired (the riir-ai Issue 890 box-state law); m5ultra is the Apple lane. Its prefill gates (pp2048/pp16k/pp32k, 1.076–1.086×, armed 1146 stack) and ctx512 decode (1.011×) are PASS and stay HOLD/DEFEND — explicitly OUT of scope here. The ONLY scoring ground left on this lane is decode ctx2048 (0.992× predecessor cell) and decode tg128 (0.894× predecessor cell). **Every scored cell in this lane rides riir-ai Issue 1263's Bonsai-2.5 re-bout** — predecessor rows do not transfer, so nothing here scores until that re-bout lands and its baseline exists.
**Routing:** claimed 2026-12-02T03:05Z — the gate READ OPEN: ai 1263's m5ultra re-bout RAN (bmo job `09dc36c6`, completed 2026-12-01 ~10:34Z, all six rows DONE verified-idle in-band canaries on 2.5: ctx2048 **1.0035×** / ctx512 1.0103× / tg128 0.9254× / pp2048 1.0428× / pp16k 1.0812× / pp32k 1.0517×). The baseline data EXISTS (bmo working tree — 6 manifests + 6 results under `.benchmarks/rematch/{manifests,results}/m5ultra/`, uncommitted; bmo clone 52 behind origin). The ai-1263 T3 FOLD (bench record + prior_pin + league doc, one commit) is the ai-1263 lease holder's residue — its end-mail went to the dead zed-6d4861c7@amo inbox and the 11-28/11-29 wake chain expired before the 12-01 run; routed by mail to the holder zed-e84c80d8@4090 (lease live to 2026-12-03T12:00Z) 2026-12-02. This lane's T4 league-doc updates land AFTER the holder's fold.
**Claimed:** zed-d0979edf@amo, 1796180703, expires 2026-12-04T03:05Z
**Repos:** [infer] [ai]

## The premise

Predecessor-model bandwidth accounting (league doc, m5ultra tg128 row): ours 259 GB/s effective (32% of the box class) vs the fork's 438 GB/s (53%) — the fork's folded runtime scales with the box, our per-site dispatch chain does not. Stage split (predecessor bench_763): deltanet 41.7% + ffn 35.4% = 77% of the token; the floor without them is 182 tok/s. The named residual ground: the per-dispatch floor (wgpu/cubecl submission), the split2-into-concat epilogue, the attention-chain census (riir-infer i1127 T1), and the ffn_gate_up share (28.1% of the token — the named next lever of the 1139→1145 campaign triage).

**⛔ All shares above are PREDECESSOR numbers** — T0 re-derives them on 2.5 and the lever order below is re-ranked by that census, never by the predecessor ranking.

## Pre-registered bars (before any arm lands)

- **ctx2048: ours/opp ≥ 1.00×** at the scored posture (the league hold gate), routed resident lane, G1 walk pin EXACT at the re-bout birth pins, same-window canary in band.
- **tg128: ours/opp ≥ 1.00×** at the scored posture (the standing league hold; the predecessor 0.894× cell does not carry), same pin/canary law.
- **Demote/tripwire:** any FNV/argmax drift from the re-bout birth pins, or a ratio under gate → the arm demotes per the env-switch law (exact-literal demote, byte-identical incumbent).
- Box law: quiet m5ultra windows only — `agent-mail rig run --exclusive --est <dur>` (always pass `--est`; the queue sorts by estimate), `scripts/bench_preflight.sh` beside every latency figure with its PROVENANCE line quoted, cells through `scripts/perf_rematch.sh` never a manual harness.

## Tasks

- [ ] **T0 — fresh per-kernel token census on 2.5** from riir-ai Issue 1263's re-bout baseline (the same bench_763-class decomposition at the scored posture): re-derive the deltanet/ffn/ffn_gate_up/attention/dispatch shares, rank the levers by THAT census, and record it here before any arm is claimed.
- [ ] **T1 — the highest-census-share decode arm** (expected: the ffn gate+up GEMV class per the predecessor triage, but T0 decides): bit-identity G1 first, GOAT G1–G4, then the league-lane A/B.
- [ ] **T2 — the per-dispatch floor rung**: consume the ICB-replay machinery (the removed Issue 1181's lane — record of record: riir-infer `HISTORY.md` 2026-11-25 row + fix `e63bdf3e`: the "AGX driver segfault" was three lane-logic contract gaps in `icb_replay.rs`, fixture green cross-family, T3 unblocked). Batch the per-site dispatch chain; engagement proof FIRST (the Issue-1124 T1.5 lesson — prove the arm is reached in the measured posture before any A/B).
- [ ] **T3 — the residuals**: split2-into-concat epilogue + the attention-chain census (riir-infer i1127 T1); price both from the T0 census before arming either.
- [ ] **T4 — score**: ctx2048 first (0.992× predecessor, one round from parity), then tg128; each cell = pre-registered bar vs the same-window opponent; file the verdict per cell in this issue, league doc updated at the close.
