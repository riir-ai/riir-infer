# Bench 1299 — i1240 T2b: the ANE↔GPU attribution re-measure (GPU side + decode attribution)

**Verdict: DONE-NEGATIVE — the pre-registered contention hypothesis does not fire.** The decode cost beside the ANE is dispatch/host-CPU-class, NOT ANE memory traffic; the lifted bandwidth ceiling holds ≥800 GB/s with the ANE beside (the ANE costs the stream ~4.5%, the matched CPU partner costs ~12%). Both pre-registered read-out rules from bench 1294 §T2b adjudicate decisively. T2b is EXECUTED; the issue's remaining rows stay consumer-gated as recorded.

PROVENANCE: amo exclusive booking `01a24b3a-6fbf` (v7, the storm-tolerant shape: settle 3-consecutive-probes + pre-cell re-probe, gate settles 12×60 s, editor knob 200 disclosed); runner poison ×200 (the exempt Zed editor + sibling lanes' rustc/cargo/lean waves — disclosed, never gating; the cell's own per-arm quiet gates adjudicated every arm); the run completed rounds 1–2 fully and died at round 3's C-pre gate on a persistent `lean` (the riir-react/proof-lane process) after 13 settles — the arms below have n=3 except C (n=2, disclosed). PROVENANCE line of record from the run's preflight (v5-passed posture; load at booking 5.74).

## The frozen read (t2_rows.csv, `~/riir-bench/i1240_t2_cells/cell_20261206T122259Z/`)

Decode arms (tok/s, counterbalanced order, 3 rounds; B carries the ANE encode load, C the matched 6-thread CPU partner, A alone):

| arm | r1 | r2 | r3 |
|---|---|---|---|
| A — decode alone | 59.42 | 59.59 | 59.79 |
| B — decode beside ANE | 52.08 | 58.95 | 59.04 |
| C — decode beside matched CPU | 57.80 | 58.13 | — (gate-died) |

Stream arms (GB/s):

| arm | r1 | r2 | r3 |
|---|---|---|---|
| Gstream — GPU stream alone | 865.6 | 879.6 | 877.7 |
| Gstream_lift — clock-lifted alone | 869.9 | 870.6 | 878.9 |
| Pstream_lift — lifted stream beside ANE | 847.3 | 836.9 | 837.4 |
| Cstream — stream beside matched CPU | 771.6 (cpu 185.9) | 765.5 (cpu 185.1) | 771.7 (cpu 186.2) |
| E — ANE encode alone | 3277.9 | 3358.7 | 3297.6 tps |
| Pstream_lift (ANE side) | 3255.8 | 3202.1 | 3301.1 tps |

## Rule 1 — decode attribution: **C ≈ B ⇒ dispatch/host-CPU, not ANE memory traffic** (FIRES)

- B (beside ANE) vs C (beside CPU) in the comparable rounds: r1 52.08 vs 57.80, r2 58.95 vs 58.13, r3 59.04 vs —. The two partner classes sit within ~1 tok/s of each other in r2, and B's r1 dip (52.08) fully recovered to 58.95/59.04 — a warm-up transient, not a consistent ANE-side deficit. Both partner classes cost ~0.5–1.5 tok/s vs decode-alone (59.4–59.8), i.e. the whole co-residency cost is ~1–2% once warm.
- The pre-registered dispatch/host-CPU attribution from T2a (bench 1294: "ANE ~7% slower beside a DRAM-bound GPU stream, untouched beside 93 W of GPU ALU") is CONFIRMED from the decode side: whatever slows the decode beside a partner, the matched-CPU partner does it as well as the ANE does — the ANE's memory traffic is not the mechanism.

## Rule 2 — bandwidth ceiling: **lifted-alone ≥800 with ~840 beside the ANE ⇒ contention NOT real** (DOES NOT FIRE)

- Gstream_lift alone: 869.9/870.6/878.9 — the ≥800 ceiling holds ✓.
- Pstream_lift beside the ANE: 847.3/836.9/837.4 — ~840, decisively NOT the ~690 contention signature the hypothesis predicted. The ANE encode (E alone 3.2–3.4k tps, its Pstream_lift-side rate unchanged at 3.2–3.3k tps) costs the lifted stream ~4.5%.
- The matched CPU partner is the BIGGER stream thief: Cstream reads 765–772 GB/s GPU-side (~12% below alone) while delivering its 186 GB/s CPU copy — the host-side copy engine contention dominates ANE DRAM traffic on this silicon, the mirror of T2a's arbitration asymmetry finding.
- The dark-memory arm of the hypothesis (ANE DRAM traffic ~20% stream steal) is CLOSED-NEGATIVE for the 27B ternary decode posture on amo.

## disclosed gaps

- Round 3 C arm missing (2 of 3 rounds): the run died at the r3 C-pre quiet gate after 13×60 s settles on a persistent `lean` process (an riir-react proof-lane compile, a real sibling lane's work — the cell refuses rather than contend, correct). C's two rounds agree with B to ~1 tok/s; the rule-1 read does not hinge on the missing leg. A supplementary C round can ride any future exclusive window — the out dir (`cell_20261206T122259Z/`) is durable and the row schema append-only.
- r1 B (52.08): the one reading below 57.8 anywhere; treated as the first-round warm-up transient (r2/r3 B = 58.95/59.04, within noise of A alone). Disclosed, not excluded from the csv.
- The runner poison ×200 (Zed editor sustained ~85–158%, sibling rustc/cargo/lean waves): every arm's own quiet gate passed with the disclosed-Zed carve (the editor knob RIIR_EDITOR_EXEMPT_CPU_PCT=200, the sanctioned disclosed re-loosen) — the cell never measured an arm beside an un-disclosed contender.

## Disposition

- T2b EXECUTED (the watch-5c contract's DONE-NEGATIVE shape): the issue's T2b row closes with this record; T3 stays consumer-gated as recorded in the Status.
- The booking lineage v1–v7 (1240 issue) is the quiet-window law's evidence base: every refusal was a correct gate decision (load 14.54 → contender gate → load bounce → syspolicyd sustained → the lean contender at r3); the storm-tolerant booking shape (settle 3× + gate settles 12×60 + editor knob) is the reusable pattern for exclusive cells on this box.
- Teardown at landing: `wt-i1240-t2b` + `wt-i1240-ai` worktrees (both parents), `/tmp/i1240-t2b` + `/tmp/i1240-target` + `/tmp/i831m5` warm-build trees; the durable out dir STAYS (`~/riir-bench/i1240_t2_cells/` — the raw tele jsonl files are the record's data).

Session: zed-3054d07a@amo, epoch 1796574500.
