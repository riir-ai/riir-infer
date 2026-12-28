# i1327 PD-topology cell — the 2-box exclusive-window drivers

**Outcome (2026-12-28): replicas win, Issue 1327 closed; record and re-open trigger in
`.benchmarks/1387_i1327_phase_split_vs_replicas.md`.** After the last round bmo opens one
more lifetime that nobody dials; cancel the bmo job once amo prints `I1327-CELL-DONE`.

Issue 1327's window-gated cell (arms a–d + the decode-batch-curve profile
leg + the real-model G1), driven by two managed rig jobs booked as ONE
exclusive window pair. The instrument (`pd_topology_cell` + `pd_driver` +
`pd_cell`) landed 2026-12-16 (`4c399f05`); stage 2's payoff model returned
the conditional GO (G4 predicted WIN at N ≥ 3, tie at N = 2 demotes).

- `bmo_supervisor.sh` — the bmo job (shipped binary, no build): its own solo leg (G2 divides by it) → profile leg (N=1..4, loopback,
  D-only near-t0 arrivals at rate 10) → the G1 loopback oracle (seed 9021) →
  arm-(d) replica rounds → cross-box decode lifetimes (ports 7624..7629
  rotate; the current port publishes in `/tmp/i1327_cell/xport` before each
  bind; STOP ends early; cap 6).
- `amo_cell.sh` — the amo job: build + hermetic rehearsal (aborts before
  burning the window if wiring is broken) → solo pins → arm-(a) colocated
  rounds → cross-box G1 + arm-(c) phase-split ladder → local arm-(d)
  rounds → fetch bmo artifacts → per-round attainment → goodput flags →
  the final PD1 verdict → receipt at `~/riir-bench/i1327_cell/`.

Booking shape (both jobs carry the SAME `RIIR_DIST_KEY` env and the SAME
`@<sha>` pin — the sha must carry these scripts; the booking `--key` values
are PER-BOX: the duplicate-`--key` guard refuses a same-key cross-rig pair,
the 12-16 booking record). The pair ALIGNMENT semantics (2026-12-24):
amo touches `A_READY` on bmo when its cross half is ready, bmo touches
`X_READY` before lifetime 1, and each side waits (bounded, named timeout
exit, resumable markers kept) for the other — the two exclusive jobs free
at different queue depths and the r19-era script burned its cross stages
on a peer that had not started:

```sh
KEY=$(openssl rand -hex 32)
SHA=<riir-infer commit carrying scripts/i1327_cell>
D=riir-bench/i1327_gpu      # on bmo: the shipped binary + bmo_supervisor.sh, NO source tree
RATES="..." HORIZON=40      # the same on both sides; RATES from the solo legs
# amo: build once at $SHA, then ship
cargo build --release -p riir-infer-dist --bin pd_topology_cell --features gpu,bonsai2_hadamard
scp target/release/pd_topology_cell scripts/i1327_cell/bmo_supervisor.sh katopz@192.168.10.2:$D/
agent-mail rig run bmo --exclusive --isolated --key i1327-bmo --est 1h --timeout 6h \
  --title "i1327 PD cell: bmo decode host" --notify <inbox> \
  -- env RIIR_DIST_KEY=$KEY I1327_BACKEND=gpu I1327_RATES="$RATES" I1327_HORIZON=$HORIZON \
     I1327_BIN=$HOME/$D/pd_topology_cell bash $HOME/$D/bmo_supervisor.sh
agent-mail rig run amo --exclusive --isolated --key i1327-amo --est 1h --timeout 10h \
  --worktree riir-infer@$SHA --title "i1327 PD cell: amo orchestrator" --notify <inbox> \
  -- env RIIR_DIST_KEY=$KEY I1327_BACKEND=gpu I1327_RATES="$RATES" I1327_HORIZON=$HORIZON \
     bash scripts/i1327_cell/amo_cell.sh
```

With `--mirror` the amo command runs at the mirror ROOT, so spell the path
`riir-infer/scripts/...` there.

The wait caps (21600 s default each) must fit inside the job timeouts:
amo worst case = solo legs + 6 h wait + cross legs ⇒ timeout 10h; bmo's
wait rides before lifetime 1 inside its own 6 h timeout (its solo legs are
resume-skipped by the .DONE markers on a rebooking). Long-queued jobs lose
their est to the stale-queue sweep (the 12-16 fault 1) — re-est with
`rig set <rig> <id> --est` when a peer de-jam ping names it.

Notes for the adjudication lane:

- Arm-(b) (remote tail, the layer-split reference) is deliberately OUT of
  v1 — the decisive pair is (c) vs (d); (b) is a later-window reference row.
- The bin's `--profile-batch` flag is DEAD WEIGHT (parsed by `parse_args`,
  consumed by no role) — the profile leg drives near-t0 arrivals with
  `--rate 10` instead (inter-arrival mean 0.1 s, ≤ ~0.4 s total jitter at
  N=4, disclosed in the receipt). Wiring the flag properly stays an
  instrument-lane follow-up.
- G1 = the decode token dumps of the seed-9021 D-only horizon-1 leg: bmo's
  loopback oracle vs the cross-box phase-split. Same seed + same rate +
  same shapes ⇒ the same request; a token divergence is a handoff bug.
- The pins live in `pd_driver` as headroom over the in-window solo legs (TTFT
  x 2.0, D TPOT x 1.25); the `solo` leg runs BEFORE the sweeps and the
  verdict prints the resulting pins.
- Demote-on-fail: any G-bar miss closes the arm and records the negative;
  a G4 tie (or loss) vs arm (d) ⇒ DONE-NEGATIVE per the pre-registration —
  the topology added nothing over plain replication at this fleet scale.
