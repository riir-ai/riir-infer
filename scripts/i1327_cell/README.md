# i1327 PD-topology cell — the 2-box exclusive-window drivers

Issue 1327's window-gated cell (arms a–d + the decode-batch-curve profile
leg + the real-model G1), driven by two managed rig jobs booked as ONE
exclusive window pair. The instrument (`pd_topology_cell` + `pd_driver` +
`pd_cell`) landed 2026-12-16 (`4c399f05`); stage 2's payoff model returned
the conditional GO (G4 predicted WIN at N ≥ 3, tie at N = 2 demotes).

- `bmo_supervisor.sh` — the bmo job: build → profile leg (N=1..4, loopback,
  D-only near-t0 arrivals at rate 10) → the G1 loopback oracle (seed 9021) →
  arm-(d) replica rounds → cross-box decode lifetimes (ports 7624..7629
  rotate; the current port publishes in `/tmp/i1327_cell/xport` before each
  bind; STOP ends early; cap 6).
- `amo_cell.sh` — the amo job: build + hermetic rehearsal (aborts before
  burning the window if wiring is broken) → solo pins → arm-(a) colocated
  rounds → cross-box G1 + arm-(c) phase-split ladder → local arm-(d)
  rounds → fetch bmo artifacts → per-round attainment → goodput flags →
  the final PD1 verdict → receipt at `~/riir-bench/i1327_cell/`.

Booking shape (both jobs, the SAME `RIIR_DIST_KEY` and the SAME `@<sha>`
pin — the sha must carry these scripts):

```sh
KEY=$(openssl rand -hex 32)
SHA=<riir-infer commit carrying scripts/i1327_cell>
agent-mail rig run bmo --exclusive --key i1327-cell --est 4h --timeout 6h \
  --worktree riir-infer@$SHA --mirror katgpt-rs@96df6193f \
  --title "i1327 PD cell: bmo decode host (profile + G1 oracle + arm-d + xbox lifetimes)" \
  --notify <inbox> \
  -- env RIIR_DIST_KEY=$KEY bash scripts/i1327_cell/bmo_supervisor.sh
agent-mail rig run amo --exclusive --key i1327-cell --est 4h --timeout 6h \
  --worktree riir-infer@$SHA --mirror katgpt-rs@96df6193f \
  --title "i1327 PD cell: amo orchestrator (rehearsal + solo + arms a/c/d + verdict)" \
  --notify <inbox> \
  -- env RIIR_DIST_KEY=$KEY bash scripts/i1327_cell/amo_cell.sh
```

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
- The pre-registered pins live in `pd_driver` (D TPOT 16 ms, D TTFT 223 ms;
  P TTFT solo-derived in-window ×1.05 — the `solo` leg runs BEFORE the
  sweeps and is printed by the verdict's pin line).
- Demote-on-fail: any G-bar miss closes the arm and records the negative;
  a G4 tie (or loss) vs arm (d) ⇒ DONE-NEGATIVE per the pre-registration —
  the topology added nothing over plain replication at this fleet scale.
