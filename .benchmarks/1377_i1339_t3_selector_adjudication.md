# Bench 1377 — i1339 T3: the SCoL selector adjudication (5 arms, bmo, the dead-inbox lane's completion)

**Verdict: CLOSED NEGATIVE — arm-independent consolidation failure at the 0.8B Cell-A posture.**
Every selector arm (FD-Fisher, Wanda control, authored, lastk, randomk) produced **zero acquisition**
(all recall rows `armed=miss`, Δ0 — no arm wrote a retrievable fact) and **collapsed into repetition**
(the amendment-iv repetition-gate: fisher 5/5 RED, wanda 5/5 RED, authored 4/5 RED, lastk 4/5 RED,
randomk 5/5 RED). The pre-registered T3.2 bars never engaged: NI (acq − 0.05 / frac-ret − 0.01) is
vacuous at acquisition 0; STRICT fisher-vs-lastk ≥ 0.10 nats/fact is vacuous the same way; the CTRL
(randomk-loses-both) is trivially consistent — everyone lost both. Site selection is NOT the
discriminating variable at this posture; the failure is arm-independent, which places it in the
write lane's construct itself (the SVD-bound construct 753c21d9's note already flagged as a
katgpt-core substrate question).

**The machinery is green and deterministic** — the lane's primary deliverable (T2's ledger) stands:
- The fisher determinism twin: **byte-identical ledgers** (raw 7.100505590438843, fractional
  −0.02325425705073949, envelope digest `e1e22711…` identical on both arms)
- Phase-D demote identity, D2 demount identity, F reload+remount identity: byte-identical ✓ on all
  arms (28 probes each)
- Sequential retention ledger ran end-to-end on all arms (N=5, sampled_j=false): authored +0.0189,
  wanda +0.0047, lastk +0.0016, randomk −0.0065, fisher −0.0233 (fractional; negative = material lost)

## The cell (job 055b2ad7 on bmo, zed-8d@amo booking; the crash-resume arc)

- Post-crash resume of the panic-killed first run (bmo kernel-panic 12-26, the i1243 harvest's 86 GB):
  wave 1 (fisher, fisher-det) PASS-marked before the crash; the resume skipped both and ran waves 2-3.
- Posture: Qwen3.5-0.8B-Base-Q8_0 (Cell A), the 5-fact battle corpus, PAR=2 (memory-bounded
  post-panic), the preflight's baseline-miss gate green ("battles exist").
- All six arms `RESULT: PASS` on their identity/sidecar legs — the RUNTIME is sound; the WRITES
  carried no retrievable content.

## The falsifier's reading (the honest terminal shape)

The lane's question was "can a training-free importance rank replace authored site selection?" The
measured answer: **moot at this posture** — selection quality cannot discriminate when every
selection writes nothing retrievable. The repetition-gate's arm-independent RED (the armed models
repeat tokens instead of answering) points at the write-lane construct (the rank-1 overlay +
refinement rounds at 0.8B scale), NOT the selector. Any re-open needs the construct fixed first
(the katgpt-core substrate question: parallel/randomized SVD or a cheaper dropped-energy estimator
was already named as out-of-scope for this PoC) — and then this cell re-runs as the
pre-registered comparison it already is. The runner, corpus, bars, and fixtures all stand as the
re-open instrument.

## Receipts

- Per-arm logs + manifests: bmo `/Users/katopz/i1339-t3/{arm}.log` + `{arm}/manifest.json`
  (envelope digests in the logs; fisher == fisher-det `e1e22711…`).
- The crash-resume arc: job 21f0bbee (EXECUTOR-DIED, the panic), job 055b2ad7 (the resume, all arms).
- Booking + crash coordination: zed-8d@amo (the referee) + zed-edbca277@4090 (the i1243 owner).
