# Bench 1419 — Alderson decision layer: equal decisions, 1.8x the cost of upstream (Issue 1396)

**Status:** G1 PASS · G1n PASS on the pinned corpus, one miss in 10,686 fresh events · G1c PASS · G2 (report only) slower on three of four exits · G3 PASS, 2026-12-31
Code: feature `alderson_decision`, front `alderson-decision-cell` · Oracle: upstream's own engine at `a50e14e5`, unmodified, on ONNX Runtime 1.32.0 with the fp32 encoder

## G1 — same decisions

5,343 scored events and 114 feedback lines, in order, state carried. Corpus and
oracle came from an author who had not seen the port. Two oracle runs agree
apart from latency, and so does a run with a different thread count.

| | |
|---|---|
| tier, surface, target id, syntax hit, evidence text, stage names | equal on every event |
| tiers reached | allow 2145, incident_page 1651, auto_block 1137, watch 247, verify 114, allowlisted 49 |
| exits reached | network 3836, lexical block 916, prefilter 418, fast path 173 |
| largest score difference (bar 1e-3) | event 2.264e-4, entity 1.155e-4, target 5.479e-4, base 3.624e-5 |
| scores within 1e-3 of a deciding threshold | 0 |

**Fresh check, after the port was finished:** two corpora made by splicing and
mutating the raw text and reshuffling entities (seeds 101 and 202), 10,686
scored events. Decisions equal on every one. One entity score is off by
1.112e-3, past the bar: rounding in the encoder (9e-5 on that event) grows
through the recurrent state. A decision can therefore flip when a score lands
within about 1e-3 of a threshold; none did.

## G2 — cost per event, medians in microseconds

bmo, exclusive job, 5 threads each, three alternating rounds:

| Exit | ours | upstream | ratio |
|---|---|---|---|
| fast path | 1.50 / 1.67 / 1.54 | 1.54 / 1.54 / 1.54 | 1.0 |
| lexical block | 7.00 / 7.29 / 7.33 | 6.08 / 6.12 / 6.00 | 1.2 |
| prefilter | 20.46 / 20.50 / 20.21 | 17.12 / 17.21 / 17.29 | 1.2 |
| network | 868 / 862 / 853 | 468 / 473 / 472 | 1.8 |

Upstream's binary links `mimalloc`, ours uses the system allocator; the 1.2x
was not chased further. The 1.8x is the encoder gap of Bench 1418.

Load 2 to 3 of 30 cores, AC power. `bench_preflight.sh` was not run. Job
`01a2cbf2-8040-7913-9c1c-d0b571dd3714`.

## Limits

- Parity with upstream, not a measure of how good its decisions are. The port
  inherits its false positives and misses.
- Compared against the fp32 encoder. `encoder_int8.onnx` is not ported.
- The default state caps (50,000 targets, 1,024 tenants) are not reached by the
  corpus; eviction is tested with small caps.

## Reproduce

`scripts/alderson_decision/`: `make_corpus.py <upstream checkout> events.jsonl`,
`oracle.rs` (built inside the upstream checkout), `mutate_corpus.py` for the fresh
sets, then `alderson-decision-cell --bundle <dir> --events … --oracle …`.
events `bce878a970366c54…`, oracle `21388044c1788b64…` (the oracle carries
latencies, so a rebuilt one differs in those). Neither is in git.
