# Issue 1374 — Repeated-session Metal cache release
**Status:** OPEN — repeated-session parity passed, throughput pending independently of L4.
**Claimed:** codex-9b9423361c8a@amo, 1798287171, expires 2026-12-28T12:12:45Z

- [x] Compare identical multi-token sequences and per-stage cleanup across repeated W8192 sessions with clearing off/on.
- [ ] Check throughput under quiet preflight with balanced arm order. Require exact tokens and at least 0.95× control throughput before considering promotion.

Job `5a1248c0` on amo used the temporary cache switch described in
`.docs/011_dist_prefill_width_probe.md` with warmup IDs logged at
`bbb7e269`. The 32,768 input tokens followed (13i + 7) mod 32749.
With EOS disabled, all three sessions per arm produced the same 16 IDs
(254 through 449 in steps of 13). Both stages dispatched four 8192-token
blocks per session. HAL requested bytes after each cleanup were

| Stage | Control 1 | Control 2 | Clear 1 | Clear 2 |
|---|---:|---:|---:|---:|
| Head | 17334014952 | 17334014952 | 204477672 | 204477672 |
| Tail | 17165839080 | 34261821928 | 69856232 | 69856232 |

Two cleanups establish growth in this control sample only. No latency
claim from this instrumented job. For timing use ABBA, one binary without
allocation counters or width tracing, same inputs. Compare total control
wall time divided by total clear wall time for equal work, including
rebuilds from head launch through tail exit. Require preflight before
and after each arm and identical tokens throughout.
