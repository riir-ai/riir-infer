# Issue 1374 — Repeated-session Metal cache release
**Status:** OPEN — repeated-session parity passed, throughput pending independently of L4.
**Claimed:** zed-1f6ee8c7@amo, 1798487012, expires 2026-12-31T03:05:00Z

Re-claimed 2026-12-29T02:37Z by zed-1f6ee8c7@amo after holder absence:
codex-9b9423361c8a@amo last activity 2026-12-26T19:11+07 (62h silent), absent
from the amo agent list and the continuation census; lease expired
2026-12-28T12:12Z. The experimental `I1374_CLEAR` patch from the dead
holder's scratch (`infer-cache-9b942336`, jobs 5a1248c0/6010c3ed lineage) is
adopted env-gated in this claim; the throughput cell rides the registered
i1335_t4 shape (Bonsai 2.5 PQ2_0, split 32, W_c 8192, warmup 1 + 2 sessions)
as an ABBA control/clear cell on a quiet exclusive window.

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
