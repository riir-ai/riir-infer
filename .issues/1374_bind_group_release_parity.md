# Issue 1374 — Repeated-session Metal cache release
**Status:** LANDED + CLOSED 2026-12-28 — both checkboxes done (parity `0f6955f8` + `5a1248c0`; throughput bench 1404 PASS) and the promotion adjudicated + landed per the delegated verdict (session `629e294c-bd48-4644-89d6-e760bf0b37e4` r1 REVISE, conditions executed `6f43cbcb7a1a`): the clear is DEMOTE-ONLY default-on inside the armed session-release window (`RIIR_DIST_SESSION_RELEASE_CLEAR_BG` exact `0` demotes; vendor default stays no-clear; engagement in the `[session-release]` census). The standing record: `.benchmarks/1404_i1374_bind_group_clear_throughput_cell.md` + `.docs/011_dist_prefill_width_probe.md` §1373/1374.
**Lease closed:** zed-1f6ee8c7@amo, 1798487012, was expires 2026-12-31T03:05:00Z — closed 2026-12-28 with the landing; the issue folds per the noise-reduction rule (doc note carries the hash).

- [x] Compare identical multi-token sequences and per-stage cleanup across repeated W8192 sessions with clearing off/on.
- [x] Check throughput under quiet preflight with balanced arm order. Require exact tokens and at least 0.95× control throughput before considering promotion. — **Bench 1404 PASS** (bmo exclusive, ABBA ×2 sets, wall_ratio 1.1625, both pairs agree, TOKENS-EXACT 8/8, 16 preflights PASS; the clear arm FASTER in both sets — `.benchmarks/1404_i1374_bind_group_clear_throughput_cell.md`).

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
