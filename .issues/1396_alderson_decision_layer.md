# Issue 1396 — Alderson decision layer: canonicalizer, lexers, prefilter, calibration, tier

**Status:** OPEN — claimed; bars pinned before the first parity run
**Claimed:** katgpt-rs-fb-56d8, 1798717050, expires 2027-01-02T11:37:30Z
Date: 2026-12-31
Follows: Issue 1395 T7 (deferred there, asked for by the owner 2026-12-31) · Research [076](../.research/076_alderson_v3_graph_recipe.md)

The port (Issues 1368, 1395) stops at logits. Upstream turns an event into a
decision with code around the two graphs. This issue ports that code, so a raw
request or log line becomes a tier.

Upstream: `github.com/divergentlabsxyz/alderson` at
`a50e14e5fd0a83da9aae372c83bf3b37ed9cc5ab` (v3.0.0, Apache-2.0),
`rust/aldersond/src/{engine,waf_lexers,sql_guard}.rs` · weights
`huggingface.co/divergentlabs/alderson` at
`131183b4703f5b39b4af7fc8013c91186cda61fd`.

## Scope

- [ ] T1 Lexers, SQL guard, URL/JSON normalization, stage-0 fast path, the
      hashed stage-1 prefilter (`stage1_prefilter.bin`, sha-pinned)
- [ ] T2 Canonicalizer, surface and target detection, secret/PII redaction,
      context features (28 of the 40 upstream computes; v3's `ctx_dim` cuts the rest)
- [ ] T3 Entity, target and tenant state; `score_event` → tier; the dual-signal
      neural block rule; `record_feedback` (threshold offset + allowlist)
- [ ] T4 Parity cell against upstream's own engine on ONNX Runtime
- [ ] T5 Docs: AGENTS row, HISTORY, bench row, attribution

Out: hooks, webhooks, OCSF, HTTP/gRPC servers, metrics, the micro-batch path,
`encoder_int8.onnx`. v3.0.0 only; the v1 bundle ships no prefilter and refuses.

## Bars (pinned before the first run)

| ID | Bar |
|---|---|
| G1 | ≥ 2,000 events through upstream's `score_event` and ours, same order, same timestamps, state carried. Tier, surface, target id, syntax hit, syntax evidence and stage names equal on EVERY event |
| G1n | `event_score`, `entity_score`, `target_entity_score`, `base_score` within 1e-3 absolute |
| G1r | a tier mismatch counts as a mismatch even when upstream's score sits within 1e-3 of a threshold; such rows are listed, never excused |
| G1c | the corpus reaches every tier (allow, watch, verify, incident_page, auto_block, allowlisted) ≥ 20 times, all four surfaces, all three early exits, and feedback |
| G2 | report only: same-box cost of the paths that skip the network, against upstream |
| G3 | default build and `alderson_port` alone pull no new crate; `regex` is optional |

A pass is parity with upstream's decisions. It says nothing about how good
those decisions are.

Fixed by: (pending)
