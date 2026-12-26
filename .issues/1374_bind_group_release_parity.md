# Issue 1374 — Repeated-session Metal cache release
**Status:** OPEN — validate the intervention measured in 271e9f6b independently of L4.
**Claimed:** codex-9b9423361c8a@amo, 1798287171, expires 2026-12-28T12:12:45Z

- [ ] Compare identical multi-token sequences and per-stage cleanup across repeated W8192 sessions with clearing off/on.
- [ ] Check throughput under quiet preflight with balanced arm order. Require exact tokens and at least 0.95× control throughput before considering promotion.
