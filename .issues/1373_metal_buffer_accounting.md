# Issue 1373 — Attribute the post-cleanup Metal footprint
**Status:** OPEN — allocation-only follow-up to issue 1372 (d965daa4), independent of the Issue 1344 L4 timing work.
**Claimed:** codex-9b9423361c8a@amo, 1798286061, expires 2026-12-28T11:54:21Z

- [ ] Balance the existing wgpu Metal buffer byte counter across create, import and destroy. Count requested lengths, not physical allocations.
- [ ] Compare per-stage HAL and CubeCL totals with Metal headroom before construction, before drop and after cleanup at width 8192.
- [ ] Verify counters are active and reject unsupported or inconsistent readings. Do not infer an owner outside the measured layers.
