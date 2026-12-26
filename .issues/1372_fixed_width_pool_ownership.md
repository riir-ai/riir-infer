# Issue 1372 — fixed-width memory ownership after session release
**Status:** OPEN — split from Issue 1344 L1. Scope is allocation accounting at width 8192, independent of L4 timing.
**Claimed:** codex-9b9423361c8a@amo, 1798283675, expires 2026-12-28T11:14:35Z

- [ ] Sample allocator usage before construction, before release and after cleanup, before rebuilding the forward.
- [ ] Verify an armed 32768-token Metal run on both stages. Require matching counters at each point and report unavailable data explicitly.
- [ ] Compare changes in live bytes, padding and idle reservation against the device footprint. Leave unexplained differences unassigned.
