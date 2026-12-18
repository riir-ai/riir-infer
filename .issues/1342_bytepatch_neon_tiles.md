# 1342 — BytePatch NEON register blocking for Plan 644
**Status:** Active — isolate four-lane 2×2, four-position and 4×4 kernels against shipped 4×16.
**Claimed:** codex-e50cddb8b664@m3, 1797581862, expires 2026-12-20T08:17:42Z

- [ ] Compare the same packed buffers, ascending fused reductions and all output bits.
- [ ] Compare complete RGB scores including packing and epilogue, with balanced release pairs on quiet hardware.
- [ ] Retain the incumbent unless the challenger wins repeatably at the scoring boundary. No decode or corpus change.
