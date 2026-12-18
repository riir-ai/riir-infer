# 1343 — Reuse the RGB head's NT pack across scores
**Status:** Active — Plan 644 follow-up to Bench 1346, opt-in scoring only.
**Claimed:** codex-e50cddb8b664@m3, 1797584414, expires 2026-12-20T09:00:14Z

- [ ] Reuse PackedNt16 with an immutable table lifetime. Preserve existing gates, defaults and arithmetic.
- [ ] Check all logits, repeated use, mismatched weights and row tails.
- [ ] Measure cold preparation and paired full-score reuse at 32 and 192 rows. Report extra memory and reject default promotion without a measured consumer.
