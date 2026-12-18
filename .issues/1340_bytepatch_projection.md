# 1340 BytePatch scoring and classifier projection
**Status:** In progress. Research 710 and Plan 644 follow-up in katgpt-rs.
**Claimed:** codex-bytepatch@m3, 1797566301, expires 2026-12-20T03:58:21Z

- [x] Fuse ordered blue table additions and compare against the incumbent.
- [x] Project one requested token row. Check all 256 logits including non-class bytes.
- [x] Prove borrowed RGB, four-byte and SIMD views preserve arbitrary tails and record boundaries.
- [ ] Run paired release measurements on a quiet rig. Require parity and repeatable end-to-end gain before promotion. Keep raw corpus storage.

The projection_probe feature exposes single_pass_head and token_logits_at.
The latter mirrors ARM grouped FMA and scalar tail rounding. The default
forward and consumer stay on the incumbent. The borrowed view proof uses
slice::as_chunks directly. No new storage format or training is required.
Run cargo test -p riir-infer-bytepatch --release --features projection_probe
--test projection_probe -- --include-ignored --test-threads=1 --nocapture
on an exclusive rig. Compare 24 alternating pairs per case after warmup.
