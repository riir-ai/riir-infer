# 1340 BytePatch scoring and classifier projection
**Status:** Token readout wired. Awaiting trained consumer release gate. RGB promotion rejected.
**Claimed:** codex-bytepatch@m3, 1797566301, expires 2026-12-20T03:58:21Z

- [x] Fuse ordered blue table additions and compare against the incumbent.
- [x] Project one requested token row. Check all 256 logits including non-class bytes.
- [x] Prove borrowed RGB, four-byte and SIMD views preserve arbitrary tails and record boundaries.
- [x] Run paired release measurements on a quiet rig. Require parity and repeatable end-to-end gain before promotion. Keep raw corpus storage.

The projection_probe feature exposes single_pass_head and token_logits_at.
The latter mirrors ARM grouped FMA and scalar tail rounding. The default
forward and consumer stay on the incumbent. The borrowed view proof uses
slice::as_chunks directly. No new storage format or training is required.
Run cargo test -p riir-infer-bytepatch --release --features projection_probe
--test projection_probe -- --include-ignored --test-threads=1 --nocapture
on an exclusive rig. Compare 24 alternating pairs per case after warmup.

Exclusive amo 01a28751-16c3-7a43-855e-b33d9724e0e5 at 005aaf62 passed 4/4.
PROVENANCE: power=AC Power load=1.68 swap=3536.81M canary=skipped powermode=0(auto) ane=ok
Median paired candidate/base ratios were 0.89918 (token, 24/24 wins),
0.99223 (RGB one thread, 13/24) and 1.03285 (RGB three threads, 10/24).
Retain the incumbent RGB scorer. The token result covers a synthetic
48-position forward, with no absolute serving latency claim.
On m3 the pinned riir-ai 90400a425 fixture, stripped of labels and padded
as in pick, gave 76,800/76,800 bit-identical logits in debug with the
412886a9 mint. Consumer wiring landed in riir-ai f7cd7578c.

- [ ] Verify trained grammar and allocation gates in amo 01a28754-5a39-7ac2-bc0f-8488d044c448.
