# Issue 1400: reader-share-gpu used the top logit VALUE as the token id
**Status:** OPEN, fix and unit test landed; waiting for the 2K and 4K model legs on bmo (jobs `a39a67ce`, `f32f3709`).
**Claimed:** katgpt-rs-33@amo, 1798817545, expires 2027-01-03T15:32:25Z

**Correction.** This issue first said the Bonsai-2.5 GPU forward returns garbage on short prompts, then that prompt length was the trigger. Both were wrong. The GPU forward was never shown to be at fault, and no serving or league path is involved.

## Cause

`faa66d22` replaced `argmax_first` in `reader-share-gpu.rs` with `argmax_top2`, which returned `(best_value, second_value)`; the caller then did `out_ids.push(top as usize)`. A top logit of 15.x became token id 15 (`0`), 16.x became `1`, 13.x became `.`. Hence the digit and punctuation output.

It looked like a length effect because all 42 passing 32K legs were captured by the earlier build, and every other leg (2K, 4K, 4.6K, 8K, 16K) by the 14:18 rebuild that carries `faa66d22`. No 32K leg was run with the rebuilt binary.

## Effect on Issue 1397

- The 42 32K rows are from the earlier build and are not affected.
- The 14:02 multi_key anchor mismatch also came from the earlier build, so this bug does not explain it. It is still open there.
- No anchor was re-run after the rebuild, so the margin evidence `faa66d22` was written for does not exist yet.
- The 30 GPU 4K rows from the rebuilt binary (`gpu4k-a`) are void.

## Tasks

- [x] T1: `pick_with_margin` returns the index from the shared `argmax_first` plus the margin; the unit test uses a top logit whose value differs from its index.
- [ ] T2: trial 0 exact at 2K and 4K with the fixed binary.
- [ ] T3: re-run the GPU 4K set and the 32K repeats for Issue 1397.
