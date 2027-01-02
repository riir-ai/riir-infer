# Issue 1401 — HISTORICAL numbering collision `.issues/1400` (two removed holders, unpinned)

**Status:** FILED 2027-01-02 (zed-537d06f6@amo) — the `numbering_gate.py` historical-collision census found `.issues/1400` held by TWO removed documents with no pin row and no live file. This issue is the record + the repair work item. The `.issues/.highwater` bump to 1401 rides the filing commit (the bump-for-a-closed-allocate law).

## The finding (gate output, 2027-01-02)

```
✗ 1 HISTORICAL numbering collision finding(s) — a number held by two REMOVED documents is
    invisible to the tracked-duplicate check above:
    UNPINNED collision .issues/1400: 1400_bonsai25_gpu_4k_prompt_garbage_output ·
    1400_reader_share_gpu_logit_value_as_token_id — a number above the era boundary held by
    2 documents
```

## The two holders (git `--diff-filter=A --full-history`)

- `1400_bonsai25_gpu_4k_prompt_garbage_output.md` — added `fc86a38f` ("file the Bonsai-2.5 GPU garbage output on ~4K prompts"), removed `50ab707e` ("docs(1400): close, fixed in 9a6a8d3f...").
- `1400_reader_share_gpu_logit_value_as_token_id.md` — added in `9a6a8d3f` ("fix(1400): reader-share-gpu picked the logit value as the token id").

One number, two unrelated lanes, both closed and removed — the number 1400 is a closed hole under the recycle ban (monotonic, never reused), and the collision is UNPINNED: `katgpt-rs/scripts/number_collisions_expected.txt` carries no row for riir-infer 1400, so the gate stays red until pinned or repaired.

## Repair (the owning lane's call, per the numbering discipline)

Per `katgpt-rs/scripts/numbering_gate.py`'s era-boundary rules: ≥ era_boundary → WALL by MEMBERSHIP with reasons — a pin row in `number_collisions_expected.txt` (riir-infer section, reason per holder: two same-day independent allocations, both closed, citation weight or first-allocation adjudication recorded) is the standing repair for the historical class; the alternative (renumber the loser) is unavailable — both holders are REMOVED (nothing to renumber; the git record IS the history). Adjudication inputs: first allocation (`fc86a38f` predates `9a6a8d3f` by commit order in the log above — verify with `git log` timestamps), citation weight (`katgpt-rs/scripts/citation_weight.py riir-infer .issues 1400`).

- [ ] Pin row (or adjudicated repair) in `katgpt-rs/scripts/number_collisions_expected.txt` + the riir-infer collision record row it requires, same commit, gate re-run green.

Session: zed-537d06f6@amo, epoch 1798896720.
