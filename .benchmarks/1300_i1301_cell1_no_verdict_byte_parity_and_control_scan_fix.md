# Bench 1300: i1301 cell 1 — attempt 6b NO-VERDICT (byte parity unmet by 13,280 B) + the control-scan fix

**Status:** RECORD

**Cell:** riir-infer Issue 1301 T1, cell 1, attempt 6b — the full search-allocate-gate vehicle over Qwen3.5-0.8B-Base-Q8_0 × ag_news at the pre-registered posture (probe 128 / rank 32 / retention 128, workers 4, bottom-frac 0.40, ceiling = the full Q6_K cut). Job `01a24f16-23f5-73b3-a867-b9d9e7578837`, amo shared lane, 2026-12-07 13:00→17:08 local, **wall 14,908.4 s**, PROVENANCE start load1=3.25 / end load1=5.72 (quiet-amo class), exit 0.

## Verdict: NO-VERDICT — byte parity unmet (the gate's precondition, not a bar)

```
# search: 2345 rows accepted, 49227776 net bytes freed (ceiling 63995904), 4800 episodes (2455 vetoed), ledger 249620bcdbaa…
# control: tier q6k density 0.7692 (788/1024) frees 49425408 bytes vs search 49227776
# VERDICT: NO-VERDICT — byte parity unmet: search freed 49227776, control 49425408 (slack 184352); inspect the operating point and rerun
```

- The SEARCH half is healthy and deterministic: 2345 rows / 49,227,776 B freed under the ceiling, **2455 of 4800 episodes vetoed** (the failure-feedback oracle exercised hard), ledger digest pinned, marginals phase 10,137 s.
- The CONTROL half failed to reach the matched-byte operating point: the Bresenham lattice picked `round(density×1024)` = 788/1024 → 49,425,408 B — the nearest-DENSITY point, not the nearest-BYTES point. Freed bytes are near-linear but not exactly linear in density (groups differ in size), so the closest achievable lattice point missed the search's operating point by 197,632 B vs the pre-registered slack `fullcut/1024 + max_group_delta` = 184,352 — **parity unmet by 13,280 bytes**, ~0.03% of the freed bytes. The gate refused as designed (disclosed loud, artifact still packed: `search.msalloc`, 74,394 B).

## The attempt ledger (six attempts, one verdict — infrastructure ate the rest)

| # | fate | class |
|---|---|---|
| 1 | rig-timeout kill at exactly the 7200 s cap (progress-bound throughout, cputime 381 CPU-min at kill; est under-booked 1 h, box turned contended mid-run) | timeout |
| 2 | died in 1 s — booking bug: out-dir created after the booking, redirect failed before the binary ran | booking bug (mine) |
| 3 | unannounced amo reboot 03:21 local (~75 min of search lost; /tmp wiped — the durable-paths correction follows) | reboot |
| 4 | start-refusal: the bin's own load gate (`load1 28.4 > 12`, post-reboot churn) — build leg PASSED in 51 s (durable warm target back) | load gate (working as designed) |
| 5 | unannounced amo reboot 11:33 local (~3 h of search lost; durable log SURVIVED) | reboot |
| 6 | bmo reroute — cancelled before start: bmo queue reality ~10 h deep (two exclusives ahead) | queue |
| 6b | **COMPLETED — NO-VERDICT (this record)** | — |

Infrastructure classes (reboots ×2, queue, load-refusal) never touched the posture; the one timeout stands alone. Attempt 6b ran quiet-start-to-finish.

## The fix (instrument-side only — the pre-registered bars are untouched)

`src/bin/i1301_mask_search.rs`: the control now **scans a ±8 window of densities around the rounded operating point** (pure arithmetic, no model forwards) and keeps the `num` whose freed bytes land CLOSEST to the search's (ties keep the lowest num, canonical). This honors the control's own contract ("ANY operating point is reachable at ~DEN resolution") — the old code stopped at the nearest-density point, which can miss the nearest-bytes point by a whole step (≈fullcut/1024 ≈ 155 KB, exactly the 13 KB-over-slack miss measured). The parity slack, the search posture, and `GateBars::I1301_T1` are byte-identical; only the control's reach improved. Gates re-run green (3/3 forward + 8/8 allocator), clippy `-D warnings` clean at the bin posture, release rebuilt.

## Next (pre-authorized by the issue's NO-VERDICT branch: re-book ONCE)

Cell 1 attempt 7 = same search posture + the fixed control. Determinism note: the search half is a pure function of (model, corpus, posture) — attempt 7's search rows and freed bytes must reproduce 6b's exactly (2345 rows / 49,227,776 B, ledger `249620bc…`); any drift is a determinism finding BEFORE any bar reading. Expected: the control lands within one step of the operating point → parity met → the bars (teacher-match ≥ uniform +2.0 pp AND relative golden-NLL Δ ≤ max(1.0%, 2.5·SE)) finally get their read.

## ADDENDUM (attempt 7 + the stale-binary root cause, 2026-12-07 22:2x)

Attempt 7 (job `01a24ffd`, wall 14,478 s, quiet-box): **the search reproduced 6b BYTE-FOR-BYTE** (2345 rows / 49,227,776 B / ledger `249620bc…` / corpus digest `1157e960` — the allocator's determinism laws hold across independent processes), but parity STILL failed: control picked num=796 → 49,806,336 (delta 578,560). Root cause: **stale binary** — the fix landed in two stages (rulewright verify-build ~17:05, final manual edit + rustfmt 17:12) and the last release build ran at 17:11, so attempt 7 executed an intermediate scan state. Evidence: source mtime 17:12 > binary mtime 17:11; a fresh build at 22:26 printed `Compiling` and relinked; and the temporary probe `examples/i1301_probe_control.rs` (header-only replication of `under_test_set` + `control_cut`, zero forwards) reproduces the exact freed curve: num0=788, window 780..=796, **min delta 7,168 at num=784 and num=789** (freed 49,234,944 — the lattice zig-zags ±300 KB/step locally, non-monotone), delta(796)=578,560 the window's WORST. The committed scan provably picks 784 → parity passes at 7,168 << 184,352. Control inputs confirmed identical across both runs (72 tensors / 6144 groups / fullcut 63,995,904 / density 0.769233).

Attempt 8 booked on the rebuilt binary (22:26) — the search is now determinism-proven twice; attempt 8 must reproduce it a third time, then the bars finally read. The probe example stays as the control-phase instrument (zero-forward verification of any future control change) pending the lane's close.

## ADDENDUM 2 (attempt 8 + the instrument paradox, 2026-12-08)

Attempt 8 (job `01a2511d`, wall 14,940.4 s, quiet-box, the REBUILT binary): **search triple-pin EXACT** (third byte-identical reproduction: 2345 rows / 49,227,776 B / ledger `249620bc…`) — and the control AGAIN picked num=796 → 49,806,336 (delta 578,560). The stale-binary theory is falsified: the freshly-linked committed scan produces the impossible pick.

**The paradox, stated tightly:** the committed scan (40e6d2da, src/bin/i1301_mask_search.rs:1144–1157) is a first-wins argmin over `num ∈ [num0−8, num0+8]` (num0=788 → window 780..=796). The probe curve (examples/i1301_probe_control.rs — a header-only replication of `under_test_set` + `control_cut`, matching the real runs exactly at num=788→49,425,408 and num=796→49,806,336) gives deltas [183296, 492800, 326144, 397568, **7168**, 183296, 135680, 88064, 197632, **7168**, 54784, 102400, 388096, 316672, 483328, 411904, **578560**] over that window. The argmin is 7,168 at num=784 — the scan cannot return 796 under sequential semantics. The real binary returns 796. Fresh-eyes adjudication required (verdict lane); no further cells until the paradox is cracked.

## ADDENDUM 3 (the paradox CRACKED — a capture bug in the scan itself, 2026-12-08 02:4x)

The verbatim-shape probe (examples/i1301_probe_control.rs) **reproduced the impossible pick locally** — same curve, same window, same 796/578,560 output. Root cause: the scan stored `best = Some((num, freed, plan))` and compared the next delta `d < *bf` where `bf` — the tuple's second field — is the stored **FREED BYTES**, not the running best delta. `delta < freed_total` (≈49.4M vs ~100–600K) is always-true → every iteration replaces → **last-wins**: the window's top num (796) with its worst delta. Attempt 6b's "788" predates the scan (round(density)); 7 ran a stale intermediate; 8 ran this buggy scan freshly built. My "min delta 7,168 at 784" table was the math — the code never implemented it.

The fix (commit 2f75b97b): the running state carries the delta (`ControlPick = (num, freed, delta, plan)`, compared `d < *bd`), extracted into `fn control_scan` (testable — the arm-reach verdict-arithmetic-out-of-main law), with two regression tests in the bin (`scan_picks_true_argmin_not_last_wins` — a synthetic zig-zag where last-wins is provably worse; `scan_tie_keeps_lowest_num` — the tie law over every on-point window). Gates 2/2 green, clippy `-D` clean, and the probe's fixed-shape block **picks num=784 / delta 7,168 on the real curve** — well inside slack 184,352, so parity will PASS. The search half is determinism-proven THREE times (6b≡7≡8); attempt 9 expects the quad-pin, then the bars finally read.
