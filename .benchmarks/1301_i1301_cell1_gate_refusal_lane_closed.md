# Bench 1301: i1301 cell 1 — GATE REFUSAL, the lane closes NEGATIVE (the search mask loses to uniform thinning at matched bytes)

**Status:** RECORD

**Cell:** riir-infer Issue 1301 T1, cell 1, attempt 9 — the full search-allocate-gate pipeline over Qwen3.5-0.8B-Base-Q8_0 × ag_news at the pre-registered posture (probe 128 / rank 32 / retention 128, workers 4, bottom-frac 0.40, ceiling = the full Q6_K cut), on the FIXED instrument (the control-scan delta-vs-freed capture bug, `2f75b97b`). Job `01a25207-2f59-73d0-aec7-ab646cb02a09`, amo shared lane, wall 13,391.2 s, PROVENANCE start load1≈3-5 / end load1=7.71 (quiet-amo class), exit 0.

## The verdict

```
# search: 2345 rows accepted, 49227776 net bytes freed (ceiling 63995904), 4800 episodes (2455 vetoed), ledger 249620bcdbaa972b02f267480fa44d8cb163583b8a058ff66d7a44fc87b41299
# control: tier 14 density 0.7692 (784/1024) frees 49234944 bytes vs search 49227776
# matches: base 1.0000 | search 0.8828 | control 0.9922
# retention: search ΔNLL +12.212509 nats | control -0.184000 | search rel loss +0.026314 ± 0.010808 (4 chunks)
# GATE REFUSAL — below the control margin by 12.9375 pp (bar 2.00) (bars: +2.0pp, retention ≤ max(1.0%, 2.5·SE)) — the lane closes loud, never a retune
# artifact: ~/riir-bench/i1301-cell1/search9.msalloc (74394 bytes, digest 8c7dba353c5f2142f768127c291b093ab303f7b6bf4c08916572a22adabf74f4, plan edits 2345 noop-tiers 0)
```

- **Byte parity PASSED** (the precondition, finally readable after the capture-bug fix): control at num=784/1024 freed 49,234,944 vs search 49,227,776 — delta 7,168 ≪ slack 184,352, exactly the probe's prediction.
- **The search mask LOSES to uniform thinning at matched bytes**: teacher-match 0.8828 vs the control's 0.9922 — 12.94 pp BELOW the bar's +2.0 pp margin. Retention: the search mask costs +12.21 nats (relative +2.63% ± 1.08%, 4 chunks) vs the control's −0.18 nats — both bars fail simultaneously.
- **Determinism QUAD-PIN**: the search reproduced byte-for-byte across four independent processes (6b≡7≡8≡9: 2345 rows / 49,227,776 B / ledger `249620bc…` / corpus digest `1157e960`) — the allocator's determinism laws hold; the bars read off a trustworthy mask.

## The finding (the honest negative)

At this granularity — 32-row groups over the 0.8B qwen35-hybrid FFN set, bytes allocated by the wanda-capture saliency + static row-energy priors under the greedy failure-feedback oracle — **the saliency-guided allocation is materially WORSE than uniform Q6_K thinning at the same byte cut**: uniform thinning costs ~0.8 pp teacher-match and −0.18 nats, while the search's allocation costs 11.7 pp and +12.2 nats. The search freed the same bytes but concentrated its cuts where the thin 128-token capture said "safe" — and that signal, at group granularity, is worse than noise: it anti-predicts. The failure-feedback oracle (2455 of 4800 episodes vetoed) worked — it demonstrably prevented worse — but could not find an allocation beating uniform, because the per-group signal it searches does not exist at this capture depth × group size.

## The nine-attempt ledger (cell 1, 2026-12-06 → 12-08)

| # | fate | class |
|---|---|---|
| 1 | rig-timeout kill at the 7200 s cap (progress-bound throughout; est under-booked, box turned contended) | timeout |
| 2 | died in 1 s — out-dir created after the booking, redirect failed | booking bug (mine) |
| 3 | unannounced amo reboot 03:21 local (~75 min lost; /tmp wiped → durable paths adopted) | reboot |
| 4 | start-refusal: the bin's load gate (`load1 28.4 > 12`, post-reboot churn) | load gate (working) |
| 5 | unannounced amo reboot 11:33 local (~3 h lost; durable log SURVIVED) | reboot |
| 6 | bmo reroute — cancelled: the bmo queue was ~10 h deep (two exclusives ahead) | queue |
| 6b | NO-VERDICT — byte parity unmet by 13,280 B (the control's nearest-DENSITY point) | instrument gap → the scan fix |
| 7 | NO-VERDICT — parity −578,560 (stale binary: built 17:11, final source 17:12) | stale binary (process) |
| 8 | NO-VERDICT — parity −578,560 on the FRESH binary → the paradox | capture bug (cracked) |
| 9 | **GATE REFUSAL — the bars read, the search loses, the lane closes** | the verdict |

## What stays (the instrument is regression-armed)

- `src/adapter/mask_search.rs` (the MSALLOC1 artifact + the greedy allocator + the failure-feedback oracle + `GateBars::I1301_T1`) and its fixture gates — opt-in under `deletion_mask`, regression-armed.
- `src/bin/i1301_mask_search` — the search-allocate-gate vehicle; `fn control_scan` carries the delta-state law with two regression tests pinning the capture-bug class (Bench 1300 addenda 2–3).
- `examples/i1301_probe_control.rs` — the zero-forward control-phase probe (verifies any future control change against the real model header in seconds).
- The artifacts + logs at `~/riir-bench/i1301-cell1/` (four msallocs + four logs, ~600 KB — the evidence behind this record).

## Re-open conditions (per the kv_depth_census precedent)

A CLASS change, never a retune: (a) a capture-space change — the 128-token sweep is the anti-prediction suspect (deeper/more diverse captures change which groups look safe); (b) a granularity change — 32-row groups may be too coarse for saliency to express an edge over uniform; (c) a different saliency family with proven per-group signal. A bottom-frac/budget/probe retune within this posture is explicitly NOT a re-open.

**Lane CLOSED NEGATIVE 2026-12-08** — the pre-registered falsifier did its job: the allocation-search hypothesis died at the gate, loudly, on a fully-pinned instrument. Session: zed-c2133f9d@amo (the overflow-continuation chain: zed-5652526a@amo → zed-9e1fddb6@amo → zed-c2133f9d@amo), lease exp 2026-12-08T15:24:55Z folded with the close.
