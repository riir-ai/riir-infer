# Bench 1298 — i1259 A1v2: the A1 cross-arch G1 read (Plato's Key, Bonsai-2.5 donor → llama-3.2-3B recipient, hybrid donor store)

**Verdict: `G1_OUTCOME ControlsUnclean` — the gate structure refused PASS; the transfer signal itself is real (~2× every floor).** Not a PASS (the 1254 close-contract does not fire) and not Negative; the typed verdict is the lane's honest output. Job lineage v1–v8 (1259 issue), frozen read v8 `01a24b4e-37da` (exit 0), eval at diag tip `87d9276561a1`, mode A1, n_test 102 ≥ MIN_TEST_PAIRS 60.

## The frozen read (v8, the only G1-relevant line quoted verbatim)

```
G1_OUTCOME ControlsUnclean transfer 0.4216 identity 0.2157 random 0.2059 shuffled 0.2353 n_test 102 mode A1
```

| arm | rate | Wilson LCB |
|---|---|---|
| **transfer** (the fitted band-cart rotation, (ℓA 24, ℓB 9)) | **43/102 = 0.4216** | 0.3303 |
| identity (no rotation) | 22/102 = 0.2157 | 0.1470 |
| random_rotation | 21/102 = 0.2059 | 0.1388 |
| shuffled (mispaired facts) | 24/102 = 0.2353 | 0.1635 |

## Why ControlsUnclean (the pre-registered gate, read from `src/i1254_eval.rs::g1_verdict`)

- `controls_clean = random < identity AND shuffled ≤ identity` — random 0.2059 < identity 0.2157 **✓**, but shuffled 0.2353 ≤ identity 0.2157 **✗**. The shuffled control sits 2.0 pp ABOVE the identity control → the gate refuses PASS regardless of the transfer's size.
- The bars (all three required for Pass): absolute `transfer ≥ 0.15` **✓** (0.4216); `≥ 3× random` **✗** (needs 0.6177, has 0.4216); `≥ 2× identity` **✗** (needs 0.4314, has 0.4216 — a 0.98 pp miss).
- **Margin honesty:** the control inversion is 2.0 pp on n=102 with overlapping Wilson LCBs (identity 0.1470, shuffled 0.1635) — a statistical tie, not a solid inversion; and the multiplier misses are 19.6 pp on ≥3×random (needs 0.6177, has 0.4216) and 0.98 pp on ≥2×identity (needs 0.4314, has 0.4216 — 43/102 where 44 passes). **[CORRECTED 2026-12-08: this line originally said "the two multiplier misses are ≤1 pp" — true only for the identity bar; the random bar misses by 19.6 pp. Verdict-session catch, session f326948d round 1.]** The typed verdict stands; the margins are disclosed, never re-interpreted.

## What the read establishes

- **The cross-arch transfer signal is real**: 0.4216 vs floors 0.206–0.235 — ~2× every control, far above random + noise (the pre-registered Negative branch did NOT fire: `transfer ≤ random + 2pp` is false by 19.6 pp). A closed-form band-cart rotation fit on 368 train pairs from a Bonsai-2.5 donor store transfers factual recall into a llama-3B recipient at double the control rates.
- **The strict pre-registered gate refuses PASS** on control cleanliness (the 2 pp shuffled/identity inversion) + the two ≤1 pp multiplier misses. Per the gate's own semantics that is `ControlsUnclean`, not Intermediate (the controls check precedes the bar ladder).
- **Selection**: (ℓA 24, ℓB 9) at val 0.6364 — the deepest donor plane × mid recipient plane; the full 66-combo cartesian grid ran (65 fit, 1 rank-deficient skip) with per-combo val rates 0.32–0.64, every combo digest-pinned + resumed from `val/{la}_{lb}.json`.

## The pool + baselines (p1–p3)

- Paired pools (the donor∩recipient recall join, both-sides-recall law): **train 368 · val 44 · test 102** — the hybrid donor store's recall (the i1259 fix-arms arc, 22→88/192 → the state_v2 recapture) lifted the pool past MIN_TEST_PAIRS 60 for the first time (the pre-hybrid pool was 35, Bench 1281's refusal shape).
- Effective rank 184 (protocol 256 adapted by the min-anchor law: **DEVIATION — rides the report**, the pre-registered adaptation).
- Recipient (llama-3B) greedy baselines: train 897/991 = 0.9051 · val 96/107 = 0.8972 · test 250/289 = 0.8651 — the recipient reads the corpus fine; the transfer question is purely about the donor→recipient key mapping.

## The report-only extras (p7–p8, all resumable files on the 4090)

- **Scale law**: spread 0.2728 · LS 0.0229 · rel dev **9.16e-1** — the fitted scale and the least-squares scale disagree by nearly an order of magnitude; disclosed, unadjudicated (the A1 protocol carries it as a number, no bar).
- **Chained round-trip cosine**: 0.2299 (the forward fit composed with the reverse fit recovers ~0.23 cosine — the two-model composition loses most of the alignment; consistent with the ~2× (not 10×) transfer signal).
- **mKNN contrast**: named-unavailable for cross-arch (no raw cosine across 3072/5120 dims — the pre-registered named-unavailability shape).
- **Dark-memory arm (A1-only, llama-forward-only)**: 15 dark facts (cap 64) — ICL **14/15** · rank-1-of-≤50 **9/15** (median in report.json). The recipient recalls dark (never-captured) facts at high rates under ICL — the llama-side knowledge floor is high; the transfer's job is donating what the donor knows, not filling recipient gaps.
- **Self-swap ceiling**: SKIPPED loud-counted (`arms/self_swap_ceiling.skip`, the cross-arch dim class — the (don,rec) swap shape fits d_a = donor width and applies to recipient-width keys; broken for every cross-arch pair by construction, invisible for A2). The disclosure rides `report.disclosures`. Follow-up filed: the A1-honest ceiling is the recipient self-map (both sides = rec keys at ℓB), a separate pre-registration, not this run's gate (G1Inputs reads transfer/identity/random/shuffled only).

## Run lineage (the booking chain, all classes recorded in the 1259 issue)

v1 FATAL eval-bin-missing (missing CARGO_TARGET_DIR — the build landed in the worktree's own target\) · v2 exit -196608 (the rig runner's shell layer strips backslashes; -File paths ride forward slashes) · v3 same FATAL as v1 (PowerShell parses scripts before exec — the driver's self-pull cannot fix the running instance) · v4 rc=101 (the sibling-layout class: the diag branch's manifest resolves ../katgpt-rs relative to the worktree; under E:\tmp it is missing — proven on amo both directions) · v5 FATAL the band-equality bail (the claim-note premise defect: 6a5b378 is NOT an ancestor of a1f145a6 — DAG-verified; the merge `10732474929a` composed the join fix with the diag slot fixes) · v6 the grid died at (ℓA 19, ℓB 8) rank-deficient (class: per-combo data defect fatal'd the grid; fix `a790d470bdae` skips loud-counted with resume markers) · v7 froze the G1 arms then died inside the ceiling (class #7; fix `87d9276561a1` skips the dim class) · **v8 exit 0** (job `01a24b4e-37da`, 27 min: the grid + arms fully resumed from disk; the dark arm's 24 min dominated).

## Cross-checks

- Corpus digest 34b18a6a… matches the 1254 arc's donor corpus (1387 facts) — the same corpus, splits recomputed from the corpus (never trusted from rows).
- The G1 arithmetic is `g1_verdict`'s own (pre-registered, fixture-tested `g1_verdict_table`); this record quotes the printed outcome, never a hand re-adjudication.
- The 1240 T2b cell (Bench 1294 lineage) is a SEPARATE lane on amo — unrelated to this read; no numbers cross-contaminate (different boxes, different processes, the 4090 exclusive throughout).

## Disposition

- The **A1 G1 read is EXECUTED and typed**: `ControlsUnclean` of record. The 1254 fold-row contract fires on PASS only — **1254 stays OPEN**, now carrying: A2 G1 PASS (Bench 1290) + A1 G1 ControlsUnclean (this record). The corpus-expansion re-open bar (1254) and the control-structure question (this record's inversion + the ≤1 pp multiplier misses) are the named next-design inputs; any re-registration (a cross-arch-honest identity control, a band-matched pairing, more rounds) is a NEW pre-registration, not a retune of this one.
- 1259's lane deliverable (the A1 re-eval executed at the hybrid posture) is **DISCHARGED**; the lease folds with this record.

PROVENANCE: the 4090 exclusive throughout (the box drained — this cell ran alone); the eval is the store-only + llama-forward CPU leg (GPU 0%); every number above is quoted from the v8 job log / report.json, never re-measured. Session: zed-3054d07a@amo, epoch 1796572663.

## Correction + disposition rider (2026-12-08, delegated verdict session `f326948d` round 1)

- **Margin correction (the required record fix):** the Margin-honesty bullet's "two multiplier misses ≤1 pp" was WRONG — ≥3×random misses by **19.6 pp** (0.4216 vs 0.6177), ≥2×identity by **0.98 pp** (0.4216 vs 0.4314; 43/102 where 44 passes). The bar-ladder bullet above was always correct; only the margin-honesty sentence erred. The 2.0 pp shuffled-over-identity inversion is a statistical tie on n=102 (overlapping Wilson LCBs). The line is corrected in place with a marker.
- **Verdict (d) DEFER on the A1 re-registration; designs (a) stronger-identity, (b) controls-to-disclosures, (c) more rounds all REJECTED — none reaches PASS under the registered bars:** (c) tightens the CI around ~2×random with the 3× bar still ~20 pp out; (a) strengthens the identity control the 2× bar is judged against; (b) still fails the random bar and is outcome-driven after seeing the data. **PASS on A1 is unreachable under the registered bar set**; any retry is a NEW pre-registration with a NEW BAR SET — never a retune of this one.
- **Re-open triggers:** a consumer lane needing a cross-arch adjudication, OR the already-filed A1-honest recipient self-map ceiling run (the follow-up in the Disposition above), OR the `rope_freqs.weight` loader arm landing (filed as `.issues/1318` at the 1254 close, 2026-12-09 — see the conditions rider below). Until one fires, i1254 stays open carrying A2 PASS 1290 + this typed ControlsUnclean — the honest terminal read (the Negative branch did not fire, so no demotion is warranted either).
- **A1 conditions rider (2026-12-09, the close verdict session `62cc5e88` round 1):** the A1 recipient (llama-3.2-3B, a rope-scaled checkpoint) ran on PLAIN RoPE frequencies — `rope_factors=false` — because the `rope_freqs.weight` loader arm was never wired (`gguf_loader.rs` both sites hard-code `None`; `.issues/1318` owns the read). Effect unmeasured, probably small at the clamped context length; the verdict of record is unaffected (ControlsUnclean refused under the registered bars — a stronger recipient can only move floors), but the condition belongs in the record and the loader arm is a prerequisite for any honest A1 retry. The paired re-read (Bench 1317, READ A) inherits the same condition.
- **Keep-record for the load-bearing trees:** the `i1254-diag` branch (unmerged; band-cart + eval-latent fixes), the donor/recipient stores (`E:/tmp/i1254_state_v2`, `E:/tmp/i1254_out_a1v2`, the diag state/out dirs) and the warm build trees (`E:/tmp/i1254tgt`, `E:/tmp/i1254diagtgt`) stay until a trigger fires or a later lane retires them with an explicit record.
- **Per-item outcomes census (the paired-re-read feasibility check the verdict asked for):** the `test_arms/*.json` files persist AGGREGATES only (arm, layer_a/b, n, hits, rate, wilson_lcb — verified on `identity.json`, 9 lines); the per-combo `val/{la}_{lb}.json` files likewise carry per-combo rates. **No per-item paired outcomes persist ⇒ the paired shuffled-vs-identity offline re-read is NOT rig-free** — a diagnostic lane would first add a per-item dump to the eval on the diag branch, then re-run the arms (store-only CPU leg, no 27B load, `--est 30m`).
