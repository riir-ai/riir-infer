# Bench 1290: i1254/i1259 — the hybrid-protocol re-capture cell: A2 G1 PASS (the recall-yield fix arc, final record)

**Parent watch record:** Bench 1284 (`1284_i1259_recapture_hyb_interim_watch.md`, the interim projections — this record folds its duty).
**Pre-registration:** the i1259 re-registration (commit `6c91353`, committed BEFORE the re-capture) + the verdict session folded at `aef24c6` (AGREE Option A: T0 = the go/no-go gate; artifact-confirmed → fix; the branch executed).
**Interim-parent numbers corrected by this record:** the any-of-aware re-score (zed-abf1ad74 `cdf555b`+`9e513fb`, K-invariant +7 honest, donor 19.8%) supersedes the 21.4% quick-containment figure as the cited pre-fix baseline.

## The arc (one line each)

1. Run #3/#4 (Bench 1281's cell): both arms NO-VERDICT — A1 structural (the `join_paired` equal-band precondition fired before the gates), A2 typed pool refusal (35 < 60; donor recall ceiling 155/1387 = 11.2%, relation-skewed).
2. T0 diagnostic (192 rows, 12/relation × 16): **immediate-EOS 90/192 (46.9%)**, cut-at-1–3-tokens 46, prompt-echo/quote-echo degeneration — the donor's greedy RAW-COMPLETION decode collapses on this prompt family; NOT knowledge absence, NOT matching, NOT corpus size.
3. F2 `--eos-suppress-window` (the masked-argmax continuation): 22→31 recalled; empty bucket 90→0.
4. F1 `--few-shot` v1 (blanket): the echo family SOLVED (co 12/12, an 9/12, lg 11/12) but c fell 11/12→0/12 (exemplar-list chaining, recency-anchored) — the measured per-relation split.
5. F1 v2 `--few-shot-rels` (per-relation arming + stride + subject exclusion) → **HYBRID posture measured 88/192 = 45.8%** (T0 22, F2 31).
6. Re-capture R1: donor 1387/1387 at the hybrid posture (state_v2); the recipient stores copied in unchanged (no re-run owed — the llama/Bonsai-2 legs never changed).
7. The eval (three latent bugs fixed en route, each on first-real-execution: the FitMeta absolute-vs-slot contract, the selection-step artifact read path, the ceiling/chained hand-built metas — all the absolute-vs-slot class, all `9a78754`+`0d83fa2`+`a1f145a`): **G1_OUTCOME Pass**.

## The verdict (mode A2, pre-registered gates verbatim)

Paired pools: train 372 · val 47 · **test 105** (the floor 60 beaten 1.75×; run #4's pool was 35).
Recipient baseline: train 0.9011 / val 0.9252 / test 0.8824 (the 0.25 gate: massive pass).
Selected combo: **(ℓA 24, ℓB 24) — val 0.9149 of 121 combos**; rank 186 (protocol 256 adapted by the min-anchor law, DEVIATION rides the report); PC energy 0.9152/0.9158; spread scale 1.2375.

| arm | rate | Wilson LCB |
|---|---|---|
| **transfer** | **95/105 = 0.9048** | 0.8335 |
| identity | 36/105 = 0.3429 | 0.2591 |
| random-rotation | 31/105 = 0.2952 | 0.2165 |
| shuffled | 26/105 = 0.2476 | 0.1749 |
| self-swap ceiling | 93/105 = 0.8857 | 0.8108 |

**G1: transfer ≥ 0.15 ✓ (6.0×) · ≥ 3× random (0.886) ✓ (3.06×) · ≥ 2× identity (0.686) ✓ (2.64×) · controls clean ✓ ⇒ PASS.**
Machinery ceiling: transfer 0.9048 ≈ ceiling 0.8857 — the protocol is machinery-saturated (the swap pipeline itself is the binding constraint, not the rotation; the headroom question is the ceiling's, not the map's).

Report-only extras: scale law spread 1.2375 vs LS 0.7806 (rel dev 3.69e-1 — the pre-registered divergence, recorded, no demote); chained round-trip cosine 0.8490; dark arm SKIPPED (pre-registered A1-only, disclosure rides the report). Poison: ×91 in one 80-second burst at run start + ×72 mid-arc (sibling compiles) — adjudicated KEEP (the eval is CPU-deterministic f64 + digest-pinned per stage; no timing bars; the earlier arcs' precedent).

## Per-relation donor recall (the pre-registered before/after, 12/relation sample)

| rel | T0 | F2 | HYB | posture |
|---|---|---|---|---|
| an | 0 | 0 | 6 | F1+F2 |
| c | 8 | 11 | 11 | F2 |
| cc | 1 | 1 | 1 | F2 |
| co | 0 | 0 | 8 | F1+F2 |
| cs | 0 | 0 | 8 | F1+F2 |
| ct | 0 | 0 | 7 | F1+F2 |
| cu | 0 | 1 | 1 | F2 |
| cw | 0 | 3 | 3 | F2 |
| fc | 1 | 2 | 2 | F2 |
| iv | 0 | 3 | 3 | F2 |
| lc | 7 | 3 | 3 | F2 (T0 was better; EOS suppression's per-relation cost, headroom-priced, deferred) |
| lg | 0 | 0 | 9 | F1+F2 |
| pm | 0 | 0 | 10 | F1+F2 |
| pp | 0 | 2 | 2 | F2 |
| sa | 0 | 0 | 9 | F1+F2 |
| sc | 5 | 5 | 5 | F2 |
| **total** | **22** | **31** | **88** | |

## What the verdict means (and what it does not)

- **A2 (same-arch cross-generation: Bonsai-2 recipient × Bonsai-2.5 donor) — the Procrustes key map TRANSFERS factual recall at 90.5% where the identity control reads 34.3%.** The rotation carries the recall-bearing state across training generations. The paper's central claim REPLICATES on this stack at validated scale, under the pre-registered arithmetic, with the machinery ceiling at 0.8857 (transfer ≈ ceiling — the map is not the binding constraint).
- **A1 (cross-arch llama × Bonsai-2.5) remains unevaluated** — the `join_paired` equal-band precondition + the (ℓA, ℓB)-combo design conflict is fixed-shaped but unfixed in code (the band-cart lane, pre-registered in i1254). The cross-arch claim is NOT adjudicated by this record.
- The donor-protocol findings (the generation-protocol collapse class, EOS/echo/anchor) are the record's second result: a chat/agentic-retrained ternary fails raw-completion factual recall NOT from knowledge absence — the fix family (F2/F1) is general to any capture-of-recall protocol on such models.
- sa's verdict premise (matcher-only) falsified; sa recovered 0→9 via the generation-side anchor alone.

## Provenance

Box: 4090 (shikuwa), AC power; the eval stages are CPU-deterministic f64 (digest-pinned per stage; the stage digests ride the log of record `E:/tmp/i1254_eval_run4.log` + the final job log). POISON ×91+×72 (sibling compile bursts) adjudicated KEEP per the deterministic-outcome precedent. Artifacts: state `E:/tmp/i1254_state_v2` (donor hybrid 1387 + the copied unchanged recipient); report `E:/tmp/i1254_out_v2/report.json`; the diagnostic dumps `E:/tmp/i1254_diag_cont{,_f2,_f12,_hyb}.jsonl`; branch `i1254-diag` @ `a1f145a` (the capture arms + the three eval fixes); the driver `scripts/i1259_recapture.ps1` + `scripts/i1259_eval_rerun.ps1`.
Sessions: zed-16f9afad@4090 (the arc) + the sibling lanes credited in-issue (the re-score cdf555b/9e513fb, the watch 1284, the compile-gate handoff).
