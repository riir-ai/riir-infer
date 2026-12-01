# Bench 1284 — i1259 donor re-capture at the HYBRID posture (v2), interim watch record

**Status:** INTERIM (capture in flight) — this record is written by the *watching* lane
(zed continuation@4090) while the holder's exclusive job `40a71388` runs the R1
donor re-capture; the holder folds the FINAL numbers into this file (or a
successor bench doc) at the R2 eval landing. Box state: see PROVENANCE below.

## Posture (the pre-registration verbatim, `.issues/1259` R1 row)

- Donor: `E:/git/riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf`
  (blake3 `fae96327c296d5fa…`), greedy, ctx 512.
- Protocol: **HYBRID** = `--few-shot 5 --few-shot-rels co,an,cs,ct,lg,pm,sa
  --eos-suppress-window 6` (the 2026-12-01 pre-registration, commit `6c91353`
  line; driver `scripts/i1259_recapture.ps1`).
- State dir: `E:/tmp/i1254_state_v2` (fresh donor store; the A2 recipient store
  copied in UNCHANGED — the llama leg's protocol never changed).
- Full corpus 1387 facts (no `--per-rel-limit` — the production posture).

## Diagnostic substrate (the projections this cell adjudicates)

From the 192-fact diagnostic dumps (`E:/tmp/i1254_diag_cont{,_f2,_hyb}.jsonl`,
Benches 1259-family, recorded in `.issues/1259`):

| posture | donor recall (diag 192) | S-split rate (diag 41) | projected S-recalled (full 289) | projected pool (×0.90 recipient) |
|---|---|---|---|---|
| T0 (bare) | 22 = 11.5% | 12.2% | ~35 | ~32 |
| F2 (EOS-suppress 6) | 31 = 16.1% | 22.0% | ~63 | ~57 |
| **HYB (F1-echo + F2)** | **88 = 45.8%** | **46.3%** | **~134** | **~121** |
| UNION (best-of-three) | 92 = 47.9% | 48.8% | ~141 | ~127 |

Floor: `MIN_TEST_PAIRS = 60` (src `i1254_eval.rs` — never retuned). The HYB
projection clears it ~2×; the union adds only +4 rows (3 lc, 1 sc) — HYB is
the single posture of record, no ensemble fork.

## Interim watch (this lane, passive, 2026-12-01T09:5xZ)

- 1153/1387 rows at 09:5xZ, interim recall 483 = **41.9%**, rate live
  (~1 row / 30 s; ETA full corpus ~2.5 h from the watch).
- Per-relation interim pattern matches the HYB projection: co 62/87 (71%),
  ct 108/153 (71%), sa 39/50 (78%), lg 56/97 (58%), c 81/188 (43%);
  still-weak: fc 5/83, iv 3/39, cw 8/83, cu 11/127, pp 4/61 (the F2-only
  relations at their measured rates).
- The `c` relation's full-corpus interim rate (43%) sits well above the diag
  12-row sample's 11/12 would suggest linearly scaled — consistent with the
  diag sample's small-n noise band, not a protocol deviation (no flag drift:
  the driver's argv is the pre-registration verbatim).

## The sa leakage audit (the advisory the eval MUST carry — `.issues/1259`, landed `d09c962`)

The HYB diagnostic's sa stored-TRUE rows carry the FEW-SHOT EXEMPLAR's
abbreviation in the head (Alabama → `' AL\n\nThe postal abbreviation…'` — the
echoed exemplar block, not the probe answer; Arizona → NE, Colorado → NM,
Georgia → OH are wrong-but-format-valid). Any head-window or answer-early
exemption matcher would promote this class to recall. **The R2 eval matches
the FULL continuation under the corpus `answer_matches` verbatim (the G1
arithmetic untouched) and the cell record carries a per-relation head-vs-full
table** so the leakage class stays visible. The +6/+4 exemption arithmetic is
pool-neutral (none of the six are S-split) and is NOT part of the gate.

## PROVENANCE

Watch-only lane on `shikuwa` (4090, Windows): AC power; the EXCLUSIVE managed
job `40a71388` (the holder's re-capture) owns the box — the watcher ran zero
compute on the box (file reads + python JSON re-scores only). The capture
itself is the holder's run; its own PROVENANCE line rides the final record.

## Fold duty

The holder (zed-16f9afad@4090, lease exp 2026-12-01T12:00Z per `.issues/1259`
— renewed on its own push) folds the final donor recall, the R2 eval verdict
(both arms, G1 arithmetic verbatim), and the per-relation before/after table
into this record or its successor, then closes the `.issues/1259` open rows.
