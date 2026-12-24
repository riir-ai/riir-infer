# Bench 1362 — Issue 1339 T3: the 5-arm selector adjudication — the pre-registered falsifier FIRED, the extraction is refuted for this lane

**Issue:** [1339](../.issues/1339_scol_modelless_consolidation_poc.md) (SCoL modelless consolidation PoC, Research 060) · **Date:** 2026-12-24 · **Session:** zed-5a8eb834@m3 (epoch 1797948071, lease exp 2026-12-24T14:01Z) · **Runner:** `scripts/i1339_t3_arms.sh` @ `697e1082` + mechanics `f12ef0a9` · **Verdict: NEGATIVE — every T3.2 bar fails; the falsifier's demote branch executes.**

## Posture

m3 overnight batch (waves of 2, PAR=2), OUT `/Users/kat/i1339-t3` (durable), isolated CARGO_TARGET_DIR, release build. Corpus: `examples/i1339_t3_facts.json` — the Vess Archive 5-fact battle doc (5 gates × fabricated single-word keys, ONE shared ask frame so the writes compete for the same band; 2 train + 2 heldout + 2 heldout-para + 2 contrast asks per fact, 5 general controls, 3 lookalikes). Preflight gate PASS: all heldout/heldpara probes baseline=miss (battles exist; `battle margin max=10.041 nats` identical across every arm — the deterministic-corpus check held end to end). All 6 runs carry `# ==== RESULT: PASS` (the cell's own D + F identity gates green).

## The arms and the pinned metric

Arms (k=4 everywhere): authored = the cell's flag-off mid-model window [10,11,12,13] (plan-637 incumbent) · lastk = [20,21,22,23] · randomk = [0,8,18,21] (SplitMix64 seed 1339, 4-of-24 distinct, pre-registered) · fisher = `--select-sites 4 --select-arm fisher` (PRIMARY) · wanda = `--select-sites 4 --select-arm wanda`. Acquisition metric PINNED pre-run (runner header): per-fact mean of the phase-C armed-vs-baseline Δlogprob over the fact's heldout probes; arm acquisition = mean over the 5 facts. Retention = the phase-D2 ledger's fractional value.

## The numbers (adjudication_raw.txt regenerated manually — the runner died post-waves on a parse error, see the runner-bug note)

| arm | acquisition (nats/probe) | frac retention | recall gained |
|---|---|---|---|
| authored | −74.646 | 0.0189 | 0 |
| lastk | −107.589 | 0.0016 | 0 |
| randomk | −75.283 | **−0.0065** | 0 |
| fisher | −108.349 | **−0.0233** | 0 |
| wanda | −101.188 | 0.0047 | 0 |

## The T3.2 bars — ALL FAIL

- **NI vs authored** (acq ≥ authored − 0.05 AND frac ≥ authored − 0.01): every arm FAILS acquisition by ~−33 to −34 nats (lastk, fisher, wanda) and randomk by −0.64; retention: lastk/wanda/fisher all below the −0.01 band (fisher and randomk NEGATIVE — material lost). **No arm passes.**
- **STRICT** (fisher beats lastk by ≥ 0.10 with paired t(4) CI excluding zero): gap = **−0.76** — the primary arm is WORSE than the fixed-late baseline. FAIL.
- **CTRL** (randomk loses to both): passes mechanically (−75.3 > −107.6 and > −108.3 on a less-negative-is-better reading) — but the meaning INVERTS: on this corpus "losing" means "least damaged". Recorded, never spun as a control PASS in the adoption sense.
- **Determinism: PASS** — timing-stripped + path-normalized stdout byte-identical between the fisher twins AND envelope digests equal (`e1e22711…` both). The runner's strip regex missed two timing spellings (`| 7289.6s` and `(554.5s incl. re-load)`) and treated the out-dir path difference as a diff — the manual diff adjudicates identical; the runner bug is recorded below.

## The finding — why every arm fails together

The phase-B solve read **fit=0.000 on EVERY fact in EVERY arm** (miss=false, dropped_energy ~1.8e-13, gain=0.50, rank=16 — mechanically converged, zero fit achieved; Phase-2's single-fact cell read fit=0.500). The installed pairs still FIRE on the probe family — the armed generations flood with the injected key tokens ("Zar Zar Zar Zar…", "Kel Kel Kel…") and the held-out probes' answer logprob collapses by 57–139 nats against baseline (recall gained = 0 in all arms, armed=miss everywhere). The fractional retention ledger flags the same collapse from its own side: negative fractions = material lost (fisher −0.0233, randomk −0.0065).

Reading, honest and whole: on a 5-fact same-frame battle corpus, the closed-form write at rank 16 carries NO arm — including its own authored incumbent. The write lane's precision envelope does not cover five competing facts in one 4-layer band: the pairs install, the emission floods, the band degrades. The selector question ("can a training-free importance rank pick better sites than authored?") is UNREACHABLE on this corpus — the site choice is not the binding constraint; the write capacity is. **The pre-registered falsifier fires**: "If NO training-free arm reaches the authored arm's acquisition within δ (T3.2), the extraction is refuted for this lane: record the negative in the research note §5, demote the selector module to report-only, and do NOT loosen authored sites."

## Disposition (the falsifier's branch, executed)

1. **The extraction is refuted for this lane** — the negative recorded here + the research-note §5 line (060's §5 carries it).
2. **`consolidation_sites.rs` demoted to REPORT-ONLY** (same commit): the module doc carries the verdict header; the selector arms stay compiled (the measurement instrument is the point — re-run costs ~11 h/arm and the corpus recipe is committed) and remain flag-off byte-identical; no promotion path is claimed; the demotion is the refusal of any future default/production routing, not a code removal.
3. **Authored sites NOT loosened** (the falsifier's own clause) — the incumbent window stays exactly as it was.
4. **Phase 2's retention ledger is NOT demoted by this record** — it did its job: it measured the collapse and flagged material loss with negative fractions, exactly what it was built for. The **fractional-normalization measurement-law note (research note P2) is FILED** — the ledger earned it: the negative-fraction regime appeared live and the normalization's sign convention carried the finding.
5. **Re-open bar (unchanged from the issue's falsifier text): a NEW signal family (e.g., interventional dose-proxy at layer granularity with measured separation), never a threshold retune.** Additional re-open premise surfaced by this cell, recorded honestly: any re-run must FIRST establish a corpus inside the write lane's precision envelope (a fact count/frame-overlap the authored arm itself can carry — fit > 0 is the premise gate); the T3 bars are untestable below that premise.

## Runner-bug note (mechanics, not the cell)

The runner's post-wave adjudication block crashed on the parse (a python error after wave 3 — the runner process died with no adjudication file and no error surfaced to runner.log under `set -e`). The manual adjudication reproduces the same computation verbatim; the numbers above come from the six arm logs directly. The strip-regex gap (two timing spellings) is part of the same mechanics pass.

## Lease record

**Lease closed:** zed-5a8eb834@m3, 1797948071, was expires 2026-12-24T14:01:11Z — Phase 3 terminal (T3.1 runner + T3.2 bars + T3.4 verdict landed in the close commit); the issue file is removed per the noise rule in the same commit; `git log --follow -- .issues/1339_scol_modelless_consolidation_poc.md` recovers the full lane record.
