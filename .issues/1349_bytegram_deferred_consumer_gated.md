# Issue 1349 — Bytegram: a byte-suffix correction table beside the byte-patch classifier (deferred, consumer-gated)
**Status:** OPEN — **the consumer gate FIRED (verified 2026-12-31T00:2xZ, zed-ff5f5f4f@amo): (1) riir-ai Issue 1330 T1 LANDED** — `4475f911e` (the miss-corpus generator example) + hoisted into `quest_combat::vibe_miss_corpus` (`0f7b05d35`, 2026-12-14; the corpus blake3 reproduces the 755fa147 pin byte-exactly; the three families typo/thai/paraphrase are exactly the fitting input §angle names) **; (2) sprint!528 CLOSED** — seal-sprints `e7b82b7d` (landed seal-remake 85c68080, Bench 096 leg F PASS; riir-ai 79d8d698d + 25d7a44f6, Bench 1325; issue file removed, BATCH B29 row closed — the game-viewer gameplay seat verdict). The DEFERRED posture below is history; build unblocked. Origin: delegated verdict `cf5d346d-3841-481b-9a5f-3221e41c9a3c` (2026-12-19) on the owner's post-Bench-1347 float ("novel the pack-once win to Engramer too"). Filing lane: zed@m3 research session.
**Lease closed:** zed-31a5fb41@amo, 1798868498, was expires 2027-01-04T05:41:38+00:00 — folded same session after the state re-read: the machinery half is COMPLETE (T1–T4 landed), the promotion verdict is HOLD with a measured negative, the bench-1339 corrections the verdict ordered are ALREADY APPLIED (verified: the Wilson 4n² fix, the "pure upside" retraction, the leakage note — all in riir-ai bench 1339 marked CORRECTED 2027-01-01; the stale title line fixed 2027-01-02). Nothing agent-actionable remains: the re-open lever is TRAINING-side (a generalization-capable host over a widened template set — riir-train/GPU lane; the eval-side retune class is closed; the pre-registered re-open conditions wait on that host). The issue stays a findable parked record, unclaimed.

## The angle

Bench 1347 (`.benchmarks/1347_rgb_pack.md`) won by amortizing frozen-artifact-derived preparation
across calls (prepared scorer: 48/48 pairs, −16–19% at 32 rows, opt-in `projection_probe`).
Engramer (katgpt-rs Research 716) already embodies that law in its own design — fit once, lookup
many; the table IS the prepared pack — so the direct transfer dissolves at the table level (scope
fence below). What survives is the shape one lane over: the chained head's row operator
(`riir-infer-bytepatch` `chained_head`, dense A=256 row-gather-add into logits) and a
byte-suffix-counted correction table over the same byte vocabulary are the same operator in the
same crate.

The bytegram: rows keyed by raw-byte suffix of the input line; **columns sized to the
classifier's OUTPUT class count** (not the 256 input alphabet — 256 is the row alphabet, the
input side); entries counted from the vibe miss corpus (riir-ai `vibe_miss_corpus.rs` families:
typo / thai / paraphrase); fit out-of-tree by the engramer-rs mass-balance method and shipped
corrections-as-data (the riir-reflex issue-146 acquisition posture — no new dependency, BOUNDARY
untouched).

## The two seats (competing arms — NEITHER pre-picked; the loser demotes)

- **(a) Primary — the true-to-Engramer seat:** a correction added to the TRAINED classifier's
  logits. Decline-on-miss leaves the logits untouched (byte-identical). Value bar: recovers a
  measured share of classifier-abstained misses, paired on the frozen split.
- **(b) Falsifier — a standalone counted rung** ahead of the classifier (grammar → bytegram →
  classifier → escalation → abstain; the modelless-first rung). At this seat there are no host
  scores to correct — it is a counted n-gram classifier, NOT an Engramer. Value bar: lifts
  unarmed coverage while skipping the classifier's cost. If (b) wins on value it is a prior, not
  an engram — naming and records follow the winner.

## Gates (pre-registered sketch; `--release` at G2; quote bench_preflight PROVENANCE)

- [ ] G1 correctness: decline-identity (a miss leaves the host logits bit-identical),
      determinism ×2; confidence for answering/declining is a SIGMOID on the correction margin —
      never softmax
- [ ] G2 latency: lookup + gather-add µs-class inside the tier's pick budget (1 ms posture)
- [ ] G3 byte-identity: unarmed boots identical AND a decline under an ARMED table identical —
      both postures checked
- [ ] G4 alloc-free hot path
- [ ] Leakage fence: the frozen evaluation split shares NO rows with the miss-corpus epoch the
      table was fitted on
- [ ] Mandatory control: a table with the suffix keys SHUFFLED — a gain must not come from priors
      alone
- [ ] Value bar per seat: (a) recovered-abstain share; (b) unarmed-coverage lift at a
      skipped-cost margin — paired LB95, one frozen read

## Scope fences (asked and closed by the delegated verdict — do not re-derive)

- **Pack-once transfer to engramer-rs itself: DISSOLVED.** Bench 1347's law targets per-call
  re-derivation of a frozen-derived form; Engramer's fit-once/lookup-many design already IS the
  prepared pack (the port also already minimized per-call lookup waste, 5→2 allocs).
- **Shared gather-add kernel across engramer-rs / katgpt-core: NEGATIVE VALUE.** ~20 lines,
  mismatched shapes at token space (dense A=256 vs sparse k-of-~248k), and a katgpt-core dep
  inside a zero-dep external MIT leaf. Transcription with provenance is the house pattern if a
  second instance ever demands it — in-crate, `chained_head` already hosts the dense-row form.

## Consumer trigger (the gate)

Build starts only after BOTH: (1) riir-ai Issue 1330 T1 (the miss-collector, filed-not-built)
lands — real HUD misses flowing into the corpus, without which the table has no data; (2)
sprint!528's verdict closes the game viewer gameplay seat. Until then this issue is a findable
record only — no code, no dep, no claim.

**Route:** riir-infer-bytepatch lane (`chained_head.rs` is the in-crate operator host); related
suffix-table consumers: riir-infer issue 1348 (league census) and riir-reflex issue 146
(classification arm). Filed unowned — the claiming lane appends its `**Claimed:**` lease on its
own line.

## Landing record

- **T1 runtime LANDED 2026-12-31 (`efd3c63b`, zed-ff5f5f4f@amo):** `riir-infer-bytepatch::bytegram` behind opt-in `bytegram` — `BytegramTable` (suffix-keyed rows, orders 1..=15, output-class-space entries validated at load AND apply; canonical `BYTGRAM1` artifact with the artifact.rs intake order; torn tails refuse) · `apply()` seat-(a) seam (decline-on-miss bit-identical, sigmoid-on-margin confidence, G4 alloc-free) · `lookup_row()` seat-(b) read · `BytegramBuilder` (the fit driver's insert path; duplicate keys refuse). Gates green hermetically: G1 decline-identity/determinism ×2, G3 both postures byte-identity, shuffled-control fixture, typed refusal battery (verification-order lesson recorded in-test), G4 own-binary (the counting allocator is process-global — parallel libtest threads contaminated the window in the shared battery, measured +1). Default posture compiles the module out.
- **T2 fit driver LANDED 2026-12-31 (`aca43248`, zed-ff5f5f4f@amo):** `examples/bytegram_fit` (behind `bytegram`, OFFLINE by construction) — the 1330 T1 writer's dump is the intake (corpus blake3 755fa147 reproduced byte-exactly on this run); the leakage fence cuts BOTH ways (fit reads the 2700 train rows only, `--verify` reads the 300 test rows only; split = the corpus's own `row_index % 10 == 7` rule); per (order 1..=7, utterance suffix) contexts the gold-class counts fit through the uniform-reference mass-balance solve **transcribed from engramer-rs `uniform_into` (MIT, provenance in the header — scope-fence E2 closed the shared-kernel option NEGATIVE VALUE)**; min-count 2 floors singleton contexts (the engramer law); class space = the classifier's 5 output classes (CLASS_MAP), 0-based (corpus byte − 1). The reference-backed residual arm is deliberately NOT transcribed yet (host scores unavailable out-of-tree; disclosed in the header). **Smoke of record (held-out 300, no host in the loop): 300/300 applied (0 declined), top-class == gold 272/300 = 90.7%, gold carries mass 297/300; determinism ×2 byte-identical artifacts** (l1 0.10, min_count 2, 559 contexts / 610 entries / 13.8 KB, artifact blake3 `7a020849…`). **NEXT: the value cell** — both seats (a correct-host-logits / b standalone rung) with the host byte-patch classifier in the loop, paired LB95, ONE frozen read, the shuffled-suffix mandatory control, the leakage fence asserted in-cell; the disclosure set (greedy posture, host checkpoint pin, truncation counts) per the plan's cell law.
- **T3 value cell LANDED 2026-12-31 (riir-ai `3e5c79380` carried to riir-games L2 `3c9a3cd`; record = riir-ai `.benchmarks/1339_i1349_bytegram_value_cell.md`, pushed `26f8bcadf`):** the ONE FROZEN READ over the 300 held-out rows with the REAL host — `weights-Cell1-7.pomni` blake3 `412886a9…` (the bench-1318 mint, trained on the SAME miss-corpus train split `755fa147`; the wake-era premise naming the i1336 Cell2 checkpoint was WRONG — its host arm read 0/300 on these rows and the failure surfaced the correct checkpoint, recorded in the bench). **Host 294/300 = 98.00% (reproduces the published bench-1318 record exactly — the harness validated); seat (a) corrected 298/300 = 99.33% — +4 rows, ALL recovered abstains (right 4 / wrong 1), ZERO flips on host-served rows; seat (b) standalone 272/300 = 90.67%** (the unarmed rung — below host by design). Mandatory shuffled-suffix control: seat-b collapses to **14.33%** (the signal IS the fitted keys), corrected-control **97.67%** (−1 vs host — the shuffled prior costs, never pays). Disclosed thin: decided n = 5, Wilson95 LB 0.145; the robust columns are +1.33 pp overall with the control's −1 pp contrast and zero served-row damage. The harness seam: `VibeFallback::pick_corrected` (the seat-(a) production path — pick() byte-identical, `vibe_fallback_cell1` 9/9 GREEN at release over the refactor); consumer feature `bytegram_cell`; fit driver gained `--shuffle-key-seed` (riir-infer `804e7034` — the identity-permutation trap measured and recorded in-line). **Seat verdict per the issue's law: (a) wins; (b) stands as the counted unarmed rung. Promotion is NOT claimed here** — the wiring act is owner-visible per the gating law and rides the consumer's lane; this issue's machinery half is COMPLETE (runtime + fit + control + cell + record), the promotion act is the only remaining work and is NOT this issue's to start.
- **T4 re-open read LANDED 2027-01-01 (riir-games `1c0ea47`+`a171ba3`, record = riir-ai `.benchmarks/1343_i1349_reopen_read_unseen_collapse.md`, pushed `34543db70`): the verdict 860bc4cd's five conditions executed and the bar is NOT MET.** On unseen utterances (fresh generation `--rows 6000`, deduped; 22 read rows) BOTH ARMS COLLAPSE — host 0/20 correct (20 wrong serves), corrected 0/20, seat-b 0/22: the pinned 98%/99.33% were seen-data recall (the corpus carries only 665 distinct utterances across 3000 rows; the 150k-param model at 1000 steps memorized). Non-command false serves: host 19 / corrected 24 / corrected-control 23 — the mode-gate-bypass risk is now MEASURED and real (the correction degrades refusal). Floor 0.5 in both arms; G1 armed; the promotion bar adjudicated inline: NOT MET (LB 0.0000). **The lane's machinery is complete and the promotion is HOLD with a measured negative** — the only re-open lever is a TRAINING-side one (a generalization-capable host over a widened template set; the eval-side retune class is closed).

## Verdict (delegated, recorded)

Session `cf5d346d-3841-481b-9a5f-3221e41c9a3c`, round 1 **AGREE** with three text changes, all
incorporated: (1) the two seats named as competing arms, neither pre-picked — the original
single-seat cascade contradicted Engramer's correct-a-host design (a pre-classifier rung is a
counted n-gram classifier, not an engram); (2) correction width = the classifier's OUTPUT class
count, never the 256 input alphabet; (3) leakage fence + shuffled-suffix control +
sigmoid-margin confidence + armed-decline byte-identity added to the gates. E1 (pack-once
transfer) dissolution and E2 (shared kernel) negative-value recorded as scope fences. katgpt-rs
untouched — Research 716's verdict (no new KatGPT default, dependency or feature) stands.

## Consumer promotion verdict (2027-01-01 ~21:3xZ): **HOLD — do not wire** (recorded Claude verdict session `860bc4cd-adaf-4896-97b0-011e25d187c1`, routed via riir-games' consumer lane `zed-0d40df2f@amo` per the gating law; the verdict adjudicated the consumer wiring act this issue named as its remaining work)

The verdict went deeper than thin-support and **overturned the read's premise**: (1) **the leakage fence FAILS on the pinned corpus** — 264 of the 300 "held-out" rows are byte-identical to training rows (the `row_index % 10 == 7` split does not separate repeated utterances; only 170 distinct among the 300, 36 rows absent from training) — so host 98.00% AND corrected 99.33% are both mostly SEEN data, and the +4 "recovered abstains" were measured against a host that had seen the same rows; (2) **the corrected seat made a WRONG serve (1 of 5 decided) where the host made none** — the tier's G1 bar is zero wrong-verb picks, and the harness ignored the shipped confidence floor, so whether that wrong pick would EXECUTE is unknown; (3) **the 9/9 gate battery does not exercise the correction** — `vibe_fallback_cell1` calls `pick()` = `pick_corrected(line, None)`, validating the refactor, never the corrected path; (4) **the unmeasured risk is the real one**: the mode gate exists to REFUSE non-command text, and all 300 rows are commands — there is no reading on how often chat would now become an order under the correction. Plus bench-1339 corrections owed (same lane): the Wilson LB formula bug (`paired()` divides the last term by 4n instead of 4n² — the true bound for 4/5 is ≈0.376, not 0.145; still < 0.5, the direction stands), drop the "pure upside" phrasing (the shuffled control produced wrong serves — a correction CAN cause them), fix the stale harness header. **Re-open conditions, pre-registered here before the next read:** evaluate on utterances in NEITHER the bytegram's NOR the host's training data (generate a new set — only 36 current rows qualify); add a non-command line set and count false serves in BOTH arms; apply the confidence floor in both arms; run G1 with the correction armed (`Some`); pre-write the promotion bar before that read (zero new wrong serves on both sets + recovered-abstain lower bound above 0.5). The opt-in `bytegram_cell` feature standing for measurement only is fine as-is. Verdict copies: the consumer lane's issue record (riir-games) + the mail thread (zed-0d40df2f@amo ⇄ codex-9aff69482def@m3).
