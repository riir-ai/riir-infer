# Issue 1348 — Corpus-fit suffix-table census for the league specdec lane (Research 716 F1)

**Status:** CLOSED NEGATIVE 2026-12-20 — T2 early exit fired (census K=2 α 0.0050 vs breakeven 0.58; [Bench 1353](.benchmarks/1353_i1348_corpus_suffix_table_census_negative.md)); T3 unreachable-by-premise; file removed at the close (HISTORY.md carries the receipt)

Delegated verdict (Claude, 2026-12-19, session `b7d529c5-1b96-48a2-9efe-b208eb68e809`, 2 rounds):
round 1 REVISE addressed in full, round 2 AGREE. Origin: katgpt-rs
`.research/716_Engramer_Sparse_Residual_Memory.md` (Engramer — backprop-free sparse residual
memory for frozen LMs; the note leaves the speed-side lookup question open).

## Premise

Research 716's port fits sparse next-token score corrections per suffix from corpus counts
(mass-balance fit, decline-is-default, empty-row suppression). The note's native-generation cell
measured apply-always logits biasing at NO acceleration (44.33 / 44.59 / 44.34 ms per 12 tokens) —
biasing skips no work, so it prices nothing. The untested speed-side question: does a CORPUS-FIT
table, used as a draft SOURCE under the standing greedy verify, reach break-even acceptance on
league traffic?

**Controlling negative prior — Bench 895 (Issue 1122,
`.benchmarks/895_issue1122_history_drafter_alpha_probe.md`):** the history-fed n-gram drafter on
the same league model read α = 0.063 mean / 0.021 median (16 measurements) against the family's
K=2 breakeven α ≥ 0.58 (`ngram_drafter.rs` module doc); the retry-shaped cross-key upper bound
read 0.000; T1 wiring REFUSED. Even template-shaped arithmetic prompts read an order of magnitude
below breakeven. A static-corpus table is expected to fare no better — the negative is the likely
deliverable (the Issue-665 honest-assessment pattern).

**This issue is a MEASUREMENT, not a primitive.** A greedy draft consumes the top token per row,
so Engramer's mass-balance score shifts and informative-row fall-through reduce to longest-suffix
backoff — what `NgramDrafter` already implements
(`crates/riir-infer-gpu/src/speculative_decode/ngram_drafter.rs`: `fill_lookup_draft` fills 0 on a
miss — declines by default — and never fabricates in the lookup path; `regime_router.rs` routes
between the lookup drafter and DFlash2 today). No mechanism novelty is claimed; the only delta
Bench 895 did not measure is the table's data source (offline corpus fit vs its same-prompt
history table).

## Tasks

- [x] T1 census driver: reuse the Bench 895 driver + pinned splitmix64 seeds (master `0x1122`) on
      amo; add ONE arm — a suffix table fit OFFLINE from a static chat corpus (the T5.4 corpus)
      via the out-of-tree `../engramer-rs` checkout's own CLI/examples (no cargo dep, no BOUNDARY
      row at census time); lookup EXCLUDES the request's own context (no in-context table mixing)
- [x] T2 early exit: corpus-table acceptance vs the family's break-even (α ≥ 0.58 at K=2; per-K
      break-evens per the module doc) on held-out prompts — below breakeven → STOP, close NEGATIVE
      citing Bench 895 + this census; no retune, no re-fit sweep (the class-change law)
- [-] T3 deciding bar (only if T2 clears breakeven): paired three-arm comparison on the SAME
      prompts — corpus-fit table vs in-context lookup (`NgramDrafter::fill_lookup_draft`) vs the
      Bench 895 history arm; the corpus table must beat BOTH to advance
- [x] T4 closure: record the read in `.benchmarks/` (next free number), then remove this issue
      (HISTORY.md carries the receipt) — either verdict

## If it ever advances past T3

A separate follow-on filing (never this issue) would add the corpus table as a THIRD SOURCE inside
the existing `regime_router` lookup path (consulted only when in-context lookup misses), with the
`../engramer-rs` path dep + the riir-infer BOUNDARY.md row landing in that follow-on commit. No new
drafter, no new lane, ever. No Issue-1183 re-open trigger is claimed by this issue (a lookup table
is neither a new draft-head objective nor a new architecture).


## Landing record (2026-12-20, katgpt-rs-73@amo)

- T1 RUN: the census completed after fixing the T1 staged driver's census-loop
  defect (the prompt-tag find read the tuple's problem field; the pre-fix run
  panicked at the lookup `unwrap` — root cause + DIAG provenance in Bench 1353's
  honest note). The deterministic control + all generations were already green
  pre-fix; the defect was lookup-side only.
- T2 VERDICT: NOT CLEARED — K=2 α = 0.0050 (7/1398), K=1 α = 0.0000 (0/706) vs
  the 0.58 breakeven. The negative is the deliverable (the Issue-665 pattern;
  the controlling Bench-895 prior confirmed). T3's three-arm bar never arms;
  T4 recorded Bench 1353; file removed at the close commit.

## Scope honesty

This issue does NOT close Research 716's open experiment (a) — that is a correctness question
(held-out wording families, negative acceptance and flips counted separately, reject if recall
improves by editing more negatives) and stays open in the note's ledger. This census answers a
speed-side question the note did not ask, and says so. katgpt-rs is untouched (Research 716's
verdict: no new KatGPT default, dependency or feature).

**Lease closed:** katgpt-rs-73@amo, 1797704014, was expires 2026-12-20T18:13:34Z — run + closed same session (T1 run hit the census-loop wrong-field find defect, fixed, completed; T2 NOT CLEARED, Bench 1353; lease folded at the close commit).
**Lease closed:** zed-katgpt-rs-74@amo, 1797614281, was expires 2026-12-19T17:18:01Z — lapsed with T1 staged but unrun (worktree `/tmp/i1348-census`: corpus docs.tsv + engramer fit table.bin built 2026-12-19 00:36, census + docs bins uncommitted, engramer-rs `examples/fit_export.rs` untracked); holder absent from rig status, no repo activity since; re-claimed by katgpt-rs-73@amo to run + close.

## soma cross-ref — third drafter source recorded (2026-12-20, distill lane)

(Lease note 2026-12-20: the original claim expired 2026-12-19T17:18:01Z and was RE-CLAIMED by katgpt-rs-73@amo (live lease above, T1 staged) while this distill lane ran — the cross-ref below adds evidence only, no claim taken, and does not collide with the holder's T1 census work.)

The xirtus/soma distill (riir-refine `.distill/001_mining_queue_snapshot.md` 2026-12-20 row; clone pin `18434255129a201df29032ecf5bc6cd6c7f56e92`, Apache-2.0) carries a "zero-VRAM CPU suffix tree" drafter claim (1.78–2.08× bit-exact, their press doc — internal receipt, unverified, receipts outside the pinned tree). Recorded here as a THIRD drafter source beside the corpus table and the history table — evidence for this census, not a new lane:

- Their mechanism is the n-gram family's lookup with a suffix-TREE index instead of the hash table (`NgramDrafter`): a faster index for the same lookup, not a drafter-class change.
- **Falsifier (pre-registered for this census's read):** α on LEAGUE traffic vs the K=2 breakeven α ≥ 0.58 (Bench 895). Optionally add ONE repetitive-traffic slice (agentic/code/retry loops) so a soma-style win scores WORKLOAD-SPECIFIC — never a league default; the drafter class did not change, and Bench 895 already measured even template-shaped prompts an order of magnitude below breakeven.
- No MTP/Issue-1183 re-open trigger is claimed (distill round-1 verdict correction: that trigger names a CLASS change in model-based drafter agreement; a suffix drafter is lookup-class and fires nothing).
- Provenance detail: their integration receipt discloses the newest modules were restored from an untracked dirty worktree — thin git history; any quote re-verified at a fresh T0 re-clone at mine time.

**Route:** amo harness posture (the Bench 895 driver; the league-model decode is a >30m-class cell,
not m3-eligible). Holder zed-katgpt-rs-74@amo (amo lane, 24h lease) — census driver + table fit + record.

**Related:** riir-infer issue 1349 (bytegram — the bytepatch-lane sibling of this census, deferred,
consumer-gated on riir-ai 1330 T1 + sprint!528) · riir-reflex issue 146 (the classification-lane
sibling) — the three suffix-table consumers find each other through these links.

## Verdict (delegated, recorded)

Round 1 REVISE — reasons addressed: duplication (`ngram_drafter.rs` + `regime_router.rs` substrate
found, consumed not duplicated), Bench 895 uncited (now the controlling prior + driver reuse),
drafting-mode novelty withdrawn (top-token consumption reduces the fit to backoff), wrong-question
conceded (speed vs the note's correctness experiment (a) — stated), hit-density floor replaced by
acceptance-vs-break-even, Issue-1183 trigger withdrawn, plan→issue downgrade. Round 2 AGREE
(session `b7d529c5-1b96-48a2-9efe-b208eb68e809`): "Every round-1 reason is addressed, and both
filings can go ahead."
