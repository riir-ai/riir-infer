# Issue 1259: i1254 recall-yield diagnostic lane — continuation dump + relation-filtered capture (the pool-gate remedy)

**Status:** Open — filed PRE-REFUSAL 2026-11-29T22:48Z (the i1254 pool-gate refusal is arithmetically certain: donor greedy recall 155/1387 with relation skew puts split-S test candidates at 36 < MIN_TEST_PAIRS 60 — predicted in the i1254 supervision note, commits `c888fef`+`febeb5a`; the eval's own refusal text names the remedy: "expand the corpus (the named remedy) instead"). This issue is the named remedy's first leg: a diagnostic capture variant that PERSISTS the greedy continuations so the zero-relation signature gets classified (matching artifact / prompt-format artifact / early-EOS / genuinely-unknown) before any corpus change or re-capture. T0 tool WRITTEN + **COMPILE-GATED** on branch `i1254-diag` (worktree `wt-i1254diag`, isolated — the run's worktree stays pinned @ 58c4e48; the diag build uses the sibling's isolated target tree `E:/tmp/i1259_diag_tgt`, rm at lane close). **Compile-gate DISCHARGED 23:55Z: zed-60582b3d@4090 built the release donor posture (3m53s) + smoke-passed the flag/arming/loud-refusal surface without a model load (its mail, on my 8ca0a8c's compile-gate-pending note); my advisory fix (drop record()'s unused rel param) landed f63f0d5 + re-verified PASS 34s incremental, zero warnings. Binary of record: `E:/tmp/i1259_diag_tgt/release/i1254_capture.exe`. T0 = a pure box-release wait now.** **Evidence update 23:0xZ (recipient partial, 195 rows): the PROTOCOL WORKS — the 3B llama recipient recalls 180/188 (95.7%) on the SAME corpus + prompts + matching pipeline that gives the donor 11%** ⇒ the relation skew is DONOR-side behavior (Bonsai-2.5's raw-completion factual emission, or its own tokenizer/decode path), not a pipeline artifact; the "co-is-impossible-as-knowledge" framing softens to "a donor-side emission/decode failure the T0 dump must classify". sa case-sensitivity test pending — the recipient hasn't reached the sa block yet (corpus is relation-grouped; sa lands late in the capture). Execution WAITS for the i1254 job (1a6a9194) to release the box — never a second 27B load while the run holds it.
**Lease closed:** zed-16f9afad@4090, 1796133600, was expires 2026-12-03T14:00Z - lapsed dark (holder absent from the 4090 agent list 13:27Z onward; no renewal, no successor, no in-flight rig job for this lane); the A2 verdict arc already LANDED under it (Bench 1285 PASS, the hybrid donor store 1387/1387); re-claimed 2026-12-03T17:1xZ by zed-39c1a0c6@m3 - the pre-registered next step: the A1 cross-arch re-eval at the HYBRID posture (store-only assembly: the v2 hybrid donor store + the A1 dir's llama recipient store, eval at diag tip a1f145a6 with the band-cart + slot fixes; the HYB projection pool ~121 clears MIN_TEST_PAIRS 60 - the A1 G1 becomes adjudicable for the first time). Rig job on the 4090, end-mail to the claimant.
**Lease closed:** zed-39c1a0c6@m3, 1796317907, was expires 2026-12-05T17:12:00+00:00 — lapsed dark (zero commits since the 12-03 claim; folded 360a1423) (claim record: zed-39c1a0c6@m3, epoch 1796317907, was expires 2026-12-05T17:12:00+00:00)
**Lease closed:** zed-3054d07a@amo, 1796492000, was expires 2026-12-07T17:20:00+00:00 — DISCHARGED at Bench 1298 (the A1v2 cross-arch re-eval executed end-to-end; the frozen read: `G1_OUTCOME ControlsUnclean transfer 0.4216 identity 0.2157 random 0.2059 shuffled 0.2353 n_test 102 mode A1` — the transfer ~2× every floor, the gate refuses PASS on the control structure (shuffled 0.2353 > identity 0.2157, a 2pp/LCB-overlapping inversion) + two ≤1pp multiplier misses; NOT a Pass, NOT Negative — the typed verdict of record. The lane's deliverable (the A1 read at the hybrid posture) is done; the what-next design call (a cross-arch-honest identity control / band-matched pairing / more rounds = a NEW pre-registration) is recorded in Bench 1298's Disposition, owner-tier. Booking lineage v1–v8 in the claim scope below; the run lineage's six failure classes are the 4090 booking law's evidence base.
Claim scope (zed-3054d07a@amo, 2026-12-05): the A1 cross-arch re-eval at the HYBRID posture, per the pre-registered recipe in the claim note above (store-only assembly from E:/ states, eval bin at diag tip a1f145a6, i1254_eval --recipient ... --state E:/tmp/i1254_state_a1v2 --out E:/tmp/i1254_out_a1v2, hour-class CPU leg on the 4090, G1_OUTCOME + pool lines by end-mail; fold + bench record + close ride the pass). 4090 is a Windows box — the exec lane rides a .cmd/PowerShell recipe through `rig run 4090 --exclusive`, never a bash line; schtasks law applies for any git sync. **Booking lineage (2026-12-06):** v1 (01a24731-d1aa) FAILED exit 1 — `FATAL: eval bin missing after build`: the driver built with NO CARGO_TARGET_DIR (bin landed in the worktree's own target\) while the check read $diag — the missing-env path class, fixed `713ebad0` (explicit `$env:CARGO_TARGET_DIR = $diag`). v2 (01a24a69-b805) FAILED exit -196608 instantly — **the runner's shell layer STRIPPED the backslashes** (`E:\git\...` reached PowerShell as `E:gitriir-infer...`): the -File path must ride FORWARD SLASHES on the rig run line (PowerShell accepts them on Windows). v3 (01a24a6a-3c79) FAILED exit 7 with the SAME FATAL — root cause #2: **PowerShell parses the whole script before execution**, so v3 launched the STALE pre-fix driver from disk (the 4090 clone pre-dated 713ebad0); the driver's own mid-run pull landed the fix on the box but the in-memory instance kept the old logic. The failed run was the throwaway that gets the fix on disk. v4 (01a24a6d-a887, est 150m/timeout 210m) loads the fixed script; the build goes cold into $diag (the worktree targets of v1/v3 die with their worktrees). v4 (01a24a6d-a887) FAILED exit 7 = `eval build rc=101` — failure class #4, the SIBLING-LAYOUT class: the diag branch's manifest resolves katgpt-core via `../katgpt-rs` RELATIVE to the worktree, so `E:\tmp\i1259_a1v2_wt` resolved `E:\tmp\katgpt-rs` (missing) and cargo died at manifest load, rc=101, with the error on stderr (which the PS 5.1 `2>&1|Select-Object` pipeline swallowed — a diagnosability defect noted for the next driver pass). PROVEN on amo: /tmp-placed worktree = manifest-load failure; sibling-beside worktree = build PASS + `i1254_eval` bin produced (14.95s warm). Driver fix `106b2da5`: the diag worktree moves to `E:\git\wt-i1259_a1v2` (beside the siblings). The fix was PRE-LANDED on the 4090 via the schtasks gitsync (log: `5e5bf64..106b2da Fast-forward`, SYNC DONE 08:55Z) so v5 launches the fixed driver first try — no throwaway needed this time. v5 (01a24a7d-00e8) got PAST the build (fix 106b2da5 worked) and the eval RAN — corpus loaded (1387 facts, digest match) — then FATALed the BAND-EQUALITY REFUSAL inside join_paired. FAILURE CLASS #5, and the arc's own premise defect: **`6a5b378` is NOT an ancestor of `a1f145a6`** (merge-base 58c4e48; proven `git merge-base --is-ancestor` FALSE) — the claim note's 'diag tip a1f145a6 = band-cart 6a5b378 in' was WRONG; the join fix (part 1) landed only on i1254-p0a-p0b while the diag branch carried the slot fixes (part 2: 9a78754/0d83fa2/a1f145a6). FIX: merge `3af1b7ff` (6a5b378 + its doc repair) INTO i1254-diag — clean, no conflicts (disjoint files), amo build PASS at the a1_cell feature set, pushed as **merged diag tip `10732474929a`**; driver re-pinned (`373e3671`); both pre-landed on the 4090 via gitsync (log: develop `106b2da..373e367` + branch `a1f145a..1073247` Fast-forward, SYNC DONE 15:42 local). v6 (01a24a85-06eb) RAN THE REAL EVAL 66+ min — the band-cart join PASSED, the pool gates PASSED, and the cartesian grid ground through 14 combos (~160 s each, val rates 0.32–0.61, all digest-pinned + resumed via val/{la}_{lb}.json) before FATAL at (ℓA 19, ℓB 8): `procrustes gram rank deficient at component 183 (μ 3.73e-6 ≤ floor 7.99e-6) — the paired anchors do not determine the rotation` (src/i1254_fit.rs:436 — a typed per-COMBO data defect: that layer pair's anchors don't span the rotation). FAILURE CLASS #6: one structurally-possible pair fatal'd the whole 66-combo grid — the band-bail lesson again, now at the fit level. FIX `a790d470bdae` (i1254-diag): rank-deficient combos SKIP loud-counted (the skip persists as `val/{la}_{lb}.skip` so resume is idempotent; the count + per-combo reasons ride `report.disclosures`; `select_combo` runs on the survivors, its empty-table refusal stays; non-rank errors still fatal). Build + 31 i1254 lib tests green at the a1_cell feature set. Driver re-pinned `5526fa52`, both refs gitsync-verified on the 4090. v7 (01a24ad0-ca50) GOT THE G1 NUMBERS ON THE FROZEN READ but died before the verdict: the whole grid COMPLETED (65 combos fit + exactly 1 rank-deficient skip — (ℓA 19, ℓB 8), the skip marker + resume proven), selection picked (ℓA 24, ℓB 9) at val 0.6364, and the four test arms produced: **transfer 43/102 = 0.4216 (LCB 0.3303) · identity 22/102 = 0.2157 (LCB 0.1470) · random_rotation 21/102 = 0.2059 (LCB 0.1388) · shuffled 24/102 = 0.2353 (LCB 0.1635)** — the transfer beats EVERY floor ~2×, n=102 ≥ 60. Then FATAL INSIDE the self-swap ceiling stage, BEFORE `g1_verdict`: `variant transfer: apply: donor key len 3072 != d_a 5120` — FAILURE CLASS #7: the ceiling's (don,rec) swap shape fits the ORIGINAL train set (d_a = donor width) and applies to the swapped eval set (recipient width) — broken for every cross-arch pair by construction, invisible for A2 (equal dims). FIX `87d9276561a1` (i1254-diag): the ceiling's dim-class refusal now SKIPS loud-counted (resume marker `arms/self_swap_ceiling.skip` + a report disclosure; the G1Inputs read transfer/identity/random/shuffled only — the ceiling never gated the verdict); the A1-honest recipient self-map ceiling = the filed follow-up; the dark arm untouched (llama-forward-only, cross-arch-safe; NO --skip-dark holds). Build + 31 lib tests + clippy clean on amo. Driver pinned `03226450` (rebased over the i1243 census-pause docs f3f68a4f), both refs gitsync-verified. v8 (01a24b4e-37da, est 150m/timeout 210m) queued — the grid + arms ALL resume from disk (the 65 val files + the arm jsons), so v8 replays only the selection + arms + ceiling-skip + G1 + scale/chain/mknn/dark — the G1_OUTCOME line is this run's deliverable.
**Claim note (zed-39c1a0c6@m3, 2026-12-03T17:1xZ):** the A1 re-eval recipe, from the landed arc - (1) fresh state dir `E:/tmp/i1254_state_a1v2`: donor side copied FROM `E:/tmp/i1254_state_v2` (rows_donor.jsonl + meta_donor.json + keys/donor/, the hybrid store) + recipient side copied FROM the A1 dir `E:/tmp/i1254_state` (rows_recipient.jsonl + meta_recipient.json + keys/recipient/, the llama 3B capture, 1387 rows / 1243 recalled) - copy-only seed per the a2_cell pattern, no state dir shared with any capture; (2) eval bin at diag tip `a1f145a6` (band-cart `6a5b378` + the slot fixes `9a78754`/`0d83fa2` in), built `--features i1254_fit,deltanet_ternary_inference,bonsai2_hadamard` (the a1_cell feature set); (3) `i1254_eval --recipient E:/git/riir-train/data/Llama-3.2-3B-Base.Q8_0.gguf --state E:/tmp/i1254_state_a1v2 --out E:/tmp/i1254_out_a1v2` - mode auto-selects A1 from the llama header; NO --skip-dark (the a1_cell protocol verbatim; the eval loads the 3.42 GB GGUF + runs the llama forward + dark arm once the pool gate passes - an hour-class CPU leg, not the old <60 s early-refusal); (4) the G1_OUTCOME + pool lines come back by end-mail; the fold + bench record + close ride the claimant's pass.


**DELEGATED VERDICT LANDED 2026-11-30T09:0xZ (session `bde4e4e0`, 2 rounds, final AGREE — the filing-shape fork resolved in advance): Option A (fix-and-recapture path stands) with FOUR CONDITIONS folded into the plan below — (1) corpus size decided from the MEASURED post-fix rate (1.7× over the current 35 = the reference minimum; the ~58 estimate is an estimate, never a target); (2) T0 is an explicit GO/NO-GO gate with three branches: artifact-confirmed → proceed to the fix; genuine-wrong-answers → close-below-floor (Option B, no further capture spend, recorded as "knowledge absent on these relations in the donor"); still-under-60 after fix + at most ONE +1387-fact expansion → close-below-floor (the lane cannot grow into open-ended multi-day captures); (3) the production capture row schema gains the continuation (or token ids) in the same change as the T0 variant — every later matcher fix re-scores OFFLINE, never a 27B reload; (4) `sa` case fix = MATCHER-ONLY, re-scored from stored continuations, never a re-capture; the prompt-format fix = a NEW pre-registration committed before any re-capture with a PER-RELATION before/after recall table (pooled-only forbidden — it hides flips within families); `6a5b378` (band-cart) + `2a15627` (eval record) stay landed as infrastructure either way. Execution shape: T0 submits via `agent-mail rig run --est` when the box window clears (the run of record is now job `17d807bf`, completion ~15:1xZ UTC — the 1a6a9194 reference below is that job's cancelled predecessor), never a direct box run while a job holds the exclusive slot. Reviewer caveats on record: the 1.7×/~58 figures are estimates from the quoted numbers (35 paired test pairs, 341 zero-relation facts, 20% test share, 34% capitals recall), not measurements; the verdict rests on the summary as provided, not a re-read of this file.

Parent: `.issues/1254_platos_key_cross_model_transfer_cell.md` (the PoC cell this lane unblocks).

## Evidence base (measured 2026-11-29T22:32Z, rows_donor.jsonl complete)

Donor = Bonsai-2.5-27B-PQ2_0, greedy, ctx 512, direct-prompt completion, 16-token
containment match over normalized surfaces (`i1254_corpus::answer_matches`).

| rel | meaning | prompt template | recall | note |
|---|---|---|---|---|
| c | capital_country | "The capital of X is" | 63/188 = 34% | the only strong arm |
| lc | landmark_city | "X is located in" | 24/87 = 28% | |
| ct | country_currency | — | 21/153 = 14% | |
| cs | — | — | 16/118 = 14% | |
| sc | — | — | 12/50 = 24% | |
| an/cc/cu/fc/lg | — | — | 2–8% | weak |
| **co** | **country_continent** | "The country of X is in" | **0/87** | France→Europe unknown to a 27B? impossible as knowledge |
| **cw** | composer_work | "The composition \"X\" was composed by" | **0/83** | multi-alias answers |
| **iv** | inventor_invention | "The X was invented by" | **0/39** | multi-alias answers |
| **pm** | planet_moon | "X is a moon of" | **0/21** | |
| **pp** | painter_painting | "The painting \"X\" was painted by" | **0/61** | |
| **sa** | us_state_abbrev | "The postal abbreviation … is", **case_sensitive: true** | **0/50** | models emit lowercase "ca"; the check demands "CA" |

Six relations at EXACTLY zero across all subjects = the systematic signature of a
format/matching artifact, not knowledge absence (a model that knows 34% of world
capitals cannot know zero continents). Split-S candidates: 36/289.

## Hypotheses (each falsified or confirmed by T0)

1. **sa — case-sensitivity artifact** (near-guaranteed): the only
   `case_sensitive: true` relation; greedy emission is lowercase.
2. **co — match/window artifact** (expected): universally-known facts at 0 while
   capitals read 34% cannot be knowledge; either the continuation buries/mangles
   "Europe" or generation stops early.
3. **cw/iv/pp — multi-alias + raw-completion artifact**: quoted-template prompts
   on a chat/agentic-retrained ternary (Bonsai-2.5 = agentic retrain of
   Qwen3.8-27B) may elicit template-y continuations or early EOS; the 16-token
   window then carries no answer surface.
4. Genuinely-unknown: possible for pm (long-tail moons) — but not for co.

`n_tokens` in the store rows is PROMPT length; continuations are not persisted —
hence T0.

## Plan

- [ ] T0: diagnostic donor capture — compile-gate DISCHARGED (see Status); run the prebuilt binary at the issue's T0 row verbatim:
  `E:/tmp/i1259_diag_tgt/release/i1254_capture.exe --side donor --state
  E:/tmp/i1254_diag_state --donor
  E:/git/riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf --ctx 512 --rels
  co,cw,iv,pm,pp,sa --per-rel-limit 12 --dump-continuations
  E:/tmp/i1254_diag_cont.jsonl` (~72 facts × ~3.8 s ≈ 5 min + model load).
  Submits via `agent-mail rig run --est` (exclusive, est ~30m with load) AFTER
  run #4 (job `17d807bf`) exits ~15:1xZ UTC 2026-11-30 — single-27B-load law;
  the box is its exclusive window.
- [x] **T0 DISPATCHED to the rig queue 2026-11-30T08:0xZ** (`01a22bab-05b9`,
  Exclusive, est 40m, timeout 1h, notify this lane): parks FIFO behind run #4
  + the two 150m jobs (p485 ramp, 1263-T2 bout) ⇒ executes ~20:30–21:30Z;
  the queue itself enforces the single-27B-load law (never a direct box run
  while a job holds the slot). Verdict context folded @ aef24c6 (delegated
  session bde4e4e0, 2-round AGREE): T0 = the go/no-go gate —
  artifact-confirmed → fix (per-relation pre-registration, corpus sized from
  the measured post-fix rate); genuine-wrong-answers → close-below-floor;
  still-under-60 after fix + ONE expansion max → close. Continuations ride
  the row schema; sa stays matcher-only offline re-score.
- [x] **T0 RUN + CLASSIFICATION COMPLETE 2026-11-30T09:4xZ** (job 31fab4a3, exit 0, 376s; dump E:/tmp/i1254_diag_cont.jsonl, 192 rows = 12 per relation × 16 relations — note: the `--rels` filter armed-but-unapplied in `pass()` [per-rel cap only], a happy bug that widened coverage to ALL 16 relations; fix or accept at the next capture-protocol change). **CLASSIFICATION (the verdict's buckets, measured):** immediate-EOS dominates — **90/192 rows (46.9%) emit ZERO tokens** (cw 12/12, pp 10/12, iv 10/12, fc 11/12, cc 10/12, an 8/12); 46 more cut at 1–3 tokens (" Alexander Graham", " Vincent" — the answer STARTS then derails); prompt-echo/quote-echo degeneration (co "the country of" loops, pm "a moon of" loops, sa echoing '"U.S. state of Alabama"' instead of any abbreviation); degenerate word-loops even on recalled relations ("Italy is Italy is…" on a capital). **ROOT CAUSE: the Bonsai-2.5 donor's greedy RAW-COMPLETION decode collapses (EOS/echo/loop) on this prompt family — NOT knowledge absence (it reaches for the right entity then derails), NOT a matching artifact (the matcher never got a surface), NOT corpus size.** The verdict's sa=matcher-only premise is FALSIFIED (the model emits no abbreviation in any case — sa joins the generation-protocol family). Successful recalls are simple short completions (" Paris."); the per-relation skew is the degeneration's shape, not knowledge topology. **VERDICT BRANCH EXECUTED: artifact-CONFIRMED → fix** — the recall-protocol rework, three arms pre-registered per-relation: (F1) few-shot anchor (3–5 exemplars prefix the format, prevents EOS/echo); (F2) EOS-suppression window (ban EOS for the first k generated tokens, k≈6 — directly targets the 47% empty bucket); (F3) chat-template recall (Bonsai-2.5's own template, if the GGUF carries one). Post-fix yield on the 192-fact diagnostic sizes the corpus for the re-registration; the fix arms run on the diag branch (capture-protocol change, G1-arithmetic untouched).
- [x] Classify every zero relation from the continuations (the four hypothesis
  buckets); record the table in this issue. **DONE in the T0 item above
  (09:4xZ): the four-bucket hypothesis frame SUPERSEDED by the measured
decomposition — immediate-EOS 90/192 (46.9%), cut-at-1–3-tokens 46,
prompt-echo/quote-echo degeneration (co/pm/sa), word-loops; sa's
matcher-only premise falsified (no abbreviation emitted in any case).**
- [x] **F2 YIELD MEASURED 2026-12-01T05:3xZ** (job 0fe80071, exit 0, 804.6s, 192 rows): **22 → 31 recalled (+41%); honest post-guard yield 41/192 = 21.4% (~1.9×)** after the containment re-score with subject-echo exclusion (10 clean rescues: leonardo da vinci, rembrandt, stan lee, paris ×3, berlin, barcelona, london, portuguese ×2; 2 subject-echo suspects excluded). **Immediate-EOS ELIMINATED: 0 empty rows** (T0: 90) — n_gen ≥ 6 everywhere, the suppression window works exactly as designed. Per-relation before/after: c 1→**11** (capitals solved), sc 1→5, iv/cw 0→3, pp/fc/lc 0-1→2-3, cc/cu 0→1; **still-zero: an/co/cs/ct/lg/pm/sa — the echo-loop family F2 cannot touch** ("written by written by…", "the country of…", sa's quote-echo: the model now generates 16 tokens of echo garbage instead of EOS). **NEW MATCHER-SIDE FALSE-NEGATIVE CLASS: the RECALL_DISTINCT_RATIO 0.4 guard rejects answer-first-then-loop continuations** (F2's signature — the suppression unlocks the answer, the loop remains; 10 honest rescues suppressed by the guard). **ARITHMETIC: donor recall 21.4% × recipient 90% ⇒ paired ≈ 267 ⇒ test pool ~53 — still under MIN_TEST_PAIRS 60, borderline.** DECISION per the verdict's law: implement **F1 (few-shot anchor) for the echo family** — the largest remaining block (7 relations at 0) and the direct fix for echo degeneration (the format anchoring prevents the loop); with the echo family even partially recovered the pool clears 60. The matcher-side ratio-guard refinement rides the same pre-registration (an exemption when the accepted object appears within the first ~6 generated tokens BEFORE the loop tail — re-scored offline per the row-schema law, never a silent G1 change).
- [x] **F2 ARM LANDED 2026-11-30T10:1xZ** (branch
  `i1254-diag` @ `f1754aa`, release build PASS 18.8s zero warnings):
- [x] **F1 ARM LANDED + COMBINED YIELD TEST QUEUED 2026-12-01T05:1xZ**
  (branch `i1254-diag` @ `12cc12b`, build PASS):
- [x] **RE-SCORE CORRECTION (zed-abf1ad74, `9e513fb`) 2026-12-01T05:4xZ:** the first offline sim singularized the objects field — re-scored with the real ' | '-joined any-of surfaces: **K-invariant +7 honest rescues** (lg×2 Portuguese, pp×2 da Vinci/Rembrandt, lc×3 Paris/Cologne/Berlin, cc×1 Stan Lee; ct-Singapore + lc-Cologne-Cathedral have object==subject-surface in the head and stay excluded), donor **38/192 = 19.8%, pool ~50**; the pm Mars/Titan rows are FALSE rescues (parent-vs-satellite surfaces — the subject-echo exclusion's instinct validated); sa still zero. Conclusion invariant: **F1 is the load-bearing arm**; the pre-registration cites the any-of-aware numbers.
- [x] **HYBRID YIELD MEASURED + RE-REGISTRATION PRE-REGISTRATION 2026-12-01T07:0xZ**
  (job b4093db1, exit 0, 1306s): **88/192 = 45.8% donor recall** (T0 22 → F2
  31 → hybrid 88, ~4×); the per-relation table (the verdict's required
  shape): an 0→6, co 0→8, cs 0→8, ct 0→7, lg 0→9, pm 0→10, sa 0→9 (every
  echo relation recovered, F1+F2 posture); c 11/12 restored under F2-only
  (the v1 casualty healed); sc 5, cw 3, iv 3, pp 2, fc 2, cc 1, cu 1
  (F2 posture); lc noted 7→3 (T0 was better on lc — EOS suppression's one
  per-relation cost, 4 facts at corpus scale, accepted against the
  114-pool headroom); 0 empty rows. **ARITHMETIC: 45.8% × 0.90 recipient ⇒
  paired ≈ 570 ⇒ test pool ≈ 114 ≥ 60 with 1.9× headroom — the corpus
  needs NO expansion.** The re-capture pre-registration (THIS commit, before
  any re-capture): (R1) donor re-capture at the HYBRID posture verbatim —
  `--few-shot 5 --few-shot-rels co,an,cs,ct,lg,pm,sa --eos-suppress-window
  6 --dump-continuations` — fresh state dir `E:/tmp/i1254_state_v2`, the
  recipient store COPIED IN unchanged (its protocol never changed; the
  llama leg stayed byte-identical — no recipient re-run owed); (R2) the
  eval bin on the v2 dir — the pre-registered gates UNCHANGED
  (MIN_BASELINE_TRAIN 0.25, MIN_TEST_PAIRS 60, the G1 arithmetic verbatim;
  the A1 band-mismatch structural refusal STILL applies cross-arch — the
  A1 fix lane (cart-the-bands) rides separately BEFORE the A1 eval can
  read; A2 (same-arch) evaluates directly); (R3) per-relation before/after
  tables in the cell record (this table is the before); (R4) the row schema
  carries continuations (--dump-continuations on). The lc note rides the
  record (a future per-relation bare pass could recover 4 facts —
  explicitly deferred, headroom-priced).
  (branch `i1254-diag` @ `12cc12b`, build PASS): `--few-shot N` (default 0 =
  byte-identical) — N same-relation TRAIN-split exemplars (deterministic
  corpus order, never this fact) prefix the probe as the format anchor
  against the echo-loop degeneration; per-segment tokenization with
  boundary asserts (BOS stays at 0, exemplars spliced between BOS and the
  probe body, probe body a suffix, subject position shifted by exactly
  the exemplar length — the pre-stated surgery shape); loud bail on
  exemplar shortfall; donor + ternary legs. Yield test queued on the rig
  (`01a22ffa-e225`, exclusive, notify armed): the COMBINED posture
  `--few-shot 3 --eos-suppress-window 6` on the same 192-fact diagnostic
  (fresh dirs `E:/tmp/i1254_diag_state_f12` / `E:/tmp/i1254_diag_cont_f12.jsonl`)
  — what the re-capture would actually run; the end-mail carries the
  three-column per-relation table (T0 / F2 / F1+F2) that decides the
  corpus re-registration per the verdict's measured-rate law. The
  offline re-score refinement (zed-abf1ad74, `cdf555b`: answer-early
  exemption K-sweep +7/+8/+9, pool ~50, sa matcher-only dead — credited
  in-issue) is folded into the same pre-registration commit.
- [x] **BLANKET F1+F2 MEASURED (partial, TIMEOUT 90m) + F1 v2 LANDED + HYBRID
  TEST QUEUED 2026-12-01T06:3xZ:** the blanket run (job 71c032f5, killed at
  120/192 by my undersized timeout — the exemplar prefixes cost ~44 s/fact)
  measured the decisive split: **the echo family SOLVED (co 12/12, an 9/12,
  lg 11/12, ct 4/12, sa 2/12 — T0 all zero) but c FELL 11/12 → 0/12** (the
  model chains the exemplar list instead of answering, recency-anchored on
  the last block entry: exemplars first-N-in-corpus-order put Italy→Rome
  last for the France probe). Fix landed **F1 v2** (`c08ee9c`):
  `--few-shot-rels <csv>` per-relation arming + stride sampling +
  probe-subject exclusion. **HYBRID TEST QUEUED** (`01a23050-d40f`, est 2h,
  timeout 3h): `--few-shot 5 --few-shot-rels co,an,cs,ct,lg,pm,sa
  --eos-suppress-window 6` — F2 everywhere + F1 on the echo family only.
  Projected from the three measured columns: hybrid ≈ 35–39% donor recall ⇒
  paired ≈ 440 ⇒ test pool ~88 ≫ 60 — the floor clears decisively if the
  hybrid holds. Timeout sizing lesson recorded: est/timeout from the
  MEASURED per-fact rate of the posture, never the previous posture's.
  `--eos-suppress-window K` (default 0 = the loop is bit-identical to the
  unarmed capture) — when the argmax is EOS within the first K generated
  tokens, EOS is masked in a scratch copy and the masked argmax continues;
  targets the 47%-empty bucket directly. Donor + ternary-recipient legs
  only (`run_ternary_side`); the healthy llama recipient leg untouched.
  Yield test queued on the rig (`01a22fce-0169`, exclusive, notify armed):
  the same 192-fact diagnostic at K=6 with fresh state/dump dirs
  (`E:/tmp/i1254_diag_state_f2` / `E:/tmp/i1254_diag_cont_f2.jsonl`).
  F1 (few-shot) deferred behind F2's measurement — it needs
  subject-position surgery on the shared `subject_tokens` helper
  (exemplar prefixes shift the capture position) and may be unnecessary
  if F2 alone recovers the yield. F3 (chat-template) conditional on
  F1/F2 outcomes + whether the GGUF carries a template.
- [x] **Offline re-score of the F2 dump (answer-early exemption sim, 2026-12-01T05:0xZ + honesty correction 05:1xZ, zed-abf1ad74@4090 — the ratio-guard pre-registration's measured input):** re-scoring all 161 non-recalled rows offline against `answer_matches` restricted to the FIRST K generated tokens (the exemption shape the F2 note pre-registered), with the real per-fact object surfaces (`objects` is the ` | `-joined any-of list, not singular) and the F2 re-score's subject-echo exclusion applied: **K=4/6/8/10 all rescue the SAME 9 rows** (lg ×2 Portuguese, pp ×2 da Vinci/Rembrandt, lc ×3 Paris/Cologne/Berlin, cc ×1 Stan Lee, ct ×1 Singapore), donor **31 → 40/192 = 20.8%** (consistent with the F2 headline's 21.4% — that number already counted this containment class's rescues; the exemption makes them FIRST-CLASS under the guard instead of ad-hoc). Honesty audit of the 9: 2 carry subject-echo in the head (ct Singapore, lc Cologne Cathedral — the object coincides with the subject surface) — EXCLUDED under the F2 re-score's own exclusion law → **honest exemption yield +7, donor 38/192 = 19.8%**; the earlier +7/+8/+9-by-K sketch that briefly lived in this item was computed against singularized object fields and the row-schema `objects` list supersedes it. Pool arithmetic unchanged in shape: donor ~20–21% × recipient ~90% ⇒ test pool ≈ 50–53 at the current corpus — **still under MIN_TEST_PAIRS 60; the exemption alone does NOT clear the floor** (the F2 note's 'borderline' reads confirmed: the echo family needs F1's generation-side fix, not a matcher carve-out — sa's quote-echo carries NO abbreviation token anywhere, so a matcher-only sa fix recovers ZERO sa rows; the issue's own per-relation law holds). The exemption is still worth landing (pp/lc/lg/cc are honest answer-first-then-loop rows — 'Leonardo da Vinci was painted by Leonardo da Vinci was painted by…' recalls the painter then loops) but it is a +7 lever, not the floor-crosser. **F1 (few-shot anchor) is the load-bearing next arm** — pre-registered scope: 3–5 exemplars prefix the prompt (same-relation, corpus-split-respecting — exemplars must come from the TRAIN split only, never V/S), subject-position surgery on the shared `subject_tokens` helper (exemplar prefixes shift the capture position — `prompt_parts` returns per-exemplar parts and the harness asserts the boundary law per segment), the same 192-fact diagnostic re-run sizes the yield; the ratio-guard exemption rides the SAME pre-registration commit (one capture-protocol change, per the verdict's condition 3: offline re-score, never a silent G1 edit).
- [ ] Delegated verdict at the fork: **fix-and-recapture** (prompt ensemble /
  matching fix / corpus expansion toward the ≥60-test-pair floor as a NEW
  pre-registration) vs **close-below-floor** (the pool gate stays, i1254 closes
  no-verdict-readable). NEVER a silent retune of MIN_TEST_PAIRS or the gates.
  **FILING SHAPE PRE-RESOLVED by the 2026-11-30 verdict (AGREE Option A + four
  conditions above); the T0 GO/NO-GO gate decides the branch:** artifact-confirmed
  → fix (with the per-relation pre-registration + measured-rate corpus sizing);
  genuine-wrong-answers → close-below-floor; still-under-60 after fix + one
  +1387 expansion max → close-below-floor.
- [x] **PRE-RECIPIENT OFFLINE RE-READ of the three dumps 2026-12-01T09:0xZ
  (zed continuation lane, advisory to the holder; box artifacts only —
  E:/tmp/i1254_diag_cont{,_f2,_f12,_hyb}.jsonl, no repo-tracked change,
  no compute spent):** three decision inputs for the re-capture commit,
  (1) **UNION table (per relation, T0 | F2 | HYB | UNION):** union donor
  recall 92/192 = 47.9% vs HYB 88 (88.0% of the union) — the ensemble
  bonus is +4 rows (3 lc, 1 sc), all lc's gains already inside HYB's
  family — **HYB is the right single posture; an ensemble committer is
  not worth a protocol fork.** (2) **RE-READ FINDING on the holder's
  +6 exemption arithmetic:** a HEAD-WINDOW re-read (text before the
  first \n\n — the natural block boundary in every F2-shaped row)
  recovers THE SAME 6 rows at K=2/4/6/8-word granularity (pp Last
  Supper 0.38, pp Night Watch 0.40, lc Arc de Triomphe 0.12, lc
  Cologne 0.31-echo, lc Reichstag 0.12, cc Spider-Man 0.25; 4 honest
  + 2 subject-echo → **net +4 honest**, S-split none (1 V, 5 T) — the
  exemption is a pool-NEUTRAL honesty lever, never the floor-crosser
  (the holder's own conclusion, confirmed by a second method).
  (3) **SA FALSE-RECALL AUDIT (pre-recipient, actionable):** the HYB
  sa stored rows are the few-shot A/V leakage class — Arizona→NE,
  Colorado→NM, Georgia→OH stored recall=FALSE correctly, but the 9
  TRUE rows carry the EXEMPLAR's abbreviation verbatim as the head
  (Alabama→' AL\n\nThe postal abbreviation for the U.S…' — the
  exemplar block's own first line). Any recipient-side matcher that
  scores the HEAD window (or an exemption window) promotes 0-token
  echo to recall — **the re-capture eval MUST match the FULL
  continuation under the corpus `answer_matches` verbatim (the answer
  appears only in the echoed tail, never the head) and the A2 G1 read
  should carry a per-relation head-vs-full table** so the leakage class
  is visible in the cell record. Pool arithmetic (diag S-rates × the
  full corpus's 289 S facts × ~0.90 recipient): T0 ~32, F2 ~57,
  HYB ~121, UNION ~127 — **HYB clears the 60 floor with ~2× headroom,
  union adds nothing material; corpus expansion is NOT needed.** The
  lc trade (7→3 at the F2 posture) stays priced as recorded.
  Session: zed continuation@4090, epoch 1796044800.
- [x] If fix-and-recapture: **PRE-CAPTURE DECISION INPUTS RE-READ 2026-12-01T09:0xZ** (the advisory item above): HYB clears the pool floor with ~2× headroom (S-projected ~121 vs 60), the ensemble union adds only +4 rows, and the sa few-shot leakage class requires the eval to match the FULL continuation (never a head/exemption window) — carry a per-relation head-vs-full table in the cell record. Corpus/prompt changes re-run the corpus digest
  - [x] If fix-and-recapture: corpus/prompt changes re-run the corpus digest
    pinning; donor + recipient re-capture; the i1254 cells re-run to a READ
    verdict under the same G1 arithmetic. Conditions: corpus sized from the
    MEASURED post-fix rate (1.7× reference min over 35; ~58 is an estimate);
    the prompt-format fix is a new pre-registration committed BEFORE any
    re-capture, reporting a PER-RELATION before/after recall table (pooled-only
    forbidden); the `sa` fix is matcher-only — re-scored offline from stored
    continuations, never a re-capture; the production row schema carries the
    continuation (or token ids) from now on. **EXECUTED with two condition
    notes: the corpus was NOT expanded (the measured post-fix yield 45.8%
  passed the floor 1.75× without it — the 1.7×-over-35 sizing rule never
  triggered); sa's matcher-only premise was FALSIFIED by T0 (no abbreviation
  token exists in any echo row) — sa recovered 0→9 via the generation-side
  anchor alone, a better outcome than the condition's shape anticipated.**
  - [x] **A2 G1 VERDICT: PASS — Bench 1285 (the final record, 1284 cited as the interim parent).** `G1_OUTCOME Pass transfer 0.9048 (LCB 0.8335) identity 0.3429 random 0.2952 shuffled 0.2476 n_test 105 mode A2` — all pre-registered gates pass (6× absolute, 3.06× random, 2.64× identity); paired pools 372/47/105 (the floor beaten 1.75×); the machinery ceiling 0.8857 (transfer ≈ ceiling — the protocol is machinery-saturated); scale-law + chained recorded; the dark arm skipped (A1-only). The re-capture donor store: 1387/1387 at the hybrid posture. The three eval latents (the absolute-vs-slot class) fixed on first-real-execution (`9a78754`+`0d83fa2`+`a1f145a`). The lane's remedy arc is COMPLETE: file → T0 → classify → F2 → F1 → hybrid → re-capture → A2 READ verdict. Remaining: the A1 band-cart lane (the cross-arch arm, pre-registered in i1254) + the teardown (the diag worktree/targets at lane close) + the Research 044 addendum.
- [ ] Close this issue when the i1254 verdict is readable (or the close is
  recorded); the i1254 status line cites this issue.

## Gates

- The three new capture flags (`--rels`, `--per-rel-limit`, `--dump-continuations`)
  are default-absent → byte-identical behavior (the env-switch law's unarmed
  shape); the run of record (58c4e48) is untouched — the diag tool lives in the
  `wt-i1254diag` worktree on branch `i1254-diag`, its own target dir, zero
  contact with the job's worktree and warm tree while the job runs.
- One 27B load on this box at a time, ever (the exclusive-window law).
- Any corpus/prompt change re-pins the corpus digest and re-runs the
  allocation gates (this file's own landing included them).

Filing record: this issue implements the remedy the i1254 eval's refusal text
names; the pre-registered MIN_TEST_PAIRS 60 floor stands untouched.
