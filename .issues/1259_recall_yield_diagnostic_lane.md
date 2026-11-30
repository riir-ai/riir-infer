# Issue 1259: i1254 recall-yield diagnostic lane — continuation dump + relation-filtered capture (the pool-gate remedy)

**Status:** Open — filed PRE-REFUSAL 2026-11-29T22:48Z (the i1254 pool-gate refusal is arithmetically certain: donor greedy recall 155/1387 with relation skew puts split-S test candidates at 36 < MIN_TEST_PAIRS 60 — predicted in the i1254 supervision note, commits `c888fef`+`febeb5a`; the eval's own refusal text names the remedy: "expand the corpus (the named remedy) instead"). This issue is the named remedy's first leg: a diagnostic capture variant that PERSISTS the greedy continuations so the zero-relation signature gets classified (matching artifact / prompt-format artifact / early-EOS / genuinely-unknown) before any corpus change or re-capture. T0 tool WRITTEN + **COMPILE-GATED** on branch `i1254-diag` (worktree `wt-i1254diag`, isolated — the run's worktree stays pinned @ 58c4e48; the diag build uses the sibling's isolated target tree `E:/tmp/i1259_diag_tgt`, rm at lane close). **Compile-gate DISCHARGED 23:55Z: zed-60582b3d@4090 built the release donor posture (3m53s) + smoke-passed the flag/arming/loud-refusal surface without a model load (its mail, on my 8ca0a8c's compile-gate-pending note); my advisory fix (drop record()'s unused rel param) landed f63f0d5 + re-verified PASS 34s incremental, zero warnings. Binary of record: `E:/tmp/i1259_diag_tgt/release/i1254_capture.exe`. T0 = a pure box-release wait now.** **Evidence update 23:0xZ (recipient partial, 195 rows): the PROTOCOL WORKS — the 3B llama recipient recalls 180/188 (95.7%) on the SAME corpus + prompts + matching pipeline that gives the donor 11%** ⇒ the relation skew is DONOR-side behavior (Bonsai-2.5's raw-completion factual emission, or its own tokenizer/decode path), not a pipeline artifact; the "co-is-impossible-as-knowledge" framing softens to "a donor-side emission/decode failure the T0 dump must classify". sa case-sensitivity test pending — the recipient hasn't reached the sa block yet (corpus is relation-grouped; sa lands late in the capture). Execution WAITS for the i1254 job (1a6a9194) to release the box — never a second 27B load while the run holds it.
**Claimed:** zed-16f9afad@4090, 1795992493, expires 2026-12-01T12:00Z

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
  Runs ONLY after job 1a6a9194 exits (single-27B-load law; the box is its
  exclusive window).
- [ ] Classify every zero relation from the continuations (the four hypothesis
  buckets); record the table in this issue.
- [ ] Delegated verdict at the fork: **fix-and-recapture** (prompt ensemble /
  matching fix / corpus expansion toward the ≥60-test-pair floor as a NEW
  pre-registration) vs **close-below-floor** (the pool gate stays, i1254 closes
  no-verdict-readable). NEVER a silent retune of MIN_TEST_PAIRS or the gates.
- [ ] If fix-and-recapture: corpus/prompt changes re-run the corpus digest
  pinning; donor + recipient re-capture; the i1254 cells re-run to a READ
  verdict under the same G1 arithmetic.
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
