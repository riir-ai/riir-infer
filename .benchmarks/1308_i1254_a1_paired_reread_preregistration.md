# Bench 1308 — i1254 A1: the paired shuffled-vs-identity offline re-read (Bench 1298's named diagnostic) — PRE-REGISTRATION (committed BEFORE the run)

**Status:** PRE-REGISTERED, NOT YET RUN. This doc is committed before the run job is booked (the watch's order of record, 2026-12-08). The run folds its read into the addendum section at the bottom; nothing above it may change post-run.
**Lease:** zed-79e25f86@amo (katgpt-rs-eb), epoch 1796738211, expires 2026-12-09T12:00:00Z, on issue 1254.
**Diag tip:** `i1254-diag` f8963661 — `eval_variant_items` (per-item hit booleans in paired order), `--dump-items` (per-arm resume: aggregate + `{arm}_per_item.json` both persist and agree on n), `paired_read`/`mcnemar_exact` (fact-keyed alignment, loud refusal on fact-set divergence, scaled coefficient sum — bare f64 overflows past nd ≈ 1030). 343/343 lib tests, clippy clean at `--features i1254_fit`.

## The question (strictly diagnostic)

Bench 1298 typed `ControlsUnclean` on the control structure: shuffled 0.2353 > identity 0.2157 by 2 pp (an aggregate-read statistical tie on n=102) plus the multiplier misses. **The verdict of record STANDS — this lane does not retune it** (the retry law: a NEW pre-registration with a NEW BAR SET, owner-tier, stays DEFER per verdict session f326948d round 1). The question: does the 2 pp shuffled/identity inversion survive a PAIRED read at the item level, where the shared 102-fact design has more power than two independent binomials?

- **Read A (McNemar p > 0.05, α pre-registered):** the inversion does not survive pairing — the aggregate 2 pp is consistent with a coin flip on the discordant items; the NEW pre-registration's control-structure input records "inversion within paired noise".
- **Read B (p ≤ 0.05):** real structure — direction read from the discordant sides (`a_only_hit`/`b_only_hit`); if shuffled ≥ identity at item level, the cross-arch identity rotation is actively worse than right-keys-wrong-keys, strengthening the mis-specification premise behind verdict (a).
- Either read feeds ONLY the next-design inputs named in 1298's Disposition. No gate bar changes; the Negative branch is not in scope (transfer 0.4216 ≫ random + 2 pp already refused it).

## Pre-registered procedure (the 4090 job)

1. `robocopy E:\tmp\i1254_out_a1v2 E:\tmp\i1254_out_a1diag /E` — the v8 record of record stays pristine; the copy hands the join/grid/selection/dark/ceiling stages their resume files so ONLY the four test arms re-run. (robocopy rc ≤ 7 = success.)
2. The diag worktree (existing `E:\git\wt-i1254diag` else `git worktree add` under `E:\git\` — the sibling-layout law: the manifest resolves `../katgpt-rs`, so the worktree must sit beside it) fast-forwards to `origin/i1254-diag` f8963661; `cargo build --release --features i1254_fit --bin i1254_eval` in the warm tree `E:\tmp\i1254diagtgt` (RUSTUP_TOOLCHAIN=1.99.0-x86_64-pc-windows-msvc).
3. Run (store-only, no 27B load): `i1254_eval.exe --recipient E:\git\riir-train\data\Llama-3.2-3B-Base.Q8_0.gguf --state E:\tmp\i1254_state_v2 --out E:\tmp\i1254_out_a1diag --dump-items`.
   - **NO `--skip-dark`**: the resumed `dark_memory.json` keeps the v8 dark read; the flag would NULL it in the rewritten report. The ceiling resumes from the copied `self_swap_ceiling.skip` (loud-counted, as in v8).
4. Read `test_arms/paired_re_read.json` + the `PAIRED_READ` stderr lines (stderr keeps the stdout contract — the G1 line stays stdout-last).

## Pre-check (gated before any paired read)

The re-run's four arm aggregates MUST equal the frozen v8 read **exactly** — transfer 43/102 = 0.4216, identity 22/102 = 0.2157, random_rotation 21/102 = 0.2059, shuffled 24/102 = 0.2353, n=102. The machinery is deterministic by construction (Haar seed pinned, cyclic shuffle, greedy decode, rayon order-stable collect). ANY drift → the run is DISCARDED as nondeterministic, the discrepancy is itself the finding, and no paired read lands on unstable ground.

## Cost (honest arithmetic, superseding the 30m note)

The four arms re-run pays the llama-3B forwards for the first time on this record: 4 × 102 = 408 forwards at the A1 capture pace class (12–23 s/fact on the 4090 CPU) ≈ 1.4–2.6 h. Every other stage resumes from the copied stage files (the 65-combo grid does NOT re-fit; dark resumes; ceiling resumes its skip). **Est 2 h 30 m, timeout 4 h, `--shared`** (CPU-only; GPU idle per the watch). Rig = the 4090: the stores, the GGUF and the warm trees are resident there — bmo would need a multi-GB store copy over the bridge for zero gain (and the bin-only law bars the alternative shape).

## Fold (post-run addendum — to be appended, never rewritten above)

Run job id, exit, the determinism pre-check result, the paired table (all four pairings, identity-vs-shuffled first), the typed read (A or B), and the disclosure line for the issue. The issue 1254 carries a one-line outcome note; the verdict of record does not move.

PROVENANCE: pre-registration authored on amo (zed-79e25f86@amo, katgpt-rs-eb), 2026-12-08T14:0xZ; the code lane validated on amo (343/343 lib tests, clippy clean, isolated target /tmp/i1254diag-amo); the run itself on the 4090 per the procedure above.

## Amendment 1 (2026-12-08T19:1xZ, PRE-RUN ground correction — disclosed, nothing above rewritten)

**Job lineage so far: v1 FATAL, v2 KILLED FOR CAUSE, no read landed.**

- **v1** (`01a255fc-c56ee98d`, exit -196608): `-File` FATAL — the diag worktree on the 4090 sat at the pre-script tip, and the driver's own Stage-0 self-update cannot run before the script file exists (the Bench 1298 v3 class: PowerShell parses before exec). Phase 0 (gitsync → worktree reset to the driver tip) is now a booking prerequisite, landed manually before each booking.
- **v2** (`01a2569f-fa78-73d1-a1a1-ed566b2fe714`, killed at [p4] ~44/66 combos, ~1.2h): the pre-check caught the ground drift AT [p1], 40 minutes in — paired pools came out **train 372 · val 47 · test 105** where the frozen v8 record reads **368/44/102**, with identical corpus digest and this run's recipient baselines 0.9011/0.9252/0.8824. Root cause found in v8's own job log (`01a24b4e-37da…`): **"A1v2: state assembled (donor v2 hybrid + recipient A1 llama)"** — v8 ran on the ASSEMBLED state `E:/tmp/i1254_state_a1v2`, NOT the `E:/tmp/i1254_state_v2` the Bench 1298 keep-record named. The two states share a byte-identical donor (`rows_donor.jsonl`, 148069 B, Dec-01 18:37) but carry DIFFERENT A1-llama recipient captures: state_v2 = the Nov-30 18:58 store (the Bench 1281-era baselines 0.9011/0.9252/0.8824), state_a1v2 = the Nov-30 14:10 capture (v8's baselines 0.9051/0.8972/0.8651). The wrong recipient store moves the join pools and every downstream read — the registered pre-check did its job: no paired read lands on other-than-record ground. (Finding to carry: the 1298 keep-record's store pointer is imprecise; the true ground pair is `i1254_state_a1v2` + `i1254_out_a1v2`.)
- **The correction (everything else in this pre-registration stands):** the procedure's step 3 reads `--state E:/tmp/i1254_state_a1v2` (driver fix `i1254-diag` 742e6e8f, still descending from the pinned instrument f8963661). The robocopy overlay restores exact-v8 stage files in `i1254_out_a1diag` (the aborted v2's partial val refits are overwritten by the copy; dest-only arms/per-item files survive for the within-booking resume). The determinism pre-check is REAFFIRMED verbatim: the v3 run's four aggregates MUST equal 43/22/21/24 of 102 — on the corrected ground this is now the reachable check it was always meant to be.
- v3 booking follows this amendment's push (Phase 0 first, again — the lesson is written above).
