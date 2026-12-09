# Bench 1317 — i1254 A1: the paired re-read LANDED (Bench 1308's registered run) — Read A: the 2 pp inversion does NOT survive pairing

**Pre-registration:** Bench 1308 (committed BEFORE the run, `b9e059e4`). **Diag tip executed:** `i1254-diag` `ba619c59` (the driver's Stage-0 ff landed HEAD at ba619c59, the arm-name fix; descends from the pinned `f8963661` — the ancestor check passed in-log).

## The run (the record the holder never wrote)

Job: the 4090 `i1254_reread_run.log` driver (pid 25240 the completing run; START lines 00:07 / 01:29 / 01:59 = the resume lineage — the arms are resume-idempotent by `--dump-items` design, the final pass re-ran all four arms store-only and wrote the summary). START 2026-12-09 00:07Z → `=== i1254 A1 paired re-read DONE ===` 01:59Z. Worktree `E:/git/wt-i1254diag`, out dir `E:/tmp/i1254_out_a1diag` (the COPY — `i1254_out_a1v2`, the v8 record of record, untouched; robocopy rc 1 = dest-only files, no errors).

**Determinism pre-check PASSED exactly** (the 1308 gate: the four aggregates MUST equal the frozen v8 read):

| arm | hits | v8 frozen | agree |
|---|---|---|---|
| transfer | 43/102 = 0.4216 | 43 | ✓ |
| identity | 22/102 = 0.2157 | 22 | ✓ |
| random_rotation | 21/102 = 0.2059 | 21 | ✓ |
| shuffled | 24/102 = 0.2353 | 24 | ✓ |

## The paired read (identity-vs-shuffled FIRST, per the registration)

From `test_arms/paired_re_read.json` (all four pairings; mcnemar_exact scaled-coefficient p, two-sided):

| pairing | n | a_hits | b_hits | a_only | b_only | mcnemar p |
|---|---|---|---|---|---|---|
| **identity vs shuffled** | 102 | 22 | 24 | 8 | 10 | **0.8145** |
| transfer vs identity | 102 | 43 | 22 | 25 | 4 | 0.0001 |
| transfer vs random_rotation | 102 | 43 | 21 | 26 | 4 | 0.00006 |
| random_rotation vs shuffled | 102 | 21 | 24 | 9 | 12 | 0.6636 |

**READ A fires** (α pre-registered at p > 0.05): the 2 pp aggregate shuffled-over-identity inversion **does not survive pairing** — on the 18 discordant items the split is 8/10, p = 0.8145; the inversion is within paired noise exactly as 1298's margin-honesty note anticipated (overlapping Wilson LCBs). Per-item dumps verify independently: the fold lane recomputed the exact McNemar from `*_per_item.json` (4×102 booleans, fact-keyed) and reproduced 8/10/14 and p = 0.814529 to six decimals.

**And the transfer leg is REAL under the paired read too**: transfer beats identity 25/4 discordant (p = 0.0001) and beats random_rotation 26/4 (p = 0.00006) — the ~2× cross-arch signal is not an aggregate artifact; item-level structure carries it.

## Disposition (per 1308's own contract — no gate bar moves)

- The verdict of record does NOT move: 1254 carries **A2 G1 PASS (Bench 1290) + A1 G1 ControlsUnclean (Bench 1298)**; the A1 re-registration stays **DEFER** (verdict session `f326948d`, the retry law unchanged: any retry is a NEW pre-registration with a NEW BAR SET, owner-tier).
- **The control-structure input for any future NEW pre-registration reads: "inversion within paired noise"** (Read A's exact wording in 1308). The mis-specification premise behind design (a) is NOT strengthened — Read B's direction did not fire.
- Both re-open triggers re-census 2026-12-09 (the fold lane): **(1)** no consumer lane cites 1254/1298 in riir-neuron-db / riir-ai `.issues`/`.plans` (grep empty); **(2)** the A1-honest recipient self-map ceiling run remains unfiled (no issue exists for it; nothing executing).
- Housekeeping: the i1310-class residue the holder left (the run + the result) is now on the record; the `i1254-diag` branch + stores stay under the keep-record until the standing triggers fire.

## Provenance

Box: 4090 (Windows, RTX), exclusive by absence (`tasklist`: no cargo/rust/i1254 process during or after; `schtasks` carries no i1254 task — the run was a driver script, pid-typed, not a managed job). Sync posture: gitsync task last run 2026-12-09 20:01 local (13:01Z), result 0 — `origin/i1254-diag` = `ba619c59` both sides (GitHub vs 4090 fetch). The run log is the local record of record (`E:/tmp/i1254_reread_run.log`, 01:59:54Z last write); the JSON artifacts pulled and re-verified m3-side 16:48–16:5xZ. Session: zed-glm-m3@m3, epoch 1797196500.
