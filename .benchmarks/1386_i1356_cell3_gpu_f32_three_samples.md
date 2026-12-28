# Bench 1386 — Issue 1356 cell 3: the 27B census at GPU `f32`, all three samples, exclusive window

**Status:** LANDED 2026-12-28 (Riir-infer-1365-T6-league-model-retarget@amo). Q1 and Q2 HOLD on all three samples; **Q3 is withdrawn at checkpoint level**. All mechanical controls PASS in all nine cells; determinism ×2 byte-identical; the falsifier did not fire.

Pre-registration: `5d25ccfd` (pushed before any run, together with the live lease). Engine pin: `f0466d39` — the commit bench 1383 qualified.

## What ran

`kv-read-census-gpu` (`f32` activations, resident GPU decoder), `Ternary-Bonsai-2.5-27B-PQ2_0.gguf` (7,253,354,848 B), n = 512, bin defaults (reach {16, 64, 256, 1024} + 256 calibration rows; depth every kept count; lesion all 16 FA layers), **exclusive bmo window** — the posture the first-cells pre-registration asked for and bench 1379 disclosed away (shared lane).

Samples (the T7 set, rule named per sample):
- S1 = `.benchmarks/i1356_t5/recipe_corpus.txt` (frozen, 148,699 B).
- S2 = S1's bytes from offset 74,395 (0-indexed) to the end (`tail -c +74396`; 74,304 B, blake3 `7e1bcc2c…`, reproduced on amo before the run). Bench 1383's parity text named "S2" but used the char-midpoint cut (sha256 `59bad9ca…`) — a near-identical window by a different rule; this cell uses the registered byte-offset rule.
- S3 = `git show 648e067a:src/kv_depth_census.rs` (blake3 `2e3ca41b…`, reproduced ✓).

Plain mean NLL (`f32`): **S1 3.367455452 · S2 3.206750938 · S3 3.255573265.** (Bench 1379's S1 3.362 / S3 3.256 are the CPU 8-bit rows — a different class, never tabled with these; the S1 0.0055 gap is the disclosed 8-bit rounding class.)

## Controls and the falsifier

- Every cell's controls PASS on all three samples (reach: null/liveness/read-back/determinism; depth: selfmap/null/engagement/liveness/determinism; lesion: null/engagement/read-back/liveness/determinism) — a failed control writes no payload and exits 1.
- **Determinism ×2:** the S1 reach cell re-run into a second out dir is byte-identical (payload blake3 `1872d2db…` twice, `diff -q` clean).
- **Cross-run pin:** cell 3's S1 depth rows reproduce bench 1381's GPU probe values row-exact — keep-last-1 7.153500421 (probe 7.1535), keep-last-4 0.989193355 (0.9892), keep-last-6 0.388053511 (0.3881). Two independent runs, months apart in wall time, same engine commit, same rows.
- **Falsifier (pre-registered): NOT fired.** The GPU plain NLL on S1/S3 agrees with the CPU `f32` anchors — bench 1381's cause table already showed the CPU-f32 keep-last-2 gap 0.00000 and the probe agreement to five decimals; the only >0.001 plain-NLL gap (S1, 0.0055) is against the 8-bit CPU rows, the disclosed class.

## Pre-registered questions (Q1–Q3, at `f32`, all three samples)

| question | S1 | S2 | S3 | verdict |
|---|---|---|---|---|
| Q1 first/last < 1 at k = 1 | 0.195 | 0.164 | 0.218 | **HOLDS** (checkpoint-level: S2 AND S3) |
| Q2 reach-16 mask band 3 > band 0 | 3.571 > 1.211 | 4.010 > 1.401 | 4.629 > 1.656 | **HOLDS** (checkpoint-level) |
| Q3 nearest-256 mask cost < 0.05 | 0.0384 | 0.0535 | 0.1885 | **WITHDRAWN** (fails on S2 AND S3) |

Q1 matches the 0.8B's 0.22 on all three of its samples and cell 2's 0.195/0.218. Q3's withdrawal now carries three samples at `f32` — the nearest-256 cost is genre-dependent (0.04–0.19) and sits in the window's last quarter on S3 (0.680, cell 2's observation, unchanged). Reach-1024 mask cost is exactly 0.000000000 on all three samples (the restriction window covers the context — sanity row).

## Row classes (the 1.5× bar, `kv-read-census --replicate`, self-copy control baked in)

| arm | S1↔S2 | S1↔S3 | S2↔S3 |
|---|---|---|---|
| reach (8 rows) | 6 / 2 / 0 | 6 / 2 / 0 | 4 / 4 / 0 |
| depth (45 rows) | 24 / 16 / 5 | 27 / 12 / 6 | 29 / 13 / 3 |
| lesion (32 rows) | 6 / 17 / 9 | 9 / 16 / 7 | 5 / 17 / 10 |

(cells: replicates / same-sign-varying / not-replicated. KVREAD7-class payloads blake3-pinned in the record receipts.)

**Stability finding:** the S1↔S3 tallies (6/2/0, 27/12/6, 9/16/7) match bench 1379's 8-bit CPU classifications exactly — the row-class structure is engine- and precision-class-stable; the three-sample set now supports it at `f32`.

## Payloads (BLAKE3)

| sample | kvread2 (reach) | kvread3 (depth) | kvread4 (lesion) |
|---|---|---|---|
| S1 | `1872d2db…a23b5` | `dd6fabe4…8b7d9` | `b2eb0ecc…66985f` |
| S2 | `858ff879…1b30e7` | `c61e7074…f0db0a` | `a6bbcf8f…0db0d946` |
| S3 | `dcd1129f…7131af` | `a40b796d…bebfa8` | `48d878e4…b69746b` |

Committed at `.benchmarks/i1356_cell3_gpu_f32/{s1,s2,s3}/` — `f32` rows, never tabled with bench 1379's 8-bit rows.

## Walls (exclusive bmo; planning figures, not a latency claim)

| cell | S1 | S2 | S3 |
|---|---|---|---|
| reach | 114.8 s | 114.2 s | 114.3 s |
| depth | 388.5 s | 373.2 s | 373.5 s |
| lesion | 390.9 s | 389.5 s | 392.7 s |

Job `01a2ba6e-c8c1-78d0-af94-4940fdda03de`, exclusive lane, exit 0, 02:15:53 → 03:03:57 UTC (~48 min incl. a cold isolated-target build at the pinned commit). TOLERATED housekeeping-daemon blips recorded by the runner (the macOS spike class), never poison.

## Not claimed

- Depth arms at k beyond the default kept set and lesions at n = 512 remain uncompared against a CPU `f32` engine at those postures (bench 1383 compared n = 128 only; this cell runs the bin defaults).
- T5/T6 arms on this checkpoint; the `twt_skip_amputation` delta arm (parked with the skip lane).
- One checkpoint. These price what the trained model depends on; they do not certify a KV retention or precision policy.
