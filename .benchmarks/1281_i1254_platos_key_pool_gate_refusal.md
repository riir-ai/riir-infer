# Bench 1281 — i1254 Plato's Key cell: both arms POOL-GATE REFUSED (pre-registered gate, no G1 verdict)

**Verdict:** **PRE-REGISTERED POOL GATE REFUSAL — both arms.** The A1 (cross-arch, Llama-3.2-3B recipient × Ternary-Bonsai-2.5-27B donor) and A2 (ternary same-arch) cells never reached a G1 verdict: the paired test pool (35) sits below MIN_TEST_PAIRS (60), and the pre-registered gate refused the G1 arithmetic rather than read binomial noise. **Not a mechanism verdict** — the transfer machinery was never exercised at adjudicable depth. The named remedy is corpus expansion (more donor-recalled facts → bigger paired pools); re-open = a corpus at the power the protocol requires.

**Run arc (six dispatches over ~36h, 2026-11-29 → 2026-11-30):**

| run | job | outcome |
|---|---|---|
| #1 | fc7e0278 lineage | rc=101 at build: rustup resolves `rust-toolchain.toml` from CWD, never from `--manifest-path` — the runner cwd put 1.93.0 stable on a 1.99.0-MSRV workspace. Fixed `ca0d4ba` (RUSTUP_TOOLCHAIN env pin). |
| #2 | 2661953c | toolchain fix proved (builds OK 2m02s/1m51s); donor capture refused by the fail-loud loader: `prism.hadamard` GGUF without `bonsai2_hadamard`. Fixed `58c4e48`. |
| #3 | 1a6a9194 | advanced to recipient capture (~413 rows), then **silent death at 00:18Z — the box OOM + rebooted 00:26:57Z** (root cause confirmed via boot evidence). Zombie slot-hold 224 min; cancelled; the reaper gap filed as zed Issue 084 (the Windows `process_alive()` stub — `47d12fa7bc`). |
| swap | 78d42af3 / d5167bac | two coordinated p485 tier-law swaps (v10 G1 smoke ~15 min; G2 ramp ~14h) — both pre-approved, my cancel + their dispatch; the continuation lane's convergent requeue reached the same state independently. |
| #4 | 17d807bf (01a22a77) | full run to adjudication: A1 eval rc=4 (band-equality refusal — FIXED `6a5b378` post-run, see below), A2 eval rc=1 **POOL GATE REFUSAL** (paired test pool 35 < 60). |

**The A1 eval defect (found by running the cross-arch pair, fixed in-tree):** `join_paired` (i1254_capture.rs:444) refused on `don_meta.band != rec_meta.band` — an ABSOLUTE-index band comparison across a 64-block donor × 28-block recipient. The pre-registered law mandates depth-percentage bands (never absolute indices); the eval's pairing loop was already combo-native. **The A1 PRIMARY arm could never have passed its eval as written** — the fail-loud refusal made the defect cheap (a 1-second bail, not a silent wrong record). Fix `6a5b378`: bands-differ JOINS (that IS the A1 law); empty-band refuses; per-fact plane-count drift skips loud-counted. Doc repair `3af1b7f`. Gates at the fix: 435/435 lib tests release + clippy -D clean, isolated `CARGO_TARGET_DIR` (the running job's tree untouched).

**Re-run at the fixed tip (`3af1b7f`, eval rebuilt 2m50s, stores intact):** the eval got PAST pairing — pools formed across architectures: train 94 · val 16 · **test 35**. Recipient baselines: train 897/991 = 0.9051 · val 96/107 = 0.8972 · test 250/289 = 0.8651. Effective rank 47 (protocol 256 adapted by the min-anchor law — DEVIATION, rides the report). Then: **POOL GATE REFUSAL: paired test pool 35 < MIN_TEST_PAIRS 60.** A2 (same-arch, earlier in the driver): same refusal, same arithmetic — with the ternary recipient's own baselines recorded (val 99/107 = 0.9252, test 255/289 = 0.8824).

**The arithmetic:** donor recall 155/1387 facts (11.2%) caps the paired pool — pairing donor-recalled × recipient-recalled facts and splitting train/val/test leaves 35 test pairs against a 60-pair floor. The gate's message names the remedy: **expand the corpus.** A corpus scaled ~2× at the same donor-recall rate puts the test pool at ~70 — above the floor with margin.

**What this arc DID establish (pre-verdict yield):**
- Donor capture: the 27B ternary donor recalls 155/1387 facts on the frozen corpus (11.2%) — the recall ceiling that powers every downstream pool.
- Ternary same-arch (A2) recipient baselines: val 0.9252 / test 0.8824 — the recipient-side floor the transfer would have to beat.
- Cross-arch pairing now WORKS at the code level (the 6a5b378 contract) — pools form, keys pair, ranks adapt (min-anchor law rides the report).
- The fail-loud chain caught three build/config defects and one eval defect across six runs — zero silent wrong records at any point.

**Re-open bar:** a corpus expansion run (the named remedy) or a donor-recall improvement (either raises the paired pool above 60). Everything else (the machinery: capture, pairing, fit, gates) is built, tested (435/435), and waits.

**Falsifier status:** Research 044's falsifiers remain UNFIRED — never reached. The lane closes pre-verdict, honestly.

Records: issue `.issues/1254` (the supervision note lineage: 03579ad → 7853cc9 → e4ac06f → f72bdab → this fold); Research 044 addendum (same commit); the branch record `i1254-p0a-p0b` @ `3af1b7f` (fix lineage `ca0d4ba` → `58c4e48` → `6a5b378` → `3af1b7f`).

Session: zed-1a84f019@4090 (the lease holder's adjudication turn; the fix commits carry the continuation lane's id per the attribution law).
