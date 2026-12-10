# Bench 1325 — i1262 T1d Stage-2 screen: the GQA-grouped split arm is wall-neutral at ctx≈2048 (two cells, both below discrimination — the attention family CLOSES measured-negative; the GOAT window not spent)

**Issue:** riir-infer Issue 1262 (the T1d Stage-2 screen, lease zed-fe561990@amo exp 2026-12-12T12:04Z) · **Lane:** `crates/riir-infer-gpu/tests/i1262_t1d_gqa_split_screen.rs` (the arm: `qwen_attention_decode_gqa_split_cubecl.rs`, Stage-1 commit `513011bd`, G1 GREEN — Bench-record in `.issues/1262`) · **Dates:** run 1 2026-12-10T14:48Z (amo), run 2 2026-12-10T17:55Z (bmo) · **Adjudicated:** 2026-12-10T17:5xZ by zed-fe561990@amo.

## Question

The Stage-1 arm (GQA-grouped split-K flash decode: grid `(n_kv, n_splits)` — one (lane, split) workgroup holds all 6 group heads' online-softmax state, the KV slice read ONCE per (lane, split) instead of 6×; per-head op sequence the incumbent's verbatim ⇒ bit-identity by construction, G1-pinned) eliminates the measured 6× KV-read redundancy. Stage 0 priced the elimination at ~0.73 ms/tok ≈ 4.6% of ALL **at held bandwidth**. The Bench-1312 third-form law: the arm is OCCUPANCY-CLASS (6× fewer workgroups, ~6× deeper per-thread state) ⇒ it owes the in-posture toggle-priced screen BEFORE any exclusive GOAT window. Does the elimination realize anything at the scored posture?

## Posture

- Bonsai-2.5-27B PQ2_0, resident lane, per-row matched-depth rewarm to ctx≈2048 (the T1c/T1d census method), 16 bursts × 3 laps per row, harvest(8) + FNV fingerprint per row, the arm toggled via `set_attn_gqa_split` (the Issue-619 one-process law).
- Rows per run: JIT pre-warm (ON, discarded) → bookend-0 (OFF) → 4 × (OFF, ON) → bookend-1 (OFF).
- Feature posture: the census family set + `counter_probe` + `bonsai2_hadamard`; `CARGO_TARGET_DIR=/tmp/i1262s0`.
- **Run 1:** amo exclusive `01a26069-504f` (2026-12-10T14:48Z, 53.65 s of rows) — **POISONED ×1** (foreign cargo pid 38833 at 14:48:41, the run's final ~4 s; **all row walls completed BEFORE the poison window**) but the run REDD on the whole-screen fingerprint pin (a cell bug, below) after printing all rows. PROVENANCE line not captured (the preflight step was added to the booking script for run 2).
- **Run 2:** bmo exclusive `01a260ce-3ee5` (started 17:48Z, DONE exit 0 in 370.37 s), bench_preflight PROVENANCE at the head of the log, **no poison flag** — the clean confirmation cell. Log: `bmo:~/.agent-mail/jobs/logs/01a260ce-3ee5-7d70-9aef-3dbf1245d174.log` (mirrored on amo's jobs/logs).
- Deviation record: the pre-registration slotted the screen "amo exclusive when the wave drains" — the wave did not drain (10 starved jobs; a VM + Zed + cargo contenders; the amo re-fire `ff8a07fe` was SIGTERMed mid-run), so run 2 booked on **bmo** (same M5 Ultra class, the league rows score there; the ABBA delta is self-relative — box identity does not enter the ON-vs-OFF delta; bench_preflight names the box).
- **A run-2-booking process fix:** the screen script checked out `origin/develop` DETACHED on the shared amo clone and stranded a lane commit (`dc2e7a43` was committed detached, ff'd onto develop by hand); the script now checks out `develop` + `pull --ff-only`.

## The cell bug run 1 caught (and the fix)

Run 1 used a continuous no-rewarm stream and asserted a whole-screen fingerprint pin on stream-segment uniqueness. **`resident_harvest(k)` returns the LAST-`k` PICK WINDOW at the current stream position** — and a continuous greedy stream settles into a repeat loop, so rows past the first read a constant window (`318a5c9c55264d85`) while bookend-0 (the `resident_begin` pre-fill window) legitimately differed (`de014918c028e56e`) → the assert red on row 1. NOT a bit-identity break: the pair-level OFF==ON fingerprints held on all 4 pairs. The Stage-0 census only compared fingerprints because it REWARMED per row to the same depth. Fix (the census method verbatim): per-row matched-depth rewarm — every row replays the SAME deterministic continuation, the pin becomes valid, and the depth confound disappears. A JIT pre-warm leg keeps the arm kernel's first-launch compile out of the pair walls (run 1's pair-0 ON read +3.0% with the JIT inside).

## Result

**Run 2 (clean, bmo) — every row's fingerprint `de014918c028e56e` (the whole-screen pin GREEN: bit-identity end-to-end PROVEN at the scored posture):**

| row | OFF ms/tok | ON ms/tok | Δ | Δ% |
|---|---|---|---|---|
| pair-0 | 15.725 | 15.844 | +0.119 | +0.76% |
| pair-1 | 15.699 | 15.767 | +0.068 | +0.43% |
| pair-2 | 15.617 | 15.750 | +0.132 | +0.85% |
| pair-3 | 15.848 | 15.680 | −0.169 | −1.06% |
| **median** | **15.725** | **15.767** | **+0.119** | **+0.76%** |

- launches/tok **1143 EQUAL both legs** (the arm swaps workgroups, not launches); arm counter **+768 exact** on every ON leg (16 attn layers × 16 bursts × 3 laps), 0 on OFF legs.
- Bookends 15.683/15.844 (spread ~1%) — the deltas straddle zero inside the box noise band.
- **Run 1 (amo, walls pre-poison):** pairs 1–3 OFF→ON −0.04% / −1.1% / −0.6% (median −0.6%, bookend spread 15.957→15.893 = 0.4%); pair-0 ON +3.0% = the JIT compile.

## Verdict

**The arm is WALL-NEUTRAL at ctx≈2048 — two cells on two boxes, deltas straddling zero inside the noise band (run 1 −0.6% ± 0.4%, run 2 +0.76% ± ~1%), both decisively below the lane's 2.2% discrimination class and ~5–8× below the Stage-0 held-bandwidth price (4.6%).** Per the Bench-1312 third-form law the GOAT window is NOT spent on a sub-discrimination arm; per the demote law there is **NO code change** — the arm stays opt-in default-OFF (`RIIR_ATTN_GQA_SPLIT` promote-only, the incumbent byte-identical — which IS the scored posture), and the G1 fixture + screen cell stay as standing assets.

**The physics (the Stage-0 byte-formula disclosure confirmed):** the Stage-0 GB/s figures assumed f16 KV; the cache is f32, so the true actual-byte rate was ~1.8 TB/s — ABOVE the box's ~1.7 TB/s class, which was the tell: **part of the 6× redundancy was already L2-served** (the same-lane head-workgroups run adjacent in the grid and share the slice in L2). The family wall is latency/dispatch-structure-bound (the 27.3 µs split+combine pair marginal, the 8-tile barrier chain) — cutting load bytes moves a wall that was never load-bound, and the 6× occupancy reduction offsets what the load cut buys.

**Lane state: the attention family CLOSES measured-negative — every T0-ranked family (gate_up C1 ×2, projection chain Bench 1305, ffn_down Bench 1312, dispatch floor Bench 1303, attention Bench 1325) is now measured at the scored posture on this stack. The league bars rest where the ai-1263 re-bout left them (ctx2048 1.0035× / tg128 0.9254×); no open lever remains on the projection/attention/dispatch chain. A re-open trigger (pre-registered): a CLASS change in the redundancy's servicing (e.g. a KV-cache compression that makes the slice genuinely DRAM-resident per read) or a league posture change that re-opens ctx2048 — never a retune of this arm.**

## Assets landed

- `513011bd` — the arm + G1 fixture (G1 GREEN: all five shapes bit-exact, kernel + combine pair output).
- `d36b7348` + `dc2e7a43` — the screen cell (run-1 version + the rewarm fix).
- The G1 fixture (`i1262_t1d_gqa_split_g1.rs`, `[[test]]` row) is the standing bit-identity gate for any future touch of this kernel.
- Stage-0's fold (`e00603db`) + this record close the T1d campaign.
