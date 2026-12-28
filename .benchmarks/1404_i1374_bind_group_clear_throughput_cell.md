# Bench 1404 — i1374 bind-group cache-clear ABBA throughput cell (PASS)

**Date:** 2026-12-28T19:47–20:07Z · **Rig:** bmo (M5 Ultra, exclusive lane) · **Tree pin:** `3a465cb9dc892c9ce8cffca06692876b0a2ceda4` (riir-infer develop)
**Model:** Ternary-Bonsai-2.5-27B-PQ2_0.gguf (7,253,354,848 B, the league pin) · **Lane:** issue 1374 (lease zed-1f6ee8c7@amo, exp 2026-12-31T03:05Z, `74cb3702`)

## The preregistered question

Issue 1374's remaining checkbox, verbatim: *"Check throughput under quiet preflight with balanced arm order. Require exact tokens and at least 0.95× control throughput before considering promotion."* For timing use ABBA, one binary without allocation counters or width tracing, same inputs; compare total control wall ÷ total clear wall for equal work, including rebuilds from head launch through tail exit; preflight before and after each arm; identical tokens throughout.

The arm delta is the vendored env-gated `I1374_CLEAR` (exact `1`) in cubecl-wgpu's `memory_cleanup` — `stream.clear_bind_group_cache()` before the pool cleanup (`5715c9fa`; the dead holder's experimental patch adopted; the 1373 census measured the clear releasing ~10.9 GiB/stage of requested buffers). BOTH arms carry `RIIR_DIST_SESSION_RELEASE=1`; the ONLY difference is the clear env. Unarmed builds keep the incumbent byte-identically.

## Registered shape (the i1335_t4 posture)

Bonsai 2.5 PQ2_0, split 32 (head layers 0–32, tail 32–64, loopback), W_c 8192 (`RIIR_DIST_FULL_WIDTH` + `_BLOCK`), warmup 1 + 2 measured sessions, `--max-new 16 --no-eos`, prompt = `(i*13+7) mod 32749` × 32768 tokens, `--prefill-chunk 512`, ctx 33024. ABBA × 2 sets (C, X, X, C) × 2 = 8 runs, ONE release binary (`gpu,dist_full_width,bonsai2_hadamard,prefill_f16b`; allocation counters and width tracing UNSET). Engagement proof per run: 3× `[i1374] clear=<bool>` per stage (one per boundary cleanup) + `session-release` census lines in both stage logs.

## Results

| set | control avg wall | clear avg wall | c/x |
|---|---:|---:|---:|
| s1 (C=150s, X=101s, X=100s, C=105s) | 127.5 s | 100.5 s | 1.2687 |
| s2 (C=103s, X=98s, X=101s, C=107s) | 105.0 s | 99.5 s | 1.0553 |
| **TOTAL** | **465 s** | **400 s** | **1.1625** |

**Reading the ratio honestly (verdict round 1 correction):** the raw 1.16× overstates the throughput effect — the first run (a control, 150 s) carries the post-build cold window, and the control takes the first slot in BOTH sets (the ABBA structure is not counterbalanced across set starts). Excluding that first control run, the averages read ~105 s (control: 105/103/107) vs ~100 s (clear: 101/100/98/101) ≈ **1.05×**. The preregistered bar (clear ≥ 0.95× control) passes under every reading; per-run prefill medians are near-identical across arms (37.7–38.9 s) — the wall delta lives in the boundary/cleanup windows, not the forward. The falsifier (clear slower than control) never fired, but the honest headline is the MEMORY row, not speed:

**Memory (the stronger reason — the 1373 census, jobs 0c51acb5/6010c3ed):** the control's requested Metal buffer bytes GREW across two cleanups (tail ~17.2 GB → ~34.3 GB); with the clear they stayed near ~70 MB per stage, the ~10.9 GiB/stage release matching the headroom gains. The clear arm dominates on the memory axis at every reading; on throughput it is 1.05–1.16× by wall-ratio (never slower in either pair).

- **VERDICT: PASS** — wall_ratio 1.1625 raw / ~1.05× first-run-excluded, ≥ 0.95 under every reading; both ABBA pairs agree in direction (control slower in both).
- **TOKENS-EXACT: all 8 runs identical** — warmup + measured ids `[254, 267, …, 449]` (16 ids, step 13) byte-equal across every run, matching the 5a1248c0 parity shape exactly.

Load 3.5–4.8 (ceiling 6.0), `powermode=0(auto)`, AC, `canary=skipped`, `ane=ok`→`ane=unknown` (the unsudo'd proxy axis). **Swap climbed across the cell** (140.94 M → 26001.38 M over the 8 runs) — disclosed: each run pays it equally under ABBA; the s1-vs-s2 control-avg spread (127.5 vs 105.0 s) carries the same first-set cold effects the direction-agreement check absorbs. Quiet gate: box quiet at open; the rig TOLERATED 121 lone housekeeping-daemon blips <60 s (anomaly_planted_floor / cargo / rustc / seal drill classes — the recorded macOS spike class, sprint!326 T6 + sprint!346 T5 — recorded, never poison).

Attempt history: attempt 1 (`01a2be31`) exit 3 at the engagement gate — the cell's own grep spelled `clear=0/1` while the binary prints `clear=false/true`; the arm itself ran correctly (3× `clear=false` verified in bmo's logs); fixed `3a465cb9`, refusal-by-design before any verdict existed.

## Adjudication inputs

G1 exact tokens PASS · G2 wall-ratio ≥ 0.95 under every reading (raw 1.16 / ~1.05 first-run-excluded — see the honest-reading note above) · G3 the incumbent no-clear path unchanged when the demote literal is set · G4 the clear path allocates nothing (a HashMap clear; the old `[i1374]` eprintln removed at the landing — the engagement state moved into the armed `[session-release]` census line). The MEMORY axis leads: the 1373 census's control growth (~17.2 → ~34.3 GB requested, tail, two cleanups) vs the clear's flat ~70 MB/stage is the dominant, never-slower row.

## Landing (verdict round 1 — REVISE, conditions executed)

Delegated verdict session `629e294c-bd48-4644-89d6-e760bf0b37e4` (round 1): PROMOTE, but scoped — NOT a vendor-default flip. Executed conditions:
- The vendor default stays no-clear: the arm is the `BIND_GROUP_CACHE_CLEAR_ON_CLEANUP` static (default false) read in `WgpuServer::memory_cleanup`; ordinary cleanups (the `CUBECL_MEMORY_CLEANUP_INTERVAL` cadence, test cleanups, sibling crates building on the fork) never reach it.
- `session_release` (riir-infer-dist `stage_gpu.rs`) requests the clear for ITS window only — sets the static before the drop, restores false after the cleanup retries; DEMOTE-ONLY env `RIIR_DIST_SESSION_RELEASE_CLEAR_BG` (exact `0` = the incumbent no-clear; unset = clear). No issue-numbered env survives the closed issue.
- The unconditional `[i1374]` eprintln removed; the engagement state moved into the armed `[session-release]` census line ("bind-group cache cleared pre-cleanup" / "clear DEMOTED").
- The gating fixture `tests/i1374_clear_gating.rs` (default false + setter round trip) pins the static contract.
- The cell script updated in the same landing: control arm = `RIIR_DIST_SESSION_RELEASE_CLEAR_BG=0`, engagement greps follow the census line.
- Bench 1404's ratio reading corrected (memory-first framing; the 1.16× raw / 1.05× first-run-excluded split recorded; no "faster" headline).

The short engagement check on the new env (one control + one clear run, engagement greps + tokens) rides the landing's verification; the full ABBA cell need not rerun (the release path behaves the same, verdict condition). — **EXECUTED** (`01a2be4f-3dd1`, exit 0, tree `7f009618`): 1 ABBA set, TOKENS-EXACT 4/4, both engagement greps green, direction consistent (control 258 s / clear 209 s, c/x 1.2344 on this window). The census row is the mechanism visible live: control (demoted) released 1,856 MiB at the boundary; armed released 18,160 MiB — the bind-group release in the same numbers 1373's census predicted.
