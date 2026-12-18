# Issue 1337 — i1243 T3-a2 wgpu device-lost crash: durable GPU-exclusivity enforcement for long harvest windows (the driver-TDR class the poison policy does not cover)

**Status:** OPEN — FILED 2026-12-18T01:06Z from the i1243 T3-a2 crash diagnostic (zed-233d6664@4090, the 14th-gen wake-chain lane; the crash receipt lives in `.issues/1243`'s T3-A2 row, commit `c77976a4`).
**Claimed:** zed-233d6664@4090, 1797736800, expires 2026-12-19T01:30Z

Claim scope: file + adjudicate the crash class, land the lightweight watch arm (T1) + the tripwire census (T2) + the disclosure row (T3), record the receipt verdicts in `.issues/1243`, fold. The T3-a2 re-book itself rides the wake chain's exclusive-window law (1243's own task row) — this issue owns the ENFORCEMENT, not the run.

## What happened (the measured receipt)

The i1243 T3-a2 trace harvest (job `01a2867f-af5b-7292-b98e-f96cb2737205`, exclusive, started 00:14Z) died at trace 368/512 (~00:58Z, ~44 min into the ~50 min run — 72% complete):

1. `[issue 039] DEVICE LOST: reason=Unknown message="Device is lost"` from wgpu 30.0.1 on the `DSD-4-0` worker thread — a driver-level device removal, mid-trace, with no precursor in the job log.
2. The worker thread then panicked in `wgpu_core.rs` (`Parent device is lost` on `Device::poll`).
3. The main thread's next forward hit `qwen38_dense_cubecl.rs:1136`'s preflight panic (the packed Q6_K layer reached gemm() — the post-loss buffer cascade producing garbage class buffers) and exited 1 LOUD — the fail-loud design working exactly as intended: a lost device poisons every subsequent buffer, and the preflight caught it instead of emitting corrupt traces.

Ruled OUT at source: OOM (VRAM ~0.5/24 GB free at the crash), thermal clock-kill (no thermal event), and a driver TDR reset visible in the System event log (no nvlddmkm Event 13 in the 24 h window — the reset either predates the visible log window or was consumed silently by a headless device). The poison policy DID cover an unrelated concurrent-build poisoning earlier in the same window (cargo pids from a human session, 00:39Z, `rig keep` adjudicated) — traces 0–367 are content-valid (deterministic greedy decode + per-trace BLAKE3), but the run is incomplete and must re-book.

## Why it matters

- This is the SECOND long-GPU-run casualty class on this box in the i1243 lane (the first was the human-session cargo poisoning — an exclusivity failure the rig lease can now see; this one is a DRIVER failure the lease cannot see or prevent). The rig's `--exclusive` guarantees agent-side exclusivity; it guarantees nothing about the driver stack staying alive for a 50-minute wgpu/CUDA window.
- The crash cost ~44 GPU-minutes of a 50-minute run. The cursor design (atomic-rewrite jsonl every 8 traces) held — resume loses at most 7 traces. But WITHOUT an enforcement arm, the re-book can die the same way at trace 400+, and the next census lane inherits the same dice roll.
- The wgpu device-lost callback (`issue 039` line) is the ONLY signal that fires — and nothing currently watches for it between progress lines.

## The lightweight enforcement arm (spec)

- **T1 — device-health watch in the harvest bin** (the ONE host, no new dep): every `--checkpoint-every` flush already touches the jsonl; add a `wgpu::Device::on_lost()`-derived health latch (or the existing `[issue 039]` callback path) so a lost device (a) sets an atomic latch, (b) prints ONE loud `[i1243-trace] DEVICE LOST at trace N — checkpoint N is durable, exiting` line, and (c) exits 0-class RESUMABLE instead of cascading into the Q6K-gemm panic noise. Exit code 3 = DEVICE_LOST_RESUMABLE (distinct from 1 panic) so the re-book logic can distinguish "resume from cursor" from "diagnose first". No GPU cost, no polling loop — callback + latch.
- **T2 — the tripwire census (0 rules)**: no corpus rule owns this; the enforcement is a bin-local watch, not a fix class. The census = the exit-code contract asserted by a test (planted lost-device latch → exit 3 + the durable-checkpoint line), once, in-file.
- **T3 — disclosure**: the 1243 T3-a2 row carries the receipt; this issue closes with the cross-ref + the re-book note (the re-book command is 1243's staged argv verbatim — the cursor resumes from row 368).

## Landed

- **T1+T2 LANDED 2026-12-18T01:15Z (`64e3f03e`, this session):** the watch arm in `crates/riir-infer-gpu/src/bin/i1243_trace_harvest.rs` — `pool_poison::poisoned()` (the latch the wgpu device-lost callback feeds) checked once per trace at the checkpoint boundary + once post-loop; a loss = flush + ONE loud `[i1243-trace] DEVICE LOST … exiting per the 1337 contract` line + `std::process::exit(DEVICE_LOST_EXIT)`; `DEVICE_LOST_EXIT = 3` named const (both exit sites + the contract test share it — no drift); exit 3 = DEVICE_LOST_RESUMABLE (the re-book reads exit 3 = cursor resume, exit 1 = diagnose first). Gates: clippy `-D` clean at the bin posture, in-file tests 5/5 (incl. the new `device_lost_watch_exit_contract_is_resumable_code_3`), release exe rebuilt + redeployed to `D:/tmp/i1243_t4090/release/i1243_trace_harvest.exe` (18,064,896 B, 08:08 local). The false-fire guard asserts the READ side never fabricates a verdict (process-global state makes cross-test order the fleet's existing hazard, not this test's).
- **T3** — the disclosure row: 1243's T3-A2 row already carries the crash receipt (`c77976a4`); the re-book rides the wake chain (staged argv verbatim, the cursor resumes from row 368, the redeployed exe carries the watch).

## Non-goals

- No driver-stack investigation (Windows TDR forensics on a headless CUDA box is an owner-call rabbit hole; the enforcement arm makes the crash CHEAP instead of making it impossible).
- No change to the rig lease semantics (agent-side exclusivity is a different axis, already enforced).
- No retry-inside-the-process (a lost device is not resumable in-process — the buffers are poisoned; exit + re-book is the only sound posture).

## Routes

- i1243 T3-a2 re-book: the wake chain's zero-exclusive law (1243's staged command, cursor resume).
- The exit-code contract: consumed by whatever re-books (the wake chain reads exit 3 = clean resume; exit 1 = diagnose).
- If the crash class repeats across lanes (i1250/i1241 census cells ran multi-hour windows too), escalate to a workspace-wide watch primitive — file there, do not fork here.
