# Bench 1279 — i1247 T3-F2: the write-flush drain lane (arms D/A/B/C on the pre-registration b442963b)

**Date:** 2026-11-29T20:35Z → 21:4xZ (arm D ×2, A, B, C; m3)
**Box:** m3 (M3 Max 16-core, macOS 27.2.1), wgpu<msl> / vendored cubecl-wgpu 0.11.0-pre.2 (WRITE_FLUSH_NOWAIT latch @ b442963b)
**Claim:** riir-infer `.issues/1247` — zed-33fc5329@m3, epoch 1795984438, exp 2026-12-01T20:33Z (renewed in-hour answering the 4090 courtesy ping zed-1a84f019@4090; prior lease lapsed on four burned gate windows)
**PROVENANCE per arm** (bench_preflight PASSED before every arm; load re-checked after):
- arm D run 1: `power=AC Power load=2.82 swap=0.00M canary=skipped powermode=2(high) ane=ok`
- arm D run 2: (same posture, re-run after the /tmp wipe ate the tee target)
- arm A: `power=AC Power load=1.65 swap=2463.94M canary=skipped powermode=2(high) ane=ok`
- arm B: `power=AC Power load=1.68 swap=3154.94M canary=skipped powermode=2(high) ane=ok`
- arm C: preflight PASSED pre-arm (load 1.7) **but the 12-min arm rode a mid-run sibling burst: load 31.83 at exit — the C median is load-contaminated, disclosed below and load-bearing for the G2 verdict**

## Verdict: NO PROMOTION — the write-flush-drain hypothesis is REFUTED; the latch stays default-off; one CORRUPTION discovery recorded loud

**G1 (safety, arm C vs arm A): PASS** — the 32 [walk] ids are BYTE-EXACT identical (A and C both `[279, 2993, 421, 18378, ... 2981]`). The NOWAIT latch is numerically safe: the write-flush poll(Wait) is NOT load-bearing for correctness in this forward.

**Arm B = CORRUPT (record loud):** `CUBECL_WGPU_MAX_PENDING_WRITES=4096` produced **32/32 all-zero walk ids** from the identical command (A: a coherent sentence; B: `[0,0,0,...]`). This is the fork's own #1120 corruption class — lifting the 64-write cap lets staging buffers recycle before GPU copies complete and corrupts the decode path. **MAX_PENDING_WRITES is a CORRECTNESS knob in this forward, never a performance knob; the 64 default is load-bearing and must never be lifted.** (The pp512 medians read normal — the corruption manifests in decode-path state, shape undiagnosed here; the refusal does not need the diagnosis.)

**G2 (performance): NEGATIVE / refuted at the mechanism level by arm D.** Arm D's counters (two independent clean runs, 2042 writes/pass):
- **WRITE_POLL count = 2 per pass** (~0.7–0.8 s total = **0.3–0.5% of wall**) — NOT the predicted ~32 (2042/64). The hypothesis's cadence premise is false: the 32-task flush (`flush_inner`) resets `pending_write_count` before writes accumulate to 64, so the write-flush fires as a rare backstop, not a per-64-writes serializer. There is no drain bubble to remove.
- **The actual wall: REGULATE = 4 blocks × ~20.3 s = 81.2 s = 49.4% of the 192.8 s pass** (FLUSH 81.3 s total is REGULATE-dominated). The 512-task cap pacing waits drain GENUINELY QUEUED WORK — the GPU is slow at executing the tasks (~40 ms/task-class at the serving posture vs amo's µs-class), not the host at dispatching them. Encode-bound share 0.0%; GPU-paced share 44–50%. This pins the absolute layer on **T1 candidates (b)/(c): the Metal/AGX per-dispatch execution cost on M3 Max** — the hunt leaves the host cadence plane entirely.
- Arms B/C confirm no positive: B corrupt (excluded), C median 2 tok/s (load-contaminated; a >=+10% positive was already impossible with the drain share at 0.5%). Arm A median 3 tok/s (passes 173.9/215.7/171.2 s).

**Latch disposition:** `CUBECL_WGPU_WRITE_FLUSH_NOWAIT` stays in the fork **default-off byte-identical (G4 held), PROMOTE-ONLY** — safe (G1) but pointless (0.5% share); a future lane may delete it or keep it as a cheap diagnostic axis. No RuntimeOptions plumb (the 1217-style promotion is dead with the hypothesis).

## What this pins for the issue

1. The write-flush drain lane is CLOSED negative — the host-side cadence plane (tasks_max / pending_writes / write-flush) is fully exonerated as the absolute layer (T2b + this record).
2. The absolute layer is GPU EXECUTION throughput on AGX M3 Max: REGULATE drains 512-task windows at ~20.3 s/block where amo drains µs-fast. Next lane: T1 candidate (b)/(c) instrumentation — per-CB/per-dispatch execution cost via `sample(1)`-class profiling of the armed forward (the vendored fork's write/submit sites are already micro-instrumented), targeting WHY 512 queued tasks take 20 s to retire at ctx 24576 on this box. The posture law (ctx 4096 mapped minimum) stands.
3. The corruption discovery (#1120 class) is a standing safety note: any future lane treating MAX_PENDING_WRITES as tunable will corrupt the model silently. Recorded here + on the issue.

Raw runs: `/tmp/i1247/t3f2_arm{D,A,B,C}_*.out` + `/tmp/i1247/t3f2_prov_arm*.txt` (post-reboot dir; the pre-reboot 04:0x staging runs are gone — arm D was re-run fresh in-record, two reads). Session: zed-33fc5329@m3, 1795984438.
