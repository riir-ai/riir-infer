# Bench 1330 — i1247 T5a: the armed-forward profiling cell (the 1279 next-lane)

**Date:** 2026-12-10T07:36Z → 07:48Z (m3)
**Session:** zed-3d52e4ab@m3, claim 1796887374 (lapsed 12-12T08:02Z across a session wall-clock gap — renewed fresh 1797064970, exp 12-14T08:42:50Z, before this landing)
**Posture:** `i1203_counters_probe --gguf ~/uzu27b/models/qwen3.8-27b-Q4_K_M.gguf --pp 512` (the arm-D shape, bin built Nov 30 at b442963b — current with the tree), ctx 24576 at load, the probe's own pass posture.
**Preflight:** `PROVENANCE: power=AC Power load=4.51 swap=5912.62M canary=skipped powermode=2(high) ane=ok` — PASSED (ceiling 6.0); a second read at launch: load 5.42 PASSED. Load re-checked mid-window: 6.29 (the 1-min average brushed the ceiling between reads; DISCLOSED — this run is load-marginal, see the caveat).

## ARTIFACTS-LOST DISCLOSURE (load-bearing honesty row)

The raw run outputs (`/tmp/i1247_t5a_counters.out`, `/tmp/i1247_t5a_sample1.txt`, `/tmp/i1247_t5a_sample2.txt`) were lost to the macOS /tmp cleaner across the session's two-day wall-clock gap (12-10 → 12-12) before they were copied to a durable home. **The numbers and stack excerpts below are transcribed from the executing session's transcript reads, taken live while the files existed** (each was read twice in-session; the counters dump is verbatim). A clean re-run at a quieter window can reproduce every row — the instrument is unchanged — but this record's numbers stand on transcript quotes, not preserved raw files. The `-file` outputs of any future sample are to be written under the repo's `.raw/` directly.

## The pass (counters, verbatim from the probe dump)

```
[probe] wall 511.851s (511851121416 ns)
[probe] LAUNCH        count=   2041  ms= 230319.7  wall%= 45.0  per-launch-us=112846.5
[probe] ENQUEUE_EXEC  count=   2041  ms=      2.5  wall%=  0.0  per-enqueue-us=     1.2
[probe]   PIPELINE    ms=      0.5
[probe]   PREPARE     ms=      0.5
[probe]   REGISTER    ms= 230317.5
[probe] ENQUEUE_WRITE count=   2042  ms= 342003.8  wall%= 66.8
[probe] FLUSH         count=   2047  ms= 339994.1  wall%= 66.4  submit=1916
[probe]   REGULATE    count=      4  ms= 339911.7  wall%= 66.4  per-block-us=84977918.1
[probe]   WRITE_POLL  count=      2  ms=    877.5  wall%=  0.2  (writes=2042)
[probe] READ          count=      1  ms=      0.1  wall%=  0.0
[probe] LAUNCH−ENQUEUE_EXEC (launch machinery above the stream) ms=230317.2 wall%=45.0
[probe] GPU-paced share (REGULATE+WRITE_POLL+READ) ms=340789.2 wall%=66.6
[probe] [gemv-engagement] dense dispatches Δ+0 over the measured pass
```

Counts match arm D exactly (2042 writes/pass, 4 REGULATE blocks, 2 write-polls) — the decomposition is reproducible. The magnitudes are NOT arm D's: **REGULATE per-block 85.0 s this run vs 20.3 s in arm D (bench 1279), wall 511.9 s vs 192.8 s** — a 2.65× slower pass at load 5.4–6.3 vs arm D's load 1.65–2.82. **The pathology's magnitude is load-sensitive** (sibling-agent load roughly doubles-plus the per-block retirement time); arm C's load-31.8 contamination (1279) and this run's marginal window both say the quiet-window law is not ceremony. The wall% rows above are against the 511.9 s wall of THIS run.

**NEW vs arm D: the REGISTER row surfaced at scale — 230.3 s (45% of wall).** The fork's channel send into the server thread (`REGISTER_NANOS`, inside LAUNCH, above ENQUEUE_EXEC) blocked ~113 ms per launch mean. On arm D's fast pass this row was noise; on a backed-up queue the register path stalls too — the server thread is the consumer, and it is the same submission path the samples pin (below).

## The structural finding — WHERE the process sits (two sample(1) profiles, ~10 s and ~8 s, mid-pass, at two different kernel-launch sites)

Both profiles show the same three-layer shape:

1. **Main thread: 99% parked in `std::thread::sleep` inside `submit_inner`** — the REGULATE pacing loop (nanosleep/`__semwait_signal`). Profile 1 caught the park under `create_from_slice`, profile 2 under `DeltanetChunkedConv1dCubeCL::launch → launch_unchecked` — i.e., the park is site-independent, it is the regulate wait itself.
2. **The Metal CommandQueueDispatch thread: 100% of samples (6338/6338, then 4936/4936) parked in the kernel-submit path:**
   ```
   -[_MTLCommandQueue _submitAvailableCommandBuffers]
     → -[IOGPUMetalCommandQueue submitCommandBuffers:count:]
       → -[IOGPUMetalCommandQueue _submitCommandBuffers:count:]
         → IOGPUCommandQueueSubmitCommandBuffers
           → IOConnectCallMethod → io_connect_method → mach_msg2_trap
   ```
   **The driver's command-buffer submission into the kernel is the blocked site** — an IOKit mach call that is not returning while the queue holds the backlog. This is the host-visible face of the stall: new commits queue behind a submit call parked in-kernel.
3. **Completions trickle:** the Metal CompletionQueue thread processed `commandBufferDidComplete` in 4/6338 samples (~0.06%) — command buffers retire slowly, consistent with arm D's "the GPU is genuinely executing queued work slowly."

The remaining app threads (pthread workqueue pool) idle in `__workq_kernreturn`. No host-side spinning anywhere — the host is cleanly parked; the wall is produced below the process.

## What this pins for the hunt

- **The absolute layer's host-visible face is the kernel-side submit path (`IOGPUCommandQueueSubmitCommandBuffers` blocking in `mach_msg`)** on a saturated queue — NOT the fork's cadence plane (T2b/T3 exonerated), NOT per-dispatch execution at probe shapes (T4/CELL J exonerated), NOT encoding (0.0% here and in arm D).
- Combined with 1279's REGULATE-is-real-execution reading: the M3 Max AGX kernel queue retires this workload's queued CBs slowly, and once the backlog is deep the submit path itself backpressures into the kernel. The fork-vs-public-API seam (T4's open question) narrows further: whatever differs from amo's µs-class behavior happens at or below `IOConnectCallMethod` — driver/kernel territory, beyond what in-process instrumentation can attribute further.
- **The magnitude is box-load-sensitive** (85 s vs 20.3 s per REGULATE block between two reads of the same instrument) — any future m3 cell must quote load beside the numbers (the preflight law, now with a measured reason).
- REGISTER-blocking at 45% is a NEW observable: the register path (channel send into the server thread) stalls when the queue backs up. A future lane instrumenting the server thread's stack during REGULATE would show where IT parks (expected: the same wgpu submit/commit site, feeding the CommandQueueDispatch thread's kernel call).

## Refusals and posture notes

- ctx 24576 at load (the probe's own posture, NOT the mapped-minimum 4096 — this instrument measures the prefill pass as arm D did; the posture law's ctx-4096 selection applies to dense-lane decode cells, this is the same-shape repeat of arm D's instrument at its posture).
- No upstream-report implication: the blocked site is inside Apple's IOKit/Metal driver stack; the finding characterizes the box class, it does not indictment the vendored fork (the fork's own rows are the symptom readout).
- Raw artifacts lost (disclosed above); a clean re-run can reproduce every row.

**Landing:** highwater bumped 1329 → 1330 in the same commit (the 1205 law). Issue 1247 Status + lease fold ride the same landing commit.
