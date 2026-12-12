# Bench 1331 — i1247 T5b: the server-thread stack + load-clean magnitudes (the T5a follow-up)

**Date:** 2026-12-12T08:50Z → 09:0xZ (m3)
**Session:** zed-3d52e4ab@m3, claim 1797065291, exp 2026-12-14T09:28:11Z (the T5a lease folded at landing `495f3a36`; this is the fresh re-claim, pushed `e5de346d` BEFORE the run — the push is the arbiter; amo's renew-or-fold ping answered in-thread with the renewal pointer)
**Posture:** identical instrument to T5a/arm D (`i1203_counters_probe --gguf ~/uzu27b/models/qwen3.8-27b-Q4_K_M.gguf --pp 512`, bin at b442963b) at a QUIET window.
**Preflight:** `PROVENANCE: power=AC Power load=2.60 swap=1731.31M canary=skipped powermode=2(high) ane=ok` — PASSED; the arm-D load class (1.65–2.82).
**Artifacts:** PRESERVED this time under the repo's `.raw/i1247_t5b/` (`counters.out` + `sample1.txt` — written directly to `.raw/`, never `/tmp`; the T5a /tmp-cleaner lesson applied).

## The T5b question, answered: the server thread's park during REGULATE

The T5a record named the gap: sample1's `DSD-4-0` / `Thread_119723593` stacks went down with the /tmp cleaner, leaving "expected: the same submit site" unverified. This run answers it — **and the expectation was WRONG in the informative direction:**

**The server thread (`DSD-4-0` — `DeviceRunner::start → ChannelService::act_on → WgpuServer::launch → SchedulerMultiStream::register → execute_streams → WgpuStream::flush → SubmissionLoad::regulate → wgpu Device::poll → wgpu_core Device::maintain → wgpu_hal::metal::Device::wait`) parks 100% of samples in:**

```
wgpu_hal::metal::Device::wait
  → parking_lot::Condvar::wait_until_internal
    → __psynch_cvwait
```

**NOT in the kernel-submit path.** The server thread is the CONSUMER of the completion signal: wgpu-hal's Metal `Device::wait` blocks on a condvar that Metal's `commandBufferDidComplete` callback notifies. The CommandQueueDispatch thread — the one parked inside `IOGPUCommandQueueSubmitCommandBuffers → IOConnectCallMethod → mach_msg2_trap` (REPRODUCED here, 100% of samples, same bytes as T5a) — is the SUBMITTER side; its in-kernel block delays the queue's submission, the GPU retires the backlog slowly, completions trickle (CompletionQueueDispatch: 21 samples of 6692 ≈ 0.31%), and the condvar the server thread waits on stays silent. **The full causal chain is now measured end-to-end, every link attributed:**

```
main thread        REGULATE sleep (99%)                    ← fork pacing backpressure
server thread      wgpu-hal Device::wait condvar (100%)    ← completion-signal wait (T5b answer)
CQDispatch thread  IOGPU...SubmitCommandBuffers→mach_msg   ← kernel-side submit block (T5a, reproduced)
CompletionQueue    ~0.3% of samples                        ← completions trickle in
WgpuPoll thread    semaphore_wait_trap (idle)              ← poll thread parked
workq pool         __workq_kernreturn (idle)               ← no host spinning anywhere
```

No host-side defect exists anywhere in the chain — every thread is correctly parked on the layer below it. The wall is produced inside IOKit/kernel + GPU execution; in-process instrumentation is exhausted at this boundary (the instrument law's `sample(1)` + counters is complete; GPU timestamps return zeros on macOS 26+ per gfx-rs #9414).

## Load-clean magnitudes (the second T5b goal) — the load-sensitivity law now has THREE points

| Row | arm D (load 1.65–2.82, bench 1279) | **T5b (load 2.60, this record)** | T5a (load 5.4–6.3, bench 1330) |
|---|---|---|---|
| wall | 192.8 s | **229.8 s** | 511.9 s |
| REGULATE per-block | 20.3 s | **28.0 s** | 85.0 s |
| REGULATE wall% | 49.4% | **48.7%** | 66.4% |
| REGISTER | (noise row) | **54.3 s (23.6%)** | 230.3 s (45.0%) |
| counts (writes/blocks/polls) | 2042/4/2 | **2042/4/2** | 2042/4/2 |

- T5b at the arm-D window reproduces arm D's magnitudes (229.8 s ≈ 192.8 s; 28.0 ≈ 20.3 s per block — same class) and arm D's GPU-paced share (~49%). T5a's load-marginal run showed 2.65× wall and 4.2× per-block REGULATE. **Load roughly doubling the sibling-agent backdrop multiplies the stall's magnitude ~3–4×** — the quiet-window law now has a measured curve, not just a rule.
- The REGISTER row scales with load too (noise → 23.6% → 45.0%): it is the same backlog's shadow on the fork's channel-send path (the server thread can't drain the channel while it sits in `Device::wait`).
- Counts are INVARIANT across all three runs (2042 writes, 4 REGULATE blocks, 2 write-polls) — the workload shape is fixed; only the retirement speed moves.

## Verdict for the issue

**T5b DELIVERED. The absolute-layer hunt's in-process attribution is COMPLETE.** The stall's host-visible face (kernel submit block), the server-side wait (completion condvar), the fork's backpressure (REGULATE), and the completion trickle are all measured and mutually consistent across two windows and three runs. What remains below `IOConnectCallMethod` — driver/kernel + GPU execution on M3 Max AGX — is beyond in-process instrumentation by the issue's own instrument law. **Recommended disposition for the next lane: close the absolute-layer hunt as BOX-CLASS with benches 1279 + 1330 + 1331 as the record** (the three-layer chain + the load curve), keeping open only (a) the box-impossible decode-ablate matrix (item 3, unblocked only if the driver class is ever fixed) and (b) any future driver-side macOS update re-test trigger. The posture law (ctx bucket map, load-quote-with-numbers) is permanent standing output of this lane.

## Refusals

- No upstream report: the attribution ends at Apple's IOKit boundary; the fork's rows are symptom readouts, exonerated as causes (T2b/T3/T4 + the fork-vs-public-API delta narrowed to "below IOConnectCallMethod", i.e., not the fork).
- The ctx-24576-at-load posture is this instrument's repeat of arm D (prefill probe); the decode posture law (ctx 4096 mapped minimum) is unchanged and applies to decode cells.

**Landing:** highwater 1330 → 1331 in the same commit (the 1205 law). Issue 1247 Status update + lease fold ride this commit. Artifacts: `.raw/i1247_t5b/{counters.out,sample1.txt}` (untracked, durable).
