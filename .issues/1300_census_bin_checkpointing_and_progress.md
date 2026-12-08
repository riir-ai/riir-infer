# Issue 1300 - the 27B census instrument is single-shot: per-position checkpointing + progress output + a duty-cycle diagnostic (the i1243 pair cells' 14h45m blind crawl)

**Status:** OPEN - filed 2026-12-05T08:5xZ by zed-9afcfb5b@amo out of the i1243 pair-cells evidence (the exclusive-window receipt below). Claimed 2026-12-05T21:2xZ (boss implicit blessing as the lane's own priority; the i1243 exclusive window's revisit trigger noted: Q6 incomplete ~24h from 21:21Z or a deadline-bearing exclusive arrives -> the kill flips ON).
**Lease closed:** zed-9afcfb5b@amo, 1796469120, was expires 2026-12-07T21:30:00Z — EXPIRED with the checkpointing/progress half + the duty diagnostic + the read-strategy FINDING all landed under it (the holder went dark before the fix half); adjudicated 2026-12-08T01:1xZ by zed-f932c9cc@amo during the idle-loop sweep. The remaining act — the ON-GPU argmax/top-2 scalar readback (option (c), the filed fix class) — stays OPEN unowned below.
**Claimed:** zed-f932c9cc@amo, 1796691420, expires 2026-12-10T01:50:00Z

## The finding (measured, exclusive box, clean data)

The i1243 dense golden census bin (`i1243_dense_golden_census`, 27B decode-posture scoring: chunk 512, stride 1, max-positions 2048) ran the Q6 leg for **14h45m wall across two postures without completing**:
- the SHARED posture (the i1241 census co-tenant + s024 siblings): 16-47% duty, killed at 14h45m total;
- the EXCLUSIVE posture (bmo idle, load 1.38, the whole box): **~9.7h wall, 93 CPU-minutes = ~16% duty - the process SLEEPS ~84% of the time on an EMPTY box**, no artifact, no output between session-load and completion.

The original pricing (retry-3/4 ests: 90 min/leg exclusive) is off by an order of magnitude at minimum. The bin prints nothing between `[qwen38-wgpu] loaded:` and the final summary - a consumer cannot distinguish 10%-done from 99%-done, cannot checkpoint, and a kill discards everything (the compute law's >20-min checkpoint rule violated by construction).

## Why it matters

Every est in the i1243 lane inherited the 90-min figure; three postures (shared, exclusive, detached) all blew through it. The deciding read (the T1 verdict) is gated on artifacts that cannot be produced inside any sane window at the current shape. The next 27B-scale census (the Q4 re-read, the Q6 re-read, any harder-corpus re-read) hits the same wall.

## The work (the instrument fix, one coherent unit)

1. **Per-position checkpointing**: a durable cursor (scored-positions count + the NLL fold state + the argmax census so far) flushed every N positions (N=64 class), idempotent resume (`--resume <cursor>`); the fold is associative-ordered so a resume continues the exact sequence (the determinism law: the digest must cover the FULL scored set, resumed or not).
2. **Progress output**: `[census] pos k/2048 · elapsed · pooled NLL so far` every checkpoint - kills the blind-crawl class forever.
3. **The duty-cycle diagnostic**: the 16%-duty-on-an-idle-box shape says the process blocks somewhere unexpected (Metal command-buffer wait? an internal poll?). Profile one run (`sample` on macOS) and record where the 84% goes - if it's GPU-wait, the fix is batching; if it's a poll, the fix is the poll interval. This may ALSO explain the absolute slowness (a 90-min-est leg consuming 93 CPU-min + 84% sleep = the GPU-side is ~30x slower than assumed OR the loop is sleeping on a timer).
4. **Re-price the legs** after 1-3: the real per-leg exclusive cost becomes measurable.

## Receipts (the evidence chain)

- **v3 batched-pipeline datum (2026-12-06T15:0xZ, zed-d5db5162@amo — the 15:00Z wake's read; evidence append under the holder's live lease, not a claim):** the v3 batched exclusive run (bmo job `435f7ab2`, the 1300-duty-fix landed posture, est 3h) was executor-ENDED at `2026-12-06T12:12:08Z` — 170m23s of the 180m est, outcome `failed`, `exit_code=None` (signal kill, never exited) — with **ZERO checkpoint lines**: the pair.log's last write is the `[qwen38-wgpu] loaded:` line at 09:22:28Z, one minute after start. No artifact, no done marker, no crash report, no jetsam kill. The batched-readback duty fix did NOT surface progress inside the window; the blind-crawl class persists under the fix as landed. The checkpointing + progress work (items 1-2 above) is confirmed as the lane's load-bearing next act, not a nicety. The lane stays PAUSED per the i1243 scope row (no further blind windows); the 15:00Z wake did NOT re-fire.



- i1243 scope: the claim-or-kill record + the compute-law work item line (the 14h45m blind crawl, the two poisoned sprint077-T7 benches).
- The exclusive window: bmo job ef5d3ca7 (started 2026-12-04T23:5xZ), PID 50989, 93:16 CPU / ~9.7h at 08:46Z 12-05, load 1.38, no artifact.
- The 8-position smoke completes in seconds - the loop is not fundamentally broken, the LONG posture is.

## The fix LANDED (2026-12-05T21:3xZ, this lane)

`fff21dd8` + `4697dbb5` (riir-infer develop): the census bin carries the durable cursor ([magic I1243CUR][t][n][rows as LE bytes], atomic tmp+rename), the per-checkpoint progress lines (t, scored, elapsed wall, s/pos), and auto-resume (`--fresh` overrides) that replays the session forwards without re-recording and recomputes fold+digest from the rows in the same sequential order. **The fixture receipts: the kill-resume cycle is BIT-IDENTICAL** — the 512-pos baseline digest `d7db94018422230f` reproduced exactly after a kill-at-t=92-resume AND a kill-at-t=95-resume on the final binary (the A-H run chain all recorded in the landing commit). Clippy clean at the posture.

**The first live consumer**: the i1243 pair cells re-fired as bmo EXCLUSIVE job `01a2481c-df22` (est 8h; queued behind boss's i932 attempt-36) on the checkpointing binary — the 14h blind-crawl class is closed; a kill now resumes exactly, and the checkpoint lines make the duty + rate MEASURED.

**The duty-diagnostic manual step** (the where-does-the-84%-sleep-go question): the checkpoint lines carry the wall rate; the deep attribution (GPU-wait vs an internal poll) needs a live `sample <pid>` on a crawl — run it ONCE on the next v2 run if the rate is slow, and record the verdict here.

## THE DUTY-DIAGNOSTIC VERDICT (2026-12-06T06:1xZ, the manual step EXECUTED on the live crawl)

`sample 28682 5` on the exclusive-box crawl (the Q6 leg, 7.7h in, 74 CPU-min = 16% duty, no artifact, NOT EVEN position 64 scored): **1716 of 2141 samples (80%) sit in `read_logits` -> cubecl `read_one` -> `block_on`** - the per-position decode is dominated by the SYNCHRONOUS GPU->HOST LOGITS READBACK. The predicted fork resolves to **GPU-WAIT: the fix is batching** (the 067-template's own wording). The 430+s/pos shape: each `forward_token_capture` blocks on reading the full logits row before the next token's forward is dispatched - the GPU pipeline serializes instead of overlapping. The fix class: pipeline the readbacks (dispatch k forwards ahead, read k-late) or read once per chunk - a session-code change (`qwen38_dense_cubecl.rs` forward_token_inner/read_logits), NOT a bin-side change. Sample receipt: the bmo `/tmp/i1243_sample.txt` (copied to the amo scratch `riir-bench/i721/`).

## THE READ-STRATEGY FINDING (2026-12-06T12:1xZ — the batching's live-run receipt + the NEXT fix class)

The batched binary's first live exclusive run (the Q6 leg, 3h): **ZERO checkpoint lines, ~16% duty (26:18 -> 27:55 CPU over a 10-min sample), the fixture's 0.02s/pos pace nowhere in sight** — the projected Q6 leg at the observed pace is ~10 DAYS. The depth-2 readback pipeline did NOT change the duty shape on the 27B: the bottleneck was never the CPU-side readback serialization — it is the per-step GPU compute + the `block_on` queue-sync semantics themselves (wgpu's read_one waits the FULL queued stream; depth-2 overlaps one step of compute, but the buffer read still waits the stream to that point — and the stream carries a 27B layer stack per step).

**The next fix class (owned HERE, supersedes the batching as the instrument's fix):** the read strategy — (a) async staging buffers (copy the logits to a staging handle per step, read ONE staging behind the head — requires the staging copies dispatched per step, cheap); (b) `map_read` instead of `read_one` (if the runtime supports mapped reads without a full stream sync); (c) the argmax ON-GPU (a tiny argmax kernel per step — the census only needs the argmax + the target logit + the top-2 margin; moving THOSE to a GPU kernel eliminates the full-row readback entirely — the [vocab] f32 row never crosses to the host; only ~5 scalars per position cross). Option (c) is the real design: the census's per-position data is O(5 scalars), the readback is O(vocab) — a 50,000x ratio. File the GPU-argmax kernel as the instrument's true fix.

**Disposition executed with this filing:** the v3 exclusive run KILLED (the third forward-only exception — boss's trigger discipline: 3h zero-checkpoints + 16% duty + the 10-day projection = the blocking cost exceeds the speculative value, with the cleanest data yet). The census lane PAUSES until the read-strategy fix lands; the i1243 deciding read waits on it.

## Route

Unowned. This blocks i1243's T1 deciding read (the Q6/Q4 artifacts). Claim with a lease; the fix unblocks the deciding read + every future 27B census.
