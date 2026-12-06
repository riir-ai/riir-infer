# Issue 1300 - the 27B census instrument is single-shot: per-position checkpointing + progress output + a duty-cycle diagnostic (the i1243 pair cells' 14h45m blind crawl)

**Status:** OPEN - filed 2026-12-05T08:5xZ by zed-9afcfb5b@amo out of the i1243 pair-cells evidence (the exclusive-window receipt below). Claimed 2026-12-05T21:2xZ (boss implicit blessing as the lane's own priority; the i1243 exclusive window's revisit trigger noted: Q6 incomplete ~24h from 21:21Z or a deadline-bearing exclusive arrives -> the kill flips ON).
**Claimed:** zed-9afcfb5b@amo, 1796469120, expires 2026-12-07T21:30:00Z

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

- i1243 scope: the claim-or-kill record + the compute-law work item line (the 14h45m blind crawl, the two poisoned sprint077-T7 benches).
- The exclusive window: bmo job ef5d3ca7 (started 2026-12-04T23:5xZ), PID 50989, 93:16 CPU / ~9.7h at 08:46Z 12-05, load 1.38, no artifact.
- The 8-position smoke completes in seconds - the loop is not fundamentally broken, the LONG posture is.

## The fix LANDED (2026-12-05T21:3xZ, this lane)

`fff21dd8` + `4697dbb5` (riir-infer develop): the census bin carries the durable cursor ([magic I1243CUR][t][n][rows as LE bytes], atomic tmp+rename), the per-checkpoint progress lines (t, scored, elapsed wall, s/pos), and auto-resume (`--fresh` overrides) that replays the session forwards without re-recording and recomputes fold+digest from the rows in the same sequential order. **The fixture receipts: the kill-resume cycle is BIT-IDENTICAL** — the 512-pos baseline digest `d7db94018422230f` reproduced exactly after a kill-at-t=92-resume AND a kill-at-t=95-resume on the final binary (the A-H run chain all recorded in the landing commit). Clippy clean at the posture.

**The first live consumer**: the i1243 pair cells re-fired as bmo EXCLUSIVE job `01a2481c-df22` (est 8h; queued behind boss's i932 attempt-36) on the checkpointing binary — the 14h blind-crawl class is closed; a kill now resumes exactly, and the checkpoint lines make the duty + rate MEASURED.

**The duty-diagnostic manual step** (the where-does-the-84%-sleep-go question): the checkpoint lines carry the wall rate; the deep attribution (GPU-wait vs an internal poll) needs a live `sample <pid>` on a crawl — run it ONCE on the next v2 run if the rate is slow, and record the verdict here.

## THE DUTY-DIAGNOSTIC VERDICT (2026-12-06T06:1xZ, the manual step EXECUTED on the live crawl)

`sample 28682 5` on the exclusive-box crawl (the Q6 leg, 7.7h in, 74 CPU-min = 16% duty, no artifact, NOT EVEN position 64 scored): **1716 of 2141 samples (80%) sit in `read_logits` -> cubecl `read_one` -> `block_on`** - the per-position decode is dominated by the SYNCHRONOUS GPU->HOST LOGITS READBACK. The predicted fork resolves to **GPU-WAIT: the fix is batching** (the 067-template's own wording). The 430+s/pos shape: each `forward_token_capture` blocks on reading the full logits row before the next token's forward is dispatched - the GPU pipeline serializes instead of overlapping. The fix class: pipeline the readbacks (dispatch k forwards ahead, read k-late) or read once per chunk - a session-code change (`qwen38_dense_cubecl.rs` forward_token_inner/read_logits), NOT a bin-side change. Sample receipt: the bmo `/tmp/i1243_sample.txt` (copied to the amo scratch `riir-bench/i721/`).

## Route

Unowned. This blocks i1243's T1 deciding read (the Q6/Q4 artifacts). Claim with a lease; the fix unblocks the deciding read + every future 27B census.
