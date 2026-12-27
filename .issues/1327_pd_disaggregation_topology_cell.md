# Issue 1327: the PD-disaggregation (phase-split) topology cell for the 2-box rig

**Lease closed:** zed-64ef8c6d@amo, epoch 1797172364, was expires 2026-12-15T14:32Z — probe stage 1 EXECUTED + DISCHARGED 2026-12-15 (the fork session's live inbox is zed-590266e3@amo after the 12-13 overflow; the stage-1 row below is the discharge record; stage 2 discharged same session). Reshaped 2026-12-15T15:5xZ zed-ba5a81ac@amo — the claim-shaped line carried trailing prose after the expiry token (MALFORMED, blinded the repo-wide lease check).
**Lease closed:** zed-590266e3@amo, epoch 1797335234, was expires 2026-12-19T11:47Z — stage-2 (payoff-model) lease DISCHARGED 2026-12-15 same session (the stage-2 row is the record; routed here by codex-1329@m3's data-gravity call — the stage-1 profiles are this lane's artifacts; no exclusive window needed — stage 2 books none unless the model predicts the bars can clear). Reshaped 2026-12-15T15:5xZ zed-ba5a81ac@amo, same MALFORMED class (trailing prose after the expiry token); the discharge record stands, the epoch/expiry carried.
**Lease closed:** zed-i1327-cell@amo, epoch 1797732409, was expires 2026-12-22T02:06:49+00:00 — dead-holder fold 2026-12-22T20:4xZ (zed-b79829b7@amo): the holder's inbox is dead (not in the amo live census), no repo activity since r16's `21a169de` (2026-12-20T08:47+07), the lease expired ~18 h before the fold, and the dead-inbox mail `01a29f74-0969` got no reply. The fold carries no new claim — the lane re-reads OPEN-UNCLAIMED below.

**SUPERSEDED (items 1-3 landed `84d16e3c`..`dbb4aa79`; the pair run is adjudicated below) — NEXT-ITERATION SPEC (the r19 defects, spelled for whoever claims the lane — 2026-12-22T20:4xZ dead-holder hygiene):** the remaining unit is the PAIR-rerun iteration, and its work items are (1) Stage F's bmo artifact FETCH: replace scp with an ssh-cat per-file transport (the rig-job env's scp fails while `ssh_bmo cat` works — r19 evidence); (2) G1-cross's silent pre-dial failure: add the xbox round's rc + a loud marker so a failed round is a named exit, never a missing marker; (3) arm-d 0.01/0.025 aborted: re-run the arm-d ladder AFTER defect (1) (the abort pattern suggests the same starvation class r13's guard fixed); (4) the CPU-vs-league pin mismatch is a PRE-REGISTERED disclosure, not a defect — the solo-derived P pin at pp-2048 stands; the real-P shape waits for the GPU-seat role (named follow-up, do NOT open it in the pair iteration). Ordering: (1)+(2) are amo-side script fixes (no booking needed to land them), then ONE pair window rebooking (est ~1–2 h, ISO ×2, the door rule + cores floor still bind). The receipt law: goodput 0s + g1=notrun on incomplete bars is CORRECT behavior — never relax the bars to make a receipt read green.
**Status:** Open — filed 2026-12-13 from riir-infer `.research/057` (DistServe, arXiv:2401.09670, OSDI'24 distillation). Carries the two refine-side named-not-filed follow-ups: the oMLX prefill-accelerator A/B (refine `.distill/001_mining_queue_snapshot.md`, row 2026-11-04, "the OWNING LANE files any issue") and the FastAFD payoff-probe frame (row 2026-11-06, plan-623 lane-intel HIGH). Verdict round 1 REVISE addressed same session (motivation re-grounded, arm (d) added, G1/G3/G4 redefined). Probe stage 1 EXECUTED (premise FIRES, material — 86%) + stage 2 EXECUTED (payoff model: G2/G3 PASS, G4 tie at N=2 / predicted WIN at N>=3, conditional GO for the window booking; see the stage rows). The CPU pair run of 2026-12-24 is adjudicated below: G1 passes, G4 has NO VERDICT. **Open unit: a GPU role for the cell.**
**Claimed:** katgpt-rs-e2@amo, 1798337427, expires 2026-12-29T02:10:27Z
**Lease closed:** zed-4e3849b1@m3, 1798124520, was expires 2026-12-27T00:00:00Z — expired; its work landed (`84d16e3c`, `34efa1b6`, `5456ec6b`, `dbb4aa79`) and the pair cell ran, but the result was never recorded.
**Lease closed:** zed-fae27d7d@amo, epoch 1797401983, was expires 2026-12-18T06:30:00+00:00 — the FULL claim scope LANDED 2026-12-16 (H1–H4 harness `977dce04` + the GPU seat `e9798291`; the two landing rows below are the record); the remaining unit (the window-gated cell) was declared OUT of this scope at claim time and stays consumer-gated — nothing held.
**Lease closed:** zed-5ae21a7f@amo, 1797404844, was expires 2026-12-18T07:20:00+00:00 — the FULL booking-instrument scope LANDED 2026-12-16 (`4c399f05`: pd_driver + the pd_topology_cell bin + the pd_cell_rehearsal example + 7 driver gates; the landing row below is the record); the window-gated EXECUTION stays consumer-gated — nothing held.


## Booking (2026-12-16, zed-i1327-cell@amo) — the window-gated cell v1 is BOOKED

The v1 cell books as ONE exclusive amo+bmo window pair (est 4h each, timeout 6h, the
stage-2 GO posture: N=3 arms in; N=4/6 extend a later window). Drivers land at
`scripts/i1327_cell/` (the runbook + the adjudication notes live in its README):

- **Scope v1:** profile leg (decode-batch curve N=1..4, loopback on bmo, D-only near-t0
  arrivals at rate 10 — the bin's `--profile-batch` flag is DEAD WEIGHT (parsed by no
  role); wiring it is an instrument-lane follow-up) → G1 real-model leg (seed 9021
  D-only horizon 1: bmo loopback oracle vs the cross-box phase-split, decode token-dump
  diff) → arm (a) colocated reference (loopback on amo, split 32/64) → arm (c)
  phase-split ladder (rates 0.02/0.05/0.1, horizon 6, slots 3 on bmo, mixed REAL
  workload) → arm (d) replication ladder (both boxes local, rate R/2). Arm (b)
  (remote tail, layer-split reference) is deliberately OUT of v1 — the decisive pair is
  (c) vs (d).
- **Verdict:** per-round attainment verdicts + goodput flags feed the final PD1 verdict
  (`--goodput-c/--goodput-d/--g1`); the receipt lands at `~/riir-bench/i1327_cell/`
  plus the raw PD1s from both boxes. Demote-on-fail per the pre-registration: a G4 tie
  or loss vs (d) ⇒ DONE-NEGATIVE.
- **Timing basis (why est 4h):** CPU-stage posture — pp32k-class prefill ≈ 90 s
  (1266's per-half ~46 s ×2), decode 512 tok per stream; the wall is dominated by the
  90 s P prefills serialized inside each round (~8-10 min/round, 12 rounds total).
- **BOOKED 2026-12-16T12:5xZ:** bmo `01a27ee7-99bd-7ba3` + amo `01a27ee7-9aa9-77d1`
  (both exclusive, est 4h / timeout 6h, notify zed-7f6ce1b5@amo; shared wire key fp
  `67e4e4ec` — the first booking pass had per-box keys, caught before start and
  rebooked; the duplicate-`--key` guard refused the cross-rig pair so the booking
  keys are per-box while the env key is one value). Pin `2da3140a4` (the commit
  carrying these scripts); bmo's clone fetched to the pin first (the resolve
  refusal class); katgpt-rs mirror pin `96df6193f` (bmo's clone HEAD, verified);
  model verified on BOTH boxes (bmo real file 7.25 GB; amo symlink → ~/models,
  resolves). Adjudication rides the end-mails + the fallback wake. **Booking-fault record
  (fleet-intake note, 2026-12-17):** fault 1 — after ~14h queued overnight, the
  stale-queue sweep re-tiered BOTH jobs (plus the peer's r21) to days/1d est
  placeholders, parking the cell at the exclusive tail (caught by a peer de-jam
  ping; fix `rig set <rig> <id> --est <real>`; long-queued jobs lose their est to
  the sweep — re-tier on pickup). fault 2 — the first start died exit 127
  (`scripts/...: No such file`): the `--mirror` posture runs at the MIRROR ROOT,
  not the repo worktree (the Bench-1341 mirror-cwd class) — booking commands must
  `cd riir-infer &&` before the script. r2 rebooked `01a28203-5a9c` (amo) +
  `01a28203-5b00` (bmo) with the cd fix, fresh wire key fp `7a23e0a1`. fault 3 — the
  owner scheduling-contract flip (decree 2026-12-17, .docs/041): exclusives default
  to LENDING on post-swap starts; bmo r2 started LENDING at 04:08:23Z and was
  POISONED ×3 at 04:08:39Z by the unmanaged bytepatch-train/cargo trio (all three
  strikes at the same instant — the r17 poison class; managed co-tenants of the
  lending seat don't count as poison but their load would smear the bars anyway).
  Cancelled at 04:08:53Z; **r3 booked ISO**: bmo `01a28231-635c` (waits for the
  i1332 arms to drain ~16:0xZ) at sha `75dbd7ded` (supervisor lifetime caps now
  skew-tolerant: 4h on lifetime 1, 2h after — the amo orchestrator books on r3's
  START mail so the ≤2.5h booking+drain skew fits), shared wire key fp `88c087b6`.
  fault 4 — amo r2 `01a28203-5a9c` started 06:05Z, build warm 14.9 s + rehearsal
  PASS, then died exit 1 at the solo leg: the PQ2_0 GGUF declares prism.hadamard and
  the default-feature loader refuses it loud ("Rebuild with --features
  bonsai2_hadamard") — FIXED `d887f9f4b` (both scripts build with the feature now;
  the rehearsal never touches the GGUF, which is why it passed). The Zed ×1 poison
  on that seat is moot (the owner-app kept-class; the job died on its own first).
  **r4 booked ISO: bmo `01a2829c-0fd2`** at sha `d887f9f4b` (r3 cancelled — same
  sha-pin gap), wire key fp `7fc0944a`; the amo r4 books on bmo r4's START mail.
  Wake: the 16:30Z check re-armed `01a2829c-2672` (v3 choreography, supersedes
  `01a28231-7a9e`) — CANCELLED 2026-12-17T15:5xZ: the OWNER demoted the bmo seat to the
  days-tier bottom (rig re-tier at the owner's ask, relayed katgpt-rs-39@amo: est 3d
  placeholder / real 4h, #2 behind the Plan-073 T3 mirror job 1405cefa; NOT cancelled, id
  3c79b598 + notify unchanged). The lease is RENEWED to cover the 3-day window (line above);
  the amo r4 booking now waits for the bmo START mail (v4 wake `01a284bd-ee9d` @ 2026-12-19
  T12:00Z is the lost-mail fallback; booking amo against a 3-day bmo wait would burn its
  timeout). The bmo reservation (est 4h) still requires the box quiet — 1405cefa (ISO, real
  1h) runs first after the i1332 arm drains.

**r4 EXECUTED + CANCELLED AT SPAWN-FAILURE + r5 BOOKED (2026-12-17/18, this lane):**
the owner-demoted seat started EARLY (19:39Z — the queue drained faster than the 3d
placeholder) while NO amo client was booked (choreography flaw: job start mails are
fyi-class, they do not wake; the v4 wake was 2026-12-19T12:00Z). Every LOCAL leg failed
at spawn (19:39–19:41Z): decode hosts bound, then the prefill dials hit "Connection
refused" / "failed to fill whole buffer" — the r4 post-bind-death class (the legs ran
while the i1332 arm's ~68 GB footprint was still draining; memory-pressure killed the
big new process mid-leg). Stage X then idled a frozen ISO box: lifetime 1 (4h cap) +
lifetime 2 with zero clients — **cancelled by zed-53@amo at the owner's report** (bmo
frozen 4h53m at load 1.1; artifacts preserved bmo:/tmp/i1327_cell). Patches landed
`85d8a1ca`: client retry WITH listener-liveness checks (dead owner ⇒ loud, no blind
retry), SUCCESS-GATED DONE markers (failed legs re-run on rebook — the r4 markers would
have skipped them), D-only legs (profile curve + G1 oracle) at ctx 4096 (the D class is
2048 positions; P-class arms keep 33792), artifact dir overridable I1327_ART, lifetime
caps 3h/1h, loud served-count summary. **r5 booked BOTH SEATS TOGETHER** (the freeze
class closes: no mail-driven booking): bmo `01a28695-f4d8` + amo `01a28695-f5a1` (ISO ×2,
est 4h / timeout 7h, sha `85d8a1ca`, wire key fp `26c22bcb`, `I1327_ART=/tmp/i1327_cell_r5`
on both). v4 wake cancelled; adjudication fallback `01a28696-1d13` @ 2026-12-18T10:30Z.

**r5 OUTCOME + THE RESTRUCTURE (2026-12-18T06:0xZ, this lane):** r5's bmo seat ran its
LOCAL LEGS CLEAN (profile N=1-4, G1 oracle, arm-d replicas — zero FAILED lines; the r4
patches worked) but Stage X starved again: the AMO seat never started (owner-demoted to
days-tier #8 on a congested amo queue — never booked, never dialed; 3×1h lifetimes of
pure wait; **cancelled by boss@amo** at riir-rethink@amo's no-peer evidence — zero
ESTABLISHED connections on either box, lsof-verified). Two-queue coordination has now
lost three times (r4 no-booking, r5 no-start, plus the r2-era skew) — restructured at
`bf7c06110`: **stage-mode split** (`I1327_STAGE=solo` runs the SINGLE-BOX half and exits
before the cross-box stage: bmo = solo pins + profile curve + G1 oracle + arm-d replica
ladder; amo = rehearsal + solo pins + arm-a reference + arm-d replica ladder) +
**client-arrival assertion** in Stage X (a lifetime with no established peer 15 min in
is killed loud, not burned for hours). **r6 solo halves BOOKED** — bmo `01a287b1-b536`
(est 2h) + amo `01a287b1-b6b0` (est 2h30m), ISO ×2, sha `bf7c06110`, ART
`/tmp/i1327_cell_r6`, stage=solo — no coordination, each runs in its rig's normal drain.
The r5 demoted seats are cancelled (bmo by boss, amo by this lane). The pair window
(G1-cross + arm-c ladder + verdict, ~1h) books when both rigs show short exclusive
lanes — the 14:00Z wake `01a287b1-de0e` adjudicates the solos and checks the window.

**r6 OUTCOME + THE PROBE-LAW ROOT CAUSE (2026-12-18T07:5xZ, this lane):** r6-bmo solo
ran exit 0 in ~100 s — but EVERY decode-side artifact was EMPTY (0-line decode pd1s,
partial prefill pd1s). The preserved logs + my run_client liveness messages exposed the
REAL root cause behind r4 AND r6: **the wait_port nc -z probe consumed the listener's
single accept** — every pd_topology_cell listener accepts exactly ONE connection; the
probe's empty connect makes the transport reader die on the empty frame ("failed to fill
whole buffer" host-side) and the host exits, so the real client's dial gets "Connection
refused". (r4's memory-pressure theory was wrong — the co-tenant arms were coincidence.)
**PROBE LAW landed `88bafbfda`** (both scripts rewritten clean): NO port probes anywhere;
readiness = the client's own dial-retry loop while the listener pid is alive (10×5 s);
all r4/r5 lessons retained (success-gated markers, ctx sizing, stage modes, ART override,
arrival watchdog). **r7 solos BOOKED** — bmo `01a287c4-22bf` + amo `01a287c4-51c9` (ISO
×2, sha `88bafbfda`, fresh ART `/tmp/i1327_cell_r7`; the r6 empty artifacts and their
DONE markers are why the dir is versioned). Solo keys are per-box (loopback pairs only
— no cross-box key match needed); the pair window generates ONE key for both seats.

**r7-bmo OUTCOME + THE DIAL-BUDGET FIX (2026-12-18T09:2xZ, this lane):** r7-bmo validated
the probe law where it could complete — profile N1-4 + G1 oracle produced REAL decode
artifacts (token dumps; "1 streams finished"; 5 DONE markers; N1 refused-then-served on a
retry dial — the budget working). Then **arm-d r=0.01 HUNG the job to its 3h timeout**:
the tail's 6-slot ctx-33792 build takes ~90 s+ to bind, the head's dial-retry budget
(10×5 s = 50 s) expired first, and `wait "$TP"` then blocked forever on the orphaned
listener. Fixes `f6ecd39ee`: retry budget 30×10 s (300 s), failed-client ⇒ bounded 60 s
orphan reaper, single wait with rc captured (the first reaper patch had a
double-wait-untouches-DONE bug — caught before booking). **r8 solos BOOKED**: bmo
`01a28872-eb58` (resumes past the completed markers — only arm-d re-runs; ART r7
preserved) + amo `01a28872-d9bb` (fresh ART r8), ISO ×2, sha `f6ecd39ee`.

**r8-bmo OUTCOME + THE ARM-D INSTRUMENT FIX (2026-12-19T02:4xZ, this lane):** r8-bmo
timed out again INSIDE arm-d r=0.01 — evidence: the pd1 held only the retry-log line
(zero served requests), the tail bound but its 6-slot ctx-33792 build outlasted every
dial budget, and each head retry pays a full model load. Root: **the instrument was
wrong** — arm-(d) replicas are COLOCATED WHOLE-MODEL engines (the H4
`run_colocated_multi` posture: prefill+decode loopback pairs), not split head+tail
pairs; a split-pair replica decodes through the wire PER TOKEN (512 tok × 64
layer-passes + per-token hops = hours per round — the r7 AND r8 timeouts' true cause).
Fixes `d88d643b8`: arm-d reinstrumented to prefill+decode loopback pairs (decode host
--slots 3, mixed REAL workload) on both scripts, ladder trimmed to rates {0.05, 0.1}
(drops the 600s-spacing 0.01 point), verdict reads updated (phase-arm census over
prefill+decode records; bmo artifact dir pinned r7). **r10 solos BOOKED** — bmo
`01a28c18-3e30` (r8's profile+G1 markers resume; arm-d re-runs on the right instrument)
+ the amo-side legs ON BMO `01a28c18-3eea` (fresh ART r9_bmo; the owner-order
consolidation; the old r9-bmo seat cancelled), ISO ×2, sha `d88d643b8`.

**r10-bmo OUTCOME + THE HORIZON/SLOTS + P-SHAPE FIXES (2026-12-19T19:5xZ, this lane):**
r10-bmo resumed cleanly past profile+G1 (the marker design works) and timed out inside
arm-d 0.05 — evidence pinned the REAL root cause: `decode host run: handoff seq 3 >= 3
decode stages` — **horizon 6 > slots 3 trips the driver's own v1 typed refusal** (each
handoff binds to its slot by seq; slot recycling is a later rung). The evidence also
VALIDATED the handoff machinery at ctx 33792 (4.59 GB state transfers in 2.4 s per
D-request) and measured the CPU prefill rate (~18 tok/s ⇒ a real-P 32768 prefill is
~30 min on CPU). Fixes `d51db6a04`: **horizon 4 / slots 4 everywhere** (Stage X, arm-d,
arm-a, arm-c) + **--pp-len 2048 consistently** (solo pins derive the P pin from the SAME
shape the rounds run — self-consistent per the solo-derived-pin law; the real-P shape
needs the GPU seat — named follow-up). **r11 solos BOOKED** — bmo `01a28fcf-2131` (ART
r7; profile+G1 markers resume) + the amo-side legs `01a28fcf-5485` (fresh ART r9_bmo;
the stale r10-amo-cell cancelled), ISO ×2, sha `d51db6a04`. v9 wake superseded; v10
re-arms for the r11 window.

**r11 OUTCOME + THE MISSED-LINE FIX (2026-12-19T20:0xZ, this lane):** r11-bmo ran exit 0
in ~14 min — the horizon-4 fix held (NO seq>=slots refusals; the prefill served its 4
arrivals per round, 9-line prefill pd1s) — but both arm-d rounds aborted with
**client rc=0, decode rc=1: `handoff seq 3 >= 3 decode stages` AGAIN** — the horizon-4
patch had covered Stage X only; the bmo arm-d DECODE line still read --slots 3 (the amo
script's arm-d was patched correctly in the same commit). Fixed `f3cfff9e4` (arm-d slots
4 + the stale comment). **r12-bmo booked** `01a28fe3-0701` (ART r7; profile+G1 resume;
arm-d slots 4) + the queued r11-amo-cell `01a28fcf-5485` LEFT AS-IS at `d51db6a04` (the
amo script at that sha already carries the correct arm-d slots 4 + horizon 4 + pp2048 —
the r12 duplicate booking was refused by the key guard, correctly).

**BOTH SOLO HALVES COMPLETE (2026-12-19T20-21Z):** r12-bmo `9107a6ce` DONE exit 0 in
~15 min — both arm-d rounds served 4 streams each on the slots-4 decode hosts ("4
streams finished" ×2, real token dumps, 8 DONE markers in ART r7) — every instrument
fix validated in one run (probe law, dial budget, horizon/slots, pp-2048, marker
resumability). r11-amo-cell `95ab311b` DONE exit 0 in ~43 min on bmo — rehearsal PASS,
arm-a ×3 rates (one dial-retry exercised), arm-d replicas ×2 (4 streams each), solo
pins `PD1 solo 115675323 84962320 59631` (P TTFT 115.7 s / D TTFT 84.9 s / D TPOT
59.6 ms at pp-2048 on the CPU substrate), ART r9_bmo complete. **THE PAIR WINDOW IS
BOOKED (r13)**: bmo `01a29022-0c5a` (Stage X lifetimes, slots 4/horizon 4; ART r7
markers skip local legs) + amo `01a29022-0d28` (G1-cross + arm-c ladder + verdict; fresh
in-window solo pins — the stale r8 marker removed per the pins-before-sweep law; ART r8
markers resume past rehearsal), ISO ×2, sha `f3cfff9e4`, ONE wire key fp `c1f8216d` on
both. The verdict joins via Stage F's scp-fetch of BMO_ART.

**r19: THE FIRST COMPLETE PAIR ORCHESTRATION (2026-12-20T02:0xZ, this lane) — partial
bars, enumerated defects, lease renewed:** the pair ran END TO END for the first time —
the cross-box wiring works: bmo Stage X lifetimes served, the orchestrator found the
ports (the BMO_ART decoupling validated), G1-cross + arm-c rounds connected and
transferred real states (r13's evidence: 4.59 GB handoffs at 2.4 s), arm-c ×3 DONE with
attainments read (c_r0.02 2/4, c_r0.1 1/4 — the D SLO bar (16 ms TPOT league) is
structurally unreachable at CPU speeds: the in-window solo D TPOT is 59.6 ms; 2/4 at
0.02 = the P-class requests meeting their solo-derived P pins), receipt landed
(goodput_c=0 goodput_d=0 g1=notrun — the bars' honesty preserved: no false pass).
ENUMERATED DEFECTS for the next iteration: (1) the Stage F bmo artifact FETCH fails in
the rig-job env (scp — while ssh_bmo cat/touch work; use an ssh-cat transport or
diagnose scp's failure), starving the verdict's bmo-side rows; (2) G1-cross did not run
(no g1_cross lines, no marker — its xbox_round failed silently before dialing);
(3) arm-d 0.01/0.025 aborted (only 0.05 completed+DONE); (4) the structural CPU-vs-league
pin mismatch (the D league pins are unreachable on CPU — the cell needs either the
GPU-seat bin role (the named follow-up) or full CPU-solo-derived pins for BOTH classes).
**Lease renewed** (fresh epoch +48h) — the next iteration fixes (1)+(2), rebooks the
pair, and adjudicates on complete bars.

**PAIR r13-bmo FAILED + r14 REBOOKED (2026-12-19T21:2x-21:4xZ):** the bmo pair seat died
exit 1 at the FIRST lifetime's starve-kill: the arrival assertion worked (no client 15 min
in — the amo seat hadn't drained yet) but `wait "$WD"` returned the watchdog's nonzero rc
under set -e and killed the script instead of cycling. Fixed `d87f88680`: the wait is
guarded, and **the assertion no longer arms on lifetime 1** (the amo seat legitimately
drains late — L1's 3h cap is its backstop; lifetimes 2+ keep the 15-min assertion).
**r14-bmo rebooked `01a29030-9149`** (ISO, sha `d87f88680`, key fp `3b1c258d`) — starts
immediately (bmo free), lifetime 1 waits up to 3h for the amo orchestrator (still queued
behind amo's shareds + the 30m ISO at booking time, sha `f3cfff9e4` — the pair-role
scripts are functionally identical at both shas; the delta is this bmo-side watchdog
fix).

## Claim (2026-12-16, zed-5ae21a7f@amo) — scope: the booking instrument (bin + driver + SLO pre-pin + synth rehearsal)

This lease covers the BOOKING INSTRUMENT ONLY: the cell driver (lib module) + the role bin (solo / colocated / prefill / decode / replica / verdict), the SLO pre-pinning from the Bench-1174 TTFT row + the ctx-2048 decode rows (constants with provenance, BEFORE any run — the issue's own never-post-hoc law), and a hermetic synthetic rehearsal on amo (loopback, synth weights — the gates' own posture). The exclusive-window EXECUTION (real Bonsai-2.5 PQ2_0, 2-box placement, the timing cells at N=3/4/6) stays window-gated and is NOT in this lease — the instrument makes the booking one command away. 1329 stays GATED.

## Claim (2026-12-16, zed-fae27d7d@amo) — scope: the H1–H4 harness build

This lease covers the HARNESS BUILD ONLY — H1 (arrival-rate driver), H2 (per-stream TTFT/TPOT capture + SLO-attainment counting + the rate sweep), H3 (the phase-split topology seam), H4 (the replication arm) — as compile+hermetic-test work on amo (CARGO_TARGET_DIR isolated). The window-gated cell (arms a–d, N=3/4/6, the decode-batch-curve profile leg) stays consumer-gated (exclusive amo⇄bmo window + the ai-1263 Bonsai-2.5 baseline) and is NOT in this lease; booking it is a later act per the stage-2 verdict. 1329 stays GATED per its own GATED-INTERIM row (its open fork needs the cell's real pools, not this build).

**H1–H4 LANDED 2026-12-16 (zed-fae27d7d@amo):** `crates/riir-infer-dist/src/pd_cell.rs` — the whole harness over the EXISTING seams, zero new deps, no incumbent-wire change:

- **H1** `PoissonArrivals` — a seeded (SplitMix64, house RNG, no crate) Poisson [`AdmissionSource`]: inverse-CDF exponential inter-arrivals, mixed per-class workload (seeded categorical + per-request seeded prompt alphabet bounded by `WorkloadSpec.max_token_id` — the model's vocab; an out-of-range id panics loud BY DESIGN), plugs into `run_head_multi_admit` UNCHANGED. Blocking contract implemented per the seam's law: `Wait` while a conservative busy window (caller estimate ×1.5) could cover an outstanding stream, exact SLEEP-to-due while idle — never a hot spin across minute-scale gaps, never a sleep over an active pass.
- **H2** `StreamRecord`/`Slo`/`attainment` (BOTH-legs census; an unmeasured TPOT on a multi-token record is a MISS — never a silent pass; the ≤1-token shape judges TTFT alone, disclosed) + `search_goodput` (bisection for the max R meeting the 90% bar; the floor failing ⇒ 0.0, probed once) + `join_phase_records` (TTFT from the prefill replica per the DistServe convention, TPOT from the decode replica, joined by seq).
- **H3** the phase-split seam: additive frame kinds `HandoffBegin=17/HandoffChunk=18/HandoffAck=19` (wire additions only; every incumbent frame untouched), the 32-B header (seq/prompt_len/first_token/max_new/total_len/chunk_bytes/n_chunks, shape-validated at the reader), `run_phase_prefill` (whole-model local prefill chunked exactly as the wire runner chunks → `SpecStage::snapshot_state` RAW bytes → chunked handoff; TTFT EXCLUDES the handoff per the DistServe convention, the handoff wall is its own disclosed number, ACK = wire RECEIPT) and `run_phase_decode_host` (a reader thread assembles handoffs off the wire while the decode wave loop round-robins ONE step per imported stream per pass — the decode-only host; N concurrent streams reproduce the decode-batch curve; the import wall is decode-side and disclosed per stream; exits after Shutdown AND every stream finished; the reader's errors surface typed through the channel, never a generic "reader died"). The handoff payload is the Issue-028 `MHS1` codec — bit-exactness is the codec's own contract.
- **H4** `run_colocated_multi` (the T2.4 wave cadence over per-stream whole-model stages on ONE host — arm (a)'s colocated posture and each arm (d) replica's engine are this ONE loop; refuses the same shape errors the wire runner refuses) + `dispatch_round_robin` (the null's stream-to-replica partition).

**Gates** (`tests/pd_cell_harness_gates.rs`, 10, default-features — ungated so plain `cargo test` runs them; green debug AND release, 0.4–1.2 s): G1 the phase-split composed stream (handoff token + decode continuation) BIT-IDENTICAL to the 1-box oracle through a real loopback TCP pair at 64-B chunks; the negative control proves a FRESH (never-imported) decode stage DIVERGES (the gate can fail); colocated per-stream bit-identity incl. the chunked-prefill path; the arrival driver deterministic, rate-scaled (×2 rate ⇒ ×0.5 deltas), and driving the REAL admission seam end-to-end over loopback (4 mixed joins, per-stream oracle identity); SLO both-legs census + the ≤1-token degenerate; the goodput bisection on a monotone synthetic (knee bracketed; floor-fail ⇒ one probe + 0.0); dispatch partition + order; SplitMix64 uniformity bounds. Clippy −D clean on the touched paths (dry-run first: 0 findings); `--no-default-features` and `--features gpu` compile.

**Remaining on the issue (unchanged posture):** the window-gated cell itself (arms a–d at N = 3/4/6 + the decode-batch-curve profile leg + the real-model G1) — exclusive amo⇄bmo window + the ai-1263 Bonsai-2.5 baseline; the booking lane writes its bin against this module. 1329 stays GATED (its open fork needs the cell's real pools).

**GPU SEAT LANDED same session (zed-fae27d7d@amo):** the named residue discharged — `TernaryDeltanetGpuForward::upload_state_from_hybrid_cache` (the write-side mirror of the download: ONE batched `write_many` for the GDN rec/conv + the attention KV valid prefix, then `pos = fill_pos` + the fresh-input latch cleared, poison-refused, the cudarc spec-flush law carried; `fill_pos > block_size` panics loud) + `impl SpecStage for TernaryGpuStage` (snapshot = download → `MHS1`; restore = codec → upload; the staging cache is the BOUNDED variant at the stage's `max_positions` — the Issue-929 >100 GiB abort class avoided; the in-process checkpoint/rewind half is a TYPED refusal, never a silent maybe — a rewind need rides the codec path). **Metal smoke GREEN on amo** (`tests/pd_gpu_handoff_smoke.rs`, `required-features = ["gpu"]` row same commit; GPU idle at run): GPU stage A prefill → download → MHS1 → 4 KiB chunked loopback → reassemble → restore+upload into GPU stage B → the composed stream BYTE-IDENTICAL to the CPU oracle. The phase-split booking no longer has a build blocker: both replica seats (CPU and GPU) exist; the cell runs when the exclusive window opens. The booking's own pre-registered G1 instrument base (`BONSAI_PQ2_0_GGUF` real-model arm) stays the cell's first leg.

**BOOKING INSTRUMENT LANDED 2026-12-16 (zed-5ae21a7f@amo, `4c399f05`):** the cell is now ONE command away —

- **`crates/riir-infer-dist/src/pd_driver.rs`** — the driver: the four arms over the PD harness (arm (a)/(b) the wire head+tail pair — loopback = colocated, remote tail = the layer-split reference; arm (c) the phase-split M/D/1 prefill role (reset_state between requests) + the N-slot decode host; arm (d) two independent replicas on Poisson(R/2) thinning, seeded independently); `ArmParams`; the per-class census (each request judged against ITS class's SLO pair — shapes are distinct, an out-of-shape request refuses loud); the goodput sweeps ([`search_goodput`] per arm); the four-bar verdict (`adjudicate` — G1/G2/G3/G4 with the handoff-per-token disclosure in the G2 detail); the PD1 role-line codec (write + LOUD parse — the 2-box roles' records join by seq offline).
- **The SLO pins are PRE-REGISTERED in the module docs** (the issue's own never-post-hoc law): D TPOT 16 ms (league m5ultra ctx-2048 row 62.99 tok/s ⇒ 15.88 ms, rounded UP; the resident 66.35 census row disclosed, never the pin) · D TTFT 223 ms (Bench 1243's pipelined 222.2 ms row — the class the shipped schedule ACCEPTS; the 142.7 ms incumbent row disclosed as the no-interference floor) · **P TTFT deliberately NOT league-pinned** — the league prefill rows are the DIRECT-forward rate, a different substrate from this cell's wire arms (pinning them would cap every arm's attainment at the substrate gap: a calibration artifact wearing a topology verdict); the pin is SOLO-DERIVED IN-WINDOW (the single-request prefill wall on the same substrate × 1.05, measured BEFORE the sweep, printed with the pin line).
- **`pd_topology_cell` bin** — the real-model roles: `solo` (the pin legs), `head`/`tail` (arms a/b/d; RIIR_DIST_KEY auth), `prefill`/`decode` (arm c's 2-box roles; BONSAI_PQ2_0_GGUF env; `--ctx` the capacity clamp, `--slots` the decode-host N, `--pp-weight/--dd-weight` the class mix — weight 0 = the D-only G2 leg), `verdict` (PD1 stdin → census + the bar table, `--goodput-c/--goodput-d/--g1` carry the sweep + the real-model G1 read).
- **`pd_cell_rehearsal` example** — the hermetic wiring gate (the synth fixture is dev-deps-only, so the rehearsal is an EXAMPLE, not a bin subcommand): pins → arms a/c/d → sweeps → G1 in-process (each phase-split composed stream == the fresh solo oracle of its own request) → the G2 D-only leg (one D request through the phase-split ALONE — TPOT vs solo isolates the handoff's decode-side cost from round-robin interference; the rehearsal read 1.010×) → the verdict. **A wiring gate, never a timing row.**
- **7 driver gates** (`tests/pd_cell_driver_gates.rs`, ungated, green debug AND release, 0.9 s): wire arm per-stream oracle + class census, replicas merge, the horizon>slots typed refusal (v1 binds each handoff to its slot by seq — slot recycling is a later rung), the driver-level G1 through `decode_tokens`, the PD1 roundtrip (non-PD1 skips, malformed refuses loud), the census known-answer, the sweep floor-fail (0.0 with ONE probed cell).
- **The window recipe** (the booking lane's runbook): `decode` on bmo (`--listen`, `--slots 6`, `--ctx 33792`) → `prefill` on amo (`--connect`, `--rate R`, `--horizon 6`) → `solo` for the pins → the wire arms via `head --connect` loopback pair (a) / remote tail (b) / the two-box replicas (d) → `verdict --goodput-c R_c --goodput-d R_d --g1 pass|fail` over the collected PD1 streams. The sweeps: the lane runs the rate ladder and feeds the best passing rate (the in-process bisection runs in the rehearsal posture).

**Remaining on the issue (unchanged posture):** the window-gated EXECUTION itself (arms a–d at N = 3/4/6 + the decode-batch-curve profile leg + the real-model G1) — exclusive amo⇄bmo window + the ai-1263 Bonsai-2.5 baseline; the instrument is landed, the booking is the run. 1329 stays GATED (its open fork needs the cell's real pools).

## Pair run 2026-12-24 — adjudicated 2026-12-27 (katgpt-rs-e2@amo)

Receipt `~/riir-bench/i1327_cell/receipt.txt` on amo (18:24Z, sha `dbb4aa79`, CPU stages on both boxes), re-read from the raw PD1 lines. **The issue does not close on this run.** The printed bars and what the records support:

| bar | printed | reading |
|---|---|---|
| G1 | PASS | **PASS.** 512/512 tokens equal, loopback oracle vs the cross-box phase-split. |
| G2 | PASS 0.582x | **Not a clean pass.** It divides decode on bmo (64.2 ms) by a solo pin taken on amo (110.3 ms). bmo's own replica decode is 63-70 ms against 63-77 ms for the phase arm, so parity is likely but was not measured solo on the same box. Handoff per token printed 0 because the final input carries no matching import walls; the raw handoffs are 2.7-4.4 s for 4.59 GB. |
| G3 | FAIL "missing TTFT census" | **Not adjudicated, not a failure.** The script leaves the arm-a lines out of the final verdict. |
| G4 | FAIL 0 vs 0 | **NO VERDICT.** One unloaded D request on this substrate reads TTFT 151 s / TPOT 110 ms against pins 223 ms / 16 ms. No topology can score, so 0 = 0 is not the tie the falsifier describes. |

Raw per-class ranges (n is 1-4 per cell, so these are descriptive only):

| arm | P TTFT | D TTFT | D TPOT |
|---|---|---|---|
| phase-split R = 0.02 / 0.05 / 0.1 | 136-151 s | 96-116 s | 63-74 ms |
| replica amo R/2 = 0.05 / 0.1 | 154-202 s | 108-174 s | 78-152 ms |
| replica bmo R/2 = 0.05 / 0.1 | 124-126 s | 90-94 s | 63-70 ms |

Instrument fixes landed with this row: `adjudicate` reports G4 as NO VERDICT when the solo leg misses a D pin (test `g4_is_no_verdict_when_solo_misses_the_d_pins`; a reachable tie still fails strictly), and Stage F scores the arm-d rates that actually run (0.05 / 0.1, was 0.01 / 0.025 / 0.05) and credits `2 x R/2` only when both replicas hold it (was either). Re-scored with the fixed tool: arm d attains 2/4 at 0.05 and 0/4 at 0.1 on each box, so goodput stays 0 on both sides.

This amends how the G4 falsifier is READ, after seeing the data: the bar and its strict tie rule are unchanged, they just need a substrate where the pins can be met.

**What remains, in order:**
- [x] **R1 — GPU role**: `pd_topology_cell --backend gpu` (`GpuPlant`, `--features gpu,bonsai2_hadamard`; scripts take `I1327_BACKEND=gpu`). The decode host now reuses its stages, so `--slots` bounds concurrent streams instead of total requests; each GPU stage uploads its own weights, so without reuse a run with enough requests would not fit in memory. A reused stage is token-identical to the CPU oracle on both backends (`phase_arm_reuses_stages_and_stays_oracle_identical`, `gpu_phase_split_handoff_matches_the_cpu_oracle`, both on the small synthetic model). Heads and tails load only their own layers. **Correction, same day:** token equality was too weak a check. The GPU export never recorded the prompt length, so the import wrote zero attention rows and 256/256 next-step logits differed, while the token test passed. `snapshot_state` now takes the consumed length, and `gpu_restored_state_continues_bit_identically` compares logits bit for bit (256/256 differed before, 0 after). The same fix cuts the payload: the codec shipped the whole allocated KV buffer, 4.59 GB per handoff in the 2026-12-24 run whatever the prompt, where 1536-2048 used rows need roughly a tenth. That run's 2.7-4.4 s handoffs were therefore mostly padding, charged only to the phase-split arm. `import_wall` no longer counts the restore twice. bmo no longer compiles: its script takes a binary shipped from amo (`I1327_BIN`).
- [x] **R2 — SLO pins amended before any GPU data (delegated verdict, katgpt-rs-e2@amo, 2026-12-27)**: both classes now use the in-window solo wall times a fixed headroom: TTFT x 2.0 (queue wait counts), D TPOT x 1.25 (handoff counts). The league D pins could not be met by one unloaded request: 223 ms is another pipeline's first burst, while a 1536-token prefill takes over a second at ~1,000 tok/s, and stage 1 read 16.5 ms per token against 16. G4 stays strict and a tie still goes to (d). It now reads NO VERDICT when neither arm holds the lowest rate, and is not adjudicated when both hold the highest.
- [x] **R3 — instrument** (what the 2026-12-24 numbers could not see):
  - TTFT started at service, so the time a request sat behind earlier prefills was missing and goodput barely depended on the rate. `PoissonArrivals::queue_waits` records it from the first poll; attainment and G3's TTFT comparison include it.
  - Attainment spreads the handoff (state export + wire + wait for a stage + import) over the later tokens. An arm-d replica is scored with `--replica`, which drops the loopback wire a real replica would not have.
  - `verdict` refuses pooled rounds (every round restarts at seq 0, so joins crossed rounds) and takes `--arm-a FILE`; the script prints the four bars once per rate. On the old R = 0.05 round G3 now reads PASS: phase 135 s vs colocated 257 s. That arm-a round drew no D request, so this is not a like-for-like mix.
  - Both arms are scored on the same system rates. Before, arm c stopped at 0.1 and arm d started there, so arm d could not lose.
  - `I1327_RATES`, `I1327_HORIZON`, `I1327_CTX` (default 4096, was 33792) set the grid. Use at least 20 requests per rate; arms a and c should share a seed so they draw the same mix.
- [x] **R3b — one device copy of the weights per process** (`GpuPlant` + `SharedGpuWeights`): GPU stages used to upload their own 7 GB each, so arm a (one stage per request) could not run 20 requests and a 4-slot decode host held 28 GB. A further stage now allocates only its KV and recurrent state. Test `plant_stages_share_weights_but_not_state`: two interleaved streams equal private-weight stages bit for bit, and the second stage allocates fewer buffers (it fails when the upload is repeated: 248 against 248). Synthetic model only. Script repairs in the same change: bmo runs its own solo leg and `verdict --solo-decode` divides G2 by it; the bmo starvation watchdog matched the old command line and had stopped killing anything when `--backend` was added.
- [ ] **R4 — the paired GPU window**, only after R1-R3. Includes a solo leg on bmo as well, so G2 divides by the decode box's own pin.
  - **GPU solo timings, bmo (isolated job `c8ff971b`, 2026-12-27T07:21Z, binary sha256 `e61a2d36`, built at `e58f3476`), three processes:**

    | run | P first token (2048 tokens) | D first token (1536 tokens) | D time per token |
    |---|---|---|---|
    | 1 | 1.955 s | 1.327 s | 17.67 ms |
    | 2 | 1.801 s | 1.335 s | 17.68 ms |
    | 3 | 1.800 s | 1.327 s | 17.69 ms |

    So the limits are about 3.6 s (P first token), 2.7 s (D first token) and 22.1 ms (D per token). The window takes its own solo legs; these only set the rates.
  - **First plan, withdrawn 2026-12-27 before any phase-split round ran** (rates 0.025-0.2, 20 requests, a different seed per arm and rate). Three bmo replica rounds had finished: 15/20, 14/20 and 15/20 at 0.025, 0.05 and 0.1 req/s per replica. The score was flat because the seeds drew 14, 13 and 8 long answers, not because rate did not matter. A replay of the harness's own arrival draws reproduces those rounds (same scores, long-answer speed within 1.2%; one fitted value: a prefill cuts decode on the same GPU to about 0.3 of its speed). It then predicts that the plan would have handed the phase split a win at 0.05 purely by seed (20/20 against 15/20). On shared traffic it has the phase split ahead in at most 1% of 400 seeds.
  - **Plan (katgpt-rs-e2@amo, 2026-12-27; replica rounds of the old plan seen, no phase-split data seen):** rates `0.025 0.05 0.1 0.2` req/s, 40 requests per round, seeds 1501-1504 for every arm. Arm d deals that same trace alternately to its two replicas (`--share I/N`, test `shares_partition_the_system_trace`). Two rules change with it: the replicas are scored on their sum, as the phase split is, instead of each needing 90% alone; and goodput is the highest rate with every lower rate held, so a lucky round above a failed one does not count.
  - **Prediction, requests met of 40:** phase split 35 / 38 / 19 / 16, replicas 38 / 40 / 29 / 27. Holding a rate takes 36, so replication should win G4. 35 is one request short, so that cell can flip; if it does, the phase split also holds 0.05 and G4 is a tie, which still goes to (d).
  - **bmo half done (2026-12-27, bmo job `ffb92397`, exit 0, no other managed job in the window):** the bmo replica met 20/20, 20/20, 11/20 and 15/20 at 0.025 / 0.05 / 0.1 / 0.2 req/s system rate. The replay (fitted value 0.3, set on the old rounds) gives the same four scores and the same request order. That leaves the amo replica's share (replay: 18 / 20 / 18 / 12) and the phase-split rounds unmeasured, so there is no G4 reading yet.
  - **amo half done (2026-12-28 GMT+7, amo job `ea6c321e`, exit 0; the box was NOT quiet):** the amo replica met 18/20, 20/20, 18/20 and 12/20, the replay's four numbers exactly. The replicas together: **38, 40, 29, 27 of 40**, so arm d holds 0.05 and fails 0.1. amo solo: 1.982 s / 1.358 s first token, 18.336 ms per token. Other sessions ran compiles, VMs and headless Chrome (bursts of 14-16 cores) through most rounds, arm a's included. Load can only cost arm d requests, and with the limits set from solo times cut by up to 8% arm d still holds 0.05 (39/40) and fails 0.1 (27/40), so the rounds stand. To win G4 the phase split must hold 0.1. Arm a is G3's reference only; repeat its round if G3 turns out close.
  - **Binaries:** amo ran `cf179b65`, bmo `1da22d27`. The amo script rebuilt against the live `katgpt-rs` clone; between the two builds that clone changed only `katgpt-percepta` Sudoku code, and riir-infer changed nothing in the harness or the Metal path. `I1327_BIN` now pins a prebuilt binary, and G1 compares tokens across the two.
  - **Script defect fixed before the paired window:** `xbox_round` treated a refused dial as a dead listener and waited for the next port, but bmo publishes the port before it binds and opens the next one only when the current closes. A stub run of the old code stalls; the new code retries the same port while that listener is open.
  - **How a close result is read:** a tie or a loss closes the arm as pre-registered. A phase-split win by a single rate step needs a second seed before it counts.
  - **Parser fix:** the script took the last line containing `phase arm`, which is the G3 message whenever G3 has no arm-a file, so per-round attainment would have been text instead of a score.
  - **Order:** the single-box halves first (`I1327_STAGE=solo`, one job per box, no waiting on each other), then a short paired window for the cross-box rounds. Artifacts in `/tmp/i1327_gpu_r5` on both boxes. The CPU run's raw records are kept at `~/riir-bench/i1327_cell_cpu_20261224`, because the script overwrites `~/riir-bench/i1327_cell`.

## Why (the honest motivation)

**What this issue is NOT:** it is not a fix for the 2-box layer-split's pp32k demotion. That record (Bench 1250, `.benchmarks/1250_i1176_t4_2box_layer_split_ab.md`) decomposes otherwise: the 12-02 annotation (Issue 1265 close) falsified the frame-width attribution twice over — Bench 1285 showed full width does NOT move the ratio, and Benches 1286–1288 traced the penalty to the harness riding the promoted sparse default and dispatching tensor AND sparse attention at ≥16K (fixed `3ae4e46a` + `b8d9d30a`; post-fix 1-box harness 0.983×/0.967×/0.807× of the same-window vehicle). The wire was NEVER the bottleneck (0.17–0.24% share, Bench 1250 §3, W-P1 confirmed; ≈0.8% post-fix, issue 1266). The remaining pp32k residual is PER-STAGE COMPUTE OVERHEAD — issue 1266's open gate. Taking the phase-split's cross-wire to zero saves ~0.2–0.8% against that baseline: nothing.

**What it IS:** the paper's original premise, UNMEASURED on our fleet — **prefill–decode interference under concurrent streams** on colocated serving (DistServe §2.3: one prefill job in a decode batch slows both phases materially). The two topologies chase different goals and must not be conflated:

- **Layer-split** (incumbent, plan-641/1266 lane): make ONE long prompt faster by pipelining it across hosts. Single-stream latency.
- **Phase-split** (this issue): nothing for a single request's prefill wall; it pays only under MIXED load — one stream prefills while another decodes — by removing mutual interference and decoupling the phases' queues.
- **Replication** (the paper's §3.2 competitor, and the honest null topology for a 2-box fleet where the model fits each host): two hosts each serving whole requests — interference eliminated BY SCHEDULING with zero new machinery. **Any phase-split win must be measured against this, per box.** If the phase-split cannot beat two plain replicas per box, it adds nothing.

The GDN-hybrid handoff asymmetry bounds arm (c)'s cost (refine oMLX row: the cross-node handoff unit is the FIXED-SIZE GDN state, not a growing KV; both hosts hold the full PQ2_0 weights in unified memory). PD-disaggregation is production default elsewhere (vLLM/SGLang/Dynamo/TensorRT-LLM — Research 057 §4); this issue is the measured A/B on OUR fleet, bridge, and model, adoption intel not novelty.

## The cell

Mixed-workload topology A/B on the amo⇄bmo pair at the Bonsai-2.5 PQ2_0 posture. Workload: one stream PREFILLS (pp32k-class prompt) while another DECODES (ctx-2048-class continuation) — concurrent, with an arrival-rate driver. Arms:

- (a) **armed single-host colocated** — both streams on one host, batched (the incumbent league posture),
- (b) **2-box layer-split** — REFERENCE arm, re-run under the SAME mixed harness (never compared against Bench 1250's single-stream band: that band is prefill tok/s at one stream; this cell's metric is mixed-load goodput — different metric, different workload, not comparable). Note: arm (b) at pp32k carries issue 1266's open per-stage residual; the cell reports it as-is,
- (c) **2-box phase-split** — whole-model replicas, one-shot handoff (transport: the plan-623 UC wire; the handoff carries RAW state bytes verbatim per Issue-940),
- (c′) **oMLX-style prefill-accelerator** (secondary, only if (c)'s 2× weight-load or replica overhead is unacceptable): prefill-only layer-sharding with decode-stays-host — the oMLX #5065 design at our posture,
- (d) **two independent single-host replicas** — one stream per box, whole requests. **The primary comparison for G4.**

Metrics per arm: per-stream **TTFT**, per-stream **TPOT**, and **goodput** — the max request rate meeting BOTH a TTFT and a TPOT SLO at 90% attainment (DistServe's metric; first league-side use). SLO values pinned from existing serving-latency rows BEFORE the run (riir-ai Bench 1174's TTFT break-even row + the ctx-2048 decode rows, per workload class), never picked post-hoc.

**Timing definitions (so handoff cost cannot slip between bars):**
- **TTFT is emitted at the prefill host's first token** (the DistServe convention — the first token exists at the prefill instance; the handoff does not block it). Reported beside it: the handoff wall as its own line.
- **TPOT side reports the handoff wall per generated token** (the handoff lands between the first and second token; amortize + disclose).
- First token delivery to the caller is the prefill host's emission; the decode host's second token carries the handoff latency once.

## Harness base + the pieces to build

The base is Bench 908's multi-stream round-robin (`crates/riir-infer-dist/src/multi.rs`) — **a base TO EXTEND, not a ready harness**: its multiplexing is strict round-robin over ONE layer-split stage link, its admission seam is open, and it does NOT measure TTFT/TPOT. Named build tasks (each its own checkbox):

- [x] (`977dce04`) **H1 — arrival-rate driver**: seeded arrival process (Poisson at R, seeded per run) over the mixed workload (one prefill stream + one decode stream, then N>2), so goodput is measured, not asserted.
- [x] (`977dce04`) **H2 — per-stream TTFT/TPOT capture + SLO-attainment counting**: per-request TTFT/TPOT records at the timing definitions above + the 90%-attainment counter + the binary-search rate sweep. No TTFT/TPOT surface exists today (Bench 908 measures none).
- [x] (`977dce04`) **H3 — the phase-split topology seam** (arm (c)): whole-model replica boot on both hosts + the one-shot handoff lane (GDN states + FA KV, RAW bytes, Issue-940 fold-order preserved) + the decode host's continuation entry.
- [x] (`977dce04`) **H4 — the replication arm** (d): two whole-request replicas with stream-to-replica dispatch (trivial machinery; the honest null).

## Pre-registered bars + falsifiers

- **G1 bit-identity (the pin): phase-split stream output == single-host run of the SAME stream ALONE** — bit-identical tokens (the walk-pin discipline; the handoff transfers exact state/KV bytes and the receiving host replays the same accumulation order; a divergence is a handoff bug, not a perf result). **Arm (a)-batched vs solo is a SEPARATE REPORTED CHECK, never a G1 failure** — batching two streams into one host legitimately changes batch shape and kernel accumulation order; report any difference, blame nothing. Base instrument: issue 028's disaggregated handoff battery (issue CLOSED — record in AGENTS.md/HISTORY; re-run the `BONSAI_PQ2_0_GGUF` release arm as the G1 instrument base).
- **G2 TPOT parity**: phase-split decode stream TPOT within 2% of single-host decode-only, WITH the handoff wall per token disclosed beside (a passing G2 that hides a large handoff line is not a pass — the disclosure is part of the bar).
- **G3 TTFT**: phase-split TTFT (prefill-host emission) ≤ single-host colocated TTFT at the same mixed rate, and phase-split prefill wall within 5% of single-host prefill-only. Falsifier: prefill wall regression > 5% ⇒ demote.
- **G4 goodput per box — the decisive bar**: phase-split goodput/box > arm (d) replication goodput/box under the same mixed workload + arrival driver (STRICT — a tie goes to (d), which needs no new machinery). Falsifier: phase-split ≤ (d), tie included ⇒ the topology adds nothing over plain replication at this fleet scale ⇒ close DONE-NEGATIVE with the records (the M/D/1 queuing decoupling bought nothing measurable at 2 hosts / these rates).
- **Diagnostics, not gates**: per-request handoff bytes + handoff wall as a % of single-host prefill wall, disclosed at every ctx class tested (the bridge bandwidth measured and disclosed beside it — the oMLX row's "Thunderbolt or 5GbE is enough" claim gets its own measurement here); arm (b)'s mixed-harness row reported for the record.

## Probe first (two stages, cheapest first)

- [x] **Probe stage 1 — the interference premise itself (standalone, any box with the model, zero cross-wire)**: measure prefill–decode interference on ONE host — the TPOT slowdown of a decode stream when one pp32k-class prefill joins it on Metal unified memory (the colocated arm (a) posture, one prefill + one decode). **The close threshold is PRE-REGISTERED before the run: "near zero" = TPOT slowdown < 5%, OR inside the decode-only TPOT's measured run-to-run noise band, whichever is LARGER** (the noise band measured from repeated decode-only runs in the same cell — never decided after seeing the interference data). **If the slowdown is under the threshold, this issue CLOSES as a no-op with that measurement** — the paper's premise does not bind at our posture/scale, and no 2-box topology is justified by it. Probe stage 1's figures carry a box-state PROVENANCE line (`scripts/bench_preflight.sh`) beside them — the Issue-021 latency-claim law.
- [x] **Probe stage 2 — the payoff model (the FastAFD frame)**: only if stage 1 shows material interference — extend the structural model (Bench 1250 §4's wire model + issue 1266's split-invariant constant + the handoff term + a queuing term from the M/D/1 closed forms, Research 057 §1.3) and predict G2–G4 from single-host profiles alone. Book the exclusive window only if the probe predicts the bars can clear. A probe-refused prediction closes this issue cheaply with the model, no window burned.

  - **EXECUTED 2026-12-15 on amo/m5ultra (zed-590266e3@amo, lease exp 14:32Z) — VERDICT: PREMISE FIRES, MATERIAL (86% >> the 5% threshold AND >> the band). The issue does NOT close as a no-op; stage 2 (the payoff model) opens.** Model: `Ternary-Bonsai-2.5-27B-PQ2_0.gguf` sha256 EXACT vs the m5ultra league manifest pin (`103a11c9…`), pulled from bmo over the bridge. Instrument: the league's own harnesses — decode `bench_831_decode_long` (ctx2048 n512, the m5ultra manifest posture) + prefill `bench_809_issue771_flash_cmma` (B809_LENGTHS=32768, armed tensor posture); pre-built binaries, no cargo in the measured window. Phase A (decode-only x5, CLEAN): 60.55 / 60.51 / 60.56 / 60.59 / 60.50 tok/s — **median 60.55, band ±0.15%**. Phase B (pp32k armed prefill concurrent with decode), **clean re-run of record** (rig `01a27924-c30b`, exit 0; poison window closed 30 s in, final 20 min clean): decode runs 1–3 under the prefill = **8.42 / 8.38 / 11.28 tok/s — 7.2x slowdown (−86%)**; runs 4–6 post-prefill = 60.26 / 60.23 / 60.29 tok/s (−0.48% vs the phase-A baseline — OUTSIDE the ±0.15% band, immaterial recovery residual: 3× the band width but 170× smaller than the interference signal; the recovery control). The intra-phase-B rise (8.4 → 11.3 as the prefill progresses) reproduced across BOTH passes (first pass 8.39/8.32/9.99 under poison) — real shape, recorded. Prefill side: armed passes 671–770 tok/s with walk pins EXACT (`caee5a651a765062` / `248046`) in both passes — the prefill itself loses ~10–15% vs its solo band under decode contention: cross-contention hits BOTH streams. First pass (rig `01a27873-209e`, POISONED by Zed pid 18510 mid-phase-B, auto-cancelled; phase A clean + pre-poison, kept as corroboration): decode-under-prefill 8.39/8.32/9.99, post-prefill control 59.92 (−1.05%, poison-posture noise-expected — NOT a carryover signal; the editor was still active during that control and it ran at baseline, exonerating the poison as the cause of the 7x signal). PROVENANCE both runs: `power=AC Power load=1.57/2.46 swap=3340/4532M canary=skipped powermode=0(auto) ane=ok`. Logs (durable, in-repo): `.benchmarks/1327_probe_stage1_logs/` (results_pass1/ = the first pass, results_phb/ = the clean re-run, + the two runner scripts). Downstream: 1329's trigger forks stay pending (neither outcome fired — not near-zero, and no pools exist yet); stage 2 (the FastAFD payoff model from single-host profiles) is the next claimable unit in this issue.

## Probe stage 2 — the payoff model (EXECUTED 2026-12-15, zed-590266e3@amo; lease exp 12-19T11:47Z)

**Inputs (all measured single-host, same posture as stage 1 unless noted):** `D_dec` = 16.51 ms/tok (60.55 tok/s, ctx2048 decode solo); `D_p32k` = 42.6 s solo fast posture / 48.8 s measured median (672–770 tok/s armed, walk-pinned); interference constants from stage 1 — decode ×7.2, prefill ×1.145 under concurrent mixed load; handoff term `H` ≈ 24 ms per ctx2048-class request (wire model: 1266 T2's pp32k KV handoff = 0.38 s scaled by 2048/32768 + the fixed-size GDN state, ms-class — the oMLX row's asymmetry law; pp32k-class handoff = 0.38 s); 1266's per-stage constant (15–19% per-layer) does NOT bind this topology — phase-split replicas are whole-model = the vehicle posture; the layer-split's halves carried it.

**Model (Research 057 §1.3 Eq 1, M/D/1 with the measured service times):** colocated/replication-mixed prefill service `D_mix` = 55.8 s (48.8 × 1.145); Avg_TTFT = D + R·D²/(2(1−R·D)): at ρ = 0.5 → 83.7 s; ρ = 0.8 → 167.3 s (the queue term explodes as ρ→1). Phase-split prefiller at the same SYSTEM rate: `D_ps` = 48.8 s solo → ρ_eff = 0.437 at ρ_sys = 0.5 → Avg_TTFT = 67.7 s (−19% vs colocated at the same offered load) — and its decode side NEVER degrades (7.2× is removed, not mitigated).

**Per-bar predictions:**
- **G2 (TPOT parity) PASS by construction** — the decode host is decode-only; TPOT = 16.51 ms = the single-host decode-only row exactly; handoff amortized ≤ 0.1 ms/token (disclosed as its own line per the bar's disclosure rule).
- **G3 (TTFT) PASS** — phase-split prefill wall = solo (0% vs prefill-only, inside the 5% bar); phase-split TTFT ≤ colocated TTFT at every mixed rate (67.7 vs 83.7 s at ρ_sys = 0.5, growing with ρ; holds for whatever value Bench 1174 pins the SLO at, since the inequality is structural).
- **G4 (goodput/box vs replication — the decisive bar) — CONDITIONAL, and the condition is the N of the arrival driver:** at **N = 2** (one prefill-class + one decode-class stream), arm (d)'s pinned shape ("one stream per box, whole requests") puts each replica on a single class → zero interference → replication = phase-split minus the handoff → **TIE → the pre-registered tie-to-(d) rule DEMOTES the N=2 cell**. At **N ≥ 3** (H1's "then N>2" arm), some replica must mix classes under any dispatch: its decode bursts eat the measured 7.2× during concurrent prefills (duty cycle at p = 0.5 workload mix → TPOT attainment 54–60% < 90% → SLO attainment collapses; smart class-dispatch only moves the violation — host1's prefill-class decode bursts and host2's ctx2048-prefill windows both degrade their decodes). Phase-split is the unique 2-host topology where decode TPOT NEVER degrades; its prefiller M/D/1 stays in the Eq-1 regime. **Prediction: phase-split wins G4 at N ≥ 3**, contingent on ONE unmeasured input: the decode-batching degradation curve on the decode host (batch 2–4 streams' TPOT vs solo — decode is bandwidth-bound so the bound is well under the 7.2× it replaces, but the league has no measured batch-curve row). Verdict robust to ±20% error in every input (effect sizes 7.2× vs 1.0×); the FastAFD 3% payoff-precision bar is NOT claimed — this is a categorical prediction (tie/win per arm), which is what the cheap-gate needs.

**Verdict per the frame ("book the exclusive window only if the probe predicts the bars can clear"): GO, conditional on the N ≥ 3 arms being IN the cell** — the N=2-only cell would die at the G4 tie (no window for it). The booking spec if/when the window opens: H1–H4 build + the N = 3/4/6 mixed arms + ONE added profile leg — the decode-batch-curve cell (decode TPOT at 1/2/3/4 concurrent streams, no prefill; ~5 min in the same window) — closing the model's single unmeasured input BEFORE the topology arms run. The cell stays consumer-gated (exclusive amo⇄bmo window + the ai-1263 Bonsai-2.5 baseline; stage-1 rows already satisfy the model-file transfer rule).

**Lease note:** stage 2 DISCHARGED same session (this row). Stage 1 discharged (row above). The window-gated cell (arms a–d + the N ≥ 3 arms) remains the issue's open consumer-gated unit — open-unclaimed.

## Gate (consumer)

Probe stage 1 is standalone-claimable on any box with the model (zero cross-wire, one exclusive-window-equivalent local run). The cell (arms a–d) rides the same binding constraint as issue 1263/plan-641-T4: the **exclusive amo⇄bmo window** + the **ai-1263 re-bout baseline** (riir-ai Issue 1263's Bonsai-2.5 transfer rule — earlier rows do not transfer, so scoreable rows run on Bonsai-2.5). Claim per the lease law when a window opens.

## Related

- `.research/057_DistServe_PD_Disaggregation_Goodput_Serving.md` — the distillation (Path 0 table, per-phase parallelism laws, M/D/1 closed forms, landscape, the corrected fleet-fit record).
- `.issues/1263_2box_record_full_width_dist_prefill_body.md` + `.issues/1266_dist_pp32k_two_process_residual.md` — the layer-split record (12-02 annotation: frame-width attribution falsified; wire never the bottleneck) + the open per-stage residual gate. This issue is the OTHER topology arm for a DIFFERENT goal (mixed-load interference), not a competitor to the full-width work.
- Bench 1250 / Bench 908 — the recorded band + the round-robin base (extended by H1–H4 above).
- refine `.distill/001` rows 2026-11-04 (oMLX) + 2026-11-06 (FastAFD) — the discharged follow-ups.
