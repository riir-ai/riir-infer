# Bench 1420 — Issue 1263 §9: the C512 confirmation cell

**Status:** DONE 2027-01-01. **The driver printed a typed VOID — a pass is NOT claimed, the one-box default stands, no promotion path opens.** Correctness was fully green (both arms 16/16 tokens identical, KL 0, logits byte-identical across the wire); the run died on the §8 spread rule: four of the four two-box arm medians exceeded MAX_SPREAD 1.05x. The C512-beats-the-pick signal REPLICATED in raw medians (C512 beat W8192 at both lengths and O at 32768), but §8 prices medians of valid cells only and the registration prices no rerun.

Rules: [Plan 641 §9](../.plans/641_i1263_t1_full_width_dist_prefill_design.md) (registration + amendment, unchanged, applied by the driver) over [Plan 641 §8](../.plans/641_i1263_t1_full_width_dist_prefill_design.md). Receipts: `1420_i1263_t4b_c512_confirmation/`.

## Cell

- amo head (job `01a2cf8c-7435`, exit 0, 11:41–14:29 ICT), bmo tail (job `01a2cf82-cd55`, exit 0, ~11:35–14:29 ICT), both Exclusive+pin, TB5 `bridge0`. Bonsai 2.5 27B PQ2_0 (7,253,354,848 B both boxes), split 32 of 64, cold, prefill only. Driver = the Bench 1409 frozen driver (frozen/COMMIT `cd234cef`, diff-identical to the tree), env `T4B_PICK=C512 T4B_ONE_BOX=W4096 T4B_PROJECTED=1.908`.
- Same-binary verification per §9: `dist_stage 16c75319` + `macmon f1d27531` byte-sha-identical on BOTH boxes; `bench_809 781747cc` (amo, the O/V arms). These are the SURVIVING Bench 1409 binaries — §9's "rebuilt from the Bench 1409 commits" satisfied by reuse (disclosed in the issue; a rebuild is not byte-reproducible and would differ from the binary that produced 1409's numbers).
- amo `PROVENANCE: power=AC Power load=4.86 swap=6778.69M canary=skipped powermode=0(auto) ane=ok` (free 64.8 GB at gate)
- bmo `PROVENANCE: power=AC Power load=1.56 swap=65.06M canary=skipped powermode=0(auto) ane=ok` (free 60.2 GB at gate, after a `wait_mem.sh` wrapper polled the cell's own `free_gb()` formula past the i1397 capture's release)
- amo carried **384 tolerated lone housekeeping-daemon blips under 60 s** (Zed, cargo/rustc, seal-view, and the issue-101 seal_* lanes' short-lived test binaries — the recorded macOS spike class, sprint!326 T6 + sprint!346 T5, never poison). All 384 named processes are short test binaries that exited in seconds; no sustained foreign compute ran beside the cell (the gate's own load ceiling 4.86 at launch; macmon 5,581 samples over 48.6 min show a 26.3 W mean GPU duty with no competing GPU consumer).
- bmo's tail rests held GPU 59.8–61.1 C on a ~61.8 C baseline all run (rock stable). amo's legs read 1578–1620 MHz, 77–132 W, 48.3–73.3 C.

## Readings

| arm | 32768 walls (s) | median | tok/s | spread | 16384 walls (s) | median | tok/s | spread |
|---|---|---|---|---|---|---|---|---|
| **C512, two boxes** | 31.353, 33.502, 35.433 | 33.502 | 978.1 | **1.130x** | 21.407, 16.802, 18.616 | 18.616 | 880.1 | **1.274x** |
| W8192, two boxes | 34.057, 37.39, 35.848 | 35.848 | 914.1 | **1.098x** | 17.989, 19.386, 18.718 | 18.718 | 875.3 | **1.078x** |
| O W4096, one box | 36.529, 36.409, 36.327 | 36.409 | 900.0 | 1.006x | 15.846, 15.879, 15.891 | 15.879 | 1031.8 | 1.003x |
| V vehicle, one box | 38.99, 39.04, 39.0 | 39.000 | 840.2 | 1.001x | 17.01, 17.0, 17.01 | 17.010 | 963.2 | 1.001x |

- **Driver verdict (typed, unmodified):** `T4b: VOID (C512@32768 spread 1.130x; W8192@32768 spread 1.098x; C512@16384 spread 1.274x; W8192@16384 spread 1.078x)` — §8's MAX_SPREAD 1.05 covers both lengths, so the whole cell is void before the ratio arithmetic runs.
- **Correctness at 32768: GREEN both arms.** check_C512: 16 tokens identical True, KL 0.000e+00, first token 254; check_W8192: same, KL 0.000e+00. The tail's final logits rows are byte-identical to the head's fetched copies: all four `.f32` files sha256-prefix `a53de17d96e971b8` (head C512/W8192, tail C512/W8192 — the same digest class 1409 recorded, `a53de17d...`). Tail wire on the check legs 6.9e-06 / 4.8e-06 of wall; 0 swapouts on every leg of the run, both boxes.
- **Wire health:** 50/50 pings before every two-box run, 0.318–0.337 ms (bridge0).
- **Both correctness checks preceded the timed schedule** (§9's ordering), one per two-box arm.

## What spread, and what it is not

- The one-box arms are tight (O 1.006x/1.003x, V 1.001x/1.001x) — the box measured stable when it ran alone.
- The two-box arms are loose, and the C512 arm loosest. Decomposing the head's step-timing: the C512 legs' `send` legs are enormous and variable — L16384_r1_C512 head send **10,958 ms of a 21.4 s wall (51.2%)**, per-frame send 342 ms; L32768_r1 149 ms/frame, L32768_r2 187, L32768_r3 215, L16384_r2 349, L16384_r3 469 ms/frame — versus 1409's stable 5.9–6.3 ms/frame and versus this run's own W8192 legs (6.1–6.3 ms/frame every leg, wire 1.0–1.1% at 16384). The tail's `send` is 0.0 ms per-step every leg and its wall is pfwd-dominated (the §9 amendment's tail conditions would PASS unexercised), so the time is genuinely inside the head's send path, not a slow tail.
- The head's send covers the keyed BLAKE3 frame checksum + socket write (1409's decomposition: ~365 ms of loopback-only cost). Here the same 671 MB at 32768 costs 9.5–13.7 s of checksum+write against 1409's ~0.4 s — **~24–34x the 1409 cost of the identical binary on the identical code path.** That is not the cable (the W8192 legs over the same socket are at 1409 cost) and not the frame count (both arms send 512-row frames); it is CPU starvation of the checksum+write thread while the head's forward runs — the same box that pings 0.33 ms.
- amo's state: 6.77 GB swap used at launch (the preflight itself warned `swap used 6778.69M — paging can masquerade as a slow kernel`), 384 tolerated short-lived daemon/test blips through the run, and the issue-101 seal_* lane's binaries cycling. A paging or CPU-contended checksum thread stretches exactly the C512 arms (which send most frames: 64 at 32768, 32 at 16384 — W8192 sends the SAME count, but W8192's head wall is longer, so the share is smaller) — and it explains the 1.27x C512@16384 outlier: its first leg carried 10.96 s of send inside a 21.4 s wall.
- §8's response to contamination is the spread rule, and the spread rule fired. **The registration did not price a rerun, and the close records the miss rather than re-trying under the same conditions** (the same decision class 1409 made when amo carried 324 marks: "kept, not rerun" — but here the contamination is IN the two-box walls, not beside them).

## What the raw medians still say (evidence only, never a pass)

- C512 beat W8192 at both lengths (33.502 vs 35.848 at 32768; 18.616 vs 18.718 at 16384) — the §8 arm-B demote comparison replicates.
- C512's median beat O at 32768 (33.502 vs 36.409 = **1.087x**, nominally past the 1.084 kill bar), and C512's fastest leg (31.353 s) reads 1.161x — but medians of invalid cells price nothing.
- Against 1409's own arms, this run is slower everywhere (1409: C512 20.866 s, O 36.916 s; here: C512 33.502 s, O 36.409 s) — the head-side send inflation touched both two-box arms and O ran ~0.5 s faster while V ran ~1.3 s faster. The C512 degradation is the dominant term.
- 16384 was reported, not deciding: O beat every two-box arm there this run (15.879 s vs 18.6+) — impossible at 1409's wire costs; consistent with the send inflation being length-dependent through the head's own CPU.

## Verdict

- **§9's confirmation: VOID — the split's two-box candidate is NOT confirmed, the one-box default stands, promotion checks are never reached.** The kill bar arithmetic was never reached by the driver (the void short-circuits it); the nominal median ratio 1.087x is recorded above as evidence only.
- The re-open path is unchanged by this run: a NEW §9-class registration (rested window, the spread class controlled — e.g. amo free of swap pressure and daemon churn) would re-run the same driver with fresh projections. Nothing is booked; this lane does not self-authorize a rerun.
- The §9 amendment's three wire conditions were never adjudicated (the driver never reached the wire refusal — tail wire 0.0 every leg; the head-side share was not the refusal this time).
- amo's preflight swap warning (6.78 GB) is the disclosed companion: the next cell on amo should either drop caches/wait for swap to settle or the registration should carry an explicit swap ceiling beside MIN_FREE_GB.

## Cell hygiene (the failures before the run)

Two attempt-1 failures preceded the clean cell, both recorded in the issue: (1) the first tail booking REFUSED at the registered MIN_FREE_GB 60 gate while the i1397 capture held ~47 GB — the gate worked, never lowered; a `wait_mem.sh` wrapper (same `free_gb()` formula) then gated the requeue. (2) That requeue passed its gate but sat listening alone for PEER_LIMIT 1800 s — the head had been booked on a fixed clock wake instead of ON the gate-pass; the tail died on its own TimeoutExpired. Lesson (recorded in the issue): a paired two-box cell's second half must be fired on the first half's actual gate-pass signal, not on a clock. The receipts of both failures stayed out of this record (partial logs only), their full narrative in [.issues/1263](../.issues/1263_2box_record_full_width_dist_prefill_body.md).

## Receipts

`1420_i1263_t4b_c512_confirmation/` — `job_amo.log` + `head/` (readings.json, 24+2 head logs, the four check logits, macmon.tsv) + `tail.jsonl` + `tail/` (job_bmo.log, 14 tail logs, macmon.tsv, the two tail check logits). Job records: amo `01a2cf8c-7435-79c1-ba2d-1f64df43f6d4`, bmo `01a2cf82-cd55-7270-879d-5989aca18024`.

## Provenance

amo `power=AC Power load=4.86 swap=6778.69M canary=skipped powermode=0(auto) ane=ok` · bmo `power=AC Power load=1.56 swap=65.06M canary=skipped powermode=0(auto) ane=ok` · binaries sha-verified in-cell (the driver's shasum step) · driver frozen `cd234cef` self-test PASS · model sha-verified by size both boxes (7,253,354,848 B).
