# Bench 1409 — Issue 1263 T4b: the two-box prefill cell

**Status:** DONE 2026-12-29. **PASS, a candidate and not a promotion:** W2048 on two boxes is 1.742x the best one-box arm at 32768 (bar 1.084x). The driver printed REFUSED on the wire share; an independent review lifted that ([below](#verdict)). W8192 and the full-width body are demoted for this use. C512, with that body off, was faster than the pick.

Rules: [Plan 641 §8](../.plans/641_i1263_t1_full_width_dist_prefill_design.md), written before any T4b number, unchanged. Receipts: `1409_i1263_t4b_two_box_cell/`.

## Cell

- amo head (job `01a2beb3-5c14`, 10:26 to 12:09 Bangkok), bmo tail (job `01a2bfda-3efb`, 10:38 to 12:09), both isolated exclusive, both exit 0, TB5 `bridge0`. Bonsai 2.5 27B PQ2_0, split 32 of 64, cold, prefill only.
- One `dist_stage` on both boxes, sha256 `16c75319...`. Vehicle `bench_809` sha256 `781747cc...`. Driver `scripts/i1263_t4b_two_box_cell.py` at `cd234cef`.
- amo ran the script under Homebrew python3 3.12.15 inside a held local login, started by the launchd job driver. bmo ran the packaged driver. No source was copied to bmo.
- amo `PROVENANCE: power=AC Power load=4.47 swap=14132.19M canary=skipped powermode=0(auto) ane=unknown`
- bmo `PROVENANCE: power=AC Power load=1.62 swap=1874.69M canary=skipped powermode=0(auto) ane=ok`

## Readings

| arm | 32768 walls (s) | median | tok/s | against O | 16384 walls (s) | median | tok/s | against O |
|---|---|---|---|---|---|---|---|---|
| **P** W2048, two boxes | 21.193, 21.176, 21.243 | 21.193 | 1546.2 | **1.742x** | 9.650, 9.500, 9.414 | 9.500 | 1724.6 | 1.691x |
| B W8192, two boxes | 25.510, 25.501, 25.568 | 25.510 | 1284.5 | 1.447x | 13.072, 12.874, 12.676 | 12.874 | 1272.6 | 1.248x |
| C C512, two boxes | 20.840, 20.901, 20.866 | 20.866 | 1570.4 | 1.769x | 9.218, 9.109, 9.119 | 9.119 | 1796.7 | 1.761x |
| O W4096, one box | 37.133, 36.916, 36.847 | 36.916 | 887.6 | 1.000x | 16.061, 16.105, 16.055 | 16.061 | 1020.1 | 1.000x |
| V vehicle, one box | 40.280, 40.340, 40.430 | 40.340 | 812.3 | 0.915x | 16.950, 17.250, 17.160 | 17.160 | 954.8 | 0.936x |

- **VOID checks:** none fired. Worst spread 1.008x at 32768 and 1.031x at 16384 (limit 1.05x); 0 swapouts in every run on both boxes; every block ran at its arm's width with tensor attention on both stages.
- **Correctness at 32768:** at each width, 16 tokens identical to the one-box run, KL 0. The six final logits rows (per width, one written on bmo and one on amo) are the same bytes, sha256 `a53de17d...` (`logits_sha256.txt`). The logits are the strong evidence. The tokens are weak: the prompt is an arithmetic sequence and the output continues it. Neither was checked at 16384, as registered.
- **Wire health:** 50 of 50 pings before every two-box run, 0.32 to 0.41 ms.
- **LISTEN:** passed. The driver polled the head stage process about every 5 s and found no listening socket.
- **One long rest:** the rest before `L16384_r1_O` hit its 600 s limit at 50.9C, above the target of about 50.1C.

## Why the wire share is above 1%

The head's `send` was 376 to 403 ms per 32768 run (1.48% to 1.91%) and 190 to 198 ms per 16384 run (1.47% to 2.17%). The tail's was about zero. Limit: 1%.

1. **It follows the frames, not a slow tail.** It costs 5.9 to 6.3 ms per 512-row f32 frame (10.49 MB) at every width and both lengths; 32768 sends 64 frames (671 MB), 16384 sends 32. A slow tail could push back into `send`, but the tail waits in `recv` for 18.4 of 21.2 s (P) and 19.3 of 20.9 s (C). B has the busiest tail (12.7 s of compute) and the lowest `send`.
2. **Most of it is not the cable.** `send_frame` computes a keyed BLAKE3 checksum of the whole frame on one thread, then writes to a TCP socket, and the timer covers both. `mac_split_probe.rs` does the same two steps for 64 frames on amo, two runs of five rounds: checksum 274 to 279 ms, loopback socket write 84 to 96 ms, about 365 ms together with no cable (second run: `mac_split_probe.txt`). The probe uses blake3 1.8.9 (the tree has 1.8.7) and ran with other jobs on the box.
3. **The share rose mainly because the run got shorter.** [Bench 1289](1289_i1266_t2_footprint_probe.md) measured 348 to 362 ms for the same 671 MB with both stages on one box, 0.8% of a 47 s run. Here it is 376 to 403 ms, about 4 to 16% more than its settled runs, of a 21 to 26 s run. It is not a constant: two of Bench 1289's thrashing runs read 634 and 843 ms.
4. **The 1% limit was priced for another transport.** riir-ai Plan 652 §3 predicted 67 ms at 32768 (0.17%) from the raw RDMA rate of 9.34 GiB/s. This path is authenticated TCP. **That prediction (W-P1) is WRONG for this path** and stays recorded as wrong.

The refused time sits inside the two-box walls, so it counts against the two-box result: with no send time at all P would read about 1.775x. The limit was not changed.

## Other work on amo during the cell

**The idle and exclusive condition was not met on amo.** It is not on the registered VOID list, and it does not carry the result: the rounds with no foreign mark give the same ratio. The job carries 324 marks. 17 are this cell's own `dist_stage` and `bench_809`. The rest are other lanes' builds and tests (mostly `cargo`/`rustc`, some GPU training tests around 11:09) and short system indexing. The job was kept, not rerun. `overlap.txt` lists the marks inside each run:

- **32768:** rounds 1 and 2 of P, O and V, all of B but round 3, and rounds 1 and 3 of C have no foreign mark. Round 2 alone gives P/O = 36.916 / 21.176 = 1.743x.
- The effect is visible but small. At 32768, four of the five arms' marked runs are their slowest (P, B, C, V; at most 0.4% above the fastest), and O's is its fastest. At 16384, three of four are: P is 2.5% and B 3.1% above its fastest.
- Marks are samples, so a run with no mark is not proven quiet. bmo's job record has no marks (`job_bmo.json`).
- Context only (another binary, another day): against T4a's one-box W4096 median on bmo, 36.477 s, P would be 1.721x.

## Verdict

An independent Claude agent read the rules, driver, send path and receipts on 2026-12-29. It returned REVISE: **lift the refusal after text fixes; no rerun; not void.** All eleven fixes are applied here. It has not re-read the revised text.

- **P passes the kill bar:** 1.742x against 1.084x, over O, the faster one-box arm. Without the wire check, the driver's own arithmetic says the same. A pass is a candidate. Promotion still needs a drift check against the vehicle, a sustained-load read and the feature gate.
- **Pipeline model: HELD.** P/O is 1.742x against T4a's projected 1.882x, 7.4% low (limit 10%).
- **Arm B is demoted, and with it the full-width body for this use.** B is slower than C on two boxes, 25.510 s against 20.866 s. P also runs that body, at W2048, so this pass supports the two-box split, not the body.
- **C512 beat the pick** by 1.6% at 32768 and 4.2% at 16384, with no overlap between runs. Only P could pass, so this is evidence for a new registration.
- **Plan 652's wire prediction (W-P1) is WRONG** for this path.
