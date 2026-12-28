# Issue 1375 — muse_glimmer CUDA-forward integration lane (the i1365 T6 verdict's option C)

**Status:** T0 PASS, T1 CLOSED (the ten-launch forward), T2 CLOSED (parity green both backends), T3 CLOSED 2026-12-28 (Metal 13.79 ms MET + **CUDA 99 t/s MET, bench 1390** — both pre-registered bars cleared; the CUDA row exceeds the incumbent's 94.28 and the fork's 80.7), T5 DONE; **OPEN: T4 only** — the retarget review (verdict lane, filing now; BFCL remeasure 1376 still OPEN — disclosed input). FILED 2026-12-27 from bench 1376 (the T6 re-adjudication, delegated-owner verdict session `3c03ebb2-37cb-41e7-9b1c-2818852bcbf1`, AGREE final: retarget NOT TAKEN, integration lane opens); holder katgpt-rs-64@amo throughout.
**Claimed:** katgpt-rs-64@amo, 1798362546, expires 2026-12-31T12:00:00+00:00

- [x] T0 — the stop criterion, tested FIRST: prototype the pass schedule (batched/fused GEMV schedule replacing today's 312 serialized calls) BEFORE building the full CUDA forward. If the GEMV work plus an estimate of the other stages (attention, k/v, Hadamard, norms, lm_head, sampling — together they get 10.6 − 11.7 < 0 ms on today's GEMV cost, so the schedule must BUY time, not spend it) cannot fit the 10.6 ms/token CUDA bar, record the CUDA retarget as unreachable on this design and stop; continuing for Metal (17.7 ms bar, ~3.7 ms residue) or fork parity (12.4 ms) is then a separate call.
  **T0 progress (2026-12-27, katgpt-rs-64@amo). INDICATIVE except the last row: the others shared the GPU with the i1371 server.** ms/token on the 4090, activation quantization included, device gates green at each step (device == mirror bits):

  | step | ternary | all weights | jobs |
  |---|---|---|---|
  | start (936 launches, bench 1374 isolated) | 11.7 | - | `01a2b4ef-6831` |
  | one replayed CUDA graph, per-argument event tracking off | 10.2 | - | `01a2b6c5-534c` |
  | independent matrices share launches (624), 29 B/block packed weights | 8.8 | - | `01a2b6da-bf4a` |
  | + Q4_1 matrices (k, v, lm_head) in the same launches | 8.8 | 9.8 | `01a2b6e9-a397` |
  | + chunk size by matrix shape, 64-thread CTAs (**isolated**, quiet at start, no poison) | 8.07-8.08 | **9.15-9.17** (6 reads) | `01a2b70a-444f` |

  **T0 DECISION (2026-12-27): PASS, CUDA continues.** 9.16 + the 0.7-0.9 ms estimate for the other stages = 9.9-10.1 ms against 10.6. The weight half is measured; the rest is an estimate until T1/T3 measure the whole token.

  - lm_head is Q4_1 (0.84 GB, ~1.0 ms) and no earlier estimate carried it, so the 9.8 row is the first full weight cost. It left 0.8 ms under the bar, the tuned row 1.4 ms.
  - Launch floor inside those rows: 1.4 ms (was 7.7). Beyond it the ternary matrices read ~765 GB/s and lm_head ~840; per-group chunk x CTA sweep: job `01a2b6f0-fd5e` (plain read 923 GB/s, so ~7.2 ms is the hard floor for 6.61 GB).
  - Every matrix carries its own `.d` signs, so no two share a transformed input.
  - The device multiplies Q4_1 by Q8 activations; our CPU forward uses f32 ones. T2's parity bound has to allow for that.

- [x] T1 — the forward: muse_glimmer CUDA decode forward integrated in our engine over the i1370 kernels (chunked pass schedule; prefill out of scope for the bars — no batched muse_glimmer prefill exists, bench 1369; a prefill row is follow-on, not a bar). **CLOSED 2026-12-28 (bench 1390): the ten-launch replayed-graph forward is the landed schedule** — the isolated exclusive row confirms it end to end at the landing tree; no further cut owed by this task (the 2048-tail attention lever is disclosed as follow-on, not a T1 item).
  **T1 progress (2026-12-27):** `puli_forward_cuda` (opt-in) runs the whole token as one replayed graph. First run on the real 1.5 file, job `01a2b72f-0c2a` (sha `945a5d74`, Shared lane, so INDICATIVE): **11.12-11.21 ms/token (89.2-89.9 t/s)** end to end, embedding and greedy read-back included; above the fork's 80.7, 0.5 ms short of the bar. The stages around the weight reads cost ~2.0 ms, not the 0.7-0.9 T0 estimated. Next: ten launches per layer instead of fourteen, plus a per-pass profile (job `01a2b7a5-3a02`, waiting behind an isolated run).
  **Metal twin (2026-12-27):** `puli_forward_metal` (opt-in) runs the same ten-pass schedule; both backends share `puli_forward_host` (acceptance checks, embedding, the CPU-parity test). First read on amo with three shared jobs running, so INDICATIVE: **15.15-15.24 ms/token (65.6-66.0 t/s)** end to end against the 17.7 ms bar.
  **10-launch CUDA run (2026-12-27, job `01a2b7a5-3a02`, sha `2a2667df`): correct, speed VOID.** Device gates passed, real file top-1 32/32, worst cosine 0.999975. The 25.9-27.7 ms/token it printed is not a reading: a training job (i733 T12) held the GPU at 73-93 % throughout, and the unchanged weight kernels read 22.4 ms against about 9 isolated.
  **Long-context fix (2026-12-27, both backends):** that run's profile showed attention at 3.5 ms at position 100 and 41.6 at 2047 while the other passes stayed flat. The value pass waited for one read per position. Reads now go out in blocks of 16 positions (values) and 8 vector words (keys). Metal, same binary recipe before and after, busy amo so INDICATIVE: last 128 of 2048 positions **56.32 -> 19.59 ms/token**, tg128 **15.33 -> 13.81 ms (72.4 t/s)**; 17/17 tests, real file 24/24, worst cosine 0.999975. The small-model test now covers full blocks, remainders and a wrapped ring. The cell reports the long-context row on every run. CUDA: linted and syntax-checked only until its device run.
- [x] T2 — the parity gate: the GPU forward pinned against our CPU forward on the REAL 1.5 file, greedy walk and/or logits via the bench 1367 instruments. No GPU engine row counts before this passes.
  **First read (same job):** top-1 agrees at 16/16 positions (prompt + greedy walk), worst logit cosine 0.999951; the random small model (4 layers, window 6, 20 positions) also passes its 0.995 bar and replays bit for bit. Open until a longer walk covers the final CUDA schedule.
  **Metal, same 1.5 file (SHA256 `395d1796...`):** top-1 24/24, worst cosine 0.999975; the Q4_1 reads equal their host mirror bit for bit.
  **T2 CLOSED (2026-12-27, job `01a2b808-d864`, sha `0e25e066`, blocked KV reads + the shared host half):** CUDA device tests 18/18 (small model, 40 positions, window 18, worst cosine 0.99981, bar 0.999, bit-identical replay); real file top-1 32/32, worst cosine 0.999976. Limit: the real-file walk is 32 positions, so a wrapped 2048 window is pinned only by the small model.
  **Profile from the same job, INDICATIVE (a training job shared the GPU, load uneven):** attention 0.73 ms/token at position 100 and 7.0 at 2047 (3.5 and 41.6 in the previous, also shared, run). The isolated run `01a2b808-db4a` decides the T3 row and whether long-context attention needs another cut.
- [x] T3 — the engine rows: decode tg128 end-to-end on the 4090 (exclusive/isolated, conditions matched or disclosed vs the incumbent row) and on the Metal posture (cross-box caveat disclosed — ceiling cell was bmo, incumbent row amo). **CLOSED 2026-12-28 — CUDA row LANDED, bar MET (bench 1390):** tg128 x5 **96.55 / 99.29 / 99.34 / 99.01 / 99.26 t/s** (10.357 / 10.072 / 10.067 / 10.100 / 10.074 ms/token, rep 0 = warmup), job `01a2bbf6-4f84` Exclusive exit 0 at tree `55cdaf26`; parity rode the same run **32/32, worst cosine 0.999976**; long-context 16.283 ms/token at the 2048 tail (attention 7.125 ms — the `0e25e066` blocked-KV fix carried). Steady ~99 t/s exceeds the incumbent's own row (Bonsai 94.28, riir-ai Bench 1179, same box) and the fork milestone (80.7) by ~23%. Disclosures: 35 lone sub-60s housekeeping blips tolerated by the gate (recorded class, load only slows); conditions matched vs bench 1179 (exclusive, same box). Metal row above (13.79 vs 17.7: MET).
  **Metal row (2026-12-27, amo M5 Ultra, job `01a2b7b4-b0eb`, isolated lane, binary built from the tree of `0e25e066`):** tg128 x5 **13.785-13.806 ms/token (72.4-72.5 t/s)** against the 17.7 ms bar: MET. Last 128 of 2048 positions 19.53 ms/token (51.2 t/s), one read. Box state: `quiet_at_start: false`, and the Zed editor poisoned the run about 30 s in; kept because load can only slow it, the spread is 0.15 %, and the margin is 22 %. Cross-box caveat as in the task (the ceiling cell was bmo).
  Prefill rows: issue 1379.
- [ ] T4 — the retarget review: rows vs the pre-registered bars (CUDA ≥ 94.28 t/s / ≤ 10.6 ms; Metal ≥ 56.6 t/s / ≤ 17.7 ms; fork parity 80.7 t/s / 12.4 ms = milestone only, not sufficient alone). Retarget decision only on bars met + the quality conditions (below) closed.
- [x] T5 — tool calling: muse_glimmer tool-call parsing verified in OUR engine before any retarget.
  **DONE 2026-12-27:** the engine had no tool-call parser, so `src/muse_glimmer_chat.rs` adds the prompt renderer and the turn parser (split on token ids; an unreadable tool message is reported, never dropped). The renderer matches the GGUF's own template byte for byte on three goldens (`scripts/i1375_muse_chat_goldens.py`). Live on the real 1.5 file (Metal, greedy, low effort; `i1375_puli_forward_cell <gguf> tools`): 5/5 conversations with the exact expected calls: one call, two parallel calls, typed arguments (string, array, integer), no call, answer from a tool result. This is a format check, not a quality score (BFCL stays with issue 1376). Not covered: namespaces, deferred tools, media, response formats; and no server uses it yet.

## The pre-registered bars (from bench 1376)

| Bar | Rate | Time per token | Meaning |
|---|---|---|---|
| CUDA retarget review | ≥ 94.28 t/s | ≤ 10.6 ms | end-to-end engine row; incumbent row conditions matched or disclosed at review time |
| Metal retarget review | ≥ 56.6 t/s | ≤ 17.7 ms | end-to-end engine row; cross-box caveat (ceiling cell bmo, incumbent row amo) rides this row |
| Fork parity | 80.7 t/s | 12.4 ms | engineering milestone only — not sufficient alone to retarget |

Decode-only, necessary but not sufficient — a retarget review also owes prefill rows (follow-on).

## Non-goals / ownership split

- This lane does NOT fix Puli BFCL serving (the fork's missing `unique` template filter is the fork's bug) — the remeasure route is `.issues/1376` (upstream parser host, upstream `0ce8cd114`).
- The Puli HE+ run stays in i1371's scope (Puli@amo), matching Bonsai's effort/token-cap posture.
- The league-law treatment of a same-file fork-vs-engine row (and the missing Metal opponent — the fork aborts on type 43 under Metal) is settled with the league doc BEFORE any Puli Metal league row publishes.
- League/scoreboard rows move only via the T4 retarget review, never as side effects.

## Provenance

bench 1376 (the verdict record, all conditions), bench 1374 + `00177b78`/`d1239d83`/`b46576c8` (ceilings + gate jobs `01a2b4ef-6831`, `01a2b4dd-2014`, `01a2b45b-04f8`), bench 1365 (`496bd681` fork rows + the 1367 instruments), `.issues/1365` T6, riir-ai Bench 1179 (the incumbent rows).
