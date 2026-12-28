# Bench 1387 — Issue 1327: prefill/decode phase split vs two plain replicas on amo + bmo (GPU)

**Status:** CLOSED DONE-NEGATIVE 2026-12-28 (katgpt-rs-e2@amo). Two whole-request replicas hold 0.05 req/s; the phase split does not hold the lowest rate tested. Plan, limits, prediction and reading rules were registered before any phase-split round ran: `git show 306a4d29:.issues/1327_pd_disaggregation_topology_cell.md`.

## Setup

- Model `Ternary-Bonsai-2.5-27B-PQ2_0.gguf`, Metal, ctx 4096, 4 decode slots. Two M5 Ultra boxes on Thunderbolt.
- **Phase split:** amo prefills, bmo decodes, whole model on each. **Replicas:** each box serves whole requests from alternate arrivals of the same trace.
- 40 requests per rate, seeds 1501-1504, the same trace in both arms. About half are short answers (2048-token prompt, 8 tokens out), half long (1536-token prompt, 512 out).
- A request counts when its first token arrives within 2.0x the unloaded time (queueing included) and, for long answers, its time per token is within 1.25x (handoff included). A rate is held at 36 of 40 with every lower rate held.
- Binaries: amo `cf179b65`, bmo `1da22d27` (they differ only in unrelated Sudoku code). Paired window: amo job `abda555f`, bmo job `2856c61b`, 2026-12-28 03:43-04:35Z.
- Records: amo `~/riir-bench/i1327_cell/` (`receipt.txt`, `amo/`, `bmo/`).

## Result

Requests within limits, of 40:

| system rate (req/s) | phase split | predicted | two replicas (amo + bmo) | predicted |
|---|---|---|---|---|
| 0.025 | 35 | 35 | 38 (18 + 20) | 38 |
| 0.05 | 38 | 38 | 40 (20 + 20) | 40 |
| 0.1 | 18 | 19 | 29 (18 + 11) | 29 |
| 0.2 | 11 | 16 | 27 (12 + 15) | 27 |

| bar | verdict | evidence |
|---|---|---|
| G1 same tokens | **PASS** | 512 of 512 tokens equal, bmo loopback vs the cross-box leg (one request) |
| G2 decode speed within 2% of solo | **FAIL** | 1.32x / 1.11x / 3.00x / 3.74x at the four rates; handoff 0.34 s export and wire + 0.05 s import when unloaded, up to 2.1 s + 6.9 s at 0.2 |
| G3 first token vs one shared box | **PASS** | 1.7-4.9 s against 159-877 s; prefill wall 1.8-1.9 s against 2.0 s solo. The shared-box arm was saturated at every rate, so this says little |
| G4 goodput vs replicas (decisive) | **FAIL** | below 0.025 against 0.05 req/s |

35 at the lowest rate is one short. It does not matter: had it held, the split would reach 0.05, a tie, and a tie goes to replicas. Winning needed 0.1, where it met 18.

## Why

The decode host takes turns between streams instead of batching them: 17.5 / 35.1 / 53.4 / 71.6 ms per token with 1 / 2 / 3 / 4 streams. Two long answers that overlap for much of their length break the 1.25x limit. The split sends every long answer to one box; replicas divide them. At 0.1 req/s the arrivals span 363 s, in which the prefill box works for about 63 s and the decode box has about 217 s of decoding to do. Removing prefill interference (real: decode drops to about 0.3 of its speed under a prefill) is worth less than halving the overlap.

## Limits of this result

- **Box state:** no other managed job ran on either box in the paired window; amo load stayed between 1.5 and 5.8 on 30 cores, with the Zed editor using about one core throughout. amo's replica rounds ran earlier under heavy outside load, which can only cost the replicas requests.
- **One seed per rate.** The replay that predicted the table has the split ahead on 0 of 20 further seeds (200 requests each) at 0.025, 0.05 and 0.1.
- **Prompts were 2048 tokens, not the 32k class the issue first named.** Replay only, not measured: with a 42.6 s prefill the split is also behind on 20 of 20 seeds at every rate from 0.0025 to 0.03 req/s, for decode at 0.14 or 0.05 of its speed under a prefill.
- Two boxes, equal split of roles. Fleets that can give prefill and decode different numbers of boxes are not covered.

**Re-open when** decode batches streams (time per token nearly flat from 1 to 4 streams), or a third box makes an uneven split possible. Re-run `scripts/i1327_cell` unchanged.

## Instrument fault found here

The first receipt printed G1 FAIL. The reader took field 6 of the first line, which on the GPU build is a banner, so it compared two empty strings and called that a divergence. It now selects the record line, and a missing record leaves G1 unread. Rescored from the same files; no other number changed.
