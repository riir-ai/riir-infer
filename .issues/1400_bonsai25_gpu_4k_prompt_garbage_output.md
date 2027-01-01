# Issue 1400: Bonsai-2.5 GPU forward returns garbage on ~4K prompts (the CPU forward answers correctly)
**Status:** OPEN, isolation running on bmo. Cause not found yet. Found by the Issue 1397 4K legs.
**Claimed:** katgpt-rs-33@amo, 1798817545, expires 2027-01-03T15:32:25Z

## What was measured (bmo, Metal, 2027-01-01)

Model `Ternary-Bonsai-2.5-27B-PQ2_0.gguf` (blake3 `fae96327c296d5fa`), corpus `.benchmarks/i1397_t0/corpus_4096.txt` (`7cbf5fdb`), binary `reader-share-gpu` built at `8b6a6761` with `--features reader_share_gpu` (implies `production`).

| Forward | Prompt | Result |
|---|---|---|
| GPU, f32 activations | ~4087 tokens, block_size 4096 | 0 of 24 exact so far; outputs are digits and punctuation (`1.......`, `0./-.+++`) |
| GPU, f32 activations | ~32759 tokens, block_size 32769 | 40 of 42 exact |
| CPU, 8-bit activations | the same 4K trial 0 | exact: ` 0679.` (one leg so far) |

- The first generated token is already wrong, so the fault is in `prefill()` or its logits, not only in decode.
- Almost all output ids are very low (10 to 20), which looks like broken logits, not a wrong answer.
- The ids come from plain `prefill()` + `forward_token()`. The attention-mass tap runs later and cannot cause this.

## Excluded on trial 0 (same output bytes in every arm)

- Fresh process: reproduces.
- `RIIR_PREFILL_CHUNK_MAX` 2048 and 512: not the chunk width, nor the single-chunk path.
- `RIIR_PREFILL_TILED_FLASH=0`: not the tiled attention kernel.

## Not known yet

- Where the boundary is, and whether it follows prompt length or `block_size` (they moved together here).
- Whether any serving or league path is hit. Those set their own `block_size` and features; nothing here measures them.
- The activation postures differ (GPU f32, CPU 8-bit). The 32K legs run f32 correctly, so this is unlikely to be the cause, but it is not excluded.

## Tasks

- [ ] T1: length ladder 2048 / 4608 / 8192 / 16384, one GPU leg each (bmo job `8726530e`, queued).
- [ ] T2: separate prompt length from `block_size` (the 4K prompt with a larger `block_size`).
- [ ] T3: bisect layer by layer against the CPU at f32 activations with `prefill_with_layer_capture`; name the first layer that diverges.
- [ ] T4: fix the cause, then re-run the 4K set and the T1 ladder.
- [ ] T5: a regression test that fails on the unfixed code, and a check of the serving and league postures at the affected lengths.

Receipts: bmo `~/i1397-r2` (`gpu4k-a`, `cpu4k-a`, `diag4k.sh`, `ladder.sh`); jobs `1a73a32a`, `99ef86bb`, `23a06a06`, `7b57586c`.
