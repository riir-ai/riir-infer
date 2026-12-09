# Bench 1310 — Issue 1272 Cell 2: the qwen3.8-27B Q4_K_M quantizer-drift pair (lmstudio vs bartowski, bmo Metal)

**Status:** DONE 2026-12-09T00:1xZ — all four pre-registered gates PASS (gates verbatim from Issue 1272, carried from 1269). Session zed-f4572eef@amo (claim `ca01925b`, exp 2026-12-10T23:15Z), executed on bmo via exclusive rig job `01a25813-4e70` (the cell's FOURTH booking; re-fires #1–#3 root-caused and recorded in the issue, never blind). Receipt of record: `bmo:~/riir-bench/i1272/cell2/receipt_v3.md` (24 KB, all run logs folded); durable artifacts on bmo `~/riir-bench/i1272/cell2/{run1,run2,rotate}/alignment_census.algc`.

## The pair (base-identity asserted, quantizer-only)

| side | file | sha256 | recipe (main-stream census) |
|---|---|---|---|
| A | league/lmstudio `qwen3.8-27b-Q4_K_M.gguf` (16,810,714,336 B) | `e00082f7…e520` PIN-EXACT | F32=353 Q4_K=433 Q6_K=65 |
| B | bartowski `Qwen3.8-27B-Q4_K_M.gguf` @ rev `87410e7b` (17,442,399,968 B) | `880a52af…1c673` PIN-EXACT | F32=449 Q4_K=257 Q5_K=2 Q6_K=79 Q8_0=64, tail Q4_0=8 (excluded MTP tail, never read) |

Both arch `qwen35`, geometry byte-equal (65 blk / 5120 embd / 24:4 heads / key=value 256 / rope 1e7 / ctx 262144 / ffn 17408), tokenizer fingerprint byte-equal (gpt2, 248,320 tokens / 247,587 merges, bos 248044 / eos 248046); `general.name` cosmetics differ (`Qwen_Qwen3.8 27B` vs `Qwen3.8 27B`) — quantizer-only retags of the same official base. MEASURED recipe divergence: bartowski keeps the 96 small GDN matrices (48 layers × {ssm_alpha, ssm_beta}) F32 where lmstudio quantizes them into K-quants — the loader gap this exposed is fixed substrate-side (`6d70a753`, the lossless F32 arm; see the issue's re-fire #3 row).

## Posture

`i1269_census_capture --gguf A --gguf-b B --corpus ag_news --tokens 256` (defaults k_max 32, matched depths 8, kl positions 8), bin at `6d70a753`, feature `alignment_census_gpu`, bmo (M5 Ultra, macOS 27.2.1, arm64) Exclusive lane, decode body `gpu-decode` (the shipped league lane, packed Q4_K in-kernel). Probe window `tokens[976375..976631]`, corpus digest `0ea70685f7435cb9…` — byte-compatible with the 1268/1269 cells. PROVENANCE: power=AC Power load=1.27 swap=17776.12M canary=skipped powermode=0(auto) ane=ok (bmo free of jobs in the exclusive window; the swap warn is disclosed, box-steady across all runs of this cell).

## Gates

- **G1 determinism ×2 — PASS byte-identical:** run1 and run2 artifacts both digest `b88a273c…bf2eb` (104 rows; `cmp` clean). Side-A load 17.0–18.0 s / capture 34.9–35.3 s; side-B load 60.4–67.5 s; census ~8 s.
- **Rotated-copy falsifier — PASS exact 0:** all 104 rows 0.000000 (means: state/koopman/haar_c/haar_d/kl_mean/kl_max all 0.000000), per-row k column quoted in the receipt (32/32/16/8/4 down the levels). The rotate artifact digest `5e9172e2…7fbe31` is **byte-identical to the 1269 first cell's rotate artifact measured on AMO** — the bmo Metal arm reproduces the amo falsifier bit-for-bit (cross-box determinism, the 1269 standard held at the second box).
- **Pair deltas vs the v2 baseline table — INSIDE the same-family band, no false-pass:** the foreign band of record (1268 v2, `c4165dc0`): state 0.195–0.299, koopman 0.389–0.521 (~2× state — the dynamics term discriminates), kl_max 1.220. The pair means: **state 0.0226, koopman 0.0360, haar_c 0.0075, haar_d 0.0152, kl_mean 0.0478, kl_max 0.1947** — ~1/9th the foreign state band, ~1/13th its koopman, ~1/6th its kl_max. The quantizer drift is REAL (two orders above the all-zero identity floor) and STRICTLY inside the same-family band — quantizer-method drift (K-quant scale-point rounding + the F32-vs-quantized ssm choice) is geometry-retentive per the instrument's own discriminators. **No retention finding; the lossy-surface pair survives the cell.**
- **PROVENANCE — PASS** (quoted above, beside every number; rig cell with est + box-state disclosure per the gate law).

Largest per-row classes (for the record, k=32 coarse level): haar_d at depth 1.000 levels 1–3 read 0.0939 / 0.0646 / 0.1119 — the deep-band detail term carries the most drift, still ~10× under the foreign kl_max 1.220; the state depth 0.875/1.000 rows (0.0594/0.0708) are the state tail. Full 104-row table: the receipt.

## Provenance chain

Issue 1268 (instrument, `64ad1616`+`c4165dc0` foreign band + FORMAT_VERSION 2) → Issue 1269 (GPU decode capture posture, first cell, `a9b08407`/`7ec54b64`) → Issue 1272 (this cell; claim `ca01925b`; re-fires #1 IQ-mixed unsloth / #2 tail-scoped guard v2 `706397a3` / #3 F32-at-packed-sites fixed `6d70a753` / #4 THE CELL). Session: zed-f4572eef@amo, 1796771526. Cell 3 (cross-family band) remains open in Issue 1272.
