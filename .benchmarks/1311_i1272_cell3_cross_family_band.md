# Bench 1311 — Issue 1272 Cell 3: the cross-family band cell (qwen3.8-27B league Q4_K_M vs qwen3.5-0.8B-Base Q8_0, bmo Metal, matched GPU×GPU)

**Status:** DONE 2026-12-09T00:1xZ — all four pre-registered gates PASS; the census's three-point discrimination ladder is now measured end-to-end (identity 0 → same-family quant drift → cross-lineage), each step cleanly separated on every discriminator. Session zed-79d4e7a1@amo (claim `267b6ebb`, exp 2026-12-11T07:10Z), executed on bmo via exclusive rig job `01a25822-1e62` — **first try, no re-fires** (the guards + the `6d70a753` F32 loader arm from Cell 2 covered every failure class the pair could hit). Receipt of record: `bmo:~/riir-bench/i1272/cell3/receipt.md` (24 KB, all run logs folded); durable artifacts on bmo `~/riir-bench/i1272/cell3/{run1,run2,rotate}/alignment_census.algc`.

## The pair (cross-family by design — geometry DIVERGES, never asserted equal)

| side | file | digest (blake3, the bin's own read) | recipe (main-stream census) | geometry |
|---|---|---|---|---|
| A | league/lmstudio `qwen3.8-27b-Q4_K_M.gguf` (16,810,714,336 B) | `ce14c95531256552…` | F32=353 Q4_K=433 Q6_K=65 | 64 layers (48 GDN / 16 attn), n_embd 5120 |
| B | `Qwen3.5-0.8B-Base-Q8_0.gguf` (811,843,200 B) | `70fd9c83d63454ae…` PIN-EXACT (the bench-971 league fixture) | F32=133 Q8_0=187 (no IQ, no tail) | 24 layers (18 GDN / 6 attn), n_embd 1024, tied embeddings |

Same arch handler (`qwen35` — the log's `model a/b: qwen3.8 dense` label is the handler's cosmetic; the geometry rows name the sides apart). Side-B pin chain: blake3 `70fd9c83…` matched on the amo source (b3sum), sha256 `fb22c7a8…` equal across the amo→bmo bridge push (465 MB/s, size exact) — bmo has no b3sum, so the receiving-side verification is the two-leg chain (source blake3 pin + wire sha256 equality), disclosed here. Side-B loads through the `QuantWeight::F32` identity route (Q8_0), 0.8 s vs side-A's packed-Q4_K 17.2 s.

**The asymmetric-layer capability fact:** this is the first pair the instrument has run with DIVERGENT layer counts and widths (64L/5120 vs 24L/1024; every prior pair was 24/24 or 64/64). The matched-relative-depths design held — no refusal, no special case.

## Posture

`i1269_census_capture --gguf A --gguf-b B --corpus ag_news` (defaults k_max 32, matched depths 8, kl positions 8), bin at `6d70a753`, feature `alignment_census_gpu`, bmo (M5 Ultra, macOS 27.2.1, arm64) Exclusive lane, both sides through the same `gpu-decode` capture body (matched GPU×GPU posture — never mixed). Probe window `tokens[976375..976631]`, corpus digest `0ea70685f7435cb9…` — byte-compatible with the 1268/1269/Cell-2 cells. PROVENANCE: power=AC Power load=1.44 swap=17890.56M canary=skipped powermode=0(auto) ane=ok (quiet exclusive bmo window; the swap warn is disclosed, box-steady across the Cell-2/3 sessions). Timings: side-A load 17.2–17.4 s / capture 35.0 s; side-B load 0.8 s / capture 5.6 s; census arithmetic 5.7 s.

## Gates

- **G1 determinism ×2 — PASS byte-identical:** run1 and run2 artifacts both digest `6b7a86b7fca6b092…` (ALGC `1abd2e262d0724ae…`, 104 rows; `cmp` clean).
- **Rotated-copy falsifier — PASS exact 0:** all 104 rows 0.000000 (means: state/koopman/haar_c/haar_d/kl_mean/kl_max all 0.000000) on the qwen3.8 body (side A). The rotate artifact digest `5e9172e2…7fbe31` is **byte-identical to BOTH the Cell 2 rotate artifact and the 1269 first cell's** — the falsifier is invariant across the three sessions/boxes that ran it.
- **Cross-family deltas vs the band tables — DISCRIMINATES, no false-pass:** the pair means: **state 0.4964, koopman 0.7920, haar_c 0.2658, haar_d 0.3295, kl_mean 0.7200, kl_max 1.3828**. Against the Cell-2 same-family quant-drift band (0.0226 / 0.0360 / kl_max 0.1947): **22× / 22× / 7×** — the cross-lineage read is nowhere near the same-family band. Against the 1268 v2 foreign band (0.8B↔2B same-family foreign: state 0.195–0.299, koopman 0.389–0.521, kl_max 1.220): state reads ~1.7–2.5× the band, koopman ~1.5–2× (top row 0.8859 at depth 0.75), and kl_max 1.3828 **exceeds the band's kl_max 1.220** — a TRUE cross-lineage pair reads at/above the same-family foreign band on every axis, exactly the discrimination direction 1268 pre-registered ("cross-family discrimination rides koopman+KL"). **The instrument separates identity / same-family-drift / cross-lineage with no band overlap.**
- **PROVENANCE — PASS** (quoted above, beside every number; rig cell with est + box-state disclosure per the gate law).

Largest per-row classes (k=32 coarse level quoted per the v2 law): state depth 0.125 = 0.7027 (the early-depth row carries the most state divergence), koopman depth 0.75 = 0.8859, haar_c depth 0.125 L0 = 0.7027, haar_d depth 0.75 L1 = 0.6662. Full 104-row table: the receipt.

## The discrimination ladder (the cell's product)

| pair class | state | koopman | kl_max | source |
|---|---|---|---|---|
| identity (same checkpoint, rotated) | 0.000000 | 0.000000 | 0.000000 | 1269 first cell + Cell 2/3 rotate (byte-identical artifacts) |
| same-family quantizer drift (Q4_K_M vs Q4_K_M) | 0.0226 | 0.0360 | 0.1947 | Bench 1310 (Cell 2) |
| same-family foreign (0.8B ↔ 2B) | 0.195–0.299 | 0.389–0.521 | 1.220 | 1268 v2 (`c4165dc0`) |
| **cross-lineage (27B ↔ 0.8B)** | **0.4964** | **0.7920** | **1.3828** | **this cell** |

## Provenance chain

Issue 1268 (instrument + foreign band, `64ad1616`+`c4165dc0`) → Issue 1269 (GPU capture posture + first cell, `a9b08407`/`7ec54b64`) → Issue 1272 (Cell 2 Bench 1310 `afc3671d`; Cell 3 claim `267b6ebb`, this record). Session: zed-79d4e7a1@amo, 1796831330. The 0.8B leg answers the issue's named feasible GPU slice; the 2B headline partner stays unstaged on every box — a 2B leg may follow as a second cross-family point if a copy is staged.
