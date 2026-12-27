# Bench 1384 — i1378 T0(a): the paired teacher-forced loss gate (PULI_T1 1.5 vs Q4_K_M 1.5) — NO-VERDICT, proxy data recorded

**Lane:** riir-infer Issue 1378 T0(a) — the independent headroom arm (the prereg: the issue's `T0(a) pre-registration` section, landed `61b7f1dd` BEFORE any read, amended `a84bb947` pre-read on P5 scope). Executor: zed-ba149c56@amo; cell on bmo (M5 Ultra 96 GB, shared lane, 5-thread cap).
**Verdict: NO-VERDICT, on TWO independent grounds** — (1) the C2 machinery control FAILED its preregistered bar (top1 0.9745 < 0.99), invalidating the gate per the prereg's "all must hold for any verdict" clause; (2) the P1 primary floor NOT met (mean ΔNLL −0.0261 < the +0.010 floor, LCB95 −0.0426 < 0). No bar was weakened or re-adjudicated after data; the arm-opening decision waits on T0(b) (1371's Puli HE run / 1376 T3) — and the proxy observation below.

## Posture

- Checkpoints: `Loyal-Puli-1.5-30B-PULI_T1.gguf` (7.49 GB, sha256 `395d1796e94a4079db34fad36ede731f6602a05053b1a761fa573a1aa108b650`, pinned in the job guard) vs `Loyal-Puli-1.5-30B-Q4_K_M.gguf` (19.25 GB, `e2facde3d545aa7b…` per bench 1365 T4), both on bmo. Geometry matched (52 L, n_embd 6656, vocab 202048; attn_q [6656, 4096], k/v [6656, 256], head_dim 128 via the q_norm width, ffn [19968, 6656]).
- Tokens: the opponent dump — stock llama.cpp b13685-2 CPU, `llama-perplexity --save-all-logits`, n_ctx 512, over the first-20 KB prefix of the FROZEN i1356 corpus → 11 chunks, PPL 44.43, dump 1.13 GB (`i1378_dump_logits.bin`).
- The read: dump tokens[0..8×512) → my chunks of 128 (fresh KV, chunk-local positions — the validated replay contract), score local [64,128) → 512 scored positions, raw dump tokens verbatim (no per-chunk BOS — the paired delta is intra-engine; disclosed in the prereg), f64 LSE, dense pass then PULI pass per chunk, interleaved per-position rows. ~1130 s/chunk (127+127 fwds, 5-thread shared lane).
- Forward posture: exact-f32 (the arm default) both legs; the PULI leg rides the parity-proven PULI_T1 matvec (`puli_matvec_into`), the dense leg the blocked loader.

## P1 — the paired gate (the read)

**mean ΔNLL (PULI_T1 − Q4_K_M) = −0.026056 nats/token, sd 0.2270, LCB95 = −0.042557 (n = 512).**

- `floor_met` = false (the preregistered floor was mean ≥ +0.010 AND LCB95 > 0); `lcb>0` = false.
- **The sign is INVERTED**: the 1.81-bpw ternary codec reads ~0.026 nats/token LOWER teacher-forced loss than the 4.6-bpw dense Q4_K_M on this slice — the ternarization (Hadamard rotate + per-channel signs + gains + per-row ref scales) preserves the function better than the Q4_K_M block quantization of the dense weights. Consistent with the smoke arm (n=16: −0.0546). top1 agreement 483/512 (94.3%), logit cos 1.0000 — the two checkpoints are functionally near-identical, and the dense leg is the one paying the loss.
- C3 shuffled-pairing control: shuffled LCB95 −0.388 — did NOT clear ✓ (the pairing structure carries the signal; a random pairing destroys it, ~15× deeper negative).
- PROXY CAVEATS: (i) the C2 control failed (below) — the absolute NLLs carry a small engine-vs-reference deviation; the PAIRED delta is structurally immune to reference-posture flips (both legs share every code path), which is interpretation context, never a gate rescue. (ii) 512 scored positions over the first 4 K tokens — one slice, no band structure read. (iii) Q4_K_M is a labeled PROXY for the dense 1.5, never the behavior gate (the prereg's own law).

## C1 — determinism (chunk 0, ×2, both models)

puli ×2 byte-identical ✓ · dense ×2 byte-identical ✓ · **G3 armed==unarmed ✓** (the drift hook armed == unarmed byte-identity — the hook's None-default law pinned on the real checkpoint). One defect disclosed: the `capture live false` line in the C1 row is a CHECK bug (it inspected the unarmed run's `None` capture, not the armed one) — the armed captures were taken in the P1 chunk-0 pass and lost with the process at the P5 panic; the hook's liveness remains unverified in the field (its fixture coverage is the lib gate). Fixed in the record, not silently.

## C2 — machinery control: FAILED (the finding)

The dense leg at the opponent posture (q8 acts + f16-KV-on-store — one latch carries both, `muse_glimmer.rs:71-79`) vs the opponent's quantized log-softmax rows on dump chunks 0–1: **rows 510, top1 0.9745 (bar ≥ 0.99), mean cos 0.9999 (bar ≥ 0.99)** → FAIL on top-1.

Margin diagnostic (`c2_margins.json`, commit `1a81ac7e`): the 13 flips are **2 tie (< 0.01 nats) / 11 real, max real gap 0.1254 nats, gap sum 0.5402 nats over 510 rows (~0.001 nats/row)** — genuine disagreement, not the tie class. The same gate on the **1.0** file read 100% top-1 (bench 1364, matched posture) — **the 1.5 dense file was never stock-gated and carries a real parity-gap class vs stock b13685-2** (11 flips ≤ 0.125 nats at 512 ctx). Root cause OUR-side vs opponent-side unknown — filed as its own lane (`.issues/1381`, the follow-up).

## P5 — weight-divergence table: the first run PANICKED, root-caused, fixed, rerun

The original full run died at the L0 weights read (`exit 101`, slice overrun 519,376 > 519,168 — AFTER all verdict stages had landed, so no verdict data was lost). The typed-refusal instrumentation (`d24b9cec` — `dequant_mat_row` never panics; `QuantMat::kind/blocks_len` accessors; per-tensor pair logging) named it in one rerun:

```
L0 ffn_gate: pm PuliT1×1038336 dm Q4_K×519168
Q4K blocks 519168 < rows 19968 × bpr 208 — row 0 unreadable
```

**Root cause — my cell's bug, not the loader's**: `dequant_mat_row` computed the Q4_K blocks-per-row as `cols/32`; Q4_K is a **256-weight superblock** (144 B/block — `q4k.rs`'s own `dst.len()` multiple-of-QK_K assert says the same). `519,168 × 256 = 19968 × 6656` exact — the dense tensor was complete; my divisor was 8× off. Q8_0/Q4_1 are genuinely 32-weight (the attention tensors passed). Fix `8341c3bb`. **The rerun (r2, job `01a2b935` — r1 `01a2b934` died on a stale-tracking-ref checkout that built pre-fix code; r2 pins FETCH_HEAD + asserts the fix text in-source, exit 0) — `p5_weights.json` HEADLINE:**

- **Depth-FLAT**: per-layer mean rel-Frobenius ≈ 0.031 at every sampled depth (L0 0.0314 / L13 0.0317 / L26 0.0309 / L39 0.0309 / L51 0.0317) — no depth concentration in the weight program.
- **FFN-carried**: the top rows are the FFN bodies (~0.073–0.077; L0.ffn_down 0.0768, L13.ffn_gate/up 0.0757); attention tensors smaller.
- **The excluded surfaces moved least**: tok_embd 0.0057, output (lm_head) 0.0058 — ~5× under the layer means; the ternarization concentrated its divergence budget in the FFN weights and preserved the embedding/readout nearly exactly.
- Interpretation (proxy posture, disclosed): the FFN-carried divergence did NOT hurt the PULI_T1 loss (P1's sign-inverted read) — consistent with the Q4_K_M dense's own FFN block quantization being the weaker compression of the two.

## P6 — drift: NOT RUN (deferred)

The chunk-0 captures were taken in the original run's P1 pass and lost at the panic; a drift-only rerun needs the gate stage's chunk-0 forwards again (~38 min). With the gate already NO-VERDICT, the localization is deferred to the follow-up lane (the T0(b)-triggered arm would re-run it under its own prereg).

## Artifacts + provenance

- `.benchmarks/i1378_t0/` — `t0a_full.rows.jsonl` (512 paired rows), `smoke.json` + `smoke.rows.jsonl` (the smoke arm), `c2_margins.json` (the margin diagnostic). `t0a_full.json` itself was never written (the panic preceded the final write); every verdict line survives in the job log `01a2b803-844c-79e2-ba6c-b8694250d4ea`.
- One frozen read; the determinism re-runs were the only repeats. No timing claims (arithmetic cells; the 5-thread shared lane's wall times are throughput facts, not bars).
- Jobs: `01a2b803` (the read, FAILED at exit 101 post-verdict on the P5 bug), `ed43e655` (the margin diagnostic, exit 0), `01a2b934` (the P5 weights rerun).
- Code: prereg `61b7f1dd` (+`a84bb947` amendment) → cell `c5959e37` → margin diag `1a81ac7e` → typed refusal + diagnostics `d24b9cec` → Q4K bpr fix `8341c3bb`.
