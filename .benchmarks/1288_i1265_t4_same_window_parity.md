# Bench 1288 — Issue 1265 T4: same-window parity after the fixes (vehicle vs 1-box dist harness)

**Status:** DONE 2026-12-01 — **pp2048 PASS 0.983× · pp16384 PASS 0.967× · pp32768 FAIL 0.807×** (bar ≥ 0.95×). The pp32k residual is carried by Issue 1266.

**Driver:** `scripts/t3_parity_recell.sh` verbatim (Bench 1285's driver), `T3_OUT` → `1288_i1265_t4_same_window_parity/` · job `0f17719f` (amo, exclusive)
**Tree:** riir-infer `b8d9d30a` (the double-dispatch fix `3ae4e46a` + the tensor-claims-chunk verdict) · riir-ai vehicle `bench_809` armed (it consumes the same riir-infer-gpu body via path dep; it pins sparse off, so the fix doesn't touch it).
**PROVENANCE:** `power=AC Power load=4.78 swap=5818.31M canary=skipped powermode=0(auto) ane=unknown` · poison ×32 (a sibling lane's cargo/rustc on CPU, 16:48:49–16:57:25Z, during the builds and the pp2048/pp16k cells; the cell is GPU-bound, and the pp32k harness reps 50.2/50.6/53.9 s reproduce the clean Bench 1286/1287 dense reads of 52–53 s).

| length | vehicle (armed median-of-3, warm) | harness arm A (3 reps) | ratio | Bench 1285 (before) | verdict |
|---|---|---|---|---|---|
| pp2048 | 1099.88 tok/s | 1.900 / 1.892 / 1.894 s → 1081.31 tok/s | **0.983×** | 0.972× | PASS |
| pp16384 | 926.69 tok/s (17.68 s) | 18.280 / 18.223 / 18.291 s → 896.28 tok/s | **0.967×** | 0.616× | PASS |
| pp32768 | 802.77 tok/s (40.82 s) | 50.237 / 50.573 / 53.938 s → 647.93 tok/s | **0.807×** | 0.421× | FAIL |

## Reading

- The Issue-1265 mechanism (tensor + sparse double dispatch, then the slower sparse arm) accounted for the pp16k gap entirely and moved pp32k from 0.421× to 0.807×.
- **What's left at pp32k is a different mechanism.** It is not cold start: the vehicle's first warm pass (41.06 s) equals its measured passes. It is not a feature delta (Bench 1287 phase 2). It is superlinear in length: harness minus vehicle ≈ 0.6 s at pp16k but ≈ 9.8 s at pp32k, while the 1-box wire frame (L × 5120 × f32: 335 MB → 671 MB) only doubles. The structural difference left is the **two-process split**: each stage process holds its own full-width M=32768 scratch (FFN gate/up/hidden at 32768 × 17408 × f32 ≈ 2.3 GB per buffer) plus a 2 GiB KV working set per stage (8 attention layers each; the Issue 864 warning in the tail log), on a box already ~6–7 GB into swap. → Issue 1266.
