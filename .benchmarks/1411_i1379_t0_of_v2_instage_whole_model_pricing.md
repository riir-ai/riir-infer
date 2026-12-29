# Bench 1411 — i1379 T0-of-v2: the in-stage decode A-stage priced at whole-model (the route-closure cell)

Issue: riir-infer `.issues/1379` (the v2 design record's mandatory first step).
Probe: `examples/i1379_t0_bcolumn_probe.rs` @ `0161ca9b`. Lane:
riir-infer-1365@amo (lease renewal 2, exp 2026-12-31T09:39Z).

## PROVENANCE

- **Box: 4090** (sm_89, 24 GB), Exclusive lane — job
  `01a2c1d4-9054-7cd3-b6d8-a987ee5fab20`, exit 0. The binary built at
  `0161ca9b` by job `01a2c190-2535` (Shared, release,
  `ternary_gemv_cuda_raw,prefill_mmq_v2`, warm isolated target
  `D:/tmp/i1379-target`), run DIRECT from the target dir (the bench-1400
  staging chain's silent-copy-death class bypassed; two prior runs VOID on it:
  the stale bench-1400 exe and an arg-order fault — both on the record below).
- Worktree: riir-infer @ `0161ca9b`, mirror katgpt-rs @ `37c3c20fc`.
- Timing: device ms, median of 24 reps after 3 warmups; the whole-model
  projection = Σ(multᵢ × tᵢ) × 52 layers over the six bench-1374 shapes with
  mult [2,0,1,1,1,1] (q+gate = shape0 ×2, attn_output's true geometry
  (6656, 4096) = shape2 exactly, ffn ×3; k/v 256×6656 ×2 per layer EXCLUDED
  from both engines' sums, 0.7% of layer weights — bounded error disclosed).

## Gates (all GREEN)

- **patch preflight**: v6 + v2 anchors OK (host-only, before any CUDA work).
- **v6 ceiling**: patch anchors OK, parity gate bits=OK (the i8-load arm vs
  the unpatched twin).
- **v2 in-stage**: patch anchors OK, **parity gate bits=OK** — the in-stage
  kernel vs the i8-load kernel over the expander's tile: two independent
  byte-materialization paths over the same PULI words agree bitwise. The
  in-stage A-stage writes the expander's exact bytes.

## The incident chain the cell survived (2026-12-29, all fixed pre-verdict)

1. The runner's staging copy silently died after cargo while the job exited 0
   — the first "DONE" timing cell ran the STALE bench-1400 exe (no preflight
   line, no v2 rows; caught by the engagement check; mtime evidence: probe.exe
   12-28 21:54 vs the fresh target-dir exe +38 KB at the build window). Fix:
   run the exe DIRECT from the target dir, no staging step.
2. nvrtc `identifier "NWARP" is undefined` ×6 — the nested-macro
   parameter-capture trap: `P9W_PREFETCH`'s body referenced the outer macro's
   parameter, whose substitution had already happened when the nested macro
   expanded later (3 call sites × 2 uses = exactly 6). Fix `5a9a797a`: NWARP
   rides as P9W_PREFETCH's own argument; call sites spell
   `P9W_PREFETCH(NWARP, G)`.
3. `CUDA_ERROR_ILLEGAL_ADDRESS` in the parity gate — the puli launch passed
   `tg` as arg 3 while the patched signature holds tg IN THE WORDS_PER_ROW
   SLOT (position 10, after `p`); the kernel reinterpreted the `groups` int as
   the tg pointer and dereferenced it. Fix `0161ca9b`: both launch sites
   reordered to the signature (CUDA text unchanged).

## Rows (4090, exclusive, quiet; B=128 the projection posture)

| shape | rows×k | v2 in-stage B=128 | vs R1 | vs stepped |
|---|---|---|---|---|
| attn_q | 4096×6656 | 0.205 ms | 4.41× | 5.71× |
| attn_output | 4096×6656 | 0.185 ms | 4.43× | 5.70× |
| attn_gate | 6656×4096 | 0.131 ms | 6.10× | 8.19× |
| ffn_gate | 19968×6656 | 0.403 ms | 4.76× | 8.77× |
| ffn_up | 19968×6656 | 0.403 ms | 4.76× | 8.77× |
| ffn_down | 6656×19968 | 0.518 ms | 3.74× | 6.49× |

- v2 whole-model gemm: **96.9 ms/chunk** (vs R1's 435.4 ms measured by the
  same probe — a 4.5× engine improvement over the R1 route).
- Weights 5.66 GB/chunk (the TRUE byte truth; the design record's 7.5 GB
  assumed full-size k/v) → bandwidth floor 5.62 ms @ 1008 GB/s — the v2
  kernel sits at **~6% of peak bandwidth**: ALU/structure-bound, not
  bandwidth-bound.
- Projection: 393.96 − 435.4 + 96.9 = 55.5 ms/chunk → 2306 t/s vs the
  4033 bar (31.7 ms) → **FAIL** (the probe's R1 portion exceeds the driver's
  whole wall, so the projection frame is soft — see the frame-free form).

## THE VERDICT — the route closes on the frame-free form

**The v2 gemm wall ALONE (96.9 ms/chunk, bit-exact, exclusive-quiet, 24-rep
median) exceeds the ENTIRE per-chunk budget (31.7 ms at the 4033 bar) by
3.05× — no remainder arithmetic can rescue it.** Even the DECODE-FREE i8-load
ceiling projects to ~58.5 ms whole-model (1.125 ms × 52) — 1.85× the budget:
the mma tile structure itself (A-dup re-staging per row-block, B-slab re-reads
per row-block) is the wall at these shapes on sm_89, not the in-register
decode (which adds 1.65× over that ceiling). The 17k t/s bandwidth-floor
arithmetic in the design record priced a pure-bandwidth kernel that the v6tb
tile structure cannot become: the staged-A tile forces each weight byte
through smem round-trips and re-reads that dominate the byte-streaming floor.

Per the issue's pre-registered rules:
- R1 (the B-column dp4a route): CLOSED at 1.84× < 3× (bench 1400 + this run's
  1.84× re-read).
- The v2 exact-mode mma route: CLOSED on this cell (under the bar, and the
  gemm wall alone exceeds the whole budget 3.05× — the estimate rule's
  "a route under the bar closes THAT ROUTE" fires on the strongest pricing the
  lane has produced: a bit-exact gate-verified kernel, timed per shape, at
  whole-model multiplicity).
- **BOTH routes closed → the lane's pre-registered STOP BRANCH FIRES:
  batched prefill counts NOT MET on the muse_glimmer PULI_T1 GPU forward.**
  This is the 1375 T4 rule-3 answer. The stop branch IS the landing (the T0
  notes: "the stop branch is a LANDING").

Disclosed caveats: (1) the projection's remainder term (393.96 − 435.4) is
negative — the probe's R1 kernel overstates the driver's gemm wall — the
closure does NOT rest on it (the frame-free gemm-alone form carries the
verdict); (2) the v2 kernel carries the v6 single-scale fold, not the
exact-mode per-window fma — throughput-noise (3 extra fma per 128 cols), and
the bit gate passed with it; (3) k/v projections excluded from both sums
(0.7% of layer weights); (4) the closure is a PRICING of the v6tb-class
structure, not a proof no other kernel structure could reach the bar — but
the bar's own budget math (31.7 ms total for 52L × 8 GEMMs + attention +
norms + quantize) leaves any future route needing a ≥3× better gemm than the
bit-exact state of the art measured here, which the lane's re-open trigger
(class change) now names.

Lane: riir-infer-1365@amo — lease FOLDED on the landing (the stop branch is
the lane's terminal record).
