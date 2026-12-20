# Bench 1285 — plan 641 T3: the 1-box harness parity re-cell at arm-A width (the plan-652 §5(viii) gate)

**Status:** RECORD — **T3 GATE FAIL** (2 of 3 lengths over the ≤5% residual line) — the founding §5(viii) attribution (the chunked body's M=4096 frame cap) is **FALSIFIED**: the full-width arm (single M=L calls through both stages) did NOT move the ratio. The residual is fork divergence between the two prefill drivers; investigation filed as riir-infer Issue 1265.

**Session:** zed-4d6b5bd9@amo, 1796142800 (plan 641 lease `amo-idle-i1263@amo`, exp 2026-12-04) · rig job `01a2321a-ec7c-7cb0-b089-d107bc95b2cc` (amo, exclusive) · driver `scripts/t3_parity_recell.sh` @ `18a5c2bb`

## Cells (Bonsai-2-27B PQ2_0, amo, exclusive, same window)

`PROVENANCE: power=AC Power load=0.71 swap=6804.25M canary=skipped powermode=0(auto) ane=ok` (window start; per-cell GPU census in the session log).

| length | vehicle (bench_809 armed, median-of-3) | harness arm A (dist_stage 1-box loopback, W_c=L, median-of-3 rigs) | ratio | verdict |
|---|---|---|---|---|
| pp2048 | 1103.24 tok/s | 1072.25 tok/s | **0.972×** | PASS (2.8% residual) |
| pp16384 | 927.33 tok/s | 571.61 tok/s | **0.616×** | FAIL (38.4%) |
| pp32768 | 806.10 tok/s | 339.02 tok/s | **0.421×** | FAIL (57.9%) |

Vehicle harnesses: the league m5ultra prefill manifests' `ours_cmd` verbatim (`B809_TENSOR_ARMED=1 RIIR_PREFILL_ATTN_METAL_TENSOR=1 RIIR_METAL_TENSOR_RELAXED=1 cargo test -p riir-gpu … bench_809_issue771_flash_cmma`), riir-ai @ `f02768069`. Harness: dist_stage @ riir-infer `18a5c2bb` (carries the i1264 T2b sweep), `--split 32`, wire chunk 512, `RIIR_DIST_FULL_WIDTH=1 RIIR_DIST_FULL_WIDTH_BLOCK=<L>`.

Per-pass walls: pp2048 2.105/1.910/1.903 s · pp16384 28.663/28.611/28.809 s · pp32768 96.656/94.729/97.767 s.

## The founding comparison (unchanged gate, new attribution)

Bench 1250 §5(viii) measured the chunked harness at 0.966× / 0.60× / 0.45× (founding cells, M=4096 cap). Today's full-width arm-A harness reads **0.972× / 0.616× / 0.421× — statistically unchanged at every length**. Plan 641 §3's premise ("at full width the harness penalty must VANISH") is refuted: lifting the M-cap changed nothing, because the cap was never the binding constraint on the 1-box rig.

## The decomposition probe (P-A, demoted battery, pp32k, disclosed load: a shared mmorpg-render compile lane ran beside it — diagnostic probe, not a quoted cell)

| posture | pp32k harness wall |
|---|---|
| vehicle (riir-gpu `fwd.prefill()`, armed) | 40.6 s (806 tok/s) |
| harness armed (T3 cell median) | 96.7 s (339 tok/s) |
| **harness fully demoted** (`RIIR_DIST_METAL_TENSOR=0 _RELAXED=0 RIIR_DIST_PREFILL_ATTN_TENSOR=0 RIIR_PREFILL_F16B=0`) | **159.3 s** (206 tok/s) |
| harness pre-armed-stack (Bench 919's historical same-rig read) | 183.9 s |

Reads:
1. **The dist arms engage and pay** (159 → 96 s ≈ 1.66×) — engagement is real; the once-suspected "missing tensor-attention arm" is NOT the defect (the missing `[Issue 1146] prefill attention = matmul2d tensor arm` boot line on the dist side is the OnceLock print-vs-setter ordering: `stage_gpu.rs` arms via `set_prefill_attn_metal_tensor(true)` after the raw-env init printed nothing — the print's absence is not evidence of absence).
2. **The residual is the DRIVER, not the arms**: the vehicle's per-layer body (riir-ai `riir-gpu`'s own forward over a `default-features = false` riir-infer-gpu dep) is ~2.4× faster per layer than riir-infer's `TernaryGpuStage::prefill_chunk` at pp16k/32k, both armed. The two prefill drivers diverged at the carve and have evolved separately since.
3. T0's width curve (plan 641 §2) is consistent: W_c 4096→32768 all land 85–98 s — the width axis is noise on this rig; the 2.2× is per-layer body efficiency.

## Consequences

- **T3 GATE: FAIL → the defect investigation is filed as Issue 1265** (the per-layer-class bisection: GDN vs attention vs FFN; the driver-diff surface). The 2-box T4 stays GATED — running a 2-box A/B against a bar whose 1-box base is 2.2× off would price the wrong thing (the plan's own §3 order: T3 is the gate before any 2-box read).
- The plan-641 arms (A/B) premises stand, but every `×1.084` bar arithmetic now carries a 2.2× harness-base discount — closing Issue 1265 would lift BOTH the 1-box bar half and the 2-box arm (Bench 1250 §8's original re-open logic, one level deeper).
- pp2048 passes at 0.972× (the founding 0.966× reproduced) — the divergence is length-growing, exactly the pp16k+ class.

## Receipts

`cells/` carries the vehicle logs (`vehicle_pp*.log`), the harness per-rep times (`harness_pp*.times`) + last head/tail logs, the demoted probe logs (`probe_demoted_*.log`), and one T0-curve log (`t0_head_w4096.log`) for the width-flat cross-read. Raw session lives in `/tmp/i1263_t3_recell/` (volatile; the load-bearing lines are quoted here).

## References

Plan 641 (§2 T0 shape result, §3 T3 terms, §6 order) · Bench 1250 (the founding §5(viii) + §8 recipe) · plan 652 (the preregistration) · Bench 1160 (the league bar cells) · Bench 919 (the pre-armed same-rig read) · riir-infer Issue 1265 (the investigation).
