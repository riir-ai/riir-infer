# Issue 1303 — spec-dec acceptance economics at CONCURRENT load: the perence/DFlash2 serving evidence for 1179-T2..T4 and 1253-T5.4-R

**Status:** INTEL — reference-design evidence for the open lanes; no work item of its own. Feeds 1179 (T2–T4 blocked on the 1178 serial precondition) and 1253 (T5.4/T5.5 re-opened, economics QUIET-WINDOW-ONLY)

**Source:** PcificLtd/perence @ `72e5739f161b5900a9305ee667d2bcfee42be761` (MIT) — a from-scratch Rust+CUDA serving engine shipping **DFlash2** block speculative decoding as a PRODUCTION consumer, with an append-only dual-box experiment log that prices spec-dec acceptance economics under CONCURRENT load. Distilled 2026-12-08 (riir-refine Research 486 / Plan 452 / nominal Batch 474; verdict gate session `21fced1e`); this issue carries the lane-intel half. Read-only quotes below are from the pinned clone; the mining lane re-clones at the pin.

**Why this matters here:** our specdec lanes (1179 qwen3.8 verify, 1253 Bonsai-2.5 MTP draft-block) measured acceptance at C≈1-class postures (1179 T1 head-only mean_j; 1253's leg-A bar was slot-0) — and 1253 leg-B closed NEGATIVE on free-run acceptance not transferring. Perence's log is the missing serving-concurrency half: how the spec multiplier behaves as C grows on an MoE target, and WHY.

## The measured facts (their exp log, exp-001..026, DGX Spark GB10 sm_121a, Qwen4-35B-A3B-NVFP4 + DFlash2 FP8)

1. **Spec wins at C=1, loses at C≥8.** exp-001: spec `+24.4%` at C=1, but LOSES at C=8/32 (19/30/49 spec rounds burning `157-641 ms` Engram). exp-010 (Always-Spec control): `-17% to −25%` vs Always-Plain at C=4..32 — "Unconditional verify widens batch to `C*K` even when prose acceptance `< e*`".
2. **The loss mechanism is a MoE batch-tile cliff on the verify batch.** The verify pass runs B = C·K rows through the MoE experts; crossing the tile cliff (B ≥ 16 under W4A4 M64, B = 8 under W4A16) flips economics. exp-002: "C=16 drops below C=8 due to `B>8` MoE cliff". exp-026 pins it exactly: "`k3 C=4` (`B=12 < 16`) proved exact W4A4 cliff (`98.2` vs `k4 177.6`)". exp-006: the W4A4 M64 kernel "completely eliminate[s] the C=16 cliff" for PLAIN traffic — and for spec it MOVES the breakeven: exp-016 "Proved W4A4 M64 makes C=16 spec breakeven `~1.84` (not `3.5`)".
3. **Draft-K must be re-picked PER CONCURRENCY** so the verify batch stays on the chosen side of the cliff — K is not a free constant; it couples to C through the expert-batch tile floor.
4. **Adaptive dispatch, not a flag.** Their `adaptive_ecu.rs` keeps an online-measured breakeven emit-ratio (EWMA of verify-vs-plain round timers, clamped 1.2–6.0, parametric fallback before timers populate) and switches spec↔plain only outside a ±10% Schmitt band. exp-011: ECU-adaptive matched the best fixed arm on prose & JSON while beating Always-Spec `+13%..+33%`.
5. **Acceptance rate and cancellations/leaks are FIRST-CLASS columns** in their per-run log schema (every exp row records acceptance + cancel/leak counts beside tok/s and TTFT/ITL percentiles).

## Relevance to our lanes

- **1179 T2–T4 (blocked on the 1178 serial ≥ ~40 precondition):** when the lane unblocks, the C>1 posture needs a pre-registered concurrent-load cell — perence's numbers say the spec multiplier can INVERT at C≥8 on MoE targets, and the inversion point moves with the expert kernel's tile floor (their breakeven moved 3.5 → ~1.84 purely from the W4A4 M64 kernel swap). A C=1-only acceptance bar would not have caught it.
- **1253 T5.4/T5.5 (re-opened, economics cells QUIET-WINDOW-ONLY):** their adaptive-dispatch design (online-measured breakeven + hysteresis) is the serving-side shape our league's specdec verdicts kept refusing to pin statically — the breakeven is a MEASURED, POSTURE-DEPENDENT quantity (kernel × concurrency), corroborating the T5.4-R lesson that synthetic-seed acceptance (their exp-003-style arms aside) does not transfer without the real serving mix.
- **Corpus-side note:** the same evidence landed as faces/candidates in riir-refine Batch 474 (the spec-acceptance-vs-batch-cliff decision content; the Schmitt-hysteresis controller face on B29 `speculation-scheduler-break-even-flip`). This issue is the lane pointer, not a duplicate.

**Provenance:** quotes from the pinned clone (verified by the distill coordinator 2026-12-08); full context + every caveat in riir-refine `.research/486_perence_serving_engine_distill.md`. The exp log is append-only with failed runs recorded — the negative cells (exp-010, exp-003 PDL rejection) are as load-bearing as the wins.

Session: zed agent @ m3, epoch 1797007680
