# Issue 1264 — synth-fixture GPU prefill: promoted tensor-arm SEGFAULT + demoted-posture logits nondeterminism

**Status:** OPEN — two pre-existing stack findings uncovered by the plan-641 T1 width-identity pin (not the seam's defects; the seam only moves the width admission). Repro + posture matrix recorded; fix lane unowned.
**Claimed:** zed@amo, 1796133132, expires 2026-12-03T13:52:12Z

**Found by:** `crates/riir-infer-dist/tests/full_width_gpu_g1.rs` (plan 641 T1, 2026-12-01, amo M5 Ultra Metal, synth fixture `tests/common/synth_bonsai2.rs`, 512-token prompt through `TernaryGpuStage::prefill_chunk`).

## Findings

1. **SEGFAULT (signal 11) at the PROMOTED serving posture.** Any env combination that leaves the dist tensor arms armed (`RIIR_DIST_METAL_TENSOR` / `_RELAXED` / `RIIR_DIST_PREFILL_ATTN_TENSOR` on defaults; f16b ON or OFF — both crash) dies in `prefill_range_chunk` on the synth shapes (n_embd 1024, 8 heads, head_dim 128, 4 layers, non-last range rows readback and full-range logits both). Debug build: `null reference produced` at `metal-0.31.0 src/lib.rs:618`; release: `Segmentation fault: 11` (and one earlier run: `-[_MTLCommandEncoder dealloc]:134: failed assertion 'Command encoder released without endEncoding'` under SIGTRAP — likely the same defect's other face). The REAL-model cells (two_stage_g1_gpu, Bonsai-2 27B shapes) pass at this posture historically, so this is synth-shape-specific OR real-model-lucky — a tile-edge/memory defect in the tensor-arm kernel dispatch for small shapes. Memory-bug class: treat as serious until bisected.

- [ ] T1 — bisect the crash: which arm and which shape axis (n_embd? head count? range? width?). **T1 CORRELATION (2026-12-01, pre-fix binary): every crash run had `RIIR_DIST_METAL_TENSOR` armed (3/3: all-ON; f16b-only demoted; f16b+attn demoted) and every pass run demoted it (5+ stable all-demoted runs, one with the MTLCommandEncoder-dealloc SIGTRAP face) — the crash correlates with the TENSOR ZERO-COPY GEMM ARM, not attn/f16b.** One earlier crash face (`encoder released without endEncoding`, SIGTRAP) + one `null reference produced` (SIGABRT) + two SIGSEGV = race/use-after-free class in the zerocopy path, not a deterministic shape bug. ⚠ Bisect mechanics: `tests/full_width_gpu_g1.rs` now arms the demote envs IN-TEST (unsafe set_var), which OVERRIDE shell envs — further arm isolation needs a temporary test edit (comment the block), not shell envs. Repro base: `CARGO_TARGET_DIR=/tmp/i1263 cargo test -p riir-infer-dist --release --features gpu,dist_full_width --test full_width_gpu_g1` with the in-test arming commented out.
- [ ] T2 — fix the defect at the sink (a guard refusing unsupported synth-class shapes LOUD would also be an honest first step if the fix is deep), G1 re-pin on synth + the real-model parity cells unchanged.
- [ ] T3 — decide whether the real-model serving posture is exposed (it passes today — record WHY: shape-gated arms? luck?) or this is a latent serving crash.

2. **Demoted-posture full-range logits are NONDETERMINISTIC run-to-run (~1 ULP on fresh stages).** The same width ladder, same process, fresh stage each — logit #1 differed by 1 bit between two identical ladders (to_bits 3267355860 vs 3267355859). The DeltaNet-layer ROWS (non-last range) WERE bit-identical across runs and across widths — the nondeterminism enters through the full-stack tail (attention layer class). The fleet's bit-identity records (two_stage_g1_gpu, league FNV pins) all run the PROMOTED posture, which is consistent with the nondeterministic kernel arm living in the DEMOTED path only — but that is INFERENCE, not proof.

- [ ] T4 — attribute the nondeterministic reduction (atomic split-K in a demoted fallback arm?) and either pin its order (the Issue-940 determinism law) or document the arm as nondeterministic-by-design with the demote env named.

3. **Cross-width logits drift ~1.9e-5** (full-range, demoted posture) with greedy top-1 agreeing at every width — the block posture is a LOSSY-vs-vehicle surface at this scale. NOT a defect: this is the measured fact plan 641 §5's KL ≤ 1e-4 check and the T4 retention treatment pre-registered for; recorded as the pin's founding measurement.

## Disposition notes

- The width-identity pin gates the measured-true law: rows bit-identity + top-1 agreement, drift disclosed; it arms the demote envs IN-TEST (single-test binary, no env race) and its module doc carries this issue's pointer.
- The 2-box protocol's G1 comparator is SAME-WIDTH by construction (plan-652 §6) — none of the three findings touches the landed seam's correctness (the CPU gates prove the runner bit-identity; the rows pin proves the wire payload width-invariance).
- `RIIR_DIST_FULL_WIDTH` execution cells (plan 641 T0/T3/T4) must carry the engagement-proof law (which arm engages) PLUS this issue's posture matrix until T1/T2 close.

The fix lane is unowned: a quiet-GPU-window kernel job — claim it per the lease law (a `**Claimed:**` line on its own) before working.
