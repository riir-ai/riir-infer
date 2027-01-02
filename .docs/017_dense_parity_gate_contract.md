# The dense-vs-reference parity gate contract (the i1381 bars re-derivation)

**Status:** LANDED 2027-01-02 — verdict AGREE WITH CONDITIONS (session `a4a9022b`, round 1; conditions folded before the landing). Enforcement: `src/bin/i1378_t0_loss_cell.rs` (the `gate_verdict` fn + the `[GATE]` adjudication block); tests: `#[cfg(test)] mod gate_tests` in the same file (9 pins).

## What this replaces

Bench 1384's prereg control bar — `top-1 ≥ 99% && cos ≥ 0.99` — is **unmeasurable at near-tie-dense margin structure**: the reference disagrees with ITSELF across matmul backends at 0.9804 (10/510 flips), below its own bar, while ours-vs-ref sits at 0.9745–0.9843 (bench 1385). The measured pair is the reference on **Metal vs CPU**, which also differ in activation quantization (Metal takes f32 activations, CPU uses q8_K), so 0.9804 is the distance between the reference's own two paths, not a same-scheme noise floor. A CPU rebuild matches on the compared rows (0/510). A relational pass therefore reads: no further from the CPU reference than the reference's own Metal path is, plus ε. Bench 1384's verdict is NOT re-graded — the prereg discipline holds; this contract explains the bar, it never weakens it silently (the bin's `pass` field keeps the preregistered absolute bar so a rerun reads identically beside the new `verdict` field).

## The contract (per dense-vs-reference control, ANY checkpoint class)

**Step 1 — baseline first.** Measure the reference's own self-agreement `ref_self` the same cell way: two DIFFERENT matmul arithmetics over the same weights, tokens and rows (e.g. the reference on Metal vs on CPU, disclosing any posture difference such as activation quantization; CPU with and without BLAS writes identical dumps and is NOT a baseline; the bin's `xcheck` stage computes exactly this from two dumps).

**Step 2 — gate selection** (`gate_verdict(top1_rate, mean_cos, gap_sum_per_row, baseline)`):

| axis | bar | note |
|---|---|---|
| secondary: cos | `mean_cos ≥ 0.999` | binds EVERY verdict class; worst measured 0.99989 → ~9× margin |
| secondary: gap sum | `flip_gap_sum / rows ≤ 0.002` nats/row | binds EVERY class; DISCLOSED thin: only ~1.4× the worst observed row rate (0.00143) — bounds accumulating divergence, not a wide band |
| primary, absolute | `top1_rate ≥ 0.99` | stands only where it is measurable; clears it → `AbsolutePass` (no baseline needed) |
| primary, relational | `top1_rate ≥ ref_self − ε`, ε = 0.02 | only when `ref_self < 0.99` (the absolute bar is unmeasurable) → `RelationalPass` / `Fail`; with `ref_self ≥ 0.99` a miss of 0.99 is `Fail` |

**Baseline validity (refused otherwise → `NeedsBaseline`):**
- a **bit-identical pair** (agreement 1.0 AND `max_abs_diff ≤ 0.0`) is a same-arithmetic rebuild, not a baseline — it would make any bar look measurable (`x1_flips.json` is exactly this);
- `ref_self < 0.97` (the floor) — a very noisy pair would loosen the bar without limit;
- **row-count mismatch** with the control's scored rows (checked at the call site; a mismatched baseline is refused loudly);
- an artifact baseline whose two dumps (BLAKE3) do not include the control's `--dump` is refused (side-of-pair: it belongs to another reference or corpus; an artifact with no hashes is refused too);
- provenance is recorded either way: `control_gate.baseline_source` ∈ {same-invocation xcheck, --gate-baseline artifact, none, row-count mismatch, control dump not in pair} + `baseline_dumps`. A bare `--ref-self-top1 <rate>` flag is deliberately NOT accepted — a baseline must carry its two-dump provenance.

**Verdicts printed and written to the artifact's `control_gate` section:** `AbsolutePass` · `RelationalPass` · `NeedsBaseline` · `Fail`. `pass` (the artifact field) remains the preregistered absolute bar, unchanged.

**ε = 2 pp, derived:** ~two standard errors of the difference of two proportions at p ≈ 0.02, n = 510 — `2·sqrt(2·p·(1−p)/n) ≈ 1.75 pp`; the sampling error shrinks as rows grow, so re-derive the constant for a different n. Scope note: it is row-count dependent BY CONSTRUCTION — the contract is baseline-relative, so a checkpoint with worse near-tie density re-measures `ref_self` at step 1 and the gate self-adjusts.

**The 0.9804 baseline is measured and committed** (regenerated 2027-01-02 on bmo): `.benchmarks/i1381_t1/x_oldstock_vs_newstock.json`, stock b13685 **Metal vs CPU** over 510 rows, 10 flips, gap sum 0.4600. Bench 1385 attributed it to BLAS; that was wrong (see its CORRECTION). The same invocation is the gate's first real adjudication: our engine 0.9765, cos 0.9999, gap/row 0.00143 → `RelationalPass`. That gap/row is the row rate the 0.002 bound sits ~1.4× above.

**What the gate CANNOT detect (its own limit, disclosed):** the one real defect this lane found — the parity latch's q8_0-per-32 activation grid where ggml uses q8_K-per-256 — PASSES the gate (`814f1b95` moved flips, did not collapse them). The gate is a gross-machinery-fault check at near-tie-dense margin structure, **not a correctness certificate**; bit-exactness against a same-arithmetic build remains the only certificate-class check when that build is available.

## Adjudication receipt

Verdict session `a4a9022b` (Claude, round 1): AGREE WITH CONDITIONS — (1) refuse degenerate baselines + the 0.97 floor; (2) no bare rate flag — artifact or same-invocation xcheck, side-of-pair + row-count law; (3) scope widened from 1.5-class to ANY dense-vs-reference control (the 1.0 file's 510/510 was corpus luck — g10.json reads 0.9784/pass:false at the plain-CPU posture); plus the non-blocking corrections all folded above (transcript-only labeling + the bench erratum, `pass` kept preregistered, the ε basis, the gap-sum margin disclosure, the cos margin corrected from "three orders" to ~9×, the cannot-detect clause). Landed in `020646f1`; two gaps closed afterwards in `b34345a9` (a `ref_self ≥ 0.99` keeps the absolute bar; an artifact baseline must contain the control's dump), baseline regenerated and relabelled in `13f0fab9`, artifact selection pinned in `ab045e8a` (9 tests).

Session: zed-537d06f6@amo, epoch 1798896634.
