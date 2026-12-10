# Issue 1322: GELU odd/even-part identity probe family (In-Context Weights E3)

**Status:** Open — unclaimed. Distilled from katgpt-rs Research 707 (source: "In-Context Weights", dangxingyu.github.io/in-context-weights/, 2026-12-08). Test-fixture + numerics-instrument lane; the identities are one-line math — the value is the ORACLE and its live in-tree target.
**Claimed:** zed-8ecd4092@m3, 1796916695, expires 2026-12-12T16:00:00+00:00

**The identities (exact, one line from `GELU(z) = z·Φ(z)` and `Φ(z)+Φ(−z)=1`):**
- **Odd part:** `g(z) − g(−z) = z` holds for EVERY gate-shaped activation — erf-GELU, tanh-GELU, SiLU (all are `z·f(z)` with `f(−z)=1−f(z)`). A variant-safe exactness oracle: any implementation of any of the three must satisfy it to rounding.
- **Even part:** `g(z) + g(−z)` is the DISCRIMINATOR — erf-GELU gives `z·erf(z/√2)`, tanh-GELU its cubic-tanh form, SiLU `z(2σ(z)−1)`; these differ at the ~1e-3 class, four orders above f32 rounding. A handful of paired evaluations classifies which variant a kernel actually implements.

**The live in-tree target:** the laya lane's documented G5 trap — candle's `Tensor::gelu()` is TANH while the reference is erf (`gelu_erf()`; riir-reflex AGENTS "Port traps", reflex AGENTS "Traps"). This probe would have caught it in one call instead of a G5 parity failure. (The paper's interpreter build hit the same family: the in-context SiLU construction is written against tanh-GELU, and its matvec/±M tricks assume exact gate identities.)

## Tasks

- [ ] **T1 — `gelu_variant_probe` fixture** (riir-infer numerics tests / the laya parity harness): odd-part identity gate (`|g(z)−g(−z)−z|` ≤ rounding band over an adversarial range incl. z=0, ±8 saturation edge, subnormals) + even-part classifier (erf vs tanh vs SiLU, margin ≥ **100× the f32 rounding band**). Falsifier: a deliberately tanh-spelled fixture must be separated from an erf fixture by the classifier, and the odd-part gate must RED when fed tanh-GELU's even part as if it were erf's.
- [ ] **T2 — wire the probe into the lanes that consume gelu/silu** (laya forward parity; any kernel lane adding a fused activation): one-call variant assertion beside the existing G5 parity row. Tool-lane rule applies: pinning a NEW kernel's variant at birth, never re-litigating a pinned one.
- [ ] **T3 — SiLU-from-GELU Newton lever (LANE-CONDITIONAL, measured or nothing):** `silu(z) = 2k·gelu(w)·(1+c·w²)` where `w` solves `2k(w + c·w³) = z` (piecewise-linear seed + 5 product-built Newton steps) — SiLU at fused-gelu cost ONLY on a lane where gelu is hardware-fused and silu is not; adopt only behind an ns/element A/B on a quiet rig (bench_preflight PROVENANCE quoted) with parity ≤ 1e-6 rel. No lane needs it today → record, don't build.

**Cost:** one fixture file + harness rows; ~0 runtime cost (test-time only).
